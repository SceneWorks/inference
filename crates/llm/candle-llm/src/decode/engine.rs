//! The unified speculative engine (epic sc-24128, story sc-24130).
//!
//! **One** speculative loop over the [`StepModel`] / [`DecodeCache`] seams, with the proposal
//! source behind the [`Proposer`] trait — the native MTP head, prompt lookup (n-gram) and a draft
//! model ([`proposers`](super::proposers)). It replaces the Qwen-only `qwen_mtp` loop (whose
//! verify / accept / rollback logic moved here) and is the only speculative path: the pre-epic
//! `CausalLm` prompt-lookup and draft-model loops were retired when the llama family moved onto
//! the seams (S10, sc-24138), their proposers living in [`proposers`](super::proposers).
//!
//! ## One step
//! 1. **Propose** `K` drafts after the current token `cur` (the last committed token, not yet in
//!    the cache). A greedy proposer keeps its drafts **on the device** — each draft step's argmax
//!    tensor feeds the next draft step as ids — so proposing issues no device->host transfer.
//! 2. **Verify** `[cur, d₁ … dₖ]` with all-position logits ([`LogitsScope::All`]), using
//!    individual token forwards for targets that require the ordinary row geometry. The cache holds
//!    `K + 1` provisional positions past the step start.
//! 3. **Decide** on host from **one** transfer: the target's per-position argmax (computed on the
//!    device) concatenated with the device drafts, `2K + 1` integers, for a plain greedy run; or
//!    the `K + 1` logit rows in one copy when penalties, a constraint or stochastic sampling need
//!    them ([`logits_rows_host`]). The policy is `core_llm`'s: [`greedy_commit`] for greedy,
//!    [`accept_token`] (the distribution-preserving `p/q` rule, unchanged) for stochastic. This is
//!    the AC2 figure: exactly one host sync per verify step, where the old loop paid `K + 1`.
//!    A step with **no** drafts (the [`NoProposer`] run, or a step the budget clamped to `K = 0`)
//!    has no decision to make: its one row is an ordinary [`sample`] draw — the device sampler
//!    for a temperature / top-p request — exactly the token-at-a-time loop's (sc-24140).
//! 4. **Recover**: keep the accepted prefix. The engine first asks the cache to roll back to
//!    `start + 1 + accepted` — a **direct rollback**, which every cache with per-token rollback
//!    (a softmax-only cache, the `Qwen35Cache` with its per-token DeltaNet checkpoint ring since
//!    S3, sc-24131) answers at no forward cost. A cache that cannot answers
//!    [`Error::RollbackUnavailable`], and the engine then rolls back to the step start and
//!    **replays** `[cur, accepted drafts…]` in one forward — the **replay fallback**, exactly
//!    what the `qwen_mtp` loop did with a cloned cache, so the acceptance statistics are
//!    unchanged. Both are counted ([`DecodeRecord::direct_rollbacks`] /
//!    [`DecodeRecord::replay_forwards`]), so a run says which recovery it paid for.
//! 5. **Commit** through the same event path as every other loop (`StreamEvent::Token`, stop
//!    tokens, constraint advance, caller stop, cancellation, budget — E7). A cancel observed right
//!    after the verify forward rolls the cache back to the step start and returns `Cancelled`
//!    before any token of that step is committed, as the old loop did. Device-resident drafts
//!    cannot stop at a stop token while drafting, so the decision truncates them at the first stop
//!    token (the host-sampled proposers stop there themselves): nothing past an accepted stop
//!    token is counted as proposed or accepted.
//!
//! The record names the proposer that ran ([`DecodeRecord::proposer`]) and counts verify steps
//! and the host syncs spent inside them ([`DecodeRecord::host_syncs_per_verify_step`]); a run with
//! [`NoProposer`] is the token-at-a-time loop and reports `proposer=none`.
//!
//! [`logits_rows_host`]: crate::primitives::sampler::logits_rows_host
//! [`greedy_commit`]: core_llm::speculative::greedy_commit
//! [`accept_token`]: core_llm::speculative::accept_token

use std::borrow::Cow;

use candle_core::Tensor;
use core_llm::speculative::tree::{greedy_tree_step, sampled_tree_step, walk_tree, TreeStep};
use core_llm::speculative::{accept_token, greedy_commit, Acceptance};
use core_llm::{
    ngram_peek_match_len, AdaptiveSpeculativeController, AdaptiveSpeculativeReport,
    AdaptiveStepInput, AutoSpeculativePlan, DecodeClock, DecodePhaseTimings, DraftTree,
    PlainDecode, ProposerKind, SamplerPath, Speculative, StepCost, TreeVerifyReport, TreeWalk,
    MAX_DRAFT_CATCHUP_TOKENS, MAX_MTP_CATCHUP_TOKENS, NGRAM_PEEK_WINDOW_TOKENS,
};

use crate::decode::cancel::{cancel_scope, CancelFlag};
use crate::decode::graph::graph_tally;
use crate::decode::record::{DecodePath, DecodeRecord, RequestSpan};
use crate::decode::speculative::SpeculativeStats;
use crate::decode::step::{LogitsScope, StepModel, StepRequest, StepTokens, TreeVerify};
use crate::decode::step_profile::event;
use crate::decode::stream::{
    ConstraintMask, FinishReason, GenerationConfig, GenerationOutput, StreamEvent,
};
use crate::error::{Error, Result};
use crate::primitives::decode_cache::{CacheMemory, DecodeCache};
use crate::primitives::host_sync::{host_sync_count, note_sampler_path};
use crate::primitives::input_ids;
use crate::primitives::sampler::{
    acceptance_target_host, argmax_masked_rows_device, argmax_rows_tensor, host_row_reason,
    logits_rows_host, sample, sample_row_host, sample_sparse_candidates, sample_with_packed_mask,
    sample_with_processed_logprob, sampler_path, shape_sparse_candidates, shaped_candidates,
    verify_linear_device, verify_tree_device, DeviceDraftDist, PackedMaskSlice, SamplingParams,
    SplitMix64, TokenRng,
};

/// Constraint state that can be rewound after speculative exploration. The committed state is
/// advanced only by tokens that are actually emitted.
pub trait RewindableConstraintMask: ConstraintMask {
    /// Opaque checkpoint for the current constraint state.
    fn checkpoint(&self) -> usize;
    /// Restore a checkpoint previously returned by [`Self::checkpoint`].
    fn rewind(&mut self, checkpoint: usize);
    /// Probe up to `max_len` consecutive deterministic tokens allowed by the constraint without
    /// mutating `self`. Empty when constrained grammar cannot deterministically jump forward.
    fn forced_tokens(&mut self, _max_len: usize) -> Vec<i32> {
        Vec::new()
    }
}

/// A proposer's drafts: host ids, or a `[1, K]` `u32` tensor that never left the device (the
/// greedy fast path — the ids reach the host inside the verify decision's single transfer).
#[derive(Clone, Debug)]
pub enum Drafts {
    /// Draft ids on the host.
    Host(Vec<i32>),
    /// Draft ids on the device, `[1, K]` `u32`.
    Device(Tensor),
}

impl Drafts {
    /// How many drafts were proposed.
    pub fn len(&self) -> Result<usize> {
        Ok(match self {
            Drafts::Host(d) => d.len(),
            Drafts::Device(t) => t.dims2()?.1,
        })
    }

    /// `len() == 0`.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }
}

/// What a proposer returns for one step.
#[derive(Clone, Debug, Default)]
pub struct Proposal {
    /// The proposed continuation after `cur`, in order.
    pub drafts: Option<Drafts>,
    /// For a stochastic run, the proposal distribution `q` each draft was drawn from (the
    /// `(token, weight)` candidate set), one per draft — what [`accept_token`] needs. Empty for a
    /// greedy run.
    pub dists: Vec<Vec<(i32, f32)>>,
    /// Device-resident `[1, vocab]` draft logits captured when the proposer drew on CUDA without
    /// pulling logits to host, consumed by [`verify_linear_device`].
    pub device_draft_logits: Vec<Tensor>,
}

/// What a proposer sees when asked for drafts.
pub struct ProposeContext<'a> {
    /// The last committed token — the first token the verify step feeds — not yet in the cache.
    pub cur: i32,
    /// `cur` as a `[1, 1]` `u32` tensor on the model's device.
    pub cur_ids: &'a Tensor,
    /// The prompt plus every committed token (ends with `cur`) — the n-gram context and the
    /// repetition-penalty window.
    pub history: &'a [i32],
    /// The target's final-normalized hidden row for the position before `cur` (what a native MTP
    /// head pairs `cur`'s embedding with), when the proposer asked for hidden states.
    pub previous_hidden: Option<&'a Tensor>,
    /// The RoPE position `cur` will occupy.
    pub position: i32,
    /// At most this many drafts (already clamped to the remaining budget) — in a tree, the
    /// deepest a candidate may sit below `cur`.
    pub max_drafts: usize,
    /// The most drafts the remaining token budget alone allows (`>= max_drafts`): a proposer whose
    /// draft runs a fixed-size block shortens it only here (a non-causal block draft, SW-F360).
    pub budget_drafts: usize,
    /// At most this many candidate rows in a tree proposal ([`Proposer::propose_tree`], feature
    /// SW-F328); `max_drafts` on a linear run.
    pub max_rows: usize,
}

/// One host-sampled draft: the token and, for a stochastic run, the shaped proposal distribution
/// it was drawn from.
pub type DraftSample = (i32, Option<Vec<(i32, f32)>>);
pub type DraftSampleWithLogits = (i32, Option<Vec<(i32, f32)>>, Option<Tensor>);

/// The engine's draft-sampling policy handed to a proposer: the sampling knobs, the seeded RNG
/// and the (rewindable) constraint, plus whether drafts may stay on the device.
pub struct DraftSampler<'a, 'c> {
    config: &'a GenerationConfig,
    rng: &'a mut SplitMix64,
    constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
    device_greedy: bool,
}

impl<'a, 'c> DraftSampler<'a, 'c> {
    /// Construct a draft sampler for continuous batched speculative decoding (`continuous.rs`).
    pub(crate) fn new(
        config: &'a GenerationConfig,
        rng: &'a mut SplitMix64,
        constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
        device_greedy: bool,
    ) -> Self {
        Self {
            config,
            rng,
            constraint,
            device_greedy,
        }
    }
}

impl DraftSampler<'_, '_> {
    /// True when drafts may be taken as the on-device argmax and stay there: plain greedy (no
    /// temperature, no penalties) with no constraint. Otherwise drafts are sampled on the host
    /// through [`sample_draft`](Self::sample_draft).
    pub fn device_greedy(&self) -> bool {
        self.device_greedy
    }

    /// Whether the run is greedy at all (`temperature <= 0`).
    pub fn greedy(&self) -> bool {
        self.config.sampling.temperature <= 0.0
    }

    /// Whether `token` is a stop token — a proposer stops drafting past one.
    pub fn is_stop(&self, token: i32) -> bool {
        self.config.stop_tokens.contains(&token)
    }

    /// Sample one draft on the host from `[1, vocab]` `logits` given the provisional
    /// `draft_history`, returning the token and — for a stochastic run — the shaped proposal
    /// distribution it was drawn from. Advances the constraint by the draft unless it is a stop
    /// token (the engine rewinds the constraint after the proposal either way).
    pub fn sample_draft(&mut self, logits: &Tensor, draft_history: &[i32]) -> Result<DraftSample> {
        let vocab = logits.elem_count();
        if self.greedy() && self.device_verify_eligible(logits) {
            let row_logits = logits.reshape((1, vocab))?;
            let packed = self.constraint.as_mut().map(|c| {
                let (words, cache_id, any) = c.allowed_packed_cached(vocab);
                PackedMaskSlice {
                    words: Cow::Owned(words.into_owned()),
                    cache_id,
                    any_allowed: any,
                }
            });
            let draft = sample_with_packed_mask(
                &row_logits,
                draft_history,
                &self.config.sampling,
                self.rng,
                packed,
            )?;
            if !self.is_stop(draft) {
                if let Some(c) = self.constraint.as_mut() {
                    c.accept(draft);
                }
            }
            return Ok((draft, None));
        }
        let dist = if self.greedy() {
            None
        } else {
            let mask = self.constraint.as_mut().map(|c| c.allowed());
            Some(shaped_candidates(
                logits,
                draft_history,
                &self.config.sampling,
                mask,
            )?)
        };
        let mask = self.constraint.as_mut().map(|c| c.allowed());
        let draft = sample(logits, draft_history, &self.config.sampling, self.rng, mask)?;
        if !self.is_stop(draft) {
            if let Some(c) = self.constraint.as_mut() {
                c.accept(draft);
            }
        }
        Ok((draft, dist))
    }

    /// True when drafts can be drawn via packed GPU bitmasks and verified directly against
    /// target logits on CUDA without pulling `[vocab]` tensors to host.
    pub fn device_verify_eligible(&self, logits: &Tensor) -> bool {
        let vocab = logits.elem_count();
        logits.device().is_cuda()
            && sampler_path(
                logits.device(),
                vocab,
                &self.config.sampling,
                self.constraint.is_some(),
            ) == SamplerPath::Device
            && vocab <= candle_quant_kernels::SPEC_MAX_VOCAB
    }

    /// Sample one draft, preferring the packed on-device CUDA sampler when
    /// [`device_verify_eligible`](Self::device_verify_eligible) is true and returning `[1, vocab]`
    /// draft logits for on-device target/draft verify (`None` for host `dist`).
    pub fn sample_draft_for_verify(
        &mut self,
        logits: &Tensor,
        draft_history: &[i32],
    ) -> Result<DraftSampleWithLogits> {
        let vocab = logits.elem_count();
        if self.device_verify_eligible(logits) {
            let row_logits = logits.reshape((1, vocab))?;
            let packed = self.constraint.as_mut().map(|c| {
                let (words, cache_id, any) = c.allowed_packed_cached(vocab);
                PackedMaskSlice {
                    words: Cow::Owned(words.into_owned()),
                    cache_id,
                    any_allowed: any,
                }
            });
            let draft = sample_with_packed_mask(
                &row_logits,
                draft_history,
                &self.config.sampling,
                self.rng,
                packed,
            )?;
            if !self.is_stop(draft) {
                if let Some(c) = self.constraint.as_mut() {
                    c.accept(draft);
                }
            }
            let keep_logits = if self.greedy() {
                None
            } else {
                Some(row_logits)
            };
            return Ok((draft, None, keep_logits));
        }
        let (draft, dist) = self.sample_draft(logits, draft_history)?;
        Ok((draft, dist, None))
    }

    /// Sample one draft among `candidates` (distinct ids below `width`) scored `scores`, every
    /// other id of the `width`-wide vocabulary at `-inf` — a block draft's scored row (SW-F360,
    /// the MLX engine's rule). Evaluates candidates sparsely in host memory without allocating a
    /// full `width`-wide dense row.
    /// `None` when the constraint allows no candidate: the proposal stops there.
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
        if self.greedy() && self.constraint.is_none() && self.config.sampling.is_plain_greedy() {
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
        let mask = self.constraint.as_mut().map(|c| c.allowed());
        let Some((draft, dist)) = sample_sparse_candidates(
            candidates,
            scores,
            width,
            draft_history,
            &self.config.sampling,
            self.rng,
            mask,
        ) else {
            return Ok(None);
        };
        if !self.is_stop(draft) {
            if let Some(c) = self.constraint.as_mut() {
                c.accept(draft);
            }
        }
        Ok(Some((draft, dist)))
    }

    /// The stochastic proposal distribution `q` over a block draft's row — exactly the one
    /// [`sample_among`](Self::sample_among) draws a stochastic draft from — without drawing, or
    /// `None` when the constraint allows no candidate. A tree proposal (SW-7198) reads it to rank
    /// a node's deterministic siblings and draws the node's sampled child from it with
    /// [`draw`](Self::draw).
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
        let mask = self.constraint.as_mut().map(|c| c.allowed());
        Ok(Some(shape_sparse_candidates(
            candidates,
            scores,
            width,
            draft_history,
            &self.config.sampling,
            mask,
        )))
    }

    /// One draw from `dist` with the run's seeded stream (an inverse-CDF walk over a fresh
    /// uniform), so the draft is distributed exactly as `dist`. The constraint is not advanced.
    pub fn draw(&mut self, dist: &[(i32, f32)]) -> i32 {
        let fallback = dist.first().map_or(0, |&(t, _)| t);
        core_llm::speculative::sample_weighted(dist, self.rng.next_f32(), fallback)
    }

    /// The constraint's checkpoint at the proposal's start (`None` without a constraint).
    pub fn constraint_checkpoint(&self) -> Option<usize> {
        self.constraint.as_ref().map(|c| c.checkpoint())
    }

    /// Put the constraint in its state at a tree node (SW-7198): rewound to `checkpoint` (the
    /// proposal's start), then advanced by the node's `path` from the anchor, stop tokens
    /// excepted. The engine rewinds the constraint after the proposal as for any draft.
    pub fn enter_branch(&mut self, checkpoint: Option<usize>, path: &[i32]) {
        let stops = &self.config.stop_tokens;
        if let (Some(c), Some(checkpoint)) = (self.constraint.as_mut(), checkpoint) {
            c.rewind(checkpoint);
            for &token in path.iter().filter(|t| !stops.contains(t)) {
                c.accept(token);
            }
        }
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
    /// A sampler over `config`, `rng` and `constraint` with host-sampled drafts — for unit tests
    /// of a proposal builder that run no model.
    pub(crate) fn for_tests(
        config: &'a GenerationConfig,
        rng: &'a mut SplitMix64,
        constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
    ) -> Self {
        Self {
            config,
            rng,
            constraint,
            device_greedy: false,
        }
    }
}

/// A proposal source for the engine. Implementations: [`MtpProposer`](super::proposers::MtpProposer),
/// [`NgramProposer`](super::proposers::NgramProposer),
/// [`DraftModelProposer`](super::proposers::DraftModelProposer) and [`NoProposer`].
pub trait Proposer {
    /// Which proposer this is (stamped on the record).
    fn kind(&self) -> ProposerKind;

    /// Whether the target's final-normalized hidden states are needed (the MTP head pairs them
    /// with the next token); when `false` the target skips returning them.
    fn wants_hidden(&self) -> bool {
        false
    }

    /// The vocabulary the proposer draws its drafts from, when it is a separate model — the
    /// engine refuses a proposer whose vocabulary is not the target's before any inference
    /// (a draft id past the target's vocabulary, or one naming a different token, would be
    /// verified as garbage). `None` (the default) for a proposer that shares the target's
    /// vocabulary by construction (MTP, n-gram).
    fn vocab_size(&self) -> Option<usize> {
        None
    }

    /// Warm from the prefilled prompt: `prompt` is the effective prompt ids, `prompt_hidden` the
    /// target's hidden rows for every prompt position when [`wants_hidden`](Self::wants_hidden).
    fn warm(&mut self, prompt: &[i32], prompt_hidden: Option<&Tensor>) -> Result<()>;

    /// Propose up to `ctx.max_drafts` drafts after `ctx.cur`. Called only when `max_drafts > 0`.
    fn propose(
        &mut self,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal>;

    /// Propose a **tree** of candidates after `ctx.cur` (feature SW-F328): at most `ctx.max_rows`
    /// candidates, none deeper than `ctx.max_drafts`, each with the proposal distribution it was
    /// drawn from (`None`: a deterministic candidate). Called instead of
    /// [`propose`](Self::propose) on a tree run; [`commit`](Self::commit) then receives the
    /// accepted branch's candidates. `None` (the default) is a proposer with one candidate per
    /// position: the engine asks it for its linear proposal of at most `ctx.max_rows` drafts,
    /// which is the one-branch tree and is verified on the linear path — so its drafts may stay on
    /// the device. Only a [`ProposerKind::builds_trees`] proposer may return a branching tree:
    /// tree workspace is sized and priced for no other.
    fn propose_tree(
        &mut self,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Option<DraftTree>> {
        let _ = (ctx, sampler);
        Ok(None)
    }

    /// The verify outcome: `accepted` is the accepted draft prefix (host ids); `kept_hidden` the
    /// target's hidden rows `[1, 1 + accepted.len(), hidden]` for `[cur, accepted…]` when
    /// [`wants_hidden`](Self::wants_hidden); `position` the RoPE position of `accepted[0]`
    /// (`cur`'s + 1). Rejected drafts are simply absent — the proposer drops any state it built
    /// for them. A block draft is also handed the steps the target ran without a proposal this way,
    /// many at once, as one accepted run.
    fn commit(
        &mut self,
        cur: i32,
        accepted: &[i32],
        kept_hidden: Option<&Tensor>,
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
        _tokens: &[i32],
        _preceding_hidden: Option<&Tensor>,
        _position: i32,
    ) -> Result<()> {
        Ok(())
    }

    /// Whether this proposer consumes Gemma 4 target shared donor KV tensors (`sliding_attention`
    /// and `full_attention`) before each [`propose`](Self::propose).
    fn wants_shared_kv(&self) -> bool {
        false
    }

    /// Deliver target shared donor KV tensors right before [`propose`](Self::propose).
    fn set_shared_kv(
        &mut self,
        _shared_kv: Option<crate::models::gemma4_assistant::Gemma4SharedKv>,
    ) -> Result<()> {
        Ok(())
    }
}

/// No proposal source: the engine degenerates to the token-at-a-time loop and the record says
/// `proposer=none`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoProposer;

impl Proposer for NoProposer {
    fn kind(&self) -> ProposerKind {
        ProposerKind::None
    }

    fn warm(&mut self, _: &[i32], _: Option<&Tensor>) -> Result<()> {
        Ok(())
    }

    fn propose(
        &mut self,
        _: &ProposeContext<'_>,
        _: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        Ok(Proposal::default())
    }

    fn commit(&mut self, _: i32, _: &[i32], _: Option<&Tensor>, _: i32) -> Result<()> {
        Ok(())
    }
}

/// How the engine starts: a token prompt it prefills itself, or a cache the caller has already
/// prefilled (the multimodal path, whose prefill is spliced embeddings under M-RoPE).
pub enum SpeculativePrompt<'a, C> {
    /// Prefill these ids through [`StepModel::forward_step`] into a cache the engine builds with
    /// [`StepModel::new_cache_for`] (bound: prompt + budget, overshoot `K`).
    Tokens(&'a [i32]),
    /// A caller-prefilled cache positioned past the prompt.
    Prefilled {
        /// The cache, borrowed: the caller still owns it afterwards.
        cache: &'a mut C,
        /// Last-position logits of the prefill, `[1, vocab]`.
        logits: Tensor,
        /// The target's hidden rows for every prompt position `[1, prompt, hidden]` when the
        /// proposer wants them (the MTP head is warmed from them by the caller or here).
        hidden: Option<Tensor>,
        /// The effective prompt ids (the repetition-penalty window / n-gram context).
        history: &'a [i32],
        /// Shift between cache positions and RoPE positions for the continuation (the M-RoPE
        /// `mrope_delta`; `0` for text). The cache applies it inside `forward_step`; the engine
        /// only needs it to tell the proposer the position of `cur`.
        position_delta: i32,
        /// Whether the proposer still needs [`Proposer::warm`] over the prompt (`false` when the
        /// caller warmed it itself, e.g. from fused visual embeddings).
        warm_proposer: bool,
    },
}

/// A finished engine run.
#[derive(Clone, Debug)]
pub struct SpeculativeRun {
    /// The generated tokens and why generation stopped.
    pub output: GenerationOutput,
    /// The measured record (`path` names the proposer's path, `proposer` the proposer).
    pub record: DecodeRecord,
    /// The raw speculation counters.
    pub stats: SpeculativeStats,
    /// The final cache's own accounting (E6).
    pub memory: CacheMemory,
}

/// Generate through the engine. Returns [`Error::Canceled`] if `cancel` is already set before any
/// inference; a mid-run cancel returns the partial output as [`FinishReason::Cancelled`].
///
/// `drafts` is the proposal width `K`; `0` (or [`NoProposer`]) is the token-at-a-time loop.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative<M: StepModel + ?Sized, P: Proposer + ?Sized>(
    model: &M,
    proposer: &mut P,
    prompt: SpeculativePrompt<'_, M::Cache>,
    config: &GenerationConfig,
    drafts: usize,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn RewindableConstraintMask>,
) -> Result<SpeculativeRun> {
    generate_speculative_with(
        model, proposer, prompt, config, drafts, cancel, on_event, constraint, None, None,
    )
}

/// [`generate_speculative`] with the provider seams: a cooperative caller stop (checked before
/// each step and after each emitted token) and a prefill boundary callback invoked once the prompt
/// is in the cache and the proposer is warmed, before the first token is sampled (it may
/// synchronize the device). No acceptance monitor: the proposer runs to the end
/// ([`generate_speculative_monitored`] is the `auto` entry).
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_with<M: StepModel + ?Sized, P: Proposer + ?Sized>(
    model: &M,
    proposer: &mut P,
    prompt: SpeculativePrompt<'_, M::Cache>,
    config: &GenerationConfig,
    drafts: usize,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn RewindableConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    on_prefill_complete: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<SpeculativeRun> {
    generate_speculative_monitored(
        model,
        proposer,
        prompt,
        config,
        drafts,
        cancel,
        on_event,
        constraint,
        should_stop,
        on_prefill_complete,
        Speculative::Off,
        0,
    )
}

/// Adaptive speculative configuration passed by providers to [`generate_speculative_adaptive`]
/// (SW-F357 / SW-7237).
#[derive(Clone, Debug, Default)]
pub struct AdaptiveEngineConfig {
    /// Resolved candidate pool for `Speculative::Auto`.
    pub adaptive_plan: Option<AutoSpeculativePlan>,
    /// Maximum verify overshoot provisioned in cache / admission (`None`: `drafts`).
    pub provisioned_max_depth: Option<usize>,
    /// Explicit or fallback plain-decode reason when no proposer runs.
    pub plain_reason: Option<String>,
    /// Tokens `auto` decodes plain before it tries its proposer
    /// ([`AdaptiveSpeculativeController::starting_plain`]).
    pub plain_start: u32,
}

/// [`generate_speculative_with`] for a request that asked for `speculative_mode` (sc-24446): under
/// [`Speculative::Auto`] the run is watched by `auto`'s adaptive controller; any other option — an
/// explicit proposer, `off` — is [`generate_speculative_with`].
///
/// ## Demotion (sc-24446)
/// Timed by this thread's [`decode_clock`](core_llm::decode_clock) (the wall clock), the run
/// first takes a short plain probe — [`PLAIN_PROBE_MAX_STEPS`](core_llm::PLAIN_PROBE_MAX_STEPS)
/// steps without a proposal, the proposer caught up on them ([`Proposer::catch_up`]) — then every
/// window of [`ACCEPTANCE_PROBE_VERIFIES`](core_llm::ACCEPTANCE_PROBE_VERIFIES) verify steps
/// decides whether the proposer is paying for itself: on the window's measured gain against the
/// request's own plain-step cost, or — where timing cannot decide — on the static break-even
/// ([`core_llm::demotion_threshold`] against [`PlainDecode::Candle`]). A losing one pauses
/// drafting: the run goes on with the plain probe's steps (`K = 0`, through the same stepper, so a
/// CUDA-graph runner replays them), which still ask for the hidden rows a proposer needs. It hands
/// them to the proposer in pieces of at most [`MAX_MTP_CATCHUP_TOKENS`] tokens (a draft model
/// [`MAX_DRAFT_CATCHUP_TOKENS`]) and before it drafts again, which the controller decides
/// ([`AdaptiveSpeculativeController::observe_plain`], SW-7386). The output is unchanged — a step
/// without drafts is the plain draw — and the record names where the run paused for good, and on
/// what ([`DecodeRecord::speculative_demoted_at`], [`DecodeRecord::speculative_monitor`]), and
/// every pause and return ([`DecodeRecord::adaptive_speculative`]).
///
/// ## Tree verification (feature SW-F328)
/// `tree_rows > 0` (with drafts) asks the proposer for a candidate **tree** of at most that many
/// rows ([`Proposer::propose_tree`]; `None`, the default, is the linear proposal). A one-branch
/// tree takes the linear step. A branching tree is verified in one target forward
/// ([`StepModel::forward_tree`]: the anchor and every candidate, each row attending only its
/// ancestors at the RoPE position of its depth, always eager — a graph runner counts it as an
/// eager `tree_verify` step), walked from the anchor with `core_llm`'s tree rules (greedy, or
/// recursive rejection sampling over each row's children), and the cache keeps only the accepted
/// branch ([`DecodeCache::commit_tree`]; any failure or a cancel after the forward returns it to
/// the step start, [`DecodeCache::abort_tree`]). A model or cache that cannot keep a tree branch
/// ([`StepModel::tree_unsupported`]) verifies linearly and the record names why
/// ([`DecodeRecord::tree_fallback`]); a run under a tree bound reports its passes, rows, accepted
/// candidates and peak tree workspace ([`DecodeRecord::tree_verify`]). An owned cache is sized
/// for the tree's extra rows ([`tree_extra_positions`]).
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_monitored<M: StepModel + ?Sized, P: Proposer + ?Sized>(
    model: &M,
    proposer: &mut P,
    prompt: SpeculativePrompt<'_, M::Cache>,
    config: &GenerationConfig,
    drafts: usize,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn RewindableConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    on_prefill_complete: Option<&mut dyn FnMut() -> Result<()>>,
    speculative_mode: Speculative,
    tree_rows: usize,
) -> Result<SpeculativeRun> {
    generate_speculative_adaptive(
        model,
        proposer,
        prompt,
        config,
        drafts,
        cancel,
        on_event,
        constraint,
        should_stop,
        on_prefill_complete,
        speculative_mode,
        tree_rows,
        AdaptiveEngineConfig::default(),
    )
}

/// [`generate_speculative_monitored`] with full SW-7237 adaptive speculative configuration
/// (candidate pool, provisioned depth ceiling, and plain-decode diagnostic reason).
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_adaptive<M: StepModel + ?Sized, P: Proposer + ?Sized>(
    model: &M,
    proposer: &mut P,
    prompt: SpeculativePrompt<'_, M::Cache>,
    config: &GenerationConfig,
    drafts: usize,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn RewindableConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    on_prefill_complete: Option<&mut dyn FnMut() -> Result<()>>,
    speculative_mode: Speculative,
    tree_rows: usize,
    adaptive: AdaptiveEngineConfig,
) -> Result<SpeculativeRun> {
    generate_speculative_adaptive_with_sampler(
        model,
        proposer,
        prompt,
        config,
        drafts,
        cancel,
        on_event,
        constraint,
        should_stop,
        on_prefill_complete,
        None,
        speculative_mode,
        tree_rows,
        adaptive,
    )
}

/// [`generate_speculative_adaptive`] accepting an optional custom [`TokenSampler`] (such as
/// [`PolicyTraceSampler`]) for token-at-a-time runs (`drafts == 0`, `ProposerKind::None`).
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_adaptive_with_sampler<M: StepModel + ?Sized, P: Proposer + ?Sized>(
    model: &M,
    proposer: &mut P,
    prompt: SpeculativePrompt<'_, M::Cache>,
    config: &GenerationConfig,
    drafts: usize,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn RewindableConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    on_prefill_complete: Option<&mut dyn FnMut() -> Result<()>>,
    sampler: Option<&mut dyn TokenSampler>,
    speculative_mode: Speculative,
    tree_rows: usize,
    adaptive: AdaptiveEngineConfig,
) -> Result<SpeculativeRun> {
    run_engine(
        model,
        proposer,
        prompt,
        config,
        drafts,
        cancel,
        on_event,
        constraint,
        should_stop,
        on_prefill_complete,
        sampler,
        speculative_mode,
        tree_rows,
        adaptive,
    )
}

/// Opt-in policy-sample recording sampler for RL rollout capture (`SW-7298`).
///
/// Installed on the engine's token-at-a-time loop only when `TextLlmRequest::capture_policy_trace`
/// is enabled. Records exact `(sampled_token_id, ln P_processed(sampled_token_id))` from the
/// identical post-constraint / post-penalty / post-temperature / post-top-k / post-top-p
/// distribution used to sample each token (including any sampled terminating EOS/stop token).
#[derive(Clone, Debug)]
pub struct PolicyTraceSampler {
    params: SamplingParams,
    rng: SplitMix64,
    sampled_token_ids: Vec<u32>,
    processed_logprobs: Vec<f32>,
}

impl PolicyTraceSampler {
    /// Build a policy trace sampler from a [`GenerationConfig`], observing the execution seed once.
    pub fn from_config(config: &GenerationConfig) -> Self {
        Self {
            params: config.sampling,
            rng: SplitMix64::new(config.execution_seed()),
            sampled_token_ids: Vec::with_capacity(config.max_new_tokens.min(4096)),
            processed_logprobs: Vec::with_capacity(config.max_new_tokens.min(4096)),
        }
    }

    /// Consume the sampler and return `(sampled_token_ids, processed_logprobs)` in draw order.
    pub fn into_samples(self) -> (Vec<u32>, Vec<f32>) {
        (self.sampled_token_ids, self.processed_logprobs)
    }
}

impl TokenSampler for PolicyTraceSampler {
    fn begin_generation(&mut self, prompt_len: usize, generated_only: bool) -> Result<()> {
        self.params.presence_penalty_prompt_len = prompt_len;
        self.params.presence_penalty_generated_only = generated_only;
        core_llm::token_execution::observe_token_prompt_boundary(prompt_len);
        Ok(())
    }

    fn sample(
        &mut self,
        logits: &Tensor,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<(i32, SamplerPath)> {
        let (tok, logprob) =
            sample_with_processed_logprob(logits, history, &self.params, &mut self.rng, allowed)?;
        self.sampled_token_ids.push(tok as u32);
        self.processed_logprobs.push(logprob);
        Ok((
            tok,
            SamplerPath::Host(core_llm::HostSampleReason::Reference),
        ))
    }
}

/// A caller's own token draw on the engine's sampler seam (epic sc-24432 E8, sc-24446): the
/// draw a pipeline pinned to an upstream reference makes — its own argmax, its own shaped
/// distribution and seeded stream — so moving that pipeline onto the one engine loop
/// ([`generate_with_sampler`]) leaves its tokens unchanged.
pub trait TokenSampler {
    /// Reset the presence-penalty boundary for this request. Custom samplers must opt in.
    fn begin_generation(&mut self, prompt_len: usize, generated_only: bool) -> Result<()> {
        let _ = prompt_len;
        if generated_only {
            return Err(Error::Msg(
                "custom sampler does not support generated-only presence penalty".into(),
            ));
        }
        Ok(())
    }

    /// Draw one token from the logits row of the current position (`[1, vocab]` from a prefill,
    /// `[1, 1, vocab]` from a decode step) given the running `history` (prompt + generated ids)
    /// and an optional constraint mask, and say where the draw ran. The engine records the path
    /// on the run's sampler telemetry, so the record names the draw that actually happened — the
    /// draw itself must therefore not record (the shared [`sample`] records its own path; a
    /// sampler built on the shared primitives draws through the unrecorded ones, such as
    /// [`sample_host`](crate::primitives::sampler::sample_host)).
    fn sample(
        &mut self,
        logits: &Tensor,
        history: &[i32],
        allowed: Option<&[bool]>,
    ) -> Result<(i32, SamplerPath)>;
}

/// The engine's token-at-a-time loop ([`NoProposer`], `K = 0`) drawing every token through
/// `sampler` instead of the shared [`sample`] — the same prefill (or adopted cache), stop,
/// caller-stop, cancel and budget contract as [`generate_speculative_with`], and the same record.
/// Only the draw is the caller's; a speculative run keeps the shared sampler, whose distribution
/// the acceptance test is defined over.
#[allow(clippy::too_many_arguments)]
pub fn generate_with_sampler<M: StepModel + ?Sized>(
    model: &M,
    prompt: SpeculativePrompt<'_, M::Cache>,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn RewindableConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    sampler: &mut dyn TokenSampler,
) -> Result<SpeculativeRun> {
    run_engine(
        model,
        &mut NoProposer,
        prompt,
        config,
        0,
        cancel,
        on_event,
        constraint,
        should_stop,
        None,
        Some(sampler),
        Speculative::Off,
        0,
        AdaptiveEngineConfig::default(),
    )
}

/// One draw: the caller's sampler (its path recorded here), else the shared [`sample`].
fn draw(
    sampler: Option<&mut (dyn TokenSampler + '_)>,
    logits: &Tensor,
    history: &[i32],
    config: &GenerationConfig,
    rng: &mut SplitMix64,
    mask: Option<&[bool]>,
) -> Result<i32> {
    match sampler {
        Some(sampler) => {
            let (token, path) = sampler.sample(logits, history, mask)?;
            note_sampler_path(path);
            Ok(token)
        }
        None => sample(logits, history, &config.sampling, rng, mask),
    }
}

/// The engine body. `sampler` is `Some` only for the token-at-a-time loop
/// ([`generate_with_sampler`] passes [`NoProposer`] and `K = 0`).
#[allow(clippy::too_many_arguments)]
fn run_engine<M: StepModel + ?Sized, P: Proposer + ?Sized>(
    model: &M,
    proposer: &mut P,
    prompt: SpeculativePrompt<'_, M::Cache>,
    config: &GenerationConfig,
    drafts: usize,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    mut constraint: Option<&mut dyn RewindableConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    mut on_prefill_complete: Option<&mut dyn FnMut() -> Result<()>>,
    mut sampler: Option<&mut dyn TokenSampler>,
    speculative_mode: Speculative,
    tree_rows: usize,
    adaptive_cfg: AdaptiveEngineConfig,
) -> Result<SpeculativeRun> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    let _cancel = cancel_scope(cancel);
    if sampler.is_some() && (drafts != 0 || proposer.kind() != ProposerKind::None) {
        return Err(Error::Msg(
            "a caller sampler serves the token-at-a-time loop only".into(),
        ));
    }
    let span = RequestSpan::begin();
    let mut stats = SpeculativeStats::default();
    let mut verify_host_syncs = 0u64;
    let device = model.device();
    if let Some(draft_vocab) = proposer.vocab_size() {
        if draft_vocab != model.vocab_size() {
            return Err(Error::Msg(format!(
                "draft/target vocab mismatch: draft {draft_vocab} vs target {}",
                model.vocab_size()
            )));
        }
    }
    let wants_hidden = proposer.wants_hidden();
    let kind = proposer.kind();
    let width = if kind == ProposerKind::None {
        0
    } else {
        drafts
    };
    let provisioned_width = adaptive_cfg
        .provisioned_max_depth
        .unwrap_or_else(|| {
            if speculative_mode == Speculative::Auto {
                adaptive_cfg
                    .adaptive_plan
                    .as_ref()
                    .map_or(width, |p| p.max_depth() as usize)
                    .max(width)
            } else {
                width
            }
        })
        .max(width);
    let clock = core_llm::decode_clock();
    let plan = adaptive_cfg.adaptive_plan.unwrap_or_else(|| {
        let mut fallback_plan = AutoSpeculativePlan::single(
            kind,
            u32::try_from(width).unwrap_or(u32::MAX),
            u32::try_from(provisioned_width).unwrap_or(u32::MAX),
        );
        if kind == ProposerKind::None {
            if let Some(reason) = adaptive_cfg.plain_reason.clone() {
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
        PlainDecode::Candle,
        clock.is_some(),
        u32::try_from(provisioned_width).unwrap_or(u32::MAX),
        kind,
        u32::try_from(width).unwrap_or(u32::MAX),
        adaptive_cfg.plain_reason,
    );

    // ---- Prefill (or adopt the caller's), warm the proposer. ----
    let mut owned: Option<M::Cache> = None;
    let (cache, logits, mut previous_hidden, mut history, position_delta): (
        &mut M::Cache,
        Tensor,
        Option<Tensor>,
        Vec<i32>,
        i32,
    ) = match prompt {
        SpeculativePrompt::Tokens(prompt_ids) => {
            if prompt_ids.is_empty() {
                return Err(Error::Msg("generate_speculative: empty prompt".into()));
            }
            let capacity = prompt_ids
                .len()
                .saturating_add(config.max_new_tokens)
                .saturating_add(tree_extra_positions(
                    provisioned_width,
                    core_llm::tree_workspace_rows(kind, tree_rows),
                ));
            let cache = owned.insert(model.new_cache_for(capacity, provisioned_width)?);
            // A prompt prefill: no position inside it is ever rolled back to (sc-24446).
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            let out = model.forward_step(
                cache,
                StepRequest::last(prompt_ids)
                    .with_hidden(wants_hidden)
                    .as_prefill(),
            )?;
            stats.forwards += 1;
            stats.prefill_forwards += 1;
            let previous_hidden = last_row(out.hidden.as_ref())?;
            proposer.warm(prompt_ids, out.hidden.as_ref())?;
            (cache, out.logits, previous_hidden, prompt_ids.to_vec(), 0)
        }
        SpeculativePrompt::Prefilled {
            cache,
            logits,
            hidden,
            history: prompt_ids,
            position_delta,
            warm_proposer,
        } => {
            if prompt_ids.is_empty() {
                return Err(Error::Msg("generate_speculative: empty prompt".into()));
            }
            // The caller's prefill: still one of the request's target forwards.
            stats.forwards += 1;
            stats.prefill_forwards += 1;
            let previous_hidden = last_row(hidden.as_ref())?;
            if warm_proposer {
                let _timed = event("drafter reads the prompt", prompt_ids.len());
                proposer.warm(prompt_ids, hidden.as_ref())?;
            }
            (
                cache,
                logits,
                previous_hidden,
                prompt_ids.to_vec(),
                position_delta,
            )
        }
    };
    // Copy per request so a reused config cannot retain the previous prompt boundary.
    // Prefilled multimodal histories already contain expanded image tokens.
    let mut request_config = config.clone();
    request_config.sampling.presence_penalty_prompt_len = history.len();
    let config = &request_config;
    if let Some(sampler) = sampler.as_mut() {
        sampler.begin_generation(
            history.len(),
            config.sampling.presence_penalty_generated_only,
        )?;
    }
    if let Some(boundary) = on_prefill_complete.as_mut() {
        boundary()?;
        core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
    }

    // Tree verification (feature SW-F328): only on a run with a proposer and drafts (a caller
    // sampler runs neither), at most the shared row bound, and only where the model can keep a tree branch on this cache — otherwise the run
    // verifies linearly and the record names why.
    let tree_rows = if drafts == 0 || tree_rows == 0 || kind == ProposerKind::None {
        0
    } else if let Some(why) = model.tree_unsupported(cache) {
        stats.tree_fallback = Some(why);
        0
    } else {
        tree_rows.min(core_llm::MAX_TREE_ROWS as usize)
    };
    controller = controller
        .with_tree_rows(tree_rows as u32)
        .starting_plain(adaptive_cfg.plain_start);
    if tree_rows > 0 {
        stats.tree = Some(TreeVerifyReport {
            max_rows: tree_rows as u32,
            ..TreeVerifyReport::default()
        });
    }
    let mut rng = if sampler.is_some() {
        SplitMix64::new(0)
    } else {
        SplitMix64::new(config.execution_seed())
    };
    let greedy = config.sampling.temperature <= 0.0;
    let plain_greedy = config.sampling.is_plain_greedy();
    let mut generated: Vec<i32> = Vec::new();
    let mut finish = FinishReason::MaxTokens;
    let done = |generated: Vec<i32>,
                finish: FinishReason,
                stats: SpeculativeStats,
                adaptive: AdaptiveSpeculativeReport,
                verify_host_syncs: u64,
                cache: &M::Cache,
                on_event: &mut dyn FnMut(StreamEvent)| {
        on_event(StreamEvent::Done {
            reason: finish,
            generated: generated.len(),
        });
        let path = match kind {
            ProposerKind::None => DecodePath::StepModel,
            ProposerKind::Mtp => DecodePath::Mtp {
                drafts: u32::try_from(drafts).unwrap_or(u32::MAX),
            },
            ProposerKind::PromptLookup => DecodePath::PromptLookup,
            ProposerKind::DraftModel => DecodePath::DraftModel,
            ProposerKind::BlockDraft => DecodePath::BlockDraft,
        };
        let record = DecodeRecord::speculative(path, stats, generated.len(), span.counters())
            .with_kv_cache(cache.kv_kind())
            .with_attn_formulation(model.attn_formulation(cache))
            .with_proposer(kind)
            .with_drafts(if kind == ProposerKind::None {
                0
            } else {
                u32::try_from(drafts).unwrap_or(u32::MAX)
            })
            .with_verify_syncs(verify_host_syncs)
            .with_adaptive_speculative(adaptive)
            .with_span_tallies(&span);
        SpeculativeRun {
            output: GenerationOutput {
                tokens: generated,
                finish_reason: finish,
            },
            record,
            stats,
            memory: cache.memory(),
        }
    };
    if config.max_new_tokens == 0 {
        return Ok(done(
            generated,
            finish,
            stats,
            controller.report(),
            verify_host_syncs,
            cache,
            on_event,
        ));
    }

    // ---- First token: ordinary sampling from the prefill logits (one sync, as every loop). ----
    if clock.is_some() {
        stats.phase_timings = Some(DecodePhaseTimings::default());
    }
    let first_clock = clock.as_ref().map(|c| c.now());
    let timed = event("first token", 1);
    let first = match sampler.as_deref_mut() {
        Some(sampler) => {
            let mask = constraint.as_mut().map(|c| c.allowed());
            draw(Some(sampler), &logits, &history, config, &mut rng, mask)?
        }
        None => draw_packed(
            &logits,
            &history,
            config,
            &mut rng,
            constraint.as_deref_mut(),
        )?,
    };
    #[cfg(all(test, feature = "model-inference-proof"))]
    if crate::glimmer_parity::active() {
        assert!(plain_greedy && sampler.is_none() && constraint.is_none());
        crate::glimmer_parity::initial(cache, &logits, first, &history)?;
    }
    #[cfg(all(test, feature = "model-inference-proof"))]
    crate::glimmer_phases::first_token();
    #[cfg(test)]
    crate::glimmer_witness::decisions(
        &logits,
        &[first],
        &history,
        cache.len() - 1,
        &config.sampling,
        if kind == ProposerKind::BlockDraft {
            "initial_target"
        } else {
            "ordinary"
        },
    );
    drop(timed);
    record_phase_step(
        &mut stats.phase_timings,
        0,
        clock_elapsed_ns(clock.as_deref(), first_clock),
        0,
    );
    if config.stop_tokens.contains(&first) {
        finish = FinishReason::StopToken;
        return Ok(done(
            generated,
            finish,
            stats,
            controller.report(),
            verify_host_syncs,
            cache,
            on_event,
        ));
    }
    if let Some(c) = constraint.as_mut() {
        c.accept(first);
    }
    model.check_collective_error()?;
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
    // plain token-at-a-time steps. Explicit `off` / `{proposer, depth}` run authoritatively.
    let mut lookup_proposer = crate::decode::proposers::NgramProposer::default();
    let mut lookup_cascade_sam = (kind == ProposerKind::BlockDraft
        && controller.lookup_cascade_configured())
    .then(|| core_llm::SuffixAutomaton::from_tokens(&history));
    let mut probed: Vec<(i32, Option<Tensor>)> = Vec::new();
    let mut probe_position = 0i32;
    let demoted = controller.is_demoted();
    let elapsed_ns =
        |start: Option<std::time::Duration>| -> u64 { clock_elapsed_ns(clock.as_deref(), start) };
    'outer: while generated.len() < config.max_new_tokens && finish != FinishReason::Stopped {
        if cancel.is_cancelled() {
            finish = FinishReason::Cancelled;
            break;
        }
        if should_stop.is_some_and(|stop| stop()) {
            finish = FinishReason::Stopped;
            break;
        }
        let step_plan = controller.next_step();
        let probing = step_plan.probing_plain;
        let paused = step_plan.paused;
        let use_lookup = !demoted
            && !probing
            && step_plan.proposer == ProposerKind::PromptLookup
            && kind != ProposerKind::PromptLookup;
        let use_primary =
            !demoted && !probing && step_plan.proposer == kind && kind != ProposerKind::None;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::glimmer_phases::step_start();
        let step_started = clock.as_ref().map(|c| c.now());
        let step_syncs = host_sync_count();
        let step_graphs = graph_tally();
        let mut catchup_ns = 0u64;
        let mut proposal_ns = 0u64;
        let verify_ns;
        let sync_ns;
        let rollback_ns;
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
        // misses. On CUDA with graphs enabled, enforce the graph runner's pad window
        // (`[cascade_k - 3, cascade_k]`) so variable-width lookup hits never thrash cold verify
        // graph captures.
        let cascade_depth = controller
            .lookup_cascade_depth()
            .min(provisioned_width)
            .min(remaining.saturating_sub(1));
        let cascade_k = if tree_rows > 0 {
            cascade_depth.min(tree_rows)
        } else {
            cascade_depth
        };
        let cascade_min_drafts = crate::decode::graph::lookup_cascade_min_drafts(
            cascade_k,
            device.is_cuda() && crate::decode::graph::cuda_graphs_enabled(),
        );
        let cascade_drafts =
            if cascade_k > 0 && !demoted && !forced_jump && (use_primary || probing) {
                lookup_cascade_sam
                    .as_mut()
                    .and_then(|sam| {
                        propose_lookup_cascade(
                            sam,
                            &history,
                            cascade_k,
                            cascade_min_drafts,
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
            catch_up(&mut *proposer, &mut probed, probe_position)?;
            catchup_ns = elapsed_ns(cu_clock);
            proposal_ns = proposal_ns.saturating_add(catchup_ns);
        }
        // A hidden-row route (`Mtp` / `BlockDraft`) asks every step for its rows, whoever proposes,
        // and while drafting is paused too: the proposer may need them later, and the CUDA graphs
        // admission prices (`(1..=K+1, want_hidden=true)`) serve them all.
        let step_want_hidden = wants_hidden && !demoted;
        let base = cache.len();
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
        let cur_ids = input_ids(&[cur], device)?;
        let constraint_checkpoint = constraint.as_ref().map(|c| c.checkpoint());

        // 1. Propose. Lookup cascade fires before the `k == 0` plain-probe early exit so
        //    verbatim prompt-copy spans bypass the initial plain probe at 0 ms draft cost;
        //    deterministic grammar jump-forward (`forced_tokens`) emits a zero-draft-cost linear
        //    chain without invoking the proposer; otherwise a tree run asks for a tree, falling
        //    back to linear when single-branch.
        let (proposal, branching) = if lookup_cascade {
            let prop_clock = clock.as_ref().map(|c| c.now());
            let dists = if greedy {
                Vec::new()
            } else {
                cascade_drafts.iter().map(|&d| vec![(d, 1.0)]).collect()
            };
            let proposed = (
                Proposal {
                    drafts: Some(Drafts::Host(cascade_drafts)),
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
            let dists = if greedy {
                Vec::new()
            } else {
                forced.iter().map(|&d| vec![(d, 1.0)]).collect()
            };
            let proposed = (
                Proposal {
                    drafts: Some(Drafts::Host(forced)),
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
                cur_ids: &cur_ids,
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
            let device_greedy = plain_greedy && constraint.is_none();
            let mut sampler = DraftSampler {
                config,
                rng: &mut rng,
                constraint: constraint.as_deref_mut(),
                device_greedy,
            };
            let prop_clock = clock.as_ref().map(|c| c.now());
            let draft_started = std::time::Instant::now();
            let what = if use_lookup { "lookup" } else { "draft" };
            let _timed = event(what, k);
            if !use_lookup && proposer.wants_shared_kv() {
                proposer.set_shared_kv(model.shared_kv(cache)?)?;
            }
            let tree = if active_tree_rows > 0 {
                if use_lookup {
                    // Only build a branching lookup tree when tree workspace was provisioned and
                    // admitted for the primary route (`kind.builds_trees()`); otherwise fall
                    // through to linear `lookup_proposer.propose` within `k <= provisioned_width`.
                    if kind.builds_trees() {
                        lookup_proposer.propose_tree(&ctx, &mut sampler)?
                    } else {
                        None
                    }
                } else {
                    proposer.propose_tree(&ctx, &mut sampler)?
                }
            } else {
                None
            };
            let proposed = match tree
                .map(|t| t.pruned(k, active_tree_rows, |t| config.stop_tokens.contains(&t)))
            {
                Some(tree) if !tree.is_chain() => (Proposal::default(), Some(tree)),
                Some(chain) => (
                    Proposal {
                        drafts: Some(Drafts::Host(
                            chain.nodes().iter().map(|n| n.token).collect(),
                        )),
                        dists: chain.nodes().iter().map_while(|n| n.dist.clone()).collect(),
                        device_draft_logits: Vec::new(),
                    },
                    None,
                ),
                // A one-branch proposer (MTP, a draft model): its linear proposal is the tree,
                // capped at the row bound as MLX prunes it (`pruned(k, active_tree_rows, …)`), so a pass
                // never verifies more candidate rows than the request allows.
                None if active_tree_rows > 0 => {
                    let capped = ProposeContext {
                        max_drafts: k.min(active_tree_rows),
                        ..ctx
                    };
                    if use_lookup {
                        (lookup_proposer.propose(&capped, &mut sampler)?, None)
                    } else {
                        (proposer.propose(&capped, &mut sampler)?, None)
                    }
                }
                None => {
                    if use_lookup {
                        (lookup_proposer.propose(&ctx, &mut sampler)?, None)
                    } else {
                        (proposer.propose(&ctx, &mut sampler)?, None)
                    }
                }
            };
            proposal_ns = proposal_ns.saturating_add(elapsed_ns(prop_clock));
            // A proposal left on the device was timed only up to its enqueue (SW-7200).
            let on_device = matches!(proposed.0.drafts, Some(Drafts::Device(_)));
            stats
                .draft_time
                .get_or_insert_with(core_llm::DraftTime::default)
                .record(draft_started.elapsed(), !on_device);
            proposed
        };
        if let (Some(c), Some(checkpoint)) = (constraint.as_mut(), constraint_checkpoint) {
            c.rewind(checkpoint);
        }
        let verified_tree_rows = if branching.is_some() {
            1 + branching.as_ref().map_or(0, DraftTree::len)
        } else {
            0
        };
        let (draft_ids, committed, accepted, kept_hidden, num_drafts) = if let Some(tree) =
            branching
        {
            // A branching tree (SW-F328): verify every candidate in one forward, walk the tree,
            // keep only the accepted branch.
            stats.proposed += tree.len();
            if cancel.is_cancelled() {
                // Nothing has been written to the target cache yet.
                finish = FinishReason::Cancelled;
                break;
            }
            let verify = TreeVerify {
                tree: &tree,
                anchor: cur,
                want_hidden: step_want_hidden,
            };
            let ver_clock = clock.as_ref().map(|c| c.now());
            let out = match model.forward_tree(cache, &verify) {
                Ok(out) => out,
                Err(e) => {
                    cache.abort_tree(base)?;
                    return Err(e);
                }
            };
            verify_ns = elapsed_ns(ver_clock);
            stats.forwards += 1;
            stats.verify_steps += 1;
            let workspace = out.mask_bytes.saturating_add(cache.tree_bytes()) as u64;
            if cancel.is_cancelled() {
                // As after a linear verify forward: nothing of this step is committed.
                let abort_clock = clock.as_ref().map(|c| c.now());
                cache.abort_tree(base)?;
                record_phase_step(
                    &mut stats.phase_timings,
                    verify_ns,
                    0,
                    elapsed_ns(abort_clock),
                );
                finish = FinishReason::Cancelled;
                break;
            }
            let sync_clock = clock.as_ref().map(|c| c.now());
            let walk = tree_walk(
                &out.step.logits,
                &tree,
                &history,
                config,
                &mut rng,
                plain_greedy,
                constraint.as_deref_mut(),
            );
            sync_ns = elapsed_ns(sync_clock);
            let rb_clock = clock.as_ref().map(|c| c.now());
            let walk = walk.and_then(|walk| cache.commit_tree(base, &walk.path).map(|()| walk));
            rollback_ns = elapsed_ns(rb_clock);
            let walk = match walk {
                Ok(walk) => walk,
                Err(e) => {
                    cache.abort_tree(base)?;
                    return Err(e);
                }
            };
            if let (Some(c), Some(checkpoint)) = (constraint.as_mut(), constraint_checkpoint) {
                c.rewind(checkpoint);
            }
            let kept_hidden = match out.step.hidden {
                Some(h) => {
                    let rows: Vec<u32> = walk.path.iter().map(|&r| r as u32).collect();
                    let idx = Tensor::from_vec(rows, walk.path.len(), h.device())?;
                    Some(h.index_select(&idx, 1)?)
                }
                None => None,
            };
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
            let draft_ids = committed[..accepted].to_vec();
            (draft_ids, committed, accepted, kept_hidden, tree.len())
        } else {
            let drafted = proposal.drafts.unwrap_or(Drafts::Host(Vec::new()));
            let num_drafts = drafted.len()?;
            stats.proposed += num_drafts;
            if cancel.is_cancelled() {
                // Nothing has been written to the target cache yet.
                finish = FinishReason::Cancelled;
                break;
            }

            // 2. Verify `[cur, drafts…]` with the target's ordinary arithmetic.
            let (on_host, on_device);
            let tokens = match &drafted {
                Drafts::Host(d) => {
                    on_host = [&[cur], d.as_slice()].concat();
                    StepTokens::Host(&on_host)
                }
                Drafts::Device(d) => {
                    on_device = Tensor::cat(&[&cur_ids, d], 1)?;
                    StepTokens::Device(&on_device)
                }
            };
            #[cfg(all(test, feature = "model-inference-proof"))]
            let parity_trial = crate::glimmer_parity::before(model, cache, tokens, &history)?;
            let ver_clock = clock.as_ref().map(|c| c.now());
            let timed = event("step", 1 + num_drafts);
            let verified = model.verify_tokens(
                cache,
                StepRequest {
                    tokens,
                    scope: LogitsScope::All,
                    want_hidden: step_want_hidden,
                    prefill: false,
                    snapshot_at: None,
                    snapshot_points: Vec::new(),
                },
            );
            drop(timed);
            verify_ns = elapsed_ns(ver_clock);
            if let Ok((_, forwards)) = &verified {
                stats.forwards += forwards;
                stats.verify_steps += 1;
            }
            let rb_clock = clock
                .as_ref()
                .filter(|_| cancel.is_cancelled())
                .map(|c| c.now());
            let Some((out, _)) = completed_target_step(verified, cache, base, cancel)? else {
                record_phase_step(&mut stats.phase_timings, verify_ns, 0, elapsed_ns(rb_clock));
                finish = FinishReason::Cancelled;
                break;
            };

            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::glimmer_parity::verified(
                model,
                cache,
                &out.logits,
                parity_trial,
                step_want_hidden,
            )?;

            // 3. Decide, on host, from one transfer. A caller sampler only ever runs without drafts:
            //    its one row is the caller's draw.
            let sync_clock = clock.as_ref().map(|c| c.now());
            let timed = event("wait for the step and choose", 1 + num_drafts);
            #[cfg(all(test, feature = "model-inference-proof"))]
            let phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::Readback);
            let (draft_ids, committed, accepted) = match sampler.as_deref_mut() {
                Some(sampler) => {
                    let n = out.logits.dim(1)?;
                    if n != 1 {
                        return Err(Error::Msg(format!(
                            "verify returned {n} positions for 0 drafts"
                        )));
                    }
                    let mask = constraint.as_mut().map(|c| c.allowed());
                    let token = draw(Some(sampler), &out.logits, &history, config, &mut rng, mask)?;
                    (Vec::new(), vec![token], 0)
                }
                None => decide(
                    &out.logits,
                    &drafted,
                    &proposal.dists,
                    &proposal.device_draft_logits,
                    &history,
                    config,
                    &mut rng,
                    greedy,
                    plain_greedy,
                    model.single_row_target(),
                    constraint.as_deref_mut(),
                )?,
            };
            #[cfg(all(test, feature = "model-inference-proof"))]
            drop(phase);
            drop(timed);
            sync_ns = elapsed_ns(sync_clock);
            if let (Some(c), Some(checkpoint)) = (constraint.as_mut(), constraint_checkpoint) {
                c.rewind(checkpoint);
            }
            #[cfg(test)]
            crate::glimmer_witness::decisions(
                &out.logits,
                &committed,
                &history,
                base,
                &config.sampling,
                if kind == ProposerKind::BlockDraft {
                    "actual_verify"
                } else {
                    "ordinary"
                },
            );
            // Drafts past a stop token were never a proposal (the decision dropped them); the cache
            // still holds all `num_drafts + 1` verify positions, so `accepted < num_drafts` below
            // rolls it back to the kept prefix.
            stats.proposed -= num_drafts - draft_ids.len();

            // 4. Recover the cache to `[cur, accepted…]`: a direct rollback when the cache can, else
            //    back to the step start plus a replay of the kept prefix (a cache without per-token
            //    checkpoints).
            let rb_clock = clock.as_ref().map(|c| c.now());
            let keep_len = 1 + accepted;
            let kept_hidden = if accepted == num_drafts {
                out.hidden
            } else {
                let target = base + keep_len as i32;
                match cache.rollback_to(target) {
                    Ok(()) => {
                        stats.direct_rollbacks += 1;
                        match out.hidden {
                            Some(h) => Some(h.narrow(1, 0, keep_len)?),
                            None => None,
                        }
                    }
                    Err(Error::RollbackUnavailable { .. }) => {
                        cache.rollback_to(base)?;
                        let mut replay = Vec::with_capacity(keep_len);
                        replay.push(cur);
                        replay.extend_from_slice(&draft_ids[..accepted]);
                        let replay = model.verify_tokens(
                            cache,
                            StepRequest::last(&replay).with_hidden(step_want_hidden),
                        );
                        if let Ok((_, forwards)) = &replay {
                            stats.forwards += forwards;
                            stats.replays += forwards;
                        }
                        let Some((replayed, _)) =
                            completed_target_step(replay, cache, base, cancel)?
                        else {
                            finish = FinishReason::Cancelled;
                            break;
                        };
                        replayed.hidden
                    }
                    Err(e) => return Err(e),
                }
            };
            stats.accepted += accepted;
            rollback_ns = elapsed_ns(rb_clock);
            (draft_ids, committed, accepted, kept_hidden, num_drafts)
        };
        if let Some(report) = stats.tree.as_mut() {
            report.passes += 1;
            report.rows_verified += 1 + num_drafts as u64;
            report.max_rows_per_pass = report.max_rows_per_pass.max(1 + num_drafts as u64);
            report.accepted_tokens += accepted as u64;
        }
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
                            Some(h) => Some(h.narrow(1, i, 1)?),
                            None => None,
                        };
                        probed.push((tok, pred));
                    }
                }
                let most = match kind {
                    ProposerKind::DraftModel => MAX_DRAFT_CATCHUP_TOKENS,
                    _ => MAX_MTP_CATCHUP_TOKENS,
                };
                if probed.len() >= most {
                    let cu_clock = clock.as_ref().map(|c| c.now());
                    catch_up(&mut *proposer, &mut probed, probe_position)?;
                    commit_extra_ns = commit_extra_ns.saturating_add(elapsed_ns(cu_clock));
                }
            }
            if !forced_mtp_defer
                && (use_primary
                    || probing
                    || (use_lookup && kind != ProposerKind::Mtp)
                    || (paused && kind == ProposerKind::DraftModel))
            {
                let commit_clock = clock.as_ref().map(|c| c.now());
                let _timed = event("drafter reads the step", 1 + accepted);
                proposer.commit(
                    cur,
                    &draft_ids[..accepted],
                    kept_hidden.as_ref(),
                    position + 1,
                )?;
                #[cfg(test)]
                if kind == ProposerKind::BlockDraft {
                    crate::glimmer_witness::update(|c| {
                        let first = c.cached_ids.len();
                        c.cached_ids.push(cur);
                        c.cached_ids.extend_from_slice(&draft_ids[..accepted]);
                        assert_eq!(base, c.draft_before);
                        assert_eq!(cache.len(), c.last_draft.0);
                        assert_eq!(
                            c.last_draft.1,
                            (cache.len() as usize).min(core_llm::glimmer::SLIDING_WINDOW - 1)
                        );
                        assert_eq!(cache.len() as usize, c.prompt.len() + c.cached_ids.len());
                        if accepted < draft_ids.len() {
                            c.rejected_step = Some(serde_json::json!({
                                "target_before":base,"draft_before":c.draft_before,
                                "target_after":cache.len(),"draft_after":c.last_draft.0,
                                "proposed":draft_ids.len(),"accepted":accepted,
                                "committed_ids":&c.cached_ids[first..]
                            }));
                        }
                    });
                }
                commit_extra_ns = commit_extra_ns.saturating_add(elapsed_ns(commit_clock));
            }
            previous_hidden = last_row(kept_hidden.as_ref())?;
        }
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::glimmer_parity::committed(
            cache,
            &draft_ids,
            &committed,
            accepted,
            kind == ProposerKind::BlockDraft,
        )?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::glimmer_phases::step_end(1 + num_drafts, accepted);
        record_phase_step(
            &mut stats.phase_timings,
            verify_ns,
            sync_ns,
            rollback_ns.saturating_add(commit_extra_ns),
        );
        let step_host_syncs = host_sync_count().wrapping_sub(step_syncs);
        verify_host_syncs += step_host_syncs;
        let total_ns = elapsed_ns(step_started);
        let lookup_peek_len = if controller.is_adaptive()
            && !demoted
            && !probing
            && !controller.lookup_cascade_configured()
            && step_plan.proposer != ProposerKind::PromptLookup
            && controller.can_switch_to(ProposerKind::PromptLookup)
        {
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
        if graph_tally().since(&step_graphs).one_time_work() {
            controller.note_step_untimed();
        }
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
        let mut emitted = 0usize;
        let settle_timed = |cache: &mut M::Cache,
                            emitted: usize,
                            phase_timings: &mut Option<DecodePhaseTimings>|
         -> Result<()> {
            let settle_clock = clock.as_ref().map(|c| c.now());
            let res = settle(cache, base, emitted, accepted);
            record_phase_step(phase_timings, 0, 0, elapsed_ns(settle_clock));
            res
        };
        model.check_collective_error()?;
        for &token in &committed {
            if config.stop_tokens.contains(&token) {
                finish = FinishReason::StopToken;
                settle_timed(cache, emitted, &mut stats.phase_timings)?;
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
            emitted += 1;
            if should_stop.is_some_and(|stop| stop()) {
                finish = FinishReason::Stopped;
                settle_timed(cache, emitted, &mut stats.phase_timings)?;
                break 'outer;
            }
            if cancel.is_cancelled() {
                finish = FinishReason::Cancelled;
                settle_timed(cache, emitted, &mut stats.phase_timings)?;
                break 'outer;
            }
            if generated.len() >= config.max_new_tokens {
                finish = FinishReason::MaxTokens;
                // A proposer that honours `max_drafts` cannot leave accepted positions unemitted
                // here (the width is clamped to the budget); one that over-proposes can.
                settle_timed(cache, emitted, &mut stats.phase_timings)?;
                break 'outer;
            }
        }
        if paused {
            controller.observe_plain(&history, generated.len() as u64);
        }
    }
    stats.monitor = controller.last_monitor_decision();
    // The step that paused drafting can end the run inside its committed tokens.
    stats.demoted_at = controller
        .paused_at()
        .map(|at| (at as usize).min(generated.len()));

    Ok(done(
        generated,
        finish,
        stats,
        controller.report(),
        verify_host_syncs,
        cache,
        on_event,
    ))
}

/// Cancellation during verify or replay ends the stream at the preceding committed step.
fn completed_target_step<T>(
    result: Result<T>,
    cache: &mut impl DecodeCache,
    base: i32,
    cancel: &CancelFlag,
) -> Result<Option<T>> {
    let cancelled = cancel.is_cancelled();
    match result {
        Ok(value) if !cancelled => return Ok(Some(value)),
        Ok(_) => {}
        Err(Error::Canceled) if cancelled => {}
        Err(error) => return Err(error),
    }
    if cache.len() != base {
        cache.rollback_to(base)?;
    }
    Ok(None)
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

/// Hand the proposer the steps the target ran without it, fed from `position`: each token with the
/// hidden row it needs (when the proposer asked for rows). A block draft's are its next context
/// rows ([`Proposer::commit`]); the others replay them ([`Proposer::catch_up`]).
fn catch_up<P: Proposer + ?Sized>(
    proposer: &mut P,
    probed: &mut Vec<(i32, Option<Tensor>)>,
    position: i32,
) -> Result<()> {
    let _timed = event("drafter catches up", probed.len());
    let tokens: Vec<i32> = probed.iter().map(|(token, _)| *token).collect();
    let rows: Option<Vec<&Tensor>> = probed.iter().map(|(_, row)| row.as_ref()).collect();
    let rows = match rows {
        Some(rows) if !rows.is_empty() => Some(Tensor::cat(&rows, 1)?),
        _ => None,
    };
    if proposer.kind() == ProposerKind::BlockDraft {
        proposer.commit(tokens[0], &tokens[1..], rows.as_ref(), position + 1)?;
    } else {
        proposer.catch_up(&tokens, rows.as_ref(), position)?;
    }
    probed.clear();
    Ok(())
}

/// After an early exit inside the commit loop the cache may hold accepted positions whose tokens
/// were never emitted (a stop token, a caller stop or a cancel landed before them). Roll back to
/// the step start — always checkpointed — so the cache never holds a position that is not in the
/// committed history. Past the step start the cache holds `cur` (emitted in the previous step)
/// plus the `accepted` drafts, and this step emitted `emitted` of the committed run, so the cache
/// is ahead of the history exactly when `accepted > emitted`.
fn settle<C: DecodeCache>(cache: &mut C, base: i32, emitted: usize, accepted: usize) -> Result<()> {
    if accepted > emitted {
        cache.rollback_to(base)?;
    }
    Ok(())
}

/// The last sequence row of `[1, n, hidden]`, `[1, 1, hidden]`.
fn last_row(hidden: Option<&Tensor>) -> Result<Option<Tensor>> {
    match hidden {
        Some(h) => {
            let n = h.dim(1)?;
            Ok(Some(h.narrow(1, n - 1, 1)?))
        }
        None => Ok(None),
    }
}

/// One packed-mask draw when no caller `TokenSampler` is present.
fn draw_packed(
    logits: &Tensor,
    history: &[i32],
    config: &GenerationConfig,
    rng: &mut SplitMix64,
    constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Result<i32> {
    if let Some(c) = constraint {
        let vocab = logits.dim(logits.rank().saturating_sub(1))?;
        let (words, cache_id, any) = c.allowed_packed_cached(vocab);
        let packed = PackedMaskSlice {
            words: Cow::Owned(words.into_owned()),
            cache_id,
            any_allowed: any,
        };
        sample_with_packed_mask(logits, history, &config.sampling, rng, Some(packed))
    } else {
        sample(logits, history, &config.sampling, rng, None)
    }
}

struct TreeContextScratch<'a, 'c> {
    stop_tokens: &'a [i32],
    vocab: usize,
    path_tokens: Vec<i32>,
    constraint: Option<&'a mut (dyn RewindableConstraintMask + 'c)>,
    extra_histories: Vec<Vec<i32>>,
    masks: Vec<Option<PackedMaskSlice<'static>>>,
}

impl TreeContextScratch<'_, '_> {
    fn collect(&mut self, row: usize, tree: &DraftTree) {
        self.extra_histories[row] = self.path_tokens.clone();
        self.masks[row] = self.constraint.as_mut().map(|c| {
            let (words, cache_id, any) = c.allowed_packed_cached(self.vocab);
            PackedMaskSlice {
                words: Cow::Owned(words.into_owned()),
                cache_id,
                any_allowed: any,
            }
        });
        for child in tree.children(row) {
            let tok = tree.node(child).token;
            if self.stop_tokens.contains(&tok) {
                continue;
            }
            let cp = self.constraint.as_ref().map(|c| c.checkpoint());
            if let Some(c) = self.constraint.as_mut() {
                c.accept(tok);
            }
            self.path_tokens.push(tok);
            self.collect(child, tree);
            self.path_tokens.pop();
            if let (Some(c), Some(cp)) = (self.constraint.as_mut(), cp) {
                c.rewind(cp);
            }
        }
    }
}

/// The verify decision from one device->host transfer. Returns the drafts as host ids (truncated
/// after the first stop token among them), the committed run (accepted drafts + the bonus /
/// correction token) and the accepted count.
///
/// A step with **no drafts** (the [`NoProposer`] run, or a step whose width the budget clamped to
/// zero) has no decision to make: its one verify row is an ordinary draw through
/// [`sample_with_packed_mask`] — on device (packed bitmask + history kernels on CUDA) or host
/// reference fallback. With drafts, CUDA executes masked/penalized/stochastic verification directly
/// on the device, reading back only `O(K)` scalars (`[accepted, len, committed...]`).
#[allow(clippy::too_many_arguments)]
fn decide(
    logits: &Tensor,
    drafts: &Drafts,
    dists: &[Vec<(i32, f32)>],
    device_draft_logits: &[Tensor],
    history: &[i32],
    config: &GenerationConfig,
    rng: &mut SplitMix64,
    greedy: bool,
    plain_greedy: bool,
    single_row_target: bool,
    mut constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Result<(Vec<i32>, Vec<i32>, usize)> {
    let n = logits.dim(1)?; // 1 + K verify positions
    let vocab = logits.dim(2)?;
    if drafts.is_empty()? {
        if n != 1 {
            return Err(Error::Msg(format!(
                "verify returned {n} positions for 0 drafts"
            )));
        }
        let token = draw_packed(logits, history, config, rng, constraint)?;
        return Ok((Vec::new(), vec![token], 0));
    }
    if plain_greedy && constraint.is_none() {
        // The greedy fast path: argmax on device, one transfer of `[argmax (K+1) ‖ drafts (K)]`.
        let argmax = if single_row_target {
            crate::primitives::sampler::ordinary_target_argmaxes(logits)?
        } else {
            argmax_rows_tensor(logits)?
        }; // [K + 1] u32
        let (target_argmax, draft_ids): (Vec<i32>, Vec<i32>) = match drafts {
            Drafts::Device(d) => {
                let both = Tensor::cat(&[&argmax, &d.flatten_all()?], 0)?;
                crate::primitives::host_sync::note_host_sync();
                let both: Vec<i32> = both
                    .to_vec1::<u32>()?
                    .into_iter()
                    .map(|t| t as i32)
                    .collect();
                let (a, d) = both.split_at(n);
                (a.to_vec(), d.to_vec())
            }
            Drafts::Host(d) => {
                crate::primitives::host_sync::note_host_sync();
                let argmax: Vec<i32> = argmax
                    .to_vec1::<u32>()?
                    .into_iter()
                    .map(|t| t as i32)
                    .collect();
                (argmax, d.clone())
            }
        };
        if target_argmax.len() != draft_ids.len() + 1 {
            return Err(Error::Msg(format!(
                "verify returned {} positions for {} drafts",
                target_argmax.len(),
                draft_ids.len()
            )));
        }
        // Device drafting cannot see a stop token; nothing past the first one is a proposal.
        let mut draft_ids = draft_ids;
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
        // Every committed token is a device argmax (the sampler telemetry's device path).
        for _ in &committed {
            note_sampler_path(SamplerPath::Device);
        }
        return Ok((draft_ids, committed, accepted));
    }

    let mut draft_ids = match drafts {
        Drafts::Host(d) => d.clone(),
        Drafts::Device(d) => {
            crate::primitives::host_sync::note_host_sync();
            d.flatten_all()?
                .to_vec1::<u32>()?
                .into_iter()
                .map(|t| t as i32)
                .collect()
        }
    };
    if n != draft_ids.len() + 1 {
        return Err(Error::Msg(format!(
            "verify returned {n} positions for {} drafts",
            draft_ids.len()
        )));
    }

    if logits.device().is_cuda()
        && sampler_path(
            logits.device(),
            vocab,
            &config.sampling,
            constraint.is_some(),
        ) == SamplerPath::Device
        && vocab <= candle_quant_kernels::SPEC_MAX_VOCAB
    {
        if let Some(stop) = draft_ids
            .iter()
            .position(|t| config.stop_tokens.contains(t))
        {
            draft_ids.truncate(stop + 1);
        }
        let logits_view = if logits.dim(1)? == draft_ids.len() + 1 {
            logits.clone()
        } else {
            logits.narrow(1, 0, draft_ids.len() + 1)?
        };
        let mut masks = Vec::with_capacity(draft_ids.len() + 1);
        if let Some(c) = constraint.as_deref_mut() {
            let mut hit_stop = false;
            for r in 0..=draft_ids.len() {
                if hit_stop {
                    masks.push(None);
                } else {
                    let (words, cache_id, any) = c.allowed_packed_cached(vocab);
                    masks.push(Some(PackedMaskSlice {
                        words: Cow::Owned(words.into_owned()),
                        cache_id,
                        any_allowed: any,
                    }));
                    if let Some(&tok) = draft_ids.get(r) {
                        if config.stop_tokens.contains(&tok) {
                            hit_stop = true;
                        } else {
                            c.accept(tok);
                        }
                    }
                }
            }
        } else {
            masks.resize_with(draft_ids.len() + 1, || None);
        }

        if greedy {
            let extra_slices: Vec<&[i32]> = (0..=draft_ids.len())
                .map(|r| &draft_ids[..r.min(draft_ids.len())])
                .collect();
            let target_argmax = argmax_masked_rows_device(
                &logits_view,
                history,
                &extra_slices,
                &config.sampling,
                &masks,
            )?;
            let (mut committed, accepted) =
                greedy_commit(&target_argmax[..=draft_ids.len()], &draft_ids);
            if let Some(stop) = committed
                .iter()
                .position(|t| config.stop_tokens.contains(t))
            {
                committed.truncate(stop + 1);
            }
            for _ in &committed {
                note_sampler_path(SamplerPath::Device);
            }
            return Ok((draft_ids, committed, accepted));
        }

        let draft_dists: Vec<DeviceDraftDist<'_>> = (0..draft_ids.len())
            .map(|i| {
                if let Some(dl) = device_draft_logits.get(i) {
                    DeviceDraftDist::DeviceLogits(dl)
                } else if let Some(d) = dists.get(i) {
                    if d.is_empty() || (d.len() == 1 && d[0].0 == draft_ids[i]) {
                        DeviceDraftDist::PointMass
                    } else if d.len() <= 64 {
                        DeviceDraftDist::Sparse(d)
                    } else {
                        DeviceDraftDist::DenseHost(d)
                    }
                } else {
                    DeviceDraftDist::PointMass
                }
            })
            .collect();
        let (committed, accepted) = verify_linear_device(
            &logits_view,
            &draft_ids,
            &draft_dists,
            history,
            &config.sampling,
            &config.stop_tokens,
            rng,
            &masks,
        )?;
        for _ in &committed {
            note_sampler_path(SamplerPath::Device);
        }
        return Ok((draft_ids, committed, accepted));
    }

    // Host fallback (CPU, Reference, DegenerateTemperature, or unavailable CUDA kernels).
    let rows = logits_rows_host(logits)?;
    if rows.len() != draft_ids.len() + 1 {
        return Err(Error::Msg(format!(
            "verify returned {} positions for {} drafts",
            rows.len(),
            draft_ids.len()
        )));
    }
    let mut rows = rows.into_iter();
    let mut committed = Vec::with_capacity(draft_ids.len() + 1);
    let mut accepted = 0usize;
    let mut running = history.to_vec();
    for (i, &draft) in draft_ids.iter().enumerate() {
        let row = rows.next().expect("one row per draft");
        let mask = constraint.as_mut().map(|c| c.allowed());
        let outcome = if greedy {
            let target = sample_row_host(row, &running, &config.sampling, rng, mask);
            if target == draft {
                Acceptance::Accepted(draft)
            } else {
                Acceptance::Rejected(target)
            }
        } else {
            // The acceptance test is a host draw over the host row: recorded as one.
            note_sampler_path(SamplerPath::Host(host_row_reason(
                &config.sampling,
                mask.is_some(),
            )));
            let target = acceptance_target_host(row, &running, &config.sampling, mask);
            let q = dists.get(i).cloned().unwrap_or_else(|| vec![(draft, 1.0)]);
            accept_token(&target, &q, draft, rng.next_f32(), rng.next_f32())
        };
        let token = outcome.token();
        committed.push(token);
        if outcome.is_accepted() {
            accepted += 1;
        }
        if config.stop_tokens.contains(&token) {
            return Ok((draft_ids, committed, accepted));
        }
        if let Some(c) = constraint.as_mut() {
            c.accept(token);
        }
        running.push(token);
        if !outcome.is_accepted() {
            return Ok((draft_ids, committed, accepted));
        }
    }
    // Every draft accepted: the bonus from the position past the last draft — the host reference
    // draw over the host row (recorded; a row nothing survives the shaping of commits its argmax).
    let row = rows.next().expect("the bonus row");
    let mask = constraint.as_mut().map(|c| c.allowed());
    let bonus = sample_row_host(row, &running, &config.sampling, rng, mask);
    committed.push(bonus);
    Ok((draft_ids, committed, accepted))
}

/// Positions a tree verify writes past a linear verify of `drafts` drafts (feature SW-F328): the
/// tree's `1 + tree_rows` rows against the linear step's `1 + drafts`, at most
/// [`core_llm::MAX_TREE_ROWS`] rows and `0` without drafts (no tree runs). A caller that sizes a
/// request's cache adds them to its capacity, beside the `drafts` overshoot
/// ([`StepModel::new_cache_for`]); admission prices them.
pub fn tree_extra_positions(drafts: usize, tree_rows: usize) -> usize {
    if drafts == 0 {
        return 0;
    }
    tree_rows
        .min(core_llm::MAX_TREE_ROWS as usize)
        .saturating_sub(drafts)
}

/// The tree decision over every row's logits `[1, rows, vocab]` (feature SW-F328), walked from
/// the anchor with `core_llm`'s rules: for a plain greedy run the per-row device argmax in one
/// transfer; with penalties, a constraint or temperature every row in one copy, each visited row
/// shaped on the host with the running history and constraint of its branch — the greedy target,
/// or recursive rejection sampling over the row's children against its distribution. The
/// constraint is advanced along the accepted branch (the caller rewinds it).
#[allow(clippy::too_many_arguments)]
fn tree_walk(
    logits: &Tensor,
    tree: &DraftTree,
    history: &[i32],
    config: &GenerationConfig,
    rng: &mut SplitMix64,
    plain_greedy: bool,
    mut constraint: Option<&mut (dyn RewindableConstraintMask + '_)>,
) -> Result<TreeWalk> {
    let n = logits.dim(1)?;
    if n != tree.rows() {
        return Err(Error::Msg(format!(
            "tree verify returned {n} positions for {} rows",
            tree.rows()
        )));
    }
    let is_stop = |t: i32| config.stop_tokens.contains(&t);
    if plain_greedy && constraint.is_none() {
        let argmax = argmax_rows_tensor(logits)?;
        crate::primitives::host_sync::note_host_sync();
        let argmax: Vec<i32> = argmax
            .to_vec1::<u32>()?
            .into_iter()
            .map(|t| t as i32)
            .collect();
        let walk = walk_tree(tree, is_stop, |row, children| {
            Ok::<_, Error>(greedy_tree_step(tree, children, argmax[row]))
        })?;
        // Every committed token is a device argmax (the sampler telemetry's device path).
        for _ in &walk.committed {
            note_sampler_path(SamplerPath::Device);
        }
        return Ok(walk);
    }
    let vocab = logits.dim(2)?;
    if logits.device().is_cuda()
        && n <= candle_quant_kernels::SPEC_MAX_TREE_ROWS
        && sampler_path(
            logits.device(),
            vocab,
            &config.sampling,
            constraint.is_some(),
        ) == SamplerPath::Device
        && vocab <= candle_quant_kernels::SPEC_MAX_VOCAB
    {
        let mut ctx = TreeContextScratch {
            stop_tokens: &config.stop_tokens,
            vocab,
            path_tokens: Vec::new(),
            constraint,
            extra_histories: vec![Vec::new(); n],
            masks: vec![None; n],
        };
        ctx.collect(0, tree);
        let extra_histories = ctx.extra_histories;
        let masks = ctx.masks;
        let _constraint = ctx.constraint;
        let walk = if config.sampling.temperature <= 0.0 {
            let extra_slices: Vec<&[i32]> = extra_histories.iter().map(Vec::as_slice).collect();
            let target_argmax = argmax_masked_rows_device(
                logits,
                history,
                &extra_slices,
                &config.sampling,
                &masks,
            )?;
            walk_tree(tree, is_stop, |row, children| {
                Ok::<_, Error>(greedy_tree_step(tree, children, target_argmax[row]))
            })?
        } else {
            verify_tree_device(
                logits,
                tree,
                &extra_histories,
                history,
                &config.sampling,
                &config.stop_tokens,
                rng,
                &masks,
            )?
        };
        for _ in &walk.committed {
            note_sampler_path(SamplerPath::Device);
        }
        return Ok(walk);
    }
    let rows = logits_rows_host(logits)?;
    let greedy = config.sampling.temperature <= 0.0;
    let mut running = history.to_vec();
    walk_tree(tree, is_stop, |row, children| -> Result<TreeStep> {
        let mask = constraint.as_mut().map(|c| c.allowed());
        let step = if greedy {
            let target = sample_row_host(rows[row].clone(), &running, &config.sampling, rng, mask);
            greedy_tree_step(tree, children, target)
        } else {
            // The acceptance walk over a host row: recorded as one host draw.
            note_sampler_path(SamplerPath::Host(host_row_reason(
                &config.sampling,
                mask.is_some(),
            )));
            let p = acceptance_target_host(rows[row].clone(), &running, &config.sampling, mask);
            sampled_tree_step(tree, &p, children, &mut || rng.next_f32())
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

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;

    use candle_core::{Device, Tensor};
    use core_llm::speculative::sample_weighted;
    use serde_json::json;

    use super::*;
    use crate::decode::proposers::{DraftModelProposer, MtpProposer, NgramProposer};
    use crate::decode::step::{generate_step, StepOutput};
    use crate::decode::stream::generate_with;
    use crate::models::qwen35::tests::{text_model, text_model_with_layers, text_model_with_mtp};
    use crate::models::{Qwen35Config, Qwen35Model, Qwen35Mtp};
    use crate::primitives::decode_cache::CacheMemory;
    use crate::primitives::sampler::SamplingParams;
    use crate::primitives::Weights;

    fn greedy(max_new_tokens: usize) -> GenerationConfig {
        GenerationConfig {
            max_new_tokens,
            sampling: SamplingParams::default(),
            seed: Some(0),
            stop_tokens: Vec::new(),
        }
    }

    fn stochastic(max_new_tokens: usize) -> GenerationConfig {
        let mut config = greedy(max_new_tokens);
        config.sampling.temperature = 0.8;
        config.sampling.top_p = 0.9;
        config.sampling.top_k = 6;
        config
    }

    fn run<M: StepModel, P: Proposer>(
        model: &M,
        proposer: &mut P,
        prompt: &[i32],
        config: &GenerationConfig,
        drafts: usize,
    ) -> SpeculativeRun {
        generate_speculative(
            model,
            proposer,
            SpeculativePrompt::Tokens(prompt),
            config,
            drafts,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap()
    }

    fn step_tokens(model: &Qwen35Model, prompt: &[i32], config: &GenerationConfig) -> Vec<i32> {
        generate_step(model, prompt, config, &CancelFlag::new(), &mut |_| {}, None)
            .unwrap()
            .0
            .tokens
    }

    const PROMPT: [i32; 6] = [3, 7, 11, 2, 7, 11];

    // ---- Parity: every proposer, every K, equals the token-at-a-time driver and the reference ----

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn mtp_engine_is_token_identical_to_the_step_driver_for_k_1_to_5() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(24);
        let expected = step_tokens(&model, &PROMPT, &config);
        let reference = generate_with(
            &model,
            &PROMPT,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap()
        .tokens;
        assert_eq!(expected, reference);
        assert_eq!(expected.len(), 24);
        let mut any_rejection = false;
        for k in 1..=5usize {
            let mut proposer = MtpProposer::new(&mtp);
            let run = run(&model, &mut proposer, &PROMPT, &config, k);
            assert_eq!(run.output.tokens, expected, "MTP K={k} diverged");
            assert_eq!(run.output.finish_reason, FinishReason::MaxTokens);
            assert_eq!(run.record.path, DecodePath::Mtp { drafts: k as u32 });
            assert_eq!(run.record.proposer, ProposerKind::Mtp);
            assert!(run.stats.verify_steps > 0);
            assert!(run.stats.proposed > 0);
            any_rejection |= run.stats.accepted < run.stats.proposed;
            // Forwards: the prefill plus exactly one verify per step — every partial rejection is
            // a direct rollback into the per-token checkpoint ring (S3), never a replay.
            assert_eq!(run.stats.forwards, 1 + run.stats.verify_steps, "K={k}");
            assert_eq!(run.stats.replays, 0, "K={k}");
            assert_eq!(
                run.record.target_forwards_per_verify_step(),
                Some(1.0),
                "K={k}"
            );
            // The greedy fast path: exactly one host sync per verify step (AC2), plus the one
            // first-token sample outside the steps.
            assert_eq!(run.record.host_syncs_per_verify_step(), Some(1.0), "K={k}");
            assert_eq!(
                run.record.host_syncs,
                1 + run.stats.verify_steps as u64,
                "K={k}: the first-token sample plus one per verify step"
            );
            assert_eq!(run.record.generated_tokens, 24);
        }
        assert!(any_rejection, "the fixture must reject some drafts");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::mtp_engine_is_token_identical_to_the_step_driver_for_k_1_to_5");
    }

    // ---- The pre-engine `qwen_mtp` loop's contract, carried over ----
    //
    // Before that loop was deleted, a transient test ran it beside the engine on the pattern
    // fixture for K = 1..5, greedy and stochastic (seed 0): tokens, proposed, accepted and
    // forwards were identical in every case (the stochastic runs also pin the RNG consumption
    // order). Its degenerate fixtures and their pinned counters stay here as the regression.

    fn tensor(map: &mut HashMap<String, Tensor>, key: &str, data: Vec<f32>, dims: &[usize]) {
        map.insert(
            key.to_string(),
            Tensor::from_vec(data, dims.to_vec(), &Device::Cpu).unwrap(),
        );
    }

    fn zero(map: &mut HashMap<String, Tensor>, key: &str, dims: &[usize]) {
        tensor(map, key, vec![0.0; dims.iter().product()], dims);
    }

    /// The pre-engine loop's degenerate fixture: every token embeds to one direction and the
    /// shared head picks token 1; `aligned_predictor` makes the MTP head agree (all accepted) or
    /// zero-projects (all rejected).
    fn degenerate_fixture(aligned_predictor: bool) -> (Qwen35Model, Qwen35Mtp) {
        let cfg = Qwen35Config::from_json(&json!({
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "intermediate_size": 12,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "vocab_size": 6,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 64,
                "tie_word_embeddings": false,
                "full_attention_interval": 1,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 1,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4,
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": false
            }
        }))
        .unwrap();
        let (h, v, inter, nh, nkv, hd) = (8usize, 6usize, 12usize, 2usize, 1usize, 4usize);
        let mut map = HashMap::new();

        // Every token embeds to the same direction. With zero decoder projections, the target
        // residual path preserves that direction; the shared LM head therefore chooses token 1.
        let mut embeddings = vec![0.0f32; v * h];
        for row in embeddings.chunks_exact_mut(h) {
            row[0] = 1.0;
        }
        tensor(
            &mut map,
            "model.language_model.embed_tokens.weight",
            embeddings,
            &[v, h],
        );
        zero(&mut map, "model.language_model.norm.weight", &[h]);
        let mut lm_head = vec![0.0f32; v * h];
        lm_head[h] = 2.0; // token 1
        tensor(&mut map, "lm_head.weight", lm_head, &[v, h]);

        let lp = |suffix: &str| format!("model.language_model.layers.0.{suffix}");
        zero(&mut map, &lp("input_layernorm.weight"), &[h]);
        zero(&mut map, &lp("post_attention_layernorm.weight"), &[h]);
        zero(&mut map, &lp("self_attn.q_proj.weight"), &[nh * hd * 2, h]);
        zero(&mut map, &lp("self_attn.k_proj.weight"), &[nkv * hd, h]);
        zero(&mut map, &lp("self_attn.v_proj.weight"), &[nkv * hd, h]);
        zero(&mut map, &lp("self_attn.o_proj.weight"), &[h, nh * hd]);
        zero(&mut map, &lp("self_attn.q_norm.weight"), &[hd]);
        zero(&mut map, &lp("self_attn.k_norm.weight"), &[hd]);
        zero(&mut map, &lp("mlp.gate_proj.weight"), &[inter, h]);
        zero(&mut map, &lp("mlp.up_proj.weight"), &[inter, h]);
        zero(&mut map, &lp("mlp.down_proj.weight"), &[h, inter]);

        zero(&mut map, "mtp.pre_fc_norm_embedding.weight", &[h]);
        zero(&mut map, "mtp.pre_fc_norm_hidden.weight", &[h]);
        zero(&mut map, "mtp.norm.weight", &[h]);
        let mut fc = vec![0.0f32; h * h * 2];
        if aligned_predictor {
            for i in 0..h {
                fc[i * (2 * h) + i] = 1.0;
            }
        }
        tensor(&mut map, "mtp.fc.weight", fc, &[h, 2 * h]);
        let mp = |suffix: &str| format!("mtp.layers.0.{suffix}");
        zero(&mut map, &mp("input_layernorm.weight"), &[h]);
        zero(&mut map, &mp("post_attention_layernorm.weight"), &[h]);
        zero(&mut map, &mp("self_attn.q_proj.weight"), &[nh * hd * 2, h]);
        zero(&mut map, &mp("self_attn.k_proj.weight"), &[nkv * hd, h]);
        zero(&mut map, &mp("self_attn.v_proj.weight"), &[nkv * hd, h]);
        zero(&mut map, &mp("self_attn.o_proj.weight"), &[h, nh * hd]);
        zero(&mut map, &mp("self_attn.q_norm.weight"), &[hd]);
        zero(&mut map, &mp("self_attn.k_norm.weight"), &[hd]);
        zero(&mut map, &mp("mlp.gate_proj.weight"), &[inter, h]);
        zero(&mut map, &mp("mlp.up_proj.weight"), &[inter, h]);
        zero(&mut map, &mp("mlp.down_proj.weight"), &[h, inter]);

        let weights = Weights::from_map(map, Device::Cpu);
        assert!(Qwen35Mtp::complete_in(&weights, &cfg));
        let target = Qwen35Model::from_weights(&weights, "model.language_model", cfg).unwrap();
        let mtp = Qwen35Mtp::from_weights_with(&weights, &target, None).unwrap();
        (target, mtp)
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn degenerate_fixtures_reproduce_the_pre_engine_loop_counters() {
        let config = GenerationConfig {
            max_new_tokens: 7,
            sampling: Default::default(),
            seed: Some(7),
            stop_tokens: Vec::new(),
        };
        // Every draft rejected: the old loop reported proposed 12 / accepted 0 / forwards 12.
        let (target, mtp) = degenerate_fixture(false);
        let baseline = generate_with(
            &target,
            &[2, 3],
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        let mut proposer = MtpProposer::new(&mtp);
        let rejected = run(&target, &mut proposer, &[2, 3], &config, 3);
        assert_eq!(rejected.output.tokens, baseline.tokens);
        assert_eq!(rejected.output.tokens, vec![1; 7]);
        assert_eq!(rejected.stats.proposed, 12);
        assert_eq!(rejected.stats.accepted, 0);
        assert_eq!(
            rejected.stats.forwards, 7,
            "prefill + 6 verifies, no replays: every rejection is a direct rollback"
        );
        assert_eq!(rejected.stats.verify_steps, 6);
        assert_eq!(
            (rejected.stats.direct_rollbacks, rejected.stats.replays),
            (5, 0),
            "5 rejected steps recovered directly (the last step has no draft budget)"
        );
        // Every draft accepted: proposed 4 / accepted 4 / forwards 3.
        let (target, mtp) = degenerate_fixture(true);
        let mut proposer = MtpProposer::new(&mtp);
        let accepted = run(&target, &mut proposer, &[2, 3], &config, 3);
        assert_eq!(accepted.output.tokens, vec![1; 7]);
        assert_eq!(accepted.stats.proposed, 4);
        assert_eq!(accepted.stats.accepted, 4);
        assert_eq!(accepted.stats.forwards, 3);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::degenerate_fixtures_reproduce_the_pre_engine_loop_counters");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prompt_last_logits_and_predictor_warmup_match_full_projection() {
        let (target, mtp) = degenerate_fixture(true);
        let prompt = [2, 3, 4];
        let ids = input_ids(&prompt, target.device()).unwrap();
        let mut full_cache = target.new_cache();
        let (full_logits, full_hidden) = target
            .forward_with_hidden(&ids, &mut full_cache, 0)
            .unwrap();
        let mut prefill_cache = target.new_cache();
        let (last_logits, prefill_hidden) = target
            .prefill_with_hidden(&ids, &mut prefill_cache, 0)
            .unwrap();
        assert_eq!(
            last_logits.dims(),
            &[1, target.config().vocab_size as usize]
        );
        assert_eq!(prefill_hidden.dims(), full_hidden.dims());
        let row = |t: &Tensor, i: usize| -> Vec<f32> {
            t.narrow(1, i, 1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        assert_eq!(
            last_logits.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            row(&full_logits, prompt.len() - 1)
        );
        assert_eq!(
            prefill_hidden
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            full_hidden.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        let previous = full_hidden.narrow(1, 0, prompt.len() - 1).unwrap();
        let mut full_mtp_cache = mtp.new_cache();
        let (full_mtp_logits, _) = mtp
            .forward_sequence(&prompt[1..], &previous, 1, &mut full_mtp_cache)
            .unwrap();
        let mut warm_mtp_cache = mtp.new_cache();
        mtp.warm_sequence(&prompt[1..], &previous, 1, &mut warm_mtp_cache)
            .unwrap();
        assert_eq!(full_mtp_logits.dims(), &[1, prompt.len() - 1, 6]);
        let last_hidden = full_hidden.narrow(1, prompt.len() - 1, 1).unwrap();
        let (full_next, _) = mtp
            .step(1, &last_hidden, 0, prompt.len() as i32, &mut full_mtp_cache)
            .unwrap();
        let (warm_next, _) = mtp
            .step(1, &last_hidden, 0, prompt.len() as i32, &mut warm_mtp_cache)
            .unwrap();
        assert_eq!(
            full_next.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            warm_next.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        // A device-id draft step equals the host-id one.
        let ids = input_ids(&[1], target.device()).unwrap();
        let mut c = mtp.new_cache();
        mtp.warm_sequence(&prompt[1..], &previous, 1, &mut c)
            .unwrap();
        let (via_ids, _) = mtp
            .step_ids(&ids, &last_hidden, 0, prompt.len() as i32, &mut c)
            .unwrap();
        assert_eq!(
            via_ids.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            warm_next.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::prompt_last_logits_and_predictor_warmup_match_full_projection");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn equal_embedding_multimodal_prefill_matches_the_text_engine_run() {
        // The provider's multimodal MTP path: a caller prefill from (here: plain token) embeddings
        // under interleaved M-RoPE with all three position rows equal, the predictor warmed from
        // the same fused rows, the engine continuing from the prefilled cache — token- and
        // counter-identical to the text prompt path.
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(16);
        let mut proposer = MtpProposer::new(&mtp);
        let text = run(&model, &mut proposer, &PROMPT, &config, 3);

        let mut cache = model
            .new_cache_for(PROMPT.len() + config.max_new_tokens, 3)
            .unwrap();
        let embeds = model
            .embed_input_ids(&input_ids(&PROMPT, model.device()).unwrap())
            .unwrap();
        let positions: Vec<i32> = (0..PROMPT.len() as i32).collect();
        let rows = [
            positions.as_slice(),
            positions.as_slice(),
            positions.as_slice(),
        ];
        let (logits, hidden) = model
            .prefill_from_embeds_deepstack_with_hidden(
                &embeds,
                rows,
                &mut cache,
                &vec![false; PROMPT.len()],
                &[],
            )
            .unwrap();
        cache.set_rope_delta(0);
        let mut proposer = MtpProposer::new(&mtp);
        proposer.warm_multimodal(&embeds, &hidden, rows).unwrap();
        let multimodal = generate_speculative(
            &model,
            &mut proposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: Some(hidden),
                history: &PROMPT,
                position_delta: 0,
                warm_proposer: false,
            },
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(multimodal.output.tokens, text.output.tokens);
        // The caller's prefill is the run's prefill forward: fwd/verify is measured net of it on
        // the Prefilled arm exactly as on the Tokens arm.
        assert_eq!(
            multimodal.record.target_forwards_per_verify_step(),
            Some(1.0)
        );
        assert_eq!(untimed(&multimodal.stats), untimed(&text.stats));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::equal_embedding_multimodal_prefill_matches_the_text_engine_run");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn ngram_engine_is_token_identical_to_the_step_driver() {
        let (_cfg, model) = text_model();
        let config = greedy(24);
        let expected = step_tokens(&model, &PROMPT, &config);
        for k in [1usize, 3, 5] {
            let mut proposer = NgramProposer { max_ngram: 3 };
            let run = run(&model, &mut proposer, &PROMPT, &config, k);
            assert_eq!(run.output.tokens, expected, "n-gram K={k} diverged");
            assert_eq!(run.record.path, DecodePath::PromptLookup);
            assert_eq!(run.record.proposer, ProposerKind::PromptLookup);
            assert_eq!(run.record.host_syncs_per_verify_step(), Some(1.0));
            assert!(run.stats.proposed > 0, "the repetitive prompt must draft");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::ngram_engine_is_token_identical_to_the_step_driver");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn draft_model_engine_is_token_identical_to_the_step_driver() {
        let (_cfg, model) = text_model();
        let config = greedy(20);
        // Six layers of the same pattern weights: a draft that agrees with the target often
        // but not always (measured 13 / 16 at K = 3).
        let (_cfg, draft_target) = text_model_with_layers(6);
        let expected = step_tokens(&model, &PROMPT, &config);
        // The draft is the same decoder (every draft accepted) and a decoder that differs (a
        // mix of accepted and rejected drafts) — both must land on the target's tokens.
        let mut other_accepted = 0usize;
        let mut other_rejected = 0usize;
        for (name, draft) in [("same", &model), ("other", &draft_target)] {
            for k in [1usize, 2, 4] {
                let capacity = PROMPT.len() + config.max_new_tokens;
                let mut proposer = DraftModelProposer::new(draft, capacity, k);
                let run = run(&model, &mut proposer, &PROMPT, &config, k);
                assert_eq!(run.output.tokens, expected, "draft={name} K={k} diverged");
                assert_eq!(run.record.path, DecodePath::DraftModel);
                assert_eq!(run.record.proposer, ProposerKind::DraftModel);
                assert_eq!(run.record.host_syncs_per_verify_step(), Some(1.0));
                assert!(proposer.draft_forwards > run.stats.verify_steps as u64);
                if name == "same" {
                    assert_eq!(run.stats.accepted, run.stats.proposed);
                } else {
                    other_accepted += run.stats.accepted;
                    other_rejected += run.stats.proposed - run.stats.accepted;
                }
            }
        }
        assert!(
            other_accepted > 0 && other_rejected > 0,
            "{other_accepted}/{other_rejected}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::draft_model_engine_is_token_identical_to_the_step_driver");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn no_proposer_is_the_step_driver_and_reports_proposer_none() {
        // `generate_step` is this engine with no proposer (sc-24140): one loop, one record
        // convention — the prefill in `prefill_forwards`, every later forward a verify step.
        let (_cfg, model) = text_model();
        let config = greedy(12);
        let (expected, record) = generate_step(
            &model,
            &PROMPT,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        let reference = generate_with(
            &model,
            &PROMPT,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(expected.tokens, reference.tokens);
        let run = run(&model, &mut NoProposer, &PROMPT, &config, 3);
        assert_eq!(run.output.tokens, expected.tokens);
        assert_eq!(run.record.proposer, ProposerKind::None);
        assert_eq!(run.record.proposer.label(), "none");
        assert_eq!(run.record.path, DecodePath::StepModel);
        assert_eq!(run.record.proposed_tokens, 0);
        let untimed = |record: &DecodeRecord| {
            let mut record = record.clone();
            record.phase_timings = None;
            record.adaptive_speculative.as_mut().unwrap().cost = None;
            record
        };
        assert_eq!(
            untimed(&run.record),
            untimed(&record),
            "generate_step's record is the engine's, field for field"
        );
        assert_eq!(
            (
                record.target_forwards,
                record.prefill_forwards,
                record.verify_steps
            ),
            (12, 1, 11)
        );
        assert_eq!(record.host_syncs, 12, "one sync per token");
        assert_eq!(run.record.host_syncs_per_verify_step(), Some(1.0));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::no_proposer_is_the_step_driver_and_reports_proposer_none");
    }

    // ---- A caller sampler draws every token of the one loop (E8, sc-24446) ----

    /// Draws the shared host reference (the unrecorded `sample_host`, which is what `sample` runs on
    /// a CPU device) from its own seeded stream — or, with `fixed`, always that id — and records
    /// each draw's history length.
    struct Recording {
        params: SamplingParams,
        rng: SplitMix64,
        fixed: Option<i32>,
        histories: Vec<usize>,
    }

    impl TokenSampler for Recording {
        fn sample(
            &mut self,
            logits: &Tensor,
            history: &[i32],
            allowed: Option<&[bool]>,
        ) -> Result<(i32, SamplerPath)> {
            self.histories.push(history.len());
            let token = match self.fixed {
                Some(id) => id,
                None => crate::primitives::sampler::sample_host(
                    logits,
                    history,
                    &self.params,
                    &mut self.rng,
                    allowed,
                )?,
            };
            Ok((
                token,
                SamplerPath::Host(core_llm::HostSampleReason::Reference),
            ))
        }
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_caller_sampler_draws_every_token_of_the_token_at_a_time_loop() {
        let (_cfg, model) = text_model();
        let with = |config: &GenerationConfig, sampler: &mut Recording| {
            generate_with_sampler(
                &model,
                SpeculativePrompt::Tokens(&PROMPT),
                config,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                sampler,
            )
            .unwrap()
        };
        for config in [greedy(10), stochastic(10)] {
            let expected = run(&model, &mut NoProposer, &PROMPT, &config, 0);
            let mut sampler = Recording {
                params: config.sampling,
                rng: SplitMix64::new(config.seed.unwrap()),
                fixed: None,
                histories: Vec::new(),
            };
            let got = with(&config, &mut sampler);
            // The same draw on the same stream is the same run; every draw saw the running
            // prompt + generated history, and the record names the caller's path.
            assert_eq!(got.output.tokens, expected.output.tokens);
            let want: Vec<usize> = (0..10).map(|i| PROMPT.len() + i).collect();
            assert_eq!(sampler.histories, want);
            assert_eq!(
                got.record.sampler.path,
                Some(SamplerPath::Host(core_llm::HostSampleReason::Reference))
            );
            assert_eq!(got.record.sampler.host_draws, 10);
            assert_eq!(got.record.sampler.device_draws, 0);
            assert_eq!(got.record.proposer, ProposerKind::None);
        }
        // The caller's draw, not the shared sampler's, decides each token and the stop.
        let mut config = greedy(10);
        let mut fixed = Recording {
            params: config.sampling,
            rng: SplitMix64::new(0),
            fixed: Some(5),
            histories: Vec::new(),
        };
        assert_eq!(with(&config, &mut fixed).output.tokens, vec![5; 10]);
        config.stop_tokens = vec![5];
        fixed.histories.clear();
        let stopped = with(&config, &mut fixed);
        assert_eq!(stopped.output.tokens, Vec::<i32>::new());
        assert_eq!(stopped.output.finish_reason, FinishReason::StopToken);
        assert_eq!(fixed.histories, vec![PROMPT.len()]);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_caller_sampler_draws_every_token_of_the_token_at_a_time_loop");
    }

    // ---- Every host decision is recorded; a degenerate row commits its argmax (sc-24140) ----

    #[test]
    fn stochastic_host_decisions_are_recorded_and_a_degenerate_row_commits_its_argmax() {
        use crate::primitives::host_sync::sampler_counters;

        let vocab = 6usize;
        let config = GenerationConfig {
            max_new_tokens: 4,
            sampling: SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                ..Default::default()
            },
            seed: Some(0),
            stop_tokens: Vec::new(),
        };
        // One point-mass draft `2`, verified over `rows` (the draft's row, then the bonus row).
        let decide_rows = |rows: Vec<Vec<f32>>| {
            let n = rows.len();
            let logits = Tensor::from_vec(rows.concat(), (1, n, vocab), &Device::Cpu).unwrap();
            let before = sampler_counters();
            let (_, committed, accepted) = decide(
                &logits,
                &Drafts::Host(vec![2]),
                &[vec![(2, 1.0)]],
                &[],
                &[],
                &config,
                &mut SplitMix64::new(3),
                false,
                false,
                false,
                None,
            )
            .unwrap();
            let after = sampler_counters();
            (
                committed,
                accepted,
                after.host_draws - before.host_draws,
                after.device_draws - before.device_draws,
            )
        };
        let certain = |t: usize| {
            let mut row = vec![f32::NEG_INFINITY; vocab];
            row[t] = 0.0;
            row
        };
        let inf_at = |t: usize| {
            let mut row = vec![0.0f32; vocab];
            row[t] = f32::INFINITY;
            row
        };
        // The draft accepted, an ordinary bonus row: two host decisions (the acceptance test and
        // the bonus draw), both recorded.
        assert_eq!(
            decide_rows(vec![certain(2), certain(4)]),
            (vec![2, 4], 1, 2, 0)
        );
        // A bonus row nothing survives the shaping of (a `+inf` at id 3): its argmax, not id 0.
        assert_eq!(
            decide_rows(vec![certain(2), inf_at(3)]),
            (vec![2, 3], 1, 2, 0)
        );
        // A degenerate acceptance row: the target is the point mass on its argmax, so the draft is
        // rejected for id 3 — never committed as a fallback the row did not choose.
        assert_eq!(decide_rows(vec![inf_at(3), certain(4)]), (vec![3], 0, 1, 0));
    }

    // ---- One host sync per verify step on the host-shaped paths too ----

    struct Audit(Vec<bool>, Vec<i32>);
    impl ConstraintMask for Audit {
        fn allowed(&mut self) -> &[bool] {
            &self.0
        }
        fn accept(&mut self, t: i32) {
            self.1.push(t);
        }
    }
    impl RewindableConstraintMask for Audit {
        fn checkpoint(&self) -> usize {
            self.1.len()
        }
        fn rewind(&mut self, c: usize) {
            self.1.truncate(c);
        }
    }

    // AC2's `1.00` is the plain-greedy figure. With penalties or a constraint the drafts are
    // sampled on the host — one whole-vocab transfer per draft — and the verify decision pulls
    // the K + 1 rows in one copy: `K + 1` syncs per verify step (the old loop's figure on every
    // path); stochastic runs add a shaped-distribution copy per draft (`2K + 1`, pinned in
    // `stochastic_runs_are_seed_deterministic_and_bounded`).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn penalized_and_constrained_verify_steps_cost_one_sync_per_draft_plus_one() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let mut config = greedy(16);
        config.sampling.repetition_penalty = 1.3;
        config.sampling.repetition_context = 8;
        let expected = step_tokens(&model, &PROMPT, &config);
        let mut proposer = MtpProposer::new(&mtp);
        let run = run(&model, &mut proposer, &PROMPT, &config, 3);
        assert_eq!(run.output.tokens, expected);
        // Penalized greedy: the drafts are sampled on the host (one whole-vocab transfer each)
        // and the verify decision pulls all K + 1 rows in one copy.
        let draft_syncs = run.stats.proposed as u64;
        assert_eq!(
            run.record.verify_host_syncs,
            run.stats.verify_steps as u64 + draft_syncs
        );
        assert!(
            run.record.host_syncs_per_verify_step().unwrap() > 1.0,
            "the host-shaped path is not the 1.00 figure"
        );

        // A constraint: the mask is applied on host rows, still one transfer per verify.
        let config = greedy(16);
        let mut audit = Audit(vec![true; 50], Vec::new());
        let expected = generate_step(
            &model,
            &PROMPT,
            &config,
            &CancelFlag::new(),
            &mut |_| {},
            Some(&mut audit),
        )
        .unwrap()
        .0
        .tokens;
        let mut audit = Audit(vec![true; 50], Vec::new());
        let mut proposer = MtpProposer::new(&mtp);
        let run = generate_speculative(
            &model,
            &mut proposer,
            SpeculativePrompt::Tokens(&PROMPT),
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            Some(&mut audit),
        )
        .unwrap();
        assert_eq!(run.output.tokens, expected);
        assert_eq!(
            audit.1, run.output.tokens,
            "only emitted tokens advance the constraint"
        );
        assert_eq!(
            run.record.verify_host_syncs,
            run.stats.verify_steps as u64 + run.stats.proposed as u64
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::penalized_and_constrained_verify_steps_cost_one_sync_per_draft_plus_one");
    }

    // ---- Rollback: direct when the cache can, replay otherwise ----

    /// A decoder whose argmax at position `p` is `(p + 1) % vocab` (all positions), with a cache
    /// that can roll back to any position — the shape of a softmax-only decoder with per-token
    /// rollback (or the S3 hybrid cache). `step_start_only` makes it refuse interior positions
    /// like the S1 hybrid cache did, to exercise the engine's replay fallback.
    struct Ramp {
        vocab: usize,
        forwards: Cell<u64>,
        step_start_only: bool,
    }
    struct RampCache {
        len: i32,
        step_start: i32,
        step_start_only: bool,
    }
    impl DecodeCache for RampCache {
        fn len(&self) -> i32 {
            self.len
        }
        fn rollback_to(&mut self, n: i32) -> Result<()> {
            assert!(n >= 0 && n <= self.len);
            if self.step_start_only && n != self.step_start && n != self.len && n != 0 {
                return Err(Error::RollbackUnavailable {
                    n,
                    have: vec![self.step_start],
                });
            }
            self.len = n;
            Ok(())
        }
        fn reset(&mut self) {
            self.len = 0;
            self.step_start = 0;
        }
        fn memory(&self) -> CacheMemory {
            CacheMemory::default()
        }
    }
    impl StepModel for Ramp {
        type Cache = RampCache;
        fn new_cache(&self) -> RampCache {
            RampCache {
                len: 0,
                step_start: 0,
                step_start_only: self.step_start_only,
            }
        }
        fn device(&self) -> &Device {
            static CPU: Device = Device::Cpu;
            &CPU
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn forward_step(
            &self,
            cache: &mut RampCache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            self.forwards.set(self.forwards.get() + 1);
            let n = request.len()?;
            let start = cache.len as usize;
            cache.step_start = cache.len;
            cache.len += n as i32;
            let mut rows = vec![0f32; n * self.vocab];
            for (i, row) in rows.chunks_exact_mut(self.vocab).enumerate() {
                row[(start + i + 1) % self.vocab] = 10.0;
            }
            let all = Tensor::from_vec(rows, (1, n, self.vocab), &Device::Cpu)?;
            let logits = match request.scope {
                LogitsScope::All => all,
                LogitsScope::Last => all.narrow(1, n - 1, 1)?.reshape((1, self.vocab))?,
            };
            Ok(StepOutput {
                logits,
                hidden: None,
            })
        }
    }

    #[test]
    fn generated_only_presence_resets_actual_prefill_boundary_per_request() {
        let model = Ramp {
            vocab: 8,
            forwards: Cell::new(0),
            step_start_only: false,
        };
        let mut config = greedy(6);
        config.sampling.presence_penalty = 20.0;
        config.sampling.presence_penalty_generated_only = true;
        // Deliberately stale: the engine must replace this on its local config, never mutate ours.
        config.sampling.presence_penalty_prompt_len = 999;
        for prompt in [&[3, 1, 2][..], &[1][..], &[3, 1, 2][..]] {
            let expected = run(&model, &mut NoProposer, prompt, &config, 0);
            assert_eq!(expected.output.tokens[0], prompt.len() as i32);
            let speculative = run(&model, &mut NgramProposer::default(), prompt, &config, 3);
            assert_eq!(speculative.output.tokens, expected.output.tokens);
            // The multimodal route adopts an already-expanded prompt history, not a guessed
            // text-token count or RoPE/cache position. Its first draw must use that boundary too.
            let mut cache = model.new_cache();
            let prefill = model
                .forward_step(&mut cache, StepRequest::last(prompt).as_prefill())
                .unwrap();
            let adopted = generate_speculative(
                &model,
                &mut NoProposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits: prefill.logits,
                    hidden: None,
                    history: prompt,
                    position_delta: 0,
                    warm_proposer: false,
                },
                &config,
                0,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            assert_eq!(adopted.output.tokens, expected.output.tokens);
            let mut legacy = config.clone();
            legacy.sampling.presence_penalty_generated_only = false;
            let legacy = run(&model, &mut NoProposer, prompt, &legacy, 0);
            assert_ne!(legacy.output.tokens[0], expected.output.tokens[0]);
            assert_eq!(config.sampling.presence_penalty_prompt_len, 999);
        }
    }

    /// A [`Ramp`] that also returns hidden rows `[1, n, 1]`, each holding its own position — so a
    /// proposer can check which positions' rows it was handed.
    struct PositionRows(Ramp);
    impl StepModel for PositionRows {
        type Cache = RampCache;
        fn new_cache(&self) -> RampCache {
            self.0.new_cache()
        }
        fn device(&self) -> &Device {
            self.0.device()
        }
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn forward_step(
            &self,
            cache: &mut RampCache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            let (start, n, want) = (cache.len, request.len()?, request.want_hidden);
            let mut out = self.0.forward_step(cache, request)?;
            if want {
                let rows: Vec<f32> = (0..n).map(|i| (start + i as i32) as f32).collect();
                out.hidden = Some(Tensor::from_vec(rows, (1, n, 1), &Device::Cpu)?);
            }
            Ok(out)
        }
    }

    /// A proposer keeping a block draft's context (SW-7197): the target rows of every position,
    /// appended under [`BlockDraftProposer`](crate::decode::BlockDraftProposer)'s own continuity
    /// rule ([`context_continuation`](crate::decode::block_draft::context_continuation)) from the
    /// warm-up and each commit, and checked to end at the anchor at every proposal. It proposes
    /// [`Ramp`]'s own continuation, or a wrong one for the proposals in `wrong`.
    struct ContextRows {
        vocab: i32,
        positions: Vec<i32>,
        proposals: usize,
        wrong: std::ops::Range<usize>,
    }

    impl ContextRows {
        fn append(&mut self, rows: &Tensor, first: i32) -> Result<()> {
            let next = self.positions.last().map_or(first, |&p| p + 1);
            let rows: Vec<f32> = rows.flatten_all()?.to_vec1()?;
            let skip = crate::decode::block_draft::context_continuation(next, first, rows.len())?;
            for (i, &row) in rows.iter().enumerate().skip(skip) {
                assert_eq!(row as i32, first + i as i32, "the row of its own position");
                self.positions.push(row as i32);
            }
            Ok(())
        }
    }

    impl Proposer for ContextRows {
        fn kind(&self) -> ProposerKind {
            ProposerKind::BlockDraft
        }
        fn wants_hidden(&self) -> bool {
            true
        }
        fn warm(&mut self, prompt: &[i32], hidden: Option<&Tensor>) -> Result<()> {
            let hidden = hidden.expect("tapped prompt rows");
            self.append(hidden, (prompt.len() - hidden.dim(1)?) as i32)
        }
        fn propose(
            &mut self,
            ctx: &ProposeContext<'_>,
            _: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            assert_eq!(
                self.positions.last().map(|p| p + 1),
                Some(ctx.position),
                "the context ends at the anchor"
            );
            let off = i32::from(self.wrong.contains(&self.proposals));
            self.proposals += 1;
            let drafts = (1..=ctx.max_drafts as i32)
                .map(|i| (ctx.position + i + off) % self.vocab)
                .collect();
            Ok(Proposal {
                drafts: Some(Drafts::Host(drafts)),
                dists: Vec::new(),
                ..Proposal::default()
            })
        }
        fn commit(
            &mut self,
            _: i32,
            _: &[i32],
            rows: Option<&Tensor>,
            position: i32,
        ) -> Result<()> {
            self.append(rows.expect("a committed step's rows"), position - 1)
        }
        fn catch_up(&mut self, _: &[i32], _: Option<&Tensor>, _: i32) -> Result<()> {
            panic!("a block draft holds every committed step already")
        }
    }

    /// PR #1485 review 3: under `auto` on a timed clock the engine runs a plain probe before the
    /// first proposal, and commits every probe step — with its row — to the proposer. A block
    /// draft's context is therefore current when the first proposal comes, and the engine replays
    /// nothing on top. While drafting is paused (SW-7386) the engine commits the plain steps in
    /// pieces, and the context is current again at each try.
    #[test]
    fn a_block_draft_context_holds_every_position_once() {
        let model = PositionRows(Ramp {
            vocab: 16,
            forwards: Cell::new(0),
            step_start_only: false,
        });
        for (budget, ratio, wrong) in [
            (core_llm::PLAIN_PROBE_MAX_STEPS as usize + 12, 1.0, 0..0),
            (400, 1.5, 0..32),
        ] {
            let config = greedy(budget);
            let expected = run(&model, &mut NoProposer, &PROMPT, &config, 0)
                .output
                .tokens;
            let mut proposer = ContextRows {
                vocab: 16,
                positions: Vec::new(),
                proposals: 0,
                wrong: wrong.clone(),
            };
            let run = timed_run(&model, &mut proposer, &config, 3, ratio);
            assert_eq!(run.output.tokens, expected);
            assert!(proposer.proposals > wrong.end, "proposals past the probe");
            assert_eq!(run.record.speculative_demoted_at, None);
            let paused = run
                .record
                .adaptive_speculative
                .as_ref()
                .is_some_and(|a| a.events.iter().any(|e| e.to_proposer == ProposerKind::None));
            assert_eq!(paused, !wrong.is_empty());
            // Every committed position's row, once and in order: the prompt's, then each step's.
            let fed = (PROMPT.len() + run.output.tokens.len() - 1) as i32;
            assert_eq!(proposer.positions, (0..fed).collect::<Vec<_>>());
        }
    }

    /// A [`Ramp`] whose every forward records one fused primitive leaf and one NVFP4 decode-GEMV
    /// call, as a real decoder's forward records its primitives.
    struct Tallied(Ramp);
    impl StepModel for Tallied {
        type Cache = RampCache;
        fn new_cache(&self) -> RampCache {
            self.0.new_cache()
        }
        fn device(&self) -> &Device {
            StepModel::device(&self.0)
        }
        fn vocab_size(&self) -> usize {
            self.0.vocab
        }
        fn forward_step(
            &self,
            cache: &mut RampCache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            crate::primitives::fused::note_fused();
            crate::primitives::nvfp4_path::note_gemv();
            self.0.forward_step(cache, request)
        }
    }

    #[test]
    fn the_engine_record_carries_every_span_tally() {
        // sc-24140: the engine's record carries every per-thread tally its span measured — the
        // fused primitives, the CUDA-graph runner's steps and the NVFP4 projection paths — so a
        // consumer of `run.record` (the bench, LLaVA, StarVector) sees what ran without patching.
        let _graphs = crate::decode::graph::cuda_graphs_policy_guard(Some(true));
        let model = Tallied(Ramp {
            vocab: 7,
            forwards: Cell::new(0),
            step_start_only: false,
        });
        let runner = crate::decode::GraphRunner::new(&model);
        let run = run(&runner, &mut NoProposer, &[0, 1], &greedy(5), 0);
        let forwards = run.record.target_forwards;
        assert_eq!(forwards, 5);
        assert_eq!(run.record.fused_primitives.fused, forwards);
        assert_eq!(run.record.nvfp4_projections.gemv, forwards);
        assert_eq!(
            run.record.cuda_graphs.eager,
            forwards,
            "every step went through the runner, eager here: {}",
            run.record.cuda_graphs.describe()
        );
    }

    /// Proposes fixed wrong drafts every step so every verify rejects at the first draft.
    struct Wrong(Vec<i32>);
    impl Proposer for Wrong {
        fn kind(&self) -> ProposerKind {
            ProposerKind::DraftModel
        }
        fn warm(&mut self, _: &[i32], _: Option<&Tensor>) -> Result<()> {
            Ok(())
        }
        fn propose(
            &mut self,
            ctx: &ProposeContext<'_>,
            _: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            Ok(Proposal {
                drafts: Some(Drafts::Host(
                    self.0.iter().copied().take(ctx.max_drafts).collect(),
                )),
                dists: Vec::new(),
                ..Proposal::default()
            })
        }
        fn commit(&mut self, _: i32, _: &[i32], _: Option<&Tensor>, _: i32) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_cache_with_per_position_rollback_never_replays_and_a_step_start_cache_replays_once() {
        let model = Ramp {
            vocab: 7,
            forwards: Cell::new(0),
            step_start_only: false,
        };
        let config = greedy(10);
        // Prompt of 2 (positions 0, 1) -> the ramp continues 2, 3, 4, 5, 6, 0, 1, ...; the n-gram
        // proposer over the periodic history proposes exactly that, so everything is accepted.
        let mut ngram = NgramProposer { max_ngram: 2 };
        let run_ngram = run(&model, &mut ngram, &[0, 1], &config, 3);
        assert_eq!(run_ngram.output.tokens, vec![2, 3, 4, 5, 6, 0, 1, 2, 3, 4]);
        assert!(run_ngram.stats.accepted > 0);
        assert_eq!(run_ngram.stats.accepted, run_ngram.stats.proposed);
        assert_eq!(run_ngram.stats.forwards, 1 + run_ngram.stats.verify_steps);
        assert_eq!(
            (run_ngram.stats.direct_rollbacks, run_ngram.stats.replays),
            (0, 0),
            "full acceptance needs no recovery at all"
        );
        assert_eq!(run_ngram.record.replay_forwards, 0);
        // Every step rejects at the first draft: the direct rollback to `start + 1` succeeds, so
        // no replay forward is issued and the output is still the ramp.
        let before = model.forwards.get();
        let mut wrong = Wrong(vec![99, 99, 99]);
        let run_wrong = run(&model, &mut wrong, &[0, 1], &config, 3);
        assert_eq!(run_wrong.output.tokens, vec![2, 3, 4, 5, 6, 0, 1, 2, 3, 4]);
        assert_eq!(run_wrong.stats.accepted, 0);
        assert_eq!(run_wrong.stats.forwards, 1 + run_wrong.stats.verify_steps);
        assert_eq!(
            run_wrong.stats.replays, 0,
            "a direct rollback never replays"
        );
        assert_eq!(run_wrong.record.replay_forwards, 0);
        assert_eq!(
            model.forwards.get() - before,
            run_wrong.stats.forwards as u64
        );
        assert_eq!(run_wrong.stats.replays, 0);
        assert_eq!(
            run_wrong.stats.direct_rollbacks,
            run_wrong.stats.verify_steps - 1,
            "every rejected step (the last has no draft budget) was a direct rollback"
        );
        assert_eq!(
            run_wrong.record.direct_rollbacks,
            run_wrong.stats.direct_rollbacks as u64
        );

        // A cache that checkpoints step starts only (the S1 hybrid cache): the same rejection
        // costs one replay forward, and the record says so.
        let step_start = Ramp {
            vocab: 7,
            forwards: Cell::new(0),
            step_start_only: true,
        };
        let mut wrong = Wrong(vec![99, 99, 99]);
        let run_replay = run(&step_start, &mut wrong, &[0, 1], &config, 3);
        assert_eq!(run_replay.output.tokens, vec![2, 3, 4, 5, 6, 0, 1, 2, 3, 4]);
        assert_eq!(run_replay.stats.accepted, 0);
        assert_eq!(
            run_replay.stats.forwards,
            1 + run_replay.stats.verify_steps + run_replay.stats.replays
        );
        assert_eq!(run_replay.stats.replays, run_replay.stats.verify_steps - 1);
        assert_eq!(run_replay.stats.direct_rollbacks, 0);
        assert_eq!(
            run_replay.record.replay_forwards,
            run_replay.stats.replays as u64
        );
        assert_eq!(
            run_replay.record.target_forwards_per_verify_step(),
            Some(
                1.0 + (run_replay.stats.verify_steps - 1) as f64
                    / run_replay.stats.verify_steps as f64
            )
        );

        // The Qwen3.5 cache's per-token checkpoint ring (S3): the same forced rejections are all
        // direct rollbacks — one target forward per verify step, zero replays — for every K.
        let (_cfg, qwen) = text_model();
        let expected = step_tokens(&qwen, &PROMPT, &config);
        for k in 1..=5usize {
            let mut wrong = Wrong(vec![49; k]);
            let run_qwen = run(&qwen, &mut wrong, &PROMPT, &config, k);
            assert_eq!(run_qwen.output.tokens, expected, "K={k}");
            assert_eq!(run_qwen.stats.accepted, 0);
            assert_eq!(run_qwen.stats.verify_steps, 9);
            assert_eq!(
                run_qwen.stats.forwards,
                1 + 9,
                "K={k}: the prefill plus one forward per verify step, no replays"
            );
            // The last step has no draft budget left (k = 0), so it cannot reject: 8 rollbacks.
            assert_eq!(
                (run_qwen.stats.direct_rollbacks, run_qwen.stats.replays),
                (8, 0),
                "K={k}"
            );
            assert_eq!(run_qwen.record.target_forwards_per_verify_step(), Some(1.0));
            assert_eq!(run_qwen.record.replay_forwards, 0);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_cache_with_per_position_rollback_never_replays_and_a_step_start_cache_replays_once");
    }

    /// sc-24446 (defect A): the engine's own prompt prefill is a prefill — on the hybrid it takes
    /// no per-token Gated DeltaNet step and writes one ring slot per linear layer whatever the
    /// draft depth — so a long prompt's greedy run is the same with and without drafts.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_engine_prefill_rings_only_the_final_state_at_every_draft_depth() {
        use crate::primitives::gated_delta::counters;
        let (cfg, qwen) = text_model();
        let linear = (0..cfg.num_layers).filter(|&i| cfg.is_linear(i)).count();
        let prompt: Vec<i32> = (0..100).map(|i| (i * 7 % 49) + 1).collect();
        let mut first = Vec::new();
        for k in [0usize, 3, 7] {
            let (run_k, steps, writes) = counters::counting(|| {
                run(&qwen, &mut NgramProposer::default(), &prompt, &greedy(1), k)
            });
            assert_eq!(run_k.stats.forwards, 1, "K={k}: the prefill alone");
            assert_eq!((steps, writes), (0, linear), "K={k}");
            first.push(run_k.output.tokens);
        }
        assert!(first.windows(2).all(|w| w[0] == w[1]));
        let plain = run(&qwen, &mut NoProposer, &prompt, &greedy(12), 0)
            .output
            .tokens;
        let lookup = run(
            &qwen,
            &mut NgramProposer::default(),
            &prompt,
            &greedy(12),
            4,
        )
        .output
        .tokens;
        assert_eq!(lookup, plain);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_engine_prefill_rings_only_the_final_state_at_every_draft_depth");
    }

    /// Proposes the ramp continuation after `cur`, `len` drafts wide **regardless of
    /// `max_drafts`** — a misbehaving proposer whose accepted run can outlive the budget.
    struct Over {
        vocab: i32,
        len: usize,
    }
    impl Proposer for Over {
        fn kind(&self) -> ProposerKind {
            ProposerKind::DraftModel
        }
        fn warm(&mut self, _: &[i32], _: Option<&Tensor>) -> Result<()> {
            Ok(())
        }
        fn propose(
            &mut self,
            ctx: &ProposeContext<'_>,
            _: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            Ok(Proposal {
                drafts: Some(Drafts::Host(
                    (1..=self.len as i32)
                        .map(|i| (ctx.cur + i) % self.vocab)
                        .collect(),
                )),
                dists: Vec::new(),
                ..Proposal::default()
            })
        }
        fn commit(&mut self, _: i32, _: &[i32], _: Option<&Tensor>, _: i32) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn max_tokens_exit_settles_the_cache_when_an_accepted_run_outlives_the_budget() {
        // Budget 4, width 3: the first token leaves 3, so the step's width is clamped to 2 — but
        // the proposer answers with 5 drafts, all accepted (6 positions written). The budget is
        // reached after 3 of them: the exit must roll the cache back so it holds no position the
        // committed history does not (the same contract as the stop / cancel exits).
        let model = Ramp {
            vocab: 7,
            forwards: Cell::new(0),
            step_start_only: false,
        };
        let config = greedy(4);
        let prompt = [0, 1];
        let mut cache = model
            .new_cache_for(prompt.len() + config.max_new_tokens, 3)
            .unwrap();
        let out = model
            .forward_step(&mut cache, StepRequest::last(&prompt))
            .unwrap();
        let mut over = Over { vocab: 7, len: 5 };
        let run = generate_speculative(
            &model,
            &mut over,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits: out.logits,
                hidden: None,
                history: &prompt,
                position_delta: 0,
                warm_proposer: false,
            },
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(run.output.tokens, vec![2, 3, 4, 5]);
        assert_eq!(run.output.finish_reason, FinishReason::MaxTokens);
        assert_eq!(run.stats.proposed, 5);
        assert_eq!(run.stats.accepted, 5);
        assert!(
            cache.len() as usize <= prompt.len() + run.output.tokens.len(),
            "cache {} holds positions past the {} committed",
            cache.len(),
            prompt.len() + run.output.tokens.len()
        );
    }

    #[test]
    fn device_greedy_drafts_stop_counting_at_an_accepted_stop_token() {
        // A draft model on the plain-greedy path drafts on the device and cannot see a stop
        // token: it proposes [3, 4, 5] after 2 with 4 the stop token. The decision must truncate
        // the run at the stop token — 5 is neither proposed nor accepted, although the target
        // would have accepted it — and the run ends at the stop with the drafts before it.
        let model = Ramp {
            vocab: 7,
            forwards: Cell::new(0),
            step_start_only: false,
        };
        let mut config = greedy(10);
        config.stop_tokens = vec![4];
        let prompt = [0, 1];
        let mut proposer = DraftModelProposer::new(&model, prompt.len() + config.max_new_tokens, 3);
        let run = run(&model, &mut proposer, &prompt, &config, 3);
        assert_eq!(run.output.tokens, vec![2, 3]);
        assert_eq!(run.output.finish_reason, FinishReason::StopToken);
        assert_eq!(run.record.proposer, ProposerKind::DraftModel);
        // Drafts up to and including the stop token: 3 and 4.
        assert_eq!(
            run.stats.proposed, 2,
            "the draft past the stop token is not a proposal"
        );
        assert_eq!(
            run.stats.accepted, 2,
            "accepted must not exceed the drafts up to the stop token"
        );
        assert_eq!(run.stats.verify_steps, 1);
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_stochastic_draft_model_hands_over_its_own_q_per_draft() {
        // sc-24436 E1: each stochastic draft's `q` is the draft model's own shaped distribution
        // at its position — the sampler's candidates over a fresh draft prefill of everything
        // before it — so the exact rejection rule compares the target's `p` with the draft's `q`.
        let (_cfg, draft) = text_model_with_layers(6);
        let config = stochastic(20);
        let mut proposer = DraftModelProposer::new(&draft, PROMPT.len() + 24, 4);
        proposer.warm(&PROMPT, None).unwrap();
        let mut history = PROMPT.to_vec();
        history.push(5);
        let cur_ids = input_ids(&[5], &Device::Cpu).unwrap();
        let ctx = ProposeContext {
            cur: 5,
            cur_ids: &cur_ids,
            history: &history,
            previous_hidden: None,
            position: PROMPT.len() as i32,
            max_drafts: 4,
            budget_drafts: 4,
            max_rows: 4,
        };
        let mut rng = SplitMix64::new(11);
        let mut sampler = DraftSampler {
            config: &config,
            rng: &mut rng,
            constraint: None,
            device_greedy: false,
        };
        let proposal = proposer.propose(&ctx, &mut sampler).unwrap();
        let Some(Drafts::Host(drafts)) = proposal.drafts else {
            panic!("a stochastic draft samples on the host");
        };
        assert_eq!(drafts.len(), 4);
        assert_eq!(proposal.dists.len(), 4, "one q per draft");
        let norm = |d: &[(i32, f32)]| {
            let total: f32 = d.iter().map(|&(_, w)| w).sum();
            let mut d: Vec<(i32, f32)> = d.iter().map(|&(t, w)| (t, w / total)).collect();
            d.sort_by_key(|&(t, _)| t);
            d
        };
        for (i, q) in proposal.dists.iter().enumerate() {
            let mut before = history.clone();
            before.extend_from_slice(&drafts[..i]);
            let mut cache = draft.new_cache_for(before.len() + 1, 1).unwrap();
            let logits = draft
                .forward_step(&mut cache, StepRequest::last(&before))
                .unwrap()
                .logits;
            let want = norm(&shaped_candidates(&logits, &before, &config.sampling, None).unwrap());
            let got = norm(q);
            assert_eq!(
                got.iter().map(|&(t, _)| t).collect::<Vec<_>>(),
                want.iter().map(|&(t, _)| t).collect::<Vec<_>>(),
                "draft {i}: q names {got:?}, the draft's distribution {want:?}"
            );
            for (&(t, a), &(_, b)) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-4, "draft {i}: token {t}: {a} vs {b}");
            }
        }
        assert!(
            proposal.dists.iter().any(|q| q.len() > 1),
            "a stochastic draft is not a point mass: {:?}",
            proposal.dists
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_stochastic_draft_model_hands_over_its_own_q_per_draft");
    }

    #[test]
    fn host_sampled_drafts_end_at_an_accepted_stop_token() {
        // sc-24436: on the host path (a penalty, a temperature) the draft model stops drafting at
        // a stop token without feeding it, so its cache holds one position fewer than the
        // accepted run; when the target accepts the drafts through that stop the commit keeps
        // what was fed rather than rolling past the cache — the request ends at its stop, whether
        // the draft cache truncates or only restores its step start.
        let mut penalized = greedy(10);
        penalized.sampling.presence_penalty = 0.01;
        let mut cold = greedy(10);
        cold.sampling.temperature = 0.01;
        for (name, mut config) in [("penalized", penalized), ("stochastic", cold)] {
            config.stop_tokens = vec![4];
            for step_start_only in [false, true] {
                let model = Ramp {
                    vocab: 7,
                    forwards: Cell::new(0),
                    step_start_only,
                };
                let prompt = [0, 1];
                let mut proposer =
                    DraftModelProposer::new(&model, prompt.len() + config.max_new_tokens, 3);
                let run = run(&model, &mut proposer, &prompt, &config, 3);
                let label = format!("{name} step_start_only={step_start_only}");
                assert_eq!(run.output.tokens, vec![2, 3], "{label}");
                assert_eq!(run.output.finish_reason, FinishReason::StopToken, "{label}");
                assert_eq!(
                    (run.stats.proposed, run.stats.accepted),
                    (2, 2),
                    "{label}: the drafts through the stop token, all accepted"
                );
            }
        }
    }

    #[test]
    fn a_draft_padded_differently_proposes_only_tokenizer_ids_over_the_target_width() {
        // sc-24436: a draft with its own padding rows (8 logits over a 7-token tokenizer) drafts
        // for a target 9 logits wide: its logits are shaped to the target's width with the
        // padding at -inf, so the engine accepts it and a padding id is never proposed.
        let target = Ramp {
            vocab: 9,
            forwards: Cell::new(0),
            step_start_only: false,
        };
        let draft = Ramp {
            vocab: 8,
            forwards: Cell::new(0),
            step_start_only: false,
        };
        let proposer = DraftModelProposer::new(&draft, 16, 3).with_vocab(7, 9);
        assert_eq!(Proposer::vocab_size(&proposer), Some(9));
        // A draft row peaking on its padding id 7.
        let mut row = vec![0f32; 8];
        row[7] = 10.0;
        row[5] = 1.0;
        let shaped = proposer
            .shaped(Tensor::from_vec(row, (1, 8), &Device::Cpu).unwrap())
            .unwrap();
        let shaped = shaped.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(shaped.len(), 9);
        assert_eq!(&shaped[..7], &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        assert!(shaped[7..].iter().all(|x| *x == f32::NEG_INFINITY));
        // Every draft the engine sees is a tokenizer id, on both draft paths; greedy output is
        // the target's own.
        let mut penalized = greedy(12);
        penalized.sampling.presence_penalty = 0.01;
        for config in [greedy(12), penalized] {
            let (expected, _) = generate_step(
                &target,
                &[0, 1],
                &config,
                &CancelFlag::new(),
                &mut |_| {},
                None,
            )
            .unwrap();
            let mut proposer = DraftModelProposer::new(&draft, 14, 3).with_vocab(7, 9);
            let run = run(&target, &mut proposer, &[0, 1], &config, 3);
            assert_eq!(run.output.tokens, expected.tokens);
            assert!(run.stats.proposed > 0);
        }
    }

    // ---- Stochastic: seed-deterministic, and the decision preserves the target distribution ----

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn stochastic_runs_are_seed_deterministic_and_bounded() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = stochastic(20);
        let mut a = MtpProposer::new(&mtp);
        let mut b = MtpProposer::new(&mtp);
        let first = run(&model, &mut a, &PROMPT, &config, 3);
        let second = run(&model, &mut b, &PROMPT, &config, 3);
        assert_eq!(first.output.tokens, second.output.tokens);
        assert_eq!(untimed(&first.stats), untimed(&second.stats));
        assert!(first.stats.accepted <= first.stats.proposed);
        assert!(first.stats.proposed > 0);
        // Stochastic drafts are host-sampled (a shaped-distribution and a sample transfer each);
        // the verify itself is still one.
        assert_eq!(
            first.record.verify_host_syncs,
            first.stats.verify_steps as u64 + first.stats.proposed as u64 * 2
        );
        let mut n = NgramProposer::default();
        let via_ngram = run(&model, &mut n, &PROMPT, &config, 3);
        assert_eq!(via_ngram.record.proposer, ProposerKind::PromptLookup);
        assert_eq!(via_ngram.record.host_syncs_per_verify_step(), Some(1.0));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::stochastic_runs_are_seed_deterministic_and_bounded");
    }

    #[test]
    fn stochastic_decision_preserves_the_target_distribution_chi_square() {
        // The engine's verify decision over point-mass (n-gram) drafts drawn from `q` commits a
        // first token distributed as the target's shaped distribution `p` — the headline
        // guarantee of `core_llm::accept_token`, checked through the engine's own `decide`.
        let vocab = 5usize;
        let p_logits = [1.0f32, 2.2, 0.3, 1.7, -0.5];
        let config = GenerationConfig {
            max_new_tokens: 1,
            sampling: SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                ..Default::default()
            },
            seed: Some(0),
            stop_tokens: Vec::new(),
        };
        // Rows: position 0 (the draft's) and the bonus row (uniform, irrelevant to token 0).
        let mut rows = p_logits.to_vec();
        rows.extend(vec![0.0f32; vocab]);
        let logits = Tensor::from_vec(rows, (1, 2, vocab), &Device::Cpu).unwrap();
        let q: Vec<(i32, f32)> = vec![(0, 0.4), (1, 0.1), (2, 0.2), (3, 0.1), (4, 0.2)];
        let max = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = p_logits.iter().map(|&x| ((x - max) as f64).exp()).collect();
        let total: f64 = weights.iter().sum();
        let n = 60_000usize;
        // The draft distribution handed to the decision: the point mass an n-gram proposer
        // reports, and the actual `q` a draft model reports (the `p / q` ratio then decides,
        // not a plain `p` comparison).
        let point_mass = |t: i32| vec![(t, 1.0f32)];
        let draft_q = |_: i32| q.clone();
        type DistOf<'a> = &'a dyn Fn(i32) -> Vec<(i32, f32)>;
        let cases: [(&str, DistOf<'_>); 2] = [("point mass", &point_mass), ("draft q", &draft_q)];
        for (name, dist_of) in cases {
            let mut rng = SplitMix64::new(0x5eed);
            let mut counts = vec![0u64; vocab];
            for _ in 0..n {
                let proposed = sample_weighted(&q, rng.next_f32(), 0);
                let (_, committed, _) = decide(
                    &logits,
                    &Drafts::Host(vec![proposed]),
                    &[dist_of(proposed)],
                    &[],
                    &[],
                    &config,
                    &mut rng,
                    false,
                    false,
                    false,
                    None,
                )
                .unwrap();
                counts[committed[0] as usize] += 1;
            }
            let mut chi2 = 0.0f64;
            for (t, &c) in counts.iter().enumerate() {
                let expected = n as f64 * weights[t] / total;
                chi2 += (c as f64 - expected).powi(2) / expected;
            }
            // 4 degrees of freedom: chi-square 99.9 % critical value 18.47.
            assert!(
                chi2 < 18.47,
                "{name}: chi-square {chi2:.2} over counts {counts:?}"
            );
        }
    }

    // ---- The stream contract: stop tokens, caller stop, cancellation, cache consistency ----

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn stop_token_caller_stop_and_cancellation_follow_the_stream_contract() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(24);
        let full = step_tokens(&model, &PROMPT, &config);
        // A stop token equal to the reference's 5th token ends the run at its first occurrence.
        let mut stop_cfg = config.clone();
        stop_cfg.stop_tokens = vec![full[4]];
        let stop_at = full.iter().position(|&t| t == full[4]).unwrap();
        let mut proposer = MtpProposer::new(&mtp);
        let mut events = Vec::new();
        let stopped = generate_speculative(
            &model,
            &mut proposer,
            SpeculativePrompt::Tokens(&PROMPT),
            &stop_cfg,
            3,
            &CancelFlag::new(),
            &mut |e| events.push(e),
            None,
        )
        .unwrap();
        assert_eq!(stopped.output.tokens, full[..stop_at]);
        assert_eq!(stopped.output.finish_reason, FinishReason::StopToken);
        for (i, e) in events.iter().enumerate() {
            match e {
                StreamEvent::Token { step, .. } => assert_eq!(*step, i),
                StreamEvent::Done { reason, generated } => {
                    assert_eq!(i, events.len() - 1);
                    assert_eq!(*reason, FinishReason::StopToken);
                    assert_eq!(*generated, stop_at);
                }
            }
        }

        let pre = CancelFlag::new();
        pre.cancel();
        let mut proposer = MtpProposer::new(&mtp);
        assert!(matches!(
            generate_speculative(
                &model,
                &mut proposer,
                SpeculativePrompt::Tokens(&PROMPT),
                &config,
                3,
                &pre,
                &mut |_| {},
                None
            ),
            Err(Error::Canceled)
        ));

        // A caller stop after the first token halts before another target step.
        let halted = Cell::new(false);
        let mut proposer = MtpProposer::new(&mtp);
        let halted_run = generate_speculative_with(
            &model,
            &mut proposer,
            SpeculativePrompt::Tokens(&PROMPT),
            &config,
            3,
            &CancelFlag::new(),
            &mut |e| {
                if matches!(e, StreamEvent::Token { .. }) {
                    halted.set(true);
                }
            },
            None,
            Some(&|| halted.get()),
            None,
        )
        .unwrap();
        assert_eq!(halted_run.output.tokens.len(), 1);
        assert_eq!(halted_run.output.finish_reason, FinishReason::Stopped);
        assert_eq!(halted_run.stats.verify_steps, 0);

        // Empty prompt and zero budget.
        let mut proposer = MtpProposer::new(&mtp);
        assert!(matches!(
            generate_speculative(
                &model,
                &mut proposer,
                SpeculativePrompt::Tokens(&[]),
                &config,
                3,
                &CancelFlag::new(),
                &mut |_| {},
                None
            ),
            Err(Error::Msg(_))
        ));
        let mut proposer = MtpProposer::new(&mtp);
        let none = run(&model, &mut proposer, &PROMPT, &greedy(0), 3);
        assert!(none.output.tokens.is_empty());
        assert_eq!(none.record.host_syncs, 0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::stop_token_caller_stop_and_cancellation_follow_the_stream_contract");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cancellation_mid_verify_leaves_a_caller_owned_cache_consistent() {
        // Cancel from inside the commit of a verify step: the engine returns Cancelled and the
        // caller's cache holds no position that is not in the committed history, so the caller
        // can continue decoding from it.
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(24);
        let full = step_tokens(&model, &PROMPT, &config);
        for cancel_at in [1usize, 2, 3, 5] {
            let mut cache = model
                .new_cache_for(PROMPT.len() + config.max_new_tokens, 3)
                .unwrap();
            let out = model
                .forward_step(&mut cache, StepRequest::last(&PROMPT).with_hidden(true))
                .unwrap();
            let flag = CancelFlag::new();
            let signal = flag.clone();
            let mut proposer = MtpProposer::new(&mtp);
            let run = generate_speculative(
                &model,
                &mut proposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits: out.logits,
                    hidden: out.hidden,
                    history: &PROMPT,
                    position_delta: 0,
                    warm_proposer: true,
                },
                &config,
                3,
                &flag,
                &mut |e| {
                    if let StreamEvent::Token { step, .. } = e {
                        if step + 1 == cancel_at {
                            signal.cancel();
                        }
                    }
                },
                None,
            )
            .unwrap();
            assert_eq!(run.output.finish_reason, FinishReason::Cancelled);
            assert_eq!(run.output.tokens.len(), cancel_at);
            assert_eq!(run.output.tokens, full[..cancel_at]);
            let committed = PROMPT.len() + run.output.tokens.len();
            assert!(
                cache.len() as usize <= committed,
                "cache {} > history {committed}",
                cache.len()
            );
            assert!(cache.len() as usize >= PROMPT.len());
            // Re-decoding from the settled cache continues the same greedy sequence.
            let mut history = PROMPT.to_vec();
            history.extend(&run.output.tokens);
            let fed = &history[cache.len() as usize..committed];
            if !fed.is_empty() {
                let next = model
                    .forward_step(&mut cache, StepRequest::last(fed))
                    .unwrap()
                    .logits;
                let next = crate::primitives::sampler::argmax_device(&next).unwrap();
                assert_eq!(next, full[cancel_at]);
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::cancellation_mid_verify_leaves_a_caller_owned_cache_consistent");
    }

    /// A target whose `forward_step` fires a cancel as its `at`-th forward returns — a cancel
    /// that lands while a step's forward is in flight.
    struct CancelInForward<'a, M> {
        inner: &'a M,
        split: bool,
        return_cancel_error: bool,
        flag: CancelFlag,
        at: u64,
        forwards: Cell<u64>,
    }
    impl<M: StepModel> StepModel for CancelInForward<'_, M> {
        type Cache = M::Cache;
        fn single_row_target(&self) -> bool {
            self.split
        }
        fn new_cache(&self) -> Self::Cache {
            StepModel::new_cache(self.inner)
        }
        fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<Self::Cache> {
            self.inner.new_cache_for(capacity, overshoot)
        }
        fn device(&self) -> &Device {
            StepModel::device(self.inner)
        }
        fn vocab_size(&self) -> usize {
            StepModel::vocab_size(self.inner)
        }
        fn forward_step(
            &self,
            cache: &mut Self::Cache,
            request: StepRequest<'_>,
        ) -> Result<StepOutput> {
            let out = self.inner.forward_step(cache, request)?;
            self.forwards.set(self.forwards.get() + 1);
            if self.forwards.get() == self.at {
                self.flag.cancel();
                if self.return_cancel_error {
                    return Err(Error::Canceled);
                }
            }
            Ok(out)
        }
    }

    #[test]
    fn a_cancelled_target_step_keeps_the_previously_emitted_tokens_and_cache() {
        // Two wrong drafts: the first completed verify emits one correction. Cancel on
        // the next verify's first split row, or on the replay of that second verify.
        let at = 4;
        for (split, return_cancel_error) in [(true, false), (false, false), (false, true)] {
            let ramp = Ramp {
                vocab: 8,
                forwards: Cell::new(0),
                step_start_only: !split,
            };
            let prompt = [0, 1];
            let mut cache = ramp.new_cache();
            let prefill = ramp
                .forward_step(&mut cache, StepRequest::last(&prompt))
                .unwrap();
            let flag = CancelFlag::new();
            let wrapped = CancelInForward {
                inner: &ramp,
                split,
                return_cancel_error,
                flag: flag.clone(),
                at,
                forwards: Cell::new(0),
            };
            let mut events = Vec::new();
            let run = generate_speculative(
                &wrapped,
                &mut Wrong(vec![7, 7]),
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits: prefill.logits,
                    hidden: None,
                    history: &prompt,
                    position_delta: 0,
                    warm_proposer: false,
                },
                &greedy(12),
                2,
                &flag,
                &mut |e| events.push(e),
                None,
            )
            .unwrap();
            assert_eq!(wrapped.forwards.get(), at);
            assert_eq!(cache.len(), 3);
            assert_eq!(run.output.tokens, [2, 3]);
            assert_eq!(run.output.finish_reason, FinishReason::Cancelled);
            assert_eq!(
                events,
                [
                    StreamEvent::Token { id: 2, step: 0 },
                    StreamEvent::Token { id: 3, step: 1 },
                    StreamEvent::Done {
                        reason: FinishReason::Cancelled,
                        generated: 2
                    },
                ]
            );
        }
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cancellation_inside_the_verify_forward_commits_nothing_of_that_step() {
        // The old loop checked the flag right after the verify forward; the engine must too: a
        // cancel that lands during a step's verify forward returns Cancelled with only the tokens
        // committed before that step, and the caller's cache is back at the step start.
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(24);
        let full = step_tokens(&model, &PROMPT, &config);
        // `at = 1`: the first forward through the wrapper is the first step's verify. `at = 3`:
        // a forward inside a later step (a verify, or the replay of a rejected one).
        for at in [1u64, 3] {
            let mut cache = model
                .new_cache_for(PROMPT.len() + config.max_new_tokens, 3)
                .unwrap();
            let out = model
                .forward_step(&mut cache, StepRequest::last(&PROMPT).with_hidden(true))
                .unwrap();
            let flag = CancelFlag::new();
            let wrapped = CancelInForward {
                inner: &model,
                split: false,
                return_cancel_error: false,
                flag: flag.clone(),
                at,
                forwards: Cell::new(0),
            };
            let mut proposer = MtpProposer::new(&mtp);
            let run = generate_speculative(
                &wrapped,
                &mut proposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits: out.logits,
                    hidden: out.hidden,
                    history: &PROMPT,
                    position_delta: 0,
                    warm_proposer: true,
                },
                &config,
                3,
                &flag,
                &mut |_| {},
                None,
            )
            .unwrap();
            assert_eq!(run.output.finish_reason, FinishReason::Cancelled, "at={at}");
            let n = run.output.tokens.len();
            assert!(n >= 1, "at={at}: the first token precedes every step");
            assert_eq!(run.output.tokens, full[..n], "at={at}");
            if at == 1 {
                assert_eq!(n, 1, "the verify of the first step commits nothing");
                assert_eq!(run.stats.verify_steps, 1);
                assert_eq!(run.stats.accepted, 0);
                assert_eq!(cache.len() as usize, PROMPT.len(), "back at the step start");
            }
            let committed = PROMPT.len() + n;
            assert!(cache.len() as usize <= committed, "at={at}");
            // Re-decoding from the settled cache continues the same greedy sequence.
            let mut history = PROMPT.to_vec();
            history.extend(&run.output.tokens);
            let fed = &history[cache.len() as usize..committed];
            let next = model
                .forward_step(&mut cache, StepRequest::last(fed))
                .unwrap()
                .logits;
            let next = crate::primitives::sampler::argmax_device(&next).unwrap();
            assert_eq!(next, full[n], "at={at}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::cancellation_inside_the_verify_forward_commits_nothing_of_that_step");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prefilled_prompt_equals_the_token_prompt() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(16);
        let mut proposer = MtpProposer::new(&mtp);
        let via_tokens = run(&model, &mut proposer, &PROMPT, &config, 3);
        let mut cache = model
            .new_cache_for(PROMPT.len() + config.max_new_tokens, 3)
            .unwrap();
        let out = model
            .forward_step(&mut cache, StepRequest::last(&PROMPT).with_hidden(true))
            .unwrap();
        let mut proposer = MtpProposer::new(&mtp);
        proposer.warm(&PROMPT, out.hidden.as_ref()).unwrap();
        let via_prefilled = generate_speculative(
            &model,
            &mut proposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits: out.logits,
                hidden: out.hidden,
                history: &PROMPT,
                position_delta: 0,
                warm_proposer: false,
            },
            &config,
            3,
            &CancelFlag::new(),
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(via_prefilled.output.tokens, via_tokens.output.tokens);
        assert_eq!(untimed(&via_prefilled.stats), untimed(&via_tokens.stats));
        assert_eq!(via_prefilled.record.kv_cache, via_tokens.record.kv_cache);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::prefilled_prompt_equals_the_token_prompt");
    }

    // ---- `auto`'s acceptance monitor (sc-24446) ----

    /// What a [`Scripted`] proposer drafts every step.
    #[derive(Clone, Copy, Debug)]
    enum Script {
        /// The plain loop's own continuation: always accepted.
        Right,
        /// A token the greedy target never picks: always rejected.
        Wrong,
        /// Nothing: every step is an ordinary single-token draw.
        Empty,
        /// [`Script::Right`] for the first `n` proposals, [`Script::Wrong`] after: a late loser.
        RightFor(usize),
        /// On every `every`-th proposal (the first included) the first `right` drafts are the
        /// plain continuation and the rest wrong — `right` accepted; every other proposal wrong.
        Partial { every: usize, right: usize },
        /// The `n`-th proposal's (1-based) first `f(n)` drafts are right, the rest wrong.
        Pattern(fn(usize) -> usize),
    }

    impl Script {
        /// Whether draft `index` of the `proposal`-th proposal (1-based) is the plain token.
        fn right(self, proposal: usize, index: usize) -> bool {
            match self {
                Script::Right => true,
                Script::Wrong | Script::Empty => false,
                Script::RightFor(n) => proposal <= n,
                Script::Partial { every, right } => {
                    (proposal - 1).is_multiple_of(every) && index < right
                }
                Script::Pattern(f) => index < f(proposal),
            }
        }
    }

    /// A test proposer of a chosen kind drafting up to `max_drafts` tokens every step by its
    /// [`Script`] against `expected` (the plain tokens after `prompt_len` prompt ids). Counts its
    /// proposals and commits.
    struct Scripted {
        expected: Vec<i32>,
        prompt_len: usize,
        script: Script,
        kind: ProposerKind,
        vocab: i32,
        wants_hidden: bool,
        proposals: usize,
        commits: usize,
        /// Every [`Proposer::catch_up`]: the tokens, the preceding rows' count and the position.
        caught_up: Vec<(Vec<i32>, Option<usize>, i32)>,
    }

    impl Scripted {
        fn new(expected: &[i32], script: Script, kind: ProposerKind, vocab: usize) -> Self {
            Self {
                expected: expected.to_vec(),
                prompt_len: PROMPT.len(),
                script,
                kind,
                vocab: vocab as i32,
                wants_hidden: false,
                proposals: 0,
                commits: 0,
                caught_up: Vec::new(),
            }
        }
    }

    impl Proposer for Scripted {
        fn kind(&self) -> ProposerKind {
            self.kind
        }
        fn wants_hidden(&self) -> bool {
            self.wants_hidden
        }
        fn warm(&mut self, _: &[i32], _: Option<&Tensor>) -> Result<()> {
            Ok(())
        }
        fn propose(
            &mut self,
            ctx: &ProposeContext<'_>,
            _: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            self.proposals += 1;
            let at = ctx.history.len() - self.prompt_len;
            let drafts = match self.script {
                Script::Empty => Vec::new(),
                script => self.expected[at.min(self.expected.len())..]
                    .iter()
                    .take(ctx.max_drafts)
                    .enumerate()
                    .map(|(i, &t)| {
                        if script.right(self.proposals, i) {
                            t
                        } else {
                            (t + 1) % self.vocab
                        }
                    })
                    .collect(),
            };
            Ok(Proposal {
                drafts: Some(Drafts::Host(drafts)),
                dists: Vec::new(),
                ..Proposal::default()
            })
        }
        fn commit(&mut self, _: i32, _: &[i32], _: Option<&Tensor>, _: i32) -> Result<()> {
            self.commits += 1;
            Ok(())
        }
        fn catch_up(
            &mut self,
            tokens: &[i32],
            preceding_hidden: Option<&Tensor>,
            position: i32,
        ) -> Result<()> {
            let rows = preceding_hidden.map(|h| h.dim(1)).transpose()?;
            self.caught_up.push((tokens.to_vec(), rows, position));
            Ok(())
        }
    }

    /// A deterministic decode clock (sc-24446): time moves only when [`Timed`] runs a step.
    #[derive(Default)]
    struct StepClock(std::cell::Cell<std::time::Duration>);

    impl core_llm::DecodeClock for StepClock {
        fn now(&self) -> std::time::Duration {
            self.0.get()
        }
    }

    /// A step model whose every decode forward advances `clock`: a single-token step by `plain`,
    /// a wider (verify) step by `ratio × plain` — a verify cost `r = ratio`.
    struct Timed<'a, M> {
        inner: &'a M,
        clock: std::rc::Rc<StepClock>,
        plain: std::time::Duration,
        ratio: f64,
    }

    impl<M: StepModel> StepModel for Timed<'_, M> {
        type Cache = M::Cache;
        fn new_cache(&self) -> M::Cache {
            self.inner.new_cache()
        }
        fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<M::Cache> {
            self.inner.new_cache_for(capacity, overshoot)
        }
        fn attn_formulation(&self, cache: &M::Cache) -> crate::primitives::AttnFormulation {
            self.inner.attn_formulation(cache)
        }
        fn graph_support(&self) -> std::result::Result<(), &'static str> {
            self.inner.graph_support()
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
            let cost = if request.tokens.len()? == 1 {
                self.plain
            } else {
                self.plain.mul_f64(self.ratio)
            };
            self.clock.0.set(self.clock.0.get() + cost);
            self.inner.forward_step(cache, request)
        }
    }

    /// [`timed_run_from`] from [`PROMPT`].
    fn timed_run<M: StepModel, P: Proposer + ?Sized>(
        model: &M,
        proposer: &mut P,
        config: &GenerationConfig,
        drafts: usize,
        ratio: f64,
    ) -> SpeculativeRun {
        timed_run_from(model, proposer, &PROMPT, config, drafts, ratio)
    }

    /// One `auto` engine run of `model` timed by a [`StepClock`] at verify cost `ratio`.
    pub(crate) fn timed_run_from<M: StepModel, P: Proposer + ?Sized>(
        model: &M,
        proposer: &mut P,
        prompt: &[i32],
        config: &GenerationConfig,
        drafts: usize,
        ratio: f64,
    ) -> SpeculativeRun {
        let clock = std::rc::Rc::new(StepClock::default());
        let timed = Timed {
            inner: model,
            clock: clock.clone(),
            plain: std::time::Duration::from_millis(10),
            ratio,
        };
        core_llm::with_decode_clock(Some(clock), || {
            generate_speculative_monitored(
                &timed,
                proposer,
                SpeculativePrompt::Tokens(prompt),
                config,
                drafts,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                AUTO,
                0,
            )
        })
        .inspect(assert_demotion_agrees)
        .unwrap()
    }

    /// A step model that records whether each step asked for hidden rows.
    struct HiddenLog<'a, M> {
        inner: &'a M,
        hidden: std::cell::RefCell<Vec<bool>>,
    }

    impl<M: StepModel> StepModel for HiddenLog<'_, M> {
        type Cache = M::Cache;
        fn new_cache(&self) -> M::Cache {
            self.inner.new_cache()
        }
        fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<M::Cache> {
            self.inner.new_cache_for(capacity, overshoot)
        }
        fn attn_formulation(&self, cache: &M::Cache) -> crate::primitives::AttnFormulation {
            self.inner.attn_formulation(cache)
        }
        fn graph_support(&self) -> std::result::Result<(), &'static str> {
            self.inner.graph_support()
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
            self.hidden.borrow_mut().push(request.want_hidden);
            self.inner.forward_step(cache, request)
        }
    }

    /// One engine run from `prompt` requesting `mode`.
    fn monitored_from<M: StepModel, P: Proposer + ?Sized>(
        model: &M,
        proposer: &mut P,
        prompt: &[i32],
        config: &GenerationConfig,
        drafts: usize,
        mode: core_llm::Speculative,
    ) -> SpeculativeRun {
        // Untimed: the static thresholds decide, no plain probe (the timed monitor has its own
        // tests below, on a deterministic clock).
        core_llm::with_decode_clock(None, || {
            generate_speculative_monitored(
                model,
                proposer,
                SpeculativePrompt::Tokens(prompt),
                config,
                drafts,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                None,
                mode,
                0,
            )
        })
        .inspect(assert_demotion_agrees)
        .unwrap()
    }

    /// The record's two demotion fields agree: `speculative_demoted_at` is set exactly when the
    /// monitor's last decision demoted (sc-24446).
    fn assert_demotion_agrees(run: &SpeculativeRun) {
        let r = run.record.report(false);
        assert_eq!(
            r.speculative_demoted_at.is_some(),
            r.speculative_monitor.is_some_and(|d| d.demoted),
            "demoted_at vs monitor: {r:?}"
        );
    }

    fn monitored<M: StepModel, P: Proposer + ?Sized>(
        model: &M,
        proposer: &mut P,
        config: &GenerationConfig,
        drafts: usize,
        mode: core_llm::Speculative,
    ) -> SpeculativeRun {
        monitored_from(model, proposer, &PROMPT, config, drafts, mode)
    }

    /// The parity reference: the reference `Decode` loop ([`generate_with`]) — a separate
    /// implementation from the engine under test.
    fn reference(
        model: &Qwen35Model,
        prompt: &[i32],
        config: &GenerationConfig,
    ) -> GenerationOutput {
        generate_with(model, prompt, config, &CancelFlag::new(), &mut |_| {}, None).unwrap()
    }

    const AUTO: core_llm::Speculative = core_llm::Speculative::Auto;
    const WINDOW: usize = core_llm::ACCEPTANCE_PROBE_VERIFIES as usize;

    /// The token count at which a never-accepting proposer is demoted: the first token plus one
    /// committed token per probe-window verify step.
    const DEMOTED_AT: usize = 1 + WINDOW;

    /// Plain tokens too few for a paused lookup to return (SW-7386): it compares eight steps of its
    /// own with the text first. The fixture's text loops, so a lookup that returns drafts well.
    const UNWATCHED: usize = 7;

    /// sc-24446: a run whose budget ends it on the very step that closes the demoting window
    /// still records where it was demoted — `speculative_demoted_at` agrees with the monitor's
    /// demoting decision.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_demotion_on_the_runs_last_step_is_recorded() {
        let (_cfg, model) = text_model();
        let config = greedy(DEMOTED_AT);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let mut wrong = Scripted::new(
            &expected,
            Script::Wrong,
            ProposerKind::Mtp,
            model.vocab_size(),
        );
        let run = monitored(&model, &mut wrong, &config, 2, AUTO);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.output.finish_reason, FinishReason::MaxTokens);
        let report = run.record.report(false);
        assert!(
            report.speculative_monitor.is_some_and(|d| d.demoted),
            "the last window demoted: {report:?}"
        );
        assert_eq!(run.stats.demoted_at, Some(DEMOTED_AT));
        assert_eq!(report.speculative_demoted_at, Some(DEMOTED_AT as u64));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_demotion_on_the_runs_last_step_is_recorded");
    }

    /// `stats` without the wall times a run measures, which no two runs share.
    fn untimed(stats: &SpeculativeStats) -> SpeculativeStats {
        SpeculativeStats {
            draft_time: None,
            phase_timings: None,
            ..*stats
        }
    }

    fn assert_forward_accounting(label: &str, run: &SpeculativeRun) {
        assert_eq!(
            run.stats.forwards,
            run.stats.prefill_forwards + run.stats.verify_steps + run.stats.replays,
            "{label}: {:?}",
            run.stats
        );
    }

    /// sc-24446: under `auto` an MTP-kind proposer below its break-even is paused at the end of
    /// its first window — not proposed to or committed to again in a run too short for another try
    /// (SW-7386) — and the rest of the run is the engine's ordinary token-at-a-time steps: the
    /// reference loop's greedy tokens, the demotion on the record and its report, the forward
    /// accounting intact.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn auto_demotes_a_losing_proposer_to_the_plain_steps() {
        let (_cfg, model) = text_model();
        let config = greedy(40);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let logged = HiddenLog {
            inner: &model,
            hidden: Default::default(),
        };
        let mut wrong = Scripted::new(
            &expected,
            Script::Wrong,
            ProposerKind::Mtp,
            model.vocab_size(),
        );
        wrong.wants_hidden = true;
        let run = monitored(&logged, &mut wrong, &config, 2, AUTO);
        assert_eq!(run.output.tokens, expected, "demotion changed the output");
        assert_eq!(run.stats.demoted_at, Some(DEMOTED_AT));
        assert_eq!(run.record.speculative_demoted_at, Some(DEMOTED_AT as u64));
        assert_eq!(
            run.record.report(false).speculative_demoted_at,
            Some(DEMOTED_AT as u64)
        );
        assert_eq!(
            (wrong.proposals, wrong.commits),
            (WINDOW, WINDOW),
            "the proposer is not driven after the demotion"
        );
        assert_eq!(run.stats.proposed, 2 * WINDOW);
        assert_eq!(run.stats.accepted, 0);
        // Every token after the first is one verify step; every forward is the prefill or one.
        assert_eq!(run.stats.verify_steps, 39);
        assert_forward_accounting("mtp kind", &run);
        // Every step asks for the hidden rows a later try needs: the same shape throughout.
        let hidden = logged.hidden.into_inner();
        assert_eq!(hidden.len(), run.stats.forwards);
        assert!(hidden.iter().all(|&h| h), "{hidden:?}");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::auto_demotes_a_losing_proposer_to_the_plain_steps");
    }

    /// E5 (sc-24446): prompt lookup under `auto` is demoted on Candle below its measured
    /// break-even (cuda-campaign-a; 0.21 accepted drafts per verify at depth 4): a never-accepting
    /// lookup at the end of its first window, with the reference loop's tokens; a lookup accepting
    /// 2 drafts per 16-verify window (0.125, below the break-even of every depth that could accept
    /// them) is demoted at its first window too; one accepting 3 together (0.1875) goes on at depth
    /// 3, whose break-even is 0.17 (SW-7386); one accepting 4 (0.25) is kept as it is.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn auto_demotes_prompt_lookup_on_candle_below_its_threshold() {
        let (_cfg, model) = text_model();
        let vocab = model.vocab_size();
        let config = greedy(DEMOTED_AT + UNWATCHED);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let mut wrong = Scripted::new(&expected, Script::Wrong, ProposerKind::PromptLookup, vocab);
        let run = monitored(&model, &mut wrong, &config, 4, AUTO);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.record.speculative_demoted_at, Some(DEMOTED_AT as u64));
        assert_eq!((wrong.proposals, wrong.commits), (WINDOW, WINDOW));
        assert_eq!(run.stats.accepted, 0);
        assert_forward_accounting("lookup", &run);

        for (right, depth) in [(2, 0), (3, 3), (4, 4)] {
            let demoted = depth == 0;
            let config = greedy(if demoted {
                1 + right + WINDOW + UNWATCHED
            } else {
                96
            });
            let expected = reference(&model, &PROMPT, &config).tokens;
            let script = Script::Partial {
                every: WINDOW,
                right,
            };
            let mut partial = Scripted::new(&expected, script, ProposerKind::PromptLookup, vocab);
            let run = monitored(&model, &mut partial, &config, 4, AUTO);
            assert_eq!(run.output.tokens, expected, "{right} right");
            // The first window: the right proposal's drafts plus one token per verify step.
            let first_window = (1 + right + WINDOW) as u64;
            assert_eq!(
                run.record.speculative_demoted_at,
                demoted.then_some(first_window),
                "{right} right"
            );
            let adaptive = run.record.adaptive_speculative.as_ref().unwrap();
            assert_eq!(adaptive.final_depth, depth, "{right} right: {adaptive:?}");
            if !demoted {
                assert!(run.stats.verify_steps > 3 * WINDOW, "{:?}", run.stats);
                assert!(partial.proposals + 1 >= run.stats.verify_steps);
            }
            assert_forward_accounting("partial", &run);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::auto_demotes_prompt_lookup_on_candle_below_its_threshold");
    }

    /// sc-24446 (rolling windows): a proposer that pays for its first window and then stops
    /// accepting is demoted at the end of its first failing window — not at the first window (it
    /// passed), and not never (the one-shot decision kept it) — and the run's tokens are still the
    /// reference loop's, the steps after the demotion plain.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_late_loser_is_demoted_at_its_first_failing_window() {
        let (_cfg, model) = text_model();
        let config = greedy(96);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let logged = HiddenLog {
            inner: &model,
            hidden: Default::default(),
        };
        let script = Script::RightFor(WINDOW);
        let mut late = Scripted::new(&expected, script, ProposerKind::Mtp, model.vocab_size());
        late.wants_hidden = true;
        let run = monitored(&logged, &mut late, &config, 2, AUTO);
        assert_eq!(run.output.tokens, expected, "demotion changed the output");
        // The first window commits 3 tokens per step (2 accepted + the bonus), the failing one 1.
        let demoted_at = 1 + 3 * WINDOW + WINDOW;
        assert_eq!(run.record.speculative_demoted_at, Some(demoted_at as u64));
        assert_eq!((late.proposals, late.commits), (2 * WINDOW, 2 * WINDOW));
        assert_eq!(run.stats.accepted, 2 * WINDOW);
        assert_forward_accounting("late loser", &run);
        let hidden = logged.hidden.into_inner();
        assert!(hidden.iter().all(|&h| h), "{hidden:?}");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_late_loser_is_demoted_at_its_first_failing_window");
    }

    /// The edges of the demotion: a budget one token past the demotion point (the first plain
    /// step draws the last token), and a stop token drawn by the first step after the demotion —
    /// each the reference loop's output, the demotion recorded.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_first_plain_step_honours_the_budget_and_a_stop_token_it_draws() {
        let (_cfg, model) = text_model();
        let vocab = model.vocab_size();
        let config = greedy(DEMOTED_AT + 1);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let mut wrong = Scripted::new(&expected, Script::Wrong, ProposerKind::Mtp, vocab);
        let run = monitored(&model, &mut wrong, &config, 2, AUTO);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.output.finish_reason, FinishReason::MaxTokens);
        assert_eq!(run.record.speculative_demoted_at, Some(DEMOTED_AT as u64));
        assert_forward_accounting("budget", &run);

        // A prompt whose reference continuation first draws a fresh token at index `DEMOTED_AT`
        // (the fixture loops, so search a fixed pseudo-random prompt sequence for one).
        let mut state = 0x1234_5678_u64;
        let (prompt, stop) = (0..400usize)
            .find_map(|n| {
                let prompt: Vec<i32> = (0..4 + n % 8)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        ((state >> 33) % vocab as u64) as i32
                    })
                    .collect();
                let tokens = reference(&model, &prompt, &greedy(DEMOTED_AT + 1)).tokens;
                (!tokens[..DEMOTED_AT].contains(&tokens[DEMOTED_AT]))
                    .then(|| (prompt, tokens[DEMOTED_AT]))
            })
            .expect("a fixture prompt drawing a fresh token at the first plain step");
        let mut stopping = greedy(40);
        stopping.stop_tokens = vec![stop];
        let expected = reference(&model, &prompt, &stopping);
        assert_eq!(expected.tokens.len(), DEMOTED_AT, "fixture premise");
        let mut wrong = Scripted::new(&expected.tokens, Script::Wrong, ProposerKind::Mtp, vocab);
        wrong.prompt_len = prompt.len();
        let run = monitored_from(&model, &mut wrong, &prompt, &stopping, 2, AUTO);
        assert_eq!(run.output.tokens, expected.tokens);
        assert_eq!(run.output.finish_reason, FinishReason::StopToken);
        assert_eq!(run.record.speculative_demoted_at, Some(DEMOTED_AT as u64));
        assert_forward_accounting("stop", &run);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_first_plain_step_honours_the_budget_and_a_stop_token_it_draws");
    }

    /// A seeded stochastic run across a demotion draws exactly the plain seeded run's tokens: a
    /// proposer that never drafts makes every verify step the ordinary draw from the same seeded
    /// stream, before the demotion and after it.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_seeded_stochastic_run_across_a_demotion_is_the_plain_seeded_run() {
        let (_cfg, model) = text_model();
        let config = stochastic(40);
        let plain = run(&model, &mut NoProposer, &PROMPT, &config, 0)
            .output
            .tokens;
        let mut empty = Scripted::new(&[], Script::Empty, ProposerKind::Mtp, model.vocab_size());
        let demoted = monitored(&model, &mut empty, &config, 2, AUTO);
        assert_eq!(demoted.output.tokens, plain);
        assert_eq!(
            demoted.record.speculative_demoted_at,
            Some(DEMOTED_AT as u64)
        );
        assert_eq!(empty.proposals, WINDOW);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_seeded_stochastic_run_across_a_demotion_is_the_plain_seeded_run");
    }

    /// A proposer at or above its break-even is never demoted under `auto`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn auto_keeps_a_proposer_that_pays_for_itself() {
        let (_cfg, model) = text_model();
        let config = greedy(112);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let mut right = Scripted::new(
            &expected,
            Script::Right,
            ProposerKind::Mtp,
            model.vocab_size(),
        );
        let run = monitored(&model, &mut right, &config, 2, AUTO);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.record.speculative_demoted_at, None);
        assert!(
            run.stats.verify_steps > 2 * WINDOW,
            "the run outlasts several windows: {:?}",
            run.stats
        );
        // Every step proposes but one the budget clamped to no drafts.
        assert!(right.proposals + 1 >= run.stats.verify_steps);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::auto_keeps_a_proposer_that_pays_for_itself");
    }

    /// An explicit `{proposer, depth}` is the caller's choice: no monitor, so a losing proposer
    /// runs to the end — every step but the budget-clamped last proposes — and nothing demotes.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn an_explicit_proposer_request_is_never_demoted() {
        use core_llm::{Speculative, SpeculativeProposer};
        let (_cfg, model) = text_model();
        let config = greedy(40);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let mut wrong = Scripted::new(
            &expected,
            Script::Wrong,
            ProposerKind::Mtp,
            model.vocab_size(),
        );
        let explicit = Speculative::proposer(SpeculativeProposer::Mtp, 2);
        let run = monitored(&model, &mut wrong, &config, 2, explicit);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.record.speculative_demoted_at, None);
        assert_eq!(wrong.proposals, run.stats.verify_steps - 1);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::an_explicit_proposer_request_is_never_demoted");
    }

    /// The plain probe's length: its steps run without a proposal before the first window.
    const PROBE: usize = core_llm::PLAIN_PROBE_MAX_STEPS as usize;

    /// sc-24446 (cost-aware): at the same scale of acceptance, a request whose verify steps are
    /// dear (r = 2.0, mal 0.75 — above Candle's static 0.5 at depth 3; gain 0.875, a loser but
    /// not a clear one) is demoted on its measured gain at the end of its first window, and one whose verify steps are cheap
    /// (Qwen3.8-like: r = 1.5, mal 1.25) keeps its proposer to the end. Both first run the plain
    /// probe — no proposal, the proposer caught up on the probed tokens before its first proposal
    /// — and both decode the reference loop's tokens; the report carries the decision's inputs.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_timed_auto_weighs_the_requests_own_verify_cost() {
        let (_cfg, model) = text_model();
        let vocab = model.vocab_size();
        let config = greedy(96);
        let expected = reference(&model, &PROMPT, &config).tokens;

        let bonsai = Script::Pattern(|n| if n % 4 == 1 { 3 } else { 0 });
        let mut dear = Scripted::new(&expected, bonsai, ProposerKind::Mtp, vocab);
        dear.wants_hidden = true;
        // The first token, the probe's plain tokens, then one window: 16 steps + 4 × 3 accepted.
        // The run ends before the next try (SW-7386).
        let demoted_at = 1 + PROBE + WINDOW + 12;
        let run = timed_run(&model, &mut dear, &greedy(demoted_at + 40), 3, 2.0);
        assert_eq!(
            run.output.tokens,
            expected[..demoted_at + 40],
            "the probe and the demotion are output-neutral"
        );
        assert_eq!(run.record.speculative_demoted_at, Some(demoted_at as u64));
        assert_eq!((dear.proposals, dear.commits), (WINDOW, PROBE + WINDOW));
        let d = run
            .record
            .report(false)
            .speculative_monitor
            .expect("a judged window");
        assert_eq!(
            (d.basis, d.demoted, d.window),
            (core_llm::DemotionBasis::Measured, true, 1)
        );
        assert!((d.mean_accepted_length() - 0.75).abs() < 1e-12);
        assert_eq!(d.plain_step_ns, Some(10_000_000));
        assert!((d.verify_cost_ratio().unwrap() - 2.0).abs() < 1e-9, "{d:?}");
        assert!(d.gain().unwrap() < 1.0 - core_llm::MEASURED_GAIN_MARGIN);
        assert!(d.gain().unwrap() >= core_llm::CLEAR_LOSS_GAIN);
        // The head was caught up once, on the probed tokens at their positions, with one
        // preceding hidden row each.
        assert_eq!(
            dear.caught_up,
            vec![(expected[..PROBE].to_vec(), Some(PROBE), PROMPT.len() as i32)]
        );
        assert_forward_accounting("dear", &run);

        let qwen = Script::Pattern(|n| if n % 4 == 1 { 2 } else { 1 });
        let mut cheap = Scripted::new(&expected, qwen, ProposerKind::Mtp, vocab);
        cheap.wants_hidden = true;
        let run = timed_run(&model, &mut cheap, &config, 3, 1.5);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.record.speculative_demoted_at, None);
        let d = run.record.speculative_monitor.expect("a judged window");
        assert_eq!(
            (d.basis, d.demoted),
            (core_llm::DemotionBasis::Measured, false)
        );
        assert!(d.gain().unwrap() > 1.4, "{d:?}");
        assert_eq!(cheap.caught_up.len(), 1);
        assert!(cheap.proposals + 1 >= run.stats.verify_steps - PROBE);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_auto_weighs_the_requests_own_verify_cost");
    }

    /// The timed monitor on Candle prompt lookup: a lookup accepting nothing is demoted on its
    /// measured gain at its window's end when its verify step costs 1.15 plain steps (gain 0.87)
    /// and kept when it costs one (the
    /// static 0.21 would have demoted both) — and, being history-only, is never caught up.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_timed_lookup_is_judged_on_its_measured_cost() {
        let (_cfg, model) = text_model();
        let vocab = model.vocab_size();
        for (ratio, demoted) in [(1.15, true), (1.0, false)] {
            let config = greedy(if demoted {
                1 + PROBE + WINDOW + UNWATCHED
            } else {
                64
            });
            let expected = reference(&model, &PROMPT, &config).tokens;
            let mut wrong =
                Scripted::new(&expected, Script::Wrong, ProposerKind::PromptLookup, vocab);
            let run = timed_run(&model, &mut wrong, &config, 4, ratio);
            assert_eq!(run.output.tokens, expected, "{ratio}");
            assert_eq!(
                run.record.speculative_demoted_at,
                demoted.then_some((1 + PROBE + WINDOW) as u64),
                "{ratio}"
            );
            let d = run.record.speculative_monitor.unwrap();
            assert_eq!(
                (d.basis, d.demoted),
                (core_llm::DemotionBasis::Measured, demoted)
            );
            assert!(wrong.caught_up.is_empty(), "lookup reads the history");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_lookup_is_judged_on_its_measured_cost");
    }

    /// sc-24446 (cuda-campaign-b4): on the deterministic decode clock a clear loser — measured
    /// gain below [`core_llm::CLEAR_LOSS_GAIN`] (Bonsai-like lookup under CUDA graphs: accepting
    /// nothing at r = 2.4, gain 0.42; a companion MTP head at mal 0.75, r = 2.6, gain 0.67) — is
    /// demoted by the end of the probe and its first window: at the first step its measurement
    /// holds [`core_llm::CLEAR_LOSS_MIN_TIMED_STEPS`] timed steps past its shape's warm-up, or — the
    /// MTP-kind one, too lumpy (3 drafts every fourth step) for the optimistic gain to call
    /// early — at its first window's end. A winner
    /// (Qwen3.8-like: mal 1.0 at r = 1.71, gain 1.17) is never demoted. The reference loop's tokens throughout.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_timed_clear_loser_is_demoted_within_its_first_window_and_a_winner_never() {
        let (_cfg, model) = text_model();
        let vocab = model.vocab_size();
        let first =
            core_llm::SHAPE_WARMUP_STEPS as usize + core_llm::CLEAR_LOSS_MIN_TIMED_STEPS as usize;
        let config = greedy(1 + PROBE + first + UNWATCHED);
        let expected = reference(&model, &PROMPT, &config).tokens;

        let mut wrong = Scripted::new(&expected, Script::Wrong, ProposerKind::PromptLookup, vocab);
        let run = timed_run(&model, &mut wrong, &config, 4, 2.4);
        assert_eq!(run.output.tokens, expected);
        let at = run.record.speculative_demoted_at.expect("demoted") as usize;
        assert_eq!(at, 1 + PROBE + first);
        assert!(at <= 1 + PROBE + WINDOW, "within the first window");
        let d = run.record.speculative_monitor.unwrap();
        assert_eq!(
            (d.basis, d.demoted, d.window),
            (core_llm::DemotionBasis::Measured, true, 1)
        );
        assert!(d.gain().unwrap() < core_llm::CLEAR_LOSS_GAIN, "{d:?}");
        assert_eq!(wrong.proposals, first);
        assert_forward_accounting("clear lookup loser", &run);

        let config = greedy(96);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let bonsai = Script::Pattern(|n| if n % 4 == 1 { 3 } else { 0 });
        let mut head = Scripted::new(&expected, bonsai, ProposerKind::Mtp, vocab);
        head.wants_hidden = true;
        // Too short for another try after the pause (SW-7386).
        let run = timed_run(&model, &mut head, &greedy(1 + PROBE + WINDOW + 52), 3, 2.6);
        assert_eq!(run.output.tokens, expected[..1 + PROBE + WINDOW + 52]);
        let at = run.record.speculative_demoted_at.expect("demoted") as usize;
        assert!(
            at <= 1 + PROBE + WINDOW + 12,
            "within the first window: {at}"
        );
        assert_eq!(head.proposals, WINDOW);

        // Qwen3.8-like: mal 1.0 at r = 1.71 (the dearest measured depth-3 MTP verify), gain 1.17.
        let mut right = Scripted::new(
            &expected,
            Script::Pattern(|n| if n % 2 == 1 { 2 } else { 0 }),
            ProposerKind::Mtp,
            vocab,
        );
        right.wants_hidden = true;
        let run = timed_run(&model, &mut right, &config, 3, 1.71);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(run.record.speculative_demoted_at, None);
        let d = run.record.speculative_monitor.expect("a judged window");
        assert_eq!(
            (d.basis, d.demoted),
            (core_llm::DemotionBasis::Measured, false)
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_clear_loser_is_demoted_within_its_first_window_and_a_winner_never");
    }

    /// The real MTP head through a timed run: the plain probe, the head's catch-up on the probed
    /// tokens, then its proposals — the reference loop's tokens throughout, and (the random
    /// head never pays, its verify dear) a measured demotion.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_timed_mtp_head_catches_up_after_the_probe() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(48);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let mut head = MtpProposer::new(&mtp);
        // r = 1.15: gain 0.87, judged at its window's end.
        let run = timed_run(&model, &mut head, &config, 2, 1.15);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(
            run.stats.accepted, 0,
            "fixture premise: the random head never pays"
        );
        assert_eq!(
            run.record.speculative_demoted_at,
            Some((1 + PROBE + WINDOW) as u64)
        );
        assert_eq!(
            run.record.speculative_monitor.unwrap().basis,
            core_llm::DemotionBasis::Measured
        );
        assert_forward_accounting("mtp timed", &run);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_timed_mtp_head_catches_up_after_the_probe");
    }

    /// `MtpProposer::catch_up` leaves the head where proposing on each probed token would have
    /// (its draft step for `cur`, then a commit without accepted drafts): the next draft step's
    /// logits match.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_mtp_head_caught_up_on_plain_steps_matches_one_stepped_through_them() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let device = model.device().clone();
        let config = greedy(8);
        let mut rng = SplitMix64::new(0);
        let mut cache = model.new_cache_for(PROMPT.len() + 8, 2).unwrap();
        let out = model
            .forward_step(&mut cache, StepRequest::last(&PROMPT).with_hidden(true))
            .unwrap();
        let mut caught = MtpProposer::new(&mtp);
        let mut stepped = MtpProposer::new(&mtp);
        caught.warm(&PROMPT, out.hidden.as_ref()).unwrap();
        stepped.warm(&PROMPT, out.hidden.as_ref()).unwrap();
        let mut previous = last_row(out.hidden.as_ref()).unwrap().unwrap();
        let start = PROMPT.len() as i32;
        let (mut tokens, mut rows) = (Vec::new(), Vec::new());
        let mut history = PROMPT.to_vec();
        for (i, token) in [5, 9, 2, 7].into_iter().enumerate() {
            let position = start + i as i32;
            let ids = input_ids(&[token], &device).unwrap();
            let ctx = ProposeContext {
                cur: token,
                cur_ids: &ids,
                history: &history,
                previous_hidden: Some(&previous),
                position,
                max_drafts: 1,
                budget_drafts: 1,
                max_rows: 1,
            };
            let mut sampler = DraftSampler {
                config: &config,
                rng: &mut rng,
                constraint: None,
                device_greedy: true,
            };
            stepped.propose(&ctx, &mut sampler).unwrap();
            let step = model
                .forward_step(&mut cache, StepRequest::last(&[token]).with_hidden(true))
                .unwrap();
            stepped
                .commit(token, &[], step.hidden.as_ref(), position + 1)
                .unwrap();
            tokens.push(token);
            rows.push(previous.clone());
            previous = last_row(step.hidden.as_ref()).unwrap().unwrap();
            history.push(token);
        }
        let rows: Vec<&Tensor> = rows.iter().collect();
        caught
            .catch_up(&tokens, Some(&Tensor::cat(&rows, 1).unwrap()), start)
            .unwrap();
        let next = input_ids(&[4], &device).unwrap();
        let position = start + tokens.len() as i32;
        let logits = |head: &MtpProposer<'_>| {
            let mut cache = head.cache().clone();
            let (logits, _) = mtp
                .step_ids(&next, &previous, 0, position, &mut cache)
                .unwrap();
            logits.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };
        let (a, b) = (logits(&caught), logits(&stepped));
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-4,
            "caught-up head drifts from the stepped one by {worst}"
        );
        // Without the catch-up the head misses the probed tokens: the logits differ.
        let mut skipped = MtpProposer::new(&mtp);
        skipped.warm(&PROMPT, out.hidden.as_ref()).unwrap();
        let c = logits(&skipped);
        let gap = c
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            gap > 1e-3,
            "fixture premise: the probed tokens change the head's state"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::the_mtp_head_caught_up_on_plain_steps_matches_one_stepped_through_them");
    }

    /// The MTP head (a proposer that wants the target's hidden rows) demotes the same way: the
    /// rest of the run is plain steps with the reference loop's greedy tokens.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn a_demoted_mtp_head_decodes_the_rest_plainly() {
        let (_cfg, model, mtp) = text_model_with_mtp();
        let config = greedy(40);
        let expected = reference(&model, &PROMPT, &config).tokens;
        let mut head = MtpProposer::new(&mtp);
        let run = monitored(&model, &mut head, &config, 2, AUTO);
        assert_eq!(run.output.tokens, expected);
        assert_eq!(
            run.stats.accepted, 0,
            "fixture premise: the random head never pays"
        );
        assert_eq!(run.record.speculative_demoted_at, Some(DEMOTED_AT as u64));
        assert_eq!(run.record.proposer, ProposerKind::Mtp);
        assert_forward_accounting("mtp", &run);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::a_demoted_mtp_head_decodes_the_rest_plainly");
    }

    /// A proposer that logs what it drafts at each position, and proposes the plain continuation
    /// `expected` instead once `right_from` tokens are generated.
    struct Logged<P> {
        inner: P,
        expected: Vec<i32>,
        right_from: usize,
        drafted: std::collections::BTreeMap<usize, Vec<i32>>,
    }

    impl<P: Proposer> Proposer for Logged<P> {
        fn kind(&self) -> ProposerKind {
            self.inner.kind()
        }
        fn wants_hidden(&self) -> bool {
            self.inner.wants_hidden()
        }
        fn vocab_size(&self) -> Option<usize> {
            self.inner.vocab_size()
        }
        fn warm(&mut self, prompt: &[i32], hidden: Option<&Tensor>) -> Result<()> {
            self.inner.warm(prompt, hidden)
        }
        fn propose(
            &mut self,
            ctx: &ProposeContext<'_>,
            sampler: &mut DraftSampler<'_, '_>,
        ) -> Result<Proposal> {
            let proposal = self.inner.propose(ctx, sampler)?;
            let drafts = match proposal.drafts.as_ref().expect("a linear proposal") {
                Drafts::Host(drafts) => drafts.clone(),
                Drafts::Device(ids) => {
                    let ids: Vec<u32> = ids.flatten_all()?.to_vec1()?;
                    ids.into_iter().map(|id| id as i32).collect()
                }
            };
            let at = ctx.history.len() - PROMPT.len();
            self.drafted.insert(at, drafts);
            if at < self.right_from {
                return Ok(proposal);
            }
            let right = self.expected[at..].iter().copied().take(ctx.max_drafts);
            Ok(Proposal {
                drafts: Some(Drafts::Host(right.collect())),
                ..Proposal::default()
            })
        }
        fn commit(
            &mut self,
            cur: i32,
            accepted: &[i32],
            hidden: Option<&Tensor>,
            position: i32,
        ) -> Result<()> {
            self.inner.commit(cur, accepted, hidden, position)
        }
        fn catch_up(&mut self, tokens: &[i32], rows: Option<&Tensor>, at: i32) -> Result<()> {
            self.inner.catch_up(tokens, rows, at)
        }
    }

    /// SW-7386: `proposer` losing, paused and tried again under `auto` drafts at every position
    /// what it drafts there when it proposes at each step — its state missed nothing — and the
    /// output is the plain loop's. With `right_from` the drafts are right from there on: the run
    /// then ends drafting.
    fn assert_state_survives_a_pause<M: StepModel, P: Proposer>(
        case: &str,
        model: &M,
        proposer: impl Fn() -> P,
        right_from: Option<usize>,
    ) {
        // The fixture holds 128 positions.
        let mut config = greedy(112);
        // Without a penalty the fixture soon repeats one token.
        config.sampling.repetition_penalty = 1.5;
        config.sampling.repetition_context = 64;
        let plain = run(model, &mut NoProposer, &PROMPT, &config, 0);
        let expected = plain.output.tokens;
        let logged = |right_from| Logged {
            inner: proposer(),
            expected: expected.clone(),
            right_from,
            drafted: Default::default(),
        };
        let mut always = logged(usize::MAX);
        let fixed = run(model, &mut always, &PROMPT, &config, 2);
        assert_eq!(fixed.output.tokens, expected, "{case}");
        let mut paused = logged(right_from.unwrap_or(usize::MAX));
        // A step that costs more than its tokens could ever gain keeps losing.
        let ratio = if right_from.is_some() { 1.5 } else { 3.5 };
        let auto = timed_run(model, &mut paused, &config, 2, ratio);
        assert_eq!(auto.output.tokens, expected, "{case}");
        assert_eq!(
            auto.record.speculative_demoted_at.is_none(),
            right_from.is_some(),
            "{case}"
        );
        let positions: Vec<usize> = paused.drafted.keys().copied().collect();
        let pause = positions
            .windows(2)
            .find(|w| w[1] > w[0] + 40)
            .unwrap_or_else(|| panic!("{case}: no pause in {positions:?}"))[1];
        let compared: Vec<&Vec<i32>> = paused
            .drafted
            .range(pause..107)
            .filter_map(|(at, drafts)| {
                let fixed = always.drafted.get(at)?;
                assert_eq!(drafts, fixed, "{case}: after {at} tokens");
                Some(drafts)
            })
            .collect();
        assert!(compared.len() >= 2, "{case}: {positions:?}");
        assert!(
            compared.iter().any(|drafts| *drafts != compared[0]),
            "{case}: fixture premise: the drafts depend on the state"
        );
    }

    /// SW-7386: the real proposers come out of a pause with the state they would have had.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn real_proposers_keep_their_state_across_a_pause() {
        use crate::decode::{BlockDraftProposer, TappedQwen35};
        use crate::models::block_draft::tests::{tiny_draft, tiny_target};

        let (_cfg, model, mtp) = text_model_with_mtp();
        let head = || MtpProposer::new(&mtp);
        assert_state_survives_a_pause("mtp", &model, head, Some(60));

        let (_cfg, target) = text_model();
        let (_cfg, draft) = text_model_with_layers(6);
        let draft = || DraftModelProposer::new(&draft, PROMPT.len() + 112, 2);
        assert_state_survives_a_pause("draft model", &target, draft, None);

        let model = tiny_target();
        for format in [
            core_llm::BlockDraftFormat::DSpine,
            core_llm::BlockDraftFormat::DFlash2,
        ] {
            let draft = tiny_draft(format, None);
            let target = TappedQwen35::for_draft(&model, &draft);
            let block = || BlockDraftProposer::new(&draft, &model);
            assert_state_survives_a_pause(&format!("{format:?}"), &target, block, Some(60));
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED decode::engine::tests::real_proposers_keep_their_state_across_a_pause");
    }

    #[test]
    fn draft_sampler_sparse_candidates_match_dense_host_without_allocating_vocab() {
        use crate::primitives::host_sync::sampler_counters;

        struct OddForbidden(Vec<bool>);
        impl ConstraintMask for OddForbidden {
            fn allowed(&mut self) -> &[bool] {
                &self.0
            }
            fn accept(&mut self, _: i32) {}
        }
        impl RewindableConstraintMask for OddForbidden {
            fn checkpoint(&self) -> usize {
                0
            }
            fn rewind(&mut self, _: usize) {}
        }

        const WIDTH: usize = 248_320;
        let candidates = [248_319i32, 7, 99_999, 1_024];
        let scores = [0.5f32, 2.4, 2.4, -1.2];
        let history = [7, 99_999, 7, 12];
        let mut allowed_vec = vec![true; WIDTH];
        allowed_vec[99_999] = false;

        let dense_logits = {
            let mut row = vec![f32::NEG_INFINITY; WIDTH];
            for (&t, &s) in candidates.iter().zip(&scores) {
                row[t as usize] = s;
            }
            Tensor::from_vec(row, (1, WIDTH), &Device::Cpu).unwrap()
        };

        let configs = [
            GenerationConfig {
                max_new_tokens: 4,
                sampling: SamplingParams::default(),
                seed: Some(11),
                stop_tokens: Vec::new(),
            },
            GenerationConfig {
                max_new_tokens: 4,
                sampling: SamplingParams {
                    temperature: 0.0,
                    repetition_penalty: 1.5,
                    repetition_context: 16,
                    presence_penalty: 0.6,
                    ..Default::default()
                },
                seed: Some(11),
                stop_tokens: Vec::new(),
            },
            GenerationConfig {
                max_new_tokens: 4,
                sampling: SamplingParams {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 3,
                    repetition_penalty: 1.35,
                    repetition_context: 16,
                    presence_penalty: 0.4,
                    ..Default::default()
                },
                seed: Some(77),
                stop_tokens: Vec::new(),
            },
        ];

        for cfg in &configs {
            for constrained in [false, true] {
                let before = sampler_counters();
                let mut mask = OddForbidden(allowed_vec.clone());
                let mut rng = SplitMix64::new(cfg.seed.unwrap());
                let mut ds = DraftSampler {
                    config: cfg,
                    rng: &mut rng,
                    constraint: constrained
                        .then_some(&mut mask as &mut dyn RewindableConstraintMask),
                    device_greedy: false,
                };
                if cfg.sampling.temperature > 0.0 {
                    let sparse_q = ds
                        .among_distribution(&candidates, &scores, WIDTH, &history)
                        .unwrap()
                        .unwrap();
                    let after_q = sampler_counters();
                    assert_eq!(
                        after_q.logits_to_host - before.logits_to_host,
                        0,
                        "sparse distribution never pulls vocab logits"
                    );
                    let dense_q: Vec<(i32, f32)> = crate::primitives::sampler::shaped_candidates(
                        &dense_logits,
                        &history,
                        &cfg.sampling,
                        constrained.then_some(allowed_vec.as_slice()),
                    )
                    .unwrap()
                    .into_iter()
                    .filter(|x| x.1 > 0.0)
                    .collect();
                    assert_eq!(sparse_q, dense_q, "{cfg:?} constrained={constrained}");
                }
                let before_draw = sampler_counters();
                let sparse_draw = ds
                    .sample_among(&candidates, &scores, WIDTH, &history)
                    .unwrap()
                    .unwrap();
                let after = sampler_counters();
                assert_eq!(
                    after.logits_to_host - before_draw.logits_to_host,
                    0,
                    "sparse candidate selection never pulls vocab logits"
                );

                let mut ref_rng = SplitMix64::new(cfg.seed.unwrap());
                let ref_draw = crate::primitives::sampler::sample_host(
                    &dense_logits,
                    &history,
                    &cfg.sampling,
                    &mut ref_rng,
                    constrained.then_some(allowed_vec.as_slice()),
                )
                .unwrap();
                assert_eq!(sparse_draw.0, ref_draw, "{cfg:?} constrained={constrained}");
            }
        }

        // No candidate allowed by constraint -> Ok(None) cleanly.
        let mut none_allowed = OddForbidden(vec![false; WIDTH]);
        let mut rng = SplitMix64::new(1);
        let mut ds = DraftSampler {
            config: &configs[2],
            rng: &mut rng,
            constraint: Some(&mut none_allowed),
            device_greedy: false,
        };
        assert!(ds
            .among_distribution(&candidates, &scores, WIDTH, &history)
            .unwrap()
            .is_none());
        assert!(ds
            .sample_among(&candidates, &scores, WIDTH, &history)
            .unwrap()
            .is_none());
    }

    /// A JSON constraint the engine can rewind.
    pub(super) struct RewindableJson<'a> {
        inner: core_llm::JsonConstraint<'a>,
        accepted: Vec<i32>,
        packed: Vec<u32>,
    }
    impl<'a> RewindableJson<'a> {
        pub(super) fn new(
            constraint: &core_llm::Constraint,
            table: &'a core_llm::ConstraintDecodeTable,
            stop: u32,
        ) -> Self {
            Self {
                inner: core_llm::JsonConstraint::for_constraint(constraint, table, [stop]),
                accepted: Vec::new(),
                packed: vec![0u32; table.pieces.len().div_ceil(32)],
            }
        }
    }
    impl ConstraintMask for RewindableJson<'_> {
        fn allowed(&mut self) -> &[bool] {
            self.inner.allowed()
        }
        fn allowed_packed_cached(&mut self, vocab: usize) -> (Cow<'_, [u32]>, Option<u64>, bool) {
            let (p, id, any) = self.inner.allowed_packed_with_id();
            let need = vocab.div_ceil(32);
            if p.len() == need {
                return (Cow::Borrowed(p), Some(id), any);
            }
            self.packed.clear();
            self.packed.extend_from_slice(&p[..p.len().min(need)]);
            self.packed.resize(need, 0);
            let any = core_llm::mask_has_any_allowed(&self.packed, vocab);
            (Cow::Borrowed(&self.packed), Some(id), any)
        }
        fn accept(&mut self, token: i32) {
            self.inner.accept(token as u32);
            self.accepted.push(token);
        }
    }
    impl RewindableConstraintMask for RewindableJson<'_> {
        fn checkpoint(&self) -> usize {
            self.accepted.len()
        }
        fn rewind(&mut self, checkpoint: usize) {
            if checkpoint == self.accepted.len() {
                return;
            }
            self.accepted.truncate(checkpoint);
            self.inner.restart();
            for &t in &self.accepted {
                self.inner.accept(t as u32);
            }
        }
        fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
            self.inner.forced_tokens(max_len)
        }
    }

    #[test]
    fn forced_tokens_jump_forward_preserves_exact_distribution_and_cuts_forwards() {
        use core_llm::{Constraint, ConstraintDecodeTable, JsonSchema};
        use std::collections::HashSet;

        // Schema with deterministic chains AND consecutive two-way branches ({3,4} then {5,6})
        // so both forced jump-forward AND non-forced propose/catch_up/rollback execute:
        //  0: "{\"a\":\""
        //  1: "yes\""
        //  2: ",\"b\":\""
        //  3: "p"
        //  4: "q"
        //  5: "x\""
        //  6: "y\""
        //  7: "}"
        //  8: "" (stop / EOS)
        let schema = JsonSchema::compile(&serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "string", "const": "yes"},
                "b": {"type": "string", "enum": ["px", "py", "qx", "qy"]}
            },
            "required": ["a", "b"],
            "additionalProperties": false
        }))
        .unwrap();
        let pieces = [
            "{\"a\":\"",
            "yes\"",
            ",\"b\":\"",
            "p",
            "q",
            "x\"",
            "y\"",
            "}",
            "",
        ];
        let table = ConstraintDecodeTable::new(
            pieces.iter().map(|s| (*s).to_string()).collect(),
            HashSet::from([8u32]),
        );

        // Target model returning fixed non-uniform logits over [3, 4] and equal logits elsewhere,
        // recording target forwards and exposing sequential hidden rows [1, n, 1].
        #[derive(Clone, Default)]
        struct MockCache {
            len: i32,
            history: Vec<i32>,
        }
        impl DecodeCache for MockCache {
            fn len(&self) -> i32 {
                self.len
            }
            fn rollback_to(&mut self, len: i32) -> Result<()> {
                self.len = len;
                self.history.truncate(len as usize);
                Ok(())
            }
            fn reset(&mut self) {
                self.len = 0;
                self.history.clear();
            }
            fn memory(&self) -> CacheMemory {
                CacheMemory::default()
            }
        }
        struct FixedJsonMock {
            logits_row: Vec<f32>,
            forwards: Cell<usize>,
        }
        impl StepModel for FixedJsonMock {
            type Cache = MockCache;
            fn new_cache(&self) -> MockCache {
                MockCache::default()
            }
            fn device(&self) -> &Device {
                &Device::Cpu
            }
            fn vocab_size(&self) -> usize {
                9
            }
            fn forward_step(
                &self,
                cache: &mut MockCache,
                request: StepRequest<'_>,
            ) -> Result<StepOutput> {
                self.forwards.set(self.forwards.get() + 1);
                let n = request.len()?;
                let start = cache.len;
                cache.len += n as i32;
                let mut rows = Vec::with_capacity(n * 9);
                for _ in 0..n {
                    rows.extend_from_slice(&self.logits_row);
                }
                let all = Tensor::from_vec(rows, (1, n, 9), &Device::Cpu)?;
                let logits = match request.scope {
                    LogitsScope::All => all,
                    LogitsScope::Last => all.narrow(1, n - 1, 1)?.reshape((1, 9))?,
                };
                let hidden = request.want_hidden.then(|| {
                    let h: Vec<f32> = (0..n).map(|i| (start + i as i32) as f32).collect();
                    Tensor::from_vec(h, (1, n, 1), &Device::Cpu).unwrap()
                });
                Ok(StepOutput { logits, hidden })
            }
        }

        // Stateful MTP-like proposer that verifies contiguous hidden positions across
        // forced-jump deferrals and rejects on branches (draft=3) so mixed accept/reject/catch-up
        // paths execute under jump-forward.
        struct StatefulMtpMock {
            positions: Vec<i32>,
            propose_calls: usize,
            catchup_calls: usize,
        }
        impl Proposer for StatefulMtpMock {
            fn kind(&self) -> ProposerKind {
                ProposerKind::Mtp
            }
            fn wants_hidden(&self) -> bool {
                true
            }
            fn warm(&mut self, prompt: &[i32], _: Option<&Tensor>) -> Result<()> {
                for pos in 1..prompt.len() {
                    self.positions.push(pos as i32);
                }
                Ok(())
            }
            fn propose(
                &mut self,
                ctx: &ProposeContext<'_>,
                sampler: &mut DraftSampler<'_, '_>,
            ) -> Result<Proposal> {
                assert_eq!(
                    self.positions.last().map(|p| p + 1),
                    Some(ctx.position),
                    "stateful proposer caught up to cur's position before propose"
                );
                self.propose_calls += 1;
                // Intentionally draft `[5]` at the second branch (`"x\""`) so when target draws
                // `"y\""` it rejects at draft 0 and rolls back cleanly.
                let drafts = vec![5; 1.min(ctx.max_drafts)];
                let dists = if sampler.greedy() {
                    Vec::new()
                } else {
                    vec![vec![(5, 1.0)]]
                };
                Ok(Proposal {
                    drafts: Some(Drafts::Host(drafts)),
                    dists,
                    device_draft_logits: Vec::new(),
                })
            }
            fn commit(
                &mut self,
                _: i32,
                _: &[i32],
                kept_hidden: Option<&Tensor>,
                position: i32,
            ) -> Result<()> {
                let h = kept_hidden.unwrap().flatten_all()?.to_vec1::<f32>()?;
                for (i, x) in h.iter().enumerate() {
                    let expected_h = position - 1 + i as i32;
                    assert_eq!(*x as i32, expected_h);
                    self.positions.push(expected_h);
                }
                Ok(())
            }
            fn catch_up(
                &mut self,
                tokens: &[i32],
                preceding: Option<&Tensor>,
                position: i32,
            ) -> Result<()> {
                self.catchup_calls += 1;
                let h = preceding.unwrap().flatten_all()?.to_vec1::<f32>()?;
                assert_eq!(h.len(), tokens.len());
                for (i, x) in h.iter().enumerate() {
                    let expected_h = position - 1 + i as i32;
                    assert_eq!(*x as i32, expected_h);
                    self.positions.push(position + i as i32);
                }
                Ok(())
            }
        }

        let constraint_spec = Constraint::JsonSchema(schema);
        // Logits prefer id 4 ("q") over id 3 ("p") and id 6 ("y\"") over id 5 ("x\"").
        let model = FixedJsonMock {
            logits_row: vec![0.0, 0.0, 0.0, 1.4, 2.2, 1.4, 2.2, 0.0, 0.0],
            forwards: Cell::new(0),
        };
        let prompt = [8i32];

        // 1. Greedy parity + forward reduction + JsonMask state invariance.
        let mut greedy_cfg = greedy(12);
        greedy_cfg.stop_tokens = vec![8];
        let mut mask_plain = RewindableJson::new(&constraint_spec, &table, 8);
        model.forwards.set(0);
        let plain = generate_speculative(
            &model,
            &mut NoProposer,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_cfg,
            0,
            &CancelFlag::new(),
            &mut |_| {},
            Some(&mut mask_plain),
        )
        .unwrap();
        let plain_fwds = model.forwards.get();
        assert_eq!(plain.output.tokens, vec![0, 1, 2, 4, 6, 7]);
        assert_eq!(plain.output.finish_reason, FinishReason::StopToken);

        let mut mask_jump = RewindableJson::new(&constraint_spec, &table, 8);
        let mut mtp = StatefulMtpMock {
            positions: Vec::new(),
            propose_calls: 0,
            catchup_calls: 0,
        };
        model.forwards.set(0);
        let jumped = generate_speculative(
            &model,
            &mut mtp,
            SpeculativePrompt::Tokens(&prompt),
            &greedy_cfg,
            4,
            &CancelFlag::new(),
            &mut |_| {},
            Some(&mut mask_jump),
        )
        .unwrap();
        let jumped_fwds = model.forwards.get();
        assert_eq!(jumped.output.tokens, plain.output.tokens);
        assert_eq!(jumped.output.finish_reason, FinishReason::StopToken);
        assert!(
            jumped_fwds < plain_fwds,
            "expected fewer forwards with jump-forward: jumped {jumped_fwds} vs plain {plain_fwds}"
        );
        assert!(mtp.catchup_calls > 0 && mtp.propose_calls > 0);
        // Tokens 1..4 fed via catch_up & commit before final jump step (whose StopToken exit ends before next step).
        assert_eq!(mtp.positions, vec![1, 2, 3, 4]);

        // 2. Budget clamp + stop-token inside/at end of forced span.
        let mut clamped_cfg = greedy(3);
        clamped_cfg.stop_tokens = vec![8];
        let mut mask_clamp = RewindableJson::new(&constraint_spec, &table, 8);
        let clamped = generate_speculative(
            &model,
            &mut NgramProposer::default(),
            SpeculativePrompt::Tokens(&prompt),
            &clamped_cfg,
            4,
            &CancelFlag::new(),
            &mut |_| {},
            Some(&mut mask_clamp),
        )
        .unwrap();
        assert_eq!(clamped.output.tokens, vec![0, 1, 2]);
        assert_eq!(clamped.output.finish_reason, FinishReason::MaxTokens);

        // 3. Stochastic (T=0.4, top_p=0.9) distribution parity: constrained branch distribution
        //    under jump-forward matches NoProposer target distribution.
        let mut stoch_cfg = GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams {
                temperature: 0.4,
                top_p: 0.9,
                ..Default::default()
            },
            seed: Some(0),
            stop_tokens: vec![8],
        };
        let p_diff = (2.2f64 - 1.4f64) / 0.4f64;
        let expected_p_ok = p_diff.exp() / (1.0 + p_diff.exp());
        // Verify top_p = 0.9 keeps both tokens since expected_p_ok ~= 0.8808 < 0.9!
        assert!(expected_p_ok < 0.9 && expected_p_ok > 0.85);

        let trials = 600usize;
        let mut ok_plain = 0usize;
        let mut ok_jump = 0usize;
        for seed in 0..trials {
            stoch_cfg.seed = Some(10_000 + seed as u64);
            let mut mp = RewindableJson::new(&constraint_spec, &table, 8);
            let rp = generate_speculative(
                &model,
                &mut NoProposer,
                SpeculativePrompt::Tokens(&prompt),
                &stoch_cfg,
                0,
                &CancelFlag::new(),
                &mut |_| {},
                Some(&mut mp),
            )
            .unwrap();
            assert!(
                rp.output.tokens.len() == 6
                    && rp.output.tokens[..3] == [0, 1, 2]
                    && (rp.output.tokens[3] == 3 || rp.output.tokens[3] == 4)
                    && (rp.output.tokens[4] == 5 || rp.output.tokens[4] == 6)
                    && rp.output.tokens[5] == 7,
                "unexpected plain JSON tokens: {:?}",
                rp.output.tokens
            );
            if rp.output.tokens[3] == 4 {
                ok_plain += 1;
            }

            let mut mj = RewindableJson::new(&constraint_spec, &table, 8);
            model.forwards.set(0);
            let rj = generate_speculative(
                &model,
                &mut NgramProposer::default(),
                SpeculativePrompt::Tokens(&prompt),
                &stoch_cfg,
                4,
                &CancelFlag::new(),
                &mut |_| {},
                Some(&mut mj),
            )
            .unwrap();
            assert!(
                rj.output.tokens.len() == 6
                    && rj.output.tokens[..3] == [0, 1, 2]
                    && (rj.output.tokens[3] == 3 || rj.output.tokens[3] == 4)
                    && (rj.output.tokens[4] == 5 || rj.output.tokens[4] == 6)
                    && rj.output.tokens[5] == 7,
                "unexpected jump JSON tokens: {:?}",
                rj.output.tokens
            );
            assert!(model.forwards.get() <= 4);
            if rj.output.tokens[3] == 4 {
                ok_jump += 1;
            }
        }
        let exp = trials as f64 * expected_p_ok;
        let chi2 = ((ok_jump as f64 - exp).powi(2) / exp)
            + (((trials - ok_jump) as f64 - (trials as f64 - exp)).powi(2) / (trials as f64 - exp));
        assert!(
            chi2 < 10.83,
            "stochastic jump-forward distribution drift: ok_jump={ok_jump}, ok_plain={ok_plain}, exp={exp:.1}, chi2={chi2:.2}"
        );
    }
}

#[cfg(test)]
mod adaptive_tests;
#[cfg(test)]
pub(crate) mod tree_tests;
