//! The block-draft proposer (epic SW-F360, stories SW-7193 and SW-7194): a block draft
//! ([`BlockDraft`] — DSpine or DFlash2, as the checkpoint's `architectures` name it) proposing a
//! whole block per step from the target's hidden rows (Qwen35 or Qwen4) at its `target_layer_ids`,
//! verified by the engine's ordinary linear verifier and rolled back through the hybrid's checkpoint ring
//! ([`CheckpointRingRollback`]).
//!
//! The target side is [`TappedQwen35`]: the Qwen35 hybrid whose hidden rows, when a proposer asks
//! for them, are the **tapped** layers' rows rather than the final-normalized rows — so the
//! engine, the prefix-cache prefill and the rollback are the unchanged ones, and every row the
//! engine hands the proposer (the prompt's at warm-up, `[cur, accepted…]` at each commit) is a
//! row the draft reads.
//!
//! ## Tree verification (SW-7196)
//! Under a tree request the proposer hands the verifier a candidate **tree**
//! ([`Proposer::propose_tree`]) built from the same draft forward, and the target verifies it in
//! one tree forward ([`TappedQwen35`]'s tree methods return the tapped rows of every tree row).
//! The engine keeps the accepted branch only, so a commit appends the accepted branch's tapped
//! rows to the draft's context — the context a draft that only ever saw the accepted path holds —
//! and an aborted tree step never reaches the proposer.
//!
//! Neither format's block reads a drafted token: the block is `[anchor, mask × …]` and the draft
//! rows depend only on the context. A row's dependence on the path is entirely its score table's
//! sender column — row `i`'s candidates scored for each candidate of row `i - 1`. So every branch
//! through the candidate lattice has its exact proposal distribution in the one table, for the
//! causal DSpine as for the non-causal DFlash2: a branch is scored per its own parent, never from
//! the greedy path, and no branch needs a second draft forward.

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::{Array, Dtype};

use core_llm::{build_lattice_tree, DraftLattice, DraftTree, ProposerKind};

use crate::decode::engine::{
    seq_rows, CheckpointRingRollback, DraftSampler, Drafts, LogitsScope, Proposal, ProposeContext,
    Proposer, SpeculativeTarget, TargetOutput, TreeInputs, TruncateRollback,
};
use crate::error::{Error, Result};
use crate::models::{
    BlockDraft, BlockDraftContext, BlockDraftPrefixSnapshot, CausalLm, Qwen35Cache, Qwen35Model,
};
use crate::primitives::input_ids;
use crate::primitives::kv_cache::ContiguousKvCache;
use crate::primitives::projection::Projection;

/// The target model operations a [`BlockDraftProposer`] needs beside [`SpeculativeTarget`]:
/// embedding a block `[anchor, mask × …]` and scoring draft rows against the target's LM head.
///
/// For Gemma 4 (`TappedCausalLm`), embeddings are **raw unscaled** `embed_tokens.weight` (NO
/// `sqrt(hidden_size)`) and LM head logits are **raw unsoftcapped** (NO `final_logit_softcapping`)
/// per RedHatAI's `DFlash2DraftModel` contract (SW-7413).
pub trait BlockDraftHost {
    /// Embed block token ids `[1, T]` → `[1, T, hidden]` for the draft's block forward.
    fn embed_for_block_draft(&self, ids: &Array) -> Result<Array>;
    /// Score normalized draft rows `[n, hidden]` → `[n, vocab]` through the target's LM head.
    fn lm_head_for_block_draft(&self, rows: &Array) -> Result<Array>;
    /// Gather dense rows of the target's LM head by token id (DSpine refinement).
    fn lm_head_rows_for_block_draft(&self, ids: &Array) -> Result<Array>;
    /// Target vocabulary width.
    fn vocab_size_for_block_draft(&self) -> usize;
}

/// The Qwen35 hybrid or Qwen4 as a block draft's target: its hidden rows are the outputs of `layers`
/// (0-based; of Qwen4's four streams, what the next layer's attention reads), concatenated, and a
/// forward returns at most the last `keep` of them (the draft's context window, E5 — a long prefill
/// never holds every prompt row's taps).
pub struct TappedQwen35<'m> {
    /// The target.
    pub model: &'m Qwen35Model,
    /// The layers whose outputs the draft reads.
    pub layers: Vec<usize>,
    /// The most rows a forward returns (`None`: all).
    pub keep: Option<usize>,
}

impl<'m> TappedQwen35<'m> {
    /// `model` tapped for `draft`.
    pub fn for_draft(model: &'m Qwen35Model, draft: &BlockDraft) -> Self {
        Self {
            model,
            layers: draft.config().target_layer_ids.clone(),
            keep: draft.config().context_rows(),
        }
    }
}

impl SpeculativeTarget for TappedQwen35<'_> {
    type Cache = Qwen35Cache;
    type Rollback = CheckpointRingRollback;

    fn new_cache(&self) -> Qwen35Cache {
        Qwen35Model::new_cache(self.model)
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
        if !want_hidden {
            return SpeculativeTarget::forward(self.model, cache, ids, rope_offset, scope, false);
        }
        let out = self.model.forward_tapped(
            ids,
            cache,
            rope_offset,
            &self.layers,
            self.keep,
            scope == LogitsScope::All,
        );
        // As the plain hybrid target: a forward that failed part-way drops a pending boundary
        // capture its later layers never reached.
        if out.is_err() {
            cache.clear_boundary_capture();
        }
        let (hidden, logits) = out?;
        Ok(TargetOutput {
            logits,
            hidden: Some(hidden),
        })
    }

    fn attention_label(&self) -> &'static str {
        "gqa"
    }

    fn tree_unsupported(&self, cache: &Qwen35Cache) -> Option<String> {
        SpeculativeTarget::tree_unsupported(self.model, cache)
    }

    fn tree_mask_dtype(&self) -> Dtype {
        SpeculativeTarget::tree_mask_dtype(self.model)
    }

    /// The hybrid's tree forward; with hidden rows asked for, they are every tree row's taps (the
    /// window cap does not apply: a tree carries at most the anchor and sixteen rows).
    fn forward_tree(
        &self,
        cache: &mut Qwen35Cache,
        inputs: &TreeInputs,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        if !want_hidden {
            return SpeculativeTarget::forward_tree(self.model, cache, inputs, false);
        }
        let plan = std::sync::Arc::new(crate::primitives::gated_delta::TreePlan::from_parents(
            &inputs.parents,
        ));
        let (logits, hidden) = self.model.forward_tree_tapped(
            &inputs.ids,
            cache,
            &inputs.positions,
            plan,
            &inputs.mask,
            &self.layers,
        )?;
        MlxExecPolicy::new().materialize_all([&hidden, &logits])?;
        Ok(TargetOutput {
            logits,
            hidden: Some(hidden),
        })
    }

    fn commit_tree(&self, cache: &mut Qwen35Cache, base: i32, path: &[usize]) -> Result<()> {
        SpeculativeTarget::commit_tree(self.model, cache, base, path)
    }

    fn abort_tree(&self, cache: &mut Qwen35Cache, base: i32) -> Result<()> {
        SpeculativeTarget::abort_tree(self.model, cache, base)
    }

    fn tree_workspace_bytes(&self, cache: &Qwen35Cache) -> u64 {
        SpeculativeTarget::tree_workspace_bytes(self.model, cache)
    }
}

impl BlockDraftHost for Qwen35Model {
    fn embed_for_block_draft(&self, ids: &Array) -> Result<Array> {
        self.embed_input_ids(ids)
    }

    fn lm_head_for_block_draft(&self, rows: &Array) -> Result<Array> {
        self.lm_head(rows)
    }

    fn lm_head_rows_for_block_draft(&self, ids: &Array) -> Result<Array> {
        self.lm_head_rows(ids)
    }

    fn vocab_size_for_block_draft(&self) -> usize {
        self.config().vocab_size as usize
    }
}

impl BlockDraftHost for TappedQwen35<'_> {
    fn embed_for_block_draft(&self, ids: &Array) -> Result<Array> {
        self.model.embed_input_ids(ids)
    }

    fn lm_head_for_block_draft(&self, rows: &Array) -> Result<Array> {
        self.model.lm_head(rows)
    }

    fn lm_head_rows_for_block_draft(&self, ids: &Array) -> Result<Array> {
        self.model.lm_head_rows(ids)
    }

    fn vocab_size_for_block_draft(&self) -> usize {
        self.model.config().vocab_size as usize
    }
}

/// A Gemma 4 or Glimmer [`CausalLm`] as a block draft's target. Its hidden rows are the
/// pre-final-norm decoder outputs of `layers` (0-based, mapped from 1-based
/// `aux_hidden_state_layer_ids`), concatenated, capped at the last `keep` rows (E5).
pub struct TappedCausalLm<'m> {
    /// The target decoder.
    pub model: &'m CausalLm,
    /// The 0-based decoder layer indices whose outputs the draft reads.
    pub layers: Vec<usize>,
    /// The most rows a forward returns (`None`: all).
    pub keep: Option<usize>,
}

impl<'m> TappedCausalLm<'m> {
    /// `model` tapped for `draft`.
    pub fn for_draft(model: &'m CausalLm, draft: &BlockDraft) -> Self {
        Self {
            model,
            layers: draft.config().target_layer_ids.clone(),
            keep: draft.config().context_rows(),
        }
    }
}

impl SpeculativeTarget for TappedCausalLm<'_> {
    type Cache = ContiguousKvCache;
    type Rollback = TruncateRollback;

    fn inclusive_stops(&self) -> &'static [u32] {
        self.model.inclusive_stops()
    }

    fn new_cache(&self) -> ContiguousKvCache {
        CausalLm::new_cache(self.model)
    }

    fn cache_len(&self, cache: &ContiguousKvCache) -> i32 {
        SpeculativeTarget::cache_len(self.model, cache)
    }

    fn rollback(&self, width: usize) -> TruncateRollback {
        SpeculativeTarget::rollback(self.model, width)
    }

    #[cfg(all(test, feature = "model-inference-proof"))]
    fn linear_verify_per_row(&self) -> bool {
        crate::provider::glimmer_draft_proof::q8_parity::serial()
    }

    fn forward(
        &self,
        cache: &mut ContiguousKvCache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        if !want_hidden {
            return SpeculativeTarget::forward(self.model, cache, ids, rope_offset, scope, false);
        }
        #[cfg(all(test, feature = "model-inference-proof"))]
        let snapshot = if scope == LogitsScope::All && ids.shape() == [1, 2] {
            crate::provider::glimmer_draft_proof::q8_parity::snapshot(cache, rope_offset)
        } else {
            None
        };
        let mut forward = || {
            self.model.forward_tapped(
                ids,
                cache,
                rope_offset,
                &self.layers,
                self.keep,
                scope == LogitsScope::All,
            )
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        let (hidden, logits) = {
            if scope == LogitsScope::All && ids.shape() == [1, 2] {
                crate::provider::glimmer_draft_proof::q8_parity::geometry::pair(
                    rope_offset,
                    forward,
                )?
            } else {
                forward()?
            }
        };
        #[cfg(not(all(test, feature = "model-inference-proof")))]
        let (hidden, logits) = forward()?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(seed) = snapshot {
            crate::provider::glimmer_draft_proof::q8_parity::compare(
                self, seed, cache, ids, &hidden, &logits,
            )?;
        }
        Ok(TargetOutput {
            logits,
            hidden: Some(hidden),
        })
    }

    fn attention_label(&self) -> &'static str {
        SpeculativeTarget::attention_label(self.model)
    }

    fn tree_unsupported(&self, cache: &ContiguousKvCache) -> Option<String> {
        SpeculativeTarget::tree_unsupported(self.model, cache)
    }

    fn tree_mask_dtype(&self) -> Dtype {
        SpeculativeTarget::tree_mask_dtype(self.model)
    }

    fn forward_tree(
        &self,
        cache: &mut ContiguousKvCache,
        inputs: &TreeInputs,
        want_hidden: bool,
    ) -> Result<TargetOutput> {
        SpeculativeTarget::forward_tree(self.model, cache, inputs, want_hidden)
    }

    fn commit_tree(&self, cache: &mut ContiguousKvCache, base: i32, path: &[usize]) -> Result<()> {
        SpeculativeTarget::commit_tree(self.model, cache, base, path)
    }

    fn abort_tree(&self, cache: &mut ContiguousKvCache, base: i32) -> Result<()> {
        SpeculativeTarget::abort_tree(self.model, cache, base)
    }

    fn tree_workspace_bytes(&self, cache: &ContiguousKvCache) -> u64 {
        SpeculativeTarget::tree_workspace_bytes(self.model, cache)
    }
}

impl BlockDraftHost for TappedCausalLm<'_> {
    fn embed_for_block_draft(&self, ids: &Array) -> Result<Array> {
        // CRITICAL (SW-7413): RedHatAI DFlash2 consumes RAW unscaled `embed_tokens.weight`.
        self.model.embed_raw(ids)
    }

    fn lm_head_for_block_draft(&self, rows: &Array) -> Result<Array> {
        // CRITICAL (SW-7413): RedHatAI DFlash2 applies NO `final_logit_softcapping`.
        self.model.lm_head_raw(rows)
    }

    fn lm_head_rows_for_block_draft(&self, ids: &Array) -> Result<Array> {
        self.model.lm_head_rows(ids)
    }

    fn vocab_size_for_block_draft(&self) -> usize {
        self.model.config().vocab_size as usize
    }
}

/// A block draft as the engine's proposer over a [`TappedQwen35`] target, whichever its format:
/// both yield per-row candidates and a predecessor-conditioned score table
/// ([`BlockDraft::propose`]) the proposer walks into the linear proposal.
///
/// Its only state is the draft's context ([`BlockDraftContext`]): the target-confirmed rows, never a
/// draft row. A proposal reads it; a commit appends the target's rows for `[cur, accepted…]` — the
/// rows the verify forward computed for the committed tokens — so a rejection needs no rollback
/// and a rebuild is never needed: overwritten history never entered the context (E2).
pub struct BlockDraftProposer<'d> {
    draft: &'d BlockDraft,
    /// Optional quantized draft-only shadow `lm_head` for dense BF16 targets (SW-7353 AC2).
    shadow: Option<&'d Projection>,
    context: Option<BlockDraftContext>,
    context_complete: bool,
    resume: Option<BlockDraftContext>,
    capture_at: Vec<usize>,
    captured: Vec<BlockDraftPrefixSnapshot>,
    /// The last proposal's per-row candidates (top-`K` ids of each draft row, ascending; DFlash2's
    /// selector candidates) — what a tree verifier takes in place of the single chain (SW-7196).
    candidates: Vec<Vec<i32>>,
    /// The last proposal's `[rows, K, K]` score table, row-major: row `i`'s candidates scored for
    /// each candidate sender of row `i - 1`.
    table: Vec<f32>,
    /// Draft block forwards issued.
    pub draft_forwards: u64,
}

impl<'d> BlockDraftProposer<'d> {
    /// A proposer over `draft`.
    pub fn new(draft: &'d BlockDraft) -> Self {
        Self {
            draft,
            shadow: None,
            context: None,
            context_complete: false,
            resume: None,
            capture_at: Vec::new(),
            captured: Vec::new(),
            candidates: Vec::new(),
            table: Vec::new(),
            draft_forwards: 0,
        }
    }

    /// Seed the next [`warm`](Proposer::warm) from a cached prefix draft context whose
    /// `next_position()` matches the start of the newly prefilled suffix.
    pub fn resume_from(mut self, context: Option<BlockDraftContext>) -> Self {
        self.resume = context;
        self
    }

    /// Capture compact prefix-cache snapshots at each prompt position in `lens` strictly inside
    /// the warmed span during the next [`warm`](Proposer::warm).
    pub fn capture_at_many(mut self, lens: &[usize]) -> Self {
        self.capture_at = lens.to_vec();
        self
    }

    /// Take all snapshots captured during warm-up.
    pub fn take_captured_all(&mut self) -> Vec<BlockDraftPrefixSnapshot> {
        std::mem::take(&mut self.captured)
    }

    /// Snapshot the live draft context after generation (for `PrefixReuse::AnyPrefix` conversation
    /// storage), returning `Ok(None)` when the context is absent, empty, or incomplete (missing
    /// in-window history before its first row).
    pub fn snapshot_current(&self) -> Result<Option<BlockDraftPrefixSnapshot>> {
        let Some(ctx) = self.context.as_ref() else {
            return Ok(None);
        };
        let rows = ctx.rows().max(0) as usize;
        if rows == 0 {
            return Ok(None);
        }
        let keep = self.draft.config().context_rows();
        let complete = self.context_complete || keep.is_some_and(|w| rows >= w);
        if !complete {
            return Ok(None);
        }
        self.draft.snapshot_context(ctx).map(Some)
    }

    /// Warm a leading pure-text span `prompt` (with `hidden` covering the newly prefilled tail)
    /// while capturing any inner `self.capture_at` boundaries plus the endpoint snapshot at
    /// `prompt.len()` when complete, returning `(live_context_at_end, captured_snapshots)`.
    pub(crate) fn warm_prefix_and_capture_end<T: BlockDraftHost>(
        &mut self,
        target: &T,
        prompt: &[i32],
        hidden: &Array,
    ) -> Result<(BlockDraftContext, Vec<BlockDraftPrefixSnapshot>)> {
        self.warm_inner(target, prompt, Some(hidden), true)?;
        let ctx = self.context.take().ok_or_else(|| {
            Error::Msg("BlockDraftProposer: missing context after prefix warm".into())
        })?;
        let captured = self.take_captured_all();
        Ok((ctx, captured))
    }

    fn warm_inner<T: BlockDraftHost>(
        &mut self,
        _: &T,
        prompt: &[i32],
        prompt_hidden: Option<&Array>,
        capture_end: bool,
    ) -> Result<Option<Array>> {
        let hidden = prompt_hidden.ok_or_else(|| {
            Error::Msg("BlockDraftProposer: the target returned no tapped prompt rows".into())
        })?;
        let rows = hidden.shape()[1] as usize;
        let hidden_start = prompt.len().checked_sub(rows).ok_or_else(|| {
            Error::Msg(format!(
                "BlockDraftProposer: {rows} tapped rows for a {}-token prompt",
                prompt.len()
            ))
        })?;
        let (mut context, complete_history) = match self.resume.take() {
            Some(ctx) if ctx.next_position() as usize == hidden_start => (ctx, true),
            _ => (
                self.draft.new_context(hidden_start as i32),
                hidden_start == 0,
            ),
        };
        let keep = self.draft.config().context_rows();
        let can_capture_at = |len: usize| {
            complete_history || keep.is_some_and(|k| len.saturating_sub(k) >= hidden_start)
        };
        self.captured.clear();
        let mut splits: Vec<usize> = std::mem::take(&mut self.capture_at)
            .into_iter()
            .filter(|&b| b > hidden_start && b < prompt.len())
            .collect();
        splits.sort_unstable();
        splits.dedup();

        let mut cursor = hidden_start;
        for b_len in splits {
            if b_len > cursor {
                let slice = seq_rows(
                    hidden,
                    (cursor - hidden_start) as i32,
                    (b_len - cursor) as i32,
                )?;
                self.draft.append_context(&mut context, &slice)?;
                cursor = b_len;
            }
            if can_capture_at(b_len) {
                self.captured.push(self.draft.snapshot_context(&context)?);
            }
        }
        if prompt.len() > cursor {
            let tail = if cursor == hidden_start {
                hidden.clone()
            } else {
                seq_rows(
                    hidden,
                    (cursor - hidden_start) as i32,
                    (prompt.len() - cursor) as i32,
                )?
            };
            self.draft.append_context(&mut context, &tail)?;
        }
        if capture_end && can_capture_at(prompt.len()) {
            self.captured.push(self.draft.snapshot_context(&context)?);
        }
        let sync = context.arrays().next().cloned();
        self.context_complete = can_capture_at(prompt.len());
        self.context = Some(context);
        self.candidates.clear();
        self.table.clear();
        Ok(sync)
    }

    /// Use a quantized draft-only shadow `lm_head` when scoring draft proposals on a dense BF16
    /// target; target verification still uses the unmodified dense head (SW-7353 AC2).
    pub fn with_shadow_head(mut self, shadow: Option<&'d Projection>) -> Self {
        self.shadow = shadow;
        self
    }

    /// The last proposal's candidates per draft row.
    pub fn candidates(&self) -> &[Vec<i32>] {
        &self.candidates
    }

    /// The draft's context (`None` before the warm-up).
    pub fn context(&self) -> Option<&BlockDraftContext> {
        self.context.as_ref()
    }

    /// Row `row`'s scores for the sender at column `sender` of row `row - 1`.
    fn scores(&self, row: usize, sender: usize) -> &[f32] {
        let k = self.candidates.first().map_or(0, Vec::len);
        &self.table[(row * k + sender) * k..(row * k + sender + 1) * k]
    }

    fn draft_block_inputs<T: BlockDraftHost>(
        &self,
        target: &T,
        ctx: &ProposeContext<'_>,
    ) -> Result<(usize, Array, &BlockDraftContext)> {
        let draft = self.draft;
        let cfg = draft.config();
        let depth = ctx.max_drafts.min(cfg.block_size - 1);
        let len = block_len(draft.causal(), cfg.block_size, depth, ctx.budget_drafts);
        let mut block = vec![ctx.cur];
        block.resize(len, cfg.mask_token_id as i32);
        let embeds = target.embed_for_block_draft(&input_ids(&block))?;
        let context = self
            .context
            .as_ref()
            .ok_or_else(|| Error::Msg("BlockDraftProposer: propose before warm".into()))?;
        Ok((depth, embeds, context))
    }

    /// One draft block forward for the step `ctx`: stores each scored row's candidates and the
    /// score table, and returns the vocabulary width the rows are drawn over.
    fn run_draft<T: BlockDraftHost>(
        &mut self,
        target: &T,
        ctx: &ProposeContext<'_>,
    ) -> Result<usize> {
        let shadow = self.shadow;
        let (depth, embeds, context) = self.draft_block_inputs(target, ctx)?;
        let (cand, table) = self.draft.propose(
            context,
            &embeds,
            depth,
            ctx.cur,
            &|rows| match shadow {
                Some(s) => s.forward(rows),
                None => target.lm_head_for_block_draft(rows),
            },
            &|ids| match shadow {
                Some(s) => s.rows(ids),
                None => target.lm_head_rows_for_block_draft(ids),
            },
        )?;
        // The candidates are column by column in memory on the CPU device: they are taken from a
        // gather along the second axis, and its sort keeps the order.
        let cand = crate::primitives::contiguous(&cand)?;
        let table = crate::primitives::contiguous(&table)?;
        MlxExecPolicy::new().materialize_all([&cand, &table])?;
        self.draft_forwards += 1;
        let k = cand.shape()[1] as usize;
        self.candidates = cand
            .as_slice::<i32>()
            .chunks(k)
            .map(<[i32]>::to_vec)
            .collect();
        self.table = table.as_slice::<f32>().to_vec();
        Ok(target.vocab_size_for_block_draft())
    }

    /// Run one draft proposal completely on the device (`[1, depth]` `Int32`), clearing host
    /// candidates/table so plain greedy proposals issue zero intermediate host sync (SW-7353 AC1).
    fn run_draft_device<T: BlockDraftHost>(
        &mut self,
        target: &T,
        ctx: &ProposeContext<'_>,
    ) -> Result<Array> {
        let shadow = self.shadow;
        let (depth, embeds, context) = self.draft_block_inputs(target, ctx)?;
        let drafted = self.draft.propose_device(
            context,
            &embeds,
            depth,
            ctx.cur,
            &|rows| match shadow {
                Some(s) => s.forward(rows),
                None => target.lm_head_for_block_draft(rows),
            },
            &|ids| match shadow {
                Some(s) => s.rows(ids),
                None => target.lm_head_rows_for_block_draft(ids),
            },
        )?;
        self.draft_forwards += 1;
        self.candidates.clear();
        self.table.clear();
        Ok(drafted)
    }

    fn context_mut(&mut self) -> Result<&mut BlockDraftContext> {
        self.context
            .as_mut()
            .ok_or_else(|| Error::Msg("BlockDraftProposer: used before warm".into()))
    }
}

impl<T: SpeculativeTarget + BlockDraftHost> Proposer<T> for BlockDraftProposer<'_> {
    fn kind(&self) -> ProposerKind {
        ProposerKind::BlockDraft
    }

    fn wants_hidden(&self) -> bool {
        true
    }

    fn warm(
        &mut self,
        target: &T,
        prompt: &[i32],
        prompt_hidden: Option<&Array>,
    ) -> Result<Option<Array>> {
        self.warm_inner(target, prompt, prompt_hidden, false)
    }

    fn propose(
        &mut self,
        target: &T,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        if ctx.max_drafts.min(self.draft.config().block_size - 1) == 0 {
            return Ok(Proposal::default());
        }
        if sampler.device_greedy() {
            let drafts = self.run_draft_device(target, ctx)?;
            return Ok(Proposal {
                drafts: Drafts::Device(drafts),
                dists: Vec::new(),
                ..Proposal::default()
            });
        }
        let width = self.run_draft(target, ctx)?;
        // Walk the chain: row `i`'s scores are its candidates rescored for the sender chosen at
        // row `i - 1` (row 0's sender is the anchor, the same for every column).
        let depth = self.candidates.len();
        let mut drafts = Vec::with_capacity(depth);
        let mut dists = Vec::with_capacity(depth);
        let mut history = ctx.history.to_vec();
        let mut sender = 0usize;
        for (row, candidates) in self.candidates.iter().enumerate() {
            let scores = self.scores(row, sender);
            let Some((token, dist)) = sampler.sample_among(candidates, scores, width, &history)?
            else {
                break;
            };
            let Some(chosen) = candidates.iter().position(|&c| c == token) else {
                break;
            };
            dists.extend(dist);
            drafts.push(token);
            history.push(token);
            sender = chosen;
            if sampler.is_stop(token) {
                break;
            }
        }
        Ok(Proposal {
            drafts: Drafts::Host(drafts),
            dists,
            ..Proposal::default()
        })
    }

    /// The candidate tree of one draft forward (SW-7196), grown by the shared builder
    /// [`core_llm::build_lattice_tree`].
    fn propose_tree(
        &mut self,
        target: &T,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<DraftTree> {
        let width = self.run_draft(target, ctx)?;
        let lattice = DraftLattice {
            candidates: &self.candidates,
            table: &self.table,
            width,
        };
        build_lattice_tree(&lattice, ctx.history, ctx.max_rows, sampler)
    }

    fn commit(
        &mut self,
        _: &T,
        _: i32,
        _: &[i32],
        kept_hidden: Option<&Array>,
        _: i32,
    ) -> Result<()> {
        let rows = kept_hidden.ok_or_else(|| {
            Error::Msg("BlockDraftProposer: no target rows for the committed tokens".into())
        })?;
        let draft = self.draft;
        let context = self.context_mut()?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        let before = context.next_position();
        draft.append_context(context, rows)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::draft_commit(before, context.next_position());
        // The rows of a paused stretch (SW-7386) run now, behind the plain steps, and not at the
        // next proposal, which may be several of these away.
        if rows.shape()[1] > draft.config().block_size as i32 {
            MlxExecPolicy::new().async_eval(context.arrays())?;
        }
        Ok(())
    }
}

/// The rows of the block a proposal of `depth` drafts runs (anchor included) for a draft trained
/// on `block_size`-row blocks, with `budget` drafts left in the token budget. A causal draft's
/// first rows are the same whatever follows them, so it runs only the rows it proposes. A
/// non-causal one (the DFlash2 drafts for Qwen3.8) conditions every row on the whole block: it runs
/// the block it was trained on — shortened only where the token budget ends, as the reference
/// does — and proposes its first `depth` rows.
fn block_len(causal: bool, block_size: usize, depth: usize, budget: usize) -> usize {
    if causal {
        depth + 1
    } else {
        block_size.min(budget.max(depth) + 1)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tree_tests;
