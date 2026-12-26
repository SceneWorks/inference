//! The block-draft proposer on Candle (epic SW-F360, story SW-7197) — the port of mlx-llm's
//! `decode::block_draft`: a [`BlockDraft`] (DSpine or DFlash2, as the checkpoint's `architectures`
//! name it) proposing a whole block per step from the target's hidden rows (Qwen3.5/3.8 or Qwen4)
//! at its `target_layer_ids`, verified by the engine's ordinary linear verifier and rolled back through
//! the hybrid's checkpoint ring.
//!
//! The target side is [`TappedQwen35`]: the hybrid whose hidden rows, when a proposer asks for
//! them, are the **tapped** layers' rows rather than the final-normalized rows — so the engine,
//! the prefix-cache prefill, the rollback and the CUDA-graph runner are the unchanged ones, and
//! every row the engine hands the proposer (the prompt's at warm-up, `[cur, accepted…]` at each
//! commit) is a row the draft reads. A verify step is an ordinary linear verify step of `K + 1`
//! tokens that asks for hidden rows: the graph runner captures and replays it as any other such
//! shape. The draft's own forward runs outside the runner, eager, between verify steps.
//!
//! Neither format's block reads a drafted token: the block is `[anchor, mask × …]` and the draft
//! rows depend only on the context. A row's dependence on the path is entirely its score table's
//! sender column — row `i`'s candidates scored for each candidate of row `i - 1` — so the proposer
//! keeps every scored row's candidates and the whole table ([`BlockDraftProposer::candidates`]),
//! the lattice a tree proposal branches over.
//!
//! ## Image prompts (SW-7198)
//! On an image or video prompt the caller prefills the fused embeddings through the tapped target
//! ([`Qwen35Model::prefill_tapped_from_embeds_deepstack`]: the M-RoPE positions and DeepStack
//! fusion of the MTP multimodal prefill), so the context reads the target's own rows at the visual
//! positions. The context is indexed by sequence position (the references' draft cache offset);
//! the engine's positions are the target's RoPE positions, which an M-RoPE prompt shifts by its
//! `mrope_delta` ([`BlockDraftProposer::set_rope_delta`]).
//!
//! ## Tree verification (SW-7198)
//! Under a tree request the proposer hands the verifier the candidate **tree** of the same draft
//! forward ([`Proposer::propose_tree`], built by [`core_llm::build_lattice_tree`]), and the target verifies it
//! in one eager tree forward (the [`TappedQwen35`] tree forward returns the tapped rows of every
//! tree row). The engine keeps the accepted branch only, so a commit appends the accepted
//! branch's taps — the context a draft that only ever saw the accepted path holds — and an aborted
//! tree step never reaches the proposer.

use candle_core::Tensor;
use core_llm::{build_lattice_tree, DraftLattice, DraftTree, ProposerKind};

use crate::decode::engine::{DraftSampler, Drafts, Proposal, ProposeContext, Proposer};
use crate::decode::step::{StepModel, StepOutput, StepRequest, StepTokens, TreeOutput, TreeVerify};
use crate::error::{Error, Result};
use crate::models::block_draft::{DraftShadowHead, TargetHead};
use crate::models::{
    BlockDraft, BlockDraftContext, BlockDraftPrefixSnapshot, CausalLm, Qwen35Cache, Qwen35Model,
};
use crate::primitives::attention::AttnFormulation;
use crate::primitives::input_ids;
use crate::primitives::lasting::LastingMemory;
use crate::primitives::StepKvCache;

#[cfg(test)]
mod tree_tests;

/// The Qwen3.5/3.8 hybrid or Qwen4 as a block draft's target: its hidden rows are the outputs of
/// `layers` (0-based; of Qwen4's four streams, what the next layer's attention reads), concatenated,
/// and a step returns at most the last `keep` of them (the draft's context window, E5).
pub struct TappedQwen35<'m> {
    /// The target.
    pub model: &'m Qwen35Model,
    /// The layers whose outputs the draft reads.
    pub layers: Vec<usize>,
    /// The most rows a step returns (`None`: all).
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

impl StepModel for TappedQwen35<'_> {
    type Cache = Qwen35Cache;

    fn single_row_target(&self) -> bool {
        self.model.single_row_target()
    }

    fn new_cache(&self) -> Qwen35Cache {
        StepModel::new_cache(self.model)
    }

    fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<Qwen35Cache> {
        self.model.new_cache_for(capacity, overshoot)
    }

    fn attn_formulation(&self, cache: &Qwen35Cache) -> AttnFormulation {
        StepModel::attn_formulation(self.model, cache)
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        self.model.graph_support()
    }

    fn device(&self) -> &candle_core::Device {
        self.model.device()
    }

    fn extra_graph_devices(&self) -> &[candle_core::Device] {
        self.model.extra_graph_devices()
    }

    fn graph_allowed_host_ranges(&self) -> Vec<(usize, usize)> {
        self.model.graph_allowed_host_ranges()
    }

    fn independent_extra_graph_streams(&self) -> bool {
        self.model.independent_extra_graph_streams()
    }

    fn check_collective_error(&self) -> Result<()> {
        StepModel::check_collective_error(self.model)
    }

    fn vocab_size(&self) -> usize {
        StepModel::vocab_size(self.model)
    }

    fn stage_step(&self, cache: &mut Qwen35Cache, tokens: &StepTokens<'_>) -> Result<()> {
        StepModel::stage_step(self.model, cache, tokens)
    }

    fn forward_step(
        &self,
        cache: &mut Qwen35Cache,
        request: StepRequest<'_>,
    ) -> Result<StepOutput> {
        self.model
            .forward_step_tapped(cache, request, Some((&self.layers, self.keep)))
    }

    fn tree_unsupported(&self, cache: &Qwen35Cache) -> Option<&'static str> {
        StepModel::tree_unsupported(self.model, cache)
    }

    /// The hybrid's tree forward; with hidden rows asked for, they are every tree row's taps (the
    /// window cap does not apply: a tree carries at most the anchor and sixteen rows).
    fn forward_tree(&self, cache: &mut Qwen35Cache, tree: &TreeVerify<'_>) -> Result<TreeOutput> {
        if tree.want_hidden {
            self.model.forward_tree_tapped(cache, tree, &self.layers)
        } else {
            StepModel::forward_tree(self.model, cache, tree)
        }
    }

    fn tree_graph_bucket(
        &self,
        cache: &Qwen35Cache,
        tree: &TreeVerify<'_>,
    ) -> Result<Option<usize>> {
        StepModel::tree_graph_bucket(self.model, cache, tree)
    }

    fn prepare_tree_workspace(&self, cache: &mut Qwen35Cache, bucket: usize) -> Result<()> {
        StepModel::prepare_tree_workspace(self.model, cache, bucket)
    }

    fn stage_tree_verify(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        bucket: usize,
    ) -> Result<()> {
        StepModel::stage_tree_verify(self.model, cache, tree, bucket)
    }

    fn forward_tree_bucket(
        &self,
        cache: &mut Qwen35Cache,
        bucket: usize,
        want_hidden: bool,
    ) -> Result<TreeOutput> {
        if want_hidden {
            self.model
                .forward_tree_bucket_tapped(cache, bucket, &self.layers)
        } else {
            StepModel::forward_tree_bucket(self.model, cache, bucket, false)
        }
    }

    fn attach_tree_replay(
        &self,
        cache: &mut Qwen35Cache,
        tree: &TreeVerify<'_>,
        bucket: usize,
        is_graph_replay: bool,
    ) -> Result<()> {
        StepModel::attach_tree_replay(self.model, cache, tree, bucket, is_graph_replay)
    }
}

/// A Gemma 4 [`CausalLm`] as a block draft's target (SW-7413): its hidden rows are the
/// pre-final-norm decoder outputs of `layers` (0-based, mapped from 1-based
/// `aux_hidden_state_layer_ids`), concatenated, capped at the last `keep` rows (E5).
pub struct TappedCausalLm<'m> {
    /// The target decoder.
    pub model: &'m CausalLm,
    /// The 0-based decoder layer indices whose outputs the draft reads.
    pub layers: Vec<usize>,
    /// The most rows a step returns (`None`: all).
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

impl StepModel for TappedCausalLm<'_> {
    type Cache = StepKvCache;

    fn new_cache(&self) -> StepKvCache {
        StepModel::new_cache(self.model)
    }

    fn new_cache_for(&self, capacity: usize, overshoot: usize) -> Result<StepKvCache> {
        StepModel::new_cache_for(self.model, capacity, overshoot)
    }

    fn attn_formulation(&self, cache: &StepKvCache) -> AttnFormulation {
        StepModel::attn_formulation(self.model, cache)
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        StepModel::graph_support(self.model)
    }

    fn device(&self) -> &candle_core::Device {
        StepModel::device(self.model)
    }

    fn extra_graph_devices(&self) -> &[candle_core::Device] {
        StepModel::extra_graph_devices(self.model)
    }

    fn graph_allowed_host_ranges(&self) -> Vec<(usize, usize)> {
        StepModel::graph_allowed_host_ranges(self.model)
    }

    fn independent_extra_graph_streams(&self) -> bool {
        StepModel::independent_extra_graph_streams(self.model)
    }

    fn check_collective_error(&self) -> Result<()> {
        StepModel::check_collective_error(self.model)
    }

    fn vocab_size(&self) -> usize {
        StepModel::vocab_size(self.model)
    }

    fn stage_step(&self, cache: &mut StepKvCache, tokens: &StepTokens<'_>) -> Result<()> {
        StepModel::stage_step(self.model, cache, tokens)
    }

    fn forward_step(
        &self,
        cache: &mut StepKvCache,
        request: StepRequest<'_>,
    ) -> Result<StepOutput> {
        self.model
            .forward_step_tapped(cache, request, Some((&self.layers, self.keep)))
    }

    fn tree_unsupported(&self, cache: &StepKvCache) -> Option<&'static str> {
        StepModel::tree_unsupported(self.model, cache)
    }

    fn forward_tree(&self, cache: &mut StepKvCache, tree: &TreeVerify<'_>) -> Result<TreeOutput> {
        StepModel::forward_tree(self.model, cache, tree)
    }

    fn shared_kv(
        &self,
        cache: &StepKvCache,
    ) -> Result<Option<crate::models::gemma4_assistant::Gemma4SharedKv>> {
        StepModel::shared_kv(self.model, cache)
    }
}

/// Target model seam borrowed by [`BlockDraftProposer`] for block embedding and LM-head scoring.
#[derive(Clone, Copy)]
enum BlockDraftTargetModel<'d> {
    Qwen35(&'d Qwen35Model),
    Causal(&'d CausalLm),
}

impl<'d> BlockDraftTargetModel<'d> {
    fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen35(m) => StepModel::vocab_size(*m),
            Self::Causal(m) => StepModel::vocab_size(*m),
        }
    }

    fn embed_host(&self, block: &[i32]) -> Result<Tensor> {
        match self {
            Self::Qwen35(m) => m.embed_known_ids(block, || input_ids(block, m.device())),
            // CRITICAL (SW-7413): RedHatAI DFlash2 consumes RAW unscaled `embed_tokens.weight`.
            Self::Causal(m) => {
                let ids = input_ids(block, StepModel::device(*m))?;
                m.embed_raw(&ids)
            }
        }
    }

    fn embed_device(
        &self,
        block: &[i32],
        cur_ids: &Tensor,
        mask_id: u32,
        len: usize,
    ) -> Result<Tensor> {
        match self {
            Self::Qwen35(m) => m.embed_known_ids(block, || {
                let masks = Tensor::full(mask_id, (1, len - 1), m.device())?;
                Ok(Tensor::cat(&[cur_ids, &masks], 1)?)
            }),
            // CRITICAL (SW-7413): RedHatAI DFlash2 consumes RAW unscaled `embed_tokens.weight`.
            Self::Causal(m) => {
                let masks = Tensor::full(mask_id, (1, len - 1), StepModel::device(*m))?;
                let ids = Tensor::cat(&[cur_ids, &masks], 1)?;
                m.embed_raw(&ids)
            }
        }
    }

    fn as_target_head(&self) -> &'d dyn TargetHead {
        match self {
            Self::Qwen35(m) => *m,
            Self::Causal(m) => *m,
        }
    }
}

/// A block draft as the engine's proposer over a [`TappedQwen35`] or [`TappedCausalLm`] target,
/// whichever its format: both yield per-row candidates and a predecessor-conditioned score table
/// ([`BlockDraft::propose`]) the proposer walks into the linear proposal.
///
/// Its only state is the draft's context ([`BlockDraftContext`]): the target-confirmed rows, never
/// a draft row. A proposal reads it; a commit appends the target's rows for `[cur, accepted…]` —
/// the rows the verify forward computed for the committed tokens — so a rejection needs no
/// rollback and the context never holds overwritten history (E2).
pub struct BlockDraftProposer<'d> {
    draft: &'d BlockDraft,
    target: BlockDraftTargetModel<'d>,
    shadow: Option<&'d DraftShadowHead>,
    context: Option<BlockDraftContext>,
    context_complete: bool,
    resume: Option<BlockDraftContext>,
    capture_at: Vec<usize>,
    captured: Vec<BlockDraftPrefixSnapshot>,
    /// The last proposal's per-row candidates (top-`K` ids of each scored draft row, ascending).
    candidates: Vec<Vec<i32>>,
    /// The last proposal's `[rows, K, K]` score table, row-major: row `i`'s candidates scored for
    /// each candidate sender of row `i - 1`.
    table: Vec<f32>,
    /// RoPE position minus sequence position for the continuation: an M-RoPE prompt's
    /// `mrope_delta`, `0` for text ([`Self::set_rope_delta`]).
    rope_delta: i32,
    /// Draft block forwards issued.
    pub draft_forwards: u64,
}

impl<'d> BlockDraftProposer<'d> {
    /// A proposer over `draft`, embedding its blocks and scoring its rows with `target`.
    pub fn new(draft: &'d BlockDraft, target: &'d Qwen35Model) -> Self {
        Self::with_target(draft, BlockDraftTargetModel::Qwen35(target))
    }

    /// A proposer over `draft`, embedding its blocks (raw unscaled) and scoring its rows (raw
    /// unsoftcapped) with a Gemma 4 `CausalLm` target (SW-7413).
    pub fn for_causal(draft: &'d BlockDraft, target: &'d CausalLm) -> Self {
        Self::with_target(draft, BlockDraftTargetModel::Causal(target))
    }

    fn with_target(draft: &'d BlockDraft, target: BlockDraftTargetModel<'d>) -> Self {
        Self {
            draft,
            target,
            shadow: None,
            context: None,
            context_complete: false,
            resume: None,
            capture_at: Vec::new(),
            captured: Vec::new(),
            candidates: Vec::new(),
            table: Vec::new(),
            rope_delta: 0,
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

    /// Start a tiled prompt from a matching committed prefix, never from
    /// the middle of an empty draft window.
    pub(crate) fn begin_glimmer_prefill(
        &mut self,
        reused: usize,
        snapshot: Option<&BlockDraftPrefixSnapshot>,
    ) -> Result<()> {
        let context = match snapshot {
            Some(snap)
                if snap.next_position() == reused as i32
                    && snap.rows()
                        == reused.min(self.draft.config().context_rows().unwrap_or(reused)) =>
            {
                self.draft.restore_context(snap)?
            }
            None if reused == 0 => self.draft.checked_context(0)?,
            _ => {
                return Err(Error::Msg(
                    "Glimmer target and DFlash2 prefix positions differ".into(),
                ))
            }
        };
        self.context = Some(context);
        self.context_complete = true;
        Ok(())
    }

    /// [`Self::begin_glimmer_prefill`] from an empty `context`: a draft outside
    /// the official package gets no ring on the CPU.
    #[cfg(test)]
    pub(crate) fn begin_with_context_for_test(&mut self, context: BlockDraftContext) {
        self.context = Some(context);
        self.context_complete = true;
    }

    pub(crate) fn tap_layers(&self) -> &[usize] {
        &self.draft.config().target_layer_ids
    }

    /// Whether the context needs the rows of a prefill tile that ends at `end`. `read_at` is the
    /// first position from there on where the context is captured or drafted from.
    pub(crate) fn needs_glimmer_tile(&self, end: usize, read_at: usize) -> bool {
        BlockDraftContext::retains(end, self.draft.config().context_rows(), read_at)
    }

    /// Append the prefill tile at positions `tile`. Its tapped `rows` may be missing if
    /// [`Self::needs_glimmer_tile`] is false for the same `read_at`.
    pub(crate) fn append_glimmer_tile(
        &mut self,
        tile: std::ops::Range<usize>,
        rows: Option<&Tensor>,
        read_at: usize,
    ) -> Result<()> {
        let keep = self.draft.config().context_rows();
        let context = self.context_mut()?;
        if context.next_position() != tile.start as i32 {
            return Err(Error::Msg("Glimmer DFlash2 prefill gap or overlap".into()));
        }
        // The tile keeps its row count or is left out whole: cuBLAS rounds
        // the retained rows by the number of rows projected with them.
        if context.skip_unread(tile.len(), keep, read_at) {
            return Ok(());
        }
        let rows = rows.ok_or_else(|| Error::Msg("missing Glimmer draft rows".into()))?;
        self.append_from(rows, tile.start as i32)
    }

    pub(crate) fn capture_glimmer_boundary(
        &mut self,
        lasting: Option<&dyn LastingMemory>,
    ) -> Result<()> {
        self.captured.extend(self.snapshot_current_in(lasting)?);
        Ok(())
    }

    /// Snapshot the live draft context after generation (for `PrefixReuse::AnyPrefix` conversation
    /// storage), returning `Ok(None)` when the context is absent, empty, or incomplete (missing
    /// in-window history before its first row).
    pub fn snapshot_current(&self) -> Result<Option<BlockDraftPrefixSnapshot>> {
        self.snapshot_current_in(None)
    }

    /// [`Self::snapshot_current`] in `lasting` memory, if there is some.
    fn snapshot_current_in(
        &self,
        lasting: Option<&dyn LastingMemory>,
    ) -> Result<Option<BlockDraftPrefixSnapshot>> {
        let Some(ctx) = self.context.as_ref() else {
            return Ok(None);
        };
        if ctx.rows() == 0 {
            return Ok(None);
        }
        let keep = self.draft.config().context_rows();
        let complete = self.context_complete || keep.is_some_and(|w| ctx.rows() >= w);
        if !complete {
            return Ok(None);
        }
        self.draft.snapshot_context_in(ctx, lasting).map(Some)
    }

    /// Warm a leading pure-text span `prompt` (with `hidden` covering the newly prefilled tail)
    /// while capturing any inner `self.capture_at` boundaries plus the endpoint snapshot at
    /// `prompt.len()` when complete, returning `(live_context_at_end, captured_snapshots)`.
    pub(crate) fn warm_prefix_and_capture_end(
        &mut self,
        prompt: &[i32],
        prompt_hidden: &Tensor,
    ) -> Result<(BlockDraftContext, Vec<BlockDraftPrefixSnapshot>)> {
        self.warm_inner(prompt, Some(prompt_hidden), true)?;
        let ctx = self.context.take().ok_or_else(|| {
            Error::Msg("BlockDraftProposer: missing context after prefix warm".into())
        })?;
        let captured = self.take_captured_all();
        Ok((ctx, captured))
    }

    fn warm_inner(
        &mut self,
        prompt: &[i32],
        prompt_hidden: Option<&Tensor>,
        capture_end: bool,
    ) -> Result<()> {
        let hidden = prompt_hidden.ok_or_else(|| {
            Error::Msg("BlockDraftProposer: the target returned no tapped prompt rows".into())
        })?;
        let rows = hidden.dim(1)?;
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
                let slice = hidden.narrow(1, cursor - hidden_start, b_len - cursor)?;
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
                hidden.narrow(1, cursor - hidden_start, prompt.len() - cursor)?
            };
            self.draft.append_context(&mut context, &tail)?;
        }
        if capture_end && can_capture_at(prompt.len()) {
            self.captured.push(self.draft.snapshot_context(&context)?);
        }
        self.context_complete = can_capture_at(prompt.len());
        self.context = Some(context);
        self.candidates.clear();
        self.table.clear();
        Ok(())
    }

    /// Attach a draft-only quantized shadow `lm_head` used solely for draft proposal scoring; target
    /// verification continues to use `target`'s unmodified BF16 `lm_head` (SW-7353 AC2).
    pub fn with_shadow_head(mut self, shadow: Option<&'d DraftShadowHead>) -> Self {
        self.shadow = shadow;
        self
    }

    fn draft_head(&self) -> &'d dyn TargetHead {
        match self.shadow {
            Some(shadow) => shadow,
            None => self.target.as_target_head(),
        }
    }

    /// The prompt's RoPE shift (an M-RoPE image or video prompt's `mrope_delta`, the cache's
    /// [`Qwen35Cache::set_rope_delta`]): the engine hands the proposer RoPE positions, the context
    /// counts sequence positions, as both references' draft caches do (SW-7198).
    pub fn set_rope_delta(&mut self, delta: i32) {
        self.rope_delta = delta;
    }

    /// The last proposal's candidates per scored draft row.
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

    fn context_mut(&mut self) -> Result<&mut BlockDraftContext> {
        self.context
            .as_mut()
            .ok_or_else(|| Error::Msg("BlockDraftProposer: used before warm".into()))
    }

    /// Append the target rows `rows` `[1, n, tap_width]` for RoPE positions `first..`, skipping
    /// any the context already holds.
    fn append_from(&mut self, rows: &Tensor, first: i32) -> Result<()> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::DraftContext);
        let draft = self.draft;
        let first = first - self.rope_delta;
        let context = self.context_mut()?;
        let n = rows.dim(1)?;
        let skip = context_continuation(context.next_position(), first, n)?;
        let rows = rows.narrow(1, skip, n - skip)?;
        draft.append_context(context, &rows)
    }

    /// One draft block forward for the step `ctx`: stores each scored row's candidates and the
    /// score table, and returns the vocabulary width the rows are drawn over.
    fn run_draft(&mut self, ctx: &ProposeContext<'_>) -> Result<usize> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::DraftForward);
        // The anchor's sequence position. Every step the target ran — `auto`'s plain probe
        // included — committed its row, so the context ends exactly there.
        let position = ctx.position - self.rope_delta;
        let (draft, target) = (self.draft, self.target);
        let cfg = draft.config();
        let depth = ctx.max_drafts.min(cfg.block_size - 1);
        let len = block_len(draft.causal(), cfg.block_size, depth, ctx.budget_drafts);
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::glimmer_phases::draft_block(len);
        let mut block = vec![ctx.cur];
        block.resize(len, cfg.mask_token_id as i32);
        let embeds = target.embed_host(&block)?;
        let context = self
            .context
            .as_ref()
            .ok_or_else(|| Error::Msg("BlockDraftProposer: propose before warm".into()))?;
        if context.next_position() != position {
            return Err(Error::Msg(format!(
                "BlockDraftProposer: the context ends at {}, the anchor sits at {position}",
                context.next_position(),
            )));
        }
        let head = self.draft_head();
        let (candidates, table) = draft.propose(context, &embeds, depth, ctx.cur, head)?;
        self.draft_forwards += 1;
        self.candidates = candidates;
        self.table = table;
        Ok(target.vocab_size())
    }

    /// Run one draft proposal completely on the device (`[1, depth]` `U32`), clearing host-side
    /// `candidates` and `table` so plain greedy proposals issue zero host syncs (SW-7353 AC1). Only
    /// the second and the third run of a DFlash2 block length in a request read one number each on
    /// CUDA: a graph of the step is recorded then, and compared with the eager step.
    fn run_draft_device(&mut self, ctx: &ProposeContext<'_>) -> Result<Tensor> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::DraftForward);
        let position = ctx.position - self.rope_delta;
        let (draft, target) = (self.draft, self.target);
        let cfg = draft.config();
        let depth = ctx.max_drafts.min(cfg.block_size - 1);
        let len = block_len(draft.causal(), cfg.block_size, depth, ctx.budget_drafts);
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::glimmer_phases::draft_block(len);
        let mut block = vec![ctx.cur];
        block.resize(len, cfg.mask_token_id as i32);
        let embeds = target.embed_device(&block, ctx.cur_ids, cfg.mask_token_id as u32, len)?;
        let context = self
            .context
            .as_ref()
            .ok_or_else(|| Error::Msg("BlockDraftProposer: propose before warm".into()))?;
        if context.next_position() != position {
            return Err(Error::Msg(format!(
                "BlockDraftProposer: the context ends at {}, the anchor sits at {position}",
                context.next_position(),
            )));
        }
        let head = self.draft_head();
        let drafted = draft.propose_device(context, &embeds, depth, ctx.cur_ids, ctx.cur, head)?;
        self.draft_forwards += 1;
        self.candidates.clear();
        self.table.clear();
        Ok(drafted)
    }
}

impl Proposer for BlockDraftProposer<'_> {
    fn kind(&self) -> ProposerKind {
        ProposerKind::BlockDraft
    }

    fn wants_hidden(&self) -> bool {
        true
    }

    fn warm(&mut self, prompt: &[i32], prompt_hidden: Option<&Tensor>) -> Result<()> {
        self.warm_inner(prompt, prompt_hidden, false)
    }

    fn propose(
        &mut self,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Proposal> {
        if ctx.max_drafts.min(self.draft.config().block_size - 1) == 0 {
            return Ok(Proposal {
                drafts: Some(Drafts::Host(Vec::new())),
                dists: Vec::new(),
                ..Proposal::default()
            });
        }
        if sampler.device_greedy() {
            let drafts = self.run_draft_device(ctx)?;
            return Ok(Proposal {
                drafts: Some(Drafts::Device(drafts)),
                dists: Vec::new(),
                ..Proposal::default()
            });
        }
        let width = self.run_draft(ctx)?;
        // Walk the chain: row `i`'s scores are its candidates rescored for the sender chosen at
        // row `i - 1` (row 0's sender is the anchor, the same for every column).
        let mut drafts = Vec::with_capacity(self.candidates.len());
        let mut dists = Vec::with_capacity(self.candidates.len());
        let mut history = ctx.history.to_vec();
        let mut sender = 0usize;
        for row in 0..self.candidates.len() {
            let candidates = &self.candidates[row];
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
            drafts: Some(Drafts::Host(drafts)),
            dists,
            ..Proposal::default()
        })
    }

    /// The candidate tree of one draft forward (SW-7198), grown by the shared builder
    /// [`core_llm::build_lattice_tree`].
    fn propose_tree(
        &mut self,
        ctx: &ProposeContext<'_>,
        sampler: &mut DraftSampler<'_, '_>,
    ) -> Result<Option<DraftTree>> {
        let width = self.run_draft(ctx)?;
        let lattice = DraftLattice {
            candidates: &self.candidates,
            table: &self.table,
            width,
        };
        build_lattice_tree(&lattice, ctx.history, ctx.max_rows, sampler).map(Some)
    }

    fn commit(
        &mut self,
        _: i32,
        _: &[i32],
        kept_hidden: Option<&Tensor>,
        position: i32,
    ) -> Result<()> {
        let rows = kept_hidden.ok_or_else(|| {
            Error::Msg("BlockDraftProposer: no target rows for the committed tokens".into())
        })?;
        // `position` is `accepted[0]`'s; the rows start at `cur`'s (on a tree step, the accepted
        // branch's rows only).
        #[cfg(test)]
        if let Some(ctx) = self.context() {
            crate::glimmer_witness::update(|c| c.draft_before = ctx.next_position());
        }
        self.append_from(rows, position - 1)?;
        #[cfg(test)]
        if let Some(ctx) = self.context() {
            crate::glimmer_witness::update(|c| c.last_draft = (ctx.next_position(), ctx.rows()));
        }
        Ok(())
    }

    // No `catch_up`: the engine commits every step to the proposer — `auto`'s plain probe steps
    // included, each with its row — so the context is current when the first proposal comes,
    // and replaying the probe's rows would append them twice.
}

/// How many of `n` target rows starting at sequence position `first` a context ending at `next`
/// (its next position) already holds: the rows past them continue it. An error when the rows
/// start past the context's end (a gap) or end before it (rows the context already passed).
pub(crate) fn context_continuation(next: i32, first: i32, n: usize) -> Result<usize> {
    match usize::try_from(next - first) {
        Ok(skip) if skip <= n => Ok(skip),
        _ => Err(Error::Msg(format!(
            "BlockDraftProposer: rows from position {first} do not continue a context at {next}"
        ))),
    }
}

/// The rows of the block a proposal of `depth` drafts runs (anchor included) for a draft trained
/// on `block_size`-row blocks, with `budget` drafts left in the token budget. A causal draft's
/// first rows are the same whatever follows them, so it runs only the rows it proposes. A
/// non-causal one (the DFlash2 drafts for Qwen3.8) conditions every row on the whole block: it runs
/// the block it was trained on — shortened only where the token budget ends, as the reference
/// does — and proposes its first `depth` rows (the SW-7194 rule).
pub(crate) fn block_len(causal: bool, block_size: usize, depth: usize, budget: usize) -> usize {
    if causal {
        depth + 1
    } else {
        block_size.min(budget.max(depth) + 1)
    }
}

#[cfg(test)]
mod tests;
