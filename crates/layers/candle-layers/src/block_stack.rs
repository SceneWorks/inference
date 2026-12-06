//! Candle L1 transformer [`BlockStack`] driver (`SW-7007` / `COMP-3` / `BACK-2`).
//!
//! Binds [`gen_core::block_stack::BlockStack`] to Candle's measured memory invariants (`SC-15791`):
//!
//! 1. **Per-window `materialize` is `Ok(())` and per-window `release` is a no-op**: Candle is
//!    eager and `cuMemFreeAsync` decrements live pool accounting at enqueue (measured 1.00x peak
//!    with vs without per-window sync).
//! 2. **Per-forward teardown `Device::synchronize()` is mandatory on every exit path**: returning
//!    pages to driver-visible free VRAM (read by admission gates) requires one synchronize after
//!    `run_windowed` finishes, fails, or cancels — routed through
//!    [`crate::exec_policy::synchronize_result`] so primary errors stay primary and poison errors
//!    suppress GPU cleanup (`PIPE-15`).

use candle_core::Device;
use gen_core::block_window::BlockWindowBackend;
use gen_core::runtime::CancelFlag;

pub use gen_core::block_stack::{
    AtomicBlockStackDiagnostics, AttnPerturbationSerde, BlockCheckpointPolicy, BlockGroupKind,
    BlockGroupLayout, BlockGroupSource, BlockHookContext, BlockLocation, BlockObservationPolicy,
    BlockObservationTap, BlockPerturbationAction, BlockPerturbationPolicy, BlockPostResult,
    BlockPreResult, BlockResidencyPolicy, BlockStack, BlockStackConfig, BlockStackDiagnostics,
    BlockStackHooks, BlockStackLayout, BlockStreamMode, BranchKind, BranchSet, CompositeBlockHooks,
    ExtraKvPayload, NoopBlockHooks, ObserveBlockHook, PostBlockHook, PreBlockHook,
};

pub use crate::pinned_prefetch::{
    active_pinned_prefetch_options, pinned_prefetch_enabled, plan_pinned_prefetch,
    set_pinned_prefetch_enabled, with_pinned_prefetch_options, BlockPrefetchDriver,
    PinnedBlockPrefetcher, PinnedPrefetchDiagnostics, PinnedPrefetchOptions, PinnedPrefetchPlan,
    PinnedPrefetchPlanInput, PinnedPrefetchPolicy, PinnedPrefetchSkipReason, PrefetchedBlock,
    DEFAULT_INITIAL_SLAB_BYTES, DEFAULT_MAX_SLAB_GROWTH_BYTES, DOUBLE_BUFFER_SLOTS,
};
use crate::{CandleError, Result};

/// Closure-backed `post_block` hook accepting [`crate::Result`] so Candle families can use `?`
/// directly inside post-block residual injectors.
pub struct CandlePostBlockHook<F>(pub F);

impl<F> CandlePostBlockHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for CandlePostBlockHook<F>
where
    F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
{
    type ExtraKv = ();

    fn post_block(
        &mut self,
        state: S,
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPostResult<S>> {
        let next = (self.0)(state, ctx).map_err(gen_core::Error::from)?;
        Ok(BlockPostResult::Continue(next))
    }
}

/// Closure-backed `pre_block` hook accepting [`crate::Result`].
pub struct CandlePreBlockHook<F>(pub F);

impl<F> CandlePreBlockHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for CandlePreBlockHook<F>
where
    F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
{
    type ExtraKv = ();

    fn pre_block(
        &mut self,
        state: S,
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPreResult<S>> {
        let next = (self.0)(state, ctx).map_err(gen_core::Error::from)?;
        Ok(BlockPreResult::Continue(next))
    }
}

/// Closure-backed `observe` hook accepting [`crate::Result`].
pub struct CandleObserveHook<F>(pub F);

impl<F> CandleObserveHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(BlockObservationTap<'_, S>) -> Result<()>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for CandleObserveHook<F>
where
    F: FnMut(BlockObservationTap<'_, S>) -> Result<()>,
{
    type ExtraKv = ();

    fn observe(&mut self, tap: BlockObservationTap<'_, S>) -> gen_core::Result<()> {
        (self.0)(tap).map_err(gen_core::Error::from)
    }
}

/// Candle window-backend adapter: calls `open` per window and intentionally leaves per-window
/// `release` as a no-op (the single per-forward teardown synchronize runs in
/// [`CandleBlockStack::run_streamed`]).
pub struct CandleBlockWindowBackend<V, F> {
    open: F,
    _view: std::marker::PhantomData<fn() -> V>,
}

impl<V, F> CandleBlockWindowBackend<V, F>
where
    F: FnMut() -> Result<V>,
{
    pub fn new(open: F) -> Self {
        Self {
            open,
            _view: std::marker::PhantomData,
        }
    }
}

impl<V, F> BlockWindowBackend for CandleBlockWindowBackend<V, F>
where
    F: FnMut() -> Result<V>,
{
    type View = V;

    fn open_view(&mut self) -> gen_core::Result<V> {
        (self.open)().map_err(gen_core::Error::from)
    }

    fn release(&self) {}
}

/// Candle-specialized wrapper around [`gen_core::block_stack::BlockStack`].
///
/// Bridges [`CandleError`] across the `gen_core` boundary (preserving typed `Canceled`,
/// `Unsupported`, `ProviderPoisoned`, and `ProcessPoisoned`) and enforces Candle's single
/// per-forward teardown `Device::synchronize()` via [`crate::exec_policy::synchronize_result`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandleBlockStack {
    inner: BlockStack,
}

impl CandleBlockStack {
    pub fn new(layout: BlockStackLayout) -> Result<Self> {
        Ok(Self {
            inner: BlockStack::new(layout).map_err(CandleError::from)?,
        })
    }

    pub fn layout(&self) -> &BlockStackLayout {
        self.inner.layout()
    }

    pub fn inner(&self) -> &BlockStack {
        &self.inner
    }

    /// Execute a resident block group with full hook & policy support (AP3 fast path when inert).
    #[allow(clippy::too_many_arguments)]
    pub fn run_resident<Block, S, H>(
        &self,
        group_index: usize,
        blocks: &[Block],
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<S>,
    {
        self.inner
            .run_resident(
                group_index,
                blocks,
                config,
                cancel,
                init,
                hooks,
                |block, state, kv, ctx| {
                    run_block(block, state, kv, ctx).map_err(gen_core::Error::from)
                },
            )
            .map_err(CandleError::from)
    }

    /// Execute a resident block group, accumulating diagnostics into `diag`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_resident_into<Block, S, H>(
        &self,
        group_index: usize,
        blocks: &[Block],
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        H: BlockStackHooks<S>,
    {
        self.inner
            .run_resident_into(
                group_index,
                blocks,
                config,
                cancel,
                init,
                hooks,
                diag,
                |block, state, kv, ctx| {
                    run_block(block, state, kv, ctx).map_err(gen_core::Error::from)
                },
            )
            .map_err(CandleError::from)
    }

    /// Execute a streamed block group over Candle weights, followed by a mandatory per-forward
    /// teardown `Device::synchronize()` on every exit path (preserving primary errors and
    /// respecting `PIPE-15` poison cleanup suppression).
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed<V, Block, S, H>(
        &self,
        device: &Device,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<S>,
    {
        let mut diag = BlockStackDiagnostics::default();
        let state = self.run_streamed_into(
            device,
            group_index,
            config,
            cancel,
            init,
            hooks,
            &mut diag,
            open_view,
            load_block,
            run_block,
        )?;
        Ok((state, diag))
    }

    /// Execute a streamed block group, accumulating diagnostics into `diag` and synchronizing
    /// `device` once at teardown on every exit path.
    ///
    /// Automatically engages [`PinnedBlockPrefetcher`] (double-buffered pinned H2D prefetch on a
    /// dedicated CUDA transfer stream) when `window_size >= 2`, `block_count >= 2`, running on
    /// CUDA, and allowed by [`active_pinned_prefetch_options`], falling back cleanly to 1-block
    /// synchronous streaming with zero extra bytes otherwise (`OPT-15`, `SW-7442`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_into<V, Block, S, H>(
        &self,
        device: &Device,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        open_view: impl FnMut() -> Result<V>,
        load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        H: BlockStackHooks<S>,
    {
        let options = active_pinned_prefetch_options();
        let (state, _prefetch_diag) = self.run_streamed_into_with_prefetch(
            device,
            group_index,
            config,
            &options,
            cancel,
            init,
            hooks,
            diag,
            open_view,
            load_block,
            run_block,
        )?;
        Ok(state)
    }

    /// Execute a streamed block group with explicit E11 [`PinnedPrefetchOptions`], returning
    /// `(output_state, stack_diagnostics, prefetch_diagnostics)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_with_prefetch<V, Block, S, H>(
        &self,
        device: &Device,
        group_index: usize,
        config: &BlockStackConfig,
        prefetch: &PinnedPrefetchOptions,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics, PinnedPrefetchDiagnostics)>
    where
        H: BlockStackHooks<S>,
    {
        let mut diag = BlockStackDiagnostics::default();
        let (state, prefetch_diag) = self.run_streamed_into_with_prefetch(
            device,
            group_index,
            config,
            prefetch,
            cancel,
            init,
            hooks,
            &mut diag,
            open_view,
            load_block,
            run_block,
        )?;
        Ok((state, diag, prefetch_diag))
    }

    /// Execute a streamed block group with explicit E11 [`PinnedPrefetchOptions`], accumulating
    /// stack diagnostics into `diag` and returning [`PinnedPrefetchDiagnostics`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_into_with_prefetch<V, Block, S, H>(
        &self,
        device: &Device,
        group_index: usize,
        config: &BlockStackConfig,
        prefetch: &PinnedPrefetchOptions,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        open_view: impl FnMut() -> Result<V>,
        mut load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, PinnedPrefetchDiagnostics)>
    where
        H: BlockStackHooks<S>,
    {
        let group = self.layout().groups.get(group_index).ok_or_else(|| {
            CandleError::Msg(format!(
                "BlockStack '{}': group_index {group_index} out of range (len={})",
                self.layout().architecture_id,
                self.layout().groups.len()
            ))
        })?;
        let requested_window = match config.residency.mode {
            BlockStreamMode::Windowed { window_size } => Some(window_size),
            BlockStreamMode::Resident => Some(group.count),
        };
        let plan = self
            .layout()
            .block_plan_for_group(group_index, requested_window)
            .map_err(CandleError::from)?;

        let (outcome, prefetch_diag) = {
            let mut prefetcher =
                PinnedBlockPrefetcher::new(device, prefetch, plan.window(), group.count)?;
            if !prefetcher.is_active() {
                let prefetch_diag = prefetcher.diagnostics();
                let mut backend = CandleBlockWindowBackend::new(open_view);
                let outcome = self
                    .inner
                    .run_streamed_into(
                        group_index,
                        &mut backend,
                        config,
                        cancel,
                        init,
                        hooks,
                        diag,
                        |view, idx| load_block(view, idx).map_err(gen_core::Error::from),
                        |_state| Ok(()),
                        |block, state, kv, ctx| {
                            run_block(block, state, kv, ctx).map_err(gen_core::Error::from)
                        },
                    )
                    .map_err(CandleError::from);
                (outcome, prefetch_diag)
            } else {
                let outcome = self.run_streamed_into_with_driver(
                    group_index,
                    config,
                    cancel,
                    init,
                    hooks,
                    diag,
                    &mut prefetcher,
                    open_view,
                    load_block,
                    run_block,
                );
                let prefetch_diag = prefetcher.diagnostics();
                (outcome, prefetch_diag)
            }
        };
        let state = crate::exec_policy::synchronize_result(device, outcome)?;
        Ok((state, prefetch_diag))
    }

    /// Execute a streamed block group through the double-buffered prefetch loop backed by
    /// `driver` (`PinnedBlockPrefetcher` on CUDA or a deterministic mock driver in tests).
    ///
    /// Preserves every [`BlockStack`] contract invariant:
    /// - window open/evict order (never two views open at once, evicted on every exit path),
    /// - hook execution order (`pre_block` -> `perturb` -> `load_block` -> `extra_kv` ->
    ///   `checkpoint`/`run_block` -> `post_block` -> `observe`),
    /// - `SkipBlock` skipping weight materialization,
    /// - cooperative cancellation at window and (when configured) per-block boundaries,
    /// - peak concurrent device blocks bounded to 2 (block `i` alive across block `i+1`'s
    ///   prefetch submission, then dropped immediately after so CUDA frees block `i` after
    ///   block `i`'s compute and before block `i+2`'s H2D),
    /// - primary-error preservation and `PIPE-15` poison sync suppression on teardown.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_into_with_driver<V, Block, S, H, D>(
        &self,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        driver: &mut D,
        mut open_view: impl FnMut() -> Result<V>,
        mut load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        H: BlockStackHooks<S>,
        D: BlockPrefetchDriver,
    {
        struct ActiveWindow<V> {
            range: std::ops::Range<usize>,
            view: V,
        }

        struct PreparedBlock<'a, Block, Token> {
            ctx: BlockHookContext<'a>,
            token: Token,
            block: Block,
            is_window_end: bool,
        }

        type NextPrepared<'a, S, Block, Token> =
            Result<(S, Option<PreparedBlock<'a, Block, Token>>)>;

        let group = self.layout().groups.get(group_index).ok_or_else(|| {
            CandleError::Msg(format!(
                "BlockStack '{}': group_index {group_index} out of range (len={})",
                self.layout().architecture_id,
                self.layout().groups.len()
            ))
        })?;
        let group_offset = self
            .layout()
            .group_offset(group_index)
            .expect("group_index checked above");
        let total_blocks = self.layout().total_blocks();
        let requested_window = match config.residency.mode {
            BlockStreamMode::Windowed { window_size } => Some(window_size),
            BlockStreamMode::Resident => Some(group.count),
        };
        let plan = self
            .layout()
            .block_plan_for_group(group_index, requested_window)
            .map_err(CandleError::from)?;
        let window_len = plan.window();
        let evict_after_window = config.residency.evict_after_window;

        let mut recorded = BlockStackDiagnostics::default();
        let mut active_window: Option<ActiveWindow<V>> = None;

        let evict_window = |active: &mut Option<ActiveWindow<V>>,
                            hooks: &mut H,
                            recorded: &mut BlockStackDiagnostics| {
            if let Some(win) = active.take() {
                drop(win.view);
                if evict_after_window {
                    recorded.evictions += 1;
                    hooks.on_window_evict(group_index, win.range);
                }
            }
        };

        let mut prepare_next = |mut state: S,
                                cursor: &mut usize,
                                active_window: &mut Option<ActiveWindow<V>>,
                                hooks: &mut H,
                                recorded: &mut BlockStackDiagnostics,
                                driver: &mut D|
         -> NextPrepared<'_, S, Block, D::Token> {
            while *cursor < group.count {
                let local_index = *cursor;
                let win_start = (local_index / window_len) * window_len;
                let win_end = (win_start + window_len).min(group.count);
                let win_range = win_start..win_end;

                if local_index == win_start {
                    if cancel.is_cancelled() {
                        return Err(CandleError::Canceled);
                    }
                    let view = open_view()?;
                    recorded.windows_opened += 1;
                    *active_window = Some(ActiveWindow {
                        range: win_range.clone(),
                        view,
                    });
                    hooks
                        .on_window_open(group_index, win_range.clone())
                        .map_err(CandleError::from)?;
                }

                if config.residency.check_cancel_per_block && cancel.is_cancelled() {
                    return Err(CandleError::Canceled);
                }

                let global_index = group_offset + local_index;
                let checkpoint = config.checkpoint.should_checkpoint(global_index);
                let policy_action = config
                    .perturbation
                    .action_for(global_index, config.active_branch);

                let mut ctx = BlockHookContext {
                    group_index,
                    group_id: &group.group_id,
                    kind: &group.kind,
                    local_index,
                    global_index,
                    total_blocks,
                    window_range: Some((win_range.start, win_range.end)),
                    branch: config.active_branch,
                    branches: config.branches,
                    checkpoint,
                    perturbation: policy_action,
                };

                // 1. pre_block (SkipBlock avoids loading weights)
                state = match hooks.pre_block(state, &ctx).map_err(CandleError::from)? {
                    BlockPreResult::Continue(s) => s,
                    BlockPreResult::SkipBlock(skipped) => {
                        if config.observation.should_observe(global_index) {
                            hooks
                                .observe(BlockObservationTap {
                                    ctx,
                                    state: &skipped,
                                })
                                .map_err(CandleError::from)?;
                            recorded.observations_emitted += 1;
                        }
                        *cursor += 1;
                        if local_index + 1 == win_end {
                            evict_window(active_window, hooks, recorded);
                        }
                        state = skipped;
                        continue;
                    }
                };

                // 2. perturb (SkipBlock avoids loading weights)
                let effective_perturbation = hooks.perturb(&ctx, policy_action);
                ctx.perturbation = effective_perturbation;
                if effective_perturbation.is_active() {
                    recorded.perturbations_applied += 1;
                }
                if effective_perturbation == BlockPerturbationAction::SkipBlock {
                    if config.observation.should_observe(global_index) {
                        hooks
                            .observe(BlockObservationTap { ctx, state: &state })
                            .map_err(CandleError::from)?;
                        recorded.observations_emitted += 1;
                    }
                    *cursor += 1;
                    if local_index + 1 == win_end {
                        evict_window(active_window, hooks, recorded);
                    }
                    continue;
                }

                // 3. Prefetch block weights onto transfer stream via pinned staging.
                let view = &mut active_window
                    .as_mut()
                    .expect("active window open before block load")
                    .view;
                let (token, block) =
                    driver.prefetch_block(local_index, || load_block(view, local_index))?;
                recorded.blocks_materialized += 1;
                *cursor += 1;

                return Ok((
                    state,
                    Some(PreparedBlock {
                        ctx,
                        token,
                        block,
                        is_window_end: local_index + 1 == win_end,
                    }),
                ));
            }
            Ok((state, None))
        };

        let outcome: Result<S> = (|| {
            let mut cursor = 0usize;
            let (mut state, mut current) = prepare_next(
                init,
                &mut cursor,
                &mut active_window,
                hooks,
                &mut recorded,
                driver,
            )?;

            while let Some(cur) = current.take() {
                // Ensure `cur.block`'s H2D transfer is visible to the compute stream.
                driver.wait_ready(&cur.token, cur.ctx.local_index)?;

                let is_poisoned_err = |err: &CandleError| {
                    matches!(
                        err,
                        CandleError::ProviderPoisoned(_) | CandleError::ProcessPoisoned(_)
                    )
                };

                // Steps 4-7 execute on the compute stream. Capture any non-poisoned error before
                // dropping `cur` so `transfer_stream` still orders `cur`'s async free behind any
                // compute work already enqueued on `compute_stream`.
                let step_outcome =
                    (|mut step_state: S| -> Result<(S, Option<ExtraKvPayload<H::ExtraKv>>)> {
                        // 4. extra_kv
                        let extra_kv = hooks
                            .extra_kv(&step_state, &cur.ctx)
                            .map_err(CandleError::from)?;
                        if extra_kv.is_some() {
                            recorded.extra_kv_injections += 1;
                        }

                        // 5. run_block (async compute launch on CUDA compute stream)
                        step_state = if cur.ctx.checkpoint {
                            if hooks.handles_checkpoint() {
                                recorded.checkpoints_applied += 1;
                            }
                            hooks
                                .checkpoint(step_state, &cur.ctx, |inner| {
                                    run_block(&cur.block, inner, extra_kv.as_ref(), &cur.ctx)
                                        .map_err(gen_core::Error::from)
                                })
                                .map_err(CandleError::from)?
                        } else {
                            run_block(&cur.block, step_state, extra_kv.as_ref(), &cur.ctx)?
                        };
                        recorded.blocks_executed += 1;

                        // 6. post_block
                        step_state = hooks
                            .post_block(step_state, &cur.ctx)
                            .map_err(CandleError::from)?
                            .into_state();

                        // 7. observe
                        if config.observation.should_observe(cur.ctx.global_index) {
                            hooks
                                .observe(BlockObservationTap {
                                    ctx: cur.ctx,
                                    state: &step_state,
                                })
                                .map_err(CandleError::from)?;
                            recorded.observations_emitted += 1;
                        }

                        Ok((step_state, extra_kv))
                    })(state);

                let (post_state, extra_kv) = match step_outcome {
                    Ok(pair) => pair,
                    Err(err) => {
                        if !is_poisoned_err(&err) {
                            let _ = driver.record_compute_done(&cur.token);
                            let _ = driver.before_release_block(&cur.token);
                        }
                        drop(cur);
                        return Err(err);
                    }
                };
                state = post_state;

                // Record compute completion on `compute_stream` immediately after step 7
                // (`observe`) and BEFORE prefetching block `i+1` so H2D overlaps compute.
                driver.record_compute_done(&cur.token)?;

                // Evict the finished window's view BEFORE opening the next window's view while
                // keeping `cur.block` alive across the upcoming prefetch of block `i+1`.
                if cur.is_window_end {
                    evict_window(&mut active_window, hooks, &mut recorded);
                }

                // Overlap H2D prefetch of the next block with GPU compute of `cur.block`.
                let next_outcome = prepare_next(
                    state,
                    &mut cursor,
                    &mut active_window,
                    hooks,
                    &mut recorded,
                    driver,
                );

                match next_outcome {
                    Ok((next_state, next)) => {
                        state = next_state;
                        current = next;

                        // Order `transfer_stream` behind `compute_done_event` BEFORE dropping
                        // `cur.block` so CUDA queues `cur`'s async free strictly after
                        // `compute_stream` finishes reading `cur.block` (and after `next`'s H2D,
                        // preserving peak = 2). Applies to the final block (`next = None`) too.
                        let release_res = driver.before_release_block(&cur.token);
                        drop(extra_kv);
                        drop(cur);
                        release_res?;
                    }
                    Err(err) => {
                        if !is_poisoned_err(&err) {
                            let _ = driver.before_release_block(&cur.token);
                        }
                        drop(extra_kv);
                        drop(cur);
                        return Err(err);
                    }
                }
            }

            Ok(state)
        })();

        // Ensure any still-open window view is dropped and evicted on error/cancel paths.
        evict_window(&mut active_window, hooks, &mut recorded);
        diag.merge(recorded);

        let poisoned = matches!(
            outcome,
            Err(CandleError::ProviderPoisoned(_) | CandleError::ProcessPoisoned(_))
        );
        let finished = driver.finish(poisoned);
        match (outcome, finished) {
            (Ok(state), Ok(())) => Ok(state),
            (Ok(_), Err(finish_err)) => Err(finish_err),
            (Err(primary), _) => Err(primary),
        }
    }

    /// Execute a streamed block group over Candle weights with window-level batch materialization
    /// (`load_window` runs once per window `Range<usize>`, keeping all blocks in the window live
    /// together, followed by mandatory per-forward teardown `Device::synchronize()`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_windows<V, Block, S, H>(
        &self,
        device: &Device,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        load_window: impl FnMut(&mut V, std::ops::Range<usize>) -> Result<Vec<Block>>,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<S>,
    {
        let mut diag = BlockStackDiagnostics::default();
        let state = self.run_streamed_windows_into(
            device,
            group_index,
            config,
            cancel,
            init,
            hooks,
            &mut diag,
            open_view,
            load_window,
            run_block,
        )?;
        Ok((state, diag))
    }

    /// Execute a streamed block group with window-level batch materialization, accumulating
    /// diagnostics into `diag` and synchronizing `device` once at teardown on every exit path.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_windows_into<V, Block, S, H>(
        &self,
        device: &Device,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        open_view: impl FnMut() -> Result<V>,
        mut load_window: impl FnMut(&mut V, std::ops::Range<usize>) -> Result<Vec<Block>>,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        H: BlockStackHooks<S>,
    {
        let mut backend = CandleBlockWindowBackend::new(open_view);
        let outcome = self
            .inner
            .run_streamed_windows_into(
                group_index,
                &mut backend,
                config,
                cancel,
                init,
                hooks,
                diag,
                |view, range| load_window(view, range).map_err(gen_core::Error::from),
                |_state| Ok(()),
                |block, state, kv, ctx| {
                    run_block(block, state, kv, ctx).map_err(gen_core::Error::from)
                },
            )
            .map_err(CandleError::from);
        crate::exec_policy::synchronize_result(device, outcome)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_streamed_with_sync<V, Block, S, H>(
        &self,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        mut load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
        teardown_sync: impl FnOnce() -> Result<()>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<S>,
    {
        let mut backend = CandleBlockWindowBackend::new(open_view);
        let outcome = self
            .inner
            .run_streamed(
                group_index,
                &mut backend,
                config,
                cancel,
                init,
                hooks,
                |view, idx| load_block(view, idx).map_err(gen_core::Error::from),
                |_state| Ok(()),
                |block, state, kv, ctx| {
                    run_block(block, state, kv, ctx).map_err(gen_core::Error::from)
                },
            )
            .map_err(CandleError::from);
        if matches!(
            outcome,
            Err(CandleError::ProviderPoisoned(_) | CandleError::ProcessPoisoned(_))
        ) {
            return outcome;
        }
        let synced = teardown_sync();
        match outcome {
            Err(primary) => Err(primary),
            Ok(value) => {
                synced?;
                Ok(value)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn candle_block_stack_syncs_once_at_teardown_and_preserves_primary_errors() {
        let layout = BlockStackLayout::single_group(
            "candle_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();

        // 1. Success path: one sync after all windows complete.
        let log = RefCell::new(Vec::<String>::new());
        let (out, diag) = stack
            .run_streamed_with_sync(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                || {
                    log.borrow_mut().push("open".into());
                    Ok(())
                },
                |_v, idx| Ok(idx + 1),
                |b, s, _kv, ctx| {
                    log.borrow_mut().push(format!("run:{}", ctx.local_index));
                    Ok(s + *b)
                },
                || {
                    log.borrow_mut().push("sync".into());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(out, 10);
        assert_eq!(diag.blocks_executed, 4);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(
            log.borrow().as_slice(),
            ["open", "run:0", "run:1", "open", "run:2", "run:3", "sync"]
        );

        // 2. Cancelled path: synchronizes and preserves typed CandleError::Canceled.
        let cancel = CancelFlag::default();
        cancel.cancel();
        let synced = RefCell::new(false);
        let err = stack
            .run_streamed_with_sync(
                0,
                &BlockStackConfig::windowed(2),
                &cancel,
                0usize,
                &mut NoopBlockHooks,
                || Ok(()),
                |_v, idx| Ok(idx),
                |_b, s, _kv, _ctx| Ok(s),
                || {
                    *synced.borrow_mut() = true;
                    Ok(())
                },
            )
            .unwrap_err();
        assert!(matches!(err, CandleError::Canceled));
        assert!(*synced.borrow());

        // 3. Window error stays primary even if teardown sync fails.
        let synced2 = RefCell::new(false);
        let err2 = stack
            .run_streamed_with_sync(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                || Ok(()),
                |_v, idx| Ok(idx),
                |_b, _s, _kv, _ctx| Err(CandleError::Msg("block boom".into())),
                || {
                    *synced2.borrow_mut() = true;
                    Err(CandleError::Msg("sync boom".into()))
                },
            )
            .unwrap_err();
        assert!(matches!(err2, CandleError::Msg(ref m) if m == "block boom"));
        assert!(*synced2.borrow());

        // 4. Poisoned error suppresses teardown sync (PIPE-15).
        let synced3 = RefCell::new(false);
        let err3 = stack
            .run_streamed_with_sync(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                || Ok(()),
                |_v, idx| Ok(idx),
                |_b, _s, _kv, _ctx| Err(CandleError::ProviderPoisoned("corrupt".into())),
                || {
                    *synced3.borrow_mut() = true;
                    Ok(())
                },
            )
            .unwrap_err();
        assert!(matches!(err3, CandleError::ProviderPoisoned(_)));
        assert!(!*synced3.borrow(), "poisoned error must suppress GPU sync");
    }

    #[test]
    fn candle_post_block_hook_bridges_candle_errors_and_updates_state() {
        let layout = BlockStackLayout::single_group(
            "candle_hook",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 2),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let mut hook =
            CandlePostBlockHook::new(|state: usize, ctx| Ok(state + ctx.global_index + 5));
        let (out, diag) = stack
            .run_resident(
                0,
                &[1usize, 2],
                &BlockStackConfig::resident_default(),
                &CancelFlag::default(),
                0usize,
                &mut hook,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        // block 0: 0 + 1 + 5 = 6; block 1: 6 + 2 + 6 = 14
        assert_eq!(out, 14);
        assert_eq!(diag.blocks_executed, 2);
    }

    #[test]
    fn candle_block_stack_run_streamed_windows_materializes_once_per_window() {
        let layout = BlockStackLayout::single_group(
            "candle_windows",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let mut loaded_ranges = Vec::new();
        let (out, diag) = stack
            .run_streamed_windows(
                &Device::Cpu,
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                || Ok(()),
                |_v, range| {
                    loaded_ranges.push(range.clone());
                    Ok(range.map(|i| i + 1).collect())
                },
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        assert_eq!(out, 10);
        assert_eq!(loaded_ranges, vec![0..2, 2..4]);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.blocks_materialized, 4);
        assert_eq!(diag.blocks_executed, 4);
        assert_eq!(diag.evictions, 2);
    }

    struct RecordingMockDriver<'a> {
        log: &'a RefCell<Vec<String>>,
        next_slot: usize,
        finished_poisoned: Option<bool>,
        fail_finish: bool,
    }

    impl<'a> RecordingMockDriver<'a> {
        fn new(log: &'a RefCell<Vec<String>>) -> Self {
            Self {
                log,
                next_slot: 0,
                finished_poisoned: None,
                fail_finish: false,
            }
        }
    }

    impl BlockPrefetchDriver for RecordingMockDriver<'_> {
        type Token = (usize, usize);

        fn prefetch_block<Block>(
            &mut self,
            local_index: usize,
            load: impl FnOnce() -> Result<Block>,
        ) -> Result<(Self::Token, Block)> {
            let slot = self.next_slot;
            self.next_slot = (self.next_slot + 1) % DOUBLE_BUFFER_SLOTS;
            self.log
                .borrow_mut()
                .push(format!("prefetch:{local_index}:slot{slot}"));
            let block = load()?;
            Ok(((slot, local_index), block))
        }

        fn wait_ready(&mut self, token: &Self::Token, local_index: usize) -> Result<()> {
            assert_eq!(token.1, local_index);
            self.log
                .borrow_mut()
                .push(format!("wait:{local_index}:slot{}", token.0));
            Ok(())
        }

        fn record_compute_done(&mut self, token: &Self::Token) -> Result<()> {
            self.log
                .borrow_mut()
                .push(format!("record_compute_done:{}:slot{}", token.1, token.0));
            Ok(())
        }

        fn before_release_block(&mut self, token: &Self::Token) -> Result<()> {
            self.log
                .borrow_mut()
                .push(format!("before_release:{}:slot{}", token.1, token.0));
            Ok(())
        }

        fn finish(&mut self, poisoned: bool) -> Result<()> {
            self.finished_poisoned = Some(poisoned);
            self.log
                .borrow_mut()
                .push(format!("finish:poisoned={poisoned}"));
            if self.fail_finish {
                Err(CandleError::Msg("driver finish boom".into()))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn double_buffered_prefetch_matches_one_block_sync_bit_exact_and_overlaps() {
        struct TrackedBlock<'a> {
            index: usize,
            scale: f32,
            bias: f32,
            live: &'a RefCell<usize>,
            log: &'a RefCell<Vec<String>>,
        }
        impl Drop for TrackedBlock<'_> {
            fn drop(&mut self) {
                *self.live.borrow_mut() -= 1;
                self.log.borrow_mut().push(format!("drop:{}", self.index));
            }
        }

        struct TrackedView<'a> {
            live_views: &'a RefCell<usize>,
        }
        impl Drop for TrackedView<'_> {
            fn drop(&mut self) {
                *self.live_views.borrow_mut() -= 1;
            }
        }

        let n_blocks = 7usize;
        let layout = BlockStackLayout::single_group(
            "synthetic_prefetch_parity",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, n_blocks)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let init: Vec<f32> = (0..16).map(|i| (i as f32) * 0.125 - 0.75).collect();
        let weights: Vec<(f32, f32)> = (0..n_blocks)
            .map(|i| (1.0 + (i as f32 + 1.0) * 0.03125, -0.05 * (i as f32 + 1.0)))
            .collect();

        // Reference: 1-block synchronous streaming (`window_size = 1`).
        let sync_live = RefCell::new(0usize);
        let sync_peak = RefCell::new(0usize);
        let sync_log = RefCell::new(Vec::<String>::new());
        let (sync_out, sync_diag, sync_prefetch_diag) = stack
            .run_streamed_with_prefetch(
                &Device::Cpu,
                0,
                &BlockStackConfig::windowed(1),
                &PinnedPrefetchOptions::auto(),
                &CancelFlag::default(),
                init.clone(),
                &mut NoopBlockHooks,
                || Ok(()),
                |_v, idx| {
                    let mut l = sync_live.borrow_mut();
                    *l += 1;
                    let mut p = sync_peak.borrow_mut();
                    *p = (*p).max(*l);
                    Ok(TrackedBlock {
                        index: idx,
                        scale: weights[idx].0,
                        bias: weights[idx].1,
                        live: &sync_live,
                        log: &sync_log,
                    })
                },
                |b, mut state, _kv, _ctx| {
                    for x in &mut state {
                        *x = *x * b.scale + b.bias;
                    }
                    Ok(state)
                },
            )
            .unwrap();
        assert_eq!(*sync_peak.borrow(), 1, "1-block sync holds at most 1 block");
        assert!(!sync_prefetch_diag.engaged);
        assert_eq!(
            sync_prefetch_diag.skip_reason,
            Some(PinnedPrefetchSkipReason::SingleBlockWindow)
        );
        assert_eq!(sync_prefetch_diag.peak_pinned_host_bytes, 0);

        // Double-buffered prefetch with `window_size = 2` (ragged tail: 0..2, 2..4, 4..6, 6..7)
        // and `window_size = 3` (ragged tail: 0..3, 3..6, 6..7).
        for window_size in [2usize, 3usize] {
            let log = RefCell::new(Vec::<String>::new());
            let live_blocks = RefCell::new(0usize);
            let peak_blocks = RefCell::new(0usize);
            let live_views = RefCell::new(0usize);
            let peak_views = RefCell::new(0usize);
            let mut driver = RecordingMockDriver::new(&log);
            let mut diag = BlockStackDiagnostics::default();

            let prefetched_out = stack
                .run_streamed_into_with_driver(
                    0,
                    &BlockStackConfig::windowed(window_size),
                    &CancelFlag::default(),
                    init.clone(),
                    &mut NoopBlockHooks,
                    &mut diag,
                    &mut driver,
                    || {
                        let mut lv = live_views.borrow_mut();
                        *lv += 1;
                        let mut pv = peak_views.borrow_mut();
                        *pv = (*pv).max(*lv);
                        Ok(TrackedView {
                            live_views: &live_views,
                        })
                    },
                    |_v, idx| {
                        let mut l = live_blocks.borrow_mut();
                        *l += 1;
                        let mut p = peak_blocks.borrow_mut();
                        *p = (*p).max(*l);
                        Ok(TrackedBlock {
                            index: idx,
                            scale: weights[idx].0,
                            bias: weights[idx].1,
                            live: &live_blocks,
                            log: &log,
                        })
                    },
                    |b, mut state, _kv, _ctx| {
                        log.borrow_mut().push(format!("compute:{}", b.index));
                        for x in &mut state {
                            *x = *x * b.scale + b.bias;
                        }
                        Ok(state)
                    },
                )
                .unwrap();

            // Bit-exact output parity vs 1-block sync.
            let sync_bits: Vec<u32> = sync_out.iter().map(|v| v.to_bits()).collect();
            let prefetched_bits: Vec<u32> = prefetched_out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                prefetched_bits, sync_bits,
                "double-buffered prefetch (window={window_size}) must be bit-exact vs 1-block sync"
            );

            assert_eq!(*live_blocks.borrow(), 0);
            assert_eq!(
                *peak_blocks.borrow(),
                2,
                "double-buffered prefetch must hold exactly 2 blocks peak (never 3)"
            );
            assert_eq!(*live_views.borrow(), 0);
            assert_eq!(
                *peak_views.borrow(),
                1,
                "never two window views live simultaneously"
            );
            assert_eq!(diag.blocks_executed, sync_diag.blocks_executed);
            assert_eq!(diag.blocks_materialized, sync_diag.blocks_materialized);
            assert_eq!(diag.windows_opened, n_blocks.div_ceil(window_size) as u64);
            assert_eq!(diag.evictions, n_blocks.div_ceil(window_size) as u64);
            assert_eq!(driver.finished_poisoned, Some(false));

            // Verify exact stream-ordering & overlap sequence for every `i in 0..n_blocks-1`:
            // `compute(i) < record_compute_done(i) < prefetch(i+1) < before_release_block(i) < drop(i) < wait(i+1)`.
            let events = log.borrow();
            for i in 0..n_blocks - 1 {
                let pos_compute_i = events
                    .iter()
                    .position(|e| e == &format!("compute:{i}"))
                    .unwrap();
                let pos_record_done_i = events
                    .iter()
                    .position(|e| e.starts_with(&format!("record_compute_done:{i}:")))
                    .unwrap();
                let pos_prefetch_next = events
                    .iter()
                    .position(|e| e.starts_with(&format!("prefetch:{}:", i + 1)))
                    .unwrap();
                let pos_before_release_i = events
                    .iter()
                    .position(|e| e.starts_with(&format!("before_release:{i}:")))
                    .unwrap();
                let pos_drop_i = events
                    .iter()
                    .position(|e| e == &format!("drop:{i}"))
                    .unwrap();
                let pos_wait_next = events
                    .iter()
                    .position(|e| e.starts_with(&format!("wait:{}:", i + 1)))
                    .unwrap();
                assert!(
                    pos_compute_i < pos_record_done_i
                        && pos_record_done_i < pos_prefetch_next
                        && pos_prefetch_next < pos_before_release_i
                        && pos_before_release_i < pos_drop_i
                        && pos_drop_i < pos_wait_next,
                    "expected compute({i}) < record_compute_done({i}) < prefetch({}) < before_release({i}) < drop({i}) < wait({}), got {:?}",
                    i + 1,
                    i + 1,
                    *events
                );
            }
            // Final block also records compute done and waits before dropping.
            let last = n_blocks - 1;
            let pos_compute_last = events
                .iter()
                .position(|e| e == &format!("compute:{last}"))
                .unwrap();
            let pos_record_done_last = events
                .iter()
                .position(|e| e.starts_with(&format!("record_compute_done:{last}:")))
                .unwrap();
            let pos_before_release_last = events
                .iter()
                .position(|e| e.starts_with(&format!("before_release:{last}:")))
                .unwrap();
            let pos_drop_last = events
                .iter()
                .position(|e| e == &format!("drop:{last}"))
                .unwrap();
            assert!(
                pos_compute_last < pos_record_done_last
                    && pos_record_done_last < pos_before_release_last
                    && pos_before_release_last < pos_drop_last,
                "expected compute({last}) < record_compute_done({last}) < before_release({last}) < drop({last}), got {:?}",
                *events
            );
        }
    }

    #[test]
    fn double_buffered_prefetch_matches_sync_across_hooks_and_skip_block() {
        #[derive(Default)]
        struct FullHooks {
            trace: Vec<String>,
        }

        impl BlockStackHooks<i64> for FullHooks {
            type ExtraKv = i64;

            fn pre_block(
                &mut self,
                state: i64,
                ctx: &BlockHookContext<'_>,
            ) -> gen_core::Result<BlockPreResult<i64>> {
                self.trace.push(format!("pre:{}", ctx.local_index));
                if ctx.local_index == 1 {
                    return Ok(BlockPreResult::SkipBlock(state + 100));
                }
                Ok(BlockPreResult::Continue(state + 1))
            }

            fn perturb(
                &mut self,
                ctx: &BlockHookContext<'_>,
                policy_action: BlockPerturbationAction,
            ) -> BlockPerturbationAction {
                self.trace.push(format!("perturb:{}", ctx.local_index));
                policy_action
            }

            fn extra_kv(
                &mut self,
                _state: &i64,
                ctx: &BlockHookContext<'_>,
            ) -> gen_core::Result<Option<ExtraKvPayload<i64>>> {
                self.trace.push(format!("kv:{}", ctx.local_index));
                Ok(Some(ExtraKvPayload::new(
                    ctx.global_index,
                    (ctx.local_index as i64) * 10,
                )))
            }

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn checkpoint<F>(
                &mut self,
                state: i64,
                ctx: &BlockHookContext<'_>,
                mut run_block: F,
            ) -> gen_core::Result<i64>
            where
                F: FnMut(i64) -> gen_core::Result<i64>,
            {
                self.trace.push(format!("ckpt:{}", ctx.local_index));
                run_block(state)
            }

            fn post_block(
                &mut self,
                state: i64,
                ctx: &BlockHookContext<'_>,
            ) -> gen_core::Result<BlockPostResult<i64>> {
                self.trace.push(format!("post:{}", ctx.local_index));
                Ok(BlockPostResult::Continue(state + 2))
            }

            fn observe(&mut self, tap: BlockObservationTap<'_, i64>) -> gen_core::Result<()> {
                self.trace
                    .push(format!("obs:{}:{}", tap.ctx.local_index, tap.state));
                Ok(())
            }

            fn on_window_open(
                &mut self,
                _group_index: usize,
                range: std::ops::Range<usize>,
            ) -> gen_core::Result<()> {
                self.trace
                    .push(format!("wopen:{}..{}", range.start, range.end));
                Ok(())
            }

            fn on_window_evict(&mut self, _group_index: usize, range: std::ops::Range<usize>) {
                self.trace
                    .push(format!("wevict:{}..{}", range.start, range.end));
            }
        }

        let layout = BlockStackLayout::single_group(
            "hooks_parity",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 6)
                .with_streamable(true)
                .with_checkpoint(true)
                .with_perturbation(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let config = BlockStackConfig::windowed(2)
            .with_checkpoint(BlockCheckpointPolicy::EveryN(2))
            .with_perturbation(BlockPerturbationPolicy::SkipBlocks {
                layers: vec![3],
                branches: BranchSet::COND,
            })
            .with_observation(BlockObservationPolicy::AllBlocks);

        let mut sync_hooks = FullHooks::default();
        let (sync_out, sync_diag) = stack
            .run_streamed(
                &Device::Cpu,
                0,
                &config,
                &CancelFlag::default(),
                0i64,
                &mut sync_hooks,
                || Ok(()),
                |_v, idx| Ok((idx as i64 + 1) * 3),
                |b, s, kv, _ctx| Ok(s + *b + kv.map_or(0, |p| p.payload)),
            )
            .unwrap();

        let driver_log = RefCell::new(Vec::<String>::new());
        let mut driver = RecordingMockDriver::new(&driver_log);
        let mut prefetch_hooks = FullHooks::default();
        let mut prefetch_diag = BlockStackDiagnostics::default();
        let prefetch_out = stack
            .run_streamed_into_with_driver(
                0,
                &config,
                &CancelFlag::default(),
                0i64,
                &mut prefetch_hooks,
                &mut prefetch_diag,
                &mut driver,
                || Ok(()),
                |_v, idx| Ok((idx as i64 + 1) * 3),
                |b, s, kv, _ctx| Ok(s + *b + kv.map_or(0, |p| p.payload)),
            )
            .unwrap();

        assert_eq!(prefetch_out, sync_out);
        assert_eq!(prefetch_diag, sync_diag);
        assert_eq!(prefetch_hooks.trace, sync_hooks.trace);
        assert_eq!(prefetch_diag.blocks_materialized, 4);
        assert_eq!(prefetch_diag.blocks_executed, 4);
    }

    #[test]
    fn double_buffered_prefetch_preserves_cancel_errors_and_poison_suppression() {
        let layout = BlockStackLayout::single_group(
            "error_paths",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();

        // 1. Pre-cancelled run: 0 windows opened, typed Canceled, driver.finish(false).
        let cancel = CancelFlag::default();
        cancel.cancel();
        let log = RefCell::new(Vec::new());
        let mut driver = RecordingMockDriver::new(&log);
        let mut diag = BlockStackDiagnostics::default();
        let err = stack
            .run_streamed_into_with_driver(
                0,
                &BlockStackConfig::windowed(2),
                &cancel,
                0usize,
                &mut NoopBlockHooks,
                &mut diag,
                &mut driver,
                || Ok(()),
                |_v, idx| Ok(idx),
                |_b, s, _kv, _ctx| Ok(s),
            )
            .unwrap_err();
        assert!(matches!(err, CandleError::Canceled));
        assert_eq!(diag.windows_opened, 0);
        assert_eq!(diag.evictions, 0);
        assert_eq!(driver.finished_poisoned, Some(false));

        // 2. Mid-run error stays primary even if driver.finish fails, and evicts active window.
        let log2 = RefCell::new(Vec::new());
        let mut driver2 = RecordingMockDriver::new(&log2);
        driver2.fail_finish = true;
        let mut diag2 = BlockStackDiagnostics::default();
        let err2 = stack
            .run_streamed_into_with_driver(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                &mut diag2,
                &mut driver2,
                || Ok(()),
                |_v, idx| Ok(idx),
                |b, _s, _kv, _ctx| {
                    if *b == 0 {
                        Err(CandleError::Msg("compute boom".into()))
                    } else {
                        Ok(0)
                    }
                },
            )
            .unwrap_err();
        assert!(matches!(err2, CandleError::Msg(ref m) if m == "compute boom"));
        assert_eq!(diag2.windows_opened, 1);
        assert_eq!(diag2.evictions, 1);
        assert_eq!(driver2.finished_poisoned, Some(false));

        // 3. Poison error passes poisoned=true to driver.finish (PIPE-15) and suppresses GPU
        //    ordering hooks on the poisoned context.
        let log3 = RefCell::new(Vec::new());
        let mut driver3 = RecordingMockDriver::new(&log3);
        let mut diag3 = BlockStackDiagnostics::default();
        let err3 = stack
            .run_streamed_into_with_driver(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                &mut diag3,
                &mut driver3,
                || Ok(()),
                |_v, idx| Ok(idx),
                |_b, _s, _kv, _ctx| Err(CandleError::ProviderPoisoned("gpu fault".into())),
            )
            .unwrap_err();
        assert!(matches!(err3, CandleError::ProviderPoisoned(_)));
        assert_eq!(driver3.finished_poisoned, Some(true));
        assert!(
            !log3
                .borrow()
                .iter()
                .any(|e| e.starts_with("record_compute_done:") || e.starts_with("before_release:")),
            "poisoned error must suppress CUDA event ordering hooks, got {:?}",
            *log3.borrow()
        );

        // 4. `prepare_next` error while `cur` (block 0) is still live MUST invoke
        //    `before_release_block(0)` BEFORE `drop(cur)` so CUDA never frees block 0 before
        //    compute_stream finishes reading it.
        struct DropLoggedBlock<'a> {
            index: usize,
            log: &'a RefCell<Vec<String>>,
        }
        impl Drop for DropLoggedBlock<'_> {
            fn drop(&mut self) {
                self.log.borrow_mut().push(format!("drop:{}", self.index));
            }
        }

        let log4 = RefCell::new(Vec::new());
        let mut driver4 = RecordingMockDriver::new(&log4);
        let mut diag4 = BlockStackDiagnostics::default();
        let err4 = stack
            .run_streamed_into_with_driver(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                &mut diag4,
                &mut driver4,
                || Ok(()),
                |_v, idx| {
                    if idx == 1 {
                        Err(CandleError::Msg("prefetch boom".into()))
                    } else {
                        Ok(DropLoggedBlock {
                            index: idx,
                            log: &log4,
                        })
                    }
                },
                |b, s, _kv, _ctx| {
                    log4.borrow_mut().push(format!("compute:{}", b.index));
                    Ok(s + 1)
                },
            )
            .unwrap_err();
        assert!(matches!(err4, CandleError::Msg(ref m) if m == "prefetch boom"));
        assert_eq!(driver4.finished_poisoned, Some(false));
        {
            let events = log4.borrow();
            let pos_compute_0 = events.iter().position(|e| e == "compute:0").unwrap();
            let pos_record_0 = events
                .iter()
                .position(|e| e.starts_with("record_compute_done:0:"))
                .unwrap();
            let pos_prefetch_1 = events
                .iter()
                .position(|e| e.starts_with("prefetch:1:"))
                .unwrap();
            let pos_before_release_0 = events
                .iter()
                .position(|e| e.starts_with("before_release:0:"))
                .unwrap();
            let pos_drop_0 = events.iter().position(|e| e == "drop:0").unwrap();
            assert!(
                pos_compute_0 < pos_record_0
                    && pos_record_0 < pos_prefetch_1
                    && pos_prefetch_1 < pos_before_release_0
                    && pos_before_release_0 < pos_drop_0,
                "prepare_next error must call before_release(0) before drop(0), got {:?}",
                *events
            );
        }

        // 5. Mid-run cancel during `prepare_next` (after block 0 computed) also calls
        //    `before_release_block(0)` BEFORE `drop(0)`.
        let cancel5 = CancelFlag::default();
        let log5 = RefCell::new(Vec::new());
        let mut driver5 = RecordingMockDriver::new(&log5);
        let mut diag5 = BlockStackDiagnostics::default();
        let err5 = stack
            .run_streamed_into_with_driver(
                0,
                &BlockStackConfig::windowed(2),
                &cancel5,
                0usize,
                &mut NoopBlockHooks,
                &mut diag5,
                &mut driver5,
                || Ok(()),
                |_v, idx| {
                    Ok(DropLoggedBlock {
                        index: idx,
                        log: &log5,
                    })
                },
                |b, s, _kv, _ctx| {
                    log5.borrow_mut().push(format!("compute:{}", b.index));
                    cancel5.cancel();
                    Ok(s + 1)
                },
            )
            .unwrap_err();
        assert!(matches!(err5, CandleError::Canceled));
        assert_eq!(driver5.finished_poisoned, Some(false));
        {
            let events = log5.borrow();
            let pos_record_0 = events
                .iter()
                .position(|e| e.starts_with("record_compute_done:0:"))
                .unwrap();
            let pos_before_release_0 = events
                .iter()
                .position(|e| e.starts_with("before_release:0:"))
                .unwrap();
            let pos_drop_0 = events.iter().position(|e| e == "drop:0").unwrap();
            assert!(
                pos_record_0 < pos_before_release_0 && pos_before_release_0 < pos_drop_0,
                "prepare_next cancel must call before_release(0) before drop(0), got {:?}",
                *events
            );
        }
    }
}
