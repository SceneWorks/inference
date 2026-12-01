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
    {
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
        crate::exec_policy::synchronize_result(device, outcome)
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
}
