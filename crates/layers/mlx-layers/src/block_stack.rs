//! Apple MLX L1 transformer [`BlockStack`] driver (`SW-7007` / `COMP-3` / `BACK-2`).
//!
//! Binds [`gen_core::block_stack::BlockStack`] to MLX's two backend invariants:
//!
//! 1. **Lazy-graph materialization via [`crate::exec_policy`]**: before a streamed residency window
//!    drops its weights view, carried activations must be materialized so unevaluated MLX graph
//!    nodes do not keep the window's weight buffers alive (`SC-15750`).
//! 2. **Allocator cache release (`mlx_rs::memory::clear_cache`)**: invoked on every window exit
//!    path (including cancellation and execution error) after the window view drops, delegating
//!    lifecycle ordering directly to [`gen_core::block_window::run_windowed`].

use gen_core::block_window::BlockWindowBackend;
use gen_core::runtime::CancelFlag;
use mlx_rs::Array;

pub use gen_core::block_stack::{
    AtomicBlockStackDiagnostics, AttnPerturbationSerde, BlockCheckpointPolicy, BlockGroupKind,
    BlockGroupLayout, BlockGroupSource, BlockHookContext, BlockLocation, BlockObservationPolicy,
    BlockObservationTap, BlockPerturbationAction, BlockPerturbationPolicy, BlockPostResult,
    BlockPreResult, BlockResidencyPolicy, BlockStack, BlockStackConfig, BlockStackDiagnostics,
    BlockStackHooks, BlockStackLayout, BlockStreamMode, BranchKind, BranchSet, CompositeBlockHooks,
    ExtraKvPayload, NoopBlockHooks, ObserveBlockHook, PostBlockHook, PreBlockHook,
};

use crate::{Error, Result};

/// Carried activation state that knows how to materialize itself through [`crate::exec_policy`]
/// before a streamed MLX block window drops.
pub trait MlxBlockState {
    fn materialize_mlx(&self) -> Result<()>;
}

impl MlxBlockState for Array {
    #[inline]
    fn materialize_mlx(&self) -> Result<()> {
        crate::exec_policy::materialize(self)
    }
}

impl MlxBlockState for (Array, Array) {
    #[inline]
    fn materialize_mlx(&self) -> Result<()> {
        crate::exec_policy::materialize_all([&self.0, &self.1])
    }
}

impl MlxBlockState for (Array, Array, Array) {
    #[inline]
    fn materialize_mlx(&self) -> Result<()> {
        crate::exec_policy::materialize_all([&self.0, &self.1, &self.2])
    }
}

impl MlxBlockState for Vec<Array> {
    #[inline]
    fn materialize_mlx(&self) -> Result<()> {
        crate::exec_policy::materialize_all(self.iter())
    }
}

/// Closure-backed `post_block` hook accepting [`crate::Result`] so MLX families can use `?`
/// directly inside post-block residual injectors.
pub struct MlxPostBlockHook<F>(pub F);

impl<F> MlxPostBlockHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for MlxPostBlockHook<F>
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
pub struct MlxPreBlockHook<F>(pub F);

impl<F> MlxPreBlockHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for MlxPreBlockHook<F>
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
pub struct MlxObserveHook<F>(pub F);

impl<F> MlxObserveHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(BlockObservationTap<'_, S>) -> Result<()>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for MlxObserveHook<F>
where
    F: FnMut(BlockObservationTap<'_, S>) -> Result<()>,
{
    type ExtraKv = ();

    fn observe(&mut self, tap: BlockObservationTap<'_, S>) -> gen_core::Result<()> {
        (self.0)(tap).map_err(gen_core::Error::from)
    }
}

/// MLX window-backend adapter over a view-opener closure and allocator release closure.
pub struct MlxBlockWindowBackend<V, F, R> {
    open: F,
    release: R,
    _view: std::marker::PhantomData<fn() -> V>,
}

impl<V, F> MlxBlockWindowBackend<V, F, fn()>
where
    F: FnMut() -> Result<V>,
{
    /// Bind `open` to MLX's standard `mlx_rs::memory::clear_cache` release hook.
    pub fn new(open: F) -> Self {
        Self {
            open,
            release: mlx_rs::memory::clear_cache,
            _view: std::marker::PhantomData,
        }
    }
}

impl<V, F, R> MlxBlockWindowBackend<V, F, R>
where
    F: FnMut() -> Result<V>,
    R: Fn(),
{
    /// Bind `open` to an explicit `release` callback (used for testing/instrumentation).
    pub fn with_release(open: F, release: R) -> Self {
        Self {
            open,
            release,
            _view: std::marker::PhantomData,
        }
    }
}

impl<V, F, R> BlockWindowBackend for MlxBlockWindowBackend<V, F, R>
where
    F: FnMut() -> Result<V>,
    R: Fn(),
{
    type View = V;

    fn open_view(&mut self) -> gen_core::Result<V> {
        (self.open)().map_err(gen_core::Error::from)
    }

    fn release(&self) {
        (self.release)();
    }
}

/// MLX-specialized wrapper around [`gen_core::block_stack::BlockStack`].
///
/// Bridges [`crate::Error`] 1:1 across the `gen_core` boundary (preserving typed `Canceled`,
/// `Unsupported`, `MissingTensor`, and poison variants) and wires MLX's `clear_cache` and
/// [`MlxBlockState`] materialization invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxBlockStack {
    inner: BlockStack,
}

impl MlxBlockStack {
    pub fn new(layout: BlockStackLayout) -> Result<Self> {
        Ok(Self {
            inner: BlockStack::new(layout).map_err(Error::from)?,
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
            .map_err(Error::from)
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
            .map_err(Error::from)
    }

    /// Execute a streamed block group with MLX's `clear_cache` window release and caller-supplied
    /// `materialize_state` (typically [`crate::exec_policy::materialize`] / `materialize_all`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed<V, Block, S, H>(
        &self,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        materialize_state: impl Fn(&S) -> Result<()>,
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
        self.run_streamed_with_release(
            group_index,
            config,
            cancel,
            init,
            hooks,
            open_view,
            load_block,
            materialize_state,
            mlx_rs::memory::clear_cache,
            run_block,
        )
    }

    /// Execute a streamed block group for any [`MlxBlockState`], automatically routing per-window
    /// materialization through [`crate::exec_policy`] and eviction through `clear_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_state<V, Block, S, H>(
        &self,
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
        S: MlxBlockState,
        H: BlockStackHooks<S>,
    {
        self.run_streamed(
            group_index,
            config,
            cancel,
            init,
            hooks,
            open_view,
            load_block,
            |state| state.materialize_mlx(),
            run_block,
        )
    }

    /// Streamed execution with an injectable `release` hook for deterministic unit verification
    /// without relying on process-wide Metal allocator state.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_with_release<V, Block, S, H>(
        &self,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        mut load_block: impl FnMut(&mut V, usize) -> Result<Block>,
        materialize_state: impl Fn(&S) -> Result<()>,
        release: impl Fn(),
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
        let mut backend = MlxBlockWindowBackend::with_release(open_view, release);
        self.inner
            .run_streamed(
                group_index,
                &mut backend,
                config,
                cancel,
                init,
                hooks,
                |view, idx| load_block(view, idx).map_err(gen_core::Error::from),
                |state| materialize_state(state).map_err(gen_core::Error::from),
                |block, state, kv, ctx| {
                    run_block(block, state, kv, ctx).map_err(gen_core::Error::from)
                },
            )
            .map_err(Error::from)
    }

    /// Execute a streamed block group with window-level batch materialization (loading an entire
    /// `Range<usize>` window at once, e.g. shard-selective key opening in Iris) with MLX's
    /// `clear_cache` release hook (`SW-7009` / `MEM-1`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_windows<V, Block, S, H>(
        &self,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        load_window: impl FnMut(&mut V, std::ops::Range<usize>) -> Result<Vec<Block>>,
        materialize_state: impl Fn(&S) -> Result<()>,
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
        self.run_streamed_windows_with_release(
            group_index,
            config,
            cancel,
            init,
            hooks,
            open_view,
            load_window,
            materialize_state,
            mlx_rs::memory::clear_cache,
            run_block,
        )
    }

    /// Window-level batch streamed execution with an injectable `release` hook for deterministic
    /// unit tests.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_windows_with_release<V, Block, S, H>(
        &self,
        group_index: usize,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        open_view: impl FnMut() -> Result<V>,
        mut load_window: impl FnMut(&mut V, std::ops::Range<usize>) -> Result<Vec<Block>>,
        materialize_state: impl Fn(&S) -> Result<()>,
        release: impl Fn(),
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
        let mut backend = MlxBlockWindowBackend::with_release(open_view, release);
        self.inner
            .run_streamed_windows(
                group_index,
                &mut backend,
                config,
                cancel,
                init,
                hooks,
                |view, range| load_window(view, range).map_err(gen_core::Error::from),
                |state| materialize_state(state).map_err(gen_core::Error::from),
                |block, state, kv, ctx| {
                    run_block(block, state, kv, ctx).map_err(gen_core::Error::from)
                },
            )
            .map_err(Error::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn mlx_block_stack_materializes_before_clear_cache_and_preserves_typed_errors() {
        let layout = BlockStackLayout::single_group(
            "mlx_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 3)
                .with_streamable(true),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let events = Rc::new(RefCell::new(Vec::<String>::new()));

        let e_open = Rc::clone(&events);
        let e_load = Rc::clone(&events);
        let e_mat = Rc::clone(&events);
        let e_rel = Rc::clone(&events);
        let e_run = Rc::clone(&events);
        let (out, diag) = stack
            .run_streamed_with_release(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                move || {
                    e_open.borrow_mut().push("open".into());
                    Ok(())
                },
                move |_view, idx| {
                    e_load.borrow_mut().push(format!("load:{idx}"));
                    Ok(idx + 1)
                },
                move |_state| {
                    e_mat.borrow_mut().push("materialize".into());
                    Ok(())
                },
                move || {
                    e_rel.borrow_mut().push("clear_cache".into());
                },
                move |block, state, _kv, ctx| {
                    e_run.borrow_mut().push(format!("run:{}", ctx.local_index));
                    Ok(state + *block)
                },
            )
            .unwrap();

        assert_eq!(out, 6);
        assert_eq!(diag.blocks_executed, 3);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.blocks_materialized, 3);
        assert_eq!(diag.evictions, 2);
        assert_eq!(
            events.borrow().as_slice(),
            [
                "open",
                "load:0",
                "run:0",
                "load:1",
                "run:1",
                "materialize",
                "clear_cache",
                "open",
                "load:2",
                "run:2",
                "materialize",
                "clear_cache",
            ]
        );

        // Typed cancellation and MissingTensor survive the gen_core boundary.
        let cancel = CancelFlag::default();
        cancel.cancel();
        let err = stack
            .run_streamed_with_release(
                0,
                &BlockStackConfig::windowed(2),
                &cancel,
                0usize,
                &mut NoopBlockHooks,
                || Ok(()),
                |_v, idx| Ok(idx),
                |_| Ok(()),
                || {},
                |_b, s, _kv, _ctx| Ok(s),
            )
            .unwrap_err();
        assert!(matches!(err, Error::Canceled));

        let err2 = stack
            .run_resident(
                0,
                &[0usize, 1, 2],
                &BlockStackConfig::resident_default(),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                |_b, _s, _kv, _ctx| Err(Error::MissingTensor("blocks.0.weight".into())),
            )
            .unwrap_err();
        assert!(matches!(err2, Error::MissingTensor(ref k) if k == "blocks.0.weight"));
    }

    #[test]
    fn mlx_post_block_hook_bridges_mlx_errors_and_updates_state() {
        let layout = BlockStackLayout::single_group(
            "mlx_hook",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 2),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let mut hook = MlxPostBlockHook::new(|state: usize, ctx| Ok(state + ctx.global_index + 10));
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
        // block 0: 0 + 1 + 10 = 11; block 1: 11 + 2 + 11 = 24
        assert_eq!(out, 24);
        assert_eq!(diag.blocks_executed, 2);
    }

    #[test]
    fn mlx_block_stack_run_streamed_windows_materializes_and_releases_per_window() {
        let layout = BlockStackLayout::single_group(
            "mlx_window_batch",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 5)
                .with_streamable(true),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let events = Rc::new(RefCell::new(Vec::<String>::new()));

        let e_open = Rc::clone(&events);
        let e_load = Rc::clone(&events);
        let e_mat = Rc::clone(&events);
        let e_rel = Rc::clone(&events);
        let e_run = Rc::clone(&events);
        let (sum, diag) = stack
            .run_streamed_windows_with_release(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                move || {
                    e_open.borrow_mut().push("open".into());
                    Ok(())
                },
                move |_view, range| {
                    e_load
                        .borrow_mut()
                        .push(format!("load_window:{}..{}", range.start, range.end));
                    Ok(range.map(|i| i + 1).collect())
                },
                move |_state| {
                    e_mat.borrow_mut().push("materialize".into());
                    Ok(())
                },
                move || {
                    e_rel.borrow_mut().push("clear_cache".into());
                },
                move |block, state, _kv, ctx| {
                    e_run.borrow_mut().push(format!("run:{}", ctx.local_index));
                    Ok(state + *block)
                },
            )
            .unwrap();
        assert_eq!(sum, 15);
        assert_eq!(diag.windows_opened, 3);
        assert_eq!(diag.blocks_materialized, 5);
        assert_eq!(diag.blocks_executed, 5);
        assert_eq!(
            events.borrow().as_slice(),
            &[
                "open",
                "load_window:0..2",
                "run:0",
                "run:1",
                "materialize",
                "clear_cache",
                "open",
                "load_window:2..4",
                "run:2",
                "run:3",
                "materialize",
                "clear_cache",
                "open",
                "load_window:4..5",
                "run:4",
                "materialize",
                "clear_cache",
            ]
        );
    }
}
