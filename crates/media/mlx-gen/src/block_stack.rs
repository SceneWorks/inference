//! MLX L2 transformer [`BlockStack`] driver and `Weights`-backed streaming conveniences
//! (`SW-7007` / `COMP-3` / `MEM-1`).
//!
//! Re-exports the L1 MLX driver from [`mlx_layers::block_stack`] and adds `Weights`-specialized
//! helpers wired to [`crate::weights::Weights`] + [`crate::exec_policy`] + `clear_cache`.

use gen_core::runtime::CancelFlag;

pub use mlx_layers::block_stack::*;

use crate::weights::Weights;
use crate::Result;

/// Execute a streamed block group whose window view is [`crate::weights::Weights`], delegating
/// window scheduling, hook dispatch, lazy-graph materialization, and `clear_cache` eviction to
/// [`MlxBlockStack`].
///
/// Just as in [`crate::block_residency::run_windowed`], `load_block` MUST drain its accessed keys
/// from `view` (e.g. `view.remove_accessed()`) so the map does not retain a refcounted `Array`
/// handle after the materialized block drops.
#[allow(clippy::too_many_arguments)]
pub fn run_weights_streamed<Block, S, H>(
    stack: &MlxBlockStack,
    group_index: usize,
    config: &BlockStackConfig,
    cancel: &CancelFlag,
    init: S,
    hooks: &mut H,
    open_view: impl FnMut() -> Result<Weights>,
    load_block: impl FnMut(&mut Weights, usize) -> Result<Block>,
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
    stack.run_streamed(
        group_index,
        config,
        cancel,
        init,
        hooks,
        open_view,
        load_block,
        materialize_state,
        run_block,
    )
}

/// Execute a streamed block group whose window view is [`crate::weights::Weights`] with
/// window-level batch materialization via [`MlxBlockStack::run_streamed_windows`].
#[allow(clippy::too_many_arguments)]
pub fn run_weights_streamed_windows<Block, S, H>(
    stack: &MlxBlockStack,
    group_index: usize,
    config: &BlockStackConfig,
    cancel: &CancelFlag,
    init: S,
    hooks: &mut H,
    open_view: impl FnMut() -> Result<Weights>,
    load_window: impl FnMut(&mut Weights, std::ops::Range<usize>) -> Result<Vec<Block>>,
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
    stack.run_streamed_windows(
        group_index,
        config,
        cancel,
        init,
        hooks,
        open_view,
        load_window,
        materialize_state,
        run_block,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_gen_weights_streamed_driver_runs_windows_and_preserves_cancel() {
        let layout = BlockStackLayout::single_group(
            "mlx_gen_weights_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 3)
                .with_streamable(true),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let cancel = CancelFlag::default();

        let (sum, diag) = run_weights_streamed(
            &stack,
            0,
            &BlockStackConfig::windowed(2),
            &cancel,
            0usize,
            &mut NoopBlockHooks,
            || Ok(Weights::empty()),
            |_w, idx| Ok(idx + 1),
            |_s| Ok(()),
            |b, s, _kv, _ctx| Ok(s + *b),
        )
        .unwrap();

        assert_eq!(sum, 6);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.blocks_materialized, 3);
        assert_eq!(diag.blocks_executed, 3);

        cancel.cancel();
        let err = run_weights_streamed(
            &stack,
            0,
            &BlockStackConfig::windowed(2),
            &cancel,
            0usize,
            &mut NoopBlockHooks,
            || Ok(Weights::empty()),
            |_w, idx| Ok(idx),
            |_s| Ok(()),
            |b, s, _kv, _ctx| Ok(s + *b),
        )
        .unwrap_err();
        assert!(matches!(err, crate::Error::Canceled));
    }
}
