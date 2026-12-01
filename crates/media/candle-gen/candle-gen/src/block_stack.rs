//! Candle L2 transformer [`BlockStack`] driver with execution telemetry (`SW-7007` / `COMP-3` /
//! `MEM-1`).
//!
//! Re-exports the L1 Candle driver from [`candle_layers::block_stack`] and records the active
//! [`gen_core::block_window::BlockPlan`] in [`crate::execution::policy`] so streamed transformer
//! runs emit the same execution-policy telemetry as [`crate::block_window::run_windowed`].

use candle_core::Device;
use gen_core::runtime::CancelFlag;

pub use candle_layers::block_stack::*;

use crate::Result;

/// Execute a streamed block group on Candle with execution-policy telemetry and mandatory
/// per-forward teardown `Device::synchronize()` via [`CandleBlockStack`].
#[allow(clippy::too_many_arguments)]
pub fn run_streamed<V, Block, S, H>(
    stack: &CandleBlockStack,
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
    let window_size = match config.residency.mode {
        BlockStreamMode::Windowed { window_size } => Some(window_size),
        BlockStreamMode::Resident => stack.layout().groups.get(group_index).map(|g| g.count),
    };
    if let Ok(plan) = stack
        .layout()
        .block_plan_for_group(group_index, window_size)
    {
        crate::execution::policy("transformer_block_plan", format!("{plan:?}").into());
    }
    stack.run_streamed(
        device,
        group_index,
        config,
        cancel,
        init,
        hooks,
        open_view,
        load_block,
        run_block,
    )
}

/// Execute a streamed block group on Candle with window-level batch materialization (loading and
/// validating an entire `Range<usize>` window at once, e.g. SC-15792), execution-policy telemetry,
/// and mandatory per-forward teardown `Device::synchronize()`.
#[allow(clippy::too_many_arguments)]
pub fn run_streamed_windows<V, Block, S, H>(
    stack: &CandleBlockStack,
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
    let window_size = match config.residency.mode {
        BlockStreamMode::Windowed { window_size } => Some(window_size),
        BlockStreamMode::Resident => stack.layout().groups.get(group_index).map(|g| g.count),
    };
    if let Ok(plan) = stack
        .layout()
        .block_plan_for_group(group_index, window_size)
    {
        crate::execution::policy("transformer_block_plan", format!("{plan:?}").into());
    }
    stack.run_streamed_windows(
        device,
        group_index,
        config,
        cancel,
        init,
        hooks,
        open_view,
        load_window,
        run_block,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candle_gen_block_stack_streamed_runs_and_preserves_cancel() {
        let layout = BlockStackLayout::single_group(
            "candle_gen_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let device = Device::Cpu;
        let cancel = CancelFlag::default();

        let (sum, diag) = run_streamed(
            &stack,
            &device,
            0,
            &BlockStackConfig::windowed(2),
            &cancel,
            0usize,
            &mut NoopBlockHooks,
            || Ok(()),
            |_v, idx| Ok(idx + 1),
            |b, s, _kv, _ctx| Ok(s + *b),
        )
        .unwrap();

        assert_eq!(sum, 10);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.blocks_materialized, 4);
        assert_eq!(diag.blocks_executed, 4);

        cancel.cancel();
        let err = run_streamed(
            &stack,
            &device,
            0,
            &BlockStackConfig::windowed(2),
            &cancel,
            0usize,
            &mut NoopBlockHooks,
            || Ok(()),
            |_v, idx| Ok(idx),
            |b, s, _kv, _ctx| Ok(s + *b),
        )
        .unwrap_err();
        assert!(matches!(err, crate::CandleError::Canceled));
    }
}
