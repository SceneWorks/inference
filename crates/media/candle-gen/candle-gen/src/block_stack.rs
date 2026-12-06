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

/// Execute a streamed block group on Candle with execution-policy telemetry, E11 droppable
/// double-buffered pinned H2D prefetch when eligible (`window_size >= 2` on CUDA outside
/// optimized composition, falling back cleanly to 1-block sync with 0 extra bytes otherwise), and
/// mandatory per-forward teardown `Device::synchronize()` via [`CandleBlockStack`].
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
    let options = active_pinned_prefetch_options();
    let (state, diag, _prefetch_diag) = run_streamed_with_prefetch(
        stack,
        device,
        group_index,
        config,
        &options,
        cancel,
        init,
        hooks,
        open_view,
        load_block,
        run_block,
    )?;
    Ok((state, diag))
}

/// Execute a streamed block group on Candle with explicit E11 [`PinnedPrefetchOptions`],
/// execution-policy telemetry (`transformer_block_plan` + `transformer_block_prefetch`), and
/// mandatory per-forward teardown `Device::synchronize()` via [`CandleBlockStack`].
#[allow(clippy::too_many_arguments)]
pub fn run_streamed_with_prefetch<V, Block, S, H>(
    stack: &CandleBlockStack,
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
    let window_size = match config.residency.mode {
        BlockStreamMode::Windowed { window_size } => Some(window_size),
        BlockStreamMode::Resident => stack.layout().groups.get(group_index).map(|g| g.count),
    };
    if let Ok(plan) = stack
        .layout()
        .block_plan_for_group(group_index, window_size)
    {
        crate::execution::policy("transformer_block_plan", format!("{plan:?}").into());
        let prefetch_plan = plan_pinned_prefetch(&PinnedPrefetchPlanInput::for_block_stack(
            device,
            prefetch,
            plan.window(),
            plan.n_blocks(),
        ));
        crate::execution::policy(
            "transformer_block_prefetch",
            prefetch_plan.policy_label().into(),
        );
    }
    stack.run_streamed_with_prefetch(
        device,
        group_index,
        config,
        prefetch,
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

    #[test]
    fn candle_gen_block_stack_prefetch_telemetry_and_optimized_composition_exclusion() {
        let layout = BlockStackLayout::single_group(
            "candle_gen_prefetch_policy",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let cancel = CancelFlag::default();

        let policy_value = |policies: &std::collections::BTreeMap<String, serde_json::Value>| {
            policies
                .get("transformer_block_prefetch")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.last())
                .and_then(|entry| entry.get("value"))
                .and_then(|v| v.as_str())
                .map(str::to_owned)
        };

        // 1. 1-block window anchor stays 1-block sync with zero double-buffer overhead.
        let attempt_w1 = crate::execution::Attempt::begin();
        let (sum_w1, _diag, prefetch_w1) = run_streamed_with_prefetch(
            &stack,
            &Device::Cpu,
            0,
            &BlockStackConfig::windowed(1),
            &PinnedPrefetchOptions::auto(),
            &cancel,
            0usize,
            &mut NoopBlockHooks,
            || Ok(()),
            |_v, idx| Ok(idx + 1),
            |b, s, _kv, _ctx| Ok(s + *b),
        )
        .unwrap();
        let policies_w1 = attempt_w1.finish_probe_policies();
        assert_eq!(sum_w1, 10);
        assert!(!prefetch_w1.engaged);
        assert_eq!(
            prefetch_w1.skip_reason,
            Some(PinnedPrefetchSkipReason::SingleBlockWindow)
        );
        assert_eq!(prefetch_w1.peak_pinned_host_bytes, 0);
        assert_eq!(
            policy_value(&policies_w1).as_deref(),
            Some("disabled:single_block_window")
        );

        // 2. Optimized composition excludes the droppable rung even when window_size >= 2.
        let attempt_opt = crate::execution::Attempt::begin();
        let (sum_opt, _diag_opt) =
            with_pinned_prefetch_options(PinnedPrefetchOptions::optimized_composition(), || {
                run_streamed(
                    &stack,
                    &Device::Cpu,
                    0,
                    &BlockStackConfig::windowed(2),
                    &cancel,
                    0usize,
                    &mut NoopBlockHooks,
                    || Ok(()),
                    |_v, idx| Ok(idx + 1),
                    |b, s, _kv, _ctx| Ok(s + *b),
                )
            })
            .unwrap();
        let policies_opt = attempt_opt.finish_probe_policies();
        assert_eq!(sum_opt, 10);
        assert_eq!(
            policy_value(&policies_opt).as_deref(),
            Some("disabled:optimized_composition")
        );

        // 3. Off-CUDA with window_size >= 2 falls back cleanly with 0 extra bytes.
        let attempt_cpu = crate::execution::Attempt::begin();
        let (sum_cpu, _diag_cpu, prefetch_cpu) = run_streamed_with_prefetch(
            &stack,
            &Device::Cpu,
            0,
            &BlockStackConfig::windowed(2),
            &PinnedPrefetchOptions::auto(),
            &cancel,
            0usize,
            &mut NoopBlockHooks,
            || Ok(()),
            |_v, idx| Ok(idx + 1),
            |b, s, _kv, _ctx| Ok(s + *b),
        )
        .unwrap();
        let policies_cpu = attempt_cpu.finish_probe_policies();
        assert_eq!(sum_cpu, 10);
        assert!(!prefetch_cpu.engaged);
        assert_eq!(
            prefetch_cpu.skip_reason,
            Some(PinnedPrefetchSkipReason::OffCuda)
        );
        assert_eq!(prefetch_cpu.peak_pinned_host_bytes, 0);
        assert_eq!(
            policy_value(&policies_cpu).as_deref(),
            Some("disabled:off_cuda")
        );

        // 4. Explicit disable opt-out records `disabled:explicitly_disabled`.
        let attempt_dis = crate::execution::Attempt::begin();
        let (_sum_dis, _diag_dis, prefetch_dis) = run_streamed_with_prefetch(
            &stack,
            &Device::Cpu,
            0,
            &BlockStackConfig::windowed(2),
            &PinnedPrefetchOptions::disabled(),
            &cancel,
            0usize,
            &mut NoopBlockHooks,
            || Ok(()),
            |_v, idx| Ok(idx + 1),
            |b, s, _kv, _ctx| Ok(s + *b),
        )
        .unwrap();
        let policies_dis = attempt_dis.finish_probe_policies();
        assert!(!prefetch_dis.engaged);
        assert_eq!(
            policy_value(&policies_dis).as_deref(),
            Some("disabled:explicitly_disabled")
        );
    }

    #[test]
    fn candle_gen_synthetic_tensor_double_buffer_parity_is_bit_exact() {
        use std::cell::RefCell;

        struct SynthDriver {
            next_slot: usize,
            prefetches: usize,
            waits: usize,
        }
        impl BlockPrefetchDriver for SynthDriver {
            type Token = usize;
            fn prefetch_block<Block>(
                &mut self,
                _local_index: usize,
                load: impl FnOnce() -> Result<Block>,
            ) -> Result<(Self::Token, Block)> {
                let slot = self.next_slot;
                self.next_slot = (self.next_slot + 1) % DOUBLE_BUFFER_SLOTS;
                self.prefetches += 1;
                Ok((slot, load()?))
            }
            fn wait_ready(&mut self, _token: &Self::Token, _local_index: usize) -> Result<()> {
                self.waits += 1;
                Ok(())
            }
            fn finish(&mut self, _poisoned: bool) -> Result<()> {
                Ok(())
            }
        }

        struct SynthTensorBlock<'a> {
            scale: candle_core::Tensor,
            bias: candle_core::Tensor,
            live: &'a RefCell<usize>,
        }
        impl Drop for SynthTensorBlock<'_> {
            fn drop(&mut self) {
                *self.live.borrow_mut() -= 1;
            }
        }

        let n_blocks = 5usize;
        let len = 8usize;
        let device = Device::Cpu;
        let layout = BlockStackLayout::single_group(
            "candle_gen_tensor_prefetch_parity",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, n_blocks)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let init_vals: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 - 0.5).collect();
        let init = candle_core::Tensor::from_slice(&init_vals, len, &device).unwrap();

        fn make_block<'a>(
            idx: usize,
            len: usize,
            device: &Device,
            live: &'a RefCell<usize>,
            peak: &RefCell<usize>,
        ) -> Result<SynthTensorBlock<'a>> {
            let mut l = live.borrow_mut();
            *l += 1;
            let mut p = peak.borrow_mut();
            *p = (*p).max(*l);
            let s_vals: Vec<f32> = (0..len)
                .map(|j| 1.0 + ((idx * len + j) as f32) * 0.015625)
                .collect();
            let b_vals: Vec<f32> = (0..len).map(|j| -0.0625 * ((idx + j + 1) as f32)).collect();
            Ok(SynthTensorBlock {
                scale: candle_core::Tensor::from_slice(&s_vals, len, device)?,
                bias: candle_core::Tensor::from_slice(&b_vals, len, device)?,
                live,
            })
        }

        // 1-block sync reference (optimized composition).
        let sync_live = RefCell::new(0usize);
        let sync_peak = RefCell::new(0usize);
        let (sync_out, sync_diag) =
            with_pinned_prefetch_options(PinnedPrefetchOptions::optimized_composition(), || {
                run_streamed(
                    &stack,
                    &device,
                    0,
                    &BlockStackConfig::windowed(1),
                    &CancelFlag::default(),
                    init.clone(),
                    &mut NoopBlockHooks,
                    || Ok(()),
                    |_v, idx| make_block(idx, len, &device, &sync_live, &sync_peak),
                    |b, x, _kv, _ctx| Ok(x.mul(&b.scale)?.add(&b.bias)?),
                )
            })
            .unwrap();
        assert_eq!(*sync_peak.borrow(), 1);

        // 2-block double-buffered prefetch loop.
        let pre_live = RefCell::new(0usize);
        let pre_peak = RefCell::new(0usize);
        let mut driver = SynthDriver {
            next_slot: 0,
            prefetches: 0,
            waits: 0,
        };
        let mut pre_diag = BlockStackDiagnostics::default();
        let pre_out = stack
            .run_streamed_into_with_driver(
                0,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                init,
                &mut NoopBlockHooks,
                &mut pre_diag,
                &mut driver,
                || Ok(()),
                |_v, idx| make_block(idx, len, &device, &pre_live, &pre_peak),
                |b, x, _kv, _ctx| Ok(x.mul(&b.scale)?.add(&b.bias)?),
            )
            .unwrap();

        let sync_bits: Vec<u32> = sync_out
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let pre_bits: Vec<u32> = pre_out
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(pre_bits, sync_bits, "bit-exact parity vs 1-block sync");
        assert_eq!(*pre_peak.borrow(), 2);
        assert_eq!(driver.prefetches, n_blocks);
        assert_eq!(driver.waits, n_blocks);
        assert_eq!(pre_diag.blocks_executed, sync_diag.blocks_executed);
        assert_eq!(pre_diag.blocks_materialized, sync_diag.blocks_materialized);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_pinned_block_prefetch_matches_one_block_sync_bit_exact() {
        let device = Device::new_cuda(0).expect("cuda device 0");
        let n_blocks = 6usize;
        let len = 4096usize;
        let layout = BlockStackLayout::single_group(
            "candle_gen_cuda_prefetch_parity",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, n_blocks)
                .with_streamable(true),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let init_vals: Vec<f32> = (0..len).map(|i| ((i % 37) as f32) * 0.0625 - 1.0).collect();
        let init = candle_core::Tensor::from_slice(&init_vals, len, &device).unwrap();

        let host_blocks: Vec<(Vec<f32>, Vec<f32>)> = (0..n_blocks)
            .map(|idx| {
                let s = (0..len)
                    .map(|j| 1.0 + (((idx * 17 + j) % 23) as f32) * 0.0078125)
                    .collect();
                let b = (0..len)
                    .map(|j| -0.03125 * (((idx + j) % 19) as f32))
                    .collect();
                (s, b)
            })
            .collect();

        // 1-block sync anchor (optimized composition -> 0 pinned host bytes).
        let (sync_out, sync_diag, sync_pre) = run_streamed_with_prefetch(
            &stack,
            &device,
            0,
            &BlockStackConfig::windowed(1),
            &PinnedPrefetchOptions::optimized_composition(),
            &CancelFlag::default(),
            init.clone(),
            &mut NoopBlockHooks,
            || Ok(()),
            |_v, idx| {
                let (s, b) = &host_blocks[idx];
                // Exercise cross-stream `.to_dtype()` cast on `s` inside `load_block` while
                // keeping `b` as a direct transfer-stream tensor into `run_block` + drop.
                let s_cast = candle_core::Tensor::from_slice(s, len, &device)?
                    .to_dtype(candle_core::DType::F16)?
                    .to_dtype(candle_core::DType::F32)?;
                let b_direct = candle_core::Tensor::from_slice(b, len, &device)?;
                Ok((s_cast, b_direct))
            },
            |(s, b), x, _kv, _ctx| Ok(x.mul(s)?.add(b)?),
        )
        .unwrap();
        assert!(!sync_pre.engaged);
        assert_eq!(sync_pre.peak_pinned_host_bytes, 0);
        assert_eq!(sync_pre.pinned_bytes_staged, 0);

        // 2-block double-buffered pinned H2D prefetch on CUDA.
        let (pre_out, pre_diag, pre_pre) = run_streamed_with_prefetch(
            &stack,
            &device,
            0,
            &BlockStackConfig::windowed(2),
            &PinnedPrefetchOptions::auto(),
            &CancelFlag::default(),
            init,
            &mut NoopBlockHooks,
            || Ok(()),
            |_v, idx| {
                let (s, b) = &host_blocks[idx];
                let s_cast = candle_core::Tensor::from_slice(s, len, &device)?
                    .to_dtype(candle_core::DType::F16)?
                    .to_dtype(candle_core::DType::F32)?;
                let b_direct = candle_core::Tensor::from_slice(b, len, &device)?;
                Ok((s_cast, b_direct))
            },
            |(s, b), x, _kv, _ctx| Ok(x.mul(s)?.add(b)?),
        )
        .unwrap();
        assert!(pre_pre.engaged);
        assert_eq!(pre_pre.skip_reason, None);
        assert_eq!(pre_pre.blocks_prefetched, n_blocks as u64);
        assert_eq!(pre_pre.event_waits, n_blocks as u64);
        assert!(pre_pre.pinned_bytes_staged > 0);
        assert!(pre_pre.peak_pinned_host_bytes > 0);
        assert_eq!(pre_diag.blocks_executed, sync_diag.blocks_executed);
        assert_eq!(pre_diag.blocks_materialized, sync_diag.blocks_materialized);

        let sync_bits: Vec<u32> = sync_out
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let pre_bits: Vec<u32> = pre_out
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            pre_bits, sync_bits,
            "CUDA pinned double-buffered prefetch must be bit-exact vs 1-block sync"
        );
    }
}
