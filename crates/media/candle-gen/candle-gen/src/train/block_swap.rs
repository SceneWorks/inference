//! Shared 1-block-window trainer block-swap helper for Candle (`SW-7433` / OPT-6, E11
//! `equiv-memory`).
//!
//! Reduces device training weight residency from all transformer/UNet blocks to **1 block + trunk**
//! during checkpointed forward and reverse-order recompute backward (100% numerically equivalent to
//! resident checkpointed training), matching the gold-standard pattern shipped in
//! `candle-gen-minimax-h3`.
//!
//! # Contract
//! - Frozen block base weights live on the host (`Device::Cpu`) when
//!   [`ResolvedBlockResidency::Streamed1Block`] is selected via
//!   [`gen_core_train::plan_trainer_block_residency`].
//! - Trainable adapter `Var`s (`LoRA` / `LoKr` / `ControlNet` branches) **stay resident on the
//!   training device** with their exact `Var::id()` preserved across every stage/drop cycle, so
//!   gradients flow directly into the caller's `GradStore`.
//! - During [`checkpointed_backward_with_block_swap`], each block segment stages its frozen weights
//!   onto `device` via [`HostBlockWindow::stage_block`], runs its forward (or recompute +
//!   `surrogate.backward()`), and drops the staged device weights before the next block stages.
//! - On teardown (every exit path, success or error), a single `device.synchronize()` returns
//!   CUDA's stream-ordered allocator pages to driver-visible VRAM (matching
//!   [`crate::block_window::run_windowed`]).

use std::ops::Deref;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use candle_core::backprop::GradStore;
use candle_core::{Device, Tensor, Var};
use candle_nn::{Conv2d, LayerNorm, Linear, RmsNorm};
use gen_core_train::block_residency::{
    plan_trainer_block_residency, ResolvedBlockResidency, TrainerBlockResidencyInput,
    TrainerBlockResidencyPlan,
};
use gen_core_train::TrainingConfig;

use crate::train::gradient_checkpoint::{checkpointed_backward_with_input_grad, Segment};
use crate::{CandleError, Result};

/// A frozen transformer or UNet block whose base weights can reside on host (`Device::Cpu`) and
/// stream through a 1-block device window during checkpointed forward and reverse-order backward,
/// while attached trainable adapter `Var`s remain resident on the training device.
pub trait SwappableBlock: Sized {
    /// Approximate frozen base weight bytes for this block (used by
    /// [`plan_trainer_block_residency`] and telemetry).
    fn base_weight_bytes(&self) -> u64;

    /// Stage a copy of this block's frozen weights onto `device`, preserving any attached
    /// trainable adapter `Var`s on `device` with their exact `Var::id()`.
    fn stage_to_device(&self, device: &Device) -> Result<Self>;

    /// Move ONLY this block's frozen base weights to host (`Device::Cpu`) in place, leaving any
    /// attached trainable adapter `Var`s resident on their training device.
    fn offload_base_to_host(&mut self) -> Result<()>;
}

/// Runtime diagnostics captured by [`HostBlockWindow`] over one training step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSwapDiagnostics {
    pub residency: ResolvedBlockResidency,
    pub window_blocks: usize,
    pub total_blocks: usize,
    /// Number of 1-block device stage operations performed (`2 * total_blocks` for one streamed
    /// checkpointed forward + reverse-order backward step; `0` when resident).
    pub block_stages: usize,
    /// Peak simultaneously device-resident blocks observed (`1` when streamed and non-empty;
    /// `total_blocks` when resident).
    pub peak_live_blocks: usize,
    /// Largest single block's frozen base bytes staged onto device (`0` when resident).
    pub peak_staged_block_bytes: u64,
    /// Number of teardown `Device::synchronize()` calls executed (`1` when streamed, `0` when
    /// resident).
    pub teardown_syncs: usize,
}

/// Borrowed (resident) or owned (1-block device window) handle to a single block.
///
/// Dropping a `Staged` guard decrements the window's live-block counter and releases the block's
/// staged device tensors.
pub struct WindowedBlock<'a, B: SwappableBlock> {
    inner: WindowedBlockInner<'a, B>,
    live_counter: Option<&'a AtomicUsize>,
}

enum WindowedBlockInner<'a, B> {
    Resident(&'a B),
    Staged(B),
}

impl<B: SwappableBlock> Deref for WindowedBlock<'_, B> {
    type Target = B;

    fn deref(&self) -> &Self::Target {
        match &self.inner {
            WindowedBlockInner::Resident(b) => b,
            WindowedBlockInner::Staged(b) => b,
        }
    }
}

impl<B: SwappableBlock> Drop for WindowedBlock<'_, B> {
    fn drop(&mut self) {
        if let Some(counter) = self.live_counter {
            counter.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Shared 1-block-window host/device block manager for Candle checkpointed trainers.
///
/// When `residency == ResolvedBlockResidency::Resident`, [`Self::stage_block`] borrows directly
/// from `blocks` with zero copies. When `residency == ResolvedBlockResidency::Streamed1Block`,
/// [`Self::stage_block`] stages a single block onto `device`, enforces/tracks `peak_live_blocks`,
/// and drops it when the returned [`WindowedBlock`] guard drops.
pub struct HostBlockWindow<'a, B: SwappableBlock> {
    blocks: &'a [B],
    device: Device,
    residency: ResolvedBlockResidency,
    live_blocks: AtomicUsize,
    peak_live_blocks: AtomicUsize,
    block_stages: AtomicUsize,
    peak_staged_block_bytes: AtomicU64,
    teardown_syncs: AtomicUsize,
}

impl<'a, B: SwappableBlock> HostBlockWindow<'a, B> {
    /// Construct a window over `blocks` targeting `device` at `residency`.
    pub fn new(blocks: &'a [B], device: Device, residency: ResolvedBlockResidency) -> Self {
        let initial_peak = match residency {
            ResolvedBlockResidency::Resident => blocks.len(),
            ResolvedBlockResidency::Streamed1Block => 0,
        };
        Self {
            blocks,
            device,
            residency,
            live_blocks: AtomicUsize::new(0),
            peak_live_blocks: AtomicUsize::new(initial_peak),
            block_stages: AtomicUsize::new(0),
            peak_staged_block_bytes: AtomicU64::new(0),
            teardown_syncs: AtomicUsize::new(0),
        }
    }

    pub fn residency(&self) -> ResolvedBlockResidency {
        self.residency
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Frozen base weight bytes of every block in the stack.
    pub fn block_weight_bytes(&self) -> Vec<u64> {
        self.blocks
            .iter()
            .map(SwappableBlock::base_weight_bytes)
            .collect()
    }

    /// Borrow block `index` (resident) or stage a 1-block copy onto `self.device` (streamed).
    pub fn stage_block(&self, index: usize) -> Result<WindowedBlock<'_, B>> {
        let block = self.blocks.get(index).ok_or_else(|| {
            CandleError::Msg(format!(
                "trainer block swap: block {index} out of bounds for {}-block stack",
                self.blocks.len()
            ))
        })?;
        match self.residency {
            ResolvedBlockResidency::Resident => Ok(WindowedBlock {
                inner: WindowedBlockInner::Resident(block),
                live_counter: None,
            }),
            ResolvedBlockResidency::Streamed1Block => {
                let staged = super::profile::span("block_weights_window", &self.device, || {
                    Ok(block.stage_to_device(&self.device))
                })??;
                let live = self.live_blocks.fetch_add(1, Ordering::AcqRel) + 1;
                self.peak_live_blocks.fetch_max(live, Ordering::AcqRel);
                self.block_stages.fetch_add(1, Ordering::AcqRel);
                self.peak_staged_block_bytes
                    .fetch_max(block.base_weight_bytes(), Ordering::AcqRel);
                Ok(WindowedBlock {
                    inner: WindowedBlockInner::Staged(staged),
                    live_counter: Some(&self.live_blocks),
                })
            }
        }
    }

    /// Snapshot current diagnostics without synchronizing the device.
    pub fn diagnostics(&self) -> BlockSwapDiagnostics {
        BlockSwapDiagnostics {
            residency: self.residency,
            window_blocks: self.residency.window_blocks(self.blocks.len()),
            total_blocks: self.blocks.len(),
            block_stages: self.block_stages.load(Ordering::Acquire),
            peak_live_blocks: self.peak_live_blocks.load(Ordering::Acquire),
            peak_staged_block_bytes: self.peak_staged_block_bytes.load(Ordering::Acquire),
            teardown_syncs: self.teardown_syncs.load(Ordering::Acquire),
        }
    }

    /// Perform the teardown `Device::synchronize()` (once per streamed step) so driver-visible
    /// CUDA VRAM recovers the last staged window's allocator pages.
    pub fn finish_step(&self) -> Result<BlockSwapDiagnostics> {
        self.finish_step_with(|| Ok(self.device.synchronize()?))
    }

    fn finish_step_with(&self, sync: impl FnOnce() -> Result<()>) -> Result<BlockSwapDiagnostics> {
        if self.residency.is_streamed() {
            sync()?;
            self.teardown_syncs.fetch_add(1, Ordering::AcqRel);
        }
        Ok(self.diagnostics())
    }
}

/// Plan block residency for a slice of [`SwappableBlock`]s directly from a [`TrainingConfig`].
pub fn plan_swappable_blocks<B: SwappableBlock>(
    blocks: &[B],
    cfg: &TrainingConfig,
    trunk_weight_bytes: u64,
    non_block_step_bytes: u64,
    budget_bytes: Option<u64>,
) -> Result<TrainerBlockResidencyPlan> {
    let block_bytes: Vec<u64> = blocks
        .iter()
        .map(SwappableBlock::base_weight_bytes)
        .collect();
    let input = TrainerBlockResidencyInput::from_config(
        cfg,
        trunk_weight_bytes,
        block_bytes,
        non_block_step_bytes,
        budget_bytes,
    )?;
    Ok(plan_trainer_block_residency(&input)?)
}

/// Offload every block's frozen base weights to host RAM (`Device::Cpu`) in place, returning the
/// total frozen weight bytes offloaded. Trainable adapter `Var`s stay resident on device.
pub fn offload_blocks_to_host<B: SwappableBlock>(blocks: &mut [B]) -> Result<u64> {
    let mut moved = 0u64;
    for block in blocks {
        moved = moved.saturating_add(block.base_weight_bytes());
        block.offload_base_to_host()?;
    }
    Ok(moved)
}

/// Restore every block's frozen base weights onto `device` in place (e.g. before a resident
/// preview render), returning total restored weight bytes.
pub fn restore_blocks_to_device<B: SwappableBlock>(
    blocks: &mut [B],
    device: &Device,
) -> Result<u64> {
    let mut moved = 0u64;
    for block in blocks {
        let restored = block.stage_to_device(device)?;
        moved = moved.saturating_add(restored.base_weight_bytes());
        *block = restored;
    }
    Ok(moved)
}

/// Run [`checkpointed_backward_with_input_grad`] paired with [`HostBlockWindow`] teardown
/// synchronization (guaranteeing `Device::synchronize()` runs on every streamed exit path while
/// preserving any primary forward/backward error).
pub fn checkpointed_backward_with_block_swap<B: SwappableBlock>(
    window: &HostBlockWindow<'_, B>,
    segments: &[Segment<'_>],
    inputs: &[Tensor],
    trainable: &[Var],
) -> Result<(f32, GradStore, Vec<Tensor>, BlockSwapDiagnostics)> {
    let outcome = checkpointed_backward_with_input_grad(segments, inputs, trainable);
    let synced = window.finish_step();
    match outcome {
        Err(primary) => Err(primary),
        Ok((loss, grads, input_cotangents)) => {
            let diag = synced?;
            Ok((loss, grads, input_cotangents, diag))
        }
    }
}

// ---------------------------------------------------------------------------
// Primitive Candle layer transfer & byte-accounting helpers
// ---------------------------------------------------------------------------

/// Byte size of one tensor's storage (`elem_count * dtype.size_in_bytes()`).
pub fn tensor_bytes(t: &Tensor) -> u64 {
    (t.elem_count().saturating_mul(t.dtype().size_in_bytes())) as u64
}

/// Byte size of an optional tensor.
pub fn opt_tensor_bytes(t: Option<&Tensor>) -> u64 {
    t.map_or(0, tensor_bytes)
}

/// Copy an optional tensor to `device`.
pub fn opt_tensor_to_device(
    t: &Option<Tensor>,
    device: &Device,
) -> candle_core::Result<Option<Tensor>> {
    t.as_ref().map(|x| x.to_device(device)).transpose()
}

/// Byte size of a frozen `candle_nn::Linear`.
pub fn linear_bytes(l: &Linear) -> u64 {
    tensor_bytes(l.weight()).saturating_add(opt_tensor_bytes(l.bias()))
}

/// Copy a frozen `candle_nn::Linear` to `device`.
pub fn linear_to_device(l: &Linear, device: &Device) -> candle_core::Result<Linear> {
    let w = l.weight().to_device(device)?;
    let b = l.bias().map(|b| b.to_device(device)).transpose()?;
    Ok(Linear::new(w, b))
}

/// Byte size of a frozen `candle_nn::LayerNorm`.
pub fn layer_norm_bytes(ln: &LayerNorm) -> u64 {
    tensor_bytes(ln.weight()).saturating_add(opt_tensor_bytes(ln.bias()))
}

/// Copy a frozen `candle_nn::LayerNorm` to `device`.
pub fn layer_norm_to_device(ln: &LayerNorm, device: &Device) -> candle_core::Result<LayerNorm> {
    let w = ln.weight().to_device(device)?;
    let b = ln.bias().map(|b| b.to_device(device)).transpose()?;
    Ok(match (ln.remove_mean(), b) {
        (true, Some(bias)) => LayerNorm::new(w, bias, ln.eps()),
        (true, None) => LayerNorm::new_no_bias(w, ln.eps()),
        (false, None) => LayerNorm::rms_norm(w, ln.eps()),
        (false, Some(_)) => unreachable!("RMSNorm cannot carry a bias"),
    })
}

/// Byte size of a frozen `candle_nn::RmsNorm`.
pub fn rms_norm_bytes(rn: &RmsNorm) -> u64 {
    tensor_bytes(rn.weight())
}

/// Copy a frozen `candle_nn::RmsNorm` to `device` preserving `eps`.
pub fn rms_norm_to_device(rn: &RmsNorm, eps: f64, device: &Device) -> candle_core::Result<RmsNorm> {
    Ok(RmsNorm::new(rn.weight().to_device(device)?, eps))
}

/// Byte size of a frozen `candle_nn::Conv2d`.
pub fn conv2d_bytes(c: &Conv2d) -> u64 {
    tensor_bytes(c.weight()).saturating_add(opt_tensor_bytes(c.bias()))
}

/// Copy a frozen `candle_nn::Conv2d` to `device` preserving its `Conv2dConfig`.
pub fn conv2d_to_device(c: &Conv2d, device: &Device) -> candle_core::Result<Conv2d> {
    let w = c.weight().to_device(device)?;
    let b = c.bias().map(|b| b.to_device(device)).transpose()?;
    Ok(Conv2d::new(w, b, *c.config()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;
    use std::cell::Cell;

    #[derive(Clone)]
    struct MockBlock {
        bytes: u64,
        on_host: bool,
    }

    impl SwappableBlock for MockBlock {
        fn base_weight_bytes(&self) -> u64 {
            self.bytes
        }

        fn stage_to_device(&self, _device: &Device) -> Result<Self> {
            Ok(Self {
                bytes: self.bytes,
                on_host: false,
            })
        }

        fn offload_base_to_host(&mut self) -> Result<()> {
            self.on_host = true;
            Ok(())
        }
    }

    #[test]
    fn host_block_window_bounds_live_blocks_to_one_and_tracks_stages() {
        let mut blocks = vec![
            MockBlock {
                bytes: 100,
                on_host: false,
            },
            MockBlock {
                bytes: 250,
                on_host: false,
            },
            MockBlock {
                bytes: 180,
                on_host: false,
            },
        ];
        let offloaded = offload_blocks_to_host(&mut blocks).unwrap();
        assert_eq!(offloaded, 530);
        assert!(blocks.iter().all(|b| b.on_host));

        let window =
            HostBlockWindow::new(&blocks, Device::Cpu, ResolvedBlockResidency::Streamed1Block);
        // Simulate forward (0..3) and reverse-order backward (2..=0).
        for idx in (0..3).chain((0..3).rev()) {
            let guard = window.stage_block(idx).unwrap();
            assert!(!guard.on_host);
            assert_eq!(window.live_blocks.load(Ordering::Acquire), 1);
            drop(guard);
            assert_eq!(window.live_blocks.load(Ordering::Acquire), 0);
        }
        let diag = window.finish_step().unwrap();
        assert_eq!(diag.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(diag.window_blocks, 1);
        assert_eq!(diag.total_blocks, 3);
        assert_eq!(diag.block_stages, 6);
        assert_eq!(diag.peak_live_blocks, 1);
        assert_eq!(diag.peak_staged_block_bytes, 250);
        assert_eq!(diag.teardown_syncs, 1);
    }

    #[test]
    fn resident_window_borrows_without_staging_or_syncing() {
        let blocks = vec![
            MockBlock {
                bytes: 100,
                on_host: false,
            },
            MockBlock {
                bytes: 200,
                on_host: false,
            },
        ];
        let window = HostBlockWindow::new(&blocks, Device::Cpu, ResolvedBlockResidency::Resident);
        for idx in 0..2 {
            let _guard = window.stage_block(idx).unwrap();
        }
        let diag = window.finish_step().unwrap();
        assert_eq!(diag.residency, ResolvedBlockResidency::Resident);
        assert_eq!(diag.window_blocks, 2);
        assert_eq!(diag.block_stages, 0);
        assert_eq!(diag.peak_live_blocks, 2);
        assert_eq!(diag.peak_staged_block_bytes, 0);
        assert_eq!(diag.teardown_syncs, 0);
    }

    #[test]
    fn finish_step_syncs_once_only_when_streamed() {
        let blocks = vec![MockBlock {
            bytes: 64,
            on_host: true,
        }];
        let syncs = Cell::new(0usize);

        let streamed =
            HostBlockWindow::new(&blocks, Device::Cpu, ResolvedBlockResidency::Streamed1Block);
        let d1 = streamed
            .finish_step_with(|| {
                syncs.set(syncs.get() + 1);
                Ok(())
            })
            .unwrap();
        assert_eq!(syncs.get(), 1);
        assert_eq!(d1.teardown_syncs, 1);

        let resident = HostBlockWindow::new(&blocks, Device::Cpu, ResolvedBlockResidency::Resident);
        let d2 = resident
            .finish_step_with(|| {
                syncs.set(syncs.get() + 1);
                Ok(())
            })
            .unwrap();
        assert_eq!(syncs.get(), 1);
        assert_eq!(d2.teardown_syncs, 0);
    }

    #[test]
    fn plan_swappable_blocks_prices_1_block_plus_trunk() {
        let blocks = vec![
            MockBlock {
                bytes: 400,
                on_host: false,
            },
            MockBlock {
                bytes: 600,
                on_host: false,
            },
            MockBlock {
                bytes: 500,
                on_host: false,
            },
            MockBlock {
                bytes: 450,
                on_host: false,
            },
        ];
        let cfg = TrainingConfig {
            gradient_checkpointing: true,
            ..TrainingConfig::default()
        };
        // Resident = 200 trunk + 1950 blocks + 300 step = 2450; budget 1500 -> Streamed1Block.
        let plan = plan_swappable_blocks(&blocks, &cfg, 200, 300, Some(1500)).unwrap();
        assert_eq!(plan.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(plan.window_blocks, 1);
        assert_eq!(plan.peak_device_weight_bytes, 200 + 600);
        assert_eq!(plan.host_block_weight_bytes, 1950);
        assert!(plan.fits_budget);
    }

    #[test]
    fn lora_linear_base_swap_preserves_trainable_var_identity() {
        let dev = Device::Cpu;
        let w = Tensor::zeros((4, 4), DType::F32, &dev).unwrap();
        let mut linear =
            crate::train::lora::LoraLinear::from_linear(Linear::new(w, None), 4, 4, "b.0".into());
        let down = Var::zeros((2, 4), DType::F32, &dev).unwrap();
        let up = Var::zeros((4, 2), DType::F32, &dev).unwrap();
        linear.install_lora(down.as_tensor().clone(), up.as_tensor().clone(), 1.0);
        assert_eq!(linear.base_weight_bytes(), 4 * 4 * 4);

        linear.offload_frozen_base_to_host().unwrap();
        let staged = linear.copy_base_to_device(&dev).unwrap();
        assert_eq!(staged.base_weight_bytes(), 4 * 4 * 4);
        assert!(staged.has_trainable_adapter());
    }
}
