//! Candle execution policy (`SW-6987` / `BACK-3`).
//!
//! Owns [`CandleExecPolicy`] implementing [`gen_core::exec_policy::ExecPolicy`] for
//! `candle_core::Tensor`: eager no-op materialization/async_eval, device synchronization
//! (`Device::synchronize`), primary-error-preserving [`synchronize_result`], memory-pool
//! synchronization on scope exit, cooperative cancellation checkpoints, stream scoping, and
//! load-activity telemetry.

use candle_core::{Device, Tensor};
use gen_core::exec_policy::{
    CancelPoint, ExecCapabilities, ExecPolicy, FuseRegion, MemoryScope, StreamScope,
};
use gen_core::runtime::CancelFlag;

use crate::{CandleError, Result};

/// Candle concrete [`ExecPolicy`] implementation.
///
/// Candle executes eagerly (so `materialize`, `materialize_all`, `materialize_pending_loads`, and
/// `async_eval` are no-ops), whereas CUDA stream-ordered memory pools require an explicit
/// `Device::synchronize()` to return freed pages to the driver pool.
#[derive(Clone, Debug)]
pub struct CandleExecPolicy {
    device: Device,
    /// When `true`, [`ExecPolicy::memory_scope`] synchronizes `self.device` on exit from
    /// [`MemoryScope::Phase`], [`MemoryScope::BlockWindow`], and [`MemoryScope::Request`]
    /// (preserving any primary body error).
    pub sync_on_scope_exit: bool,
}

impl CandleExecPolicy {
    /// Standard Candle execution policy for `device` (no automatic scope-exit sync).
    pub fn new(device: Device) -> Self {
        Self {
            device,
            sync_on_scope_exit: false,
        }
    }

    /// Candle execution policy that synchronizes `device` on exit from major memory scopes
    /// (recommended for CUDA block-window and phase boundaries).
    pub fn with_scope_sync(device: Device) -> Self {
        Self {
            device,
            sync_on_scope_exit: true,
        }
    }

    /// The bound compute device.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Synchronize `device` after `result`, preserving `result`'s primary error if both fail (and
/// suppressing synchronization when the error signals provider/process poisoning, matching
/// `candle_gen::residency::synchronize_result`).
pub fn synchronize_result<T>(device: &Device, result: Result<T>) -> Result<T> {
    if matches!(
        result,
        Err(CandleError::ProviderPoisoned(_) | CandleError::ProcessPoisoned(_))
    ) {
        return result;
    }
    let synced = device.synchronize().map_err(CandleError::from);
    match (result, synced) {
        (Ok(value), Ok(())) => Ok(value),
        (Ok(_), Err(sync_err)) => Err(sync_err),
        (Err(primary), _) => Err(primary),
    }
}

impl ExecPolicy for CandleExecPolicy {
    type Tensor = Tensor;
    type Error = CandleError;

    fn capabilities(&self) -> ExecCapabilities {
        ExecCapabilities::candle(self.device.is_cuda())
    }

    fn materialize(&self, _tensor: &Tensor) -> Result<()> {
        Ok(())
    }

    fn materialize_all<'a>(&self, tensors: impl IntoIterator<Item = &'a Tensor>) -> Result<()> {
        let _ = tensors.into_iter().count();
        Ok(())
    }

    fn materialize_pending_loads<'a>(
        &self,
        tensors: impl IntoIterator<Item = &'a Tensor>,
    ) -> Result<()> {
        let _ = tensors.into_iter().count();
        Ok(())
    }

    fn async_eval<'a>(&self, tensors: impl IntoIterator<Item = &'a Tensor>) -> Result<()> {
        let _ = tensors.into_iter().count();
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        self.device.synchronize()?;
        Ok(())
    }

    fn fuse<T>(&self, _region: FuseRegion, body: impl FnOnce() -> Result<T>) -> Result<T> {
        body()
    }

    fn memory_scope<T>(&self, scope: MemoryScope, body: impl FnOnce() -> Result<T>) -> Result<T> {
        let result = body();
        if self.sync_on_scope_exit
            && matches!(
                scope,
                MemoryScope::Phase | MemoryScope::BlockWindow | MemoryScope::Request
            )
        {
            synchronize_result(&self.device, result)
        } else {
            result
        }
    }

    fn cancel_point(&self, cancel: &CancelFlag, _point: CancelPoint) -> Result<()> {
        if cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        Ok(())
    }

    fn stream_scope<T>(&self, _scope: StreamScope, body: impl FnOnce() -> Result<T>) -> Result<T> {
        body()
    }
}
