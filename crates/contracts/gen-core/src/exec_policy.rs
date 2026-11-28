//! Backend-neutral execution-policy contracts (`SW-6987` / `BACK-3`).
//!
//! Model blocks and shared L1 layers occasionally need backend-runtime services that are not pure
//! math: materializing lazy graphs (and upholding MLX's GPU watchdog rule by completing pending
//! safetensors loads before GPU-derived views), asynchronous evaluation, device synchronization,
//! compiled fusion regions (`DitCompileGlue`), memory-release scopes, cooperative cancellation
//! checkpoints, execution stream scopes, and load-activity telemetry.
//!
//! `gen-core` owns only the tensor-free policy vocabulary and [`ExecPolicy`] trait; concrete
//! implementations live in `mlx-layers::exec_policy` and `candle-layers::exec_policy`.

use std::path::Path;

use crate::error::{Error, Result};
use crate::load_activity::{LoadActivityPhase, LoadActivityScope};
use crate::runtime::CancelFlag;

/// Lifetime boundary for backend memory-reclamation hooks (allocator cache drain on MLX,
/// device-pool synchronization on Candle/CUDA).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryScope {
    /// Whole generation / encode request lifetime.
    Request,
    /// One diffusion / autoregressive decode step.
    Step,
    /// One bounded block-window residency slice.
    BlockWindow,
    /// Major residency phase transition (e.g., text encoder → transformer → VAE).
    Phase,
    /// Named custom scope for diagnostics and profiling.
    Custom(&'static str),
}

impl MemoryScope {
    /// Stable diagnostic label for this scope.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Step => "step",
            Self::BlockWindow => "block_window",
            Self::Phase => "phase",
            Self::Custom(name) => name,
        }
    }
}

/// Execution stream/queue domain for backend-scoped operations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StreamScope {
    /// Backend default device stream (Metal GPU on MLX, active CUDA/Metal/CPU device on Candle).
    #[default]
    Default,
    /// Primary compute stream.
    Compute,
    /// Weight/buffer transfer or host staging stream.
    Transfer,
    /// Explicit CPU stream (e.g., MLX safetensors load / host-safe fallback).
    Cpu,
    /// Named custom stream domain.
    Named(&'static str),
}

impl StreamScope {
    /// Stable diagnostic label for this stream domain.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Compute => "compute",
            Self::Transfer => "transfer",
            Self::Cpu => "cpu",
            Self::Named(name) => name,
        }
    }
}

/// Elementwise / glue fusion region classification (`mx.compile` / `DitCompileGlue` on MLX;
/// kernel-dispatcher scope on Candle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FuseRegion {
    /// General elementwise glue region.
    #[default]
    Elementwise,
    /// AdaLN modulation (`norm * (1 + scale) + shift`).
    Modulate,
    /// Gated residual (`x + gate * y`).
    GatedResidual,
    /// FFN activation (e.g., tanh-GELU / exact-GELU / quick-GELU).
    GeluFfn,
    /// Complex rotary pair rotation.
    RopeRotate,
    /// Named custom fusion region.
    Custom(&'static str),
}

impl FuseRegion {
    /// Stable diagnostic label for this fusion region.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Elementwise => "elementwise",
            Self::Modulate => "modulate",
            Self::GatedResidual => "gated_residual",
            Self::GeluFfn => "gelu_ffn",
            Self::RopeRotate => "rope_rotate",
            Self::Custom(name) => name,
        }
    }
}

/// Where a cooperative cancellation check runs inside a model or layer loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CancelPoint {
    /// Between diffusion / decode steps.
    #[default]
    StepBoundary,
    /// Between transformer / UNet blocks or block windows.
    BlockBoundary,
    /// Between attention / tiling / conv chunks.
    ChunkBoundary,
    /// Between residency phases (load / encode / denoise / decode).
    PhaseBoundary,
}

impl CancelPoint {
    /// Stable diagnostic label for this cancellation point.
    pub const fn label(self) -> &'static str {
        match self {
            Self::StepBoundary => "step_boundary",
            Self::BlockBoundary => "block_boundary",
            Self::ChunkBoundary => "chunk_boundary",
            Self::PhaseBoundary => "phase_boundary",
        }
    }
}

/// Materialization semantics requested at a lazy-graph boundary.
///
/// On MLX, pending safetensors `Load` operations run on the CPU stream; evaluating a GPU-derived
/// view (cast/transpose/remap) directly over an unread `Load` causes the Metal command buffer to
/// stall waiting on disk I/O and can trip the macOS GPU watchdog
/// (`kIOGPUCommandBufferCallbackErrorTimeout`). Callers that stage weights MUST uphold the
/// watchdog rule by using [`MaterializePolicy::PendingLoadsFirst`] (or
/// [`ExecPolicy::materialize_pending_loads`]) before GPU-derived views, and NEVER eager-read
/// inside a streaming block loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MaterializePolicy {
    /// Evaluate synchronously on the current stream.
    #[default]
    Immediate,
    /// Complete pending file-backed loads on the CPU stream before evaluating derived GPU views.
    PendingLoadsFirst,
    /// Schedule asynchronous evaluation without blocking the host thread.
    AsyncEval,
}

/// Static capability descriptor of a concrete [`ExecPolicy`] backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecCapabilities {
    /// Whether the backend builds lazy execution graphs requiring explicit materialization.
    pub lazy_graph: bool,
    /// Whether the backend supports non-blocking `async_eval` scheduling.
    pub supports_async_eval: bool,
    /// Whether the backend supports graph-level compile fusion (`mx.compile` / `DitCompileGlue`).
    pub supports_compile_fuse: bool,
    /// Whether releasing device allocations requires an explicit device synchronize to return
    /// pages to the OS/driver pool (e.g., CUDA stream-ordered allocator).
    pub requires_device_sync_on_drop: bool,
    /// Whether pending file loads must be materialized before GPU-derived views to avoid tripping
    /// a GPU command-buffer watchdog (MLX Metal).
    pub requires_pending_load_barrier: bool,
}

impl ExecCapabilities {
    /// Capabilities of a host/no-op execution policy (tests and tensor-free drivers).
    pub const NOOP: Self = Self {
        lazy_graph: false,
        supports_async_eval: false,
        supports_compile_fuse: false,
        requires_device_sync_on_drop: false,
        requires_pending_load_barrier: false,
    };

    /// Capabilities of the Apple MLX execution policy.
    pub const MLX: Self = Self {
        lazy_graph: true,
        supports_async_eval: true,
        supports_compile_fuse: true,
        requires_device_sync_on_drop: false,
        requires_pending_load_barrier: true,
    };

    /// Capabilities of the Candle eager execution policy (parameterized by whether the target
    /// device uses a stream-ordered CUDA pool requiring synchronize on drop).
    pub const fn candle(is_cuda: bool) -> Self {
        Self {
            lazy_graph: false,
            supports_async_eval: false,
            supports_compile_fuse: false,
            requires_device_sync_on_drop: is_cuda,
            requires_pending_load_barrier: false,
        }
    }
}

/// Backend-neutral execution-policy hook set (`BACK-3`).
///
/// Implemented by `mlx_layers::exec_policy::MlxExecPolicy` (for `mlx_rs::Array`) and
/// `candle_layers::exec_policy::CandleExecPolicy` (for `candle_core::Tensor`), plus
/// [`NoopExecPolicy`] for tensor-free contract tests.
pub trait ExecPolicy {
    /// Backend tensor handle type.
    type Tensor;
    /// Backend error type.
    type Error;

    /// Report static execution capabilities of this backend policy.
    fn capabilities(&self) -> ExecCapabilities;

    /// Materialize a single tensor (no-op on eager backends).
    fn materialize(&self, tensor: &Self::Tensor) -> std::result::Result<(), Self::Error>;

    /// Materialize a batch of tensors together in one graph evaluation (no-op on eager backends).
    fn materialize_all<'a>(
        &self,
        tensors: impl IntoIterator<Item = &'a Self::Tensor>,
    ) -> std::result::Result<(), Self::Error>
    where
        Self::Tensor: 'a;

    /// Materialize pending file-backed loads before GPU-derived views execute.
    ///
    /// **MLX watchdog rule**: safetensors `Load` nodes execute on the CPU stream; evaluating them
    /// first prevents Metal command buffers from stalling on disk I/O past the GPU watchdog.
    /// Never eager-read inside a block stream.
    fn materialize_pending_loads<'a>(
        &self,
        tensors: impl IntoIterator<Item = &'a Self::Tensor>,
    ) -> std::result::Result<(), Self::Error>
    where
        Self::Tensor: 'a;

    /// Schedule asynchronous evaluation of `tensors` without blocking the host (no-op on eager
    /// backends).
    fn async_eval<'a>(
        &self,
        tensors: impl IntoIterator<Item = &'a Self::Tensor>,
    ) -> std::result::Result<(), Self::Error>
    where
        Self::Tensor: 'a;

    /// Synchronize the active backend device/stream, waiting for queued work to retire.
    fn synchronize(&self) -> std::result::Result<(), Self::Error>;

    /// Execute `body` inside a backend fusion scope (e.g., enabling MLX `CompileGlueGuard` /
    /// `DitCompileGlue` for elementwise regions).
    fn fuse<T>(
        &self,
        region: FuseRegion,
        body: impl FnOnce() -> std::result::Result<T, Self::Error>,
    ) -> std::result::Result<T, Self::Error>;

    /// Execute `body` inside a memory-reclamation scope (draining allocator caches or
    /// synchronizing device memory pools at scope exit according to backend policy).
    fn memory_scope<T>(
        &self,
        scope: MemoryScope,
        body: impl FnOnce() -> std::result::Result<T, Self::Error>,
    ) -> std::result::Result<T, Self::Error>;

    /// Poll cooperative cancellation at `point`, returning a typed cancellation error when tripped.
    fn cancel_point(
        &self,
        cancel: &CancelFlag,
        point: CancelPoint,
    ) -> std::result::Result<(), Self::Error>;

    /// Execute `body` scoped to `scope`'s execution stream domain.
    fn stream_scope<T>(
        &self,
        scope: StreamScope,
        body: impl FnOnce() -> std::result::Result<T, Self::Error>,
    ) -> std::result::Result<T, Self::Error>;

    /// Open a request-local load-activity telemetry scope for `path` in `phase`.
    fn load_activity(
        &self,
        phase: LoadActivityPhase,
        path: impl AsRef<Path>,
        total_bytes: Option<u64>,
    ) -> LoadActivityScope {
        LoadActivityScope::file(phase, path, total_bytes)
    }
}

/// Tensor-free no-op [`ExecPolicy`] for contract tests and host-side orchestration.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopExecPolicy;

impl ExecPolicy for NoopExecPolicy {
    type Tensor = ();
    type Error = Error;

    fn capabilities(&self) -> ExecCapabilities {
        ExecCapabilities::NOOP
    }

    fn materialize(&self, _tensor: &()) -> Result<()> {
        Ok(())
    }

    fn materialize_all<'a>(&self, tensors: impl IntoIterator<Item = &'a ()>) -> Result<()> {
        let _ = tensors.into_iter().count();
        Ok(())
    }

    fn materialize_pending_loads<'a>(
        &self,
        tensors: impl IntoIterator<Item = &'a ()>,
    ) -> Result<()> {
        let _ = tensors.into_iter().count();
        Ok(())
    }

    fn async_eval<'a>(&self, tensors: impl IntoIterator<Item = &'a ()>) -> Result<()> {
        let _ = tensors.into_iter().count();
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn fuse<T>(&self, _region: FuseRegion, body: impl FnOnce() -> Result<T>) -> Result<T> {
        body()
    }

    fn memory_scope<T>(&self, _scope: MemoryScope, body: impl FnOnce() -> Result<T>) -> Result<T> {
        body()
    }

    fn cancel_point(&self, cancel: &CancelFlag, _point: CancelPoint) -> Result<()> {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        Ok(())
    }

    fn stream_scope<T>(&self, _scope: StreamScope, body: impl FnOnce() -> Result<T>) -> Result<T> {
        body()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_activity::LoadActivityObserver;
    use std::sync::{Arc, Mutex};

    #[test]
    fn capabilities_capture_backend_differences() {
        const {
            assert!(ExecCapabilities::MLX.lazy_graph);
            assert!(ExecCapabilities::MLX.supports_async_eval);
            assert!(ExecCapabilities::MLX.supports_compile_fuse);
            assert!(ExecCapabilities::MLX.requires_pending_load_barrier);
            assert!(!ExecCapabilities::MLX.requires_device_sync_on_drop);
        }

        let cuda = ExecCapabilities::candle(true);
        assert!(!cuda.lazy_graph);
        assert!(!cuda.supports_async_eval);
        assert!(!cuda.supports_compile_fuse);
        assert!(cuda.requires_device_sync_on_drop);
        assert!(!cuda.requires_pending_load_barrier);

        let cpu = ExecCapabilities::candle(false);
        assert!(!cpu.requires_device_sync_on_drop);
    }

    #[test]
    fn noop_exec_policy_checks_cancel_and_runs_scopes() {
        let policy = NoopExecPolicy;
        let cancel = CancelFlag::new();
        policy.materialize(&()).unwrap();
        policy.materialize_all([&(), &()]).unwrap();
        policy.materialize_pending_loads([&()]).unwrap();
        policy.async_eval([&()]).unwrap();
        policy.synchronize().unwrap();
        policy
            .cancel_point(&cancel, CancelPoint::BlockBoundary)
            .unwrap();

        let v = policy
            .fuse(FuseRegion::Modulate, || {
                policy.memory_scope(MemoryScope::Step, || {
                    policy.stream_scope(StreamScope::Compute, || Ok(42))
                })
            })
            .unwrap();
        assert_eq!(v, 42);

        cancel.cancel();
        let err = policy
            .cancel_point(&cancel, CancelPoint::StepBoundary)
            .unwrap_err();
        assert!(matches!(err, Error::Canceled));
    }

    #[test]
    fn load_activity_scope_emits_and_clears_via_exec_policy() {
        let policy = NoopExecPolicy;
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let _observer = LoadActivityObserver::new(move |ev| sink.lock().unwrap().push(ev));

        {
            let scope =
                policy.load_activity(LoadActivityPhase::Loading, "model.safetensors", Some(128));
            scope.update(64);
        }

        let recorded = events.lock().unwrap();
        assert!(recorded.iter().flatten().any(|ev| {
            ev.phase == LoadActivityPhase::Loading
                && ev.bytes_read == 64
                && ev.total_bytes == Some(128)
        }));
        assert_eq!(recorded.last(), Some(&None));
    }

    #[test]
    fn scope_and_region_labels_are_stable() {
        assert_eq!(MemoryScope::BlockWindow.label(), "block_window");
        assert_eq!(MemoryScope::Custom("vae").label(), "vae");
        assert_eq!(StreamScope::Cpu.label(), "cpu");
        assert_eq!(StreamScope::Named("aux").label(), "aux");
        assert_eq!(FuseRegion::GeluFfn.label(), "gelu_ffn");
        assert_eq!(FuseRegion::Custom("dit").label(), "dit");
        assert_eq!(CancelPoint::ChunkBoundary.label(), "chunk_boundary");
    }
}
