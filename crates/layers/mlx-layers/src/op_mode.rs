//! Thread-scoped [`OpMode`] execution switch for MLX Layer Kit II primitives
//! (`SW-6988` / `ENG-8-3` / `WGT-4`).
//!
//! Identical API to `candle_layers::op_mode` (`BACK-4`): maintains a panic-safe RAII thread-local
//! [`OpMode`] stack defaulting to [`OpMode::Fused`]. When [`OpMode::Composable`] is active:
//!
//! - Inference-only `mx.compile` retained closures (`DitCompileGlue`, `RetainedCompileGlue`,
//!   `modulate`, `gated`, `rope_rotate`, `gelu_exact`, `gelu_quick`) and custom exact-epilogue
//!   Metal kernels (`silu_exact`, `gelu_tanh_exact`, `group_norm_affine`) are bypassed in favor of
//!   their differentiable eager MLX op chains so `value_and_grad` and `checkpoint` traces never
//!   encounter inference-compiled closures.
//! - Mid-trace blocking `eval()` calls inside chunked [`crate::attention::AttentionOp`] paths are
//!   suppressed while honoring `AttnChunkAxis::HeadsRecomputed` and checkpointed attention.

use std::cell::Cell;
use std::marker::PhantomData;

pub use gen_core::op_mode::OpMode;

thread_local! {
    static OP_MODE: Cell<OpMode> = const { Cell::new(OpMode::Fused) };
}

/// Return this thread's active [`OpMode`] (defaults to [`OpMode::Fused`]).
#[inline]
pub fn current_op_mode() -> OpMode {
    OP_MODE.get()
}

/// Return `true` when this thread's active mode is [`OpMode::Composable`].
#[inline]
pub fn is_composable_mode() -> bool {
    current_op_mode().is_composable()
}

/// Panic-safe RAII guard that sets this thread's [`OpMode`] for its lifetime and restores the
/// previous mode on drop.
#[must_use = "dropping the OpModeGuard restores the prior OpMode"]
pub struct OpModeGuard {
    prev: OpMode,
    mode: OpMode,
    // Thread-local restoration is only valid on the thread that entered the scope.
    _not_send: PhantomData<*const ()>,
}

impl OpModeGuard {
    /// Enter `mode` on the current thread, returning a guard that restores the prior mode on drop.
    #[inline]
    pub fn enter(mode: OpMode) -> Self {
        let prev = OP_MODE.replace(mode);
        Self {
            prev,
            mode,
            _not_send: PhantomData,
        }
    }

    /// The mode activated by this guard.
    #[inline]
    pub fn mode(&self) -> OpMode {
        self.mode
    }

    /// The mode that was active before entering this guard (restored on drop).
    #[inline]
    pub fn previous(&self) -> OpMode {
        self.prev
    }
}

impl Drop for OpModeGuard {
    #[inline]
    fn drop(&mut self) {
        OP_MODE.set(self.prev);
    }
}

/// Execute `f` on the current thread with [`current_op_mode`] set to `mode`, restoring the prior
/// mode even if `f` unwinds.
#[inline]
pub fn with_op_mode<T>(mode: OpMode, f: impl FnOnce() -> T) -> T {
    let _guard = OpModeGuard::enter(mode);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec_policy::{compile_glue, CompileGlueGuard, MlxExecPolicy};
    use gen_core::exec_policy::{ExecPolicy, FuseRegion};

    #[test]
    fn default_mode_is_fused_and_guard_nests_and_restores_on_panic() {
        assert_eq!(current_op_mode(), OpMode::Fused);
        assert!(!is_composable_mode());

        {
            let outer = OpModeGuard::enter(OpMode::Composable);
            assert_eq!(outer.mode(), OpMode::Composable);
            assert_eq!(outer.previous(), OpMode::Fused);
            assert_eq!(current_op_mode(), OpMode::Composable);
            assert!(is_composable_mode());

            let inner_val = with_op_mode(OpMode::Fused, || {
                assert_eq!(current_op_mode(), OpMode::Fused);
                assert!(!is_composable_mode());
                with_op_mode(OpMode::Composable, || {
                    assert!(is_composable_mode());
                    7usize
                })
            });
            assert_eq!(inner_val, 7);
            assert!(is_composable_mode());

            let panicked = std::panic::catch_unwind(|| {
                let _inner = OpModeGuard::enter(OpMode::Fused);
                assert!(!is_composable_mode());
                panic!("unwind inside OpModeGuard");
            });
            assert!(panicked.is_err());
            assert_eq!(
                current_op_mode(),
                OpMode::Composable,
                "guard must restore outer mode on unwind"
            );
        }

        assert_eq!(current_op_mode(), OpMode::Fused);
        assert!(!is_composable_mode());
    }

    #[test]
    fn op_mode_is_thread_local() {
        assert_eq!(current_op_mode(), OpMode::Fused);
        with_op_mode(OpMode::Composable, || {
            assert!(is_composable_mode());
            let spawned = std::thread::spawn(current_op_mode).join().unwrap();
            assert_eq!(spawned, OpMode::Fused);
            assert!(is_composable_mode());
        });
        assert_eq!(current_op_mode(), OpMode::Fused);
    }

    #[test]
    fn composable_mode_suppresses_compile_glue_and_exact_epilogues() {
        let _glue = CompileGlueGuard::enable();
        assert!(compile_glue());
        assert!(crate::exact_epilogues_enabled());

        with_op_mode(OpMode::Composable, || {
            assert!(
                !compile_glue(),
                "OpMode::Composable must suppress inference compile glue"
            );
            assert!(
                !crate::exact_epilogues_enabled(),
                "OpMode::Composable must suppress inference exact epilogues"
            );
            let policy = MlxExecPolicy::new();
            let inside_fuse = policy
                .fuse(FuseRegion::Elementwise, || Ok(compile_glue()))
                .unwrap();
            assert!(
                !inside_fuse,
                "ExecPolicy::fuse must not re-enable compile glue in OpMode::Composable"
            );
        });

        assert!(compile_glue());
        assert!(crate::exact_epilogues_enabled());
    }
}
