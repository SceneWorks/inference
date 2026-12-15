//! Fused-primitive policy and telemetry (epic sc-24128, story sc-24137; `SW-6957` / `SW-F335`).
//!
//! The decode leaves (`nn`, `rope`, and [`prism`](super::prism)) each have two implementations:
//! candle's op chain (the **reference**, and the only path on CPU / non-CUDA builds) and a single
//! CUDA launch from `candle-quant-kernels::fused_decode` (or Prism's `prism_rotate`) that is
//! bit-identical to it. Which one ran is never silent (epic E2): every call records itself here,
//! per thread, and each decode request carries the per-request delta — how many leaves ran fused,
//! how many ran the reference and, for the latter, the last reason.
//!
//! **Switch.** The fused path is on by default in a `cuda` build; `CANDLE_LLM_FUSED_KERNELS=0`
//! (also `off`, `false`, `no`, `reference`) turns it off for the process, and
//! [`set_fused_kernels`] overrides the environment at runtime (the decode bench and the parity
//! tests flip it to compare the two paths in one process). Off means every leaf runs the reference
//! and reports [`REASON_DISABLED`].
//!
//! **Reasons.** A reference run's reason is a stable lower-case label: [`REASON_DISABLED`],
//! [`REASON_CUDA_FEATURE_OFF`] (built without `cuda`), the kernel's typed refusal
//! (`not_cuda`, `dtype`, `shape`, `rotary_dim`, … from `FusedRefusal::label`) or the cached
//! compile error's label (`nvrtc`, `compute_floor`, …).

use std::cell::Cell;

use super::switch::{ProcessSwitch, SwitchGuard};

/// Environment switch: `0` / `off` / `false` / `no` / `reference` disable the fused path.
pub const FUSED_KERNELS_ENV: &str = "CANDLE_LLM_FUSED_KERNELS";

/// Reference-run reason: the switch is off.
pub const REASON_DISABLED: &str = "disabled";
/// Reference-run reason: this build has no `cuda` feature, so no fused path exists.
pub const REASON_CUDA_FEATURE_OFF: &str = "cuda_feature_off";
/// Reference-run reason: [`crate::op_mode::OpMode::Composable`] or autograd tracking bypassed fused ops.
pub const REASON_COMPOSABLE: &str = "composable";

fn env_value_enables(v: &str) -> bool {
    !matches!(v, "0" | "off" | "false" | "no" | "reference")
}

/// The fused-primitive switch, on the crate's one switch implementation, [`ProcessSwitch`]:
/// unset, the Candle CUDA row of the defaults table ([`core_llm::defaults::CANDLE_CUDA`]) — the
/// only device the fused path exists on.
static SWITCH: ProcessSwitch = ProcessSwitch::new(
    FUSED_KERNELS_ENV,
    core_llm::defaults::CANDLE_CUDA.fused_kernels,
    env_value_enables,
);

/// Whether the fused path may be tried at all (the switch; a `cuda` build is still required for
/// it to exist).
pub fn fused_kernels_enabled() -> bool {
    SWITCH.enabled()
}

/// Override the switch for the process: `Some(true)` / `Some(false)` force it, `None` returns to
/// the environment's setting.
pub fn set_fused_kernels(enabled: Option<bool>) {
    SWITCH.set(enabled);
}

/// Holds the process-wide switch lock; restores the switch it found when dropped. Returned by
/// [`fused_policy_guard`].
#[doc(hidden)]
pub type FusedPolicyGuard = SwitchGuard;

/// Test seam: take the process-wide switch lock, apply `enabled` (as [`set_fused_kernels`]) and
/// hand back a guard that restores the previous switch when dropped. Every test that flips the
/// switch — or asserts a reason the switch could change — holds one, so parallel test threads
/// cannot race on the global. [`set_fused_kernels`] may still be called while it is held.
#[doc(hidden)]
pub fn fused_policy_guard(enabled: Option<bool>) -> FusedPolicyGuard {
    SWITCH.guard(enabled)
}

/// Per-thread counts of fused-vs-reference leaf runs (monotone; take deltas with
/// [`FusedTally::since`]) — the shared tally type both backends report through (E8).
pub use core_llm::FusedTally;

thread_local! {
    static TALLY: Cell<FusedTally> = const { Cell::new(FusedTally { fused: 0, reference: 0, reference_reason: None }) };
}

/// This thread's monotone tally.
pub fn fused_tally() -> FusedTally {
    TALLY.with(Cell::get)
}

/// Record one leaf served by a fused launch.
#[inline]
pub fn note_fused() {
    TALLY.with(|c| {
        let mut t = c.get();
        t.fused = t.fused.wrapping_add(1);
        c.set(t);
    });
}

/// Record one leaf served by the reference chain, with why.
#[inline]
pub fn note_reference(reason: &'static str) {
    TALLY.with(|c| {
        let mut t = c.get();
        t.reference = t.reference.wrapping_add(1);
        t.reference_reason = Some(reason);
        c.set(t);
    });
}

/// Resolve a fused kernel's outcome: `Some(Ok)` when it ran (recorded as fused), `Some(Err)` for
/// a genuine failure inside candle (propagated — it is not an "unsupported input"), `None` when
/// the kernel refused the input or cannot be compiled here (recorded as a reference run with the
/// kernel's reason; the caller then runs the op chain).
#[cfg(feature = "cuda")]
pub fn outcome<T>(
    result: std::result::Result<T, candle_quant_kernels::FusedError>,
) -> Option<crate::llm_projection::Result<T>> {
    use candle_quant_kernels::FusedError;
    match result {
        Ok(v) => {
            note_fused();
            Some(Ok(v))
        }
        Err(FusedError::Candle(e)) => Some(Err(e.into())),
        Err(e @ (FusedError::Refused(_) | FusedError::Compile(_))) => {
            note_reference(e.label());
            None
        }
    }
}

/// Run the fused `launch` of `inputs` where one may run, recording the outcome as
/// [`outcome`] does; `None` sends the caller to its op chain.
#[cfg(feature = "cuda")]
pub fn attempt<T>(
    inputs: &[&candle_core::Tensor],
    launch: impl FnOnce() -> std::result::Result<T, candle_quant_kernels::FusedError>,
) -> Option<crate::llm_projection::Result<T>> {
    if crate::op_mode::any_composable(inputs) {
        note_reference(REASON_COMPOSABLE);
        return None;
    }
    if !try_fused() {
        return None;
    }
    outcome(launch())
}

/// True when the fused path should be tried (the switch is on); records [`REASON_DISABLED`]
/// as the reference reason when it is not.
#[cfg(feature = "cuda")]
#[inline]
pub fn try_fused() -> bool {
    if fused_kernels_enabled() {
        true
    } else {
        note_reference(REASON_DISABLED);
        false
    }
}

/// Record that a leaf took the reference path because its crate was built without a fused path
/// (that crate's `cuda` feature is off).
///
/// Present in every build, not only without this crate's `cuda`: Cargo unifies features, so a
/// dependent whose own `cuda` is off (`candle-llm` under `candle-gen-sana/cuda`) can be compiled
/// against this crate with `cuda` on, and its reference leaves still report here.
#[inline]
pub fn note_not_attempted() {
    note_reference(REASON_CUDA_FEATURE_OFF);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tally_deltas_and_labels() {
        let start = fused_tally();
        assert_eq!(fused_tally().since(&start).label(), "none");
        note_fused();
        assert_eq!(fused_tally().since(&start).label(), "fused");
        note_reference("shape");
        let d = fused_tally().since(&start);
        assert_eq!(d.fused, 1);
        assert_eq!(d.reference, 1);
        assert_eq!(d.reference_reason, Some("shape"));
        assert_eq!(d.label(), "mixed");
        let later = fused_tally();
        note_reference("dtype");
        let d = fused_tally().since(&later);
        assert_eq!(
            d,
            FusedTally {
                fused: 0,
                reference: 1,
                reference_reason: Some("dtype")
            }
        );
        assert_eq!(d.label(), "reference");
        // A window with no reference run carries no reason even though the thread has one.
        let now = fused_tally();
        note_fused();
        assert_eq!(fused_tally().since(&now).reference_reason, None);
    }

    #[test]
    fn tally_is_per_thread() {
        let before = fused_tally();
        note_fused();
        let other = std::thread::spawn(|| {
            let start = fused_tally();
            note_reference("x");
            fused_tally().since(&start)
        })
        .join()
        .unwrap();
        assert_eq!(other.reference, 1);
        assert_eq!(fused_tally().since(&before).reference, 0);
    }

    #[test]
    fn runtime_override_beats_the_environment_and_can_be_cleared() {
        let _policy = fused_policy_guard(None);
        let from_env = fused_kernels_enabled();
        set_fused_kernels(Some(false));
        assert!(!fused_kernels_enabled());
        set_fused_kernels(Some(true));
        assert!(fused_kernels_enabled());
        set_fused_kernels(None);
        assert_eq!(fused_kernels_enabled(), from_env);
    }

    #[test]
    fn the_policy_guard_restores_the_switch_it_found() {
        let before = fused_policy_guard(None).found();
        {
            let _held = fused_policy_guard(Some(true));
            assert!(fused_kernels_enabled());
            set_fused_kernels(Some(false));
            assert!(!fused_kernels_enabled());
        }
        let after = fused_policy_guard(None);
        assert_eq!(
            after.found(),
            before,
            "dropping the guard restores the switch"
        );
    }

    #[test]
    fn reference_reason_names_the_switch_or_the_build() {
        let _policy = fused_policy_guard(Some(false));
        let start = fused_tally();
        #[cfg(feature = "cuda")]
        {
            assert!(!try_fused());
            let d = fused_tally().since(&start);
            assert_eq!(d.reference, 1);
            assert_eq!(d.reference_reason, Some(REASON_DISABLED));
        }
        #[cfg(not(feature = "cuda"))]
        {
            note_not_attempted();
            let d = fused_tally().since(&start);
            assert_eq!(d.reference, 1);
            assert_eq!(d.reference_reason, Some(REASON_CUDA_FEATURE_OFF));
        }
    }
}
