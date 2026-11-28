//! Backend-neutral execution op-set selection (`SW-6988` / `ENG-8-3` / `WGT-4`).
//!
//! [`OpMode`] selects between the default inference-optimized fused kernel path ([`OpMode::Fused`])
//! and the differentiable composable kernel path ([`OpMode::Composable`]) across the shared Layer
//! Kit II primitives (`candle-layers` and `mlx-layers`).
//!
//! Trainers retain optimizer, loss, data, and checkpoint ownership while driving the exact same
//! shared model graphs inside an [`OpMode::Composable`] scope instead of maintaining duplicate
//! training-only model copies.

use std::fmt;

/// Operator realization mode for shared Layer Kit II primitives (`WGT-4` / `E3`).
///
/// - [`OpMode::Fused`] (default): permits inference-optimized fused kernels (CUDA NVRTC AdaLN /
///   RoPE / decode ops, FlashAttention-2, Sage INT8, Sol-Attn, Metal SDPA, MLX retained
///   `mx.compile` glue, and MLX exact-epilogue custom Metal kernels).
/// - [`OpMode::Composable`]: routes every shared primitive (norms, adaLN, MLPs, RoPE, QKV
///   prologue, attention) through differentiable composable tensor ops — bypassing fused
///   no-backward custom ops on Candle and inference-compiled closures / mid-trace blocking `eval`
///   calls on MLX.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OpMode {
    /// Default inference-optimized fused kernel path.
    #[default]
    Fused,
    /// Differentiable composable kernel path for training and gradient-tracked execution.
    Composable,
}

impl OpMode {
    /// Returns `true` when [`OpMode::Composable`] is selected.
    #[inline]
    pub const fn is_composable(self) -> bool {
        matches!(self, Self::Composable)
    }

    /// Returns `true` when [`OpMode::Fused`] is selected.
    #[inline]
    pub const fn is_fused(self) -> bool {
        matches!(self, Self::Fused)
    }

    /// Stable lower-case label for telemetry and diagnostics.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fused => "fused",
            Self::Composable => "composable",
        }
    }
}

impl fmt::Display for OpMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn default_op_mode_is_fused() {
        assert_eq!(OpMode::default(), OpMode::Fused);
        assert!(OpMode::Fused.is_fused());
        assert!(!OpMode::Fused.is_composable());
        assert_eq!(OpMode::Fused.label(), "fused");
        assert_eq!(OpMode::Fused.to_string(), "fused");
    }

    #[test]
    fn composable_predicates_and_traits() {
        let mode = OpMode::Composable;
        assert!(mode.is_composable());
        assert!(!mode.is_fused());
        assert_eq!(mode.label(), "composable");
        assert_eq!(mode.to_string(), "composable");

        let mut seen = HashSet::new();
        assert!(seen.insert(OpMode::Fused));
        assert!(seen.insert(OpMode::Composable));
        assert!(!seen.insert(OpMode::default()));
        assert_eq!(seen.len(), 2);
    }
}
