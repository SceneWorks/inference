//! Backend-neutral tensor data types and PyTorch-compatible dtype promotion rules.

use core::fmt;

/// Tensor element type shared across backends (`mlx-rs` / `candle-core`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    I32,
    I64,
    U32,
    U8,
}

impl DType {
    /// Return `true` when this dtype represents floating-point values.
    #[inline]
    pub const fn is_floating_point(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Size in bytes of a single scalar element of this dtype.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I64 => 8,
            Self::U8 => 1,
        }
    }

    /// Canonical lowercase dtype label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U32 => "u32",
            Self::U8 => "u8",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Torch/MLX-compatible result dtype promotion across two tensor operands.
///
/// Candle rejects mixed-dtype binary ops unless explicit casts are inserted; MLX promotes
/// implicitly (e.g., `bf16 + f32 -> f32`, `f16 + bf16 -> f32`). Generic graphs call this
/// rule explicitly whenever operands can cross precision domains.
#[inline]
pub const fn promote_dtype(lhs: DType, rhs: DType) -> DType {
    use DType::{BF16, F16, F32, I32, I64, U32, U8};
    if matches!((lhs, rhs), (F32, _) | (_, F32)) {
        return F32;
    }
    if matches!((lhs, rhs), (F16, BF16) | (BF16, F16)) {
        return F32;
    }
    if matches!((lhs, rhs), (BF16, _) | (_, BF16)) {
        return BF16;
    }
    if matches!((lhs, rhs), (F16, _) | (_, F16)) {
        return F16;
    }
    if matches!((lhs, rhs), (I64, _) | (_, I64)) {
        return I64;
    }
    if matches!((lhs, rhs), (I32, _) | (_, I32)) {
        return I32;
    }
    if matches!((lhs, rhs), (U32, _) | (_, U32)) {
        return U32;
    }
    U8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promote_dtype_matches_torch_and_mlx_rules() {
        assert_eq!(promote_dtype(DType::F32, DType::BF16), DType::F32);
        assert_eq!(promote_dtype(DType::BF16, DType::F32), DType::F32);
        assert_eq!(promote_dtype(DType::F16, DType::BF16), DType::F32);
        assert_eq!(promote_dtype(DType::BF16, DType::BF16), DType::BF16);
        assert_eq!(promote_dtype(DType::F16, DType::I32), DType::F16);
        assert_eq!(promote_dtype(DType::I32, DType::I64), DType::I64);
        assert_eq!(promote_dtype(DType::U8, DType::U32), DType::U32);
        assert_eq!(promote_dtype(DType::U8, DType::U8), DType::U8);
    }

    #[test]
    fn dtype_metadata_is_exact() {
        assert!(DType::F32.is_floating_point());
        assert!(DType::F16.is_floating_point());
        assert!(DType::BF16.is_floating_point());
        assert!(!DType::I32.is_floating_point());
        assert_eq!(DType::BF16.byte_size(), 2);
        assert_eq!(DType::F32.byte_size(), 4);
        assert_eq!(DType::I64.byte_size(), 8);
        assert_eq!(DType::U8.byte_size(), 1);
    }
}
