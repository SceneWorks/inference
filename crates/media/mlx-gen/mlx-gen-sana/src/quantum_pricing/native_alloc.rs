//! Cumulative MLX allocator operand law for SANA's closed source graph.
//!
//! Delegates the MLX native allocator/lowering rules to the single shared implementation
//! [`mlx_gen::ios_pricing::native_ledger`] (`SW-7015` / `MEM-6`).

use std::ops::{Deref, DerefMut};

#[cfg(test)]
use mlx_gen::ios_pricing::native_ledger::backing_upper as shared_backing_upper;
use mlx_gen::ios_pricing::native_ledger::NativeLedger as SharedNativeLedger;

pub(super) use mlx_gen::ios_pricing::native_ledger::NativeBackend;

use super::*;

#[derive(Clone, Debug)]
pub(super) struct NativeLedger(SharedNativeLedger);

impl NativeLedger {
    pub(super) fn new(page: u64, backend: NativeBackend) -> Result<Self> {
        SharedNativeLedger::new(page, backend, "SANA").map(Self)
    }
}

impl Deref for NativeLedger {
    type Target = SharedNativeLedger;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for NativeLedger {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(test)]
fn backing_upper(n: u64, page: u64) -> Result<u64> {
    shared_backing_upper(n, page, "SANA")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_rounds_every_operand_before_sum() {
        let mut ledger = NativeLedger::new(16_384, NativeBackend::Cpu).unwrap();
        ledger.repeated(1, 16_385, 2).unwrap();
        assert_eq!(ledger.total, 131_072);
        assert_eq!(backing_upper(32_770, 16_384).unwrap(), 81_920);
        assert_ne!(ledger.total, backing_upper(32_770, 16_384).unwrap());
    }

    #[test]
    fn cache_reuse_upper_keeps_small_and_page_sized_requests_distinct() {
        for (request, expected) in [
            (0, 0),
            (1, 2),
            (4, 8),
            (16_384, 32_768),
            (16_385, 65_536),
            (32_769, 81_920),
        ] {
            assert_eq!(backing_upper(request, 16_384).unwrap(), expected);
        }
    }

    #[test]
    fn checked_failures_do_not_wrap_or_commit_a_partial_operand() {
        assert!(NativeLedger::new(3, NativeBackend::Metal).is_err());
        assert!(backing_upper(u64::MAX, 16_384).is_err());
        let mut ledger = NativeLedger::new(16_384, NativeBackend::Cpu).unwrap();
        assert!(ledger.array(4, u64::MAX).is_err());
        assert_eq!(ledger.total, 0);
        assert!(ledger.repeated(4, 1, u64::MAX).is_err());
        assert_eq!(ledger.total, 0);
        ledger.0.total = u64::MAX;
        assert!(ledger.scalar(4).is_err());
        assert_eq!(ledger.total, u64::MAX);
    }

    #[test]
    fn direct_convolution_gemm_keeps_vector_split_k_workspace() {
        let mut ledger = NativeLedger::new(16_384, NativeBackend::Metal).unwrap();
        ledger.metal_mm_workspace(1, 1, 256).unwrap();
        assert_eq!(ledger.total, 0);
        ledger.metal_steel_workspace(1, 1, 256).unwrap();
        assert_eq!(ledger.total, 144);
    }

    #[test]
    fn cpu_and_metal_convolution_have_distinct_source_workspaces() {
        let mut cpu = NativeLedger::new(16_384, NativeBackend::Cpu).unwrap();
        let mut metal = NativeLedger::new(16_384, NativeBackend::Metal).unwrap();
        let shape = [4, 1, 4, 4, 3, 8, 3, 3, 4, 4];
        cpu.conv2d(shape, [1, 1], [1, 1], [1, 1], 1).unwrap();
        metal.conv2d(shape, [1, 1], [1, 1], [1, 1], 1).unwrap();
        assert!(
            cpu.total > metal.total,
            "CPU im2col is not a Metal implicit convolution workspace"
        );
        assert!(cpu.conv2d(shape, [0, 1], [1, 1], [1, 1], 1).is_err());
    }
}
