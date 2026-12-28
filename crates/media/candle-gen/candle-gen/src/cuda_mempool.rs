//! The shared pool counters and retention, which the LLM decoder uses too.
pub use candle_quant_kernels::cuda_mempool::*;

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    /// Nested scopes keep freed blocks across a synchronize; the last one to drop restores the
    /// threshold and hands the memory back.
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn retention_gpu_keeps_freed_memory_until_the_last_scope_drops() {
        const BYTES: usize = 256 << 20;
        let device = Device::new_cuda(0).unwrap();
        let pool = MemPool::device_current(0).unwrap();
        let cycle = || {
            drop(Tensor::zeros(BYTES, DType::U8, &device).unwrap());
            device.synchronize().unwrap();
            pool.reserved().unwrap()
        };
        let found = pool.release_threshold().unwrap();
        let before = cycle();
        // Freed but not yet handed back: the scope must not keep it.
        drop(Tensor::zeros(BYTES, DType::U8, &device).unwrap());
        let outer = retain(&device).expect("CUDA device");
        assert!(pool.reserved().unwrap() <= before);
        let inner = retain(&device).expect("CUDA device");
        assert!(cycle() >= before + BYTES as u64);
        drop(outer);
        assert_eq!(pool.release_threshold(), Some(u64::MAX));
        assert!(cycle() >= before + BYTES as u64);
        drop(inner);
        assert_eq!(pool.release_threshold(), Some(found));
        assert!(pool.reserved().unwrap() <= before);
        assert!(retain(&Device::Cpu).is_none());

        // The shared denoise seam opens the same scope and closes it on every outcome.
        crate::driver::with_pool_retained(&device, || {
            assert!(cycle() >= before + BYTES as u64);
            Ok(())
        })
        .unwrap();
        assert_eq!(pool.release_threshold(), Some(found));
        assert!(pool.reserved().unwrap() <= before);
        let poisoned = crate::driver::with_pool_retained(&device, || {
            Err::<(), _>(crate::CandleError::ProcessPoisoned("device lost".into()))
        });
        assert!(poisoned.is_err());
        assert_eq!(pool.release_threshold(), Some(found));
    }
}
