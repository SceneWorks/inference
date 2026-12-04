use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaContext};
use std::sync::{Arc, OnceLock};

/// The bytes in use on the CUDA card this process sees (SW-7200), as the driver reports them
/// (`cuMemGetInfo` total minus free), and without the memory this process has freed and keeps: what
/// tensors hold. Both are device-wide, so they include whatever else holds the card. `None` off
/// CUDA. Shared by the benchmark entry point and the `run_conversations` example.
pub fn cuda_used_and_live_bytes() -> Option<(u64, u64)> {
    loop {
        let idle = idle_pool_bytes()?;
        let (free, total) = context()?.mem_get_info().ok()?;
        // The pool may give gigabytes back to the driver while these are read, and a difference of
        // two moments would then count them as live.
        if idle_pool_bytes()?.abs_diff(idle) < 1 << 28 {
            let used = (total - free) as u64;
            return Some((used, used.saturating_sub(idle)));
        }
    }
}

/// The bytes this process's allocation pool holds without using them: freed tensors, above all the
/// temporaries of a load, whose memory the driver keeps for the next allocation and reports as used.
fn idle_pool_bytes() -> Option<u64> {
    let context = context()?;
    if !context.has_async_alloc() {
        return Some(0);
    }
    context.bind_to_thread().ok()?;
    let read = |attribute| {
        let mut value = 0_u64;
        // SAFETY: the live context is bound to this thread, the pool is its device's current one,
        // and both attributes read below are a u64.
        unsafe {
            let pool = result::device::get_mem_pool(context.cu_device()).ok()?;
            result::mem_pool::get_attribute(pool, attribute, (&mut value as *mut u64).cast())
                .ok()?;
        }
        Some(value)
    };
    // In this order an allocation between the two reads can only make the idle part look smaller.
    let reserved = read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
    let used = read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
    Some(reserved.saturating_sub(used))
}

/// Whether the allocation pool keeps freed memory across synchronizations instead of giving it back
/// to the driver at each, which is the default.
#[allow(dead_code)] // one of the files that include this module
pub fn keep_freed_memory(keep: bool) -> Option<()> {
    let context = context()?;
    if !context.has_async_alloc() {
        return Some(());
    }
    context.bind_to_thread().ok()?;
    let mut threshold = if keep { u64::MAX } else { 0 };
    // SAFETY: as in `idle_pool_bytes`; the release threshold is a u64 too.
    unsafe {
        let pool = result::device::get_mem_pool(context.cu_device()).ok()?;
        result::mem_pool::set_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&mut threshold as *mut u64).cast(),
        )
        .ok()
    }
}

fn context() -> Option<&'static Arc<CudaContext>> {
    static CONTEXT: OnceLock<Option<Arc<CudaContext>>> = OnceLock::new();
    CONTEXT
        .get_or_init(|| {
            let device = candle_core::Device::new_cuda(0).ok()?;
            Some(
                device
                    .as_cuda_device()
                    .ok()?
                    .cuda_stream()
                    .context()
                    .clone(),
            )
        })
        .as_ref()
}
