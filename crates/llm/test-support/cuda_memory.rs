use candle_core::cuda_backend::cudarc::driver::{result, sys, CudaContext};
use std::sync::{Arc, OnceLock};

/// The device's bytes in use (`cuMemGetInfo` total minus free) on the CUDA card this process sees
/// (SW-7200): device-wide, so it includes the weights and whatever else holds the card. `None` off
/// CUDA. Shared by the benchmark entry point and the `run_conversations` example.
pub fn cuda_used_bytes() -> Option<u64> {
    let (free, total) = context()?.mem_get_info().ok()?;
    Some((total - free) as u64)
}

/// The bytes this process's allocation pool holds without using them: freed tensors, above all the
/// temporaries of a load, whose memory the driver keeps for the next allocation and reports as used.
#[allow(dead_code)] // the benchmark entry point does not read it
pub fn cuda_idle_pool_bytes() -> Option<u64> {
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
