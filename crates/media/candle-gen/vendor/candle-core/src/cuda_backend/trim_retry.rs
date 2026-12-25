//! One more try for an ordinary allocation that the driver has no memory for.
//!
//! The pool can hold memory that nothing uses but that has no gap large enough. Trimming hands the
//! blocks that are idle as a whole back to the driver, and the second try can map them as one. It
//! cannot move live tensors, so an idle part of a block that also holds one stays where it is.
//!
//! Nothing waits here. The stream may be capturing a graph, and it holds the work of the request
//! that is allocating. Memory freed since the host last waited therefore stays in the pool. The
//! failed allocation has queued nothing, so a second one leaves the same values.

use super::WrapErr;
use crate::Result;
use cudarc::driver::{sys, CudaStream, DriverError};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

mod policy;

static RECOVERED: AtomicU64 = AtomicU64::new(0);

/// How many allocations of this process fitted only after a trim.
pub fn recovered() -> u64 {
    RECOVERED.load(Relaxed)
}

pub(super) fn allocate<T>(
    stream: &Arc<CudaStream>,
    allocation: impl FnMut() -> std::result::Result<T, DriverError>,
) -> Result<T> {
    let out_of_memory =
        |error: &DriverError| error.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY;
    let (result, retried) = policy::allocate(allocation, out_of_memory, || trimmed(stream));
    if retried && result.is_ok() {
        RECOVERED.fetch_add(1, Relaxed);
    }
    result.w()
}

/// Trim the current pool of `stream`'s device. Whether it gave anything back.
fn trimmed(stream: &CudaStream) -> bool {
    let context = stream.context();
    let capturing = !matches!(
        stream.capture_status(),
        Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    );
    if capturing || !context.has_async_alloc() || context.bind_to_thread().is_err() {
        return false;
    }
    let mut pool = std::ptr::null_mut();
    // SAFETY: the context is bound and keeps its device alive, and `pool` is a live out pointer.
    let found = unsafe { sys::cuDeviceGetMemPool(&mut pool, context.cu_device()) };
    if found != sys::CUresult::CUDA_SUCCESS {
        return false;
    }
    let reserved = || {
        let mut bytes = 0u64;
        // SAFETY: the current pool is live, and this attribute is one u64.
        let read = unsafe {
            sys::cuMemPoolGetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut bytes as *mut u64).cast(),
            )
        };
        (read == sys::CUresult::CUDA_SUCCESS).then_some(bytes)
    };
    let before = reserved();
    // SAFETY: the current pool is live. A trim never releases memory that is in use.
    let trimmed = unsafe { sys::cuMemPoolTrimTo(pool, 0) };
    let gave_back = before.zip(reserved()).is_some_and(|(b, after)| after < b);
    trimmed == sys::CUresult::CUDA_SUCCESS && gave_back
}
