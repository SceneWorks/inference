//! Explicit same-stream workspace for a device's private matmul handle.
//! Exported cuBLAS handles can outlive the model and change streams, so
//! they cannot safely own or borrow this allocation.
use super::{proof_pool, CudaDevice, WrapErr};
use crate::Result;
use cudarc::cublas::{sys, CudaBlas};
use cudarc::driver::{CudaSlice, DevicePtr};
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, MutexGuard};

pub(super) struct MatmulWorkspace {
    blas: ManuallyDrop<Mutex<CudaBlas>>,
    allocation: ManuallyDrop<CudaSlice<u8>>,
}

impl MatmulWorkspace {
    pub(super) fn lock(&self) -> Result<MutexGuard<'_, CudaBlas>> {
        self.blas
            .lock()
            .map_err(|_| crate::Error::Msg("CUDA matmul workspace poisoned".into()))
    }
}

impl Drop for MatmulWorkspace {
    fn drop(&mut self) {
        let stream = self.allocation.stream();
        let blas = self.blas.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the last owning device clone has gone away. The private
        // handle is still live and SetStream resets cuBLAS to its own pool.
        // Keep both resources live if draining or detaching fails. Dropping
        // the handle on a failed CUDA context can itself panic in cudarc.
        if stream.synchronize().is_ok()
            && unsafe { sys::cublasSetStream_v2(*blas.handle(), stream.cu_stream().cast()) }
                .result()
                .is_ok()
        {
            // SAFETY: this is the only release, after the final queued use.
            unsafe {
                ManuallyDrop::drop(&mut self.blas);
                ManuallyDrop::drop(&mut self.allocation);
            }
        }
    }
}

impl CudaDevice {
    /// Install once before allocating the model. Subsequent clones share
    /// the private handle and storage. The ordinary exported handle and
    /// devices cloned before installation retain their original behavior.
    pub fn install_matmul_workspace(
        &mut self,
        bytes: usize,
        configure: impl FnOnce(&CudaBlas) -> Result<()>,
    ) -> Result<()> {
        let stream = self.cuda_stream();
        stream.context().bind_to_thread().w()?;
        if bytes == 0
            || self.matmul.is_some()
            || proof_pool::snapshot(stream.context().ordinal())?.is_some()
        {
            crate::bail!("invalid or conflicting CUDA matmul workspace");
        }
        let blas = CudaBlas::new(stream.clone()).w()?;
        configure(&blas)?;
        let mut actual = std::ptr::null_mut();
        // SAFETY: the fresh handle is live and the out pointer is valid.
        unsafe { sys::cublasGetStream_v2(*blas.handle(), &mut actual).result() }.w()?;
        if actual != stream.cu_stream().cast() {
            crate::bail!("private cuBLAS matmul handle must use the device stream");
        }
        let mut workspace = MatmulWorkspace {
            blas: ManuallyDrop::new(Mutex::new(blas)),
            allocation: ManuallyDrop::new(stream.alloc_zeros::<u8>(bytes).w()?),
        };
        {
            let (ptr, _guard) = workspace.allocation.device_ptr(&stream);
            if ptr == 0 || ptr % 256 != 0 {
                crate::bail!("CUDA matmul workspace requires 256-byte alignment");
            }
            let blas = workspace.blas.get_mut().expect("fresh private handle");
            // SAFETY: aligned, initialized on this stream and retained
            // through final synchronization, including setup failure.
            unsafe { sys::cublasSetWorkspace_v2(*blas.handle(), ptr as *mut _, bytes).result() }
                .w()?;
        }
        self.matmul = Some(Arc::new(workspace));
        Ok(())
    }

    pub fn matmul_workspace_bytes(&self) -> usize {
        self.matmul.as_ref().map_or(0, |w| w.allocation.len())
    }
}
