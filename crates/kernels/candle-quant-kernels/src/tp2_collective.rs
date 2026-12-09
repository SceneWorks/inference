//! Zero-copy device-mapped pinned-host TP=2 collective kernels (`SW-7362`).
//!
//! Compiles and caches the four single-CTA (`grid=(1,1,1), block=(TP2_COLLECTIVE_THREADS,1,1)` =
//! `512` threads) PTX kernels in `tp2_collective.cu` per CUDA device ordinal through the shared
//! [`crate::nvrtc`] seam.
//! Both ranks synchronize over a permanently mapped zero-initialized host slab
//! (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) using system-scope acquire/release
//! flags and 128-bit `uint4` PCIe transfers, eliminating per-collective cross-adapter WDDM KMD
//! `CUevent` fences during both eager execution and CUDA graph replay.

use crate::nvrtc::KernelSource;

/// NVRTC descriptor for the zero-copy mapped-host TP=2 collective kernels (compiled and cached
/// once per CUDA device ordinal).
pub const TP2_COLLECTIVE_SRC: KernelSource = KernelSource {
    name: "candle_quant_kernels_tp2_collective_v2",
    src: include_str!("tp2_collective.cu"),
    // Uses PTX `ld.acquire.sys` / `st.release.sys` (PTX 6.0 / sm_70+) and zero toolkit headers.
    cc_floor: (7, 0),
};

/// Byte offset where rank 0's payload buffer begins inside the mapped pinned-host slab.
///
/// The first 512 bytes hold eight 64B-isolated `u32` slots (`flag0`, `flag1`, `error_flag`,
/// `error_observed`, and reserved padding) so `buf0[0]` starts at a 256B-aligned address.
pub const SLAB_HEADER_BYTES: usize = 512;

/// Byte offset of the `u32` spin-watchdog error flag inside the mapped slab header (`0` = ok).
pub const SLAB_ERROR_FLAG_OFFSET: usize = 384;

/// Byte offset of the `u32` observed peer counter written alongside `error_flag` on timeout.
pub const SLAB_ERROR_OBSERVED_OFFSET: usize = 448;

/// Required alignment for each rank's ping-pong payload buffers inside the mapped slab.
pub const SLAB_BUF_ALIGN: usize = 256;

/// Fixed single-CTA thread count for every `tp2_collective.cu` entry point.
pub const TP2_COLLECTIVE_THREADS: u32 = 512;

/// Compute `(buf_stride, total_slab_bytes)` for a ping-pong double-buffered mapped TP=2 collective
/// slab holding 4 buffers (`buf0[0..2]`, `buf1[0..2]`), each at least `staging_bytes` wide and
/// 256B-aligned, or `None` on arithmetic overflow.
pub fn slab_layout(staging_bytes: usize) -> Option<(usize, usize)> {
    let min_bytes = staging_bytes.max(SLAB_BUF_ALIGN);
    let rem = min_bytes % SLAB_BUF_ALIGN;
    let buf_stride = if rem == 0 {
        min_bytes
    } else {
        min_bytes.checked_add(SLAB_BUF_ALIGN - rem)?
    };
    let total_slab_bytes = SLAB_HEADER_BYTES.checked_add(buf_stride.checked_mul(4)?)?;
    Some((buf_stride, total_slab_bytes))
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use crate::nvrtc::KernelCompileError;
    use candle_core::cuda_backend::cudarc::driver::{
        sys, CudaFunction, CudaStream, LaunchConfig, PushKernelArg,
    };
    use candle_core::{CudaDevice, DType};

    /// Pre-resolved `tp2_collective.cu` kernel entry points for one CUDA device context.
    ///
    /// Constructed once during `PinnedHostBackend` initialization on both GPU 0 and GPU 1 so CUDA
    /// graph capture never triggers NVRTC compilation or module lookups.
    pub struct Tp2CollectiveKernels {
        allreduce_bf16: CudaFunction,
        allreduce_f16: CudaFunction,
        allreduce_f32: CudaFunction,
        broadcast_bytes: CudaFunction,
    }

    impl Tp2CollectiveKernels {
        /// Compile (or fetch from the per-ordinal NVRTC cache) and resolve all four collective
        /// entry points for `dev`.
        pub fn load(dev: &CudaDevice) -> Result<Self, KernelCompileError> {
            let module = TP2_COLLECTIVE_SRC.compiled(dev)?;
            Ok(Self {
                allreduce_bf16: module.function("tp2_allreduce_bf16")?,
                allreduce_f16: module.function("tp2_allreduce_f16")?,
                allreduce_f32: module.function("tp2_allreduce_f32")?,
                broadcast_bytes: module.function("tp2_broadcast_bytes")?,
            })
        }

        /// Launch one rank's half of a 2-GPU zero-copy mapped-host `AllReduce(Sum)` kernel on
        /// `stream` (`rank` must be `0` or `1`).
        ///
        /// # Safety
        /// - `src_ptr` and `dst_ptr` must be valid device addresses for `elems` elements of
        ///   `dtype` in `stream`'s CUDA context.
        /// - `slab_ptr` must be the mapped device pointer (`cuMemHostGetDevicePointer_v2`) in
        ///   `stream`'s context for a zero-initialized portable pinned slab of at least
        ///   `SLAB_HEADER_BYTES + 4 * buf_stride` bytes, with `elems * dtype.size_in_bytes() <= buf_stride`.
        /// - The peer rank must launch the matching complementary `rank ^ 1` kernel against the
        ///   same underlying host slab to avoid stalling the acquire/release handshake.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn launch_allreduce(
            &self,
            stream: &CudaStream,
            dtype: DType,
            src_ptr: sys::CUdeviceptr,
            dst_ptr: sys::CUdeviceptr,
            slab_ptr: sys::CUdeviceptr,
            local_counter_ptr: sys::CUdeviceptr,
            buf_stride: u64,
            elems: u32,
            rank: u32,
        ) -> candle_core::Result<()> {
            let func = match dtype {
                DType::BF16 => &self.allreduce_bf16,
                DType::F16 => &self.allreduce_f16,
                DType::F32 => &self.allreduce_f32,
                other => {
                    candle_core::bail!(
                        "tp2_collective: unsupported allreduce dtype {other:?} (expected BF16/F16/F32)"
                    );
                }
            };
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (TP2_COLLECTIVE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = stream.launch_builder(func);
            launch
                .arg(&src_ptr)
                .arg(&dst_ptr)
                .arg(&slab_ptr)
                .arg(&local_counter_ptr)
                .arg(&buf_stride)
                .arg(&elems)
                .arg(&rank);
            // SAFETY: caller upholds the pointer/slab/peer-launch invariants documented above.
            unsafe { launch.launch(cfg) }.map_err(|e| {
                candle_core::Error::Cuda(
                    format!("tp2_collective allreduce ({dtype:?}, rank={rank}) launch: {e:?}")
                        .into(),
                )
            })?;
            Ok(())
        }

        /// Launch one rank's half of a 2-GPU zero-copy mapped-host rank-0→rank-1 byte broadcast
        /// on `stream` (`rank` must be `0` or `1`).
        ///
        /// # Safety
        /// - On `rank == 0`, `src_ptr` must be a valid device address for `nbytes` bytes in
        ///   `stream`'s context (`dst_ptr` is ignored).
        /// - On `rank == 1`, `dst_ptr` must be a valid device address for `nbytes` bytes in
        ///   `stream`'s context (`src_ptr` is ignored).
        /// - `slab_ptr` must be the mapped device pointer for the shared zero-initialized slab
        ///   with `nbytes as u64 <= buf_stride`, `local_counter_ptr` must point to a zero-initialized
        ///   4-byte `u32` counter in `stream`'s device memory, and the peer rank must launch the
        ///   matching complementary `rank ^ 1` kernel.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn launch_broadcast_bytes(
            &self,
            stream: &CudaStream,
            src_ptr: sys::CUdeviceptr,
            dst_ptr: sys::CUdeviceptr,
            slab_ptr: sys::CUdeviceptr,
            local_counter_ptr: sys::CUdeviceptr,
            buf_stride: u64,
            nbytes: u32,
            rank: u32,
        ) -> candle_core::Result<()> {
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (TP2_COLLECTIVE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = stream.launch_builder(&self.broadcast_bytes);
            launch
                .arg(&src_ptr)
                .arg(&dst_ptr)
                .arg(&slab_ptr)
                .arg(&local_counter_ptr)
                .arg(&buf_stride)
                .arg(&nbytes)
                .arg(&rank);
            // SAFETY: caller upholds the pointer/slab/peer-launch invariants documented above.
            unsafe { launch.launch(cfg) }.map_err(|e| {
                candle_core::Error::Cuda(
                    format!(
                        "tp2_collective broadcast (rank={rank}, nbytes={nbytes}) launch: {e:?}"
                    )
                    .into(),
                )
            })?;
            Ok(())
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::Tp2CollectiveKernels;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp2_collective_source_is_registered_and_header_free() {
        assert!(crate::NVRTC_SOURCES.contains(&TP2_COLLECTIVE_SRC));
        assert_eq!(TP2_COLLECTIVE_SRC.cc_floor, (7, 0));
        assert!(!TP2_COLLECTIVE_SRC.src.contains("#include"));
        for sym in [
            "tp2_allreduce_bf16",
            "tp2_allreduce_f16",
            "tp2_allreduce_f32",
            "tp2_broadcast_bytes",
        ] {
            assert!(
                TP2_COLLECTIVE_SRC.src.contains(sym),
                "missing kernel symbol {sym}"
            );
        }
        assert!(TP2_COLLECTIVE_SRC.src.contains("ld.acquire.sys.global.u32"));
        assert!(TP2_COLLECTIVE_SRC.src.contains("st.release.sys.global.u32"));
        assert!(TP2_COLLECTIVE_SRC.src.contains("st.global.wt.v4.u32"));
        assert!(TP2_COLLECTIVE_SRC.src.contains("ld.global.cv.v4.u32"));
        assert!(TP2_COLLECTIVE_SRC.src.contains("tp2_wait_u32"));
        assert!(TP2_COLLECTIVE_SRC.src.contains("%%globaltimer"));
    }

    #[test]
    fn slab_layout_aligns_payload_buffers_to_256_bytes() {
        assert_eq!(slab_layout(0), Some((256, 512 + 1024)));
        assert_eq!(slab_layout(1), Some((256, 512 + 1024)));
        assert_eq!(slab_layout(256), Some((256, 512 + 1024)));
        assert_eq!(slab_layout(257), Some((512, 512 + 2048)));
        // Qwen3.8-27B BF16 staging: 64 * 5120 * 2 = 655,360 bytes (already 256B-aligned).
        assert_eq!(slab_layout(655_360), Some((655_360, 512 + 4 * 655_360)));
        assert_eq!(slab_layout(usize::MAX), None);
    }
}
