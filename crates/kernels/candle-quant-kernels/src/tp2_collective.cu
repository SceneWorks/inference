// Zero-copy device-mapped pinned-host TP=2 collective kernels (SW-7362).
//
// Single-file, zero toolkit headers (nvrtc seam rule, cc_floor = sm_70), zero per-thread local
// memory (`.local` = 0). Registered in `candle_quant_kernels::NVRTC_SOURCES` (`TP2_COLLECTIVE_SRC`).
//
// Eliminates cross-adapter WDDM KMD `CUevent` fences on Windows multi-GPU setups without P2P DMA
// by synchronizing directly over a permanently mapped pinned-host slab (`CU_MEMHOSTALLOC_PORTABLE |
// CU_MEMHOSTALLOC_DEVICEMAP`) with:
//   - Local GPU VRAM sequence counters (`local_counter` in device memory, ~10 ns instead of PCIe)
//   - Ping-pong double-buffered payload slots (`slot = seq & 1`, 2 slots per rank) so every
//     collective needs ONLY ONE system-scope barrier (`st.release.sys` + `ld.acquire.sys`) and
//     ZERO trailing `done` fence/spin
//   - Write-through 128-bit PCIe stores (`st.global.wt.v4.u32`) and cache-bypassing 128-bit PCIe
//     reads (`ld.global.cv.v4.u32`) across 512 threads
//   - A 5-second `%globaltimer` watchdog so no mismatch can ever wedge a GPU or trigger WDDM TDR.
//
// Permanent zero-initialized slab layout (`SLAB_HEADER_BYTES = 512`, `buf_stride` 256B-aligned):
//   offset   0: reserved (64B)
//   offset  64: reserved (64B)
//   offset 128: u32 flag0          (64B slot, st.release.sys by GPU 0, ld.acquire.sys by GPU 1)
//   offset 192: u32 flag1          (64B slot, st.release.sys by GPU 1, ld.acquire.sys by GPU 0)
//   offset 256: reserved (64B)
//   offset 320: reserved (64B)
//   offset 384: u32 error_flag     (64B slot, non-zero if a spin-wait watchdog ever trips)
//   offset 448: u32 error_observed (64B slot, last peer flag value observed on watchdog timeout)
//   offset 512 + 0 * buf_stride: buf0[0]  (rank 0 even seqs)
//   offset 512 + 1 * buf_stride: buf0[1]  (rank 0 odd seqs)
//   offset 512 + 2 * buf_stride: buf1[0]  (rank 1 even seqs)
//   offset 512 + 3 * buf_stride: buf1[1]  (rank 1 odd seqs)
//
// Unified ping-pong invariant: both `tp2_allreduce_*` and `tp2_broadcast_bytes` advance each
// rank's local VRAM counter and `flag0`/`flag1` to the same `seq`, writing to `slot = seq & 1`.
// Because rank `1-r` runs kernels sequentially on its stream, observing `peer_flag >= seq - 1`
// on call `seq - 1` proves rank `1-r` already completed call `seq - 2` (the last call that could
// read `my_buf[seq & 1]`), making `my_buf[seq & 1]` strictly race-free without any `done` wait.

__device__ __forceinline__ unsigned long long tp2_globaltimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ unsigned int ld_acquire_sys_u32(const unsigned int* ptr) {
    unsigned int val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_sys_u32(unsigned int* ptr, unsigned int val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_global_wt_u4(uint4* ptr, uint4 val) {
    asm volatile(
        "st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
        : "memory"
    );
}

__device__ __forceinline__ void st_global_wt_u8(unsigned char* ptr, unsigned char val) {
    unsigned int v = (unsigned int)val;
    asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

// Bounded system-scope spin-wait with a 5-second wall-clock (`%globaltimer`) watchdog so a
// mismatched launch or non-coherent host path can never hang a GPU or trigger WDDM TDR.
__device__ __forceinline__ bool tp2_wait_u32(
    const unsigned int* peer_ptr,
    unsigned int target,
    unsigned int* err_flag,
    unsigned int* err_obs,
    unsigned int rank,
    unsigned int phase
) {
    unsigned long long start_ns = tp2_globaltimer_ns();
    for (unsigned int iter = 0u; iter < 100000000u; ++iter) {
        unsigned int v = ld_acquire_sys_u32(peer_ptr);
        if ((int)(v - target) >= 0) {
            return true;
        }
        if ((iter & 255u) == 255u) {
            if (ld_acquire_sys_u32(err_flag) != 0u) {
                return false;
            }
            if ((tp2_globaltimer_ns() - start_ns) > 5000000000ull) {
                st_release_sys_u32(err_obs, v);
                st_release_sys_u32(
                    err_flag,
                    (phase << 24) | ((rank & 1u) << 16) | (target & 0xffffu)
                );
                return false;
            }
        }
    }
    st_release_sys_u32(err_obs, ld_acquire_sys_u32(peer_ptr));
    st_release_sys_u32(
        err_flag,
        (phase << 24) | ((rank & 1u) << 16) | (target & 0xffffu)
    );
    return false;
}

__device__ __forceinline__ uint4 ld_global_cv_u4(const uint4* ptr) {
    uint4 val;
    asm volatile(
        "ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr)
        : "memory"
    );
    return val;
}

__device__ __forceinline__ unsigned short ld_global_cv_u16(const unsigned short* ptr) {
    unsigned short val;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float ld_global_cv_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ unsigned char ld_global_cv_u8(const unsigned char* ptr) {
    unsigned int val;
    asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return (unsigned char)val;
}

__device__ __forceinline__ float tp2_bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short tp2_f32_to_bf16(float f) {
#if __CUDA_ARCH__ >= 800
    unsigned short r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
#else
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    return (unsigned short)((u + 0x7fffu + lsb) >> 16);
#endif
}

__device__ __forceinline__ float tp2_f16_to_f32(unsigned short h) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(h));
    return y;
}

__device__ __forceinline__ unsigned short tp2_f32_to_f16(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ float tp2_ordered_add(float a, float b, unsigned int rank) {
    return (rank == 0u) ? (a + b) : (b + a);
}

__device__ __forceinline__ unsigned int tp2_add_bf16x2(
    unsigned int a_pair,
    unsigned int b_pair,
    unsigned int rank
) {
    float fa0 = tp2_bf16_to_f32((unsigned short)(a_pair & 0xffffu));
    float fb0 = tp2_bf16_to_f32((unsigned short)(b_pair & 0xffffu));
    float fa1 = tp2_bf16_to_f32((unsigned short)(a_pair >> 16));
    float fb1 = tp2_bf16_to_f32((unsigned short)(b_pair >> 16));
    unsigned int r0 = (unsigned int)tp2_f32_to_bf16(tp2_ordered_add(fa0, fb0, rank));
    unsigned int r1 = (unsigned int)tp2_f32_to_bf16(tp2_ordered_add(fa1, fb1, rank));
    return r0 | (r1 << 16);
}

__device__ __forceinline__ unsigned int tp2_add_f16x2(
    unsigned int a_pair,
    unsigned int b_pair,
    unsigned int rank
) {
    float fa0 = tp2_f16_to_f32((unsigned short)(a_pair & 0xffffu));
    float fb0 = tp2_f16_to_f32((unsigned short)(b_pair & 0xffffu));
    float fa1 = tp2_f16_to_f32((unsigned short)(a_pair >> 16));
    float fb1 = tp2_f16_to_f32((unsigned short)(b_pair >> 16));
    unsigned int r0 = (unsigned int)tp2_f32_to_f16(tp2_ordered_add(fa0, fb0, rank));
    unsigned int r1 = (unsigned int)tp2_f32_to_f16(tp2_ordered_add(fa1, fb1, rank));
    return r0 | (r1 << 16);
}

__device__ __forceinline__ void tp2_copy_to_slab(
    const unsigned char* src,
    unsigned char* dst_aligned16,
    unsigned int nbytes
) {
    if ((((unsigned long long)src) & 15ull) == 0ull) {
        unsigned int nvec = nbytes >> 4;
        const uint4* s4 = (const uint4*)src;
        uint4* d4 = (uint4*)dst_aligned16;
        for (unsigned int i = threadIdx.x; i < nvec; i += blockDim.x) {
            st_global_wt_u4(d4 + i, s4[i]);
        }
        for (unsigned int i = (nvec << 4) + threadIdx.x; i < nbytes; i += blockDim.x) {
            st_global_wt_u8(dst_aligned16 + i, src[i]);
        }
    } else {
        for (unsigned int i = threadIdx.x; i < nbytes; i += blockDim.x) {
            st_global_wt_u8(dst_aligned16 + i, src[i]);
        }
    }
}

extern "C" __global__ void tp2_allreduce_bf16(
    const unsigned short* src,
    unsigned short* dst,
    unsigned char* slab,
    unsigned int* local_counter,
    unsigned long long buf_stride,
    unsigned int elems,
    unsigned int rank
) {
    unsigned int* my_flag = (unsigned int*)(slab + (rank == 0u ? 128u : 192u));
    const unsigned int* peer_flag = (const unsigned int*)(slab + (rank == 0u ? 192u : 128u));
    unsigned int* err_flag = (unsigned int*)(slab + 384u);
    unsigned int* err_obs = (unsigned int*)(slab + 448u);

    __shared__ unsigned int s_seq;
    __shared__ unsigned int s_abort;
    if (threadIdx.x == 0u) {
        unsigned int seq = (*local_counter) + 1u;
        *local_counter = seq;
        s_seq = seq;
        s_abort = 0u;
    }
    __syncthreads();

    unsigned long long slot = (unsigned long long)(s_seq & 1u);
    unsigned char* my_buf = slab + 512ull + (((unsigned long long)rank * 2ull + slot) * buf_stride);
    const unsigned char* peer_buf =
        slab + 512ull + (((unsigned long long)(1u - rank) * 2ull + slot) * buf_stride);

    tp2_copy_to_slab((const unsigned char*)src, my_buf, elems << 1);
    __syncthreads();

    if (threadIdx.x == 0u) {
        __threadfence_system();
        st_release_sys_u32(my_flag, s_seq);
        s_abort = tp2_wait_u32(peer_flag, s_seq, err_flag, err_obs, rank, 2u) ? 0u : 1u;
    }
    __syncthreads();
    if (s_abort != 0u) {
        return;
    }

    const unsigned short* peer_u16 = (const unsigned short*)peer_buf;
    if (((((unsigned long long)src) | ((unsigned long long)dst)) & 15ull) == 0ull) {
        unsigned int nvec = elems >> 3;
        const uint4* src4 = (const uint4*)src;
        const uint4* peer4 = (const uint4*)peer_buf;
        uint4* dst4 = (uint4*)dst;
        for (unsigned int i = threadIdx.x; i < nvec; i += blockDim.x) {
            uint4 a = src4[i];
            uint4 b = ld_global_cv_u4(peer4 + i);
            uint4 out;
            out.x = tp2_add_bf16x2(a.x, b.x, rank);
            out.y = tp2_add_bf16x2(a.y, b.y, rank);
            out.z = tp2_add_bf16x2(a.z, b.z, rank);
            out.w = tp2_add_bf16x2(a.w, b.w, rank);
            dst4[i] = out;
        }
        for (unsigned int i = (nvec << 3) + threadIdx.x; i < elems; i += blockDim.x) {
            float fa = tp2_bf16_to_f32(src[i]);
            float fb = tp2_bf16_to_f32(ld_global_cv_u16(peer_u16 + i));
            dst[i] = tp2_f32_to_bf16(tp2_ordered_add(fa, fb, rank));
        }
    } else {
        for (unsigned int i = threadIdx.x; i < elems; i += blockDim.x) {
            float fa = tp2_bf16_to_f32(src[i]);
            float fb = tp2_bf16_to_f32(ld_global_cv_u16(peer_u16 + i));
            dst[i] = tp2_f32_to_bf16(tp2_ordered_add(fa, fb, rank));
        }
    }
}

extern "C" __global__ void tp2_allreduce_f16(
    const unsigned short* src,
    unsigned short* dst,
    unsigned char* slab,
    unsigned int* local_counter,
    unsigned long long buf_stride,
    unsigned int elems,
    unsigned int rank
) {
    unsigned int* my_flag = (unsigned int*)(slab + (rank == 0u ? 128u : 192u));
    const unsigned int* peer_flag = (const unsigned int*)(slab + (rank == 0u ? 192u : 128u));
    unsigned int* err_flag = (unsigned int*)(slab + 384u);
    unsigned int* err_obs = (unsigned int*)(slab + 448u);

    __shared__ unsigned int s_seq;
    __shared__ unsigned int s_abort;
    if (threadIdx.x == 0u) {
        unsigned int seq = (*local_counter) + 1u;
        *local_counter = seq;
        s_seq = seq;
        s_abort = 0u;
    }
    __syncthreads();

    unsigned long long slot = (unsigned long long)(s_seq & 1u);
    unsigned char* my_buf = slab + 512ull + (((unsigned long long)rank * 2ull + slot) * buf_stride);
    const unsigned char* peer_buf =
        slab + 512ull + (((unsigned long long)(1u - rank) * 2ull + slot) * buf_stride);

    tp2_copy_to_slab((const unsigned char*)src, my_buf, elems << 1);
    __syncthreads();

    if (threadIdx.x == 0u) {
        __threadfence_system();
        st_release_sys_u32(my_flag, s_seq);
        s_abort = tp2_wait_u32(peer_flag, s_seq, err_flag, err_obs, rank, 2u) ? 0u : 1u;
    }
    __syncthreads();
    if (s_abort != 0u) {
        return;
    }

    const unsigned short* peer_u16 = (const unsigned short*)peer_buf;
    if (((((unsigned long long)src) | ((unsigned long long)dst)) & 15ull) == 0ull) {
        unsigned int nvec = elems >> 3;
        const uint4* src4 = (const uint4*)src;
        const uint4* peer4 = (const uint4*)peer_buf;
        uint4* dst4 = (uint4*)dst;
        for (unsigned int i = threadIdx.x; i < nvec; i += blockDim.x) {
            uint4 a = src4[i];
            uint4 b = ld_global_cv_u4(peer4 + i);
            uint4 out;
            out.x = tp2_add_f16x2(a.x, b.x, rank);
            out.y = tp2_add_f16x2(a.y, b.y, rank);
            out.z = tp2_add_f16x2(a.z, b.z, rank);
            out.w = tp2_add_f16x2(a.w, b.w, rank);
            dst4[i] = out;
        }
        for (unsigned int i = (nvec << 3) + threadIdx.x; i < elems; i += blockDim.x) {
            float fa = tp2_f16_to_f32(src[i]);
            float fb = tp2_f16_to_f32(ld_global_cv_u16(peer_u16 + i));
            dst[i] = tp2_f32_to_f16(tp2_ordered_add(fa, fb, rank));
        }
    } else {
        for (unsigned int i = threadIdx.x; i < elems; i += blockDim.x) {
            float fa = tp2_f16_to_f32(src[i]);
            float fb = tp2_f16_to_f32(ld_global_cv_u16(peer_u16 + i));
            dst[i] = tp2_f32_to_f16(tp2_ordered_add(fa, fb, rank));
        }
    }
}

extern "C" __global__ void tp2_allreduce_f32(
    const float* src,
    float* dst,
    unsigned char* slab,
    unsigned int* local_counter,
    unsigned long long buf_stride,
    unsigned int elems,
    unsigned int rank
) {
    unsigned int* my_flag = (unsigned int*)(slab + (rank == 0u ? 128u : 192u));
    const unsigned int* peer_flag = (const unsigned int*)(slab + (rank == 0u ? 192u : 128u));
    unsigned int* err_flag = (unsigned int*)(slab + 384u);
    unsigned int* err_obs = (unsigned int*)(slab + 448u);

    __shared__ unsigned int s_seq;
    __shared__ unsigned int s_abort;
    if (threadIdx.x == 0u) {
        unsigned int seq = (*local_counter) + 1u;
        *local_counter = seq;
        s_seq = seq;
        s_abort = 0u;
    }
    __syncthreads();

    unsigned long long slot = (unsigned long long)(s_seq & 1u);
    unsigned char* my_buf = slab + 512ull + (((unsigned long long)rank * 2ull + slot) * buf_stride);
    const unsigned char* peer_buf =
        slab + 512ull + (((unsigned long long)(1u - rank) * 2ull + slot) * buf_stride);

    tp2_copy_to_slab((const unsigned char*)src, my_buf, elems << 2);
    __syncthreads();

    if (threadIdx.x == 0u) {
        __threadfence_system();
        st_release_sys_u32(my_flag, s_seq);
        s_abort = tp2_wait_u32(peer_flag, s_seq, err_flag, err_obs, rank, 2u) ? 0u : 1u;
    }
    __syncthreads();
    if (s_abort != 0u) {
        return;
    }

    const float* peer_f32 = (const float*)peer_buf;
    if (((((unsigned long long)src) | ((unsigned long long)dst)) & 15ull) == 0ull) {
        unsigned int nvec = elems >> 2;
        const uint4* src4 = (const uint4*)src;
        const uint4* peer4 = (const uint4*)peer_buf;
        uint4* dst4 = (uint4*)dst;
        for (unsigned int i = threadIdx.x; i < nvec; i += blockDim.x) {
            uint4 a = src4[i];
            uint4 b = ld_global_cv_u4(peer4 + i);
            uint4 out;
            out.x = __float_as_uint(tp2_ordered_add(__uint_as_float(a.x), __uint_as_float(b.x), rank));
            out.y = __float_as_uint(tp2_ordered_add(__uint_as_float(a.y), __uint_as_float(b.y), rank));
            out.z = __float_as_uint(tp2_ordered_add(__uint_as_float(a.z), __uint_as_float(b.z), rank));
            out.w = __float_as_uint(tp2_ordered_add(__uint_as_float(a.w), __uint_as_float(b.w), rank));
            dst4[i] = out;
        }
        for (unsigned int i = (nvec << 2) + threadIdx.x; i < elems; i += blockDim.x) {
            dst[i] = tp2_ordered_add(src[i], ld_global_cv_f32(peer_f32 + i), rank);
        }
    } else {
        for (unsigned int i = threadIdx.x; i < elems; i += blockDim.x) {
            dst[i] = tp2_ordered_add(src[i], ld_global_cv_f32(peer_f32 + i), rank);
        }
    }
}

extern "C" __global__ void tp2_broadcast_bytes(
    const unsigned char* src,
    unsigned char* dst,
    unsigned char* slab,
    unsigned int* local_counter,
    unsigned long long buf_stride,
    unsigned int nbytes,
    unsigned int rank
) {
    unsigned int* my_flag = (unsigned int*)(slab + (rank == 0u ? 128u : 192u));
    const unsigned int* peer_flag = (const unsigned int*)(slab + (rank == 0u ? 192u : 128u));
    unsigned int* err_flag = (unsigned int*)(slab + 384u);
    unsigned int* err_obs = (unsigned int*)(slab + 448u);

    __shared__ unsigned int s_seq;
    __shared__ unsigned int s_abort;
    if (threadIdx.x == 0u) {
        unsigned int seq = (*local_counter) + 1u;
        *local_counter = seq;
        s_seq = seq;
        s_abort = 0u;
    }
    __syncthreads();

    unsigned long long slot = (unsigned long long)(s_seq & 1u);
    unsigned char* buf0 = slab + 512ull + (slot * buf_stride);

    if (rank == 0u) {
        tp2_copy_to_slab(src, buf0, nbytes);
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence_system();
            st_release_sys_u32(my_flag, s_seq);
            tp2_wait_u32(peer_flag, s_seq, err_flag, err_obs, rank, 4u);
        }
    } else {
        if (threadIdx.x == 0u) {
            st_release_sys_u32(my_flag, s_seq);
            s_abort = tp2_wait_u32(peer_flag, s_seq, err_flag, err_obs, rank, 4u) ? 0u : 1u;
        }
        __syncthreads();
        if (s_abort != 0u) {
            return;
        }
        if ((((unsigned long long)dst) & 15ull) == 0ull) {
            unsigned int nvec = nbytes >> 4;
            const uint4* s4 = (const uint4*)buf0;
            uint4* d4 = (uint4*)dst;
            for (unsigned int i = threadIdx.x; i < nvec; i += blockDim.x) {
                d4[i] = ld_global_cv_u4(s4 + i);
            }
            for (unsigned int i = (nvec << 4) + threadIdx.x; i < nbytes; i += blockDim.x) {
                dst[i] = ld_global_cv_u8(buf0 + i);
            }
        } else {
            for (unsigned int i = threadIdx.x; i < nbytes; i += blockDim.x) {
                dst[i] = ld_global_cv_u8(buf0 + i);
            }
        }
    }
}
