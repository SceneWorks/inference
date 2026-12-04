// Block-draft CUDA kernels (SW-7353 AC1), runtime-compiled via nvrtc (`nvrtc.rs`).
//
// Builtins only, no headers, zero per-thread local memory (all arrays indexed by compile-time
// constants with `#pragma unroll`; top-k keeps candidate registers per lane across warp shuffles).
//
// Entry points:
// * `topk_partial_{f32,bf16}` + `topk_merge_f32`: fused warp/block split-K top-k (`1 <= k <= 64`)
//   over `[n, width]` returning strictly ascending token IDs (`[n, k]` u32) and corresponding f32
//   values (`[n, k]` f32). Equal finite scores break ties toward the lower token index; NaNs rank
//   below every non-NaN value and break ties toward the lower token index.
// * `dynamic_conv2_{f32,bf16}`: fused 2-tap grouped causal dynamic convolution in f32 accumulation
//   over `hidden: [B, T, H]`, `base: [2, H]`, `dyn_w: [B, T, stages, 2, G]`.
// * `greedy_chain_f32`: on-device greedy linear walk (`cand: [n, k] u32`, `table: [n, k, k] f32` ->
//   `out: [1, n] u32`) starting at sender column 0, picking highest score (lowest column on tie).
// * `write_ring_rows_at_{u16,u32}`: modular write into `[outer, cap, inner]` ring using device
//   `total_appended = state[0]` before the append (`(total + r) % cap`).
// * `dflash_block_attn_{partial,combine}_{f32,bf16}`: chunked deterministic attention over the
//   static ring context `[B, Hkv, cap, D]` and the block `[B, Hkv, T, D]`, reading `state[0]`
//   (`total_appended`) from device memory so CUDA graph captures replay cleanly across steps.

typedef unsigned short bf16_t;

#define BLOCK_DRAFT_TOPK_MAX 64
#define TOPK_WARPS 4
#define TOPK_THREADS (TOPK_WARPS * 32)
#define TOPK_COLS_PER_BLOCK 4096

#define DFLASH_ATTN_CHUNK 64
#define DFLASH_ATTN_THREADS 256
#define DFLASH_ATTN_WARPS (DFLASH_ATTN_THREADS / 32)
#define DFLASH_ATTN_MAX_GROUP_TILE 8
#define DFLASH_ATTN_KEY_UNROLL 8
#define DFLASH_ATTN_VALUE_UNROLL 16
#define DFLASH_ATTN_MAX_HEAD_DIM 1024
#define DFLASH_ATTN_COMBINE_DIMS (DFLASH_ATTN_MAX_HEAD_DIM / DFLASH_ATTN_THREADS)
#define DFLASH_ATTN_COMBINE_TILE 256
#define DFLASH_ATTN_COMBINE_UNROLL 8

__device__ __forceinline__ float bf16_to_f32(bf16_t h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (bf16_t)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    return (bf16_t)((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float load_val(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float load_val(const bf16_t* p, size_t i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ void store_val(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store_val(bf16_t* p, size_t i, float v) { p[i] = f32_to_bf16(v); }

__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ float qnan_f32() { return __int_as_float(0x7fc00000); }
__device__ __forceinline__ bool is_nan_f32(float f) {
    return (__float_as_uint(f) & 0x7fffffffu) > 0x7f800000u;
}

// ---------------------------------------------------------------------------------------------
// Warp bitonic top-k (`1 <= k <= 64`, strictly ascending token IDs on output)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ bool score_better(float va, unsigned int ia, float vb, unsigned int ib) {
    if (ib == 0xffffffffu) return ia != 0xffffffffu;
    if (ia == 0xffffffffu) return false;
    bool na = is_nan_f32(va);
    bool nb = is_nan_f32(vb);
    if (na != nb) return !na;
    if (!na && va != vb) return va > vb;
    return ia < ib;
}

__device__ __forceinline__ void warp_sort32(float& v, unsigned int& id, bool asc_whole,
                                            bool by_id) {
    const unsigned int lane = (unsigned int)threadIdx.x & 31u;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool reverse =
            (size == 32) ? asc_whole : (((lane & (unsigned int)size) != 0) ^ asc_whole);
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, stride);
            const unsigned int oi = __shfl_xor_sync(0xffffffffu, id, stride);
            const bool is_lo = (lane & (unsigned int)stride) == 0;
            const bool keep_better = is_lo ^ reverse;
            const bool take_other =
                by_id ? (keep_better ? (oi < id) : (id < oi))
                      : (keep_better ? score_better(ov, oi, v, id) : score_better(v, id, ov, oi));
            if (take_other) {
                v = ov;
                id = oi;
            }
        }
    }
}

__device__ __forceinline__ void warp_merge32(float& v, unsigned int& id, bool reverse,
                                             bool by_id) {
    const unsigned int lane = (unsigned int)threadIdx.x & 31u;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, stride);
        const unsigned int oi = __shfl_xor_sync(0xffffffffu, id, stride);
        const bool is_lo = (lane & (unsigned int)stride) == 0;
        const bool keep_better = is_lo ^ reverse;
        const bool take_other =
            by_id ? (keep_better ? (oi < id) : (id < oi))
                  : (keep_better ? score_better(ov, oi, v, id) : score_better(v, id, ov, oi));
        if (take_other) {
            v = ov;
            id = oi;
        }
    }
}

__device__ __forceinline__ void warp_push32(float& kv, unsigned int& ki, float cv, unsigned int ci,
                                            int k) {
    const float tv = __shfl_sync(0xffffffffu, kv, k - 1);
    const unsigned int ti = __shfl_sync(0xffffffffu, ki, k - 1);
    const bool pass = score_better(cv, ci, tv, ti);
    if (!__any_sync(0xffffffffu, pass)) return;
    if (!pass) {
        cv = qnan_f32();
        ci = 0xffffffffu;
    }
    warp_sort32(cv, ci, true, false);
    if (score_better(cv, ci, kv, ki)) {
        kv = cv;
        ki = ci;
    }
    warp_merge32(kv, ki, false, false);
}

__device__ __forceinline__ void warp_push64(float& hi_v, unsigned int& hi_i, float& lo_v,
                                            unsigned int& lo_i, float cv, unsigned int ci, int k) {
    const float tv = __shfl_sync(0xffffffffu, lo_v, k - 33);
    const unsigned int ti = __shfl_sync(0xffffffffu, lo_i, k - 33);
    const bool pass = score_better(cv, ci, tv, ti);
    if (!__any_sync(0xffffffffu, pass)) return;
    if (!pass) {
        cv = qnan_f32();
        ci = 0xffffffffu;
    }
    warp_sort32(cv, ci, true, false);
    if (score_better(cv, ci, lo_v, lo_i)) {
        lo_v = cv;
        lo_i = ci;
    }
    warp_merge32(lo_v, lo_i, false, false);
    const int rev = 31 - (int)((unsigned int)threadIdx.x & 31u);
    float fv = __shfl_sync(0xffffffffu, lo_v, rev);
    unsigned int fi = __shfl_sync(0xffffffffu, lo_i, rev);
    if (score_better(fv, fi, hi_v, hi_i)) {
        const float hv = hi_v;
        const unsigned int hi = hi_i;
        hi_v = fv;
        hi_i = fi;
        fv = hv;
        fi = hi;
    }
    warp_merge32(hi_v, hi_i, false, false);
    warp_merge32(fv, fi, false, false);
    lo_v = fv;
    lo_i = fi;
}

__device__ __forceinline__ void warp_finalize_asc32(float& kv, unsigned int& ki, int k,
                                                    unsigned int* out_ids, float* out_vals) {
    const int lane = (int)((unsigned int)threadIdx.x & 31u);
    if (lane >= k) {
        kv = qnan_f32();
        ki = 0xffffffffu;
    }
    warp_sort32(kv, ki, false, true);
    if (lane < k) {
        out_ids[lane] = ki;
        out_vals[lane] = kv;
    }
}

__device__ __forceinline__ void warp_finalize_asc64(float& hi_v, unsigned int& hi_i, float& lo_v,
                                                    unsigned int& lo_i, int k,
                                                    unsigned int* out_ids, float* out_vals) {
    const int lane = (int)((unsigned int)threadIdx.x & 31u);
    if (lane >= k - 32) {
        lo_v = qnan_f32();
        lo_i = 0xffffffffu;
    }
    warp_sort32(hi_v, hi_i, false, true);
    warp_sort32(lo_v, lo_i, false, true);
    const int rev = 31 - lane;
    float fv = __shfl_sync(0xffffffffu, lo_v, rev);
    unsigned int fi = __shfl_sync(0xffffffffu, lo_i, rev);
    if (fi < hi_i) {
        const float hv = hi_v;
        const unsigned int hi = hi_i;
        hi_v = fv;
        hi_i = fi;
        fv = hv;
        fi = hi;
    }
    warp_merge32(hi_v, hi_i, false, true);
    warp_merge32(fv, fi, false, true);
    out_ids[lane] = hi_i;
    out_vals[lane] = hi_v;
    if (lane < k - 32) {
        out_ids[32 + lane] = fi;
        out_vals[32 + lane] = fv;
    }
}

template <typename T>
__device__ void topk_partial_kernel(const T* logits, unsigned int* out_ids, float* out_vals,
                                    int width, int k, int chunks) {
    __shared__ float sh_v[TOPK_WARPS * BLOCK_DRAFT_TOPK_MAX];
    __shared__ unsigned int sh_i[TOPK_WARPS * BLOCK_DRAFT_TOPK_MAX];

    const int row = blockIdx.y;
    const int chunk = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = chunk * TOPK_COLS_PER_BLOCK;
    const int col1 = col0 + TOPK_COLS_PER_BLOCK < width ? col0 + TOPK_COLS_PER_BLOCK : width;
    const T* row_ptr = logits + (size_t)row * (size_t)width;

    if (k <= 32) {
        float kv = qnan_f32();
        unsigned int ki = 0xffffffffu;
        for (int base = col0 + warp * 32; base < col1; base += TOPK_THREADS) {
            const int c = base + lane;
            const float cv = c < col1 ? load_val(row_ptr, (size_t)c) : qnan_f32();
            const unsigned int ci = c < col1 ? (unsigned int)c : 0xffffffffu;
            warp_push32(kv, ki, cv, ci, k);
        }
        sh_v[warp * 32 + lane] = kv;
        sh_i[warp * 32 + lane] = ki;
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int w = 1; w < TOPK_WARPS; ++w) {
                warp_push32(kv, ki, sh_v[w * 32 + lane], sh_i[w * 32 + lane], k);
            }
            const size_t dst = chunks == 1 ? (size_t)row * (size_t)k
                                           : ((size_t)row * (size_t)chunks + (size_t)chunk) * (size_t)k;
            if (chunks == 1) {
                warp_finalize_asc32(kv, ki, k, out_ids + dst, out_vals + dst);
            } else if (lane < k) {
                out_ids[dst + lane] = ki;
                out_vals[dst + lane] = kv;
            }
        }
    } else {
        float hi_v = qnan_f32();
        unsigned int hi_i = 0xffffffffu;
        float lo_v = qnan_f32();
        unsigned int lo_i = 0xffffffffu;
        for (int base = col0 + warp * 32; base < col1; base += TOPK_THREADS) {
            const int c = base + lane;
            const float cv = c < col1 ? load_val(row_ptr, (size_t)c) : qnan_f32();
            const unsigned int ci = c < col1 ? (unsigned int)c : 0xffffffffu;
            warp_push64(hi_v, hi_i, lo_v, lo_i, cv, ci, k);
        }
        sh_v[warp * 64 + lane] = hi_v;
        sh_i[warp * 64 + lane] = hi_i;
        sh_v[warp * 64 + 32 + lane] = lo_v;
        sh_i[warp * 64 + 32 + lane] = lo_i;
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int w = 1; w < TOPK_WARPS; ++w) {
                warp_push64(hi_v, hi_i, lo_v, lo_i, sh_v[w * 64 + lane], sh_i[w * 64 + lane], k);
                warp_push64(hi_v, hi_i, lo_v, lo_i, sh_v[w * 64 + 32 + lane],
                            sh_i[w * 64 + 32 + lane], k);
            }
            const size_t dst = chunks == 1 ? (size_t)row * (size_t)k
                                           : ((size_t)row * (size_t)chunks + (size_t)chunk) * (size_t)k;
            if (chunks == 1) {
                warp_finalize_asc64(hi_v, hi_i, lo_v, lo_i, k, out_ids + dst, out_vals + dst);
            } else {
                out_ids[dst + lane] = hi_i;
                out_vals[dst + lane] = hi_v;
                if (lane < k - 32) {
                    out_ids[dst + 32 + lane] = lo_i;
                    out_vals[dst + 32 + lane] = lo_v;
                }
            }
        }
    }
}

extern "C" __global__ void topk_partial_f32(const float* logits, unsigned int* out_ids,
                                            float* out_vals, int width, int k, int chunks) {
    topk_partial_kernel<float>(logits, out_ids, out_vals, width, k, chunks);
}

extern "C" __global__ void topk_partial_bf16(const bf16_t* logits, unsigned int* out_ids,
                                             float* out_vals, int width, int k, int chunks) {
    topk_partial_kernel<bf16_t>(logits, out_ids, out_vals, width, k, chunks);
}

extern "C" __global__ void topk_merge_f32(const unsigned int* part_ids, const float* part_vals,
                                          unsigned int* out_ids, float* out_vals, int total,
                                          int k) {
    __shared__ float sh_v[TOPK_WARPS * BLOCK_DRAFT_TOPK_MAX];
    __shared__ unsigned int sh_i[TOPK_WARPS * BLOCK_DRAFT_TOPK_MAX];

    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t src = (size_t)row * (size_t)total;
    const size_t dst = (size_t)row * (size_t)k;

    if (k <= 32) {
        float kv = qnan_f32();
        unsigned int ki = 0xffffffffu;
        for (int base = warp * 32; base < total; base += TOPK_THREADS) {
            const int idx = base + lane;
            const float cv = idx < total ? part_vals[src + (size_t)idx] : qnan_f32();
            const unsigned int ci = idx < total ? part_ids[src + (size_t)idx] : 0xffffffffu;
            warp_push32(kv, ki, cv, ci, k);
        }
        sh_v[warp * 32 + lane] = kv;
        sh_i[warp * 32 + lane] = ki;
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int w = 1; w < TOPK_WARPS; ++w) {
                warp_push32(kv, ki, sh_v[w * 32 + lane], sh_i[w * 32 + lane], k);
            }
            warp_finalize_asc32(kv, ki, k, out_ids + dst, out_vals + dst);
        }
    } else {
        float hi_v = qnan_f32();
        unsigned int hi_i = 0xffffffffu;
        float lo_v = qnan_f32();
        unsigned int lo_i = 0xffffffffu;
        for (int base = warp * 32; base < total; base += TOPK_THREADS) {
            const int idx = base + lane;
            const float cv = idx < total ? part_vals[src + (size_t)idx] : qnan_f32();
            const unsigned int ci = idx < total ? part_ids[src + (size_t)idx] : 0xffffffffu;
            warp_push64(hi_v, hi_i, lo_v, lo_i, cv, ci, k);
        }
        sh_v[warp * 64 + lane] = hi_v;
        sh_i[warp * 64 + lane] = hi_i;
        sh_v[warp * 64 + 32 + lane] = lo_v;
        sh_i[warp * 64 + 32 + lane] = lo_i;
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int w = 1; w < TOPK_WARPS; ++w) {
                warp_push64(hi_v, hi_i, lo_v, lo_i, sh_v[w * 64 + lane], sh_i[w * 64 + lane], k);
                warp_push64(hi_v, hi_i, lo_v, lo_i, sh_v[w * 64 + 32 + lane],
                            sh_i[w * 64 + 32 + lane], k);
            }
            warp_finalize_asc64(hi_v, hi_i, lo_v, lo_i, k, out_ids + dst, out_vals + dst);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fused 2-tap grouped causal dynamic convolution (accumulates in f32, casts on write)
// hidden: [B, T, H], base: [2, H], dyn_w: [B, T, stages, 2, G], out: [B, T, H]
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ void dynamic_conv2_kernel(const T* hidden, const T* base, const T* dyn_w, T* out,
                                     int bsz, int seq_len, int hidden_size, int groups,
                                     int group_size, int stages, int stage) {
    const size_t total = (size_t)bsz * (size_t)seq_len * (size_t)hidden_size;
    const size_t stride_dyn_t = (size_t)stages * 2 * (size_t)groups;
    const size_t stride_dyn_stage = (size_t)stage * 2 * (size_t)groups;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (size_t)gridDim.x * blockDim.x) {
        const int c = (int)(e % (size_t)hidden_size);
        const size_t bt = e / (size_t)hidden_size;
        const int t = (int)(bt % (size_t)seq_len);
        const int g = c / group_size;
        const size_t d_base = bt * stride_dyn_t + stride_dyn_stage;
        const float w0 =
            load_val(base, (size_t)c) + load_val(dyn_w, d_base + (size_t)g);
        float acc = w0 * load_val(hidden, e);
        if (t > 0) {
            const float w1 = load_val(base, (size_t)hidden_size + (size_t)c) +
                             load_val(dyn_w, d_base + (size_t)groups + (size_t)g);
            acc = fmaf(w1, load_val(hidden, e - (size_t)hidden_size), acc);
        }
        store_val(out, e, acc);
    }
}

extern "C" __global__ void dynamic_conv2_f32(const float* hidden, const float* base,
                                             const float* dyn_w, float* out, int bsz, int seq_len,
                                             int hidden_size, int groups, int group_size,
                                             int stages, int stage) {
    dynamic_conv2_kernel<float>(hidden, base, dyn_w, out, bsz, seq_len, hidden_size, groups,
                                group_size, stages, stage);
}

extern "C" __global__ void dynamic_conv2_bf16(const bf16_t* hidden, const bf16_t* base,
                                              const bf16_t* dyn_w, bf16_t* out, int bsz,
                                              int seq_len, int hidden_size, int groups,
                                              int group_size, int stages, int stage) {
    dynamic_conv2_kernel<bf16_t>(hidden, base, dyn_w, out, bsz, seq_len, hidden_size, groups,
                                 group_size, stages, stage);
}

// ---------------------------------------------------------------------------------------------
// On-device greedy chain walk: 1 warp walks n rows sequentially, lowest column wins ties.
// cand: [n, k] u32, table: [n, k, k] f32, out_ids: [1, n] u32. `1 <= k <= 64`.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void greedy_chain_f32(const unsigned int* cand, const float* table,
                                            unsigned int* out_ids, int n, int k) {
    const int lane = threadIdx.x & 31;
    int sender = 0;
    for (int row = 0; row < n; ++row) {
        const float* scores = table + ((size_t)row * (size_t)k + (size_t)sender) * (size_t)k;
        float best_v = lane < k ? scores[lane] : qnan_f32();
        unsigned int best_col = lane < k ? (unsigned int)lane : 0xffffffffu;
        if (k > 32 && lane + 32 < k) {
            const float v2 = scores[lane + 32];
            const unsigned int c2 = (unsigned int)(lane + 32);
            if (score_better(v2, c2, best_v, best_col)) {
                best_v = v2;
                best_col = c2;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const unsigned int oc = __shfl_xor_sync(0xffffffffu, best_col, off);
            if (score_better(ov, oc, best_v, best_col)) {
                best_v = ov;
                best_col = oc;
            }
        }
        const unsigned int chosen = __shfl_sync(0xffffffffu, best_col, 0);
        if (lane == 0) {
            out_ids[row] = cand[(size_t)row * (size_t)k + (size_t)chosen];
        }
        sender = (int)chosen;
    }
}

// ---------------------------------------------------------------------------------------------
// Ring write + chunked DFlash block attention over a static circular ring context.
// state[0] = total rows appended into the ring BEFORE the operation.
// ---------------------------------------------------------------------------------------------
template <typename E>
__device__ void write_ring_rows_at(E* dst, const E* src, const unsigned int* state, size_t outer,
                                   size_t rows, size_t inner, size_t cap) {
    const size_t n = outer * rows * inner;
    const size_t at = state[0];
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < n;
         e += (size_t)gridDim.x * blockDim.x) {
        const size_t o = e / (rows * inner);
        const size_t r = (e / inner) % rows;
        const size_t x = e % inner;
        const size_t row = (at + r) % cap;
        dst[(o * cap + row) * inner + x] = src[e];
    }
}

extern "C" __global__ void write_ring_rows_at_u16(unsigned short* dst, const unsigned short* src,
                                                  const unsigned int* state, size_t outer,
                                                  size_t rows, size_t inner, size_t cap) {
    write_ring_rows_at<unsigned short>(dst, src, state, outer, rows, inner, cap);
}

extern "C" __global__ void write_ring_rows_at_u32(unsigned int* dst, const unsigned int* src,
                                                  const unsigned int* state, size_t outer,
                                                  size_t rows, size_t inner, size_t cap) {
    write_ring_rows_at<unsigned int>(dst, src, state, outer, rows, inner, cap);
}

template <typename T> struct DFlashVecWidth;
template <> struct DFlashVecWidth<float> { static const int W = 4; };
template <> struct DFlashVecWidth<bf16_t> { static const int W = 8; };

__device__ __forceinline__ void df_load_key_vec(const float* row, int d0, int n, bool vec,
                                                float* o) {
    if (d0 >= n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = 0.0f;
    } else if (vec) {
        const float4 x = *(const float4*)(row + d0);
        o[0] = x.x;
        o[1] = x.y;
        o[2] = x.z;
        o[3] = x.w;
    } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = d0 + e < n ? row[d0 + e] : 0.0f;
    }
}

__device__ __forceinline__ void df_load_key_vec(const bf16_t* row, int d0, int n, bool vec,
                                                float* o) {
    if (d0 >= n) {
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = 0.0f;
    } else if (vec) {
        const uint4 x = *(const uint4*)(row + d0);
        o[0] = __uint_as_float(x.x << 16);
        o[1] = __uint_as_float(x.x & 0xffff0000u);
        o[2] = __uint_as_float(x.y << 16);
        o[3] = __uint_as_float(x.y & 0xffff0000u);
        o[4] = __uint_as_float(x.z << 16);
        o[5] = __uint_as_float(x.z & 0xffff0000u);
        o[6] = __uint_as_float(x.w << 16);
        o[7] = __uint_as_float(x.w & 0xffff0000u);
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = d0 + e < n ? bf16_to_f32(row[d0 + e]) : 0.0f;
    }
}

__device__ __forceinline__ void df_load_pair(const float* row, int d, int n, bool vec, float* o) {
    if (vec) {
        const float2 x = *(const float2*)(row + d);
        o[0] = x.x;
        o[1] = x.y;
    } else {
        o[0] = row[d];
        o[1] = d + 1 < n ? row[d + 1] : 0.0f;
    }
}

__device__ __forceinline__ void df_load_pair(const bf16_t* row, int d, int n, bool vec, float* o) {
    if (vec) {
        const unsigned int x = *(const unsigned int*)(row + d);
        o[0] = __uint_as_float(x << 16);
        o[1] = __uint_as_float(x & 0xffff0000u);
    } else {
        o[0] = bf16_to_f32(row[d]);
        o[1] = d + 1 < n ? bf16_to_f32(row[d + 1]) : 0.0f;
    }
}

__device__ __forceinline__ int df_value_slices(int dv) {
    const int pairs = (dv + 1) / 2;
    return pairs >= DFLASH_ATTN_THREADS ? 1 : DFLASH_ATTN_THREADS / pairs;
}

__device__ __forceinline__ float df_block_tree(float* red, float v, bool is_max) {
    const int tid = threadIdx.x;
    red[tid] = v;
    for (int s = DFLASH_ATTN_THREADS / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            const float a = red[tid];
            const float b = red[tid + s];
            red[tid] = is_max ? fmaxf(a, b) : __fadd_rn(a, b);
        }
    }
    __syncthreads();
    const float out = red[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void dflash_ring_params(unsigned int total, int cap, int* filled,
                                                   int* oldest) {
    if (cap <= 0) {
        *filled = 0;
        *oldest = 0;
    } else if (total <= (unsigned int)cap) {
        *filled = (int)total;
        *oldest = 0;
    } else {
        *filled = cap;
        *oldest = (int)(total % (unsigned int)cap);
    }
}

__device__ __forceinline__ void dflash_visible_range(int filled, int oldest_unused, int i,
                                                     int blk_len, int window, int causal, int* lo,
                                                     int* hi) {
    (void)oldest_unused;
    const int pos = filled + i;
    const int h = causal ? (pos + 1) : (filled + blk_len);
    int l = 0;
    if (window > 0 && pos + 1 > window) l = pos + 1 - window;
    *lo = l;
    *hi = h;
}

template <typename T>
__device__ __forceinline__ const T* dflash_row_ptr(const T* ctx_base, const T* blk_base, int u,
                                                   int filled, int oldest, int cap, int dim) {
    if (u < filled) {
        const int idx = oldest + u >= cap ? (oldest + u - cap) : (oldest + u);
        return ctx_base + (size_t)idx * (size_t)dim;
    }
    return blk_base + (size_t)(u - filled) * (size_t)dim;
}

template <typename T>
__device__ void dflash_block_attn_partial(const T* q, const T* ctx_k, const T* ctx_v,
                                          const T* blk_k, const T* blk_v, const unsigned int* state,
                                          float* ws, int heads, int kv_heads, int blk_len, int cap,
                                          int dk, int dv, float scale, int window, int causal,
                                          int n_chunks, int tile) {
    extern __shared__ float smem[];
    const int slices = df_value_slices(dv);
    const int region = tile * (dk > slices * dv ? dk : slices * dv);
    float* q_s = smem;
    float* vred = smem;
    float* s_s = smem + region;

    const int groups = heads / kv_heads;
    const int n_tiles = (groups + tile - 1) / tile;
    const int c = blockIdx.x;
    const int kvh = blockIdx.y / n_tiles;
    const int g0 = (blockIdx.y % n_tiles) * tile;
    const int gn = groups - g0 < tile ? groups - g0 : tile;
    const int h0 = kvh * groups + g0;
    const int bm = blockIdx.z;
    const int b = bm / blk_len;
    const int i = bm % blk_len;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    int filled, oldest;
    dflash_ring_params(state[0], cap, &filled, &oldest);
    int lo, hi;
    dflash_visible_range(filled, oldest, i, blk_len, window, causal, &lo, &hi);

    const int k0 = c * DFLASH_ATTN_CHUNK;
    int k1 = k0 + DFLASH_ATTN_CHUNK;
    if (k1 > hi) k1 = hi;
    const int ks = k0 > lo ? k0 : lo;
    if (ks >= k1) return;
    const int a0 = ks - k0;
    const int a1 = k1 - k0;

    for (int e = tid; e < gn * dk; e += DFLASH_ATTN_THREADS) {
        const int g = e / dk;
        const int d = e - g * dk;
        q_s[g * dk + d] =
            load_val(q + (((size_t)b * heads + h0 + g) * blk_len + i) * (size_t)dk, d);
    }
    __syncthreads();

    const T* ctx_kb = ctx_k + ((size_t)b * kv_heads + kvh) * (size_t)cap * dk;
    const T* ctx_vb = ctx_v + ((size_t)b * kv_heads + kvh) * (size_t)cap * dv;
    const T* blk_kb = blk_k + ((size_t)b * kv_heads + kvh) * (size_t)blk_len * dk;
    const T* blk_vb = blk_v + ((size_t)b * kv_heads + kvh) * (size_t)blk_len * dv;

    const int W = DFlashVecWidth<T>::W;
    const int seg = 32 * W;
    const bool kvec = (dk % W) == 0 && (cap == 0 || (((size_t)ctx_k) & 15) == 0) &&
                      (((size_t)blk_k) & 15) == 0;
    for (int t0 = a0 + warp; t0 < a1; t0 += DFLASH_ATTN_WARPS * DFLASH_ATTN_KEY_UNROLL) {
        float acc[DFLASH_ATTN_KEY_UNROLL][DFLASH_ATTN_MAX_GROUP_TILE];
#pragma unroll
        for (int u = 0; u < DFLASH_ATTN_KEY_UNROLL; ++u) {
#pragma unroll
            for (int g = 0; g < DFLASH_ATTN_MAX_GROUP_TILE; ++g) acc[u][g] = 0.0f;
        }
        for (int d0 = lane * W; d0 < dk; d0 += seg) {
            float kv[DFLASH_ATTN_KEY_UNROLL][DFlashVecWidth<T>::W];
#pragma unroll
            for (int u = 0; u < DFLASH_ATTN_KEY_UNROLL; ++u) {
                const int t = t0 + u * DFLASH_ATTN_WARPS;
                const int logical_u = t < a1 ? (k0 + t) : (k0 + a0);
                const T* row = dflash_row_ptr(ctx_kb, blk_kb, logical_u, filled, oldest, cap, dk);
                df_load_key_vec(row, t < a1 ? d0 : dk, dk, kvec, kv[u]);
            }
#pragma unroll
            for (int g = 0; g < DFLASH_ATTN_MAX_GROUP_TILE; ++g) {
                if (g < gn) {
                    float qv[DFlashVecWidth<T>::W];
#pragma unroll
                    for (int e = 0; e < W; ++e) qv[e] = d0 + e < dk ? q_s[g * dk + d0 + e] : 0.0f;
#pragma unroll
                    for (int u = 0; u < DFLASH_ATTN_KEY_UNROLL; ++u) {
#pragma unroll
                        for (int e = 0; e < W; ++e) {
                            if (d0 + e < dk) acc[u][g] = fmaf(qv[e], kv[u][e], acc[u][g]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < DFLASH_ATTN_KEY_UNROLL; ++u) {
            const int t = t0 + u * DFLASH_ATTN_WARPS;
            if (t < a1) {
#pragma unroll
                for (int g = 0; g < DFLASH_ATTN_MAX_GROUP_TILE; ++g) {
                    if (g < gn) {
                        float a = acc[u][g];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, off));
                        }
                        if (lane == 0) {
                            s_s[g * DFLASH_ATTN_CHUNK + t] = a * scale;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int g = warp; g < gn; g += DFLASH_ATTN_WARPS) {
        float* sg = s_s + g * DFLASH_ATTN_CHUNK;
        float m = neg_inf();
        for (int t = a0 + lane; t < a1; t += 32) m = fmaxf(m, sg[t]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        m = __shfl_sync(0xffffffffu, m, 0);
        float sum = 0.0f;
        for (int t = a0 + lane; t < a1; t += 32) {
            const float p = expf(sg[t] - m);
            sg[t] = p;
            sum = __fadd_rn(sum, p);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
        }
        if (lane == 0) {
            float* w = ws + (((size_t)bm * heads + h0 + g) * n_chunks + c) * (size_t)(2 + dv);
            w[0] = m;
            w[1] = sum;
        }
    }
    __syncthreads();

    const int pairs = (dv + 1) / 2;
    const int sl = tid / pairs;
    const bool vvec = (dv % 2) == 0 && (cap == 0 || (((size_t)ctx_v) & (2 * sizeof(T) - 1)) == 0) &&
                      (((size_t)blk_v) & (2 * sizeof(T) - 1)) == 0;
    if (sl < slices) {
        int j0 = sl * DFLASH_ATTN_CHUNK / slices;
        int j1 = (sl + 1) * DFLASH_ATTN_CHUNK / slices;
        if (j0 < a0) j0 = a0;
        if (j1 > a1) j1 = a1;
        for (int p = tid - sl * pairs; p < pairs; p += DFLASH_ATTN_THREADS) {
            const int d = 2 * p;
            float acc[DFLASH_ATTN_MAX_GROUP_TILE][2];
#pragma unroll
            for (int g = 0; g < DFLASH_ATTN_MAX_GROUP_TILE; ++g) {
                acc[g][0] = 0.0f;
                acc[g][1] = 0.0f;
            }
            for (int t0 = j0; t0 < j1; t0 += DFLASH_ATTN_VALUE_UNROLL) {
                float vv[DFLASH_ATTN_VALUE_UNROLL][2];
#pragma unroll
                for (int u = 0; u < DFLASH_ATTN_VALUE_UNROLL; ++u) {
                    const int t = t0 + u < j1 ? t0 + u : j0;
                    const T* row = dflash_row_ptr(ctx_vb, blk_vb, k0 + t, filled, oldest, cap, dv);
                    df_load_pair(row, d, dv, vvec, vv[u]);
                }
#pragma unroll
                for (int u = 0; u < DFLASH_ATTN_VALUE_UNROLL; ++u) {
                    if (t0 + u < j1) {
#pragma unroll
                        for (int g = 0; g < DFLASH_ATTN_MAX_GROUP_TILE; ++g) {
                            if (g < gn) {
                                const float pw = s_s[g * DFLASH_ATTN_CHUNK + t0 + u];
                                acc[g][0] = fmaf(pw, vv[u][0], acc[g][0]);
                                acc[g][1] = fmaf(pw, vv[u][1], acc[g][1]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < DFLASH_ATTN_MAX_GROUP_TILE; ++g) {
                if (g < gn) {
                    float* r = vred + ((size_t)sl * tile + g) * dv;
                    r[d] = acc[g][0];
                    if (d + 1 < dv) r[d + 1] = acc[g][1];
                }
            }
        }
    }
    __syncthreads();

    for (int e = tid; e < gn * dv; e += DFLASH_ATTN_THREADS) {
        const int g = e / dv;
        const int d = e - g * dv;
        float a = vred[(size_t)g * dv + d];
        for (int r = 1; r < slices; ++r) a = __fadd_rn(a, vred[((size_t)r * tile + g) * dv + d]);
        ws[(((size_t)bm * heads + h0 + g) * n_chunks + c) * (size_t)(2 + dv) + 2 + d] = a;
    }
}

template <typename T>
__device__ void dflash_block_attn_combine(const float* ws, const unsigned int* state, T* out,
                                          int heads, int blk_len, int cap, int dv, int window,
                                          int causal, int n_chunks) {
    __shared__ float e_s[DFLASH_ATTN_COMBINE_TILE];
    __shared__ float l_s[DFLASH_ATTN_COMBINE_TILE];
    __shared__ float red[DFLASH_ATTN_THREADS];
    const int h = blockIdx.x;
    const int bm = blockIdx.y;
    const int i = bm % blk_len;
    const int tid = threadIdx.x;

    int filled, oldest;
    dflash_ring_params(state[0], cap, &filled, &oldest);
    int lo, hi;
    dflash_visible_range(filled, oldest, i, blk_len, window, causal, &lo, &hi);
    const int c_lo = lo / DFLASH_ATTN_CHUNK;
    const int c_hi = (hi - 1) / DFLASH_ATTN_CHUNK;
    const size_t stride = (size_t)(2 + dv);
    const float* wbase = ws + ((size_t)bm * heads + h) * n_chunks * stride;

    float mx = neg_inf();
    for (int c = c_lo + tid; c <= c_hi; c += DFLASH_ATTN_THREADS) mx = fmaxf(mx, wbase[c * stride]);
    mx = df_block_tree(red, mx, true);

    float l = 0.0f;
    float a[DFLASH_ATTN_COMBINE_DIMS];
#pragma unroll
    for (int r = 0; r < DFLASH_ATTN_COMBINE_DIMS; ++r) a[r] = 0.0f;
    for (int t0 = c_lo; t0 <= c_hi; t0 += DFLASH_ATTN_COMBINE_TILE) {
        const int n = c_hi - t0 + 1 < DFLASH_ATTN_COMBINE_TILE ? c_hi - t0 + 1
                                                               : DFLASH_ATTN_COMBINE_TILE;
        for (int u = tid; u < n; u += DFLASH_ATTN_THREADS) {
            const float* w = wbase + (size_t)(t0 + u) * stride;
            e_s[u] = expf(w[0] - mx);
            l_s[u] = w[1];
        }
        __syncthreads();
        for (int u = 0; u < n; ++u) l = fmaf(l_s[u], e_s[u], l);
#pragma unroll
        for (int r = 0; r < DFLASH_ATTN_COMBINE_DIMS; ++r) {
            const int d = tid + r * DFLASH_ATTN_THREADS;
            if (d < dv) {
                const float* col = wbase + (size_t)t0 * stride + 2 + d;
                for (int u0 = 0; u0 < n; u0 += DFLASH_ATTN_COMBINE_UNROLL) {
                    float x[DFLASH_ATTN_COMBINE_UNROLL];
#pragma unroll
                    for (int u = 0; u < DFLASH_ATTN_COMBINE_UNROLL; ++u) {
                        x[u] = u0 + u < n ? col[(size_t)(u0 + u) * stride] : 0.0f;
                    }
#pragma unroll
                    for (int u = 0; u < DFLASH_ATTN_COMBINE_UNROLL; ++u) {
                        if (u0 + u < n) a[r] = fmaf(x[u], e_s[u0 + u], a[r]);
                    }
                }
            }
        }
        __syncthreads();
    }
    const int b = bm / blk_len;
    T* orow = out + (((size_t)b * heads + h) * blk_len + i) * (size_t)dv;
#pragma unroll
    for (int r = 0; r < DFLASH_ATTN_COMBINE_DIMS; ++r) {
        const int d = tid + r * DFLASH_ATTN_THREADS;
        if (d < dv) store_val(orow, d, a[r] / l);
    }
}

#define DFLASH_ATTN_ENTRY(SUFFIX, T)                                                              \
    extern "C" __global__ void dflash_block_attn_partial_##SUFFIX(                               \
        const T* q, const T* ctx_k, const T* ctx_v, const T* blk_k, const T* blk_v,              \
        const unsigned int* state, float* ws, int heads, int kv_heads, int blk_len, int cap,     \
        int dk, int dv, float scale, int window, int causal, int n_chunks, int tile) {           \
        dflash_block_attn_partial<T>(q, ctx_k, ctx_v, blk_k, blk_v, state, ws, heads, kv_heads,  \
                                     blk_len, cap, dk, dv, scale, window, causal, n_chunks,      \
                                     tile);                                                      \
    }                                                                                            \
    extern "C" __global__ void dflash_block_attn_combine_##SUFFIX(                               \
        const float* ws, const unsigned int* state, T* out, int heads, int blk_len, int cap,     \
        int dv, int window, int causal, int n_chunks) {                                          \
        dflash_block_attn_combine<T>(ws, state, out, heads, blk_len, cap, dv, window, causal,    \
                                     n_chunks);                                                  \
    }

DFLASH_ATTN_ENTRY(f32, float)
DFLASH_ATTN_ENTRY(bf16, bf16_t)
