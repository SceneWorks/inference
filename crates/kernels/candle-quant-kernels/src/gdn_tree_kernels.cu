// Provenance (SW-F391 / SW-7354): original CUDA kernels for single-dispatch Gated DeltaNet
// tree verification (causal tree conv+SiLU, topological tree recurrence with warp-private shared
// state table, and device-offset additive tree attention mask), bit-aligned to candle-quant-kernels'
// `gdn_prep.cu` and `gated_delta.cu`. Zero `.local` array allocations (all temporary indexing lives
// in registers or `__shared__` memory).

typedef unsigned short bf16_t;

#define GDN_TREE_WARP 32
#define GDN_TREE_MAX_CONV_K 16
#define GDN_TREE_MASK_NEG (-1e30f)

__device__ __forceinline__ float tree_bf16_to_f32(bf16_t h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ bf16_t tree_f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (bf16_t)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    return (bf16_t)((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float tree_rb(float f) {
    return tree_bf16_to_f32(tree_f32_to_bf16(f));
}

__device__ __forceinline__ float tree_ex2_approx(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float tree_div_approx(float a, float b) {
    float r;
    asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float tree_hexp_bf16(float x) {
    const float log2e_up = __uint_as_float(0x3FB8AA3Cu);
    return tree_rb(tree_ex2_approx(__fmul_rn(x, log2e_up)));
}

__device__ __forceinline__ float tree_hdiv_bf16(float a, float d) {
    const float two_126 = __uint_as_float(0x7E800000u);
    bool big = fabsf(d) >= two_126;
    if (big) d = __fmul_rn(d, 0.25f);
    float r = tree_div_approx(a, d);
    if (big) r = __fmaf_rn(r, 0.25f, -0.0f);
    return tree_rb(r);
}

__device__ __forceinline__ float tree_silu_bf16(float x) {
    float d = tree_rb(__fadd_rn(1.0f, tree_hexp_bf16(-x)));
    return tree_hdiv_bf16(x, d);
}

// Compute the K conv-input indices into `cat = [state(K-1) ; x(R)]` for tree row `r` once per
// threadblock into shared memory (all 256 channel threads reuse them with zero `.local` spills).
__device__ __forceinline__ void tree_load_conv_window(
    const unsigned int* __restrict__ parents, int r, int K, int* s_win) {
    if (threadIdx.x == 0) {
        int cur = r;
        int pre = K - 2;
        for (int j = K - 1; j >= 0; --j) {
            if (cur >= 0) {
                s_win[j] = (K - 1) + cur;
                const unsigned int par = parents[cur];
                // Topological invariant: parent < cur (root has 0xffffffffu >= cur -> -1).
                cur = (par < (unsigned int)cur) ? (int)par : -1;
            } else {
                s_win[j] = pre >= 0 ? pre : 0;
                --pre;
            }
        }
    }
    __syncthreads();
}

// Grid: (ceil(C / 256), K - 1 + R, 1), block: (256, 1, 1).
// Writes `cat` `[1, K - 1 + R, C]` and `out` `[1, R, C]` bit-identical to `tree_depthwise_conv`.
extern "C" __global__ void gdn_tree_conv_silu_bf16(
    const bf16_t* __restrict__ state, const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w, const unsigned int* __restrict__ parents,
    bf16_t* __restrict__ cat, bf16_t* __restrict__ out, int R, int C, int K) {
    __shared__ int s_win[GDN_TREE_MAX_CONV_K];
    const int p = (int)blockIdx.y;
    const int L = R + K - 1;
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (p >= L || K <= 0 || K > GDN_TREE_MAX_CONV_K) {
        return;
    }
    if (p < K - 1) {
        if (c < C) {
            cat[(long long)p * C + c] = state[(long long)p * C + c];
        }
        return;
    }
    const int r = p - (K - 1);
    tree_load_conv_window(parents, r, K, s_win);
    if (c >= C) {
        return;
    }
    cat[(long long)p * C + c] = x[(long long)r * C + c];
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int q = s_win[j];
        const float v = tree_bf16_to_f32(
            q < K - 1 ? state[(long long)q * C + c] : x[(long long)(q - (K - 1)) * C + c]);
        const float term = tree_rb(__fmul_rn(v, tree_bf16_to_f32(w[(long long)c * K + j])));
        acc = j == 0 ? term : tree_rb(__fadd_rn(acc, term));
    }
    out[(long long)r * C + c] = tree_f32_to_bf16(tree_silu_bf16(acc));
}

extern "C" __global__ void gdn_tree_conv_silu_f32(
    const float* __restrict__ state, const float* __restrict__ x,
    const float* __restrict__ w, const unsigned int* __restrict__ parents,
    float* __restrict__ cat, float* __restrict__ out, int R, int C, int K) {
    __shared__ int s_win[GDN_TREE_MAX_CONV_K];
    const int p = (int)blockIdx.y;
    const int L = R + K - 1;
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (p >= L || K <= 0 || K > GDN_TREE_MAX_CONV_K) {
        return;
    }
    if (p < K - 1) {
        if (c < C) {
            cat[(long long)p * C + c] = state[(long long)p * C + c];
        }
        return;
    }
    const int r = p - (K - 1);
    tree_load_conv_window(parents, r, K, s_win);
    if (c >= C) {
        return;
    }
    cat[(long long)p * C + c] = x[(long long)r * C + c];
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int q = s_win[j];
        const float v = q < K - 1 ? state[(long long)q * C + c]
                                  : x[(long long)(q - (K - 1)) * C + c];
        const float term = __fmul_rn(v, w[(long long)c * K + j]);
        acc = j == 0 ? term : __fadd_rn(acc, term);
    }
    const float denom = __fadd_rn(1.0f, expf(-acc));
    float silu_val;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(silu_val) : "f"(acc), "f"(denom));
    out[(long long)r * C + c] = silu_val;
}

template <int PER_LANE>
__device__ __forceinline__ float gd_verify_tree_sum(float (&p)[PER_LANE]) {
#pragma unroll
    for (int m = PER_LANE / 2; m >= 1; m >>= 1) {
#pragma unroll
        for (int i = 0; i < m; ++i) {
            p[i] = __fadd_rn(p[i], p[i + m]);
        }
    }
    float x = p[0];
#pragma unroll
    for (int o = GDN_TREE_WARP / 2; o > 0; o >>= 1) {
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
    }
    return __shfl_sync(0xffffffffu, x, 0);
}

// Single-dispatch fused Gated DeltaNet tree recurrence (`B = 1`).
// One warp owns one `(hv, dv)` row of the state matrix, holding all intermediate row states
// `S[0..R]` inside dynamic shared memory `smem[warp_in_block * R * Dk]` so ZERO global `[R, Hv, Dv, Dk]`
// intermediate buffer is allocated or written.
template <int PER_LANE, int ROWS_PER_BLOCK>
__device__ void gdn_tree_recurrence_f32(
    const float* src, const unsigned int* __restrict__ src_index,
    unsigned long long src_slots, int has_state,
    const unsigned int* __restrict__ parents,
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ y,
    int R, int Hk, int Hv, int Dv) {
    extern __shared__ float smem[];
    constexpr int Dk = PER_LANE * GDN_TREE_WARP;
    const int warp_in_block = (int)(threadIdx.x / GDN_TREE_WARP);
    const int lane = (int)(threadIdx.x % GDN_TREE_WARP);
    const long long row = (long long)blockIdx.x * ROWS_PER_BLOCK + warp_in_block;
    const long long total_rows = (long long)Hv * Dv;
    if (row >= total_rows) {
        return;
    }
    const int dv = (int)(row % Dv);
    const int hv = (int)(row / Dv);
    const int hk = hv / (Hv / Hk);
    const unsigned long long slot_elems = (unsigned long long)total_rows * Dk;
    const unsigned long long row_off = (unsigned long long)row * Dk;

    float* warp_smem = smem + (size_t)warp_in_block * (size_t)R * Dk;

    float base_s[PER_LANE];
    const float* src_row = nullptr;
    if (has_state) {
        if (src_index != nullptr) {
            const unsigned long long at = src_index[0];
            if (at < src_slots) {
                src_row = src + at * slot_elems + row_off;
            }
        } else {
            src_row = src + row_off;
        }
    }
#pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
        base_s[i] = src_row != nullptr ? src_row[lane + i * GDN_TREE_WARP] : 0.0f;
    }

    for (int r = 0; r < R; ++r) {
        float s[PER_LANE];
        const unsigned int par = parents[r];
        if (par < (unsigned int)r) {
            const float* ps = warp_smem + (size_t)par * Dk;
#pragma unroll
            for (int i = 0; i < PER_LANE; ++i) {
                s[i] = ps[lane + i * GDN_TREE_WARP];
            }
        } else {
#pragma unroll
            for (int i = 0; i < PER_LANE; ++i) {
                s[i] = base_s[i];
            }
        }

        const float* kr = k + ((long long)r * Hk + hk) * Dk;
        const float* qr = q + ((long long)r * Hk + hk) * Dk;
        const float gr = g[(long long)r * Hv + hv];
        const float bet = beta[(long long)r * Hv + hv];
        const float vr = v[((long long)r * Hv + hv) * Dv + dv];

        float kval[PER_LANE];
        float p[PER_LANE];
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            kval[i] = kr[lane + i * GDN_TREE_WARP];
            s[i] = __fmul_rn(s[i], gr);
            p[i] = __fadd_rn(0.0f, __fmul_rn(s[i], kval[i]));
        }
        const float kv = gd_verify_tree_sum<PER_LANE>(p);
        const float d = __fmul_rn(__fsub_rn(vr, kv), bet);
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            s[i] = __fadd_rn(s[i], __fmul_rn(kval[i], d));
            p[i] = __fadd_rn(0.0f, __fmul_rn(s[i], qr[lane + i * GDN_TREE_WARP]));
        }
        const float out = gd_verify_tree_sum<PER_LANE>(p);
        if (lane == 0) {
            y[((long long)r * Hv + hv) * Dv + dv] = out;
        }
        if (r + 1 < R) {
            float* dst = warp_smem + (size_t)r * Dk;
#pragma unroll
            for (int i = 0; i < PER_LANE; ++i) {
                dst[lane + i * GDN_TREE_WARP] = s[i];
            }
        }
        __syncwarp();
    }
}

#define GDN_TREE_ENTRY(DK, ROWS_PER_BLOCK)                                                       \
    extern "C" __global__ void gdn_tree_recurrence_f32_dk##DK(                                   \
        const float* src, const unsigned int* __restrict__ src_index,                            \
        unsigned long long src_slots, int has_state,                                             \
        const unsigned int* __restrict__ parents,                                                \
        const float* __restrict__ q, const float* __restrict__ k,                                \
        const float* __restrict__ v, const float* __restrict__ g,                                \
        const float* __restrict__ beta, float* __restrict__ y,                                   \
        int R, int Hk, int Hv, int Dv) {                                                         \
        gdn_tree_recurrence_f32<DK / GDN_TREE_WARP, ROWS_PER_BLOCK>(                             \
            src, src_index, src_slots, has_state, parents, q, k, v, g, beta, y, R, Hk, Hv, Dv);  \
    }

GDN_TREE_ENTRY(32, 2)
GDN_TREE_ENTRY(64, 2)
GDN_TREE_ENTRY(128, 2)
GDN_TREE_ENTRY(256, 1)

// Variant for narrow synthetic / test key head widths (Dk < 32, power of two >= 1) so
// CUDA tests at Dk=4/8/16 also execute the single-dispatch kernel inside bucketed graphs.
extern "C" __global__ void gdn_tree_recurrence_f32_small(
    const float* src, const unsigned int* __restrict__ src_index,
    unsigned long long src_slots, int has_state,
    const unsigned int* __restrict__ parents,
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ y,
    int R, int Hk, int Hv, int Dv, int Dk) {
    extern __shared__ float smem[];
    constexpr int ROWS_PER_BLOCK = 2;
    const int warp_in_block = (int)(threadIdx.x / GDN_TREE_WARP);
    const int lane = (int)(threadIdx.x % GDN_TREE_WARP);
    const long long row = (long long)blockIdx.x * ROWS_PER_BLOCK + warp_in_block;
    const long long total_rows = (long long)Hv * Dv;
    if (row >= total_rows) {
        return;
    }
    const int dv = (int)(row % Dv);
    const int hv = (int)(row / Dv);
    const int hk = hv / (Hv / Hk);
    const unsigned long long slot_elems = (unsigned long long)total_rows * Dk;
    const unsigned long long row_off = (unsigned long long)row * Dk;
    const bool act = lane < Dk;

    float* warp_smem = smem + (size_t)warp_in_block * (size_t)R * Dk;

    float base_s = 0.0f;
    if (has_state && act) {
        const float* src_row = nullptr;
        if (src_index != nullptr) {
            const unsigned long long at = src_index[0];
            if (at < src_slots) {
                src_row = src + at * slot_elems + row_off;
            }
        } else {
            src_row = src + row_off;
        }
        if (src_row != nullptr) {
            base_s = src_row[lane];
        }
    }

    for (int r = 0; r < R; ++r) {
        float s = 0.0f;
        const unsigned int par = parents[r];
        if (act) {
            if (par < (unsigned int)r) {
                s = warp_smem[(size_t)par * Dk + lane];
            } else {
                s = base_s;
            }
        }
        const float* kr = k + ((long long)r * Hk + hk) * Dk;
        const float* qr = q + ((long long)r * Hk + hk) * Dk;
        const float gr = g[(long long)r * Hv + hv];
        const float bet = beta[(long long)r * Hv + hv];
        const float vr = v[((long long)r * Hv + hv) * Dv + dv];

        const float kval = act ? kr[lane] : 0.0f;
        if (act) {
            s = __fmul_rn(s, gr);
        }
        float x = act ? __fmul_rn(s, kval) : 0.0f;
#pragma unroll
        for (int o = GDN_TREE_WARP / 2; o > 0; o >>= 1) {
            x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
        }
        const float kv = __shfl_sync(0xffffffffu, x, 0);
        const float d = __fmul_rn(__fsub_rn(vr, kv), bet);
        if (act) {
            s = __fadd_rn(s, __fmul_rn(kval, d));
        }
        float xo = act ? __fmul_rn(s, qr[lane]) : 0.0f;
#pragma unroll
        for (int o = GDN_TREE_WARP / 2; o > 0; o >>= 1) {
            xo = __fadd_rn(xo, __shfl_xor_sync(0xffffffffu, xo, o));
        }
        const float out = __shfl_sync(0xffffffffu, xo, 0);
        if (lane == 0) {
            y[((long long)r * Hv + hv) * Dv + dv] = out;
        }
        if (act && r + 1 < R) {
            warp_smem[(size_t)r * Dk + lane] = s;
        }
        __syncwarp();
    }
}

// Build additive tree attention mask [1, 1, P, kv_cap] in place from device `base_pos[0]` and
// flattened `vis [P * P]` (U32: 1 visible, 0 masked). Columns < base are prefix history (0.0);
// columns in [base, base + P) read vis[q * P + (c - base)]; trailing columns >= base + P are masked.
extern "C" __global__ void gdn_tree_attn_mask_bf16(
    const unsigned int* __restrict__ vis, const unsigned int* __restrict__ base_pos,
    bf16_t* __restrict__ mask, int P, int kv_cap) {
    const long long n = (long long)P * kv_cap;
    const int base = (int)base_pos[0];
    const bf16_t zero = tree_f32_to_bf16(0.0f);
    const bf16_t neg = tree_f32_to_bf16(GDN_TREE_MASK_NEG);
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (long long)gridDim.x * blockDim.x) {
        const int q = (int)(idx / kv_cap);
        const int c = (int)(idx % kv_cap);
        bool keep = false;
        if (c < base) {
            keep = true;
        } else if (c < base + P) {
            keep = vis[(long long)q * P + (c - base)] != 0u;
        }
        mask[idx] = keep ? zero : neg;
    }
}

extern "C" __global__ void gdn_tree_attn_mask_f32(
    const unsigned int* __restrict__ vis, const unsigned int* __restrict__ base_pos,
    float* __restrict__ mask, int P, int kv_cap) {
    const long long n = (long long)P * kv_cap;
    const int base = (int)base_pos[0];
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (long long)gridDim.x * blockDim.x) {
        const int q = (int)(idx / kv_cap);
        const int c = (int)(idx % kv_cap);
        bool keep = false;
        if (c < base) {
            keep = true;
        } else if (c < base + P) {
            keep = vis[(long long)q * P + (c - base)] != 0u;
        }
        mask[idx] = keep ? 0.0f : GDN_TREE_MASK_NEG;
    }
}
