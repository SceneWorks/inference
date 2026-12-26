// Fused decode primitives (sc-24137, epic sc-24128): RMSNorm(+residual), SwiGLU, QK-norm+RoPE, and
// (SW-F394) Qwen4's residual streams, the F32 DeltaNet output gate and the MoE routing.
//
// Compiled at runtime through the nvrtc compile-once seam (`nvrtc.rs`): builtins only, no
// headers, no build.rs. bf16 is handled as raw `unsigned short` with hand-written conversions so
// the source needs neither `cuda_bf16.h` nor an include path.
//
// NUMERICS CONTRACT: each kernel reproduces candle's op chain *bit for bit* on bf16 and f32, so
// the fused path is a pure speed change (the story's AC2 is token-identical greedy decode with the
// kernels on vs off). That is why the code below looks pedantic:
//
// - The row reduction uses candle's `fast_sum` launch shape (one block per row, blockDim =
//   min(1024, next_pow2(n))), its strided per-thread accumulation and its shared-memory tree, so
//   the f32 summation order is identical.
// - Every f32 op that candle performs as a separate kernel is written with the `__f*_rn`
//   intrinsics, which nvrtc never contracts into an fma (candle's affine kernel *does* contract
//   `x*mul+add` into an fma, but with add == 0 or mul == 1 that is the same rounded value).
// - bf16 results are rounded exactly where candle's op chain stores a bf16 tensor. A bf16 product
//   or sum of two bf16 values computed in f32 and rounded once equals the hardware's exactly
//   rounded `__hmul` / `__hadd`, so the elementwise ops match too.
// - bf16 SiLU replicates `usilu_bf16` (`x / (1 + hexp(-x))` in native bf16): `hexp` is
//   `ex2.approx.f32(x * log2e)` rounded to bf16, and `__hdiv` is `div.approx.f32` on the widened
//   operands with the 2^126 guard — the same PTX candle's kernel executes.
//
// TOOLKIT DEPENDENCY: that bf16 SiLU equivalence is against the `hexp` / `__hdiv` definitions in
// CUDA 12.9's `cuda_bf16.hpp`, which candle's precompiled `usilu_bf16` is built with. A toolkit
// whose `cuda_bf16.hpp` implements them differently (another exp approximation, an IEEE divide,
// a different guard) breaks bit-identity for bf16 SwiGLU without any compile error. The guard is
// the GPU parity test (`fused_decode::cuda_tests::swiglu_matches_reference_on_qwen35_and_edge_shapes`
// and `candle-llm`'s `fused_primitives::cuda::fused_on_and_off_are_bit_identical_and_both_visible`):
// re-run it on any CUDA toolkit bump.

typedef unsigned short bf16_t;

__device__ __forceinline__ float bf16_to_f32(bf16_t h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

// Round-to-nearest-even, no flush-to-zero: the same value as `cvt.rn.bf16.f32` for every finite
// input (NaN stays a quiet NaN).
__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (bf16_t)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    return (bf16_t)((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }

__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float div_approx(float a, float b) {
    float r;
    asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// candle `usilu_f32`: x / (1 + expf(-x)).
__device__ __forceinline__ float silu_f32(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}

// candle `usilu_bf16` on sm_80+: x / (1 + hexp(-x)) with every op in bf16.
__device__ __forceinline__ float silu_bf16(float x) {
    const float log2e_up = __uint_as_float(0x3FB8AA3Cu);
    float e = round_bf16(ex2_approx(__fmul_rn(-x, log2e_up)));  // hexp(-x)
    float d = round_bf16(__fadd_rn(1.0f, e));                    // __hadd(1, e)
    const float two_126 = __uint_as_float(0x7E800000u);           // __hdiv(x, d)
    bool b_big = fabsf(d) >= two_126;
    if (b_big) d = __fmul_rn(d, 0.25f);
    float r = div_approx(x, d);
    if (b_big) r = __fmaf_rn(r, 0.25f, -0.0f);
    return round_bf16(r);
}

// candle `usigmoid_f32`: 1 / (1 + expf(-x)).
__device__ __forceinline__ float sigmoid_f32(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// candle `usigmoid_bf16`: 1 / (1 + hexp(-x)) with every op in bf16.
__device__ __forceinline__ float sigmoid_bf16(float x) {
    const float log2e_up = __uint_as_float(0x3FB8AA3Cu);
    float e = round_bf16(ex2_approx(__fmul_rn(-x, log2e_up)));
    float d = round_bf16(__fadd_rn(1.0f, e));
    const float two_126 = __uint_as_float(0x7E800000u);
    bool b_big = fabsf(d) >= two_126;
    if (b_big) d = __fmul_rn(d, 0.25f);
    float r = div_approx(1.0f, d);
    if (b_big) r = __fmaf_rn(r, 0.25f, -0.0f);
    return round_bf16(r);
}

// The same arithmetic for a tensor of either dtype: `widen` reads an element, `narrow` rounds a
// result to the dtype (the identity for f32), `rounded` is the value a stored result has.
__device__ __forceinline__ float widen(float v) { return v; }
__device__ __forceinline__ float widen(bf16_t v) { return bf16_to_f32(v); }

template <typename T> struct As;
template <> struct As<float> {
    static __device__ __forceinline__ float narrow(float v) { return v; }
    static __device__ __forceinline__ float sigmoid(float v) { return sigmoid_f32(v); }
};
template <> struct As<bf16_t> {
    static __device__ __forceinline__ bf16_t narrow(float v) { return f32_to_bf16(v); }
    static __device__ __forceinline__ float sigmoid(float v) { return sigmoid_bf16(v); }
};

template <typename T> __device__ __forceinline__ float rounded(float v) {
    return widen(As<T>::narrow(v));
}

// candle `affine` with a zero addend.
template <typename T> __device__ __forceinline__ float scaled(float v, float mul) {
    return rounded<T>(__fmaf_rn(v, mul, 0.0f));
}

// ---------------------------------------------------------------------------------------------
// Row RMS: sum(x^2) in candle's fast_sum order, then mean = sum*scale, denom = sqrt(mean + eps).
// `vals` supplies the (already rounded) row value for index i; `n` is the row length. All
// threads leave with the row's `denom`.
// ---------------------------------------------------------------------------------------------
template <typename Load>
__device__ __forceinline__ float row_rms_denom(float* shr, Load load, int n, float scale,
                                               float eps) {
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = load(i);
        acc = __fadd_rn(acc, __fmul_rn(v, v));
    }
    shr[tid] = acc;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) shr[tid] = __fadd_rn(shr[tid], shr[tid + s]);
    }
    __syncthreads();
    float sum = shr[0];
    __syncthreads();  // shr is reused by the next row/kernel phase
    float mean = __fmul_rn(sum, scale);
    return sqrtf(__fadd_rn(mean, eps));
}

// ---------------------------------------------------------------------------------------------
// RMSNorm (+ optional residual). One block per row.
//   h = x + residual (rounded to the dtype)      -- written to `h_out` when `residual` != null
//   y = (h / sqrt(mean(h^2) + eps)) * w           -- computed in f32, rounded to the dtype
// Args: x[rows*n], residual[rows*n] | null, w[wrows*n], h_out[rows*n] | null, y[rows*n], n, wrows,
// scale, eps. Row r is weighted by row r % wrows of `w`, whose dtype W is the tensors' or f32.
// ---------------------------------------------------------------------------------------------
template <typename T, typename W>
__device__ __forceinline__ void rms_norm_residual(const T* x, const T* residual, const W* w,
                                                  T* h_out, T* y, int n, int wrows, float scale,
                                                  float eps) {
    __shared__ float shr[1024];
    size_t row = blockIdx.x;
    const T* xr = x + row * (size_t)n;
    const T* rr = residual ? residual + row * (size_t)n : 0;
    const W* wr = w + (row % (size_t)wrows) * (size_t)n;
    T* hr = h_out ? h_out + row * (size_t)n : 0;
    T* yr = y + row * (size_t)n;
    if (rr) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            hr[i] = As<T>::narrow(__fadd_rn(widen(xr[i]), widen(rr[i])));
        }
    }
    const T* src = rr ? hr : xr;
    float denom = row_rms_denom(shr, [&](int i) { return widen(src[i]); }, n, scale, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = As<T>::narrow(__fmul_rn(__fdiv_rn(widen(src[i]), denom), widen(wr[i])));
    }
}

#define RMS_NORM_RESIDUAL(NAME, T, W)                                                          \
    extern "C" __global__ void NAME(const T* x, const T* residual, const W* w, T* h_out, T* y, \
                                    int n, int wrows, float scale, float eps) {                \
        rms_norm_residual<T, W>(x, residual, w, h_out, y, n, wrows, scale, eps);               \
    }

RMS_NORM_RESIDUAL(rms_norm_residual_f32, float, float)
RMS_NORM_RESIDUAL(rms_norm_residual_bf16, bf16_t, bf16_t)
RMS_NORM_RESIDUAL(rms_norm_residual_bf16_w32, bf16_t, float)

// ---------------------------------------------------------------------------------------------
// SwiGLU: out = silu(gate) * up, elementwise over `n` values.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void swiglu_f32(const float* gate, const float* up, float* out,
                                      unsigned int n) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        out[i] = __fmul_rn(silu_f32(gate[i]), up[i]);
    }
}

extern "C" __global__ void swiglu_bf16(const bf16_t* gate, const bf16_t* up, bf16_t* out,
                                       unsigned int n) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        float g = silu_bf16(bf16_to_f32(gate[i]));
        out[i] = f32_to_bf16(__fmul_rn(g, bf16_to_f32(up[i])));
    }
}

// ---------------------------------------------------------------------------------------------
// QK-norm + RoPE. One block per (batch, seq, head) row of `hd` values:
//   q = rms_norm(x, w)                                   (per head, rounded to the dtype)
//   q[:rd] = q[:rd] * cos + rotate_half(q[:rd]) * sin    (NeoX half-split or GPT-J interleaved)
//   q[rd:] passes through.
// cos/sin are [cb, s, rd] with cb in {1, b}; rows are laid out as [b, s, heads].
// ---------------------------------------------------------------------------------------------
template <typename T, typename W>
__device__ __forceinline__ void rms_norm_rope(const T* x, const W* w, const T* cs, const T* sn,
                                              T* y, int hd, int rd, int heads, int seq,
                                              int cos_batched, int interleaved, float scale,
                                              float eps) {
    __shared__ float shr[1024];
    __shared__ float nrm[1024];
    size_t row = blockIdx.x;
    const T* xr = x + row * (size_t)hd;
    T* yr = y + row * (size_t)hd;
    int s_idx = (int)((row / (size_t)heads) % (size_t)seq);
    int b_idx = (int)(row / ((size_t)heads * (size_t)seq));
    size_t cs_row = ((size_t)(cos_batched ? b_idx : 0) * (size_t)seq + (size_t)s_idx) * (size_t)rd;
    const T* cr = cs + cs_row;
    const T* sr = sn + cs_row;

    float denom = row_rms_denom(shr, [&](int i) { return widen(xr[i]); }, hd, scale, eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        nrm[i] = rounded<T>(__fmul_rn(__fdiv_rn(widen(xr[i]), denom), widen(w[i])));
    }
    __syncthreads();
    int half = rd / 2;
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float v = nrm[j];
        if (j < rd) {
            float rot;
            if (interleaved) {
                rot = (j & 1) ? nrm[j - 1] : -nrm[j + 1];
            } else {
                rot = (j < half) ? -nrm[j + half] : nrm[j - half];
            }
            float t1 = rounded<T>(__fmul_rn(v, widen(cr[j])));
            float t2 = rounded<T>(__fmul_rn(rot, widen(sr[j])));
            v = rounded<T>(__fadd_rn(t1, t2));
        }
        yr[j] = As<T>::narrow(v);
    }
}

#define RMS_NORM_ROPE(NAME, T, W)                                                              \
    extern "C" __global__ void NAME(const T* x, const W* w, const T* cs, const T* sn, T* y,    \
                                    int hd, int rd, int heads, int seq, int cos_batched,       \
                                    int interleaved, float scale, float eps) {                 \
        rms_norm_rope<T, W>(x, w, cs, sn, y, hd, rd, heads, seq, cos_batched, interleaved,     \
                            scale, eps);                                                       \
    }

RMS_NORM_ROPE(rms_norm_rope_f32, float, float)
RMS_NORM_ROPE(rms_norm_rope_bf16, bf16_t, bf16_t)
RMS_NORM_ROPE(rms_norm_rope_bf16_w32, bf16_t, float)

// Every kernel below takes its input addresses, its output addresses, its integers and its floats,
// in that order.
#define FOR_ELEMENTS(i, n)                                                                     \
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < (unsigned int)(n);        \
         i += blockDim.x * gridDim.x)

// ---------------------------------------------------------------------------------------------
// Qwen4's residual streams (candle-llm `GatedResidual`), between its matrix products.
//   stream_gate:   out = silu(x * scale)
//   stream_mix:    out[r, j] = mean over the streams c of sigmoid(gate[r, c, j]) * normed[r, c, j]
//   stream_inject: out[r, c, j] = streams[r, c, j] + block[r, j] * (sigmoid(inject[r, c] * scale) * 2)
// The silu and the sigmoid are f32 and rounded to the dtype once. `scale` is 1 / count. The mean is candle's f32 `fast_sum` over `count` values.
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void stream_gate(const T* x, T* out, int n, float scale) {
    FOR_ELEMENTS(i, n) { out[i] = As<T>::narrow(silu_f32(scaled<T>(widen(x[i]), scale))); }
}

template <typename T>
__device__ __forceinline__ void stream_mix(const T* gate, const T* normed, T* out, int rows,
                                           int count, int hidden, float scale) {
    FOR_ELEMENTS(i, rows * hidden) {
        const unsigned int r = i / hidden, j = i % hidden;
        // `fast_sum`'s tree over at most 8 values, ((v0+v4) + (v2+v6)) + ((v1+v5) + (v3+v7)). It is
        // that of fewer values too: the absent ones add +0, which changes no sum that began at +0.
        // Four scalars, not an array: an indexed local array spills to per-thread local memory.
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int c = 0; c < count; ++c) {
            const unsigned int at = (r * count + c) * hidden + j;
            const float g = rounded<T>(sigmoid_f32(widen(gate[at])));
            const float v = rounded<T>(__fmul_rn(g, widen(normed[at])));
            const int lane = c & 3;
            if (lane == 0) s0 = __fadd_rn(s0, v);
            if (lane == 1) s1 = __fadd_rn(s1, v);
            if (lane == 2) s2 = __fadd_rn(s2, v);
            if (lane == 3) s3 = __fadd_rn(s3, v);
        }
        const float sum = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
        out[i] = As<T>::narrow(__fmaf_rn(sum, scale, 0.0f));
    }
}

template <typename T>
__device__ __forceinline__ void stream_inject(const T* streams, const T* block, const T* inject,
                                              T* out, int rows, int count, int hidden,
                                              float scale) {
    FOR_ELEMENTS(i, rows * count * hidden) {
        const unsigned int rc = i / hidden, j = i % hidden;
        const float gate = sigmoid_f32(scaled<T>(widen(inject[rc]), scale));
        const float injection = scaled<T>(rounded<T>(gate), 2.0f);
        const float add = rounded<T>(__fmul_rn(widen(block[(rc / count) * hidden + j]), injection));
        out[i] = As<T>::narrow(__fadd_rn(widen(streams[i]), add));
    }
}

// ---------------------------------------------------------------------------------------------
// The output of a DeltaNet whose gate math is f32 (candle-llm `GatedDeltaNet::finish_output`), one
// block per row of `n`:
//   v = y rounded to the dtype;  out = (v / sqrt(mean(v^2) + eps) -> dtype) * w -> dtype, then
//   * sigmoid(z) or silu(z) in f32, rounded to the dtype
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void gated_norm(const float* y, const T* z, const T* w, T* out, int n,
                                           int silu, float scale, float eps) {
    __shared__ float shr[1024];
    const size_t at = (size_t)blockIdx.x * (size_t)n;
    const float* yr = y + at;
    float denom = row_rms_denom(shr, [&](int i) { return rounded<T>(yr[i]); }, n, scale, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float normed = rounded<T>(__fdiv_rn(rounded<T>(yr[i]), denom));
        const float weighted = rounded<T>(__fmul_rn(normed, widen(w[i])));
        const float zi = widen(z[at + i]);
        const float gate = silu ? silu_f32(zi) : sigmoid_f32(zi);
        out[at + i] = As<T>::narrow(__fmul_rn(weighted, gate));
    }
}

// ---------------------------------------------------------------------------------------------
// MoE routing of one token per block (candle-llm `SparseMoe::route` and the order its indexed
// dispatch takes the routes in): the `k` most probable of `experts` logits, their weights, both in
// ascending expert order.
//   p = softmax(logits) in f32           candle's `softmax_f32`, which sums over 32 threads
//   the k largest                        candle's `asort_desc_f32`: the same bitonic network, so a
//                                        tie is settled the same way
//   w = p / (p_1 + .. + p_k), most probable first, or p * scale
// Shared memory holds at most 1024 experts. The block has at least 32 threads.
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void moe_route(const T* logits, unsigned int* ids, T* weights,
                                          int experts, int k, int normalize, float scale) {
    __shared__ float p[1024];
    __shared__ int order[1024];
    __shared__ float whole[2];
    const size_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const T* x = logits + row * (size_t)experts;
    if (tid < experts) p[tid] = widen(x[tid]);
    __syncthreads();
    if (tid < 32) {
        float top = __uint_as_float(0xFF800000u);
        for (int i = tid; i < experts; i += 32) top = fmaxf(top, p[i]);
        for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        if (tid == 0) whole[0] = top;
    }
    __syncthreads();
    if (tid < experts) p[tid] = expf(__fsub_rn(p[tid], whole[0]));
    __syncthreads();
    if (tid < 32) {
        float sum = 0.0f;
        for (int i = tid; i < experts; i += 32) sum = __fadd_rn(sum, p[i]);
        for (int o = 16; o > 0; o >>= 1) {
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
        }
        if (tid == 0) whole[1] = __fdiv_rn(1.0f, sum);
    }
    __syncthreads();
    if (tid < experts) p[tid] = __fmul_rn(p[tid], whole[1]);

    int width = 1;
    while (width < experts) width *= 2;
    if (tid < width) order[tid] = tid;
    __syncthreads();
    for (int n = 2; n <= width; n *= 2) {
        for (int j = n / 2; j > 0; j /= 2) {
            const int other = tid ^ j;
            if (tid < width && other > tid) {
                const int a = order[tid], b = order[other];
                const bool swap = (tid & n) == 0
                                      ? (a >= experts || (b < experts && p[a] < p[b]))
                                      : (b >= experts || (a < experts && p[a] > p[b]));
                if (swap) {
                    order[tid] = b;
                    order[other] = a;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float sum = p[order[0]];
        for (int j = 1; j < k; ++j) sum = __fadd_rn(sum, p[order[j]]);
        whole[0] = sum;
    }
    __syncthreads();
    if (tid < k) {
        const int id = order[tid];
        int rank = 0;
        for (int j = 0; j < k; ++j) rank += order[j] < id;
        const float w = normalize ? __fdiv_rn(p[id], whole[0]) : __fmaf_rn(p[id], scale, 0.0f);
        ids[row * (size_t)k + rank] = (unsigned int)id;
        weights[row * (size_t)k + rank] = As<T>::narrow(w);
    }
}

// ---------------------------------------------------------------------------------------------
// An MoE block's output from its `k` routed experts' and its shared expert's, per token:
//   out = (((0 + y_1 * w_1) + y_2 * w_2) + ..) + shared * sigmoid(gate)
// with every product and sum rounded to the dtype. Without `gate` the shared expert is added as is.
// `round_once`: the sigmoid is f32 and rounded to the dtype once, not candle's of the dtype.
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void moe_combine(const T* y, const T* w, const T* shared, const T* gate,
                                            T* out, int rows, int k, int hidden,
                                            int round_once) {
    FOR_ELEMENTS(i, rows * hidden) {
        const unsigned int r = i / hidden, j = i % hidden;
        float sum = 0.0f;
        for (int e = 0; e < k; ++e) {
            const size_t at = ((size_t)r * k + e) * hidden + j;
            const float term = rounded<T>(__fmul_rn(widen(y[at]), widen(w[(size_t)r * k + e])));
            sum = rounded<T>(__fadd_rn(sum, term));
        }
        float own = widen(shared[i]);
        if (gate) {
            const float x = widen(gate[r]);
            const float g = rounded<T>(round_once ? sigmoid_f32(x) : As<T>::sigmoid(x));
            own = rounded<T>(__fmul_rn(own, g));
        }
        out[i] = As<T>::narrow(__fadd_rn(sum, own));
    }
}

// ---------------------------------------------------------------------------------------------
// SwiGLU whose silu is f32 and rounded to the dtype once: out = silu(gate) * up.
// ---------------------------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void swiglu_round_once(const T* gate, const T* up, T* out, int n) {
    FOR_ELEMENTS(i, n) {
        const float g = rounded<T>(silu_f32(widen(gate[i])));
        out[i] = As<T>::narrow(__fmul_rn(g, widen(up[i])));
    }
}

#define DECODE_KERNELS(SUFFIX, T)                                                              \
    extern "C" __global__ void swiglu_round_once_##SUFFIX(const T* gate, const T* up, T* out,  \
                                                          int n) {                             \
        swiglu_round_once<T>(gate, up, out, n);                                                \
    }                                                                                          \
    extern "C" __global__ void stream_gate_##SUFFIX(const T* x, T* out, int n, float scale) {  \
        stream_gate<T>(x, out, n, scale);                                                      \
    }                                                                                          \
    extern "C" __global__ void stream_mix_##SUFFIX(const T* gate, const T* normed, T* out,     \
                                                   int rows, int count, int hidden,            \
                                                   float scale) {                              \
        stream_mix<T>(gate, normed, out, rows, count, hidden, scale);                          \
    }                                                                                          \
    extern "C" __global__ void stream_inject_##SUFFIX(const T* streams, const T* block,        \
                                                      const T* inject, T* out, int rows,       \
                                                      int count, int hidden, float scale) {    \
        stream_inject<T>(streams, block, inject, out, rows, count, hidden, scale);             \
    }                                                                                          \
    extern "C" __global__ void gated_norm_##SUFFIX(const float* y, const T* z, const T* w,     \
                                                   T* out, int n, int silu, float scale,       \
                                                   float eps) {                                \
        gated_norm<T>(y, z, w, out, n, silu, scale, eps);                                      \
    }                                                                                          \
    extern "C" __global__ void moe_route_##SUFFIX(const T* logits, unsigned int* ids,          \
                                                  T* weights, int experts, int k,              \
                                                  int normalize, float scale) {                \
        moe_route<T>(logits, ids, weights, experts, k, normalize, scale);                      \
    }                                                                                          \
    extern "C" __global__ void moe_combine_##SUFFIX(const T* y, const T* w, const T* shared,   \
                                                    const T* gate, T* out, int rows, int k,    \
                                                    int hidden, int round_once) {              \
        moe_combine<T>(y, w, shared, gate, out, rows, k, hidden, round_once);                  \
    }

DECODE_KERNELS(f32, float)
DECODE_KERNELS(bf16, bf16_t)
