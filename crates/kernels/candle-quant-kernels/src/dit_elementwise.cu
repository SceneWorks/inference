// Fused elementwise kernels of a DiT block: the `situ` feed-forward gate and the scaled residual
// add. Each runs a chain of candle elementwise ops in one launch, reading every operand once and
// writing only the result. Original work against this repository's candle op chain; nothing is
// copied from comfy-kitchen.
//
// BIT IDENTITY CONTRACT: each step is the reference kernel's own arithmetic, in its order (vendored
// candle-kernels `affine.cu`, `unary.cu`, `binary.cu`, `cast.cu` and CUDA's `cuda_bf16.hpp`):
//   affine(mul, 0)  f32 `fma(x, mul, 0)` (nvcc contracts `x * mul + add`); bf16
//                   `round(x * mul) + 0` with `mul` itself a bf16 value (the host rounds it).
//   mul / add       one op, rounded once to the dtype it is computed in.
//   tanh            f32 `tanhf`; bf16 `tanhf` rounded once.
//   sigmoid         `recip(1 + exp(-x))`: f32 `expf`, then the rounded reciprocal; bf16 `hexp`
//                   (`ex2.approx` of `x * log2(e)`), the add and the `__hdiv` each rounded.
//   casts           round-to-nearest-even.
//
// One block per row (the last axis), threads stride across the columns; rows may be strided (a
// half of a fused up+gate projection), columns are contiguous. Indices are 64-bit. Single file, no
// includes, no per-thread local arrays.

typedef unsigned short dit_u16;

__device__ __forceinline__ float dit_bf16_to_f32(dit_u16 h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ dit_u16 dit_f32_to_bf16(float f) {
#if __CUDA_ARCH__ >= 800
    dit_u16 r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
#else
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (dit_u16)0x7fffu;
    unsigned int lsb = (u >> 16) & 1u;
    return (dit_u16)((u + 0x7fffu + lsb) >> 16);
#endif
}

// `BF`: the value is bf16 (held in f32), else f32.
template <int BF>
__device__ __forceinline__ float dit_round(float v) {
    return BF ? dit_bf16_to_f32(dit_f32_to_bf16(v)) : v;
}

template <int BF>
__device__ __forceinline__ float dit_load(const void* p, long long i) {
    return BF ? dit_bf16_to_f32(((const dit_u16*)p)[i]) : ((const float*)p)[i];
}

template <int BF>
__device__ __forceinline__ void dit_store(void* p, long long i, float v) {
    if (BF) {
        ((dit_u16*)p)[i] = dit_f32_to_bf16(v);
    } else {
        ((float*)p)[i] = v;
    }
}

template <int BF>
__device__ __forceinline__ float dit_mul(float a, float b) {
    return dit_round<BF>(__fmul_rn(a, b));
}

// candle `affine(mul, 0)`.
template <int BF>
__device__ __forceinline__ float dit_affine(float x, float mul) {
    return BF ? __fadd_rn(dit_round<BF>(__fmul_rn(x, mul)), 0.0f) : __fmaf_rn(x, mul, 0.0f);
}

// cuda_bf16.hpp `__internal_device_hdiv(1, b)`.
__device__ __forceinline__ float dit_bf16_recip(float b) {
    const bool big = fabsf(b) >= __uint_as_float(0x7E800000U);
    if (big) b = __fmul_rn(b, 0.25f);
    float ans;
    const float one = 1.0f;
    asm("{ div.approx.f32 %0, %1, %2; }" : "=f"(ans) : "f"(one), "f"(b));
    if (big) ans = __fmul_rn(ans, 0.25f);
    return dit_round<1>(ans);
}

template <int BF>
__device__ __forceinline__ float dit_sigmoid(float x) {
    if (!BF) {
        return __frcp_rn(__fadd_rn(1.0f, expf(-x)));
    }
    // cuda_bf16.hpp `hexp`.
    float fa = __fmul_rn(-x, __uint_as_float(0x3FB8AA3CU));
    asm("{ ex2.approx.f32 %0, %0; }" : "+f"(fa));
    return dit_bf16_recip(dit_round<1>(__fadd_rn(1.0f, dit_round<1>(fa))));
}

// out = ((tanh(gate / 4) * 4) * sigmoid(gate)) * (tanh(hidden / 25) * 25), in one dtype.
// `quarter` and `twenty_fifth` are 1/4 and 1/25 in that dtype.
template <int BF>
__device__ void dit_situ_body(
    const void* hidden, const void* gate, void* out, long long h_stride, long long g_stride, int n,
    float quarter, float twenty_fifth) {
    const long long row = blockIdx.x;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float g = dit_load<BF>(gate, row * g_stride + j);
        const float h = dit_load<BF>(hidden, row * h_stride + j);
        float a = dit_affine<BF>(dit_round<BF>(tanhf(dit_affine<BF>(g, quarter))), 4.0f);
        a = dit_mul<BF>(a, dit_sigmoid<BF>(g));
        const float b = dit_affine<BF>(dit_round<BF>(tanhf(dit_affine<BF>(h, twenty_fifth))), 25.0f);
        dit_store<BF>(out, row * n + j, dit_mul<BF>(a, b));
    }
}

// out = R_o(x + R_o(R_p(y * gate))): x / y / product / output dtypes are template flags (1 = bf16).
// `gate` is a row `[n]` in the product dtype, or a scalar (`gate == nullptr`), which is candle's
// affine instead of a product.
template <int X, int Y, int P, int O>
__device__ void dit_add_scaled_body(
    const void* x, const void* y, const void* gate, float scalar, void* out, long long x_stride,
    long long y_stride, int n) {
    const long long row = blockIdx.x;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = dit_load<Y>(y, row * y_stride + j);
        const float p =
            gate ? dit_mul<P>(v, dit_load<P>(gate, j)) : dit_affine<P>(v, scalar);
        const float r = __fadd_rn(dit_load<X>(x, row * x_stride + j), dit_round<O>(p));
        dit_store<O>(out, row * n + j, r);
    }
}

#define DIT_SITU_ENTRY(NAME, BF)                                                                \
    extern "C" __global__ void NAME(                                                            \
        const void* hidden, const void* gate, void* out, long long h_stride,                    \
        long long g_stride, int n, float quarter, float twenty_fifth) {                         \
        dit_situ_body<BF>(hidden, gate, out, h_stride, g_stride, n, quarter, twenty_fifth);     \
    }
DIT_SITU_ENTRY(dit_situ_f32, 0)
DIT_SITU_ENTRY(dit_situ_bf16, 1)

// The dtype combinations a promoted residual produces: the product dtype is at least `y`'s, the
// output dtype at least `x`'s except where a wide delta is rounded into a bf16 sum.
#define DIT_ADD_ENTRY(NAME, X, Y, P, O)                                                         \
    extern "C" __global__ void NAME(                                                            \
        const void* x, const void* y, const void* gate, float scalar, void* out,                \
        long long x_stride, long long y_stride, int n) {                                        \
        dit_add_scaled_body<X, Y, P, O>(x, y, gate, scalar, out, x_stride, y_stride, n);        \
    }
DIT_ADD_ENTRY(dit_add_scaled_x0_y0_p0_o0, 0, 0, 0, 0)
DIT_ADD_ENTRY(dit_add_scaled_x0_y1_p0_o0, 0, 1, 0, 0)
DIT_ADD_ENTRY(dit_add_scaled_x0_y1_p1_o0, 0, 1, 1, 0)
DIT_ADD_ENTRY(dit_add_scaled_x1_y0_p0_o0, 1, 0, 0, 0)
DIT_ADD_ENTRY(dit_add_scaled_x1_y1_p0_o0, 1, 1, 0, 0)
DIT_ADD_ENTRY(dit_add_scaled_x1_y0_p0_o1, 1, 0, 0, 1)
DIT_ADD_ENTRY(dit_add_scaled_x1_y1_p1_o1, 1, 1, 1, 1)
