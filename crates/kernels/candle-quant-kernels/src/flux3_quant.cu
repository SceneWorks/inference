// FLUX3 publisher-format activation kernels (sc-26241, epic 26233).
//
// Exactly the frozen BFL inference recipes, NOT the repo's generic NVFP4/FP8 recipes:
//
//  * FP8R  — W8A8 rowwise: each activation row is scaled by max(|row|)/448 (clamped at 1e-12) and
//            rounded to E4M3; the FP8 GEMM accumulates in f32 and the epilogue applies the per-row
//            activation scale and per-output weight scale BEFORE the single BF16 rounding
//            (`torch._scaled_mm(..., scale_a=[M,1], scale_b=[1,N], out_dtype=bf16)`).
//  * NVFP4 — W4A4 with a STATIC calibrated `input_scale`: per-16 block, scale code
//            e4m3(min(amax / (6 * max(input_scale, 1e-8)), 448)), elements e2m1(v / (decode(code) *
//            max(input_scale, 1e-8))), zero codes when that divisor is 0. The GEMM alpha is the RAW
//            `input_scale * weight_scale_2` (the clamp applies only to the quantizer reciprocal).
//
// The CPU mirrors in `flux3_quant.rs` are bit-for-bit transcriptions of every device helper here and
// are tested against the gen-core oracles (`gen_core::flux3::quantization`). nvrtc, no headers.

#define F3_LN2      0.6931471805599453f
#define F3_INV_LN2  1.4426950408889634f

extern "C" {

// Same E2M1 nearest-with-even-ties encoder as nvfp4_quant.cu (sign in bit 3, saturate at 6).
__device__ __forceinline__ unsigned int f3_e2m1_code(float v) {
    if (isnan(v)) return 0u;
    unsigned int sign = signbit(v) ? 0x8u : 0x0u;
    float mag = fminf(fabsf(v), 6.0f);
    unsigned int idx;
    if      (mag <= 0.25f) idx = 0;
    else if (mag <  0.75f) idx = 1;
    else if (mag <= 1.25f) idx = 2;
    else if (mag <  1.75f) idx = 3;
    else if (mag <= 2.5f)  idx = 4;
    else if (mag <  3.5f)  idx = 5;
    else if (mag <= 5.0f)  idx = 6;
    else                   idx = 7;
    return sign | idx;
}

// Same E4M3 grid rounding (ties-to-even, saturate 448) as nvfp4_quant.cu.
__device__ __forceinline__ float f3_e4m3_round(float v) {
    v = fminf(fmaxf(v, 0.0f), 448.0f);
    float vc = fminf(fmaxf(v, 0.015625f), 448.0f);
    float e = floorf(logf(vc) * F3_INV_LN2);
    float ulp = expf((e - 3.0f) * F3_LN2);
    float q = (float)__float2int_rn(v / ulp) * ulp;
    return fminf(fmaxf(q, 0.0f), 448.0f);
}

__device__ __forceinline__ unsigned int f3_e4m3_byte_from_decoded(float q) {
    if (q < (1.0f / 512.0f) * 0.5f) return 0u;
    if (q < 0.015625f) {
        int b = (int)roundf(q * 512.0f);
        return (unsigned int)(b < 0 ? 0 : (b > 254 ? 254 : b));
    }
    float e = floorf(logf(q) * F3_INV_LN2);
    float pow_e = expf(e * F3_LN2);
    int mant = (int)roundf(q / pow_e * 8.0f);
    int byte = (int)e * 8 + 48 + mant;
    if (byte < 0) byte = 0;
    if (byte > 254) byte = 254;
    return (unsigned int)byte;
}

// f32 -> bf16 bits, round-to-nearest-even, NaN kept quiet.
__device__ __forceinline__ unsigned short f3_bf16_bits(float x) {
    unsigned int b = __float_as_uint(x);
    if (isnan(x)) return (unsigned short)((b >> 16) | 0x40u);
    unsigned int round = 0x7fffu + ((b >> 16) & 1u);
    return (unsigned short)((b + round) >> 16);
}

// ---- FP8R activation: one CTA (256 threads) per row. Writes the E4M3 BYTES (sign in bit 7) and the
// row scale, so no backend fp8 cast kernel is needed (those exist only on sm_89+ builds).
__global__ void flux3_fp8_rowwise_quantize_f32(
    const float* __restrict__ x,   // [m, k]
    unsigned char* __restrict__ q, // [m, k] E4M3 codes
    float* __restrict__ scales,    // [m]
    int m, int k)
{
    __shared__ float red[256];
    int r = blockIdx.x;
    if (r >= m) return;
    const float* row = x + (long)r * k;
    float a = 0.0f;
    for (int c = threadIdx.x; c < k; c += blockDim.x) a = fmaxf(a, fabsf(row[c]));
    red[threadIdx.x] = a;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    float scale = fmaxf(red[0] / 448.0f, 1e-12f);
    if (threadIdx.x == 0) scales[r] = scale;
    unsigned char* out = q + (long)r * k;
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        float v = row[c] / scale;
        unsigned int byte = f3_e4m3_byte_from_decoded(f3_e4m3_round(fabsf(v)));
        out[c] = (unsigned char)(signbit(v) ? (byte | 0x80u) : byte);
    }
}

// ---- FP8R epilogue: bf16(acc[m,n] * sa[m] * sw[n]) — one rounding of the f32 accumulate.
__global__ void flux3_fp8_rowwise_epilogue(
    const float* __restrict__ acc,   // [m, n] f32 GEMM accumulate (unit operand scales)
    const float* __restrict__ sa,    // [m] activation row scales
    const float* __restrict__ sw,    // [n] weight row scales
    void* __restrict__ out,          // [m, n] BF16 bits or F32
    unsigned int f32_output, int m, int n)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)m * n;
    if (idx >= total) return;
    int r = (int)(idx / n);
    int c = (int)(idx % n);
    float scaled = (acc[idx] * sa[r]) * sw[c];
    if (f32_output) ((float*)out)[idx] = scaled;
    else ((unsigned short*)out)[idx] = f3_bf16_bits(scaled);
}

// ModelOpt NVFP4, vLLM db427dc2 csrc/quantization/fp4/nvfp4_utils.cuh.
// Static Glimmer activations preserve the published mathematical FP32 operation
// order with correctly rounded reciprocals: approximate reciprocals changed
// E2M1 midpoint decisions even with identical E4M3 scales on Blackwell.
// The unit-scale KV pack keeps its existing GPU approximate reciprocal.
#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ float modelopt_rcp(float v) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(v));
    return out;
}

// The FP8 byte is rounded before taking the reciprocal for E2M1.
__device__ __forceinline__ float modelopt_local_scale(float sf, unsigned& code) {
    unsigned short pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(pair) : "f"(0.f), "f"(sf));
    code = pair & 255;
    const unsigned exp = code >> 3, mantissa = code & 7;
    return exp
        ? __uint_as_float(((exp + 120u) << 23) | (mantissa << 20))
        : (float)mantissa * 0.001953125f;
}

// vLLM db427dc2 nvfp4_utils.cuh, used by the unit-scale KV store.
__device__ __forceinline__ float modelopt_block_factor(
    float amax, float inverse_global, unsigned& code) {
    const float sf = inverse_global * (amax * modelopt_rcp(6.f));
    const float decoded = modelopt_local_scale(sf, code);
    return decoded == 0.f ? 0.f : modelopt_rcp(decoded * modelopt_rcp(inverse_global));
}

// The sealed independent static W4A4 equation uses RNE FP32 reciprocals and
// multiplies, including the reciprocal reconstruction of the input multiplier.
// Keep this separate from the unit-scale KV and BFL packers.
__device__ __forceinline__ float modelopt_static_block_factor(
    float amax, float inverse_global, unsigned& code) {
    const float sf = __fmul_rn(__fmul_rn(amax, __frcp_rn(6.f)), inverse_global);
    const float decoded = modelopt_local_scale(sf, code);
    return decoded == 0.f ? 0.f : __frcp_rn(__fmul_rn(decoded, __frcp_rn(inverse_global)));
}

// KV stores consecutive 16-channel groups with unit global scale.
// No padding or GEMM-specific scale swizzle crosses a cache position.
__global__ void modelopt_nvfp4_unit_pack_bf16(
    const unsigned short* __restrict__ x, unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales, unsigned groups)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const unsigned short* in = x + 16 * i;
    float amax = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        amax = fmaxf(amax, fabsf(__uint_as_float((unsigned)in[j] << 16)));
    unsigned code;
    const float factor = modelopt_block_factor(amax, 1.f, code);
    scales[i] = (unsigned char)code;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float lo = __uint_as_float((unsigned)in[2*j] << 16);
        const float hi = __uint_as_float((unsigned)in[2*j+1] << 16);
        codes[i*8+j] = (unsigned char)(f3_e2m1_code(lo * factor) | (f3_e2m1_code(hi * factor) << 4));
    }
}

__global__ void modelopt_nvfp4_static_pack_f32(
    const float* __restrict__ x, unsigned char* __restrict__ packed,
    unsigned char* __restrict__ scales, int m, int k, int n_blocks,
    int cols_padded, int sf_cols, float inverse_global)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned)m * n_blocks) return;
    const int row = i / n_blocks;
    const int block = i % n_blocks;
    const float* in = x + row * k + 16 * block;
    float amax = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(in[j]));
    unsigned code;
    const float factor = modelopt_static_block_factor(amax, inverse_global, code);
    unsigned char* out = packed + row * (cols_padded / 2) + block * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned lo = f3_e2m1_code(__fmul_rn(in[2*j], factor));
        const unsigned hi = f3_e2m1_code(__fmul_rn(in[2*j+1], factor));
        out[j] = (unsigned char)(lo | (hi << 4));
    }
    const int atom = (row / 128) * (sf_cols / 4) + block / 4;
    scales[atom * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + block % 4] = (unsigned char)code;
}
#endif

// ---- NVFP4 static activation pack: one thread per (row, 16-block). `packed` and `scales` must be
// pre-zeroed so K padding and the 128x4 atom padding stay 0. Scale bytes are scattered into the
// cuBLASLt / FlashInfer row-major-atom layout (K atoms fastest).
__global__ void flux3_nvfp4_static_pack_f32(
    const float* __restrict__ x,          // [m, k]
    unsigned char* __restrict__ packed,   // [m, cols_padded / 2]
    unsigned char* __restrict__ scales,   // [sf_rows * sf_cols]
    int m, int k, int n_blocks, int cols_padded, int sf_cols,
    float qscale)                          // max(input_scale, 1e-8)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)m * n_blocks;
    if (idx >= total) return;
    int r = (int)(idx / n_blocks);
    int blk = (int)(idx % n_blocks);
    int c0 = blk * 16;
    const float* row = x + (long)r * k;
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c = c0 + j;
        if (c < k) amax = fmaxf(amax, fabsf(row[c]));
    }
    float sf = fminf(amax / (6.0f * qscale), 448.0f);
    float decoded = f3_e4m3_round(sf);
    unsigned int code = f3_e4m3_byte_from_decoded(decoded);
    float divisor = decoded * qscale;
    unsigned char* out = packed + (long)r * (cols_padded / 2) + blk * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = c0 + 2 * j;
        unsigned int lo = 0u, hi = 0u;
        if (divisor != 0.0f) {
            if (c < k) lo = f3_e2m1_code(row[c] / divisor);
            if (c + 1 < k) hi = f3_e2m1_code(row[c + 1] / divisor);
        }
        out[j] = (unsigned char)(lo | (hi << 4));
    }
    int m_atom = r / 128, mr = r % 128;
    int k_atom = blk / 4, kc = blk % 4;
    long atom = (long)m_atom * (sf_cols / 4) + k_atom;
    scales[atom * 512 + (mr % 32) * 16 + (mr / 32) * 4 + kc] = (unsigned char)code;
}

} // extern "C"
