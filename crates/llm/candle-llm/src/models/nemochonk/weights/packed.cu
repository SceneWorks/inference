// NVRTC has no CUDA SDK include path. Carry BF16 as its physical 16 bits.
typedef unsigned short bf16;
typedef unsigned char byte_t;

__device__ __forceinline__ float widen(bf16 value) {
    return __uint_as_float((unsigned)value << 16);
}

__device__ __forceinline__ bf16 narrow(float value) {
    bf16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(value));
    return out;
}

// E4M3FN has three fraction bits down to exponent -6, then a fixed
// subnormal grid of 2^-9. Rounding on that grid gives nearest-even for
// subnormals, normals (including power-of-two carries), and both signs.
__device__ __forceinline__ bf16 round_scaled(float value, float scale) {
    if (scale == 0.f) return 0;
    float x = fminf(fmaxf(value / scale, -448.f), 448.f);
    unsigned exp_bits = __float_as_uint(fmaxf(fabsf(x), 0.015625f)) & 0x7f800000u;
    float step = __uint_as_float(exp_bits - (3u << 23));
    return narrow(__float2int_rn(x / step) * step * scale);
}

// Publisher scales are already FP32 factors in logical order, one per 32.
extern "C" __global__ void nano_static_fp8(
    const bf16 *input, const float *scales, bf16 *output, unsigned count)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = round_scaled(widen(input[i]), scales[i / 32]);
}

// One warp per dynamic 32-lane activation or 128-lane index/KV group.
extern "C" __global__ void nano_dynamic_fp8(
    const bf16 *input, bf16 *output, unsigned groups, unsigned group_size)
{
    unsigned group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= groups) return;
    unsigned start = group * group_size + threadIdx.x % 32;
    float peak = 0.f;
    for (unsigned j = 0; j < group_size; j += 32)
        peak = fmaxf(peak, fabsf(widen(input[start + j])));
    for (int shift = 16; shift; shift /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, shift));
    unsigned exponent = min((__float_as_uint(peak / 448.f) + 0x7fffffu) >> 23, 254u);
    float scale = __uint_as_float(exponent << 23);
    for (unsigned j = 0; j < group_size; j += 32)
        output[start + j] = round_scaled(widen(input[start + j]), scale);
}

// E2M1 has a single nonzero subnormal and a sign in bit three.
__device__ __forceinline__ float e2m1(unsigned code) {
    unsigned exponent = (code >> 1) & 3u;
    unsigned fraction = code & 1u;
    float value = exponent ? __uint_as_float(((exponent + 126u) << 23) | (fraction << 22))
                           : 0.5f * fraction;
    return (code & 8u) ? -value : value;
}

// One warp computes one output of one routed (token, slot) pair. Consecutive
// lanes read consecutive packed bytes. No host dispatch, sorting, or scatter.
// A lane rounds the scaled pair through BF16 before accumulating FP32 terms.
extern "C" __global__ void nano_mxfp4(
    const bf16 *x, const unsigned *ids, const byte_t *weights, const byte_t *exponents,
    bf16 *output, unsigned cells, unsigned rows, unsigned cols,
    unsigned slots, unsigned experts, unsigned first)
{
    unsigned cell = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (cell >= cells) return;
    unsigned task = cell / rows;
    unsigned id = ids[task];
    if (id >= experts) {
        asm volatile("trap;");
        return;
    }
    unsigned row = id * rows + cell % rows;
    unsigned lane = threadIdx.x % 32;
    const bf16 *activation = x + (first ? task / slots : task) * cols;
    const byte_t *codes = weights + row * (cols / 2);
    const byte_t *scales = exponents + row * (cols / 32);
    float sum = 0.f;
    for (unsigned i = lane; i < cols / 2; i += 32) {
        unsigned pair = codes[i];
        float scale = __uint_as_float((unsigned)scales[i / 16] << 23);
        float lo = widen(narrow(e2m1(pair & 15u) * scale));
        float hi = widen(narrow(e2m1(pair >> 4) * scale));
        sum += lo * widen(activation[2 * i]);
        sum += hi * widen(activation[2 * i + 1]);
    }
    for (int shift = 16; shift; shift /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, shift);
    if (!lane) {
        bf16 result = narrow(sum);
        if (first) {
            float clamped = widen(narrow(16.f * tanhf(widen(result) * 0.0625f)));
            float relu = fmaxf(0.f, clamped);
            result = narrow(relu * relu);
        }
        output[cell] = result;
    }
}
