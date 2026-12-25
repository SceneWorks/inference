// Glimmer text RMS. For the pinned 128/6656-wide, vectorized FP32 reference
// reduction, one logical row has four contiguous accumulators in each of
// 32 lanes. Use the same row-local order even when native prefill/decode
// changes the number of rows in the launch. All products and sums are FP32;
// the weighted result narrows once. This kernel is separate from generic RMS.

typedef unsigned short bf16_t;

__device__ __forceinline__ float glimmer_rms_widen(float x) { return x; }
__device__ __forceinline__ float glimmer_rms_widen(bf16_t x) {
    return __uint_as_float((unsigned)x << 16);
}

template <typename T> struct GlimmerRmsCast;
template <> struct GlimmerRmsCast<float> {
    static __device__ __forceinline__ float narrow(float x) { return x; }
};
template <> struct GlimmerRmsCast<bf16_t> {
    static __device__ __forceinline__ bf16_t narrow(float x) {
        unsigned bits = __float_as_uint(x);
        if (isnan(x)) return (bf16_t)((bits >> 16) | 0x40u);
        return (bf16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
};

template <typename T>
__device__ __forceinline__ float glimmer_rms_scale(
    const T* values, unsigned width, float mean_factor, float eps)
{
    unsigned lane = threadIdx.x % 32;
    float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
    for (unsigned i = lane * 4; i < width; i += 128) {
        float a = glimmer_rms_widen(values[i]);
        float b = glimmer_rms_widen(values[i + 1]);
        float c = glimmer_rms_widen(values[i + 2]);
        float d = glimmer_rms_widen(values[i + 3]);
        sum0 = __fadd_rn(sum0, __fmul_rn(a, a));
        sum1 = __fadd_rn(sum1, __fmul_rn(b, b));
        sum2 = __fadd_rn(sum2, __fmul_rn(c, c));
        sum3 = __fadd_rn(sum3, __fmul_rn(d, d));
    }
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(sum0, sum1), sum2), sum3);
    for (int step = 16; step > 0; step >>= 1) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, step));
    }
    float mean = __fmul_rn(__shfl_sync(0xffffffff, sum, 0), mean_factor);
    return rsqrtf(__fadd_rn(mean, eps));
}

template <typename T>
__device__ __forceinline__ void glimmer_rms(
    const T* x, const float* weight, T* out, unsigned rows, unsigned width,
    float mean_factor, float eps)
{
    // Four independent row warps per CTA. The shape validator only accepts
    // whole 128-element groups, so all lanes have the same reduction extent.
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    unsigned lane = threadIdx.x % 32;
    unsigned long long offset = (unsigned long long)row * width;
    const T* values = x + offset;
    T* result = out + offset;
    float scale = glimmer_rms_scale(values, width, mean_factor, eps);
    for (unsigned col = lane; col < width; col += 32) {
        float weighted = __fmul_rn(__fmul_rn(glimmer_rms_widen(values[col]), scale), weight[col]);
        result[col] = GlimmerRmsCast<T>::narrow(weighted);
    }
}

extern "C" __global__ void glimmer_rms_bf16(
    const bf16_t* x, const float* weight, bf16_t* out,
    unsigned rows, unsigned width, float mean_factor, float eps)
{
    glimmer_rms(x, weight, out, rows, width, mean_factor, eps);
}

extern "C" __global__ void glimmer_rms_f32(
    const float* x, const float* weight, float* out,
    unsigned rows, unsigned width, float mean_factor, float eps)
{
    glimmer_rms(x, weight, out, rows, width, mean_factor, eps);
}

// The cast that Candle's kernels make from FP32 to BF16.
__device__ __forceinline__ bf16_t glimmer_bf16(float x) {
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
    return bits;
}

// One launch for the row-local steps between the Q or K product and attention: the norm above
// under a unit weight, the query scale where `scaled`, and the rotation unless `cos_table` is
// null. Each step rounds as its own launch does: to BF16 after the norm, after the scale and
// after the rotation. A row is one head of one token, and `tokens` counts the tokens that the
// tables describe. Sequences without tables of their own share them.
extern "C" __global__ void glimmer_qk_bf16(
    const bf16_t* x, const float* cos_table, const float* sin_table, bf16_t* out,
    unsigned rows, unsigned heads, unsigned tokens, unsigned scaled,
    float query_scale, float mean_factor, float eps)
{
    const unsigned width = 128;
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    unsigned lane = threadIdx.x % 32;
    unsigned long long offset = (unsigned long long)row * width;
    float scale = glimmer_rms_scale(x + offset, width, mean_factor, eps);
    // Columns 64 apart form a rotation pair, so a lane holds both.
    float values[4];
    for (unsigned i = 0; i < 4; i++) {
        float value = __fmul_rn(glimmer_rms_widen(x[offset + lane + 32 * i]), scale);
        value = glimmer_rms_widen(GlimmerRmsCast<bf16_t>::narrow(value));
        // Adding zero makes a negative zero positive, as the affine operation does.
        if (scaled) {
            value = glimmer_rms_widen(glimmer_bf16(__fadd_rn(__fmul_rn(value, query_scale), 0.f)));
        }
        values[i] = value;
    }
    unsigned long long angle = (unsigned long long)(row / heads % tokens) * width + lane;
    for (unsigned i = 0; i < 4; i++) {
        float value = values[i];
        if (cos_table) {
            float turned = i < 2 ? -values[i + 2] : values[i - 2];
            value = __fadd_rn(__fmul_rn(value, cos_table[angle + 32 * i]),
                              __fmul_rn(turned, sin_table[angle + 32 * i]));
        }
        out[offset + lane + 32 * i] = glimmer_bf16(value);
    }
}
