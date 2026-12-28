// PyTorch 2.11 CUDA uses division for both persistent and block softmax.
// Keep Candle's one-warp-per-row reduction even for K > 2048, where
// ATen can choose a different reduction tree. A diagnostic instantiation
// records the numerator and denominator of each sampled row instead.
template<bool Record>
__device__ __forceinline__ void glimmer_row(
    const float *x, float *dst, unsigned rows, unsigned k
) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    x += row * k;
    dst += row * (k + Record);
    float peak = x[lane < k ? lane : 0];
    for (unsigned j = lane + 32; j < k; j += 32)
        peak = fmaxf(peak, x[j]);
    for (unsigned d = 16; d; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float sum = 0.0f;
    for (unsigned j = lane; j < k; j += 32) {
        float e = expf(x[j] - peak);
        sum = __fadd_rn(sum, e);
        dst[j] = e;
    }
    for (unsigned d = 16; d; d /= 2)
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, d));
    if (Record) {
        if (!lane) dst[k] = sum;
        return;
    }
    for (unsigned j = lane; j < k; j += 32)
        dst[j] = __fdiv_rn(dst[j], sum);
}

extern "C" __global__ void glimmer_softmax(
    const float *x, float *dst, unsigned rows, unsigned k
) {
    glimmer_row<false>(x, dst, rows, k);
}
