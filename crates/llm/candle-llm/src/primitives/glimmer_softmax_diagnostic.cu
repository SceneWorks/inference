// Glimmer manual proof only. For finite FP32 scores and 32 <= K <= 2048,
// ATen 2.11 PersistentSoftmax.cuh and Candle reduce in the same order:
// lane + 32*i followed by XOR 16/8/4/2/1. Preserve the operands of the
// final division for independent replay of both normalizations.
extern "C" __global__ void glimmer_divide(
    const float *x, float *dst, float *sample, unsigned rows, unsigned k, unsigned capture
) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    x += row * k;
    dst += row * k;
    float peak = x[lane];
    for (unsigned j = lane + 32; j < k; j += 32)
        peak = fmaxf(peak, x[j]);
    for (unsigned d = 16; d; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float sum = 0.0f;
    for (unsigned j = lane; j < k; j += 32) {
        float e = expf(x[j] - peak);
        sum = __fadd_rn(sum, e);
        dst[j] = e;
        if (row < capture) sample[row * (k + 1) + j] = e;
    }
    for (unsigned d = 16; d; d /= 2)
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, d));
    if (row < capture && !lane) sample[row * (k + 1) + k] = sum;
    for (unsigned j = lane; j < k; j += 32)
        dst[j] = __fdiv_rn(dst[j], sum);
}
