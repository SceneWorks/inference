
// Only compiled for the manual proof feature. One FP32 scale per actual row.
extern "C" __global__ void glimmer_rms_scales(
    const float* x, float* out, unsigned rows, unsigned width, float mean_factor, float eps)
{
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    float scale = glimmer_rms_scale(x + (unsigned long long)row * width, width, mean_factor, eps);
    if (threadIdx.x % 32 == 0) out[row] = scale;
}
