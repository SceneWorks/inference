// MMQ quantize kernel: f32 -> block_q8_1_mmq
// Adapted from llama.cpp quantize.cu

#include "mmq_common.cuh"
#include "mmq_gguf.cuh"

#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

template <mmq_q8_1_ds_layout ds_layout, bool strict_q8_1 = false>
static __global__ void quantize_mmq_q8_1(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t i00 = i0;
    const int64_t i01 = ids ? ids[i1] : i1;
    const int64_t i02 = i2;
    const int64_t i03 = i3;

    const float4 * x4 = (const float4 *) x;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
    const int64_t ib  = ib0 + (i0 / (4*QK8_1))*ne1 + blockIdx.x;                    // block index in channel
    const int64_t iqs = i0 % (4*QK8_1);                                             // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? x4[(i03*s03 + i02*s02 + i01*s01 + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float sum;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        }
    }

    static_assert(!strict_q8_1 || ds_layout == MMQ_Q8_1_DS_LAYOUT_D4);
    const float d_inv = strict_q8_1 ? 0.0f : 127.0f / amax;
    const float scale = strict_q8_1 ? amax / 127.0f : 0.0f;
    char4 q;
    if constexpr (strict_q8_1) {
        // Same as MMVQ: round away using the unrounded scale, then store
        // the binary16 scale (widened into the existing D4 slot).
        q.x = amax == 0.0f ? 0 : (int8_t)roundf(xi.x / scale);
        q.y = amax == 0.0f ? 0 : (int8_t)roundf(xi.y / scale);
        q.z = amax == 0.0f ? 0 : (int8_t)roundf(xi.z / scale);
        q.w = amax == 0.0f ? 0 : (int8_t)roundf(xi.w / scale);
    } else {
        q.x = roundf(xi.x*d_inv);
        q.y = roundf(xi.y*d_inv);
        q.z = roundf(xi.z*d_inv);
        q.w = roundf(xi.w*d_inv);
    }

    // Write back 4 int8 values as a single 32 bit value for better memory bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }

        y[ib].d2s6[2 + iqs/16] = sum;

        if (iqs % 64 != 0) {
            return;
        }

        const float d = 1.0f / d_inv;

        y[ib].d2s6[iqs/64] = d;

        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    const float d = strict_q8_1 ? __half2float(__float2half_rn(scale)) : 1.0f / d_inv;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

// C-linkage quantize launchers

template <bool strict_q8_1>
static void launch_mmq_quantize_q8_1_D4_impl(
    const void *x_f32, const int32_t *ids, void *vy, int type_x,
    int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, void *stream) {
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, strict_q8_1>
        <<<num_blocks, block_size, 0, (cudaStream_t)stream>>>(
            (const float *)x_f32, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
}

extern "C" void launch_mmq_quantize_q8_1_D4(
    const void *x_f32, const int32_t *ids, void *vy, int type_x,
    int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, void *stream) {
    launch_mmq_quantize_q8_1_D4_impl<false>(x_f32, ids, vy, type_x, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
}

extern "C" void launch_mmq_quantize_q8_1_D4_strict(
    const void *x_f32, const int32_t *ids, void *vy, int type_x,
    int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, void *stream) {
    launch_mmq_quantize_q8_1_D4_impl<true>(x_f32, ids, vy, type_x, ne00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
}

extern "C" void launch_mmq_quantize_q8_1_DS4(
    const void *x_f32, const int32_t *ids, void *vy, int type_x,
    int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, void *stream) {
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>
        <<<num_blocks, block_size, 0, (cudaStream_t)stream>>>(
            (const float *)x_f32, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
}

extern "C" void launch_mmq_quantize_q8_1_D2S6(
    const void *x_f32, const int32_t *ids, void *vy, int type_x,
    int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, void *stream) {
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>
        <<<num_blocks, block_size, 0, (cudaStream_t)stream>>>(
            (const float *)x_f32, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
}

extern "C" int require_mmq_q8_1_d4() {
    cudaFuncAttributes attr;
    return cudaFuncGetAttributes(&attr, (const void *)quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, true>);
}
