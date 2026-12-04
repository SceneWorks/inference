// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org — derived from comfy-kitchen
// `int8_linear.cu::quantize_int8_rowwise_convrot_kernel` (https://github.com/Comfy-Org/comfy-kitchen).
// Apache-2.0; see the crate NOTICE.
// sc-26683: Kitchen f8b7e97a1418d2e529bd5405fbf86312be198ae6 rowwise semantics.
// The input is the ConvRot-rotated row. It may arrive already rounded to the source dtype (the S4
// ConvRot INT8 codec, whose authority rotates in the Python/dense path) or as the pinned F32 FHT
// output (W4A8, whose authority fuses the butterfly into this kernel) — `source_round` below is
// idempotent, so the identical scale/quotient rounding applies either way.
__device__ float source_round(float x, int dtype) {
    if (dtype == 1) {
        unsigned int u = __float_as_uint(x);
        if ((u & 0x7fffffffU) > 0x7f800000U) return x;
        u += 0x7fffU + ((u >> 16) & 1U);
        return __uint_as_float(u & 0xffff0000U);
    }
    if (dtype == 2) {
        unsigned short h;
        float y;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
        asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(h));
        return y;
    }
    return x;
}
extern "C" __global__ void kitchen_int8_quantize(
    const float* x, unsigned char* q, float* scales, int k, int dtype) {
    __shared__ float peaks[256];
    int tid = threadIdx.x;
    unsigned long long offset = (unsigned long long)blockIdx.x * k;
    float peak = 0.0f;
    for (int j=tid;j<k;j+=256) peak=fmaxf(peak,fabsf(x[offset+j]));
    peaks[tid]=peak;
    __syncthreads();
    for (int stride=128;stride;stride/=2) {
        if(tid<stride) peaks[tid]=fmaxf(peaks[tid],peaks[tid+stride]);
        __syncthreads();
    }
    float limit=dtype==1 ? 3.38953139e38f : dtype==2 ? 65504.0f : 3.402823466e38f;
    float scale=fmaxf(fminf(peaks[0],limit)*(1.0f/127.0f),1.0e-30f);
    if(tid==0) scales[blockIdx.x]=scale;
    float divisor=source_round(scale,dtype);
    for (int j=tid;j<k;j+=256) {
        // int8_linear.cu `quant_div_float_to_float<T>`: the numerator is rounded to the source
        // dtype, THEN divided by the dtype-rounded scale, then the quotient is rounded again.
        float z=source_round(source_round(x[offset+j],dtype)/divisor,dtype);
        float rounded=fminf(127.0f,fmaxf(-128.0f,nearbyintf(z)));
        q[offset+j]=(unsigned char)(signed char)rounded;
    }
}

// ---------------------------------------------------------------------------------------------
// The INT8 epilogue in one launch: `((float)acc * sx[row]) * sw[col] [+ bias[col]]`, each step one
// rounded binary32 operation, then ONE rounding to the output dtype. One block per row.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void kci_store(void* p, int dt, unsigned long long i, float v) {
    // `v` is already a `dt` value for the 16-bit dtypes (the caller `source_round`s it).
    if (dt == 1) {
        ((unsigned short*)p)[i] = (unsigned short)(__float_as_uint(v) >> 16);
    } else if (dt == 2) {
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
        ((unsigned short*)p)[i] = h;
    } else {
        ((float*)p)[i] = v;
    }
}

extern "C" __global__ void kitchen_int8_epilogue(
    const int* acc, const float* sx, const float* sw, const float* bias, void* out, int n,
    int dtype) {
    const unsigned long long offset = (unsigned long long)blockIdx.x * n;
    const float s = sx[blockIdx.x];
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float v = __fmul_rn(__fmul_rn((float)acc[offset + j], s), sw[j]);
        if (bias) v = __fadd_rn(v, bias[j]);
        kci_store(out, dtype, offset + j, source_round(v, dtype));
    }
}
