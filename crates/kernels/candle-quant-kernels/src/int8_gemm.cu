// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org — the fused int8 epilogue (int32 accumulators
// scaled in registers) follows comfy-kitchen `comfy_kitchen/backends/cuda/ops/cutlass_gemm_int8.cu`
// (PR#90 blob f7142fa41). Apache-2.0. Adapted for SceneWorks: new single-file code, no CUTLASS.
//
// Plain int8-weight GEMM with the row-wise dequantization folded in:
//
//   Y[m, n] = ((float(sum_k Qx[m,k] * Wq[n,k]) * xs[m]) * s_channel[n]) + bias[n]
//
//   Qx  int8 [M, K]  row-quantized activation      xs         f32 [M]  its row scales
//   Wq  int8 [N, K]  weight codes as stored        s_channel  f32 [N]  per-output-channel scales
//
// The int32 accumulation is exact (K * 128 * 128 < 2^31, checked on the host), so the result does
// not depend on summation order, and the epilogue repeats the reference's eager F32 operations
// unfused (__fmul_rn / __fadd_rn) with one rounding to the output dtype: bit-identical to a
// cuBLASLt IGEMM followed by `kitchen_int8.cu`'s epilogue, without writing and re-reading an
// [M, N] int32 intermediate.
//
// Tiling: a 128 (M) x 256 (N) output tile per 256-thread block, 8 warps as 2 x 4 of 64 x 64, whose
// 128 accumulators per thread are the register budget. K steps by 64 through a ring of three
// cp.async stages, so one barrier per step and the arithmetic never waits on memory. Shared rows
// are padded to 80 bytes, which puts the eight rows of an ldmatrix on distinct banks.
// `int8_attention_common.cuh` is prepended. Host side: int8_gemm.rs (the shared-memory size and the
// tile dimensions must agree).

#define I8G_BM 128
#define I8G_BN 256
#define I8G_BK 64
#define I8G_LDS 80
#define I8G_STAGES 3
#define I8G_STAGE_BYTES ((I8G_BM + I8G_BN) * I8G_LDS)
#define I8G_THREADS 256
#define I8G_NT (I8G_BN / 32)

// The saturating form of `ia_mma_s8`. No accumulator can reach the int32 limits here (see above), so
// the value is the same; what differs is the generated code. The assembler keeps saturating mma in
// program order, which preserves the operand reuse the tile loop below is written for, and issues
// them closer together.
__device__ __forceinline__ void i8g_mma(int* c, const u32* a, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite {%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// `ia_cp16` that fills the whole 128-byte L2 line: the other half is the next K tile's.
__device__ __forceinline__ void i8g_cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 ::"r"(ia_smem(dst)), "l"(src), "r"(bytes));
}

// One rounding of `v` to BF16 (`dtype` 1) or F16.
__device__ __forceinline__ u16 i8g_round16(float v, int dtype) {
    if (dtype == 1) {
        const u32 u = __float_as_uint(v);
        if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);
        return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

extern "C" __global__ void __launch_bounds__(I8G_THREADS, 1) int8_weight_gemm(
    const i8* __restrict__ qx, const float* __restrict__ xs, const i8* __restrict__ weight,
    const float* __restrict__ s_channel, const float* __restrict__ bias, void* __restrict__ out,
    int M, int N, int K, int has_bias, int out_dtype)
{
    extern __shared__ __align__(16) i8 smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int g = lane >> 2, t4 = lane & 3;
    const int bm0 = blockIdx.y * I8G_BM, bn0 = blockIdx.x * I8G_BN;
    const int ktiles = K / I8G_BK;

    int acc[4][I8G_NT][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < I8G_NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    // Stage one K tile of `rows` rows of `src` (16-byte chunks, zero past `live` rows).
    auto load = [&](i8* dst, const i8* src, int row0, int live, int rows, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int chunk = tid + i * I8G_THREADS;
            if (chunk >= rows * 4) break;
            const int r = chunk >> 2, c = (chunk & 3) * 16, row = row0 + r;
            const bool in = row < live;
            i8g_cp16(dst + r * I8G_LDS + c, src + (i64)(in ? row : 0) * K + kt * I8G_BK + c,
                     in ? 16 : 0);
        }
    };
    auto load_tile = [&](int kt) {
        if (kt < ktiles) {
            i8* stage = smem + (kt % I8G_STAGES) * I8G_STAGE_BYTES;
            load(stage, qx, bm0, M, I8G_BM, kt);
            load(stage + I8G_BM * I8G_LDS, weight, bn0, N, I8G_BN, kt);
        }
        ia_commit();
    };

    // The fragments of one 32-wide k-step: four 16-row A tiles and the eight 8-column B tiles.
    struct Fragments {
        u32 a[4][4], b[I8G_NT / 2][4];
    };
    auto load_fragments = [&](Fragments& f, int kt, int ks) {
        const i8* stage = smem + (kt % I8G_STAGES) * I8G_STAGE_BYTES + ks * 32;
        const i8* a = stage + warp_m * 64 * I8G_LDS;
        const i8* b = stage + (I8G_BM + warp_n * I8G_NT * 8) * I8G_LDS;
        // Lanes 0-7 / 8-15 / 16-23 / 24-31 address (rows 0-7, k 0-15), (rows 8-15, k 0-15),
        // (rows 0-7, k 16-31), (rows 8-15, k 16-31): the A fragment order of m16n8k32.
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            ia_ldm4(f.a[mt], a + (mt * 16 + (lane & 15)) * I8G_LDS + (lane >> 4) * 16);
        // Two n-tiles per load: (tile 0, k 0-15), (tile 0, k 16-31), (tile 1, ..), (tile 1, ..).
#pragma unroll
        for (int nt = 0; nt < I8G_NT / 2; ++nt)
            ia_ldm4(f.b[nt], b + (nt * 16 + (lane >> 4) * 8 + (lane & 7)) * I8G_LDS
                                 + ((lane >> 3) & 1) * 16);
    };
    // Snake over the m-tiles: consecutive mma share a fragment, which then comes from the operand
    // reuse cache instead of the register file.
    auto multiply = [&](const Fragments& f, int nt0, int nt1) {
#pragma unroll
        for (int nt = nt0; nt < nt1; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int mt = (nt & 1) ? 3 - i : i;
                const u32* bt = f.b[nt >> 1] + 2 * (nt & 1);
                i8g_mma(acc[mt][nt], f.a[mt], bt[0], bt[1]);
            }
    };

#pragma unroll
    for (int kt = 0; kt < I8G_STAGES - 1; ++kt) load_tile(kt);
    ia_wait<I8G_STAGES - 2>();
    __syncthreads();
    // Software-pipelined: the barrier and the prefetch sit inside the multiply, after both k-steps of
    // tile `kt` have left shared memory, so the tensor cores keep draining registers across them.
    Fragments f0, f1;
    load_fragments(f0, 0, 0);
    for (int kt = 0; kt < ktiles; ++kt) {
        load_fragments(f1, kt, 1);
        multiply(f0, 0, 2);
        load_tile(kt + I8G_STAGES - 1);  // into the stage of tile `kt - 1`, released by the last barrier
        ia_wait<I8G_STAGES - 2>();       // tile `kt + 1` has arrived
        __syncthreads();                 // and every warp has read all of tile `kt`
        multiply(f0, 2, I8G_NT);
        multiply(f1, 0, I8G_NT - 2);
        load_fragments(f0, kt + 1, 0);   // (a stale stage after the last tile; never multiplied)
        multiply(f1, I8G_NT - 2, I8G_NT);
    }

    // Epilogue, 64 rows at a time: the accumulators go to the shared memory the K stages no longer
    // need, then one short loop scales them and writes whole 32-byte runs. Scaling straight from the
    // registers would unroll to 256 copies of it, and a block runs its epilogue once, so fetching
    // that code costs as much as the multiply.
    int* tile = reinterpret_cast<int*>(smem);
    const bool chunked = N % 8 == 0;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
#pragma unroll
        for (int m2 = 0; m2 < 2; ++m2)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = warp_m * 32 + m2 * 16 + half * 8 + g;
#pragma unroll
                for (int nt = 0; nt < I8G_NT; ++nt) {
                    const int* c = acc[m2 * 2 + pass][nt] + half * 2;
                    *reinterpret_cast<int2*>(tile + r * I8G_BN + (warp_n * I8G_NT + nt) * 8 + t4 * 2) =
                        make_int2(c[0], c[1]);
                }
            }
        __syncthreads();
        // Eight columns per thread, so a warp writes one row's 256.
        for (int i = tid; i < 64 * (I8G_BN / 8); i += I8G_THREADS) {
            const int r = i / (I8G_BN / 8), c = (i % (I8G_BN / 8)) * 8;
            // Local row r is m-tile `2 * ((r >> 4) & 1) + pass` of warp row `r >> 5`.
            const int row = bm0 + (r >> 4) * 32 + pass * 16 + (r & 15), col = bn0 + c;
            if (row >= M || col >= N) continue;
            const float xsr = xs[row];
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = 0.0f;
                if (col + e < N) {
                    v[e] = __fmul_rn(__int2float_rn(tile[r * I8G_BN + c + e]), xsr);
                    v[e] = __fmul_rn(v[e], s_channel[col + e]);
                    if (has_bias) v[e] = __fadd_rn(v[e], bias[col + e]);
                }
            }
            const i64 o = (i64)row * N + col;
            if (out_dtype == 0) {
                float* dst = reinterpret_cast<float*>(out) + o;
                if (chunked) {
                    reinterpret_cast<float4*>(dst)[0] = make_float4(v[0], v[1], v[2], v[3]);
                    reinterpret_cast<float4*>(dst)[1] = make_float4(v[4], v[5], v[6], v[7]);
                } else {
                    for (int e = 0; e < 8 && col + e < N; ++e) dst[e] = v[e];
                }
            } else {
                u16* dst = reinterpret_cast<u16*>(out) + o;
                u32 w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    w[e] = (u32)i8g_round16(v[2 * e], out_dtype)
                        | ((u32)i8g_round16(v[2 * e + 1], out_dtype) << 16);
                if (chunked) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
                } else {
                    for (int e = 0; e < 8 && col + e < N; ++e)
                        dst[e] = (u16)(w[e >> 1] >> (16 * (e & 1)));
                }
            }
        }
    }
}
