// Fixed-order matrix products for one to eight activation rows (SW-7689).
//
// Compiled at runtime through the nvrtc compile-once seam (`nvrtc.rs`): builtins only, no headers.
//
// ROW CONTRACT. One launch multiplies up to eight activation rows by one matrix and reads every
// weight once. A result depends only on its own activation row and its own weights:
//   * each (output, activation row) pair has its own FP32 accumulator;
//   * the lane that adds an element is fixed by the element's index, never by the row count:
//     lane = (index / SPAN) % 32, in ascending index order;
//   * every step is an explicit `fmaf`, which rounds once, and the lanes join through one fixed
//     xor-shuffle tree of `__fadd_rn`, which the compiler may not contract;
//   * the FP32 sum rounds once to BF16.
// The row count selects a compiled variant (`M` = 1, 2, 4 or 8), which only changes how many
// accumulators a thread holds. A variant larger than the launch repeats row 0 and stores nothing
// for the spare rows.
//
// The dense order is that of `moe_gemv_dense_bf16`, the Q8_0 order that of `moe_gemv_q8_0_f32`.
//
// A weight format supplies one struct (`DenseBf16`, `Q8Blocks`): `SPAN` consecutive elements a
// lane owns, the byte length of a row, and the exact FP32 value of eight elements at a time.

typedef unsigned short u16;

#define BLOCK_GEMV_WARPS 4
// Outputs one warp accumulates. An activation row is read once for all of them, so M activation
// rows add M / BLOCK_GEMV_OUTPUTS of a BF16 matrix's own traffic.
#define BLOCK_GEMV_OUTPUTS 4

static __device__ __forceinline__ float bf16_to_f32(u16 h) {
  return __uint_as_float(((unsigned int)h) << 16);
}

// Round-to-nearest-even, NaN stays a quiet NaN.
static __device__ __forceinline__ u16 f32_to_bf16(float f) {
  unsigned int u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return (u16)((u >> 16) | 0x0040u);
  }
  unsigned int lsb = (u >> 16) & 1u;
  return (u16)((u + 0x7fffu + lsb) >> 16);
}

static __device__ __forceinline__ void store(u16 *p, float v) { *p = f32_to_bf16(v); }
static __device__ __forceinline__ void store(float *p, float v) { *p = v; }

// Element `i` (0..8) of eight BF16 values.
static __device__ __forceinline__ float bf16_at(const uint4 &v, int i) {
  const unsigned int pair = i < 2 ? v.x : i < 4 ? v.y : i < 6 ? v.z : v.w;
  return __uint_as_float((i & 1) ? (pair & 0xffff0000u) : (pair << 16));
}

struct DenseBf16 {
  static const int SPAN = 8;
  typedef uint4 Eight;
  static __device__ __forceinline__ size_t row_bytes(int k) { return (size_t)k * 2; }
  static __device__ __forceinline__ Eight load(const unsigned char *row, int c) {
    return *(const uint4 *)(row + (size_t)c * 2);
  }
  static __device__ __forceinline__ float value(const Eight &w, int i) { return bf16_at(w, i); }
};

// Q8_0: 34-byte blocks {f16 scale, int8 codes[32]}. `code * scale` is exact in FP32. Blocks are
// only two-byte aligned, so they are read as 16-bit words.
struct Q8Blocks {
  static const int SPAN = 32;
  struct Eight {
    unsigned int codes[2];
    float scale;
  };
  static __device__ __forceinline__ size_t row_bytes(int k) { return (size_t)(k / 32) * 34; }
  static __device__ __forceinline__ Eight load(const unsigned char *row, int c) {
    const u16 *block = (const u16 *)(row + (size_t)(c / 32) * 34);
    const u16 *codes = block + 1 + (c % 32) / 2;
    Eight w;
    w.codes[0] = (unsigned int)codes[0] | ((unsigned int)codes[1] << 16);
    w.codes[1] = (unsigned int)codes[2] | ((unsigned int)codes[3] << 16);
    float scale;
    asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(block[0]));
    w.scale = scale;
    return w;
  }
  static __device__ __forceinline__ float value(const Eight &w, int i) {
    const int code = (int)(signed char)((w.codes[i / 4] >> (8 * (i % 4))) & 0xffu);
    return __fmul_rn((float)code, w.scale);
  }
};

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

// weights: n rows of k elements   x: [rows, k] BF16, 16-byte aligned   y: [rows, n]
// k is a multiple of W::SPAN. One block serves BLOCK_GEMV_WARPS * BLOCK_GEMV_OUTPUTS outputs.
template <typename W, int M, typename Out>
static __device__ __forceinline__ void block_gemv(const unsigned char *__restrict__ weights,
                                                  const u16 *__restrict__ x, Out *__restrict__ y,
                                                  int n, int k, int rows) {
  const int lane = threadIdx.x & 31;
  const int first = (blockIdx.x * BLOCK_GEMV_WARPS + (threadIdx.x >> 5)) * BLOCK_GEMV_OUTPUTS;
  if (first >= n) return;  // the whole warp

  const unsigned char *w_row[BLOCK_GEMV_OUTPUTS];
#pragma unroll
  for (int o = 0; o < BLOCK_GEMV_OUTPUTS; ++o) {
    // Past the last output: repeat the first one, never stored.
    w_row[o] = weights + (size_t)(first + o < n ? first + o : first) * W::row_bytes(k);
  }
  const u16 *x_row[M];
  float acc[BLOCK_GEMV_OUTPUTS][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    x_row[m] = x + (size_t)(m < rows ? m : 0) * (size_t)k;
#pragma unroll
    for (int o = 0; o < BLOCK_GEMV_OUTPUTS; ++o) acc[o][m] = 0.0f;
  }

  for (int span = lane * W::SPAN; span < k; span += 32 * W::SPAN) {
#pragma unroll
    for (int part = 0; part < W::SPAN; part += 8) {
      const int c = span + part;
      typename W::Eight w[BLOCK_GEMV_OUTPUTS];
      uint4 xv[M];
#pragma unroll
      for (int o = 0; o < BLOCK_GEMV_OUTPUTS; ++o) w[o] = W::load(w_row[o], c);
#pragma unroll
      for (int m = 0; m < M; ++m) xv[m] = *(const uint4 *)(x_row[m] + c);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int o = 0; o < BLOCK_GEMV_OUTPUTS; ++o) {
          const float wi = W::value(w[o], i);
#pragma unroll
          for (int m = 0; m < M; ++m) acc[o][m] = fmaf(wi, bf16_at(xv[m], i), acc[o][m]);
        }
      }
    }
  }

#pragma unroll
  for (int o = 0; o < BLOCK_GEMV_OUTPUTS; ++o) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float sum = warp_sum(acc[o][m]);
      if (lane == 0 && m < rows && first + o < n) {
        store(y + (size_t)m * (size_t)n + first + o, sum);
      }
    }
  }
}

#define BLOCK_GEMV_ENTRY(NAME, W, OUT, M)                                                        \
  extern "C" __global__ void __launch_bounds__(BLOCK_GEMV_WARPS * 32) NAME##_##M(               \
      const unsigned char *__restrict__ weights, const u16 *__restrict__ x,                     \
      OUT *__restrict__ y, int n, int k, int rows) {                                            \
    block_gemv<W, M, OUT>(weights, x, y, n, k, rows);                                           \
  }
#define BLOCK_GEMV_ENTRIES(NAME, W, OUT)                                                         \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 1)                                                             \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 2)                                                             \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 4)                                                             \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 8)

BLOCK_GEMV_ENTRIES(block_gemv_bf16, DenseBf16, u16)
BLOCK_GEMV_ENTRIES(block_gemv_q8_0, Q8Blocks, u16)

// ---------------------------------------------------------------------------------------------
// An FP32 LoRA residual on a rounded BF16 base product, in two launches. The factors keep their
// resident transposed layout: a [k, rank], b [rank, n]. The row contract above holds here too.
// ---------------------------------------------------------------------------------------------

#define BLOCK_LORA_THREADS 256
#define BLOCK_LORA_WARPS (BLOCK_LORA_THREADS / 32)
// Factor elements a thread loads before it uses any of them.
#define BLOCK_LORA_UNROLL 8

// t = x @ a, one block per rank column. Thread i % 256 adds input i in ascending order; the lanes
// join through the xor tree, then the warps in ascending order.  x: [rows, k]   t: [rows, rank]
template <int M>
static __device__ __forceinline__ void lora_down(const u16 *__restrict__ x,
                                                 const float *__restrict__ a,
                                                 float *__restrict__ t, int k, int rank, int rows) {
  __shared__ float warps[BLOCK_LORA_WARPS][M];
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;
  for (int i0 = tid; i0 < k; i0 += BLOCK_LORA_THREADS * BLOCK_LORA_UNROLL) {
    float w[BLOCK_LORA_UNROLL];
    float v[BLOCK_LORA_UNROLL][M];
#pragma unroll
    for (int u = 0; u < BLOCK_LORA_UNROLL; ++u) {
      const int i = i0 + u * BLOCK_LORA_THREADS < k ? i0 + u * BLOCK_LORA_THREADS : i0;
      w[u] = a[(size_t)i * (size_t)rank + r];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        v[u][m] = bf16_to_f32(x[(size_t)(m < rows ? m : 0) * (size_t)k + i]);
      }
    }
#pragma unroll
    for (int u = 0; u < BLOCK_LORA_UNROLL; ++u) {
      if (i0 + u * BLOCK_LORA_THREADS < k) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(w[u], v[u][m], acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float sum = warp_sum(acc[m]);
    if ((tid & 31) == 0) warps[tid >> 5][m] = sum;
  }
  __syncthreads();
  if (tid < rows) {
    float sum = warps[0][tid];
#pragma unroll
    for (int w = 1; w < BLOCK_LORA_WARPS; ++w) sum = __fadd_rn(sum, warps[w][tid]);
    t[(size_t)tid * (size_t)rank + r] = sum;
  }
}

// residual = (t @ b) * scale, y = BF16(base + residual). One thread per output adds the ranks in
// ascending order.  t: [rows, rank]   base, residual, y: [rows, n]
template <int M>
static __device__ __forceinline__ void lora_up(const float *__restrict__ t,
                                               const float *__restrict__ b,
                                               const u16 *__restrict__ base,
                                               float *__restrict__ residual, u16 *__restrict__ y,
                                               float scale, int n, int rank, int rows) {
  const int o = blockIdx.x * BLOCK_LORA_THREADS + threadIdx.x;
  if (o >= n) return;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;
  for (int r0 = 0; r0 < rank; r0 += BLOCK_LORA_UNROLL) {
    float w[BLOCK_LORA_UNROLL];
    float v[BLOCK_LORA_UNROLL][M];
#pragma unroll
    for (int u = 0; u < BLOCK_LORA_UNROLL; ++u) {
      const int r = r0 + u < rank ? r0 + u : r0;
      w[u] = b[(size_t)r * (size_t)n + o];
#pragma unroll
      for (int m = 0; m < M; ++m) v[u][m] = t[(size_t)(m < rows ? m : 0) * (size_t)rank + r];
    }
#pragma unroll
    for (int u = 0; u < BLOCK_LORA_UNROLL; ++u) {
      if (r0 + u < rank) {
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(w[u], v[u][m], acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if (m < rows) {
      const size_t at = (size_t)m * (size_t)n + o;
      const float update = __fmul_rn(acc[m], scale);
      residual[at] = update;
      y[at] = f32_to_bf16(__fadd_rn(bf16_to_f32(base[at]), update));
    }
  }
}

#define BLOCK_LORA_ENTRIES(M)                                                                    \
  extern "C" __global__ void __launch_bounds__(BLOCK_LORA_THREADS) block_lora_down_##M(         \
      const u16 *__restrict__ x, const float *__restrict__ a, float *__restrict__ t, int k,     \
      int rank, int rows) {                                                                     \
    lora_down<M>(x, a, t, k, rank, rows);                                                       \
  }                                                                                             \
  extern "C" __global__ void __launch_bounds__(BLOCK_LORA_THREADS) block_lora_up_##M(           \
      const float *__restrict__ t, const float *__restrict__ b, const u16 *__restrict__ base,   \
      float *__restrict__ residual, u16 *__restrict__ y, float scale, int n, int rank,          \
      int rows) {                                                                               \
    lora_up<M>(t, b, base, residual, y, scale, n, rank, rows);                                  \
  }

BLOCK_LORA_ENTRIES(1)
BLOCK_LORA_ENTRIES(2)
BLOCK_LORA_ENTRIES(4)
BLOCK_LORA_ENTRIES(8)
