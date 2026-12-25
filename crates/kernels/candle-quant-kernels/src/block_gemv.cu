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
// A weight format supplies one struct (`DenseBf16`, `Q8Blocks`, `Int4Groups`): `SPAN` consecutive
// elements a lane owns, where a row starts, and the FP32 value of eight elements at a time.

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

static __device__ __forceinline__ float f16_to_f32(u16 h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

struct DenseBf16 {
  static const int SPAN = 8;
  typedef uint4 Eight;
  typedef const unsigned char *Row;
  const unsigned char *data;
  __device__ __forceinline__ Row row(int o, int k) const { return data + (size_t)o * k * 2; }
  static __device__ __forceinline__ Eight load(Row row, int c) {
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
  typedef const unsigned char *Row;
  const unsigned char *data;
  __device__ __forceinline__ Row row(int o, int k) const {
    return data + (size_t)o * ((size_t)(k / 32) * 34);
  }
  static __device__ __forceinline__ Eight load(Row row, int c) {
    const u16 *block = (const u16 *)(row + (size_t)(c / 32) * 34);
    const u16 *codes = block + 1 + (c % 32) / 2;
    Eight w;
    w.codes[0] = (unsigned int)codes[0] | ((unsigned int)codes[1] << 16);
    w.codes[1] = (unsigned int)codes[2] | ((unsigned int)codes[3] << 16);
    w.scale = f16_to_f32(block[0]);
    return w;
  }
  static __device__ __forceinline__ float value(const Eight &w, int i) {
    const int code = (int)(signed char)((w.codes[i / 4] >> (8 * (i % 4))) & 0xffu);
    return __fmul_rn((float)code, w.scale);
  }
};

// Four-bit codes, the lower nibble first, with an F16 scale and offset for every 256 elements. The
// value is the BF16 number (code + offset) * scale, rounded in FP32 at each step and then once
// to BF16. One round of 32 lanes covers one group.
struct Int4Groups {
  static const int SPAN = 8;
  static const int GROUP = 256;
  struct Eight {
    unsigned int codes;
    float scale, offset;
  };
  struct Row {
    const unsigned char *codes;
    const u16 *scales, *offsets;
  };
  const unsigned char *codes;
  const u16 *scales, *offsets;
  __device__ __forceinline__ Row row(int o, int k) const {
    const size_t group = (size_t)o * (k / GROUP);
    const Row r = {codes + (size_t)o * (k / 2), scales + group, offsets + group};
    return r;
  }
  static __device__ __forceinline__ Eight load(const Row &row, int c) {
    Eight w;
    w.codes = *(const unsigned int *)(row.codes + c / 2);
    w.scale = f16_to_f32(row.scales[c / GROUP]);
    w.offset = f16_to_f32(row.offsets[c / GROUP]);
    return w;
  }
  static __device__ __forceinline__ float value(const Eight &w, int i) {
    const float code = (float)((w.codes >> (4 * i)) & 15u);
    return bf16_to_f32(f32_to_bf16(__fmul_rn(__fadd_rn(code, w.offset), w.scale)));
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
// scales: one factor of each row's FP32 sum, or null.
// k is a multiple of W::SPAN. One block serves BLOCK_GEMV_WARPS * BLOCK_GEMV_OUTPUTS outputs.
template <typename W, int M, typename Out>
static __device__ __forceinline__ void block_gemv(const W weights, const u16 *__restrict__ x,
                                                  Out *__restrict__ y, const float *scales, int n,
                                                  int k, int rows) {
  const int lane = threadIdx.x & 31;
  const int first = (blockIdx.x * BLOCK_GEMV_WARPS + (threadIdx.x >> 5)) * BLOCK_GEMV_OUTPUTS;
  if (first >= n) return;  // the whole warp

  typename W::Row w_row[BLOCK_GEMV_OUTPUTS];
#pragma unroll
  for (int o = 0; o < BLOCK_GEMV_OUTPUTS; ++o) {
    // Past the last output: repeat the first one, never stored.
    w_row[o] = weights.row(first + o < n ? first + o : first, k);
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
        store(y + (size_t)m * (size_t)n + first + o, scales ? __fmul_rn(sum, scales[m]) : sum);
      }
    }
  }
}

#define BLOCK_GEMV_ENTRY(NAME, W, OUT, M)                                                        \
  extern "C" __global__ void __launch_bounds__(BLOCK_GEMV_WARPS * 32) NAME##_##M(               \
      const unsigned char *__restrict__ weights, const u16 *__restrict__ x,                     \
      OUT *__restrict__ y, int n, int k, int rows) {                                            \
    const W w = {weights};                                                                      \
    block_gemv<W, M, OUT>(w, x, y, 0, n, k, rows);                                              \
  }
#define BLOCK_GEMV_ENTRIES(NAME, W, OUT)                                                         \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 1)                                                             \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 2)                                                             \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 4)                                                             \
  BLOCK_GEMV_ENTRY(NAME, W, OUT, 8)

BLOCK_GEMV_ENTRIES(block_gemv_bf16, DenseBf16, u16)
BLOCK_GEMV_ENTRIES(block_gemv_q8_0, Q8Blocks, u16)

#define BLOCK_GEMV_INT4_ENTRY(M)                                                                 \
  extern "C" __global__ void __launch_bounds__(BLOCK_GEMV_WARPS * 32) block_gemv_int4_##M(      \
      const unsigned char *codes, const u16 *scales, const u16 *offsets,                        \
      const u16 *__restrict__ x, u16 *__restrict__ y, const float *row_scales, int n, int k,    \
      int rows) {                                                                               \
    const Int4Groups w = {codes, scales, offsets};                                              \
    block_gemv<Int4Groups, M, u16>(w, x, y, row_scales, n, k, rows);                            \
  }

BLOCK_GEMV_INT4_ENTRY(1)
BLOCK_GEMV_INT4_ENTRY(2)
BLOCK_GEMV_INT4_ENTRY(4)
BLOCK_GEMV_INT4_ENTRY(8)

// The BF16 values of an INT4 matrix, which the products above decode in registers, for a prompt's
// cuBLAS product. One thread writes eight elements.  out: [n, k] BF16 or FP32
#define BLOCK_DECODE_THREADS 256

template <typename Out>
static __device__ __forceinline__ void decode_int4(const Int4Groups weights, Out *__restrict__ out,
                                                   int n, int k) {
  const size_t eight = (size_t)blockIdx.x * BLOCK_DECODE_THREADS + threadIdx.x;
  const size_t width = k / 8;
  if (eight >= (size_t)n * width) return;
  const int c = (int)(eight % width) * 8;
  const Int4Groups::Eight w = Int4Groups::load(weights.row((int)(eight / width), k), c);
#pragma unroll
  for (int i = 0; i < 8; ++i) store(out + eight * 8 + i, Int4Groups::value(w, i));
}

#define BLOCK_DECODE_ENTRY(NAME, OUT)                                                            \
  extern "C" __global__ void __launch_bounds__(BLOCK_DECODE_THREADS) NAME(                      \
      const unsigned char *codes, const u16 *scales, const u16 *offsets, OUT *out, int n,       \
      int k) {                                                                                  \
    const Int4Groups w = {codes, scales, offsets};                                              \
    decode_int4(w, out, n, k);                                                                  \
  }

BLOCK_DECODE_ENTRY(block_decode_int4_bf16, u16)
BLOCK_DECODE_ENTRY(block_decode_int4_f32, float)

// ---------------------------------------------------------------------------------------------
// Eight-bit activations, one block per row: scale = F16(max(max |x| / 127, 2^-24)) and
// code = round-half-even(x / scale) within [-127, 127]. BF16 holds every code exactly, so the
// products above take them as activations and `row_scales` restores the scale.
// x, codes: [rows, k]   scales: [rows]
// ---------------------------------------------------------------------------------------------

#define BLOCK_QUANTIZE_THREADS 256

extern "C" __global__ void __launch_bounds__(BLOCK_QUANTIZE_THREADS)
    block_quantize_rows(const u16 *__restrict__ x, u16 *__restrict__ codes,
                        float *__restrict__ scales, int k) {
  __shared__ float warps[BLOCK_QUANTIZE_THREADS / 32];
  const int tid = threadIdx.x;
  const size_t row = (size_t)blockIdx.x * (size_t)k;
  float largest = 0.0f;
  for (int i = tid; i < k; i += BLOCK_QUANTIZE_THREADS) {
    largest = fmaxf(largest, bf16_to_f32(x[row + i] & 0x7fffu));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
  }
  if ((tid & 31) == 0) warps[tid >> 5] = largest;
  __syncthreads();
  largest = warps[0];
#pragma unroll
  for (int w = 1; w < BLOCK_QUANTIZE_THREADS / 32; ++w) largest = fmaxf(largest, warps[w]);

  u16 rounded;
  asm("cvt.rn.f16.f32 %0, %1;"
      : "=h"(rounded)
      : "f"(fmaxf(__fdiv_rn(largest, 127.0f), 5.9604644775390625e-08f)));
  const float scale = f16_to_f32(rounded);
  if (tid == 0) scales[blockIdx.x] = scale;
  for (int i = tid; i < k; i += BLOCK_QUANTIZE_THREADS) {
    // The ratio stays far below 2^22, where adding and removing 1.5 * 2^23 rounds half to even.
    const float ratio = __fdiv_rn(bf16_to_f32(x[row + i]), scale);
    const float code = __fadd_rn(__fadd_rn(ratio, 12582912.0f), -12582912.0f);
    codes[row + i] = f32_to_bf16(code > 127.0f ? 127.0f : code < -127.0f ? -127.0f : code);
  }
}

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
