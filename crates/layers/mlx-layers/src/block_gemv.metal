// Fixed-order matrix products for blocks of activation rows (SW-7683).
//
// ROW CONTRACT. A SIMD group multiplies a block of activation rows by its outputs' weights and reads
// each weight once. A result depends only on its own activation row and its own weights:
//   * each (output, activation row) pair has its own FP32 accumulator;
//   * the lane that adds an element is fixed by the element's index, never by the row count:
//     lane = (index / 8) % 32, in ascending index order;
//   * each product joins its sum through an explicit `fma`, which rounds once. The sum of eight `x`
//     that a bias multiplies takes plain additions in index order. The lanes join through one fixed
//     xor-shuffle tree of additions;
//   * the FP32 sum rounds once to BF16.
// The rows `S` and the outputs `O` of a SIMD group only change how many accumulators a thread holds.
//
// The CUDA block kernel keeps the same kind of contract, but its Q8 lanes take 32 elements at a time
// and its Q8 format differs. The Q8 bits of the two backends do not match.
//
// Fast math could reorder these sums. MLX compiles custom kernels in safe mode today; the pragmas
// keep that choice here.
//
// Every loop over a constant count is unrolled. Left as a loop it indexes arrays on the thread's
// stack: that code was 2.7 times as long for one packed row and took over four times MLX's time.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define BLOCK_UNROLL _Pragma("clang loop unroll(full)")

// Weights `[N, K]` in the type of `x`: BF16, or the FP32 factors of a LoRA.
template <typename T>
struct BlockDense {
  const device T* weight;

  BlockDense from(long element) const {
    return BlockDense{weight + element};
  }

  // Add the first `count` of eight elements.
  template <int S, bool Whole>
  void add(thread float (&acc)[S], uint at, uint count, thread const float (&x)[S][8],
           thread const float (&)[S]) const {
    BLOCK_UNROLL for (uint i = 0; i < 8; ++i) {
      if (Whole || i < count) {
        const float w = float(weight[at + i]);
        BLOCK_UNROLL for (int s = 0; s < S; ++s) {
          acc[s] = metal::fma(w, x[s][i], acc[s]);
        }
      }
    }
  }
};

// Unsigned 8-bit codes, four to a word, with a BF16 scale and bias for each 32 elements. Eight
// elements add `scale * sum(code * x)` and then `bias * sum(x)`. K is a multiple of 32.
struct BlockAffine {
  const device uint32_t* codes;
  const device bfloat16_t* scales;
  const device bfloat16_t* biases;

  BlockAffine from(long element) const {
    return BlockAffine{codes + element / 4, scales + element / 32, biases + element / 32};
  }

  template <int S, bool Whole>
  void add(thread float (&acc)[S], uint at, uint, thread const float (&x)[S][8],
           thread const float (&x_sum)[S]) const {
    static_assert(Whole, "a packed row holds whole groups");
    const float4 low = float4(as_type<uchar4>(codes[at / 4]));
    const float4 high = float4(as_type<uchar4>(codes[at / 4 + 1]));
    const float scale = float(scales[at / 32]);
    const float bias = float(biases[at / 32]);
    BLOCK_UNROLL for (int s = 0; s < S; ++s) {
      float part = metal::fma(low.x, x[s][0], 0.0f);
      part = metal::fma(low.y, x[s][1], part);
      part = metal::fma(low.z, x[s][2], part);
      part = metal::fma(low.w, x[s][3], part);
      part = metal::fma(high.x, x[s][4], part);
      part = metal::fma(high.y, x[s][5], part);
      part = metal::fma(high.z, x[s][6], part);
      part = metal::fma(high.w, x[s][7], part);
      acc[s] = metal::fma(bias, x_sum[s], metal::fma(scale, part, acc[s]));
    }
  }
};

// Glimmer's fractional Q4: `(code + offset) * scale` with an FP16 scale and offset for each 256
// elements and two codes in a byte, the low half first. K is a multiple of 256. A weight rounds to BF16
// before the product, as it does when it is unpacked for `BlockDense`, so the two give the same bits.
struct BlockFractional4 {
  const device uint8_t* codes;
  const device float16_t* scales;
  const device float16_t* offsets;

  BlockFractional4 from(long element) const {
    return BlockFractional4{codes + element / 2, scales + element / 256, offsets + element / 256};
  }

  template <int S, bool Whole>
  void add(thread float (&acc)[S], uint at, uint, thread const float (&x)[S][8],
           thread const float (&)[S]) const {
    static_assert(Whole, "a packed row holds whole groups");
    const float scale = float(scales[at / 256]);
    const float offset = float(offsets[at / 256]);
    // One load. A byte pointer promises no wider alignment.
    const uchar4 pairs = uchar4(*reinterpret_cast<const device packed_uchar4*>(codes + at / 2));
    BLOCK_UNROLL for (uint i = 0; i < 8; ++i) {
      const uint pair = pairs[i / 2];
      const float code = float(i % 2 == 0 ? pair & 15 : pair >> 4);
      const float w = float(static_cast<bfloat16_t>((code + offset) * scale));
      BLOCK_UNROLL for (int s = 0; s < S; ++s) {
        acc[s] = metal::fma(w, x[s][i], acc[s]);
      }
    }
  }
};

// x: [rows, K]   out: [rows, N], of BF16, or of FP32 for the sums before their rounding. One SIMD
// group computes outputs `group * O ..` of rows `block * S ..`. `X` is a device or constant pointer.
template <int S, int O, int N, int K, typename Weights, typename X, typename Out>
void block_gemv(Weights all, X x, device Out* out, int rows, int block, int group, ushort lane) {
  const int first = group * O;
  const int top = block * S;
  // Offsets from here on fit 32 bits.
  const Weights weights = all.from(long(first) * K);
  const X row = x + long(top) * K;
  float acc[O][S];
  BLOCK_UNROLL for (int o = 0; o < O; ++o) {
    BLOCK_UNROLL for (int s = 0; s < S; ++s) {
      acc[o][s] = 0.0f;
    }
  }
  constexpr bool whole = K % 8 == 0;
  for (uint c = uint(lane) * 8; c < uint(K); c += 256) {
    const uint count = uint(K) - c;
    float values[S][8];
    float x_sum[S];
    BLOCK_UNROLL for (int s = 0; s < S; ++s) {
      x_sum[s] = 0.0f;
      // Past the last row: repeat it, never stored.
      const uint at = uint(S == 1 ? 0 : metal::min(s, rows - 1 - top)) * K + c;
      BLOCK_UNROLL for (uint i = 0; i < 8; ++i) {
        values[s][i] = whole || i < count ? float(row[at + i]) : 0.0f;
        x_sum[s] += values[s][i];
      }
    }
    BLOCK_UNROLL for (int o = 0; o < O; ++o) {
      // Past the last output: repeat it, never stored.
      const uint output = uint(N % O == 0 ? o : metal::min(o, N - 1 - first));
      weights.template add<S, whole>(acc[o], output * K + c, count, values, x_sum);
    }
  }
  BLOCK_UNROLL for (int o = 0; o < O; ++o) {
    BLOCK_UNROLL for (int s = 0; s < S; ++s) {
      float sum = acc[o][s];
      BLOCK_UNROLL for (ushort offset = 16; offset > 0; offset >>= 1) {
        sum += metal::simd_shuffle(sum, ushort(lane ^ offset));
      }
      if (lane == 0 && first + o < N && top + s < rows) {
        out[long(top + s) * N + first + o] = static_cast<Out>(sum);
      }
    }
  }
}
