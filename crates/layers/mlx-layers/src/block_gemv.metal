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
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// BF16 weights `[N, K]`.
struct BlockDense {
  const device bfloat16_t* weight;

  template <int S>
  void add(thread float (&acc)[S], long at, thread const bfloat16_t (&x)[S][8],
           thread const float (&)[S]) const {
    for (int i = 0; i < 8; ++i) {
      const float w = float(weight[at + i]);
      for (int s = 0; s < S; ++s) {
        acc[s] = metal::fma(w, float(x[s][i]), acc[s]);
      }
    }
  }
};

// Unsigned 8-bit codes, four to a word, with a BF16 scale and bias for each 32 elements. Eight
// elements add `scale * sum(code * x)` and then `bias * sum(x)`.
struct BlockAffine {
  const device uint32_t* codes;
  const device bfloat16_t* scales;
  const device bfloat16_t* biases;

  template <int S>
  void add(thread float (&acc)[S], long at, thread const bfloat16_t (&x)[S][8],
           thread const float (&x_sum)[S]) const {
    const uchar4 word[2] = {as_type<uchar4>(codes[at / 4]), as_type<uchar4>(codes[at / 4 + 1])};
    const float scale = float(scales[at / 32]);
    const float bias = float(biases[at / 32]);
    float part[S];
    for (int s = 0; s < S; ++s) {
      part[s] = 0.0f;
    }
    for (int i = 0; i < 8; ++i) {
      const float w = float(word[i / 4][i % 4]);
      for (int s = 0; s < S; ++s) {
        part[s] = metal::fma(w, float(x[s][i]), part[s]);
      }
    }
    for (int s = 0; s < S; ++s) {
      acc[s] = metal::fma(bias, x_sum[s], metal::fma(scale, part[s], acc[s]));
    }
  }
};

// x: [rows, K]   out: [rows, N], of BF16, or of FP32 for the sums before their rounding. K is a
// multiple of 8. One SIMD group computes outputs `group * O ..` of rows `block * S ..`.
template <int S, int O, int N, int K, typename Weights, typename Out>
void block_gemv(Weights weights, const device bfloat16_t* x, device Out* out, int rows, int block,
                int group, ushort lane) {
  const int first = group * O;
  const int top = block * S;
  float acc[O][S];
  for (int o = 0; o < O; ++o) {
    for (int s = 0; s < S; ++s) {
      acc[o][s] = 0.0f;
    }
  }
  for (int c = int(lane) * 8; c < K; c += 256) {
    bfloat16_t values[S][8];
    float x_sum[S];
    for (int s = 0; s < S; ++s) {
      x_sum[s] = 0.0f;
      // Past the last row: repeat it, never stored.
      const long at = long(metal::min(top + s, rows - 1)) * K + c;
      for (int i = 0; i < 8; ++i) {
        values[s][i] = x[at + i];
        x_sum[s] += float(values[s][i]);
      }
    }
    for (int o = 0; o < O; ++o) {
      // Past the last output: repeat it, never stored.
      weights.add(acc[o], long(metal::min(first + o, N - 1)) * K + c, values, x_sum);
    }
  }
  for (int o = 0; o < O; ++o) {
    for (int s = 0; s < S; ++s) {
      float sum = acc[o][s];
      for (ushort offset = 16; offset > 0; offset >>= 1) {
        sum += metal::simd_shuffle(sum, ushort(lane ^ offset));
      }
      if (lane == 0 && first + o < N && top + s < rows) {
        out[long(top + s) * N + first + o] = static_cast<Out>(sum);
      }
    }
  }
}
