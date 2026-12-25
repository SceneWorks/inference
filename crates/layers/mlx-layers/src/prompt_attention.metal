// The attention of one piece of a Glimmer prompt, in full FP32 precision on every Mac (SW-7690).
//
// This is the arithmetic and the order of MLX's `steel_attention` for 32 queries and 16 keys at a time
// (mlx/backend/metal/kernels/steel/attn, Copyright 2024-25 Apple Inc., MIT). On an M5 MLX runs its
// fused attention on the neural accelerators instead, whose products keep less than FP32 precision, and
// it offers no choice for one call. MLX compiles both sources without fast math, so no pragma is needed.
//
// It differs from that kernel in two ways. Masks come from the row and the key, and blocks of keys that
// no row of a thread group sees are not read. Neither changes a result: such a key had no weight.

#define PROMPT_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr int DIM = 128;
// The queries of a thread group and the keys it reads at a time. Each SIMD group has 8 of the queries.
constant constexpr int QUERIES = 32;
constant constexpr int KEYS = 16;
constant constexpr int FRAG = 8;
constant constexpr int THREADS = 128;

// A lane's two neighbours in a row of an 8 x 8 fragment.
typedef metal::simdgroup_matrix<float, 8, 8> prompt_matrix;

// sum + a @ b
inline float2 prompt_accumulate(float2 sum, float2 a, float2 b) {
  prompt_matrix out, left, right, start;
  reinterpret_cast<thread float2&>(left.thread_elements()) = a;
  reinterpret_cast<thread float2&>(right.thread_elements()) = b;
  reinterpret_cast<thread float2&>(start.thread_elements()) = sum;
  metal::simdgroup_multiply_accumulate(out, left, right, start);
  return reinterpret_cast<thread float2&>(out.thread_elements());
}

// The sum and the maximum of a fragment's row, over the four lanes that hold it.
inline float prompt_row_sum(float2 x) {
  const float half_row = x.x + x.y;
  const float quarter = half_row + metal::simd_shuffle_xor(half_row, ushort(1));
  return quarter + metal::simd_shuffle_xor(quarter, ushort(8));
}

inline float prompt_row_max(float2 x) {
  const float half_row = metal::max(x.x, x.y);
  const float quarter = metal::max(half_row, metal::simd_shuffle_xor(half_row, ushort(1)));
  return metal::max(quarter, metal::simd_shuffle_xor(quarter, ushort(8)));
}

// Copy `rows` rows of a block into thread group memory, and zeros for the rest of its N rows. Each
// thread copies a run of one row.
template <int N, bool TRANSPOSED>
inline void prompt_load(const device bfloat16_t* from, int64_t row_stride, int64_t stride, int rows,
                        threadgroup bfloat16_t* to, int thread_index) {
  constexpr int RUN = N * DIM / THREADS;
  const int row = thread_index * RUN / DIM;
  const int at = thread_index * RUN % DIM;
  PROMPT_UNROLL for (int i = 0; i < RUN; ++i) {
    const bfloat16_t x = row < rows ? from[row * row_stride + (at + i) * stride] : bfloat16_t(0.0f);
    to[TRANSPOSED ? (at + i) * N + row : row * DIM + at + i] = x;
  }
}

// The K/V of a K/V head, `[1, K/V heads, tokens, DIM]`. `load` reads `found` tokens from `at` on.
struct PromptKeys {
  const device bfloat16_t* k;
  const device bfloat16_t* v;
  const constant int64_t* k_strides;
  const constant int64_t* v_strides;

  template <bool VALUES>
  void load(int head, int at, int found, threadgroup bfloat16_t* to, int thread_index) const {
    const device bfloat16_t* from = VALUES ? v : k;
    const constant int64_t* strides = VALUES ? v_strides : k_strides;
    prompt_load<KEYS, !VALUES>(from + head * strides[1] + at * strides[2], strides[2], strides[3], found, to,
                               thread_index);
  }
};

// The same K/V as a Glimmer cache packs them to Q4: for each head and token, the codes of K and then of V,
// and for each 32 elements an FP16 scale and offset. A value unpacks as in `glimmer_int4.metal`:
// `(code + offset) * scale` in FP32 steps, rounded to BF16. So the sums are those over unpacked K/V.
struct PackedPromptKeys {
  const device uint8_t* codes;
  const device float16_t* table;
  const constant int64_t* code_strides;
  const constant int64_t* table_strides;

  template <bool VALUES>
  void load(int head, int at, int found, threadgroup bfloat16_t* to, int thread_index) const {
    constexpr int GROUP = 32;
    constexpr int RUN = KEYS * DIM / THREADS;
    static_assert(GROUP % RUN == 0, "a run has one scale");
    const int row = thread_index * RUN / DIM;
    const int first = thread_index * RUN % DIM;
    const int stored = first + (VALUES ? DIM : 0);
    const bool present = row < found;
    // The rows after the last token are zeros. They read the block's first token instead.
    const int token = at + (present ? row : 0);
    const device uint8_t* code = codes + head * code_strides[1] + token * code_strides[2] + stored / 2;
    const device float16_t* entry =
        table + head * table_strides[1] + token * table_strides[2] + stored / GROUP * 2;
    const float scale = present ? float(entry[0]) : 0.0f;
    const float offset = present ? float(entry[1]) : 0.0f;
    PROMPT_UNROLL for (int i = 0; i < RUN; ++i) {
      const uint pair = code[i / 2];
      const float x = (float(i % 2 == 0 ? pair & 15 : pair >> 4) + offset) * scale;
      to[VALUES ? row * DIM + first + i : (first + i) * KEYS + row] = static_cast<bfloat16_t>(x);
    }
  }
};

// q: [1, heads, rows, DIM]   out: [1, heads, rows, DIM]
// The last row sees every token and each row before it one token less. A row sees at most `window` keys.
template <typename Keys>
void prompt_attention(const device bfloat16_t* q, const constant int64_t* q_strides, const Keys store,
                      float scale, int window, int heads, int kv_heads, int rows, int tokens,
                      device bfloat16_t* out, threadgroup bfloat16_t* queries, threadgroup bfloat16_t* keys,
                      int head, int block, int simd_group, ushort lane) {
  const int thread_index = simd_group * 32 + int(lane);
  const int kv_head = head / (heads / kv_heads);
  const int first = block * QUERIES;
  const int held = metal::min(QUERIES, rows - first);
  scale *= M_LOG2E_F;

  // The lane's place in a fragment, as MLX lays one out.
  const int quad = lane / 4;
  const int frag_row = (quad & 4) + (lane / 2) % 4;
  const int frag_col = (quad & 2) * 2 + (lane % 2) * 2;
  const int row = simd_group * FRAG + frag_row;

  prompt_load<QUERIES, false>(q + head * q_strides[1] + first * q_strides[2], q_strides[2], q_strides[3],
                              held, queries, thread_index);

  float2 sums[DIM / FRAG];
  PROMPT_UNROLL for (int d = 0; d < DIM / FRAG; ++d) {
    sums[d] = float2(0.0f);
  }
  float peak = -FLT_MAX;
  float mass = 0.0f;

  // The key of this row's own position, and the blocks that some row of the thread group sees.
  const int own = tokens - rows + first + row;
  const int first_own = tokens - rows + first;
  const int last_own = metal::min(first_own + QUERIES, tokens) - 1;
  const int first_key = metal::max(0, first_own - window + 1);
  for (int at = first_key / KEYS * KEYS; at <= last_own; at += KEYS) {
    const int found = metal::min(KEYS, tokens - at);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    store.template load<false>(kv_head, at, found, keys, thread_index);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float2 scores[KEYS / FRAG] = {float2(0.0f), float2(0.0f)};
    PROMPT_UNROLL for (int d = 0; d < DIM; d += FRAG) {
      simdgroup_barrier(metal::mem_flags::mem_none);
      const threadgroup bfloat16_t* x = queries + row * DIM + d + frag_col;
      const threadgroup bfloat16_t* y = keys + (d + frag_row) * KEYS + frag_col;
      const float2 left = float2(float(x[0]), float(x[1]));
      const float2 right[2] = {float2(float(y[0]), float(y[1])), float2(float(y[FRAG]), float(y[FRAG + 1]))};
      simdgroup_barrier(metal::mem_flags::mem_none);
      scores[0] = prompt_accumulate(scores[0], left, right[0]);
      scores[1] = prompt_accumulate(scores[1], left, right[1]);
    }
    PROMPT_UNROLL for (int i = 0; i < KEYS / FRAG; ++i) {
      const int2 key = at + i * FRAG + frag_col + int2(0, 1);
      const bool2 seen = key <= own && key > own - window;
      scores[i] = metal::select(float2(-FLT_MAX), scores[i] * scale, seen);
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    store.template load<true>(kv_head, at, found, keys, thread_index);

    const float next = metal::max(metal::max(peak, prompt_row_max(scores[0])), prompt_row_max(scores[1]));
    const float2 weights[2] = {metal::fast::exp2(scores[0] - next), metal::fast::exp2(scores[1] - next)};
    const float factor = metal::fast::exp2(peak - next);
    peak = next;
    const float added = (0.0f + prompt_row_sum(weights[0])) + prompt_row_sum(weights[1]);
    mass = mass * factor + added;

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    PROMPT_UNROLL for (int d = 0; d < DIM / FRAG; ++d) {
      sums[d] *= factor;
      PROMPT_UNROLL for (int i = 0; i < KEYS / FRAG; ++i) {
        simdgroup_barrier(metal::mem_flags::mem_none);
        const threadgroup bfloat16_t* y = keys + (i * FRAG + frag_row) * DIM + d * FRAG + frag_col;
        const float2 right = float2(float(y[0]), float(y[1]));
        simdgroup_barrier(metal::mem_flags::mem_none);
        sums[d] = prompt_accumulate(sums[d], weights[i], right);
      }
    }
  }

  if (row >= held) {
    return;
  }
  out += (long(head) * rows + first + row) * DIM + frag_col;
  PROMPT_UNROLL for (int d = 0; d < DIM / FRAG; ++d) {
    const float2 value = sums[d] / mass;
    out[d * FRAG] = static_cast<bfloat16_t>(value.x);
    out[d * FRAG + 1] = static_cast<bfloat16_t>(value.y);
  }
}
