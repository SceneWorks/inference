// Glimmer's attention of decode steps over packed Q4 or BF16 keys and values (SW-7683, SW-7690), read
// in place.
//
// ROW CONTRACT. A query row attends the keys of its own decode step, the last `window` of `0 .. end`. Its
// result depends only on their count, on the row and on the stored keys and values:
//   * the row's key `i`, counted from its first one, belongs to part `i % PARTS`, whatever the count, and
//     a part takes its keys in order;
//   * a part has its own FP32 maximum, mass and sums for each query head;
//   * the lane that holds an element is fixed by the element's index, never by the row or the head;
//   * the parts join in one fixed order, and the FP32 quotient rounds once.
// No row reads another row's sums, so neither a block nor a group can change its bits. The row index
// selects the operands and nothing else.
//
// A stored value unpacks as in `glimmer_int4.metal`: `(code + offset) * scale` in FP32 steps, rounded
// to BF16. `simd_sum` joins the lanes, as it does in MLX's own one-row attention.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define ATTENTION_UNROLL _Pragma("clang loop unroll(full)")

// The model's fixed shapes, and the layout of `ContiguousKvCache::append_glimmer_global`: for each head
// and token, K and then V in 32-element groups. `glimmer_attention.rs` checks them.
constant constexpr int HEADS = 32;
constant constexpr int KV_HEADS = 2;
constant constexpr int DIM = 128;
constant constexpr int GROUP = 32;
constant constexpr int PARTS = 128;
constant constexpr int LANES = 32;
constant constexpr int WIDTH = DIM / LANES;
// A part's sums of a head, then its maximum and its mass.
constant constexpr int STATE = DIM + 2;
// The query heads of one SIMD group. They share a K/V head and one unpacking of it.
constant constexpr int SHARED = 4;

// Elements `at .. at + 4` of one stored K or V.
inline float4 packed_values(const device uint8_t* codes, const device float16_t* table, int at) {
  const uint2 pairs = uint2(codes[at / 2], codes[at / 2 + 1]);
  const float4 code = float4(pairs.x & 15, pairs.x >> 4, pairs.y & 15, pairs.y >> 4);
  const float scale = float(table[at / GROUP * 2]);
  const float offset = float(table[at / GROUP * 2 + 1]);
  const float4 value = (code + offset) * scale;
  return float4(float(static_cast<bfloat16_t>(value.x)), float(static_cast<bfloat16_t>(value.y)),
                float(static_cast<bfloat16_t>(value.z)), float(static_cast<bfloat16_t>(value.w)));
}

// codes: [1, KV_HEADS, tokens, DIM]   table: [1, KV_HEADS, tokens, DIM / 8]
struct PackedStore {
  const device uint8_t* codes;
  const device float16_t* table;
  const constant int64_t* code_strides;
  const constant int64_t* table_strides;

  void select(int head) {
    codes += head * code_strides[1];
    table += head * table_strides[1];
  }
  float4 key(int token, int at) const {
    return packed_values(codes + token * code_strides[2], table + token * table_strides[2], at);
  }
  float4 value(int token, int at) const { return key(token, DIM + at); }
};

// keys, values: [1, KV_HEADS, tokens, DIM]
struct DenseStore {
  const device bfloat16_t* keys;
  const device bfloat16_t* values;
  const constant int64_t* key_strides;
  const constant int64_t* value_strides;

  void select(int head) {
    keys += head * key_strides[1];
    values += head * value_strides[1];
  }
  static float4 read(const device bfloat16_t* x, int64_t step) {
    return float4(float(x[0]), float(x[step]), float(x[2 * step]), float(x[3 * step]));
  }
  float4 key(int token, int at) const {
    return read(keys + token * key_strides[2] + at * key_strides[3], key_strides[3]);
  }
  float4 value(int token, int at) const {
    return read(values + token * value_strides[2] + at * value_strides[3], value_strides[3]);
  }
};

// One part of the keys of one row, for four query heads.
// q: [1, HEADS, rows, DIM]   out: [rows, HEADS, PARTS, STATE]
// The last row's keys end with the last token, and those of each row before it one token earlier.
template <typename Store>
void attention_part(const device bfloat16_t* q, const constant int64_t* q_strides, Store store,
                    float scale, int rows, int tokens, int window, device float* out, int part, int heads,
                    int row, ushort lane) {
  const int first = heads * SHARED;
  const int kv_head = first / (HEADS / KV_HEADS);
  const int at = int(lane) * WIDTH;
  float4 query[SHARED];
  float4 sums[SHARED];
  ATTENTION_UNROLL for (int h = 0; h < SHARED; ++h) {
    const device bfloat16_t* x = q + (first + h) * q_strides[1] + row * q_strides[2] + at * q_strides[3];
    query[h] = float4(float(x[0]), float(x[q_strides[3]]), float(x[2 * q_strides[3]]),
                      float(x[3 * q_strides[3]]));
    sums[h] = float4(0.0f);
  }
  float4 peak = float4(-INFINITY);
  float4 mass = float4(0.0f);
  store.select(kv_head);
  const int end = tokens - rows + row + 1;
  for (int i = metal::max(end - window, 0) + part; i < end; i += PARTS) {
    const float4 k = store.key(i, at);
    float4 score;
    ATTENTION_UNROLL for (int h = 0; h < SHARED; ++h) {
      float dot = query[h].x * k.x;
      dot = metal::fma(query[h].y, k.y, dot);
      dot = metal::fma(query[h].z, k.z, dot);
      score[h] = metal::fma(query[h].w, k.w, dot);
    }
    score = metal::simd_sum(score) * scale;
    // Every lane has the same scores, so all of them take this branch or none does.
    if (metal::any(score > peak)) {
      const float4 next = metal::max(peak, score);
      const float4 factor = metal::precise::exp(peak - next);
      mass *= factor;
      ATTENTION_UNROLL for (int h = 0; h < SHARED; ++h) {
        sums[h] *= factor[h];
      }
      peak = next;
    }
    const float4 weight = metal::precise::exp(score - peak);
    mass += weight;
    const float4 v = store.value(i, at);
    ATTENTION_UNROLL for (int h = 0; h < SHARED; ++h) {
      sums[h] = metal::fma(float4(weight[h]), v, sums[h]);
    }
  }
  ATTENTION_UNROLL for (int h = 0; h < SHARED; ++h) {
    device float* state = out + ((long(row) * HEADS + first + h) * PARTS + part) * STATE;
    ATTENTION_UNROLL for (int i = 0; i < WIDTH; ++i) {
      state[at + i] = sums[h][i];
    }
    if (lane == 0) {
      state[DIM] = peak[h];
      state[DIM + 1] = mass[h];
    }
  }
}

// Join the parts of one row and head for a quarter of the elements.
// parts: [rows, HEADS, PARTS, STATE]   out: [1, HEADS, rows, DIM]
template <typename Out>
void attention_join(const device float* parts, device Out* out, int rows, int quarter, int head, int row,
                    ushort lane) {
  constexpr int EACH = PARTS / LANES;
  constexpr int WIDE = DIM / 4;
  parts += (long(row) * HEADS + head) * PARTS * STATE;
  float peaks[EACH];
  float peak = -INFINITY;
  ATTENTION_UNROLL for (int i = 0; i < EACH; ++i) {
    peaks[i] = parts[(i * LANES + lane) * STATE + DIM];
    peak = metal::max(peak, peaks[i]);
  }
  // A part without keys has an infinitely low maximum and adds zeros.
  peak = metal::simd_max(peak);
  float mass = 0.0f;
  float4 sums[WIDE / 4];
  ATTENTION_UNROLL for (int j = 0; j < WIDE / 4; ++j) {
    sums[j] = float4(0.0f);
  }
  ATTENTION_UNROLL for (int i = 0; i < EACH; ++i) {
    const device float* state = parts + (i * LANES + lane) * STATE;
    const float factor = metal::precise::exp(peaks[i] - peak);
    mass = metal::fma(state[DIM + 1], factor, mass);
    const device packed_float4* values = reinterpret_cast<const device packed_float4*>(state + quarter * WIDE);
    ATTENTION_UNROLL for (int j = 0; j < WIDE / 4; ++j) {
      sums[j] = metal::fma(float4(values[j]), float4(factor), sums[j]);
    }
  }
  mass = metal::simd_sum(mass);
  out += (long(head) * rows + row) * DIM + quarter * WIDE;
  ATTENTION_UNROLL for (int j = 0; j < WIDE / 4; ++j) {
    const float4 value = metal::simd_sum(sums[j]) / mass;
    if (lane == uint(j)) {
      ATTENTION_UNROLL for (int i = 0; i < 4; ++i) {
        out[j * 4 + i] = static_cast<Out>(value[i]);
      }
    }
  }
}
