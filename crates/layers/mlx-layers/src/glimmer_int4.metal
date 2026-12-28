// Unpack Glimmer's stored weights and K/V (SW-7683), each value with the bits that MLX's separate
// operations give it: FP32 steps that round one by one, then one rounding to BF16.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// `Format` as in `Unpacked::format`. `Code` is uint8_t with two codes in a byte, the low half first, or
// int8_t with one. `Out` is BF16, or FP32 that holds the BF16 value. One thread writes the values of
// four stored bytes. Every group is a whole number of them.
template <int Format, int Group, typename Code, typename Out>
void unpack(const device Code* codes, const device float16_t* scales,
            const device float16_t* shifts, device Out* out, uint thread_index) {
  constexpr uint count = Format == 2 ? 4 : 8;
  const uint first = thread_index * count;
  const float scale = float(scales[first / Group]);
  const float shift = float(shifts[first / Group]);
#pragma clang loop unroll(full)
  for (uint i = 0; i < count; ++i) {
    float value;
    if (Format == 2) {
      value = float(codes[first + i]) * scale;
    } else {
      const uint pair = uint(codes[(first + i) / 2]);
      const float code = float(i % 2 == 0 ? pair & 15 : pair >> 4);
      value = Format == 0 ? (code + shift) * scale : code * scale + shift;
    }
    out[first + i] = Out(static_cast<bfloat16_t>(value));
  }
}
