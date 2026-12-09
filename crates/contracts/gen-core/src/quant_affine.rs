//! CPU arithmetic for the shared least-significant-bits-first affine layout.

/// Quantize a nonempty group of F32 weights. The caller owns shape and bit-width validation.
/// Returns the F32 scale and bias that decode each stored code as `scale * code + bias`.
pub fn quantize_group(weights: &[f32], levels: f32, codes: &mut [u8]) -> (f32, f32) {
    assert_eq!(weights.len(), codes.len());
    let (mut lo, mut hi) = (weights[0], weights[0]);
    for &value in &weights[1..] {
        lo = lo.min(value);
        hi = hi.max(value);
    }
    let scale = (hi - lo) / levels;
    for (&value, code) in weights.iter().zip(codes) {
        *code = if scale > 0.0 {
            ((value - lo) / scale).round().clamp(0.0, levels) as u8
        } else {
            0
        };
    }
    (scale, lo)
}

/// Put the first code in the low bits of the word, in the MLX affine wire order.
pub fn pack_word(codes: &[u8], bits: usize) -> u32 {
    codes.iter().enumerate().fold(0, |word, (index, &code)| {
        word | (u32::from(code) << (bits * index))
    })
}
