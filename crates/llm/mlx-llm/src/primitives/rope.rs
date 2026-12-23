//! Rotary position embeddings — delegated to [`mlx_layers::rope`] (`SW-6987` / `BACK-4`).

use mlx_rs::{Array, DeviceType, Dtype, Stream};

use crate::error::Result;

/// A rotary embedding backed by [`mlx_layers::rope::LlmRope`].
#[derive(Clone, Debug)]
pub struct Rope(mlx_layers::rope::LlmRope);

impl Rope {
    pub fn with_training_frequency_storage(&self, dtype: Dtype) -> Result<Self> {
        Ok(Self(self.0.with_training_frequency_storage(dtype)?))
    }

    pub(crate) fn scaled_neox(frequencies: Vec<f32>, attention_factor: f32) -> Self {
        Self(mlx_layers::rope::LlmRope::scaled_neox(
            frequencies,
            attention_factor,
        ))
    }

    pub fn standard(head_dim: i32, theta: f32) -> Self {
        Self(mlx_layers::rope::LlmRope::standard(head_dim, theta))
    }

    /// The original Glimmer text schedule computes the FP32 positive power
    /// and then its reciprocal on the execution device. Build the small
    /// frequency table once on the owning Metal stream, as measured by the
    /// guarded tool comparison. Preserve host schedules for nonpublisher
    /// geometries and CPU fixtures.
    pub(crate) fn glimmer(head_dim: i32, theta: f32) -> Result<Self> {
        use core_llm::glimmer as g;
        if head_dim != g::HEAD_DIM as i32 || theta != g::ROPE_THETA as f32 {
            return Ok(Self::standard(head_dim, theta));
        }
        let stream = Stream::task_local_or_default();
        if !matches!(stream.get_device()?.get_type()?, DeviceType::Gpu) {
            return Ok(Self::standard(head_dim, theta));
        }
        // At width 128 the exponent division is exact in FP32. Keep the
        // power and reciprocal as distinct Metal operations.
        let exponents: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| i as f32 / head_dim as f32)
            .collect();
        Self::glimmer_table(head_dim, theta, &exponents, &stream)
    }

    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(crate) fn vision_axis_probe() -> Result<Self> {
        let stream = Stream::task_local_or_default();
        assert!(matches!(stream.get_device()?.get_type()?, DeviceType::Gpu));
        // CUDA scalar division multiplies by a rounded FP32 reciprocal.
        let exponents: [f32; 24] = std::array::from_fn(|i| (2 * i) as f32 * (1.0f32 / 48.0));
        Self::glimmer_table(
            48,
            core_llm::glimmer::VISION_ROPE_THETA as f32,
            &exponents,
            &stream,
        )
    }

    fn glimmer_table(
        head_dim: i32,
        theta: f32,
        exponents: &[f32],
        stream: &Stream,
    ) -> Result<Self> {
        use mlx_rs::ops::{divide_device, power_device};
        let exponent = Array::from_slice(exponents, &[head_dim / 2]);
        let powers = power_device(Array::from_f32(theta), exponent, stream)?;
        let inv = divide_device(Array::from_f32(1.), powers, stream)?;
        if inv.dtype() != Dtype::Float32 {
            return Err(crate::Error::Config(
                "Glimmer RoPE requires FP32 frequencies".into(),
            ));
        }
        let values = crate::primitives::nn::to_f32_host(&inv)?;
        if values.len() != head_dim as usize / 2
            || values.first() != Some(&1.)
            || values.iter().any(|v| !v.is_finite() || *v <= 0.)
            || values.windows(2).any(|pair| pair[0] <= pair[1])
        {
            return Err(crate::Error::Config(
                "Invalid Glimmer RoPE frequencies".into(),
            ));
        }
        Ok(Self::scaled_neox(values, 1.))
    }

    pub fn partial(rotary_dim: i32, theta: f32, interleaved: bool) -> Self {
        Self(mlx_layers::rope::LlmRope::partial(
            rotary_dim,
            theta,
            interleaved,
        ))
    }

    pub fn proportional(
        head_dim: i32,
        theta: f32,
        partial_rotary_factor: f32,
        factor: f32,
    ) -> Self {
        Self(mlx_layers::rope::LlmRope::proportional(
            head_dim,
            theta,
            partial_rotary_factor,
            factor,
        ))
    }

    pub fn yarn(
        rope_dim: i32,
        theta: f32,
        factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        original_context: f32,
    ) -> Self {
        Self(mlx_layers::rope::LlmRope::yarn(
            rope_dim,
            theta,
            factor,
            beta_fast,
            beta_slow,
            original_context,
        ))
    }

    pub fn llama3(
        head_dim: i32,
        theta: f32,
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_context: f32,
    ) -> Self {
        Self(mlx_layers::rope::LlmRope::llama3(
            head_dim,
            theta,
            factor,
            low_freq_factor,
            high_freq_factor,
            original_context,
        ))
    }

    pub fn dim(&self) -> i32 {
        self.0.dim()
    }

    pub fn interleaved(&self) -> bool {
        self.0.interleaved()
    }

    pub fn inv_freq(&self) -> &[f32] {
        self.0.inv_freq()
    }

    #[cfg(test)]
    pub(crate) fn freq_row(&self) -> &Array {
        self.0.freq_row()
    }

    pub fn cos_sin(&self, seq_len: i32, offset: i32, dtype: Dtype) -> Result<(Array, Array)> {
        Ok(self.0.cos_sin(seq_len, offset, dtype)?)
    }

    pub fn cos_sin_at(&self, positions: &[i32], dtype: Dtype) -> Result<(Array, Array)> {
        Ok(self.0.cos_sin_at(positions, dtype)?)
    }

    pub fn mrope_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: Dtype,
    ) -> Result<(Array, Array)> {
        Ok(self.0.mrope_cos_sin(position_ids, sections, dtype)?)
    }

    pub fn mrope_interleaved_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: Dtype,
    ) -> Result<(Array, Array)> {
        Ok(self
            .0
            .mrope_interleaved_cos_sin(position_ids, sections, dtype)?)
    }
}

/// Apply rotary embeddings to `[batch, seq, heads, head_dim]` (delegated to
/// [`mlx_layers::rope::apply_rope_llm`]).
pub fn apply_rope(x: &Array, cos: &Array, sin: &Array, interleaved: bool) -> Result<Array> {
    Ok(mlx_layers::rope::apply_rope_llm(x, cos, sin, interleaved)?)
}

/// Glimmer's FP32 tables promote both split-half products. Round only the
/// finished rotation back to the activation dtype before cache insertion.
pub(crate) fn apply_glimmer_rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    Ok(apply_rope(x, cos, sin, false)?.as_dtype(x.dtype())?)
}

#[cfg(test)]
use crate::error::Error;
#[cfg(test)]
use mlx_rs::ops::{cos, sin};

#[cfg(test)]
#[path = "rope/training_precision_tests.rs"]
mod training_precision_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_rope_keeps_cpu_and_nonpublisher_geometry() {
        mlx_rs::with_new_default_stream(Stream::cpu(), || {
            for (dim, theta) in [(128, 500000.), (16, 500000.), (128, 10000.)] {
                let rope = Rope::glimmer(dim, theta).unwrap();
                assert_eq!(rope.inv_freq(), Rope::standard(dim, theta).inv_freq());
                assert_eq!(rope.dim(), dim);
                assert!(!rope.interleaved());
            }
        });
    }

    #[test]
    fn glimmer_rope_rounds_only_after_fp32_split_half_products() {
        mlx_rs::with_new_default_stream(Stream::cpu(), || {
            let x = Array::from_slice(&[1f32, 1.], &[1, 1, 1, 2])
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let (s, c) = 0.5f32.sin_cos();
            let cos = Array::from_slice(&[c, c], &[1, 1, 2]);
            let sin = Array::from_slice(&[s, s], &[1, 1, 2]);
            let corrected = apply_glimmer_rope(&x, &cos, &sin).unwrap();
            let legacy = apply_rope(
                &x,
                &cos.as_dtype(Dtype::Bfloat16).unwrap(),
                &sin.as_dtype(Dtype::Bfloat16).unwrap(),
                false,
            )
            .unwrap();
            assert_eq!(corrected.dtype(), Dtype::Bfloat16);
            assert_eq!(legacy.dtype(), Dtype::Bfloat16);
            let value = |a: &Array| crate::primitives::nn::to_f32_host(a).unwrap()[0];
            assert_eq!(value(&corrected), 0.3984375);
            assert_ne!(value(&corrected), value(&legacy));
        });
    }

    /// The pre-sc-24442 **host** table construction, kept verbatim as the parity oracle: the angle
    /// row `pos as f32 * inv_freq` built on the host in the rotation convention, lifted, then
    /// `cos`/`sin` on the device.
    fn host_tables(rope: &Rope, positions: &[i32], dtype: Dtype) -> (Array, Array) {
        let mut emb = Vec::with_capacity(positions.len() * rope.dim() as usize);
        for &pos in positions {
            if rope.interleaved() {
                for &f in rope.inv_freq() {
                    emb.push(pos as f32 * f);
                    emb.push(pos as f32 * f);
                }
            } else {
                for &f in rope.inv_freq() {
                    emb.push(pos as f32 * f);
                }
                for &f in rope.inv_freq() {
                    emb.push(pos as f32 * f);
                }
            }
        }
        let emb = Array::from_slice(&emb, &[1, positions.len() as i32, rope.dim()]);
        (
            cos(&emb).unwrap().as_dtype(dtype).unwrap(),
            sin(&emb).unwrap().as_dtype(dtype).unwrap(),
        )
    }

    /// The pre-sc-24442 host interleaved-M-RoPE angle construction, verbatim.
    fn host_mrope_interleaved(
        rope: &Rope,
        rows: [&[i32]; 3],
        sections: [usize; 3],
        dtype: Dtype,
    ) -> (Array, Array) {
        let half = rope.inv_freq().len();
        let mut axis_of = vec![0usize; half];
        for (axis, offset) in [(1usize, 1usize), (2usize, 2usize)] {
            let length = (sections[axis] * 3).min(half);
            let mut c = offset;
            while c < length {
                axis_of[c] = axis;
                c += 3;
            }
        }
        let l = rows[0].len();
        let mut emb = Vec::new();
        #[allow(clippy::needless_range_loop)] // p cross-indexes all three position rows
        for p in 0..l {
            let freqs: Vec<f32> = (0..half)
                .map(|c| rows[axis_of[c]][p] as f32 * rope.inv_freq()[c])
                .collect();
            emb.extend_from_slice(&freqs);
            emb.extend_from_slice(&freqs);
        }
        let emb = Array::from_slice(&emb, &[1, l as i32, rope.dim()]);
        (
            cos(&emb).unwrap().as_dtype(dtype).unwrap(),
            sin(&emb).unwrap().as_dtype(dtype).unwrap(),
        )
    }

    fn bits(a: &Array) -> Vec<u32> {
        a.as_dtype(Dtype::Float32)
            .unwrap()
            .reshape(&[-1])
            .unwrap()
            .as_slice::<f32>()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }

    /// **AC (sc-24442): device-resident tables are bit-identical to the host construction they
    /// replace** — for every schedule the engine builds (standard, partial NeoX, partial
    /// interleaved, Llama-3, YaRN, proportional), contiguous (`cos_sin`, on-device `arange`) and
    /// explicit (`cos_sin_at`) positions, up to 131k, in f32 and bf16; and for both M-RoPE layouts
    /// with genuinely 3-D positions. Bit identity here is what keeps every decoder's greedy tokens
    /// unchanged.
    #[test]
    fn device_tables_are_bit_identical_to_host_construction() {
        let ropes = [
            Rope::standard(128, 1_000_000.0),
            Rope::partial(64, 10_000_000.0, false),
            Rope::partial(64, 10_000.0, true),
            Rope::llama3(128, 500_000.0, 8.0, 1.0, 4.0, 8192.0),
            Rope::yarn(64, 10_000.0, 40.0, 32.0, 1.0, 4096.0),
            Rope::proportional(512, 1_000_000.0, 0.25, 1.0),
        ];
        let explicit = [0, 1, 7, 255, 1023, 4095, 8191, 32_767, 65_535, 131_071, 3];
        for rope in &ropes {
            for dtype in [Dtype::Float32, Dtype::Bfloat16] {
                for (len, offset) in [(1, 0), (1, 131_000), (17, 0), (40, 8000)] {
                    let positions: Vec<i32> = (offset..offset + len).collect();
                    let (c, s) = rope.cos_sin(len, offset, dtype).unwrap();
                    let (hc, hs) = host_tables(rope, &positions, dtype);
                    assert_eq!(c.shape(), hc.shape());
                    assert_eq!(bits(&c), bits(&hc), "cos {rope:?} len {len} @ {offset}");
                    assert_eq!(bits(&s), bits(&hs), "sin {rope:?} len {len} @ {offset}");
                }
                let (c, s) = rope.cos_sin_at(&explicit, dtype).unwrap();
                let (hc, hs) = host_tables(rope, &explicit, dtype);
                assert_eq!(bits(&c), bits(&hc), "cos_at {rope:?}");
                assert_eq!(bits(&s), bits(&hs), "sin_at {rope:?}");
            }
        }

        let t: Vec<i32> = (0..23).collect();
        let h: Vec<i32> = (0..23).map(|i| 4000 + i / 3).collect();
        let w: Vec<i32> = (0..23).map(|i| (i * 5) % 11).collect();
        let q36 = Rope::partial(Q36_ROT, Q36_THETA, false);
        let q3vl = Rope::standard(QWEN_HEAD_DIM, 5_000_000.0);
        for (rope, sections) in [(&q36, Q36_SECTIONS), (&q3vl, [24, 20, 20])] {
            let (c, s) = rope
                .mrope_interleaved_cos_sin([&t, &h, &w], sections, Dtype::Bfloat16)
                .unwrap();
            let (hc, hs) = host_mrope_interleaved(rope, [&t, &h, &w], sections, Dtype::Bfloat16);
            assert_eq!(bits(&c), bits(&hc), "interleaved mrope cos");
            assert_eq!(bits(&s), bits(&hs), "interleaved mrope sin");
        }
        // Chunked (Qwen2.5-VL) M-RoPE: each chunk is the matching axis' host table's chunk.
        let rope = Rope::standard(QWEN_HEAD_DIM, QWEN_THETA);
        let (c, _) = rope
            .mrope_cos_sin([&t, &h, &w], QWEN_SECTIONS, Dtype::Float32)
            .unwrap();
        let axis_tables = [&t, &h, &w].map(|r| bits(&host_tables(&rope, r, Dtype::Float32).0));
        let got = bits(&c);
        let hd = QWEN_HEAD_DIM as usize;
        let doubled = [16usize, 24, 24, 16, 24, 24];
        for pos in 0..t.len() {
            let mut ch = 0;
            for (chunk, &width) in doubled.iter().enumerate() {
                for _ in 0..width {
                    let i = pos * hd + ch;
                    assert_eq!(
                        got[i],
                        axis_tables[chunk % 3][i],
                        "chunked mrope [{pos},{ch}]"
                    );
                    ch += 1;
                }
            }
        }
    }

    #[test]
    fn standard_inv_freq_matches_formula() {
        let rope = Rope::standard(8, 10000.0);
        assert_eq!(rope.inv_freq().len(), 4);
        // inv_freq[0] is always 1.0 (theta^0); inv_freq[i] = theta^(-2i/dim).
        assert!((rope.inv_freq()[0] - 1.0).abs() < 1e-6);
        let expected1 = 1.0f32 / 10000.0f32.powf(2.0 / 8.0);
        assert!((rope.inv_freq()[1] - expected1).abs() < 1e-6);
        assert!(!rope.interleaved());
    }

    #[test]
    fn llama3_with_unit_factor_equals_standard() {
        let std_rope = Rope::standard(128, 500000.0);
        let l3 = Rope::llama3(128, 500000.0, 1.0, 1.0, 4.0, 8192.0);
        for (a, b) in std_rope.inv_freq().iter().zip(l3.inv_freq()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn llama3_scales_low_frequencies_down() {
        // With factor 8, the lowest-frequency (i.e. largest i) components get divided by ~8.
        let std_rope = Rope::standard(128, 500000.0);
        let l3 = Rope::llama3(128, 500000.0, 8.0, 1.0, 4.0, 8192.0);
        let last = std_rope.inv_freq().len() - 1;
        // The very lowest frequency is long-wavelength -> divided by factor.
        assert!(l3.inv_freq()[last] < std_rope.inv_freq()[last]);
        assert!((l3.inv_freq()[last] - std_rope.inv_freq()[last] / 8.0).abs() < 1e-9);
    }

    #[test]
    fn yarn_blends_extrapolated_and_interpolated_frequencies() {
        // DeepSeek-V2-Lite params: rope_dim 64, theta 1e4, factor 40, beta 32/1, orig ctx 4096.
        // Correction range is dims [10, 23]: below it the frequency is extrapolated (plain), above it
        // interpolated (plain / factor), with a linear ramp between.
        let rope = Rope::yarn(64, 10000.0, 40.0, 32.0, 1.0, 4096.0);
        assert!(rope.interleaved());
        assert_eq!(rope.dim(), 64);
        assert_eq!(rope.inv_freq().len(), 32);

        let extra = |i: usize| 1.0f32 / 10000f32.powf((2 * i) as f32 / 64.0);
        // High-frequency dims (i ≤ low=10) are extrapolated unchanged.
        assert!((rope.inv_freq()[0] - extra(0)).abs() < 1e-9); // == 1.0
        assert!((rope.inv_freq()[10] - extra(10)).abs() < 1e-6);
        // Low-frequency dims (i ≥ high=23) are interpolated: plain / factor.
        assert!((rope.inv_freq()[31] - extra(31) / 40.0).abs() < 1e-9);
        assert!((rope.inv_freq()[23] - extra(23) / 40.0).abs() < 1e-6);
        // A mid-band dim is a strict blend, between the two endpoints.
        let mid = rope.inv_freq()[16];
        assert!(mid < extra(16) && mid > extra(16) / 40.0, "{mid}");
        // Frequencies are monotonically decreasing across the head.
        for w in rope.inv_freq().windows(2) {
            assert!(w[0] > w[1], "not decreasing: {} !> {}", w[0], w[1]);
        }
    }

    #[test]
    fn cos_sin_shapes() {
        let rope = Rope::standard(16, 10000.0);
        let (c, s) = rope.cos_sin(5, 0, Dtype::Float32).unwrap();
        assert_eq!(c.shape(), &[1, 5, 16]);
        assert_eq!(s.shape(), &[1, 5, 16]);
    }

    #[test]
    fn position_zero_is_identity() {
        // At position 0, cos = 1 and sin = 0, so apply_rope is a no-op.
        let rope = Rope::standard(8, 10000.0);
        let (c, s) = rope.cos_sin(1, 0, Dtype::Float32).unwrap();
        // x: [b=1, seq=1, heads=1, head_dim=8]
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[1, 1, 1, 8]);
        let y = apply_rope(&x, &c, &s, false).unwrap();
        let yh = y.as_slice::<f32>().to_vec();
        let xh = x.as_slice::<f32>().to_vec();
        for (a, b) in xh.iter().zip(&yh) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn partial_rope_passes_through_unrotated_tail() {
        // rotary_dim 2 over a head_dim of 4: dims [2,4) must pass through unchanged at any position.
        let rope = Rope::partial(2, 10000.0, false);
        let (c, s) = rope.cos_sin(1, 3, Dtype::Float32).unwrap();
        assert_eq!(c.shape(), &[1, 1, 2]); // table width == rotary_dim
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 1, 1, 4]);
        let y = apply_rope(&x, &c, &s, false)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        // Tail (indices 2,3) untouched.
        assert!((y[2] - 3.0).abs() < 1e-5 && (y[3] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn interleaved_rope_rotates_even_odd_pairs() {
        // One pair (a, b) at the base frequency (inv_freq[0] = 1), position p: the interleaved
        // convention rotates (a, b) -> (a·cosp − b·sinp, a·sinp + b·cosp).
        let rope = Rope::partial(2, 10000.0, true);
        let p = 1.0f32;
        let (c, s) = rope.cos_sin(1, 1, Dtype::Float32).unwrap();
        let (a, b) = (0.7f32, -0.3f32);
        let x = Array::from_slice(&[a, b], &[1, 1, 1, 2]);
        let y = apply_rope(&x, &c, &s, true)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let (cp, sp) = (p.cos(), p.sin());
        assert!((y[0] - (a * cp - b * sp)).abs() < 1e-5, "{y:?}");
        assert!((y[1] - (a * sp + b * cp)).abs() < 1e-5, "{y:?}");
    }

    #[test]
    fn rotation_preserves_norm() {
        // RoPE is a rotation, so it preserves the L2 norm of each rotated pair.
        let rope = Rope::standard(4, 10000.0);
        let (c, s) = rope.cos_sin(3, 0, Dtype::Float32).unwrap();
        let x = Array::from_slice(
            &[
                1.0f32, 0.5, -0.5, 2.0, 0.3, 1.0, -1.0, 0.7, 2.0, -0.2, 0.1, 0.9,
            ],
            &[1, 3, 1, 4],
        );
        let y = apply_rope(&x, &c, &s, false).unwrap();
        let xh = x.as_slice::<f32>().to_vec();
        let yh = y.as_slice::<f32>().to_vec();
        let norm = |v: &[f32]| -> f32 { v.iter().map(|a| a * a).sum::<f32>().sqrt() };
        // each position is a 4-vector
        for pos in 0..3 {
            let xs = &xh[pos * 4..pos * 4 + 4];
            let ys = &yh[pos * 4..pos * 4 + 4];
            assert!((norm(xs) - norm(ys)).abs() < 1e-4, "pos {pos}");
        }
    }

    // Qwen2.5-VL M-RoPE: head_dim 128, theta 1e6, mrope_section [16,24,24] (sums to head_dim/2).
    const QWEN_HEAD_DIM: i32 = 128;
    const QWEN_THETA: f32 = 1_000_000.0;
    const QWEN_SECTIONS: [usize; 3] = [16, 24, 24];

    #[test]
    fn mrope_text_equals_1d() {
        // Acceptance gate: text-only positions (all three axis rows equal) must reproduce a plain 1D
        // cos_sin_at over that row, bit-for-bit (split → re-concatenate moves data, never arithmetic).
        let rope = Rope::standard(QWEN_HEAD_DIM, QWEN_THETA);
        let positions: Vec<i32> = (0..7).collect();
        let (c1, s1) = rope.cos_sin_at(&positions, Dtype::Float32).unwrap();
        let (cm, sm) = rope
            .mrope_cos_sin(
                [&positions, &positions, &positions],
                QWEN_SECTIONS,
                Dtype::Float32,
            )
            .unwrap();
        assert_eq!(cm.shape(), &[1, 7, QWEN_HEAD_DIM]);
        assert_eq!(cm.shape(), c1.shape());
        assert_eq!(cm.as_slice::<f32>(), c1.as_slice::<f32>());
        assert_eq!(sm.as_slice::<f32>(), s1.as_slice::<f32>());
    }

    #[test]
    fn mrope_mixed_matches_reference_assembly() {
        // A genuinely 3-axis case: channel `c` must take its angle from axis `axis(c)` at frequency
        // inv_freq[c % half] (NeoX `cat(freqs, freqs)`), where axis(c) is the i%3 of the doubled
        // section chunk c falls in: chunks [0,16) [16,40) [40,64) [80? ...] → axes 0,1,2,0,1,2.
        let rope = Rope::standard(QWEN_HEAD_DIM, QWEN_THETA);
        let half = (QWEN_HEAD_DIM / 2) as usize; // 64
        let rows: [Vec<i32>; 3] = [vec![0, 5, 11], vec![2, 3, 9], vec![7, 1, 4]];
        let l = rows[0].len();
        let (cm, sm) = rope
            .mrope_cos_sin(
                [&rows[0], &rows[1], &rows[2]],
                QWEN_SECTIONS,
                Dtype::Float32,
            )
            .unwrap();
        assert_eq!(cm.shape(), &[1, l as i32, QWEN_HEAD_DIM]);

        // Map each channel to its source axis via the doubled-section chunk boundaries.
        let doubled = [
            QWEN_SECTIONS[0],
            QWEN_SECTIONS[1],
            QWEN_SECTIONS[2],
            QWEN_SECTIONS[0],
            QWEN_SECTIONS[1],
            QWEN_SECTIONS[2],
        ];
        let mut axis_of = vec![0usize; QWEN_HEAD_DIM as usize];
        let mut c = 0usize;
        for (chunk, &w) in doubled.iter().enumerate() {
            for _ in 0..w {
                axis_of[c] = chunk % 3;
                c += 1;
            }
        }

        let inv = rope.inv_freq();
        let cos_h = cm.as_slice::<f32>().to_vec();
        let sin_h = sm.as_slice::<f32>().to_vec();
        let hd = QWEN_HEAD_DIM as usize;
        #[allow(clippy::needless_range_loop)]
        // pos cross-indexes rows[axis][pos] and the flat table
        for pos in 0..l {
            for ch in 0..hd {
                let p = rows[axis_of[ch]][pos] as f32;
                let angle = p * inv[ch % half];
                let idx = pos * hd + ch;
                assert!((cos_h[idx] - angle.cos()).abs() < 1e-5, "cos[{pos},{ch}]");
                assert!((sin_h[idx] - angle.sin()).abs() < 1e-5, "sin[{pos},{ch}]");
            }
        }
    }

    #[test]
    fn mrope_rejects_bad_sections() {
        // Sections must sum to dim/2 (64 here); [16,24,16] sums to 56 → typed error, no panic.
        let rope = Rope::standard(QWEN_HEAD_DIM, QWEN_THETA);
        let positions = [0, 1, 2];
        let err = rope
            .mrope_cos_sin(
                [&positions, &positions, &positions],
                [16, 24, 16],
                Dtype::Float32,
            )
            .unwrap_err();
        assert!(matches!(err, Error::Msg(_)), "{err:?}");
    }

    #[test]
    fn mrope_rejects_interleaved() {
        // The doubled-section split is meaningless for the GPT-J interleaved layout.
        let rope = Rope::partial(QWEN_HEAD_DIM, QWEN_THETA, true);
        let positions = [0, 1, 2];
        let err = rope
            .mrope_cos_sin(
                [&positions, &positions, &positions],
                QWEN_SECTIONS,
                Dtype::Float32,
            )
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    }

    // Qwen3.6 interleaved M-RoPE: partial rotary_dim 64, theta 1e7, mrope_section [11,11,10].
    const Q36_ROT: i32 = 64;
    const Q36_THETA: f32 = 10_000_000.0;
    const Q36_SECTIONS: [usize; 3] = [11, 11, 10];

    #[test]
    fn mrope_interleaved_text_equals_1d() {
        // Acceptance gate: text-only (all three rows equal) must reproduce a plain 1D cos_sin_at over
        // that row, bit-for-bit — the invariant that keeps the Qwen3.6 text path unchanged.
        let rope = Rope::partial(Q36_ROT, Q36_THETA, false);
        let positions: Vec<i32> = (0..6).collect();
        let (c1, s1) = rope.cos_sin_at(&positions, Dtype::Float32).unwrap();
        let (cm, sm) = rope
            .mrope_interleaved_cos_sin(
                [&positions, &positions, &positions],
                Q36_SECTIONS,
                Dtype::Float32,
            )
            .unwrap();
        assert_eq!(cm.shape(), &[1, 6, Q36_ROT]);
        assert_eq!(cm.as_slice::<f32>(), c1.as_slice::<f32>());
        assert_eq!(sm.as_slice::<f32>(), s1.as_slice::<f32>());
    }

    #[test]
    fn mrope_interleaved_matches_reference() {
        // A genuinely-3D case vs the reference `apply_interleaved_mrope` (oracle from /tmp/gen_mrope.py).
        let j: serde_json::Value =
            serde_json::from_str(include_str!("../models/testdata/qwen35_mrope_oracle.json"))
                .unwrap();
        let m = &j["mrope"];
        let row = |k: &str| -> Vec<i32> {
            m[k].as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect()
        };
        let exp = |k: &str| -> Vec<f32> {
            m[k].as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let (t, h, w) = (row("t"), row("h"), row("w"));
        let rope = Rope::partial(Q36_ROT, Q36_THETA, false);
        let (cos, sin) = rope
            .mrope_interleaved_cos_sin([&t, &h, &w], Q36_SECTIONS, Dtype::Float32)
            .unwrap();
        let cmp = |got: &[f32], exp: &[f32]| {
            got.iter()
                .zip(exp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            cmp(cos.as_slice::<f32>(), &exp("cos")) < 1e-6,
            "interleaved mrope cos vs reference"
        );
        assert!(
            cmp(sin.as_slice::<f32>(), &exp("sin")) < 1e-6,
            "interleaved mrope sin vs reference"
        );
    }
}
