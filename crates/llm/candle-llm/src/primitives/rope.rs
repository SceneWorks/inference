//! Rotary position embeddings — delegated to [`candle_layers::rope`] (`SW-6987` / `BACK-4`).

use candle_core::{DType, Device, Tensor};

use crate::error::Result;

/// A rotary embedding backed by [`candle_layers::rope::LlmRope`].
#[derive(Clone, Debug)]
pub struct Rope(candle_layers::rope::LlmRope);

impl Rope {
    pub fn with_training_frequency_storage(&self, dtype: DType) -> Result<Self> {
        Ok(Self(self.0.with_training_frequency_storage(dtype)?))
    }

    pub fn standard(head_dim: i32, theta: f32) -> Self {
        Self(candle_layers::rope::LlmRope::standard(head_dim, theta))
    }

    pub(crate) fn glimmer(dim: usize, theta: f32, device: &Device) -> Result<Self> {
        if dim == 0 || !dim.is_multiple_of(2) || !theta.is_finite() || theta <= 0. {
            return Err(crate::error::Error::Config(
                "invalid Glimmer RoPE geometry".into(),
            ));
        }
        // The Glimmer reference uses a float32 CUDA power, then a reciprocal.
        // A one-ULP host powf difference grows with absolute position. Compute
        // these 64 (text) or 24 (vision axis) values once on the model device.
        // Candle's tensor-exponent pow uses exp/log; scalar powf uses powf.
        let base = Tensor::new(&[theta], device)?;
        let powers = glimmer_exponents(dim)
            .map(|exponent| base.powf(f64::from(exponent)))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let inv = Tensor::cat(&powers, 0)?.recip()?.to_vec1::<f32>()?;
        Ok(Self::scaled_neox(inv, 1.))
    }

    pub fn partial(rotary_dim: i32, theta: f32, interleaved: bool) -> Self {
        Self(candle_layers::rope::LlmRope::partial(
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
        Self(candle_layers::rope::LlmRope::proportional(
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
        Self(candle_layers::rope::LlmRope::yarn(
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
        Self(candle_layers::rope::LlmRope::llama3(
            head_dim,
            theta,
            factor,
            low_freq_factor,
            high_freq_factor,
            original_context,
        ))
    }

    pub(crate) fn scaled_neox(inv_freq: Vec<f32>, attention_scale: f32) -> Self {
        Self(candle_layers::rope::LlmRope::scaled_neox(
            inv_freq,
            attention_scale,
        ))
    }

    pub(crate) fn attention_scale(&self) -> f32 {
        self.0.attention_scale()
    }

    pub fn dim(&self) -> usize {
        self.0.dim()
    }

    pub fn inv_freq(&self) -> &[f32] {
        self.0.inv_freq()
    }

    pub fn cos_sin(
        &self,
        seq_len: i32,
        offset: i32,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        Ok(self.0.cos_sin(seq_len, offset, dtype, device)?)
    }

    pub fn cos_sin_at(
        &self,
        positions: &[i32],
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        Ok(self.0.cos_sin_at(positions, dtype, device)?)
    }

    pub fn mrope_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        Ok(self
            .0
            .mrope_cos_sin(position_ids, sections, dtype, device)?)
    }

    pub fn mrope_interleaved_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        Ok(self
            .0
            .mrope_interleaved_cos_sin(position_ids, sections, dtype, device)?)
    }

    pub fn interleaved(&self) -> bool {
        self.0.interleaved()
    }
}

pub(super) fn trig_tables(angles: &Tensor, scale: f32, dtype: DType) -> Result<(Tensor, Tensor)> {
    Ok(candle_layers::rope::trig_tables(angles, scale, dtype)?)
}

/// Per-head RMSNorm (`weight: [head_dim]`) followed by [`apply_rope`] (delegated to
/// [`candle_layers::rope::rms_norm_rope_llm`]).
pub fn rms_norm_rope(
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
    cos: &Tensor,
    sin: &Tensor,
    interleaved: bool,
) -> Result<Tensor> {
    Ok(candle_layers::rope::rms_norm_rope_llm(
        x,
        weight,
        eps,
        cos,
        sin,
        interleaved,
    )?)
}

// torch.arange(0, dim, 2, float32) / dim on CUDA scales by the
// rounded reciprocal of the scalar denominator. This matters for dim 48.
fn glimmer_exponents(dim: usize) -> impl Iterator<Item = f32> {
    let scale = (dim as f32).recip();
    (0..dim).step_by(2).map(move |lane| lane as f32 * scale)
}

/// Glimmer rotates the normalized rows in FP32 and narrows only the result.
pub(crate) fn apply_glimmer_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    Ok(apply_rope(&x.to_dtype(DType::F32)?, cos, sin, false)?.to_dtype(x.dtype())?)
}

/// Apply rotary embeddings to `[batch, seq, heads, head_dim]` (delegated to
/// [`candle_layers::rope::apply_rope_llm`]).
pub fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor, interleaved: bool) -> Result<Tensor> {
    Ok(candle_layers::rope::apply_rope_llm(
        x,
        cos,
        sin,
        interleaved,
    )?)
}

#[cfg(test)]
use crate::error::Error;

#[cfg(test)]
#[path = "rope/training_precision_tests.rs"]
mod training_precision_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_positive_power_then_reciprocal_preserves_axis_geometry() -> Result<()> {
        for (dim, theta) in [(128, 500000f32), (48, 10000f32)] {
            let rope = Rope::glimmer(dim, theta, &Device::Cpu)?;
            assert_eq!(rope.dim(), dim);
            assert!(!rope.interleaved());
            for (i, value) in rope.inv_freq().iter().enumerate() {
                let e = (2 * i) as f32 * (dim as f32).recip();
                assert_eq!(*value, theta.powf(e).recip());
            }
        }
        let e = glimmer_exponents(48).nth(5).unwrap();
        assert_eq!(e.to_bits(), 0x3e55_5556);
        assert_ne!(e, 10f32 / 48.);
        Ok(())
    }

    #[test]
    fn glimmer_rotation_distinguishes_adjacent_powers() {
        // A synthetic split-half pair [1, 1]. Moving the rounded power by
        // one ULP can change the final BF16 bin without changing the pair.
        let bf = |v| half::bf16::from_f32(v).to_f32();
        let rotate = |power: f32| {
            let angle = 293f32 * power.recip();
            bf(angle.cos() - angle.sin())
        };
        assert_eq!(rotate(4.), 0.29296875);
        assert_eq!(rotate(f32::from_bits(4f32.to_bits() + 1)), 149. / 512.);
    }

    #[test]
    fn standard_inv_freq_matches_formula() {
        let rope = Rope::standard(8, 10000.0);
        assert_eq!(rope.inv_freq().len(), 4);
        assert!((rope.inv_freq()[0] - 1.0).abs() < 1e-6);
        let expected1 = 1.0f32 / 10000.0f32.powf(2.0 / 8.0);
        assert!((rope.inv_freq()[1] - expected1).abs() < 1e-6);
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
        let std_rope = Rope::standard(128, 500000.0);
        let l3 = Rope::llama3(128, 500000.0, 8.0, 1.0, 4.0, 8192.0);
        let last = std_rope.inv_freq().len() - 1;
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
        let (c, s) = rope.cos_sin(5, 0, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(c.dims(), &[1, 5, 16]);
        assert_eq!(s.dims(), &[1, 5, 16]);
    }

    #[test]
    fn position_zero_is_identity() {
        // At position 0, cos = 1 and sin = 0, so apply_rope is a no-op.
        let rope = Rope::standard(8, 10000.0);
        let (c, s) = rope.cos_sin(1, 0, DType::F32, &Device::Cpu).unwrap();
        let x = Tensor::from_vec(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            (1, 1, 1, 8),
            &Device::Cpu,
        )
        .unwrap();
        let y = apply_rope(&x, &c, &s, false).unwrap();
        let yh = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let xh = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (a, b) in xh.iter().zip(&yh) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn partial_rope_passes_through_unrotated_tail() {
        // rotary_dim 2 over a head_dim of 4: dims [2,4) must pass through unchanged at any position.
        let rope = Rope::partial(2, 10000.0, false);
        let (c, s) = rope.cos_sin(1, 3, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(c.dims(), &[1, 1, 2]); // table width == rotary_dim
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &Device::Cpu).unwrap();
        let y = apply_rope(&x, &c, &s, false)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Tail (indices 2,3) untouched.
        assert!((y[2] - 3.0).abs() < 1e-5 && (y[3] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn interleaved_rope_rotates_even_odd_pairs() {
        // One pair (a, b) at the base frequency (inv_freq[0] = 1), position p: the interleaved
        // convention rotates (a, b) -> (a·cosp − b·sinp, a·sinp + b·cosp).
        let rope = Rope::partial(2, 10000.0, true);
        let p = 1.0f32;
        let (c, s) = rope.cos_sin(1, 1, DType::F32, &Device::Cpu).unwrap();
        let (a, b) = (0.7f32, -0.3f32);
        let x = Tensor::from_vec(vec![a, b], (1, 1, 1, 2), &Device::Cpu).unwrap();
        let y = apply_rope(&x, &c, &s, true)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let (cp, sp) = (p.cos(), p.sin());
        assert!((y[0] - (a * cp - b * sp)).abs() < 1e-5, "{y:?}");
        assert!((y[1] - (a * sp + b * cp)).abs() < 1e-5, "{y:?}");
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
        let (c1, s1) = rope
            .cos_sin_at(&positions, DType::F32, &Device::Cpu)
            .unwrap();
        let (cm, sm) = rope
            .mrope_interleaved_cos_sin(
                [&positions, &positions, &positions],
                Q36_SECTIONS,
                DType::F32,
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(cm.dims(), &[1, 6, Q36_ROT as usize]);
        let v = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(v(&cm), v(&c1));
        assert_eq!(v(&sm), v(&s1));
    }

    #[test]
    fn mrope_interleaved_matches_reference() {
        // A genuinely-3D case vs the reference `apply_interleaved_mrope` (oracle gen_mrope.py).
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
            .mrope_interleaved_cos_sin([&t, &h, &w], Q36_SECTIONS, DType::F32, &Device::Cpu)
            .unwrap();
        let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cmp = |got: &[f32], exp: &[f32]| {
            got.iter()
                .zip(exp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            cmp(&flat(&cos), &exp("cos")) < 1e-6,
            "interleaved mrope cos vs reference"
        );
        assert!(
            cmp(&flat(&sin), &exp("sin")) < 1e-6,
            "interleaved mrope sin vs reference"
        );
    }

    #[test]
    fn mrope_interleaved_rejects_interleaved_layout() {
        // The half-split stitching is meaningless for the GPT-J interleaved pairing.
        let rope = Rope::partial(Q36_ROT, Q36_THETA, true);
        let p = [0, 1, 2];
        let err = rope
            .mrope_interleaved_cos_sin([&p, &p, &p], Q36_SECTIONS, DType::F32, &Device::Cpu)
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    }

    #[test]
    fn rotation_preserves_norm() {
        let rope = Rope::standard(4, 10000.0);
        let (c, s) = rope.cos_sin(3, 0, DType::F32, &Device::Cpu).unwrap();
        let x = Tensor::from_vec(
            vec![
                1.0f32, 0.5, -0.5, 2.0, 0.3, 1.0, -1.0, 0.7, 2.0, -0.2, 0.1, 0.9,
            ],
            (1, 3, 1, 4),
            &Device::Cpu,
        )
        .unwrap();
        let y = apply_rope(&x, &c, &s, false).unwrap();
        let xh = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let yh = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let norm = |v: &[f32]| -> f32 { v.iter().map(|a| a * a).sum::<f32>().sqrt() };
        for pos in 0..3 {
            let xs = &xh[pos * 4..pos * 4 + 4];
            let ys = &yh[pos * 4..pos * 4 + 4];
            assert!((norm(xs) - norm(ys)).abs() < 1e-4, "pos {pos}");
        }
    }
}
