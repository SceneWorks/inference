//! Shared rotary / sinusoidal position helpers (sc-27286, SW-6128).
//!
//! Owned by [`candle_layers::rope`] and [`candle_layers::timestep`] (`SW-6987` / `BACK-4`, backed
//! by `candle_quant_kernels::media_rope`) and re-exported here verbatim so every existing
//! `candle_gen::rope::*` consumer and test keeps identical APIs and numerics.

pub use candle_layers::rope::{
    apply_interleaved_rope, apply_rope, apply_rope_1d, apply_rope_eager, apply_rope_freqs_cis,
    apply_rope_in_place, apply_rope_reference, freqs_cis_cos_sin, media_rope, mrope_cos_sin,
    mrope_positions, ntk_inv_freq, rms_norm_rope, rms_norm_rope_in_place, rms_norm_rope_reference,
    rope_sincos_from_ids, rotate_half, rotate_pairwise, yarn_inv_freq, AxialRope, AxialRope3,
    FreqsCisLayout, GeometryCache, RopeLayout, RopeMath, RopePairing, RopeRefusal, RopeSpec,
    TextRope, INTERLEAVED_BHSD_F32, RMS_NORM_ROPE_PATH, ROPE_PATH,
};
pub use candle_layers::timestep::sinusoidal_timestep_embedding;

#[cfg(test)]
use candle_core::{DType, Device, Tensor, D};

#[cfg(test)]
mod tests {
    use super::*;

    // ── SW-6128 shared RoPE: the reference chains equal the copies they replace, bit for bit ──

    fn randn(dims: &[usize], seed: u64) -> Tensor {
        // Deterministic xorshift values in [-2, 2) (no device RNG).
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0) as f32
            })
            .collect();
        Tensor::from_vec(v, dims, &Device::Cpu).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// `(cos, sin)` `[1, s, half]` of real angles.
    fn tables(s: usize, half: usize) -> (Tensor, Tensor) {
        let a = (randn(&[1, s, half], 99) * 3.0).unwrap();
        (a.cos().unwrap(), a.sin().unwrap())
    }

    /// Krea's pre-SW-6128 `transformer::rope::apply_interleaved_rope`, verbatim.
    fn krea_chain(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        let dt = x.dtype();
        let (b, s, h, hd) = x.dims4().unwrap();
        let half = hd / 2;
        let cos = cos.contiguous().unwrap().reshape((1, s, 1, half)).unwrap();
        let sin = sin.contiguous().unwrap().reshape((1, s, 1, half)).unwrap();
        let xr = x
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((b, s, h, half, 2))
            .unwrap();
        let xe = xr.narrow(4, 0, 1).unwrap().contiguous().unwrap();
        let xe = xe.reshape((b, s, h, half)).unwrap();
        let xo = xr.narrow(4, 1, 1).unwrap().contiguous().unwrap();
        let xo = xo.reshape((b, s, h, half)).unwrap();
        let out_e = (xe.broadcast_mul(&cos).unwrap() - xo.broadcast_mul(&sin).unwrap()).unwrap();
        let out_o = (xe.broadcast_mul(&sin).unwrap() + xo.broadcast_mul(&cos).unwrap()).unwrap();
        Tensor::stack(&[&out_e, &out_o], D::Minus1)
            .unwrap()
            .reshape((b, s, h, hd))
            .unwrap()
            .to_dtype(dt)
            .unwrap()
    }

    #[test]
    fn interleaved_reference_is_krea_chain_bit_for_bit() {
        let (s, h, d) = (7, 3, 16);
        let (cos, sin) = tables(s, d / 2);
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let x = randn(&[2, s, h, d], 1).to_dtype(dt).unwrap();
            let spec = RopeSpec::interleaved(RopeLayout::Bshd);
            let got = apply_rope_reference(&x, &cos, &sin, &spec).unwrap();
            assert_eq!(got.dtype(), dt);
            assert_eq!(bits(&got), bits(&krea_chain(&x, &cos, &sin)), "{dt:?}");
            // The public entry point on CPU is the same chain.
            assert_eq!(
                bits(&apply_rope(&x, &cos, &sin, &spec).unwrap()),
                bits(&got)
            );
        }
    }

    /// The HF half-split copy (Anima / Ideogram: tables cast to x's dtype, math in x's dtype) and
    /// the FLUX.2 Pixtral copy (all f32) with full-width `[s, hd]` tables.
    #[test]
    fn split_half_reference_is_the_hf_chains_bit_for_bit() {
        let (s, h, d) = (5, 2, 12);
        let (c, sn) = tables(s, d / 2);
        let cos = Tensor::cat(&[&c, &c], 2).unwrap();
        let sin = Tensor::cat(&[&sn, &sn], 2).unwrap();
        let hf = |x: &Tensor, cos: &Tensor, sin: &Tensor| -> Tensor {
            let cos = cos.to_dtype(x.dtype()).unwrap().unsqueeze(2).unwrap();
            let sin = sin.to_dtype(x.dtype()).unwrap().unsqueeze(2).unwrap();
            let x1 = x.narrow(3, 0, d / 2).unwrap();
            let x2 = x.narrow(3, d / 2, d / 2).unwrap();
            let rot = Tensor::cat(&[&x2.neg().unwrap(), &x1], 3).unwrap();
            (x.broadcast_mul(&cos).unwrap() + rot.broadcast_mul(&sin).unwrap()).unwrap()
        };
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let x = randn(&[1, s, h, d], 2).to_dtype(dt).unwrap();
            let native = RopeSpec::split_half(RopeLayout::Bshd).with_math(RopeMath::Native);
            let got = apply_rope_reference(&x, &cos, &sin, &native).unwrap();
            assert_eq!(bits(&got), bits(&hf(&x, &cos, &sin)), "native {dt:?}");
            // f32 math == the Pixtral chain (upcast, f32, cast back).
            let f32_spec = RopeSpec::split_half(RopeLayout::Bshd);
            let got = apply_rope_reference(&x, &cos, &sin, &f32_spec).unwrap();
            let want = hf(&x.to_dtype(DType::F32).unwrap(), &cos, &sin)
                .to_dtype(dt)
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "f32 {dt:?}");
            // A half-width table is the same rotation.
            let got_half = apply_rope_reference(&x, &c, &sn, &f32_spec).unwrap();
            assert_eq!(bits(&got_half), bits(&want), "half-width {dt:?}");
        }
    }

    /// FLUX.1's `apply_rope(x, freq_cis)` (rotation matrices, math in x's dtype) through the
    /// complex-table entry point.
    #[test]
    fn freqs_cis_matrix_entry_point_is_flux_apply_bit_for_bit() {
        let (b, h, s, d) = (1, 2, 6, 8);
        let (cos, sin) = tables(s, d / 2);
        // [1, s, half, 2, 2] = [[cos, -sin], [sin, cos]], then FLUX's unsqueeze(1).
        let fc = Tensor::stack(&[&cos, &sin.neg().unwrap(), &sin, &cos], 3)
            .unwrap()
            .reshape((1, s, d / 2, 2, 2))
            .unwrap()
            .unsqueeze(1)
            .unwrap();
        for dt in [DType::F32, DType::BF16] {
            let x = randn(&[b, h, s, d], 3).to_dtype(dt).unwrap();
            let fc = fc.to_dtype(dt).unwrap();
            let flux = {
                let xr = x.reshape((b, h, s, d / 2, 2)).unwrap();
                let x0 = xr.narrow(D::Minus1, 0, 1).unwrap();
                let x1 = xr.narrow(D::Minus1, 1, 1).unwrap();
                let fr0 = fc.get_on_dim(D::Minus1, 0).unwrap();
                let fr1 = fc.get_on_dim(D::Minus1, 1).unwrap();
                (fr0.broadcast_mul(&x0).unwrap() + fr1.broadcast_mul(&x1).unwrap())
                    .unwrap()
                    .reshape((b, h, s, d))
                    .unwrap()
            };
            let spec = RopeSpec::interleaved(RopeLayout::Bhsd).with_math(RopeMath::Native);
            let got = apply_rope_freqs_cis(&x, &fc, FreqsCisLayout::Matrix, &spec).unwrap();
            assert_eq!(bits(&got), bits(&flux), "{dt:?}");
            // The pairs layout of the same angles.
            let pairs = Tensor::stack(&[&cos, &sin], 3)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let got = apply_rope_freqs_cis(&x, &pairs, FreqsCisLayout::Pairs, &spec).unwrap();
            assert_eq!(bits(&got), bits(&flux), "pairs {dt:?}");
        }
        assert!(freqs_cis_cos_sin(&cos, FreqsCisLayout::Matrix).is_err());
    }

    #[test]
    fn partial_rotary_passes_the_tail_through_and_layouts_agree() {
        let (s, h, d, rd) = (4, 3, 10, 6);
        let (cos, sin) = tables(s, rd / 2);
        let x = randn(&[2, s, h, d], 4).to_dtype(DType::BF16).unwrap();
        for pairing in [RopePairing::Interleaved, RopePairing::SplitHalf] {
            let spec = RopeSpec::new(pairing, RopeLayout::Bshd).with_rotary_dim(rd);
            let got = apply_rope_reference(&x, &cos, &sin, &spec).unwrap();
            let tail = |t: &Tensor| bits(&t.narrow(3, rd, d - rd).unwrap());
            assert_eq!(
                tail(&got),
                tail(&x),
                "{pairing:?}: lanes past rd pass through"
            );
            let full = RopeSpec::new(pairing, RopeLayout::Bshd);
            let head =
                apply_rope_reference(&x.narrow(3, 0, rd).unwrap(), &cos, &sin, &full).unwrap();
            assert_eq!(
                bits(&got.narrow(3, 0, rd).unwrap()),
                bits(&head),
                "{pairing:?}"
            );
            // The same rotation on the permuted BHSD view, then permuted back.
            let bhsd = RopeSpec::new(pairing, RopeLayout::Bhsd).with_rotary_dim(rd);
            let xt = x.transpose(1, 2).unwrap();
            let gt = apply_rope_reference(&xt, &cos, &sin, &bhsd).unwrap();
            assert_eq!(
                bits(&gt.transpose(1, 2).unwrap()),
                bits(&got),
                "{pairing:?} bhsd"
            );
        }
        // A rank-4 table broadcast over heads, and a per-batch table, are accepted.
        let spec = RopeSpec::interleaved(RopeLayout::Bshd).with_rotary_dim(rd);
        let want = apply_rope_reference(&x, &cos, &sin, &spec).unwrap();
        let c4 = cos.unsqueeze(2).unwrap();
        let s4 = sin.unsqueeze(2).unwrap();
        assert_eq!(
            bits(&apply_rope_reference(&x, &c4, &s4, &spec).unwrap()),
            bits(&want)
        );
        let cb = Tensor::cat(&[&cos, &cos], 0).unwrap();
        let sb = Tensor::cat(&[&sin, &sin], 0).unwrap();
        assert_eq!(
            bits(&apply_rope_reference(&x, &cb, &sb, &spec).unwrap()),
            bits(&want)
        );
        let bad = RopeSpec::interleaved(RopeLayout::Bshd).with_rotary_dim(7);
        assert!(apply_rope_reference(&x, &cos, &sin, &bad).is_err());
    }

    /// `rms_norm_rope_reference` is Krea's `rms_scale` (f32 rms_norm, cast back) then its RoPE.
    #[test]
    fn rms_norm_rope_reference_is_krea_norm_then_rope() {
        let (s, h, d) = (5, 4, 32);
        let (cos, sin) = tables(s, d / 2);
        let w = (randn(&[d], 5) + 1.0).unwrap();
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let x = randn(&[1, s, h, d], 6).to_dtype(dt).unwrap();
            let normed = candle_nn::ops::rms_norm(
                &x.to_dtype(DType::F32).unwrap().contiguous().unwrap(),
                &w,
                1e-5,
            )
            .unwrap()
            .to_dtype(dt)
            .unwrap();
            let want = krea_chain(&normed, &cos, &sin);
            let spec = RopeSpec::interleaved(RopeLayout::Bshd);
            let got = rms_norm_rope_reference(&x, &w, 1e-5, &cos, &sin, &spec).unwrap();
            assert_eq!(bits(&got), bits(&want), "{dt:?}");
            assert_eq!(
                bits(&rms_norm_rope(&x, &w, 1e-5, &cos, &sin, &spec).unwrap()),
                bits(&want)
            );
        }
    }

    /// On CPU every entry point runs the reference, counted with its reason, and the in-place form
    /// leaves `x` untouched (it returns the reference's new tensor).
    #[test]
    fn cpu_calls_take_the_counted_reference_and_never_write_in_place() {
        let _rope = ROPE_PATH.guard(Some(true));
        let _rms = RMS_NORM_ROPE_PATH.guard(Some(true));
        let _media = crate::fused_path::media_fused_policy_guard(Some(true));
        let expected = if cfg!(feature = "cuda") {
            "not_cuda"
        } else {
            "cuda_feature_off"
        };
        let (s, h, d) = (3, 2, 8);
        let (cos, sin) = tables(s, d / 2);
        let w = randn(&[d], 7);
        let x = randn(&[1, s, h, d], 8);
        let before = bits(&x);
        let spec = RopeSpec::interleaved(RopeLayout::Bshd);

        let start = ROPE_PATH.thread_counts();
        let out = apply_rope_in_place(&x, &cos, &sin, &spec).unwrap();
        let d1 = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((d1.fused, d1.reference_for(expected)), (0, 1), "{d1}");
        assert_eq!(bits(&x), before, "x is untouched on the reference path");
        assert_eq!(
            bits(&out),
            bits(&apply_rope_reference(&x, &cos, &sin, &spec).unwrap())
        );

        let start = RMS_NORM_ROPE_PATH.thread_counts();
        rms_norm_rope_in_place(&x, &w, 1e-6, &cos, &sin, &spec).unwrap();
        let d2 = RMS_NORM_ROPE_PATH.thread_counts().since(&start);
        assert_eq!((d2.fused, d2.reference_for(expected)), (0, 1), "{d2}");
        assert_eq!(bits(&x), before);

        // The kernel switch off is recorded as `disabled` before anything else.
        ROPE_PATH.set_enabled(Some(false));
        let start = ROPE_PATH.thread_counts();
        apply_rope(&x, &cos, &sin, &spec).unwrap();
        let d3 = ROPE_PATH.thread_counts().since(&start);
        let off = if cfg!(feature = "cuda") {
            "disabled"
        } else {
            "cuda_feature_off"
        };
        assert_eq!(d3.reference_for(off), 1, "{d3}");
    }

    /// A tracked activation or norm weight takes the reference with a differentiable norm (E9):
    /// both `rms_norm_rope` entry points, in both precision branches, return the untracked value
    /// and backpropagate to `x` and `weight` exactly like a chain built from composable ops only
    /// (`rms_norm_slow` then the reference RoPE).
    #[test]
    fn tracked_rms_norm_rope_backpropagates_to_x_and_the_norm_weight() {
        let (s, h, d) = (3, 2, 8);
        let (cos, sin) = tables(s, d / 2);
        let x = candle_core::Var::from_tensor(&randn(&[1, s, h, d], 11)).unwrap();
        let w = candle_core::Var::from_tensor(&randn(&[d], 12).affine(0.25, 1.0).unwrap()).unwrap();
        let eps = 1e-6;
        let grads_of = |out: &Tensor| {
            let g = out.sqr().unwrap().sum_all().unwrap().backward().unwrap();
            [x.as_tensor(), w.as_tensor()].map(|v| {
                g.get(v)
                    .expect("a gradient reached the operand")
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            })
        };
        let max_diff = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max)
        };
        for pairing in [RopePairing::Interleaved, RopePairing::SplitHalf] {
            for math in [RopeMath::F32, RopeMath::Native] {
                let spec = RopeSpec {
                    math,
                    ..RopeSpec::new(pairing, RopeLayout::Bshd)
                };
                let slow = apply_rope_reference(
                    &candle_nn::ops::rms_norm_slow(x.as_tensor(), w.as_tensor(), eps as f32)
                        .unwrap(),
                    &cos,
                    &sin,
                    &spec,
                )
                .unwrap();
                let want = grads_of(&slow);
                let plain = rms_norm_rope(
                    &x.as_tensor().detach(),
                    &w.as_tensor().detach(),
                    eps,
                    &cos,
                    &sin,
                    &spec,
                )
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
                for in_place in [false, true] {
                    let entry = if in_place {
                        rms_norm_rope_in_place
                    } else {
                        rms_norm_rope
                    };
                    let out = entry(x.as_tensor(), w.as_tensor(), eps, &cos, &sin, &spec).unwrap();
                    let tag = format!("{pairing:?}/{math:?}/in_place={in_place}");
                    let value = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    let drift = max_diff(&value, &plain);
                    assert!(drift < 1e-5, "{tag}: slow norm drifted {drift}");
                    let got = grads_of(&out);
                    for (name, (g, r)) in ["x", "weight"].iter().zip(got.iter().zip(&want)) {
                        assert!(
                            g.iter().any(|v| *v != 0.0),
                            "{tag}: zero gradient at {name}"
                        );
                        let diff = max_diff(g, r);
                        assert!(diff < 1e-5, "{tag}: {name} gradient off by {diff}");
                    }
                }
            }
        }
    }

    #[test]
    fn sinusoidal_embedding_matches_the_inline_scaled_formula() {
        let dim = 16;
        let half = dim / 2;
        let t = 0.6180339f32;
        let got = sinusoidal_timestep_embedding(t, dim, 1000.0, &Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let ln = 10000f32.ln();
        for k in 0..half {
            let freq = (-ln * k as f32 / half as f32).exp();
            // The providers' original inline expression, bit for bit.
            let arg = t * 1000.0 * freq;
            assert_eq!(got[k].to_bits(), arg.cos().to_bits(), "cos lane {k}");
            assert_eq!(got[half + k].to_bits(), arg.sin().to_bits(), "sin lane {k}");
        }
        // scale = 1.0 is exactly the unscaled `t · freq` of the FLUX.2 copy.
        let unscaled = sinusoidal_timestep_embedding(t, dim, 1.0, &Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (k, got) in unscaled.iter().take(half).enumerate() {
            let freq = (-ln * k as f32 / half as f32).exp();
            assert_eq!(got.to_bits(), (t * freq).cos().to_bits());
        }
    }

    #[test]
    fn axial_omega_bands_start_at_theta_zero() {
        for (axes, starts) in [([16, 56, 56], [0, 8, 36]), ([8, 28, 28], [0, 4, 18])] {
            let rope = AxialRope3::new(10_000.0, axes);
            let om = rope.omega();
            assert_eq!(om.len(), axes.iter().sum::<usize>() / 2);
            for start in starts {
                assert_eq!(om[start], 1.0, "{axes:?} band at {start}");
            }
        }
    }

    #[test]
    fn axial_multi_grid_over_frame_copies_is_bitwise_the_frame_layout() {
        // The Lens builder walked `f in 0..frame` over ONE grid with frame position `f`; the shared
        // builder walks a grid list with frame position = grid index. Over `frame` copies of the grid
        // they must agree bit for bit — recompute the Lens loop inline as the reference.
        let (theta, axes, frame, lat_h, lat_w) = (10_000.0f32, [8usize, 28, 28], 3, 5, 6);
        let rope = AxialRope3::new(theta, axes);
        let (cos, sin) = rope
            .img_cos_sin_multi(&vec![(lat_h, lat_w); frame], &Device::Cpu)
            .unwrap();
        let (cos, sin) = (
            cos.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            sin.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        );
        let half = 32;
        let omega = rope.omega();
        let (h_center, w_center) = ((lat_h - lat_h / 2) as i64, (lat_w - lat_w / 2) as i64);
        for f in 0..frame {
            for h in 0..lat_h {
                for w in 0..lat_w {
                    let row = (f * lat_h * lat_w + h * lat_w + w) * half;
                    for (j, &om) in omega.iter().enumerate() {
                        let pos = if j < 4 {
                            f as i64
                        } else if j < 18 {
                            h as i64 - h_center
                        } else {
                            w as i64 - w_center
                        } as f32;
                        let a = pos * om;
                        assert_eq!(cos[row + j].to_bits(), a.cos().to_bits());
                        assert_eq!(sin[row + j].to_bits(), a.sin().to_bits());
                    }
                }
            }
        }
        let (txt_cos, _) = rope
            .txt_cos_sin_multi(2, &vec![(lat_h, lat_w); frame], &Device::Cpu)
            .unwrap();
        let txt_cos = txt_cos.to_vec2::<f32>().unwrap();
        let base = (lat_h / 2).max(lat_w / 2) as f32;
        assert_eq!(
            txt_cos[1][0].to_bits(),
            ((base + 1.0) * omega[0]).cos().to_bits()
        );
    }

    #[test]
    fn geometry_cache_hits_by_key_and_evicts_oldest_beyond_cap() {
        let cache: GeometryCache<usize, usize> = GeometryCache::new(2);
        let builds = std::cell::Cell::new(0);
        let get = |k: usize| {
            cache
                .get_or_build(k, || {
                    builds.set(builds.get() + 1);
                    Ok::<_, ()>(k * 10)
                })
                .unwrap()
        };
        assert_eq!(get(1), 10);
        assert_eq!(get(2), 20);
        assert_eq!(get(1), 10);
        assert_eq!(builds.get(), 2);
        assert_eq!(get(3), 30); // evicts 1
        assert_eq!(get(2), 20);
        assert_eq!(builds.get(), 3);
        assert_eq!(get(1), 10);
        assert_eq!(builds.get(), 4);
        let failed: GeometryCache<usize, usize> = GeometryCache::new(1);
        assert!(failed.get_or_build(7, || Err::<usize, _>("boom")).is_err());
        assert_eq!(failed.get_or_build(7, || Ok::<_, ()>(70)), Ok(70));
        failed.clear();
        assert_eq!(failed.get_or_build(7, || Ok::<_, ()>(71)), Ok(71));
    }

    /// SW-6129: [`apply_interleaved_rope`] now runs the shared chain off CUDA; on CPU that chain is
    /// bit-identical to the candle `rope_i` it replaced (f32 contiguous copy, rotate, cast back), for
    /// shared `[S, W]` and per-batch `[B, S, W]` tables, f32 / bf16 / f16 and a non-contiguous `x`.
    #[test]
    fn cpu_rope_i_equals_the_shared_interleaved_chain() {
        use candle_nn::rotary_emb::rope_i;
        let (b, h, s, d) = (2, 3, 7, 10);
        let angles = (randn(&[b, s, d / 2], 5) * 3.0).unwrap();
        let (cos3, sin3) = (angles.cos().unwrap(), angles.sin().unwrap());
        let cos2 = cos3.narrow(0, 0, 1).unwrap().squeeze(0).unwrap();
        let sin2 = sin3.narrow(0, 0, 1).unwrap().squeeze(0).unwrap();
        // A permuted view: `[B, S, H, D]` storage read as `[B, H, S, D]`.
        let bshd = randn(&[b, s, h, d], 6);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let x = bshd.to_dtype(dtype).unwrap().transpose(1, 2).unwrap();
            for (cos, sin) in [(&cos2, &sin2), (&cos3, &sin3)] {
                let xf = x.to_dtype(DType::F32).unwrap().contiguous().unwrap();
                let want = rope_i(&xf, cos, sin).unwrap().to_dtype(dtype).unwrap();
                let got = apply_interleaved_rope(&x, cos, sin).unwrap();
                assert_eq!(got.dims(), want.dims());
                assert_eq!(got.dtype(), dtype);
                assert_eq!(bits(&got), bits(&want), "{dtype:?} table {:?}", cos.dims());
            }
        }
    }
}
