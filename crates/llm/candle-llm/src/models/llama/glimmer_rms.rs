//! Glimmer text RMS: normalize and weight in FP32, narrow the result once.
//! A unit weight makes the same operation scale-free for embedding and Q/K.
use super::{DType, Device, Result, Tensor};
#[cfg(feature = "model-inference-proof")]
use core_llm::math_record::{note, NORM};

#[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
pub(super) mod diagnostic;

/// A local shard shares the embedding unit. A remote shard needs only a
/// head-sized unit, without copying the backing storage of a narrow view.
pub(super) fn head_unit(unit: &Tensor, head_dim: usize, device: &Device) -> Result<Tensor> {
    if unit.device().same_device(device) {
        Ok(unit.narrow(0, 0, head_dim)?)
    } else {
        Ok(Tensor::ones(head_dim, DType::F32, device)?)
    }
}

pub(super) fn apply(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if x.device().is_cuda() && !candle_layers::op_mode::any_composable(&[x, weight]) {
        let width = x.dims().last().copied().unwrap_or(0);
        if candle_quant_kernels::glimmer_rms::supports(width, x.dtype()) {
            #[cfg(feature = "model-inference-proof")]
            note(NORM, Some("candle_quant_kernels::glimmer_rms"), DType::F32);
            return Ok(candle_quant_kernels::glimmer_rms::normalize(
                x,
                &weight.to_dtype(DType::F32)?,
                eps,
            )?);
        }
        // Tiny/nonvector fixtures retain the generic FP32 normalization.
        #[cfg(feature = "model-inference-proof")]
        note(NORM, Some("candle_nn::ops::rms_norm"), DType::F32);
        return Ok(candle_layers::norm::rms_norm_f32(x, weight, eps)?);
    }

    // Training needs a differentiable reciprocal square root. Powf has a
    // backward rule. Its reduction and rounding can differ from CUDA rsqrtf.
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let denom = (mean + eps)?;
    #[cfg(feature = "model-inference-proof")]
    note(NORM, None, denom.dtype());
    #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
    if let Some(out) = diagnostic::apply(x, weight, &xf, &denom, eps)? {
        return Ok(out);
    }
    let normalized = xf.broadcast_mul(&denom.powf(-0.5)?)?;
    Ok(normalized
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(x.dtype())?)
}

/// Whether [`arrange`] serves Q and K, the first two of `operands`. Training keeps the operations
/// that it can differentiate, and a proof that captures their results keeps them too.
pub(super) fn one_launch(operands: &[&Tensor]) -> bool {
    #[cfg(all(test, feature = "model-inference-proof"))]
    if super::glimmer_components::separate_qk() || crate::glimmer_phases::separates_qk() {
        return false;
    }
    operands[0].device().is_cuda()
        && operands[..2].iter().all(|heads| {
            let width = heads.dims().last().copied().unwrap_or(0);
            candle_quant_kernels::glimmer_rms::supports_qk(width, heads.dtype())
        })
        && !candle_layers::op_mode::any_composable(operands)
}

/// `glimmer_separate_qk` with one CUDA launch each for Q and K, bit for bit.
pub(super) fn arrange(
    q: &Tensor,
    k: &Tensor,
    unit: &Tensor,
    tables: Option<(&Tensor, &Tensor)>,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    use candle_quant_kernels::glimmer_rms::normalize_qk;
    let q = normalize_qk(q, Some(core_llm::glimmer::QK_SCALE_FACTOR), tables, eps)?;
    // Without a rotation, K needs its norm alone.
    let k = match tables {
        Some(_) => normalize_qk(k, None, tables, eps)?,
        None => apply(k, unit, eps)?,
    };
    Ok((q, k))
}

#[cfg(test)]
mod tests {
    use super::super::glimmer_scale_query;
    #[cfg(feature = "cuda")]
    use super::super::glimmer_separate_qk;
    use super::*;
    use crate::primitives::rope::{apply_glimmer_rope, Rope};
    use candle_core::Var;
    use half::bf16;

    const HEAD: usize = 128;

    /// Positions of one step and of a group whose sequences stand apart: the first ones, the edge
    /// of the local window, and past the long proof prompt.
    const POSITIONS: [i32; 10] = [0, 1, 2, 2046, 2047, 2048, 2049, 17_160, 17_161, 131_071];

    /// BF16 heads of every sign and of magnitudes from 2^-9 to 2^3, with zeros of both signs.
    fn heads(dims: [usize; 4], seed: u32, device: &Device) -> Result<Tensor> {
        let mut state = seed;
        let values: Vec<bf16> = (0..dims.iter().product())
            .map(|i: usize| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                match i % 29 {
                    0 => bf16::ZERO,
                    1 => bf16::NEG_ZERO,
                    _ => bf16::from_bits(
                        (((118 + state % 13) << 7) | ((state >> 9) & 0x807f)) as u16,
                    ),
                }
            })
            .collect();
        Ok(Tensor::from_vec(values, &dims, device)?)
    }

    fn bits(t: &Tensor) -> Result<Vec<u16>> {
        let values = t.flatten_all()?.to_vec1::<bf16>()?;
        Ok(values.into_iter().map(bf16::to_bits).collect())
    }

    /// The kernel's arithmetic on one normalized head.
    fn kernel_head(x: &[bf16], scale: Option<f32>, angles: Option<[&[f32]; 2]>) -> Vec<u16> {
        let values: Vec<f32> = x
            .iter()
            .map(|x| match scale {
                Some(scale) => bf16::from_f32(x.to_f32() * scale + 0.).to_f32(),
                None => x.to_f32(),
            })
            .collect();
        let turned = |i: usize| {
            if i < 64 {
                -values[i + 64]
            } else {
                values[i - 64]
            }
        };
        (0..HEAD)
            .map(|i| match angles {
                Some([cos, sin]) => values[i] * cos[i] + turned(i) * sin[i],
                None => values[i],
            })
            .map(|y| bf16::from_f32(y).to_bits())
            .collect()
    }

    #[test]
    fn glimmer_heads_keep_the_bits_of_their_separate_steps() -> Result<()> {
        const HEADS: usize = 64;
        let device = Device::Cpu;
        let rope = Rope::glimmer(HEAD, 500_000., &device)?;
        let scale = core_llm::glimmer::QK_SCALE_FACTOR as f32;
        let (cos, sin) = rope.cos_sin_at(&POSITIONS, DType::F32, &device)?;
        let angles = [&cos, &sin].map(|t| t.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        for (batch, tokens) in [(1, 10), (2, 5)] {
            let x = heads([batch, tokens, HEADS, HEAD], 7, &device)?;
            let grid = |t: &Tensor| t.reshape((batch, tokens, HEAD));
            let (cos, sin) = (grid(&cos)?, grid(&sin)?);
            for scaled in [false, true] {
                let step = if scaled {
                    glimmer_scale_query(&x)?
                } else {
                    x.clone()
                };
                for rotated in [false, true] {
                    let want = if rotated {
                        apply_glimmer_rope(&step, &cos, &sin)?
                    } else {
                        step.clone()
                    };
                    let values = x.flatten_all()?.to_vec1::<bf16>()?;
                    let rows = values.chunks(HEAD).enumerate().flat_map(|(row, x)| {
                        let at = row / HEADS * HEAD;
                        let angles = angles.each_ref().map(|t| &t[at..at + HEAD]);
                        kernel_head(x, scaled.then_some(scale), rotated.then_some(angles))
                    });
                    let got: Vec<u16> = rows.collect();
                    assert_eq!(got, bits(&want)?, "scaled {scaled}, rotated {rotated}");
                }
            }
        }
        Ok(())
    }

    /// Rounding a product together with the sum would change this pair, which lies at a BF16 tie.
    #[test]
    fn glimmer_rotation_rounds_its_products_before_the_sum() -> Result<()> {
        let device = Device::Cpu;
        let mut x = [bf16::ZERO; HEAD];
        (x[0], x[64]) = (bf16::from_f32(1.0390625), bf16::from_f32(1.0078125));
        let (cos, sin) = ([0.987_759_5f32; HEAD], [0.15598454f32; HEAD]);
        let got = kernel_head(&x, None, Some([&cos, &sin]));
        let table = |t: &[f32; HEAD]| Tensor::from_slice(t, (1, 1, HEAD), &device);
        let heads = Tensor::from_slice(&x, (1, 1, 1, HEAD), &device)?;
        let want = apply_glimmer_rope(&heads, &table(&cos)?, &table(&sin)?)?;
        assert_eq!((got[0], &got), (0x3f5e, &bits(&want)?));
        Ok(())
    }

    /// One launch gives Q and K the bits of the separate operations, for a step, a block, a prompt
    /// tile and a group, with and without the rotation.
    #[test]
    #[cfg(feature = "cuda")]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn glimmer_heads_match_the_separate_operations_on_cuda() -> Result<()> {
        let device = crate::device::new_cuda_for_test()?;
        let rope = Rope::glimmer(HEAD, 500_000., &device)?;
        let unit = Tensor::ones(HEAD, DType::F32, &device)?;
        let x = heads([1, 1, 32, HEAD], 7, &device)?;
        assert!(one_launch(&[&x, &x, &unit]));
        let trained = Var::from_tensor(&x)?;
        assert!(!one_launch(&[&x, trained.as_tensor(), &unit]));
        let wide = x.to_dtype(DType::F32)?;
        assert!(!one_launch(&[&x, &wide, &unit]));
        for (batch, tokens) in [(1, 1), (1, 8), (1, 256), (3, 1), (3, 5)] {
            let q = heads([batch, tokens, 32, HEAD], 7, &device)?;
            let k = heads([batch, tokens, 2, HEAD], 11, &device)?;
            for first in POSITIONS {
                let shared = rope.cos_sin(tokens as i32, first, DType::F32, &device)?;
                let positions: Vec<i32> = (0..batch * tokens)
                    .map(|i| first + (i / tokens * 5 + i % tokens) as i32)
                    .collect();
                let (cos, sin) = rope.cos_sin_at(&positions, DType::F32, &device)?;
                let grid = |t: Tensor| t.reshape((batch, tokens, HEAD));
                let own = (grid(cos)?, grid(sin)?);
                for tables in [None, Some(&shared), Some(&own)] {
                    let tables = tables.map(|(cos, sin)| (cos, sin));
                    let got = __model_proof_output!(arrange(&q, &k, &unit, tables, 1e-5), pair)?;
                    let want = glimmer_separate_qk(&q, &k, &unit, tables, 1e-5)?;
                    let case = format!("{batch} x {tokens} from {first}");
                    assert_eq!(bits(&got.0)?, bits(&want.0)?, "Q, {case}");
                    assert_eq!(bits(&got.1)?, bits(&want.1)?, "K, {case}");
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_rms::tests::glimmer_heads_match_the_separate_operations_on_cuda");
        Ok(())
    }

    #[test]
    fn glimmer_rms_head_unit_matches_execution_device() -> Result<()> {
        let unit = Tensor::ones(6656, DType::F32, &Device::Cpu)?;
        let head = head_unit(&unit, 128, &Device::Cpu)?;
        assert!(head.device().same_device(unit.device()));
        assert_eq!(head.dtype(), DType::F32);
        assert_eq!(head.to_vec1::<f32>()?, vec![1.; 128]);
        assert_eq!(unit.dims(), &[6656]);
        Ok(())
    }

    #[test]
    fn glimmer_rms_multiplies_before_narrowing() -> Result<()> {
        let x = Tensor::new(&[[21f32, 3.]], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let weight = Tensor::new(&[1.5234375f32, 1.], &Device::Cpu)?;
        // Mean square 225: 21 * round_f32(1/15) exceeds round_f32(21/15)
        // by one ULP. The latter hits a BF16 tie after weighting (2.125).
        let y = apply(&x, &weight, 1e-6)?;
        assert_eq!(y.dtype(), DType::BF16);
        assert_eq!(y.to_dtype(DType::F32)?.to_vec2::<f32>()?[0][0], 2.140625);
        Ok(())
    }

    #[test]
    fn glimmer_rms_gradient_includes_reciprocal_scale() -> Result<()> {
        let x = Var::from_tensor(&Tensor::new(&[[3f32, 4.]], &Device::Cpu)?)?;
        let weight = Tensor::new(&[1f32, 2.], &Device::Cpu)?;
        let grads = apply(&x, &weight, 0.5)?.sum_all()?.backward()?;
        let dx = grads.get(&x).unwrap().to_vec2::<f32>()?;
        // d(sum(w*x/r))/dx_i = (w_i - x_i*(w.x)/(n*r²))/r.
        for (actual, expected) in dx[0].iter().zip([1. - 33. / 26., 2. - 44. / 26.]) {
            assert!((actual - expected / 13f32.sqrt()).abs() < 1e-6);
        }
        Ok(())
    }
}
