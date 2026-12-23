//! Native operations on the publisher's Glimmer INT4 grid.
use candle_core::{DType, Result, Tensor};
use core_llm::glimmer::int4::KV_GROUP;

/// Round normalized FP32 quantizer inputs (|x| <= 128) to nearest, ties to
/// even. At 1.5 * 2^23 the FP32 spacing on both sides is 1. Candle's
/// `round` instead rounds half-integers away from zero.
pub fn round_ties_even(x: &Tensor) -> Result<Tensor> {
    if x.dtype() != DType::F32 {
        candle_core::bail!("Glimmer quantizer requires F32 ratios")
    }
    const SHIFT: f64 = 12_582_912.;
    (x + SHIFT)? - SHIFT
}

fn unpack(bytes: &Tensor, group: usize) -> Result<Tensor> {
    let packed = bytes.to_dtype(DType::F32)?;
    let hi = (&packed * 0.0625)?.floor()?;
    let lo = (&packed - (&hi * 16.)?)?;
    Tensor::stack(&[lo, hi], 2)?.reshape(((), group))
}

/// Decode the channel groups of one global K or V block, flattened
/// across batch, head and token. The offset is added before scaling.
pub fn decode_fractional(codes: &Tensor, scales: &Tensor, offsets: &Tensor) -> Result<Tensor> {
    let (rows, width) = codes.dims2()?;
    if width != KV_GROUP / 2
        || codes.dtype() != DType::U8
        || [scales, offsets]
            .iter()
            .any(|p| p.dims() != [rows, 1] || p.dtype() != DType::F16)
    {
        candle_core::bail!("invalid Glimmer Q4 KV operands")
    }
    unpack(codes, KV_GROUP)?
        .broadcast_add(&offsets.to_dtype(DType::F32)?)?
        .broadcast_mul(&scales.to_dtype(DType::F32)?)?
        .to_dtype(DType::BF16)
}
