//! Native operations on the publisher's Glimmer INT4 grid.
use crate::Result;
use core_llm::glimmer::int4::KV_GROUP;
use mlx_rs::{ops::stack_axis, Array, Dtype};

/// Round normalized FP32 quantizer inputs (|x| <= 128) to nearest, ties to
/// even. At 1.5 * 2^23 the FP32 spacing on both sides is 1.
pub fn round_ties_even(x: &Array) -> Result<Array> {
    if x.dtype() != Dtype::Float32 {
        return Err("Glimmer quantizer requires F32 ratios".into());
    }
    let shift = Array::from_f32(12_582_912.);
    Ok(x.add(&shift)?.subtract(&shift)?)
}

fn unpack(bytes: &Array, group: i32) -> Result<Array> {
    let packed = bytes.as_dtype(Dtype::Float32)?;
    let hi = packed.multiply(Array::from_f32(0.0625))?.floor()?;
    let lo = packed.subtract(hi.multiply(Array::from_f32(16.))?)?;
    Ok(stack_axis(&[lo, hi], 2)?.reshape(&[-1, group])?)
}

/// Decode the channel groups of one global K or V block, flattened
/// across batch, head and token. The offset is added before scaling.
pub fn decode_fractional(codes: &Array, scales: &Array, offsets: &Array) -> Result<Array> {
    if codes.ndim() != 2
        || codes.shape()[1] != (KV_GROUP / 2) as i32
        || codes.dtype() != Dtype::Uint8
        || [scales, offsets]
            .iter()
            .any(|p| p.shape() != [codes.shape()[0], 1] || p.dtype() != Dtype::Float16)
    {
        return Err("invalid Glimmer Q4 KV operands".into());
    }
    Ok(unpack(codes, KV_GROUP as i32)?
        .add(offsets.as_dtype(Dtype::Float32)?)?
        .multiply(scales.as_dtype(Dtype::Float32)?)?
        .as_dtype(Dtype::Bfloat16)?)
}
