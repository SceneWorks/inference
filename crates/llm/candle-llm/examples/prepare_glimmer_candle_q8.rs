//! Pack verified Glimmer BF16 weights on CPU. scripts/release/glimmer_q8.py
//! owns staging, independent verification, provenance and publication.

#[path = "../../test-support/glimmer_q8.rs"]
mod glimmer_q8;

use candle_core::{
    quantized::{GgmlDType, QTensor},
    Device, Tensor,
};
use glimmer_q8::Result;
use half::bf16;

const MLX: bool = false;

fn pack(values: &[bf16], width: usize) -> Result<Vec<Vec<u8>>> {
    // Same F32 input and native quantizer as candle-llm's prepare::store_blocks.
    let values: Vec<_> = values.iter().map(|x| x.to_f32()).collect();
    let src = Tensor::from_slice(&values, (values.len() / width, width), &Device::Cpu)?;
    let q = QTensor::quantize(&src, GgmlDType::Q8_0)?;
    Ok(vec![q.data()?.into_owned()])
}

fn main() -> Result<()> {
    glimmer_q8::run()
}

#[test]
fn blocks_have_little_endian_scale_and_signed_ties_away_from_zero() {
    let mut values = [bf16::ZERO; 128];
    for (out, x) in values.iter_mut().zip([127., -127., 0.5, -0.5, 2.5, -2.5]) {
        *out = bf16::from_f32(x);
    }
    values[64..].fill(bf16::from_f32(-127.));
    let bytes = pack(&values, 64).unwrap().remove(0);
    assert_eq!(bytes.len(), 136);
    assert_eq!(&bytes[..8], &[0, 0x3c, 127, 129, 1, 255, 3, 253]);
    assert_eq!(&bytes[8..68], &[0; 60]);
    for block in bytes[68..].chunks_exact(34) {
        assert_eq!(&block[..2], &[0, 0x3c]);
        assert_eq!(&block[2..], &[129; 32]);
    }
}
