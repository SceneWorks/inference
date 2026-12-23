//! Pack verified Glimmer BF16 weights on CPU. scripts/release/glimmer_q8.py
//! owns staging, independent verification, provenance and publication.

#[path = "../../test-support/glimmer_q8.rs"]
mod glimmer_q8;

use glimmer_q8::Result;
use half::bf16;
use mlx_llm::primitives::QuantizedLinear;
use mlx_rs::{with_new_default_stream, Array, Stream};

const MLX: bool = true;

fn pack(values: &[bf16], width: usize) -> Result<Vec<Vec<u8>>> {
    // The snapshot writer uses MLX affine Q8 (not the optional stored-grid variant).
    with_new_default_stream(Stream::cpu(), || {
        let weight = Array::from_slice(values, &[(values.len() / width) as i32, width as i32]);
        let q = QuantizedLinear::quantize(&weight, glimmer_q8::MLX_GROUP as i32, 8, None)?;
        let params = |a: &Array| {
            a.as_slice::<bf16>()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect()
        };
        Ok(vec![
            q.weight
                .as_slice::<u32>()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            params(&q.scales),
            params(&q.biases),
        ])
    })
}

fn main() -> Result<()> {
    glimmer_q8::run()
}

#[test]
fn affine_codes_and_bf16_parameters_follow_group_order() {
    let mut values = [bf16::ZERO; 256];
    for (out, x) in values.iter_mut().zip([0., 255., 0.5, 1.5, 2.5, 100.]) {
        *out = bf16::from_f32(x);
    }
    values[128..192].fill(bf16::from_f32(-1.));
    values[192..].fill(bf16::from_f32(1.));
    let parts = pack(&values, 128).unwrap();
    assert_eq!(
        parts.iter().map(Vec::len).collect::<Vec<_>>(),
        [256, 16, 16]
    );
    // With scale -1 and bias 255, the first three ties land on 254, 254, 252.
    assert_eq!(&parts[0][..6], &[255, 0, 254, 254, 252, 155]);
    assert_eq!(&parts[0][6..32], &[255; 26]);
    assert_eq!(&parts[0][32..], &[0; 224]);
    let bytes = |xs: [f32; 8]| xs.map(bf16::from_f32).map(bf16::to_le_bytes).concat();
    // A constant group takes the max edge on a magnitude tie, including zero.
    let mut scales = [-1e-7; 8];
    scales[0] = -1.;
    assert_eq!(parts[1], bytes(scales));
    assert_eq!(parts[2], bytes([255., 0., 0., 0., -1., -1., 1., 1.]));
}
