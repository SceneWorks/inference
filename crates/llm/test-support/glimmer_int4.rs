//! Shared, non-learned arithmetic vectors for the three packed formats.
//! Expected BF16 bits computed independently with Python struct: load
//! little-endian binary16, apply packed_quant_config.json in FP32, add
//! 0x7fff + bit 16 to each FP32 bit pattern and keep its upper half.
use core_llm::glimmer::int4::{Format, MIN_SCALE};
use half::f16;

pub const SCALES: [f16; 2] = [f16::from_bits(0x2909), f16::from_bits(0x3401)];
pub const SHIFT: [f16; 2] = [f16::from_bits(0xc7cd), f16::from_bits(0xc609)];
pub const SIGNED: [i8; 8] = [-127, -63, -16, -1, 0, 1, 63, 127];
pub const NIBBLES: [u8; 8] = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];

pub fn expected(format: Format) -> Vec<u16> {
    let values: [&[u16]; 2] = match format {
        Format::FractionalQ4 => [
            &[
                0xbe9d, 0xbe89, 0xbe6a, 0xbe41, 0xbe19, 0xbde2, 0xbd91, 0xbd01, 0x3c00, 0x3d41,
                0x3db1, 0x3e01, 0x3e29, 0x3e51, 0x3e7a, 0x3e91,
            ],
            &[
                0xbfc1, 0xbfa1, 0xbf81, 0xbf42, 0xbf02, 0xbe85, 0xbc10, 0x3e77, 0x3efc, 0x3f3e,
                0x3f7e, 0x3f9f, 0x3fbf, 0x3fdf, 0x3fff, 0x4010,
            ],
        ],
        Format::AffineQ4 => [
            &[
                0xc0fa, 0xc0f8, 0xc0f7, 0xc0f6, 0xc0f5, 0xc0f3, 0xc0f2, 0xc0f1, 0xc0f0, 0xc0ee,
                0xc0ed, 0xc0ec, 0xc0eb, 0xc0e9, 0xc0e8, 0xc0e7,
            ],
            &[
                0xc0c1, 0xc0b9, 0xc0b1, 0xc0a9, 0xc0a1, 0xc099, 0xc091, 0xc089, 0xc081, 0xc072,
                0xc062, 0xc052, 0xc042, 0xc032, 0xc022, 0xc012,
            ],
        ],
        Format::SignedQ8 => [
            &[
                0xc0a0, 0xc01f, 0xbf21, 0xbd21, 0x0000, 0x3d21, 0x401f, 0x40a0,
            ],
            &[
                0xc1fe, 0xc17c, 0xc080, 0xbe80, 0x0000, 0x3e80, 0x417c, 0x41fe,
            ],
        ],
    };
    values
        .into_iter()
        .flat_map(|v| v.repeat(format.group() / v.len()))
        .collect()
}

pub fn tokens() -> Vec<f32> {
    let mut x = vec![-127., -3.5, -2.5, -1.5, 0.5, 1.5, 2.5, 127.];
    // amax/127 rounds DOWN to the smallest FP16 subnormal. The
    // normalized maximum is then 190, requiring symmetric clamping.
    x.extend([-190., -127., -126.5, -0.5, 0.5, 126.5, 127., 190.].map(|v| v * MIN_SCALE));
    x.extend([0.; 8]);
    x.extend([-1., -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.]);
    x
}

pub const ACTIVATION: [i8; 32] = [
    -127, -4, -2, -2, 0, 2, 2, 127, -127, -127, -126, 0, 0, 126, 127, 127, 0, 0, 0, 0, 0, 0, 0, 0,
    -127, -95, -64, -32, 32, 64, 95, 127,
];
pub const TOKEN_SCALES: [u16; 4] = [0x3c00, 1, 1, 0x2008];
