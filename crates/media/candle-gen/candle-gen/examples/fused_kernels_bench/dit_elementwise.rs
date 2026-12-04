//! Rows for the DiT element-wise kernels (`candle_gen::elementwise`) against their op chains: the
//! SiTU-GLU product and the gated residual, at MOSS-Image's 2304x1728 shape (`S = 16202` joint
//! tokens, width 3072, GLU half 8192) and at 1024² (`S = 4746`).

use candle_gen::candle_core::{DType, Result, Tensor};
use candle_gen::elementwise::{
    add_scaled, add_scaled_reference, situ, situ_reference, AddScale, ADD_SCALED_PATH, SITU_PATH,
};

use crate::harness::{Bench, Row};

const TOKENS: &[usize] = &[4746, 16202];

pub fn rows(bench: &Bench) -> Result<Vec<Row>> {
    let dev = &bench.dev;
    let mut rows = Vec::new();
    let _situ = SITU_PATH.guard(Some(true));
    let _add = ADD_SCALED_PATH.guard(Some(true));
    for &s in TOKENS {
        let glu = Tensor::randn(0f32, 2.0, (1, s, 2 * 8192), dev)?.to_dtype(DType::BF16)?;
        let (hidden, gate) = (glu.narrow(2, 0, 8192)?, glu.narrow(2, 8192, 8192)?);
        rows.push(bench.compare(
            "situ (SiTU-GLU product, interleaved halves)",
            &format!("1x{s}x8192 bf16"),
            || situ_reference(&hidden, &gate).map(drop),
            || situ(&hidden, &gate).map(drop),
        )?);
        let x = Tensor::randn(0f32, 1.0, (1, s, 3072), dev)?;
        let y = Tensor::randn(0f32, 1.0, (1, s, 3072), dev)?.to_dtype(DType::BF16)?;
        let row = Tensor::randn(0f32, 0.3, (1, 1, 3072), dev)?;
        rows.push(bench.compare(
            "add_scaled (gated residual)",
            &format!("1x{s}x3072 f32 + bf16, [1,1,D] f32 gate"),
            || add_scaled_reference(&x, &y, AddScale::Row(&row), DType::F32, DType::F32).map(drop),
            || add_scaled(&x, &y, AddScale::Row(&row), DType::F32, DType::F32).map(drop),
        )?);
    }
    Ok(rows)
}
