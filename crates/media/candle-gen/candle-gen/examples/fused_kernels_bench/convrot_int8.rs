//! Rows for the ConvRot INT8 projection: the one-launch activation prep and the one-launch int8
//! GEMM, each against the chain it replaces (dense rotation then row quantizer; cuBLASLt int32
//! IGEMM then epilogue), and the whole projection, at MOSS-Image's 2304x1728 shape.

use candle_gen::candle_core::{DType, Result, Tensor};
use candle_gen::gen_core::convrot_int8::ConvRotInt8;
use candle_quant_kernels::convrot_int8::{
    ConvRotLinear, ProjectionResources, CONVROT_GEMM_PATH, CONVROT_PREP_PATH,
};

use crate::harness::{Bench, Row};

/// `(M, K, N)`: an attention projection and the two halves of a 3072 -> 8192 feed-forward.
const SHAPES: &[(usize, usize, usize)] = &[
    (16202, 3072, 3072),
    (16202, 3072, 8192),
    (16202, 8192, 3072),
];

pub fn rows(bench: &Bench) -> Result<Vec<Row>> {
    let dev = &bench.dev;
    let mut rows = Vec::new();
    let resources = ProjectionResources::default();
    for &(m, k, n) in SHAPES {
        let codes = Tensor::randn(0f32, 40.0, (n, k), dev)?
            .clamp(-127f32, 127f32)?
            .affine(1.0, 128.0)?
            .to_dtype(DType::U8)?;
        let scales = Tensor::full(1e-3f32, (n, 1), dev)?;
        let linear = ConvRotLinear::from_native_parts(
            &resources,
            ConvRotInt8 {
                in_features: k,
                out_features: n,
                rotation_group: 256,
                flat_scales: false,
            },
            codes,
            scales,
            None,
        )?;
        let x = Tensor::randn(0f32, 1.0, (1, m, k), dev)?.to_dtype(DType::BF16)?;
        let reference = |f: &dyn Fn() -> Result<()>| {
            let _prep = CONVROT_PREP_PATH.guard(Some(false));
            let _gemm = CONVROT_GEMM_PATH.guard(Some(false));
            f()
        };
        let fused = |f: &dyn Fn() -> Result<()>| {
            let _prep = CONVROT_PREP_PATH.guard(Some(true));
            let _gemm = CONVROT_GEMM_PATH.guard(Some(true));
            f()
        };
        let shape = format!("{m}x{k}->{n} bf16");
        if n == k {
            let prep = || linear.prepare(&x).map(drop);
            rows.push(bench.compare(
                "convrot_prep (rotate + row quantize)",
                &shape,
                || reference(&prep),
                || fused(&prep),
            )?);
        }
        let prepared = linear.prepare(&x)?;
        let gemm = || linear.forward_prepared(&prepared, None).map(drop);
        rows.push(bench.compare(
            "convrot_gemm (int8 GEMM + epilogue)",
            &shape,
            || reference(&gemm),
            || fused(&gemm),
        )?);
        let whole = || linear.forward(&x).map(drop);
        rows.push(bench.compare(
            "ConvRotLinear forward",
            &shape,
            || reference(&whole),
            || fused(&whole),
        )?);
    }
    Ok(rows)
}
