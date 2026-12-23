//! W8A16 for the two expansion matrices of each Glimmer decoder layer.
//! W = FP32(signed code) * FP32(stored half scale). Keep the BF16 input
//! exactly representable and the product in FP32 until the output cast.
use super::{validate_blocks, Error, Execution, Matrix, Result};
use crate::attention::EAGER_ATTN_QUERY_CHUNK_SIZE as TOKENS;
use candle_core::{quantized::QTensor, DType, Device, Tensor};
use candle_quant_kernels::moe_gemv::{IndexedExperts, MoeRows};
use core_llm::glimmer::{HIDDEN_SIZE as K, INTERMEDIATE_SIZE as N};
use std::sync::Arc;

/// The manual operator diagnostic observes the actual FP32 accumulator
/// before the ordinary BF16 cast. A full-width result identifies GEMV.
#[cfg(feature = "model-inference-proof")]
pub type W8A16Witness = fn(&QTensor, usize, &Tensor);

#[cfg(feature = "model-inference-proof")]
thread_local! {
    static WITNESS: std::cell::Cell<Option<W8A16Witness>> = const { std::cell::Cell::new(None) };
}

#[cfg(feature = "model-inference-proof")]
pub fn w8a16_witness(witness: Option<W8A16Witness>) {
    WITNESS.with(|slot| assert_ne!(slot.replace(witness).is_some(), witness.is_some()));
}

const DECODE_ROWS: usize = 8;
const OUTPUT_ROWS: usize = 1024;

/// One packed pointer and the fixed zero indices used by the indexed GEMV.
pub const W8A16_AUX_BYTES: u64 = (8 + DECODE_ROWS * 4) as u64;
/// Temporary tensor bytes per active projection, excluding the returned
/// output and any allocator or cuBLAS overhead. Prefill dominates decode.
pub const W8A16_WORKSPACE_BYTES: u64 =
    (4 * (OUTPUT_ROWS * K + TOKENS * K) + 6 * TOKENS * OUTPUT_ROWS) as u64;

#[cfg(feature = "cuda")]
pub(super) fn require(dev: &candle_core::CudaDevice) -> Result<()> {
    use candle_core::cuda_backend::kernels;
    use candle_quant_kernels::{device_compute_cap, moe_gemv::MOE_GEMV_SRC};
    if device_compute_cap(dev).map_err(Error::Unsupported)? < (8, 0) {
        return Err(Error::Unsupported(
            "Glimmer W8A16 requires BF16 CUDA".into(),
        ));
    }
    require_fp32()?;
    let module = MOE_GEMV_SRC
        .compiled(dev)
        .map_err(|e| Error::Unsupported(e.to_string()))?;
    for dtype in ["f32", "bf16", "f16"] {
        module
            .function(&format!("moe_gemv_q8_0_{dtype}"))
            .map_err(|e| Error::Unsupported(e.to_string()))?;
    }
    for (module, symbol) in [
        (&kernels::QUANTIZED, "dequantize_block_q8_0_f32"),
        (&kernels::FILL, "copy2d_bf16"),
        (&kernels::CAST, "cast_bf16_f32"),
        (&kernels::CAST, "cast_f32_bf16"),
    ] {
        dev.get_or_load_func(symbol, module)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
    }
    Ok(())
}

fn require_fp32() -> Result<()> {
    #[cfg(feature = "cuda")]
    let reduced = candle_core::cuda_backend::gemm_reduced_precision_f32();
    #[cfg(not(feature = "cuda"))]
    let reduced = false;
    check_precision(reduced)
}

fn check_precision(reduced: bool) -> Result<()> {
    if reduced {
        return Err(Error::Unsupported("Glimmer W8A16 forbids TF32".into()));
    }
    Ok(())
}

fn tiles(length: usize, limit: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..length)
        .step_by(limit)
        .map(move |start| (start, (length - start).min(limit)))
}

fn check_rows(x: &Tensor) -> candle_core::Result<usize> {
    if x.dtype() != DType::BF16
        || x.dims().last() != Some(&K)
        || x.elem_count() == 0
        || !x.is_contiguous()
        || x.track_op()
    {
        candle_core::bail!("Glimmer W8A16 requires contiguous BF16 inference rows of width {K}")
    }
    Ok(x.elem_count() / K)
}

pub(super) struct Linear {
    matrix: Arc<QTensor>,
    gemv: IndexedExperts,
    indices: Tensor,
}

impl Linear {
    pub(super) fn load(matrix: &Matrix, blocks: &Tensor, device: &Device) -> Result<Self> {
        if matrix.dims() != (N, K)
            || !(matrix.name().ends_with(".mlp.gate_proj")
                || matrix.name().ends_with(".mlp.up_proj"))
            || matrix.biased()
            || matrix.embedding()
        {
            return Err(Error::Unsupported(
                "Glimmer W8A16 requires Q8_0 MLP gate/up".into(),
            ));
        }
        validate_blocks(matrix.name(), matrix.dims(), blocks)?;
        Execution::W8A16.require(device)?;
        let matrix = Arc::new(crate::from_ggml_block_tensor(blocks, device)?);
        // One entry selects this projection for every input row. The
        // Q8Dequant kernel reads the same resident blocks in registers.
        let gemv = IndexedExperts::ggml(std::slice::from_ref(&matrix), true)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        gemv.available()
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        let indices = Tensor::zeros((DECODE_ROWS, 1), DType::U32, device)?;
        Ok(Self {
            matrix,
            gemv,
            indices,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let rows = check_rows(x)?;
        let mut shape = x.dims().to_vec();
        *shape.last_mut().unwrap() = N;
        let x = x.reshape((rows, K))?;
        if rows <= DECODE_ROWS {
            let y = self
                .gemv
                .forward(
                    &x.to_dtype(DType::F32)?,
                    &self.indices.narrow(0, 0, rows)?,
                    MoeRows::PerToken,
                )
                .map_err(candle_core::Error::wrap)?;
            #[cfg(feature = "model-inference-proof")]
            if let Some(observe) = WITNESS.with(std::cell::Cell::get) {
                observe(&self.matrix, 0, &y.reshape((rows, N))?);
                // Same data and width, changing only the kernel. The replay
                // is never fed back into the model.
                let _ = self.tiled(&x)?;
            }
            return y.to_dtype(DType::BF16)?.reshape(shape);
        }
        self.tiled(&x)?.reshape(shape)
    }

    fn tiled(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let rows = x.dim(0)?;
        let y = Tensor::zeros((rows, N), DType::BF16, x.device())?;
        for (start, count) in tiles(rows, TOKENS) {
            let inputs = x.narrow(0, start, count)?.to_dtype(DType::F32)?;
            let out = y.narrow(0, start, count)?;
            for (first, width) in tiles(N, OUTPUT_ROWS) {
                // CUDA narrow_rows is a zero-copy view. Only the selected
                // output rows reach the native FP32 dequantizer and GEMM.
                let weight = self
                    .matrix
                    .narrow_rows(first, width)?
                    .dequantize(x.device())?;
                require_fp32().map_err(candle_core::Error::wrap)?;
                let part = inputs.matmul(&weight.t()?)?;
                #[cfg(feature = "model-inference-proof")]
                if let Some(observe) = WITNESS.with(std::cell::Cell::get) {
                    observe(&self.matrix, first, &part);
                }
                out.slice_set(&part.to_dtype(DType::BF16)?, 1, first)?;
            }
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    #[test]
    fn refuses_incompatible_device_precision_and_rows() -> Result<()> {
        assert!(matches!(
            Execution::W8A16.require(&Device::Cpu),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(check_precision(true), Err(Error::Unsupported(_))));
        check_precision(false)?;
        let x = Tensor::zeros((2, 4, K), DType::BF16, &Device::Cpu)?;
        assert_eq!(check_rows(&x)?, DECODE_ROWS);
        assert!(check_rows(&x.transpose(0, 1)?).is_err());
        assert!(check_rows(&x.narrow(2, 0, 32)?).is_err());
        assert!(check_rows(&x.to_dtype(DType::F32)?).is_err());
        let tracked = candle_core::Var::from_tensor(&x)?;
        assert!(check_rows(&tracked).is_err());
        Ok(())
    }

    #[test]
    fn bounded_workspace_and_tail_coverage() {
        assert_eq!(W8A16_AUX_BYTES, 40);
        assert_eq!(W8A16_WORKSPACE_BYTES, 34 << 20);
        assert_eq!(tiles(257, TOKENS).collect::<Vec<_>>(), [(0, 256), (256, 1)]);
        let rows: Vec<_> = tiles(N, OUTPUT_ROWS).collect();
        assert_eq!(rows.len(), 20);
        assert_eq!(rows.last(), Some(&(19456, 512)));
        assert_eq!(rows.iter().map(|(_, width)| width).sum::<usize>(), N);
    }

    #[test]
    fn stored_codes_keep_both_operands_until_the_output_rounding() -> Result<()> {
        // Two synthetic blocks. Inspect a row view of the second, including
        // negative signed codes and a stored FP16 scale.
        let mut raw = [0u8; 68];
        let scale = f16::from_f32(0.03);
        raw[34..36].copy_from_slice(&scale.to_le_bytes());
        raw[36..38].copy_from_slice(&[(-127i8) as u8, (-1i8) as u8]);
        let blocks = Tensor::from_slice(&raw, (2, 1, 34), &Device::Cpu)?;
        let q = crate::from_ggml_block_tensor(&blocks, &Device::Cpu)?;
        let row = q
            .narrow_rows(1, 1)?
            .dequantize(&Device::Cpu)?
            .to_vec2::<f32>()?;
        let w = &row[0];
        assert_eq!(w[..2], [-127. * scale.to_f32(), -scale.to_f32()]);
        let bf = |v| bf16::from_f32(v).to_f32();
        let x = bf(1. / 4096.);
        let exact = bf16::from_f32(w[0] * x + w[1]);
        assert_eq!(exact.to_bits(), 0xbcfd);
        assert_ne!(exact.to_f32(), bf(bf(w[0]) * x + bf(w[1])));
        // With a second activation of one, Q8_1 rounds x to zero.
        let d = f16::from_f32(1. / 127.).to_f32();
        assert_ne!(exact.to_f32(), bf(w[1] * (127. * d)));
        Ok(())
    }
}
