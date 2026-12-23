//! Bind one verified Glimmer Q8 matrix at a time. Keep the source blocks on
//! the host until the ordinary GGML import, then let the caller evict them.
use crate::llm_projection::{Error, QuantizedWeight, Result};
use crate::{from_ggml_block_tensor, Projection, Q8RowEmbedding, QuantizedLinear};
use candle_core::{quantized::QMatMul, DType, Device, Tensor};
use core_llm::{adapter::glimmer::Variant, glimmer::q8::Matrix};

pub enum Weight {
    Projection(Projection),
    Embedding(Q8RowEmbedding),
}

/// Use the shared weight map's checked lookup. The plan must outlive loading,
/// so the caller can recheck its seals after the last read.
pub fn load(
    matrix: &Matrix,
    mut read: impl FnMut(&str) -> Result<Tensor>,
    device: &Device,
) -> Result<Weight> {
    if matrix.variant() != Variant::CandleQ8 {
        return Err(Error::Unsupported("Glimmer requires Candle Q8_0".into()));
    }
    let stem = matrix.name();
    let blocks = read(&format!("{stem}.weight"))?;
    let bias = matrix
        .biased()
        .then(|| read(&format!("{stem}.bias")))
        .transpose()?;
    bind(
        stem,
        matrix.dims(),
        matrix.embedding(),
        &blocks,
        bias,
        device,
    )
}

fn bind(
    stem: &str,
    (rows, cols): (usize, usize),
    embedding: bool,
    blocks: &Tensor,
    bias: Option<Tensor>,
    device: &Device,
) -> Result<Weight> {
    if blocks.dtype() != DType::U8
        || blocks.dims() != [rows, cols / 32, 34]
        || !blocks.device().is_cpu()
        || !blocks.is_contiguous()
        || bias
            .as_ref()
            .is_some_and(|b| b.dtype() != DType::BF16 || b.dims() != [rows])
    {
        return Err(Error::Config(format!(
            "invalid Glimmer Q8 operands for {stem}"
        )));
    }
    if embedding {
        return Ok(Weight::Embedding(Q8RowEmbedding::from_stored(
            stem, blocks, device,
        )?));
    }
    let bias = bias.map(|b| b.to_device(device)).transpose()?;
    // Use the shared byte-preserving import, then bind the packed variant
    // explicitly. QMatMul::from_qtensor can expand a whole table when
    // CANDLE_DEQUANTIZE_ALL or CANDLE_DEQUANTIZE_ALL_F16 is set.
    let q = from_ggml_block_tensor(blocks, device)?;
    Ok(Weight::Projection(Projection::Quantized(QuantizedLinear {
        inner: QuantizedWeight::Matmul(QMatMul::QTensor(q.into())),
        bias,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_q8_preserves_ggml_blocks_and_refuses_dense_or_wrong_width() -> Result<()> {
        let cpu = &Device::Cpu;
        let raw: Vec<u8> = (0..136).collect();
        let blocks = Tensor::from_vec(raw.clone(), (2, 2, 34), cpu)?;
        let load = |t: &Tensor, embedding| bind("fixture", (2, 64), embedding, t, None, cpu);
        let Weight::Projection(Projection::Quantized(p)) = load(&blocks, false)? else {
            panic!("expected stored projection")
        };
        let (q, dequant) = p.indexed_source().unwrap();
        assert!(!dequant);
        assert_eq!(q.data()?.as_ref(), raw);
        let Weight::Embedding(e) = load(&blocks, true)? else {
            panic!("expected packed embedding")
        };
        assert_eq!(e.dims()?, (2, 64));
        assert_eq!(e.resident_bytes(), 136);
        assert!(load(&blocks.reshape((1, 4, 34))?, false).is_err());
        assert!(load(&Tensor::zeros((2, 64), DType::BF16, cpu)?, true).is_err());
        assert!(bind(
            "vision",
            (2, 64),
            false,
            &blocks,
            Some(Tensor::zeros(2, DType::F32, cpu)?),
            cpu
        )
        .is_err());
        Ok(())
    }
}
