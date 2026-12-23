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
    #[cfg(feature = "cuda")]
    let q = if device.is_cuda() {
        q.require_native_q8_1()?
    } else {
        q
    };
    Ok(Weight::Projection(Projection::Quantized(QuantizedLinear {
        inner: QuantizedWeight::Matmul(QMatMul::QTensor(q.into())),
        bias,
    })))
}

/// The provider binds bias separately, just as it does for the other
/// native projections. Quantize the input with MMVQ/MMQ and retain F32
/// through the vision bias addition before the one BF16 rounding.
pub struct Packed {
    weight: Weight,
    dims: (usize, usize),
    bytes: u64,
    device: Device,
    biased: bool,
}

impl Packed {
    pub fn load(matrix: &Matrix, blocks: &Tensor, device: &Device) -> Result<Self> {
        if matrix.variant() != Variant::CandleQ8 || !device.is_cuda() {
            return Err(Error::Unsupported("Glimmer requires CUDA Q8_0".into()));
        }
        Ok(Self {
            weight: bind(
                matrix.name(),
                matrix.dims(),
                matrix.embedding(),
                blocks,
                None,
                device,
            )?,
            dims: matrix.dims(),
            bytes: matrix.packed_bytes(),
            device: device.clone(),
            biased: matrix.biased(),
        })
    }
}

impl candle_nn::linear::NativeLinearWeight for Packed {
    fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let Weight::Projection(projection) = &self.weight else {
            candle_core::bail!("Glimmer embedding does not implement a projection")
        };
        if x.dtype() != DType::BF16
            || !x.device().same_device(&self.device)
            || self.biased != bias.is_some()
            || bias.is_some_and(|b| b.dtype() != DType::BF16 || b.dims() != [self.dims.0])
        {
            candle_core::bail!("invalid Glimmer Q8 operand")
        }
        let x = x.contiguous()?;
        let y = projection
            .forward(&if bias.is_some() {
                x.to_dtype(DType::F32)?
            } else {
                x
            })
            .map_err(candle_core::Error::wrap)?;
        if let Some(b) = bias {
            y.broadcast_add(&b.to_dtype(DType::F32)?)?
                .to_dtype(DType::BF16)
        } else {
            Ok(y)
        }
    }

    fn supports_embedding_lookup(&self) -> bool {
        matches!(self.weight, Weight::Embedding(_))
    }

    fn embedding_lookup(&self, ids: &Tensor, dtype: DType) -> candle_core::Result<Tensor> {
        let Weight::Embedding(table) = &self.weight else {
            candle_core::bail!("Glimmer Q8 projection cannot embed")
        };
        if dtype != DType::BF16 {
            candle_core::bail!("Glimmer Q8 requires BF16 embeddings")
        }
        table
            .forward(ids)
            .map_err(candle_core::Error::wrap)?
            .to_dtype(dtype)
    }

    fn dense_weight(&self) -> candle_core::Result<Tensor> {
        candle_core::bail!("Glimmer Q8 requires packed execution")
    }
    fn checkpoint_bias_dtype(&self) -> Option<DType> {
        self.biased.then_some(DType::BF16)
    }
    fn format_id(&self) -> &'static str {
        "glimmer-q8-0"
    }
    fn resident_bytes(&self) -> u64 {
        self.bytes
    }
    fn dims(&self) -> (usize, usize) {
        self.dims
    }
    fn device(&self) -> &Device {
        &self.device
    }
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
