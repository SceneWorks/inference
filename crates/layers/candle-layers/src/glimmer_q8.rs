//! Bind one verified Glimmer Q8 matrix at a time. Keep the source blocks on
//! the host until the ordinary GGML import, then let the caller evict them.
use crate::llm_projection::{Error, QuantizedWeight, Result};
use crate::{from_ggml_block_tensor, Projection, Q8RowEmbedding, QuantizedLinear};
use candle_core::{quantized::QMatMul, DType, Device, Tensor};
use core_llm::{adapter::glimmer::Variant, glimmer::q8::Matrix};

mod weight_only;

pub(crate) const W8A8_FORMAT: &str = "glimmer-q8-0";
pub(crate) const W8A16_FORMAT: &str = "glimmer-q8-0-w8a16";

/// Explicit activation contract. Both modes import the same stored Q8_0 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    W8A8,
    W8A16,
}

impl Execution {
    /// Resolve the selected kernels on the execution device before weight allocation.
    pub fn require(self, device: &Device) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = device {
            return match self {
                Self::W8A8 => candle_core::quantized::cuda::require_q8_0_kernels(dev)
                    .map_err(|e| Error::Unsupported(e.to_string())),
                Self::W8A16 => weight_only::require(dev),
            };
        }
        Err(Error::Unsupported(format!(
            "Glimmer {self:?} requires CUDA, got {:?}",
            device.location()
        )))
    }
}

#[cfg(feature = "model-inference-proof")]
pub use weight_only::{w8a16_witness, W8A16Witness};
pub use weight_only::{W8A16_AUX_BYTES, W8A16_WORKSPACE_BYTES};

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
    validate_blocks(stem, (rows, cols), blocks)?;
    if bias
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

fn validate_blocks(stem: &str, (rows, cols): (usize, usize), blocks: &Tensor) -> Result<()> {
    if blocks.dtype() != DType::U8
        || !cols.is_multiple_of(32)
        || blocks.dims() != [rows, cols / 32, 34]
        || !blocks.device().is_cpu()
        || !blocks.is_contiguous()
    {
        return Err(Error::Config(format!(
            "invalid Glimmer Q8 blocks for {stem}"
        )));
    }
    Ok(())
}

enum Binding {
    W8A8(Weight),
    W8A16(Box<weight_only::Linear>),
}

/// Bias stays separate. W8A8 uses MMVQ/MMQ and W8A16 keeps the original
/// BF16 activations through an exact widening to FP32.
pub struct Packed {
    weight: Binding,
    dims: (usize, usize),
    bytes: u64,
    device: Device,
    biased: bool,
}

impl Packed {
    pub fn load(matrix: &Matrix, blocks: &Tensor, device: &Device) -> Result<Self> {
        Self::load_with_execution(matrix, blocks, device, Execution::W8A8)
    }

    pub fn load_with_execution(
        matrix: &Matrix,
        blocks: &Tensor,
        device: &Device,
        execution: Execution,
    ) -> Result<Self> {
        if matrix.variant() != Variant::CandleQ8 || !device.is_cuda() {
            return Err(Error::Unsupported("Glimmer requires CUDA Q8_0".into()));
        }
        let weight = match execution {
            Execution::W8A8 => Binding::W8A8(bind(
                matrix.name(),
                matrix.dims(),
                matrix.embedding(),
                blocks,
                None,
                device,
            )?),
            Execution::W8A16 => {
                Binding::W8A16(Box::new(weight_only::Linear::load(matrix, blocks, device)?))
            }
        };
        Ok(Self {
            weight,
            dims: matrix.dims(),
            bytes: matrix.packed_bytes()
                + if execution == Execution::W8A16 {
                    W8A16_AUX_BYTES
                } else {
                    0
                },
            device: device.clone(),
            biased: matrix.biased(),
        })
    }
}

impl candle_nn::linear::NativeLinearWeight for Packed {
    fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
        if x.dtype() != DType::BF16
            || !x.device().same_device(&self.device)
            || self.biased != bias.is_some()
            || bias.is_some_and(|b| b.dtype() != DType::BF16 || b.dims() != [self.dims.0])
        {
            candle_core::bail!("invalid Glimmer Q8 operand")
        }
        let projection = match &self.weight {
            Binding::W8A8(Weight::Projection(projection)) => projection,
            Binding::W8A8(Weight::Embedding(_)) => {
                candle_core::bail!("Glimmer embedding does not implement a projection")
            }
            Binding::W8A16(linear) => return linear.forward(x),
        };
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
        matches!(self.weight, Binding::W8A8(Weight::Embedding(_)))
    }

    fn embedding_lookup(&self, ids: &Tensor, dtype: DType) -> candle_core::Result<Tensor> {
        let Binding::W8A8(Weight::Embedding(table)) = &self.weight else {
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
        match &self.weight {
            Binding::W8A8(_) => W8A8_FORMAT,
            Binding::W8A16(_) => W8A16_FORMAT,
        }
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
