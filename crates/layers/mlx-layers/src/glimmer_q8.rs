//! Bind an exact Glimmer Q8 source through MLX's existing access-tracked
//! weight map, retaining the original words and BF16 affine parameters.
use crate::{LinearBase, MlxWeightSource, Projection, QuantizedEmbedding, QuantizedLinear, Result};
use core_llm::{
    adapter::glimmer::Variant,
    glimmer::q8::{Matrix, MLX_GROUP_SIZE},
};
use mlx_rs::{Array, Dtype};

/// MLX takes a signed group width for both affine kernels.
pub const GROUP_SIZE: i32 = MLX_GROUP_SIZE as i32;

pub enum Weight {
    Projection(Projection),
    Embedding(QuantizedEmbedding),
}

/// Keep the source plan for the final seal check after materialization.
pub fn load(matrix: &Matrix, source: &(impl MlxWeightSource + ?Sized)) -> Result<Weight> {
    if matrix.variant() != Variant::MlxQ8 {
        return Err(crate::Error::Unsupported(
            "Glimmer requires MLX affine Q8".into(),
        ));
    }
    let get = |suffix| {
        source
            .require(&format!("{}.{suffix}", matrix.name()))
            .cloned()
    };
    bind(
        matrix.dims(),
        matrix.embedding(),
        get("weight")?,
        get("scales")?,
        get("biases")?,
        matrix.biased().then(|| get("bias")).transpose()?,
    )
}

fn bind(
    (rows, cols): (usize, usize),
    embedding: bool,
    weight: Array,
    scales: Array,
    biases: Array,
    bias: Option<Array>,
) -> Result<Weight> {
    let (rows, cols) = (rows as i32, cols as i32);
    let bf = Dtype::Bfloat16;
    if weight.dtype() != Dtype::Uint32
        || weight.shape() != [rows, cols / 4]
        || [&scales, &biases]
            .iter()
            .any(|p| p.dtype() != bf || p.shape() != [rows, cols / GROUP_SIZE])
        || bias
            .as_ref()
            .is_some_and(|b| b.dtype() != bf || b.shape() != [rows])
    {
        return Err("invalid Glimmer MLX Q8 operands".into());
    }
    if embedding {
        return Ok(Weight::Embedding(QuantizedEmbedding::from_quantized(
            weight, scales, biases, GROUP_SIZE, 8, bf,
        )?));
    }
    Ok(Weight::Projection(Projection::Quantized(
        QuantizedLinear::from_stored(weight, scales, biases, GROUP_SIZE, 8, bias, bf)?,
    )))
}

/// Compute the decoder affine projection in FP32 without widening or
/// decoding its packed words. Synchronize each BF16 result before widening
/// the next pair of scale/offset arrays. In particular, the residual below
/// sees the original BF16 input and rounded base just as on the dense path.
pub fn decoder_affine(q: &QuantizedLinear, x: &Array) -> Result<Array> {
    if x.dtype() != Dtype::Bfloat16 || q.bits != 8 || q.group_size != GROUP_SIZE || q.bias.is_some()
    {
        return Err("expected Glimmer Q8 affine decoder operands".into());
    }
    let y = q.forward_upcast(&x.as_dtype(Dtype::Float32)?)?;
    if y.dtype() != Dtype::Float32 {
        return Err("wrong Glimmer Q8 product precision".into());
    }
    let out = y.as_dtype(Dtype::Bfloat16)?;
    crate::exec_policy::materialize(&out)?;
    Ok(out)
}

/// Only the language layer projections use this recipe. The retained
/// dense attention output and MLP down matrices still use ordinary BF16.
pub fn decoder_projection(p: &Projection, x: &Array) -> Result<Array> {
    match p {
        Projection::Quantized(q) => decoder_affine(q, x),
        Projection::Adapted(a) => match &a.base {
            LinearBase::Quantized(q) => {
                let base = decoder_affine(&QuantizedLinear::from_mlx_quantized(q), x)?;
                a.apply_adapters_with_scales(x, base, None)
            }
            LinearBase::Dense(_) => a.forward(x),
            _ => Err("wrong Glimmer Q8 adapter base".into()),
        },
        Projection::Dense { .. } => Ok(p.forward(x)?),
        _ => Err("wrong Glimmer Q8 decoder projection".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use mlx_rs::{with_new_default_stream, Stream};

    #[test]
    fn glimmer_q8_preserves_words_affine_params_and_separate_bias() -> Result<()> {
        with_new_default_stream(Stream::cpu(), || {
            let words = Array::from_slice(&[0x87654321u32; 32], &[2, 16]);
            let scales = Array::from_slice(&[bf16::ONE; 4], &[2, 2]);
            let offsets = Array::from_slice(&[bf16::ZERO; 4], &[2, 2]);
            let bias = Array::from_slice(&[bf16::ONE; 2], &[2]);
            let load = |w, s, b, embed| bind((2, 64), embed, w, s, offsets.clone(), b);
            let Weight::Projection(Projection::Quantized(p)) =
                load(words.clone(), scales.clone(), Some(bias.clone()), false)?
            else {
                panic!("expected affine projection")
            };
            assert_eq!((p.group_size, p.bits), (32, 8));
            assert_eq!(p.weight.as_slice::<u32>(), words.as_slice::<u32>());
            assert_eq!(p.biases.as_slice::<bf16>(), offsets.as_slice::<bf16>());
            assert_eq!(p.bias.unwrap().as_slice::<bf16>(), bias.as_slice::<bf16>());
            let Weight::Embedding(e) = load(words.clone(), scales.clone(), None, true)? else {
                panic!("expected packed embedding")
            };
            assert_eq!((e.hidden_size(), e.group_size, e.bits), (64, 32, 8));
            assert_eq!(e.scales.as_slice::<bf16>(), scales.as_slice::<bf16>());
            let old = Array::from_slice(&[bf16::ONE; 2], &[2, 1]);
            for embedding in [false, true] {
                assert!(bind(
                    (2, 64),
                    embedding,
                    words.clone(),
                    old.clone(),
                    old.clone(),
                    None
                )
                .is_err());
            }
            assert!(load(scales.clone(), scales.clone(), None, false).is_err());
            assert!(load(words.clone(), bias.clone(), None, true).is_err());
            assert!(load(words, scales.clone(), Some(scales), false).is_err());
            Ok(())
        })
    }
}
