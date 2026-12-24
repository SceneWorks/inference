//! Bind an exact Glimmer Q8 source through MLX's existing access-tracked
//! weight map, retaining the original words and BF16 affine parameters.
use crate::{
    AdaptableLinear, LinearBase, MlxWeightSource, Projection, QuantizedEmbedding, QuantizedLinear,
    Result,
};
use core_llm::{
    adapter::glimmer::Variant,
    glimmer::q8::{Matrix, MLX_GROUP_SIZE},
};
use mlx_rs::{
    ops::{concatenate_axis, indexing::TryIndexOp},
    Array, Dtype,
};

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

/// Maximum independent vectors in one dispatch. Ordinary prefill already
/// limits each piece to this many rows. Also bound larger flattened batches.
pub const VECTOR_ROWS: i32 = 2048;

/// Unlike an FP32 multi-row QMM, the packed vector kernel cannot dispatch
/// NAX TF32. MLX 0.32 quantized.cpp flattens X only for a rank-two W.
/// Broadcast singleton views of the original words and widened parameters
/// against [rows, 1, K] to retain M=1. The final two dimensions must be
/// contiguous *before* broadcasting (ensure_row_contiguous_matrix).
pub fn decoder_affine(q: &QuantizedLinear, x: &Array) -> Result<Array> {
    let [n, words] = *q.weight.shape() else {
        return Err("expected Glimmer Q8 matrix".into());
    };
    let Some(&k) = x.shape().last() else {
        return Err("expected Glimmer Q8 input rows".into());
    };
    if x.dtype() != Dtype::Bfloat16
        || q.bits != 8
        || q.group_size != GROUP_SIZE
        || q.bias.is_some()
        || k <= 0
        || n <= 0
        || k % 512 != 0
        || n % 8 != 0
        || q.weight.dtype() != Dtype::Uint32
        || words != k / 4
        || [&q.scales, &q.biases]
            .iter()
            .any(|a| a.dtype() != Dtype::Bfloat16 || a.shape() != [n, k / GROUP_SIZE])
    {
        return Err("expected Glimmer Q8 affine decoder operands".into());
    }
    let mut shape = x.shape().to_vec();
    *shape.last_mut().unwrap() = n;
    let vectors = x.reshape(&[-1, 1, k])?;
    let count = vectors.shape()[0];
    if count <= 0 {
        return Err("empty Glimmer Q8 input".into());
    }
    // Only views for the sealed, row-major weight. Cast each 2-D affine
    // table once, never an expanded table with a separate copy per row.
    let widen = |a: &Array| -> Result<Array> {
        Ok(crate::contiguous_weight(&a.as_dtype(Dtype::Float32)?)?.expand_dims(0)?)
    };
    let tables = || -> Result<(Array, Array)> { Ok((widen(&q.scales)?, widen(&q.biases)?)) };
    #[cfg(feature = "model-inference-proof")]
    let (scales, biases) = crate::proof_timing::tables(q, tables)?;
    #[cfg(not(feature = "model-inference-proof"))]
    let (scales, biases) = tables()?;
    let matrix = QuantizedLinear {
        weight: crate::contiguous_weight(&q.weight)?.expand_dims(0)?,
        scales,
        biases,
        group_size: q.group_size,
        bits: q.bits,
        bias: None,
    };
    let mut pieces = Vec::new();
    for start in (0..count).step_by(VECTOR_ROWS as usize) {
        let end = start.saturating_add(VECTOR_ROWS).min(count);
        let input = vectors.try_index(start..end)?.as_dtype(Dtype::Float32)?;
        let y = matrix.forward(&input)?;
        if y.dtype() != Dtype::Float32 || y.shape() != [end - start, 1, n] {
            return Err("wrong Glimmer Q8 product precision or shape".into());
        }
        let out = y.as_dtype(Dtype::Bfloat16)?;
        #[cfg(feature = "model-inference-proof")]
        crate::proof_timing::finish(&out)?;
        #[cfg(not(feature = "model-inference-proof"))]
        crate::exec_policy::materialize(&out)?;
        if count <= VECTOR_ROWS {
            return Ok(out.reshape(&shape)?);
        }
        pieces.push(out);
    }
    Ok(concatenate_axis(&pieces.iter().collect::<Vec<_>>(), 0)?.reshape(&shape)?)
}

/// Run `step` once for each `[1, 1, k]` row of `[b, s, k]` and restore the
/// leading shape, whether the rows are one sequence's tokens or one token of
/// each sequence in a group. `step` also gets the flat row index.
pub fn each_row<E: From<mlx_rs::error::Exception>>(
    x: &Array,
    mut step: impl FnMut(i32, &Array) -> std::result::Result<Array, E>,
) -> std::result::Result<Array, E> {
    let [b, s, k] = *x.shape() else {
        return Err(mlx_rs::error::Exception::custom("expected [batch, rows, width]").into());
    };
    let flat = x.reshape(&[1, b * s, k])?;
    let parts = (0..b * s)
        .map(|i| step(i, &flat.try_index((.., i..i + 1, ..))?))
        .collect::<std::result::Result<Vec<_>, E>>()?;
    let out = concatenate_axis(&parts.iter().collect::<Vec<_>>(), 1)?;
    Ok(out.reshape(&[b, s, -1])?)
}

/// Row `row` of `[b, s, k]`, shaped as an ordinary one-token step's input.
pub fn one_row(x: &Array, row: i32) -> Result<Array> {
    Ok(x.try_index((.., row..row + 1, ..))?)
}

/// A matrix product of one language layer projection.
enum Product<'a> {
    /// The stored affine base. [`decoder_affine`] gives any number of rows
    /// their one-row kernel.
    Packed(&'a QuantizedLinear),
    /// The FP32 adapter sum over this narrowed base output.
    Residual(&'a AdaptableLinear, Array),
    /// A retained BF16 matrix, with its adapter if it has one.
    Dense(&'a Projection),
}

impl Product<'_> {
    #[cfg(feature = "model-inference-proof")]
    fn run(self, x: &Array) -> Result<Array> {
        let name = match self {
            Self::Packed(_) => "packed",
            Self::Residual(..) => "residual",
            Self::Dense(_) => "dense",
        };
        let rows = x.shape().iter().rev().skip(1).product();
        crate::proof_timing::phase(name, rows, &[x], || self.product(x))
    }

    #[cfg(not(feature = "model-inference-proof"))]
    fn run(self, x: &Array) -> Result<Array> {
        self.product(x)
    }

    fn product(self, x: &Array) -> Result<Array> {
        match self {
            Self::Packed(q) => decoder_affine(q, x),
            Self::Residual(a, base) => a.apply_adapters_with_scales(x, base, None),
            Self::Dense(p) => Ok(p.forward(x)?),
        }
    }
}

/// Only the language layer projections use this recipe. The retained
/// dense attention output and MLP down matrices still use ordinary BF16.
///
/// MLX sends a one-row dense product to GEMV and a longer one to GEMM (NAX on
/// Apple M5), which round differently. It also folds a `[b, 1, k]` batch into
/// `b` rows of one GEMM. `by_row` gives every row of `x`, in either layout, the
/// product of an ordinary one-token step; prefill keeps its GEMM.
pub fn decoder_projection(p: &Projection, x: &Array, by_row: bool) -> Result<Array> {
    route(p, x, by_row, |product, x| product.run(x))
}

fn route(
    p: &Projection,
    x: &Array,
    by_row: bool,
    run: impl Fn(Product<'_>, &Array) -> Result<Array>,
) -> Result<Array> {
    let dense = || {
        if by_row {
            each_row(x, |_, x| run(Product::Dense(p), x))
        } else {
            run(Product::Dense(p), x)
        }
    };
    match p {
        Projection::Quantized(q) => run(Product::Packed(q), x),
        Projection::Adapted(a) => match &a.base {
            LinearBase::Quantized(q) => {
                let q = QuantizedLinear::from_mlx_quantized(q);
                let base = run(Product::Packed(&q), x)?;
                if by_row {
                    let base = base.reshape(&[1, -1, *base.shape().last().unwrap()])?;
                    each_row(x, |i, x| run(Product::Residual(a, one_row(&base, i)?), x))
                } else {
                    run(Product::Residual(a, base), x)
                }
            }
            LinearBase::Dense(_) => dense(),
            _ => Err("wrong Glimmer Q8 adapter base".into()),
        },
        Projection::Dense { .. } => dense(),
        _ => Err("wrong Glimmer Q8 decoder projection".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use mlx_rs::{with_new_default_stream, Stream};

    /// Lazy operands only: `run` notes the rows of every product and returns
    /// unevaluated zeros.
    #[test]
    fn glimmer_q8_block_and_group_rows_take_one_row_products() -> Result<()> {
        with_new_default_stream(Stream::cpu(), || {
            let (n, k) = (8, 512);
            let bf = |shape: &[i32]| Array::zeros::<bf16>(shape);
            let dense = || -> Result<Projection> {
                Ok(Projection::Dense {
                    weight: bf(&[n, k])?,
                    bias: None,
                })
            };
            let packed = || -> Result<QuantizedLinear> {
                Ok(QuantizedLinear::from_stored(
                    Array::zeros::<u32>(&[n, k / 4])?,
                    bf(&[n, k / GROUP_SIZE])?,
                    bf(&[n, k / GROUP_SIZE])?,
                    GROUP_SIZE,
                    8,
                    None,
                    Dtype::Bfloat16,
                )?)
            };
            let adapted = |mut a: AdaptableLinear| -> Result<Projection> {
                a.push_peft_lora_fp32(
                    Array::zeros::<f32>(&[k, 4])?,
                    Array::zeros::<f32>(&[4, n])?,
                    1.,
                );
                Ok(Projection::Adapted(Box::new(a)))
            };
            let q = packed()?;
            let adapted_packed = adapted(AdaptableLinear::from_quantized_parts(
                q.weight, q.scales, q.biases, None, GROUP_SIZE, 8,
            ))?;
            let adapted_dense = adapted(AdaptableLinear::dense(bf(&[n, k])?, None))?;
            // One sequence's verified block, then groups of one-token steps.
            for [b, s] in [[1, 3], [2, 1], [3, 1], [4, 1]] {
                let x = bf(&[b, s, k])?;
                let rows = b * s;
                let block = |name| vec![(name, [b, s])];
                let single = |name| vec![(name, [1, 1]); rows as usize];
                for (p, by_row, expected) in [
                    (&dense()?, false, block("dense")),
                    (&dense()?, true, single("dense")),
                    (&adapted_dense, false, block("dense")),
                    (&adapted_dense, true, single("dense")),
                    // The packed kernel is already one-row for any layout.
                    (&Projection::Quantized(packed()?), true, block("packed")),
                    (
                        &adapted_packed,
                        false,
                        [block("packed"), block("residual")].concat(),
                    ),
                    (
                        &adapted_packed,
                        true,
                        [block("packed"), single("residual")].concat(),
                    ),
                ] {
                    let seen = std::cell::RefCell::new(Vec::new());
                    let y = route(p, &x, by_row, |product, x| {
                        let lead = [x.shape()[0], x.shape()[1]];
                        let name = match product {
                            Product::Packed(_) => "packed",
                            Product::Residual(_, base) => {
                                assert_eq!(base.shape(), [lead[0], lead[1], n]);
                                "residual"
                            }
                            Product::Dense(_) => "dense",
                        };
                        seen.borrow_mut().push((name, lead));
                        Ok(bf(&[lead[0], lead[1], n])?)
                    })?;
                    assert_eq!(y.shape(), [b, s, n]);
                    assert_eq!(seen.into_inner(), expected, "[{b}, {s}] by_row={by_row}");
                }
            }
            Ok(())
        })
    }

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
