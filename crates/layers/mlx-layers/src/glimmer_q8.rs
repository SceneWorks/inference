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

/// Most rows in one piece of a prompt. The provider's pieces are shorter.
pub const VECTOR_ROWS: i32 = 2048;

/// `(outputs, inputs)` of a decoder matrix that takes the rows of `x`.
fn operands(q: &QuantizedLinear, x: &Array) -> Result<(i32, i32)> {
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
    if x.size() == 0 {
        return Err("empty Glimmer Q8 input".into());
    }
    Ok((n, k))
}

/// Each row's product in the kernel of an ordinary one-token step.
///
/// MLX's one-row packed kernel (`qmv_fast_impl`) keeps every sum in FP32 for
/// BF16 operands too, and rounds once when it stores the output. So nothing
/// needs widening here. MLX 0.32 quantized.cpp flattens X only for a rank-two
/// W. Broadcast singleton views of the stored arrays against [rows, 1, K] to
/// retain M=1. Their final two dimensions must be contiguous *before*
/// broadcasting (ensure_row_contiguous_matrix).
///
/// The product is submitted without a wait, which took 0.18 ms after each of
/// a step's 312 packed products on an M5 Max. Submitting them one by one keeps
/// the GPU busy while the next is built, and keeps command buffers short.
pub fn decoder_affine(q: &QuantizedLinear, x: &Array) -> Result<Array> {
    let (n, k) = operands(q, x)?;
    let mut shape = x.shape().to_vec();
    *shape.last_mut().unwrap() = n;
    let vectors = x.reshape(&[-1, 1, k])?;
    let one = |a: &Array| -> Result<Array> { Ok(crate::contiguous_weight(a)?.expand_dims(0)?) };
    let matrix = QuantizedLinear {
        weight: one(&q.weight)?,
        scales: one(&q.scales)?,
        biases: one(&q.biases)?,
        group_size: q.group_size,
        bits: q.bits,
        bias: None,
    };
    let y = matrix.forward(&vectors)?;
    if y.dtype() != Dtype::Bfloat16 || y.shape() != [vectors.shape()[0], 1, n] {
        return Err("wrong Glimmer Q8 product precision or shape".into());
    }
    let out = y.reshape(&shape)?;
    crate::exec_policy::async_eval([&out])?;
    Ok(out)
}

/// The rows a step is priced for: the longest verified block. Each sequence of
/// a group is priced by its own request.
pub const STEP_ROWS: u64 = 16;

/// The product of one piece of a prompt, in MLX's kernel for that many rows.
/// For BF16 operands that kernel would round every decoded weight to BF16, so
/// the scales, biases and activations are widened. The packed words are decoded
/// in thread memory. The wait keeps one matrix's worth of FP32 arrays alive.
///
/// MLX chooses the kernel from the row count, which rounds the FP32 sum in
/// another order. That is safe only because the pieces are cut by position:
/// the same tokens are always multiplied in the same piece.
///
/// On M5, MLX may run this product on the neural accelerators with relaxed
/// precision, which it calls TF32. On an M5 Max, at the size of the largest
/// matrix, the FP32 output had an RMS error of 1.5e-6 of the output against
/// FP64 sums (1.1e-7 by row). That is far below BF16 rounding (1.7e-3), and
/// all 512 outputs rounded to the nearest BF16 value, as they do by row.
///
/// `MLX_ENABLE_TF32=0` in a user's environment selects MLX's FP32 kernel, which
/// older chips always use, and could move a sum across a BF16 boundary. It
/// cannot change the route within a run: MLX reads it once in a process
/// (`env::enable_tf32`). No prompt's K/V outlives the process, so plain,
/// drafted, grouped and prefix-restored prefills always share one kernel.
pub fn prefill_affine(q: &QuantizedLinear, x: &Array) -> Result<Array> {
    let (n, k) = operands(q, x)?;
    let mut shape = x.shape().to_vec();
    *shape.last_mut().unwrap() = n;
    let rows = x.reshape(&[-1, k])?;
    let count = rows.shape()[0];
    if count > VECTOR_ROWS {
        return Err("Glimmer Q8 prefill piece is too long".into());
    }
    let widen = |a: &Array| crate::contiguous_weight(&a.as_dtype(Dtype::Float32)?);
    let matrix = QuantizedLinear {
        weight: crate::contiguous_weight(&q.weight)?,
        scales: widen(&q.scales)?,
        biases: widen(&q.biases)?,
        group_size: q.group_size,
        bits: q.bits,
        bias: None,
    };
    let y = matrix.forward(&rows.as_dtype(Dtype::Float32)?)?;
    if y.dtype() != Dtype::Float32 || y.shape() != [count, n] {
        return Err("wrong Glimmer Q8 product precision or shape".into());
    }
    let out = y.as_dtype(Dtype::Bfloat16)?;
    crate::exec_policy::materialize(&out)?;
    Ok(out.reshape(&shape)?)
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
    /// The stored affine base over a piece of a prompt ([`prefill_affine`]).
    PackedPiece(&'a QuantizedLinear),
    /// The FP32 adapter sum over this narrowed base output.
    Residual(&'a AdaptableLinear, Array),
    /// A retained BF16 matrix, with its adapter if it has one. The fixed-order
    /// kernel gives any number of rows the bits each has alone.
    Dense(&'a Projection),
    /// The same over a piece of a prompt, in MLX's kernel for that many rows.
    DensePiece(&'a Projection),
}

impl Product<'_> {
    fn run(self, x: &Array) -> Result<Array> {
        match self {
            Self::Packed(q) => decoder_affine(q, x),
            Self::PackedPiece(q) => prefill_affine(q, x),
            Self::Residual(a, base) => a.apply_adapters_with_scales(x, base, None),
            Self::Dense(p) => crate::block_gemv::projection(p, x),
            Self::DensePiece(p) => Ok(p.forward(x)?),
        }
    }
}

/// What the rows of a product are. The caller knows it; a row count does not
/// tell a one-row piece of a prompt from a decode step.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rows {
    /// A step's token, or a pass outside the provider's prefill.
    Together,
    /// A verified block, or one token of each sequence in a group.
    Apart,
    /// One piece of a prompt, cut by position.
    Piece,
}

/// Only the language layer projections use this recipe. The retained dense
/// attention output and MLP down matrices take [`crate::block_gemv::projection`]
/// in every decode step, so that rows together repeat a lone step's bits while
/// they share one read of the weight. MLX's own product would not: it sends one
/// row to GEMV and more to GEMM (NAX on Apple M5), which round differently.
///
/// The packed base takes its one-row kernel for any rows. `by_row` says that
/// the rows are a verified block or one token of each sequence in a group; only
/// a packed matrix's adapter still needs it, whose sum then runs row by row.
pub fn decoder_projection(p: &Projection, x: &Array, by_row: bool) -> Result<Array> {
    let rows = if by_row { Rows::Apart } else { Rows::Together };
    route(p, x, rows, |product, x| product.run(x))
}

/// [`decoder_projection`] for one piece of a prompt, cut by position. Its
/// packed products take [`prefill_affine`]; dense products take MLX's GEMM.
pub fn prefill_projection(p: &Projection, x: &Array) -> Result<Array> {
    route(p, x, Rows::Piece, |product, x| product.run(x))
}

fn route(
    p: &Projection,
    x: &Array,
    rows: Rows,
    run: impl Fn(Product<'_>, &Array) -> Result<Array>,
) -> Result<Array> {
    let by_row = rows == Rows::Apart;
    let packed = |q: &QuantizedLinear| {
        let product = if rows == Rows::Piece {
            Product::PackedPiece(q)
        } else {
            Product::Packed(q)
        };
        run(product, x)
    };
    let dense = || {
        let product = if rows == Rows::Piece {
            Product::DensePiece(p)
        } else {
            Product::Dense(p)
        };
        run(product, x)
    };
    match p {
        Projection::Quantized(q) => packed(q),
        Projection::Adapted(a) => match &a.base {
            LinearBase::Quantized(q) => {
                let q = QuantizedLinear::from_mlx_quantized(q);
                let base = packed(&q)?;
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
    fn glimmer_q8_block_and_group_rows_keep_their_one_row_bits() -> Result<()> {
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
            // The last two are a step's token or a one-row piece, and a longer piece.
            for [b, s] in [[1, 3], [2, 1], [3, 1], [4, 1], [1, 1], [1, 5]] {
                let x = bf(&[b, s, k])?;
                let rows = b * s;
                let block = |name| vec![(name, [b, s])];
                let single = |name| vec![(name, [1, 1]); rows as usize];
                use Rows::{Apart, Piece, Together};
                let plain_packed = Projection::Quantized(packed()?);
                for (p, choice, expected) in [
                    (&dense()?, Together, block("dense")),
                    (&dense()?, Apart, block("dense")),
                    (&dense()?, Piece, block("dense piece")),
                    (&adapted_dense, Together, block("dense")),
                    (&adapted_dense, Apart, block("dense")),
                    (&adapted_dense, Piece, block("dense piece")),
                    // The packed kernel is already one-row for any layout.
                    (&plain_packed, Together, block("packed")),
                    (&plain_packed, Apart, block("packed")),
                    (&plain_packed, Piece, block("piece")),
                    (
                        &adapted_packed,
                        Together,
                        [block("packed"), block("residual")].concat(),
                    ),
                    (
                        &adapted_packed,
                        Apart,
                        [block("packed"), single("residual")].concat(),
                    ),
                    (
                        &adapted_packed,
                        Piece,
                        [block("piece"), block("residual")].concat(),
                    ),
                ] {
                    let seen = std::cell::RefCell::new(Vec::new());
                    let y = route(p, &x, choice, |product, x| {
                        let lead = [x.shape()[0], x.shape()[1]];
                        let name = match product {
                            Product::Packed(_) => "packed",
                            Product::PackedPiece(_) => "piece",
                            Product::Residual(_, base) => {
                                assert_eq!(base.shape(), [lead[0], lead[1], n]);
                                "residual"
                            }
                            Product::Dense(_) => "dense",
                            Product::DensePiece(_) => "dense piece",
                        };
                        seen.borrow_mut().push((name, lead));
                        Ok(bf(&[lead[0], lead[1], n])?)
                    })?;
                    assert_eq!(y.shape(), [b, s, n]);
                    assert_eq!(seen.into_inner(), expected, "[{b}, {s}] {choice:?}");
                }
            }
            Ok(())
        })
    }

    #[test]
    fn glimmer_q8_prefill_refuses_more_rows_than_it_is_priced_for() -> Result<()> {
        with_new_default_stream(Stream::cpu(), || {
            let bf = |shape: &[i32]| Array::zeros::<bf16>(shape);
            let q = QuantizedLinear::from_stored(
                Array::zeros::<u32>(&[8, 128])?,
                bf(&[8, 16])?,
                bf(&[8, 16])?,
                GROUP_SIZE,
                8,
                None,
                Dtype::Bfloat16,
            )?;
            assert!(prefill_affine(&q, &bf(&[1, VECTOR_ROWS + 1, 512])?).is_err());
            for product in [decoder_affine, prefill_affine] {
                assert!(product(&q, &bf(&[1, 0, 512])?).is_err());
                assert!(product(&q, &bf(&[1, 1, 256])?).is_err());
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
