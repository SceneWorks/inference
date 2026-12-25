//! Bind an exact Glimmer Q8 source through MLX's existing access-tracked
//! weight map, retaining the original words and BF16 affine parameters.
use crate::{LinearBase, MlxWeightSource, Projection, QuantizedEmbedding, QuantizedLinear, Result};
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

/// `(outputs, inputs)` of a decoder matrix that takes a prompt's rows `x`.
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
    let [scales, biases] =
        crate::proof_timing::tables(q, || Ok([widen(&q.scales)?, widen(&q.biases)?]))?;
    let matrix = QuantizedLinear {
        weight: crate::contiguous_weight(&q.weight)?,
        scales,
        biases,
        group_size: q.group_size,
        bits: q.bits,
        bias: None,
    };
    let out =
        crate::proof_timing::phase(crate::proof_timing::product(true, n, k), &[&rows], || {
            let y = matrix.forward(&rows.as_dtype(Dtype::Float32)?)?;
            if y.dtype() != Dtype::Float32 || y.shape() != [count, n] {
                return Err("wrong Glimmer Q8 product precision or shape".into());
            }
            let out = y.as_dtype(Dtype::Bfloat16)?;
            crate::proof_timing::finish(&out)?;
            Ok(out)
        })?;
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

/// A language layer projection, with its adapter if it has one, for a decode step, a verified
/// block or one token of each sequence in a group. All of them take the fixed-order products of
/// [`crate::block_gemv`], so rows together repeat a lone step's bits while they share one read of
/// the weight. MLX's own products would not: they pick a kernel by the row count.
///
/// A packed product is submitted without a wait, which took 0.18 ms after each of a step's 312 on
/// an M5 Max. Submitting them one by one keeps the GPU busy while the next is built, and keeps
/// command buffers short.
pub fn decoder_projection(p: &Projection, x: &Array) -> Result<Array> {
    let out = crate::block_gemv::projection(p, x)?;
    let packed = match p {
        Projection::Quantized(_) => true,
        Projection::Adapted(a) => matches!(&a.base, LinearBase::Quantized(_)),
        _ => false,
    };
    if packed {
        crate::exec_policy::async_eval([&out])?;
    }
    Ok(out)
}

/// [`decoder_projection`] for one piece of a prompt, cut by position. Its packed products take
/// [`prefill_affine`]; dense products take MLX's kernel for that many rows. The caller knows a
/// piece; a row count does not tell a piece of one token from a decode step.
pub fn prefill_projection(p: &Projection, x: &Array) -> Result<Array> {
    match p {
        Projection::Quantized(q) => prefill_affine(q, x),
        Projection::Adapted(a) => match &a.base {
            LinearBase::Quantized(q) => {
                let base = prefill_affine(&QuantizedLinear::from_mlx_quantized(q), x)?;
                a.apply_adapters_with_scales(x, base, None)
            }
            LinearBase::Dense(_) => Ok(p.forward(x)?),
            _ => Err("wrong Glimmer Q8 adapter base".into()),
        },
        Projection::Dense { weight, .. } => {
            let name = crate::proof_timing::product(false, weight.dim(0), weight.dim(1));
            crate::proof_timing::phase(name, &[x], || Ok(p.forward(x)?))
        }
        _ => Err("wrong Glimmer Q8 decoder projection".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AdaptableLinear;
    use half::bf16;
    use mlx_rs::{with_new_default_stream, Stream};

    /// The CPU computes small products of zeros. The fixed-order products refuse FP32 rows, which
    /// MLX's own products take, so the refusal tells the two routes apart for any rows.
    #[test]
    fn glimmer_q8_decode_rows_take_the_fixed_order_products() -> Result<()> {
        with_new_default_stream(Stream::cpu(), || {
            let (n, k) = (8, 512);
            let bf = |shape: &[i32]| Array::zeros::<bf16>(shape);
            let words = Array::zeros::<u32>(&[n, k / 4])?;
            let table = bf(&[n, k / GROUP_SIZE])?;
            let tables = || (words.clone(), table.clone(), table.clone());
            let adapted = |mut a: AdaptableLinear| -> Result<Projection> {
                a.push_peft_lora_fp32(
                    Array::zeros::<f32>(&[k, 4])?,
                    Array::zeros::<f32>(&[4, n])?,
                    1.,
                );
                Ok(Projection::Adapted(Box::new(a)))
            };
            let (w, s, b) = tables();
            let packed =
                QuantizedLinear::from_stored(w, s, b, GROUP_SIZE, 8, None, Dtype::Bfloat16)?;
            let (w, s, b) = tables();
            let weight = bf(&[n, k])?;
            for (name, p) in [
                ("packed", Projection::Quantized(packed)),
                (
                    "packed with LoRA",
                    adapted(AdaptableLinear::from_quantized_parts(
                        w, s, b, None, GROUP_SIZE, 8,
                    ))?,
                ),
                (
                    "dense with LoRA",
                    adapted(AdaptableLinear::dense(weight.clone(), None))?,
                ),
                ("dense", Projection::Dense { weight, bias: None }),
            ] {
                // A step, one sequence's verified block, and groups.
                for [b, s] in [[1, 1], [1, 3], [1, 13], [2, 1], [4, 1]] {
                    let x = bf(&[b, s, k])?;
                    assert_eq!(decoder_projection(&p, &x)?.shape(), [b, s, n], "{name}");
                    let wide = x.as_dtype(Dtype::Float32)?;
                    let refusal = decoder_projection(&p, &wide).unwrap_err().to_string();
                    assert!(refusal.contains("fixed-order"), "{name}: {refusal}");
                }
            }
            // They refuse FP16 factors as well, so an adapter's own products take them too.
            let mut narrow = AdaptableLinear::dense(bf(&[n, k])?, None);
            narrow.push_peft_lora_fp32(
                Array::zeros::<half::f16>(&[k, 4])?,
                Array::zeros::<half::f16>(&[4, n])?,
                1.,
            );
            for rows in [1, 3] {
                let refusal = decoder_projection(
                    &Projection::Adapted(Box::new(narrow.clone())),
                    &bf(&[1, rows, k])?,
                );
                let refusal = refusal.unwrap_err().to_string();
                assert!(refusal.contains("fixed-order"), "LoRA: {refusal}");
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
            let decode = Projection::Quantized(q.clone());
            for shape in [[1, 0, 512], [1, 1, 256]] {
                let x = bf(&shape)?;
                assert!(prefill_affine(&q, &x).is_err());
                assert!(decoder_projection(&decode, &x).is_err());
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
