//! Fixed-order matrix products for blocks of activation rows (SW-7683).
//!
//! MLX picks a kernel, and with it a rounding order, from the row count of a product. A block of
//! drafted tokens or a group of requests multiplied that way does not repeat the bits of one-token
//! decoding. Here a block of rows shares one read of each weight and every activation row has its
//! own accumulator, in an order fixed by the element index. A row's result therefore cannot depend
//! on how many rows share the launch or on what they hold (see the row contract in
//! `block_gemv.metal`).
//!
//! Muse Glimmer decodes with these products: the BF16 build with the dense one, the MLX Q8 build with
//! the packed one and, for its BF16 `o` and `down`, the dense one, and the INT4 build with the
//! fractional Q4 one. The probe in `block_gemv/tests/probe.rs` measures them against MLX's kernels.

use std::cell::OnceCell;
use std::thread::LocalKey;

use core_llm::glimmer::int4::Format;
use mlx_rs::ops::{concatenate_axis, indexing::TryIndexOp};
use mlx_rs::{fast::MetalKernel, Array, Dtype, Stream};

use crate::adapters::LinearBase;
use crate::{
    glimmer_q8::{each_row, GROUP_SIZE},
    Error, KernelLaunch, NativeProjection, Projection, QuantizedLinear, Result,
};

const HEADER: &str = include_str!("block_gemv.metal");

/// What one SIMD group computes. The bits do not depend on it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tile {
    /// Activation rows that share one read of the weights.
    rows: i32,
    outputs: i32,
}

const TILE: Tile = Tile {
    rows: 8,
    outputs: 4,
};

/// The rows of one dispatch. Eight rows of Glimmer's head, its largest matrix, took 5.5 ms on an M5
/// Max, so this is about 45 ms there. More rows take more dispatches. MLX ends a command buffer once
/// its inputs pass 50 Mi elements on a Max or Ultra chip and 40 Mi on a base or Pro chip, about 105 and
/// 84 MB of BF16, so the dispatches of a larger matrix do not share one; those of a smaller matrix can,
/// and are short.
const DISPATCH_ROWS: i32 = 64;

/// A matrix of `n` outputs by `k` inputs.
#[derive(Clone, Copy)]
enum Matrix<'a> {
    /// BF16 or FP32 `[n, k]`, for rows of the same type.
    Dense(&'a Array),
    /// MLX affine Q8 in groups of [`GROUP_SIZE`], with BF16 scales and biases.
    Affine(&'a QuantizedLinear),
    /// Glimmer's fractional Q4: codes `[n, k / 2]`, FP16 scales and offsets `[n, k / 256]`.
    Fractional([&'a Array; 3]),
}

type KernelCell = OnceCell<std::result::Result<MetalKernel, String>>;

thread_local! {
    static DENSE: KernelCell = const { OnceCell::new() };
    static DENSE_F32: KernelCell = const { OnceCell::new() };
    static AFFINE: KernelCell = const { OnceCell::new() };
    static FRACTIONAL: KernelCell = const { OnceCell::new() };
}

struct Source {
    cell: &'static LocalKey<KernelCell>,
    name: &'static str,
    inputs: &'static [&'static str],
    body: &'static str,
}

const DENSE_SOURCE: Source = Source {
    cell: &DENSE,
    name: "sceneworks_block_gemv_bf16",
    inputs: &["x", "w"],
    body: "block_gemv<S, O, N, K>(BlockDense<bfloat16_t>{w}, x, out, x_shape[0], \
           int(thread_position_in_grid.y), int(thread_position_in_grid.z), \
           ushort(thread_index_in_simdgroup));",
};
const DENSE_F32_SOURCE: Source = Source {
    cell: &DENSE_F32,
    name: "sceneworks_block_gemv_f32",
    inputs: &["x", "w"],
    body: "block_gemv<S, O, N, K>(BlockDense<float>{w}, x, out, x_shape[0], \
           int(thread_position_in_grid.y), int(thread_position_in_grid.z), \
           ushort(thread_index_in_simdgroup));",
};
const AFFINE_SOURCE: Source = Source {
    cell: &AFFINE,
    name: "sceneworks_block_gemv_affine8",
    inputs: &["x", "w", "scales", "biases"],
    body: "block_gemv<S, O, N, K>(BlockAffine{w, scales, biases}, x, out, x_shape[0], \
           int(thread_position_in_grid.y), int(thread_position_in_grid.z), \
           ushort(thread_index_in_simdgroup));",
};
const FRACTIONAL_SOURCE: Source = Source {
    cell: &FRACTIONAL,
    name: "sceneworks_block_gemv_fractional4",
    inputs: &["x", "w", "scales", "offsets"],
    body: "block_gemv<S, O, N, K>(BlockFractional4{w, scales, offsets}, x, out, x_shape[0], \
           int(thread_position_in_grid.y), int(thread_position_in_grid.z), \
           ushort(thread_index_in_simdgroup));",
};

/// `x @ weightᵀ` in the type of its operands, for an `[n, k]` weight and rows `x: [.., k]` that are
/// both BF16 or both FP32.
pub fn dense(weight: &Array, x: &Array) -> Result<Array> {
    product(Matrix::Dense(weight), x, TILE, x.dtype())
}

/// A dense, affine Q8 or Glimmer INT4 projection, with its LoRA if it has one, whose every row of
/// `x: [batch, rows, k]` has the bits it has alone. The kernel needs a GPU; on the CPU each row takes
/// MLX's product by itself.
pub fn projection(p: &Projection, x: &Array) -> Result<Array> {
    match p {
        Projection::Dense { weight, bias: None } => dense_rows(weight, x),
        Projection::Quantized(q) => affine_rows(q, x),
        Projection::Native(NativeProjection::GlimmerInt4(p)) => p.forward_rows(x),
        Projection::Adapted(a) => {
            let base = match &a.base {
                LinearBase::Dense(l) if l.bias.value.is_none() => dense_rows(&l.weight.value, x)?,
                LinearBase::Quantized(q) => {
                    affine_rows(&QuantizedLinear::from_mlx_quantized(q), x)?
                }
                LinearBase::GlimmerInt4(p) => p.forward_rows(x)?,
                _ => {
                    return Err(Error::Unsupported(
                        "fixed-order projection: adapter base is neither dense, affine Q8 nor INT4"
                            .into(),
                    ))
                }
            };
            // The factors are stored for `x · A · B`, the kernel reads one row per output.
            a.apply_adapters_by(x, base, None, |x, a, b| {
                dense_rows(&b.t(), &dense_rows(&a.t(), x)?)
            })
        }
        _ => Err(Error::Unsupported(
            "fixed-order projection: neither a dense matrix without a bias, affine Q8 nor INT4"
                .into(),
        )),
    }
}

/// [`Projection::forward`] for several inputs of a Glimmer INT4 matrix, which unpacks each weight tile
/// once for all of them ([`forward_each`](crate::glimmer_int4::Packed::forward_each)). Every input keeps
/// the bits it has alone. `None` for a matrix of another kind.
pub fn projection_each(p: &Projection, xs: &[Array]) -> Result<Option<Vec<Array>>> {
    Ok(Some(match p {
        Projection::Native(NativeProjection::GlimmerInt4(p)) => p.forward_each(xs)?,
        Projection::Adapted(a) => match &a.base {
            LinearBase::GlimmerInt4(p) => p
                .forward_each(xs)?
                .into_iter()
                .zip(xs)
                .map(|(base, x)| a.apply_adapters_with_scales(x, base, None))
                .collect::<Result<_>>()?,
            _ => return Ok(None),
        },
        _ => return Ok(None),
    }))
}

/// [`dense`] for `x: [batch, rows, k]`, on any device. Every row has the bits it has alone, and up to
/// eight rows share one read of the weight.
pub fn dense_rows(weight: &Array, x: &Array) -> Result<Array> {
    dense_rows_as(weight, x, x.dtype())
}

#[cfg(test)]
thread_local! {
    /// The [`dense_rows_as`] products of this thread.
    pub(crate) static DENSE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`dense_rows`] rounded to `dtype`: that of `x`, or FP32 for the sums themselves.
pub(crate) fn dense_rows_as(weight: &Array, x: &Array, dtype: Dtype) -> Result<Array> {
    #[cfg(test)]
    DENSE_CALLS.set(DENSE_CALLS.get() + 1);
    if crate::prism::stream_is_gpu(&Stream::task_local_or_default()) {
        product(Matrix::Dense(weight), x, TILE, dtype)
    } else {
        geometry(Matrix::Dense(weight), x)?;
        let weight = weight.as_dtype(dtype)?;
        each_row(&x.as_dtype(dtype)?, |_, row| {
            Ok(mlx_rs::ops::matmul(row, weight.t())?)
        })
    }
}

/// [`affine`] for `x: [batch, rows, k]`, on any device, as [`dense_rows`].
fn affine_rows(matrix: &QuantizedLinear, x: &Array) -> Result<Array> {
    if crate::prism::stream_is_gpu(&Stream::task_local_or_default()) {
        affine(matrix, x)
    } else {
        geometry(Matrix::Affine(matrix), x)?;
        each_row(x, |_, row| Ok(matrix.forward(row)?))
    }
}

/// `x @ matrixᵀ` for a stored affine Q8 matrix without an output bias and BF16 rows `x: [.., k]`.
pub fn affine(matrix: &QuantizedLinear, x: &Array) -> Result<Array> {
    product(Matrix::Affine(matrix), x, TILE, Dtype::Bfloat16)
}

/// The products of BF16 rows `x: [.., k]` with a fractional Q4 matrix `[codes, scales, offsets]`,
/// rounded to `dtype` as in [`dense_rows_as`]. The bits are those of [`dense`] over the weights unpacked
/// to BF16.
pub(crate) fn fractional_as(matrix: [&Array; 3], x: &Array, dtype: Dtype) -> Result<Array> {
    product(Matrix::Fractional(matrix), x, TILE, dtype)
}

/// `(n, k, rows)` of a product the kernel takes.
fn geometry(matrix: Matrix<'_>, x: &Array) -> Result<(i32, i32, i32)> {
    let bf16 = Dtype::Bfloat16;
    let mut input = bf16;
    let k = x.shape().last().copied().unwrap_or(0);
    let (n, fits) = match matrix {
        Matrix::Dense(w) => {
            let n = w.shape().first().copied().unwrap_or(0);
            input = w.dtype();
            let known = matches!(input, Dtype::Bfloat16 | Dtype::Float32);
            // MLX binds an input of fewer than 8 elements in another address space than the
            // kernel's weights.
            (n, known && w.shape() == [n, k] && w.size() >= 8)
        }
        Matrix::Affine(q) => {
            let n = q.weight.shape().first().copied().unwrap_or(0);
            let table = |a: &Array| a.dtype() == bf16 && a.shape() == [n, k / GROUP_SIZE];
            (
                n,
                (q.bits, q.group_size, q.bias.is_none()) == (8, GROUP_SIZE, true)
                    && q.weight.dtype() == Dtype::Uint32
                    && q.weight.shape() == [n, k / 4]
                    && k % GROUP_SIZE == 0
                    // As above. The words are always longer.
                    && q.scales.size() >= 8
                    && table(&q.scales)
                    && table(&q.biases),
            )
        }
        Matrix::Fractional([codes, scales, offsets]) => {
            const GROUP: i32 = Format::FractionalQ4.group() as i32;
            let n = codes.shape().first().copied().unwrap_or(0);
            let table = |a: &Array| a.dtype() == Dtype::Float16 && a.shape() == [n, k / GROUP];
            (
                n,
                codes.dtype() == Dtype::Uint8
                    && codes.shape() == [n, k / 2]
                    && k % GROUP == 0
                    && scales.size() >= 8
                    && table(scales)
                    && table(offsets),
            )
        }
    };
    let rows = i32::try_from(x.size() / (k.max(1) as usize)).unwrap_or(0);
    if !fits || n <= 0 || k <= 0 || x.dtype() != input || rows <= 0 {
        return Err(Error::Unsupported(format!(
            "fixed-order product: {n} outputs of {:?} {:?} rows",
            x.dtype(),
            x.shape()
        )));
    }
    Ok((n, k, rows))
}

/// The product rounded to `dtype`: BF16, or FP32 for the sums themselves.
fn product(matrix: Matrix<'_>, x: &Array, tile: Tile, dtype: Dtype) -> Result<Array> {
    let (n, k, rows) = geometry(matrix, x)?;
    // A read inside the product's command buffer could outlast the GPU watchdog.
    match matrix {
        Matrix::Dense(w) => crate::exec_policy::materialize_pending_loads([w])?,
        Matrix::Affine(q) => {
            crate::exec_policy::materialize_pending_loads([&q.weight, &q.scales, &q.biases])?
        }
        Matrix::Fractional(operands) => crate::exec_policy::materialize_pending_loads(operands)?,
    }
    let flat = x.reshape(&[rows, k])?;
    let mut shape = x.shape().to_vec();
    *shape.last_mut().expect("a width") = n;
    if rows <= DISPATCH_ROWS {
        return Ok(dispatch(matrix, &flat, [n, k, rows], tile, dtype)?.reshape(&shape)?);
    }
    let parts = (0..rows)
        .step_by(DISPATCH_ROWS as usize)
        .map(|start| {
            let end = rows.min(start + DISPATCH_ROWS);
            let part = flat.try_index((start..end, ..))?;
            dispatch(matrix, &part, [n, k, end - start], tile, dtype)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(concatenate_axis(&parts.iter().collect::<Vec<_>>(), 0)?.reshape(&shape)?)
}

/// One launch over the rows `flat: [rows, k]`.
fn dispatch(
    matrix: Matrix<'_>,
    flat: &Array,
    [n, k, rows]: [i32; 3],
    tile: Tile,
    dtype: Dtype,
) -> Result<Array> {
    let stream = Stream::task_local_or_default();
    if !crate::prism::stream_is_gpu(&stream) {
        return Err(Error::Unsupported(
            "fixed-order product: needs a Metal stream".into(),
        ));
    }
    let (source, inputs) = match matrix {
        Matrix::Dense(w) if w.dtype() == Dtype::Float32 => (DENSE_F32_SOURCE, vec![flat, w]),
        Matrix::Dense(w) => (DENSE_SOURCE, vec![flat, w]),
        Matrix::Affine(q) => (AFFINE_SOURCE, vec![flat, &q.weight, &q.scales, &q.biases]),
        Matrix::Fractional([codes, scales, offsets]) => {
            (FRACTIONAL_SOURCE, vec![flat, codes, scales, offsets])
        }
    };
    // SIMD groups with the same weights are neighbors, so that all rows share the cached weights.
    let tile_rows = tile.rows.min(rows);
    let blocks = (rows + tile_rows - 1) / tile_rows;
    let groups = (n + tile.outputs - 1) / tile.outputs;
    let near = blocks.min(8);
    source.cell.with(|cell| {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    source.name,
                    source.inputs,
                    &["out"],
                    source.body,
                    HEADER,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("{}: {e}", source.name)))?;
        kernel
            .apply()
            .inputs(inputs.iter().copied())
            .output_shape(vec![rows, n], dtype)
            .template_arg("S", tile_rows)
            .template_arg("O", tile.outputs)
            .template_arg("N", n)
            .template_arg("K", k)
            .launch(
                source.name,
                &inputs,
                [32, blocks, groups],
                [32, near, groups.min(8 / near)],
            )?
            .run_device(&stream)?
            .pop()
            .ok_or_else(|| Error::Msg(format!("{}: no output", source.name)))
    })
}

#[cfg(test)]
mod tests;
