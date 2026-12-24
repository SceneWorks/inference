//! Fixed-order matrix products for blocks of activation rows (SW-7683).
//!
//! MLX picks a kernel, and with it a rounding order, from the row count of a product. A block of
//! drafted tokens or a group of requests multiplied that way does not repeat the bits of one-token
//! decoding. Here a block of rows shares one read of each weight and every activation row has its
//! own accumulator, in an order fixed by the element index. A row's result therefore cannot depend
//! on how many rows share the launch or on what they hold (see the row contract in
//! `block_gemv.metal`).
//!
//! No model uses these products yet: the probe in `block_gemv/tests.rs` measures them against the
//! current routes first.

use std::cell::OnceCell;
use std::thread::LocalKey;

use mlx_rs::{fast::MetalKernel, Array, Dtype, Stream};

use crate::{glimmer_q8::GROUP_SIZE, Error, KernelLaunch, QuantizedLinear, Result};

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

/// A matrix of `n` outputs by `k` inputs.
#[derive(Clone, Copy)]
enum Matrix<'a> {
    /// BF16 `[n, k]`.
    Dense(&'a Array),
    /// MLX affine Q8 in groups of [`GROUP_SIZE`], with BF16 scales and biases.
    Affine(&'a QuantizedLinear),
}

type KernelCell = OnceCell<std::result::Result<MetalKernel, String>>;

thread_local! {
    static DENSE: KernelCell = const { OnceCell::new() };
    static AFFINE: KernelCell = const { OnceCell::new() };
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
    body: "block_gemv<S, O, N, K>(BlockDense{w}, x, out, x_shape[0], \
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

/// `x @ weightᵀ` for a BF16 `[n, k]` weight and BF16 rows `x: [.., k]`.
pub fn dense(weight: &Array, x: &Array) -> Result<Array> {
    product(Matrix::Dense(weight), x, TILE, Dtype::Bfloat16)
}

/// `x @ matrixᵀ` for a stored affine Q8 matrix without an output bias and BF16 rows `x: [.., k]`.
pub fn affine(matrix: &QuantizedLinear, x: &Array) -> Result<Array> {
    product(Matrix::Affine(matrix), x, TILE, Dtype::Bfloat16)
}

/// `(n, k, rows)` of a product the kernel takes.
fn geometry(matrix: Matrix<'_>, x: &Array) -> Result<(i32, i32, i32)> {
    let bf16 = Dtype::Bfloat16;
    let k = x.shape().last().copied().unwrap_or(0);
    let (n, fits) = match matrix {
        Matrix::Dense(w) => {
            let n = w.shape().first().copied().unwrap_or(0);
            (n, w.dtype() == bf16 && w.shape() == [n, k] && k % 8 == 0)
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
                    && table(&q.scales)
                    && table(&q.biases),
            )
        }
    };
    let rows = i32::try_from(x.size() / (k.max(1) as usize)).unwrap_or(0);
    if !fits || n <= 0 || k <= 0 || x.dtype() != bf16 || rows <= 0 {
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
    let stream = Stream::task_local_or_default();
    let shape0 = x.shape().to_vec();
    if !crate::prism::stream_is_gpu(&stream) {
        let x = x.reshape(&[-1, k])?;
        let x = mlx_rs::ops::add(&x, Array::from_slice(&[half::bf16::ZERO], &[1]))?.reshape(&[-1])?;
        x.eval()?;
        let mut out = Vec::new();
        for r in x.as_slice::<half::bf16>().chunks_exact(k as usize) {
            out.extend(tests::reference(matrix, r).into_iter().map(half::bf16::from_bits));
        }
        let _ = tile;
        if !out.is_empty() { let mut shape = shape0; *shape.last_mut().unwrap() = n; return Ok(Array::from_slice(&out, &shape).as_dtype(dtype)?); }
        return Err(Error::Unsupported(
            "fixed-order product: needs a Metal stream".into(),
        ));
    }
    let flat = x.reshape(&[rows, k])?;
    let (source, inputs) = match matrix {
        Matrix::Dense(w) => (DENSE_SOURCE, vec![&flat, w]),
        Matrix::Affine(q) => (AFFINE_SOURCE, vec![&flat, &q.weight, &q.scales, &q.biases]),
    };
    let mut shape = x.shape().to_vec();
    *shape.last_mut().expect("a width") = n;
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
            .output_shape(shape, dtype)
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
