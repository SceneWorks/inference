//! The chains of small operations between the Qwen3.5/Qwen3.8/SenseNova-Loop/Qwen4 matrix
//! products, each as one Metal kernel (SW-7395, SW-7431). A step ran thousands of tiny kernels,
//! most of them on a few thousand values.
//!
//! `PrecisionProfile::Native` (Qwen3.8-27B, MiniMax-H3-Image-PE), `SenseNovaFrozenHf`
//! (SenseNova-Loop), `Qwen4`, and Glimmer run these kernels on MLX GPU streams. `MossFrozenHf` keeps its
//! unfused op-by-op reference path so its bit-exact frozen HF outputs remain unchanged.
//!
//! Every function here computes what its caller's operations do, with the same dtype at each
//! rounding, and returns `None` where the caller must run them instead: off a GPU stream, in
//! composable mode, for a shape or dtype the kernel does not take, or with
//! [`GDN_KERNEL`](crate::switches::GDN_KERNEL) off.

use std::cell::OnceCell;
use std::thread::LocalKey;

use mlx_layers::KernelLaunch;
use mlx_rs::fast::MetalKernel;
use mlx_rs::{Array, Dtype, Stream};

use super::gated_delta::{force_unfused_prep, is_supported_float};
use super::stream_is_gpu;
use crate::error::{Error, Result};

/// The stream a fused kernel runs on, or `None` when the operations must run instead.
pub(super) fn kernel_stream() -> Option<Stream> {
    #[cfg(test)]
    testing::ask();
    let stream = Stream::task_local_or_default();
    (!force_unfused_prep()
        && !mlx_layers::is_composable_mode()
        && stream_is_gpu(&stream)
        && crate::switches::GDN_KERNEL.enabled())
    .then_some(stream)
}

/// A kernel compiled once per thread, or why it was not.
pub(super) type KernelCell = OnceCell<std::result::Result<MetalKernel, String>>;

struct Source {
    name: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    body: &'static str,
}

impl Source {
    /// Run `f` with this kernel, which `cell` keeps.
    fn with<R>(
        &self,
        cell: &'static LocalKey<KernelCell>,
        f: impl FnOnce(&MetalKernel) -> Result<R>,
    ) -> Result<R> {
        #[cfg(test)]
        testing::count();
        mlx_rs::transforms::compile::prepare_retained_compilation_thread();
        cell.with(|cell| {
            let kernel = cell
                .get_or_init(|| {
                    MetalKernel::with_options(
                        self.name,
                        self.inputs,
                        self.outputs,
                        self.body,
                        HEADER,
                        true,
                        false,
                    )
                    .map_err(|e| e.to_string())
                })
                .as_ref()
                .map_err(|e| Error::Msg(format!("{}: {e}", self.name)))?;
            f(kernel)
        })
    }
}

/// Threads of a one-dimensional dispatch over `n` values.
fn group(n: i32) -> i32 {
    n.min(256)
}

/// SIMD groups of 32 threads that share a threadgroup, one per row of `rows`.
fn row_group(rows: i32) -> i32 {
    [8, 4, 2].into_iter().find(|n| rows % n == 0).unwrap_or(1)
}

/// `n` rows of a whole number of values each, or `None`.
fn rows_of(x: &Array, width: i32) -> Option<i32> {
    let size = i32::try_from(x.size()).ok()?;
    (width > 0 && size > 0 && size % width == 0).then(|| size / width)
}

/// MLX's `Sigmoid` of an f32, and its native-dtype (`T`) counterpart that rounds each step to `T`
/// just as MLX's `sigmoid` op does on bfloat16/float16.
const HEADER: &str = r#"#pragma clang fp contract(off)

inline float sceneworks_sigmoid(float x) {
    const float e = metal::exp(metal::abs(x));
    const float y = 1.0f / (1.0f + e);
    return (x < 0.0f) ? y : 1.0f - y;
}

template <typename T>
inline T sceneworks_sigmoid_t(T x) {
    const T one = static_cast<T>(1.0f);
    const T e = static_cast<T>(metal::exp(metal::abs(static_cast<float>(x))));
    const T sum = static_cast<T>(one + e);
    const T y = static_cast<T>(one / sum);
    return (x < static_cast<T>(0.0f)) ? y : static_cast<T>(one - y);
}
"#;

/// Rows [`few_rows`] takes. A verify step runs the last token and its drafts.
const FEW_ROWS: std::ops::RangeInclusive<i32> = 2..=8;

const FEW_ROWS_PRODUCT: Source = Source {
    name: "sceneworks_few_rows",
    inputs: &["x", "w"],
    outputs: &["out"],
    body: r#"
    // A SIMD group computes TM columns of `out`, each thread over every 32nd run of four values.
    constexpr int TM = 4;
    const int first = int(thread_position_in_grid.y) * TM;
    const int lane = int(thread_index_in_simdgroup);
    float acc[TM][S];
    for (int m = 0; m < TM; ++m) {
        for (int s = 0; s < S; ++s) {
            acc[m][s] = 0.0f;
        }
    }
    for (int k = lane * 4; k < K; k += 128) {
        float4 rows[S];
        for (int s = 0; s < S; ++s) {
            const long at = long(s) * K + k;
            rows[s] = float4(x[at], x[at + 1], x[at + 2], x[at + 3]);
        }
        for (int m = 0; m < TM; ++m) {
            const long at = long(min(first + m, N - 1)) * K + k;
            const float4 weights = float4(w[at], w[at + 1], w[at + 2], w[at + 3]);
            for (int s = 0; s < S; ++s) {
                acc[m][s] += dot(rows[s], weights);
            }
        }
    }
    for (int m = 0; m < TM; ++m) {
        for (int s = 0; s < S; ++s) {
            const float sum = simd_sum(acc[m][s]);
            if (lane == 0 && first + m < N) {
                out[long(s) * N + first + m] = static_cast<T>(sum);
            }
        }
    }
"#,
};

/// `x @ w^T` for two to eight rows `[.., K]` of `x` and a weight `[N, K]`, summed in f32. MLX
/// multiplies one row with a kernel for vectors and more with one for large matrices, in which two
/// rows cost up to eight times as much as one (SW-7395). This reads the weight once for all rows.
pub(crate) fn few_rows(x: &Array, w: &Array) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let [columns, width] = *w.shape() else {
        return Ok(None);
    };
    let Some(rows) = rows_of(x, width).filter(|rows| FEW_ROWS.contains(rows)) else {
        return Ok(None);
    };
    if !is_supported_float(x.dtype())
        || w.dtype() != x.dtype()
        || x.shape().last() != Some(&width)
        || width % 4 != 0
        || columns == 0
    {
        return Ok(None);
    }
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let mut shape = x.shape().to_vec();
    *shape.last_mut().expect("a width") = columns;
    let groups = (columns + 3) / 4;
    let mut out = FEW_ROWS_PRODUCT.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([x, w])
            .output_shape(shape, x.dtype())
            .template_arg("T", x.dtype())
            .template_arg("S", rows)
            .template_arg("N", columns)
            .template_arg("K", width)
            .launch(
                FEW_ROWS_PRODUCT.name,
                &[x, w],
                [32, groups, 1],
                [32, row_group(groups), 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

/// Even cuts of `rows` rows into at most eight each, so no cut leaves a single row behind.
pub(crate) fn block_tiles(rows: i32) -> impl Iterator<Item = std::ops::Range<i32>> {
    let parts = (rows + FEW_ROWS.end() - 1) / FEW_ROWS.end();
    (0..parts).map(move |i| i * rows / parts..(i + 1) * rows / parts)
}

/// [`few_rows`] for a whole draft block `[1, T, K]`, split evenly into the row counts it takes.
pub(crate) fn block_rows(x: &Array, w: &Array) -> Result<Option<Array>> {
    use mlx_rs::ops::indexing::TryIndexOp;
    let [1, rows, _] = *x.shape() else {
        return Ok(None);
    };
    if FEW_ROWS.contains(&rows) {
        return few_rows(x, w);
    }
    let mut out = Vec::new();
    for tile in block_tiles(rows) {
        match few_rows(&x.try_index((.., tile, ..))?, w)? {
            Some(y) => out.push(y),
            None => return Ok(None),
        }
    }
    Ok(Some(mlx_rs::ops::concatenate_axis(&out, 1)?))
}

/// [`linear`](super::nn::linear), by [`few_rows`] where that applies.
pub(crate) fn linear(x: &Array, weight: &Array, bias: Option<&Array>) -> Result<Array> {
    match (few_rows(x, weight)?, bias) {
        (Some(y), Some(bias)) => Ok(mlx_rs::ops::add(&y, bias)?),
        (Some(y), None) => Ok(y),
        (None, _) => super::nn::linear(x, weight, bias),
    }
}

const RMS_NORM: Source = Source {
    name: "sceneworks_rms_norm_f32",
    inputs: &["x", "weight", "eps_in"],
    outputs: &["out"],
    body: r#"
    const long row = long(thread_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    const long at = row * D;
    const long weight_at = (row % W) * D;
    float acc = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float v = static_cast<float>(x[at + i]);
        acc += v * v;
    }
    const float inv = metal::precise::rsqrt(simd_sum(acc) / float(D) + eps_in);
    for (int i = lane; i < D; i += 32) {
        const float normed = static_cast<float>(x[at + i]) * inv;
        out[at + i] = static_cast<T>(weight[weight_at + i] * normed);
    }
"#,
};

/// RMSNorm in f32 of the rows `[.., D]` of `x`, narrowed to `x`'s dtype. `weight` is f32, `[D]` or
/// `[W, D]`, whose rows the rows of `x` take in turn.
pub(crate) fn rms_norm_f32(x: &Array, weight: &Array, eps: f32) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let (width, weights) = match *weight.shape() {
        [width] => (width, 1),
        [weights, width] => (width, weights),
        _ => return Ok(None),
    };
    let Some(rows) = rows_of(x, width) else {
        return Ok(None);
    };
    if weight.dtype() != Dtype::Float32
        || !is_supported_float(x.dtype())
        || x.shape().last() != Some(&width)
        || (weights > 1 && x.shape().iter().rev().nth(1) != Some(&weights))
    {
        return Ok(None);
    }
    let mut out = RMS_NORM.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([x, weight, &Array::from_f32(eps)])
            .output_shape(x.shape().to_vec(), x.dtype())
            .template_arg("T", x.dtype())
            .template_arg("D", width)
            .template_arg("W", weights)
            .launch(
                RMS_NORM.name,
                &[x, weight],
                [32, rows, 1],
                [32, row_group(rows), 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod vision_welford;

// One SIMD group owns a whole row, just as one warp owns a contiguous
// FP32 row in the full Glimmer teacher. A simd_sum would change the order.
// The shared header disables contraction, so square and add round separately.
const VECTOR_RMS: Source = Source {
    name: "sceneworks_rms_norm_four_accumulators",
    inputs: &["x", "weight", "eps_in", "reciprocal"],
    outputs: &["out"],
    body: r#"
    const long at = long(thread_position_in_grid.y) * D;
    const int lane = int(thread_index_in_simdgroup);
    float4 acc = float4(0.0f);
    for (int i = lane * 4; i < D; i += 128) {
        const float4 v = float4(float(x[at+i]), float(x[at+i+1]), float(x[at+i+2]), float(x[at+i+3]));
        acc += v * v;
    }
    float sum = ((acc.x + acc.y) + acc.z) + acc.w;
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        sum += simd_shuffle_down(sum, offset);
    }
    const float mean = simd_shuffle(sum, 0) * reciprocal;
    const float inv = metal::precise::rsqrt(mean + eps_in);
    for (int i = lane; i < D; i += 32) {
        const float normalized = static_cast<float>(x[at+i]) * inv;
        out[at+i] = static_cast<T>(AFFINE ? normalized * static_cast<float>(weight[i]) : normalized);
    }
"#,
};

/// Four independent FP32 accumulators per lane, then a serial fold and
/// descending shuffle. No per-row temporary buffer or broadcasted gamma.
pub(crate) fn vector_rms(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let Some(&width) = x.shape().last() else {
        return Ok(None);
    };
    let Some(rows) = rows_of(x, width) else {
        return Ok(None);
    };
    if width % 128 != 0
        || x.dtype() != Dtype::Bfloat16
        || weight.is_some_and(|w| w.dtype() != Dtype::Float32 || w.shape() != [width])
    {
        return Ok(None);
    }
    let mut out = VECTOR_RMS.with(&KERNEL, |kernel| {
        let reciprocal = Array::from_f32(1. / width as f32);
        // In the scale-free specialization the kernel never reads weight.
        let inputs = [x, weight.unwrap_or(x)];
        Ok(kernel
            .apply()
            .inputs([x, inputs[1], &Array::from_f32(eps), &reciprocal])
            .output_shape(x.shape().to_vec(), x.dtype())
            .template_arg("T", x.dtype())
            .template_arg("D", width)
            .template_arg("AFFINE", weight.is_some())
            .launch(
                VECTOR_RMS.name,
                &inputs,
                [32, rows, 1],
                [32, row_group(rows), 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

const SCALED_SILU: Source = Source {
    name: "sceneworks_divided_silu",
    inputs: &["x"],
    outputs: &["out"],
    body: r#"
    const uint e = thread_position_in_grid.x;
    const float v = static_cast<float>(static_cast<T>(x[e] / static_cast<T>(float(N))));
    out[e] = static_cast<T>(v * sceneworks_sigmoid(v));
"#,
};

/// `silu(x / n)`, the quotient rounded to `x`'s dtype and the SiLU taken in f32.
pub(crate) fn divided_silu(x: &Array, n: i32) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let Some(size) = rows_of(x, 1) else {
        return Ok(None);
    };
    if !is_supported_float(x.dtype()) {
        return Ok(None);
    }
    let mut out = SCALED_SILU.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([x])
            .output_shape(x.shape().to_vec(), x.dtype())
            .template_arg("T", x.dtype())
            .template_arg("N", n)
            .launch(SCALED_SILU.name, &[x], [size, 1, 1], [group(size), 1, 1])?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

const MIX_STREAMS: Source = Source {
    name: "sceneworks_mix_streams",
    inputs: &["gates", "streams"],
    outputs: &["out"],
    body: r#"
    const long h = long(thread_position_in_grid.x);
    const long row = long(thread_position_in_grid.y);
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        const long at = (row * S + s) * H + h;
        const T gate = static_cast<T>(sceneworks_sigmoid(static_cast<float>(gates[at])));
        acc += static_cast<float>(static_cast<T>(gate * streams[at]));
    }
    out[row * H + h] = static_cast<T>(acc * (1.0f / float(S)));
"#,
};

/// The mean over the `count` streams of `sigmoid(gates) * streams`, both `[.., count * hidden]`:
/// `[.., hidden]`. The sigmoid is taken in f32.
pub(crate) fn mix_streams(gates: &Array, streams: &Array, count: i32) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let mut shape = streams.shape().to_vec();
    let Some(width) = shape.last_mut() else {
        return Ok(None);
    };
    *width /= count;
    let hidden = *width;
    let Some(rows) = rows_of(streams, count * hidden) else {
        return Ok(None);
    };
    if !is_supported_float(streams.dtype())
        || gates.dtype() != streams.dtype()
        || gates.shape() != streams.shape()
        || streams.shape().last() != Some(&(count * hidden))
    {
        return Ok(None);
    }
    let mut out = MIX_STREAMS.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([gates, streams])
            .output_shape(shape, streams.dtype())
            .template_arg("T", streams.dtype())
            .template_arg("S", count)
            .template_arg("H", hidden)
            .launch(
                MIX_STREAMS.name,
                &[gates, streams],
                [hidden, rows, 1],
                [group(hidden), 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

const WRITE_STREAMS: Source = Source {
    name: "sceneworks_write_streams",
    inputs: &["streams", "output", "inject"],
    outputs: &["out"],
    body: r#"
    const long h = long(thread_position_in_grid.x);
    const long s = long(thread_position_in_grid.y);
    const long row = long(thread_position_in_grid.z);
    const T scaled = static_cast<T>(inject[row * S + s] / static_cast<T>(float(S)));
    const T open = static_cast<T>(sceneworks_sigmoid(static_cast<float>(scaled)));
    const T weight = static_cast<T>(static_cast<T>(2.0f) * open);
    const T update = static_cast<T>(output[row * H + h] * weight);
    const long at = (row * S + s) * H + h;
    out[at] = static_cast<T>(streams[at] + update);
"#,
};

/// `streams` `[.., count * hidden]` with a block's `output` `[.., hidden]` added to each stream,
/// weighted by twice the sigmoid, taken in f32, of its `inject` `[.., count]` over `count`.
pub(crate) fn write_streams(
    streams: &Array,
    output: &Array,
    inject: &Array,
) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let (Some(&count), Some(&hidden)) = (inject.shape().last(), output.shape().last()) else {
        return Ok(None);
    };
    let Some(rows) = rows_of(output, hidden) else {
        return Ok(None);
    };
    if !is_supported_float(streams.dtype())
        || output.dtype() != streams.dtype()
        || inject.dtype() != streams.dtype()
        || rows_of(streams, count * hidden) != Some(rows)
        || rows_of(inject, count) != Some(rows)
    {
        return Ok(None);
    }
    let mut out = WRITE_STREAMS.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([streams, output, inject])
            .output_shape(streams.shape().to_vec(), streams.dtype())
            .template_arg("T", streams.dtype())
            .template_arg("S", count)
            .template_arg("H", hidden)
            .launch(
                WRITE_STREAMS.name,
                &[streams, output, inject],
                [hidden, count, rows],
                [group(hidden), 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

const GATED_NORM: Source = Source {
    name: "sceneworks_rms_norm_gated_f32",
    inputs: &["x", "weight", "gate", "eps_in"],
    outputs: &["out"],
    body: r#"
    const long at = long(thread_position_in_grid.y) * D;
    const int lane = int(thread_index_in_simdgroup);
    float acc = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float v = static_cast<float>(static_cast<T>(x[at + i]));
        acc += v * v;
    }
    const float inv = metal::precise::rsqrt(simd_sum(acc) / float(D) + eps_in);
    for (int i = lane; i < D; i += 32) {
        const float v = static_cast<float>(static_cast<T>(x[at + i]));
        const T normed = static_cast<T>(v * inv);
        const T weighted = static_cast<T>(weight[i] * normed);
        const float g = static_cast<float>(gate[at + i]);
        const float sig = sceneworks_sigmoid(g);
        out[at + i] = static_cast<T>(static_cast<float>(weighted) * (SILU ? g * sig : sig));
    }
"#,
};

/// The DeltaNet output norm of the decoders whose intermediates are f32: `x` `[.., D]` is rounded to
/// `gate`'s dtype, normalized in f32, narrowed, multiplied by `weight` `[D]`, and gated in f32 by the
/// SiLU or sigmoid of `gate`.
pub(crate) fn rms_norm_gated_f32(
    x: &Array,
    weight: &Array,
    gate: &Array,
    eps: f32,
    silu: bool,
) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let Some(&width) = x.shape().last() else {
        return Ok(None);
    };
    let Some(rows) = rows_of(x, width) else {
        return Ok(None);
    };
    if !is_supported_float(gate.dtype())
        || !is_supported_float(x.dtype())
        || weight.dtype() != gate.dtype()
        || weight.shape() != [width]
        || x.shape() != gate.shape()
    {
        return Ok(None);
    }
    let mut out = GATED_NORM.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([x, weight, gate, &Array::from_f32(eps)])
            .output_shape(x.shape().to_vec(), gate.dtype())
            .template_arg("T", gate.dtype())
            .template_arg("D", width)
            .template_arg("SILU", silu)
            .launch(
                GATED_NORM.name,
                &[x, weight, gate],
                [32, rows, 1],
                [32, row_group(rows), 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

const GATED_NORM_NATIVE: Source = Source {
    name: "sceneworks_rms_norm_gated_native",
    inputs: &["x", "weight", "gate", "eps_in"],
    outputs: &["out"],
    body: r#"
    const long at = long(thread_position_in_grid.y) * D;
    const int lane = int(thread_index_in_simdgroup);
    float acc = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float v = static_cast<float>(static_cast<T>(x[at + i]));
        acc += v * v;
    }
    const float inv = metal::precise::rsqrt(simd_sum(acc) / float(D) + eps_in);
    for (int i = lane; i < D; i += 32) {
        const float v = static_cast<float>(static_cast<T>(x[at + i]));
        const T normed = static_cast<T>(v * inv * static_cast<float>(weight[i]));
        const float g = static_cast<float>(gate[at + i]);
        const T sig = static_cast<T>(sceneworks_sigmoid(g));
        const T silu_g = static_cast<T>(gate[at + i] * sig);
        out[at + i] = static_cast<T>(normed * silu_g);
    }
"#,
};

/// The DeltaNet output norm of `PrecisionProfile::Native`: `x` `[.., D]` (typically f32 from the
/// recurrence) is narrowed to `gate`'s dtype in-kernel, RMS-normalized with `weight` `[D]`
/// (`mlx_rs::fast::rms_norm` rounding), and gated by `silu(gate)` in `gate`'s dtype.
pub(crate) fn rms_norm_gated_native(
    x: &Array,
    weight: &Array,
    gate: &Array,
    eps: f32,
) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let Some(&width) = x.shape().last() else {
        return Ok(None);
    };
    let Some(rows) = rows_of(x, width) else {
        return Ok(None);
    };
    if !is_supported_float(gate.dtype())
        || !is_supported_float(x.dtype())
        || weight.dtype() != gate.dtype()
        || weight.shape() != [width]
        || x.shape() != gate.shape()
    {
        return Ok(None);
    }
    let mut out = GATED_NORM_NATIVE.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([x, weight, gate, &Array::from_f32(eps)])
            .output_shape(x.shape().to_vec(), gate.dtype())
            .template_arg("T", gate.dtype())
            .template_arg("D", width)
            .launch(
                GATED_NORM_NATIVE.name,
                &[x, weight, gate],
                [32, rows, 1],
                [32, row_group(rows), 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

const SWIGLU: Source = Source {
    name: "sceneworks_silu_times",
    inputs: &["gates", "ups"],
    outputs: &["out"],
    body: r#"
    const long h = long(thread_position_in_grid.x);
    const long at = long(thread_position_in_grid.y) * (JOINED ? 2 * H : H) + h;
    const float gate = static_cast<float>(gates[at]);
    const T silu = FP32
        ? static_cast<T>(gate * sceneworks_sigmoid(gate))
        : static_cast<T>(gates[at] * sceneworks_sigmoid_t<T>(gates[at]));
    out[long(thread_position_in_grid.y) * H + h] =
        static_cast<T>(silu * ups[at + (JOINED ? H : 0)]);
"#,
};

/// `silu(gate) * up`, the SiLU taken in f32.
/// Without `up`, `gate` holds both, `[.., 2 * hidden]` with the gates first: halves that a split cuts
/// out are not contiguous, and MLX would copy each.
pub(crate) fn silu_times(gate: &Array, up: Option<&Array>) -> Result<Option<Array>> {
    silu_times_impl(gate, up, true)
}

/// `silu(gate) * up` with Native (`T`) SiLU rounding.
/// Without `up`, `gate` holds both, `[.., 2 * hidden]` with the gates first.
pub(crate) fn silu_times_native(gate: &Array, up: Option<&Array>) -> Result<Option<Array>> {
    silu_times_impl(gate, up, false)
}

fn silu_times_impl(gate: &Array, up: Option<&Array>, fp32: bool) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let mut shape = gate.shape().to_vec();
    let Some(width) = shape.last_mut() else {
        return Ok(None);
    };
    let held = *width;
    if up.is_none() {
        *width /= 2;
    }
    let hidden = *width;
    let Some(rows) = rows_of(gate, held) else {
        return Ok(None);
    };
    let ups = up.unwrap_or(gate);
    if hidden == 0
        || (up.is_none() && held % 2 != 0)
        || !is_supported_float(gate.dtype())
        || ups.dtype() != gate.dtype()
        || ups.shape() != gate.shape()
    {
        return Ok(None);
    }
    let mut out = SWIGLU.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([gate, ups])
            .output_shape(shape, gate.dtype())
            .template_arg("T", gate.dtype())
            .template_arg("H", hidden)
            .template_arg("JOINED", up.is_none())
            .template_arg("FP32", fp32)
            .launch(
                SWIGLU.name,
                &[gate, ups],
                [hidden, rows, 1],
                [group(hidden), 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

const ROUTE: Source = Source {
    name: "sceneworks_route_experts",
    inputs: &["logits"],
    outputs: &["experts", "weights"],
    body: r#"
    const long row = long(thread_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    constexpr int NR = (E + 31) / 32;
    float p[NR];
    float top = -INFINITY;
    for (int i = 0; i < NR; ++i) {
        const int e = i * 32 + lane;
        p[i] = (e < E) ? static_cast<float>(logits[row * E + e]) : -INFINITY;
        top = metal::max(top, p[i]);
    }
    top = simd_max(top);
    float sum = 0.0f;
    for (int i = 0; i < NR; ++i) {
        p[i] = (i * 32 + lane < E) ? metal::fast::exp(p[i] - top) : 0.0f;
        sum += p[i];
    }
    const float scale = 1.0f / simd_sum(sum);
    for (int i = 0; i < NR; ++i) {
        p[i] = (i * 32 + lane < E) ? p[i] * scale : -1.0f;
    }
    // The K most probable, the first of equals first, as a stable sort gives them.
    float chosen[K];
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        float best = -1.0f;
        uint at = uint(E - 1);
        for (int i = NR - 1; i >= 0; --i) {
            if (p[i] >= best && i * 32 + lane < E) {
                best = p[i];
                at = uint(i * 32 + lane);
            }
        }
        const float most = simd_max(best);
        const uint expert = simd_min(best == most ? at : uint(E - 1));
        if (int(expert % 32) == lane) {
            p[expert / 32] = -1.0f;
        }
        chosen[k] = most;
        total += most;
        if (lane == 0) {
            experts[row * K + k] = expert;
        }
    }
    if (lane == 0) {
        for (int k = 0; k < K; ++k) {
            weights[row * K + k] = chosen[k] / metal::max(total, FLT_MIN);
        }
    }
"#,
};

/// The `k` most probable experts of each row of the router's `logits` `[t, E]`, in falling order,
/// and their probabilities over the sum of these, in f32.
pub(crate) fn route_experts(logits: &Array, k: i32) -> Result<Option<(Array, Array)>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let [rows, experts] = *logits.shape() else {
        return Ok(None);
    };
    if !is_supported_float(logits.dtype()) || rows < 1 || !(1..=experts).contains(&k) {
        return Ok(None);
    }
    let mut out = ROUTE.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([logits])
            .output_shape([rows, k], Dtype::Uint32)
            .output_shape([rows, k], Dtype::Float32)
            .template_arg("T", logits.dtype())
            .template_arg("E", experts)
            .template_arg("K", k)
            .launch(
                ROUTE.name,
                &[logits],
                [32, rows, 1],
                [32, row_group(rows), 1],
            )?
            .run_device(&stream)?)
    })?;
    let weights = out.pop();
    Ok(out.pop().zip(weights))
}

const JOIN: Source = Source {
    name: "sceneworks_join_experts",
    inputs: &["routed", "weights", "shared", "gate"],
    outputs: &["out"],
    body: r#"
    const long h = long(thread_position_in_grid.x);
    const long row = long(thread_position_in_grid.y);
    T acc = static_cast<T>(0.0f);
    for (int k = 0; k < K; ++k) {
        const T weight = static_cast<T>(weights[row * K + k]);
        const T term = static_cast<T>(routed[(row * K + k) * H + h] * weight);
        acc = static_cast<T>(acc + term);
    }
    const T open = static_cast<T>(sceneworks_sigmoid(static_cast<float>(gate[row])));
    const T always = static_cast<T>(shared[row * H + h] * open);
    out[row * H + h] = static_cast<T>(acc + always);
"#,
};

/// The routed experts' outputs `[t, k, hidden]` summed with their `weights` `[t, k]` (f32), plus the
/// shared expert's `[t, hidden]` times the sigmoid, taken in f32, of its `gate` `[t, 1]`:
/// `[t, hidden]`.
pub(crate) fn join_experts(
    routed: &Array,
    weights: &Array,
    shared: &Array,
    gate: &Array,
) -> Result<Option<Array>> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let Some(stream) = kernel_stream() else {
        return Ok(None);
    };
    let [rows, k, hidden] = *routed.shape() else {
        return Ok(None);
    };
    let dtype = routed.dtype();
    if !is_supported_float(dtype)
        || routed.size() == 0
        || weights.dtype() != Dtype::Float32
        || weights.shape() != [rows, k]
        || (shared.dtype(), gate.dtype()) != (dtype, dtype)
        || shared.shape() != [rows, hidden]
        || gate.shape() != [rows, 1]
    {
        return Ok(None);
    }
    let mut out = JOIN.with(&KERNEL, |kernel| {
        Ok(kernel
            .apply()
            .inputs([routed, weights, shared, gate])
            .output_shape([rows, hidden], dtype)
            .template_arg("T", dtype)
            .template_arg("K", k)
            .template_arg("H", hidden)
            .launch(
                JOIN.name,
                &[routed, weights, shared, gate],
                [hidden, rows, 1],
                [group(hidden), 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(out.pop())
}

/// Counts the kernels asked for on this thread, on any device, and the ones run, so that a test
/// knows who uses them and that it did not compare the operations with themselves.
#[cfg(test)]
pub(crate) mod testing {
    thread_local! {
        static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    pub(crate) fn ask() {
        ASKED.set(ASKED.get() + 1);
    }

    pub(crate) fn asked() -> usize {
        ASKED.get()
    }

    pub(crate) fn count() {
        RUNS.set(RUNS.get() + 1);
    }

    pub(crate) fn runs() -> usize {
        RUNS.get()
    }
}
