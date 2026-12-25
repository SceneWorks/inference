//! Neural-net leaves the decoders compose: linear projection, RMS/layer norm, activations, and the
//! embedding gather (plus the host token-id → `Array` lift).
//!
//! Weights follow the HF convention — stored `[out, in]` — so [`linear`] is `matmul(x, w.t())`
//! (no bias on Llama/Qwen; bias is optional for e.g. SigLIP). These wrap MLX ops so the decoders
//! read cleanly and so a single place documents the layout contract.

use mlx_rs::ops::{add, conv2d as conv2d_op, matmul};
use mlx_rs::{Array, Dtype};

use crate::error::Result;

/// Bytes per element of `dtype`.
pub const fn dtype_bytes(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::Bool | Dtype::Uint8 | Dtype::Int8 => 1,
        Dtype::Uint16 | Dtype::Int16 | Dtype::Float16 | Dtype::Bfloat16 => 2,
        Dtype::Uint32 | Dtype::Int32 | Dtype::Float32 => 4,
        Dtype::Uint64 | Dtype::Int64 | Dtype::Float64 | Dtype::Complex64 => 8,
    }
}

/// 2-D convolution over NHWC `x` with an mlx `[out, kH, kW, in]` weight (+ optional bias), square
/// `stride`/`padding`, no dilation, groups = 1 — the patch-embedding conv the SigLIP vision tower
/// uses (story 7157). HF stores the conv weight `[out, in, kH, kW]`; transpose to `[out, kH, kW, in]`
/// before calling.
pub fn conv2d(
    x: &Array,
    weight: &Array,
    bias: Option<&Array>,
    stride: i32,
    padding: i32,
) -> Result<Array> {
    let y = conv2d_op(x, weight, (stride, stride), (padding, padding), (1, 1), 1)?;
    match bias {
        Some(b) => Ok(add(&y, b)?),
        None => Ok(y),
    }
}

/// `x @ weight.t() (+ bias)`. `weight` is `[out, in]` (HF layout); `x` is `[..., in]`.
pub fn linear(x: &Array, weight: &Array, bias: Option<&Array>) -> Result<Array> {
    let y = matmul(x, weight.t())?;
    match bias {
        Some(b) => Ok(add(&y, b)?),
        None => Ok(y),
    }
}

/// Like PyTorch linear on vision rows, add bias to the accumulator before
/// rounding to the output dtype. A separate BF16 matmul loses the low bits.
pub(crate) fn linear_addmm(x: &Array, weight: &Array, bias: Option<&Array>) -> Result<Array> {
    match bias {
        Some(b) => Ok(mlx_rs::ops::addmm(b, x, weight.t(), 1.0, 1.0)?),
        None => linear(x, weight, None),
    }
}

/// RMSNorm via MLX's fused kernel: `x / rms(x) * weight` (delegated to [`mlx_layers::norm::rms_norm`]).
pub fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    Ok(mlx_layers::norm::rms_norm(x, weight, eps)?)
}

/// **Scale-free** RMSNorm: `x / rms(x)`, with no learned weight (delegated to
/// [`mlx_layers::norm::rms_norm_unscaled`]).
pub fn rms_norm_unscaled(x: &Array, eps: f32) -> Result<Array> {
    Ok(mlx_layers::norm::rms_norm_unscaled(x, eps)?)
}

/// Contiguous full-row FP32 RMSNorm, with an optional FP32 scale and a
/// single BF16 rounding. The composed path keeps the same order on streams
/// without custom kernels and in composable mode.
pub(crate) fn rms_norm_vector(x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
    let width = x.shape().last().copied().unwrap_or_default();
    if width <= 0
        || width % 128 != 0
        || x.dtype() != Dtype::Bfloat16
        || weight.is_some_and(|w| w.shape() != [width] || w.dtype() != Dtype::Float32)
    {
        return Err(crate::Error::Config(
            "expected BF16 vector RMS rows of width divisible by 128 with optional FP32 scale"
                .into(),
        ));
    }
    if let Some(y) = super::decode_kernels::vector_rms(x, weight, eps)? {
        return Ok(y);
    }
    let (result, _) = vector_rms_ops(x, weight, eps, width)?;
    // An explicit unfused decode should not retain the scalar reductions
    // of every layer. A transformed graph owns its own evaluation instead.
    if !mlx_layers::is_composable_mode() {
        use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
        mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&result)?;
    }
    Ok(result)
}

// PyTorch 2.11 Reduce.cuh, setReduceConfig + input_vectorized_thread_reduce:
// the frozen 161/164/729 token forwards have >=16 outputs at widths 128
// and 6656. Each warp owns one row (4/208 values per lane < 256), with
// four independent accumulators, a serial fold and decreasing shuffle offsets.
// Use separate FP32 ops to keep each rounding; mean multiplies by 1/width.
pub(crate) fn vector_rms_ops(
    x: &Array,
    weight: Option<&Array>,
    eps: f32,
    width: i32,
) -> Result<(Array, Array)> {
    use mlx_rs::ops::{add, indexing::TryIndexOp, multiply, rsqrt};
    let flat = x.as_dtype(Dtype::Float32)?.reshape(&[-1, width])?;
    let squares = multiply(&flat, &flat)?.reshape(&[-1, width / 128, 32, 4])?;
    let mut lanes = squares.try_index((.., 0, .., ..))?;
    for i in 1..width / 128 {
        lanes = add(&lanes, squares.try_index((.., i, .., ..))?)?;
    }
    let mut sums = lanes.try_index((.., .., 0))?;
    for i in 1..4 {
        sums = add(&sums, lanes.try_index((.., .., i))?)?;
    }
    for offset in [16, 8, 4, 2, 1] {
        sums = add(
            sums.try_index((.., ..offset))?,
            sums.try_index((.., offset..2 * offset))?,
        )?;
    }
    let mean = multiply(&sums, Array::from_f32(1. / width as f32))?;
    let mean_eps = add(&mean, Array::from_f32(eps))?;
    #[cfg(all(test, feature = "model-inference-proof"))]
    let inverse = match lone_rsqrt::ACTIVE.get() {
        true => lone_rsqrt::each(&mean_eps)?,
        false => rsqrt(&mean_eps)?,
    };
    #[cfg(not(all(test, feature = "model-inference-proof")))]
    let inverse = rsqrt(&mean_eps)?;
    let mut y = multiply(&flat, inverse)?;
    if let Some(w) = weight {
        y = multiply(&y, w)?;
    }
    Ok((y.as_dtype(Dtype::Bfloat16)?.reshape(x.shape())?, mean))
}

/// MLX's CPU `rsqrt` rounds eight neighbors together differently from one value alone, which Metal's
/// does not: a row's norm would depend on the rows beside it. A row check on the CPU therefore takes
/// every value alone.
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod lone_rsqrt {
    use super::*;

    thread_local!(pub(super) static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

    pub(super) fn each(x: &Array) -> Result<Array> {
        let one = x
            .reshape(&[-1])?
            .split(x.size() as i32, 0)?
            .iter()
            .map(|x| mlx_rs::ops::rsqrt(x))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let one = one.iter().collect::<Vec<_>>();
        Ok(mlx_rs::ops::concatenate_axis(&one, 0)?.reshape(x.shape())?)
    }

    /// Run `f` with it if this thread's stream is the CPU's.
    pub(crate) fn on_cpu<T>(f: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.set(self.0);
            }
        }
        let cpu = matches!(
            mlx_rs::Stream::task_local_or_default()
                .get_device()
                .and_then(|d| d.get_type()),
            Ok(mlx_rs::DeviceType::Cpu)
        );
        let _restore = Restore(ACTIVE.replace(cpu));
        f()
    }
}

/// LayerNorm via MLX's fused kernel (optional affine weight/bias; delegated to
/// [`mlx_layers::norm::layer_norm`]).
pub fn layer_norm(
    x: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    eps: f32,
) -> Result<Array> {
    Ok(mlx_layers::norm::layer_norm(x, weight, bias, eps)?)
}

/// Keep the affine transform in FP32. The BF16 Metal LayerNorm kernel
/// narrows the normalized value before multiplying by the learned scale.
pub(crate) fn layer_norm_fp32(x: &Array, weight: &Array, bias: &Array, eps: f32) -> Result<Array> {
    let fp = Dtype::Float32;
    Ok(layer_norm(
        &x.as_dtype(fp)?,
        Some(&weight.as_dtype(fp)?),
        Some(&bias.as_dtype(fp)?),
        eps,
    )?
    .as_dtype(x.dtype())?)
}

/// SiLU / swish activation (delegated to [`mlx_layers::mlp::silu`]).
pub fn silu(x: &Array) -> Result<Array> {
    Ok(mlx_layers::mlp::silu(x)?)
}

/// [`silu`] computed in f32 and rounded to `x`'s dtype once, as PyTorch does. MLX rounds after each
/// of its steps.
pub fn silu_fp32(x: &Array) -> Result<Array> {
    Ok(silu(&x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
}

/// SiLU rounds once before the product with the up projection. Keep the
/// same boundary in the fused Metal kernel and the composable path.
pub(crate) fn silu_times_fp32(gate: &Array, up: &Array) -> Result<Array> {
    match super::decode_kernels::silu_times(gate, Some(up))? {
        Some(out) => Ok(out),
        None => Ok(mlx_rs::ops::multiply(&silu_fp32(gate)?, up)?),
    }
}

/// The sigmoid of `x`, computed in f32 and rounded once as [`silu_fp32`] is.
pub fn sigmoid_fp32(x: &Array) -> Result<Array> {
    Ok(mlx_rs::ops::sigmoid(x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
}

/// Exact (erf) GELU — the LLaVA projector variant.
pub fn gelu(x: &Array) -> Result<Array> {
    Ok(mlx_rs::nn::gelu(x)?)
}

/// FP32 exact GELU, narrowed once before the next projection.
pub(crate) fn gelu_fp32(x: &Array) -> Result<Array> {
    Ok(gelu(&x.as_dtype(Dtype::Float32)?)?.as_dtype(x.dtype())?)
}

/// Tanh-approximate GELU, in the dtype its [`ActivationRole`] calls for (the policy:
/// [`crate::primitives::activation`]).
///
/// [`ActivationRole`]: crate::primitives::activation::ActivationRole
pub use crate::primitives::activation::gelu_tanh;

/// Logit soft-cap `cap · tanh(x / cap)` (delegated to [`mlx_layers::mlp::soft_cap`]).
pub fn soft_cap(x: &Array, cap: f32) -> Result<Array> {
    Ok(mlx_layers::mlp::soft_cap(x, cap)?)
}

/// SwiGLU MLP block: `down( silu(gate(x)) * up(x) )`. All weights `[out, in]`, bias-free.
pub fn swiglu(x: &Array, gate_w: &Array, up_w: &Array, down_w: &Array) -> Result<Array> {
    let gated = mlx_layers::mlp::swiglu(&linear(x, gate_w, None)?, &linear(x, up_w, None)?)?;
    linear(&gated, down_w, None)
}

/// Embedding gather: rows of `weight` (`[vocab, hidden]`) selected by `ids` (`[batch, seq]` i32),
/// returning `[batch, seq, hidden]`. The result keeps `weight`'s dtype.
pub fn embed(weight: &Array, ids: &Array) -> Result<Array> {
    let sh = ids.shape();
    let (b, s) = (sh[0], sh[1]);
    let hidden = weight.shape()[1];
    let flat = ids.reshape(&[-1])?;
    let gathered = weight.take_axis(&flat, 0)?;
    Ok(gathered.reshape(&[b, s, hidden])?)
}

/// Lift a host token-id slice into a batch-1 `[1, len]` i32 `Array`.
pub fn input_ids(ids: &[i32]) -> Array {
    Array::from_slice(ids, &[1, ids.len() as i32])
}

/// Lift equal-length host token-id rows into a `[batch, len]` i32 `Array`.
pub fn input_ids_batch(rows: &[&[i32]]) -> Result<Array> {
    let batch = rows.len();
    if batch == 0 {
        return Err(crate::error::Error::Msg("input_ids_batch: no rows".into()));
    }
    let len = rows[0].len();
    let mut flat = Vec::with_capacity(batch * len);
    for (i, r) in rows.iter().enumerate() {
        if r.len() != len {
            return Err(crate::error::Error::Msg(format!(
                "input_ids_batch: row {i} has length {} != {len}",
                r.len()
            )));
        }
        flat.extend_from_slice(r);
    }
    Ok(Array::from_slice(&flat, &[batch as i32, len as i32]))
}

/// A row-major (C-contiguous) copy of `x` — MLX's `contiguous` op, which copies unless `x` is
/// already row-contiguous. Call it before any raw host read (`as_slice`, `try_as_slice`,
/// `deep_clone`): those return the physical buffer and ignore strides, so a transposed/permuted
/// view (e.g. the fused full SDPA kernel's `[b, L, H, D]`-storage output, sc-20676) or a sliced view
/// reads back in the wrong order. `x · 1` is **not** a substitute: an elementwise op on a
/// permuted-but-dense input keeps the permuted strides.
pub fn contiguous(x: &Array) -> Result<Array> {
    let stream = mlx_rs::StreamOrDevice::default();
    // SAFETY: `mlx_contiguous` writes a new owned array handle into `result` on success, which
    // `Array::from_ptr` takes ownership of; on failure the empty handle is freed here.
    unsafe {
        let mut result = mlx_sys::mlx_array_new();
        let status =
            mlx_sys::mlx_contiguous(&mut result, x.as_ptr(), false, stream.as_ref().as_ptr());
        if status != 0 {
            mlx_sys::mlx_array_free(result);
            return Err(crate::error::Error::Msg(
                "mlx_contiguous failed while making a row-major copy".into(),
            ));
        }
        Ok(Array::from_ptr(result))
    }
}

/// Convert a logits/last-position `Array` to a host `f32` vector (e.g. for host-side sampling), in
/// logical row-major order whatever its strides ([`contiguous`]).
pub fn to_f32_host(x: &Array) -> Result<Vec<f32>> {
    Ok(contiguous(&x.as_dtype(Dtype::Float32)?)?
        .as_slice::<f32>()
        .to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A transposed view and a sliced view both read back in logical order through [`contiguous`] /
    /// [`to_f32_host`], where a raw `as_slice` of the transposed view returns physical order.
    #[test]
    fn contiguous_reads_transposed_and_sliced_views_in_logical_order() {
        // x[i][j] = 10·i + j over [3, 4]; its transpose t[j][i] = 10·i + j.
        let data: Vec<f32> = (0..3)
            .flat_map(|i| (0..4).map(move |j| (10 * i + j) as f32))
            .collect();
        let x = Array::from_slice(&data, &[3, 4]);
        let t = x.transpose_axes(&[1, 0]).unwrap();
        let logical: Vec<f32> = (0..4)
            .flat_map(|j| (0..3).map(move |i| (10 * i + j) as f32))
            .collect();
        assert_eq!(
            t.as_slice::<f32>(),
            data.as_slice(),
            "raw read is physical order"
        );
        assert_eq!(to_f32_host(&t).unwrap(), logical);
        t.eval().unwrap();
        assert_eq!(
            t.strides(),
            &[1, 4],
            "precondition: an evaluated transposed view"
        );
        let c = contiguous(&t).unwrap();
        c.eval().unwrap();
        assert_eq!(c.strides(), &[3, 1]);
        // A column slice leaves gaps in the buffer.
        use mlx_rs::ops::indexing::TryIndexOp;
        let cols = x.try_index((.., 1..3)).unwrap();
        assert_eq!(
            to_f32_host(&cols).unwrap(),
            vec![1.0, 2.0, 11.0, 12.0, 21.0, 22.0]
        );
        // Already row-major input is returned as-is (values unchanged).
        assert_eq!(to_f32_host(&x).unwrap(), data);
    }

    #[test]
    fn linear_matches_manual_matmul() {
        // x: [1,2], w: [3,2] (out=3, in=2). y = x @ w.t() -> [1,3].
        let x = Array::from_slice(&[1.0f32, 2.0], &[1, 2]);
        let w = Array::from_slice(&[1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2]);
        let y = linear(&x, &w, None).unwrap();
        assert_eq!(y.shape(), &[1, 3]);
        let h = y.as_slice::<f32>().to_vec();
        assert_eq!(h, vec![1.0, 2.0, 3.0]); // [x0, x1, x0+x1]
    }

    #[test]
    fn linear_adds_bias() {
        let x = Array::from_slice(&[1.0f32, 1.0], &[1, 2]);
        let w = Array::from_slice(&[1.0f32, 0.0, 0.0, 1.0], &[2, 2]);
        let b = Array::from_slice(&[10.0f32, 20.0], &[2]);
        let y = linear(&x, &w, Some(&b)).unwrap();
        assert_eq!(y.as_slice::<f32>().to_vec(), vec![11.0, 21.0]);
    }

    #[test]
    fn rms_norm_rejects_width_mismatch_before_backend_dispatch() {
        let x = Array::zeros::<f32>(&[1, 2, 3]).unwrap();
        let weight = Array::ones::<f32>(&[4]).unwrap();
        let error = rms_norm(&x, &weight, 1e-5).unwrap_err().to_string();
        assert!(error.contains("activation shape [1, 2, 3], weight shape [4]"));
    }

    #[test]
    fn embed_gathers_rows() {
        // vocab 3, hidden 2: row0=[0,1] row1=[2,3] row2=[4,5]
        let w = Array::from_slice(&[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], &[3, 2]);
        let ids = input_ids(&[2, 0]);
        let e = embed(&w, &ids).unwrap();
        assert_eq!(e.shape(), &[1, 2, 2]);
        assert_eq!(e.as_slice::<f32>().to_vec(), vec![4.0, 5.0, 0.0, 1.0]);
    }

    #[test]
    fn input_ids_batch_shapes() {
        let a = [1, 2, 3];
        let b = [4, 5, 6];
        let arr = input_ids_batch(&[&a, &b]).unwrap();
        assert_eq!(arr.shape(), &[2, 3]);
    }

    #[test]
    fn input_ids_batch_rejects_ragged() {
        let a = [1, 2, 3];
        let b = [4, 5];
        assert!(input_ids_batch(&[&a, &b]).is_err());
    }

    #[test]
    fn swiglu_runs() {
        let x = Array::from_slice(&[0.5f32, -0.5], &[1, 2]);
        let gate = Array::from_slice(&[1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2]);
        let up = gate.clone();
        let down = Array::from_slice(&[1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0], &[2, 3]);
        let y = swiglu(&x, &gate, &up, &down).unwrap();
        assert_eq!(y.shape(), &[1, 2]);
    }
}

#[cfg(test)]
pub(crate) mod rounding {
    use super::*;

    /// Two exact powers of two keep every synthetic input BF16. The
    /// different magnitudes distinguish the accumulation orders in FP32.
    pub(crate) fn vector_row(width: usize) -> Vec<f32> {
        (0..width)
            .map(|i| ((i * 37 % 131) as f32 - 63.) * if i % 11 == 0 { 0.5 } else { 1. / 512. })
            .collect()
    }

    pub(crate) fn vector_mean(row: &[f32]) -> f32 {
        let mut partial = [0f32; 128];
        for (i, &x) in row.iter().enumerate() {
            partial[i % 128] += x * x;
        }
        let mut lanes = [0f32; 32];
        for (out, group) in lanes.iter_mut().zip(partial.chunks_exact(4)) {
            *out = group.iter().sum();
        }
        for offset in [16, 8, 4, 2, 1] {
            for lane in 0..offset {
                lanes[lane] += lanes[lane + offset];
            }
        }
        lanes[0] * (1. / row.len() as f32)
    }

    #[test]
    fn glimmer_vector_rms_distinguishes_both_row_reductions() {
        for (width, bits) in [(128, 0x4221_a104), (6656, 0x4202_5dc0)] {
            let x = vector_row(width);
            assert_eq!(vector_mean(&x).to_bits(), bits);
            let serial = x.iter().map(|v| v * v).sum::<f32>() / width as f32;
            assert_ne!(serial.to_bits(), bits);
        }
    }

    /// 4,001 bf16 values from -8 to 8.
    pub(crate) fn inputs() -> Array {
        let values: Vec<f32> = (-2000..=2000).map(|i| i as f32 * 0.004).collect();
        Array::from_slice(&values, &[1, values.len() as i32])
            .as_dtype(Dtype::Bfloat16)
            .unwrap()
    }

    /// How far the furthest of `got` is from `exact` of its input, in bf16 steps. Rounding once
    /// gives at most a half.
    pub(crate) fn steps(got: &Array, x: &Array, exact: impl Fn(f64) -> f64) -> f64 {
        assert_eq!(got.dtype(), Dtype::Bfloat16);
        let (got, x) = (to_f32_host(got).unwrap(), to_f32_host(x).unwrap());
        assert_eq!(got.len(), x.len());
        got.iter()
            .zip(&x)
            .map(|(&got, &x)| {
                let exact = exact(x.into());
                let step = (exact.abs().max(1e-30).log2().floor() - 7.0).exp2();
                (f64::from(got) - exact).abs() / step
            })
            .fold(0.0, f64::max)
    }

    pub(crate) fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn an_fp32_activation_is_rounded_once() {
        crate::primitives::kv_cache::testing::on_cpu(|| {
            let x = inputs();
            let silu_of = |x: f64| x * sigmoid(x);
            assert!(steps(&sigmoid_fp32(&x).unwrap(), &x, sigmoid) < 0.501);
            assert!(steps(&silu_fp32(&x).unwrap(), &x, silu_of) < 0.501);
            assert!(steps(&silu(&x).unwrap(), &x, silu_of) > 1.0);
        });
    }
}
