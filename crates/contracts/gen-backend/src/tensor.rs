//! Level-1 tensor operations contract (`TensorBackend`).
//!
//! Captures tensor creation, metadata inspection, layout/shape views, elementwise arithmetic,
//! activations, execution materialization ([`ExecPolicy`]), and thread-scoped [`OpMode`] switching
//! without introducing any concrete tensor crate dependency.

use core::fmt;

use gen_core::exec_policy::ExecPolicy;
use gen_core::layer_kit::ActivationKind;
use gen_core::op_mode::OpMode;

use crate::dtype::DType;

/// Level-1 backend trait over backend-owned tensors, devices, errors, and [`ExecPolicy`].
///
/// Backends wrap their native tensor type (`mlx_rs::Array` / `candle_core::Tensor`) and keep
/// backend-specific error types (`mlx_gen::Error` / `candle_gen::CandleError`) bridging cleanly to
/// and from [`gen_core::Error`].
pub trait TensorBackend: Clone {
    /// Backend tensor handle type.
    type Tensor: Clone + fmt::Debug;
    /// Backend execution device type (empty unit wrapper on single-device MLX, `candle_core::Device`
    /// on Candle).
    type Device: Clone + fmt::Debug;
    /// Backend error type bridging cleanly with [`gen_core::Error`].
    type Error: fmt::Display + From<gen_core::Error> + Into<gen_core::Error>;
    /// Backend execution-policy handle owning `materialize` / `synchronize` / `fuse`.
    type Exec: ExecPolicy<Tensor = Self::Tensor, Error = Self::Error>;

    /// Create a tensor from host `f32` values with `shape` on `device`.
    fn tensor_from_f32(
        &self,
        data: &[f32],
        shape: &[usize],
        device: &Self::Device,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Create a zero-filled tensor with `shape` and `dtype` on `device`.
    fn zeros(
        &self,
        shape: &[usize],
        dtype: DType,
        device: &Self::Device,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Create a one-filled tensor with `shape` and `dtype` on `device`.
    fn ones(
        &self,
        shape: &[usize],
        dtype: DType,
        device: &Self::Device,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Query tensor dimension sizes in row-major axis order.
    fn dims(&self, t: &Self::Tensor) -> Result<Vec<usize>, Self::Error>;

    /// Query tensor rank (number of dimensions).
    fn rank(&self, t: &Self::Tensor) -> Result<usize, Self::Error> {
        Ok(self.dims(t)?.len())
    }

    /// Query element dtype of `t`.
    fn dtype(&self, t: &Self::Tensor) -> Result<DType, Self::Error>;

    /// Query target execution device of `t`.
    fn device(&self, t: &Self::Tensor) -> Result<Self::Device, Self::Error>;

    /// Cast `t` to `dtype` (returning a clone when `t`'s dtype already matches).
    fn to_dtype(&self, t: &Self::Tensor, dtype: DType) -> Result<Self::Tensor, Self::Error>;

    /// Reshape `t` to `shape` (preserving logical row-major element order).
    fn reshape(&self, t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor, Self::Error>;

    /// Swap axes `dim0` and `dim1`.
    fn transpose(
        &self,
        t: &Self::Tensor,
        dim0: usize,
        dim1: usize,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Permute axes according to `dims`.
    fn permute(&self, t: &Self::Tensor, dims: &[usize]) -> Result<Self::Tensor, Self::Error>;

    /// Insert a size-1 axis at `dim`.
    fn unsqueeze(&self, t: &Self::Tensor, dim: usize) -> Result<Self::Tensor, Self::Error>;

    /// Remove a size-1 axis at `dim`.
    fn squeeze(&self, t: &Self::Tensor, dim: usize) -> Result<Self::Tensor, Self::Error>;

    /// Return a contiguous layout view/copy of `t`.
    fn contiguous(&self, t: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Broadcast `t` to target `shape` using NumPy/Torch broadcast rules.
    fn broadcast_to(&self, t: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor, Self::Error>;

    /// Repeat `t` along each axis according to `repeats`.
    fn repeat(&self, t: &Self::Tensor, repeats: &[usize]) -> Result<Self::Tensor, Self::Error>;

    /// Slice `len` elements along `dim` starting at `start`.
    fn narrow(
        &self,
        t: &Self::Tensor,
        dim: usize,
        start: usize,
        len: usize,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Concatenate `tensors` along `dim`.
    fn cat(&self, tensors: &[&Self::Tensor], dim: usize) -> Result<Self::Tensor, Self::Error>;

    /// Split `t` into `chunks` equal slices along `dim`.
    fn chunk(
        &self,
        t: &Self::Tensor,
        chunks: usize,
        dim: usize,
    ) -> Result<Vec<Self::Tensor>, Self::Error>;

    /// Split `t` into two equal halves along `dim`.
    ///
    /// Default implementation delegates to [`TensorBackend::chunk`]; backends may override to match
    /// backend-native `split` vs `narrow` semantics.
    fn split_two(&self, t: &Self::Tensor, dim: usize) -> Result<[Self::Tensor; 2], Self::Error> {
        let mut parts = self.chunk(t, 2, dim)?;
        if parts.len() != 2 {
            return Err(gen_core::Error::Msg(format!(
                "split_two: expected 2 chunks along dim {dim}, got {}",
                parts.len()
            ))
            .into());
        }
        let second = parts.pop().unwrap();
        let first = parts.pop().unwrap();
        Ok([first, second])
    }

    /// Broadcast elementwise addition `lhs + rhs`.
    fn add(&self, lhs: &Self::Tensor, rhs: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Broadcast elementwise subtraction `lhs - rhs`.
    fn sub(&self, lhs: &Self::Tensor, rhs: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Broadcast elementwise multiplication `lhs * rhs`.
    fn mul(&self, lhs: &Self::Tensor, rhs: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Broadcast elementwise division `lhs / rhs`.
    fn div(&self, lhs: &Self::Tensor, rhs: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Scalar addition `lhs + rhs` matching backend scalar precision behavior.
    fn add_f32(&self, lhs: &Self::Tensor, rhs: f32) -> Result<Self::Tensor, Self::Error>;

    /// Scalar multiplication `lhs * rhs` matching backend scalar precision behavior.
    fn mul_f32(&self, lhs: &Self::Tensor, rhs: f32) -> Result<Self::Tensor, Self::Error>;

    /// Matrix multiplication `lhs @ rhs`.
    fn matmul(&self, lhs: &Self::Tensor, rhs: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Elementwise SiLU (`x * sigmoid(x)`).
    fn silu(&self, x: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Elementwise activation matching [`ActivationKind`].
    fn activate(&self, x: &Self::Tensor, kind: ActivationKind)
        -> Result<Self::Tensor, Self::Error>;

    /// Classifier-free guidance combination `uncond + guidance * (cond - uncond)`.
    ///
    /// Default evaluates `sub` -> `mul_f32` -> `add`; backends override when routing through
    /// telemetry-reporting [`gen_core::guidance::cfg`] + `LatentOps`.
    fn cfg_combine(
        &self,
        cond: &Self::Tensor,
        uncond: &Self::Tensor,
        guidance: f32,
    ) -> Result<Self::Tensor, Self::Error> {
        let diff = self.sub(cond, uncond)?;
        let scaled = self.mul_f32(&diff, guidance)?;
        self.add(uncond, &scaled)
    }

    /// Construct the backend [`ExecPolicy`] bound to `device`.
    fn exec(&self, device: &Self::Device) -> Self::Exec;

    /// Query the active thread-local [`OpMode`].
    fn current_op_mode(&self) -> OpMode;

    /// Run `f` under thread-local `mode`, restoring the prior [`OpMode`] even on unwind.
    fn with_op_mode<R>(&self, mode: OpMode, f: impl FnOnce() -> R) -> R;
}
