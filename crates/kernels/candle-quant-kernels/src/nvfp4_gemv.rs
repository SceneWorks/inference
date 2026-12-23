//! Fused NVFP4 decode GEMV (sc-24136, epic sc-24128): `y = x·Wᵀ` for a resident
//! [`Nvfp4Weight`] and a **bf16** activation of 1..=[`NVFP4_GEMV_MAX_ROWS`] token rows, as one
//! launch of [`NVFP4_GEMV_SRC`] compiled through the [`nvrtc`](crate::nvrtc) compile-once seam.
//!
//! # Why a second NVFP4 forward
//!
//! [`Nvfp4Weight::forward`] is the W4A4 cuBLASLt path: it pads M to 16, quantizes the activation
//! to NVFP4 with the fused quantizer (two launches **and one host sync** for the per-tensor amax
//! that becomes the GEMM `alpha`) and runs the block-scaled FP4 GEMM. At decode (M = 1, or K+1
//! rows under MTP) that fixed cost dwarfs the GEMM itself. This kernel instead streams the packed
//! weight once, dequantizes it in registers (exactly, to bf16) and multiplies it by the
//! **unquantized** bf16 activation on the tensor cores (`mma.m16n8k16`, f32 accumulate) — no
//! activation quantization, no host sync, one launch, and a cost that is flat in the row count
//! (the activation rows ride in the MMA's 8-wide `N` dimension). See `nvfp4_gemv.cu` for the
//! layout contract and work split.
//!
//! # Numerics
//!
//! The GEMV is **not** bit-identical to the W4A4 path, and is not meant to be: it skips the
//! activation's FP4 quantization and its error. Its reference is the dequantize-then-matmul
//! product `x · dequant(W)ᵀ` (f32), which it matches within the declared tolerance
//! [`GEMV_REL_RMS_TOL`] / [`gemv_abs_bound`]: the residual is the single bf16 rounding of the
//! output plus the f32 accumulation order.
//!
//! # Validation before launch (epic E5)
//!
//! [`check_nvfp4_gemv`] builds on every lane (CPU too) and returns a typed
//! [`Nvfp4GemvRefusal`] for any input the kernel does not serve (not CUDA, another device, not
//! bf16, 0 or more than eight rows, a `K` that does not match the weight). The caller routes a
//! refused input to [`Nvfp4Weight::forward`] (cuBLASLt) and reports the refusal's label, so which
//! path ran is never silent.

use std::fmt;

use candle_core::{DType, Tensor};

use crate::nvfp4_weight::Nvfp4Weight;
use crate::nvrtc::{KernelCompileError, KernelSource};

/// The fused NVFP4 GEMV source; compiled once per device on first use.
pub const NVFP4_GEMV_SRC: KernelSource = KernelSource {
    name: "candle_quant_kernels_nvfp4_gemv_v1",
    src: include_str!("nvfp4_gemv.cu"),
    // The true floor of the code: `mma.sync.m16n8k16` with bf16 operands and `fma.rn.bf16x2`
    // are sm_80 instructions. NVFP4 weights themselves only exist on sm_120+
    // (`Nvfp4Context::require` refuses the load below it), so this floor never binds in practice.
    cc_floor: (8, 0),
};

/// Largest single-tile token-row count (`M`, the product of the activation's leading dims) the GEMV serves.
/// The decode heuristic can switch to W4A4 above this limit. Explicit
/// W4A16 execution tiles larger inputs without changing precision.
pub const NVFP4_GEMV_MAX_ROWS: usize = 8;

/// The kernel's entry point in [`NVFP4_GEMV_SRC`] (one kernel for every row count).
pub const NVFP4_GEMV_FUNCTION: &str = "nvfp4_gemv_bf16";

/// Threads per block (`MMA_WARPS` × 32 in the source): eight warps split `K`.
pub const NVFP4_GEMV_THREADS: u32 = 256;

/// Output rows per block: one `m16n8k16` tile's 16 weight rows (every NVFP4 weight has
/// `N % 16 == 0`, so the grid is exactly `N / 16`).
pub const NVFP4_GEMV_ROWS_PER_BLOCK: usize = 16;

/// Declared parity tolerance, part 1: the relative RMS of the GEMV output against the
/// dequantize-then-matmul f32 reference, `‖y − ref‖₂ / ‖ref‖₂ ≤ 2⁻⁷`. bf16 carries 8 significant
/// bits, so the output's single rounding is at most 2⁻⁸ relative per element and ~2⁻⁸/√3 in RMS;
/// 2⁻⁷ leaves ≥ 3× margin for the f32 accumulation order.
pub const GEMV_REL_RMS_TOL: f64 = 1.0 / 128.0;

/// Declared parity tolerance, part 2: the per-element bound
/// `|y − ref| ≤ 2⁻⁷·|ref| + K·2⁻²⁴·Σₖ|x·W|` — twice the worst-case bf16 output rounding (half an
/// ulp is up to 2⁻⁸ relative) plus the classic worst-case f32 dot-product accumulation error
/// `γ_K ≈ K·u` (u = 2⁻²⁴) over the absolute products. `abs_dot` is `Σₖ |x[k]·W[n,k]|` for the
/// element.
pub fn gemv_abs_bound(reference: f64, abs_dot: f64, k: usize) -> f64 {
    reference.abs() / 128.0 + (k as f64) * abs_dot / (1u64 << 24) as f64
}

/// Why the GEMV refuses an input. The cuBLASLt W4A4 path serves it instead; the label is what
/// telemetry records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4GemvRefusal {
    /// The activation is not on a CUDA device.
    NotCuda,
    /// The activation is on a different CUDA device than the weight.
    DeviceMismatch,
    /// Only `BF16` activations are served.
    Dtype(DType),
    /// The activation has zero rows or more than [`NVFP4_GEMV_MAX_ROWS`].
    Rows(usize),
    /// The activation's last dim is not the weight's `in` features (or the activation is a
    /// scalar).
    Shape {
        /// The weight's input features.
        expected_k: usize,
        /// The activation's last dim (0 for a scalar).
        got_k: usize,
    },
}

impl Nvfp4GemvRefusal {
    /// Stable lower-case label for telemetry.
    pub fn label(&self) -> &'static str {
        match self {
            Self::NotCuda => "not_cuda",
            Self::DeviceMismatch => "device",
            Self::Dtype(_) => "dtype",
            Self::Rows(_) => "rows",
            Self::Shape { .. } => "shape",
        }
    }
}

impl fmt::Display for Nvfp4GemvRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCuda => write!(f, "activation is not on a CUDA device"),
            Self::DeviceMismatch => write!(f, "activation is on another device than the weight"),
            Self::Dtype(d) => write!(f, "activation dtype {d:?} is not served (BF16 only)"),
            Self::Rows(m) => write!(
                f,
                "{m} token rows is outside the GEMV's 1..={NVFP4_GEMV_MAX_ROWS}"
            ),
            Self::Shape { expected_k, got_k } => write!(
                f,
                "activation last dim {got_k} does not match the weight's {expected_k} input \
                 features"
            ),
        }
    }
}

/// The GEMV's failure: a typed refusal (route to cuBLASLt), a cached compile error (the seam's;
/// also route to cuBLASLt), or a candle error from the surrounding ops (propagate).
#[derive(Debug)]
pub enum Nvfp4GemvError {
    /// Input outside the kernel's declared constraints.
    Refused(Nvfp4GemvRefusal),
    /// The kernel source does not compile / load on this device (cached by the seam).
    Compile(KernelCompileError),
    /// A candle / driver error (allocation, contiguity copy, launch).
    Candle(candle_core::Error),
}

impl Nvfp4GemvError {
    /// Stable telemetry label: the refusal's label, the compile error's label, or `candle`.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Refused(r) => r.label(),
            Self::Compile(e) => e.label(),
            Self::Candle(_) => "candle",
        }
    }
}

impl fmt::Display for Nvfp4GemvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(r) => write!(f, "nvfp4 GEMV refused: {r}"),
            Self::Compile(e) => write!(f, "nvfp4 GEMV unavailable: {e}"),
            Self::Candle(e) => write!(f, "nvfp4 GEMV failed: {e}"),
        }
    }
}

impl std::error::Error for Nvfp4GemvError {}

impl From<Nvfp4GemvRefusal> for Nvfp4GemvError {
    fn from(r: Nvfp4GemvRefusal) -> Self {
        Self::Refused(r)
    }
}

impl From<KernelCompileError> for Nvfp4GemvError {
    fn from(e: KernelCompileError) -> Self {
        Self::Compile(e)
    }
}

impl From<candle_core::Error> for Nvfp4GemvError {
    fn from(e: candle_core::Error) -> Self {
        Self::Candle(e)
    }
}

/// The validated geometry of one GEMV launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4GemvPlan {
    /// Token rows (`M`, the product of the activation's leading dims), 1..=8.
    pub rows: usize,
    /// Output features (`N`).
    pub n: usize,
    /// Input features (`K`, logical — before the weight's padding to 32).
    pub k: usize,
}

/// Validate a GEMV of activation `x: [..., k]` against a `[n, k]` NVFP4 weight, without touching
/// a device beyond comparing locations. `weight_device` is the weight's device.
pub fn check_nvfp4_gemv(
    x: &Tensor,
    weight_shape: (usize, usize),
    weight_device: &candle_core::Device,
) -> Result<Nvfp4GemvPlan, Nvfp4GemvRefusal> {
    let plan = check_w4a16(x, weight_shape, weight_device)?;
    if plan.rows > NVFP4_GEMV_MAX_ROWS {
        return Err(Nvfp4GemvRefusal::Rows(plan.rows));
    }
    Ok(plan)
}

fn check_w4a16(
    x: &Tensor,
    weight_shape: (usize, usize),
    weight_device: &candle_core::Device,
) -> Result<Nvfp4GemvPlan, Nvfp4GemvRefusal> {
    if !x.device().is_cuda() {
        return Err(Nvfp4GemvRefusal::NotCuda);
    }
    if !x.device().same_device(weight_device) {
        return Err(Nvfp4GemvRefusal::DeviceMismatch);
    }
    if x.dtype() != DType::BF16 {
        return Err(Nvfp4GemvRefusal::Dtype(x.dtype()));
    }
    let (n, expected_k) = weight_shape;
    let got_k = x.dims().last().copied().unwrap_or(0);
    if x.rank() == 0 || got_k != expected_k {
        return Err(Nvfp4GemvRefusal::Shape { expected_k, got_k });
    }
    let rows = x.elem_count() / got_k.max(1);
    if rows == 0 || w4a16_grid(rows, n).is_none() {
        return Err(Nvfp4GemvRefusal::Rows(rows));
    }
    Ok(Nvfp4GemvPlan {
        rows,
        n,
        k: expected_k,
    })
}

fn w4a16_grid(rows: usize, n: usize) -> Option<[usize; 3]> {
    if rows == 0 || rows > i32::MAX as usize || !n.is_multiple_of(NVFP4_GEMV_ROWS_PER_BLOCK) {
        return None;
    }
    let tiles = rows.div_ceil(NVFP4_GEMV_MAX_ROWS);
    let z = tiles.div_ceil(crate::CUDA_GRID_YZ_MAX);
    let grid = [n / NVFP4_GEMV_ROWS_PER_BLOCK, tiles.div_ceil(z), z];
    crate::cuda_grid_fits(grid).then_some(grid)
}

// The gather writes only out-of-range IDs. Zero denotes success because
// every staged vocabulary is nonempty.
#[cfg(any(feature = "cuda", test))]
fn check_embedding_status(invalid_id: u32, vocab: u32) -> candle_core::Result<()> {
    if invalid_id >= vocab {
        candle_core::bail!("NVFP4 token ID {invalid_id} outside vocabulary of {vocab}");
    }
    Ok(())
}

impl Nvfp4Weight {
    /// Strict W4A16 independent of token count. Each block handles up
    /// to eight BF16 token rows and writes into the one output allocation.
    #[cfg(feature = "cuda")]
    pub fn forward_w4a16(&self, x: &Tensor) -> Result<Tensor, Nvfp4GemvError> {
        let plan = check_w4a16(x, self.shape(), self.device())?;
        cuda_impl::launch(self, x, plan)
    }

    /// Proof-only exact-affine, full-K F32 accumulation control. Storage
    /// remains packed, with at most 256 widened output rows live at once.
    #[cfg(all(feature = "cuda", feature = "model-inference-proof"))]
    pub fn draft_w4a16_f32_control(&self, x: &Tensor) -> Result<Tensor, Nvfp4GemvError> {
        let plan = check_w4a16(x, self.shape(), self.device())?;
        cuda_impl::draft_f32_control(self, x, plan)
    }

    /// Gather U32 token IDs, preserving the leading shape. A raw tensor
    /// carries no range proof. Synchronize one status word per gather so
    /// a bad token fails this call and a subsequent request can retry.
    #[cfg(feature = "cuda")]
    pub fn embedding_bf16(&self, ids: &Tensor) -> Result<Tensor, Nvfp4GemvError> {
        cuda_impl::embedding(self, ids)
    }

    /// `y = x·Wᵀ (+ b)` through the fused decode GEMV: a bf16 activation `[..., in]` with at most
    /// [`NVFP4_GEMV_MAX_ROWS`] rows, unquantized, against the resident packed weight; returns
    /// `[..., out]` bf16. Refuses (typed, before any launch) what [`check_nvfp4_gemv`] refuses.
    #[cfg(feature = "cuda")]
    pub fn forward_gemv(&self, x: &Tensor) -> Result<Tensor, Nvfp4GemvError> {
        let plan = check_nvfp4_gemv(x, self.shape(), self.device())?;
        cuda_impl::launch(self, x, plan)
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use candle_core::cuda_backend::cudarc;
    use candle_core::op::BackpropOp;
    use candle_core::{CudaDevice, CudaStorage, Device, Shape, Storage};
    use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
    use std::collections::HashMap;
    use std::sync::{OnceLock, RwLock};

    use crate::nvfp4::{NVFP4_BLOCK, SF_ATOM_COLS};

    fn drv(e: cudarc::driver::DriverError) -> Nvfp4GemvError {
        Nvfp4GemvError::Candle(candle_core::Error::Cuda(
            format!("nvfp4 GEMV kernel: {e:?}").into(),
        ))
    }

    /// The GEMV entry point for `dev`, resolved once per device ordinal: a launch does one map
    /// lookup, no `cuModuleGetFunction`. Only successes are held here; a compile failure stays
    /// cached in the nvrtc seam and is re-read from there.
    fn function(dev: &CudaDevice) -> Result<CudaFunction, Nvfp4GemvError> {
        static TABLE: OnceLock<RwLock<HashMap<usize, CudaFunction>>> = OnceLock::new();
        let table = TABLE.get_or_init(Default::default);
        let ordinal = dev.cuda_stream().context().ordinal();
        if let Some(f) = table
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&ordinal)
        {
            return Ok(f.clone());
        }
        let f = NVFP4_GEMV_SRC
            .compiled(dev)?
            .function(NVFP4_GEMV_FUNCTION)?;
        Ok(table
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(ordinal)
            .or_insert(f)
            .clone())
    }

    pub(super) fn embedding(weight: &Nvfp4Weight, ids: &Tensor) -> Result<Tensor, Nvfp4GemvError> {
        let Device::Cuda(dev) = weight.device() else {
            return Err(Nvfp4GemvRefusal::NotCuda.into());
        };
        let count = ids.elem_count();
        let (rows, k) = weight.shape();
        if !ids.device().same_device(weight.device())
            || ids.dtype() != DType::U32
            || !crate::cuda_grid_fits([count, 1, 1])
            || weight.bias().is_some()
        {
            return Err(candle_core::Error::Msg(
                "invalid NVFP4 embedding IDs, shape or device".into(),
            )
            .into());
        }
        let func = NVFP4_GEMV_SRC
            .compiled(dev)?
            .function("nvfp4_embedding_bf16")?;
        let staged = weight.staged();
        let mut shape = ids.dims().to_vec();
        shape.push(k);
        let ids = ids.contiguous()?;
        let (storage, layout) = ids.storage_and_layout();
        let Storage::Cuda(buffer) = &*storage else {
            return Err(Nvfp4GemvRefusal::NotCuda.into());
        };
        let start = layout.start_offset();
        let indices = buffer.as_cuda_slice::<u32>()?.slice(start..start + count);
        let mut invalid_id = dev.alloc_zeros::<u32>(1)?;
        let mut output = unsafe { dev.alloc::<half::bf16>(count * k) }?;
        let cfg = LaunchConfig {
            grid_dim: (count as u32, 1, 1),
            block_dim: (NVFP4_GEMV_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (rows, k, cp, gs) = (
            rows as u32,
            k as u32,
            staged.shape_padded().1 as u32,
            staged.global_scale(),
        );
        unsafe {
            dev.cuda_stream()
                .launch_builder(&func)
                .arg(staged.packed_slice())
                .arg(staged.scales_slice())
                .arg(&indices)
                .arg(&mut output)
                .arg(&mut invalid_id)
                .arg(&rows)
                .arg(&k)
                .arg(&cp)
                .arg(&gs)
                .launch(cfg)
        }
        .map_err(drv)?;
        let mut status = [0u32];
        let stream = dev.cuda_stream();
        stream.memcpy_dtoh(&invalid_id, &mut status).map_err(drv)?;
        stream.synchronize().map_err(drv)?;
        check_embedding_status(status[0], rows)?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
            Shape::from(shape),
            BackpropOp::none(),
            false,
        ))
    }

    #[cfg(feature = "model-inference-proof")]
    pub(super) fn draft_f32_control(
        weight: &Nvfp4Weight,
        x: &Tensor,
        plan: Nvfp4GemvPlan,
    ) -> Result<Tensor, Nvfp4GemvError> {
        use candle_core::DType;
        if plan.rows > 2047 || plan.k > 33280 || plan.n > 19968 || weight.bias().is_some() {
            return Err(Nvfp4GemvError::Candle(candle_core::Error::Msg(
                "outside the bounded Glimmer draft control".into(),
            )));
        }
        let Device::Cuda(dev) = weight.device() else {
            return Err(Nvfp4GemvRefusal::NotCuda.into());
        };
        let staged = weight.staged();
        let (_, cp) = staged.shape_padded();
        let atoms = (cp / NVFP4_BLOCK).div_ceil(SF_ATOM_COLS);
        let func = NVFP4_GEMV_SRC
            .compiled(dev)?
            .function("modelopt_nvfp4_draft_decode_tile_f32")?;
        let stream = dev.cuda_stream();
        let flat = x.reshape((plan.rows, plan.k))?.to_dtype(DType::F32)?;
        let out = Tensor::zeros((plan.rows, plan.n), DType::BF16, x.device())?;
        for start in (0..plan.n).step_by(256) {
            let rows = (plan.n - start).min(256);
            let count = rows * plan.k;
            let cfg = LaunchConfig {
                grid_dim: (count.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut decoded = unsafe { dev.alloc::<f32>(count) }?;
            {
                let (start, rows, k, cp, atoms) = (
                    start as u32,
                    rows as u32,
                    plan.k as u32,
                    cp as u32,
                    atoms as u32,
                );
                let mut b = stream.launch_builder(&func);
                b.arg(staged.packed_slice())
                    .arg(staged.scales_slice())
                    .arg(&mut decoded)
                    .arg(&start)
                    .arg(&rows)
                    .arg(&k)
                    .arg(&cp)
                    .arg(&atoms);
                unsafe { b.launch(cfg) }.map_err(drv)?;
            }
            let decoded = Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(decoded, dev.clone())),
                Shape::from((rows, plan.k)),
                BackpropOp::none(),
                false,
            );
            let dot = flat.matmul(&decoded.t()?)?;
            let rounded = (dot * f64::from(staged.global_scale()))?.to_dtype(DType::BF16)?;
            out.slice_set(&rounded, 1, start)?;
        }
        let mut shape = x.dims().to_vec();
        *shape.last_mut().expect("checked width") = plan.n;
        Ok(out.reshape(shape)?)
    }

    pub(super) fn launch(
        weight: &Nvfp4Weight,
        x: &Tensor,
        plan: Nvfp4GemvPlan,
    ) -> Result<Tensor, Nvfp4GemvError> {
        let Device::Cuda(dev) = weight.device() else {
            return Err(Nvfp4GemvRefusal::NotCuda.into());
        };
        let func = function(dev)?;

        let staged = weight.staged();
        let (_, cols_padded) = staged.shape_padded();
        let n_blocks = cols_padded / NVFP4_BLOCK;
        let num_k_atoms = n_blocks.div_ceil(SF_ATOM_COLS);

        // The kernel reads x as a dense [rows, k] bf16 matrix; 16-byte vector loads need K % 8 == 0
        // and a start offset on a 16-byte boundary (a narrowed view may not be). Realign such a
        // view into a fresh tensor: `Tensor::copy` keeps the view's storage and offset.
        let x2 = x.reshape((plan.rows, plan.k))?.contiguous()?;
        let x2 = if x2.layout().start_offset() % 8 != 0 {
            x2.force_contiguous()?
        } else {
            x2
        };
        let vec_x = i32::from(plan.k.is_multiple_of(8));

        let mut y = unsafe { dev.alloc::<half::bf16>(plan.rows * plan.n) }?;
        // `Nvfp4Weight::quantize` refuses N % 16 != 0, so the 16-row tiles cover N exactly.
        let [gx, gy, gz] = w4a16_grid(plan.rows, plan.n).expect("validated W4A16 grid");
        let cfg = LaunchConfig {
            grid_dim: (gx as u32, gy as u32, gz as u32),
            block_dim: (NVFP4_GEMV_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let m_rows = plan.rows as i32;
        let n_rows = plan.n as i32;
        let k = plan.k as i32;
        let cp = cols_padded as i32;
        let nka = num_k_atoms as i32;
        let gs = staged.global_scale();
        let stream = dev.cuda_stream();
        {
            let (xs, xl) = x2.storage_and_layout();
            let xs = match &*xs {
                Storage::Cuda(c) => c.as_cuda_slice::<half::bf16>()?.slice(xl.start_offset()..),
                _ => return Err(Nvfp4GemvRefusal::NotCuda.into()),
            };
            let mut b = stream.launch_builder(&func);
            b.arg(staged.packed_slice())
                .arg(staged.scales_slice())
                .arg(&xs)
                .arg(&mut y)
                .arg(&n_rows)
                .arg(&k)
                .arg(&cp)
                .arg(&nka)
                .arg(&gs)
                .arg(&vec_x)
                .arg(&m_rows);
            unsafe { b.launch(cfg) }.map_err(drv)?;
        }

        let mut out_dims = x.dims().to_vec();
        *out_dims.last_mut().expect("rank checked") = plan.n;
        let y = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(y, dev.clone())),
            Shape::from((plan.rows, plan.n)),
            BackpropOp::none(),
            false,
        )
        .reshape(out_dims)?;
        Ok(match weight.bias() {
            Some(b) => y.broadcast_add(&b.to_dtype(DType::BF16)?)?,
            None => y,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn embedding_status_rejects_out_of_vocabulary_ids_without_sticky_errors() {
        for id in [202048, u32::MAX] {
            let err = check_embedding_status(id, 202048).unwrap_err();
            assert!(err.to_string().contains(&format!("token ID {id}")));
            check_embedding_status(0, 202048).unwrap();
        }
        assert!(check_embedding_status(0, 0).is_err());
    }

    #[test]
    fn modelopt_w4a16_tiles_all_token_regimes() {
        for rows in [1, 8, 9, 17, 154, 2048, 4097, 524280, 524281, 1_048_576] {
            let [x, y, z] = w4a16_grid(rows, 202048).unwrap();
            assert_eq!(x * 16, 202048);
            assert!(crate::cuda_grid_fits([x, y, z]));
            assert!(y * z * 8 >= rows && (y - 1) * z * 8 < rows);
        }
        assert!(w4a16_grid(0, 256).is_none());
        assert!(w4a16_grid(1, 17).is_none());
        assert!(w4a16_grid(i32::MAX as usize + 1, 16).is_none());
    }

    #[test]
    fn checks_declare_their_constraints_on_any_lane() {
        // CPU activations are refused first, whatever else is wrong with them.
        let x = Tensor::zeros((1, 64), DType::BF16, &Device::Cpu).unwrap();
        assert_eq!(
            check_nvfp4_gemv(&x, (16, 64), &Device::Cpu),
            Err(Nvfp4GemvRefusal::NotCuda)
        );
        assert_eq!(Nvfp4GemvRefusal::NotCuda.label(), "not_cuda");
        assert_eq!(Nvfp4GemvRefusal::DeviceMismatch.label(), "device");
        assert_eq!(Nvfp4GemvRefusal::Dtype(DType::F32).label(), "dtype");
        assert_eq!(Nvfp4GemvRefusal::Rows(9).label(), "rows");
        assert_eq!(
            Nvfp4GemvRefusal::Shape {
                expected_k: 64,
                got_k: 32
            }
            .label(),
            "shape"
        );
        let msg = Nvfp4GemvRefusal::Rows(9).to_string();
        assert!(msg.contains("1..=8"), "{msg}");
    }

    #[test]
    fn the_source_declares_the_entry_point_and_its_true_floor() {
        assert!(NVFP4_GEMV_SRC.src.contains(&format!(
            "__global__ void __launch_bounds__(MMA_THREADS) {NVFP4_GEMV_FUNCTION}("
        )));
        assert!(NVFP4_GEMV_SRC.src.contains("#define MMA_WARPS 8"));
        assert_eq!(NVFP4_GEMV_THREADS, 8 * 32);
        // mma.sync bf16 + fma.rn.bf16x2 are sm_80; nothing newer is used.
        assert_eq!(NVFP4_GEMV_SRC.cc_floor, (8, 0));
        assert!(NVFP4_GEMV_SRC
            .src
            .contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
    }

    #[test]
    fn declared_abs_bound_grows_with_k_and_the_reference() {
        let small = gemv_abs_bound(1.0, 10.0, 128);
        let tall = gemv_abs_bound(1.0, 10.0, 17_408);
        assert!(tall > small);
        assert!((gemv_abs_bound(128.0, 0.0, 1) - 1.0).abs() < 1e-12);
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use crate::nvfp4_linear::Nvfp4Context;
    use candle_core::Device;

    /// A CUDA device that meets the NVFP4 floor, or `None` (the GPU tests then skip loudly).
    fn nvfp4_device() -> Option<(Device, Nvfp4Context)> {
        let device = Device::new_cuda(0).ok()?;
        let ctx = Nvfp4Context::require(&device).ok()?;
        Some((device, ctx))
    }

    fn ramp(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn bf16(dims: &[usize], seed: u64, scale: f32, dev: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        Tensor::from_vec(ramp(n, seed, scale), dims, dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    }

    /// The declared parity check: `got` (the GEMV's `[m, n]` output) against the f64
    /// dequantize-then-matmul reference over the weight read back through the codec: every
    /// element within [`gemv_abs_bound`] and the relative RMS within [`GEMV_REL_RMS_TOL`].
    fn assert_matches_dequant_reference(what: &str, w: &Nvfp4Weight, x: &Tensor, got: &Tensor) {
        let (n, k) = w.shape();
        let w_deq = w
            .to_host()
            .unwrap()
            .dequantize()
            .unwrap()
            .narrow(1, 0, k)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap();
        let m = x.elem_count() / k;
        let xh = x
            .reshape((m, k))
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap();
        let reference = xh.matmul(&w_deq.t().unwrap()).unwrap();
        let abs_dot = xh
            .abs()
            .unwrap()
            .matmul(&w_deq.abs().unwrap().t().unwrap())
            .unwrap();
        let reference = reference.flatten_all().unwrap().to_vec1::<f64>().unwrap();
        let abs_dot = abs_dot.flatten_all().unwrap().to_vec1::<f64>().unwrap();
        let got = got
            .reshape((m, n))
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f64>()
            .unwrap();
        let (mut num, mut den) = (0f64, 0f64);
        for i in 0..got.len() {
            let err = (got[i] - reference[i]).abs();
            num += err * err;
            den += reference[i] * reference[i];
            let bound = gemv_abs_bound(reference[i], abs_dot[i], k);
            assert!(
                err <= bound,
                "{what}: element {i} (m={}, n={}) |{} - {}| = {err} > {bound}",
                i / n,
                i % n,
                got[i],
                reference[i]
            );
        }
        let rel = (num / den.max(1e-300)).sqrt();
        assert!(rel <= GEMV_REL_RMS_TOL, "{what}: rel-RMS {rel}");
    }

    /// Every row count 1..=8 on shapes that exercise the layout's
    /// edges: K not a multiple of the 16-block (17, 1000, 2049), K padded to 32 but not to the
    /// 64-column unit (80 → 96), K not a multiple of 8 (the element-wise activation path), more
    /// than one 128-row scale atom (272 rows) and more than one 4-block atom column.
    #[test]
    fn gemv_matches_the_dequant_reference_on_edge_shapes() {
        let Some((device, ctx)) = nvfp4_device() else {
            crate::skip_without_sm120("no sm_120 CUDA device");
            return;
        };
        for (n, k) in [(16, 17), (96, 80), (32, 1000), (48, 2049), (272, 512)] {
            let w = Nvfp4Weight::quantize(
                &bf16(&[n, k], 0x9e37 + (n * k) as u64, 0.5, &device),
                None,
                &ctx,
            )
            .unwrap();
            for m in 1..=NVFP4_GEMV_MAX_ROWS {
                let x = bf16(&[m, k], 0xacdc + m as u64, 2.0, &device);
                let y = w.forward_gemv(&x).unwrap();
                assert_eq!(y.dims(), &[m, n]);
                assert_eq!(y.dtype(), DType::BF16);
                assert_matches_dequant_reference(&format!("[{n},{k}] m={m}"), &w, &x, &y);
            }
        }
    }

    /// Rank-3 input, a strided (narrowed, offset) activation view and a bias.
    #[test]
    fn gemv_serves_rank3_views_and_bias() {
        let Some((device, ctx)) = nvfp4_device() else {
            crate::skip_without_sm120("no sm_120 CUDA device");
            return;
        };
        let (n, k) = (64, 256);
        let bias = bf16(&[n], 7, 1.0, &device);
        let w = Nvfp4Weight::quantize(&bf16(&[n, k], 3, 0.5, &device), Some(bias.clone()), &ctx)
            .unwrap();
        let wide = bf16(&[1, 5, k + 8], 11, 1.0, &device);
        let x = wide.narrow(1, 2, 3).unwrap().narrow(2, 3, k).unwrap(); // [1, 3, k], strided
        let y = w.forward_gemv(&x).unwrap();
        assert_eq!(y.dims(), &[1, 3, n]);
        // The bias is added in bf16 after the GEMV's own rounding; compare the GEMV part in f32.
        let y_nobias = y
            .to_dtype(DType::F32)
            .unwrap()
            .broadcast_sub(&bias.to_dtype(DType::F32).unwrap())
            .unwrap()
            .reshape((3, n))
            .unwrap();
        let unbiased = Nvfp4Weight::quantize(&bf16(&[n, k], 3, 0.5, &device), None, &ctx).unwrap();
        let direct = unbiased.forward_gemv(&x).unwrap().reshape((3, n)).unwrap();
        let diff = (y_nobias - direct.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff <= 0.05, "bias applied: {diff}");
        assert_matches_dequant_reference(
            "rank-3 strided",
            &unbiased,
            &x.contiguous().unwrap(),
            &direct,
        );
    }

    /// A contiguous activation view whose start is off the 16-byte boundary the vector loads need
    /// (a row narrow at an odd element offset) is realigned before the launch, and reads its own
    /// rows (sc-24140 review: `Tensor::copy` keeps a view's storage and offset, so it cannot
    /// realign one).
    #[test]
    fn gemv_realigns_a_contiguous_view_off_the_vector_boundary() {
        let Some((device, ctx)) = nvfp4_device() else {
            crate::skip_without_sm120("no sm_120 CUDA device");
            return;
        };
        let (n, k) = (64, 256);
        let w = Nvfp4Weight::quantize(&bf16(&[n, k], 3, 0.5, &device), None, &ctx).unwrap();
        let flat = bf16(&[1 + 3 * k], 13, 1.0, &device);
        let x = flat.narrow(0, 1, 3 * k).unwrap().reshape((3, k)).unwrap();
        assert!(x.is_contiguous() && !x.layout().start_offset().is_multiple_of(8));
        let y = w.forward_gemv(&x).unwrap();
        let compact = x.force_contiguous().unwrap();
        assert_eq!(compact.layout().start_offset(), 0);
        assert_matches_dequant_reference("offset view", &w, &compact, &y);
    }

    /// Unsupported inputs are refused, typed, before any launch; the cuBLASLt path serves them.
    #[test]
    fn refusals_are_typed() {
        let Some((device, ctx)) = nvfp4_device() else {
            crate::skip_without_sm120("no sm_120 CUDA device");
            return;
        };
        let w = Nvfp4Weight::quantize(&bf16(&[32, 64], 5, 0.5, &device), None, &ctx).unwrap();
        let refusal = |x: &Tensor| match w.forward_gemv(x) {
            Err(Nvfp4GemvError::Refused(r)) => r,
            Err(other) => panic!("expected a refusal, got {other}"),
            Ok(_) => panic!("expected a refusal"),
        };
        let f32x = bf16(&[1, 64], 1, 1.0, &device)
            .to_dtype(DType::F32)
            .unwrap();
        assert_eq!(refusal(&f32x), Nvfp4GemvRefusal::Dtype(DType::F32));
        assert_eq!(
            refusal(&bf16(&[9, 64], 1, 1.0, &device)),
            Nvfp4GemvRefusal::Rows(9)
        );
        assert_eq!(
            refusal(&bf16(&[2, 5, 64], 1, 1.0, &device)),
            Nvfp4GemvRefusal::Rows(10)
        );
        assert_eq!(
            refusal(&bf16(&[1, 48], 1, 1.0, &device)),
            Nvfp4GemvRefusal::Shape {
                expected_k: 64,
                got_k: 48
            }
        );
        assert_eq!(
            refusal(&bf16(&[1, 64], 1, 1.0, &Device::Cpu)),
            Nvfp4GemvRefusal::NotCuda
        );
        assert_eq!(
            w.forward(&bf16(&[9, 64], 1, 1.0, &device)).unwrap().dims(),
            &[9, 32]
        );
    }

    /// The GEMV compiles through the shared nvrtc seam: once per device, the module shared by
    /// every later launch and every weight, each (rows, rows-per-warp) entry point present.
    #[test]
    fn gemv_compiles_once_through_the_seam() {
        let Some((device, ctx)) = nvfp4_device() else {
            crate::skip_without_sm120("no sm_120 CUDA device");
            return;
        };
        let Device::Cuda(dev) = &device else {
            unreachable!()
        };
        let a = Nvfp4Weight::quantize(&bf16(&[16, 32], 1, 0.5, &device), None, &ctx).unwrap();
        let b = Nvfp4Weight::quantize(&bf16(&[32, 64], 2, 0.5, &device), None, &ctx).unwrap();
        a.forward_gemv(&bf16(&[1, 32], 3, 1.0, &device)).unwrap();
        let attempts = NVFP4_GEMV_SRC.compile_attempts(dev);
        assert_eq!(attempts, 1, "compiled exactly once for this device");
        b.forward_gemv(&bf16(&[4, 64], 4, 1.0, &device)).unwrap();
        a.forward_gemv(&bf16(&[8, 32], 5, 1.0, &device)).unwrap();
        assert_eq!(NVFP4_GEMV_SRC.compile_attempts(dev), attempts);
        let module = NVFP4_GEMV_SRC
            .cached(dev)
            .expect("outcome cached")
            .expect("compiled");
        assert_eq!(module.name(), NVFP4_GEMV_SRC.name);
        module.function(NVFP4_GEMV_FUNCTION).expect("entry point");
    }

    /// The fused path is more accurate than W4A4 (the activation is not quantized): against the
    /// exact dense product it is closer than the cuBLASLt path on the same weight.
    #[test]
    fn gemv_is_closer_to_the_dense_product_than_w4a4() {
        let Some((device, ctx)) = nvfp4_device() else {
            crate::skip_without_sm120("no sm_120 CUDA device");
            return;
        };
        let (n, k) = (256, 1024);
        let dense = bf16(&[n, k], 21, 0.5, &device);
        let w = Nvfp4Weight::quantize(&dense, None, &ctx).unwrap();
        let x = bf16(&[1, k], 22, 1.0, &device);
        let exact = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&dense.to_dtype(DType::F32).unwrap().t().unwrap())
            .unwrap();
        let err = |y: Tensor| -> f32 {
            let d = (y.to_dtype(DType::F32).unwrap() - &exact).unwrap();
            let num = d
                .sqr()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let den = exact
                .sqr()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            (num / den).sqrt()
        };
        let gemv = err(w.forward_gemv(&x).unwrap());
        let w4a4 = err(w.forward(&x).unwrap());
        assert!(gemv < w4a4, "gemv rel {gemv} vs w4a4 rel {w4a4}");
    }
}
