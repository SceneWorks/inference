//! The fused **int8-weight GEMM**: row-quantized int8 activations times a plain int8 weight on the
//! int8 tensor cores, with the row and channel dequantization, the bias and the rounding to the
//! output dtype folded into the same launch (`int8_gemm.cu`, after comfy-kitchen's
//! `cutlass_gemm_int8.cu`).
//!
//! The reference is a cuBLASLt INT8 IGEMM ([`crate::cublaslt`]) followed by the Kitchen epilogue.
//! Integer accumulation is exact and the epilogue repeats the same unfused F32 operations, so the
//! output is **bit-identical**; what it saves is writing and re-reading an `[M, N]` int32
//! intermediate, twice the size of the 16-bit result.

use crate::nvrtc::KernelSource;
use crate::w4a8_gemm::{W4A8GemmRefusal, W4A8_GEMM_COMPUTE_CAP_FLOOR};
use candle_core::DType;

/// Output rows (`M`) per thread block.
pub const INT8_GEMM_TILE_M: usize = 128;
/// Output columns (`N`) per thread block.
pub const INT8_GEMM_TILE_N: usize = 256;
/// Contraction step; `K` must be a multiple.
pub const INT8_GEMM_TILE_K: usize = 64;
/// Threads per block.
pub const INT8_GEMM_THREADS: u32 = 256;
/// Shared memory per block: three K stages of `TILE_M + TILE_N` rows padded to 80 bytes.
pub const INT8_GEMM_SHARED_BYTES: u32 = 3 * (INT8_GEMM_TILE_M + INT8_GEMM_TILE_N) as u32 * 80;
/// Largest contraction width whose int32 accumulation is exact with codes of `-128`:
/// `K · 128 · 128 < 2³¹`.
pub const INT8_GEMM_MAX_K: usize = 131_071;
/// The entry point.
pub const INT8_GEMM_FUNCTION: &str = "int8_weight_gemm";

/// The kernel source, after the shared INT8 device primitives (`int8_attention_common.cuh`).
pub const INT8_GEMM_SRC: KernelSource = KernelSource {
    name: "int8_weight_gemm_v1",
    src: concat!(
        include_str!("int8_attention_common.cuh"),
        include_str!("int8_gemm.cu")
    ),
    cc_floor: W4A8_GEMM_COMPUTE_CAP_FLOOR,
};

/// The validated launch geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int8GemmPlan {
    /// `(ceil(N / TILE_N), ceil(M / TILE_M))`.
    pub grid: (u32, u32),
    /// 0 = F32, 1 = BF16, 2 = F16 (the kernel's `out_dtype`).
    pub out_code: i32,
}

/// Pure (CPU-testable) admission of `[m, k] x [n, k]ᵀ -> [m, n]` in `out` on a device of compute
/// capability `cap`.
pub fn check_int8_gemm(
    cap: (i32, i32),
    m: usize,
    n: usize,
    k: usize,
    out: DType,
) -> Result<Int8GemmPlan, W4A8GemmRefusal> {
    if cap < W4A8_GEMM_COMPUTE_CAP_FLOOR {
        return Err(W4A8GemmRefusal::ComputeFloor { found: cap });
    }
    let out_code = match out {
        DType::F32 => 0,
        DType::BF16 => 1,
        DType::F16 => 2,
        other => return Err(W4A8GemmRefusal::Dtype(other)),
    };
    if m == 0 || n == 0 || k == 0 {
        return Err(W4A8GemmRefusal::Empty);
    }
    if !k.is_multiple_of(INT8_GEMM_TILE_K) {
        return Err(W4A8GemmRefusal::KTile { k });
    }
    if k > INT8_GEMM_MAX_K {
        return Err(W4A8GemmRefusal::KOverflow { k });
    }
    let max = i32::MAX as usize;
    let (grid_x, grid_y) = (n.div_ceil(INT8_GEMM_TILE_N), m.div_ceil(INT8_GEMM_TILE_M));
    if m > max || n > max || !crate::nvrtc::cuda_grid_fits([grid_x, grid_y, 1]) {
        return Err(W4A8GemmRefusal::TooLarge);
    }
    Ok(Int8GemmPlan {
        grid: (grid_x as u32, grid_y as u32),
        out_code,
    })
}

/// Operands of one launch, all resident and contiguous on one CUDA device.
#[cfg(feature = "cuda")]
pub struct Int8GemmOperands<'a> {
    /// `U8` int8 activation codes, `m · k` bytes (`[m, k]` or flat).
    pub qx: &'a candle_core::Tensor,
    /// `F32`, `m` activation row scales.
    pub xs: &'a candle_core::Tensor,
    /// `U8` int8 weight codes, `n · k` bytes (`[n, k]` or flat).
    pub weight: &'a candle_core::Tensor,
    /// `(n, k)`.
    pub weight_dims: (usize, usize),
    /// `F32`, `n` per-output-channel scales.
    pub s_channel: &'a candle_core::Tensor,
    /// `F32`, `n` bias values.
    pub bias: Option<&'a candle_core::Tensor>,
}

#[cfg(feature = "cuda")]
pub use cuda_impl::int8_gemm;

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use crate::dit_elementwise::{launch_output, operand_address};
    use crate::nvrtc::KernelCompileError;
    use crate::w4a8_gemm::{check_w4a8_gemm_alignment, device_cap, operand_shape, W4A8GemmError};
    use candle_core::cuda_backend::cudarc::driver::{
        sys::CUfunction_attribute_enum, CudaFunction, LaunchConfig, PushKernelArg,
    };
    use candle_core::{CudaDevice, Device, Tensor};
    use std::collections::HashMap;
    use std::sync::{OnceLock, RwLock};

    /// One device's entry point, resolved once; a compile failure stays cached in the seam.
    fn function(dev: &CudaDevice) -> Result<&'static CudaFunction, W4A8GemmError> {
        static TABLE: OnceLock<RwLock<HashMap<usize, &'static CudaFunction>>> = OnceLock::new();
        let table = TABLE.get_or_init(Default::default);
        let key = dev.cuda_stream().context().ordinal();
        if let Some(f) = table.read().unwrap_or_else(|p| p.into_inner()).get(&key) {
            return Ok(f);
        }
        let f = INT8_GEMM_SRC.compiled(dev)?.function(INT8_GEMM_FUNCTION)?;
        // A block may use more than 48 KiB of dynamic shared memory only once its function says so.
        f.set_attribute(
            CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            INT8_GEMM_SHARED_BYTES as i32,
        )
        .map_err(|e| KernelCompileError::Load {
            name: INT8_GEMM_SRC.name,
            message: format!("{e:?}"),
        })?;
        let mut table = table.write().unwrap_or_else(|p| p.into_inner());
        Ok(*table.entry(key).or_insert_with(|| Box::leak(Box::new(f))))
    }

    /// `((qx · weightᵀ) as f32 * xs[m]) * s_channel[n] [+ bias[n]]`, rounded once to `out_dtype`;
    /// returns `[m, n]`. The activation and weight codes must start 16-byte aligned
    /// ([`W4A8GemmRefusal::Misaligned`] otherwise).
    pub fn int8_gemm(
        ops: &Int8GemmOperands<'_>,
        out_dtype: DType,
    ) -> Result<Tensor, W4A8GemmError> {
        let Device::Cuda(dev) = ops.qx.device() else {
            return Err(W4A8GemmRefusal::Operands.into());
        };
        let (n, k) = ops.weight_dims;
        if k == 0 || !ops.qx.elem_count().is_multiple_of(k) {
            return Err(W4A8GemmRefusal::Operands.into());
        }
        let m = ops.qx.elem_count() / k;
        let plan = check_int8_gemm(device_cap(dev)?, m, n, k, out_dtype)?;
        if [ops.xs, ops.weight, ops.s_channel]
            .into_iter()
            .chain(ops.bias)
            .any(|t| !t.device().same_device(ops.qx.device()))
        {
            return Err(W4A8GemmRefusal::Operands.into());
        }
        operand_shape(ops.qx, DType::U8, m * k)?;
        operand_shape(ops.xs, DType::F32, m)?;
        operand_shape(ops.weight, DType::U8, n * k)?;
        operand_shape(ops.s_channel, DType::F32, n)?;
        if let Some(b) = ops.bias {
            operand_shape(b, DType::F32, n)?;
        }
        let func = function(dev)?;
        let stream = dev.cuda_stream();
        let qx = operand_address(ops.qx, &stream)?;
        let weight = operand_address(ops.weight, &stream)?;
        check_w4a8_gemm_alignment(qx, weight)?;
        let xs = operand_address(ops.xs, &stream)?;
        let sw = operand_address(ops.s_channel, &stream)?;
        let has_bias = i32::from(ops.bias.is_some());
        // Without a bias the pointer is never read.
        let bias = match ops.bias {
            Some(b) => operand_address(b, &stream)?,
            None => sw,
        };
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        let cfg = LaunchConfig {
            grid_dim: (plan.grid.0, plan.grid.1, 1),
            block_dim: (INT8_GEMM_THREADS, 1, 1),
            shared_mem_bytes: INT8_GEMM_SHARED_BYTES,
        };
        Ok(launch_output(dev, (m, n).into(), out_dtype, |out| {
            let mut b = stream.launch_builder(func);
            b.arg(&qx).arg(&xs).arg(&weight).arg(&sw).arg(&bias);
            b.arg(&out).arg(&mi).arg(&ni).arg(&ki);
            b.arg(&has_bias).arg(&plan.out_code);
            // SAFETY: the argument list matches the kernel; the checked operands outlive the
            // launch, which the device stream orders before any later free.
            unsafe { b.launch(cfg) }
                .map(drop)
                .map_err(|e| candle_core::Error::Cuda(format!("int8 weight GEMM: {e:?}").into()))
        })?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_admits_convrot_projections_and_refuses_with_typed_reasons() {
        use W4A8GemmRefusal as R;
        let c = (12, 0);
        let p = check_int8_gemm((8, 0), 16_202, 16_384, 3_072, DType::BF16).unwrap();
        assert_eq!((p.grid, p.out_code), ((64, 127), 1));
        // Partial edge tiles are served (bounds-guarded in the kernel).
        let p = check_int8_gemm(c, 17, 300, 64, DType::F32).unwrap();
        assert_eq!((p.grid, p.out_code), ((2, 1), 0));
        let refused = |cap, m, n, k, d| check_int8_gemm(cap, m, n, k, d).unwrap_err();
        assert_eq!(
            refused((7, 5), 1, 1, 64, DType::F32),
            R::ComputeFloor { found: (7, 5) }
        );
        assert_eq!(refused(c, 0, 1, 64, DType::F32), R::Empty);
        assert_eq!(refused(c, 1, 1, 96, DType::F32), R::KTile { k: 96 });
        assert_eq!(
            refused(c, 1, 1, 131_072, DType::F32),
            R::KOverflow { k: 131_072 }
        );
        assert_eq!(refused(c, 1, 1, 64, DType::U8), R::Dtype(DType::U8));
        assert_eq!(refused(c, 128 * 65_536, 1, 64, DType::F32), R::TooLarge);
    }

    /// The tile constants the host plans with are the kernel's.
    #[test]
    fn source_constants_match_the_plan() {
        let src = INT8_GEMM_SRC.src;
        assert!(!src.contains("#include"), "nvrtc sources take no headers");
        for (name, value) in [
            ("I8G_BM", INT8_GEMM_TILE_M),
            ("I8G_BN", INT8_GEMM_TILE_N),
            ("I8G_BK", INT8_GEMM_TILE_K),
            ("I8G_THREADS", INT8_GEMM_THREADS as usize),
        ] {
            assert!(
                src.contains(&format!(
                    "#define {name} {value}
"
                )),
                "{name}"
            );
        }
        assert_eq!(INT8_GEMM_SHARED_BYTES, 3 * 384 * 80);
    }
}
