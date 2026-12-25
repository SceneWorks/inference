//! Deterministic CUDA RMS for the pinned Glimmer text widths. Match the
//! full-schema independent FP32 row reduction (four contiguous accumulators
//! per lane) without tying native row arithmetic to prefill/decode batch size.
//! The independent framework can choose other reduction trees for shorter
//! output counts, such as a final predictor-only RMS. The fixed row order is
//! mathematically the same reduction on those calls, not a claim of byte
//! equivalence to every reference layout.

use candle_core::{DType, Device, Result, Tensor};
use core_llm::glimmer::{HEAD_DIM, HIDDEN_SIZE};

pub const GLIMMER_RMS_SRC: crate::KernelSource = crate::KernelSource {
    name: "candle_quant_kernels_glimmer_text_rms",
    #[cfg(not(feature = "model-inference-proof"))]
    src: include_str!("glimmer_rms.cu"),
    #[cfg(feature = "model-inference-proof")]
    src: concat!(
        include_str!("glimmer_rms.cu"),
        include_str!("glimmer_rms_diagnostic.cu")
    ),
    cc_floor: (8, 0),
};

#[cfg(any(test, feature = "cuda"))]
const THREADS: usize = 128;
const ROWS_PER_BLOCK: usize = 4;

/// Only the pinned vectorized row geometries are served. Tiny/nonvector
/// Glimmer configurations keep the existing generic RMS implementation.
pub fn supports(width: usize, dtype: DType) -> bool {
    matches!(width, HIDDEN_SIZE | HEAD_DIM) && matches!(dtype, DType::BF16 | DType::F32)
}

#[derive(Debug, PartialEq)]
#[cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]
struct Plan {
    rows: u32,
    width: u32,
    count: usize,
    blocks: u32,
    mean_factor: f32,
    eps: f32,
}

fn plan(
    dims: &[usize],
    weight_dims: &[usize],
    dtype: DType,
    weight_dtype: DType,
    eps: f64,
) -> Result<Plan> {
    let Some((&width, rows_dims)) = dims.split_last() else {
        candle_core::bail!("expected a Glimmer text RMS row")
    };
    if !supports(width, dtype) || weight_dims != [width] || weight_dtype != DType::F32 {
        candle_core::bail!("unsupported Glimmer text RMS width, dtype or weight")
    }
    let rows = rows_dims
        .iter()
        .try_fold(1usize, |rows, dim| rows.checked_mul(*dim))
        .filter(|rows| *rows > 0 && u32::try_from(*rows).is_ok())
        .ok_or_else(|| candle_core::Error::Msg("invalid Glimmer text RMS rows".into()))?;
    let count = rows
        .checked_mul(width)
        .ok_or_else(|| candle_core::Error::Msg("Glimmer text RMS shape overflow".into()))?;
    let blocks = rows.div_ceil(ROWS_PER_BLOCK);
    if !crate::cuda_grid_fits([blocks, 1, 1])
        || !eps.is_finite()
        || eps < 0.
        || !(eps as f32).is_finite()
    {
        candle_core::bail!("invalid Glimmer text RMS grid or epsilon")
    }
    Ok(Plan {
        rows: rows as u32,
        width: width as u32,
        count,
        blocks: blocks as u32,
        mean_factor: 1f32 / width as f32,
        eps: eps as f32,
    })
}

/// Resolve every entry point on the admitted CUDA device before
/// reading weights. The fixed-width native path never falls back on failure.
pub fn require(device: &Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::functions(dev).map(|_| ());
    }
    let _ = device;
    candle_core::bail!("Glimmer text RMS requires native CUDA")
}

/// Apply the exact Glimmer text reduction to a logical row, with FP32 weight
/// and a single final narrowing to the input dtype.
pub fn normalize(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let p = plan(x.dims(), weight.dims(), x.dtype(), weight.dtype(), eps)?;
    if !x.device().same_device(weight.device()) {
        candle_core::bail!("Glimmer text RMS operands must share a device")
    }
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = x.device() {
        return cuda::normalize(dev, &p, x, weight);
    }
    let _ = p;
    candle_core::bail!("Glimmer text RMS requires native CUDA")
}

#[derive(Debug, PartialEq)]
#[cfg_attr(not(any(test, feature = "cuda")), allow(dead_code))]
struct QkPlan {
    row: Plan,
    heads: u32,
    /// The tokens that the rotary tables describe, or one without tables.
    tokens: u32,
}

/// Whether [`normalize_qk`] serves this head width and dtype.
pub fn supports_qk(width: usize, dtype: DType) -> bool {
    width == HEAD_DIM && dtype == DType::BF16
}

fn plan_qk(x: &[usize], dtype: DType, tables: Option<[&Tensor; 2]>, eps: f64) -> Result<QkPlan> {
    let &[batch, tokens, heads, width] = x else {
        candle_core::bail!("expected Glimmer heads [batch, tokens, heads, width], got {x:?}")
    };
    if !supports_qk(width, dtype) {
        candle_core::bail!("unsupported Glimmer head width {width} or dtype {dtype:?}")
    }
    let row = plan(x, &[width], dtype, DType::F32, eps)?;
    let mut described = 1;
    if let Some(tables) = tables {
        for table in tables {
            let fits = |sequences| table.dims() == [sequences, tokens, width];
            if table.dtype() != DType::F32 || !(fits(1) || fits(batch)) {
                candle_core::bail!("rotary table {:?} does not fit heads {x:?}", table.shape())
            }
        }
        if tables[0].dims() != tables[1].dims() {
            candle_core::bail!("the rotary tables differ in shape")
        }
        described = tables[0].dims()[0] * tokens;
    }
    // Both are at most the number of rows, which fits.
    Ok(QkPlan {
        row,
        heads: heads as u32,
        tokens: described as u32,
    })
}

/// Normalize the BF16 heads `x` `[batch, tokens, heads, 128]` under a unit weight, multiply them
/// by `scale` and rotate them by the FP32 tables `(cos, sin)` `[1 or batch, tokens, 128]`, in one
/// launch. The bits are those of [`normalize`], an FP32 affine and an FP32 rotation in a row, each
/// of which narrows its result to BF16.
pub fn normalize_qk(
    x: &Tensor,
    scale: Option<f64>,
    tables: Option<(&Tensor, &Tensor)>,
    eps: f64,
) -> Result<Tensor> {
    let tables = tables.map(|(cos, sin)| [cos, sin]);
    let p = plan_qk(x.dims(), x.dtype(), tables, eps)?;
    if !tables
        .iter()
        .flatten()
        .all(|t| t.device().same_device(x.device()))
    {
        candle_core::bail!("Glimmer heads and rotary tables must share a device")
    }
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = x.device() {
        return cuda::normalize_qk(dev, &p, x, scale.map(|scale| scale as f32), tables);
    }
    let _ = (p, scale);
    candle_core::bail!("the Glimmer head kernel requires native CUDA")
}

/// Inspect the same per-row CUDA scale on a promoted training activation.
#[cfg(all(feature = "cuda", feature = "model-inference-proof"))]
pub fn diagnostic_scales(x: &Tensor, eps: f64) -> Result<Tensor> {
    let Device::Cuda(dev) = x.device() else {
        candle_core::bail!("Glimmer RMS diagnostic requires CUDA")
    };
    let width = x.dim(candle_core::D::Minus1)?;
    let p = plan(x.dims(), &[width], x.dtype(), DType::F32, eps)?;
    cuda::scales(dev, &p, &x.contiguous()?)
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::cuda_backend::{
        cudarc::driver::{CudaFunction, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg},
        CudaDType,
    };
    use candle_core::{op::BackpropOp, CudaDevice, CudaStorage, Storage};
    use std::{
        collections::HashMap,
        sync::{Mutex, OnceLock},
    };

    /// The norm in BF16 and in FP32, and [`super::normalize_qk`].
    type Functions = [CudaFunction; 3];

    pub(super) fn functions(dev: &CudaDevice) -> Result<Functions> {
        static TABLE: OnceLock<Mutex<HashMap<usize, Functions>>> = OnceLock::new();
        let cache = TABLE.get_or_init(Default::default);
        let ordinal = dev.cuda_stream().context().ordinal();
        if let Some(functions) = crate::lock_recover(cache).get(&ordinal) {
            return Ok(functions.clone());
        }
        let module = GLIMMER_RMS_SRC
            .compiled(dev)
            .map_err(candle_core::Error::wrap)?;
        let function = |name| module.function(name).map_err(candle_core::Error::wrap);
        let functions = [
            function("glimmer_rms_bf16")?,
            function("glimmer_rms_f32")?,
            function("glimmer_qk_bf16")?,
        ];
        Ok(crate::lock_recover(cache)
            .entry(ordinal)
            .or_insert(functions)
            .clone())
    }

    #[cfg(feature = "model-inference-proof")]
    pub(super) fn scales(dev: &CudaDevice, p: &Plan, x: &Tensor) -> Result<Tensor> {
        let module = GLIMMER_RMS_SRC
            .compiled(dev)
            .map_err(candle_core::Error::wrap)?;
        let function = module
            .function("glimmer_rms_scales")
            .map_err(candle_core::Error::wrap)?;
        let (xs, xl) = x.storage_and_layout();
        let Storage::Cuda(xs) = &*xs else {
            candle_core::bail!("expected CUDA Glimmer RMS storage")
        };
        let values = xs.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
        let mut out = unsafe { dev.alloc::<f32>(p.rows as usize) }?;
        // One lane of each admitted warp writes one scalar to the row buffer.
        unsafe {
            dev.cuda_stream()
                .launch_builder(&function)
                .arg(&values)
                .arg(&mut out)
                .arg(&p.rows)
                .arg(&p.width)
                .arg(&p.mean_factor)
                .arg(&p.eps)
                .launch(LaunchConfig {
                    grid_dim: (p.blocks, 1, 1),
                    block_dim: (THREADS as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
        }
        .map_err(candle_core::Error::wrap)?;
        let mut shape = x.dims().to_vec();
        *shape.last_mut().unwrap() = 1;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            shape,
            BackpropOp::none(),
            false,
        ))
    }

    pub(super) fn normalize(
        dev: &CudaDevice,
        p: &Plan,
        x: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor> {
        let [bf16, f32, _] = functions(dev)?;
        let x = x.contiguous()?;
        let weight = weight.contiguous()?;
        match x.dtype() {
            DType::BF16 => launch::<half::bf16>(dev, p, &bf16, &x, &weight),
            DType::F32 => launch::<f32>(dev, p, &f32, &x, &weight),
            _ => candle_core::bail!("invalid Glimmer text RMS dtype"),
        }
    }

    pub(super) fn normalize_qk(
        dev: &CudaDevice,
        p: &QkPlan,
        x: &Tensor,
        scale: Option<f32>,
        tables: Option<[&Tensor; 2]>,
    ) -> Result<Tensor> {
        let [_, _, function] = functions(dev)?;
        let x = x.contiguous()?;
        let (xs, xl) = x.storage_and_layout();
        let Storage::Cuda(xs) = &*xs else {
            candle_core::bail!("expected CUDA Glimmer head storage")
        };
        let values = xs.as_cuda_slice::<half::bf16>()?.slice(xl.start_offset()..);
        let stream = dev.cuda_stream();
        let tables = match tables {
            Some([cos, sin]) => vec![cos.contiguous()?, sin.contiguous()?],
            None => Vec::new(),
        };
        let held: Vec<_> = tables.iter().map(Tensor::storage_and_layout).collect();
        let mut slices = Vec::new();
        for (storage, layout) in &held {
            let Storage::Cuda(storage) = &**storage else {
                candle_core::bail!("expected CUDA rotary tables")
            };
            slices.push(
                storage
                    .as_cuda_slice::<f32>()?
                    .slice(layout.start_offset()..),
            );
        }
        let in_use: Vec<_> = slices
            .iter()
            .map(|table| table.device_ptr(&stream))
            .collect();
        // The kernel takes null addresses for "no rotation".
        let address = |table: usize| in_use.get(table).map_or(0, |(address, _)| *address);
        let (cos, sin) = (address(0), address(1));
        let (scaled, scale) = (scale.is_some() as u32, scale.unwrap_or(0.));
        let mut out = unsafe { dev.alloc::<half::bf16>(p.row.count) }?;
        // SAFETY: the arguments match `glimmer_qk_bf16`. Its live warps write every row of `out`
        // and read the tables only at the tokens that the plan checked.
        unsafe {
            stream
                .launch_builder(&function)
                .arg(&values)
                .arg(&cos)
                .arg(&sin)
                .arg(&mut out)
                .arg(&p.row.rows)
                .arg(&p.heads)
                .arg(&p.tokens)
                .arg(&scaled)
                .arg(&scale)
                .arg(&p.row.mean_factor)
                .arg(&p.row.eps)
                .launch(LaunchConfig {
                    grid_dim: (p.row.blocks, 1, 1),
                    block_dim: (THREADS as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
        }
        .map_err(candle_core::Error::wrap)?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            x.shape().clone(),
            BackpropOp::none(),
            false,
        ))
    }

    fn launch<T: CudaDType + DeviceRepr>(
        dev: &CudaDevice,
        p: &Plan,
        function: &CudaFunction,
        x: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor> {
        let (xs, xl) = x.storage_and_layout();
        let (ws, wl) = weight.storage_and_layout();
        let (Storage::Cuda(xs), Storage::Cuda(ws)) = (&*xs, &*ws) else {
            candle_core::bail!("expected CUDA Glimmer text RMS storage")
        };
        let values = xs.as_cuda_slice::<T>()?.slice(xl.start_offset()..);
        let scale = ws.as_cuda_slice::<f32>()?.slice(wl.start_offset()..);
        let mut out = unsafe { dev.alloc::<T>(p.count) }?;
        // Every live warp writes one complete pinned-width row, on the
        // same stream as its inputs.
        unsafe {
            dev.cuda_stream()
                .launch_builder(function)
                .arg(&values)
                .arg(&scale)
                .arg(&mut out)
                .arg(&p.rows)
                .arg(&p.width)
                .arg(&p.mean_factor)
                .arg(&p.eps)
                .launch(LaunchConfig {
                    grid_dim: (p.blocks, 1, 1),
                    block_dim: (THREADS as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
        }
        .map_err(candle_core::Error::wrap)?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            x.shape().clone(),
            BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_rms_only_pinned_rows_and_exact_fp32_weight() {
        for (shape, rows, width) in [
            (vec![1, 206, HIDDEN_SIZE], 206, HIDDEN_SIZE),
            (vec![1, 1, 32, HEAD_DIM], 32, HEAD_DIM),
            (vec![1, 1, HIDDEN_SIZE], 1, HIDDEN_SIZE),
        ] {
            for dtype in [DType::BF16, DType::F32] {
                let p = plan(&shape, &[width], dtype, DType::F32, 1e-5).unwrap();
                assert_eq!(p.rows as usize, rows);
                assert_eq!(p.width as usize, width);
                assert_eq!(p.blocks as usize, rows.div_ceil(ROWS_PER_BLOCK));
                assert_eq!(p.count, rows * width);
                assert_eq!(p.mean_factor, 1f32 / width as f32);
            }
        }
        for width in [0, 16, 96, 129, 256] {
            assert!(!supports(width, DType::BF16));
            assert!(plan(&[3, width], &[width], DType::BF16, DType::F32, 1e-5).is_err());
        }
        assert!(plan(
            &[0, HIDDEN_SIZE],
            &[HIDDEN_SIZE],
            DType::BF16,
            DType::F32,
            1e-5
        )
        .is_err());
        assert!(plan(
            &[1, HIDDEN_SIZE],
            &[HEAD_DIM],
            DType::BF16,
            DType::F32,
            1e-5
        )
        .is_err());
        assert!(plan(
            &[1, HIDDEN_SIZE],
            &[HIDDEN_SIZE],
            DType::BF16,
            DType::BF16,
            1e-5
        )
        .is_err());
    }

    #[test]
    fn glimmer_heads_take_tables_for_every_sequence_or_one_for_all() {
        let table = |dims: &[usize]| Tensor::zeros(dims, DType::F32, &Device::Cpu).unwrap();
        let heads = [2, 5, 32, HEAD_DIM];
        let plan = |x: &[usize], tables: Option<[&Tensor; 2]>| {
            plan_qk(x, DType::BF16, tables, 1e-5).map(|p| (p.row.rows, p.heads, p.tokens))
        };
        let (one, own) = (table(&[1, 5, HEAD_DIM]), table(&[2, 5, HEAD_DIM]));
        assert_eq!(plan(&heads, None).unwrap(), (320, 32, 1));
        assert_eq!(plan(&heads, Some([&one, &one])).unwrap(), (320, 32, 5));
        assert_eq!(plan(&heads, Some([&own, &own])).unwrap(), (320, 32, 10));
        assert!(plan(&heads, Some([&one, &own])).is_err());
        for dims in [[3, 5, HEAD_DIM], [1, 4, HEAD_DIM], [1, 5, 64]] {
            let wrong = table(&dims);
            assert!(plan(&heads, Some([&wrong, &wrong])).is_err(), "{dims:?}");
        }
        let half = one.to_dtype(DType::BF16).unwrap();
        assert!(plan(&heads, Some([&half, &half])).is_err());
        assert!(plan(&heads[1..], None).is_err());
        assert!(plan(&[2, 5, 32, HIDDEN_SIZE], None).is_err());
        assert!(!supports_qk(HEAD_DIM, DType::F32) && !supports_qk(16, DType::BF16));
    }

    #[test]
    fn glimmer_rms_mean_factor_distinguishes_non_power_of_two_width() {
        // The synthetic BF16 row with one 1.25 and all other entries zero
        // has exact sum-of-squares 1.5625. A rounded mean multiplier is
        // one FP32 ULP different from division at width 6656.
        let sum = 1.25f32 * 1.25f32;
        let factor = 1f32 / HIDDEN_SIZE as f32;
        assert_eq!((sum / HIDDEN_SIZE as f32).to_bits(), 0x39762762);
        assert_eq!((sum * factor).to_bits(), 0x39762763);
        assert_eq!(THREADS / ROWS_PER_BLOCK, 32);
    }

    #[test]
    fn glimmer_rms_vector_accumulation_distinguishes_strided_order() {
        fn warp_sum(mut row: [f32; 32]) -> f32 {
            for half in [16, 8, 4, 2, 1] {
                for i in 0..half {
                    row[i] += row[i + half];
                }
            }
            row[0]
        }
        // Synthetic BF16-exact values, unrelated to the checkpoint. Different
        // partial-sum trees give adjacent FP32 bits despite equivalent math.
        let squares = (0..HIDDEN_SIZE)
            .map(|i| {
                let value = if i % 32 == 0 { 32f32 } else { 1f32 / 64. };
                value * value
            })
            .collect::<Vec<_>>();
        let mut vector = [0f32; 32];
        for (lane, output) in vector.iter_mut().enumerate() {
            let mut sums = [0f32; 4];
            for start in (lane * 4..HIDDEN_SIZE).step_by(128) {
                for j in 0..4 {
                    sums[j] += squares[start + j];
                }
            }
            *output = ((sums[0] + sums[1]) + sums[2]) + sums[3];
        }
        let mut strided = [0f32; 1024];
        for (i, square) in squares.into_iter().enumerate() {
            strided[i % 1024] += square;
        }
        let warps =
            std::array::from_fn(|i| warp_sum(strided[i * 32..(i + 1) * 32].try_into().unwrap()));
        assert_eq!(warp_sum(vector).to_bits(), 0x48500064);
        assert_eq!(warp_sum(warps).to_bits(), 0x48500065);
    }

    #[test]
    fn glimmer_rms_kernel_uses_vector_order_and_is_registered() {
        assert!(crate::NVRTC_SOURCES.contains(&GLIMMER_RMS_SRC));
        let source = GLIMMER_RMS_SRC.src;
        for required in [
            "__global__ void glimmer_rms_bf16(",
            "__global__ void glimmer_rms_f32(",
            "i = lane * 4",
            "i += 128",
            "__fadd_rn(__fadd_rn(__fadd_rn(sum0, sum1), sum2), sum3)",
            "__shfl_down_sync(0xffffffff, sum, step)",
            "__fmul_rn(__shfl_sync(0xffffffff, sum, 0), mean_factor)",
            "rsqrtf(__fadd_rn(mean, eps))",
            "__global__ void glimmer_qk_bf16(",
            // Every step of Q and K narrows, and no product joins a sum in one rounding.
            "glimmer_rms_widen(GlimmerRmsCast<bf16_t>::narrow(value))",
            "glimmer_rms_widen(glimmer_bf16(__fadd_rn(__fmul_rn(value, query_scale), 0.f)))",
            "i < 2 ? -values[i + 2] : values[i - 2]",
            "__fadd_rn(__fmul_rn(value, cos_table[angle + 32 * i]),",
        ] {
            assert!(source.contains(required), "missing {required}");
        }
    }
}
