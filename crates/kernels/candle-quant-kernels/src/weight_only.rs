//! Original E4M3FN and NF4 codes remain resident. Decode bounded tiles for floating GEMM,
//! and match bitsandbytes' direct arithmetic for NF4 single-vector calls.
use candle_core::{DType, Device, Result, Tensor};
use gen_core::checkpoint_codec::{Nf4SourceDtype, WeightOnlyDialect};

/// The NF4 tile uses native BF16 casts, while E4M3 conversion requires Ada or later.
pub const fn cuda_floor(dialect: WeightOnlyDialect) -> (i32, i32) {
    match dialect {
        WeightOnlyDialect::RowScaledE4m3 => crate::FP8_COMPUTE_CAP_FLOOR,
        WeightOnlyDialect::BitsAndBytesNf4 => (8, 0),
    }
}

/// The NF4-only build of `scalar_fp8.cu`. Declared on every build (like
/// [`crate::cublaslt`]'s `SCALAR_FP8_SOURCE`) so [`crate::NVRTC_SOURCES`] lists it and the
/// all-kernels checks cover it.
pub(crate) const NF4_SOURCE: crate::nvrtc::KernelSource = crate::nvrtc::KernelSource {
    name: "candle_quant_kernels_publisher_nf4",
    cc_floor: cuda_floor(WeightOnlyDialect::BitsAndBytesNf4),
    src: concat!(
        "#define SCENEWORKS_NF4_ONLY 1\n",
        include_str!("scalar_fp8.cu")
    ),
};

#[derive(Debug)]
pub struct WeightOnlyLinear {
    codes: Tensor,
    scales: Tensor,
    codebook: Option<Tensor>,
    dims: (usize, usize),
    source: Option<Nf4SourceDtype>,
}

impl WeightOnlyLinear {
    pub fn new(
        codes: Tensor,
        scales: Tensor,
        codebook: Option<Tensor>,
        dims: (usize, usize),
        source: Option<Nf4SourceDtype>,
    ) -> Result<Self> {
        let (rows, cols) = dims;
        let count = rows
            .checked_mul(cols)
            .ok_or_else(|| candle_core::Error::Msg("weight-only geometry overflow".into()))?;
        let expected = if source.is_some() { count / 2 } else { count };
        if rows == 0
            || cols == 0
            || source.is_some() && !cols.is_multiple_of(64)
            || codes.dtype() != DType::U8
            || codes.elem_count() != expected
            || scales.dtype() != DType::F32
            || scales.elem_count() != if source.is_some() { count / 64 } else { rows }
            || !codes.device().same_device(scales.device())
            || !codes.is_contiguous()
            || !scales.is_contiguous()
            || source.is_some() != codebook.is_some()
            || codebook.as_ref().is_some_and(|t| {
                t.dtype() != DType::F32
                    || t.dims() != [16]
                    || !t.device().same_device(codes.device())
                    || !t.is_contiguous()
            })
        {
            candle_core::bail!("invalid weight-only projection operands")
        }
        Ok(Self {
            codes,
            scales,
            codebook,
            dims,
            source,
        })
    }
    pub fn device(&self) -> &Device {
        self.codes.device()
    }
    pub fn dims(&self) -> (usize, usize) {
        self.dims
    }
    pub fn resident_bytes(&self) -> u64 {
        (self.codes.elem_count()
            + self.scales.elem_count() * 4
            + self.codebook.as_ref().map_or(0, |t| t.elem_count() * 4)) as u64
    }
    pub fn forward(&self, x: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let (rows, cols) = self.dims;
        if x.dims().last() != Some(&cols)
            || !x.device().same_device(self.device())
            || !self.device().is_cuda()
        {
            candle_core::bail!(
                "weight-only projection requires matching CUDA device and input width"
            );
        }
        if !matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32) {
            candle_core::bail!("invalid floating activation dtype");
        }
        let tokens = x.elem_count() / cols;
        let mut shape = x.dims().to_vec();
        *shape.last_mut().expect("validated input rank") = rows;
        if self.source.is_some() && tokens == 1 {
            let product = self.nf4_gemv(&x.reshape(cols)?.contiguous()?)?;
            // bitsandbytes returns the activation-typed GEMV before its dispatcher adds bias.
            let result = if let Some(bias) = bias {
                product.broadcast_add(&bias.to_dtype(x.dtype())?)?
            } else {
                product
            };
            return result.reshape(shape.as_slice());
        }

        // The batched F.linear applies bias to the accumulator.
        let accum_dtype = if bias.is_some() {
            DType::F32
        } else {
            x.dtype()
        };
        let input = x
            .reshape((tokens, cols))?
            .contiguous()?
            .to_dtype(accum_dtype)?;
        let bias = bias
            .map(|b| b.to_dtype(x.dtype())?.to_dtype(accum_dtype))
            .transpose()?;
        // At most 16 MiB per coefficient tensor (or one exceptionally wide row).
        let tile_rows = (16 * 1024 * 1024 / accum_dtype.size_in_bytes() / cols).max(1);
        let mut output = Vec::with_capacity(rows.div_ceil(tile_rows));
        for first in (0..rows).step_by(tile_rows) {
            let length = tile_rows.min(rows - first);
            let tile = self.tile(first, length, x.dtype())?.to_dtype(accum_dtype)?;
            let product = input.matmul(&tile.t()?)?;
            let result = if let Some(bias) = &bias {
                product.broadcast_add(&bias.narrow(0, first, length)?)?
            } else {
                product
            };
            output.push(result.to_dtype(x.dtype())?);
        }
        Tensor::cat(&output, 1)?.reshape(shape.as_slice())
    }

    #[cfg(not(feature = "cuda"))]
    fn nf4_gemv(&self, _: &Tensor) -> Result<Tensor> {
        candle_core::bail!("packed weight-only execution requires CUDA")
    }

    #[cfg(feature = "cuda")]
    fn nf4_gemv(&self, input: &Tensor) -> Result<Tensor> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::{op::BackpropOp, CudaStorage, Storage};

        let Device::Cuda(dev) = self.device() else {
            candle_core::bail!("expected CUDA weights");
        };
        let codebook = self.codebook.as_ref().expect("validated NF4 codebook");
        let (xg, xl) = input.storage_and_layout();
        let (cg, cl) = self.codes.storage_and_layout();
        let (sg, sl) = self.scales.storage_and_layout();
        let (tg, tl) = codebook.storage_and_layout();
        let (Storage::Cuda(x), Storage::Cuda(c), Storage::Cuda(s), Storage::Cuda(t)) =
            (&*xg, &*cg, &*sg, &*tg)
        else {
            candle_core::bail!("expected CUDA NF4 operands");
        };
        let codes = c.as_cuda_slice::<u8>()?.slice(cl.start_offset()..);
        let scales = s.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
        let table = t.as_cuda_slice::<f32>()?.slice(tl.start_offset()..);
        let rows = u32::try_from(self.dims.0).map_err(candle_core::Error::wrap)?;
        let cols = u32::try_from(self.dims.1).map_err(candle_core::Error::wrap)?;
        let kernel = NF4_SOURCE
            .compiled(dev)
            .and_then(|module| module.function("publisher_nf4_gemv"))
            .map_err(candle_core::Error::wrap)?;
        let stream = dev.cuda_stream();
        const THREADS: u32 = 128;
        let config = LaunchConfig {
            grid_dim: (rows.div_ceil(THREADS / 32), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! run {
            ($ty:ty, $dtype:expr) => {{
                let dtype: u32 = $dtype;
                let x = x.as_cuda_slice::<$ty>()?.slice(xl.start_offset()..);
                let mut out = unsafe { dev.alloc::<$ty>(rows as usize) }?;
                let mut launch = stream.launch_builder(&kernel);
                launch
                    .arg(&x)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&table)
                    .arg(&mut out)
                    .arg(&rows)
                    .arg(&cols)
                    .arg(&dtype);
                unsafe { launch.launch(config) }.map_err(candle_core::Error::wrap)?;
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        let out = match input.dtype() {
            DType::F32 => run!(f32, 0),
            DType::BF16 => run!(half::bf16, 1),
            DType::F16 => run!(half::f16, 2),
            _ => candle_core::bail!("unsupported NF4 GEMV dtype"),
        };
        Ok(Tensor::from_storage(
            Storage::Cuda(out),
            self.dims.0,
            BackpropOp::none(),
            false,
        ))
    }

    #[cfg(not(feature = "cuda"))]
    fn tile(&self, _: usize, _: usize, _: DType) -> Result<Tensor> {
        let _ = self.source;
        candle_core::bail!("packed weight-only execution requires CUDA")
    }
    #[cfg(feature = "cuda")]
    fn tile(&self, first: usize, len: usize, dtype: DType) -> Result<Tensor> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::{op::BackpropOp, CudaStorage, Storage};
        let Device::Cuda(dev) = self.device() else {
            candle_core::bail!("expected CUDA weights")
        };
        let output_dtype = match dtype {
            DType::F32 => 0u32,
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => candle_core::bail!("unsupported weight-only dtype"),
        };
        let source_dtype = match self.source {
            Some(Nf4SourceDtype::Bf16) => 1u32,
            Some(Nf4SourceDtype::F16) => 2,
            _ => 0,
        };
        let mode = u32::from(self.source.is_some());
        let (cg, cl) = self.codes.storage_and_layout();
        let (sg, sl) = self.scales.storage_and_layout();
        let (Storage::Cuda(c), Storage::Cuda(s)) = (&*cg, &*sg) else {
            candle_core::bail!("expected CUDA operands")
        };
        let codes = c.as_cuda_slice::<u8>()?.slice(cl.start_offset()..);
        let scales = s.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
        let table_storage = self.codebook.as_ref().map(Tensor::storage_and_layout);
        let table = if let Some((guard, layout)) = &table_storage {
            let Storage::Cuda(table) = &**guard else {
                candle_core::bail!("expected CUDA codebook")
            };
            table.as_cuda_slice::<f32>()?.slice(layout.start_offset()..)
        } else {
            // Mode zero does not read the table argument.
            s.as_cuda_slice::<f32>()?.slice(sl.start_offset()..)
        };
        let cols = u32::try_from(self.dims.1).map_err(candle_core::Error::wrap)?;
        let start = (first * self.dims.1) as u64;
        let count = u32::try_from(len * self.dims.1).map_err(candle_core::Error::wrap)?;
        let source = if self.source.is_some() {
            &NF4_SOURCE
        } else {
            &crate::cublaslt::SCALAR_FP8_SOURCE
        };
        let module = source.compiled(dev).map_err(candle_core::Error::wrap)?;
        let kernel = module
            .function("publisher_weight_tile")
            .map_err(candle_core::Error::wrap)?;
        let stream = dev.cuda_stream();
        macro_rules! decode {
            ($ty:ty) => {{
                let mut buf = unsafe { dev.alloc::<$ty>(count as usize) }?;
                let mut launch = stream.launch_builder(&kernel);
                launch
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&table)
                    .arg(&mut buf)
                    .arg(&start)
                    .arg(&count)
                    .arg(&cols)
                    .arg(&mode)
                    .arg(&source_dtype)
                    .arg(&output_dtype);
                unsafe { launch.launch(LaunchConfig::for_num_elems(count)) }
                    .map_err(candle_core::Error::wrap)?;
                CudaStorage::wrap_cuda_slice(buf, dev.clone())
            }};
        }
        let storage = match dtype {
            DType::F32 => decode!(f32),
            DType::BF16 => decode!(half::bf16),
            _ => decode!(half::f16),
        };
        Ok(Tensor::from_storage(
            Storage::Cuda(storage),
            (len, self.dims.1),
            BackpropOp::none(),
            false,
        ))
    }
}
