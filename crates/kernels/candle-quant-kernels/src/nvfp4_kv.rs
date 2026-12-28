//! Unit-global NVFP4 KV blocks. The default vLLM db427dc2 KV store uses
//! the ModelOpt block encoder, without a per-token or per-tensor reduction.
//! The cache owns the row ordering. Each 16-channel block occupies eight
//! packed bytes and one raw E4M3fn byte, with no GEMM swizzle or padding.
//!
//! The dedicated SW-7599 Blackwell proof must compare the packed nibbles,
//! scale bytes and decoded BF16 values against vLLM db427dc2's default
//! cache store at unit scale. Exercise zero and subnormal scales, midpoint
//! ties, saturation and strided multi-head tiles at 1, 256 and 257 tokens.
//! Record the actual GPU and both resolved symbols. Check a rejected
//! speculative suffix and retry against a fresh prefix after window wrap.
//! Also verify the shared ModelOpt encoder still packs calibrated MLP
//! inputs identically. Host arithmetic tests cannot establish CUDA parity.
use crate::NVFP4_BLOCK;
use candle_core::{DType, Device, Result, Tensor};

#[cfg(any(test, feature = "cuda"))]
const PACK: &str = "modelopt_nvfp4_unit_pack_bf16";
#[cfg(any(test, feature = "cuda"))]
const DECODE: &str = "modelopt_nvfp4_unit_decode_bf16";

/// Require both kernels before allocating a cache. No CPU or dense fallback.
pub fn require(device: &Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = device {
        return cuda::functions(dev).map(|_| ());
    }
    let _ = device;
    candle_core::bail!("unit NVFP4 KV requires CUDA Blackwell")
}

fn groups(t: &Tensor, dtype: DType, width: usize) -> Result<usize> {
    let (n, d) = t.dims2()?;
    // Both kernels use 32-bit indexing, including the expanded output.
    if t.dtype() != dtype || d != width || n == 0 || n > u32::MAX as usize / NVFP4_BLOCK {
        candle_core::bail!("invalid unit NVFP4 KV groups")
    }
    Ok(n)
}

/// Pack BF16 `[groups, 16]` into U8 codes `[groups, 8]` and scales `[groups, 1]`.
pub fn pack(x: &Tensor) -> Result<(Tensor, Tensor)> {
    let n = groups(x, DType::BF16, NVFP4_BLOCK)?;
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = x.device() {
        return cuda::pack(dev, n, x);
    }
    let _ = n;
    candle_core::bail!("unit NVFP4 KV requires CUDA Blackwell")
}

/// Restore a bounded tile of groups to BF16 on their own device.
pub fn decode(codes: &Tensor, scales: &Tensor) -> Result<Tensor> {
    let n = groups(codes, DType::U8, NVFP4_BLOCK / 2)?;
    if groups(scales, DType::U8, 1)? != n || !codes.device().same_device(scales.device()) {
        candle_core::bail!("unit NVFP4 KV scales do not match codes")
    }
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = codes.device() {
        return cuda::decode(dev, n, codes, scales);
    }
    candle_core::bail!("unit NVFP4 KV requires CUDA Blackwell")
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::cuda_backend::{
        cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
        CudaDType,
    };
    use candle_core::{op::BackpropOp, CudaDevice, CudaStorage, Shape, Storage};
    use std::{
        collections::HashMap,
        sync::{Mutex, OnceLock},
    };

    type Functions = (CudaFunction, CudaFunction);

    pub(super) fn functions(dev: &CudaDevice) -> Result<Functions> {
        static TABLE: OnceLock<Mutex<HashMap<usize, Functions>>> = OnceLock::new();
        let table = TABLE.get_or_init(Default::default);
        let ordinal = dev.cuda_stream().context().ordinal();
        if let Some(pair) = crate::lock_recover(table).get(&ordinal) {
            return Ok(pair.clone());
        }
        let cap = crate::device_compute_cap(dev).map_err(candle_core::Error::Msg)?;
        if let Some(reason) = crate::nvfp4_refusal_for_compute_cap(cap) {
            candle_core::bail!("{reason}");
        }
        let resolve = |src: crate::KernelSource, name: &str| {
            src.compiled(dev)
                .and_then(|m| m.function(name))
                .map_err(candle_core::Error::wrap)
        };
        let pair = (
            resolve(crate::flux3_quant::FLUX3_QUANT_SRC, PACK)?,
            resolve(crate::NVFP4_GEMV_SRC, DECODE)?,
        );
        Ok(crate::lock_recover(table)
            .entry(ordinal)
            .or_insert(pair)
            .clone())
    }

    fn wrap<T: CudaDType>(
        dev: &CudaDevice,
        buffer: CudaSlice<T>,
        shape: impl Into<Shape>,
    ) -> Tensor {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(buffer, dev.clone())),
            shape,
            BackpropOp::none(),
            false,
        )
    }

    pub(super) fn pack(dev: &CudaDevice, n: usize, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (function, _) = functions(dev)?;
        let x = x.contiguous()?;
        let (storage, layout) = x.storage_and_layout();
        let Storage::Cuda(x) = &*storage else {
            candle_core::bail!("expected CUDA NVFP4 KV input")
        };
        let x = x
            .as_cuda_slice::<half::bf16>()?
            .slice(layout.start_offset()..);
        let mut codes = unsafe { dev.alloc::<u8>(n * (NVFP4_BLOCK / 2)) }?;
        let mut scales = unsafe { dev.alloc::<u8>(n) }?;
        let count = n as u32;
        // One thread writes every byte of one complete group.
        unsafe {
            dev.cuda_stream()
                .launch_builder(&function)
                .arg(&x)
                .arg(&mut codes)
                .arg(&mut scales)
                .arg(&count)
                .launch(LaunchConfig::for_num_elems(count))
        }
        .map_err(candle_core::Error::wrap)?;
        Ok((
            wrap(dev, codes, (n, NVFP4_BLOCK / 2)),
            wrap(dev, scales, (n, 1)),
        ))
    }

    pub(super) fn decode(
        dev: &CudaDevice,
        n: usize,
        codes: &Tensor,
        scales: &Tensor,
    ) -> Result<Tensor> {
        let (_, function) = functions(dev)?;
        let codes = codes.contiguous()?;
        let scales = scales.contiguous()?;
        let (c, cl) = codes.storage_and_layout();
        let (s, sl) = scales.storage_and_layout();
        let (Storage::Cuda(c), Storage::Cuda(s)) = (&*c, &*s) else {
            candle_core::bail!("expected CUDA NVFP4 KV buffers")
        };
        let c = c.as_cuda_slice::<u8>()?.slice(cl.start_offset()..);
        let s = s.as_cuda_slice::<u8>()?.slice(sl.start_offset()..);
        let mut out = unsafe { dev.alloc::<half::bf16>(n * NVFP4_BLOCK) }?;
        let count = n as u32;
        // One thread reads one code byte and writes two adjacent channels.
        unsafe {
            dev.cuda_stream()
                .launch_builder(&function)
                .arg(&c)
                .arg(&s)
                .arg(&mut out)
                .arg(&count)
                .launch(LaunchConfig::for_num_elems(codes.elem_count() as u32))
        }
        .map_err(candle_core::Error::wrap)?;
        Ok(wrap(dev, out, (n, NVFP4_BLOCK)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_scale_reference_covers_ties_saturation_and_subnormals() {
        use crate::{e2m1_from_f32, e4m3_from_f32, e4m3_to_f32, E2M1_LUT, E2M1_MAX};
        // vLLM DEFAULT scale search with inverse_global=1. These exactly
        // representable cases isolate the two rounding stages.
        for (max, code) in [
            (0., 0),
            (6. / 1024., 0),
            (6. / 512., 1),
            (6. * 1.0625, 0x38),
            (6. * 1.1875, 0x3a),
            (3072., 0x7e),
        ] {
            assert_eq!(e4m3_from_f32(max * E2M1_MAX.recip()), code);
        }
        let row = [
            0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5., -6., 0., -0., 0.5, -1., 1.5, -2., 3., -4.,
        ];
        let scale = e4m3_to_f32(0x38);
        let bytes: Vec<u8> = row
            .chunks_exact(2)
            .map(|p| e2m1_from_f32(p[0] / scale) | (e2m1_from_f32(p[1] / scale) << 4))
            .collect();
        assert_eq!(bytes, [0xa0, 0xc2, 0xe4, 0xf6, 0x80, 0xa1, 0xc3, 0xe5]);
        assert_eq!(
            E2M1_LUT[(bytes[3] >> 4) as usize] * e4m3_to_f32(0x7e),
            -2688.
        );
    }

    #[test]
    fn unit_kv_requires_both_registered_symbols_and_valid_cuda_operands() -> Result<()> {
        for (src, name) in [
            (crate::flux3_quant::FLUX3_QUANT_SRC, PACK),
            (crate::NVFP4_GEMV_SRC, DECODE),
        ] {
            assert!(crate::NVRTC_SOURCES.contains(&src));
            assert!(src.src.contains(&format!("__global__ void {name}(")));
        }
        let dev = &Device::Cpu;
        assert!(require(dev).is_err());
        let x = Tensor::zeros((1, 16), DType::BF16, dev)?;
        assert!(pack(&x).is_err());
        assert!(pack(&x.to_dtype(DType::F16)?).is_err());
        let codes = Tensor::zeros((1, 8), DType::U8, dev)?;
        let scales = Tensor::ones((1, 1), DType::U8, dev)?;
        assert!(decode(&codes, &scales).is_err());
        assert!(decode(&codes, &scales.to_dtype(DType::F16)?).is_err());
        assert!(decode(&codes, &codes).is_err());
        Ok(())
    }
}
