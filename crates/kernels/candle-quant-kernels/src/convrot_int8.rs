//! Native descriptor-driven ConvRot INT8 base (sc-26683), shared with adapter consumers.
use candle_core::Result;
use candle_core::{DType, Device, Tensor};
use gen_core::convrot_int8::ConvRotInt8;
use std::collections::HashMap;

/// The path record of the one-launch activation prep (rotation + row quantizer) this codec shares
/// with W4A8; the reference is the dense rotation followed by the row quantizer kernel.
pub static CONVROT_PREP_PATH: crate::fused_path::FusedKernelPath =
    crate::fused_path::FusedKernelPath::new("convrot_prep", "CANDLE_FUSED_CONVROT_PREP");

/// The path record of the one-launch int8 GEMM with its epilogue
/// ([`crate::int8_gemm`]); the reference is the cuBLASLt int32 IGEMM, then the epilogue.
pub static CONVROT_GEMM_PATH: crate::fused_path::FusedKernelPath =
    crate::fused_path::FusedKernelPath::new("convrot_gemm", "CANDLE_FUSED_CONVROT_GEMM");

/// An activation already rotated and quantized for ConvRot INT8: its signed codes and unrounded
/// row scales. Projections that read the same activation (q / k / v) share one.
pub struct ConvRotInput {
    #[cfg(feature = "cuda")]
    codes: crate::cublaslt::DevInt8,
    #[cfg(feature = "cuda")]
    scales: Tensor,
    #[cfg(feature = "cuda")]
    group: usize,
    #[cfg(feature = "cuda")]
    dims: Vec<usize>,
    #[cfg(feature = "cuda")]
    dtype: DType,
}

/// One compact signed INT8 projection. Non-CUDA builds refuse, never dequantize.
pub struct ConvRotLinear {
    descriptor: ConvRotInt8,
    resident_bytes: u64,
    device: Device,
    #[cfg(feature = "cuda")]
    rotation: Tensor,
    #[cfg(feature = "cuda")]
    linear: crate::eight_bit_linear::Int8Linear,
}
impl std::fmt::Debug for ConvRotLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConvRotLinear")
            .field("descriptor", &self.descriptor)
            .finish_non_exhaustive()
    }
}
impl ConvRotLinear {
    /// Bytes held by this projection's code, scale and bias tensors. The rotation belongs to
    /// the model-wide resource cache and is shared by every projection of the same group size.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Immutable validated logical geometry.
    pub fn descriptor(&self) -> ConvRotInt8 {
        self.descriptor
    }

    /// Construct from original signed byte patterns and validated native F32 row scales.
    pub fn from_native_parts(
        resources: &ProjectionResources,
        descriptor: ConvRotInt8,
        codes: Tensor,
        scales: Tensor,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        if codes.dtype() != DType::U8
            || codes.dims() != [descriptor.out_features, descriptor.in_features]
            || scales.dtype() != DType::F32
            || scales.dims() != [descriptor.out_features, 1]
            || !codes.device().same_device(scales.device())
        {
            return Err(candle_core::Error::Msg(
                "ConvRot code or scale layout/device mismatch".into(),
            ));
        }
        if bias.as_ref().is_some_and(|b| {
            !b.device().same_device(codes.device())
                || b.dims() != [descriptor.out_features]
                || !matches!(b.dtype(), DType::F32 | DType::F16 | DType::BF16)
        }) {
            return Err(candle_core::Error::Msg("invalid ConvRot bias".into()));
        }
        #[cfg(feature = "cuda")]
        {
            let ctx = resources.int8_context(codes.device())?;
            let lt = ctx.handle_for(codes.device())?;
            if !lt.meets_fp8_floor()? {
                return Err(candle_core::Error::Msg(
                    "ConvRot INT8 requires the shared sm_89 integer lane".into(),
                ));
            }
            if !descriptor.out_features.is_multiple_of(16) {
                return Err(candle_core::Error::Msg(
                    "ConvRot CUDA output width must be a multiple of 16".into(),
                ));
            }
            let bytes = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
            let resident_bytes =
                (bytes(&codes) + bytes(&scales) + bias.as_ref().map_or(0, bytes)) as u64;
            let linear = crate::eight_bit_linear::Int8Linear::from_native_bytes(
                &codes,
                scales,
                bias,
                lt.clone(),
            )?;
            let rotation = resources.convrot_rotation(descriptor.rotation_group, codes.device())?;
            Ok(Self {
                descriptor,
                resident_bytes,
                device: codes.device().clone(),
                rotation,
                linear,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (descriptor, bias, resources);
            Err(candle_core::Error::Msg(
                "ConvRot INT8 requires native CUDA; no floating fallback".into(),
            ))
        }
    }
    /// Invert the stored regular Hadamard basis on the requested token rows only.
    #[cfg(feature = "cuda")]
    pub fn embedding_lookup(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        if !ids.device().same_device(&self.device) {
            candle_core::bail!("ConvRot embedding ids must be on the weight device");
        }
        let rows = self.linear.gather_kitchen_rows(ids)?;
        let mut shape = ids.dims().to_vec();
        shape.push(self.descriptor.in_features);
        crate::convrot::convrot_rotate(&rows, &self.rotation)?
            .to_dtype(dtype)?
            .reshape(shape)
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.forward_prepared(&self.prepare(x)?, None)
    }

    /// Add a caller-owned bias in the same FP32 epilogue as a checkpoint-owned bias.
    pub fn forward_with_bias(&self, x: &Tensor, bias: &Tensor) -> Result<Tensor> {
        self.forward_prepared(&self.prepare(x)?, Some(bias))
    }

    /// Rotate and quantize `x` once, for [`Self::forward_prepared`] on this and every other
    /// projection of the same input width, rotation group and device.
    pub fn prepare(&self, x: &Tensor) -> Result<ConvRotInput> {
        #[cfg(feature = "cuda")]
        {
            let d = self.descriptor;
            if x.dims().last() != Some(&d.in_features)
                || !matches!(x.dtype(), DType::F32 | DType::BF16 | DType::F16)
                || x.elem_count() == 0
                || !self.device.same_device(x.device())
            {
                candle_core::bail!("ConvRot INT8 activation shape/dtype/device mismatch");
            }
            let rows = (x.elem_count() / d.in_features, d.in_features);
            let (codes, scales) = CONVROT_PREP_PATH.dispatch(
                || self.prepare_fused(x, rows),
                || {
                    let rotated = crate::convrot::convrot_rotate(x, &self.rotation)?
                        .to_dtype(x.dtype())?
                        .reshape(rows)?;
                    self.linear
                        .context()
                        .quantize_kitchen_int8(&rotated, x.dtype())
                },
            )?;
            Ok(ConvRotInput {
                codes,
                scales,
                group: d.rotation_group,
                dims: x.dims().to_vec(),
                dtype: x.dtype(),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = x;
            candle_core::bail!("ConvRot INT8 requires native CUDA; no floating fallback")
        }
    }

    /// The one-launch prep (the shared FHT + row quantizer kernel), served for the 256 group the
    /// published files use. Same codes and scales as the reference: both round the rotated row to
    /// the source dtype before its absmax.
    #[cfg(feature = "cuda")]
    fn prepare_fused(
        &self,
        x: &Tensor,
        rows: (usize, usize),
    ) -> Result<crate::fused_path::Attempt<(crate::cublaslt::DevInt8, Tensor)>> {
        use crate::fused_path::{Attempt, PathReason};
        use crate::w4a8_gemm::{convrot_quantize_activation, W4A8_QUANTIZE_GROUP};
        if self.descriptor.rotation_group != W4A8_QUANTIZE_GROUP {
            return Ok(Attempt::Reference(PathReason::Shape));
        }
        if x.track_op() {
            return Ok(Attempt::Reference(PathReason::Autograd));
        }
        match convrot_quantize_activation(&x.reshape(rows)?, true) {
            Ok((codes, scales)) => Ok(Attempt::Fused((
                self.linear.context().stage_int8_bytes(&codes)?,
                scales,
            ))),
            Err(e) => e.declined(),
        }
    }

    /// Whether `input` was prepared for this projection's input width, rotation group and device.
    #[cfg(feature = "cuda")]
    pub fn accepts(&self, input: &ConvRotInput) -> bool {
        input.dims.last() == Some(&self.descriptor.in_features)
            && input.group == self.descriptor.rotation_group
            && self.device.same_device(input.scales.device())
    }

    /// The projection of an activation [`prepared`](Self::prepare) by this projection or by one of
    /// the same input width and rotation group.
    pub fn forward_prepared(&self, input: &ConvRotInput, bias: Option<&Tensor>) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            let d = self.descriptor;
            if !self.accepts(input) {
                candle_core::bail!("ConvRot INT8 prepared activation does not fit this projection");
            }
            let out = self.linear.forward_kitchen_quantized(
                &input.codes,
                &input.scales,
                input.dtype,
                bias,
            )?;
            let mut shape = input.dims.clone();
            *shape.last_mut().unwrap() = d.out_features;
            out.reshape(shape)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (input, bias);
            candle_core::bail!("ConvRot INT8 requires native CUDA; no floating fallback")
        }
    }
}

/// Model-scoped resources for native projections on a single device. Shared by eager maps
/// and lazy logical readers across layers and successive block windows.
#[derive(Default)]
pub struct ProjectionResources {
    int8: std::sync::Mutex<Option<crate::Int8Context>>,
    convrot_rotations: std::sync::Mutex<HashMap<usize, Tensor>>,
}

impl ProjectionResources {
    pub fn set_int8_context(&self, context: crate::Int8Context) {
        *self.int8.lock().unwrap_or_else(|e| e.into_inner()) = Some(context);
    }
    /// One lazy cuBLASLt handle/workspace for every native INT8 projection in this map.
    pub fn int8_context(&self, device: &Device) -> Result<crate::Int8Context> {
        let mut cached = self.int8.lock().unwrap_or_else(|p| p.into_inner());
        if cached.is_none() {
            *cached = Some(crate::Int8Context::new(device)?);
        }
        Ok(cached.as_ref().expect("initialized above").clone())
    }

    /// Share one immutable rotation per group on this map's device (no per-layer matrix copies).
    pub fn convrot_rotation(&self, group: usize, device: &Device) -> Result<Tensor> {
        let mut cache = self
            .convrot_rotations
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(r) = cache.get(&group) {
            if !r.device().same_device(device) {
                return Err(candle_core::Error::Msg(
                    "ConvRot map contains multiple devices".into(),
                ));
            }
            return Ok(r.clone());
        }
        let r = crate::convrot::regular_hadamard(group, device)?;
        cache.insert(group, r.clone());
        Ok(r)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use crate::cublaslt::CublasLt;
    use crate::int8_gemm::{int8_gemm, Int8GemmOperands};
    use crate::w4a8_gemm::convrot_quantize_activation;

    /// The codec's fused launches replay the op chains they replaced: the prep is the
    /// butterfly, the cast to the activation dtype and the row quantizer (a rotated row rounded
    /// BEFORE its absmax); the epilogue is the cast, the two scale products, the bias and one
    /// rounding; the GEMM kernel is the IGEMM and that epilogue in one. Codes and scales byte-identical, outputs bit-identical, every dtype.
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn convrot_int8_gpu_fused_kernels_match_the_op_chains() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let lt = CublasLt::new(&dev)?;
        let (m, k, n) = (61usize, 3072usize, 528usize);
        let mut s = 0x9e37_79b9u64;
        let mut draw = |amp: f32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp
        };
        let mut v: Vec<f32> = (0..m * k).map(|_| draw(6.0)).collect();
        v[3] = 900.0;
        v[(m - 1) * k..].fill(0.0);
        let x32 = Tensor::from_vec(v, (m, k), &dev)?;
        let mut codes: Vec<u8> = (0..n * k).map(|_| draw(127.9) as i8 as u8).collect();
        codes[..k].fill(i8::MIN as u8);
        let weight = lt.stage_int8_bytes(&Tensor::from_vec(codes, (n, k), &dev)?)?;
        let sw: Vec<f32> = (0..n).map(|_| draw(0.01).abs() + 1e-5).collect();
        let sw = Tensor::from_vec(sw, (1, n), &dev)?;
        let bias: Vec<f32> = (0..n).map(|_| draw(2.0)).collect();
        let bias = Tensor::from_vec(bias, n, &dev)?;
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let x = x32.to_dtype(dtype)?;
            let (q, sx) = convrot_quantize_activation(&x, true).expect("fused prep");
            let rotated = crate::convrot::convrot_fht_f32(&x, 256)?.to_dtype(dtype)?;
            let (rq, rsx) = lt.quantize_kitchen_int8(&rotated, dtype)?;
            assert_eq!(
                q.flatten_all()?.to_vec1::<u8>()?,
                rq.codes().flatten_all()?.to_vec1::<u8>()?,
                "codes {dtype:?}"
            );
            let bits = |t: &Tensor| -> Result<Vec<u32>> {
                let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                Ok(v.into_iter().map(f32::to_bits).collect())
            };
            assert_eq!(bits(&sx)?, bits(&rsx)?, "scales {dtype:?}");
            let acc = lt.matmul_int8_staged(&weight, &rq)?;
            let y = acc
                .to_dtype(DType::F32)?
                .broadcast_mul(&sx)?
                .broadcast_mul(&sw)?;
            for bias in [None, Some(&bias)] {
                let want = match bias {
                    Some(b) => y.broadcast_add(b)?,
                    None => y.clone(),
                }
                .to_dtype(dtype)?;
                let got = lt.kitchen_int8_epilogue(&acc, &sx, &sw, bias, dtype)?;
                assert_eq!(got.dtype(), dtype);
                assert_eq!(bits(&got)?, bits(&want)?, "epilogue {dtype:?}");
                let ops = Int8GemmOperands {
                    qx: &q,
                    xs: &sx,
                    weight: weight.codes(),
                    weight_dims: (n, k),
                    s_channel: &sw,
                    bias,
                };
                let got = int8_gemm(&ops, dtype).expect("fused int8 GEMM");
                assert_eq!(got.dtype(), dtype);
                assert_eq!(bits(&got)?, bits(&want)?, "gemm {dtype:?}");
            }
        }
        Ok(())
    }
}
