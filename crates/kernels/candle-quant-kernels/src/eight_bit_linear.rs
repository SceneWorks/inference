//! `Fp8Linear` / `Int8Linear` (sc-9299) — the two 8-bit linear layers over the [`CublasLt`] compute
//! leg. Each holds a *statically* quantized weight (per-tensor scale, done once at construction) and
//! quantizes the activation **dynamically** per forward (v1: amax→scale→cast in pure candle ops, a
//! fused kernel is a later optimization). This is the layer a provider crate would swap in for an
//! fp8 fast tier or an INT8-ConvRot checkpoint. This layer is just the GEMM (`X·(stored W)ᵀ`); a
//! ConvRot checkpoint's stored weight is the *rotated* `W·R`, so its consume path applies the online
//! `RHT(x)` activation rotation ([`super::convrot`]) upstream before calling this layer (sc-9601) — the
//! GEMM itself stays rotation-agnostic. The per-output-channel dequant fold runs **on-device** when the
//! device's cuBLASLt supports int8→f32 output (sc-9601 perf), else it falls back to the exact host fold.
//!
//! Both are `#[cfg(feature = "cuda")]` — they own a `CublasLt` handle. The weight-quant / act-quant
//! helpers they build on are pure candle ops (see [`super::cublaslt`]) and compile everywhere.
//!
//! **Both take their handle by injection** (`Arc<CublasLt>`) — deliberately, so a trunk loader can build
//! **one** handle and share it across all ~224 int8 projections instead of paying its eager 32 MiB
//! workspace per layer. [`Int8Context`](super::cublaslt::Int8Context) is that shared handle; it lives in
//! [`super::cublaslt`] rather than here because this module is cuda-only while the context must be
//! cfg-neutral. `from_device` below is the private-handle convenience twin — correct for a one-off layer
//! or a test, **wrong in a loader** (sc-12301, and sc-12274 for the NVFP4 lane: 32.00 MiB × N).

use super::cublaslt::{
    quantize_activation_int8, quantize_activation_int8_reference, quantize_weight_int8,
    quantize_weight_int8_per_channel, CublasLt,
};
use crate::act_quant::{fused_int8, Int8Output, ACT_QUANT_INT8_PATH};
use candle_core::{Device, Result, Tensor};
use std::sync::Arc;

pub use crate::fp8_linear::Fp8Linear;

/// The weight dequant granularity of an [`Int8Linear`] — the sc-9300 extension from a single
/// per-tensor scalar to a `[out]` per-output-channel vector. Both fold `scale_w · scale_x` onto the
/// exact int32 accumulate; per-channel simply carries one scale per output row (the granularity the
/// community INT8-ConvRot checkpoints store, `{base}.weight_scale` `[out, 1]`).
enum WeightScale {
    /// One scale for the whole weight (sc-9299): `dequant = q · scale`.
    PerTensor(f32),
    /// One scale per output row (sc-9300): `dequant[o, :] = q[o, :] · scale[o]`.
    PerChannel(Vec<f32>),
    /// Kitchen native path: resident F32 output-row scales, dynamic activation-row scales.
    Kitchen(Tensor),
}

/// An int8 IGEMM linear: exact int32 accumulate, dequant scale folded on the candle side. Same
/// dynamic-activation-quant contract as [`Fp8Linear`]. The weight scale is per-tensor ([`Self::new`],
/// sc-9299) or **per-output-channel** ([`Self::from_per_channel_parts`], sc-9300 — the community
/// INT8-ConvRot consume path, where the checkpoint ships int8 codes + a `[out]` row scale). The forward
/// is a plain IGEMM + per-row dequant — the exact `X·Wᵀ` for a per-channel-quantized weight. NB a
/// ConvRot checkpoint's stored weight is the *rotated* `W·R`, so the consume path applies the online
/// `RHT(x)` activation rotation ([`super::convrot`], sc-9601) upstream before this layer — this layer is
/// rotation-agnostic, computing `X·(stored W)ᵀ` either way. The per-channel dequant fold runs on-device
/// (int32 IGEMM → `cast_i32_f32` → candle float fold) when the device supports it, else the host fold.
pub struct Int8Linear {
    shape: (usize, usize),
    device: Device,
    // (N, K) int codes carried in F32 only for the non-staged path.
    w_i8: Option<Tensor>,
    /// A **pre-staged** on-device `i8` weight (sc-9300): the ConvRot consume path stages the `(N, K)`
    /// codes once so the resident weight is native `i8` (1 byte/elem), not an 8×-larger I64/F32 tensor
    /// (a 12B DiT's 224 int8 projections otherwise blow VRAM). When set, the per-channel forward uses
    /// the staged matmul and releases the source code tensor; `shape` retains the logical dims.
    w_staged: Option<super::cublaslt::DevInt8>,
    scale_w: WeightScale,
    bias: Option<Tensor>,
    lt: Arc<CublasLt>,
    /// Whether this device can fold the dequant **on-device** (sc-9601) — i.e. cast the int32 accumulate
    /// `i32 → f32` via the vendored `cast_i32_f32` kernel. When set, the per-channel staged forward folds
    /// on-device (no int32→host round-trip); otherwise it falls back to the exact host fold. Probed once.
    ondevice_dequant: bool,
    /// The per-channel weight scale as a resident `[1, N]` F32 device row (SW-6126), set with the
    /// staged weight when the on-device fold is available: the fused forward folds against it
    /// instead of uploading the row vector every call.
    scale_w_dev: Option<Tensor>,
}

impl Int8Linear {
    /// Per-tensor int8 (sc-9299): quantize a dense `(N, K)` weight once and bind a cuBLASLt handle.
    pub fn new(weight: &Tensor, bias: Option<Tensor>, lt: Arc<CublasLt>) -> Result<Self> {
        let qw = quantize_weight_int8(weight)?;
        Ok(Self {
            shape: weight.dims2()?,
            device: weight.device().clone(),
            w_i8: Some(qw.q),
            w_staged: None,
            scale_w: WeightScale::PerTensor(qw.scale),
            bias,
            lt,
            ondevice_dequant: false, // per-tensor forward uses the host fold (tests)
            scale_w_dev: None,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Bytes held by this projection's resident/staged weights, scales, and optional bias.
    pub fn resident_bytes(&self) -> u64 {
        let tensor_bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        let weight_bytes = self.w_staged.as_ref().map_or_else(
            || self.w_i8.as_ref().map_or(0, tensor_bytes),
            |staged| tensor_bytes(staged.codes()),
        );
        let scale_bytes = match &self.scale_w {
            WeightScale::PerTensor(_) => std::mem::size_of::<f32>() as u64,
            WeightScale::PerChannel(v) => (v.len() * std::mem::size_of::<f32>()) as u64,
            WeightScale::Kitchen(t) => tensor_bytes(t),
        };
        let dev_scale_bytes = self.scale_w_dev.as_ref().map_or(0, tensor_bytes);
        let bias_bytes = self.bias.as_ref().map_or(0, tensor_bytes);
        weight_bytes
            .saturating_add(scale_bytes)
            .saturating_add(dev_scale_bytes)
            .saturating_add(bias_bytes)
    }

    pub fn from_device(weight: &Tensor, bias: Option<Tensor>, dev: &Device) -> Result<Self> {
        Self::new(weight, bias, Arc::new(CublasLt::new(dev)?))
    }

    /// **Per-output-channel int8 from a dense weight** (sc-9300) — quantize `(N, K)` to int8 with a
    /// per-row scale. The from-dense twin of [`Self::from_per_channel_parts`] (used by numerics tests
    /// and any dense→int8 fold); a real ConvRot checkpoint uses the parts constructor instead.
    pub fn new_per_channel(
        weight: &Tensor,
        bias: Option<Tensor>,
        lt: Arc<CublasLt>,
    ) -> Result<Self> {
        let qw = quantize_weight_int8_per_channel(weight)?;
        Ok(Self {
            shape: weight.dims2()?,
            device: weight.device().clone(),
            w_i8: Some(qw.q),
            w_staged: None,
            scale_w: WeightScale::PerChannel(qw.scale),
            bias,
            lt,
            ondevice_dequant: false, // from-dense (no staged weight) uses the host fold (tests)
            scale_w_dev: None,
        })
    }

    /// **Per-output-channel int8 straight from the on-disk parts** (sc-9300, the ConvRot consume path):
    /// `w_i8` is the checkpoint's `(N, K)` int8 codes (carried in any dtype the caller narrows at the
    /// stage), `scale_w` its `[N]` per-output-row `weight_scale`. No re-quantization — the stored codes
    /// and their row scales are used as-is. (For a ConvRot checkpoint the codes are a *rotated* weight,
    /// needing the online `x·R` leg upstream — sc-9601.)
    pub fn from_per_channel_parts(
        w_i8: Tensor,
        scale_w: Vec<f32>,
        bias: Option<Tensor>,
        lt: Arc<CublasLt>,
    ) -> Result<Self> {
        let n = w_i8.dims2()?.0;
        if scale_w.len() != n {
            candle_core::bail!(
                "Int8Linear::from_per_channel_parts: scale_w len {} != weight rows {n}",
                scale_w.len()
            );
        }
        // Pre-stage the codes to a resident native-`i8` device buffer (1 byte/elem) so the 224
        // projections of a 12B DiT don't hold their codes as 8×-larger I64 tensors on the GPU.
        let w_staged = Some(lt.stage_int8(&w_i8)?);
        // Probe once whether the on-device int32→f32 dequant fast path is available (sc-9601).
        let ondevice_dequant = lt.supports_ondevice_int8_dequant();
        let scale_w_dev = if ondevice_dequant {
            Some(Tensor::from_vec(scale_w.clone(), (1, n), &lt.device())?)
        } else {
            None
        };
        Ok(Self {
            shape: w_i8.dims2()?,
            device: lt.device(),
            w_i8: None,
            w_staged,
            scale_w: WeightScale::PerChannel(scale_w),
            bias,
            lt,
            ondevice_dequant,
            scale_w_dev,
        })
    }
    /// Exact I8 byte-pattern parts, one staged compact base and resident F32 scales.
    /// The source map can be dropped immediately: this retains no dense or host code copy.
    pub fn from_native_bytes(
        codes: &Tensor,
        scales: Tensor,
        bias: Option<Tensor>,
        lt: Arc<CublasLt>,
    ) -> Result<Self> {
        let (n, _) = codes.dims2()?;
        if scales.dtype() != candle_core::DType::F32 || scales.dims() != [n, 1] {
            candle_core::bail!("native INT8 requires F32 [out,1] scales");
        }
        let w_staged = Some(lt.stage_int8_bytes(codes)?);
        Ok(Self {
            shape: codes.dims2()?,
            device: codes.device().clone(),
            w_i8: None,
            w_staged,
            scale_w: WeightScale::Kitchen(scales.reshape((1, n))?.to_device(codes.device())?),
            bias,
            lt,
            ondevice_dequant: true,
            scale_w_dev: None,
        })
    }

    /// Decode just the requested signed rows of a Kitchen matrix in its stored basis.
    pub(crate) fn gather_kitchen_rows(&self, ids: &Tensor) -> Result<Tensor> {
        let (Some(staged), WeightScale::Kitchen(scales)) = (&self.w_staged, &self.scale_w) else {
            candle_core::bail!("row lookup requires native Kitchen codes and per-row scales");
        };
        let ids = ids.flatten_all()?.contiguous()?;
        let codes = staged
            .codes()
            .reshape(self.shape)?
            .index_select(&ids, 0)?
            .to_dtype(candle_core::DType::F32)?;
        let sign = codes.ge(128f32)?.to_dtype(candle_core::DType::F32)?;
        let signed = codes.sub(&sign.affine(256., 0.)?)?;
        signed.broadcast_mul(&scales.reshape((self.shape.0, 1))?.index_select(&ids, 0)?)
    }

    /// The cuBLASLt handle this projection runs on.
    pub(crate) fn context(&self) -> &Arc<CublasLt> {
        &self.lt
    }

    /// Kitchen's per-token quantization, exact int32 cuBLASLt GEMM and FP32 epilogue.
    /// Bias is added BEFORE the one output-dtype rounding. No host-fold fallback.
    pub fn forward_kitchen(&self, rotated: &Tensor, dtype: candle_core::DType) -> Result<Tensor> {
        self.forward_kitchen_with_bias(rotated, dtype, self.bias.as_ref())
    }
    pub fn forward_kitchen_with_bias(
        &self,
        rotated: &Tensor,
        dtype: candle_core::DType,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (qx, sx) = self.lt.quantize_kitchen_int8(rotated, dtype)?;
        self.forward_kitchen_quantized(&qx, &sx, dtype, bias)
    }

    /// The exact int32 GEMM and the one-launch FP32 epilogue over an already quantized activation.
    /// `bias: None` uses the projection's own bias.
    pub fn forward_kitchen_quantized(
        &self,
        qx: &super::cublaslt::DevInt8,
        sx: &Tensor,
        dtype: candle_core::DType,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let WeightScale::Kitchen(sw) = &self.scale_w else {
            candle_core::bail!("not a native Kitchen INT8 projection")
        };
        let w = self
            .w_staged
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("native INT8 weight is not staged".into()))?;
        // The bias is rounded to the activation dtype first, then added in FP32.
        let bias = bias
            .or(self.bias.as_ref())
            .map(|b| {
                b.to_dtype(dtype)?
                    .to_dtype(candle_core::DType::F32)?
                    .contiguous()
            })
            .transpose()?;
        crate::convrot_int8::CONVROT_GEMM_PATH.dispatch(
            || {
                let ops = crate::int8_gemm::Int8GemmOperands {
                    qx: qx.codes(),
                    xs: sx,
                    weight: w.codes(),
                    weight_dims: self.shape,
                    s_channel: sw,
                    bias: bias.as_ref(),
                };
                match crate::int8_gemm::int8_gemm(&ops, dtype) {
                    Ok(y) => Ok(crate::fused_path::Attempt::Fused(y)),
                    Err(e) => e.declined(),
                }
            },
            || {
                let acc = self.lt.matmul_int8_staged(w, qx)?;
                self.lt
                    .kitchen_int8_epilogue(&acc, sx, sw, bias.as_ref(), dtype)
            },
        )
    }

    /// `x: (..., K)` → bf16 `(..., N)`, the activation quantized dynamically per call.
    ///
    /// The resident per-channel projection with the on-device fold (the ConvRot consume path)
    /// runs the fused activation quantizer (SW-6126, [`ACT_QUANT_INT8_PATH`]): i8 bytes and the
    /// scale written on the device, the fold against the resident row scale — no host transfer and
    /// no stream synchronization in the forward, and the same bf16 output as the reference (the
    /// candle op chain, a host scale and a per-call row upload). The other forms keep their host
    /// fold (they read the int32 accumulate back by design) and quantize through
    /// [`quantize_activation_int8`], which is itself fused on CUDA.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (flat, restore) = flatten_tokens(x)?;
        if let (WeightScale::PerChannel(s), Some(w), Some(sw), true) = (
            &self.scale_w,
            &self.w_staged,
            &self.scale_w_dev,
            self.ondevice_dequant,
        ) {
            let y = ACT_QUANT_INT8_PATH.dispatch(
                || {
                    fused_int8(&flat, Int8Output::I8Bytes)?.try_map(|q| {
                        let xq = self.lt.stage_int8_bytes(&q.codes)?;
                        self.lt
                            .matmul_int8_per_channel_staged_ondevice_device_scales(
                                w, sw, &xq, &q.scale,
                            )
                    })
                },
                || {
                    let qx = quantize_activation_int8_reference(&flat)?;
                    self.lt
                        .matmul_int8_per_channel_staged_ondevice(w, s, &qx.q, qx.scale)
                },
            )?;
            return self.finish(restore(y)?);
        }
        let qx = quantize_activation_int8(&flat)?;
        let y = match (&self.scale_w, &self.w_staged) {
            (WeightScale::PerChannel(s), Some(w)) if self.ondevice_dequant => self
                .lt
                .matmul_int8_per_channel_staged_ondevice(w, s, &qx.q, qx.scale)?,
            (WeightScale::PerChannel(s), Some(w)) => self
                .lt
                .matmul_int8_per_channel_staged(w, s, &qx.q, qx.scale)?,
            (WeightScale::PerChannel(s), None) => {
                self.lt
                    .matmul_int8_per_channel(self.unstaged_weight()?, s, &qx.q, qx.scale)?
            }
            (WeightScale::PerTensor(s), _) => {
                self.lt
                    .matmul_int8(self.unstaged_weight()?, *s, &qx.q, qx.scale)?
            }
            (WeightScale::Kitchen(_), _) => {
                candle_core::bail!("Kitchen INT8 must use forward_kitchen")
            }
        };
        self.finish(restore(y)?)
    }

    fn unstaged_weight(&self) -> Result<&Tensor> {
        self.w_i8
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Int8Linear: missing unstaged weight".into()))
    }

    /// Add the bias (in the output dtype).
    fn finish(&self, y: Tensor) -> Result<Tensor> {
        match &self.bias {
            Some(b) => __model_proof_output!(y.broadcast_add(&b.to_dtype(y.dtype())?)),
            None => Ok(y),
        }
    }
}

use crate::fp8_linear::flatten_tokens;
