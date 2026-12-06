//! Shared SAM3 leaf helpers for the candle port: a safetensors weight map ([`Weights`]), a
//! per-last-dim [`Linear`], NHWC↔NCHW conv wrappers, and a small no-mask [`sdpa`] / [`layer_norm`].
//! The candle twin of how `mlx-gen-sam3` uses `mlx_gen::weights::Weights` + `AdaptableLinear`.
//!
//! Layout: SAM3 loads the RAW `facebook/sam3` torch checkpoint, whose conv kernels are OIHW
//! (`conv2d`) / IOHW (`conv_transpose2d`) — already candle-native — so we DON'T permute kernels (the
//! MLX side does, because MLX convs are OHWI). We only transpose *activations* NHWC↔NCHW around each
//! conv so the transformer body stays channels-last and mirrors the MLX modules line-by-line.

use candle_gen::quant::ComponentFold;
#[cfg(test)]
use std::collections::HashMap;
use std::path::Path;

#[cfg(test)]
use candle_gen::candle_core::safetensors;
use candle_gen::candle_core::{DType, Device, Tensor, D};
use candle_gen::candle_nn::ops::softmax;
use candle_gen::candle_nn::{GroupNorm, LayerNorm, Module};
use candle_gen::gen_core::Quant;
use candle_gen::quant::{DenseLinear, QLinear};
use candle_gen::CandleError;
use candle_gen::Result;

use crate::precision::Sam3Precision;

fn validate_weights_dtype(dtype: DType) -> Result<()> {
    if matches!(dtype, DType::F32 | DType::BF16) {
        return Ok(());
    }
    Err(CandleError::Msg(format!(
        "candle-gen-sam3: unsupported compute dtype {dtype:?} (expected F32 or BF16)"
    )))
}

/// Keys loaded directly in native F32 from disk even under BF16 compute (<0.1% of model bytes):
/// scale-sensitive LayerNorms/GroupNorms, DETR `reference_points`, tiny coordinate/presence/BoxRPB
/// regression heads, and tracker random-Gaussian positional tables. Keeping them unrounded in F32
/// prevents 7-bit BF16 mantissa truncation on box coordinates and norm affine scales.
fn sam3_sensitive_f32_key(key: &str) -> bool {
    if key.contains("text_encoder") {
        return false;
    }
    key.contains("layer_norm")
        || key.contains(".norms.")
        || key.contains("out_norm")
        || key.contains("prompt_cross_attn_norm")
        || key.contains("reference_points")
        || key.contains(".box_head.")
        || key.contains(".presence_head.")
        || key.contains(".box_rpb_embed_")
        || key.contains("positional_embedding")
}

fn coerce_tensor_dtype(tensor: Tensor, target: DType) -> Result<Tensor> {
    if tensor.dtype() == target {
        return Ok(tensor);
    }
    Ok(tensor
        .to_device(&Device::Cpu)?
        .to_dtype(target)?
        .to_device(tensor.device())?)
}

/// A loaded SAM3 weight map.
///
/// [`Self::from_file`] and [`Self::from_dir`] load dense F32 for backwards compatibility with the
/// F32 parity oracle. Use [`Self::from_file_with_precision`] / [`Self::from_dir_with_precision`]
/// (or [`Self::from_file_dtype`] / [`Self::from_dir_dtype`]) to load BF16 compute weights for
/// ~2× VRAM reduction and CUDA BF16 Tensor Core acceleration (OPT-24 / SW-7451).
pub struct Weights(candle_gen::Weights, DType);

impl Weights {
    /// Load a single `.safetensors` checkpoint in F32 (dense reference precision).
    pub fn from_file(path: impl AsRef<Path>, dev: &Device) -> Result<Self> {
        Self::from_file_dtype(path, dev, DType::F32)
    }

    /// Load a sharded checkpoint directory in F32 (dense reference precision).
    pub fn from_dir(path: impl AsRef<Path>, dev: &Device) -> Result<Self> {
        Self::from_dir_dtype(path, dev, DType::F32)
    }

    /// Load a single `.safetensors` checkpoint coerced to `dtype` (`DType::F32` or `DType::BF16`).
    pub fn from_file_dtype(path: impl AsRef<Path>, dev: &Device, dtype: DType) -> Result<Self> {
        validate_weights_dtype(dtype)?;
        let inner = if dtype == DType::BF16 {
            candle_gen::Weights::from_file_with_key_dtype(path.as_ref(), dev, dtype, |k| {
                sam3_sensitive_f32_key(k).then_some(DType::F32)
            })?
        } else {
            candle_gen::Weights::from_file(path.as_ref(), dev, dtype)?
        };
        Ok(Self(inner, dtype))
    }

    /// Load a sharded checkpoint directory coerced to `dtype` (`DType::F32` or `DType::BF16`).
    pub fn from_dir_dtype(path: impl AsRef<Path>, dev: &Device, dtype: DType) -> Result<Self> {
        validate_weights_dtype(dtype)?;
        let files = candle_gen::sorted_safetensors(path.as_ref(), "sam3")?;
        let inner = if dtype == DType::BF16 {
            candle_gen::Weights::from_files_with_key_dtype(&files, dev, dtype, |k| {
                sam3_sensitive_f32_key(k).then_some(DType::F32)
            })?
        } else {
            candle_gen::Weights::from_files(&files, dev, dtype)?
        };
        Ok(Self(inner, dtype))
    }

    /// Load a single `.safetensors` checkpoint using the effective compute dtype for `precision`
    /// on `dev` (`precision.effective_for_device(dev).compute_dtype()`).
    pub fn from_file_with_precision(
        path: impl AsRef<Path>,
        dev: &Device,
        precision: Sam3Precision,
    ) -> Result<Self> {
        Self::from_file_dtype(
            path,
            dev,
            precision.effective_for_device(dev).compute_dtype(),
        )
    }

    /// Load a sharded checkpoint directory using the effective compute dtype for `precision` on
    /// `dev` (`precision.effective_for_device(dev).compute_dtype()`).
    pub fn from_dir_with_precision(
        path: impl AsRef<Path>,
        dev: &Device,
        precision: Sam3Precision,
    ) -> Result<Self> {
        Self::from_dir_dtype(
            path,
            dev,
            precision.effective_for_device(dev).compute_dtype(),
        )
    }

    /// Compute dtype of tensors loaded from this weight map (`DType::F32` or `DType::BF16`).
    pub fn dtype(&self) -> DType {
        self.1
    }

    /// Device this weight map is resident on (`None` only for an empty map).
    pub fn device(&self) -> Option<&Device> {
        self.0.device()
    }

    /// Fetch `key` coerced to this weight map's compute [`Self::dtype`].
    pub fn require(&self, key: &str) -> Result<Tensor> {
        let tensor = self.0.require(key)?;
        coerce_tensor_dtype(tensor, self.1)
    }

    /// Fetch `key` coerced to `DType::F32` (for scale-sensitive norms, reference points, and
    /// small positional tables that accumulate in F32 even under BF16 compute).
    pub fn require_f32(&self, key: &str) -> Result<Tensor> {
        let tensor = self.0.require(key)?;
        coerce_tensor_dtype(tensor, DType::F32)
    }

    pub fn get(&self, key: &str) -> Option<Tensor> {
        self.0
            .contains(key)
            .then(|| self.require(key).ok())
            .flatten()
    }

    pub(crate) fn inner(&self) -> &candle_gen::Weights {
        &self.0
    }
}

/// Validate that `w` satisfies `precision` (accounting for device fallback via
/// [`Sam3Precision::effective_for_device`]) and return the resolved effective precision.
///
/// Accepts either `effective.compute_dtype()` (the paired [`Weights::from_file_with_precision`] /
/// [`Weights::from_dir_with_precision`] CPU/Metal fallback) or `precision.compute_dtype()`
/// (explicit CPU BF16 weights loaded via [`Weights::from_file_dtype`] for deterministic parity
/// proofs), while rejecting genuine mismatches such as BF16 weights with `Sam3Precision::F32` or
/// F32 weights with `Sam3Precision::Bf16` on CUDA.
pub(crate) fn validate_weights_for_precision(
    w: &Weights,
    precision: Sam3Precision,
    component: &str,
) -> Result<Sam3Precision> {
    let effective = w
        .device()
        .map_or(precision, |d| precision.effective_for_device(d));
    if w.dtype() != effective.compute_dtype() && w.dtype() != precision.compute_dtype() {
        return Err(CandleError::Msg(format!(
            "{component} precision {precision:?} expects weights in {:?}, got {:?}",
            effective.compute_dtype(),
            w.dtype()
        )));
    }
    Ok(effective)
}

/// Exact storage bytes for a single dense tensor.
pub(crate) fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count().saturating_mul(t.dtype().size_in_bytes())
}

/// `"{prefix}.{leaf}"` (or just `leaf` when `prefix` is empty) — the empty-prefix-aware key join
/// (mirrors `mlx-gen-sam3`'s `util::join`).
pub(crate) fn join(prefix: &str, leaf: &str) -> String {
    if prefix.is_empty() {
        leaf.to_string()
    } else {
        format!("{prefix}.{leaf}")
    }
}

/// A linear over the LAST dim — **dense** (the loaded `[out, in]` weight, pre-transposed to `[in, out]`
/// at load) or **GGUF-quantized** (candle's int8 `QMatMul` over `Q4_0`/`Q8_0` blocks + the
/// full-precision bias). Applies to any `[.., in]` tensor by flattening the leading dims (robust for
/// both the NHWC `[b,H,W,C]` projections and the `[b,nh,seq,hd]` head tensors the SAM3 modules feed it).
/// Built dense via [`Self::load`]; folded to quantized in place by [`Self::quantize`] (sc-6246, the
/// candle twin of the MLX `AdaptableLinear` quant path).
///
/// **Thin newtype over the shared [`candle_gen::quant::QLinear`] seam (F-025 / sc-9005).** SAM3 was
/// one of four drifted copies of the `Dense|Quantized` Linear; the seam now lives once in `candle-gen`.
/// SAM3's load-bearing behaviors are preserved as explicit knobs: the **pre-transposed** dense layout
/// (sc-8997/F-017), candle's **int8 `QMatMul`** matmul ([`MatmulStrategy::Int8Fast`] — SAM3's heads
/// tolerate it; the PE vision ViT backbone that would overflow GGUF's f16 q8_1 block scale runs dense
/// by default), the **`in_features % 32` skip** predicate (leaves the `2→256`/`4→256`/`258→256`
/// projections dense), the **leading-dim flatten**, and **dtype cast-back** (so Q8-quantized heads
/// compose seamlessly with both F32 and BF16 compute graphs).
/// `Clone` is cheap (the shared seam is `Arc`-backed) — the video model clones the backbone to
/// quantize it once and share the result (F-028).
#[derive(Clone)]
pub(crate) struct Linear(QLinear);

impl Linear {
    /// Load `{name}.weight` (+ optional `{name}.bias`) as a dense projection, pre-transposed to
    /// `[in, out]` (sc-8997/F-017) — the SAM3 dense layout the shared seam's [`DenseLinear::Transposed`]
    /// arm carries.
    pub fn load(w: &Weights, name: &str) -> Result<Self> {
        let bias = w.0.contains(&format!("{name}.bias"));
        if let Some(layer) = w.0.native_linear(name, bias)? {
            return Ok(Self(QLinear::from_dense(DenseLinear::Linear(layer))));
        }
        let weight = w.require(&format!("{name}.weight"))?;
        Ok(Self(QLinear::from_dense(DenseLinear::Transposed {
            weight_t: weight.t()?.contiguous()?,
            bias: w.get(&format!("{name}.bias")),
        })))
    }

    /// Load `{name}.weight` (+ optional `{name}.bias`) as a dense F32 projection regardless of
    /// `w.dtype()` — used for tiny coordinate-regression heads (`box_head`, `presence_head`,
    /// `box_rpb`) where F32 precision keeps box IoU >= 0.998 at <0.1% VRAM cost.
    pub fn load_f32(w: &Weights, name: &str) -> Result<Self> {
        let weight = w.require_f32(&format!("{name}.weight"))?;
        let bias =
            w.0.contains(&format!("{name}.bias"))
                .then(|| w.require_f32(&format!("{name}.bias")))
                .transpose()?;
        Ok(Self(QLinear::from_dense(DenseLinear::Transposed {
            weight_t: weight.t()?.contiguous()?,
            bias,
        })))
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.device().is_cpu() && x.dtype() == DType::BF16 {
            let y = __model_proof_output!(self
                .0
                .forward_upcast(&x.to_dtype(DType::F32)?)?
                .to_dtype(DType::BF16))?;
            return Ok(y);
        }
        Ok(__model_proof_output!(self.0.forward(x))?)
    }

    /// Resident storage bytes for this projection's weight (dense or quantized).
    pub(crate) fn resident_weight_bytes(&self) -> usize {
        self.0.resident_weight_bytes()
    }

    /// Whether this projection has been folded to a quantized weight.
    #[cfg(test)]
    pub(crate) fn is_quantized(&self) -> bool {
        self.0.is_quantized()
    }

    /// Fold a dense projection to `Q4_0`/`Q8_0` in place **iff** `in_features % 32 == 0` (else it stays
    /// dense — the reference predicate). Uses candle's int8 `QMatMul` forward, flattens the leading
    /// dims, and casts back to the input activation dtype (zero-cost no-op for F32, seamless for
    /// BF16 selective-Q8). The weight is quantized on the CPU and placed back on its original device;
    /// the bias is promoted to f32. Idempotent.
    ///
    /// NOTE: SAM3's PE vision ViT backbone must NOT be GGUF-quantized (`sc-6361`) — its massive
    /// activations overflow GGUF's f16 q8_1 block scale (amax/127 → inf → NaN) on ANY device. Use
    /// `quantize_selective` / `Sam3Precision::Bf16SelectiveQ8` so the backbone stays dense BF16
    /// while the heads fold cleanly to Q8.
    pub fn quantize(&mut self, quant: Quant) -> Result<()> {
        // skip_indivisible = true (the `% 32` predicate), flatten_leading = true, cast_back = true.
        self.0.quantize_component(
            quant,
            ComponentFold::Int8Fast {
                skip_indivisible: true,
                flatten_leading: true,
                cast_back: true,
            },
        )?;
        Ok(())
    }
}

/// LayerNorm over the last dim with explicit weight/bias (eps as the reference's f64).
///
/// Runs in `w.dtype()` (F32 when norm weights are loaded via [`Weights::require_f32`]) and casts
/// back to `x.dtype()`. Zero-copy no-op when `x.dtype() == w.dtype()`.
pub(crate) fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let in_dtype = x.dtype();
    let norm_dtype = w.dtype();
    let x_in = if in_dtype == norm_dtype {
        x.clone()
    } else {
        x.to_dtype(norm_dtype)?
    };
    let ln = LayerNorm::new(w.clone(), b.clone(), eps);
    let out = __model_proof_output!(ln.forward(&x_in))?;
    if out.dtype() == in_dtype {
        Ok(out)
    } else {
        Ok(out.to_dtype(in_dtype)?)
    }
}

/// Scaled-dot-product attention, no mask. `q`/`k`/`v`: `[b, nh, seq, hd]` → `[b, nh, seq, hd]`.
pub(crate) fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    sdpa_masked(q, k, v, scale, None)
}

/// Scaled-dot-product attention with an optional **additive** mask, broadcast onto the
/// `[b, nh, seq_q, seq_k]` scores before softmax (`-1e9` at blocked positions, `0` elsewhere — the
/// CLIP causal+key-padding convention). `q`/`k`/`v`: `[b, nh, seq, hd]`; `mask`: any shape that
/// broadcasts to the scores (e.g. `[1, 1, seq_q, seq_k]`). Mirrors the reference / MLX
/// `scaled_dot_product_attention(..., mask, None)`.
///
/// Unmasked BF16 attention on CUDA routes through FlashAttention inside
/// [`candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted`]. For masked or
/// materialized attention in BF16/F16, softmax accumulates in F32 to preserve full precision.
pub(crate) fn sdpa_masked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    if q.device().is_cpu() && q.dtype() == DType::BF16 {
        let q32 = q.to_dtype(DType::F32)?;
        let k32 = k.to_dtype(DType::F32)?;
        let v32 = v.to_dtype(DType::F32)?;
        let m32 = mask.map(|m| m.to_dtype(DType::F32)).transpose()?;
        let out = sdpa_masked(&q32, &k32, &v32, scale, m32.as_ref())?;
        return Ok(out.to_dtype(DType::BF16)?);
    }
    let mask_cast = match mask {
        Some(m) if m.dtype() != q.dtype() => Some(m.to_dtype(q.dtype())?),
        _ => None,
    };
    let mask_ref = mask_cast.as_ref().or(mask);
    let sm = |s: &Tensor| {
        if s.dtype() == DType::F32 {
            softmax(s, D::Minus1)
        } else {
            softmax(&s.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(s.dtype())
        }
    };
    if q.track_op() || k.track_op() || v.track_op() {
        Ok(
            candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted_materialized(
                q,
                k,
                v,
                scale,
                mask_ref,
                sm,
                candle_gen::ATTN_SCORES_BUDGET,
            )?,
        )
    } else {
        Ok(
            candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
                q,
                k,
                v,
                scale,
                mask_ref,
                sm,
                candle_gen::ATTN_SCORES_BUDGET,
            )?,
        )
    }
}

/// Matrix multiply that matches CUDA BF16 Tensor Core semantics (`BF16 -> F32 accum -> BF16`) on
/// `Device::Cpu` where Candle's `gemm` lacks native BF16 kernels; zero-overhead direct `matmul`
/// on CUDA/Metal and for F32.
pub(crate) fn matmul_bf16_safe(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    if lhs.device().is_cpu() && lhs.dtype() == DType::BF16 {
        return Ok(lhs
            .to_dtype(DType::F32)?
            .matmul(&rhs.to_dtype(DType::F32)?)?
            .to_dtype(DType::BF16)?);
    }
    Ok(lhs.matmul(rhs)?)
}

/// NCHW `conv2d` with BF16 CPU fallback matching CUDA cuDNN `PSEUDO_BFLOAT16_CONFIG` (F32 accum
/// -> BF16 output). Zero overhead on CUDA or F32.
pub(crate) fn conv2d_nchw(
    x: &Tensor,
    w: &Tensor,
    padding: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Result<Tensor> {
    if x.device().is_cpu() && x.dtype() == DType::BF16 {
        let y = x.to_dtype(DType::F32)?.conv2d(
            &w.to_dtype(DType::F32)?,
            padding,
            stride,
            dilation,
            groups,
        )?;
        return Ok(y.to_dtype(DType::BF16)?);
    }
    Ok(x.conv2d(w, padding, stride, dilation, groups)?)
}

/// `conv2d` on an NHWC activation with a torch-native OIHW kernel (loaded as-is). Transposes
/// NHWC→NCHW, runs candle `conv2d`, adds the optional `[O]` bias, transposes back to NHWC.
pub(crate) fn conv2d_nhwc(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
) -> Result<Tensor> {
    let xc = x.permute([0, 3, 1, 2])?.contiguous()?; // NHWC → NCHW
    let mut y = conv2d_nchw(&xc, w, padding, stride, 1, 1)?; // [N, O, H', W']
    if let Some(b) = bias {
        y = y.broadcast_add(&b.reshape((1, b.elem_count(), 1, 1))?)?;
    }
    Ok(y.permute([0, 2, 3, 1])?.contiguous()?) // NCHW → NHWC
}

/// `conv2d` on an NHWC activation with a torch-native OIHW kernel and an explicit `groups`. The
/// depthwise case (`groups == channels`, kernel `[C, 1, k, k]`) is the memory encoder's ConvNeXt 7×7;
/// `groups == 1` falls back to plain [`conv2d_nhwc`]. Bias is `[O]`.
pub(crate) fn conv2d_nhwc_grouped(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
    groups: usize,
) -> Result<Tensor> {
    let xc = x.permute([0, 3, 1, 2])?.contiguous()?; // NHWC → NCHW
    let mut y = conv2d_nchw(&xc, w, padding, stride, 1, groups)?; // [N, O, H', W']
    if let Some(b) = bias {
        y = y.broadcast_add(&b.reshape((1, b.elem_count(), 1, 1))?)?;
    }
    Ok(y.permute([0, 2, 3, 1])?.contiguous()?) // NCHW → NHWC
}

/// `conv_transpose2d` on an NHWC activation with a torch-native IOHW kernel (loaded as-is), pad 0 /
/// output_pad 0, plus the `[O]` bias.
pub(crate) fn conv_transpose2d_nhwc(
    x: &Tensor,
    w: &Tensor,
    bias: &Tensor,
    stride: usize,
) -> Result<Tensor> {
    let xc = x.permute([0, 3, 1, 2])?.contiguous()?;
    let y = if xc.device().is_cpu() && xc.dtype() == DType::BF16 {
        xc.to_dtype(DType::F32)?
            .conv_transpose2d(&w.to_dtype(DType::F32)?, 0, 0, stride, 1)?
            .to_dtype(DType::BF16)?
    } else {
        xc.conv_transpose2d(w, 0, 0, stride, 1)? // padding, output_padding, stride, dilation
    };
    let y = y.broadcast_add(&bias.reshape((1, bias.elem_count(), 1, 1))?)?;
    Ok(y.permute([0, 2, 3, 1])?.contiguous()?)
}

/// `k×k` max-pool (stride `k`) on an NHWC activation.
pub(crate) fn maxpool2d_nhwc(x: &Tensor, k: usize) -> Result<Tensor> {
    let xc = x.permute([0, 3, 1, 2])?.contiguous()?;
    let y = xc.max_pool2d(k)?;
    Ok(y.permute([0, 2, 3, 1])?.contiguous()?)
}

/// GroupNorm over an NHWC activation (the mask decoder runs channels-last). candle's [`GroupNorm`]
/// normalizes channel-dim-1 (NCHW), so transpose NHWC→NCHW, normalize, transpose back. The channel
/// count is read from the activation; `weight`/`bias` are the `[C]` affine params. Runs in
/// `weight.dtype()` (F32 when loaded via [`Weights::require_f32`]) and casts back to `x.dtype()`.
pub(crate) fn group_norm_nhwc(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    num_groups: usize,
    eps: f64,
) -> Result<Tensor> {
    let in_dtype = x.dtype();
    let norm_dtype = weight.dtype();
    let xc = x.permute([0, 3, 1, 2])?.contiguous()?; // NHWC → NCHW
    let xc_in = if in_dtype == norm_dtype {
        xc
    } else {
        xc.to_dtype(norm_dtype)?
    };
    let c = xc_in.dim(1)?;
    let gn = GroupNorm::new(weight.clone(), bias.clone(), c, num_groups, eps)?;
    let out = __model_proof_output!(gn.forward(&xc_in))?;
    let out = if out.dtype() == in_dtype {
        out
    } else {
        out.to_dtype(in_dtype)?
    };
    Ok(out.permute([0, 2, 3, 1])?.contiguous()?) // NCHW → NHWC
}

/// Nearest-neighbour `factor`× upsample of an NHWC activation (the FPN pixel decoder's 2× upsample).
/// candle's `upsample_nearest2d` works on the trailing two (NCHW H/W) dims, so transpose around it.
pub(crate) fn upsample_nearest2d_nhwc(x: &Tensor, factor: usize) -> Result<Tensor> {
    let xc = x.permute([0, 3, 1, 2])?.contiguous()?; // NHWC → NCHW
    let (_, _, h, w) = xc.dims4()?;
    let y = xc.upsample_nearest2d(h * factor, w * factor)?;
    Ok(y.permute([0, 2, 3, 1])?.contiguous()?) // NCHW → NHWC
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::testkit::tensor_cosine;

    fn dense(w: &Tensor, b: Option<&Tensor>) -> Linear {
        Linear(QLinear::from_dense(DenseLinear::Transposed {
            weight_t: w.t().unwrap().contiguous().unwrap(),
            bias: b.cloned(),
        }))
    }

    /// A `[64, 32]` projection (in=32 = one Q4_0/Q8_0 block per row) quantizes and forwards
    /// near-losslessly at Q8 / coherently at Q4 vs the dense f32 result — the per-linear analog of the
    /// weights-gated full-model quant smoke, runnable on CPU with no weights.
    fn quant_roundtrip(quant: Quant, min_cos: f32) {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1f32, (64, 32), &dev).unwrap();
        let b = Tensor::randn(0f32, 1f32, (64,), &dev).unwrap();
        let mut lin = dense(&w, Some(&b));
        let x = Tensor::randn(0f32, 1f32, (4, 32), &dev).unwrap();
        let dense_out = lin.forward(&x).unwrap();
        lin.quantize(quant).unwrap();
        assert!(lin.0.is_quantized(), "must be quantized");
        assert_eq!(
            lin.0.matmul_strategy(),
            Some(candle_gen::quant::MatmulStrategy::Int8Fast),
            "SAM3 uses candle's int8 QMatMul forward"
        );
        let q_out = lin.forward(&x).unwrap();
        let cos = tensor_cosine(&dense_out, &q_out) as f32;
        assert!(cos > min_cos, "{quant:?} cosine {cos:.5} ≤ {min_cos}");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q8_linear_is_near_lossless() {
        quant_roundtrip(Quant::Q8, 0.999);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED common::tests::q8_linear_is_near_lossless");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn q4_linear_stays_coherent() {
        quant_roundtrip(Quant::Q4, 0.95);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED common::tests::q4_linear_stays_coherent");
    }

    /// Write a single-tensor `.safetensors` file (`name -> [value]`, f32) at `path`.
    fn write_shard(path: &Path, name: &str, value: f32) {
        let t = Tensor::new(&[value], &Device::Cpu).unwrap();
        let mut m = HashMap::new();
        m.insert(name.to_string(), t);
        safetensors::save(&m, path).unwrap();
    }

    fn scratch_dir(tmp: &tempfile::TempDir, tag: &str) -> std::path::PathBuf {
        let d = tmp.path().join(format!("candle_gen_sam3_common_{tag}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Two shards with DISJOINT keys merge cleanly into the full key union (no false positive) — the
    /// normal sharded-checkpoint path is preserved byte-for-byte (F-064 / sc-9050).
    #[test]
    fn from_dir_merges_disjoint_shards_into_key_union() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "union");
        write_shard(
            &dir.join("model-00001-of-00002.safetensors"),
            "a.weight",
            1.0,
        );
        write_shard(
            &dir.join("model-00002-of-00002.safetensors"),
            "b.weight",
            2.0,
        );

        let w = Weights::from_dir(&dir, &Device::Cpu).unwrap();
        assert_eq!(
            w.require("a.weight").unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0]
        );
        assert_eq!(
            w.require("b.weight").unwrap().to_vec1::<f32>().unwrap(),
            vec![2.0]
        );
        assert!(w.get("missing").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two shards that BOTH define the same key are detected and surfaced as a descriptive error naming
    /// the offending key and shard file, instead of silently overwriting (F-064 / sc-9050).
    #[test]
    fn from_dir_errors_on_cross_shard_duplicate_key() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = scratch_dir(&tmp, "dup");
        write_shard(
            &dir.join("model-00001-of-00002.safetensors"),
            "dup.weight",
            1.0,
        );
        // A stray / mis-sharded second file redefines the same key.
        write_shard(
            &dir.join("model-00002-of-00002.safetensors"),
            "dup.weight",
            2.0,
        );

        match Weights::from_dir(&dir, &Device::Cpu) {
            Err(CandleError::Msg(m)) => {
                assert!(m.contains("duplicate tensor key"), "got: {m}");
                assert!(m.contains("dup.weight"), "must name the key, got: {m}");
                assert!(
                    m.contains("model-00002-of-00002.safetensors"),
                    "must name the shard, got: {m}"
                );
            }
            Err(other) => panic!("expected a crafted duplicate-key Msg error, got: {other:?}"),
            Ok(_) => panic!("expected an error on a cross-shard duplicate key, got Ok"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A linear whose contraction is not a multiple of 32 (in=20) stays dense (the reference
    /// predicate that keeps SAM3's `2→256` / `4→256` / `258→256` projections full-precision), and
    /// `quantize` is idempotent on an already-quantized linear.
    #[test]
    fn quantize_skips_odd_contraction_and_is_idempotent() {
        let dev = Device::Cpu;
        let odd = Tensor::randn(0f32, 1f32, (64, 20), &dev).unwrap();
        let mut lin = dense(&odd, None);
        lin.quantize(Quant::Q8).unwrap();
        assert!(!lin.0.is_quantized(), "in=20 stays dense");

        let w = Tensor::randn(0f32, 1f32, (64, 32), &dev).unwrap();
        let mut q = dense(&w, None);
        q.quantize(Quant::Q8).unwrap();
        q.quantize(Quant::Q8).unwrap(); // idempotent, must not error
        assert!(q.0.is_quantized());
    }

    #[test]
    fn from_file_with_precision_loads_expected_dtype_and_require_f32() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("sam3_precision_dtype.safetensors");
        write_shard(&path, "w.weight", 1.5);

        // On CPU, `from_file_with_precision(..., Bf16)` cleanly falls back to F32.
        let fallback_w =
            Weights::from_file_with_precision(&path, &Device::Cpu, Sam3Precision::Bf16).unwrap();
        assert_eq!(fallback_w.dtype(), DType::F32);
        assert!(matches!(fallback_w.device(), Some(Device::Cpu)));
        assert_eq!(fallback_w.require("w.weight").unwrap().dtype(), DType::F32);

        // Explicit `from_file_dtype(..., BF16)` loads BF16 directly while `require_f32` upcasts,
        // and sensitive F32 keys (e.g. DETR `reference_points` and mask `prompt_cross_attn_norm`)
        // stay full unrounded F32 on load.
        let bf16_w = Weights::from_file_dtype(&path, &Device::Cpu, DType::BF16).unwrap();
        assert_eq!(bf16_w.dtype(), DType::BF16);
        assert!(matches!(bf16_w.device(), Some(Device::Cpu)));
        assert_eq!(bf16_w.require("w.weight").unwrap().dtype(), DType::BF16);
        assert_eq!(bf16_w.require_f32("w.weight").unwrap().dtype(), DType::F32);

        let mixed_path = tmp.path().join("sam3_sensitive_f32.safetensors");
        let mut mixed = HashMap::new();
        // -0.6000000 rounds to -0.6015625 if sent through BF16; sensitive keys stay exact F32.
        mixed.insert(
            "detector_model.detr_decoder.reference_points.weight".to_string(),
            Tensor::new(&[-0.6f32], &Device::Cpu).unwrap(),
        );
        mixed.insert(
            "detector_model.mask_decoder.prompt_cross_attn_norm.weight".to_string(),
            Tensor::new(&[-0.6f32], &Device::Cpu).unwrap(),
        );
        mixed.insert(
            "detector_model.vision_encoder.backbone.layers.0.mlp.fc1.weight".to_string(),
            Tensor::new(&[-0.6f32], &Device::Cpu).unwrap(),
        );
        safetensors::save(&mixed, &mixed_path).unwrap();
        let mixed_w = Weights::from_file_dtype(&mixed_path, &Device::Cpu, DType::BF16).unwrap();
        assert_eq!(
            mixed_w
                .require_f32("detector_model.detr_decoder.reference_points.weight")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![-0.6f32],
            "sensitive DETR reference_points must remain unrounded F32 under BF16 load"
        );
        assert_eq!(
            mixed_w
                .require_f32("detector_model.mask_decoder.prompt_cross_attn_norm.weight")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![-0.6f32],
            "sensitive mask prompt_cross_attn_norm must remain unrounded F32 under BF16 load"
        );
        assert_eq!(
            mixed_w
                .require("detector_model.vision_encoder.backbone.layers.0.mlp.fc1.weight")
                .unwrap()
                .dtype(),
            DType::BF16,
            "bulk backbone linear weights must load in BF16"
        );
    }

    #[test]
    fn from_file_dtype_rejects_unsupported_dtype() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("sam3_bad_dtype.safetensors");
        write_shard(&path, "w.weight", 1.0);

        match Weights::from_file_dtype(&path, &Device::Cpu, DType::F16) {
            Err(CandleError::Msg(msg)) => {
                assert!(msg.contains("unsupported compute dtype"), "got: {msg}");
            }
            Err(other) => panic!("expected CandleError::Msg, got {other:?}"),
            Ok(_) => panic!("expected F16 weights load to be rejected"),
        }
    }
}
