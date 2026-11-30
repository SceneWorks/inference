//! Building blocks for Candle [`super::WanCausal3d`]: im2col-chunked convs, causal 3-D convs
//! with streaming cache + fused norm/SiLU/pad seam, 2-D depth-tap folded convs, channel-L2 norms,
//! resnets, mid-attention, temporal/spatial resamplers, and `DupUp` / `AvgDown` residual shortcuts.

use std::sync::Mutex;

use candle_core::{bail, DType, IndexOp, Result as CoreResult, Tensor};
use candle_nn::ops::softmax_last_dim;
use candle_nn::{Conv2dConfig, Module, VarBuilder};
use gen_core::CancelFlag;

use super::config::ChanNormStyle;
use crate::fused_path::Attempt;
use crate::vae_norm_silu_pad::{
    norm_silu_pad, ConvInputLayout, TemporalPad, VaeNorm, VAE_NORM_SILU_PAD_PATH,
};
use crate::{BudgetedConv2d, CandleError as Error, Result};

const NORM_EPS: f64 = 1e-12;

/// Max im2col elements (`batch * H_out * W_out * C * kH * kW`) per `conv2d` call in 3-D Wan VAEs.
pub const WAN_IM2COL_BUDGET: usize = 128 * 1024 * 1024;

thread_local! {
    /// Test-only mutation seam (SW-6133): writes causal zero-pad on the wrong temporal side so
    /// parity gates prove they catch temporal-pad direction defects.
    static MUTATE_PAD_SIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Enable or disable the SW-6133 wrong-side temporal-pad test mutation on the current thread.
pub fn set_mutate_pad_side_for_test(enabled: bool) {
    MUTATE_PAD_SIDE.with(|cell| cell.set(enabled));
}

fn pad_for_test(pad: TemporalPad) -> TemporalPad {
    if MUTATE_PAD_SIDE.with(std::cell::Cell::get) {
        TemporalPad {
            zero_front: 0,
            zero_back: pad.zero_front,
            ..pad
        }
    } else {
        pad
    }
}

/// Decode context threaded through the 3-D Wan VAE forward (`streaming` selects per-frame
/// `feat_cache`; `first_chunk` marks the leading latent frame).
#[derive(Clone, Copy, Debug)]
pub struct CausalCtx {
    pub streaming: bool,
    pub first_chunk: bool,
}

impl CausalCtx {
    /// Whole-clip single pass (causal zero-pad over all frames).
    pub fn single_pass() -> Self {
        Self {
            streaming: false,
            first_chunk: true,
        }
    }

    /// One streaming chunk (`first` marks the leading latent frame).
    pub fn streaming(first: bool) -> Self {
        Self {
            streaming: true,
            first_chunk: first,
        }
    }
}

/// Guard a dense `VarBuilder` leaf against an unexpected MLX-packed `.scales` companion tensor.
pub fn guard_dense(vb: &VarBuilder, enabled: bool) -> CoreResult<()> {
    if !enabled || !vb.contains_tensor("scales") {
        return Ok(());
    }
    let prefix = vb.prefix();
    let scales = if prefix.is_empty() {
        "scales".to_owned()
    } else {
        format!("{prefix}.scales")
    };
    bail!(
        "wan: `{scales}` present — this weight is MLX-packed, but the loader here is a dense VAE \
         path (the Wan MLX tiers keep the 3-D-conv VAEs dense; only the DiT experts pack). \
         Reading its u32 codes as a float would be silent garbage. A tier that packs the VAE must \
         add a real packed path (sc-10025)."
    );
}

/// Reset any stale streaming state, then reject a cancellation already set before decode.
pub fn preflight_streaming_decode(cancel: &CancelFlag, mut reset: impl FnMut()) -> Result<()> {
    reset();
    if cancel.is_cancelled() {
        Err(Error::Canceled)
    } else {
        Ok(())
    }
}

/// Run a streaming decode loop with cooperative cancellation and unconditional cache cleanup.
pub fn run_streaming_chunks<T>(
    count: usize,
    cancel: &CancelFlag,
    mut decode_one: impl FnMut(usize) -> Result<T>,
    mut reset: impl FnMut(),
) -> Result<Vec<T>> {
    reset();
    let result = (|| {
        let mut chunks = Vec::with_capacity(count);
        for i in 0..count {
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            chunks.push(decode_one(i)?);
        }
        Ok(chunks)
    })();
    reset();
    result
}

/// Bridge `CandleError` into `candle_core::Error` for legacy decoder methods.
pub fn to_core_error(error: Error) -> candle_core::Error {
    match error {
        Error::Candle(error) => error,
        Error::Msg(message) => candle_core::Error::Msg(message),
        error @ (Error::Unsupported(_) | Error::GeometryRefused { .. }) => {
            candle_core::Error::Msg(error.to_string())
        }
        Error::Canceled => candle_core::Error::Msg("cancelled".into()),
        Error::ProviderPoisoned(message) => {
            candle_core::Error::Msg(format!("provider poisoned: {message}"))
        }
        Error::ProcessPoisoned(_) => std::process::abort(),
    }
}

/// Alpha-composite an RGBA NCHW tensor `[B, 4, H, W]` in `[-1, 1]` over white → RGB `[B, 3, H, W]`
/// in `[-1, 1]` (`DType::F32`).
pub fn rgba_to_rgb_over_white(rgba: &Tensor) -> Result<Tensor> {
    let dims = rgba.dims().to_vec();
    if dims.len() != 4 || dims[1] != 4 {
        return Err(Error::Msg(format!(
            "qwen_image_2_1: rgba_to_rgb_over_white expects [B, 4, H, W], got {dims:?}"
        )));
    }
    let x = rgba.to_dtype(DType::F32)?;
    let rgb01 = ((x.i((.., 0..3, .., ..))? * 0.5)? + 0.5)?;
    let a01 = ((x.i((.., 3..4, .., ..))? * 0.5)? + 0.5)?;
    let out01 = rgb01.broadcast_mul(&a01)?.broadcast_add(&(1.0 - &a01)?)?;
    Ok(((out01 * 2.0)? - 1.0)?)
}

/// Optional per-stage NCHW F32 trace capture.
pub struct StageTrace<'a>(pub Option<&'a mut Vec<(String, Tensor)>>);

impl StageTrace<'_> {
    pub fn push(&mut self, name: impl Into<String>, x: &Tensor) -> Result<()> {
        if let Some(sink) = self.0.as_deref_mut() {
            sink.push((name.into(), x.to_dtype(DType::F32)?));
        }
        Ok(())
    }
}

/// `x.conv2d` split by merged batch or output rows so each call stays under `WAN_IM2COL_BUDGET`.
pub fn chunked_conv2d(x: &Tensor, w: &Tensor, padding: usize, stride: usize) -> CoreResult<Tensor> {
    chunked_conv2d_budgeted(x, w, padding, stride, WAN_IM2COL_BUDGET)
}

/// [`chunked_conv2d`] with explicit im2col element budget (unit-testable at fixture sizes).
pub fn chunked_conv2d_budgeted(
    x: &Tensor,
    w: &Tensor,
    padding: usize,
    stride: usize,
    budget: usize,
) -> CoreResult<Tensor> {
    let n = x.dim(0)?;
    let (c, h, wd) = (x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let (_o, _i, kh, kw) = w.dims4()?;
    let h_out = (h + 2 * padding).saturating_sub(kh) / stride + 1;
    let w_out = (wd + 2 * padding).saturating_sub(kw) / stride + 1;
    let cols_per_frame = (h_out * w_out * c * kh * kw).max(1);
    if cols_per_frame > budget {
        return row_chunked_conv2d(x, w, padding, stride, budget);
    }
    let max_batch = (budget / cols_per_frame).clamp(1, n);
    if n <= max_batch {
        return x.conv2d(w, padding, stride, 1, 1);
    }
    let mut parts = Vec::new();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(max_batch);
        parts.push(x.narrow(0, start, len)?.conv2d(w, padding, stride, 1, 1)?);
        start += len;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)
}

fn row_chunked_conv2d(
    x: &Tensor,
    w: &Tensor,
    padding: usize,
    stride: usize,
    budget: usize,
) -> CoreResult<Tensor> {
    let n = x.dim(0)?;
    let c = x.dim(1)?;
    let (_o, _i, kh, kw) = w.dims4()?;
    let xp = if padding > 0 {
        x.pad_with_zeros(2, padding, padding)?
            .pad_with_zeros(3, padding, padding)?
    } else {
        x.clone()
    };
    let hp = xp.dim(2)?;
    let wp = xp.dim(3)?;
    let h_out = hp.saturating_sub(kh) / stride + 1;
    let cols_per_out_row = (n * (wp.saturating_sub(kw) / stride + 1) * c * kh * kw).max(1);
    let band_rows = (budget / cols_per_out_row).max(1);
    let mut parts = Vec::new();
    let mut ro = 0;
    while ro < h_out {
        let rb = (h_out - ro).min(band_rows);
        let band = xp.narrow(2, ro * stride, (rb - 1) * stride + kh)?;
        parts.push(band.conv2d(w, 0, stride, 1, 1)?);
        ro += rb;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 2)
}

/// Causal 3-D convolution decomposed into `kD` per-frame `conv2d` taps over NCTHW tensors.
pub struct CausalConv3d {
    weight: Tensor,
    bias: Tensor,
    kd: usize,
    spatial_pad: usize,
    cache: Mutex<Option<Tensor>>,
}

impl CausalConv3d {
    /// Construct from explicit tensors (primarily unit-test fixtures).
    pub fn from_tensors(weight: Tensor, bias: Tensor, kd: usize, spatial_pad: usize) -> Self {
        Self {
            weight,
            bias,
            kd,
            spatial_pad,
            cache: Mutex::new(None),
        }
    }

    /// Load a `[O, I, kD, kH, kW]` causal 3-D convolution weight and bias from `vb`.
    pub fn load(
        in_c: usize,
        out_c: usize,
        kernel: (usize, usize, usize),
        guard: bool,
        vb: VarBuilder,
    ) -> CoreResult<Self> {
        guard_dense(&vb, guard)?;
        let (kd, kh, kw) = kernel;
        let weight = vb.get((out_c, in_c, kd, kh, kw), "weight")?.contiguous()?;
        let bias = vb.get(out_c, "bias")?.reshape((1, out_c, 1, 1, 1))?;
        Ok(Self {
            weight,
            bias,
            kd,
            spatial_pad: (kh - 1) / 2,
            cache: Mutex::new(None),
        })
    }

    /// Weight tensor reference (`[O, I, kD, kH, kW]`).
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Bias tensor reference (`[1, O, 1, 1, 1]`).
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    /// Drop streaming `feat_cache`.
    pub fn reset_cache(&self) {
        *crate::lock_recover(&self.cache) = None;
    }

    /// `x`: `[B, C, T, H, W]` → `[B, O, T, H, W]`.
    pub fn forward(&self, x: &Tensor, ctx: &CausalCtx) -> CoreResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let xpad = if self.kd > 1 {
            let want = self.kd - 1;
            if ctx.streaming {
                let old_cache = crate::lock_recover(&self.cache).clone();
                let old_n = old_cache
                    .as_ref()
                    .map(|c| c.dim(2))
                    .transpose()?
                    .unwrap_or(0);
                let cat_cx = match &old_cache {
                    Some(cache) => Tensor::cat(&[cache, x], 2)?,
                    None => x.clone(),
                };
                let xpad = if want > old_n {
                    cat_cx.pad_with_zeros(2, want - old_n, 0)?
                } else {
                    cat_cx.clone()
                };
                let hn = cat_cx.dim(2)?;
                let keep = want.min(hn);
                *crate::lock_recover(&self.cache) =
                    Some(cat_cx.narrow(2, hn - keep, keep)?.contiguous()?);
                xpad
            } else {
                x.pad_with_zeros(2, want, 0)?
            }
        } else {
            x.clone()
        };
        debug_assert_eq!(xpad.dim(2)?, t + self.kd - 1);
        self.accumulate_taps(b, t, |kd| {
            xpad.narrow(2, kd, t)?
                .permute((0, 2, 1, 3, 4))?
                .reshape((b * t, c, h, w))?
                .contiguous()
        })
    }

    /// `conv(silu(norm(x)))` with fused norm + SiLU + causal pad when active (SW-6133).
    pub fn forward_norm_silu(
        &self,
        x: &Tensor,
        norm: &VaeNorm<'_>,
        ctx: &CausalCtx,
    ) -> CoreResult<Attempt<Tensor>> {
        let (b, c, t, h, w) = x.dims5()?;
        let want = self.kd - 1;
        let streaming = ctx.streaming && want > 0;
        let old_cache = if streaming {
            crate::lock_recover(&self.cache).clone()
        } else {
            None
        };
        let old_n = old_cache
            .as_ref()
            .map(|cache| cache.dim(2))
            .transpose()?
            .unwrap_or(0);
        let pad = pad_for_test(TemporalPad {
            zero_front: want.saturating_sub(old_n),
            ..TemporalPad::default()
        });
        let attempt = norm_silu_pad(
            x,
            norm,
            old_cache.as_ref(),
            pad,
            ConvInputLayout::FrameMajor,
        )?;
        attempt.try_map(|xpad| {
            let xpad_t = xpad.dim(1)?;
            debug_assert_eq!(xpad_t, t + want);
            if streaming {
                let keep = want.min(old_n + t);
                *crate::lock_recover(&self.cache) = Some(
                    xpad.narrow(1, xpad_t - keep, keep)?
                        .force_contiguous()?
                        .permute((0, 2, 1, 3, 4))?,
                );
            }
            self.accumulate_taps(b, t, |kd| xpad.narrow(1, kd, t)?.reshape((b * t, c, h, w)))
        })
    }

    fn accumulate_taps(
        &self,
        b: usize,
        t: usize,
        mut tap_input: impl FnMut(usize) -> CoreResult<Tensor>,
    ) -> CoreResult<Tensor> {
        let mut acc: Option<Tensor> = None;
        for kd in 0..self.kd {
            let wk = self.weight.narrow(2, kd, 1)?.squeeze(2)?.contiguous()?;
            let merged = tap_input(kd)?;
            let y = chunked_conv2d(&merged, &wk, self.spatial_pad, 1)?;
            acc = Some(match acc {
                Some(a) => (a + y)?,
                None => y,
            });
        }
        let y = acc.expect("kD >= 1");
        let (_, o, hp, wp) = y.dims4()?;
        let y = y
            .reshape((b, t, o, hp, wp))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        __model_proof_output!(y.broadcast_add(&self.bias))
    }
}

/// Native 2-D convolution applied per video frame (`Conv2dW`) for 3-D Wan VAEs.
pub struct FrameConv2d {
    w: Tensor,
    b: Tensor,
    pad: usize,
}

impl FrameConv2d {
    pub fn load(
        in_c: usize,
        out_c: usize,
        k: usize,
        pad: usize,
        guard: bool,
        vb: VarBuilder,
    ) -> CoreResult<Self> {
        guard_dense(&vb, guard)?;
        Ok(Self {
            w: vb.get((out_c, in_c, k, k), "weight")?.contiguous()?,
            b: vb.get(out_c, "bias")?.reshape((1, out_c, 1, 1))?,
            pad,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CoreResult<Tensor> {
        __model_proof_output!(chunked_conv2d(x, &self.w, self.pad, 1)?.broadcast_add(&self.b))
    }
}

/// Channel-L2 normalization preserving the exact arithmetic of `Wan21`/`Wan22`, `QwenImage`, and
/// `QwenImage21`.
pub struct ChanNorm {
    style: ChanNormStyle,
    gamma: Tensor,
    sqrt_c: f64,
}

impl ChanNorm {
    pub fn load(channels: usize, style: ChanNormStyle, vb: VarBuilder) -> CoreResult<Self> {
        match style {
            ChanNormStyle::WanClamped => {
                let gamma = vb.get_unchecked("gamma")?.flatten_all()?;
                Ok(Self {
                    style,
                    gamma,
                    sqrt_c: (channels as f64).sqrt(),
                })
            }
            ChanNormStyle::QwenImageEpsilon => {
                let gamma = vb
                    .get_unchecked("gamma")?
                    .flatten_all()?
                    .reshape((1, channels, 1, 1))?;
                Ok(Self {
                    style,
                    gamma,
                    sqrt_c: (channels as f64).sqrt(),
                })
            }
            ChanNormStyle::QwenImage21F32 => {
                let gamma = vb.get_unchecked_dtype("gamma", DType::F32)?.flatten_all()?;
                let c = gamma.elem_count();
                let scaled = (gamma.reshape((1, c, 1, 1))? * (c as f64).sqrt())?;
                Ok(Self {
                    style,
                    gamma: scaled,
                    sqrt_c: (c as f64).sqrt(),
                })
            }
        }
    }

    pub fn forward(&self, x: &Tensor) -> CoreResult<Tensor> {
        match self.style {
            ChanNormStyle::WanClamped => {
                let dt = x.dtype();
                let l2 = x
                    .to_dtype(DType::F32)?
                    .sqr()?
                    .sum_keepdim(1)?
                    .sqrt()?
                    .clamp(NORM_EPS, 1e30)?
                    .to_dtype(dt)?;
                let normed = (x.broadcast_div(&l2)? * self.sqrt_c)?;
                let c = self.gamma.dim(0)?;
                let gshape = match x.rank() {
                    5 => vec![1, c, 1, 1, 1],
                    4 => vec![1, c, 1, 1],
                    _ => vec![1, c],
                };
                __model_proof_output!(normed.broadcast_mul(&self.gamma.reshape(gshape)?))
            }
            ChanNormStyle::QwenImageEpsilon => {
                let l2 = (x.sqr()?.sum_keepdim(1)? + NORM_EPS)?.sqrt()?;
                let normed = x.broadcast_div(&l2)?;
                __model_proof_output!((normed * self.sqrt_c)?.broadcast_mul(&self.gamma))
            }
            ChanNormStyle::QwenImage21F32 => {
                let dt = x.dtype();
                let x32 = x.to_dtype(DType::F32)?;
                let norm = x32.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(NORM_EPS)?;
                let normalized = x32.broadcast_div(&norm)?;
                __model_proof_output!(Ok(__model_proof_output!(
                    normalized.broadcast_mul(&self.gamma)
                )?
                .to_dtype(dt)?))
            }
        }
    }

    /// Represent this norm as [`VaeNorm::ChannelL2`] for fused 3-D conv input dispatch.
    pub fn as_vae_norm(&self) -> VaeNorm<'_> {
        VaeNorm::ChannelL2 {
            gamma: &self.gamma,
            scale: self.sqrt_c,
            eps: NORM_EPS,
        }
    }
}

/// `conv(silu(norm(x)))` dispatching to the fused kernel when available and reference op chain
/// otherwise.
pub fn norm_silu_conv(
    norm: &ChanNorm,
    conv: &CausalConv3d,
    x: &Tensor,
    ctx: &CausalCtx,
) -> CoreResult<Tensor> {
    VAE_NORM_SILU_PAD_PATH.dispatch(
        || conv.forward_norm_silu(x, &norm.as_vae_norm(), ctx),
        || conv.forward(&norm.forward(x)?.silu()?, ctx),
    )
}

/// Residual block over NCTHW tensors with causal 3-D convs (`Wan21`, `Wan22`).
pub struct WanResnet3d {
    norm1: ChanNorm,
    conv1: CausalConv3d,
    norm2: ChanNorm,
    conv2: CausalConv3d,
    shortcut: Option<CausalConv3d>,
}

impl WanResnet3d {
    pub fn load(in_c: usize, out_c: usize, guard: bool, vb: VarBuilder) -> CoreResult<Self> {
        Ok(Self {
            norm1: ChanNorm::load(in_c, ChanNormStyle::WanClamped, vb.pp("norm1"))?,
            conv1: CausalConv3d::load(in_c, out_c, (3, 3, 3), guard, vb.pp("conv1"))?,
            norm2: ChanNorm::load(out_c, ChanNormStyle::WanClamped, vb.pp("norm2"))?,
            conv2: CausalConv3d::load(out_c, out_c, (3, 3, 3), guard, vb.pp("conv2"))?,
            shortcut: if in_c != out_c {
                Some(CausalConv3d::load(
                    in_c,
                    out_c,
                    (1, 1, 1),
                    guard,
                    vb.pp("conv_shortcut"),
                )?)
            } else {
                None
            },
        })
    }

    pub fn forward(&self, x: &Tensor, ctx: &CausalCtx) -> CoreResult<Tensor> {
        let h = match &self.shortcut {
            Some(c) => c.forward(x, ctx)?,
            None => x.clone(),
        };
        let y = norm_silu_conv(&self.norm1, &self.conv1, x, ctx)?;
        let y = norm_silu_conv(&self.norm2, &self.conv2, &y, ctx)?;
        y + h
    }

    pub fn reset_cache(&self) {
        self.conv1.reset_cache();
        self.conv2.reset_cache();
        if let Some(c) = &self.shortcut {
            c.reset_cache();
        }
    }
}

/// Per-frame single-head spatial self-attention over NCTHW (`Wan21`, `Wan22`).
pub struct WanAttn3d {
    norm: ChanNorm,
    qkv: FrameConv2d,
    proj: FrameConv2d,
    channels: usize,
}

impl WanAttn3d {
    pub fn load(channels: usize, guard: bool, vb: VarBuilder) -> CoreResult<Self> {
        Ok(Self {
            norm: ChanNorm::load(channels, ChanNormStyle::WanClamped, vb.pp("norm"))?,
            qkv: FrameConv2d::load(channels, channels * 3, 1, 0, guard, vb.pp("to_qkv"))?,
            proj: FrameConv2d::load(channels, channels, 1, 0, guard, vb.pp("proj"))?,
            channels,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let merged = x
            .permute((0, 2, 1, 3, 4))?
            .reshape((b * t, c, h, w))?
            .contiguous()?;
        let xn = self.norm.forward(&merged)?;
        let qkv = self
            .qkv
            .forward(&xn)?
            .reshape((b * t, 1, 3 * c, h * w))?
            .permute((0, 1, 3, 2))?
            .contiguous()?;
        let q = qkv.narrow(3, 0, c)?.contiguous()?;
        let k = qkv.narrow(3, c, c)?.contiguous()?;
        let v = qkv.narrow(3, 2 * c, c)?.contiguous()?;
        let scale = (self.channels as f64).powf(-0.5);
        let o = candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
            &q,
            &k,
            &v,
            scale,
            None,
            |scores| {
                let dtype = scores.dtype();
                softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(dtype)
            },
            crate::ATTN_SCORES_BUDGET,
        )?;
        let o = o
            .squeeze(1)?
            .permute((0, 2, 1))?
            .reshape((b * t, c, h, w))?
            .contiguous()?;
        let o = self
            .proj
            .forward(&o)?
            .reshape((b, t, c, h, w))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        Ok((x + o)?)
    }
}

/// 3-D decoder upsampler (`Temporal` `time_conv` + spatial nearest-2x conv, or `Spatial`-only).
pub enum WanUpsampler3d {
    Temporal {
        time_conv: CausalConv3d,
        resample: FrameConv2d,
    },
    Spatial {
        resample: FrameConv2d,
    },
}

impl WanUpsampler3d {
    fn spatial(resample: &FrameConv2d, x: &Tensor) -> CoreResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let merged = x
            .permute((0, 2, 1, 3, 4))?
            .reshape((b * t, c, h, w))?
            .contiguous()?;
        let up = merged.upsample_nearest2d(h * 2, w * 2)?;
        let y = resample.forward(&up)?;
        let (_, oc, oh, ow) = y.dims4()?;
        y.reshape((b, t, oc, oh, ow))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()
    }

    fn double_temporal(
        time_conv: &CausalConv3d,
        x: &Tensor,
        ctx: &CausalCtx,
    ) -> CoreResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let tc = time_conv.forward(x, ctx)?;
        tc.reshape((b, 2, c, t, h, w))?
            .permute((0, 2, 3, 1, 4, 5))?
            .reshape((b, c, 2 * t, h, w))?
            .contiguous()
    }

    pub fn forward(&self, x: &Tensor, ctx: &CausalCtx) -> CoreResult<Tensor> {
        match self {
            WanUpsampler3d::Spatial { resample } => Self::spatial(resample, x),
            WanUpsampler3d::Temporal {
                time_conv,
                resample,
            } => {
                let x_t = if ctx.streaming {
                    if ctx.first_chunk {
                        x.clone()
                    } else {
                        Self::double_temporal(time_conv, x, ctx)?
                    }
                } else {
                    let t = x.dim(2)?;
                    if t > 1 {
                        let first = x.narrow(2, 0, 1)?;
                        let rest = x.narrow(2, 1, t - 1)?;
                        let doubled = Self::double_temporal(time_conv, &rest, ctx)?;
                        Tensor::cat(&[&first, &doubled], 2)?
                    } else {
                        x.narrow(2, 0, 1)?
                    }
                };
                Self::spatial(resample, &x_t)
            }
        }
    }

    pub fn reset_cache(&self) {
        if let WanUpsampler3d::Temporal { time_conv, .. } = self {
            time_conv.reset_cache();
        }
    }
}

/// 3-D encoder spatial 2x downsample (bottom/right zero-pad + stride-2 3x3 conv).
pub struct WanSpatialDown3d {
    w: Tensor,
    b: Tensor,
}

impl WanSpatialDown3d {
    pub fn load(in_c: usize, out_c: usize, guard: bool, vb: VarBuilder) -> CoreResult<Self> {
        guard_dense(&vb, guard)?;
        Ok(Self {
            w: vb.get((out_c, in_c, 3, 3), "weight")?.contiguous()?,
            b: vb.get(out_c, "bias")?.reshape((1, out_c, 1, 1))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CoreResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let merged = x
            .permute((0, 2, 1, 3, 4))?
            .reshape((b * t, c, h, w))?
            .contiguous()?
            .pad_with_zeros(2, 0, 1)?
            .pad_with_zeros(3, 0, 1)?;
        let y =
            __model_proof_output!(chunked_conv2d(&merged, &self.w, 0, 2)?.broadcast_add(&self.b))?;
        let (_, oc, oh, ow) = y.dims4()?;
        y.reshape((b, t, oc, oh, ow))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()
    }
}

/// 3-D encoder causal temporal stride-2 `(3, 1, 1)` downsample (`time_conv`).
pub struct WanTemporalDown3d {
    w: Tensor,
    b: Tensor,
    cache: Mutex<Option<Tensor>>,
}

impl WanTemporalDown3d {
    pub fn load(in_c: usize, out_c: usize, guard: bool, vb: VarBuilder) -> CoreResult<Self> {
        guard_dense(&vb, guard)?;
        Ok(Self {
            w: vb.get((out_c, in_c, 3, 1, 1), "weight")?.contiguous()?,
            b: vb.get(out_c, "bias")?.reshape((1, out_c, 1, 1, 1))?,
            cache: Mutex::new(None),
        })
    }

    pub fn reset_cache(&self) {
        *crate::lock_recover(&self.cache) = None;
    }

    pub fn forward(&self, x: &Tensor, ctx: &CausalCtx) -> CoreResult<Tensor> {
        let last = x.narrow(2, x.dim(2)? - 1, 1)?.contiguous()?;
        if ctx.first_chunk {
            *crate::lock_recover(&self.cache) = Some(last);
            return Ok(x.clone());
        }
        let prev = crate::lock_recover(&self.cache).clone().ok_or_else(|| {
            candle_core::Error::Msg("TemporalDown: non-first chunk needs a warmed cache".into())
        })?;
        let xcat = Tensor::cat(&[&prev, x], 2)?;
        let out = self.strided_conv(&xcat)?;
        *crate::lock_recover(&self.cache) = Some(last);
        Ok(out)
    }

    fn strided_conv(&self, xcat: &Tensor) -> CoreResult<Tensor> {
        let (b, c, tc, h, w) = xcat.dims5()?;
        let out_t = (tc - 3) / 2 + 1;
        let dev = xcat.device();
        let mut acc: Option<Tensor> = None;
        for k in 0..3 {
            let idx: Vec<u32> = (0..out_t).map(|o| (2 * o + k) as u32).collect();
            let sel = Tensor::from_vec(idx, out_t, dev)?;
            let frames = xcat.index_select(&sel, 2)?;
            let merged = frames
                .permute((0, 2, 1, 3, 4))?
                .reshape((b * out_t, c, h, w))?
                .contiguous()?;
            let wk = self.w.narrow(2, k, 1)?.squeeze(2)?.contiguous()?;
            let yk = chunked_conv2d(&merged, &wk, 0, 1)?;
            acc = Some(match acc {
                Some(a) => (a + yk)?,
                None => yk,
            });
        }
        let y = acc.expect("kernel 3 has >= 1 tap");
        let (_, oc, oh, ow) = y.dims4()?;
        y.reshape((b, out_t, oc, oh, ow))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .broadcast_add(&self.b)
    }
}

/// Parameter-free `DupUp3D` shortcut over NCTHW tensors (`Wan22`).
pub struct DupUp3d {
    out_c: usize,
    factor_t: usize,
    factor_s: usize,
    repeats: usize,
}

impl DupUp3d {
    pub fn new(in_c: usize, out_c: usize, factor_t: usize, factor_s: usize) -> Self {
        let factor = factor_t * factor_s * factor_s;
        Self {
            out_c,
            factor_t,
            factor_s,
            repeats: out_c * factor / in_c,
        }
    }

    pub fn forward(&self, x: &Tensor, ctx: &CausalCtx) -> CoreResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let x = x
            .unsqueeze(2)?
            .broadcast_as((b, c, self.repeats, t, h, w))?
            .reshape((b, c * self.repeats, t, h, w))?;
        let (ft, fs) = (self.factor_t, self.factor_s);
        let x = x
            .reshape(&[b, self.out_c, ft, fs, fs, t, h, w][..])?
            .permute(&[0usize, 1, 5, 2, 6, 3, 7, 4][..])?
            .reshape((b, self.out_c, t * ft, h * fs, w * fs))?
            .contiguous()?;
        let drop_leading = ft > 1 && (!ctx.streaming || ctx.first_chunk);
        if drop_leading {
            let tt = x.dim(2)?;
            x.narrow(2, ft - 1, tt - (ft - 1))
        } else {
            Ok(x)
        }
    }
}

/// Parameter-free `AvgDown3D` shortcut over NCTHW tensors (`Wan22`).
pub struct AvgDown3d {
    out_c: usize,
    factor_t: usize,
    factor_s: usize,
    factor: usize,
    group_size: usize,
}

impl AvgDown3d {
    pub fn new(in_c: usize, out_c: usize, factor_t: usize, factor_s: usize) -> Self {
        let factor = factor_t * factor_s * factor_s;
        Self {
            out_c,
            factor_t,
            factor_s,
            factor,
            group_size: in_c * factor / out_c,
        }
    }

    pub fn forward(&self, x: &Tensor) -> CoreResult<Tensor> {
        let (b, c, mut t, h, w) = x.dims5()?;
        let pad_t = (self.factor_t - t % self.factor_t) % self.factor_t;
        let x = if pad_t > 0 {
            t += pad_t;
            x.pad_with_zeros(2, pad_t, 0)?
        } else {
            x.clone()
        };
        x.reshape(
            &[
                b,
                c,
                t / self.factor_t,
                self.factor_t,
                h / self.factor_s,
                self.factor_s,
                w / self.factor_s,
                self.factor_s,
            ][..],
        )?
        .permute(&[0usize, 1, 3, 5, 7, 2, 4, 6][..])?
        .reshape((
            b,
            c * self.factor,
            t / self.factor_t,
            h / self.factor_s,
            w / self.factor_s,
        ))?
        .reshape((
            b,
            self.out_c,
            self.group_size,
            t / self.factor_t,
            h / self.factor_s,
            w / self.factor_s,
        ))?
        .mean(2)
    }
}

/// Launch-bounded 2-D convolution for single-frame folded variants (`QwenImage`, `QwenImage21`).
pub struct FoldedConv2d {
    inner: BudgetedConv2d,
    contiguous_input: bool,
}

impl FoldedConv2d {
    /// Load a `CausalConv3d` (`[O, I, kD, kH, kW]`) as a 2-D conv keeping only the last depth tap.
    pub fn from_causal_depth_tap(
        in_c: usize,
        out_c: usize,
        k: usize,
        pad: usize,
        vb: VarBuilder,
    ) -> CoreResult<Self> {
        let w = vb.get((out_c, in_c, k, k, k), "weight")?;
        let w2 = w.narrow(2, k - 1, 1)?.squeeze(2)?.contiguous()?;
        let b = vb.get(out_c, "bias")?;
        Ok(Self {
            inner: BudgetedConv2d::new(
                w2,
                Some(b),
                Conv2dConfig {
                    padding: pad,
                    ..Default::default()
                },
            ),
            contiguous_input: false,
        })
    }

    /// Load a native 2-D conv (`[O, I, kH, kW]`) with exact shape expectation (`QwenImage`).
    pub fn from_native_2d(
        in_c: usize,
        out_c: usize,
        k: usize,
        pad: usize,
        stride: usize,
        vb: VarBuilder,
    ) -> CoreResult<Self> {
        let w = vb.get((out_c, in_c, k, k), "weight")?.contiguous()?;
        let b = vb.get(out_c, "bias")?;
        Ok(Self {
            inner: BudgetedConv2d::new(
                w,
                Some(b),
                Conv2dConfig {
                    padding: pad,
                    stride,
                    ..Default::default()
                },
            ),
            contiguous_input: false,
        })
    }

    /// Load a rank-4 2-D conv refusing rank-5 weights (`QwenImage21`).
    pub fn from_strict_2d(
        vb: &VarBuilder,
        base: &str,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        let sub = vb.pp(base);
        let weight = sub.get_unchecked_dtype("weight", sub.dtype())?;
        let rank = weight.dims().len();
        if rank != 4 {
            return Err(Error::Msg(format!(
                "qwen_image_2_1 vae: {base}.weight has rank {rank}, expected a 2-D conv"
            )));
        }
        let bias = if sub.contains_tensor("bias") {
            Some(sub.get_unchecked_dtype("bias", sub.dtype())?)
        } else {
            None
        };
        Ok(Self {
            inner: BudgetedConv2d::new(
                weight.contiguous()?,
                bias,
                Conv2dConfig {
                    padding,
                    stride,
                    ..Default::default()
                },
            ),
            contiguous_input: true,
        })
    }

    pub fn weight(&self) -> &Tensor {
        self.inner.weight()
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.contiguous_input {
            Ok(__model_proof_output!(self.inner.forward(&x.contiguous()?))?)
        } else {
            Ok(__model_proof_output!(self.inner.forward(x))?)
        }
    }
}

/// 2-D residual block over NCHW (`QwenImage`, `QwenImage21`).
pub struct Resnet2d {
    norm1: ChanNorm,
    conv1: FoldedConv2d,
    norm2: ChanNorm,
    conv2: FoldedConv2d,
    shortcut: Option<FoldedConv2d>,
}

impl Resnet2d {
    pub fn load_qwen_image(in_c: usize, out_c: usize, vb: VarBuilder) -> CoreResult<Self> {
        let style = ChanNormStyle::QwenImageEpsilon;
        Ok(Self {
            norm1: ChanNorm::load(in_c, style, vb.pp("norm1"))?,
            conv1: FoldedConv2d::from_causal_depth_tap(in_c, out_c, 3, 1, vb.pp("conv1"))?,
            norm2: ChanNorm::load(out_c, style, vb.pp("norm2"))?,
            conv2: FoldedConv2d::from_causal_depth_tap(out_c, out_c, 3, 1, vb.pp("conv2"))?,
            shortcut: if in_c != out_c {
                Some(FoldedConv2d::from_causal_depth_tap(
                    in_c,
                    out_c,
                    1,
                    0,
                    vb.pp("conv_shortcut"),
                )?)
            } else {
                None
            },
        })
    }

    pub fn load_qwen_image_2_1(vb: &VarBuilder, base: &str) -> Result<Self> {
        let sub = vb.pp(base);
        let shortcut = if sub.pp("conv_shortcut").contains_tensor("weight") {
            Some(FoldedConv2d::from_strict_2d(
                vb,
                &format!("{base}.conv_shortcut"),
                1,
                0,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: ChanNorm::load(0, ChanNormStyle::QwenImage21F32, sub.pp("norm1"))?,
            conv1: FoldedConv2d::from_strict_2d(vb, &format!("{base}.conv1"), 1, 1)?,
            norm2: ChanNorm::load(0, ChanNormStyle::QwenImage21F32, sub.pp("norm2"))?,
            conv2: FoldedConv2d::from_strict_2d(vb, &format!("{base}.conv2"), 1, 1)?,
            shortcut,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let res = match &self.shortcut {
            Some(conv) => conv.forward(x)?,
            None => x.clone(),
        };
        let h = self.conv1.forward(&self.norm1.forward(x)?.silu()?)?;
        let h = self.conv2.forward(&self.norm2.forward(&h)?.silu()?)?;
        Ok((h + res)?)
    }
}

/// 2-D single-head spatial self-attention over NCHW (`QwenImage`, `QwenImage21`).
pub struct MidAttn2d {
    norm: ChanNorm,
    qkv: FoldedConv2d,
    proj: FoldedConv2d,
}

impl MidAttn2d {
    pub fn load_qwen_image(channels: usize, vb: VarBuilder) -> CoreResult<Self> {
        Ok(Self {
            norm: ChanNorm::load(channels, ChanNormStyle::QwenImageEpsilon, vb.pp("norm"))?,
            qkv: FoldedConv2d::from_native_2d(channels, channels * 3, 1, 0, 1, vb.pp("to_qkv"))?,
            proj: FoldedConv2d::from_native_2d(channels, channels, 1, 0, 1, vb.pp("proj"))?,
        })
    }

    pub fn load_qwen_image_2_1(vb: &VarBuilder, base: &str) -> Result<Self> {
        Ok(Self {
            norm: ChanNorm::load(0, ChanNormStyle::QwenImage21F32, vb.pp(base).pp("norm"))?,
            qkv: FoldedConv2d::from_strict_2d(vb, &format!("{base}.to_qkv"), 1, 0)?,
            proj: FoldedConv2d::from_strict_2d(vb, &format!("{base}.proj"), 1, 0)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let normed = self.norm.forward(x)?;
        let qkv = self.qkv.forward(&normed)?.reshape((b, 3, c, h * w))?;
        let q = qkv.i((.., 0))?.transpose(1, 2)?.contiguous()?;
        let k = qkv.i((.., 1))?.transpose(1, 2)?.contiguous()?;
        let v = qkv.i((.., 2))?.transpose(1, 2)?.contiguous()?;
        let scale = (c as f64).powf(-0.5);
        let o = crate::sdpa_budgeted_flat(
            &q,
            &k,
            &v,
            scale,
            softmax_last_dim,
            crate::ATTN_SCORES_BUDGET,
        )?;
        let o = o.transpose(1, 2)?.reshape((b, c, h, w))?;
        Ok((self.proj.forward(&o)? + x)?)
    }
}

/// 2-D spatial resample (up: nearest-2x + 3x3 conv; down: asymmetric (0,1,0,1) pad + stride-2 3x3 conv).
pub struct Resample2d {
    up: bool,
    conv: FoldedConv2d,
}

impl Resample2d {
    pub fn load_qwen_image(
        in_c: usize,
        out_c: usize,
        up: bool,
        vb: VarBuilder,
    ) -> CoreResult<Self> {
        let sub = vb.pp("resample").pp("1");
        let conv = if up {
            FoldedConv2d::from_native_2d(in_c, out_c, 3, 1, 1, sub)?
        } else {
            FoldedConv2d::from_native_2d(in_c, out_c, 3, 0, 2, sub)?
        };
        Ok(Self { up, conv })
    }

    pub fn load_qwen_image_2_1(vb: &VarBuilder, base: &str, up: bool) -> Result<Self> {
        let conv = if up {
            FoldedConv2d::from_strict_2d(vb, &format!("{base}.resample.1"), 1, 1)?
        } else {
            FoldedConv2d::from_strict_2d(vb, &format!("{base}.resample.1"), 2, 0)?
        };
        Ok(Self { up, conv })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.up {
            let (_, _, h, w) = x.dims4()?;
            self.conv.forward(&x.upsample_nearest2d(h * 2, w * 2)?)
        } else {
            let padded = x.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?;
            self.conv.forward(&padded)
        }
    }
}

/// `QwenImage21AvgDown3D` on a single NCHW frame with rank-4 mean reduction (Metal sc-25909).
pub struct AvgDown2d {
    pub out_channels: usize,
    pub temporal: bool,
    pub spatial: bool,
}

impl AvgDown2d {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let fs = if self.spatial { 2 } else { 1 };
        let (h2, w2) = (h / fs, w / fs);
        let folded = x
            .reshape((b, c, h2, fs, w2, fs))?
            .permute((0, 1, 3, 5, 2, 4))?
            .contiguous()?;
        let folded = if self.temporal {
            let real = folded.reshape((b, c, 1, fs * fs, h2, w2))?;
            let zero = real.zeros_like()?;
            Tensor::cat(&[&zero, &real], 2)?
                .contiguous()?
                .reshape((b, c * 2 * fs * fs, h2, w2))?
        } else {
            folded.reshape((b, c * fs * fs, h2, w2))?
        };
        let total = folded.dim(1)?;
        let group = total / self.out_channels;
        Ok(folded
            .reshape((b, self.out_channels, group, h2 * w2))?
            .mean(2)?
            .reshape((b, self.out_channels, h2, w2))?)
    }
}

/// `QwenImage21DupUp3D` on the first (only) NCHW frame.
pub struct DupUp2d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub temporal: bool,
}

impl DupUp2d {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, cin, h, w) = x.dims4()?;
        if cin != self.in_channels {
            return Err(Error::Msg(format!(
                "qwen_image_2_1 vae: DupUp expects {} channels, got {cin}",
                self.in_channels
            )));
        }
        let (ft, fs) = (if self.temporal { 2 } else { 1 }, 2usize);
        let repeats = self.out_channels * ft * fs * fs / self.in_channels;
        let mut index = Vec::with_capacity(self.out_channels * fs * fs);
        for o in 0..self.out_channels {
            for i in 0..fs {
                for j in 0..fs {
                    let flat = ((o * ft + (ft - 1)) * fs + i) * fs + j;
                    index.push((flat / repeats) as u32);
                }
            }
        }
        let index = Tensor::from_vec(index, (self.out_channels * fs * fs,), x.device())?;
        Ok(x.index_select(&index, 1)?
            .reshape((b, self.out_channels, fs, fs, h, w))?
            .permute((0, 1, 4, 2, 5, 3))?
            .contiguous()?
            .reshape((b, self.out_channels, h * fs, w * fs))?)
    }
}
