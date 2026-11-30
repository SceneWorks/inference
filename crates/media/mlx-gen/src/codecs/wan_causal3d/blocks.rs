//! Shared neural building blocks, layout normalization, causal 3-D/2-D convolutions,
//! feature-cache streaming, dead-buffer release discipline, and iOS decode quanta for
//! [`super::WanCausal3d`].

use std::cell::Cell;

use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{
    add, broadcast_to, concatenate_axis, divide, maximum, mean_axis, multiply, pad, split,
    sum_axes, sum_axis, zeros_like,
};
use mlx_rs::{Array, Dtype};

use crate::attention::{sdpa_budgeted_bhsd, AttentionBudget, AttentionPlan};
use crate::exec_policy::MlxExecPolicy;
use crate::ios_quantum::{allocated_tensor_bytes, tensor_bytes, AttentionBlockGeometry, Scores};
use crate::nn::{conv2d, conv3d, silu, upsample_nearest};
use crate::tiling::VaeTiling;
use crate::vae_norm_silu_pad::{self as norm_silu_pad, ChannelNorm, PadSpec, TemporalPad};
use crate::weights::Weights;
use crate::{Error, Result};
use gen_core::exec_policy::ExecPolicy as _;

use super::config::{
    WanCausal3dConfig, WanCausal3dKeyDialect, WanCausal3dVariant, WanChannelNormSpec,
    WanTensorLayout,
};

/// Last-`CACHE_T` frames carried across chunks as causal left-context during chunked video encode.
pub const CACHE_T: i32 = 2;

/// Stable iOS decode-quantum labels (also re-exported by `mlx-gen-qwen-image` and read by `mlx-gen-anima`).
pub const DECODE_HEAD_QUANTUM: &str = "Qwen VAE decode head";
pub const DECODE_RESNET_QUANTUM: &str = "Qwen VAE decode resnet";
pub const DECODE_ATTENTION_QUANTUM: &str = "Qwen VAE decode attention";
pub const DECODE_UPSAMPLE_QUANTUM: &str = "Qwen VAE decode upsample";
pub const DECODE_OUTPUT_QUANTUM: &str = "Qwen VAE decode output";
pub const DECODE_TILE_FOLD_QUANTUM: &str = "Qwen VAE tile fold";
pub const DECODE_FINAL_NORMALIZE_QUANTUM: &str = "Qwen VAE final normalize";

/// Scores per query chunk of Qwen-Image mid-block attention on physical iOS devices (16 Mi f32).
pub const DECODE_ATTENTION_SCORE_ELEMENTS: u64 = 16 * 1024 * 1024;

thread_local! {
    static BLOCK_RELEASES: Cell<usize> = const { Cell::new(0) };
}

/// Current thread's count of [`DeadStageBuffers::Release`] cache flushes (used by unit/proof tests
/// without exposing process-global allocator counters).
pub fn block_release_count() -> usize {
    BLOCK_RELEASES.with(Cell::get)
}

/// Whether decoded / encoded intermediate boundaries materialize and flush MLX's buffer cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeadStageBuffers {
    /// Materialize at stage/block boundaries and return freed buffers to the OS (`Wan21`, `Wan22`).
    Release,
    /// Leave computation lazy / keep allocator pool (`QwenImage`, `QwenImage21`, or test control).
    Keep,
}

impl DeadStageBuffers {
    pub fn releases(self) -> bool {
        self == Self::Release
    }

    pub fn materialize(self, x: &Array) -> Result<()> {
        MlxExecPolicy::new().materialize(x)?;
        self.release();
        Ok(())
    }

    pub fn materialize_with_cache(self, x: &Array, cache: &FeatCache) -> Result<()> {
        let mut arrays: Vec<&Array> = cache.slots.iter().flatten().collect();
        arrays.push(x);
        MlxExecPolicy::new().materialize_all(arrays)?;
        self.release();
        Ok(())
    }

    pub fn release(self) {
        if self.releases() {
            BLOCK_RELEASES.with(|count| count.set(count.get() + 1));
            crate::memory_probe::clear_cache();
        }
    }
}

/// Per-conv carried last-frames cache threaded through chunked causal video encode.
pub struct FeatCache {
    pub slots: Vec<Option<Array>>,
    pub idx: usize,
}

impl FeatCache {
    pub fn new(n: usize) -> Self {
        Self {
            slots: vec![None; n],
            idx: 0,
        }
    }
}

#[inline]
pub(super) fn contiguous(x: &Array) -> Result<Array> {
    crate::array::contiguous(x)
}

#[inline]
pub(super) fn slice_axis(x: &Array, axis: i32, start: i32, end: i32) -> Result<Array> {
    crate::array::slice_range(x, axis, start, end)
}

#[inline]
pub(super) fn scalar(value: f32) -> Array {
    crate::array::scalar(value)
}

pub fn last_t_axis(x: &Array, n: i32, t_axis: i32) -> Result<Array> {
    let t = x.shape()[t_axis as usize];
    let idx: Vec<i32> = (t - n..t).collect();
    Ok(x.take_axis(Array::from_slice(&idx, &[n]), t_axis)?)
}

/// `[B, C, T, H, W]` of an NCTHW tensor as `u64`s.
pub fn ncthw(x: &Array) -> [u64; 5] {
    let sh = x.shape();
    let d = |i: usize| sh.get(i).copied().unwrap_or(0).max(0) as u64;
    [d(0), d(1), d(2), d(3), d(4)]
}

/// Bytes per element of an activation.
pub fn element_bytes(x: &Array) -> u64 {
    x.item_size() as u64
}

pub(super) fn decode_quantum(
    label: &str,
    scratch: u64,
    build: impl FnOnce() -> Result<Array>,
) -> Result<Array> {
    crate::ios_quantum::run(label, scratch, build)
}

/// Bytes [`rms_norm_channels`] allocates over `[B, C, T, H, W]` for Qwen iOS quantum pricing.
pub fn channel_norm_bytes([b, c, t, h, w]: [u64; 5], eb: u64) -> u64 {
    (2 * allocated_tensor_bytes(eb, &[b, c, t, h, w]))
        .saturating_add(3 * allocated_tensor_bytes(eb, &[b, 1, t, h, w]))
}

/// Qwen-Image spatial tile-fold quantum bytes for `[B, C, F, H, W]` latent.
pub fn tile_fold_bytes([b, _, f, h, w]: [u64; 5]) -> u64 {
    let scale = VaeTiling::QWEN_IMAGE.spatial_scale as u64;
    3 * allocated_tensor_bytes(4, &[b, 3, f, h * scale, w * scale])
}

/// Qwen-Image final coverage-normalization quantum bytes for `[B, C, F, H, W]` latent.
pub fn final_normalize_bytes([b, _, f, h, w]: [u64; 5]) -> u64 {
    let scale = VaeTiling::QWEN_IMAGE.spatial_scale as u64;
    allocated_tensor_bytes(4, &[b, 1, f, h * scale, w * scale])
        .saturating_add(tensor_bytes(4, &[f + (h + w) * scale + 1]))
}

/// Alpha-composite an RGBA NCHW tensor `[B, 4, H, W]` in `[-1, 1]` over white → RGB `[B, 3, H, W]`
/// in `[-1, 1]` (`Float32`).
pub fn rgba_to_rgb_over_white(rgba: &Array) -> Result<Array> {
    let shape = rgba.shape().to_vec();
    if shape.len() != 4 || shape[1] != 4 {
        return Err(Error::Msg(format!(
            "wan_causal3d: rgba_to_rgb_over_white expects [B, 4, H, W], got {shape:?}"
        )));
    }
    let half = Array::from_f32(0.5);
    let x = rgba.as_dtype(Dtype::Float32)?;
    let rgb01 = add(&multiply(x.index((.., 0..3, .., ..)), &half)?, &half)?;
    let a01 = add(&multiply(x.index((.., 3..4, .., ..)), &half)?, &half)?;
    let one = Array::from_f32(1.0);
    let out01 = add(&multiply(&rgb01, &a01)?, &subtract_one_minus(&one, &a01)?)?;
    Ok(mlx_rs::ops::subtract(
        &multiply(&out01, Array::from_f32(2.0))?,
        &one,
    )?)
}

fn subtract_one_minus(one: &Array, a01: &Array) -> Result<Array> {
    Ok(mlx_rs::ops::subtract(one, a01)?)
}

/// Channel-L2 normalization over axis 1 (`x / max(‖x‖₂ over C, eps) · √C · weight`), preserving
/// the exact Qwen-Image op chain (`sqrt` before `maximum`).
pub fn rms_norm_channels(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    apply_channel_norm(
        x,
        weight,
        WanTensorLayout::Ncthw,
        WanChannelNormSpec {
            eps,
            clamp_before_sqrt: false,
            force_f32_reduction: false,
            cast_normalized_before_gamma: false,
            use_fused_norm_silu_pad: false,
        },
    )
}

/// Channel-L2 normalization parameterized by layout and [`WanChannelNormSpec`].
pub fn apply_channel_norm(
    x: &Array,
    gamma: &Array,
    layout: WanTensorLayout,
    spec: WanChannelNormSpec,
) -> Result<Array> {
    if spec.use_fused_norm_silu_pad && layout == WanTensorLayout::Ncthw {
        return ChannelNorm::ChannelL2 {
            gamma,
            eps: spec.eps,
        }
        .apply(x);
    }
    let in_dtype = x.dtype();
    let shape = x.shape();
    let nd = shape.len();
    let c_axis = match layout {
        WanTensorLayout::Ncthw => 1i32,
        WanTensorLayout::Nthwc | WanTensorLayout::Nhwc2d => (nd - 1) as i32,
    };
    let c = shape[c_axis as usize];
    let scale = (c as f32).sqrt();

    let xf = if spec.force_f32_reduction {
        x.as_dtype(Dtype::Float32)?
    } else {
        x.clone()
    };

    let denom = if spec.clamp_before_sqrt {
        let sum_sq = sum_axes(&multiply(&xf, &xf)?, &[c_axis], true)?;
        maximum(&sum_sq, scalar(spec.eps))?.sqrt()?
    } else if layout == WanTensorLayout::Nhwc2d {
        let norm = sum_axis(&multiply(&xf, &xf)?, -1, true)?.sqrt()?;
        maximum(&norm, Array::from_f32(spec.eps))?
    } else {
        let sum_sq = sum_axes(&multiply(&xf, &xf)?, &[c_axis], true)?;
        let l2 = sum_sq.sqrt()?;
        maximum(&l2, Array::from_slice(&[spec.eps], &[1]))?
    };

    let normed = divide(&xf, &denom)?;

    if spec.cast_normalized_before_gamma {
        // Qwen-Image 2.1: cast normalized activations back to input dtype BEFORE multiplying
        // `(gamma.as_dtype(dt) * scale.as_dtype(dt))`.
        let normed_dt = normed.as_dtype(in_dtype)?;
        let gamma_scaled = multiply(
            &gamma.as_dtype(in_dtype)?,
            Array::from_f32(scale).as_dtype(in_dtype)?,
        )?;
        return Ok(multiply(&normed_dt, &gamma_scaled)?);
    }

    if layout == WanTensorLayout::Ncthw {
        let mut wshape = vec![1i32; nd];
        wshape[1] = c;
        let wt = gamma.reshape(&wshape)?;
        let scaled = multiply(&normed, Array::from_slice(&[scale], &[1]))?;
        let out = multiply(&scaled, &wt)?;
        if spec.force_f32_reduction {
            Ok(out.as_dtype(in_dtype)?)
        } else {
            Ok(out)
        }
    } else {
        let scaled = multiply(&normed, scalar(scale))?;
        let g = if spec.force_f32_reduction {
            gamma.as_dtype(Dtype::Float32)?
        } else {
            gamma.clone()
        };
        let out = multiply(&scaled, &g)?;
        if spec.force_f32_reduction {
            Ok(out.as_dtype(in_dtype)?)
        } else {
            Ok(out)
        }
    }
}

fn load_conv3d_pair(
    w: &Weights,
    prefix: &str,
    dialect: WanCausal3dKeyDialect,
) -> Result<(Array, Array)> {
    match dialect {
        WanCausal3dKeyDialect::QwenImageInternal => Ok((
            w.require(&format!("{prefix}.conv3d.weight"))?.clone(),
            w.require(&format!("{prefix}.conv3d.bias"))?.clone(),
        )),
        WanCausal3dKeyDialect::WanMlxFlat | WanCausal3dKeyDialect::Wan22MlxSanitized => Ok((
            w.require(&format!("{prefix}.weight"))?.clone(),
            w.require(&format!("{prefix}.bias"))?.clone(),
        )),
        WanCausal3dKeyDialect::QwenImage21Diffusers => Err(Error::Msg(
            "wan_causal3d: QwenImage21Diffusers uses 2D convolutions".into(),
        )),
    }
}

fn load_norm_gamma(w: &Weights, key: &str, dialect: WanCausal3dKeyDialect) -> Result<Array> {
    let arr = w.require(key)?;
    match dialect {
        WanCausal3dKeyDialect::QwenImage21Diffusers => {
            let channels = arr.shape()[0];
            Ok(arr.reshape(&[channels])?)
        }
        _ => Ok(arr.clone()),
    }
}

/// Parametric convolution over all four Wan causal variants:
/// 3-D causal conv (`WanMlxFlat`, `Wan22MlxSanitized`, `QwenImageInternal`) or folded single-frame
/// 2-D conv (`QwenImage21Diffusers`).
pub enum WanConv {
    Conv3d {
        w: Array,
        b: Array,
        st: i32,
        causal_pad_t: i32,
        ph: i32,
        pw: i32,
        layout: WanTensorLayout,
    },
    Conv2d {
        w: Array,
        b: Option<Array>,
        stride: i32,
        padding: i32,
    },
}

impl WanConv {
    /// Load a convolution matching `dialect` and `layout`.
    /// For 3-D dialects, `causal_pad_override` (e.g. `Some(2 * pt)`) specifies exact causal
    /// padding; `None` derives `kt - st` (`Wan21`). For `Conv2d` (`QwenImage21`), `spatial_stride`
    /// and `spatial_pad` determine the 2-D conv stride/pad.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &WanCausal3dConfig,
        st: i32,
        causal_pad_override: Option<i32>,
        spatial_pad_override: Option<(i32, i32)>,
        spatial_stride_2d: i32,
    ) -> Result<Self> {
        if cfg.key_dialect == WanCausal3dKeyDialect::QwenImage21Diffusers {
            let weight = w.require(&format!("{prefix}.weight"))?;
            let rank = weight.shape().len();
            if rank != 4 {
                return Err(Error::Msg(format!(
                    "qwen_image_2_1 vae: {prefix}.weight has rank {rank}, expected a 2-D conv"
                )));
            }
            let padding = spatial_pad_override.map_or(1, |(ph, _)| ph);
            return Ok(Self::Conv2d {
                w: weight.transpose_axes(&[0, 2, 3, 1])?,
                b: w.get(&format!("{prefix}.bias")).cloned(),
                stride: spatial_stride_2d,
                padding,
            });
        }

        let (weight, bias) = load_conv3d_pair(w, prefix, cfg.key_dialect)?;
        let sh = weight.shape(); // [O, kt, kh, kw, I]
        let (kt, kh, kw) = (sh[1], sh[2], sh[3]);
        let causal_pad_t = causal_pad_override.unwrap_or(kt - st);
        let (ph, pw) = spatial_pad_override.unwrap_or(((kh - 1) / 2, (kw - 1) / 2));
        Ok(Self::Conv3d {
            w: weight,
            b: bias,
            st,
            causal_pad_t,
            ph,
            pw,
            layout: cfg.layout,
        })
    }

    pub fn dtype(&self) -> Dtype {
        match self {
            Self::Conv3d { w, .. } | Self::Conv2d { w, .. } => w.dtype(),
        }
    }

    pub fn out_channels(&self) -> i32 {
        match self {
            Self::Conv3d { w, .. } | Self::Conv2d { w, .. } => w.shape()[0],
        }
    }

    pub fn causal_pad_t(&self) -> i32 {
        match self {
            Self::Conv3d { causal_pad_t, .. } => *causal_pad_t,
            Self::Conv2d { .. } => 0,
        }
    }

    /// Qwen-Image iOS decode quantum bytes for `[B, Cin, T, H, W]`.
    pub fn quantum_bytes(&self, [b, cin, t, h, w]: [u64; 5], eb: u64) -> u64 {
        let Self::Conv3d { w: weight, ph, .. } = self else {
            return 0;
        };
        let ws = weight.shape();
        let d = |i: usize| ws.get(i).copied().unwrap_or(0).max(0) as u64;
        let (cout, kvol) = (d(0), d(1) * d(2) * d(3));
        let p = (*ph).max(0) as u64;
        let staged = if p > 0 {
            2 * allocated_tensor_bytes(eb, &[b, cin, t + 2 * p, h + 2 * p, w + 2 * p])
        } else {
            allocated_tensor_bytes(eb, &[b, cin, t, h, w])
        };
        [
            staged,
            allocated_tensor_bytes(eb, &[b, t, h, w, kvol, cin]),
            2 * allocated_tensor_bytes(eb, &[b, cout, t, h, w]),
        ]
        .iter()
        .fold(0u64, |a, x| a.saturating_add(*x))
    }

    pub fn forward(&self, x: &Array, cache_x: Option<&Array>) -> Result<Array> {
        match self {
            Self::Conv2d {
                w,
                b,
                stride,
                padding,
            } => conv2d(x, w, b.as_ref(), *stride, *padding),
            Self::Conv3d {
                w,
                b,
                st,
                causal_pad_t,
                ph,
                pw,
                layout: WanTensorLayout::Ncthw,
            } => {
                let mut h = x.clone();
                let mut causal = *causal_pad_t;
                if let Some(cx) = cache_x {
                    if causal > 0 {
                        h = concatenate_axis(&[cx, &h], 2)?;
                        causal = (causal - cx.shape()[2]).max(0);
                    }
                }
                if causal > 0 || *ph > 0 || *pw > 0 {
                    h = pad(
                        &h,
                        &[(0, 0), (0, 0), (causal, 0), (*ph, *ph), (*pw, *pw)][..],
                        None,
                        None,
                    )?;
                }
                self.conv_ndhwc(&h.transpose_axes(&[0, 2, 3, 4, 1])?, w, b, *st)
            }
            Self::Conv3d {
                w,
                b,
                st,
                causal_pad_t,
                ph,
                pw,
                layout: WanTensorLayout::Nthwc,
            } => {
                let mut h = x.clone();
                let mut pad_needed = *causal_pad_t;
                if let Some(cx) = cache_x {
                    if pad_needed > 0 {
                        h = concatenate_axis(&[cx, &h], 1)?;
                        pad_needed = (pad_needed - cx.shape()[1]).max(0);
                    }
                }
                if pad_needed > 0 {
                    h = pad(
                        &h,
                        &[(0, 0), (pad_needed, 0), (0, 0), (0, 0), (0, 0)][..],
                        None,
                        None,
                    )?;
                }
                if *ph > 0 || *pw > 0 {
                    h = pad(
                        &h,
                        &[(0, 0), (0, 0), (*ph, *ph), (*pw, *pw), (0, 0)][..],
                        None,
                        None,
                    )?;
                }
                conv3d(&h, w, Some(b), (*st, 1, 1), (0, 0, 0))
            }
            Self::Conv3d {
                layout: WanTensorLayout::Nhwc2d,
                ..
            } => Err(Error::Msg(
                "wan_causal3d: Nhwc2d layout requires 2D Conv2d weights".into(),
            )),
        }
    }

    fn conv_ndhwc(&self, x_ndhwc: &Array, w: &Array, b: &Array, st: i32) -> Result<Array> {
        let y = conv3d(x_ndhwc, w, Some(b), (st, 1, 1), (0, 0, 0))?;
        Ok(y.transpose_axes(&[0, 4, 1, 2, 3])?)
    }

    /// Fused `pad(silu(norm(x)))` + conv path for Wan 2.1 when eligible, falling back to the
    /// exact reference op chain otherwise. Returns `(conv_out, optional_tail_cache_frames)`.
    pub fn forward_normed(
        &self,
        x: &Array,
        gamma: &Array,
        cfg: &WanCausal3dConfig,
        cache_x: Option<&Array>,
        tail: i32,
    ) -> Result<(Array, Option<Array>)> {
        if let Self::Conv3d {
            w,
            b,
            st,
            causal_pad_t,
            ph,
            pw,
            layout: WanTensorLayout::Ncthw,
        } = self
        {
            if cfg.norm.use_fused_norm_silu_pad {
                let norm = ChannelNorm::ChannelL2 {
                    gamma,
                    eps: cfg.norm.eps,
                };
                let mut causal = *causal_pad_t;
                let mut cache = None;
                if let Some(cx) = cache_x {
                    if causal > 0 {
                        cache = Some(cx);
                        causal = (causal - cx.shape()[2]).max(0);
                    }
                }
                let spec = PadSpec {
                    temporal: TemporalPad::Zeros {
                        front: causal,
                        back: 0,
                    },
                    cache,
                    ph: *ph,
                    pw: *pw,
                };
                if let Some(fused) = norm_silu_pad::try_fused(x, &norm, &spec, tail)? {
                    return Ok((self.conv_ndhwc(&fused.ndhwc, w, b, *st)?, fused.tail));
                }
            }
        }
        let act = silu(&apply_channel_norm(x, gamma, cfg.layout, cfg.norm)?)?;
        let tail_arr = if tail > 0 {
            Some(last_t_axis(&act, tail, cfg.layout.cached_temporal_axis()?)?)
        } else {
            None
        };
        Ok((self.forward(&act, cache_x)?, tail_arr))
    }
}

pub(super) fn cached_conv_normed(
    conv: &WanConv,
    x: &Array,
    gamma: &Array,
    cfg: &WanCausal3dConfig,
    cache: &mut FeatCache,
) -> Result<Array> {
    let idx = cache.idx;
    let t_axis = cfg.layout.cached_temporal_axis()?;
    let t = x.shape()[t_axis as usize];
    let (y, tail) =
        conv.forward_normed(x, gamma, cfg, cache.slots[idx].as_ref(), t.min(CACHE_T))?;
    let mut cache_x = tail
        .ok_or_else(|| Error::Msg("wan_causal3d: cached conv produced no cache frames".into()))?;
    if cache_x.shape()[t_axis as usize] < CACHE_T {
        if let Some(prev) = &cache.slots[idx] {
            cache_x = concatenate_axis(&[&last_t_axis(prev, 1, t_axis)?, &cache_x], t_axis)?;
        }
    }
    cache.slots[idx] = Some(cache_x);
    cache.idx += 1;
    Ok(y)
}

pub(super) fn cached_conv(
    conv: &WanConv,
    x: &Array,
    t_axis: i32,
    cache: &mut FeatCache,
) -> Result<Array> {
    let idx = cache.idx;
    let t = x.shape()[t_axis as usize];
    let mut cache_x = last_t_axis(x, t.min(CACHE_T), t_axis)?;
    if cache_x.shape()[t_axis as usize] < CACHE_T {
        if let Some(prev) = &cache.slots[idx] {
            cache_x = concatenate_axis(&[&last_t_axis(prev, 1, t_axis)?, &cache_x], t_axis)?;
        }
    }
    let y = conv.forward(x, cache.slots[idx].as_ref())?;
    cache.slots[idx] = Some(cache_x);
    cache.idx += 1;
    Ok(y)
}

/// Residual block shared across Wan 2.1, Wan 2.2, Qwen-Image, and Qwen-Image 2.1.
pub struct WanResBlock {
    norm1: Array,
    conv1: WanConv,
    norm2: Array,
    conv2: WanConv,
    shortcut: Option<WanConv>,
    variant: WanCausal3dVariant,
}

impl WanResBlock {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &WanCausal3dConfig) -> Result<Self> {
        let (norm1_k, conv1_k, norm2_k, conv2_k, shortcut_k, causal_override, pad_override) =
            match cfg.key_dialect {
                WanCausal3dKeyDialect::WanMlxFlat => (
                    format!("{prefix}.residual.0.gamma"),
                    format!("{prefix}.residual.2"),
                    format!("{prefix}.residual.3.gamma"),
                    format!("{prefix}.residual.6"),
                    format!("{prefix}.shortcut"),
                    None,
                    None,
                ),
                WanCausal3dKeyDialect::Wan22MlxSanitized => (
                    format!("{prefix}.residual.layer_0.gamma"),
                    format!("{prefix}.residual.layer_2"),
                    format!("{prefix}.residual.layer_3.gamma"),
                    format!("{prefix}.residual.layer_6"),
                    format!("{prefix}.shortcut"),
                    Some(2),
                    Some((1, 1)),
                ),
                WanCausal3dKeyDialect::QwenImageInternal => (
                    format!("{prefix}.norm1.weight"),
                    format!("{prefix}.conv1"),
                    format!("{prefix}.norm2.weight"),
                    format!("{prefix}.conv2"),
                    format!("{prefix}.skip_conv"),
                    Some(2),
                    Some((1, 1)),
                ),
                WanCausal3dKeyDialect::QwenImage21Diffusers => (
                    format!("{prefix}.norm1.gamma"),
                    format!("{prefix}.conv1"),
                    format!("{prefix}.norm2.gamma"),
                    format!("{prefix}.conv2"),
                    format!("{prefix}.conv_shortcut"),
                    Some(0),
                    Some((1, 1)),
                ),
            };

        let shortcut_weight_key = match cfg.key_dialect {
            WanCausal3dKeyDialect::QwenImageInternal => format!("{shortcut_k}.conv3d.weight"),
            _ => format!("{shortcut_k}.weight"),
        };
        let shortcut = if w.get(&shortcut_weight_key).is_some() {
            Some(WanConv::from_weights(
                w,
                &shortcut_k,
                cfg,
                1,
                Some(0),
                Some((0, 0)),
                1,
            )?)
        } else {
            None
        };

        Ok(Self {
            norm1: load_norm_gamma(w, &norm1_k, cfg.key_dialect)?,
            conv1: WanConv::from_weights(w, &conv1_k, cfg, 1, causal_override, pad_override, 1)?,
            norm2: load_norm_gamma(w, &norm2_k, cfg.key_dialect)?,
            conv2: WanConv::from_weights(w, &conv2_k, cfg, 1, causal_override, pad_override, 1)?,
            shortcut,
            variant: cfg.variant,
        })
    }

    pub fn conv1(&self) -> &WanConv {
        &self.conv1
    }

    pub fn out_channels(&self) -> i32 {
        self.conv2.out_channels()
    }

    /// Qwen-Image iOS decode quantum bytes over `[B, Cin, T, H, W]`.
    pub fn quantum_bytes(&self, x: [u64; 5], eb: u64) -> u64 {
        let [b, _, t, h, w] = x;
        let mid = [b, self.conv1.out_channels().max(0) as u64, t, h, w];
        let out = [b, self.conv2.out_channels().max(0) as u64, t, h, w];
        [
            channel_norm_bytes(x, eb),
            allocated_tensor_bytes(eb, &x),
            self.conv1.quantum_bytes(x, eb),
            channel_norm_bytes(mid, eb),
            allocated_tensor_bytes(eb, &mid),
            self.conv2.quantum_bytes(mid, eb),
            self.shortcut.as_ref().map_or(0, |s| s.quantum_bytes(x, eb)),
            allocated_tensor_bytes(eb, &out),
        ]
        .iter()
        .fold(0u64, |a, v| a.saturating_add(*v))
    }

    pub fn out_shape(&self, [b, _, t, h, w]: [u64; 5]) -> [u64; 5] {
        [b, self.conv2.out_channels().max(0) as u64, t, h, w]
    }

    fn apply_shortcut(&self, x: &Array) -> Result<Array> {
        match &self.shortcut {
            Some(s) => s.forward(x, None),
            None => Ok(x.clone()),
        }
    }

    pub fn forward(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        dead: DeadStageBuffers,
    ) -> Result<Array> {
        match self.variant {
            WanCausal3dVariant::Wan21 => {
                let h = self.apply_shortcut(x)?;
                let (y, _) = self.conv1.forward_normed(x, &self.norm1, cfg, None, 0)?;
                let (y, _) = self.conv2.forward_normed(&y, &self.norm2, cfg, None, 0)?;
                Ok(add(&y, &h)?)
            }
            WanCausal3dVariant::Wan22 => {
                let h = self.apply_shortcut(x)?;
                let y = silu(&apply_channel_norm(x, &self.norm1, cfg.layout, cfg.norm)?)?;
                let y = self.conv1.forward(&y, None)?;
                dead.materialize(&y)?;
                let y = silu(&apply_channel_norm(&y, &self.norm2, cfg.layout, cfg.norm)?)?;
                let y = self.conv2.forward(&y, None)?;
                Ok(add(&y, &h)?)
            }
            WanCausal3dVariant::QwenImage | WanCausal3dVariant::QwenImage21 => {
                let h = self.apply_shortcut(x)?;
                let y = apply_channel_norm(x, &self.norm1, cfg.layout, cfg.norm)?;
                let y = self.conv1.forward(&silu(&y)?, None)?;
                let y = apply_channel_norm(&y, &self.norm2, cfg.layout, cfg.norm)?;
                let y = self.conv2.forward(&silu(&y)?, None)?;
                Ok(add(&y, &h)?)
            }
        }
    }

    pub fn forward_decode(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        dead: DeadStageBuffers,
    ) -> Result<Array> {
        if cfg.enable_ios_quanta {
            decode_quantum(
                DECODE_RESNET_QUANTUM,
                self.quantum_bytes(ncthw(x), element_bytes(x)),
                || self.forward(x, cfg, dead),
            )
        } else {
            self.forward(x, cfg, dead)
        }
    }

    pub(super) fn forward_cached(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        cache: &mut FeatCache,
    ) -> Result<Array> {
        let t_axis = cfg.layout.cached_temporal_axis()?;
        let h = self.apply_shortcut(x)?;
        let y = if cfg.norm.use_fused_norm_silu_pad {
            cached_conv_normed(&self.conv1, x, &self.norm1, cfg, cache)?
        } else {
            let act = silu(&apply_channel_norm(x, &self.norm1, cfg.layout, cfg.norm)?)?;
            cached_conv(&self.conv1, &act, t_axis, cache)?
        };
        DeadStageBuffers::Release.materialize_with_cache(&y, cache)?;
        let y = if cfg.norm.use_fused_norm_silu_pad {
            cached_conv_normed(&self.conv2, &y, &self.norm2, cfg, cache)?
        } else {
            let act = silu(&apply_channel_norm(&y, &self.norm2, cfg.layout, cfg.norm)?)?;
            cached_conv(&self.conv2, &act, t_axis, cache)?
        };
        Ok(add(&y, &h)?)
    }
}

/// Per-frame single-head spatial self-attention (`head_dim = C`), shared across all four variants.
pub struct WanAttnBlock {
    norm: Array,
    qkv_w: Array,
    qkv_b: Option<Array>,
    proj_w: Array,
    proj_b: Option<Array>,
    layout: WanTensorLayout,
    norm_spec: WanChannelNormSpec,
}

impl WanAttnBlock {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &WanCausal3dConfig) -> Result<Self> {
        let (norm_k, qkv_wk, qkv_bk, proj_wk, proj_bk, transpose_2d) = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => (
                format!("{prefix}.norm.gamma"),
                format!("{prefix}.to_qkv.weight"),
                format!("{prefix}.to_qkv.bias"),
                format!("{prefix}.proj.weight"),
                format!("{prefix}.proj.bias"),
                false,
            ),
            WanCausal3dKeyDialect::Wan22MlxSanitized => (
                format!("{prefix}.norm.gamma"),
                format!("{prefix}.to_qkv_weight"),
                format!("{prefix}.to_qkv_bias"),
                format!("{prefix}.proj_weight"),
                format!("{prefix}.proj_bias"),
                false,
            ),
            WanCausal3dKeyDialect::QwenImageInternal => (
                format!("{prefix}.norm.weight"),
                format!("{prefix}.to_qkv.weight"),
                format!("{prefix}.to_qkv.bias"),
                format!("{prefix}.proj.weight"),
                format!("{prefix}.proj.bias"),
                false,
            ),
            WanCausal3dKeyDialect::QwenImage21Diffusers => (
                format!("{prefix}.norm.gamma"),
                format!("{prefix}.to_qkv.weight"),
                format!("{prefix}.to_qkv.bias"),
                format!("{prefix}.proj.weight"),
                format!("{prefix}.proj.bias"),
                true,
            ),
        };
        let norm = load_norm_gamma(w, &norm_k, cfg.key_dialect)?;
        let qkv_w = {
            let raw = w.require(&qkv_wk)?;
            if transpose_2d {
                if raw.shape().len() != 4 {
                    return Err(Error::Msg(format!(
                        "qwen_image_2_1 vae: {qkv_wk} has rank {}, expected a 2-D conv",
                        raw.shape().len()
                    )));
                }
                raw.transpose_axes(&[0, 2, 3, 1])?
            } else {
                raw.clone()
            }
        };
        let proj_w = {
            let raw = w.require(&proj_wk)?;
            if transpose_2d {
                if raw.shape().len() != 4 {
                    return Err(Error::Msg(format!(
                        "qwen_image_2_1 vae: {proj_wk} has rank {}, expected a 2-D conv",
                        raw.shape().len()
                    )));
                }
                raw.transpose_axes(&[0, 2, 3, 1])?
            } else {
                raw.clone()
            }
        };
        Ok(Self {
            norm,
            qkv_w,
            qkv_b: if transpose_2d {
                w.get(&qkv_bk).cloned()
            } else {
                Some(w.require(&qkv_bk)?.clone())
            },
            proj_w,
            proj_b: if transpose_2d {
                w.get(&proj_bk).cloned()
            } else {
                Some(w.require(&proj_bk)?.clone())
            },
            layout: cfg.layout,
            norm_spec: cfg.norm,
        })
    }

    pub fn query_rows(&self, x: [u64; 5], plan: AttentionPlan<'_>) -> u64 {
        let [b, _, t, h, w] = x;
        let tokens = (h * w).min(i32::MAX as u64) as i32;
        let frames = (b * t).min(i32::MAX as u64) as i32;
        plan.budget
            .query_block(frames, 1, tokens, tokens)
            .clamp(0, tokens) as u64
    }

    pub fn quantum_geometry(
        &self,
        x: [u64; 5],
        eb: u64,
        plan: AttentionPlan<'_>,
    ) -> AttentionBlockGeometry {
        let [b, c, t, h, w] = x;
        let tokens = h * w;
        let query_rows = self.query_rows(x, plan);
        AttentionBlockGeometry {
            batch: b * t,
            tokens,
            dim: c,
            heads: 1,
            context_tokens: 0,
            ff_hidden: 0,
            query_rows,
            element_bytes: eb,
            weight_bytes: 0,
            attn_hidden_live: if query_rows < tokens { 10 } else { 18 },
            context_live: 0,
            scores: Scores::Materialized {
                live: 1,
                element_bytes: eb,
            },
            mlp_hidden_live: 0,
            ff_live: 0,
        }
    }

    pub fn decode_plan(enable_ios_quanta: bool) -> AttentionPlan<'static> {
        if enable_ios_quanta && crate::ios_quantum::enabled() {
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(
                DECODE_ATTENTION_SCORE_ELEMENTS,
                true,
            ))
        } else {
            AttentionPlan::UNBOUNDED
        }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_bounded(x, AttentionPlan::UNBOUNDED)
    }

    pub fn forward_decode(&self, x: &Array, cfg: &WanCausal3dConfig) -> Result<Array> {
        let plan = Self::decode_plan(cfg.enable_ios_quanta);
        if cfg.enable_ios_quanta {
            let scratch = crate::ios_quantum::attention_block_bytes(self.quantum_geometry(
                ncthw(x),
                element_bytes(x),
                plan,
            ));
            decode_quantum(DECODE_ATTENTION_QUANTUM, scratch, || {
                self.forward_bounded(x, plan)
            })
        } else {
            self.forward_bounded(x, plan)
        }
    }

    pub fn forward_bounded(&self, x_in: &Array, plan: AttentionPlan<'_>) -> Result<Array> {
        let sh = x_in.shape();
        match self.layout {
            WanTensorLayout::Ncthw => {
                let (b, c, t, h, w) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
                let bt = b * t;
                let x = x_in
                    .transpose_axes(&[0, 2, 1, 3, 4])?
                    .reshape(&[bt, c, h, w])?;
                let normed =
                    apply_channel_norm(&x, &self.norm, WanTensorLayout::Ncthw, self.norm_spec)?
                        .transpose_axes(&[0, 2, 3, 1])?;
                let qkv = conv2d(&normed, &self.qkv_w, self.qkv_b.as_ref(), 1, 0)?;
                let qkv = qkv.reshape(&[bt, h * w, 3 * c])?;
                let parts = split(&qkv, 3, 2)?;
                let q = parts[0].expand_dims(1)?;
                let k = parts[1].expand_dims(1)?;
                let v = parts[2].expand_dims(1)?;
                let scale = (c as f32).powf(-0.5);
                let o = sdpa_budgeted_bhsd(&q, &k, &v, scale, None, plan)?;
                let o = o.reshape(&[bt, h, w, c])?;
                let o = conv2d(&o, &self.proj_w, self.proj_b.as_ref(), 1, 0)?;
                let o = o
                    .transpose_axes(&[0, 3, 1, 2])?
                    .reshape(&[b, t, c, h, w])?
                    .transpose_axes(&[0, 2, 1, 3, 4])?;
                Ok(add(&o, x_in)?)
            }
            WanTensorLayout::Nthwc => {
                let (b, t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
                let bt = b * t;
                let xf = x_in.reshape(&[bt, h, w, c])?;
                let normed =
                    apply_channel_norm(&xf, &self.norm, WanTensorLayout::Nthwc, self.norm_spec)?;
                let qkv = conv2d(&normed, &self.qkv_w, self.qkv_b.as_ref(), 1, 0)?;
                let qkv = qkv.reshape(&[bt, h * w, 3 * c])?;
                let parts = split(&qkv, 3, 2)?;
                let q = parts[0].expand_dims(1)?;
                let k = parts[1].expand_dims(1)?;
                let v = parts[2].expand_dims(1)?;
                let scale = (c as f32).powf(-0.5);
                let o = sdpa_budgeted_bhsd(&q, &k, &v, scale, None, plan)?;
                let o = o.reshape(&[bt, h, w, c])?;
                let o = conv2d(&o, &self.proj_w, self.proj_b.as_ref(), 1, 0)?;
                let o = o.reshape(&[b, t, h, w, c])?;
                Ok(add(&o, x_in)?)
            }
            WanTensorLayout::Nhwc2d => {
                let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
                let normed =
                    apply_channel_norm(x_in, &self.norm, WanTensorLayout::Nhwc2d, self.norm_spec)?;
                let qkv = conv2d(&normed, &self.qkv_w, self.qkv_b.as_ref(), 1, 0)?.reshape(&[
                    b,
                    1,
                    h * w,
                    3 * c,
                ])?;
                let parts = split(&qkv, 3, 3)?;
                let scale = (c as f32).powf(-0.5);
                let attended =
                    sdpa_budgeted_bhsd(&parts[0], &parts[1], &parts[2], scale, None, plan)?;
                let o = conv2d(
                    &attended.reshape(&[b, h, w, c])?,
                    &self.proj_w,
                    self.proj_b.as_ref(),
                    1,
                    0,
                )?;
                Ok(add(&o, x_in)?)
            }
        }
    }
}

/// Temporal upsampling strategy for one `WanResample` chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TemporalUpsamplePlan {
    /// `temporal_causal && first_chunk && t <= 1`: keep frame 0 directly (`t = 1`), skip `time_conv`.
    KeepSingleFrame,
    /// `temporal_causal && first_chunk && t > 1`: keep frame 0 and double `1..t` -> `2 * t - 1`.
    KeepFirstDoubleRest,
    /// Non-causal or continuation chunk: run `time_conv` across all `t` frames -> `2 * t`.
    DoubleAll,
}

impl TemporalUpsamplePlan {
    pub(super) const fn for_chunk(temporal_causal: bool, first_chunk: bool, t: i32) -> Self {
        if temporal_causal && first_chunk {
            if t > 1 {
                Self::KeepFirstDoubleRest
            } else {
                Self::KeepSingleFrame
            }
        } else {
            Self::DoubleAll
        }
    }
}

/// Spatial (and optional temporal) 2× resample shared across all four variants.
pub struct WanResample {
    conv_w: Array,
    conv_b: Option<Array>,
    time_conv: Option<WanConv>,
    upsample: bool,
    layout: WanTensorLayout,
}

impl WanResample {
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &WanCausal3dConfig,
        upsample: bool,
        temporal: bool,
    ) -> Result<Self> {
        let (conv_wk, conv_bk, transpose_2d) = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => (
                format!("{prefix}.resample.1.weight"),
                format!("{prefix}.resample.1.bias"),
                false,
            ),
            WanCausal3dKeyDialect::Wan22MlxSanitized => (
                format!("{prefix}.resample_weight"),
                format!("{prefix}.resample_bias"),
                false,
            ),
            WanCausal3dKeyDialect::QwenImageInternal => (
                format!("{prefix}.resample_conv.weight"),
                format!("{prefix}.resample_conv.bias"),
                false,
            ),
            WanCausal3dKeyDialect::QwenImage21Diffusers => (
                format!("{prefix}.resample.1.weight"),
                format!("{prefix}.resample.1.bias"),
                true,
            ),
        };
        let time_conv = if temporal {
            let st = if upsample { 1 } else { 2 };
            let causal_override = match cfg.key_dialect {
                WanCausal3dKeyDialect::Wan22MlxSanitized => Some(if upsample { 2 } else { 0 }),
                _ => None,
            };
            Some(WanConv::from_weights(
                w,
                &format!("{prefix}.time_conv"),
                cfg,
                st,
                causal_override,
                Some((0, 0)),
                1,
            )?)
        } else {
            None
        };
        let conv_w = {
            let raw = w.require(&conv_wk)?;
            if transpose_2d {
                if raw.shape().len() != 4 {
                    return Err(Error::Msg(format!(
                        "qwen_image_2_1 vae: {conv_wk} has rank {}, expected a 2-D conv",
                        raw.shape().len()
                    )));
                }
                raw.transpose_axes(&[0, 2, 3, 1])?
            } else {
                raw.clone()
            }
        };
        let conv_b = if transpose_2d {
            w.get(&conv_bk).cloned()
        } else {
            Some(w.require(&conv_bk)?.clone())
        };
        Ok(Self {
            conv_w,
            conv_b,
            time_conv,
            upsample,
            layout: cfg.layout,
        })
    }

    pub fn has_time_conv(&self) -> bool {
        self.time_conv.is_some()
    }

    pub fn quantum_bytes(&self, [b, c, t, h, w]: [u64; 5], eb: u64) -> u64 {
        let ws = self.conv_w.shape();
        let d = |i: usize| ws.get(i).copied().unwrap_or(0).max(0) as u64;
        let (cout, kh, kw) = (d(0), d(1), d(2));
        let bt = b * t;
        let (staged, conv_in, (oh, ow)) = if self.upsample {
            let (uh, uw) = (2 * h, 2 * w);
            (
                allocated_tensor_bytes(eb, &[bt, uh, uw, c]),
                allocated_tensor_bytes(eb, &[bt, uh + 2, uw + 2, c]),
                (uh, uw),
            )
        } else {
            (
                allocated_tensor_bytes(eb, &[bt, h + 1, w + 1, c]),
                0,
                (h.div_ceil(2), w.div_ceil(2)),
            )
        };
        [
            allocated_tensor_bytes(eb, &[bt, h, w, c]),
            staged,
            conv_in,
            allocated_tensor_bytes(eb, &[bt, oh, ow, kh * kw * c]),
            2 * allocated_tensor_bytes(eb, &[bt, oh, ow, cout]),
            allocated_tensor_bytes(eb, &[bt, oh, ow, cout]),
        ]
        .iter()
        .fold(0u64, |a, x| a.saturating_add(*x))
    }

    pub fn out_shape(&self, [b, _, t, h, w]: [u64; 5]) -> [u64; 5] {
        let c = self.conv_w.shape()[0].max(0) as u64;
        if self.upsample {
            [b, c, t, 2 * h, 2 * w]
        } else {
            [b, c, t, h.div_ceil(2), w.div_ceil(2)]
        }
    }

    pub fn forward_upsample(
        &self,
        x_in: &Array,
        first_chunk: bool,
        temporal_causal: bool,
        cfg: &WanCausal3dConfig,
    ) -> Result<Array> {
        let exec = || -> Result<Array> {
            let sh = x_in.shape();
            match self.layout {
                WanTensorLayout::Ncthw => {
                    let (b, c) = (sh[0], sh[1]);
                    let (mut x, mut t, h, w) = (x_in.clone(), sh[2], sh[3], sh[4]);
                    if let Some(tc) = &self.time_conv {
                        let xt = tc.forward(&x, None)?.reshape(&[b, 2, c, t, h, w])?;
                        x = xt.transpose_axes(&[0, 2, 3, 1, 4, 5])?.reshape(&[
                            b,
                            c,
                            t * 2,
                            h,
                            w,
                        ])?;
                        t *= 2;
                    }
                    let xs = x
                        .transpose_axes(&[0, 2, 3, 4, 1])?
                        .reshape(&[b * t, h, w, c])?;
                    let up = upsample_nearest(&xs, 2)?;
                    let y = conv2d(&up, &self.conv_w, self.conv_b.as_ref(), 1, 1)?;
                    let c_out = y.shape()[3];
                    Ok(y.reshape(&[b, t, h * 2, w * 2, c_out])?
                        .transpose_axes(&[0, 4, 1, 2, 3])?)
                }
                WanTensorLayout::Nthwc => {
                    let (b, _t0, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
                    let mut x = x_in.clone();
                    if let Some(tc) = &self.time_conv {
                        let t = x.shape()[1];
                        match TemporalUpsamplePlan::for_chunk(temporal_causal, first_chunk, t) {
                            TemporalUpsamplePlan::KeepSingleFrame => {
                                // Single-latent-frame causal chunk stays at t == 1, matching
                                // `WanDupUp` (slices `1..2`) and `WAN_VAE22_TILING_LAW`.
                            }
                            TemporalUpsamplePlan::KeepFirstDoubleRest => {
                                let first = slice_axis(&x, 1, 0, 1)?;
                                let rest = slice_axis(&x, 1, 1, t)?;
                                let tc_out =
                                    tc.forward(&rest, None)?.reshape(&[b, t - 1, h, w, 2, c])?;
                                let inter = tc_out
                                    .transpose_axes(&[0, 1, 4, 2, 3, 5])?
                                    .reshape(&[b, (t - 1) * 2, h, w, c])?;
                                x = concatenate_axis(&[&first, &inter], 1)?;
                                MlxExecPolicy::new().materialize(&x)?;
                            }
                            TemporalUpsamplePlan::DoubleAll => {
                                let tc_out = tc.forward(&x, None)?.reshape(&[b, t, h, w, 2, c])?;
                                x = tc_out.transpose_axes(&[0, 1, 4, 2, 3, 5])?.reshape(&[
                                    b,
                                    t * 2,
                                    h,
                                    w,
                                    c,
                                ])?;
                                MlxExecPolicy::new().materialize(&x)?;
                            }
                        }
                    }
                    let t = x.shape()[1];
                    let xs = x.reshape(&[b * t, h, w, c])?;
                    let up = upsample_nearest(&xs, 2)?;
                    let y = conv2d(&up, &self.conv_w, self.conv_b.as_ref(), 1, 1)?;
                    let c_out = y.shape()[3];
                    Ok(y.reshape(&[b, t, h * 2, w * 2, c_out])?)
                }
                WanTensorLayout::Nhwc2d => {
                    let up = upsample_nearest(x_in, 2)?;
                    conv2d(&up, &self.conv_w, self.conv_b.as_ref(), 1, 1)
                }
            }
        };
        if cfg.enable_ios_quanta {
            decode_quantum(
                DECODE_UPSAMPLE_QUANTUM,
                self.quantum_bytes(ncthw(x_in), element_bytes(x_in)),
                exec,
            )
        } else {
            exec()
        }
    }

    pub fn forward_downsample(
        &self,
        x_in: &Array,
        mut cache: Option<&mut FeatCache>,
    ) -> Result<Array> {
        let sh = x_in.shape();
        match self.layout {
            WanTensorLayout::Ncthw => {
                let (b, c, t, h, w) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
                let xs = x_in
                    .transpose_axes(&[0, 2, 3, 4, 1])?
                    .reshape(&[b * t, h, w, c])?;
                let xp = pad(&xs, &[(0, 0), (0, 1), (0, 1), (0, 0)][..], None, None)?;
                let y = conv2d(&xp, &self.conv_w, self.conv_b.as_ref(), 2, 0)?;
                let (h2, w2, c2) = (y.shape()[1], y.shape()[2], y.shape()[3]);
                let mut x = y
                    .reshape(&[b, t, h2, w2, c2])?
                    .transpose_axes(&[0, 4, 1, 2, 3])?;
                if let (Some(tc), Some(cache)) = (&self.time_conv, cache.as_deref_mut()) {
                    let idx = cache.idx;
                    if cache.slots[idx].is_none() {
                        cache.slots[idx] = Some(x.clone());
                    } else {
                        let new_cache = last_t_axis(&x, 1, 2)?;
                        let prev_last = last_t_axis(cache.slots[idx].as_ref().unwrap(), 1, 2)?;
                        x = tc.forward(&x, Some(&prev_last))?;
                        cache.slots[idx] = Some(new_cache);
                    }
                    cache.idx += 1;
                }
                Ok(x)
            }
            WanTensorLayout::Nthwc => {
                let (b, t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
                let xs = x_in.reshape(&[b * t, h, w, c])?;
                let xp = pad(&xs, &[(0, 0), (0, 1), (0, 1), (0, 0)][..], None, None)?;
                let y = conv2d(&xp, &self.conv_w, self.conv_b.as_ref(), 2, 0)?;
                let (h2, w2, c2) = (y.shape()[1], y.shape()[2], y.shape()[3]);
                let mut x = y.reshape(&[b, t, h2, w2, c2])?;
                if let (Some(tc), Some(cache)) = (&self.time_conv, cache.as_deref_mut()) {
                    let idx = cache.idx;
                    if cache.slots[idx].is_none() {
                        cache.slots[idx] = Some(x.clone());
                    } else {
                        let save_x = last_t_axis(&x, 1, 1)?;
                        let prev_last = last_t_axis(cache.slots[idx].as_ref().unwrap(), 1, 1)?;
                        x = tc.forward(&concatenate_axis(&[&prev_last, &x], 1)?, None)?;
                        cache.slots[idx] = Some(save_x);
                    }
                    cache.idx += 1;
                }
                Ok(x)
            }
            WanTensorLayout::Nhwc2d => {
                let padded = pad(x_in, &[(0, 0), (0, 1), (0, 1), (0, 0)][..], None, None)?;
                conv2d(&padded, &self.conv_w, self.conv_b.as_ref(), 2, 0)
            }
        }
    }
}

/// np.repeat over the last axis (`Wan22` `DupUp3D`).
pub fn repeat_last(x: &Array, repeats: i32) -> Result<Array> {
    if repeats == 1 {
        return Ok(x.clone());
    }
    let sh = x.shape();
    let c = sh[sh.len() - 1];
    let mut sh_one = sh.to_vec();
    sh_one.push(1);
    let mut sh_rep = sh.to_vec();
    sh_rep.push(repeats);
    let bc = broadcast_to(&x.reshape(&sh_one)?, &sh_rep)?;
    let mut sh_out = sh.to_vec();
    *sh_out.last_mut().unwrap() = c * repeats;
    Ok(bc.reshape(&sh_out)?)
}

/// Parameter-free channel-duplicating upsample shortcut (`Wan22` 5-D NTHWC and `QwenImage21` 4-D NHWC).
pub struct WanDupUp {
    in_c: i32,
    out_c: i32,
    factor_t: i32,
    factor_s: i32,
    layout: WanTensorLayout,
}

impl WanDupUp {
    pub fn new(
        in_c: i32,
        out_c: i32,
        factor_t: i32,
        factor_s: i32,
        layout: WanTensorLayout,
    ) -> Self {
        Self {
            in_c,
            out_c,
            factor_t,
            factor_s,
            layout,
        }
    }

    pub fn forward(&self, x: &Array, first_chunk: bool) -> Result<Array> {
        let sh = x.shape();
        let (ft, fs) = (self.factor_t, self.factor_s);
        let factor = ft * fs * fs;
        let repeats = self.out_c * factor / self.in_c;
        match self.layout {
            WanTensorLayout::Nthwc => {
                let (b, t, h, w) = (sh[0], sh[1], sh[2], sh[3]);
                let x = repeat_last(x, repeats)?;
                let x = x.reshape(&[b, t, h, w, self.out_c, ft, fs, fs])?;
                let x = x.transpose_axes(&[0, 1, 5, 2, 6, 3, 7, 4])?;
                let x = x.reshape(&[b, t * ft, h * fs, w * fs, self.out_c])?;
                if first_chunk {
                    slice_axis(&x, 1, ft - 1, t * ft)
                } else {
                    Ok(x)
                }
            }
            WanTensorLayout::Nhwc2d => {
                let (b, h, w) = (sh[0], sh[1], sh[2]);
                let mut index = Vec::with_capacity((self.out_c * fs * fs) as usize);
                for o in 0..self.out_c {
                    for i in 0..fs {
                        for j in 0..fs {
                            let flat = ((o * ft + (ft - 1)) * fs + i) * fs + j;
                            index.push(flat / repeats);
                        }
                    }
                }
                let index = Array::from_slice(&index, &[index.len() as i32]);
                Ok(x.take_axis(&index, 3)?
                    .reshape(&[b, h, w, self.out_c, fs, fs])?
                    .transpose_axes(&[0, 1, 4, 2, 5, 3])?
                    .reshape(&[b, h * fs, w * fs, self.out_c])?)
            }
            WanTensorLayout::Ncthw => Err(Error::Msg(
                "wan_causal3d: DupUp does not support NCTHW".into(),
            )),
        }
    }
}

/// Parameter-free group-mean downsample shortcut (`Wan22` 5-D NTHWC and `QwenImage21` 4-D NHWC).
pub struct WanAvgDown {
    in_c: i32,
    out_c: i32,
    factor_t: i32,
    factor_s: i32,
    layout: WanTensorLayout,
}

impl WanAvgDown {
    pub fn new(
        in_c: i32,
        out_c: i32,
        factor_t: i32,
        factor_s: i32,
        layout: WanTensorLayout,
    ) -> Self {
        Self {
            in_c,
            out_c,
            factor_t,
            factor_s,
            layout,
        }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (ft, fs) = (self.factor_t, self.factor_s);
        match self.layout {
            WanTensorLayout::Nthwc => {
                let (b, mut t, h, w, c) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
                let factor = ft * fs * fs;
                let group_size = self.in_c * factor / self.out_c;
                let mut x = x.clone();
                let pad_t = (ft - t % ft) % ft;
                if pad_t > 0 {
                    x = pad(
                        &x,
                        &[(0, 0), (pad_t, 0), (0, 0), (0, 0), (0, 0)][..],
                        None,
                        None,
                    )?;
                    t += pad_t;
                }
                let x = x.reshape(&[b, t / ft, ft, h / fs, fs, w / fs, fs, c])?;
                let x = x.transpose_axes(&[0, 1, 3, 5, 7, 2, 4, 6])?;
                let x = x.reshape(&[b, t / ft, h / fs, w / fs, c * factor])?;
                let x = x.reshape(&[b, t / ft, h / fs, w / fs, self.out_c, group_size])?;
                Ok(mean_axis(&x, 5, false)?)
            }
            WanTensorLayout::Nhwc2d => {
                let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
                let (h2, w2) = (h / fs, w / fs);
                let folded = x
                    .reshape(&[b, h2, fs, w2, fs, c])?
                    .transpose_axes(&[0, 1, 3, 5, 2, 4])?
                    .reshape(&[b, h2, w2, c, fs * fs])?;
                let folded = if ft > 1 {
                    let real = folded.reshape(&[b, h2, w2, c, 1, fs * fs])?;
                    let zero = zeros_like(&real)?;
                    concatenate_axis(&[&zero, &real], 4)?.reshape(&[b, h2, w2, c * 2 * fs * fs])?
                } else {
                    folded.reshape(&[b, h2, w2, c * fs * fs])?
                };
                let total = folded.shape()[3];
                let group = total / self.out_c;
                let grouped = folded.reshape(&[b, h2, w2, self.out_c, group])?;
                Ok(mean_axis(&grouped, 4, false)?)
            }
            WanTensorLayout::Ncthw => Err(Error::Msg(
                "wan_causal3d: AvgDown does not support NCTHW".into(),
            )),
        }
    }
}

/// `resnet0 -> attn -> resnet1` mid-block shared across all four variants.
pub struct WanMidBlock {
    resnet0: WanResBlock,
    attn: WanAttnBlock,
    resnet1: WanResBlock,
}

impl WanMidBlock {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &WanCausal3dConfig) -> Result<Self> {
        let (r0, a0, r1) = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat | WanCausal3dKeyDialect::Wan22MlxSanitized => (
                format!("{prefix}.0"),
                format!("{prefix}.1"),
                format!("{prefix}.2"),
            ),
            WanCausal3dKeyDialect::QwenImageInternal
            | WanCausal3dKeyDialect::QwenImage21Diffusers => (
                format!("{prefix}.resnets.0"),
                format!("{prefix}.attentions.0"),
                format!("{prefix}.resnets.1"),
            ),
        };
        Ok(Self {
            resnet0: WanResBlock::from_weights(w, &r0, cfg)?,
            attn: WanAttnBlock::from_weights(w, &a0, cfg)?,
            resnet1: WanResBlock::from_weights(w, &r1, cfg)?,
        })
    }

    pub fn parts(&self) -> (&WanResBlock, &WanAttnBlock, &WanResBlock) {
        (&self.resnet0, &self.attn, &self.resnet1)
    }

    pub fn forward(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        dead: DeadStageBuffers,
    ) -> Result<Array> {
        let x = self.resnet0.forward_decode(x, cfg, dead)?;
        let x = self.attn.forward_decode(&x, cfg)?;
        self.resnet1.forward_decode(&x, cfg, dead)
    }

    pub(super) fn forward_cached(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        cache: &mut FeatCache,
    ) -> Result<Array> {
        let dead = DeadStageBuffers::Release;
        let x = self.resnet0.forward_cached(x, cfg, cache)?;
        dead.materialize_with_cache(&x, cache)?;
        let x = self.attn.forward(&x)?;
        dead.materialize_with_cache(&x, cache)?;
        let x = self.resnet1.forward_cached(&x, cfg, cache)?;
        dead.materialize_with_cache(&x, cache)?;
        Ok(x)
    }

    pub fn decode_quanta(
        &self,
        x: [u64; 5],
        eb: u64,
        plan: AttentionPlan<'_>,
        out: &mut Vec<(&'static str, u64)>,
    ) -> [u64; 5] {
        out.push((DECODE_RESNET_QUANTUM, self.resnet0.quantum_bytes(x, eb)));
        let x = self.resnet0.out_shape(x);
        out.push((
            DECODE_ATTENTION_QUANTUM,
            crate::ios_quantum::attention_block_bytes(self.attn.quantum_geometry(x, eb, plan)),
        ));
        out.push((DECODE_RESNET_QUANTUM, self.resnet1.quantum_bytes(x, eb)));
        self.resnet1.out_shape(x)
    }
}

/// Output / bottleneck head: `norm -> SiLU -> conv`.
pub struct WanHead {
    norm: Array,
    conv: WanConv,
}

impl WanHead {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &WanCausal3dConfig) -> Result<Self> {
        let (norm_k, conv_k, causal_override, pad_override) = match cfg.key_dialect {
            WanCausal3dKeyDialect::WanMlxFlat => (
                format!("{prefix}.0.gamma"),
                format!("{prefix}.2"),
                None,
                None,
            ),
            WanCausal3dKeyDialect::Wan22MlxSanitized => (
                format!("{prefix}.layer_0.gamma"),
                format!("{prefix}.layer_2"),
                Some(2),
                Some((1, 1)),
            ),
            WanCausal3dKeyDialect::QwenImageInternal => (
                format!("{prefix}.norm_out.weight"),
                format!("{prefix}.conv_out"),
                Some(2),
                Some((1, 1)),
            ),
            WanCausal3dKeyDialect::QwenImage21Diffusers => (
                format!("{prefix}.norm_out.gamma"),
                format!("{prefix}.conv_out"),
                Some(0),
                Some((1, 1)),
            ),
        };
        Ok(Self {
            norm: load_norm_gamma(w, &norm_k, cfg.key_dialect)?,
            conv: WanConv::from_weights(w, &conv_k, cfg, 1, causal_override, pad_override, 1)?,
        })
    }

    pub(super) fn norm(&self) -> &Array {
        &self.norm
    }

    pub fn conv(&self) -> &WanConv {
        &self.conv
    }

    pub fn quantum_bytes(&self, x: [u64; 5], eb: u64) -> u64 {
        channel_norm_bytes(x, eb)
            .saturating_add(allocated_tensor_bytes(eb, &x))
            .saturating_add(self.conv.quantum_bytes(x, eb))
    }

    pub fn forward(&self, x: &Array, cfg: &WanCausal3dConfig) -> Result<Array> {
        match cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let (out, _) = self.conv.forward_normed(x, &self.norm, cfg, None, 0)?;
                Ok(out)
            }
            WanCausal3dVariant::QwenImage => {
                let body = || -> Result<Array> {
                    let y = apply_channel_norm(x, &self.norm, cfg.layout, cfg.norm)?;
                    self.conv.forward(&silu(&y)?, None)
                };
                if cfg.enable_ios_quanta {
                    decode_quantum(
                        DECODE_OUTPUT_QUANTUM,
                        self.quantum_bytes(ncthw(x), element_bytes(x)),
                        body,
                    )
                } else {
                    body()
                }
            }
            WanCausal3dVariant::Wan22 | WanCausal3dVariant::QwenImage21 => {
                let y = apply_channel_norm(x, &self.norm, cfg.layout, cfg.norm)?;
                self.conv.forward(&silu(&y)?, None)
            }
        }
    }

    pub(super) fn forward_cached(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        cache: &mut FeatCache,
    ) -> Result<Array> {
        if cfg.norm.use_fused_norm_silu_pad {
            cached_conv_normed(&self.conv, x, &self.norm, cfg, cache)
        } else {
            let t_axis = cfg.layout.cached_temporal_axis()?;
            let y = silu(&apply_channel_norm(x, &self.norm, cfg.layout, cfg.norm)?)?;
            cached_conv(&self.conv, &y, t_axis, cache)
        }
    }
}

/// Decoder up-stage (`resblocks` + optional `upsample` + optional `DupUp` shortcut).
pub struct WanDecoderStage {
    pub resblocks: Vec<WanResBlock>,
    pub upsample: Option<WanResample>,
    pub shortcut: Option<WanDupUp>,
}

impl WanDecoderStage {
    pub fn forward(
        &self,
        x: &Array,
        first_chunk: bool,
        cfg: &WanCausal3dConfig,
        dead: DeadStageBuffers,
    ) -> Result<Array> {
        match cfg.variant {
            WanCausal3dVariant::Wan21 => {
                let mut h = x.clone();
                for rb in &self.resblocks {
                    h = rb.forward(&h, cfg, DeadStageBuffers::Keep)?;
                    if dead.releases() {
                        dead.materialize(&h)?;
                    }
                }
                if let Some(up) = &self.upsample {
                    h = up.forward_upsample(&h, first_chunk, cfg.temporal_causal_decode, cfg)?;
                    if dead.releases() {
                        dead.materialize(&h)?;
                    }
                }
                Ok(h)
            }
            WanCausal3dVariant::Wan22 => {
                let mut x_main = x.clone();
                for rb in &self.resblocks {
                    x_main = rb.forward(&x_main, cfg, dead)?;
                    dead.materialize(&x_main)?;
                }
                if let Some(up) = &self.upsample {
                    x_main =
                        up.forward_upsample(&x_main, first_chunk, cfg.temporal_causal_decode, cfg)?;
                    dead.materialize(&x_main)?;
                }
                match &self.shortcut {
                    Some(sc) => {
                        let x_shortcut = sc.forward(x, first_chunk)?;
                        dead.materialize(&x_shortcut)?;
                        Ok(add(&x_main, &x_shortcut)?)
                    }
                    None => Ok(x_main),
                }
            }
            WanCausal3dVariant::QwenImage | WanCausal3dVariant::QwenImage21 => {
                let mut h = x.clone();
                for rb in &self.resblocks {
                    h = rb.forward_decode(&h, cfg, DeadStageBuffers::Keep)?;
                }
                if let Some(up) = &self.upsample {
                    h = up.forward_upsample(&h, first_chunk, cfg.temporal_causal_decode, cfg)?;
                }
                match &self.shortcut {
                    Some(sc) => Ok(add(&h, &sc.forward(x, first_chunk)?)?),
                    None => Ok(h),
                }
            }
        }
    }

    pub fn decode_quanta(
        &self,
        mut x: [u64; 5],
        eb: u64,
        out: &mut Vec<(&'static str, u64)>,
    ) -> [u64; 5] {
        for r in &self.resblocks {
            out.push((DECODE_RESNET_QUANTUM, r.quantum_bytes(x, eb)));
            x = r.out_shape(x);
        }
        if let Some(u) = &self.upsample {
            out.push((DECODE_UPSAMPLE_QUANTUM, u.quantum_bytes(x, eb)));
            x = u.out_shape(x);
        }
        x
    }
}

/// Encoder down-stage (`resblocks` + optional `downsample` + optional `AvgDown` shortcut).
pub struct WanEncoderStage {
    pub resblocks: Vec<WanResBlock>,
    pub downsample: Option<WanResample>,
    pub shortcut: Option<WanAvgDown>,
}

impl WanEncoderStage {
    pub fn cached_convs(&self) -> usize {
        self.resblocks.len() * 2
            + self
                .downsample
                .as_ref()
                .map(|d| usize::from(d.has_time_conv()))
                .unwrap_or(0)
    }

    pub(super) fn forward_cached(
        &self,
        x: &Array,
        cfg: &WanCausal3dConfig,
        cache: &mut FeatCache,
    ) -> Result<Array> {
        let dead = DeadStageBuffers::Release;
        let mut h = x.clone();
        match &self.shortcut {
            Some(sc) => {
                let x_shortcut = sc.forward(x)?;
                dead.materialize_with_cache(&x_shortcut, cache)?;
                for rb in &self.resblocks {
                    h = rb.forward_cached(&h, cfg, cache)?;
                    dead.materialize_with_cache(&h, cache)?;
                }
                if let Some(d) = &self.downsample {
                    h = d.forward_downsample(&h, Some(cache))?;
                    dead.materialize_with_cache(&h, cache)?;
                }
                Ok(add(&h, &x_shortcut)?)
            }
            None => {
                for rb in &self.resblocks {
                    h = rb.forward_cached(&h, cfg, cache)?;
                    dead.materialize_with_cache(&h, cache)?;
                }
                if let Some(d) = &self.downsample {
                    h = d.forward_downsample(&h, Some(cache))?;
                    dead.materialize_with_cache(&h, cache)?;
                }
                Ok(h)
            }
        }
    }

    pub fn forward_uncached(&self, x: &Array, cfg: &WanCausal3dConfig) -> Result<Array> {
        let mut h = x.clone();
        for rb in &self.resblocks {
            h = rb.forward(&h, cfg, DeadStageBuffers::Keep)?;
        }
        if let Some(d) = &self.downsample {
            h = d.forward_downsample(&h, None)?;
        }
        match &self.shortcut {
            Some(sc) => Ok(add(&h, &sc.forward(x)?)?),
            None => Ok(h),
        }
    }
}
