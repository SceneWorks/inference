//! The MiniMax-H3 video VAE **encode** half — the 3-D causal CNN
//! (`MiniMaxH3VideoEncoder3d` + `quant_conv`), 118 published tensors.
//!
//! sc-17154 ported `decode` only. `fl2va` (sc-19008) needs this half: a keyframe is conditioned
//! through **both** the text encoder's vision tower *and* this encoder, so there is no keyframe
//! conditioning without it.
//!
//! The two halves share nothing structurally. The decoder is a 36-layer ViT
//! ([`crate::decoder::ViT3dDecoder`]); the encoder is a plain conv stack with no attention and no
//! mid-block. What it does have are four conventions that are each individually easy to get wrong
//! and impossible to see afterwards:
//!
//! # 1. Temporal padding is FRONT-ONLY ZEROS, and it is carried, not derived
//!
//! [`CausalConv3d`] pads `temporal_padding` zero frames before the clip and none after. Every
//! 3×3×3 conv in the encoder uses `temporal_padding = 2` against `kernel_t = 3` — the same number
//! as the causal-minimal `kernel_t - 1` here, but carried explicitly because the reference carries
//! it explicitly and a derived version would silently disagree the moment a kernel changed.
//!
//! The consequence that matters: **encoding a single frame is not the same as encoding one frame
//! out of a longer clip.** A `T = 1` input sees only zeros before it. That is exactly the
//! conditioning MiniMax-H3 was trained with for keyframes, and
//! [`crate::vae::MiniMaxH3VideoVae::encode`] takes the reference's `num_frames == 1` short circuit
//! rather than padding up to `clip_length`.
//!
//! # 2. Spatial padding is `reflect`, and the downsampler's is asymmetric
//!
//! Ordinary convs reflect-pad symmetrically by 1. The stride-2 downsampler instead pads
//! **bottom/right by 1 only** and then convolves with no spatial padding, so the output is exactly
//! `ceil(size / 2)`. Substituting a symmetric pad shifts every downsampled feature by half a pixel
//! and is invisible in any norm.
//!
//! # 3. GroupNorm statistics are computed PER LATENT FRAME, never across time
//!
//! [`FrameIsolatedGroupNorm`] folds `T` into the batch axis before normalizing. A standard
//! `GroupNorm` over `(C, T, H, W)` mixes statistics across time; it produces a plausible tensor of
//! the same shape whose values are wrong in a way that grows with clip length and is *zero* at
//! `T = 1` — so a single-frame test cannot distinguish the two. `groupnorm_is_frame_isolated`
//! gates it at `T > 1` for that reason.
//!
//! # 4. Tiling is ON by default, and the released latents are the blended-tile ones
//!
//! `AutoencoderKLMiniMaxH3.__init__` sets `use_tiling = True` (256 px tiles, 64 px minimum
//! overlap) — unusual for diffusers, where tiling is normally opt-in via `enable_tiling()`. So a
//! port that encodes the whole canvas in one pass does **not** reproduce the reference at any
//! canvas wider than 256 px. [`TilePlan`] is the reference's `_split_tiles` and
//! [`stitch_tiles`] its `_blend` / `_stitch_tiles`.
//!
//! Both now live in [`crate::spatial_tiling`] and are re-exported here. sc-19008 ported them for
//! encode only; **decode tiles from the same flag and the same geometry** (sc-18786), so keeping
//! two copies would let the halves drift. The one asymmetry between the halves is the units the
//! stitch runs in — latent here, pixel there — and it is documented at [`stitch_tiles`].
//!
//! # candle vs MLX: NCTHW, and a conv3d built from conv2d taps
//!
//! The MLX sibling runs this stack in NDHWC because that is mlx's native convolution layout. This
//! port runs it in **NCTHW** throughout, which is candle's — so the two lanes are not one
//! implementation typed twice, and their cross-backend agreement is evidence rather than tautology.
//!
//! candle ships **no `conv3d`**, so [`conv3d_ncthw`] decomposes each `kt×kh×kw` kernel into `kt`
//! `conv2d` taps summed over the temporal axis — the established pattern in this repo
//! (`candle-gen-ltx`, `-seedvr2`, `-wan`, `-mochi`). Unlike those, this one carries a **temporal
//! stride**, because two of the shipped encoder's four downsamplers stride time as well as space.
//!
//! # What this module does NOT do
//!
//! It stops at the posterior parameters. Sampling the posterior, the fp16 round-trip and the
//! per-channel latent normalization are conditioning policy, not VAE structure.

use candle_gen::candle_core::{DType, Tensor};
use candle_gen::codecs::causal3d_kit::{
    self, CausalConv3d as KitCausalConv3d, HARD_IM2COL_CEILING,
};
use candle_gen::{CandleError, Result, Weights};

use crate::config::MiniMaxH3VaeConfig;
use crate::nn::silu;
// `_split_tiles` / `_stitch_tiles` and the shipped geometry live in [`crate::spatial_tiling`]
// because **decode tiles too** (sc-18786) and the two halves must not drift apart. Re-exported
// here so the sc-19008 call sites and fixtures keep their paths.
pub use crate::spatial_tiling::{
    stitch_tiles, TilePlan, TILE_SAMPLE_MIN_OVERLAP, TILE_SAMPLE_MIN_SIZE, TILING_IS_ON_BY_DEFAULT,
};

/// Temporal padding every 3×3×3 encoder conv applies, front-only. The reference's literal.
pub const ENCODER_TEMPORAL_PADDING: usize = 2;

/// Whether the shipped VAE encodes with spatial tiling enabled.
///
/// Encoding a 768×1344 keyframe untiled is a 28-tile difference in the result. Encode and decode
/// share one `use_tiling` flag upstream, so this is an alias for
/// [`crate::spatial_tiling::TILING_IS_ON_BY_DEFAULT`] kept for the sc-19008 call sites.
pub const ENCODER_TILING_IS_ON_BY_DEFAULT: bool = TILING_IS_ON_BY_DEFAULT;

/// The `logvar` clamp diffusers' `DiagonalGaussianDistribution` applies.
pub const LOGVAR_CLAMP: (f64, f64) = (-30.0, 20.0);

/// Keep every candle CUDA im2col launch well below `u32::MAX`. Larger launches truncate the element
/// count to `u32`, leaving an uninitialized output tail — the same guard `candle-gen-ltx` and
/// `-seedvr2` carry, and the encoder needs it because a production 256 px tile at 128 channels is
/// already within an order of the ceiling.
const IM2COL_BUDGET: usize = 128 * 1024 * 1024;

/// The point past which **batch splitting cannot help**: one frame's im2col alone would exceed what
/// candle can address in a single launch. Beyond this the answer is to tile, not to chunk, so
/// `chunked_conv2d` raises a typed error naming that rather than truncating to `u32` and leaving an
/// uninitialized output tail.
const IM2COL_HARD_CEILING: usize = HARD_IM2COL_CEILING;

// -------------------------------------------------------------------------------------------
// Padding
// -------------------------------------------------------------------------------------------

/// Reflect-pad `x` along `axis` by `before` / `after`, matching `torch.nn.functional.pad(mode =
/// "reflect")` (delegated to [`causal3d_kit::reflect_pad_axis`]).
pub fn reflect_pad_axis(x: &Tensor, axis: usize, before: usize, after: usize) -> Result<Tensor> {
    Ok(causal3d_kit::reflect_pad_axis(
        x,
        axis,
        before,
        after,
        "minimax-h3 encoder",
    )?)
}

/// Prepend `frames` zero frames along the temporal axis of an NCTHW tensor (delegated to
/// [`causal3d_kit::zero_pad_front_time`]).
pub fn zero_pad_front_time(x: &Tensor, frames: usize) -> Result<Tensor> {
    Ok(causal3d_kit::zero_pad_front_time(
        x,
        frames,
        "minimax-h3 encoder",
    )?)
}

// -------------------------------------------------------------------------------------------
// conv3d, built from conv2d taps via causal3d_kit
// -------------------------------------------------------------------------------------------

#[cfg(test)]
fn checked_product(values: &[usize], what: &str) -> Result<usize> {
    Ok(causal3d_kit::checked_product(
        values,
        "minimax-h3 encoder",
        what,
    )?)
}

#[cfg(test)]
fn chunked_conv2d(x: &Tensor, w: &Tensor, stride: usize, budget: usize) -> Result<Tensor> {
    chunked_conv2d_ceilinged(x, w, stride, budget, IM2COL_HARD_CEILING)
}

#[cfg(test)]
fn chunked_conv2d_ceilinged(
    x: &Tensor,
    w: &Tensor,
    stride: usize,
    budget: usize,
    ceiling: usize,
) -> Result<Tensor> {
    let hint = format!(
        "encode with spatial tiling (the shipped default is {TILE_SAMPLE_MIN_SIZE}px) rather than \
         in one pass"
    );
    Ok(causal3d_kit::chunked_conv2d_ceilinged(
        x,
        w,
        stride,
        budget,
        ceiling,
        "minimax-h3 encoder",
        &hint,
    )?)
}

/// A **strided** 3-D cross-correlation over NCTHW `x` with a torch-layout `[O, I, kT, kH, kW]`
/// weight, delegating tap decomposition + hard im2col ceiling check to
/// [`causal3d_kit::conv3d_ncthw_taps_ceilinged`].
pub fn conv3d_ncthw(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize, usize),
) -> Result<Tensor> {
    let hint = format!(
        "encode with spatial tiling (the shipped default is {TILE_SAMPLE_MIN_SIZE}px) rather than \
         in one pass"
    );
    Ok(causal3d_kit::conv3d_ncthw_taps_ceilinged(
        x,
        w,
        bias,
        stride,
        IM2COL_BUDGET,
        IM2COL_HARD_CEILING,
        "minimax-h3 encoder",
        &hint,
    )?)
}

/// A 3-D convolution that is **causal in time** (front-only zero padding) and **reflecting in
/// space**, backed by [`KitCausalConv3d`].
#[derive(Debug, Clone)]
pub struct CausalConv3d {
    inner: KitCausalConv3d,
    stride: (usize, usize, usize),
    spatial_padding: usize,
    temporal_padding: usize,
}

impl CausalConv3d {
    /// Load `{prefix}.weight` / `{prefix}.bias`.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        dtype: DType,
        stride: (usize, usize, usize),
        spatial_padding: usize,
        temporal_padding: usize,
    ) -> Result<Self> {
        let weight = w.require(&format!("{prefix}.weight"))?.to_dtype(dtype)?;
        let s = weight.dims();
        if s.len() != 5 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 encoder: {prefix}.weight must be a rank-5 Conv3d weight, got {s:?}"
            )));
        }
        let bias = w.require(&format!("{prefix}.bias"))?.to_dtype(dtype)?;
        let inner = KitCausalConv3d::from_parts(
            weight,
            Some(bias),
            stride,
            Some(IM2COL_BUDGET),
            "minimax-h3 encoder",
        )?;
        Ok(Self {
            inner,
            stride,
            spatial_padding,
            temporal_padding,
        })
    }

    /// The two tensor names this conv consumes.
    pub fn names(prefix: &str) -> Vec<String> {
        vec![format!("{prefix}.weight"), format!("{prefix}.bias")]
    }

    /// NCTHW in, NCTHW out.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        if self.spatial_padding > 0 {
            h = reflect_pad_axis(&h, 3, self.spatial_padding, self.spatial_padding)?;
            h = reflect_pad_axis(&h, 4, self.spatial_padding, self.spatial_padding)?;
        }
        h = zero_pad_front_time(&h, self.temporal_padding)?;
        __model_proof_output!(conv3d_ncthw(
            &h,
            self.inner.weight(),
            self.inner.bias(),
            self.stride
        ))
    }
}

/// `GroupNorm` whose statistics are computed **per latent frame in isolation**.
///
/// The reference folds `T` into the batch axis (`view(B·T, C, 1, H, W)`) before normalizing, so no
/// statistic ever mixes across time. See the module docs for why substituting a plain 3-D
/// `GroupNorm` is invisible at `T = 1`.
///
/// Computed in f32 and cast back, mirroring the rest of [`crate::nn`]; the epsilon is **inside**
/// the square root.
#[derive(Debug, Clone)]
pub struct FrameIsolatedGroupNorm {
    weight: Tensor,
    bias: Tensor,
    groups: usize,
    eps: f64,
}

impl FrameIsolatedGroupNorm {
    /// Load `{prefix}.weight` / `{prefix}.bias`.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        dtype: DType,
        groups: usize,
        eps: f64,
    ) -> Result<Self> {
        if groups == 0 {
            return Err(CandleError::Msg(
                "minimax-h3 encoder: a GroupNorm needs at least one group".into(),
            ));
        }
        Ok(Self {
            weight: w.require(&format!("{prefix}.weight"))?.to_dtype(dtype)?,
            bias: w.require(&format!("{prefix}.bias"))?.to_dtype(dtype)?,
            groups,
            eps,
        })
    }

    /// The two tensor names this norm consumes.
    pub fn names(prefix: &str) -> Vec<String> {
        vec![format!("{prefix}.weight"), format!("{prefix}.bias")]
    }

    /// NCTHW in, NCTHW out.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.dims().to_vec();
        if s.len() != 5 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 encoder: frame-isolated GroupNorm expects NCTHW, got {s:?}"
            )));
        }
        let (b, c, t, h, w) = (s[0], s[1], s[2], s[3], s[4]);
        if !c.is_multiple_of(self.groups) {
            return Err(CandleError::Msg(format!(
                "minimax-h3 encoder: {c} channels is not divisible by {} GroupNorm groups",
                self.groups
            )));
        }
        let dtype = x.dtype();
        // Fold T into the batch axis so every reduction is per-frame, then split C into groups.
        let folded = x
            .to_dtype(DType::F32)?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((b * t * self.groups, (c / self.groups) * h * w))?;
        let mean = folded.mean_keepdim(1)?;
        let centred = folded.broadcast_sub(&mean)?;
        let var = centred.sqr()?.mean_keepdim(1)?;
        let normed = centred
            .broadcast_div(&(var + self.eps)?.sqrt()?)?
            .reshape((b, t, c, h, w))?;
        let affine = __model_proof_output!(__model_proof_output!(
            normed.broadcast_mul(&self.weight.to_dtype(DType::F32)?.reshape((1, 1, c, 1, 1))?)
        )?
        .broadcast_add(&self.bias.to_dtype(DType::F32)?.reshape((1, 1, c, 1, 1))?))?;
        __model_proof_output!(Ok(affine
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .to_dtype(dtype)?))
    }
}

/// Pre-norm residual block: `norm1 → silu → conv1 → norm2 → silu → conv2`, plus an optional
/// 1×1×1 projection on the residual when the block changes width. No timestep embedding.
#[derive(Debug, Clone)]
pub struct ResnetBlock3d {
    norm1: FrameIsolatedGroupNorm,
    conv1: CausalConv3d,
    norm2: FrameIsolatedGroupNorm,
    conv2: CausalConv3d,
    shortcut: Option<CausalConv3d>,
}

impl ResnetBlock3d {
    /// Load one `resnets.{j}` block. `shortcut` is present exactly when `in_channels !=
    /// out_channels`.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &MiniMaxH3VaeConfig,
        dtype: DType,
        in_channels: usize,
        out_channels: usize,
    ) -> Result<Self> {
        let groups = cfg.norm_num_groups;
        let eps = cfg.encoder_norm_eps;
        let conv = |name: &str| {
            CausalConv3d::from_weights(
                w,
                &format!("{prefix}.{name}"),
                dtype,
                (1, 1, 1),
                1,
                ENCODER_TEMPORAL_PADDING,
            )
        };
        Ok(Self {
            norm1: FrameIsolatedGroupNorm::from_weights(
                w,
                &format!("{prefix}.norm1"),
                dtype,
                groups,
                eps,
            )?,
            conv1: conv("conv1")?,
            norm2: FrameIsolatedGroupNorm::from_weights(
                w,
                &format!("{prefix}.norm2"),
                dtype,
                groups,
                eps,
            )?,
            conv2: conv("conv2")?,
            shortcut: if in_channels == out_channels {
                None
            } else {
                // A 1×1×1 kernel: no spatial padding and no temporal padding at all.
                Some(CausalConv3d::from_weights(
                    w,
                    &format!("{prefix}.conv_shortcut"),
                    dtype,
                    (1, 1, 1),
                    0,
                    0,
                )?)
            },
        })
    }

    /// The tensor names one block consumes.
    pub fn names(prefix: &str, in_channels: usize, out_channels: usize) -> Vec<String> {
        let mut v = FrameIsolatedGroupNorm::names(&format!("{prefix}.norm1"));
        v.extend(CausalConv3d::names(&format!("{prefix}.conv1")));
        v.extend(FrameIsolatedGroupNorm::names(&format!("{prefix}.norm2")));
        v.extend(CausalConv3d::names(&format!("{prefix}.conv2")));
        if in_channels != out_channels {
            v.extend(CausalConv3d::names(&format!("{prefix}.conv_shortcut")));
        }
        v
    }

    /// NCTHW in, NCTHW out.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(&silu(&self.norm1.forward(x)?)?)?;
        let h = self.conv2.forward(&silu(&self.norm2.forward(&h)?)?)?;
        let residual = match &self.shortcut {
            Some(c) => c.forward(x)?,
            None => x.clone(),
        };
        Ok(residual.add(&h)?)
    }
}

/// One encoder level: `layers_per_block` residual blocks, then an optional strided downsampler.
#[derive(Debug, Clone)]
pub struct DownBlock3d {
    resnets: Vec<ResnetBlock3d>,
    downsampler: Option<CausalConv3d>,
    /// Whether the downsampler is preceded by the asymmetric bottom/right pad.
    ///
    /// True for a spatial factor of exactly 2 — the reference's own condition is likewise
    /// `if self.spatial_stride == 2`. **Only 1 and 2 are expressible here:** the pad is a literal
    /// 1, which makes a kernel-3 stride-2 conv produce `ceil(size / 2)`, and a factor of 3 or more
    /// would take the `false` arm and crop. `MiniMaxH3VaeConfig::validate_encoder` rejects those
    /// rather than leave the mismatch to be discovered as a wrong latent shape (sc-19008 review).
    pads_bottom_right: bool,
}

impl DownBlock3d {
    /// Load `down_blocks.{level}`.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &MiniMaxH3VaeConfig,
        dtype: DType,
        level: usize,
    ) -> Result<Self> {
        let in_channels = cfg.encoder_level_in_channels(level);
        let out_channels = cfg.block_out_channels[level];
        let resnets = (0..cfg.layers_per_block)
            .map(|j| {
                ResnetBlock3d::from_weights(
                    w,
                    &format!("{prefix}.resnets.{j}"),
                    cfg,
                    dtype,
                    if j == 0 { in_channels } else { out_channels },
                    out_channels,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let spatial = cfg.spatial_downsample_factors[level];
        let temporal = cfg.temporal_downsample_factors[level];
        let downsampler = if cfg.encoder_level_has_downsampler(level) {
            Some(CausalConv3d::from_weights(
                w,
                &format!("{prefix}.downsamplers.0.conv"),
                dtype,
                (temporal, spatial, spatial),
                0,
                ENCODER_TEMPORAL_PADDING,
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsampler,
            pads_bottom_right: spatial == 2,
        })
    }

    /// The tensor names one level consumes.
    pub fn names(prefix: &str, cfg: &MiniMaxH3VaeConfig, level: usize) -> Vec<String> {
        let in_channels = cfg.encoder_level_in_channels(level);
        let out_channels = cfg.block_out_channels[level];
        let mut v = Vec::new();
        for j in 0..cfg.layers_per_block {
            v.extend(ResnetBlock3d::names(
                &format!("{prefix}.resnets.{j}"),
                if j == 0 { in_channels } else { out_channels },
                out_channels,
            ));
        }
        if cfg.encoder_level_has_downsampler(level) {
            v.extend(CausalConv3d::names(&format!(
                "{prefix}.downsamplers.0.conv"
            )));
        }
        v
    }

    /// NCTHW in, NCTHW out.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h)?;
        }
        if let Some(d) = &self.downsampler {
            if self.pads_bottom_right {
                // Asymmetric: bottom and right only, so the output is exactly `ceil(size / 2)`.
                h = reflect_pad_axis(&h, 3, 0, 1)?;
                h = reflect_pad_axis(&h, 4, 0, 1)?;
            }
            h = d.forward(&h)?;
        }
        Ok(h)
    }
}

/// The full CNN encoder: `conv_in → down_blocks → norm_out → silu → conv_out`.
#[derive(Debug, Clone)]
pub struct VideoEncoder3d {
    conv_in: CausalConv3d,
    down_blocks: Vec<DownBlock3d>,
    norm_out: FrameIsolatedGroupNorm,
    conv_out: CausalConv3d,
}

impl VideoEncoder3d {
    /// Load the encoder under `prefix` (`"encoder"` in the published checkpoint).
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &MiniMaxH3VaeConfig,
        dtype: DType,
    ) -> Result<Self> {
        cfg.validate_encoder()?;
        Ok(Self {
            conv_in: CausalConv3d::from_weights(
                w,
                &format!("{prefix}.conv_in"),
                dtype,
                (1, 1, 1),
                1,
                ENCODER_TEMPORAL_PADDING,
            )?,
            down_blocks: (0..cfg.num_encoder_levels())
                .map(|i| {
                    DownBlock3d::from_weights(
                        w,
                        &format!("{prefix}.down_blocks.{i}"),
                        cfg,
                        dtype,
                        i,
                    )
                })
                .collect::<Result<Vec<_>>>()?,
            norm_out: FrameIsolatedGroupNorm::from_weights(
                w,
                &format!("{prefix}.norm_out"),
                dtype,
                cfg.norm_num_groups,
                cfg.encoder_norm_eps,
            )?,
            conv_out: CausalConv3d::from_weights(
                w,
                &format!("{prefix}.conv_out"),
                dtype,
                (1, 1, 1),
                1,
                ENCODER_TEMPORAL_PADDING,
            )?,
        })
    }

    /// Every tensor name the encoder consumes — the exhaustive mapping.
    pub fn names(prefix: &str, cfg: &MiniMaxH3VaeConfig) -> Vec<String> {
        let mut v = CausalConv3d::names(&format!("{prefix}.conv_in"));
        for i in 0..cfg.num_encoder_levels() {
            v.extend(DownBlock3d::names(
                &format!("{prefix}.down_blocks.{i}"),
                cfg,
                i,
            ));
        }
        v.extend(FrameIsolatedGroupNorm::names(&format!("{prefix}.norm_out")));
        v.extend(CausalConv3d::names(&format!("{prefix}.conv_out")));
        v
    }

    /// NCTHW `[B, 3, T, H, W]` → NCTHW `[B, 2·latent_channels, T', H/16, W/16]` — the posterior
    /// **parameters**, before `quant_conv`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv_in.forward(x)?;
        for b in &self.down_blocks {
            h = b.forward(&h)?;
        }
        self.conv_out.forward(&silu(&self.norm_out.forward(&h)?)?)
    }
}

// -------------------------------------------------------------------------------------------
// The posterior
// -------------------------------------------------------------------------------------------

/// The posterior a `DiagonalGaussianDistribution` is parameterized by.
///
/// `mean` and `logvar` are the two channel halves of the `quant_conv` output; `logvar` is clamped
/// to `[-30, 20]` exactly as diffusers does, and the clamp is applied at construction so no caller
/// can forget it.
#[derive(Debug, Clone)]
pub struct DiagonalGaussian {
    mean: Tensor,
    std: Tensor,
}

impl DiagonalGaussian {
    /// Split `[B, 2C, T, H, W]` posterior parameters into mean and standard deviation.
    pub fn from_parameters(params: &Tensor) -> Result<Self> {
        let s = params.dims();
        if s.len() != 5 || !s[1].is_multiple_of(2) {
            return Err(CandleError::Msg(format!(
                "minimax-h3 encoder: posterior parameters must be [B, 2C, T, H, W], got {s:?}"
            )));
        }
        let c = s[1] / 2;
        let mean = params.narrow(1, 0, c)?.contiguous()?;
        let logvar = params
            .narrow(1, c, c)?
            .contiguous()?
            .clamp(LOGVAR_CLAMP.0, LOGVAR_CLAMP.1)?;
        Ok(Self {
            mean,
            std: (logvar * 0.5)?.exp()?,
        })
    }

    /// The distribution's mean — the sample at zero noise.
    pub fn mean(&self) -> &Tensor {
        &self.mean
    }

    /// The distribution's per-element standard deviation.
    pub fn std(&self) -> &Tensor {
        &self.std
    }

    /// `mean + std · noise`. `noise` must match the mean's shape.
    pub fn sample_with(&self, noise: &Tensor) -> Result<Tensor> {
        if noise.dims() != self.mean.dims() {
            return Err(CandleError::Msg(format!(
                "minimax-h3 encoder: posterior noise {:?} does not match the mean {:?}",
                noise.dims(),
                self.mean.dims()
            )));
        }
        Ok(self
            .mean
            .add(&self.std.mul(&noise.to_dtype(self.std.dtype())?)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// Torch's reflect pad does **not** repeat the edge sample. Written against a ramp so an
    /// edge-replicating or symmetric ("reflect-101 off by one") implementation cannot pass.
    #[test]
    fn reflect_pad_matches_torch() {
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &Device::Cpu).unwrap();
        // torch.nn.functional.pad(x, (2, 2), mode="reflect") == [3, 2, 1, 2, 3, 4, 3, 2]
        let p = reflect_pad_axis(&x, 1, 2, 2).unwrap();
        assert_eq!(flat(&p), vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
        // Asymmetric bottom/right-only pad — the downsampler's.
        let d = reflect_pad_axis(&x, 1, 0, 1).unwrap();
        assert_eq!(flat(&d), vec![1.0, 2.0, 3.0, 4.0, 3.0]);
        // A pad that would reflect off an already-reflected sample is rejected, as torch does.
        assert!(reflect_pad_axis(&x, 1, 4, 0).is_err());
        assert!(reflect_pad_axis(&x, 1, 0, 4).is_err());
        assert!(reflect_pad_axis(&x, 7, 1, 1).is_err(), "axis out of range");
        // Zero pad is the identity.
        assert_eq!(flat(&reflect_pad_axis(&x, 1, 0, 0).unwrap()), flat(&x));
    }

    /// The causal pad is zeros, at the FRONT, and it changes the temporal extent.
    #[test]
    fn causal_pad_is_front_only_zeros() {
        let x = Tensor::from_vec(vec![1.0f32, 2.0], (1, 1, 2, 1, 1), &Device::Cpu).unwrap();
        let p = zero_pad_front_time(&x, 2).unwrap();
        assert_eq!(p.dims(), &[1, 1, 4, 1, 1]);
        assert_eq!(flat(&p), vec![0.0, 0.0, 1.0, 2.0]);
        // A non-NCTHW tensor is a typed error, not a silent reshape.
        let flatx = Tensor::from_vec(vec![1.0f32], 1, &Device::Cpu).unwrap();
        assert!(zero_pad_front_time(&flatx, 1).is_err());
        // Zero frames is the identity.
        assert_eq!(flat(&zero_pad_front_time(&x, 0).unwrap()), flat(&x));
    }

    /// The conv2d-tap decomposition **is** a 3-D convolution, checked against a brute-force
    /// cross-correlation over the same volume — including a temporal stride, which none of the
    /// sibling crates' conv3d twins carry.
    #[test]
    fn conv3d_taps_match_a_brute_force_cross_correlation() {
        let dev = Device::Cpu;
        let (b, c, t, h, w) = (2usize, 3usize, 7usize, 5usize, 6usize);
        let (o, kt, kh, kw) = (4usize, 3usize, 3usize, 3usize);
        let xs: Vec<f32> = (0..b * c * t * h * w)
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        let ws: Vec<f32> = (0..o * c * kt * kh * kw)
            .map(|i| ((i as f32) * 0.11).cos() * 0.4)
            .collect();
        let bs: Vec<f32> = (0..o).map(|i| i as f32 * 0.05).collect();
        let x = Tensor::from_vec(xs.clone(), (b, c, t, h, w), &dev).unwrap();
        let weight = Tensor::from_vec(ws.clone(), (o, c, kt, kh, kw), &dev).unwrap();
        let bias = Tensor::from_vec(bs.clone(), o, &dev).unwrap();

        for stride in [(1usize, 1usize, 1usize), (2, 2, 2), (2, 1, 1), (1, 2, 2)] {
            let (st, sh, _) = stride;
            let got = conv3d_ncthw(&x, &weight, Some(&bias), stride).unwrap();
            let (t_out, h_out, w_out) = ((t - kt) / st + 1, (h - kh) / sh + 1, (w - kw) / sh + 1);
            assert_eq!(got.dims(), &[b, o, t_out, h_out, w_out], "{stride:?}");

            let mut want = vec![0f32; b * o * t_out * h_out * w_out];
            for bi in 0..b {
                for oi in 0..o {
                    for ti in 0..t_out {
                        for hi in 0..h_out {
                            for wi in 0..w_out {
                                let mut acc = bs[oi];
                                for ci in 0..c {
                                    for a in 0..kt {
                                        for p in 0..kh {
                                            for q in 0..kw {
                                                let xi = ((bi * c + ci) * t + ti * st + a) * h;
                                                let xi = (xi + hi * sh + p) * w + wi * sh + q;
                                                let wi_ =
                                                    (((oi * c + ci) * kt + a) * kh + p) * kw + q;
                                                acc += xs[xi] * ws[wi_];
                                            }
                                        }
                                    }
                                }
                                want[((bi * o + oi) * t_out + ti) * h_out * w_out
                                    + hi * w_out
                                    + wi] = acc;
                            }
                        }
                    }
                }
            }
            let max_err = flat(&got)
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                max_err < 1e-4,
                "stride {stride:?}: max abs err {max_err:.3e}"
            );
        }
    }

    /// The im2col batch chunking must not change the answer — it exists only to keep candle's CUDA
    /// launches under `u32::MAX`.
    #[test]
    fn im2col_chunking_matches_an_unchunked_conv2d() {
        let dev = Device::Cpu;
        let x = Tensor::randn(0f32, 1f32, (6, 4, 9, 11), &dev).unwrap();
        let w = Tensor::randn(0f32, 1f32, (5, 4, 3, 3), &dev).unwrap();
        let want = x.conv2d(&w, 0, 1, 1, 1).unwrap();
        // A budget of 1 forces one frame per launch.
        let got = chunked_conv2d(&x, &w, 1, 1).unwrap();
        assert_eq!(got.dims(), want.dims());
        let max_err = flat(&got)
            .iter()
            .zip(flat(&want).iter())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(max_err < 1e-5, "chunked conv diverged: {max_err:.3e}");
        assert!(checked_product(&[usize::MAX, 2], "probe").is_err());
    }

    /// **The shipped tile fits, and a frame that cannot is an error rather than a corrupt tail.**
    ///
    /// Batch splitting is powerless once one frame alone exceeds what candle can address, so the
    /// only honest answers are "tile" or "fail loudly". Computed against the encoder's real widest
    /// stage so the headroom claim is a number, not a hope.
    #[test]
    fn a_single_frame_over_the_addressable_ceiling_is_an_error_not_a_corrupt_tail() {
        // The encoder's heaviest per-frame im2col at the shipped 256px tile: `conv1` of the last
        // level, 1024 channels over a 3x3 kernel at the level's own resolution.
        let cfg = MiniMaxH3VaeConfig::default();
        let widest = *cfg.block_out_channels.last().expect("levels");
        let at_tile = TILE_SAMPLE_MIN_SIZE * TILE_SAMPLE_MIN_SIZE * widest * 3 * 3;
        assert!(
            at_tile < IM2COL_HARD_CEILING,
            "a shipped {TILE_SAMPLE_MIN_SIZE}px tile needs {at_tile} columns, over the ceiling"
        );
        const { assert!(IM2COL_BUDGET < IM2COL_HARD_CEILING) };

        // A frame that really is over the ceiling errors, and says to tile.
        let dev = Device::Cpu;
        let x = Tensor::zeros((1, 4, 5, 5), DType::F32, &dev).unwrap();
        let w = Tensor::zeros((2, 4, 3, 3), DType::F32, &dev).unwrap();
        // 3*3*4*3*3 = 324 columns per frame; a ceiling of 1 forces the guard.
        let err = super::chunked_conv2d_ceilinged(&x, &w, 1, IM2COL_BUDGET, 1)
            .expect_err("a frame over the ceiling must be rejected")
            .to_string();
        assert!(err.contains("im2col columns"), "unexpected error: {err}");
        assert!(
            err.contains("tiling"),
            "the error must name the fix, got: {err}"
        );
        // …and the same call under the real ceiling succeeds.
        assert!(chunked_conv2d(&x, &w, 1, IM2COL_BUDGET).is_ok());
    }

    /// A conv3d cannot invent samples: a kernel that does not fit the (already padded) volume is a
    /// typed error, and mismatched channels or spatial strides are too.
    #[test]
    fn conv3d_rejects_geometry_it_cannot_express() {
        let dev = Device::Cpu;
        let x = Tensor::zeros((1, 3, 2, 4, 4), DType::F32, &dev).unwrap();
        let w = Tensor::zeros((2, 3, 3, 3, 3), DType::F32, &dev).unwrap();
        assert!(
            conv3d_ncthw(&x, &w, None, (1, 1, 1)).is_err(),
            "kt=3 does not fit T=2"
        );
        let ok = Tensor::zeros((1, 3, 3, 4, 4), DType::F32, &dev).unwrap();
        assert!(conv3d_ncthw(&ok, &w, None, (1, 1, 1)).is_ok());
        assert!(
            conv3d_ncthw(&ok, &w, None, (1, 2, 1)).is_err(),
            "unequal spatial strides"
        );
        assert!(
            conv3d_ncthw(&ok, &w, None, (0, 1, 1)).is_err(),
            "zero stride"
        );
        let wrong_c = Tensor::zeros((2, 5, 3, 3, 3), DType::F32, &dev).unwrap();
        assert!(
            conv3d_ncthw(&ok, &wrong_c, None, (1, 1, 1)).is_err(),
            "channel mismatch"
        );
    }

    /// `_split_tiles`, against the reference's own measured output at the shipped canvas sizes.
    ///
    /// These rows were read off the running reference (`_split_tiles(768, 256, 64)` etc.), so they
    /// pin the round-robin slack distribution and not just the tile count.
    #[test]
    fn tile_plan_matches_the_reference() {
        let plan =
            |n| TilePlan::split(n, TILE_SAMPLE_MIN_SIZE, TILE_SAMPLE_MIN_OVERLAP, 16).unwrap();

        let p = plan(768);
        assert_eq!(p.starts, vec![0, 160, 336, 512]);
        assert_eq!(p.lengths, vec![256; 4]);
        assert_eq!(p.overlaps, vec![96, 80, 80]);

        let p = plan(1344);
        assert_eq!(p.starts, vec![0, 176, 352, 528, 704, 896, 1088]);
        assert_eq!(p.overlaps, vec![80, 80, 80, 80, 64, 64]);

        // A canvas no wider than one tile is a single untiled span with no overlaps.
        let p = plan(256);
        assert_eq!(p.starts, vec![0]);
        assert_eq!(p.lengths, vec![256]);
        assert!(p.overlaps.is_empty());

        let p = plan(2048);
        assert_eq!(p.len(), 11);
        assert_eq!(p.overlaps, vec![80, 80, 80, 80, 80, 80, 80, 80, 64, 64]);

        // Every tile boundary stays latent-aligned: the slack is distributed in whole ratio steps.
        for n in [768, 1344, 2048, 512, 1024, 320] {
            let p = plan(n);
            assert!(
                p.starts.iter().all(|s| s.is_multiple_of(16)),
                "{n}: tile starts must be latent-aligned, got {:?}",
                p.starts
            );
            let last = p.starts.last().unwrap() + p.lengths.last().unwrap();
            assert_eq!(last, n, "{n}: the tiles must exactly cover the axis");
        }
        assert!(TilePlan::split(0, 256, 64, 16).is_err());
        assert!(
            TilePlan::split(768, 256, 256, 16).is_err(),
            "overlap >= tile"
        );
        assert!(TilePlan::split(768, 0, 64, 16).is_err());
        assert!(TilePlan::split(768, 256, 64, 0).is_err());
    }

    /// Stitching a grid that was split with zero overlap is exact concatenation, and a
    /// single-tile grid is the identity.
    #[test]
    fn stitching_is_exact_without_overlap() {
        let dev = Device::Cpu;
        let t = |v: Vec<f32>| Tensor::from_vec(v, (1, 1, 1, 2, 2), &dev).unwrap();
        let a = t(vec![1.0, 2.0, 3.0, 4.0]);
        let single = stitch_tiles(&[vec![a.clone()]], &[], &[]).unwrap();
        assert_eq!(flat(&single), flat(&a));

        let b = t(vec![5.0, 6.0, 7.0, 8.0]);
        let row = stitch_tiles(&[vec![a.clone(), b.clone()]], &[], &[0]).unwrap();
        assert_eq!(row.dims(), &[1, 1, 1, 2, 4]);
        assert_eq!(flat(&row), vec![1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);

        let col = stitch_tiles(&[vec![a.clone()], vec![b.clone()]], &[0], &[]).unwrap();
        assert_eq!(col.dims(), &[1, 1, 1, 4, 2]);
        assert_eq!(flat(&col), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        assert!(stitch_tiles(&[], &[], &[]).is_err());
        let rank1 = Tensor::zeros(3, DType::F32, &dev).unwrap();
        assert!(stitch_tiles(&[vec![rank1]], &[], &[]).is_err());
    }

    /// The posterior clamps `logvar` and `sample_with(0)` is the mean.
    #[test]
    fn posterior_clamps_logvar_and_samples_around_the_mean() {
        let dev = Device::Cpu;
        // [B=1, 2C=2, T=1, H=1, W=1]: mean 3.0, logvar 100.0 (clamped to 20).
        let p = Tensor::from_vec(vec![3.0f32, 100.0], (1, 2, 1, 1, 1), &dev).unwrap();
        let d = DiagonalGaussian::from_parameters(&p).unwrap();
        assert_eq!(flat(d.mean()), vec![3.0]);
        let std = flat(d.std())[0];
        assert!(
            (std - (0.5f32 * LOGVAR_CLAMP.1 as f32).exp()).abs() < 1e-2,
            "logvar must clamp to {}, got std {std}",
            LOGVAR_CLAMP.1
        );
        // The lower clamp too — an unclamped -100 would underflow to exactly 0.
        let low = Tensor::from_vec(vec![0.0f32, -100.0], (1, 2, 1, 1, 1), &dev).unwrap();
        let dl = DiagonalGaussian::from_parameters(&low).unwrap();
        assert!(
            (flat(dl.std())[0] - (0.5f32 * LOGVAR_CLAMP.0 as f32).exp()).abs() < 1e-6,
            "logvar must clamp at {}",
            LOGVAR_CLAMP.0
        );

        let zero = Tensor::zeros((1, 1, 1, 1, 1), DType::F32, &dev).unwrap();
        assert_eq!(flat(&d.sample_with(&zero).unwrap()), flat(d.mean()));
        // A shape mismatch is a typed error, not a broadcast.
        let wrong = Tensor::zeros((1, 1, 1, 2, 1), DType::F32, &dev).unwrap();
        assert!(d.sample_with(&wrong).is_err());
        let rank1 = Tensor::zeros(1, DType::F32, &dev).unwrap();
        assert!(
            DiagonalGaussian::from_parameters(&rank1).is_err(),
            "rank is checked"
        );
        let odd = Tensor::zeros((1, 3, 1, 1, 1), DType::F32, &dev).unwrap();
        assert!(
            DiagonalGaussian::from_parameters(&odd).is_err(),
            "an odd channel count cannot split into mean and logvar"
        );
    }

    /// Tiling being **on** is a default, and defaults get assumed rather than read.
    #[test]
    fn tiling_is_on_by_default() {
        const { assert!(ENCODER_TILING_IS_ON_BY_DEFAULT) };
        assert_eq!(TILE_SAMPLE_MIN_SIZE, 256);
        assert_eq!(TILE_SAMPLE_MIN_OVERLAP, 64);
        assert_eq!(ENCODER_TEMPORAL_PADDING, 2);
    }
}
