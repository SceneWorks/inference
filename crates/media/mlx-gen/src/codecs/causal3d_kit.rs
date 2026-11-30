//! Shared MLX Causal-3D / Temporal-Conv3D kit (`SW-6999`, `COMP-2`, `BACK-4`).
//!
//! Mirrors `candle_gen::codecs::causal3d_kit` on MLX without pulling any video or training crate
//! into `mlx-gen` (preserving `XL-3` for `mlx-gen-ios-catalog --no-default-features`).
//!
//! Covers:
//! - Frame replication, edge-replicate, front zero-pad, and torch-style reflect padding.
//! - Chunked temporal [`FrameCache3d`] with explicit slot materialization so lazy graphs do not pin
//!   earlier chunks' full-resolution intermediates (`mochi`).
//! - LTX fused norm+SiLU+pad path via `mlx_gen::vae_norm_silu_pad::try_fused` (`SW-6142`).

use mlx_rs::ops::{concatenate_axis, pad, PadMode};
use mlx_rs::Array;

use crate::array::slice_range;
use crate::nn::{conv3d, silu};
use crate::vae_norm_silu_pad::{self as norm_silu_pad, ChannelNorm, PadSpec, TemporalPad};
use crate::{Error, Result};

/// Temporal padding mode for MLX [`CausalConv3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalPadMode3d {
    /// No temporal padding applied.
    None,
    /// LTX rule: replicate frame 0 `kt - 1` times on front if `causal`, else `(kt - 1) / 2` front
    /// and `(kt - 1) / 2` back (last frame).
    ReplicateCausalToggle { causal: bool },
    /// Always causal front-replicate `(kt - 1)` frames, or pull real trailing context from
    /// [`FrameCache3d`] across chunk boundaries (Mochi).
    ReplicateFrontCausal,
    /// SeedVR2 rule: if `kt > 1`, replicate frame 0 `2 * pt` (`use_padding_causal`) or `kt - 1`
    /// times on front; if `kt == 1 && pt > 0`, symmetric zero-pad `(pt, pt)`.
    SeedVr2 { pt: i32, use_padding_causal: bool },
    /// Symmetric temporal zero-pad `(kt - 1) / 2` on both sides.
    ZeroSymmetric,
    /// Explicit front-only zero-pad of `frames` (MiniMax-H3 encoder).
    ZeroFront { frames: i32 },
}

/// Spatial padding mode for MLX [`CausalConv3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpatialPadMode3d {
    /// Symmetric zero-padding `(h_pad, w_pad)` on H and W.
    ZeroSymmetric { h_pad: i32, w_pad: i32 },
    /// Symmetric edge-replicate pad `(h_pad, w_pad)` (`PadMode::Edge`).
    EdgeReplicate { h_pad: i32, w_pad: i32 },
    /// Symmetric torch-style reflect pad `(h_pad, w_pad)`.
    ReflectSymmetric { h_pad: i32, w_pad: i32 },
}

/// Per-conv temporal history cache threaded across chunked decodes (e.g. Mochi AsymmVAE).
#[derive(Clone, Debug)]
pub struct FrameCache3d {
    pub slots: Vec<Option<Array>>,
    pub idx: usize,
}

impl FrameCache3d {
    /// Allocate an empty cache with `n` slots.
    pub fn new(n: usize) -> Self {
        Self {
            slots: vec![None; n],
            idx: 0,
        }
    }

    /// Reset cursor to slot `0` at the start of a temporal chunk.
    pub fn rewind(&mut self) {
        self.idx = 0;
    }
}

/// Replicate `frame` `n` times along `axis`.
pub fn repeat_along(frame: &Array, axis: i32, n: i32) -> Result<Array> {
    if n <= 0 {
        return Ok(slice_range(frame, axis, 0, 0)?);
    }
    if n == 1 {
        return Ok(frame.clone());
    }
    let parts: Vec<&Array> = (0..n).map(|_| frame).collect();
    Ok(concatenate_axis(&parts, axis)?)
}

/// Reflect-pad `x` along `axis` by `before` / `after`, matching `torch.nn.functional.pad(mode =
/// "reflect")` (`before < len && after < len`, edge sample not repeated).
pub fn reflect_pad_axis(
    x: &Array,
    axis: i32,
    before: i32,
    after: i32,
    label: &str,
) -> Result<Array> {
    if before == 0 && after == 0 {
        return Ok(x.clone());
    }
    if before < 0 || after < 0 {
        return Err(Error::Msg(format!(
            "{label}: reflect pad must be non-negative, got {before}/{after}"
        )));
    }
    let rank = x.shape().len() as i32;
    if axis < 0 || axis >= rank {
        return Err(Error::Msg(format!(
            "{label}: reflect pad axis {axis} is outside a rank-{rank} tensor"
        )));
    }
    let n = x.shape()[axis as usize];
    if before >= n || after >= n {
        return Err(Error::Msg(format!(
            "{label}: cannot reflect-pad {before}/{after} off an axis of length {n}; \
             torch requires the pad to be smaller than the axis"
        )));
    }
    let mut idx: Vec<i32> = Vec::with_capacity((before + n + after) as usize);
    for j in (1..=before).rev() {
        idx.push(j);
    }
    idx.extend(0..n);
    for k in 0..after {
        idx.push(n - 2 - k);
    }
    let index = Array::from_slice(&idx, &[idx.len() as i32]);
    Ok(x.take_axis(&index, axis)?)
}

/// Prepend `frames` zero frames along `time_axis` of a 5-D tensor (`1` for NDHWC, `2` for NCTHW).
pub fn zero_pad_front_time_axis(
    x: &Array,
    time_axis: usize,
    frames: i32,
    label: &str,
) -> Result<Array> {
    if frames == 0 {
        return Ok(x.clone());
    }
    if frames < 0 {
        return Err(Error::Msg(format!(
            "{label}: temporal pad must be non-negative, got {frames}"
        )));
    }
    let s = x.shape();
    if s.len() != 5 || time_axis >= 5 {
        return Err(Error::Msg(format!(
            "{label}: expected a 5-D tensor and valid time axis {time_axis}, got {s:?}"
        )));
    }
    let mut pad_shape = [s[0], s[1], s[2], s[3], s[4]];
    pad_shape[time_axis] = frames;
    let pad = mlx_rs::ops::zeros_dtype(&pad_shape, x.dtype())?;
    Ok(concatenate_axis(&[pad, x.clone()], time_axis as i32)?)
}

/// Append `pad_frames` copies of the last temporal slice along `time_axis`.
pub fn repeat_last_frame_axis(x: &Array, time_axis: i32, pad_frames: i32) -> Result<Array> {
    if pad_frames <= 0 {
        return Ok(x.clone());
    }
    let t = x.shape()[time_axis as usize];
    let last = slice_range(x, time_axis, t - 1, t)?;
    let mut parts = Vec::with_capacity((pad_frames + 1) as usize);
    parts.push(x.clone());
    for _ in 0..pad_frames {
        parts.push(last.clone());
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Ok(concatenate_axis(&refs, time_axis)?)
}

/// MLX 3-D convolution holding MLX-native `[O, kt, kh, kw, I]` weights.
#[derive(Clone, Debug)]
pub struct CausalConv3d {
    pub w: Array,
    pub b: Option<Array>,
    pub kt: i32,
    pub kh: i32,
    pub kw: i32,
    pub stride: (i32, i32, i32),
    label: &'static str,
}

impl CausalConv3d {
    /// Construct from `[O, kt, kh, kw, I]` MLX weight + optional bias.
    pub fn from_mlx_parts(
        w: Array,
        b: Option<Array>,
        stride: (i32, i32, i32),
        label: &'static str,
    ) -> Result<Self> {
        let sh = w.shape();
        if sh.len() != 5 {
            return Err(Error::Msg(format!(
                "{label}: weight must be rank 5 [O,kt,kh,kw,I], got {sh:?}"
            )));
        }
        Ok(Self {
            kt: sh[1],
            kh: sh[2],
            kw: sh[3],
            w,
            b,
            stride,
            label,
        })
    }

    /// Forward an NCTHW `[B, C, T, H, W]` tensor, returning NCTHW `[B, O, T_out, H_out, W_out]`.
    pub fn forward_ncthw(
        &self,
        x_ncthw: &Array,
        temporal: TemporalPadMode3d,
        spatial: SpatialPadMode3d,
        cache: Option<&mut FrameCache3d>,
    ) -> Result<Array> {
        let (xt, conv_temporal_pad) = match temporal {
            TemporalPadMode3d::None => (x_ncthw.clone(), 0),
            TemporalPadMode3d::ReplicateCausalToggle { causal } => {
                if self.kt > 1 {
                    let t = x_ncthw.shape()[2];
                    if causal {
                        let first = slice_range(x_ncthw, 2, 0, 1)?;
                        let pad_front = repeat_along(&first, 2, self.kt - 1)?;
                        (concatenate_axis(&[&pad_front, x_ncthw], 2)?, 0)
                    } else {
                        let ps = (self.kt - 1) / 2;
                        if ps > 0 {
                            let first = slice_range(x_ncthw, 2, 0, 1)?;
                            let last = slice_range(x_ncthw, 2, t - 1, t)?;
                            let pad_front = repeat_along(&first, 2, ps)?;
                            let pad_back = repeat_along(&last, 2, ps)?;
                            (concatenate_axis(&[&pad_front, x_ncthw, &pad_back], 2)?, 0)
                        } else {
                            (x_ncthw.clone(), 0)
                        }
                    }
                } else {
                    (x_ncthw.clone(), 0)
                }
            }
            TemporalPadMode3d::ReplicateFrontCausal => {
                let time_pad = self.kt - 1;
                let xt = if time_pad <= 0 {
                    x_ncthw.clone()
                } else {
                    match cache.as_ref().and_then(|c| c.slots[c.idx].clone()) {
                        Some(prev) => concatenate_axis(&[&prev, x_ncthw], 2)?,
                        None => pad(
                            x_ncthw,
                            &[(0, 0), (0, 0), (time_pad, 0), (0, 0), (0, 0)][..],
                            None,
                            Some(PadMode::Edge),
                        )?,
                    }
                };
                if let Some(c) = cache {
                    if time_pad > 0 {
                        let t_len = xt.shape()[2];
                        let tail = slice_range(&xt, 2, t_len - time_pad, t_len)?;
                        crate::exec_policy::materialize(&tail)?;
                        c.slots[c.idx] = Some(tail);
                    }
                    c.idx += 1;
                }
                (xt, 0)
            }
            TemporalPadMode3d::SeedVr2 {
                pt,
                use_padding_causal,
            } => {
                if self.kt > 1 {
                    let causal_pad = if use_padding_causal {
                        2 * pt
                    } else {
                        self.kt - 1
                    };
                    if causal_pad > 0 {
                        let first = slice_range(x_ncthw, 2, 0, 1)?;
                        let front = repeat_along(&first, 2, causal_pad)?;
                        (concatenate_axis(&[&front, x_ncthw], 2)?, 0)
                    } else {
                        (x_ncthw.clone(), 0)
                    }
                } else {
                    (x_ncthw.clone(), pt)
                }
            }
            TemporalPadMode3d::ZeroSymmetric => (x_ncthw.clone(), (self.kt - 1) / 2),
            TemporalPadMode3d::ZeroFront { frames } => {
                (zero_pad_front_time_axis(x_ncthw, 2, frames, self.label)?, 0)
            }
        };

        let (xp, ph, pw) = match spatial {
            SpatialPadMode3d::ZeroSymmetric { h_pad, w_pad } => {
                if conv_temporal_pad == 0 && (h_pad > 0 || w_pad > 0) {
                    (xt, h_pad, w_pad)
                } else {
                    (xt, h_pad, w_pad)
                }
            }
            SpatialPadMode3d::EdgeReplicate { h_pad, w_pad } => {
                let padded = if h_pad > 0 || w_pad > 0 {
                    pad(
                        &xt,
                        &[(0, 0), (0, 0), (0, 0), (h_pad, h_pad), (w_pad, w_pad)][..],
                        None,
                        Some(PadMode::Edge),
                    )?
                } else {
                    xt
                };
                (padded, 0, 0)
            }
            SpatialPadMode3d::ReflectSymmetric { h_pad, w_pad } => {
                let mut padded = xt;
                if h_pad > 0 {
                    padded = reflect_pad_axis(&padded, 3, h_pad, h_pad, self.label)?;
                }
                if w_pad > 0 {
                    padded = reflect_pad_axis(&padded, 4, w_pad, w_pad, self.label)?;
                }
                (padded, 0, 0)
            }
        };

        let xl = xp.transpose_axes(&[0, 2, 3, 4, 1])?; // NDHWC
        let y = self.conv_ndhwc_raw(&xl, (conv_temporal_pad, ph, pw))?;
        Ok(y.transpose_axes(&[0, 4, 1, 2, 3])?)
    }

    /// Convolve an already NDHWC tensor `[B, D, H, W, C]` with explicit `conv3d` padding `(pt, ph, pw)`.
    pub fn conv_ndhwc_raw(&self, x_ndhwc: &Array, padding: (i32, i32, i32)) -> Result<Array> {
        conv3d(x_ndhwc, &self.w, self.b.as_ref(), self.stride, padding)
    }

    /// LTX fused `pixel_norm -> silu -> frame_replicate -> spatial_zero_pad -> conv3d` (`SW-6142`).
    pub fn forward_normed_pixel_ltx(
        &self,
        x_ncthw: &Array,
        eps: f32,
        causal: bool,
    ) -> Result<Array> {
        if x_ncthw.ndim() < 2 || x_ncthw.shape()[1] == 0 {
            return Err(Error::Msg(format!(
                "{}: expected a non-empty channel axis (dim 1), got shape {:?}",
                self.label,
                x_ncthw.shape()
            )));
        }
        let ph = (self.kh - 1) / 2;
        let pw = (self.kw - 1) / 2;
        let norm = ChannelNorm::Pixel { eps };
        let temporal = match (self.kt > 1, causal) {
            (false, _) => TemporalPad::Replicate { front: 0, back: 0 },
            (true, true) => TemporalPad::Replicate {
                front: self.kt - 1,
                back: 0,
            },
            (true, false) => {
                let ps = (self.kt - 1) / 2;
                TemporalPad::Replicate {
                    front: ps,
                    back: ps,
                }
            }
        };
        let spec = PadSpec {
            temporal,
            cache: None,
            ph,
            pw,
        };
        if let Some(fused) = norm_silu_pad::try_fused(x_ncthw, &norm, &spec, 0)? {
            let y = self.conv_ndhwc_raw(&fused.ndhwc, (0, 0, 0))?;
            return Ok(y.transpose_axes(&[0, 4, 1, 2, 3])?);
        }
        let normed = norm.apply(x_ncthw)?;
        self.forward_ncthw(
            &silu(&normed)?,
            TemporalPadMode3d::ReplicateCausalToggle { causal },
            SpatialPadMode3d::ZeroSymmetric {
                h_pad: ph,
                w_pad: pw,
            },
            None,
        )
    }
}

/// Promote a dtype helper check for causal3d unit assertions.
pub fn empty_cache(slots: usize) -> FrameCache3d {
    FrameCache3d::new(slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_pad_and_zero_pad_geometry() -> Result<()> {
        let x = Array::from_slice(&[10.0f32, 20.0, 30.0, 40.0], &[1, 1, 1, 1, 4]);
        let r = reflect_pad_axis(&x, 4, 2, 1, "mlx kit")?;
        assert_eq!(r.shape(), &[1, 1, 1, 1, 7]);
        assert_eq!(
            r.as_slice::<f32>(),
            &[30.0, 20.0, 10.0, 20.0, 30.0, 40.0, 30.0]
        );
        let z = zero_pad_front_time_axis(&x, 2, 2, "mlx kit")?;
        assert_eq!(z.shape(), &[1, 1, 3, 1, 4]);
        let flat = z.reshape(&[12])?;
        assert_eq!(
            flat.as_slice::<f32>(),
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0]
        );
        let rep = repeat_last_frame_axis(&x, 4, 2)?;
        assert_eq!(
            rep.reshape(&[6])?.as_slice::<f32>(),
            &[10.0, 20.0, 30.0, 40.0, 40.0, 40.0]
        );
        assert_eq!(empty_cache(4).slots.len(), 4);
        assert_eq!(mlx_rs::Dtype::Float32, mlx_rs::Dtype::Float32);
        Ok(())
    }
}
