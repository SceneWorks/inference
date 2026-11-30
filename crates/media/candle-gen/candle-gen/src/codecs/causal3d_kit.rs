//! Shared Candle Causal-3D / Temporal-Conv3D kit (`SW-6999`, `COMP-2`).
//!
//! Candle provides no native 3-D convolution. All five temporal-conv video families (`ltx`,
//! `minimax-h3`, `mochi`, `seedvr2`, `svd`) decompose `[O, I, kT, kH, kW]` weights into `kT`
//! 2-D convolution taps summed along the temporal axis over `(B * T_out)` merged frames, bounded
//! against Candle's CUDA `u32` im2col address ceiling.
//!
//! Family-specific padding/cache semantics stay explicit through [`TemporalPadMode3d`],
//! [`SpatialPadMode3d`], and [`FrameCache3d`]:
//! - `ltx`: frame-replication temporal pad (`causal` toggle), symmetric spatial zero pad, optional
//!   fused pixel-RMS + SiLU + replicate kernel (`SW-6133`), and zero-padded upsampler convs.
//! - `minimax-h3`: explicit front zero-pad, symmetric spatial `reflect` pad, and hard im2col ceiling
//!   check (`u32::MAX`) enforcing spatial tiling on large frames.
//! - `mochi`: causal front-replicate temporal pad threaded through [`FrameCache3d`] and symmetric
//!   spatial edge-replicate pad (`PadMode::Edge`).
//! - `seedvr2`: strided causal first-frame-repeat temporal pad (`2 * pt` or `kt - 1`, or zero pad for
//!   `kt == 1`), symmetric spatial zero pad, and row-chunked im2col fallback.
//! - `svd`: `(kD, 1, 1)` symmetric temporal zero-pad ("same"), spatial `1x1/0`.

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use crate::fused_path::Attempt;
use crate::vae_norm_silu_pad::{norm_silu_pad, ConvInputLayout, TemporalPad, VaeNorm};

/// Default im2col element budget per `conv2d` launch (`128 Mi` elements, well below `u32::MAX`).
pub const DEFAULT_IM2COL_BUDGET: usize = 128 * 1024 * 1024;

/// Hard single-frame im2col ceiling (`u32::MAX`) above which Candle's CUDA launch indices wrap.
pub const HARD_IM2COL_CEILING: usize = u32::MAX as usize;

/// Overflow-checked product helper shared by im2col budget calculations.
pub fn checked_product(values: &[usize], label: &str, what: &str) -> Result<usize> {
    values.iter().try_fold(1usize, |acc, &value| {
        acc.checked_mul(value)
            .ok_or_else(|| candle_core::Error::Msg(format!("{label}: {what} size overflows usize")))
    })
}

/// Replicate `x` `n` times along `axis`.
pub fn repeat_along(x: &Tensor, axis: usize, n: usize) -> Result<Tensor> {
    if n == 0 {
        return x.narrow(axis, 0, 0);
    }
    if n == 1 {
        return Ok(x.clone());
    }
    let parts: Vec<Tensor> = (0..n).map(|_| x.clone()).collect();
    Tensor::cat(&parts, axis)
}

/// Edge-replicate-pad `axis` by `p` samples on both ends (reused by `mochi`).
pub fn edge_pad_axis(x: &Tensor, axis: usize, p: usize) -> Result<Tensor> {
    if p == 0 {
        return Ok(x.clone());
    }
    let n = x.dim(axis)?;
    let first = x.narrow(axis, 0, 1)?;
    let last = x.narrow(axis, n - 1, 1)?;
    let front = repeat_along(&first, axis, p)?;
    let back = repeat_along(&last, axis, p)?;
    Tensor::cat(&[&front, x, &back], axis)
}

/// Edge-replicate-pad H (axis 2) and W (axis 3) of an `[N, C, H, W]` tensor.
pub fn edge_pad2d(x: &Tensor, h_pad: usize, w_pad: usize) -> Result<Tensor> {
    let x = edge_pad_axis(x, 2, h_pad)?;
    edge_pad_axis(&x, 3, w_pad)
}

/// Reflect-pad `x` along `axis` by `before` / `after`, matching `torch.nn.functional.pad(mode =
/// "reflect")` (edge sample not repeated; `before < len && after < len`).
pub fn reflect_pad_axis(
    x: &Tensor,
    axis: usize,
    before: usize,
    after: usize,
    label: &str,
) -> Result<Tensor> {
    if before == 0 && after == 0 {
        return Ok(x.clone());
    }
    let rank = x.dims().len();
    if axis >= rank {
        return Err(candle_core::Error::Msg(format!(
            "{label}: reflect pad axis {axis} is outside a rank-{rank} tensor"
        )));
    }
    let n = x.dims()[axis];
    if before >= n || after >= n {
        return Err(candle_core::Error::Msg(format!(
            "{label}: cannot reflect-pad {before}/{after} off an axis of length {n}; \
             torch requires the pad to be smaller than the axis"
        )));
    }
    let mut idx: Vec<u32> = Vec::with_capacity(before + n + after);
    for j in (1..=before).rev() {
        idx.push(j as u32);
    }
    idx.extend((0..n).map(|i| i as u32));
    for k in 0..after {
        idx.push((n - 2 - k) as u32);
    }
    let index = Tensor::from_vec(idx, (before + n + after,), x.device())?;
    x.index_select(&index, axis)?.contiguous()
}

/// Prepend `frames` zero frames along the temporal axis (dim 2) of an NCTHW tensor.
pub fn zero_pad_front_time(x: &Tensor, frames: usize, label: &str) -> Result<Tensor> {
    if frames == 0 {
        return Ok(x.clone());
    }
    let s = x.dims();
    if s.len() != 5 {
        return Err(candle_core::Error::Msg(format!(
            "{label}: expected an NCTHW tensor to causal-pad, got {s:?}"
        )));
    }
    let pad = Tensor::zeros((s[0], s[1], frames, s[3], s[4]), x.dtype(), x.device())?;
    Tensor::cat(&[&pad, x], 2)
}

/// Append `pad_frames` copies of the last temporal frame (dim 2) of an NCTHW tensor.
pub fn repeat_last_frame_ncthw(x: &Tensor, pad_frames: usize) -> Result<Tensor> {
    if pad_frames == 0 {
        return Ok(x.clone());
    }
    let t = x.dim(2)?;
    let last = x.narrow(2, t - 1, 1)?;
    let mut parts = Vec::with_capacity(pad_frames + 1);
    parts.push(x.clone());
    for _ in 0..pad_frames {
        parts.push(last.clone());
    }
    Tensor::cat(&parts, 2)
}

/// `x.conv2d(w, padding, stride=1, 1, 1)`, chunked at [`DEFAULT_IM2COL_BUDGET`].
pub fn chunked_conv2d(x: &Tensor, w: &Tensor, padding: usize) -> Result<Tensor> {
    chunked_conv2d_budgeted(x, w, padding, 1, DEFAULT_IM2COL_BUDGET, "conv3d")
}

/// [`chunked_conv2d`] with explicit stride, im2col budget, and fallback to output-row band chunking
/// when even one frame exceeds `budget`. Bit-identical to a monolithic `conv2d`.
pub fn chunked_conv2d_budgeted(
    x: &Tensor,
    w: &Tensor,
    padding: usize,
    stride: usize,
    budget: usize,
    label: &str,
) -> Result<Tensor> {
    if budget == 0 {
        return Err(candle_core::Error::Msg(format!(
            "{label}: im2col budget must be positive"
        )));
    }
    let (n, c, h, wd) = x.dims4()?;
    let (_o, _i, kh, kw) = w.dims4()?;
    let h_out = (h + 2 * padding).saturating_sub(kh) / stride + 1;
    let w_out = (wd + 2 * padding).saturating_sub(kw) / stride + 1;
    let cols_per_frame = checked_product(&[h_out, w_out, c, kh, kw], label, "im2col frame")?.max(1);
    if cols_per_frame > budget {
        return row_chunked_conv2d(x, w, padding, stride, budget, label);
    }
    let max_batch = (budget / cols_per_frame).clamp(1, n.max(1));
    if n <= max_batch {
        return __model_proof_output!(x.conv2d(w, padding, stride, 1, 1));
    }
    let mut parts = Vec::new();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(max_batch);
        parts.push(__model_proof_output!(x
            .narrow(0, start, len)?
            .conv2d(w, padding, stride, 1, 1))?);
        start += len;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Output-row band chunking when a single frame's im2col exceeds `budget`.
pub fn row_chunked_conv2d(
    x: &Tensor,
    w: &Tensor,
    padding: usize,
    stride: usize,
    budget: usize,
    label: &str,
) -> Result<Tensor> {
    let (n, c, _h, _wd) = x.dims4()?;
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
    let w_out = wp.saturating_sub(kw) / stride + 1;
    let cols_per_out_row = checked_product(&[n, w_out, c, kh, kw], label, "im2col row")?.max(1);
    let band_rows = (budget / cols_per_out_row).max(1);
    let mut parts = Vec::new();
    let mut row = 0;
    while row < h_out {
        let rows = (h_out - row).min(band_rows);
        let in_start = row * stride;
        let in_len = (rows - 1) * stride + kh;
        parts.push(__model_proof_output!(xp
            .narrow(2, in_start, in_len)?
            .conv2d(w, 0, stride, 1, 1))?);
        row += rows;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 2)
}

/// Batch-chunked unpadded (`padding = 0`) `conv2d` enforcing an explicit per-frame im2col `ceiling`
/// rather than falling back to row chunking (used by MiniMax-H3 encoder to fail loudly when a
/// caller disables tiling on oversized canvases).
pub fn chunked_conv2d_ceilinged(
    x: &Tensor,
    w: &Tensor,
    stride: usize,
    budget: usize,
    ceiling: usize,
    error_label: &str,
    tile_hint: &str,
) -> Result<Tensor> {
    if budget == 0 {
        return Err(candle_core::Error::Msg(format!(
            "{error_label}: im2col budget must be positive"
        )));
    }
    let (n, c, h, wd) = x.dims4()?;
    let (_o, _i, kh, kw) = w.dims4()?;
    let h_out = h.saturating_sub(kh) / stride + 1;
    let w_out = wd.saturating_sub(kw) / stride + 1;
    let cols_per_frame =
        checked_product(&[h_out, w_out, c, kh, kw], error_label, "im2col frame")?.max(1);
    if cols_per_frame > ceiling {
        return Err(candle_core::Error::Msg(format!(
            "{error_label}: one {h_out}x{w_out}x{c} frame needs {cols_per_frame} im2col \
             columns, over the {ceiling} candle can address in a single launch; {tile_hint}"
        )));
    }
    let max_batch = (budget / cols_per_frame).clamp(1, n.max(1));
    if n <= max_batch {
        return __model_proof_output!(x.conv2d(w, 0, stride, 1, 1));
    }
    let mut parts = Vec::new();
    let mut start = 0;
    while start < n {
        let len = (n - start).min(max_batch);
        parts.push(__model_proof_output!(x
            .narrow(0, start, len)?
            .conv2d(w, 0, stride, 1, 1))?);
        start += len;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Per-conv temporal history cache threaded across frame chunks (e.g. Mochi AsymmVAE).
#[derive(Clone, Debug)]
pub struct FrameCache3d {
    pub slots: Vec<Option<Tensor>>,
    pub idx: usize,
}

impl FrameCache3d {
    /// Allocate an empty cache with `n` conv slots (chunk 0 falls back to replication padding).
    pub fn new(n: usize) -> Self {
        Self {
            slots: vec![None; n],
            idx: 0,
        }
    }

    /// Reset slot traversal cursor to the beginning of the network for the next temporal chunk.
    pub fn rewind(&mut self) {
        self.idx = 0;
    }
}

/// Temporal padding strategy for [`CausalConv3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalPadMode3d {
    /// No temporal padding applied (used for `kt == 1` or pre-padded callers).
    None,
    /// LTX rule: replicate frame 0 `kt - 1` times on front if `causal`, else `(kt - 1) / 2` front
    /// and `(kt - 1) / 2` back (last frame).
    ReplicateCausalToggle { causal: bool },
    /// Always causal front-replicate `(kt - 1)` frames, or pull real trailing context from
    /// [`FrameCache3d`] across chunk boundaries (Mochi).
    ReplicateFrontCausal,
    /// SeedVR2 rule: if `kt > 1`, replicate frame 0 `2 * pt` (`use_padding_causal`) or `kt - 1`
    /// times on front; if `kt == 1 && pt > 0`, symmetric zero-pad `(pt, pt)`.
    SeedVr2 { pt: usize, use_padding_causal: bool },
    /// Symmetric temporal zero-pad `(kt - 1) / 2` on both sides (SVD `(kD, 1, 1)` & LTX upsampler).
    ZeroSymmetric,
    /// Explicit front-only zero-pad of `frames` (MiniMax-H3 encoder).
    ZeroFront { frames: usize },
}

/// Spatial padding strategy for [`CausalConv3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpatialPadMode3d {
    /// Symmetric zero-padding passed directly to `conv2d` (`pad` on both H and W).
    ZeroSymmetric { pad: usize },
    /// Explicit symmetric edge-replicate pad `(h_pad, w_pad)` followed by `conv2d(..., padding=0)`.
    EdgeReplicate { h_pad: usize, w_pad: usize },
    /// Explicit torch `reflect` pad `(h_pad, w_pad)` followed by `conv2d(..., padding=0)`.
    ReflectSymmetric { h_pad: usize, w_pad: usize },
}

/// Minimum unpadded `(min_h, min_w)` input dims accepted by [`conv3d_ncthw_taps`] for `spatial_mode`.
///
/// - `ZeroSymmetric { pad }`: `conv2d` applies `pad` symmetrically on both sides.
/// - `EdgeReplicate { h_pad, w_pad }`: `edge_pad2d` is applied inside the tap loop before `conv2d`
///   (and requires at least 1 element along any padded axis to replicate).
/// - `ReflectSymmetric { .. }`: the caller already reflect-padded `x` before entering
///   [`conv3d_ncthw_taps`], so only `conv2d_padding` remains.
#[inline]
fn min_spatial_dims_for_taps(
    kh: usize,
    kw: usize,
    conv2d_padding: usize,
    spatial_mode: SpatialPadMode3d,
) -> (usize, usize) {
    match spatial_mode {
        SpatialPadMode3d::ZeroSymmetric { pad } => {
            (kh.saturating_sub(2 * pad), kw.saturating_sub(2 * pad))
        }
        SpatialPadMode3d::EdgeReplicate { h_pad, w_pad } => {
            let min_h = kh
                .saturating_sub(2 * (h_pad + conv2d_padding))
                .max(usize::from(h_pad > 0));
            let min_w = kw
                .saturating_sub(2 * (w_pad + conv2d_padding))
                .max(usize::from(w_pad > 0));
            (min_h, min_w)
        }
        SpatialPadMode3d::ReflectSymmetric { .. } => (
            kh.saturating_sub(2 * conv2d_padding),
            kw.saturating_sub(2 * conv2d_padding),
        ),
    }
}

/// Shared raw 3-D NCTHW tap-decomposed convolution over pre-padded `x` `[B, C, T_pad, H_pad, W_pad]`.
///
/// Decomposes `[O, I, kt, kh, kw]` into `kt` `conv2d` taps summed over time. Equal spatial strides
/// (`sh == sw`) and equal symmetric spatial pad (when `conv2d_padding > 0`) are enforced because
/// Candle's `conv2d` accepts scalar `padding` / `stride`.
#[allow(clippy::too_many_arguments)]
pub fn conv3d_ncthw_taps(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize, usize),
    conv2d_padding: usize,
    spatial_mode: SpatialPadMode3d,
    im2col_budget: Option<usize>,
    label: &str,
) -> Result<Tensor> {
    let (b, c, t, h, wd) = x.dims5()?;
    let (o, i, kt, kh, kw) = w.dims5()?;
    let (st, sh, sw) = stride;
    if sh != sw {
        return Err(candle_core::Error::Msg(format!(
            "{label}: conv3d needs equal spatial strides, got {sh}/{sw}"
        )));
    }
    if st == 0 || sh == 0 {
        return Err(candle_core::Error::Msg(format!(
            "{label}: conv3d strides must be positive"
        )));
    }
    if c != i {
        return Err(candle_core::Error::Msg(format!(
            "{label}: conv3d input has {c} channels, the weight expects {i}"
        )));
    }
    let (min_h, min_w) = min_spatial_dims_for_taps(kh, kw, conv2d_padding, spatial_mode);
    if t < kt || h < min_h || wd < min_w {
        return Err(candle_core::Error::Msg(format!(
            "{label}: a {kt}x{kh}x{kw} kernel does not fit a {t}x{h}x{wd} volume"
        )));
    }
    let t_out = (t - kt) / st + 1;
    let dev = x.device();

    let mut acc: Option<Tensor> = None;
    for kd in 0..kt {
        let wk = w.narrow(2, kd, 1)?.squeeze(2)?.contiguous()?;
        let frames = if st == 1 {
            x.narrow(2, kd, t_out)?
        } else {
            let idx: Vec<u32> = (0..t_out).map(|step| (kd + step * st) as u32).collect();
            let index = Tensor::from_vec(idx, t_out, dev)?;
            x.index_select(&index, 2)?
        };
        let merged =
            frames
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((b * t_out, c, h, wd))?;
        let merged = match spatial_mode {
            SpatialPadMode3d::EdgeReplicate { h_pad, w_pad } => edge_pad2d(&merged, h_pad, w_pad)?,
            SpatialPadMode3d::ReflectSymmetric { .. } | SpatialPadMode3d::ZeroSymmetric { .. } => {
                merged
            }
        };
        let eff_pad = match spatial_mode {
            SpatialPadMode3d::ZeroSymmetric { pad } => pad,
            SpatialPadMode3d::EdgeReplicate { .. } | SpatialPadMode3d::ReflectSymmetric { .. } => {
                conv2d_padding
            }
        };
        let y = match im2col_budget {
            Some(budget) => chunked_conv2d_budgeted(&merged, &wk, eff_pad, sh, budget, label)?,
            None => __model_proof_output!(merged.conv2d(&wk, eff_pad, sh, 1, 1))?,
        };
        acc = Some(match acc {
            Some(a) => (a + y)?,
            None => y,
        });
    }
    let y = acc.ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "{label}: a conv3d kernel must have at least one tap"
        ))
    })?;
    let (_, _, h_out, w_out) = y.dims4()?;
    let y = y
        .reshape((b, t_out, o, h_out, w_out))?
        .permute((0, 2, 1, 3, 4))?
        .contiguous()?;
    match bias {
        Some(bias) => __model_proof_output!(y.broadcast_add(bias)),
        None => Ok(y),
    }
}

/// Variant of [`conv3d_ncthw_taps`] enforcing an explicit single-frame im2col ceiling via
/// [`chunked_conv2d_ceilinged`] instead of falling back to output-row chunking (`minimax-h3`).
#[allow(clippy::too_many_arguments)]
pub fn conv3d_ncthw_taps_ceilinged(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize, usize),
    budget: usize,
    ceiling: usize,
    error_label: &str,
    tile_hint: &str,
) -> Result<Tensor> {
    let (b, c, t, h, wd) = x.dims5()?;
    let (o, i, kt, kh, kw) = w.dims5()?;
    let (st, sh, sw) = stride;
    if sh != sw {
        return Err(candle_core::Error::Msg(format!(
            "{error_label}: conv3d needs equal spatial strides, got {sh}/{sw}"
        )));
    }
    if st == 0 || sh == 0 {
        return Err(candle_core::Error::Msg(format!(
            "{error_label}: conv3d strides must be positive"
        )));
    }
    if c != i {
        return Err(candle_core::Error::Msg(format!(
            "{error_label}: conv3d input has {c} channels, the weight expects {i}"
        )));
    }
    if t < kt || h < kh || wd < kw {
        return Err(candle_core::Error::Msg(format!(
            "{error_label}: a {kt}x{kh}x{kw} kernel does not fit a {t}x{h}x{wd} volume; the \
             caller must pad before convolving"
        )));
    }
    let t_out = (t - kt) / st + 1;
    let dev = x.device();

    let mut acc: Option<Tensor> = None;
    for kd in 0..kt {
        let frames = if st == 1 {
            x.narrow(2, kd, t_out)?
        } else {
            let idx: Vec<u32> = (0..t_out).map(|step| (kd + step * st) as u32).collect();
            let index = Tensor::from_vec(idx, (t_out,), dev)?;
            x.index_select(&index, 2)?
        };
        let merged =
            frames
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((b * t_out, c, h, wd))?;
        let wk = w.narrow(2, kd, 1)?.squeeze(2)?.contiguous()?;
        let y =
            chunked_conv2d_ceilinged(&merged, &wk, sh, budget, ceiling, error_label, tile_hint)?;
        acc = Some(match acc {
            Some(a) => (a + y)?,
            None => y,
        });
    }
    let y = acc.ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "{error_label}: a conv3d kernel must have at least one tap"
        ))
    })?;
    let (_, _, h_out, w_out) = y.dims4()?;
    let y = y
        .reshape((b, t_out, o, h_out, w_out))?
        .permute((0, 2, 1, 3, 4))?
        .contiguous()?;
    match bias {
        Some(bias) => y.broadcast_add(&bias.reshape((1, o, 1, 1, 1))?),
        None => Ok(y),
    }
}

/// Shared 3-D NCTHW convolution parameterized across LTX, MiniMax-H3, Mochi, SeedVR2, and SVD.
#[derive(Clone, Debug)]
pub struct CausalConv3d {
    weight: Tensor,
    bias: Option<Tensor>,
    kt: usize,
    kh: usize,
    kw: usize,
    stride: (usize, usize, usize),
    im2col_budget: Option<usize>,
    label: &'static str,
}

impl CausalConv3d {
    /// Construct from pre-loaded `[O, I, kt, kh, kw]` weights and optional `[O]` / `[1, O, 1, 1, 1]` bias.
    pub fn from_parts(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: (usize, usize, usize),
        im2col_budget: Option<usize>,
        label: &'static str,
    ) -> Result<Self> {
        let weight = weight.contiguous()?;
        let dims = weight.dims();
        if dims.len() != 5 {
            return Err(candle_core::Error::Msg(format!(
                "{label}: weight must be rank 5 [O,I,kt,kh,kw], got {dims:?}"
            )));
        }
        let (out_c, _in_c, kt, kh, kw) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let bias = match bias {
            Some(b) => Some(b.reshape((1, out_c, 1, 1, 1))?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            kt,
            kh,
            kw,
            stride,
            im2col_budget,
            label,
        })
    }

    /// Load `{prefix}.weight` + optional `{prefix}.bias` from `vb`.
    pub fn load_with(
        vb: VarBuilder,
        prefix: &str,
        stride: (usize, usize, usize),
        im2col_budget: Option<usize>,
        label: &'static str,
    ) -> Result<Self> {
        let w = vb
            .get_unchecked(&format!("{prefix}.weight"))?
            .contiguous()?;
        let b = vb.get_unchecked(&format!("{prefix}.bias"))?;
        Self::from_parts(w, Some(b), stride, im2col_budget, label)
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub fn weight_dims(&self) -> &[usize] {
        self.weight.dims()
    }

    pub fn channels(&self) -> Result<(usize, usize)> {
        let (out_c, in_c, _, _, _) = self.weight.dims5()?;
        Ok((out_c, in_c))
    }

    pub fn kernel_size(&self) -> (usize, usize, usize) {
        (self.kt, self.kh, self.kw)
    }

    /// Forward with explicit temporal/spatial padding modes and optional chunked [`FrameCache3d`].
    pub fn forward_with(
        &self,
        x: &Tensor,
        temporal: TemporalPadMode3d,
        spatial: SpatialPadMode3d,
        cache: Option<&mut FrameCache3d>,
    ) -> Result<Tensor> {
        let mut xt = match temporal {
            TemporalPadMode3d::None => x.clone(),
            TemporalPadMode3d::ReplicateCausalToggle { causal } => {
                if self.kt > 1 {
                    let first = x.narrow(2, 0, 1)?;
                    if causal {
                        let front = repeat_along(&first, 2, self.kt - 1)?;
                        Tensor::cat(&[&front, x], 2)?
                    } else {
                        let ps = (self.kt - 1) / 2;
                        if ps > 0 {
                            let t = x.dim(2)?;
                            let last = x.narrow(2, t - 1, 1)?;
                            let front = repeat_along(&first, 2, ps)?;
                            let back = repeat_along(&last, 2, ps)?;
                            Tensor::cat(&[&front, x, &back], 2)?
                        } else {
                            x.clone()
                        }
                    }
                } else {
                    x.clone()
                }
            }
            TemporalPadMode3d::ReplicateFrontCausal => {
                let xt = if self.kt > 1 {
                    match cache.as_ref().and_then(|cc| cc.slots[cc.idx].clone()) {
                        Some(prev) => Tensor::cat(&[&prev, x], 2)?,
                        None => {
                            let first = x.narrow(2, 0, 1)?;
                            let front = repeat_along(&first, 2, self.kt - 1)?;
                            Tensor::cat(&[&front, x], 2)?
                        }
                    }
                } else {
                    x.clone()
                };
                if let Some(cc) = cache {
                    if self.kt > 1 {
                        let n = xt.dim(2)?;
                        cc.slots[cc.idx] =
                            Some(xt.narrow(2, n - (self.kt - 1), self.kt - 1)?.contiguous()?);
                    }
                    cc.idx += 1;
                }
                xt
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
                        let (b, c, _t, h, w) = x.dims5()?;
                        let first = x.narrow(2, 0, 1)?;
                        let rep = first.broadcast_as((b, c, causal_pad, h, w))?.contiguous()?;
                        Tensor::cat(&[&rep, x], 2)?
                    } else {
                        x.clone()
                    }
                } else if pt > 0 {
                    x.pad_with_zeros(2, pt, pt)?
                } else {
                    x.clone()
                }
            }
            TemporalPadMode3d::ZeroSymmetric => {
                let pad = (self.kt - 1) / 2;
                if pad > 0 {
                    x.pad_with_zeros(2, pad, pad)?
                } else {
                    x.clone()
                }
            }
            TemporalPadMode3d::ZeroFront { frames } => zero_pad_front_time(x, frames, self.label)?,
        };

        if let SpatialPadMode3d::ReflectSymmetric { h_pad, w_pad } = spatial {
            if h_pad > 0 {
                xt = reflect_pad_axis(&xt, 3, h_pad, h_pad, self.label)?;
            }
            if w_pad > 0 {
                xt = reflect_pad_axis(&xt, 4, w_pad, w_pad, self.label)?;
            }
        }

        conv3d_ncthw_taps(
            &xt,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            0,
            spatial,
            self.im2col_budget,
            self.label,
        )
    }

    /// LTX fused `norm -> silu -> frame-replication temporal pad` path (`SW-6133`), yielding
    /// `Attempt::Reference` when the fused kernel does not serve the call.
    pub fn forward_norm_silu_ltx(
        &self,
        x: &Tensor,
        norm: &VaeNorm<'_>,
        causal: bool,
    ) -> Result<Attempt<Tensor>> {
        let (b, c, t, h, w) = x.dims5()?;
        let pad = match (self.kt > 1, causal) {
            (false, _) => TemporalPad::default(),
            (true, true) => TemporalPad {
                replicate_front: self.kt - 1,
                ..TemporalPad::default()
            },
            (true, false) => TemporalPad {
                replicate_front: (self.kt - 1) / 2,
                replicate_back: (self.kt - 1) / 2,
                ..TemporalPad::default()
            },
        };
        let spatial_pad = (self.kh - 1) / 2;
        norm_silu_pad(x, norm, None, pad, ConvInputLayout::FrameMajor)?.try_map(|xpad| {
            let mut acc: Option<Tensor> = None;
            for kd in 0..self.kt {
                let wk = self.weight.narrow(2, kd, 1)?.squeeze(2)?.contiguous()?;
                let merged = xpad.narrow(1, kd, t)?.reshape((b * t, c, h, w))?;
                let y = match self.im2col_budget {
                    Some(budget) => {
                        chunked_conv2d_budgeted(&merged, &wk, spatial_pad, 1, budget, self.label)?
                    }
                    None => __model_proof_output!(merged.conv2d(&wk, spatial_pad, 1, 1, 1))?,
                };
                acc = Some(match acc {
                    Some(a) => (a + y)?,
                    None => y,
                });
            }
            let y = acc.expect("kt >= 1");
            let (_, o, hp, wp) = y.dims4()?;
            let y = y
                .reshape((b, t, o, hp, wp))?
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?;
            match &self.bias {
                Some(bias) => __model_proof_output!(y.broadcast_add(bias)),
                None => Ok(y),
            }
        })
    }
}

/// Ordinary symmetric zero-padded 3-D convolution (used by LTX latent upsampler).
#[derive(Clone, Debug)]
pub struct ZeroPaddedConv3d {
    inner: CausalConv3d,
}

impl ZeroPaddedConv3d {
    pub fn from_parts(weight: Tensor, bias: Tensor) -> Result<Self> {
        Ok(Self {
            inner: CausalConv3d::from_parts(
                weight,
                Some(bias),
                (1, 1, 1),
                Some(DEFAULT_IM2COL_BUDGET),
                "ltx conv3d",
            )?,
        })
    }

    pub fn weight_dims(&self) -> &[usize] {
        self.inner.weight_dims()
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let spatial_pad = (self.inner.kh - 1) / 2;
        self.inner.forward_with(
            x,
            TemporalPadMode3d::ZeroSymmetric,
            SpatialPadMode3d::ZeroSymmetric { pad: spatial_pad },
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn reflect_pad_and_zero_pad_front_time_geometry() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::from_vec(vec![10.0f32, 20.0, 30.0, 40.0], (1, 1, 1, 1, 4), &dev)?;
        let r = reflect_pad_axis(&x, 4, 2, 1, "kit test")?;
        assert_eq!(r.dims(), &[1, 1, 1, 1, 7]);
        assert_eq!(
            r.flatten_all()?.to_vec1::<f32>()?,
            vec![30.0, 20.0, 10.0, 20.0, 30.0, 40.0, 30.0]
        );
        let z = zero_pad_front_time(&x, 2, "kit test")?;
        assert_eq!(z.dims(), &[1, 1, 3, 1, 4]);
        let zv = z.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(&zv[0..8], &[0.0; 8]);
        assert_eq!(&zv[8..12], &[10.0, 20.0, 30.0, 40.0]);
        Ok(())
    }

    #[test]
    fn edge_pad_and_frame_cache_rewind() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 2, 2), &dev)?;
        let p = edge_pad2d(&x, 1, 1)?;
        assert_eq!(p.dims(), &[1, 1, 4, 4]);
        let v = p.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(&v[0..4], &[1.0, 1.0, 2.0, 2.0]);
        assert_eq!(&v[12..16], &[3.0, 3.0, 4.0, 4.0]);

        let mut cache = FrameCache3d::new(3);
        cache.idx = 2;
        cache.slots[0] = Some(Tensor::zeros((1, 1, 1, 1), DType::F32, &dev)?);
        cache.rewind();
        assert_eq!(cache.idx, 0);
        assert!(cache.slots[0].is_some());
        Ok(())
    }

    #[test]
    fn chunked_conv2d_ceilinged_rejects_oversized_single_frame() {
        let dev = Device::Cpu;
        let x = Tensor::zeros((1, 4, 8, 8), DType::F32, &dev).unwrap();
        let w = Tensor::zeros((2, 4, 3, 3), DType::F32, &dev).unwrap();
        // h_out=6, w_out=6 -> cols_per_frame = 36 * 4 * 9 = 1296 > ceiling=512
        let err = chunked_conv2d_ceilinged(
            &x,
            &w,
            1,
            DEFAULT_IM2COL_BUDGET,
            512,
            "minimax-h3 encoder",
            "encode with spatial tiling (the shipped default is 256px) rather than in one pass",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("minimax-h3 encoder"), "{err}");
        assert!(err.contains("spatial tiling"), "{err}");
    }

    #[test]
    fn min_spatial_dims_accounts_for_deferred_edge_replication_padding() {
        // Mochi 2x2 latent with 3x3 conv + EdgeReplicate(1, 1): edge_pad2d expands 2x2 -> 4x4
        // inside the tap loop, so min dims are (1, 1) (2x2 is valid, 0x2 is refused).
        assert_eq!(
            min_spatial_dims_for_taps(
                3,
                3,
                0,
                SpatialPadMode3d::EdgeReplicate { h_pad: 1, w_pad: 1 }
            ),
            (1, 1)
        );
        // ReflectSymmetric is pre-applied by `forward_with`, so conv3d_ncthw_taps still requires
        // the full kernel extent when conv2d_padding == 0.
        assert_eq!(
            min_spatial_dims_for_taps(
                3,
                3,
                0,
                SpatialPadMode3d::ReflectSymmetric { h_pad: 1, w_pad: 1 }
            ),
            (3, 3)
        );
        assert_eq!(
            min_spatial_dims_for_taps(3, 3, 0, SpatialPadMode3d::ZeroSymmetric { pad: 1 }),
            (1, 1)
        );
    }
}
