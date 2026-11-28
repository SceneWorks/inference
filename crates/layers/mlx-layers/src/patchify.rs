//! Patchify / unpatchify, 2-D / 3-D coordinate grids, and explicit-layout convolution boundary
//! helpers for MLX (`SW-6987` / `BACK-4`, matching `candle_layers::patchify`).

pub use gen_core::layer_kit::{pos_ids_2d_coords, pos_ids_3d_coords, ConvLayout, PatchOrder};
use mlx_rs::ops::{add, conv2d as conv2d_op, conv3d as conv3d_op, conv_general_bias};
use mlx_rs::Array;

use crate::{
    exact_epilogues_enabled, record_exact_epilogue_applied, record_exact_epilogue_fallback, Error,
    Result,
};

const EXACT_CONV2D_BIAS: &str = "conv2d_bias";
const EXACT_CONV3D_BIAS: &str = "conv3d_bias";

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 2-D and 3-D patchify / unpatchify
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Patchify NCHW `[B, C, H, W]` into `[B, (H/p)·(W/p), C·p·p]`.
///
/// `order` selects the flattened patch vector layout:
/// - [`PatchOrder::ChannelLast`]: `(ph, pw, C)` (`b c (h p1) (w p2) → b (h w) (p1 p2 c)`).
/// - [`PatchOrder::ChannelFirst`]: `(C, ph, pw)` (`b c (h p1) (w p2) → b (h w) (c p1 p2)`).
pub fn patchify_2d(x: &Array, patch_size: usize, order: PatchOrder) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "patchify_2d: expected rank-4 [B, C, H, W], got {sh:?}"
        )));
    }
    if patch_size == 0 {
        return Err(Error::Msg("patchify_2d: patch_size must be > 0".into()));
    }
    let p = patch_size as i32;
    let (b, c, h, w) = (sh[0], sh[1], sh[2], sh[3]);
    if h % p != 0 || w % p != 0 {
        return Err(Error::Msg(format!(
            "patchify_2d: spatial dims ({h}, {w}) not divisible by patch_size {p}"
        )));
    }
    let (ht, wt) = (h / p, w / p);
    let r = x.reshape(&[b, c, ht, p, wt, p])?;
    let perm = match order {
        PatchOrder::ChannelLast => [0, 2, 4, 3, 5, 1],
        PatchOrder::ChannelFirst => [0, 2, 4, 1, 3, 5],
    };
    Ok(r.transpose_axes(&perm)?.reshape(&[b, ht * wt, c * p * p])?)
}

/// Inverse of [`patchify_2d`]: reconstruct NCHW `[B, C, h_patches·p, w_patches·p]` from
/// `[B, h_patches·w_patches, C·p·p]`.
pub fn unpatchify_2d(
    tokens: &Array,
    h_patches: usize,
    w_patches: usize,
    patch_size: usize,
    channels: usize,
    order: PatchOrder,
) -> Result<Array> {
    let sh = tokens.shape();
    if sh.len() != 3 {
        return Err(Error::Msg(format!(
            "unpatchify_2d: expected rank-3 [B, L, D], got {sh:?}"
        )));
    }
    if patch_size == 0 {
        return Err(Error::Msg("unpatchify_2d: patch_size must be > 0".into()));
    }
    let b = sh[0];
    let (ht, wt, p, c) = (
        h_patches as i32,
        w_patches as i32,
        patch_size as i32,
        channels as i32,
    );
    let out = match order {
        PatchOrder::ChannelLast => tokens
            .reshape(&[b, ht, wt, p, p, c])?
            .transpose_axes(&[0, 5, 1, 3, 2, 4])?,
        PatchOrder::ChannelFirst => tokens
            .reshape(&[b, ht, wt, c, p, p])?
            .transpose_axes(&[0, 3, 1, 4, 2, 5])?,
    };
    Ok(out.reshape(&[b, c, ht * p, wt * p])?)
}

/// 3-D video patchify supporting both unbatched `[C, F, H, W]` (Wan) and batched `[B, C, F, H, W]`
/// (MiniMax-H3 / Anima). Returns `(tokens, (f_patches, h_patches, w_patches))`.
pub fn patchify_3d(
    x: &Array,
    patch_size: (usize, usize, usize),
    order: PatchOrder,
) -> Result<(Array, (usize, usize, usize))> {
    let (pt, ph, pw) = (
        patch_size.0 as i32,
        patch_size.1 as i32,
        patch_size.2 as i32,
    );
    if pt <= 0 || ph <= 0 || pw <= 0 {
        return Err(Error::Msg(format!(
            "patchify_3d: patch_size dims must be > 0, got {patch_size:?}"
        )));
    }
    let sh = x.shape();
    match sh.len() {
        4 => {
            let (c, f, h, w) = (sh[0], sh[1], sh[2], sh[3]);
            if f % pt != 0 || h % ph != 0 || w % pw != 0 {
                return Err(Error::Msg(format!(
                    "patchify_3d: dims ({f}, {h}, {w}) not divisible by patch_size {patch_size:?}"
                )));
            }
            let (ft, ht, wt) = (f / pt, h / ph, w / pw);
            let r = x.reshape(&[c, ft, pt, ht, ph, wt, pw])?;
            let perm = match order {
                PatchOrder::ChannelFirst => [1, 3, 5, 0, 2, 4, 6],
                PatchOrder::ChannelLast => [1, 3, 5, 2, 4, 6, 0],
            };
            let tokens = r
                .transpose_axes(&perm)?
                .reshape(&[ft * ht * wt, c * pt * ph * pw])?;
            Ok((tokens, (ft as usize, ht as usize, wt as usize)))
        }
        5 => {
            let (b, c, f, h, w) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
            if f % pt != 0 || h % ph != 0 || w % pw != 0 {
                return Err(Error::Msg(format!(
                    "patchify_3d: dims ({f}, {h}, {w}) not divisible by patch_size {patch_size:?}"
                )));
            }
            let (ft, ht, wt) = (f / pt, h / ph, w / pw);
            let r = x.reshape(&[b, c, ft, pt, ht, ph, wt, pw])?;
            let perm = match order {
                PatchOrder::ChannelFirst => [0, 2, 4, 6, 1, 3, 5, 7],
                PatchOrder::ChannelLast => [0, 2, 4, 6, 3, 5, 7, 1],
            };
            let tokens = r
                .transpose_axes(&perm)?
                .reshape(&[b, ft * ht * wt, c * pt * ph * pw])?;
            Ok((tokens, (ft as usize, ht as usize, wt as usize)))
        }
        _ => Err(Error::Msg(format!(
            "patchify_3d: expected rank-4 [C, F, H, W] or rank-5 [B, C, F, H, W], got {sh:?}"
        ))),
    }
}

/// Inverse of [`patchify_3d`]: reconstruct `[C, F, H, W]` from rank-2 `[L, D]` or
/// `[B, C, F, H, W]` from rank-3 `[B, L, D]`.
pub fn unpatchify_3d(
    tokens: &Array,
    grid: (usize, usize, usize),
    channels: usize,
    patch_size: (usize, usize, usize),
    order: PatchOrder,
) -> Result<Array> {
    let (ft, ht, wt) = (grid.0 as i32, grid.1 as i32, grid.2 as i32);
    let (pt, ph, pw) = (
        patch_size.0 as i32,
        patch_size.1 as i32,
        patch_size.2 as i32,
    );
    let c = channels as i32;
    let sh = tokens.shape();
    match sh.len() {
        2 => {
            let out = match order {
                PatchOrder::ChannelLast => tokens
                    .reshape(&[ft, ht, wt, pt, ph, pw, c])?
                    .transpose_axes(&[6, 0, 3, 1, 4, 2, 5])?,
                PatchOrder::ChannelFirst => tokens
                    .reshape(&[ft, ht, wt, c, pt, ph, pw])?
                    .transpose_axes(&[3, 0, 4, 1, 5, 2, 6])?,
            };
            Ok(out.reshape(&[c, ft * pt, ht * ph, wt * pw])?)
        }
        3 => {
            let b = sh[0];
            let out = match order {
                PatchOrder::ChannelLast => tokens
                    .reshape(&[b, ft, ht, wt, pt, ph, pw, c])?
                    .transpose_axes(&[0, 7, 1, 4, 2, 5, 3, 6])?,
                PatchOrder::ChannelFirst => tokens
                    .reshape(&[b, ft, ht, wt, c, pt, ph, pw])?
                    .transpose_axes(&[0, 4, 1, 5, 2, 6, 3, 7])?,
            };
            Ok(out.reshape(&[b, c, ft * pt, ht * ph, wt * pw])?)
        }
        _ => Err(Error::Msg(format!(
            "unpatchify_3d: expected rank-2 [L, D] or rank-3 [B, L, D], got {sh:?}"
        ))),
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 2-D / 3-D coordinate grids
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// 2-D coordinate grid `[h * w, 2]` (`f32`).
pub fn pos_ids_2d(h: usize, w: usize, centered: bool) -> Result<Array> {
    let coords = pos_ids_2d_coords(h, w, centered);
    let flat: Vec<f32> = coords.into_iter().flatten().collect();
    Ok(Array::from_slice(&flat, &[(h * w) as i32, 2]))
}

/// 3-D coordinate grid `[t * h * w, 3]` (`f32`).
pub fn pos_ids_3d(t: usize, h: usize, w: usize, centered_hw: bool) -> Result<Array> {
    let coords = pos_ids_3d_coords(t, h, w, centered_hw);
    let flat: Vec<f32> = coords.into_iter().flatten().collect();
    Ok(Array::from_slice(&flat, &[(t * h * w) as i32, 3]))
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Explicit-layout convolution boundary helpers (ConvLayout::Nhwc | ConvLayout::Nchw)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Convert a rank-4 (`[B, C, H, W]` ↔ `[B, H, W, C]`) or rank-5
/// (`[B, C, D, H, W]` ↔ `[B, D, H, W, C]`) tensor between explicit [`ConvLayout`]s.
pub fn to_conv_layout(x: &Array, from: ConvLayout, to: ConvLayout) -> Result<Array> {
    if from == to {
        return Ok(x.clone());
    }
    match (x.ndim(), from, to) {
        (4, ConvLayout::Nchw, ConvLayout::Nhwc) => nchw_to_nhwc(x),
        (4, ConvLayout::Nhwc, ConvLayout::Nchw) => nhwc_to_nchw(x),
        (5, ConvLayout::Nchw, ConvLayout::Nhwc) => ncdhw_to_ndhwc(x),
        (5, ConvLayout::Nhwc, ConvLayout::Nchw) => ndhwc_to_ncdhw(x),
        (rank, _, _) => Err(Error::Msg(format!(
            "to_conv_layout: expected rank 4 or 5, got rank {rank}"
        ))),
    }
}

/// `[B, C, H, W] → [B, H, W, C]`.
pub fn nchw_to_nhwc(x: &Array) -> Result<Array> {
    Ok(x.transpose_axes(&[0, 2, 3, 1])?)
}

/// `[B, H, W, C] → [B, C, H, W]`.
pub fn nhwc_to_nchw(x: &Array) -> Result<Array> {
    Ok(x.transpose_axes(&[0, 3, 1, 2])?)
}

/// `[B, C, D, H, W] → [B, D, H, W, C]`.
pub fn ncdhw_to_ndhwc(x: &Array) -> Result<Array> {
    Ok(x.transpose_axes(&[0, 2, 3, 4, 1])?)
}

/// `[B, D, H, W, C] → [B, C, D, H, W]`.
pub fn ndhwc_to_ncdhw(x: &Array) -> Result<Array> {
    Ok(x.transpose_axes(&[0, 4, 1, 2, 3])?)
}

/// Transpose a PyTorch `[out, in, kH, kW]` Conv2d weight to MLX `[out, kH, kW, in]`.
pub fn conv2d_weight_to_mlx(w: &Array) -> Result<Array> {
    Ok(w.transpose_axes(&[0, 2, 3, 1])?)
}

/// Transpose a PyTorch `[out, in, kD, kH, kW]` Conv3d weight to MLX `[out, kD, kH, kW, in]`.
pub fn conv3d_weight_to_mlx(w: &Array) -> Result<Array> {
    Ok(w.transpose_axes(&[0, 2, 3, 4, 1])?)
}

/// 2-D convolution over `x` in explicit `layout` (`ConvLayout::Nhwc` native or `ConvLayout::Nchw`
/// converted at the boundary) with an MLX `[out, kH, kW, in]` weight (+ optional bias).
pub fn conv2d(
    x: &Array,
    w: &Array,
    b: Option<&Array>,
    stride: i32,
    padding: i32,
    layout: ConvLayout,
) -> Result<Array> {
    let x_nhwc = to_conv_layout(x, layout, ConvLayout::Nhwc)?;
    let y_nhwc = conv2d_general(
        &x_nhwc,
        w,
        b,
        (stride, stride),
        (padding, padding),
        (1, 1),
        1,
    )?;
    to_conv_layout(&y_nhwc, ConvLayout::Nhwc, layout)
}

/// General 2-D channels-last (NHWC) convolution with P3 exact bias epilogue support.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_general(
    x: &Array,
    w: &Array,
    b: Option<&Array>,
    stride: (i32, i32),
    padding: (i32, i32),
    dilation: (i32, i32),
    groups: i32,
) -> Result<Array> {
    if let Some(b) = b {
        if exact_epilogues_enabled() {
            match conv_general_bias(
                x,
                w,
                b,
                &[stride.0, stride.1][..],
                &[padding.0, padding.1][..],
                &[dilation.0, dilation.1][..],
                &[1, 1][..],
                groups,
                false,
            ) {
                Ok(y) => {
                    record_exact_epilogue_applied(EXACT_CONV2D_BIAS);
                    return Ok(y);
                }
                Err(_) => record_exact_epilogue_fallback(EXACT_CONV2D_BIAS),
            }
        }
    }

    let y = conv2d_op(x, w, stride, padding, dilation, groups)?;
    match b {
        Some(b) => Ok(add(&y, b)?),
        None => Ok(y),
    }
}

/// 3-D channels-last (NDHWC) convolution with P3 exact bias epilogue support.
pub fn conv3d(
    x: &Array,
    w: &Array,
    b: Option<&Array>,
    stride: (i32, i32, i32),
    padding: (i32, i32, i32),
) -> Result<Array> {
    if let Some(b) = b {
        if exact_epilogues_enabled() {
            match conv_general_bias(
                x,
                w,
                b,
                &[stride.0, stride.1, stride.2][..],
                &[padding.0, padding.1, padding.2][..],
                &[1, 1, 1][..],
                &[1, 1, 1][..],
                1,
                false,
            ) {
                Ok(y) => {
                    record_exact_epilogue_applied(EXACT_CONV3D_BIAS);
                    return Ok(y);
                }
                Err(_) => record_exact_epilogue_fallback(EXACT_CONV3D_BIAS),
            }
        }
    }

    let y = conv3d_op(x, w, stride, padding, (1, 1, 1), 1)?;
    match b {
        Some(b) => Ok(add(&y, b)?),
        None => Ok(y),
    }
}
