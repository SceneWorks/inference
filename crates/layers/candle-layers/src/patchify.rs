//! Patchify / unpatchify, 2-D / 3-D coordinate grids, and explicit-layout convolution boundary
//! helpers for Candle (`SW-6987` / `BACK-4`, matching `mlx_layers::patchify`).

use candle_core::{Device, Result, Tensor};
pub use gen_core::layer_kit::{pos_ids_2d_coords, pos_ids_3d_coords, ConvLayout, PatchOrder};

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 2-D and 3-D patchify / unpatchify
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Patchify NCHW `[B, C, H, W]` into `[B, (H/p)·(W/p), C·p·p]`.
pub fn patchify_2d(x: &Tensor, patch_size: usize, order: PatchOrder) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    if patch_size == 0 {
        candle_core::bail!("patchify_2d: patch_size must be > 0");
    }
    if !h.is_multiple_of(patch_size) || !w.is_multiple_of(patch_size) {
        candle_core::bail!(
            "patchify_2d: spatial dims ({h}, {w}) not divisible by patch_size {patch_size}"
        );
    }
    let (ht, wt) = (h / patch_size, w / patch_size);
    let r = x
        .contiguous()?
        .reshape((b, c, ht, patch_size, wt, patch_size))?;
    let permuted = match order {
        PatchOrder::ChannelLast => r.permute((0, 2, 4, 3, 5, 1))?,
        PatchOrder::ChannelFirst => r.permute((0, 2, 4, 1, 3, 5))?,
    };
    permuted
        .contiguous()?
        .reshape((b, ht * wt, c * patch_size * patch_size))
}

/// Inverse of [`patchify_2d`]: reconstruct NCHW `[B, C, h_patches·p, w_patches·p]` from
/// `[B, h_patches·w_patches, C·p·p]`.
pub fn unpatchify_2d(
    tokens: &Tensor,
    h_patches: usize,
    w_patches: usize,
    patch_size: usize,
    channels: usize,
    order: PatchOrder,
) -> Result<Tensor> {
    let (b, _, _) = tokens.dims3()?;
    if patch_size == 0 {
        candle_core::bail!("unpatchify_2d: patch_size must be > 0");
    }
    let t = tokens.contiguous()?;
    let permuted = match order {
        PatchOrder::ChannelLast => t
            .reshape((b, h_patches, w_patches, patch_size, patch_size, channels))?
            .permute((0, 5, 1, 3, 2, 4))?,
        PatchOrder::ChannelFirst => t
            .reshape((b, h_patches, w_patches, channels, patch_size, patch_size))?
            .permute((0, 3, 1, 4, 2, 5))?,
    };
    permuted
        .contiguous()?
        .reshape((b, channels, h_patches * patch_size, w_patches * patch_size))
}

/// 3-D video patchify supporting both unbatched `[C, F, H, W]` (Wan) and batched `[B, C, F, H, W]`
/// (MiniMax-H3 / Anima). Returns `(tokens, (f_patches, h_patches, w_patches))`.
pub fn patchify_3d(
    x: &Tensor,
    patch_size: (usize, usize, usize),
    order: PatchOrder,
) -> Result<(Tensor, (usize, usize, usize))> {
    let (pt, ph, pw) = patch_size;
    if pt == 0 || ph == 0 || pw == 0 {
        candle_core::bail!("patchify_3d: patch_size dims must be > 0, got {patch_size:?}");
    }
    let dims = x.dims();
    match dims.len() {
        4 => {
            let (c, f, h, w) = (dims[0], dims[1], dims[2], dims[3]);
            if !f.is_multiple_of(pt) || !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
                candle_core::bail!(
                    "patchify_3d: dims ({f}, {h}, {w}) not divisible by patch_size {patch_size:?}"
                );
            }
            let (ft, ht, wt) = (f / pt, h / ph, w / pw);
            let r = x.contiguous()?.reshape(&[c, ft, pt, ht, ph, wt, pw][..])?;
            let permuted = match order {
                PatchOrder::ChannelFirst => r.permute([1, 3, 5, 0, 2, 4, 6])?,
                PatchOrder::ChannelLast => r.permute([1, 3, 5, 2, 4, 6, 0])?,
            };
            let tokens = permuted
                .contiguous()?
                .reshape((ft * ht * wt, c * pt * ph * pw))?;
            Ok((tokens, (ft, ht, wt)))
        }
        5 => {
            let (b, c, f, h, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
            if !f.is_multiple_of(pt) || !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
                candle_core::bail!(
                    "patchify_3d: dims ({f}, {h}, {w}) not divisible by patch_size {patch_size:?}"
                );
            }
            let (ft, ht, wt) = (f / pt, h / ph, w / pw);
            let r = x
                .contiguous()?
                .reshape(&[b, c, ft, pt, ht, ph, wt, pw][..])?;
            let permuted = match order {
                PatchOrder::ChannelFirst => r.permute([0, 2, 4, 6, 1, 3, 5, 7])?,
                PatchOrder::ChannelLast => r.permute([0, 2, 4, 6, 3, 5, 7, 1])?,
            };
            let tokens = permuted
                .contiguous()?
                .reshape((b, ft * ht * wt, c * pt * ph * pw))?;
            Ok((tokens, (ft, ht, wt)))
        }
        _ => candle_core::bail!(
            "patchify_3d: expected rank-4 [C, F, H, W] or rank-5 [B, C, F, H, W], got {dims:?}"
        ),
    }
}

/// Inverse of [`patchify_3d`]: reconstruct `[C, F, H, W]` from rank-2 `[L, D]` or
/// `[B, C, F, H, W]` from rank-3 `[B, L, D]`.
pub fn unpatchify_3d(
    tokens: &Tensor,
    grid: (usize, usize, usize),
    channels: usize,
    patch_size: (usize, usize, usize),
    order: PatchOrder,
) -> Result<Tensor> {
    let (ft, ht, wt) = grid;
    let (pt, ph, pw) = patch_size;
    let c = channels;
    let dims = tokens.dims();
    match dims.len() {
        2 => {
            let t = tokens.contiguous()?;
            let permuted = match order {
                PatchOrder::ChannelLast => t
                    .reshape(&[ft, ht, wt, pt, ph, pw, c][..])?
                    .permute([6, 0, 3, 1, 4, 2, 5])?,
                PatchOrder::ChannelFirst => t
                    .reshape(&[ft, ht, wt, c, pt, ph, pw][..])?
                    .permute([3, 0, 4, 1, 5, 2, 6])?,
            };
            permuted
                .contiguous()?
                .reshape((c, ft * pt, ht * ph, wt * pw))
        }
        3 => {
            let b = dims[0];
            let t = tokens.contiguous()?;
            let permuted = match order {
                PatchOrder::ChannelLast => t
                    .reshape(&[b, ft, ht, wt, pt, ph, pw, c][..])?
                    .permute([0, 7, 1, 4, 2, 5, 3, 6])?,
                PatchOrder::ChannelFirst => t
                    .reshape(&[b, ft, ht, wt, c, pt, ph, pw][..])?
                    .permute([0, 4, 1, 5, 2, 6, 3, 7])?,
            };
            permuted
                .contiguous()?
                .reshape((b, c, ft * pt, ht * ph, wt * pw))
        }
        _ => candle_core::bail!(
            "unpatchify_3d: expected rank-2 [L, D] or rank-3 [B, L, D], got {dims:?}"
        ),
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 2-D / 3-D coordinate grids
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// 2-D coordinate grid `[h * w, 2]` (`f32`).
pub fn pos_ids_2d(h: usize, w: usize, centered: bool, device: &Device) -> Result<Tensor> {
    let coords = pos_ids_2d_coords(h, w, centered);
    let flat: Vec<f32> = coords.into_iter().flatten().collect();
    Tensor::from_vec(flat, (h * w, 2), device)
}

/// 3-D coordinate grid `[t * h * w, 3]` (`f32`).
pub fn pos_ids_3d(
    t: usize,
    h: usize,
    w: usize,
    centered_hw: bool,
    device: &Device,
) -> Result<Tensor> {
    let coords = pos_ids_3d_coords(t, h, w, centered_hw);
    let flat: Vec<f32> = coords.into_iter().flatten().collect();
    Tensor::from_vec(flat, (t * h * w, 3), device)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Explicit-layout convolution boundary helpers (ConvLayout::Nhwc | ConvLayout::Nchw)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Convert a rank-4 (`[B, C, H, W]` ↔ `[B, H, W, C]`) or rank-5
/// (`[B, C, D, H, W]` ↔ `[B, D, H, W, C]`) tensor between explicit [`ConvLayout`]s.
pub fn to_conv_layout(x: &Tensor, from: ConvLayout, to: ConvLayout) -> Result<Tensor> {
    if from == to {
        return Ok(x.clone());
    }
    match (x.rank(), from, to) {
        (4, ConvLayout::Nchw, ConvLayout::Nhwc) => nchw_to_nhwc(x),
        (4, ConvLayout::Nhwc, ConvLayout::Nchw) => nhwc_to_nchw(x),
        (5, ConvLayout::Nchw, ConvLayout::Nhwc) => ncdhw_to_ndhwc(x),
        (5, ConvLayout::Nhwc, ConvLayout::Nchw) => ndhwc_to_ncdhw(x),
        (rank, _, _) => candle_core::bail!("to_conv_layout: expected rank 4 or 5, got rank {rank}"),
    }
}

/// `[B, C, H, W] → [B, H, W, C]`.
pub fn nchw_to_nhwc(x: &Tensor) -> Result<Tensor> {
    x.permute((0, 2, 3, 1))
}

/// `[B, H, W, C] → [B, C, H, W]`.
pub fn nhwc_to_nchw(x: &Tensor) -> Result<Tensor> {
    x.permute((0, 3, 1, 2))
}

/// `[B, C, D, H, W] → [B, D, H, W, C]`.
pub fn ncdhw_to_ndhwc(x: &Tensor) -> Result<Tensor> {
    x.permute((0, 2, 3, 4, 1))
}

/// `[B, D, H, W, C] → [B, C, D, H, W]`.
pub fn ndhwc_to_ncdhw(x: &Tensor) -> Result<Tensor> {
    x.permute((0, 4, 1, 2, 3))
}

/// 2-D convolution over `x` in explicit `layout` (`ConvLayout::Nchw` native or `ConvLayout::Nhwc`
/// converted at the boundary) with a PyTorch `[out_c, in_c, kH, kW]` weight (+ optional `[out_c]`
/// bias).
pub fn conv2d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
    layout: ConvLayout,
) -> Result<Tensor> {
    let x_nchw = to_conv_layout(x, layout, ConvLayout::Nchw)?.contiguous()?;
    let out = x_nchw.conv2d(weight, padding, stride, 1, 1)?;
    let out = match bias {
        None => out,
        Some(b) => {
            let oc = b.dims1()?;
            out.broadcast_add(&b.reshape((1, oc, 1, 1))?)?
        }
    };
    to_conv_layout(&out, ConvLayout::Nchw, layout)
}
