//! Shared rotary position embeddings (RoPE / MRoPE / Axial / Text / LLM schedules) for Candle
//! (`SW-6987` / `BACK-4`).
//!
//! Backed by `candle_quant_kernels::media_rope` on CUDA (strided, optionally in-place fused
//! kernels) with bit-identical reference op chains everywhere else, matching `mlx_layers::rope`:
//! - [`rotate_half`], [`rotate_pairwise`], [`rope_sincos_from_ids`].
//! - [`apply_rope`], [`apply_rope_eager`], [`apply_rope_in_place`], [`apply_rope_reference`],
//!   [`apply_rope_1d`], [`apply_interleaved_rope`], [`INTERLEAVED_BHSD_F32`].
//! - [`rms_norm_rope`], [`rms_norm_rope_in_place`], [`rms_norm_rope_reference`].
//! - [`FreqsCisLayout`], [`freqs_cis_cos_sin`], [`apply_rope_freqs_cis`].
//! - [`AxialRope3`] (aliased as [`AxialRope`]), [`TextRope`] (aliased as [`Rotary`]),
//!   [`GeometryCache`], [`ntk_inv_freq`], [`yarn_inv_freq`], [`mrope_positions`],
//!   [`mrope_cos_sin`], [`LlmRope`], [`apply_rope_llm`], [`rms_norm_rope_llm`], [`trig_tables`].

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::rotary_emb::rope as candle_half_rope;
use candle_quant_kernels::fused_path::Attempt;
pub use candle_quant_kernels::media_rope;
pub use candle_quant_kernels::media_rope::{
    RopeLayout, RopeMath, RopePairing, RopeRefusal, RopeSpec, RMS_NORM_ROPE_PATH, ROPE_PATH,
};
pub use gen_core::layer_kit::{
    mrope_positions, ntk_inv_freq, proportional_inv_freq, standard_inv_freq, yarn_inv_freq,
    GeometryCache, RopeDtype, RopeStyle, RotationAxes,
};

use crate::norm::rms_norm_reference;

/// The convention of [`apply_interleaved_rope`]: interleaved pairs, `[B, H, S, head_dim]`, f32 math.
pub const INTERLEAVED_BHSD_F32: RopeSpec = RopeSpec::interleaved(RopeLayout::Bhsd);

/// Apply interleaved RoPE (lanes `2i`/`2i+1`) to `x` `[B, H, S, head_dim]` with `cos`/`sin`
/// `[S, head_dim/2]` (or `[B, S, head_dim/2]`), computing in `f32` and casting back to `x`'s dtype.
pub fn apply_interleaved_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    apply_rope(x, cos, sin, &INTERLEAVED_BHSD_F32)
}

/// HF half-split (NeoX) `rotate_half` on the last axis: `[x1, x2] → [-x2, x1]`. Rank-agnostic.
pub fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let ax = x.rank() - 1;
    let d = x.dim(ax)?;
    if !d.is_multiple_of(2) {
        candle_core::bail!("rope::rotate_half: last dim {d} must be even");
    }
    let half = d / 2;
    let x1 = x.narrow(ax, 0, half)?;
    let x2 = x.narrow(ax, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], ax)
}

/// Adjacent-pair (interleaved, GPT-J) `rotate_pairwise` on the last axis:
/// `(x[2i], x[2i+1]) → (-x[2i+1], x[2i])`. Rank-agnostic.
pub fn rotate_pairwise(x: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let Some(&last) = dims.last() else {
        candle_core::bail!("rope::rotate_pairwise needs a rank >= 1 input");
    };
    if !last.is_multiple_of(2) {
        candle_core::bail!("rope::rotate_pairwise: last dim {last} must be even");
    }
    let mut paired = dims[..dims.len() - 1].to_vec();
    paired.push(last / 2);
    paired.push(2);
    let xr = x.contiguous()?.reshape(paired.as_slice())?;
    let ax = xr.rank() - 1;
    let even = xr.narrow(ax, 0, 1)?;
    let odd = xr.narrow(ax, 1, 1)?;
    Tensor::cat(&[&odd.neg()?, &even], ax)?.reshape(dims)
}

/// Per-axis RoPE sinusoid table from position ids `[N, n_axes]` (diffusers `FluxPosEmbed` /
/// `EmbedND`), returning `([N, Σ dim/2], [N, Σ dim/2])` in `f32`.
pub fn rope_sincos_from_ids(
    ids: &Tensor,
    axes_dim: &[usize],
    theta: f32,
) -> Result<(Tensor, Tensor)> {
    let ids = ids.to_dtype(DType::F32)?;
    let _ = ids.dims2()?;
    let device = ids.device();
    let mut coss = Vec::with_capacity(axes_dim.len());
    let mut sins = Vec::with_capacity(axes_dim.len());
    for (a, &dim) in axes_dim.iter().enumerate() {
        let half = dim / 2;
        let pos = ids.narrow(1, a, 1)?; // [N, 1]
        let omega = standard_inv_freq(dim, theta);
        let omega = Tensor::from_vec(omega, (1, half), device)?; // [1, half]
        let out = pos.broadcast_mul(&omega)?; // [N, half]
        coss.push(out.cos()?);
        sins.push(out.sin()?);
    }
    let cref: Vec<&Tensor> = coss.iter().collect();
    let sref: Vec<&Tensor> = sins.iter().collect();
    Ok((Tensor::cat(&cref, 1)?, Tensor::cat(&sref, 1)?))
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Shared media RoPE apply (SW-6128, backed by candle_quant_kernels::media_rope)
// ─────────────────────────────────────────────────────────────────────────────────────────────

fn canonical_table(t: &Tensor, spec: &RopeSpec) -> Result<Tensor> {
    match t.rank() {
        2 => t.unsqueeze(0),
        3 => Ok(t.clone()),
        4 if t.dim(spec.layout.head_axis())? == 1 => t.squeeze(spec.layout.head_axis()),
        _ => candle_core::bail!(
            "rope table {:?}: expected [S, W], [B, S, W] or a rank-4 table broadcast over heads",
            t.dims()
        ),
    }
}

fn rope_chain(x: &Tensor, cos: &Tensor, sin: &Tensor, spec: &RopeSpec) -> Result<Tensor> {
    let dt = x.dtype();
    let (_, _, _, d) = x.dims4()?;
    let rd = spec.rotary(d);
    if rd == 0 || !rd.is_multiple_of(2) || rd > d {
        candle_core::bail!("rope: rotary dim {rd} must be even and in 2..={d}");
    }
    let half = rd / 2;
    let math = match spec.math {
        RopeMath::F32 => DType::F32,
        RopeMath::Native => dt,
    };
    let table = |t: &Tensor| t.to_dtype(math)?.unsqueeze(spec.layout.head_axis());
    let (cos, sin) = (table(cos)?, table(sin)?);
    let w = cos.dim(3)?;
    if w != half && w != rd {
        candle_core::bail!("rope: table width {w} is neither rotary/2 ({half}) nor rotary ({rd})");
    }
    let xm = x.to_dtype(math)?;
    let (xr, pass) = if rd < d {
        (xm.narrow(3, 0, rd)?, Some(xm.narrow(3, rd, d - rd)?))
    } else {
        (xm, None)
    };
    let rotated = match spec.pairing {
        RopePairing::Interleaved => {
            let (b, a1, a2, _) = xr.dims4()?;
            let pairs = xr.contiguous()?.reshape((b, a1, a2, half, 2))?;
            let lane = |t: &Tensor, i: usize| -> Result<Tensor> {
                let (tb, ta1, ta2, _) = t.dims4()?;
                t.contiguous()?
                    .reshape((tb, ta1, ta2, half, 2))?
                    .narrow(4, i, 1)?
                    .squeeze(4)
            };
            let xe = pairs.narrow(4, 0, 1)?.squeeze(4)?;
            let xo = pairs.narrow(4, 1, 1)?.squeeze(4)?;
            let (ce, se, co, so) = if w == half {
                (cos.clone(), sin.clone(), cos, sin)
            } else {
                (
                    lane(&cos, 0)?,
                    lane(&sin, 0)?,
                    lane(&cos, 1)?,
                    lane(&sin, 1)?,
                )
            };
            let out_e = (xe.broadcast_mul(&ce)? - xo.broadcast_mul(&se)?)?;
            let out_o = (xe.broadcast_mul(&so)? + xo.broadcast_mul(&co)?)?;
            Tensor::stack(&[&out_e, &out_o], D::Minus1)?.reshape((b, a1, a2, rd))?
        }
        RopePairing::SplitHalf => {
            let x1 = xr.narrow(3, 0, half)?;
            let x2 = xr.narrow(3, half, half)?;
            let rot = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
            let (cf, sf) = if w == rd {
                (cos, sin)
            } else {
                (
                    Tensor::cat(&[&cos, &cos], 3)?,
                    Tensor::cat(&[&sin, &sin], 3)?,
                )
            };
            (xr.broadcast_mul(&cf)? + rot.broadcast_mul(&sf)?)?
        }
    };
    let out = match pass {
        Some(pass) => Tensor::cat(&[&rotated, &pass], 3)?,
        None => rotated,
    };
    out.to_dtype(dt)
}

fn rms_norm_chain(x: &Tensor, weight: &Tensor, eps: f64, math: RopeMath) -> Result<Tensor> {
    let dt = x.dtype();
    let composable = crate::op_mode::any_composable(&[x, weight]);
    let norm = |x: &Tensor, w: &Tensor| {
        if composable {
            candle_nn::ops::rms_norm_slow(x, w, eps as f32)
        } else {
            candle_nn::ops::rms_norm(x, w, eps as f32)
        }
    };
    match math {
        RopeMath::F32 => norm(
            &x.to_dtype(DType::F32)?.contiguous()?,
            &weight.to_dtype(DType::F32)?.contiguous()?,
        )?
        .to_dtype(dt),
        RopeMath::Native => norm(&x.contiguous()?, &weight.to_dtype(dt)?.contiguous()?),
    }
}

/// Reference op chain of [`apply_rope`] (always runs composable Candle ops; parity oracle).
pub fn apply_rope_reference(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    spec: &RopeSpec,
) -> Result<Tensor> {
    rope_chain(
        x,
        &canonical_table(cos, spec)?,
        &canonical_table(sin, spec)?,
        spec,
    )
}

/// Eager (composable reference) RoPE apply, matching `mlx_layers::rope::apply_rope_eager`.
#[inline]
pub fn apply_rope_eager(x: &Tensor, cos: &Tensor, sin: &Tensor, spec: &RopeSpec) -> Result<Tensor> {
    apply_rope_reference(x, cos, sin, spec)
}

/// Reference op chain of [`rms_norm_rope`]: `rope(rms_norm(x))`.
pub fn rms_norm_rope_reference(
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
    cos: &Tensor,
    sin: &Tensor,
    spec: &RopeSpec,
) -> Result<Tensor> {
    let normed = rms_norm_chain(x, weight, eps, spec.math)?;
    apply_rope_reference(&normed, cos, sin, spec)
}

#[cfg(feature = "cuda")]
fn rope_attempt(
    x: &Tensor,
    weight: Option<(&Tensor, f64)>,
    cos: &Tensor,
    sin: &Tensor,
    spec: &RopeSpec,
    in_place: bool,
) -> Result<Attempt<Tensor>> {
    use candle_quant_kernels::media_rope::{fused_rms_norm_rope, fused_rope};
    match weight {
        Some((w, eps)) => fused_rms_norm_rope(x, w, eps, cos, sin, spec, in_place),
        None => fused_rope(x, cos, sin, spec, in_place),
    }
}

#[cfg(not(feature = "cuda"))]
fn rope_attempt(
    _: &Tensor,
    _: Option<(&Tensor, f64)>,
    _: &Tensor,
    _: &Tensor,
    _: &RopeSpec,
    _: bool,
) -> Result<Attempt<Tensor>> {
    Ok(Attempt::Reference(
        candle_quant_kernels::fused_path::PathReason::CudaFeatureOff,
    ))
}

fn rope_dispatch(
    x: &Tensor,
    weight: Option<(&Tensor, f64)>,
    cos: &Tensor,
    sin: &Tensor,
    spec: &RopeSpec,
    in_place: bool,
) -> Result<Tensor> {
    let (cos, sin) = (canonical_table(cos, spec)?, canonical_table(sin, spec)?);
    if crate::op_mode::is_composable_mode() {
        return match weight {
            Some((w, eps)) => rope_chain(&rms_norm_chain(x, w, eps, spec.math)?, &cos, &sin, spec),
            None => rope_chain(x, &cos, &sin, spec),
        };
    }
    let path = if weight.is_some() {
        &RMS_NORM_ROPE_PATH
    } else {
        &ROPE_PATH
    };
    path.dispatch(
        || rope_attempt(x, weight, &cos, &sin, spec, in_place),
        || match weight {
            Some((w, eps)) => rope_chain(&rms_norm_chain(x, w, eps, spec.math)?, &cos, &sin, spec),
            None => rope_chain(x, &cos, &sin, spec),
        },
    )
}

/// Apply RoPE to `x` (rank 4 in `spec.layout`) using `candle_quant_kernels::media_rope` on CUDA
/// and [`apply_rope_reference`] elsewhere (counted on [`ROPE_PATH`]).
pub fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor, spec: &RopeSpec) -> Result<Tensor> {
    rope_dispatch(x, None, cos, sin, spec, false)
}

/// [`apply_rope`] that may write in place into `x`'s buffer on the CUDA fused path.
pub fn apply_rope_in_place(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    spec: &RopeSpec,
) -> Result<Tensor> {
    rope_dispatch(x, None, cos, sin, spec, true)
}

/// Per-head RMSNorm (`weight: [head_dim]`, `eps`) followed by [`apply_rope`], fused into one CUDA
/// launch on the fused path (counted on [`RMS_NORM_ROPE_PATH`]).
pub fn rms_norm_rope(
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
    cos: &Tensor,
    sin: &Tensor,
    spec: &RopeSpec,
) -> Result<Tensor> {
    rope_dispatch(x, Some((weight, eps)), cos, sin, spec, false)
}

/// [`rms_norm_rope`] with [`apply_rope_in_place`]'s in-place contract.
pub fn rms_norm_rope_in_place(
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
    cos: &Tensor,
    sin: &Tensor,
    spec: &RopeSpec,
) -> Result<Tensor> {
    rope_dispatch(x, Some((weight, eps)), cos, sin, spec, true)
}

/// 1-D RoPE entry point matching `mlx_layers::rope::apply_rope_1d` semantics, routing through
/// [`apply_rope`] (backed by `candle_quant_kernels::media_rope`) for `RestoreInput` / `Stream`
/// policies.
pub fn apply_rope_1d(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<usize>,
    dtype: RopeDtype,
) -> Result<Tensor> {
    if style == RopeStyle::None {
        return Ok(x.clone());
    }
    let pairing = match style {
        RopeStyle::None => unreachable!(),
        RopeStyle::AdjacentPair | RopeStyle::InterleavedFull => RopePairing::Interleaved,
        RopeStyle::RotateHalf | RopeStyle::HalvesPaired => RopePairing::SplitHalf,
    };
    let layout = match axes {
        RotationAxes::TokenMajor => RopeLayout::Bshd,
        RotationAxes::HeadMajor => RopeLayout::Bhsd,
    };
    let promoted_to_f32 =
        x.dtype() == DType::F32 || cos.dtype() == DType::F32 || sin.dtype() == DType::F32;
    let math = match dtype {
        RopeDtype::Stream => RopeMath::Native,
        RopeDtype::RestoreInput => RopeMath::F32,
        RopeDtype::Promoted => {
            if promoted_to_f32 {
                RopeMath::F32
            } else {
                RopeMath::Native
            }
        }
    };
    let mut spec = RopeSpec::new(pairing, layout).with_math(math);
    if let Some(rd) = rot_dims {
        if rd == 0 {
            return Ok(x.clone());
        }
        spec = spec.with_rotary_dim(rd);
    }
    if dtype == RopeDtype::Promoted && promoted_to_f32 && x.dtype() != DType::F32 {
        let xf = x.to_dtype(DType::F32)?;
        apply_rope(&xf, cos, sin, &spec)
    } else {
        apply_rope(x, cos, sin, &spec)
    }
}

/// How a complex `freqs_cis` table stores each pair's rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreqsCisLayout {
    /// `[.., W, 2]` — `(cos, sin)` per pair.
    Pairs,
    /// `[.., W, 2, 2]` — rotation matrix `[[cos, -sin], [sin, cos]]` per pair.
    Matrix,
}

/// Zero-copy `(cos, sin)` views of a complex `freqs_cis` table for [`apply_rope`].
pub fn freqs_cis_cos_sin(freqs_cis: &Tensor, layout: FreqsCisLayout) -> Result<(Tensor, Tensor)> {
    let dims = freqs_cis.dims();
    let n = dims.len();
    match layout {
        FreqsCisLayout::Matrix if n >= 3 && dims[n - 1] == 2 && dims[n - 2] == 2 => {
            let col = freqs_cis.narrow(n - 1, 0, 1)?.squeeze(n - 1)?;
            let cos = col.narrow(n - 2, 0, 1)?.squeeze(n - 2)?;
            let sin = col.narrow(n - 2, 1, 1)?.squeeze(n - 2)?;
            Ok((cos, sin))
        }
        FreqsCisLayout::Pairs if n >= 2 && dims[n - 1] == 2 => Ok((
            freqs_cis.narrow(n - 1, 0, 1)?.squeeze(n - 1)?,
            freqs_cis.narrow(n - 1, 1, 1)?.squeeze(n - 1)?,
        )),
        _ => candle_core::bail!("freqs_cis {dims:?} is not a {layout:?} table"),
    }
}

/// [`apply_rope`] over a complex `freqs_cis` table.
pub fn apply_rope_freqs_cis(
    x: &Tensor,
    freqs_cis: &Tensor,
    layout: FreqsCisLayout,
    spec: &RopeSpec,
) -> Result<Tensor> {
    let (cos, sin) = freqs_cis_cos_sin(freqs_cis, layout)?;
    apply_rope(x, &cos, &sin, spec)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// AxialRope3 / AxialRope, TextRope / Rotary, mrope_cos_sin, LlmRope
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Three-axis (frame / height / width) RoPE table builder shared by Qwen-Image and Lens DiTs.
#[derive(Clone, Debug)]
pub struct AxialRope3 {
    theta: f32,
    axes_dim: [usize; 3],
    half: usize,
}

/// Alias matching Layer Kit II naming across both backends.
pub type AxialRope = AxialRope3;

impl AxialRope3 {
    pub fn new(theta: f32, axes_dim: [usize; 3]) -> Self {
        Self {
            theta,
            axes_dim,
            half: axes_dim.iter().sum::<usize>() / 2,
        }
    }

    pub fn theta(&self) -> f32 {
        self.theta
    }

    pub fn axes_dim(&self) -> [usize; 3] {
        self.axes_dim
    }

    /// Concatenated inverse-frequency vector `[ω_frame, ω_h, ω_w]` (`Σ axes_dim / 2` wide).
    pub fn omega(&self) -> Vec<f32> {
        let mut all = Vec::with_capacity(self.half);
        for &dim in &self.axes_dim {
            for k in 0..dim / 2 {
                all.push(1.0f32 / self.theta.powf((2 * k) as f32 / dim as f32));
            }
        }
        all
    }

    /// Image-token `(cos, sin)` `[Σ lat_h_i·lat_w_i, Σ axes_dim / 2]` over `grids` in order.
    pub fn img_cos_sin_multi(
        &self,
        grids: &[(usize, usize)],
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let omega = self.omega();
        let (n_f, n_h) = (self.axes_dim[0] / 2, self.axes_dim[1] / 2);
        let total: usize = grids.iter().map(|(h, w)| h * w).sum();
        let mut cos = vec![0f32; total * self.half];
        let mut sin = vec![0f32; total * self.half];
        let mut off = 0usize;
        for (idx, &(lat_h, lat_w)) in grids.iter().enumerate() {
            let h_center = (lat_h - lat_h / 2) as i64;
            let w_center = (lat_w - lat_w / 2) as i64;
            for h in 0..lat_h {
                for w in 0..lat_w {
                    let row = off + h * lat_w + w;
                    let hp = h as i64 - h_center;
                    let wp = w as i64 - w_center;
                    for (j, &om) in omega.iter().enumerate() {
                        let pos = if j < n_f {
                            idx as i64
                        } else if j < n_f + n_h {
                            hp
                        } else {
                            wp
                        } as f32;
                        let a = pos * om;
                        cos[row * self.half + j] = a.cos();
                        sin[row * self.half + j] = a.sin();
                    }
                }
            }
            off += lat_h * lat_w;
        }
        Ok((
            Tensor::from_vec(cos, (total, self.half), device)?,
            Tensor::from_vec(sin, (total, self.half), device)?,
        ))
    }

    /// Text-token `(cos, sin)` `[txt_seq, Σ axes_dim / 2]` for `grids`.
    pub fn txt_cos_sin_multi(
        &self,
        txt_seq: usize,
        grids: &[(usize, usize)],
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let omega = self.omega();
        let txt_base = grids
            .iter()
            .map(|(h, w)| (h / 2).max(w / 2))
            .max()
            .unwrap_or(0) as i64;
        let mut cos = vec![0f32; txt_seq * self.half];
        let mut sin = vec![0f32; txt_seq * self.half];
        for t in 0..txt_seq {
            let pos = (txt_base + t as i64) as f32;
            for (j, &om) in omega.iter().enumerate() {
                let a = pos * om;
                cos[t * self.half + j] = a.cos();
                sin[t * self.half + j] = a.sin();
            }
        }
        Ok((
            Tensor::from_vec(cos, (txt_seq, self.half), device)?,
            Tensor::from_vec(sin, (txt_seq, self.half), device)?,
        ))
    }
}

/// HF half-split 1-D RoPE table (`[max_seq, head_dim/2]`, f32) for text encoders (Boogu, Krea,
/// Qwen3-VL grounding). Aliased as [`Rotary`] for `candle_gen::grounding` compatibility.
#[derive(Debug, Clone)]
pub struct TextRope {
    cos: Tensor,
    sin: Tensor,
}

/// Compatibility alias for `candle_gen::grounding::Rotary`.
pub type Rotary = TextRope;

impl TextRope {
    /// Build `cos`/`sin` tables `[max_seq, head_dim/2]` (f32) for sequential positions `0..max_seq`.
    pub fn new(head_dim: usize, theta: f32, max_seq: usize, device: &Device) -> Result<Self> {
        let inv_freq = standard_inv_freq(head_dim, theta);
        let n = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, n), device)?;
        let t = Tensor::arange(0u32, max_seq as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_seq, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            cos: freqs.cos()?,
            sin: freqs.sin()?,
        })
    }

    pub fn from_tables(cos: Tensor, sin: Tensor) -> Self {
        Self { cos, sin }
    }

    pub fn text(&self, seq: usize) -> Result<(Tensor, Tensor)> {
        Ok((self.cos.narrow(0, 0, seq)?, self.sin.narrow(0, 0, seq)?))
    }

    /// Return `(cos, sin)` `[1, seq, head_dim]` (doubled full width, matching MLX `TextRope::forward`).
    pub fn forward(&self, seq: usize) -> Result<(Tensor, Tensor)> {
        self.forward_offset(seq, 0)
    }

    /// Return `(cos, sin)` `[1, q_len, head_dim]` at positions `offset..offset+q_len`.
    pub fn forward_offset(&self, q_len: usize, offset: usize) -> Result<(Tensor, Tensor)> {
        let c = self.cos.narrow(0, offset, q_len)?;
        let s = self.sin.narrow(0, offset, q_len)?;
        Ok((
            Tensor::cat(&[&c, &c], 1)?.unsqueeze(0)?,
            Tensor::cat(&[&s, &s], 1)?.unsqueeze(0)?,
        ))
    }

    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            cos: self.cos.to_dtype(dtype)?,
            sin: self.sin.to_dtype(dtype)?,
        })
    }

    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            cos: self.cos.to_device(device)?,
            sin: self.sin.to_device(device)?,
        })
    }

    pub fn device(&self) -> &Device {
        self.cos.device()
    }

    pub fn max_seq(&self) -> Result<usize> {
        self.cos.dim(0)
    }

    pub fn apply(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        self.apply_at(q, k, 0)
    }

    pub fn apply_at(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let seq = q.dim(2)?;
        let cos = self.cos.narrow(0, offset, seq)?;
        let sin = self.sin.narrow(0, offset, seq)?;
        if crate::op_mode::any_composable(&[q, k, &cos, &sin]) {
            Ok((
                candle_nn::rotary_emb::rope_slow(&q.contiguous()?, &cos, &sin)?,
                candle_nn::rotary_emb::rope_slow(&k.contiguous()?, &cos, &sin)?,
            ))
        } else {
            Ok((
                candle_half_rope(&q.contiguous()?, &cos, &sin)?,
                candle_half_rope(&k.contiguous()?, &cos, &sin)?,
            ))
        }
    }
}

/// Build Qwen3-VL interleaved-MRoPE `(cos, sin)` `[s, head_dim/2]` (f32) tables.
pub fn mrope_cos_sin(
    head_dim: usize,
    mrope_section: [usize; 3],
    rope_theta: f32,
    pt: &[i64],
    ph: &[i64],
    pw: &[i64],
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let s = pt.len();
    let hd = head_dim;
    let half = hd / 2;
    let sec_h = mrope_section[1] * 3;
    let sec_w = mrope_section[2] * 3;
    let inv: Vec<f32> = (0..half)
        .map(|j| (rope_theta as f64).powf(-(2.0 * j as f64) / hd as f64) as f32)
        .collect();

    let mut freqs = vec![0f32; s * half];
    for (i, ((&t, &h), &w)) in pt.iter().zip(ph).zip(pw).enumerate() {
        for j in 0..half {
            let pos = if j < sec_h && j % 3 == 1 {
                h
            } else if j < sec_w && j % 3 == 2 {
                w
            } else {
                t
            };
            freqs[i * half + j] = pos as f32 * inv[j];
        }
    }
    let freqs = Tensor::from_vec(freqs, (s, half), device)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

/// Convert angle tensor into `(cos, sin)` scaled by `scale` and cast to `dtype`.
pub fn trig_tables(angles: &Tensor, scale: f32, dtype: DType) -> Result<(Tensor, Tensor)> {
    let mut cos = angles.cos()?;
    let mut sin = angles.sin()?;
    if scale != 1.0 {
        cos = cos.affine(scale as f64, 0.0)?;
        sin = sin.affine(scale as f64, 0.0)?;
    }
    Ok((cos.to_dtype(dtype)?, sin.to_dtype(dtype)?))
}

/// LLM rotary embedding schedule builder covering standard, partial, proportional (Gemma 4),
/// YaRN (DeepSeek), Llama-3 NTK-by-parts, and Qwen3.6 interleaved M-RoPE.
#[derive(Clone, Debug)]
pub struct LlmRope {
    inv_freq: Vec<f32>,
    attention_scale: f32,
    dim: usize,
    interleaved: bool,
}

impl LlmRope {
    pub fn with_training_frequency_storage(&self, dtype: DType) -> crate::Result<Self> {
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(crate::CandleError::Unsupported(
                "training RoPE frequency storage requires F32/F16/BF16".into(),
            ));
        }
        if dtype == DType::F32 {
            return Ok(self.clone());
        }
        let inv_freq =
            Tensor::from_vec(self.inv_freq.clone(), (self.inv_freq.len(),), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
        Ok(Self {
            inv_freq,
            dim: self.dim,
            attention_scale: self.attention_scale,
            interleaved: self.interleaved,
        })
    }

    pub fn standard(head_dim: i32, theta: f32) -> Self {
        let dim = head_dim as usize;
        Self {
            inv_freq: standard_inv_freq(dim, theta),
            dim,
            attention_scale: 1.0,
            interleaved: false,
        }
    }

    pub fn partial(rotary_dim: i32, theta: f32, interleaved: bool) -> Self {
        let dim = rotary_dim as usize;
        Self {
            inv_freq: standard_inv_freq(dim, theta),
            dim,
            attention_scale: 1.0,
            interleaved,
        }
    }

    pub fn proportional(
        head_dim: i32,
        theta: f32,
        partial_rotary_factor: f32,
        factor: f32,
    ) -> Self {
        let dim = head_dim.max(0) as usize;
        Self {
            inv_freq: proportional_inv_freq(dim, theta, partial_rotary_factor, factor),
            dim,
            attention_scale: 1.0,
            interleaved: false,
        }
    }

    pub fn yarn(
        rope_dim: i32,
        theta: f32,
        factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        original_context: f32,
    ) -> Self {
        let dim = rope_dim as usize;
        Self {
            inv_freq: yarn_inv_freq(dim, theta, factor, beta_fast, beta_slow, original_context),
            dim,
            attention_scale: 1.0,
            interleaved: true,
        }
    }

    pub fn llama3(
        head_dim: i32,
        theta: f32,
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_context: f32,
    ) -> Self {
        let dim = head_dim as usize;
        Self {
            inv_freq: ntk_inv_freq(
                dim,
                theta,
                factor,
                low_freq_factor,
                high_freq_factor,
                original_context,
            ),
            dim,
            attention_scale: 1.0,
            interleaved: false,
        }
    }

    #[doc(hidden)]
    pub fn scaled_neox(inv_freq: Vec<f32>, attention_scale: f32) -> Self {
        Self {
            dim: 2 * inv_freq.len(),
            inv_freq,
            attention_scale,
            interleaved: false,
        }
    }

    #[doc(hidden)]
    pub fn attention_scale(&self) -> f32 {
        self.attention_scale
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    pub fn interleaved(&self) -> bool {
        self.interleaved
    }

    pub fn cos_sin(
        &self,
        seq_len: i32,
        offset: i32,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let positions: Vec<i32> = (0..seq_len).map(|s| offset + s).collect();
        self.cos_sin_at(&positions, dtype, device)
    }

    pub fn cos_sin_at(
        &self,
        positions: &[i32],
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let n = positions.len();
        let mut emb = Vec::with_capacity(n * self.dim);
        for &pos in positions {
            if self.interleaved {
                for &f in &self.inv_freq {
                    emb.push(pos as f32 * f);
                    emb.push(pos as f32 * f);
                }
            } else {
                for &f in &self.inv_freq {
                    emb.push(pos as f32 * f);
                }
                for &f in &self.inv_freq {
                    emb.push(pos as f32 * f);
                }
            }
        }
        let emb = Tensor::from_vec(emb, (1, n, self.dim), device)?;
        trig_tables(&emb, self.attention_scale, dtype)
    }

    /// Chunked 3-D multimodal RoPE `(cos, sin)` tables (Qwen2.5-VL layout: contiguous sections
    /// `[t, h, w]` repeated across the two halves of `dim`).
    pub fn mrope_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: DType,
        device: &Device,
    ) -> crate::Result<(Tensor, Tensor)> {
        if self.interleaved {
            return Err(crate::CandleError::Unsupported(
                "mrope_cos_sin requires the NeoX (half-split) convention".into(),
            ));
        }
        let half = self.inv_freq.len();
        let sum: usize = sections.iter().sum();
        if sum != half {
            return Err(crate::CandleError::Msg(format!(
                "mrope sections {sections:?} sum to {sum}, expected dim/2 = {half}"
            )));
        }
        let l = position_ids[0].len();
        if position_ids.iter().any(|row| row.len() != l) {
            return Err(crate::CandleError::Msg(format!(
                "mrope position_ids rows must share one length, got {:?}",
                position_ids.map(<[i32]>::len)
            )));
        }
        let mut axis_of = Vec::with_capacity(half);
        for (axis, &width) in sections.iter().enumerate() {
            axis_of.extend(std::iter::repeat_n(axis, width));
        }
        let mut emb = Vec::with_capacity(l * self.dim);
        #[allow(clippy::needless_range_loop)]
        for p in 0..l {
            let freqs: Vec<f32> = (0..half)
                .map(|c| position_ids[axis_of[c]][p] as f32 * self.inv_freq[c])
                .collect();
            emb.extend_from_slice(&freqs);
            emb.extend_from_slice(&freqs);
        }
        let emb = Tensor::from_vec(emb, (1, l, self.dim), device)?;
        Ok(trig_tables(&emb, self.attention_scale, dtype)?)
    }

    pub fn mrope_interleaved_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: DType,
        device: &Device,
    ) -> crate::Result<(Tensor, Tensor)> {
        if self.interleaved {
            return Err(crate::CandleError::Unsupported(
                "mrope_interleaved_cos_sin requires the NeoX (half-split) convention".into(),
            ));
        }
        let half = self.inv_freq.len();
        let sum: usize = sections.iter().sum();
        if sum != half {
            return Err(crate::CandleError::Msg(format!(
                "mrope sections {sections:?} sum to {sum}, expected dim/2 = {half}"
            )));
        }
        let l = position_ids[0].len();
        if position_ids.iter().any(|row| row.len() != l) {
            return Err(crate::CandleError::Msg(format!(
                "mrope position_ids rows must share one length, got {:?}",
                position_ids.map(<[i32]>::len)
            )));
        }

        let mut axis_of = vec![0usize; half];
        for (axis, offset) in [(1usize, 1usize), (2usize, 2usize)] {
            let length = (sections[axis] * 3).min(half);
            let mut c = offset;
            while c < length {
                axis_of[c] = axis;
                c += 3;
            }
        }

        let mut emb = Vec::with_capacity(l * self.dim);
        #[allow(clippy::needless_range_loop)]
        for p in 0..l {
            let freqs: Vec<f32> = (0..half)
                .map(|c| position_ids[axis_of[c]][p] as f32 * self.inv_freq[c])
                .collect();
            emb.extend_from_slice(&freqs);
            emb.extend_from_slice(&freqs);
        }
        let emb = Tensor::from_vec(emb, (1, l, self.dim), device)?;
        Ok(trig_tables(&emb, self.attention_scale, dtype)?)
    }
}

/// Per-head RMSNorm (`weight: [head_dim]`) followed by [`apply_rope_llm`] (Qwen3 / Qwen3.5
/// decode QK-norm + RoPE, fused on CUDA via `candle_quant_kernels::fused_decode::rms_norm_rope`).
pub fn rms_norm_rope_llm(
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
    cos: &Tensor,
    sin: &Tensor,
    interleaved: bool,
) -> Result<Tensor> {
    if crate::op_mode::any_composable(&[x, weight, cos, sin]) {
        crate::fused::note_reference(crate::fused::REASON_COMPOSABLE);
        return apply_rope_llm(&rms_norm_reference(x, weight, eps)?, cos, sin, interleaved);
    }
    #[cfg(feature = "cuda")]
    if crate::fused::try_fused() {
        if let Some(out) = crate::fused::outcome(candle_quant_kernels::fused_decode::rms_norm_rope(
            x,
            weight,
            eps,
            cos,
            sin,
            interleaved,
        )) {
            return out.map_err(|e| candle_core::Error::Msg(e.to_string()));
        }
    }
    #[cfg(not(feature = "cuda"))]
    crate::fused::note_not_attempted();
    apply_rope_llm(&rms_norm_reference(x, weight, eps)?, cos, sin, interleaved)
}

/// Apply rotary embeddings to `[batch, seq, heads, head_dim]` using `[*, seq, rotary_dim]`
/// full-width `(cos, sin)` tables (LLM decoder convention).
pub fn apply_rope_llm(x: &Tensor, cos: &Tensor, sin: &Tensor, interleaved: bool) -> Result<Tensor> {
    let head_dim = x.dim(3)?;
    let rd = cos.dim(cos.rank() - 1)?;
    let cos = cos.unsqueeze(2)?;
    let sin = sin.unsqueeze(2)?;

    let x_rot = x.narrow(3, 0, rd)?;
    let rotated = if interleaved {
        let mut pair_shape = x_rot.dims().to_vec();
        let last = pair_shape.len() - 1;
        pair_shape[last] = rd / 2;
        pair_shape.push(2);
        let xr = x_rot.reshape(pair_shape)?;
        let ax = xr.rank() - 1;
        let even = xr.narrow(ax, 0, 1)?;
        let odd = xr.narrow(ax, 1, 1)?;
        let rot = Tensor::cat(&[&odd.neg()?, &even], ax)?.reshape(x_rot.shape())?;
        (x_rot.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?)?
    } else {
        let half = rd / 2;
        let x1 = x_rot.narrow(3, 0, half)?;
        let x2 = x_rot.narrow(3, half, half)?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
        (x_rot.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?)?
    };

    if rd < head_dim {
        let x_pass = x.narrow(3, rd, head_dim - rd)?;
        Tensor::cat(&[&rotated, &x_pass], 3)
    } else {
        Ok(rotated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_rope_1d_promoted_uses_native_when_all_bf16_and_f32_when_any_f32() {
        let dev = Device::Cpu;
        let x_bf16 = Tensor::ones((1, 2, 1, 4), DType::BF16, &dev).unwrap();
        let cos_bf16 = Tensor::ones((2, 2), DType::BF16, &dev).unwrap();
        let sin_bf16 = Tensor::zeros((2, 2), DType::BF16, &dev).unwrap();
        let out_native = apply_rope_1d(
            &x_bf16,
            &cos_bf16,
            &sin_bf16,
            RopeStyle::AdjacentPair,
            RotationAxes::TokenMajor,
            None,
            RopeDtype::Promoted,
        )
        .unwrap();
        assert_eq!(out_native.dtype(), DType::BF16);

        let sin_f32 = Tensor::zeros((2, 2), DType::F32, &dev).unwrap();
        let out_sin_f32 = apply_rope_1d(
            &x_bf16,
            &cos_bf16,
            &sin_f32,
            RopeStyle::AdjacentPair,
            RotationAxes::TokenMajor,
            None,
            RopeDtype::Promoted,
        )
        .unwrap();
        assert_eq!(out_sin_f32.dtype(), DType::F32);
    }
}
