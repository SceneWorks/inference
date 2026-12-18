//! 3D rotary position embedding (`Kandinsky5RoPE3D`) table builder.

use gen_core::{Error, Result};

use crate::constants::MODEL_ID;

/// Build F32 `(cos, sin)` tables matching Diffusers `Kandinsky5RoPE3D` for a 3D token grid of
/// shape `[t_len, h_len, w_len]`.
///
/// Output layout:
/// - Both `cos` and `sin` have length `t_len * h_len * w_len * (sum(axes_dims) / 2)`, stored
///   row-major as `[t_len * h_len * w_len, half_dim]` where `token_idx = (t * h_len + h) * w_len + w`
///   (matching `fractal_flatten(..., block_mask=False)`).
/// - Within each token's `half_dim` vector, the three axes are concatenated in `(T, H, W)` order
///   with per-axis frequencies `exp(-ln(max_period) * k / half_axis_dim)` divided by
///   `scale_factor[axis]`.
/// - `Kandinsky5AttnProcessor` applies these as interleaved 2×2 rotations on consecutive head
///   dimension pairs `(x[2k], x[2k+1])`:
///   `y[2k]   = cos[k] * x[2k] - sin[k] * x[2k+1]`
///   `y[2k+1] = sin[k] * x[2k] + cos[k] * x[2k+1]`.
pub fn build_rope_3d_cos_sin(
    t_len: usize,
    h_len: usize,
    w_len: usize,
    axes_dims: [usize; 3],
    scale_factor: [f32; 3],
    max_period: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if !(max_period.is_finite() && max_period > 0.0) {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: RoPE max_period must be positive and finite, got {max_period}"
        )));
    }
    for (axis, &dim) in axes_dims.iter().enumerate() {
        if dim == 0 || !dim.is_multiple_of(2) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: RoPE axes_dims[{axis}] must be a positive even integer, got {dim}"
            )));
        }
    }
    for (axis, &sf) in scale_factor.iter().enumerate() {
        if !(sf.is_finite() && sf > 0.0) {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: RoPE scale_factor[{axis}] must be positive and finite, got {sf}"
            )));
        }
    }

    let half_t = axes_dims[0] / 2;
    let half_h = axes_dims[1] / 2;
    let half_w = axes_dims[2] / 2;
    let half_total = half_t + half_h + half_w;

    let tokens = t_len
        .checked_mul(h_len)
        .and_then(|v| v.checked_mul(w_len))
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: RoPE token count overflow")))?;
    let total = tokens
        .checked_mul(half_total)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: RoPE table size overflow")))?;

    let neg_log_period = -((max_period as f64).ln() as f32);
    let build_axis = |len: usize, half_dim: usize, sf: f32| -> (Vec<f32>, Vec<f32>) {
        let freqs: Vec<f32> = (0..half_dim)
            .map(|k| (neg_log_period * (k as f32) / (half_dim as f32)).exp())
            .collect();
        let mut cos_axis = Vec::with_capacity(len * half_dim);
        let mut sin_axis = Vec::with_capacity(len * half_dim);
        for pos in 0..len {
            let p = pos as f32;
            for &f in &freqs {
                let arg = (p * f) / sf;
                cos_axis.push(arg.cos());
                sin_axis.push(arg.sin());
            }
        }
        (cos_axis, sin_axis)
    };

    let (cos_t, sin_t) = build_axis(t_len, half_t, scale_factor[0]);
    let (cos_h, sin_h) = build_axis(h_len, half_h, scale_factor[1]);
    let (cos_w, sin_w) = build_axis(w_len, half_w, scale_factor[2]);

    let mut cos_out = Vec::with_capacity(total);
    let mut sin_out = Vec::with_capacity(total);
    for t in 0..t_len {
        let ct = &cos_t[t * half_t..(t + 1) * half_t];
        let st = &sin_t[t * half_t..(t + 1) * half_t];
        for h in 0..h_len {
            let ch = &cos_h[h * half_h..(h + 1) * half_h];
            let sh = &sin_h[h * half_h..(h + 1) * half_h];
            for w in 0..w_len {
                let cw = &cos_w[w * half_w..(w + 1) * half_w];
                let sw = &sin_w[w * half_w..(w + 1) * half_w];
                cos_out.extend_from_slice(ct);
                cos_out.extend_from_slice(ch);
                cos_out.extend_from_slice(cw);
                sin_out.extend_from_slice(st);
                sin_out.extend_from_slice(sh);
                sin_out.extend_from_slice(sw);
            }
        }
    }

    Ok((cos_out, sin_out))
}
