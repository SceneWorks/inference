//! The pure arithmetic upstream runs on a RefMod latent, ported exactly.
//!
//! Every function mirrors a named upstream routine and is checked against
//! `testdata/test_vectors.json` (generated from the upstream formulas in float64). Upstream computes
//! in float32 and rounds **half to even** everywhere (`torch.round` / Python `round`); so does this.

use super::{RefModError, RefModLatentTensor};

/// `core._blur_latent`'s spatial downsample factor.
pub const BLUR_FACTOR: usize = 8;
/// `core.dedup_frame_indices`' relative-difference threshold.
pub const DEDUP_THRESHOLD: f32 = 0.02;

/// Tokens a `T x H x W` latent injects: `T · (H/2) · (W/2)` (`core:517-521`).
pub fn token_count(frames: usize, height: usize, width: usize) -> usize {
    frames.saturating_mul(height / 2).saturating_mul(width / 2)
}

/// PyTorch's adaptive-pool bin for output `i` of `n_out` over `n_in`: `[floor(i·n/o), ceil((i+1)·n/o))`.
fn adaptive_bin(i: usize, n_in: usize, n_out: usize) -> (usize, usize) {
    let start = (i * n_in) / n_out;
    let end = ((i + 1) * n_in).div_ceil(n_out);
    (start, end)
}

/// `F.adaptive_avg_pool3d` over a `[C, T, H, W]` buffer to `[C, out_t, out_h, out_w]`.
pub fn adaptive_avg_pool_3d(data: &[f32], shape: [usize; 4], out: [usize; 3]) -> Vec<f32> {
    let [c, t, h, w] = shape;
    let [ot, oh, ow] = out;
    let mut result = Vec::with_capacity(c * ot * oh * ow);
    for ci in 0..c {
        for i in 0..ot {
            let (t0, t1) = adaptive_bin(i, t, ot);
            for j in 0..oh {
                let (h0, h1) = adaptive_bin(j, h, oh);
                for k in 0..ow {
                    let (w0, w1) = adaptive_bin(k, w, ow);
                    let mut sum = 0.0f64;
                    for a in t0..t1 {
                        for b in h0..h1 {
                            let row = ((ci * t + a) * h + b) * w;
                            for d in w0..w1 {
                                sum += f64::from(data[row + d]);
                            }
                        }
                    }
                    let n = ((t1 - t0) * (h1 - h0) * (w1 - w0)) as f64;
                    result.push((sum / n) as f32);
                }
            }
        }
    }
    result
}

/// One axis of `F.interpolate(..., align_corners=False)`: `(i0, i1, w0, w1)` per output.
fn linear_taps(n_in: usize, n_out: usize) -> Vec<(usize, usize, f64, f64)> {
    let scale = n_in as f64 / n_out as f64;
    (0..n_out)
        .map(|d| {
            let src = (scale * (d as f64 + 0.5) - 0.5).max(0.0);
            let i0 = (src.floor() as usize).min(n_in - 1);
            let i1 = if i0 < n_in - 1 { i0 + 1 } else { i0 };
            let l1 = src - i0 as f64;
            (i0, i1, 1.0 - l1, l1)
        })
        .collect()
}

/// `F.interpolate(mode="trilinear", align_corners=False)` of a `[C, T, H, W]` buffer.
pub fn trilinear_resize(data: &[f32], shape: [usize; 4], out: [usize; 3]) -> Vec<f32> {
    let [c, t, h, w] = shape;
    let [ot, oh, ow] = out;
    let (tt, th, tw) = (linear_taps(t, ot), linear_taps(h, oh), linear_taps(w, ow));
    let at =
        |ci: usize, a: usize, b: usize, d: usize| f64::from(data[((ci * t + a) * h + b) * w + d]);
    let mut result = Vec::with_capacity(c * ot * oh * ow);
    for ci in 0..c {
        for &(a0, a1, la0, la1) in &tt {
            for &(b0, b1, lb0, lb1) in &th {
                for &(d0, d1, ld0, ld1) in &tw {
                    let mut v = 0.0f64;
                    for (ai, wa) in [(a0, la0), (a1, la1)] {
                        for (bi, wb) in [(b0, lb0), (b1, lb1)] {
                            for (di, wd) in [(d0, ld0), (d1, ld1)] {
                                v += wa * wb * wd * at(ci, ai, bi, di);
                            }
                        }
                    }
                    result.push(v as f32);
                }
            }
        }
    }
    result
}

/// `core._blur_latent`: average-pool each frame to `max(1, H//8) x max(1, W//8)` and upsample back
/// (time untouched), the target a fractional strength mixes toward.
pub fn blur_latent(data: &[f32], shape: [usize; 4]) -> Vec<f32> {
    let [_, t, h, w] = shape;
    let (sh, sw) = ((h / BLUR_FACTOR).max(1), (w / BLUR_FACTOR).max(1));
    let pooled = adaptive_avg_pool_3d(data, shape, [t, sh, sw]);
    trilinear_resize(&pooled, [shape[0], t, sh, sw], [t, h, w])
}

/// The latent a RefMod contributes at request `strength` — upstream `H3RefMod.ref_block(strength,
/// curve=None)` (`core:525-566`):
///
/// * `strength == 0` → `None`: the block is dropped and injects no tokens.
/// * `strength == 1` → the stored latent, bit-identical.
/// * `0 < strength < 1` → `strength · z + (1 − strength) · blur(z)`, for image **and** video RefMods.
///
/// A video RefMod blends too, even though upstream's Apply node with its flat curve leaves it
/// unchanged — see the flat-curve port decision in [`super::compose`], whose resolver
/// ([`super::resolve_composition`]) is what a render uses; this is the curve-less uniform case.
/// Arithmetic is f32 (upstream ran in the stored f16; ports may compute in f32, SPEC §3.3).
pub fn apply_strength(
    latent: &RefModLatentTensor,
    strength: f32,
) -> Result<Option<RefModLatentTensor>, RefModError> {
    super::validate_strength(strength)?;
    if strength == 0.0 {
        return Ok(None);
    }
    if strength == 1.0 {
        return Ok(Some(latent.clone()));
    }
    let blurred = blur_latent(latent.data(), latent.shape());
    let keep = 1.0 - strength;
    let mixed: Vec<f32> = latent
        .data()
        .iter()
        .zip(&blurred)
        .map(|(&z, &b)| strength * z + keep * b)
        .collect();
    RefModLatentTensor::new(latent.shape(), mixed, latent.source_dtype()).map(Some)
}

/// `core.dedup_frame_indices`: keep frame 0, then every frame whose mean-abs difference from the
/// **last kept** frame, relative to their mean magnitudes, is at least `threshold`.
pub fn dedup_frame_indices(data: &[f32], shape: [usize; 4], threshold: f32) -> Vec<usize> {
    dedup_repeated(data, shape, 1, threshold)
}

/// [`dedup_frame_indices`] over the stack repeated `multiplier` times along time — indices are into
/// that virtual `T · multiplier` stack, and frame `i` is stored frame `i % T`; nothing is copied.
fn dedup_repeated(
    data: &[f32],
    shape: [usize; 4],
    multiplier: usize,
    threshold: f32,
) -> Vec<usize> {
    let [c, t, h, w] = shape;
    let total = t * multiplier;
    if total <= 1 {
        return (0..total).collect();
    }
    let plane = h * w;
    let frame = |vi: usize| -> Vec<f32> {
        let ti = vi % t;
        let mut v = Vec::with_capacity(c * plane);
        for ci in 0..c {
            let start = (ci * t + ti) * plane;
            v.extend_from_slice(&data[start..start + plane]);
        }
        v
    };
    let mean_abs =
        |v: &[f32]| (v.iter().map(|x| f64::from(x.abs())).sum::<f64>() / v.len() as f64) as f32;
    let mut kept = vec![0];
    let mut prev = frame(0);
    for i in 1..total {
        let cur = frame(i);
        let denom = (mean_abs(&cur) + mean_abs(&prev)) / 2.0 + 1e-6;
        let diff = (cur
            .iter()
            .zip(&prev)
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum::<f64>()
            / cur.len() as f64) as f32
            / denom;
        if diff >= threshold {
            kept.push(i);
            prev = cur;
        }
    }
    kept
}

/// `torch.linspace(start, end, steps)` on CPU in float32 — the two-sided kernel (the first half
/// counts up from `start`, the second down from `end`).
pub fn linspace_f32(start: f32, end: f32, steps: usize) -> Vec<f32> {
    match steps {
        0 => Vec::new(),
        1 => vec![start],
        _ => {
            let step = (end - start) / (steps - 1) as f32;
            let half = steps / 2;
            (0..steps)
                .map(|i| {
                    if i < half {
                        start + step * i as f32
                    } else {
                        end - step * (steps - i - 1) as f32
                    }
                })
                .collect()
        }
    }
}

/// `core.fit_token_budget`, as the kept frame **indices**: unchanged when under `budget`; else drop
/// near-duplicates ([`dedup_frame_indices`]); if still over, keep
/// `round_half_even(linspace(0, T-1, max(1, budget // per_frame)))`. Spatial dims are never touched,
/// and a single frame over budget is kept (upstream only warns).
pub fn fit_token_budget_indices(data: &[f32], shape: [usize; 4], budget: usize) -> Vec<usize> {
    fit_token_budget_indices_with(data, shape, budget, DEDUP_THRESHOLD)
}

/// [`fit_token_budget_indices`] with an explicit near-duplicate `threshold` (the recipe's
/// `dedupThreshold`; `0` keeps every frame before the even resample).
pub fn fit_token_budget_indices_with(
    data: &[f32],
    shape: [usize; 4],
    budget: usize,
    threshold: f32,
) -> Vec<usize> {
    fit_token_budget_indices_repeated(data, shape, 1, budget, threshold)
}

/// [`fit_token_budget_indices_with`] over the stack repeated `multiplier` times along time
/// (upstream's `latent.repeat(1, 1, multiplier, 1, 1)` before the fit), without materializing the
/// repeat: the returned indices are into the virtual `T · multiplier` stack, whose frame `i` is
/// stored frame `i % T`.
pub fn fit_token_budget_indices_repeated(
    data: &[f32],
    shape: [usize; 4],
    multiplier: usize,
    budget: usize,
    threshold: f32,
) -> Vec<usize> {
    let [_, t, h, w] = shape;
    let t = t * multiplier.max(1);
    let per_frame = (h / 2) * (w / 2);
    if per_frame.saturating_mul(t) <= budget {
        return (0..t).collect();
    }
    let mut idx = dedup_repeated(data, shape, multiplier.max(1), threshold);
    let kept_t = idx.len();
    if per_frame.saturating_mul(kept_t) > budget {
        let fit_t = (budget / per_frame.max(1)).max(1);
        if fit_t < kept_t {
            idx = linspace_indices(kept_t, fit_t)
                .into_iter()
                .map(|i| idx[i])
                .collect();
        }
    }
    idx
}

/// `torch.linspace(0, n - 1, k).round().long()` — `k` indices spread evenly over `0..n` (float32
/// linspace, rounded half to even), the frame sampler upstream uses for budget fits and `encode`-mode
/// video frames.
pub fn linspace_indices(n: usize, k: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    linspace_f32(0.0, (n - 1) as f32, k)
        .into_iter()
        .map(|v| (v.round_ties_even() as usize).min(n - 1))
        .collect()
}

/// `nodes._resize_ref`'s target `(w, h)`: downscale only, to `short_edge` on the short side, each
/// side rounded half-to-even onto 32 with a floor of 32.
pub fn resize_target_short_edge(width: u32, height: u32, short_edge: u32) -> (u32, u32) {
    let (w, h) = (f64::from(width), f64::from(height));
    let scale = (f64::from(short_edge) / w.min(h)).min(1.0);
    let side = |x: f64| ((x * scale / 32.0).round_ties_even() as u32 * 32).max(32);
    (side(w), side(h))
}

/// `nodes._ensure_min_size(floor=320)`'s target `(w, h)`: upscale only, so the short side reaches
/// `floor`, each side rounded half-to-even onto 32 and floored at `floor`.
pub fn ensure_min_size(width: u32, height: u32, floor: u32) -> (u32, u32) {
    if width >= floor && height >= floor {
        return (width, height);
    }
    let (w, h) = (f64::from(width), f64::from(height));
    let scale = f64::from(floor) / w.min(h);
    let side = |x: f64| ((x * scale / 32.0).round_ties_even() as u32 * 32).max(floor);
    (side(w), side(h))
}

/// `core.aspect_grid`: the even training-mode pool grid `(h, w)` that follows `aspect = h0 / w0`
/// (source 0's pixel aspect) with `max(pool_h, pool_w)` on the long side; each side rounded half to
/// even onto 2 with a floor of 2.
pub fn aspect_grid(pool_h: u32, pool_w: u32, aspect: f64) -> (usize, usize) {
    let long = f64::from(pool_h.max(pool_w));
    let (h, w) = if aspect >= 1.0 {
        (long, long / aspect)
    } else {
        (long * aspect, long)
    };
    let even = |x: f64| ((x / 2.0).round_ties_even() as usize * 2).max(2);
    (even(h), even(w))
}

/// `nodes._snap_to_causal_grid`: the largest `4k + 1` frame count not above `n` (`1` for `n <= 1`).
pub fn snap_causal_4k1(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        ((n - 1) / 4) * 4 + 1
    }
}

/// ComfyUI core H3 reference node's trim: the largest `17k + 5` frame count not above `n`, or `None`
/// when `n < 5`.
pub fn snap_clip_17k5(n: usize) -> Option<usize> {
    (n >= 5).then(|| ((n - 5) / 17) * 17 + 5)
}

/// `core.pool_latent` before its dtype cast: `adaptive_avg_pool3d` of a `[C, T, H, W]` latent to
/// `[C, out_t, out_h, out_w]` (returned unchanged when already that shape). Refuses an odd grid as
/// upstream does.
pub fn pool_latent(
    data: &[f32],
    shape: [usize; 4],
    out: [usize; 3],
) -> Result<Vec<f32>, RefModError> {
    let [_, t, h, w] = shape;
    if [t, h, w] == out {
        return Ok(data.to_vec());
    }
    for (axis, v) in [("pool H", out[1]), ("pool W", out[2])] {
        if v == 0 || !v.is_multiple_of(2) {
            return Err(RefModError::BadAxis { axis, value: v });
        }
    }
    if out[0] == 0 {
        return Err(RefModError::BadAxis {
            axis: "pool T",
            value: 0,
        });
    }
    Ok(adaptive_avg_pool_3d(data, shape, out))
}

/// `nodes._resize_mask` then `_mask_latent`'s pooling: a single-frame `[h, w]` mask (values clamped
/// to `0..=1`) bilinearly resized (`align_corners=False`, no antialias — ComfyUI
/// `common_upscale(..., "bilinear", "disabled")`) to the source's final `pixel` size, then
/// `adaptive_avg_pool2d`'d onto the `latent` `(H, W)` grid and clamped. Row-major `H x W`.
pub fn mask_to_latent_grid(
    mask: &[f32],
    mask_hw: (usize, usize),
    pixel_hw: (usize, usize),
    latent_hw: (usize, usize),
) -> Vec<f32> {
    let clamped: Vec<f32> = mask.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let resized = trilinear_resize(
        &clamped,
        [1, 1, mask_hw.0, mask_hw.1],
        [1, pixel_hw.0, pixel_hw.1],
    );
    let resized: Vec<f32> = resized.into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
    adaptive_avg_pool_3d(
        &resized,
        [1, 1, pixel_hw.0, pixel_hw.1],
        [1, latent_hw.0, latent_hw.1],
    )
    .into_iter()
    .map(|v| v.clamp(0.0, 1.0))
    .collect()
}

/// `nodes._mask_latent`'s blend: per latent cell, `weight = r + (1 − r)·mask` and
/// `z' = weight·z + (1 − weight)·blur(z)` (the factor-8 [`blur_latent`]), the mask broadcast over
/// every channel and frame. `mask` is the `H x W` grid from [`mask_to_latent_grid`].
pub fn mask_latent(data: &[f32], shape: [usize; 4], mask: &[f32], retention: f32) -> Vec<f32> {
    let [c, t, h, w] = shape;
    let plane = h * w;
    debug_assert_eq!(mask.len(), plane);
    let blurred = blur_latent(data, shape);
    let mut out = Vec::with_capacity(data.len());
    for ci in 0..c {
        for ti in 0..t {
            let base = (ci * t + ti) * plane;
            for (k, &m) in mask.iter().enumerate() {
                let weight = retention + (1.0 - retention) * m;
                out.push(weight * data[base + k] + (1.0 - weight) * blurred[base + k]);
            }
        }
    }
    out
}

/// One axis of the trilinear operator as its symmetric tridiagonal Gram matrix `UᵀU` (every
/// output reads two **adjacent** inputs, so nothing lies off the first diagonals).
struct AxisGram {
    taps: Vec<(usize, usize, f64, f64)>,
    diag: Vec<f64>,
    off: Vec<f64>,
}

impl AxisGram {
    fn new(n_small: usize, n_full: usize) -> Self {
        let taps = linear_taps(n_small, n_full);
        let mut diag = vec![0.0; n_small];
        let mut off = vec![0.0; n_small.saturating_sub(1)];
        for &(i0, i1, w0, w1) in &taps {
            if i0 == i1 {
                diag[i0] += (w0 + w1) * (w0 + w1);
            } else {
                diag[i0] += w0 * w0;
                diag[i1] += w1 * w1;
                off[i0] += w0 * w1;
            }
        }
        Self { taps, diag, off }
    }
}

/// Apply a per-axis linear map along `axis` (1 = T, 2 = H, 3 = W) of a `[C, T, H, W]` buffer.
fn along_axis(
    data: &[f64],
    shape: [usize; 4],
    axis: usize,
    out_len: usize,
    f: &dyn Fn(&[f64], &mut [f64]),
) -> (Vec<f64>, [usize; 4]) {
    let n = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out_shape = shape;
    out_shape[axis] = out_len;
    let mut out = vec![0.0; outer * out_len * inner];
    let mut line = vec![0.0; n];
    let mut res = vec![0.0; out_len];
    for o in 0..outer {
        for i in 0..inner {
            for (k, v) in line.iter_mut().enumerate() {
                *v = data[(o * n + k) * inner + i];
            }
            res.iter_mut().for_each(|r| *r = 0.0);
            f(&line, &mut res);
            for (k, &v) in res.iter().enumerate() {
                out[(o * out_len + k) * inner + i] = v;
            }
        }
    }
    (out, out_shape)
}

/// `core.optimize_latent` (`core:179-223`): refine the pooled latent `small` (`[C, t, h, w]`) so its
/// trilinear upsample (`align_corners=False`) to `full`'s shape matches `full` in mean squared error,
/// with Adam (`β = (0.9, 0.999)`, `ε = 1e-8`, no weight decay — torch's defaults) at `lr` for
/// `steps` steps. Model-free: nothing but the small latent is optimised and no network runs.
///
/// The loss `mean((U·p − z)²)` has gradient `(2/N)(UᵀU·p − Uᵀz)`; `Uᵀz` is computed once and `UᵀU` is
/// a Kronecker product of three tridiagonal axis Grams, so each step costs a few passes over the
/// small latent instead of an upsample of the full one. The gradient is formed in `f64`; the Adam
/// state and parameter are `f32`, as torch keeps them. `cancel` is checked before every step.
pub fn refine_latent(
    small: &[f32],
    small_shape: [usize; 4],
    full: &[f32],
    full_shape: [usize; 4],
    steps: u32,
    lr: f64,
    cancel: &crate::runtime::CancelFlag,
) -> crate::Result<Vec<f32>> {
    refine_latent_observed(
        small,
        small_shape,
        full,
        full_shape,
        steps,
        lr,
        cancel,
        &mut || {},
    )
}

/// [`refine_latent`] calling `on_step` after every finished Adam step (SW-6062: the extraction
/// pipeline reports refinement progress through it).
#[allow(clippy::too_many_arguments)]
pub fn refine_latent_observed(
    small: &[f32],
    small_shape: [usize; 4],
    full: &[f32],
    full_shape: [usize; 4],
    steps: u32,
    lr: f64,
    cancel: &crate::runtime::CancelFlag,
    on_step: &mut dyn FnMut(),
) -> crate::Result<Vec<f32>> {
    let [c, t, h, w] = small_shape;
    let [fc, ft, fh, fw] = full_shape;
    if c != fc || small.len() != c * t * h * w || full.len() != fc * ft * fh * fw {
        return Err(crate::Error::Msg(format!(
            "refmod refine: pooled latent {small_shape:?} and target {full_shape:?} do not pair"
        )));
    }
    if steps == 0 {
        return Ok(small.to_vec());
    }
    let grams = [
        AxisGram::new(t, ft),
        AxisGram::new(h, fh),
        AxisGram::new(w, fw),
    ];
    // b = Uᵀ z, reducing W, then H, then T.
    let mut b: Vec<f64> = full.iter().map(|&v| f64::from(v)).collect();
    let mut b_shape = full_shape;
    for axis in [3, 2, 1] {
        let g = &grams[axis - 1];
        let (next, s) = along_axis(&b, b_shape, axis, small_shape[axis], &|x, out| {
            for (d, &(i0, i1, w0, w1)) in g.taps.iter().enumerate() {
                out[i0] += w0 * x[d];
                out[i1] += w1 * x[d];
            }
        });
        b = next;
        b_shape = s;
    }
    let scale = 2.0 / (fc * ft * fh * fw) as f64;
    // torch's Adam keeps β, ε and lr as Python floats (f64): the bias corrections and step size
    // are f64 scalars, applied to the f32 state as f32 multipliers.
    const BETA1: f64 = 0.9;
    const BETA2: f64 = 0.999;
    const EPS: f64 = 1e-8;
    let (one_minus_b1, b2, one_minus_b2, eps) = (
        (1.0 - BETA1) as f32,
        BETA2 as f32,
        (1.0 - BETA2) as f32,
        EPS as f32,
    );
    let mut p = small.to_vec();
    let mut m = vec![0f32; p.len()];
    let mut v = vec![0f32; p.len()];
    for step in 1..=steps {
        if cancel.is_cancelled() {
            return Err(crate::Error::Canceled);
        }
        // G p = (G_t ⊗ G_h ⊗ G_w) p, one tridiagonal axis at a time.
        let mut gp: Vec<f64> = p.iter().map(|&x| f64::from(x)).collect();
        for axis in [3, 2, 1] {
            let g = &grams[axis - 1];
            let n = small_shape[axis];
            let (next, _) = along_axis(&gp, small_shape, axis, n, &|x, out| {
                for k in 0..n {
                    let mut acc = g.diag[k] * x[k];
                    if k > 0 {
                        acc += g.off[k - 1] * x[k - 1];
                    }
                    if k + 1 < n {
                        acc += g.off[k] * x[k + 1];
                    }
                    out[k] = acc;
                }
            });
            gp = next;
        }
        let bc1 = 1.0 - BETA1.powi(step as i32);
        let bc2 = 1.0 - BETA2.powi(step as i32);
        let step_size = (lr / bc1) as f32;
        let bc2_sqrt = bc2.sqrt() as f32;
        for i in 0..p.len() {
            let g = (scale * (gp[i] - b[i])) as f32;
            m[i] += one_minus_b1 * (g - m[i]);
            v[i] = v[i] * b2 + one_minus_b2 * g * g;
            let denom = v[i].sqrt() / bc2_sqrt + eps;
            p[i] -= step_size * (m[i] / denom);
        }
        on_step();
    }
    Ok(p)
}
