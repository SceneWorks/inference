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
/// **Port decision (stated, not parity with the Apply node's default curve).** Upstream's Apply node
/// always passes a curve, and its flat `constant/linear/1.0` curve makes a *video* RefMod ignore a
/// fractional strength (SPEC §9.1). SceneWorks exposes no curve, so this follows upstream's
/// curve-less `ref_block` branch, which blends every kind: a strength control either works or is
/// refused, never silently inert. Arithmetic is f32 (upstream ran in the stored f16; ports may
/// compute in f32, SPEC §3.3).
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
    let [c, t, h, w] = shape;
    if t <= 1 {
        return (0..t).collect();
    }
    let plane = h * w;
    let frame = |ti: usize| -> Vec<f32> {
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
    for i in 1..t {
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
    let [_, t, h, w] = shape;
    let per_frame = (h / 2) * (w / 2);
    if per_frame.saturating_mul(t) <= budget {
        return (0..t).collect();
    }
    let mut idx = dedup_frame_indices(data, shape, DEDUP_THRESHOLD);
    let kept_t = idx.len();
    if per_frame.saturating_mul(kept_t) > budget {
        let fit_t = (budget / per_frame.max(1)).max(1);
        if fit_t < kept_t {
            idx = linspace_f32(0.0, (kept_t - 1) as f32, fit_t)
                .into_iter()
                .map(|v| idx[(v.round_ties_even() as usize).min(kept_t - 1)])
                .collect();
        }
    }
    idx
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
