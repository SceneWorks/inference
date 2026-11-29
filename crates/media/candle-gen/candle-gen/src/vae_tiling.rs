//! Shared **budgeted video-VAE tiling machinery** (sc-9006 / F-026) — the single home for the
//! tile/narrow/blend/slice-accumulate/normalize DRIVER and the VRAM-budget selector that were copied
//! byte-near-identically between `candle-gen-wan`'s z48 vae22 decode and `candle-gen-ltx`'s LTX
//! decode (and echoed in `candle-gen-seedvr2`).
//!
//! The tile **geometry** already lives in the pure [`gen_core::tiling`] module ([`budgeted_plan`],
//! [`TilePlan`], `AxisTile`, [`VaeTiling`]) and is shared verbatim by every backend. What was still
//! duplicated is the candle-side *execution* of a plan:
//!
//!  - [`decode_tiled`] — split a latent into the plan's overlapping tiles, decode each through a
//!    caller-supplied closure, trapezoidally blend the results into full output slices, and normalize
//!    by the summed blend weight. ~80 lines, identical in both.
//!  - [`safe_budget_gib`] — the `<PREFIX>_VAE_BUDGET_GIB` env override → `nvidia-smi` total × safe-frac
//!    → default-fallback resolver (0.85 safe-frac, 16 GiB default in both).
//!  - [`plan_tiling`] — feed a per-VAE candidate grid + cost model to [`budgeted_plan`] and map the
//!    [`TilingBudgetError`] into a human-readable, catchable [`candle_core::Error`].
//!
//! **What stays per-VAE** (this module parameterizes, never merges, these):
//!  - the [`VaeTiling`] variant (WAN22 ×16 spatial / ×4 causal temporal vs LTX ×32 / ×8 causal);
//!  - the decode closure (each VAE's own decoder graph);
//!  - the candidate grid ([`TileCandidates`]) — notably wan carries **no temporal candidates** (its
//!    `decode` already streams one latent frame at a time, so only the spatial axes are ever tiled),
//!    whereas ltx carries a full spatial + temporal grid;
//!  - the cost model closure (wan's streaming `ACCUM·out_vox + FRAME·frame_px` vs ltx's
//!    `FIXED + ACCUM·out_vox + TILE·tile_vox`) and its calibrated constants;
//!  - the env-var name / label used in budget resolution + error strings.
//!
//! The driver's tiling **decisions and numerics are unchanged** from the two hand-copied bodies: same
//! narrow offsets, same trapezoidal outer-product blend, same `maximum(1e-8)` normalize — so decoded
//! output is byte-identical for a given plan + decode closure.
//!
//! **sc-18320 note — the separable blend fold is MLX-only for now.** `mlx-gen`'s tiled decode
//! re-associated its accumulation by axis and factorized the blend normalizer into per-axis 1-D
//! vectors because its `pad`-to-full placement materialized a full-output-sized transient per tile.
//! This driver never had that blow-up: its `slice_assign` accumulators update only each tile's
//! destination slice, so the sole full-size buffers are the `output` and `weights` accumulators
//! themselves. Retiring the full-size `weights` buffer here (the remaining, smaller win) is left to
//! the backend-convergence epic (sc-19048's mandate).

use candle_core::{DType, Error, Result, Tensor};
use gen_core::CancelFlag;

#[cfg(test)]
use gen_core::tiling::TemporalOverlapPolicy;
use gen_core::tiling::{
    budgeted_plan, TileCandidates, TilePlan, TilingBudgetError, TilingConfig, VaeTiling,
};

/// Execute a budgeted tile `plan` for a 5-D video latent `[B, C, F, H, W]`: for each tile in the
/// plan, `narrow` the latent, decode it via `decode_fn`, trapezoidally blend, and pad-and-accumulate
/// into the full output, then normalize by the summed blend weight.
///
/// This is the generic form of the identical `WanVae::decode_tiled` / `LtxVideoVae::decode_tiled`
/// bodies (sc-9006). It is parameterized only by:
///  - `vae` — the [`VaeTiling`] geometry (spatial/temporal scale + causal-vs-non-causal mapping);
///  - `label` — a short crate tag for the "plan had no tiles" error (e.g. `"wan z48 vae22"`);
///  - `decode_fn` — the caller's single-tile decoder (`WanVae::decode` streams per-frame; `LtxVideoVae::decode`
///    is single-pass) — it MUST return `[B, 3, out_f, out_h, out_w]` for the tile's latent extent.
///
/// When `cfg` does not fire for these latent dims ([`TilingConfig::needs_tiling`] is false) the whole
/// latent is decoded in one `decode_fn` call (no tiling), exactly as the per-crate copies did. The
/// tile loop, narrow offsets, blend arithmetic, and normalization are unchanged; only placement now
/// updates the destination slice instead of padding each tile to the full output volume.
pub fn decode_tiled<F, E>(
    vae: VaeTiling,
    label: &str,
    latent: &Tensor,
    cfg: &TilingConfig,
    mut decode_fn: F,
) -> std::result::Result<Tensor, E>
where
    F: FnMut(&Tensor) -> std::result::Result<Tensor, E>,
    E: From<Error>,
{
    let (_b, _c, f, h, w) = latent.dims5()?;
    let tiled = cfg.needs_tiling(vae, f as i32, h as i32, w as i32);
    crate::execution::policy(
        "video_vae_tiling",
        serde_json::json!({
            "decoder": label, "tiled": tiled, "config": format!("{cfg:?}"),
            "latent_shape": latent.dims(), "geometry": format!("{vae:?}")
        }),
    );
    if !tiled {
        return decode_fn(latent);
    }
    let plan = cfg.plan(vae, f as i32, h as i32, w as i32);
    blend_plan(label, latent, &plan, &mut decode_fn)
}

/// The pure slice-and-accumulate tile blender (split out of [`decode_tiled`] so unit tests can drive a
/// known `plan` + synthetic decode closure without a [`TilingConfig`]). Loops `plan.t × plan.h ×
/// plan.w`, narrows each latent tile, decodes it, blends via the trapezoidal outer-product mask, and
/// accumulates into the full-output `output`/`weights` buffers, finally normalizing.
fn blend_plan<F, E>(
    label: &str,
    latent: &Tensor,
    plan: &TilePlan,
    decode_fn: &mut F,
) -> std::result::Result<Tensor, E>
where
    F: FnMut(&Tensor) -> std::result::Result<Tensor, E>,
    E: From<Error>,
{
    let dev = latent.device();

    // Full-size accumulators. `output` carries the batch; `weights` stays `b=1` and broadcasts on
    // the final divide. Each tile only reads/adds its destination slice before `slice_assign`
    // replaces that region, avoiding three full-volume pads for both the data and blend mask.
    let mut output: Option<Tensor> = None; // [B, 3, out_f, out_h, out_w]
    let mut weights: Option<Tensor> = None; // [1, 1, out_f, out_h, out_w]

    for t in &plan.t {
        for hh in &plan.h {
            for ww in &plan.w {
                let tile = latent
                    .narrow(2, t.start as usize, (t.end - t.start) as usize)?
                    .narrow(3, hh.start as usize, (hh.end - hh.start) as usize)?
                    .narrow(4, ww.start as usize, (ww.end - ww.start) as usize)?;
                let dec = decode_fn(&tile)?; // [B, 3, td, hd, wd]
                let (_, _, td, hd, wd) = dec.dims5()?;
                let at = td.min((t.out_stop - t.out_start) as usize);
                let ah = hd.min((hh.out_stop - hh.out_start) as usize);
                let aw = wd.min((ww.out_stop - ww.out_start) as usize);

                // 1-D trapezoidal masks → outer product [1, 1, at, ah, aw].
                let tm = Tensor::from_slice(&t.mask[..at], (1, 1, at, 1, 1), dev)?;
                let hm = Tensor::from_slice(&hh.mask[..ah], (1, 1, 1, ah, 1), dev)?;
                let wm = Tensor::from_slice(&ww.mask[..aw], (1, 1, 1, 1, aw), dev)?;
                let blend = tm.broadcast_mul(&hm)?.broadcast_mul(&wm)?;

                let dec = dec.narrow(2, 0, at)?.narrow(3, 0, ah)?.narrow(4, 0, aw)?;
                let weighted = dec.broadcast_mul(&blend)?;

                let (b, c, _, _, _) = weighted.dims5()?;
                let pt0 = t.out_start as usize;
                let ph0 = hh.out_start as usize;
                let pw0 = ww.out_start as usize;
                let output_ranges = [0..b, 0..c, pt0..pt0 + at, ph0..ph0 + ah, pw0..pw0 + aw];
                let weight_ranges = [0..1, 0..1, pt0..pt0 + at, ph0..ph0 + ah, pw0..pw0 + aw];

                output = Some(match output {
                    None => Tensor::zeros(
                        (
                            b,
                            c,
                            plan.out_f as usize,
                            plan.out_h as usize,
                            plan.out_w as usize,
                        ),
                        weighted.dtype(),
                        dev,
                    )?
                    .slice_assign(&output_ranges, &weighted)?,
                    Some(acc) => {
                        let prior = acc
                            .narrow(2, pt0, at)?
                            .narrow(3, ph0, ah)?
                            .narrow(4, pw0, aw)?;
                        acc.slice_assign(&output_ranges, &prior.add(&weighted)?)?
                    }
                });
                weights = Some(match weights {
                    None => Tensor::zeros(
                        (
                            1,
                            1,
                            plan.out_f as usize,
                            plan.out_h as usize,
                            plan.out_w as usize,
                        ),
                        blend.dtype(),
                        dev,
                    )?
                    .slice_assign(&weight_ranges, &blend)?,
                    Some(acc) => {
                        let prior = acc
                            .narrow(2, pt0, at)?
                            .narrow(3, ph0, ah)?
                            .narrow(4, pw0, aw)?;
                        acc.slice_assign(&weight_ranges, &prior.add(&blend)?)?
                    }
                });
            }
        }
    }

    let output =
        output.ok_or_else(|| Error::Msg(format!("{label}: tile-decode plan had no tiles")))?;
    let weights =
        weights.ok_or_else(|| Error::Msg(format!("{label}: tile-decode plan had no tiles")))?;
    // Normalize by the summed blend weight (clamped away from 0), broadcasting [1,1,F,H,W] over C.
    Ok(output.broadcast_div(&weights.maximum(1e-8f64)?)?)
}

/// Resolve the safe peak-GiB budget for a video-VAE decode tiler. Resolved in order:
///  1. the `env_var` override (a positive float — the deterministic injection point for the
///     worker/tests, e.g. `WAN_VAE_BUDGET_GIB` / `LTX_VAE_BUDGET_GIB`);
///  2. total VRAM × `safe_frac` via the shared trusted-path `nvidia-smi` probe
///     ([`crate::gpu::nvidia_smi_min_total_gib`] — an absolute System32/CUDA_PATH binary, never a
///     bare `PATH` lookup; sc-9014 / F-030);
///  3. `default_gib`.
///
/// Both callers pass `safe_frac = 0.85` and `default_gib = 16.0` today, but they stay per-caller
/// parameters (not baked-in constants) so a future VAE with a different memory profile can differ
/// without re-forking the resolver.
pub fn safe_budget_gib(env_var: &str, safe_frac: f64, default_gib: f64) -> f64 {
    if let Ok(raw) = std::env::var(env_var) {
        if let Ok(gib) = raw.trim().parse::<f64>() {
            if gib > 0.0 {
                return gib;
            }
        }
    }
    match crate::gpu::nvidia_smi_min_total_gib() {
        Some(total) => total * safe_frac,
        None => default_gib,
    }
}

/// **Free-aware** safe-budget resolver — the opt-in sibling of [`safe_budget_gib`] that budgets a
/// decode tiler against effective **FREE + REUSABLE POOL** VRAM instead of `total × safe_frac`
/// (sc-12734 / sc-14625).
///
/// Why: [`safe_budget_gib`] resolves `total × 0.85`, which IGNORES the model weights the denoise left
/// resident + the cudarc pool. The Wan decode tiler runs *after* the denoise, so it must budget
/// against what is genuinely available — otherwise the q8 / i2v-q4 OOMs land in the decode, on top
/// of resident weights. Sequential drops add one nuance: cudarc retains freed allocations in its
/// process pool, so they remain absent from `nvidia-smi memory.free` even though the next phase can
/// reuse them. This resolver therefore reads the rendered device's driver-free bytes plus
/// `RESERVED_MEM_CURRENT − USED_MEM_CURRENT` from Candle's default async pool via
/// [`crate::gpu::rendered_effective_free_gib`].
///
/// **sc-13298:** this used to read the MIN free across ALL GPUs, which let a busy CO-TENANT card on a
/// multi-GPU box shrink the budget of a decode pinned to an idle one (poisoning it down to a spurious
/// over-budget reject). Reading the pinned device's free fixes that; single-GPU boxes are unchanged,
/// and an unresolvable `CUDA_VISIBLE_DEVICES` falls back to the old all-GPU min (the conservative side).
///
/// Resolved in order (mirrors [`safe_budget_gib`] so `env_var` stays the deterministic test/worker
/// injection point):
///  1. the `env_var` override (a positive float — e.g. `WAN_VAE_BUDGET_GIB`);
///  2. `(driver-free + reusable pool) × safe_frac` via
///     [`crate::gpu::rendered_effective_free_gib`];
///  3. `default_gib` when no trusted `nvidia-smi` is present.
///
/// **Opt-in / blast radius:** this is a *separate* entry point; [`safe_budget_gib`] (used by the LTX
/// tiler) is untouched and still resolves `total × safe_frac`. Only the Wan caller opts in here.
pub fn free_aware_safe_budget_gib(env_var: &str, safe_frac: f64, default_gib: f64) -> f64 {
    resolve_free_aware_budget(
        env_var,
        safe_frac,
        default_gib,
        crate::gpu::rendered_effective_free_gib,
    )
}

/// Pure `free VRAM × safe_frac` (clamped at 0). Split out so the free-aware budget arithmetic is
/// unit-testable with an injected `free_gib` (`= total − resident`) and no GPU — the
/// "N GB artificially resident ⇒ smaller budget" seam the acceptance criteria call for.
pub fn free_aware_budget_gib(free_gib: f64, safe_frac: f64) -> f64 {
    free_gib.max(0.0) * safe_frac
}

/// Core of [`free_aware_safe_budget_gib`] with the free-VRAM probe injected, so the env-override
/// precedence + the probe→default fallback are unit-testable without a real GPU. The live entry point
/// passes [`crate::gpu::nvidia_smi_rendered_free_gib`] (the render's pinned device, sc-13298); tests
/// pass a stub closure.
fn resolve_free_aware_budget(
    env_var: &str,
    safe_frac: f64,
    default_gib: f64,
    free_probe: impl Fn() -> Option<f64>,
) -> f64 {
    if let Ok(raw) = std::env::var(env_var) {
        if let Ok(gib) = raw.trim().parse::<f64>() {
            if gib > 0.0 {
                return gib;
            }
        }
    }
    match free_probe() {
        Some(free) => free_aware_budget_gib(free, safe_frac),
        None => default_gib,
    }
}

/// Route a per-VAE `candidates` grid + `cost_fn` cost model through the shared [`budgeted_plan`]
/// selector and map the [`TilingBudgetError`] into a human-readable, catchable [`candle_core::Error`]
/// tagged with `label` (e.g. `"wan z48 vae22 decode"`). Caller passes the **output** dims.
///
/// `Ok(None)` → a single-pass decode already fits the budget; `Ok(Some(cfg))` → the largest tiling
/// that fits; `Err` → an over-budget signal returned **before** the decode (a catchable error, not an
/// OOM). This is the generic form of the identical `plan_wan22_tiling` / `plan_ltx_tiling` bodies.
///
/// `vae` carries the decoder's geometry **and** its `full_res_channels`, which bounds how much a single
/// pass may write — a correctness limit the memory budget cannot see. See `budgeted_plan`.
#[allow(clippy::too_many_arguments)] // label + vae + 3 dims + budget + candidates + cost model
pub fn plan_tiling<F>(
    label: &str,
    vae: VaeTiling,
    height: i32,
    width: i32,
    out_frames: i32,
    safe_gib: f64,
    candidates: TileCandidates<'_>,
    cost_fn: F,
) -> Result<Option<TilingConfig>>
where
    F: Fn(i64, i64, i64, i64, i64, i64) -> f64,
{
    budgeted_plan(
        vae,
        height,
        width,
        out_frames,
        safe_gib,
        candidates,
        cost_fn,
    )
    .map_err(|e| match e {
        TilingBudgetError::AccumulatorsExceedBudget {
            projected_gib,
            safe_gib,
        } => Error::Msg(format!(
            "{label}: assembling a {width}×{height}×{out_frames} video needs ~{projected_gib:.0} GB \
             just for the output buffers, over the ~{safe_gib:.0} GB safe VRAM budget. Reduce the \
             resolution or frame count."
        )),
        TilingBudgetError::SmallestTileExceedsBudget {
            projected_gib,
            safe_gib,
        } => Error::Msg(format!(
            "{label}: a {width}×{height}×{out_frames} video peaks at ~{projected_gib:.0} GB even with \
             the smallest tile, over the ~{safe_gib:.0} GB safe VRAM budget. Reduce the resolution or \
             frame count."
        )),
    })
}

/// Global GroupNorm statistics for an **NCHW** activation (sc-19753) — the candle twin of
/// `mlx_gen::vae_tiling::GlobalGroupNorm`.
///
/// Whole-decode VAE tiling is not normalization-correct: every tile computes GroupNorm against its
/// own crop, while a dense decode normalizes against the whole image. This context reduces the full
/// activation once to per-batch/per-group mean and standard deviation, then applies those same
/// statistics to halo-expanded convolution crops. Only the tiny statistics tensors are kept; the
/// full normalized activation is never materialized.
///
/// The arithmetic tracks [`candle_nn::GroupNorm`] exactly, including its dtype dance: statistics and
/// the normalize are computed in f32 for f16/bf16 inputs, and the result is cast back **before** the
/// per-channel affine, which is where candle applies it.
///
/// **"Exactly" is literal, and load-bearing (sc-19447).** The standard deviation is stored and
/// [`apply`](Self::apply) *divides* by it, rather than storing `1/σ` once and multiplying — which
/// would hoist one reciprocal out of the per-crop loop but round every normalized element twice
/// where candle rounds once (candle's `GroupNorm` is a `broadcast_div` by `(var + eps).sqrt()`).
/// The consumer routes a decode through candle's `GroupNorm` when dense and through this type when
/// bounded, so a reassociation here is a real divergence between the two renders of one image: it
/// is ~1 ULP per element at a single layer, but it compounds through the decoder and is
/// target-dependent. Across an SDXL VAE decode it measured 9.54e-7 on `aarch64` macOS and 1.073e-6
/// on `x86_64` Linux — one defect, landing either side of a 1e-6 bound on target alone, which is
/// how it stayed buried until the decode ran on Linux. Dividing makes the whole-activation apply
/// **bit-identical** to candle on every target, so `candle-gen-sdxl`'s decoder-level fall-through
/// control and this module's `whole_activation_matches_candle_group_norm` both assert exact
/// equality instead of a machine-calibrated tolerance. Do not reintroduce the reciprocal.
pub struct GlobalGroupNorm {
    /// `[B, G, 1]`, f32.
    mean: Tensor,
    /// `[B, G, 1]`, f32 — `sqrt(var + eps)`. Stored un-inverted so [`apply`](Self::apply) can
    /// divide exactly as candle does; see the type-level note.
    std: Tensor,
    /// `[1, C, 1, 1]`, input dtype.
    weight: Tensor,
    /// `[1, C, 1, 1]`, input dtype.
    bias: Tensor,
    groups: usize,
    channels: usize,
    dtype: DType,
}

impl GlobalGroupNorm {
    /// Capture dense GroupNorm statistics for an NCHW rank-4 activation. `weight`/`bias` are the
    /// `[C]` affine parameters, exactly as [`fn@candle_nn::group_norm`] loads them.
    pub fn new(
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f64,
    ) -> crate::Result<Self> {
        let (b, c, h, w) = x.dims4()?;
        if groups == 0 || c % groups != 0 {
            return Err(crate::CandleError::Msg(format!(
                "global group norm: channel count {c} not divisible by groups {groups}"
            )));
        }
        if weight.dims() != [c] || bias.dims() != [c] {
            return Err(crate::CandleError::Msg(format!(
                "global group norm: affine shapes must both be [{c}], got {:?} and {:?}",
                weight.dims(),
                bias.dims()
            )));
        }
        let dtype = x.dtype();
        let internal = match dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };
        // candle reduces over `(C/G)·H·W` per (batch, group) — the same partition as its
        // `reshape((b, num_groups, hidden_size))`.
        let hidden = (c / groups) * h * w;
        // Keep the activation in its input dtype and promote only one complete group at a time.
        // The former whole-activation promotion retained grouped + centered + squared f32 buffers
        // together: three GiB at SDXL's [1, 256, 1024, 1024] layer. Each reduction still sees every
        // spatial element of exactly the same group, in the same order; no crop-local statistics
        // or cancellation-prone E[x²] - E[x]² variance are introduced.
        let grouped = x.reshape((b, groups, hidden))?;
        let mut means = Vec::with_capacity(groups);
        let mut stds = Vec::with_capacity(groups);
        for group in 0..groups {
            let values = grouped
                .narrow(1, group, 1)?
                .contiguous()?
                .to_dtype(internal)?;
            let mean = (values.sum_keepdim(2)? / hidden as f64)?;
            let centered = values.broadcast_sub(&mean)?;
            let var = (centered.sqr()?.sum_keepdim(2)? / hidden as f64)?;
            // NOT `.recip()` — `apply` divides by this, matching candle's `broadcast_div` bit for bit.
            stds.push((var + eps)?.sqrt()?);
            means.push(mean);
        }
        let mean = Tensor::cat(&means, 1)?;
        let std = Tensor::cat(&stds, 1)?;
        Ok(Self {
            mean,
            std,
            weight: weight.reshape((1, c, 1, 1))?,
            bias: bias.reshape((1, c, 1, 1))?,
            groups,
            channels: c,
            dtype,
        })
    }

    /// Normalize one NCHW crop with the full activation's statistics and affine parameters.
    pub fn apply(&self, tile: &Tensor) -> crate::Result<Tensor> {
        let (b, c, h, w) = tile.dims4()?;
        if c != self.channels {
            return Err(crate::CandleError::Msg(format!(
                "global group norm crop must be NCHW with {} channels, got {c}",
                self.channels
            )));
        }
        let internal = match self.dtype {
            DType::F16 | DType::BF16 => DType::F32,
            d => d,
        };
        let hidden = (c / self.groups) * h * w;
        let grouped = tile
            .reshape((b, self.groups, hidden))?
            .to_dtype(internal)?
            .broadcast_sub(&self.mean)?
            .broadcast_div(&self.std)?;
        Ok(grouped
            .to_dtype(self.dtype)?
            .reshape((b, c, h, w))?
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)?)
    }
}

/// Apply one NCHW 3×3 / pad-1 convolution with bounded spatial work and exact convolution halos
/// (sc-19753) — the candle twin of `mlx_gen::vae_tiling::tiled_conv2d_3x3_nhwc`.
///
/// The output is partitioned into non-overlapping cores. Each input crop expands by one pixel on
/// every available side, `preprocess` runs on that halo-expanded crop (typically global-stat
/// GroupNorm + SiLU), and the convolution's halo is cropped away before assembly. Internal tile
/// boundaries therefore never observe synthetic padding and never require a blend. `max_tile_edge`
/// bounds the expanded convolution input, not merely the written core.
///
/// `conv` receives the preprocessed crop and must apply the 3×3 pad-1 convolution.
pub fn tiled_conv2d_3x3_nchw<P, C>(
    x: &Tensor,
    max_tile_edge: usize,
    cancel: Option<&CancelFlag>,
    preprocess: P,
    conv: C,
) -> crate::Result<Tensor>
where
    P: Fn(&Tensor) -> crate::Result<Tensor>,
    C: Fn(&Tensor) -> crate::Result<Tensor>,
{
    let (_b, _c, height, width) = x.dims4()?;
    if max_tile_edge < 3 {
        return Err(crate::CandleError::Msg(format!(
            "tiled conv2d needs max_tile_edge >= 3, got {max_tile_edge}"
        )));
    }
    if height <= max_tile_edge && width <= max_tile_edge {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(crate::CandleError::Canceled);
        }
        return conv(&preprocess(x)?);
    }

    const HALO: usize = 1;
    let core_edge = max_tile_edge - 2 * HALO;
    let mut rows = Vec::new();
    let mut y0 = 0usize;
    while y0 < height {
        let y1 = (y0 + core_edge).min(height);
        let input_y0 = y0.saturating_sub(HALO);
        let input_y1 = (y1 + HALO).min(height);
        let mut cores = Vec::new();
        let mut x0 = 0usize;
        while x0 < width {
            if cancel.is_some_and(CancelFlag::is_cancelled) {
                return Err(crate::CandleError::Canceled);
            }
            let x1 = (x0 + core_edge).min(width);
            let input_x0 = x0.saturating_sub(HALO);
            let input_x1 = (x1 + HALO).min(width);

            let tile = x.narrow(2, input_y0, input_y1 - input_y0)?.narrow(
                3,
                input_x0,
                input_x1 - input_x0,
            )?;
            let convolved = conv(&preprocess(&tile)?)?;
            let core = convolved
                .narrow(2, y0 - input_y0, y1 - y0)?
                .narrow(3, x0 - input_x0, x1 - x0)?
                .contiguous()?;
            cores.push(core);
            x0 = x1;
        }
        rows.push(Tensor::cat(&cores, 3)?);
        y0 = y1;
    }

    if rows.is_empty() {
        return Err(crate::CandleError::Msg(
            "tiled conv2d produced no tiles".into(),
        ));
    }
    Ok(Tensor::cat(&rows, 2)?)
}

/// Apply one NCHW asymmetric-pad `(0, 1, 0, 1)` + 3×3 stride-2 pad-0 downsample convolution over
/// output cores of at most `tile_edge` pixels a side — the Candle twin of
/// `mlx_gen::vae_tiling::downsample_tiled_nhwc`.
pub fn downsample_tiled_nchw<C>(
    x: &Tensor,
    tile_edge: usize,
    cancel: Option<&CancelFlag>,
    conv: C,
) -> crate::Result<Tensor>
where
    C: Fn(&Tensor) -> crate::Result<Tensor>,
{
    let (_b, _c, height, width) = x.dims4()?;
    if height < 2 || width < 2 {
        return Err(crate::CandleError::Msg(format!(
            "tiled downsample requires H >= 2 and W >= 2, got {height}x{width}"
        )));
    }
    let out_h = (height - 2) / 2 + 1;
    let out_w = (width - 2) / 2 + 1;
    let core = tile_edge.max(1);
    if out_h <= core && out_w <= core {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(crate::CandleError::Canceled);
        }
        let padded = x.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?;
        return conv(&padded);
    }

    let mut rows = Vec::new();
    let mut y0 = 0usize;
    while y0 < out_h {
        let y1 = (y0 + core).min(out_h);
        let in_y0 = 2 * y0;
        let need_h = 2 * (y1 - y0) + 1;
        let have_h = need_h.min(height - in_y0);
        let mut cores = Vec::new();
        let mut x0 = 0usize;
        while x0 < out_w {
            if cancel.is_some_and(CancelFlag::is_cancelled) {
                return Err(crate::CandleError::Canceled);
            }
            let x1 = (x0 + core).min(out_w);
            let in_x0 = 2 * x0;
            let need_w = 2 * (x1 - x0) + 1;
            let have_w = need_w.min(width - in_x0);

            let crop = x.narrow(2, in_y0, have_h)?.narrow(3, in_x0, have_w)?;
            let pad_bottom = need_h.saturating_sub(have_h);
            let pad_right = need_w.saturating_sub(have_w);
            let crop = if pad_bottom > 0 {
                crop.pad_with_zeros(2, 0, pad_bottom)?
            } else {
                crop
            };
            let crop = if pad_right > 0 {
                crop.pad_with_zeros(3, 0, pad_right)?
            } else {
                crop
            };
            let out = conv(&crop)?.contiguous()?;
            cores.push(out);
            x0 = x1;
        }
        rows.push(Tensor::cat(&cores, 3)?);
        y0 = y1;
    }

    if rows.is_empty() {
        return Err(crate::CandleError::Msg(
            "tiled downsample produced no tiles".into(),
        ));
    }
    Ok(Tensor::cat(&rows, 2)?)
}

#[cfg(test)]
mod global_group_norm_tests {
    use super::*;
    use crate::testkit::tensor_max_abs_diff;
    use candle_core::Device;
    use candle_nn::Module;

    /// A position-dependent NCHW activation, so per-crop statistics differ observably from the
    /// dense ones and any comparison against them discriminates.
    fn activation(b: usize, c: usize, h: usize, w: usize) -> Tensor {
        let data = (0..(b * c * h * w))
            .map(|i| {
                let y = (i / w % h) as f32;
                let x = (i % w) as f32;
                (i as f32 * 0.071).sin() + y * 0.17 - x * 0.09
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(data, (b, c, h, w), &Device::Cpu).unwrap()
    }

    fn ramp(n: usize, base: f32, step: f32) -> Tensor {
        let data = (0..n).map(|i| base + i as f32 * step).collect::<Vec<_>>();
        Tensor::from_vec(data, n, &Device::Cpu).unwrap()
    }

    /// Applied to the whole activation, the global-statistics normalize must reproduce candle's own
    /// `GroupNorm` — otherwise the layer-wise path would be tracking the wrong dense reference.
    ///
    /// **Exactly** (sc-19447): every step — the `(B, G, hidden)` partition, the reduction order, the
    /// `/hidden` divides, the `+eps`, the `sqrt`, the divide by σ and the affine — is candle's, so
    /// there is no rounding left for the two to disagree about and the assertion is bit-equality on
    /// every target. It was a `< 1e-6` tolerance while [`GlobalGroupNorm`] multiplied by a stored
    /// `1/σ`; that spare rounding stayed under the bound here at one layer but compounded past it
    /// across a full SDXL VAE decode on `x86_64`. A tolerance would have hidden that, so this is
    /// deliberately the strictest form the arithmetic admits: any reassociation reintroduced into
    /// `apply` reds this test directly, at its source, rather than in a downstream consumer.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn whole_activation_matches_candle_group_norm() {
        let (b, c, h, w, groups) = (2, 8, 5, 7, 4);
        let x = activation(b, c, h, w);
        let weight = ramp(c, 0.7, 0.013);
        let bias = ramp(c, -0.04, 0.011);
        let dense = __model_proof_output!(candle_nn::GroupNorm::new(
            weight.clone(),
            bias.clone(),
            c,
            groups,
            1e-6
        )
        .unwrap()
        .forward(&x))
        .unwrap();
        let global = GlobalGroupNorm::new(&x, &weight, &bias, groups, 1e-6).unwrap();
        let got = global.apply(&x).unwrap();
        assert_eq!(got.dims(), dense.dims());
        let delta = tensor_max_abs_diff(&got, &dense);
        assert!(
            delta == 0.0,
            "the whole-activation apply must BE candle's GroupNorm, not merely approximate it: \
             max|delta|={delta:.3e}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae_tiling::global_group_norm_tests::whole_activation_matches_candle_group_norm");
    }

    /// Reference the previous whole-activation statistics directly. These are small raw-tensor
    /// arithmetic fixtures, with multiple batches and groups, not a learned-layer/model forward.
    #[test]
    fn bounded_group_statistics_match_whole_tensor_reference() {
        let (b, c, h, w) = (2, 8, 5, 7);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let x = activation(b, c, h, w).to_dtype(dtype).unwrap();
            let weight = ramp(c, 0.7, 0.013).to_dtype(dtype).unwrap();
            let bias = ramp(c, -0.04, 0.011).to_dtype(dtype).unwrap();
            for groups in [1, 2, 4, 8] {
                let hidden = c / groups * h * w;
                let whole = x
                    .reshape((b, groups, hidden))
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                let mean = (whole.sum_keepdim(2).unwrap() / hidden as f64).unwrap();
                let centered = whole.broadcast_sub(&mean).unwrap();
                let var =
                    (centered.sqr().unwrap().sum_keepdim(2).unwrap() / hidden as f64).unwrap();
                let std = (var + 1e-6).unwrap().sqrt().unwrap();
                let reference = GlobalGroupNorm {
                    mean,
                    std,
                    weight: weight.reshape((1, c, 1, 1)).unwrap(),
                    bias: bias.reshape((1, c, 1, 1)).unwrap(),
                    groups,
                    channels: c,
                    dtype,
                };
                let bounded = GlobalGroupNorm::new(&x, &weight, &bias, groups, 1e-6).unwrap();
                assert_eq!(
                    tensor_max_abs_diff(&bounded.mean, &reference.mean),
                    0.0,
                    "mean {dtype:?}/{groups}"
                );
                assert_eq!(
                    tensor_max_abs_diff(&bounded.std, &reference.std),
                    0.0,
                    "std {dtype:?}/{groups}"
                );
                // The same global statistics must also normalize an interior convolution crop.
                let crop = x.narrow(2, 1, 3).unwrap().narrow(3, 2, 4).unwrap();
                for input in [&x, &crop] {
                    let actual = bounded.apply(input).unwrap().to_dtype(DType::F32).unwrap();
                    let expected = reference
                        .apply(input)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap();
                    assert_eq!(
                        tensor_max_abs_diff(&actual, &expected),
                        0.0,
                        "apply {dtype:?}/{groups}"
                    );
                }
            }
        }
    }

    /// The layer-wise pair — global statistics plus halo/core convolution tiling — must track the
    /// dense `GroupNorm → SiLU → 3×3 conv` layer. Mutation-discriminating: normalizing each crop
    /// against itself (the defect) moves this comparison by orders of magnitude.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn global_stat_tiled_conv_tracks_the_dense_layer() {
        let (b, c, h, w, groups) = (1, 8, 7, 9, 4);
        let out_c = 3;
        let x = activation(b, c, h, w);
        let weight = ramp(c, 0.7, 0.013);
        let bias = ramp(c, -0.04, 0.011);
        let kernel = Tensor::from_vec(
            (0..(out_c * c * 3 * 3))
                .map(|i| (i as f32 * 0.037).sin() * 0.025)
                .collect::<Vec<_>>(),
            (out_c, c, 3, 3),
            &Device::Cpu,
        )
        .unwrap();
        let conv_bias = ramp(out_c, 0.02, -0.01);
        let conv = candle_nn::Conv2d::new(
            kernel,
            Some(conv_bias),
            candle_nn::Conv2dConfig {
                padding: 1,
                ..Default::default()
            },
        );

        let norm =
            candle_nn::GroupNorm::new(weight.clone(), bias.clone(), c, groups, 1e-6).unwrap();
        let dense = __model_proof_output!(conv.forward(
            &candle_nn::ops::silu(&__model_proof_output!(norm.forward(&x)).unwrap()).unwrap()
        ))
        .unwrap();

        let global = GlobalGroupNorm::new(&x, &weight, &bias, groups, 1e-6).unwrap();
        let tiled = tiled_conv2d_3x3_nchw(
            &x,
            5,
            None,
            |tile| Ok(candle_nn::ops::silu(&global.apply(tile)?)?),
            |tile| Ok(__model_proof_output!(conv.forward(tile))?),
        )
        .unwrap();
        assert_eq!(tiled.dims(), dense.dims());
        let delta = tensor_max_abs_diff(&tiled, &dense);
        assert!(
            delta < 2e-5,
            "global-stat tiled layer diverged from dense GroupNorm+conv: max|delta|={delta:.3e}"
        );

        // Mutation control: per-crop statistics — the defect this guards — do NOT track the dense
        // layer, so the assertion above is not vacuously satisfied by any tiling.
        let per_crop = tiled_conv2d_3x3_nchw(
            &x,
            5,
            None,
            |tile| {
                let local = GlobalGroupNorm::new(tile, &weight, &bias, groups, 1e-6)?;
                Ok(candle_nn::ops::silu(&local.apply(tile)?)?)
            },
            |tile| Ok(__model_proof_output!(conv.forward(tile))?),
        )
        .unwrap();
        assert!(
            tensor_max_abs_diff(&per_crop, &dense) > 1e-3,
            "per-crop normalization must be observably different from the dense layer"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae_tiling::global_group_norm_tests::global_stat_tiled_conv_tracks_the_dense_layer");
    }

    /// A pre-tripped cancel is observed on both the tiled and the single-tile fall-through path.
    #[test]
    fn tiled_conv_honors_a_pretripped_cancel() {
        let x = activation(1, 8, 7, 9);
        let cancel = CancelFlag::new();
        cancel.cancel();
        for edge in [5usize, 4096] {
            let result = tiled_conv2d_3x3_nchw(
                &x,
                edge,
                Some(&cancel),
                |tile: &Tensor| -> crate::Result<Tensor> { Ok(tile.clone()) },
                |tile: &Tensor| -> crate::Result<Tensor> { Ok(tile.clone()) },
            );
            assert!(matches!(result, Err(crate::CandleError::Canceled)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    // A synthetic "VAE": the decode closure is identity-scaled so the blended output is exactly
    // reconstructible, letting us assert the DRIVER's blend/stitch is correct independent of any real
    // decoder. Uses `VaeTiling::WAN` (×8 spatial / ×4 non-causal temporal) with a plan that fires.

    /// Decode = spatial ×8, temporal ×4 nearest-neighbour upsample (matches `VaeTiling::WAN` output
    /// geometry) of a constant-per-tile latent, so the trapezoidal blend of overlapping tiles must
    /// reconstruct the same constant field everywhere (partition-of-unity property of the masks).
    fn upsample_wan(tile: &Tensor) -> Result<Tensor> {
        let (b, _c, f, h, w) = tile.dims5()?;
        // The latent is a constant field (see the test); emit a [B,3, f*4, h*8, w*8] constant of the
        // same value. Read the constant from element 0.
        let val: f32 = tile.flatten_all()?.to_vec1::<f32>()?[0];
        Tensor::full(val, (b, 3, f * 4, h * 8, w * 8), tile.device())
    }

    #[test]
    fn blend_reconstructs_constant_field() {
        // A constant latent decoded to a constant field: after trapezoidal blend + normalize, every
        // output voxel must equal the constant (the masks form a partition of unity over the output).
        let dev = Device::Cpu;
        let cfg = TilingConfig::spatial_only(64, 16); // tile 64px, overlap 16 (output px)
                                                      // 16×16 latent → 128×128 output (×8), forced to tile (>8 threshold) into overlapping tiles.
        let latent = Tensor::full(0.7f32, (1, 4, 1, 16, 16), &dev).unwrap();
        let out = decode_tiled(VaeTiling::WAN, "test wan", &latent, &cfg, upsample_wan).unwrap();
        assert_eq!(out.dims(), &[1, 3, 4, 128, 128]);
        let v = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (min, max) = v
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        assert!(
            (min - 0.7).abs() < 1e-4 && (max - 0.7).abs() < 1e-4,
            "blend must reconstruct the constant 0.7 everywhere; got [{min}, {max}]"
        );
    }

    #[test]
    fn no_tiling_when_below_threshold() {
        // Below the WAN needs_tiling threshold (h=w=8), the driver decodes the whole latent once.
        let dev = Device::Cpu;
        let cfg = TilingConfig::spatial_only(64, 16);
        let latent = Tensor::full(0.5f32, (1, 4, 2, 8, 8), &dev).unwrap();
        let out = decode_tiled(VaeTiling::WAN, "test wan", &latent, &cfg, upsample_wan).unwrap();
        // Single decode: [1,3, 2*4, 8*8, 8*8].
        assert_eq!(out.dims(), &[1, 3, 8, 64, 64]);
    }

    #[test]
    fn synthetic_cost_model_selects_deterministic_plan() {
        // A synthetic cost model + candidate grid drives the budgeted selector to a deterministic
        // decision: a tiny budget must force the smallest tile; a huge budget must return None
        // (single-pass fits). Cost = bytes-per-output-voxel-only so the choice is easy to reason about.
        const PX: [i32; 3] = [512, 256, 128];
        const FR: [(i32, i32); 0] = [];
        let cost = |of: i64, oh: i64, ow: i64, _tf: i64, th: i64, tw: i64| -> f64 {
            // accumulator floor (per out voxel) + per-tile term (per tile pixel).
            let out_vox = (of * oh * ow) as f64;
            let tile_px = (th * tw) as f64;
            (10.0 * out_vox + 1000.0 * tile_px) / (1024.0 * 1024.0 * 1024.0)
        };
        let cand = || TileCandidates {
            spatial_px: &PX,
            spatial_overlap_px: 32,
            temporal: &FR,
            temporal_overlap_policy: TemporalOverlapPolicy::HalfTile,
        };

        // This test is about the MEMORY selector, so use a VAE narrow enough that the write bound
        // (`MAX_WRITABLE_ELEMS`) never binds at these geometries — otherwise it would decide the
        // outcome and the budget arithmetic below would go untested. A real 96-channel VAE at 1024²
        // caps at 21 output frames, so `VaeTiling::WAN` here would (correctly) tile regardless of
        // budget; the write bound has its own coverage in `gen_core::tiling`.
        let narrow = VaeTiling {
            full_res_channels: 1,
            ..VaeTiling::WAN
        };

        // For 1024²×49: accumulator floor (zero tile) ≈ 0.48 GiB; single-pass ≈ 1.46 GiB. So a
        // budget above single-pass returns None; between floor and single-pass forces a spatial tile;
        // below the floor is a catchable Err.
        // Huge budget → single-pass fits → None.
        let none = plan_tiling("t", narrow, 1024, 1024, 49, 1e6, cand(), cost).unwrap();
        assert!(none.is_none(), "huge budget should not tile");

        // Between the accumulator floor and single-pass → tiles (Some, spatial set, no temporal).
        let some = plan_tiling("t", narrow, 1024, 1024, 49, 1.0, cand(), cost)
            .unwrap()
            .expect("mid budget must tile");
        assert!(some.spatial.is_some());
        assert!(some.temporal.is_none(), "no temporal candidates supplied");

        // Impossible budget (accumulator floor alone exceeds it) → catchable Err, not a panic/OOM.
        assert!(plan_tiling("t", narrow, 4096, 4096, 257, 0.001, cand(), cost).is_err());
    }

    #[test]
    fn safe_budget_env_override_wins() {
        // The deterministic injection point the worker/tests use. (Set/clear in-process.)
        std::env::set_var("CG_TEST_VAE_BUDGET_GIB", "42.5");
        assert_eq!(safe_budget_gib("CG_TEST_VAE_BUDGET_GIB", 0.85, 16.0), 42.5);
        std::env::remove_var("CG_TEST_VAE_BUDGET_GIB");
        // With no env + (on a CPU/CI box) no nvidia-smi, falls back to the default.
        // (On a GPU box this returns total×frac; either way it is > 0.)
        assert!(safe_budget_gib("CG_TEST_VAE_BUDGET_GIB_UNSET", 0.85, 16.0) > 0.0);
    }

    // ---- sc-12734: free-aware budgeting ---------------------------------------------------------

    #[test]
    fn free_aware_budget_gib_is_free_times_frac_clamped() {
        // The pure arithmetic: `(total − resident) × frac`. With 24 GiB resident on a 96 GiB card,
        // free = 72; at frac 0.85 the budget is 61.2 GiB — strictly below the total-based 96×0.85.
        let frac = 0.85;
        let (total, resident) = (96.0, 24.0);
        let free = total - resident;
        assert!((free_aware_budget_gib(free, frac) - free * frac).abs() < 1e-9);
        assert!(
            free_aware_budget_gib(free, frac) < total * frac,
            "resident weights must shrink the budget vs 0.85×TOTAL"
        );
        // Never negative even if resident somehow exceeds total (defensive clamp).
        assert_eq!(free_aware_budget_gib(-5.0, frac), 0.0);
    }

    #[test]
    fn free_aware_resolver_uses_free_probe_and_env_override_wins() {
        // With N GB resident the free probe reports (total − resident); the resolver returns
        // free × frac, strictly smaller than the total-based budget for the same card.
        let frac = 0.85;
        let (total, resident) = (96.0, 30.0);
        let stub_free = move || Some(total - resident);
        let free_budget =
            resolve_free_aware_budget("CG_TEST_FREE_BUDGET_UNSET", frac, 16.0, stub_free);
        assert!((free_budget - (total - resident) * frac).abs() < 1e-9);
        assert!(free_budget < safe_budget_gib_from_total(total, frac));

        // The env override still wins over the live free probe (the deterministic injection point).
        std::env::set_var("CG_TEST_FREE_BUDGET", "42.5");
        assert_eq!(
            resolve_free_aware_budget("CG_TEST_FREE_BUDGET", frac, 16.0, || Some(1.0)),
            42.5
        );
        std::env::remove_var("CG_TEST_FREE_BUDGET");

        // No env + no probe (None) → conservative default, exactly like the total-based resolver.
        assert_eq!(
            resolve_free_aware_budget("CG_TEST_FREE_BUDGET_UNSET", frac, 16.0, || None),
            16.0
        );
    }

    /// Local mirror of the total-based budget (no GPU) so the free-vs-total comparison above is
    /// self-contained: `total × frac`, the value [`safe_budget_gib`] returns on a GPU box.
    fn safe_budget_gib_from_total(total: f64, frac: f64) -> f64 {
        total * frac
    }
}
