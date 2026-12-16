//! The guidance axis (epic 7434): the fourth orthogonal sampling layer — given the conditional and
//! unconditional model predictions, HOW they are combined. Backend-neutral, written once here and
//! delegated to by every engine (Option A), the same way the unified sampler/scheduler framework
//! (epic 7114) added the integration method and sigma schedule.
//!
//! Three pieces:
//! 1. [`GuidanceMethod`] — the curated, extensible policy vocabulary (`cfg` / `cfg_rescale` / `apg` /
//!    `cfg_pp`) the contract validates and the engines match on (sc-7436).
//! 2. [`GuidanceOps`] — the minimal **axis-parameterized** backend op extension (sc-7437). [`LatentOps`]
//!    is deliberately reduction-free; cfg_rescale and APG need L2 norms and projections whose reduction
//!    geometry differs per model (per-token `[-1]`, per-frame `[C,H,W]`, whole-flattened). So the
//!    reductions take an explicit `(shape, axes)` and return a FULL-shape broadcast result, keeping the
//!    guidance library itself purely elementwise. gen-core keeps its zero-tensor-dep invariant: the
//!    reference impl is over `Vec<f32>`; real backends supply MLX/candle impls (sc-7439/7440).
//! 3. The guidance library — [`cfg()`], [`cfg_rescale`], and the full APG surface
//!    ([`MomentumBuffer`], [`normalized_guidance`], [`normalized_guidance_chain`], [`apg_delta`])
//!    lifted backend-neutrally from Lens and Bernini (sc-7438; both providers have since been
//!    retired, SW-F384 / SW-F407, and the surface stays here as the shared backend-neutral
//!    implementation). CFG++ (`cfg_pp`) is realized at the sampler layer
//!    ([`crate::sampling::cfgpp`]), not here — its "combine" is the plain guided output plus the
//!    unconditional estimate forwarded to the solver, so it needs none of these reductions.

use serde::{Deserialize, Serialize};

use crate::sampling::LatentOps;
use crate::Result;

/// `F.normalize` default eps — the denominator floor for the APG unit base direction.
const NORMALIZE_EPS: f32 = 1e-12;
/// `clamp_min` floor for the `apg_delta` reference norm² (the reference's `eps = 1e-8`).
const APG_DELTA_EPS: f32 = 1e-8;
/// `cfg_rescale` denominator floor (Lin et al. / Lens `max(‖comb‖, 1e-12)`).
const RESCALE_EPS: f32 = 1e-12;
/// `cfg_zero_star` denominator floor for `‖uncond‖₂²` (Fan et al., 2025; `PAT-1`).
pub const CFG_ZERO_STAR_EPS: f32 = 1e-8;

// =================================================================================================
// GuidanceMethod — the curated policy vocabulary (sc-7436).
// =================================================================================================

/// How conditional/unconditional predictions are combined. The guidance analog of
/// [`crate::sampling::Solver`]: the engine matches on it; the contract validates the string form
/// against the per-model-per-backend [`crate::generator::Capabilities::supported_guidance_methods`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuidanceMethod {
    /// Plain classifier-free guidance: `uncond + scale·(cond − uncond)`.
    Cfg,
    /// Norm-rescaled CFG (Lin et al.): carry the conditional prediction's per-axis norm.
    CfgRescale,
    /// Adaptive Projected Guidance: momentum + norm-clamp + orthogonal/parallel projection.
    Apg,
    /// CFG++ (Chung et al.): plain guided combine, but the SAMPLER renoises from the unconditional
    /// branch. Realized in [`crate::sampling::cfgpp`]; gated to ddim/euler/dpmpp_2m.
    CfgPp,
}

impl GuidanceMethod {
    /// Parse the canonical lowercase name (UI / recipe / contract vocabulary). Unknown ⇒ `None`
    /// (callers fall back to the engine default + emit an event, N3).
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "cfg" => Self::Cfg,
            "cfg_rescale" => Self::CfgRescale,
            "apg" => Self::Apg,
            "cfg_pp" => Self::CfgPp,
            _ => return None,
        })
    }

    /// The canonical lowercase name (round-trips with [`Self::from_name`]).
    pub fn name(self) -> &'static str {
        match self {
            Self::Cfg => "cfg",
            Self::CfgRescale => "cfg_rescale",
            Self::Apg => "apg",
            Self::CfgPp => "cfg_pp",
        }
    }

    /// Every guidance method, in menu order.
    pub const ALL: [GuidanceMethod; 4] = [Self::Cfg, Self::CfgRescale, Self::Apg, Self::CfgPp];
}

/// Named model-specific and shared guidance combine operators (`PIPE-8`).
///
/// Captures the mathematical combine variant a model family uses so execution plans,
/// diagnostics, and conformance tests can inspect the active operator without duplicating
/// inline combine math across backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuidanceOperator {
    /// Standard classifier-free guidance: `uncond + scale · (cond − uncond)`.
    PlainCfg,
    /// Axis-parameterized Lin et al. L2 norm-rescaled CFG (`cfg_rescale`).
    CfgRescale,
    /// Qwen-Image per-token channel-axis (`[-1]`) L2 norm-rescaled True CFG (`qwen_cfg_l2_rescale`).
    QwenChannelL2NormRescale,
    /// Boogu residual CFG combine (`cond + (scale − 1) · (cond − uncond)`) with negated velocity (`-pred`).
    BooguResidualCfgNegated,
    /// Adaptive Projected Guidance (`normalized_guidance`).
    Apg,
    /// CFG++ solver-coupled unconditional renoising (`cfg_pp`).
    CfgPp,
    /// Perturbed-Attention Guidance (`pag_apply`).
    Pag,
    /// CFG-Zero* optimal-projection classifier-free guidance (`cfg_zero_star`, Fan et al. 2025):
    /// scales `uncond` by `s* = <cond, uncond> / max(‖uncond‖₂², 1e-8)` before combining
    /// `s*·uncond + scale · (cond − s*·uncond)`.
    CfgZeroStar,
}

impl GuidanceOperator {
    /// Canonical lowercase identifier for this guidance operator.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PlainCfg => "plain_cfg",
            Self::CfgRescale => "cfg_rescale",
            Self::QwenChannelL2NormRescale => "qwen_channel_l2_norm_rescale",
            Self::BooguResidualCfgNegated => "boogu_residual_cfg_negated",
            Self::Apg => "apg",
            Self::CfgPp => "cfg_pp",
            Self::Pag => "pag",
            Self::CfgZeroStar => "cfg_zero_star",
        }
    }

    /// Map a curated [`GuidanceMethod`] onto its canonical [`GuidanceOperator`].
    pub const fn from_method(method: GuidanceMethod) -> Self {
        match method {
            GuidanceMethod::Cfg => Self::PlainCfg,
            GuidanceMethod::CfgRescale => Self::CfgRescale,
            GuidanceMethod::Apg => Self::Apg,
            GuidanceMethod::CfgPp => Self::CfgPp,
        }
    }
}

/// Named guidance combine variants for shared and model-family CFG operators (`PIPE-8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CombineVariant {
    /// Standard classifier-free guidance: `uncond + scale · (cond − uncond)`.
    PlainCfg,
    /// Axis-parameterized Lin et al. L2 norm-rescaled CFG (`cfg_rescale`).
    CfgRescale,
    /// Qwen-Image per-token channel-axis (`[-1]`) L2 norm-rescaled True CFG.
    TrueCfgL2NormRescale,
    /// Boogu residual CFG combine (`cond + (scale − 1) · (cond − uncond)`) with negated velocity (`-pred`).
    BooguResidualCfgNegated,
    /// CFG-Zero* optimal-projection classifier-free guidance (`cfg_zero_star`).
    CfgZeroStar,
}

impl CombineVariant {
    /// Canonical lowercase identifier for this combine variant.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PlainCfg => "plain_cfg",
            Self::CfgRescale => "cfg_rescale",
            Self::TrueCfgL2NormRescale => "true_cfg_l2_norm_rescale",
            Self::BooguResidualCfgNegated => "boogu_residual_cfg_negated",
            Self::CfgZeroStar => "cfg_zero_star",
        }
    }

    /// Map this combine variant to its [`GuidanceOperator`].
    pub const fn operator(self) -> GuidanceOperator {
        match self {
            Self::PlainCfg => GuidanceOperator::PlainCfg,
            Self::CfgRescale => GuidanceOperator::CfgRescale,
            Self::TrueCfgL2NormRescale => GuidanceOperator::QwenChannelL2NormRescale,
            Self::BooguResidualCfgNegated => GuidanceOperator::BooguResidualCfgNegated,
            Self::CfgZeroStar => GuidanceOperator::CfgZeroStar,
        }
    }
}

/// Per-token channel-axis L2 norm epsilon floor (`1e-12`) for True-CFG norm rescaling (`PIPE-8`).
pub const TRUE_CFG_L2_NORM_EPS: f32 = RESCALE_EPS;

/// Linear weights `(uncond_weight, diff_weight)` for True-CFG `uncond + scale · (cond − uncond)` (`PIPE-8`).
pub const fn true_cfg_weights(scale: f32) -> (f32, f32) {
    let _ = CombineVariant::TrueCfgL2NormRescale;
    (1.0, scale)
}

/// Scalar per-token L2 norm rescale factor `‖cond‖₂ / max(‖comb‖₂, 1e-12)` (`PIPE-8`).
pub fn true_cfg_l2_norm_rescale_scale(cond_norm: f32, comb_norm: f32) -> f32 {
    if comb_norm > 0.0 {
        cond_norm / comb_norm.max(TRUE_CFG_L2_NORM_EPS)
    } else {
        1.0
    }
}

/// Residual difference weight and velocity negation sign `(scale - 1.0, -1.0)` for Boogu (`PIPE-8`).
pub const fn boogu_residual_cfg_weights(scale: f32) -> (f32, f32) {
    let _ = CombineVariant::BooguResidualCfgNegated;
    (scale - 1.0, -1.0)
}

/// Direct residual difference weight and velocity negation sign `(residual_weight, -1.0)` for
/// Boogu Turbo (`PIPE-8`), where `guidance` is already a residual weight (default `0.0`) and
/// must not round-trip through `(1.0 + guidance) - 1.0`.
pub const fn boogu_turbo_residual_cfg_weights(residual_weight: f32) -> (f32, f32) {
    let _ = CombineVariant::BooguResidualCfgNegated;
    (residual_weight, -1.0)
}

// =================================================================================================
// GuidanceOps — the axis-parameterized backend op extension (sc-7437).
// =================================================================================================

/// The reduction/elementwise ops the guidance library needs beyond [`LatentOps`] (scale/add/sub/axpy).
/// Minimal by design — sized exactly against cfg_rescale + APG. The two reductions take an explicit
/// `(shape, axes)` (MLX/candle tensors carry their own shape and may ignore `shape`; the `Vec<f32>`
/// reference needs it) and return a result broadcast back to the FULL shape, so the library above
/// stays elementwise and never juggles keepdims/broadcasting.
pub trait GuidanceOps: LatentOps {
    /// Elementwise `a · b` (same shape).
    fn mul(&self, a: &Self::Latent, b: &Self::Latent) -> Result<Self::Latent>;
    /// Elementwise `a / b` (same shape; callers floor the denominator).
    fn div(&self, a: &Self::Latent, b: &Self::Latent) -> Result<Self::Latent>;
    /// Elementwise `max(x, s)`.
    fn clamp_min(&self, x: &Self::Latent, s: f32) -> Result<Self::Latent>;
    /// Elementwise `min(x, s)`.
    fn clamp_max(&self, x: &Self::Latent, s: f32) -> Result<Self::Latent>;
    /// Elementwise `sel > 0 ? a : b` (the cfg_rescale `torch.where(‖comb‖>0, …, 1)` guard).
    fn select_positive(
        &self,
        sel: &Self::Latent,
        a: &Self::Latent,
        b: &Self::Latent,
    ) -> Result<Self::Latent>;
    /// `sqrt(Σ x² over axes)`, broadcast back to full shape — the per-geometry L2 norm.
    fn norm_over(&self, x: &Self::Latent, shape: &[usize], axes: &[i32]) -> Result<Self::Latent>;
    /// `Σ (a · b) over axes`, broadcast back to full shape — the projection inner product.
    fn dot_over(
        &self,
        a: &Self::Latent,
        b: &Self::Latent,
        shape: &[usize],
        axes: &[i32],
    ) -> Result<Self::Latent>;
}

/// `c · ones_like(x)` for `c ≥ 0` — a full-shape constant tensor built without a dedicated op
/// (`max(0·x, c)`). Used for the scalar numerators (`norm_threshold`, `1.0`) the reductions divide.
fn const_like<G: GuidanceOps>(g: &G, x: &G::Latent, c: f32) -> Result<G::Latent> {
    debug_assert!(c >= 0.0, "const_like only builds non-negative constants");
    g.clamp_min(&g.scale(x, 0.0)?, c)
}

// =================================================================================================
// cfg — the plain combine.
// =================================================================================================

/// Plain classifier-free guidance: `uncond + scale·(cond − uncond)`. Axis-agnostic.
pub fn cfg<G: GuidanceOps>(
    g: &G,
    cond: &G::Latent,
    uncond: &G::Latent,
    scale: f32,
) -> Result<G::Latent> {
    let diff = g.sub(cond, uncond)?;
    g.axpy(1.0, uncond, scale, &diff)
}

/// Linearly-weighted classifier-free guidance combine (`PIPE-8`):
/// `scale·cond + (1 − scale)·uncond`.
///
/// Algebraically equivalent to [`cfg()`] (`uncond + scale·(cond − uncond)`), but preserves the
/// exact `scale·cond + (1 − scale)·uncond` floating-point evaluation order required for
/// bit-exact parity (`AP13 class (a)`) on families such as Ideogram 4's asymmetric two-DiT CFG.
pub fn cfg_linear_blend<L: LatentOps>(
    ops: &L,
    cond: &L::Latent,
    uncond: &L::Latent,
    scale: f32,
) -> Result<L::Latent> {
    ops.axpy(scale, cond, 1.0 - scale, uncond)
}

// =================================================================================================
// Perturbed-Attention Guidance (PAG) combine (SW-7173).
// =================================================================================================

/// Perturbed-Attention Guidance (PAG) tensor-neutral combine:
/// `eps_base + pag_scale · (eps_cond − eps_perturbed)`.
///
/// - **2-pass (guidance-distilled / CFG=1 / DMD):** pass `eps_base = eps_cond`, yielding
///   `eps_cond + pag_scale · (eps_cond − eps_perturbed)`.
/// - **3-pass (CFG + PAG):** pass `eps_base = eps_cfg`, yielding
///   `eps_cfg + pag_scale · (eps_cond − eps_perturbed)`.
/// - **Zero-scale identity:** `pag_scale == 0.0` returns `eps_base.clone()` directly.
pub fn pag_apply<L: LatentOps>(
    ops: &L,
    eps_base: &L::Latent,
    eps_cond: &L::Latent,
    eps_perturbed: &L::Latent,
    pag_scale: f32,
) -> Result<L::Latent> {
    if !pag_scale.is_finite() || pag_scale < 0.0 {
        return Err(crate::Error::Msg(format!(
            "pag_apply: pag_scale must be finite and >= 0 (got {pag_scale})"
        )));
    }
    if pag_scale == 0.0 {
        return Ok(eps_base.clone());
    }
    let diff = ops.sub(eps_cond, eps_perturbed)?;
    ops.axpy(1.0, eps_base, pag_scale, &diff)
}

/// Pure FP32 slice Perturbed-Attention Guidance combine:
/// `eps_base + pag_scale · (eps_cond − eps_perturbed)`.
pub fn pag_apply_slice(
    eps_base: &[f32],
    eps_cond: &[f32],
    eps_perturbed: &[f32],
    pag_scale: f32,
) -> Result<Vec<f32>> {
    gen_core_pag_policy::pag_apply_slice(eps_base, eps_cond, eps_perturbed, pag_scale)
        .map_err(|e| crate::Error::Msg(e.to_string()))
}

// =================================================================================================
// cfg_rescale — Lin et al. norm-rescaled CFG (port of mlx-gen-lens/src/schedule.rs:58-74).
// =================================================================================================

/// Norm-rescaled CFG: `comb = cfg(...)`, then rescale `comb` to carry `cond`'s L2 norm over `axes`:
/// `comb · (‖cond‖ / max(‖comb‖, 1e-12))`, with the `where(‖comb‖>0, …, 1)` guard. Lens reduces over
/// the channel axis (`[-1]`) for per-token `[B, seq, C]`; the geometry is the caller's `axes`.
pub fn cfg_rescale<G: GuidanceOps>(
    g: &G,
    cond: &G::Latent,
    uncond: &G::Latent,
    scale: f32,
    shape: &[usize],
    axes: &[i32],
) -> Result<G::Latent> {
    let comb = cfg(g, cond, uncond, scale)?;
    let cond_norm = g.norm_over(cond, shape, axes)?;
    let comb_norm = g.norm_over(&comb, shape, axes)?;
    let denom = g.clamp_min(&comb_norm, RESCALE_EPS)?;
    let ratio = g.div(&cond_norm, &denom)?;
    let ones = const_like(g, &comb_norm, 1.0)?;
    // scale = where(‖comb‖ > 0, ‖cond‖/max(‖comb‖, eps), 1).
    let rescale = g.select_positive(&comb_norm, &ratio, &ones)?;
    g.mul(&comb, &rescale)
}

// =================================================================================================
// cfg_zero_star — Fan et al. (2025) optimal-projection CFG-Zero* (`PIPE-8`, `PAT-1`).
// =================================================================================================

/// CFG-Zero* optimal-projection classifier-free guidance (Fan et al., 2025; `PIPE-8`, `PAT-1`):
///
/// Computes the optimal projection scalar
/// `s* = <cond, uncond> / max(‖uncond‖₂², 1e-8)` over `axes` (guarded to `0` where
/// `‖uncond‖₂² == 0`), scales `u_opt = s* · uncond`, and combines
/// `u_opt + scale · (cond − u_opt)`.
///
/// Built purely over existing [`GuidanceOps`] primitives (`dot_over`, `clamp_min`, `div`,
/// `select_positive`, `mul`, `sub`, `axpy`) so every backend adopts it with zero backend or
/// family-crate edits.
pub fn cfg_zero_star<G: GuidanceOps>(
    g: &G,
    cond: &G::Latent,
    uncond: &G::Latent,
    scale: f32,
    shape: &[usize],
    axes: &[i32],
) -> Result<G::Latent> {
    if axes.is_empty() {
        return Err(crate::Error::Unsupported(
            "cfg_zero_star: reduction axes must not be empty".into(),
        ));
    }
    if !scale.is_finite() {
        return Err(crate::Error::Unsupported(format!(
            "cfg_zero_star: guidance scale must be finite, got {scale}"
        )));
    }
    let dot_cu = g.dot_over(cond, uncond, shape, axes)?;
    let uncond_norm_sq = g.dot_over(uncond, uncond, shape, axes)?;
    let denom = g.clamp_min(&uncond_norm_sq, CFG_ZERO_STAR_EPS)?;
    let raw_alpha = g.div(&dot_cu, &denom)?;
    let zeros = const_like(g, &uncond_norm_sq, 0.0)?;
    let alpha = g.select_positive(&uncond_norm_sq, &raw_alpha, &zeros)?;
    let scaled_uncond = g.mul(uncond, &alpha)?;
    cfg(g, cond, &scaled_uncond, scale)
}

// =================================================================================================
// Named model-family guidance operators (`PIPE-8`): Qwen-Image L2 norm rescale & Boogu residual/negate.
// =================================================================================================

/// Qwen-Image per-token channel-axis (`[-1]`) L2 norm-rescaled True CFG (`PIPE-8`):
/// `comb = uncond + scale · (cond − uncond)`, rescaled per token by
/// `‖cond‖₂ / max(‖comb‖₂, 1e-12)` over axis `[-1]` (with the `where(‖comb‖₂ > 0, …, 1)` guard).
pub fn qwen_cfg_l2_rescale<G: GuidanceOps>(
    g: &G,
    cond: &G::Latent,
    uncond: &G::Latent,
    scale: f32,
    shape: &[usize],
) -> Result<G::Latent> {
    cfg_rescale(g, cond, uncond, scale, shape, &[-1])
}

/// Host FP32 slice reference for Qwen-Image per-token channel-axis (`[-1]`) L2 norm-rescaled True CFG (`PIPE-8`).
pub fn qwen_cfg_l2_rescale_slice(
    cond: &[f32],
    uncond: &[f32],
    scale: f32,
    tokens: usize,
    channels: usize,
) -> Result<Vec<f32>> {
    let expected = tokens.checked_mul(channels).ok_or_else(|| {
        crate::Error::Msg("qwen_cfg_l2_rescale_slice: token * channel overflow".into())
    })?;
    if cond.len() != expected || uncond.len() != expected {
        return Err(crate::Error::Msg(format!(
            "qwen_cfg_l2_rescale_slice: buffer len mismatch (cond={}, uncond={}, expected={expected})",
            cond.len(),
            uncond.len()
        )));
    }
    let cond_vec = cond.to_vec();
    let uncond_vec = uncond.to_vec();
    qwen_cfg_l2_rescale(
        &CpuLatentOps,
        &cond_vec,
        &uncond_vec,
        scale,
        &[1, tokens, channels],
    )
}

/// Boogu residual classifier-free guidance combine (`PIPE-8`):
/// `cond + (scale − 1) · (cond − uncond)` when `uncond` is present, or `cond` unchanged when unguided.
///
/// Algebraically equivalent to `uncond + scale · (cond − uncond)` in exact real arithmetic,
/// but written in residual form `cond + (scale − 1) · (cond − uncond)` to match Boogu's
/// model-dtype BF16/FP16 evaluation order prior to FP32 velocity negation.
pub fn boogu_cfg_combine<L: LatentOps>(
    ops: &L,
    cond: &L::Latent,
    uncond: Option<&L::Latent>,
    scale: f32,
) -> Result<L::Latent> {
    match uncond {
        Some(u) => {
            let diff = ops.sub(cond, u)?;
            ops.axpy(1.0, cond, scale - 1.0, &diff)
        }
        None => Ok(cond.clone()),
    }
}

/// Boogu velocity negation (`PIPE-8`): negates the transformer's raw prediction (`-pred`)
/// so the standard flow-Euler update `x + dt · v` integrates along the reverse-time flow trajectory.
pub fn boogu_negate_velocity<L: LatentOps>(ops: &L, pred: &L::Latent) -> Result<L::Latent> {
    ops.scale(pred, -1.0)
}

/// Boogu combined residual CFG + velocity negation operator (`PIPE-8`):
/// computes `-(cond + (scale − 1) · (cond − uncond))` (or `-cond` when unguided).
pub fn boogu_guided_negated_velocity<L: LatentOps>(
    ops: &L,
    cond: &L::Latent,
    uncond: Option<&L::Latent>,
    scale: f32,
) -> Result<L::Latent> {
    let guided = boogu_cfg_combine(ops, cond, uncond, scale)?;
    boogu_negate_velocity(ops, &guided)
}

// =================================================================================================
// APG — the full surface originally ported from the (since-retired) Bernini provider.
// =================================================================================================

/// Persistent momentum accumulator for one APG stream (mirrors upstream `MomentumBuffer`). Allocate
/// one per guidance term BEFORE the denoise loop so the running average carries across steps.
pub struct MomentumBuffer<L> {
    momentum: f32,
    running: Option<L>,
}

impl<L: Clone> MomentumBuffer<L> {
    pub fn new(momentum: f32) -> Self {
        Self {
            momentum,
            running: None,
        }
    }

    /// Clear accumulated APG momentum history across a geometry-changing or re-noise phase boundary (`PIPE-3`).
    pub fn reset(&mut self) {
        self.running = None;
    }

    /// Whether the momentum accumulator currently has no stored running state.
    pub fn is_empty(&self) -> bool {
        self.running.is_none()
    }

    /// Borrow the current running momentum tensor, if any.
    pub fn running(&self) -> Option<&L> {
        self.running.as_ref()
    }

    /// Compute `diff + momentum·running` read-only without mutating the stored accumulator (`PIPE-3`, `PIPE-4`).
    pub fn preview_update<G: GuidanceOps<Latent = L>>(&self, g: &G, diff: &L) -> Result<L> {
        match &self.running {
            Some(r) => g.axpy(1.0, diff, self.momentum, r),
            None => Ok(diff.clone()),
        }
    }

    /// `running = diff + momentum·running`; the first call (running = 0) returns `diff` unchanged.
    pub fn update<G: GuidanceOps<Latent = L>>(&mut self, g: &G, diff: &L) -> Result<L> {
        let ra = self.preview_update(g, diff)?;
        self.running = Some(ra.clone());
        Ok(ra)
    }
}

/// Read-only single-condition APG evaluation for boundary endpoint clean-estimate evaluation (`PIPE-3`, `PIPE-4`):
/// computes `uncond + scale · normalize_diff(cond − uncond, base = cond)` using [`MomentumBuffer::preview_update`]
/// so the persistent `MomentumBuffer` state is left completely untouched.
#[allow(clippy::too_many_arguments)]
pub fn normalized_guidance_readonly<G: GuidanceOps>(
    g: &G,
    cond: &G::Latent,
    uncond: &G::Latent,
    scale: f32,
    buf: Option<&MomentumBuffer<G::Latent>>,
    eta: f32,
    norm_threshold: f32,
    shape: &[usize],
    axes: &[i32],
) -> Result<G::Latent> {
    let diff = g.sub(cond, uncond)?;
    let mut diff = match buf {
        Some(b) => b.preview_update(g, &diff)?,
        None => diff,
    };
    if norm_threshold > 0.0 {
        let dn = g.norm_over(&diff, shape, axes)?;
        let num = const_like(g, &dn, norm_threshold)?;
        let scale_clamp = g.clamp_max(&g.div(&num, &dn)?, 1.0)?;
        diff = g.mul(&diff, &scale_clamp)?;
    }
    let bn = g.clamp_min(&g.norm_over(cond, shape, axes)?, NORMALIZE_EPS)?;
    let v1 = g.div(cond, &bn)?;
    let coeff = g.dot_over(&diff, &v1, shape, axes)?;
    let parallel = g.mul(&coeff, &v1)?;
    let orthogonal = g.sub(&diff, &parallel)?;
    let nd = g.axpy(1.0, &orthogonal, eta, &parallel)?;
    g.axpy(1.0, uncond, scale, &nd)
}

/// The APG core: momentum → norm-clamp → orthogonal/parallel projection against `base`, returning
/// `orthogonal + eta·parallel`. `base` is the conditional prediction (the projection reference).
#[allow(clippy::too_many_arguments)]
fn normalize_diff<G: GuidanceOps>(
    g: &G,
    diff: &G::Latent,
    base: &G::Latent,
    buf: Option<&mut MomentumBuffer<G::Latent>>,
    eta: f32,
    norm_threshold: f32,
    shape: &[usize],
    axes: &[i32],
) -> Result<G::Latent> {
    let mut diff = match buf {
        Some(b) => b.update(g, diff)?,
        None => diff.clone(),
    };
    if norm_threshold > 0.0 {
        // scale = min(1, norm_threshold / ‖diff‖).
        let dn = g.norm_over(&diff, shape, axes)?;
        let num = const_like(g, &dn, norm_threshold)?;
        let scale = g.clamp_max(&g.div(&num, &dn)?, 1.0)?;
        diff = g.mul(&diff, &scale)?;
    }
    // Unit base direction (F.normalize): base / max(‖base‖, eps).
    let bn = g.clamp_min(&g.norm_over(base, shape, axes)?, NORMALIZE_EPS)?;
    let v1 = g.div(base, &bn)?;
    // parallel = (diff·v1)·v1; orthogonal = diff − parallel; out = orthogonal + eta·parallel.
    let coeff = g.dot_over(&diff, &v1, shape, axes)?;
    let parallel = g.mul(&coeff, &v1)?;
    let orthogonal = g.sub(&diff, &parallel)?;
    g.axpy(1.0, &orthogonal, eta, &parallel)
}

/// Single-condition APG: `uncond + scale · normalize_diff(cond − uncond, base = cond)`. With
/// `eta = 1`, `norm_threshold = 0`, and no momentum this is exactly plain [`cfg()`].
#[allow(clippy::too_many_arguments)]
pub fn normalized_guidance<G: GuidanceOps>(
    g: &G,
    cond: &G::Latent,
    uncond: &G::Latent,
    scale: f32,
    buf: Option<&mut MomentumBuffer<G::Latent>>,
    eta: f32,
    norm_threshold: f32,
    shape: &[usize],
    axes: &[i32],
) -> Result<G::Latent> {
    let diff = g.sub(cond, uncond)?;
    let nd = normalize_diff(g, &diff, cond, buf, eta, norm_threshold, shape, axes)?;
    g.axpy(1.0, uncond, scale, &nd)
}

/// Chained APG over an ordered list of predictions (`normalized_guidance_chain`). Accumulates
/// `result = uncond + Σ_i scales[i] · normalize_diff(preds[i] − bases[i], base = preds[i])`, where
/// `bases = [uncond, preds[0], preds[1], …]`, each term with its own momentum buffer + norm threshold.
#[allow(clippy::too_many_arguments)]
pub fn normalized_guidance_chain<G: GuidanceOps>(
    g: &G,
    uncond: &G::Latent,
    preds: &[G::Latent],
    scales: &[f32],
    bufs: &mut [MomentumBuffer<G::Latent>],
    eta: f32,
    norm_thresholds: &[f32],
    shape: &[usize],
    axes: &[i32],
) -> Result<G::Latent> {
    // The per-prediction parallel arrays (scales / bufs / norm_thresholds) must each be as long as
    // `preds`; a short slice would panic on the `[i]` indexing below.
    if scales.len() != preds.len()
        || bufs.len() != preds.len()
        || norm_thresholds.len() != preds.len()
    {
        return Err(crate::Error::Msg(format!(
            "normalized_guidance_chain: preds={} but scales={} bufs={} norm_thresholds={} (all must match)",
            preds.len(),
            scales.len(),
            bufs.len(),
            norm_thresholds.len()
        )));
    }
    let mut result = uncond.clone();
    for (i, cond) in preds.iter().enumerate() {
        let base_prev = if i == 0 { uncond } else { &preds[i - 1] };
        let diff = g.sub(cond, base_prev)?;
        let nd = normalize_diff(
            g,
            &diff,
            cond,
            Some(&mut bufs[i]),
            eta,
            norm_thresholds[i],
            shape,
            axes,
        )?;
        result = g.axpy(1.0, &result, scales[i], &nd)?;
    }
    Ok(result)
}

/// The v-space APG delta projection (Bernini `apg_delta`): project `delta` onto `reference` over the
/// caller's `axes` (the reference uses the whole flattened tensor per batch element) and recombine
/// with fixed parallel/orthogonal scales:
/// `proj = (delta·ref)/max(‖ref‖², eps)·ref`; `out = parallel_scale·proj + orthogonal_scale·(delta − proj)`.
pub fn apg_delta<G: GuidanceOps>(
    g: &G,
    delta: &G::Latent,
    reference: &G::Latent,
    parallel_scale: f32,
    orthogonal_scale: f32,
    shape: &[usize],
    axes: &[i32],
) -> Result<G::Latent> {
    // ‖ref‖² = dot(ref, ref); coeff = (delta·ref)/max(‖ref‖², eps).
    let ref_dot = g.dot_over(reference, reference, shape, axes)?;
    let ref_norm_sq = g.clamp_min(&ref_dot, APG_DELTA_EPS)?;
    let coeff = g.div(&g.dot_over(delta, reference, shape, axes)?, &ref_norm_sq)?;
    let parallel = g.mul(&coeff, reference)?;
    let orthogonal = g.sub(delta, &parallel)?;
    g.axpy(parallel_scale, &parallel, orthogonal_scale, &orthogonal)
}

// =================================================================================================
// Shared Guidance Operator Dispatch Seam (`PIPE-8`, `SW-7047`, `PAT-1` zero-family-edit enabler)
// =================================================================================================

/// Parameters for shared [`apply_guidance_operator`] / [`combine_pass_guidance`] dispatch
/// (`PIPE-8`, `PAT-1`).
///
/// Centralizing guidance combination behind this descriptor lets `ComposedPassPlan::guidance_operator`
/// route through one shared backend-neutral helper so adding a new [`GuidanceOperator`] variant and
/// [`crate::FeatureSpec`] works across supported routes with zero family-crate edits.
pub struct GuidanceCombineParams<'a, L> {
    /// Classifier-free guidance scale (`1.0` = unguided identity for plain CFG).
    pub scale: f32,
    /// Full tensor shape (used by host `CpuLatentOps` reductions; MLX/Candle read tensor metadata).
    pub shape: &'a [usize],
    /// Reduction axes for norm-rescaled and APG operators (default `&[-1]`).
    pub axes: &'a [i32],
    /// Optional persistent APG momentum accumulator for [`GuidanceOperator::Apg`].
    pub apg_momentum: Option<&'a mut MomentumBuffer<L>>,
    /// APG parallel weight `eta` (default `0.0`).
    pub apg_eta: f32,
    /// APG norm clamp threshold (default `0.0`, disabled).
    pub apg_norm_threshold: f32,
    /// Optional perturbed prediction for [`GuidanceOperator::Pag`].
    pub perturbed: Option<&'a L>,
    /// Optional explicit PAG scale (defaults to `scale` when `None`).
    pub pag_scale: Option<f32>,
}

impl<'a, L> GuidanceCombineParams<'a, L> {
    /// Default parameters for `(scale, shape)` with channel-axis (`&[-1]`) reductions.
    #[must_use]
    pub fn new(scale: f32, shape: &'a [usize]) -> Self {
        Self {
            scale,
            shape,
            axes: &[-1],
            apg_momentum: None,
            apg_eta: 0.0,
            apg_norm_threshold: 0.0,
            perturbed: None,
            pag_scale: None,
        }
    }

    #[must_use]
    pub fn with_axes(mut self, axes: &'a [i32]) -> Self {
        self.axes = axes;
        self
    }

    #[must_use]
    pub fn with_apg(
        mut self,
        momentum: Option<&'a mut MomentumBuffer<L>>,
        eta: f32,
        norm_threshold: f32,
    ) -> Self {
        self.apg_momentum = momentum;
        self.apg_eta = eta;
        self.apg_norm_threshold = norm_threshold;
        self
    }

    #[must_use]
    pub fn with_perturbed(mut self, perturbed: &'a L, pag_scale: Option<f32>) -> Self {
        self.perturbed = Some(perturbed);
        self.pag_scale = pag_scale;
        self
    }
}

/// Dispatch one [`GuidanceOperator`] through the shared [`GuidanceOps`] combiner (`PIPE-8`, `PAT-1`).
///
/// - [`GuidanceOperator::PlainCfg`] / [`GuidanceOperator::CfgPp`]: `uncond + scale · (cond − uncond)`
///   when `uncond` is present, or `cond` verbatim when unguided.
/// - [`GuidanceOperator::CfgRescale`]: axis-parameterized Lin et al. L2 norm-rescaled CFG.
/// - [`GuidanceOperator::QwenChannelL2NormRescale`]: channel-axis (`[-1]`) True-CFG L2 norm rescale.
/// - [`GuidanceOperator::BooguResidualCfgNegated`]: residual CFG + negated velocity (`-(cond + (scale - 1)·(cond - uncond))`).
/// - [`GuidanceOperator::Apg`]: Adaptive Projected Guidance (`normalized_guidance`).
/// - [`GuidanceOperator::Pag`]: Perturbed-Attention Guidance (`pag_apply` over optional CFG base).
pub fn apply_guidance_operator<G: GuidanceOps>(
    g: &G,
    operator: GuidanceOperator,
    cond: &G::Latent,
    uncond: Option<&G::Latent>,
    params: GuidanceCombineParams<'_, G::Latent>,
) -> Result<G::Latent> {
    if !params.scale.is_finite() {
        return Err(crate::Error::Unsupported(format!(
            "apply_guidance_operator({}): guidance scale must be finite, got {}",
            operator.name(),
            params.scale
        )));
    }
    if !params.apg_eta.is_finite() {
        return Err(crate::Error::Unsupported(format!(
            "apply_guidance_operator({}): apg_eta must be finite, got {}",
            operator.name(),
            params.apg_eta
        )));
    }
    if !params.apg_norm_threshold.is_finite() {
        return Err(crate::Error::Unsupported(format!(
            "apply_guidance_operator({}): apg_norm_threshold must be finite, got {}",
            operator.name(),
            params.apg_norm_threshold
        )));
    }
    if let Some(pag_scale) = params.pag_scale {
        if !pag_scale.is_finite() {
            return Err(crate::Error::Unsupported(format!(
                "apply_guidance_operator({}): pag_scale must be finite, got {}",
                operator.name(),
                pag_scale
            )));
        }
    }
    match operator {
        GuidanceOperator::PlainCfg | GuidanceOperator::CfgPp => match uncond {
            Some(u) => cfg(g, cond, u, params.scale),
            None => Ok(cond.clone()),
        },
        GuidanceOperator::CfgRescale => match uncond {
            Some(u) => cfg_rescale(g, cond, u, params.scale, params.shape, params.axes),
            None => Ok(cond.clone()),
        },
        GuidanceOperator::QwenChannelL2NormRescale => match uncond {
            Some(u) => qwen_cfg_l2_rescale(g, cond, u, params.scale, params.shape),
            None => Ok(cond.clone()),
        },
        GuidanceOperator::BooguResidualCfgNegated => {
            boogu_guided_negated_velocity(g, cond, uncond, params.scale)
        }
        GuidanceOperator::Apg => match uncond {
            Some(u) => normalized_guidance(
                g,
                cond,
                u,
                params.scale,
                params.apg_momentum,
                params.apg_eta,
                params.apg_norm_threshold,
                params.shape,
                params.axes,
            ),
            None => Ok(cond.clone()),
        },
        GuidanceOperator::Pag => {
            let perturbed = params.perturbed.ok_or_else(|| {
                crate::Error::Unsupported(
                    "GuidanceOperator::Pag requires a perturbed prediction".into(),
                )
            })?;
            let base = match uncond {
                Some(u) => cfg(g, cond, u, params.scale)?,
                None => cond.clone(),
            };
            let pag_scale = params.pag_scale.unwrap_or(params.scale);
            pag_apply(g, &base, cond, perturbed, pag_scale)
        }
        GuidanceOperator::CfgZeroStar => match uncond {
            Some(u) => cfg_zero_star(g, cond, u, params.scale, params.shape, params.axes),
            None => Ok(cond.clone()),
        },
    }
}

/// Dispatch `ComposedPassPlan::guidance_operator` (falling back to `default_operator` when `None`)
/// through [`apply_guidance_operator`] (`PIPE-8`, `SW-7047`, `PAT-1`).
pub fn combine_pass_guidance<G: GuidanceOps>(
    g: &G,
    pass_operator: Option<GuidanceOperator>,
    default_operator: GuidanceOperator,
    cond: &G::Latent,
    uncond: Option<&G::Latent>,
    params: GuidanceCombineParams<'_, G::Latent>,
) -> Result<G::Latent> {
    apply_guidance_operator(
        g,
        pass_operator.unwrap_or(default_operator),
        cond,
        uncond,
        params,
    )
}

// =================================================================================================
// CpuLatentOps reference impl of GuidanceOps (host-only proof; the arithmetic real backends match).
// =================================================================================================

use crate::sampling::CpuLatentOps;

/// Row-major strides for a shape.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Σ `data` over `axes`, broadcast back to the full shape: every element receives the sum of its
/// reduction group (the elements sharing its coordinates on the non-reduced axes). O(n·ndim) — a
/// host reference, not a hot path.
fn sum_over_broadcast(data: &[f32], shape: &[usize], axes: &[i32]) -> Result<Vec<f32>> {
    let ndim = shape.len();
    let total: usize = shape.iter().product();
    if data.len() != total {
        return Err(crate::Error::Msg(format!(
            "sum_over_broadcast: data len {} != product(shape) {total}",
            data.len()
        )));
    }
    let st = strides(shape);
    // Normalize axes to a reduced-axis mask, rejecting any axis outside `[-ndim, ndim)`.
    let mut reduced = vec![false; ndim];
    for &ax in axes {
        let a = if ax < 0 { ax + ndim as i32 } else { ax };
        if a < 0 || a as usize >= ndim {
            return Err(crate::Error::Msg(format!(
                "sum_over_broadcast: axis {ax} out of range for {ndim}-D shape"
            )));
        }
        reduced[a as usize] = true;
    }
    // Map each flat index to its group-representative flat index (reduced coords zeroed).
    let group_rep = |flat: usize| -> usize {
        let mut rep = 0usize;
        for d in 0..ndim {
            if !reduced[d] {
                let coord = (flat / st[d]) % shape[d];
                rep += coord * st[d];
            }
        }
        rep
    };
    let mut group_sum = vec![0.0f64; total];
    for (flat, &v) in data.iter().enumerate() {
        group_sum[group_rep(flat)] += v as f64;
    }
    Ok((0..total)
        .map(|flat| group_sum[group_rep(flat)] as f32)
        .collect())
}

/// Backend dtype and L1 reductions used by normalized attention guidance.
pub trait NagOps: GuidanceOps {
    fn nag_shape_matches(&self, x: &Self::Latent, shape: &[usize]) -> bool;
    fn float32(&self, x: &Self::Latent) -> Result<Self::Latent>;
    fn cast_like(&self, x: &Self::Latent, like: &Self::Latent) -> Result<Self::Latent>;
    fn channel_l1(&self, x: &Self::Latent, shape: &[usize]) -> Result<Self::Latent>;
}

/// Equations 7–10 of Chen et al. (arXiv:2505.21179). Each row contains the
/// concatenated attention heads of one target query, before gating or output projection.
pub fn normalized_attention_guidance<L: NagOps>(
    ops: &L,
    positive: &L::Latent,
    negative: &L::Latent,
    shape: &[usize],
    config: &crate::NagConfig,
) -> Result<L::Latent> {
    config
        .validate()
        .map_err(|e| crate::Error::Msg(e.to_string()))?;
    if !config.is_active() {
        return Ok(positive.clone());
    }
    if shape.is_empty()
        || shape.contains(&0)
        || !ops.nag_shape_matches(positive, shape)
        || !ops.nag_shape_matches(negative, shape)
    {
        return Err(crate::Error::Msg(
            "NAG requires matching nonempty attention shapes".into(),
        ));
    }
    let pos = ops.float32(positive)?;
    let delta = ops.sub(&pos, &ops.float32(negative)?)?;
    let guided = ops.axpy(1.0, &pos, config.phi, &delta)?;
    drop(delta);
    let pos_norm = ops.clamp_min(&ops.channel_l1(&pos, shape)?, f32::EPSILON)?;
    let guided_norm = ops.clamp_min(&ops.channel_l1(&guided, shape)?, f32::EPSILON)?;
    let ratio = ops.div(&guided_norm, &pos_norm)?;
    let scale = ops.div(&ops.clamp_max(&ratio, config.tau)?, &ratio)?;
    let normalized = ops.mul(&guided, &scale)?;
    let result = ops.axpy(config.alpha, &normalized, 1.0 - config.alpha, &pos)?;
    ops.cast_like(&result, positive)
}

impl NagOps for CpuLatentOps {
    fn nag_shape_matches(&self, x: &Vec<f32>, shape: &[usize]) -> bool {
        shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(x.len())
    }
    fn float32(&self, x: &Vec<f32>) -> Result<Vec<f32>> {
        Ok(x.clone())
    }
    fn cast_like(&self, x: &Vec<f32>, _: &Vec<f32>) -> Result<Vec<f32>> {
        Ok(x.clone())
    }
    fn channel_l1(&self, x: &Vec<f32>, shape: &[usize]) -> Result<Vec<f32>> {
        let width = shape[shape.len() - 1];
        Ok(x.chunks_exact(width)
            .flat_map(|row| std::iter::repeat_n(row.iter().map(|v| v.abs()).sum::<f32>(), width))
            .collect())
    }
}

impl GuidanceOps for CpuLatentOps {
    fn mul(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
        debug_assert_eq!(a.len(), b.len(), "GuidanceOps::mul shape mismatch");
        Ok(a.iter().zip(b).map(|(&x, &y)| x * y).collect())
    }

    fn div(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
        debug_assert_eq!(a.len(), b.len(), "GuidanceOps::div shape mismatch");
        Ok(a.iter().zip(b).map(|(&x, &y)| x / y).collect())
    }

    fn clamp_min(&self, x: &Vec<f32>, s: f32) -> Result<Vec<f32>> {
        Ok(x.iter().map(|&v| v.max(s)).collect())
    }

    fn clamp_max(&self, x: &Vec<f32>, s: f32) -> Result<Vec<f32>> {
        Ok(x.iter().map(|&v| v.min(s)).collect())
    }

    fn select_positive(&self, sel: &Vec<f32>, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
        debug_assert!(
            sel.len() == a.len() && a.len() == b.len(),
            "select shape mismatch"
        );
        Ok((0..sel.len())
            .map(|i| if sel[i] > 0.0 { a[i] } else { b[i] })
            .collect())
    }

    fn norm_over(&self, x: &Vec<f32>, shape: &[usize], axes: &[i32]) -> Result<Vec<f32>> {
        let sq: Vec<f32> = x.iter().map(|&v| v * v).collect();
        Ok(sum_over_broadcast(&sq, shape, axes)?
            .into_iter()
            .map(|s| s.sqrt())
            .collect())
    }

    fn dot_over(
        &self,
        a: &Vec<f32>,
        b: &Vec<f32>,
        shape: &[usize],
        axes: &[i32],
    ) -> Result<Vec<f32>> {
        debug_assert_eq!(a.len(), b.len(), "GuidanceOps::dot_over shape mismatch");
        let prod: Vec<f32> = a.iter().zip(b).map(|(&x, &y)| x * y).collect();
        sum_over_broadcast(&prod, shape, axes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPS: CpuLatentOps = CpuLatentOps;

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn ramp(n: usize, seed: i32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as i32 * 7 + seed * 13) % 11) as f32 - 5.0)
            .collect()
    }

    #[test]
    fn method_names_round_trip() {
        for m in GuidanceMethod::ALL {
            assert_eq!(GuidanceMethod::from_name(m.name()), Some(m));
        }
        assert_eq!(GuidanceMethod::from_name("nope"), None);
    }

    #[test]
    fn sum_over_broadcast_geometries() {
        // [C=2, H=2] tensor, values 1..=4 row-major: [[1,2],[3,4]].
        let data = vec![1.0_f32, 2.0, 3.0, 4.0];
        let shape = [2usize, 2];
        // Reduce channel axis 0 (per-column): col0=1+3=4, col1=2+4=6 → broadcast [[4,6],[4,6]].
        assert_eq!(
            sum_over_broadcast(&data, &shape, &[0]).unwrap(),
            vec![4.0, 6.0, 4.0, 6.0]
        );
        // Reduce last axis -1 (per-row): row0=3, row1=7 → [[3,3],[7,7]].
        assert_eq!(
            sum_over_broadcast(&data, &shape, &[-1]).unwrap(),
            vec![3.0, 3.0, 7.0, 7.0]
        );
        // Whole-flattened: 10 everywhere.
        assert_eq!(
            sum_over_broadcast(&data, &shape, &[0, 1]).unwrap(),
            vec![10.0; 4]
        );
        // Out-of-range axis → typed error, not a panic.
        assert!(sum_over_broadcast(&data, &shape, &[2]).is_err());
        assert!(sum_over_broadcast(&data, &shape, &[-3]).is_err());
    }

    #[test]
    fn nag_reduces_concatenated_channels_in_fp32() {
        let positive = vec![1.0, -2.0, 0.0, 0.0];
        let negative = vec![0.0, 2.0, 0.0, 0.0];
        let mut config = crate::NagConfig {
            negative_prompt: "blur".into(),
            phi: 2.0,
            tau: 1.0,
            alpha: 0.5,
        };
        let guided =
            normalized_attention_guidance(&OPS, &positive, &negative, &[2, 2], &config).unwrap();
        assert!(guided.iter().all(|v| v.is_finite()));
        let floor =
            normalized_attention_guidance(&OPS, &vec![0.0], &vec![1.0], &[1], &config).unwrap();
        assert_eq!(floor, vec![-0.5 * f32::EPSILON]);
        assert!(max_abs(&guided, &[0.5 + 4.5 / 13.0, -1.0 - 15.0 / 13.0, 0.0, 0.0]) < 1e-6);
        assert!(
            normalized_attention_guidance(&OPS, &positive, &vec![0.0], &[2, 2], &config).is_err()
        );
        config.phi = 0.0;
        let bits = vec![f32::from_bits(0x80000000), 7.0];
        assert_eq!(
            normalized_attention_guidance(&OPS, &bits, &vec![], &[], &config).unwrap()[0].to_bits(),
            bits[0].to_bits()
        );
    }

    #[test]
    fn cfg_is_plain_combine() {
        let cond = ramp(8, 1);
        let uncond = ramp(8, 2);
        let got = cfg(&OPS, &cond, &uncond, 4.0).unwrap();
        let want: Vec<f32> = cond
            .iter()
            .zip(&uncond)
            .map(|(&c, &u)| u + 4.0 * (c - u))
            .collect();
        assert!(max_abs(&got, &want) < 1e-6);
    }

    #[test]
    fn cfg_rescale_matches_hand_reference_per_token() {
        // [B=1, seq=2, C=2]; rescale over channel axis -1 (Lens geometry).
        let shape = [1usize, 2, 2];
        let cond = vec![3.0_f32, 4.0, 1.0, 0.0]; // token0 norm 5, token1 norm 1
        let uncond = vec![0.0_f32, 0.0, 0.0, 0.0];
        let scale = 2.0_f32;
        let got = cfg_rescale(&OPS, &cond, &uncond, scale, &shape, &[-1]).unwrap();
        // comb = 2·cond; ‖comb‖ per token = 2·‖cond‖; rescale = ‖cond‖/‖comb‖ = 0.5 → comb·0.5 = cond.
        assert!(
            max_abs(&got, &cond) < 1e-5,
            "rescale should restore cond's norm"
        );
    }

    #[test]
    fn cfg_rescale_zero_comb_guards_to_one() {
        // cond non-zero but comb == 0 (scale 0) → where(‖comb‖>0,…,1) keeps comb (== 0) unscaled.
        let shape = [1usize, 1, 3];
        let cond = vec![1.0_f32, 2.0, 2.0];
        let uncond = vec![0.0_f32, 0.0, 0.0];
        let got = cfg_rescale(&OPS, &cond, &uncond, 0.0, &shape, &[-1]).unwrap();
        assert!(
            max_abs(&got, &uncond) < 1e-6,
            "zero comb must stay zero, not divide"
        );
    }

    /// Bernini's own invariant, backend-neutral: apg @ eta=1, nt=0, no momentum == plain CFG.
    #[test]
    fn apg_reduces_to_plain_cfg() {
        for axes in [&[0i32][..], &[-1i32][..], &[0i32, 1][..]] {
            let shape = [2usize, 3];
            let cond = ramp(6, 3);
            let uncond = ramp(6, 4);
            let got = normalized_guidance(&OPS, &cond, &uncond, 4.0, None, 1.0, 0.0, &shape, axes)
                .unwrap();
            let want = cfg(&OPS, &cond, &uncond, 4.0).unwrap();
            assert!(
                max_abs(&got, &want) < 1e-4,
                "apg(eta=1,nt=0) != cfg for axes {axes:?}"
            );
        }
    }

    #[test]
    fn apg_eta0_is_orthogonal_to_base() {
        // eta=0 ⇒ nd ⟂ cond: (nd · cond) over the reduction axis ≈ 0.
        let shape = [4usize, 2];
        let cond = ramp(8, 3);
        let uncond = ramp(8, 5);
        let diff: Vec<f32> = cond.iter().zip(&uncond).map(|(&c, &u)| c - u).collect();
        let nd = normalize_diff(&OPS, &diff, &cond, None, 0.0, 0.0, &shape, &[-1]).unwrap();
        let dot = OPS.dot_over(&nd, &cond, &shape, &[-1]).unwrap();
        assert!(
            dot.iter().all(|&v| v.abs() < 1e-3),
            "eta=0 residual {dot:?}"
        );
    }

    #[test]
    fn apg_norm_threshold_clamps() {
        // Large diff, small threshold, eta=1, base=diff ⇒ nd's per-group norm ≤ threshold.
        let shape = [4usize, 2];
        let cond = ramp(8, 5).iter().map(|&v| v * 100.0).collect::<Vec<_>>();
        let diff: Vec<f32> = cond.clone(); // uncond = 0 ⇒ diff = cond
        let nd = normalize_diff(&OPS, &diff, &cond, None, 1.0, 2.0, &shape, &[-1]).unwrap();
        let norms = OPS.norm_over(&nd, &shape, &[-1]).unwrap();
        assert!(
            norms.iter().all(|&n| n <= 2.0 + 1e-3),
            "clamped norm {norms:?}"
        );
    }

    #[test]
    fn momentum_accumulates() {
        let mut buf = MomentumBuffer::new(-0.5);
        let d1 = ramp(6, 6);
        let r1 = buf.update(&OPS, &d1).unwrap();
        assert!(max_abs(&r1, &d1) < 1e-6, "first update returns diff");
        let d2 = ramp(6, 7);
        let r2 = buf.update(&OPS, &d2).unwrap();
        let want: Vec<f32> = d2.iter().zip(&d1).map(|(&a, &b)| a - 0.5 * b).collect();
        assert!(max_abs(&r2, &want) < 1e-5, "running = d2 - 0.5·d1");
    }

    #[test]
    fn apg_delta_orthogonal_plus_parallel_scales() {
        // delta ∥ reference ⇒ pure parallel: out = parallel_scale·delta.
        let shape = [1usize, 4];
        let reference = vec![1.0_f32, 2.0, 3.0, 4.0];
        let delta: Vec<f32> = reference.iter().map(|&v| 3.0 * v).collect(); // delta = 3·ref
        let got = apg_delta(&OPS, &delta, &reference, 0.2, 1.0, &shape, &[-1]).unwrap();
        let want: Vec<f32> = delta.iter().map(|&v| 0.2 * v).collect();
        assert!(
            max_abs(&got, &want) < 1e-4,
            "parallel delta → parallel_scale·delta"
        );
    }

    #[test]
    fn chain_equals_sequential_single_terms() {
        // Two-term chain with eta=1, nt=0, no momentum effect on first call: result =
        // uncond + s0·(p0−uncond) + s1·(p1−p0) (each normalize_diff reduces to its diff).
        let shape = [2usize, 3];
        let uncond = ramp(6, 1);
        let p0 = ramp(6, 2);
        let p1 = ramp(6, 3);
        let mut bufs = vec![MomentumBuffer::new(0.0), MomentumBuffer::new(0.0)];
        let got = normalized_guidance_chain(
            &OPS,
            &uncond,
            &[p0.clone(), p1.clone()],
            &[2.0, 1.5],
            &mut bufs,
            1.0,
            &[0.0, 0.0],
            &shape,
            &[-1],
        )
        .unwrap();
        let want: Vec<f32> = (0..6)
            .map(|i| uncond[i] + 2.0 * (p0[i] - uncond[i]) + 1.5 * (p1[i] - p0[i]))
            .collect();
        assert!(max_abs(&got, &want) < 1e-4, "chain != sequential terms");
    }

    #[test]
    fn pag_apply_two_pass_three_pass_and_zero_scale_identity() {
        let cond = ramp(8, 1);
        let uncond = ramp(8, 2);
        let perturbed = ramp(8, 5);

        // 2-pass (CFG=1 / distilled / DMD): eps_base == eps_cond
        let two_pass = pag_apply(&OPS, &cond, &cond, &perturbed, 2.5).unwrap();
        let want_two_pass: Vec<f32> = cond
            .iter()
            .zip(&perturbed)
            .map(|(&c, &p)| c + 2.5 * (c - p))
            .collect();
        assert!(max_abs(&two_pass, &want_two_pass) < 1e-6);
        assert_eq!(
            pag_apply_slice(&cond, &cond, &perturbed, 2.5).unwrap(),
            want_two_pass
        );

        // 3-pass (CFG + PAG): eps_base == eps_cfg
        let eps_cfg = cfg(&OPS, &cond, &uncond, 4.0).unwrap();
        let three_pass = pag_apply(&OPS, &eps_cfg, &cond, &perturbed, 1.75).unwrap();
        let want_three_pass: Vec<f32> = (0..8)
            .map(|i| eps_cfg[i] + 1.75 * (cond[i] - perturbed[i]))
            .collect();
        assert!(max_abs(&three_pass, &want_three_pass) < 1e-6);
        assert_eq!(
            pag_apply_slice(&eps_cfg, &cond, &perturbed, 1.75).unwrap(),
            want_three_pass
        );

        // pag_scale == 0.0 is an exact identity on eps_base
        assert_eq!(
            pag_apply(&OPS, &eps_cfg, &cond, &perturbed, 0.0).unwrap(),
            eps_cfg
        );
        assert_eq!(
            pag_apply_slice(&eps_cfg, &cond, &perturbed, 0.0).unwrap(),
            eps_cfg
        );

        // Negative / non-finite pag_scale is rejected
        for bad in [-0.1_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(pag_apply(&OPS, &eps_cfg, &cond, &perturbed, bad).is_err());
            assert!(pag_apply_slice(&eps_cfg, &cond, &perturbed, bad).is_err());
        }
    }

    #[test]
    fn boogu_turbo_residual_cfg_weights_are_bit_exact() {
        for guidance in [0.0_f32, 0.1_f32, 0.3_f32, 0.7_f32, 1.5_f32] {
            let (residual_weight, negate_sign) = boogu_turbo_residual_cfg_weights(guidance);
            assert_eq!(
                residual_weight.to_bits(),
                guidance.to_bits(),
                "Boogu Turbo residual weight must stay bit-exact for guidance={guidance}"
            );
            assert_eq!(negate_sign.to_bits(), (-1.0_f32).to_bits());
        }
        // Contrast with `(1.0 + g) - 1.0` round-tripping through `boogu_residual_cfg_weights`,
        // which loses ULPs on non-dyadic values such as 0.1 and 0.3.
        assert_ne!(
            boogu_residual_cfg_weights(1.0_f32 + 0.3_f32).0.to_bits(),
            0.3_f32.to_bits()
        );
        assert_ne!(
            boogu_residual_cfg_weights(1.0_f32 + 0.1_f32).0.to_bits(),
            0.1_f32.to_bits()
        );
    }

    #[test]
    fn pipe8_named_boogu_and_qwen_guidance_operators() {
        assert_eq!(GuidanceOperator::PlainCfg.name(), "plain_cfg");
        assert_eq!(
            GuidanceOperator::QwenChannelL2NormRescale.name(),
            "qwen_channel_l2_norm_rescale"
        );
        assert_eq!(
            GuidanceOperator::BooguResidualCfgNegated.name(),
            "boogu_residual_cfg_negated"
        );

        let cond = vec![3.0_f32, 4.0, 1.0, 0.0];
        let uncond = vec![1.0_f32, 2.0, -1.0, 0.5];
        let scale = 4.0_f32;

        // Boogu residual combine + velocity negate
        let combined = boogu_cfg_combine(&OPS, &cond, Some(&uncond), scale).unwrap();
        let expected_combined: Vec<f32> = cond
            .iter()
            .zip(&uncond)
            .map(|(&c, &u)| c + (scale - 1.0) * (c - u))
            .collect();
        assert!(max_abs(&combined, &expected_combined) < 1e-6);

        let negated = boogu_guided_negated_velocity(&OPS, &cond, Some(&uncond), scale).unwrap();
        let expected_negated: Vec<f32> = expected_combined.iter().map(|&v| -v).collect();
        assert!(max_abs(&negated, &expected_negated) < 1e-6);

        let unguided_negated = boogu_guided_negated_velocity(&OPS, &cond, None, scale).unwrap();
        let expected_unguided: Vec<f32> = cond.iter().map(|&v| -v).collect();
        assert!(
            max_abs(
                &unguided_negated,
                &expected_ungated_check(&expected_unguided)
            ) < 1e-6
        );

        // Qwen per-token channel L2 norm rescale
        let qwen_rescaled = qwen_cfg_l2_rescale_slice(&cond, &uncond, scale, 2, 2).unwrap();
        let direct = cfg_rescale(&OPS, &cond, &uncond, scale, &[1, 2, 2], &[-1]).unwrap();
        assert!(max_abs(&qwen_rescaled, &direct) < 1e-6);

        assert_eq!(
            CombineVariant::TrueCfgL2NormRescale.operator(),
            GuidanceOperator::QwenChannelL2NormRescale
        );
        assert_eq!(
            CombineVariant::BooguResidualCfgNegated.operator(),
            GuidanceOperator::BooguResidualCfgNegated
        );
        assert_eq!(true_cfg_weights(4.0), (1.0, 4.0));
        assert!((true_cfg_l2_norm_rescale_scale(5.0, 10.0) - 0.5).abs() < 1e-6);
        assert_eq!(true_cfg_l2_norm_rescale_scale(5.0, 0.0), 1.0);
        assert_eq!(boogu_residual_cfg_weights(4.0), (3.0, -1.0));
    }

    fn expected_ungated_check(v: &[f32]) -> Vec<f32> {
        v.to_vec()
    }

    #[test]
    fn cfg_linear_blend_matches_direct_linear_combination_bit_exact() {
        let cond = vec![1.25_f32, -0.75, 0.333_333_34, 4.5];
        let uncond = vec![-0.5_f32, 2.125, -1.75, 0.125];
        for scale in [1.0_f32, 3.0, 7.0] {
            let out = cfg_linear_blend(&OPS, &cond, &uncond, scale).unwrap();
            let expected: Vec<f32> = cond
                .iter()
                .zip(&uncond)
                .map(|(&c, &u)| scale * c + (1.0 - scale) * u)
                .collect();
            for (got, want) in out.iter().zip(&expected) {
                assert_eq!(got.to_bits(), want.to_bits(), "scale={scale}");
            }
        }
    }

    #[test]
    fn sw7047_shared_guidance_operator_dispatch_routes_every_operator_and_pass_override() {
        let cond = vec![3.0_f32, 4.0, 0.5, 1.0, 2.0, 2.0];
        let uncond = vec![0.5_f32, -1.0, 0.25, 0.1, 0.3, -0.2];
        let perturbed = vec![1.0_f32, 1.0, 0.0, 0.5, 1.0, 0.5];
        let shape = [1usize, 2, 3];

        // 1. PlainCfg matches cfg() bit-identically.
        let plain = apply_guidance_operator(
            &OPS,
            GuidanceOperator::PlainCfg,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(4.0, &shape),
        )
        .unwrap();
        let direct_cfg = cfg(&OPS, &cond, &uncond, 4.0).unwrap();
        assert_eq!(plain, direct_cfg);

        // 2. CfgRescale matches cfg_rescale().
        let rescaled = apply_guidance_operator(
            &OPS,
            GuidanceOperator::CfgRescale,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(3.0, &shape).with_axes(&[-1]),
        )
        .unwrap();
        let direct_rescale = cfg_rescale(&OPS, &cond, &uncond, 3.0, &shape, &[-1]).unwrap();
        assert!(max_abs(&rescaled, &direct_rescale) < 1e-6);

        // 3. QwenChannelL2NormRescale matches qwen_cfg_l2_rescale().
        let qwen = apply_guidance_operator(
            &OPS,
            GuidanceOperator::QwenChannelL2NormRescale,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(3.5, &shape),
        )
        .unwrap();
        let direct_qwen = qwen_cfg_l2_rescale(&OPS, &cond, &uncond, 3.5, &shape).unwrap();
        assert!(max_abs(&qwen, &direct_qwen) < 1e-6);

        // 4. BooguResidualCfgNegated matches boogu_guided_negated_velocity().
        let boogu = apply_guidance_operator(
            &OPS,
            GuidanceOperator::BooguResidualCfgNegated,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(4.0, &shape),
        )
        .unwrap();
        let direct_boogu = boogu_guided_negated_velocity(&OPS, &cond, Some(&uncond), 4.0).unwrap();
        assert_eq!(boogu, direct_boogu);

        // 5. Apg matches normalized_guidance() and updates MomentumBuffer cleanly.
        let mut buf_dispatch = MomentumBuffer::new(-0.5);
        let mut buf_direct = MomentumBuffer::new(-0.5);
        let apg_out = apply_guidance_operator(
            &OPS,
            GuidanceOperator::Apg,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(5.0, &shape).with_apg(Some(&mut buf_dispatch), 0.25, 10.0),
        )
        .unwrap();
        let direct_apg = normalized_guidance(
            &OPS,
            &cond,
            &uncond,
            5.0,
            Some(&mut buf_direct),
            0.25,
            10.0,
            &shape,
            &[-1],
        )
        .unwrap();
        assert!(max_abs(&apg_out, &direct_apg) < 1e-6);
        assert!(!buf_dispatch.is_empty());

        // 6. CfgPp produces plain guided combine; Pag applies pag_apply and refuses missing perturbed.
        let cfgpp = apply_guidance_operator(
            &OPS,
            GuidanceOperator::CfgPp,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(4.0, &shape),
        )
        .unwrap();
        assert_eq!(cfgpp, direct_cfg);

        let pag_out = apply_guidance_operator(
            &OPS,
            GuidanceOperator::Pag,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(4.0, &shape).with_perturbed(&perturbed, Some(2.5)),
        )
        .unwrap();
        let direct_pag = pag_apply(&OPS, &direct_cfg, &cond, &perturbed, 2.5).unwrap();
        assert_eq!(pag_out, direct_pag);

        assert!(apply_guidance_operator(
            &OPS,
            GuidanceOperator::Pag,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(4.0, &shape),
        )
        .is_err());

        // 7. Non-finite guidance scale is refused fail-closed.
        assert!(apply_guidance_operator(
            &OPS,
            GuidanceOperator::PlainCfg,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(f32::NAN, &shape),
        )
        .is_err());

        // 7b. Non-finite auxiliary params (apg_eta, apg_norm_threshold, pag_scale) are refused.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                apply_guidance_operator(
                    &OPS,
                    GuidanceOperator::Apg,
                    &cond,
                    Some(&uncond),
                    GuidanceCombineParams::new(3.0, &shape).with_apg(None, bad, 0.0),
                ),
                Err(crate::Error::Unsupported(_))
            ));
            assert!(matches!(
                apply_guidance_operator(
                    &OPS,
                    GuidanceOperator::Apg,
                    &cond,
                    Some(&uncond),
                    GuidanceCombineParams::new(3.0, &shape).with_apg(None, 0.0, bad),
                ),
                Err(crate::Error::Unsupported(_))
            ));
            assert!(matches!(
                apply_guidance_operator(
                    &OPS,
                    GuidanceOperator::Pag,
                    &cond,
                    Some(&uncond),
                    GuidanceCombineParams::new(3.0, &shape).with_perturbed(&perturbed, Some(bad)),
                ),
                Err(crate::Error::Unsupported(_))
            ));
        }

        // 8. ComposedPassPlan::guidance_operator takes effect via combine_pass_guidance; None falls back to default.
        let mut pass = crate::ComposedPassPlan::single_phase(
            0,
            64,
            64,
            16,
            64,
            "euler",
            3.0,
            vec![1.0, 0.5, 0.0],
            None,
        )
        .unwrap();
        let fallback_out = combine_pass_guidance(
            &OPS,
            pass.guidance_operator,
            GuidanceOperator::PlainCfg,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(3.0, &shape),
        )
        .unwrap();
        assert_eq!(fallback_out, cfg(&OPS, &cond, &uncond, 3.0).unwrap());

        pass.guidance_operator = Some(GuidanceOperator::CfgRescale);
        let override_out = combine_pass_guidance(
            &OPS,
            pass.guidance_operator,
            GuidanceOperator::PlainCfg,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(3.0, &shape),
        )
        .unwrap();
        assert!(max_abs(&override_out, &direct_rescale) < 1e-6);
        assert!(max_abs(&override_out, &fallback_out) > 1e-2);

        // 9. GuidanceOperator::from_method round-trips every curated GuidanceMethod.
        assert_eq!(
            GuidanceOperator::from_method(GuidanceMethod::Cfg),
            GuidanceOperator::PlainCfg
        );
        assert_eq!(
            GuidanceOperator::from_method(GuidanceMethod::CfgRescale),
            GuidanceOperator::CfgRescale
        );
        assert_eq!(
            GuidanceOperator::from_method(GuidanceMethod::Apg),
            GuidanceOperator::Apg
        );
        assert_eq!(
            GuidanceOperator::from_method(GuidanceMethod::CfgPp),
            GuidanceOperator::CfgPp
        );
    }
}
