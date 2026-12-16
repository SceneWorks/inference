//! The candle backend impl of the unified `gen_core::sampling::LatentOps` (epic 7114 P2, sc-7119) —
//! the tensor primitives the unified curated samplers (Euler / Heun / DPM++ 2M·SDE / UniPC /
//! ancestral / LCM / DDIM, sc-7117) are written against, over `candle_core::Tensor`. The candle twin
//! of mlx-gen's `MlxLatentOps`.
//!
//! Carries the same byte-parity convention so a migrated engine's DEFAULT sampler stays bit-identical
//! (the N1 gate): `scale(x, 1.0)` and `axpy(1.0, x, b, y) = x + y·b` elide the multiply-by-one.
//! `randn_like` uses the same per-step subkey derivation as mlx-gen's `StepRng` (D6 determinism),
//! drawn with a seeded CPU `StdRng` + `StandardNormal` so the noise is launch-portable and matched to
//! the latent's dtype/shape/device (the sc-3673 / sc-5179 initial-noise lineage). Cross-backend bitwise
//! equality of the draw is NOT a goal (the RNG differs from mlx).

use candle_core::Tensor;
use gen_core::guidance::GuidanceOps;
use gen_core::sampling::{LatentOps, TimestepConvention};
use gen_core::{CancelFlag, Progress};
use rand::{rngs::StdRng, SeedableRng};

use crate::preview::{PreviewCounter, PreviewHook};
use crate::{CandleError, Result};

/// The actual shared-driver name/default/fallback resolution; pure metadata, no denoise.
pub(crate) fn resolved_solver(name: Option<&str>) -> gen_core::sampling::Solver {
    name.and_then(gen_core::sampling::Solver::from_name)
        .unwrap_or(gen_core::sampling::Solver::Euler)
}

/// Lift a `candle_core::Result` into the backend-neutral `gen_core::Result` (the `LatentOps` trait is
/// declared in gen-core, so its methods return `gen_core::Result`). Routes through the existing
/// candle-gen bridge: `candle_core::Error -> CandleError -> gen_core::Error::Backend`.
#[inline]
fn ge<T>(r: candle_core::Result<T>) -> gen_core::Result<T> {
    r.map_err(|e| CandleError::from(e).into())
}

/// The candle backend impl of [`gen_core::sampling::LatentOps`]. See the module docs.
#[derive(Clone, Copy, Debug, Default)]
pub struct CandleLatentOps;

impl LatentOps for CandleLatentOps {
    type Latent = Tensor;

    fn scale(&self, x: &Tensor, scale: f32) -> gen_core::Result<Tensor> {
        if scale == 1.0 {
            return Ok(x.clone());
        }
        ge(x.affine(scale as f64, 0.0))
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        ge(a.add(b))
    }

    fn sub(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        ge(a.sub(b))
    }

    fn axpy(&self, a: f32, x: &Tensor, b: f32, y: &Tensor) -> gen_core::Result<Tensor> {
        // Byte-parity with mlx-gen's apply_step a_x==1 branch: emit `x + y·b` (multiply-by-one elided).
        let yb = ge(y.affine(b as f64, 0.0))?;
        if a == 1.0 {
            return ge(x.add(&yb));
        }
        let ax = ge(x.affine(a as f64, 0.0))?;
        ge(ax.add(&yb))
    }

    fn randn_like(&self, x: &Tensor, seed: u64, step: usize) -> gen_core::Result<Tensor> {
        // Same per-step subkey derivation as mlx-gen's StepRng (de-correlate steps; `+1` keeps step 0
        // off the raw init-noise seed). Seeded CPU StdRng draw -> launch-portable, then matched to the
        // latent's shape/device/dtype.
        let sub = seed.wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(step as u64 + 1));
        crate::execution::stream("curated_step_noise", sub);
        let mut rng = StdRng::seed_from_u64(sub);
        let data = crate::seeded_normal_vec(&mut rng, x.elem_count());
        let noise = ge(Tensor::from_vec(data, x.shape().clone(), x.device()))?;
        ge(noise.to_dtype(x.dtype()))
    }
}

/// Fuse matching image attention outputs [B, heads, tokens, head_dim] over complete feature
/// channels and return [B, tokens, hidden]. Bounded token strips keep float32 scratch independent
/// of the image resolution and give cancellable callers a checkpoint between strips.
pub fn normalized_attention_guidance_bhsd(
    positive: &Tensor,
    negative: &Tensor,
    config: &gen_core::NagConfig,
    plan: gen_core::attention_budget::AttentionPlan<'_>,
) -> Result<Tensor> {
    let (batch, heads, tokens, dim) = positive.dims4()?;
    if positive.dims() != negative.dims() || tokens == 0 {
        return Err(CandleError::Msg(
            "NAG requires matching nonempty attention outputs".into(),
        ));
    }
    let mut strips = Vec::with_capacity(tokens.div_ceil(128));
    for start in (0..tokens).step_by(128) {
        if plan.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let rows = (tokens - start).min(128);
        let strip = |x: &Tensor| {
            x.narrow(2, start, rows)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((batch, rows, heads * dim))
        };
        let pos = strip(positive)?;
        let neg = strip(negative)?;
        let guided = gen_core::guidance::normalized_attention_guidance(
            &CandleLatentOps,
            &pos,
            &neg,
            pos.dims(),
            config,
        )
        .map_err(|e| CandleError::Msg(e.to_string()))?;
        if rows == tokens {
            return Ok(guided);
        }
        strips.push(guided);
    }
    Ok(Tensor::cat(&strips, 1)?)
}

impl gen_core::guidance::NagOps for CandleLatentOps {
    fn nag_shape_matches(&self, x: &Tensor, shape: &[usize]) -> bool {
        x.dims() == shape
    }
    fn float32(&self, x: &Tensor) -> gen_core::Result<Tensor> {
        ge(x.to_dtype(candle_core::DType::F32))
    }
    fn cast_like(&self, x: &Tensor, like: &Tensor) -> gen_core::Result<Tensor> {
        ge(x.to_dtype(like.dtype()))
    }
    fn channel_l1(&self, x: &Tensor, _: &[usize]) -> gen_core::Result<Tensor> {
        ge(x.abs().and_then(|x| x.sum_keepdim(candle_core::D::Minus1)))
    }
}

/// Normalize gen-core's (possibly negative) reduction `axes` to candle's `usize` dims for `x`.
fn candle_dims(x: &Tensor, axes: &[i32]) -> Vec<usize> {
    let r = x.rank() as i32;
    axes.iter()
        .map(|&a| (if a < 0 { a + r } else { a }) as usize)
        .collect()
}

/// The guidance-axis op extension (epic 7434 P2, sc-7440) over `candle_core::Tensor` — the candle
/// twin of mlx-gen's `MlxLatentOps` impl, backing the backend-neutral [`gen_core::guidance`] library
/// (cfg / cfg_rescale / full APG). candle is EAGER, so no `eval` boundary applies.
///
/// The reductions return the **keepdim** tensor (reduced shape); candle has NO implicit broadcasting,
/// so `mul`/`div` use `broadcast_mul`/`broadcast_div` to let the library's mixed full×reduced combines
/// broadcast (equal shapes broadcast to themselves). Negative `axes` are normalized via
/// `candle_dims`; `shape` is unused (the `Tensor` carries its own).
impl GuidanceOps for CandleLatentOps {
    fn mul(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        ge(a.broadcast_mul(b))
    }

    fn div(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        ge(a.broadcast_div(b))
    }

    fn clamp_min(&self, x: &Tensor, s: f32) -> gen_core::Result<Tensor> {
        ge(x.clamp(s, f32::INFINITY))
    }

    fn clamp_max(&self, x: &Tensor, s: f32) -> gen_core::Result<Tensor> {
        ge(x.clamp(f32::NEG_INFINITY, s))
    }

    fn select_positive(&self, sel: &Tensor, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        let mask = ge(sel.gt(0f32))?;
        ge(mask.where_cond(a, b))
    }

    fn norm_over(&self, x: &Tensor, _shape: &[usize], axes: &[i32]) -> gen_core::Result<Tensor> {
        let dims = candle_dims(x, axes);
        let sq = ge(x.sqr())?;
        let summed = ge(sq.sum_keepdim(dims.as_slice()))?;
        ge(summed.sqrt())
    }

    fn dot_over(
        &self,
        a: &Tensor,
        b: &Tensor,
        _shape: &[usize],
        axes: &[i32],
    ) -> gen_core::Result<Tensor> {
        let dims = candle_dims(a, axes);
        let prod = ge(a.broadcast_mul(b))?;
        ge(prod.sum_keepdim(dims.as_slice()))
    }
}

/// Dispatch any [`gen_core::guidance::GuidanceOperator`] over Candle tensors through `gen-core`'s
/// shared combiner (`SW-7047`, `PIPE-8`, `PAT-1`).
pub fn combine_guidance_operator(
    operator: gen_core::guidance::GuidanceOperator,
    cond: &Tensor,
    uncond: Option<&Tensor>,
    params: gen_core::guidance::GuidanceCombineParams<'_, Tensor>,
) -> Result<Tensor> {
    gen_core::guidance::apply_guidance_operator(&CandleLatentOps, operator, cond, uncond, params)
        .map_err(CandleError::from)
}

/// Dispatch `ComposedPassPlan::guidance_operator` (falling back to `default_operator` when `None`)
/// over Candle tensors through `gen-core`'s shared combiner (`SW-7047`, `PIPE-8`, `PAT-1`).
pub fn combine_pass_guidance(
    pass_operator: Option<gen_core::guidance::GuidanceOperator>,
    default_operator: gen_core::guidance::GuidanceOperator,
    cond: &Tensor,
    uncond: Option<&Tensor>,
    params: gen_core::guidance::GuidanceCombineParams<'_, Tensor>,
) -> Result<Tensor> {
    gen_core::guidance::combine_pass_guidance(
        &CandleLatentOps,
        pass_operator,
        default_operator,
        cond,
        uncond,
        params,
    )
    .map_err(CandleError::from)
}

std::thread_local! {
    static ACTIVE_PASS_GUIDANCE_OPERATOR: std::cell::Cell<
        Option<gen_core::guidance::GuidanceOperator>,
    > = const { std::cell::Cell::new(None) };
    static ACTIVE_CHAINED_PASS_GUIDANCE: std::cell::Cell<Option<f32>> =
        const { std::cell::Cell::new(None) };
    static ACTIVE_CHAINED_PASS_GUIDANCE_CONSUMED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static ACTIVE_CHAINED_PASS_STEP_COORDS: std::cell::Cell<Option<(usize, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Active pass-local `(outer_step, total_outer_steps)` coordinates for the currently executing
/// chained pass on this thread, or `None` outside chained execution (`SW-7051`).
pub fn active_chained_pass_step_coords() -> Option<(usize, usize)> {
    ACTIVE_CHAINED_PASS_STEP_COORDS.with(|cell| cell.get())
}

/// Run `f` with `(outer_step, total_outer_steps)` bound as the active chained-pass step
/// coordinates on this thread (`SW-7051`). Always restores the prior value on return or unwind.
pub fn with_chained_pass_step_coords<R>(
    coords: Option<(usize, usize)>,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<(usize, usize)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_CHAINED_PASS_STEP_COORDS.with(|cell| cell.set(self.0));
        }
    }
    let prev = ACTIVE_CHAINED_PASS_STEP_COORDS.with(|cell| cell.replace(coords));
    let _restore = Restore(prev);
    f()
}

/// Active [`gen_core::guidance::GuidanceOperator`] for the currently executing chained pass on
/// this thread, or `None` outside chained execution (`SW-7047`, `PAT-1`).
pub fn active_pass_guidance_operator() -> Option<gen_core::guidance::GuidanceOperator> {
    ACTIVE_PASS_GUIDANCE_OPERATOR.with(|cell| cell.get())
}

/// Active pass-local guidance scale for the currently executing chained pass on this thread, or
/// `None` outside chained execution (`SW-7051`). Marks pass guidance as consumed when `Some`.
pub fn active_chained_pass_guidance() -> Option<f32> {
    let g = ACTIVE_CHAINED_PASS_GUIDANCE.with(|cell| cell.get());
    if g.is_some() {
        ACTIVE_CHAINED_PASS_GUIDANCE_CONSUMED.with(|cell| cell.set(true));
    }
    g
}

/// Resolve the effective guidance scale for the active chained pass, falling back to
/// `default_guidance` outside chained execution (`SW-7051`).
pub fn resolve_active_chained_pass_guidance(default_guidance: f32) -> f32 {
    active_chained_pass_guidance().unwrap_or(default_guidance)
}

/// Run `f` with `guidance` bound as the active chained-pass guidance scale on this thread
/// (`SW-7051`). Always restores the prior value on return or unwind.
pub fn with_chained_pass_guidance<R>(guidance: Option<f32>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<f32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_CHAINED_PASS_GUIDANCE.with(|cell| cell.set(self.0));
        }
    }
    let prev = ACTIVE_CHAINED_PASS_GUIDANCE.with(|cell| cell.replace(guidance));
    let _restore = Restore(prev);
    f()
}

fn reset_active_chained_pass_guidance_consumed() {
    ACTIVE_CHAINED_PASS_GUIDANCE_CONSUMED.with(|cell| cell.set(false));
}

fn take_active_chained_pass_guidance_consumed() -> bool {
    ACTIVE_CHAINED_PASS_GUIDANCE_CONSUMED.with(|cell| cell.replace(false))
}

/// Run `f` with `operator` bound as the active chained-pass guidance operator on this thread
/// (`SW-7047`, `PAT-1`). Always restores the prior value on return or unwind.
pub fn with_pass_guidance_operator<R>(
    operator: Option<gen_core::guidance::GuidanceOperator>,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<gen_core::guidance::GuidanceOperator>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_PASS_GUIDANCE_OPERATOR.with(|cell| cell.set(self.0));
        }
    }
    let prev = ACTIVE_PASS_GUIDANCE_OPERATOR.with(|cell| cell.replace(operator));
    let _restore = Restore(prev);
    f()
}

fn stochastic_draws_for_step(
    solver: gen_core::sampling::Solver,
    sigma: f32,
    next_sigma: f32,
) -> u64 {
    if sigma <= 0.0 || next_sigma <= 0.0 {
        return 0;
    }
    match solver {
        gen_core::sampling::Solver::EulerAncestral
        | gen_core::sampling::Solver::Lcm
        | gen_core::sampling::Solver::ErSde
        | gen_core::sampling::Solver::Dpmpp2mSde => 1,
        gen_core::sampling::Solver::DpmppSde => 2,
        gen_core::sampling::Solver::Euler
        | gen_core::sampling::Solver::Heun
        | gen_core::sampling::Solver::Dpmpp2m
        | gen_core::sampling::Solver::UniPc
        | gen_core::sampling::Solver::Ddim => 0,
    }
}

// =================================================================================================
// Curated-sampler driver (epic 7114 P4, sc-7123): the per-engine adoption seam. The candle twin of
// mlx-gen's `run_curated_sampler` / `run_flow_sampler` / `resolve_schedule` (`mlx-gen/src/sampler.rs`),
// adapted for candle's EAGER evaluation (no `eval()` boundary — candle runs each op as it is built,
// so the cancel check + progress emit in the `denoise` callback already land per model eval).
// =================================================================================================

/// Drive a curated gen-core unified [`gen_core::sampling::Sampler`] over ANY prediction type — the
/// generalized core behind [`run_flow_sampler`], the per-engine adoption seam.
///
/// An engine supplies its [`gen_core::sampling::ModelSampling`] (`FlowModelSampling` for the
/// rectified-flow cohort, `DiscreteModelSampling` for the ε/DDPM cohort — SDXL/Kolors,
/// `EdmModelSampling` for the v-prediction outliers, e.g. the SVD preset), its σ schedule, and its
/// model forward (as `predict`). The `ModelSampling` recombines the raw model output into a
/// denoised `x0` estimate and supplies the `c_in` input scaling, so the curated solver (Euler /
/// Heun / DPM++ 2M·SDE / UniPC / ancestral / LCM / DDIM) never sees the prediction type — it
/// integrates `x0` in k-diffusion sigma space regardless. This is what lets one solver library
/// serve flow, EPS, and EDM engines alike.
///
/// - `sampler_name`: the canonical curated solver name. Unknown / `None` / a non-solver alias falls
///   back to plain Euler (N3 — never hard-fail a generation over a sampling knob).
/// - `ms`: the engine's prediction-type + noise-schedule contract.
/// - `sigmas`: the descending schedule, length `num_steps + 1`, trailing `0.0`.
/// - `predict(x_in, timestep)`: the engine's model forward returning the RAW (already CFG-combined)
///   output the prediction type expects — velocity for FLOW, ε for EPS, v for V. `x_in` is the
///   `c_in`-scaled latent ([`gen_core::sampling::ModelSampling::input_scale`]; identity for FLOW) and
///   `timestep` is the conditioning value the model embeds at this σ
///   ([`gen_core::sampling::ModelSampling::timestep`]). Any per-step CFG combine, velocity negation,
///   reference-latent concat, or adapter injection lives INSIDE this closure — the solver only sees
///   the combined output, so a multi-eval solver (heun / dpmpp) re-runs the whole closure each eval.
///
/// Cancellation and progress route through the `denoise` callback, the sole per-eval hook the
/// callback-form `Sampler` exposes; `cancel` bridges `gen_core::Error::Canceled` ⇄
/// `CandleError::Canceled`. Progress is reported as the count of schedule nodes already descended past,
/// robust to the multi-eval solvers (heun / dpmpp_sde call this twice per step; the count stays
/// monotone and ≤ total).
///
/// ## The `preview` seam (epic 16948, sc-16949)
///
/// `preview` is a family's opt-in per-step latent preview hook ([`crate::preview::PreviewHook`]).
/// `None` is the default and is byte-identical to a run without it — the driver builds no counter and
/// does no work. A `Some` hook over an inert [`gen_core::PreviewSink`] costs one
/// [`is_active`](gen_core::PreviewSink::is_active) check per evaluation and nothing else.
///
/// Two properties the seam guarantees so families do not have to:
///
/// * **The driver owns the [`PreviewCounter`]**, built from the very `sigmas` it is integrating, so a
///   family cannot number frames against a different schedule than the one being run. The counter
///   dedups by schedule position, which is what collapses a multi-eval solver's repeated evaluation
///   into exactly one frame per outer step (progress deliberately repeats there; previews must not).
/// * **The hook sees the running latent `x`, never the `c_in`-scaled model input `x_in`.**
///   `gc_denoise` applies the input scaling internally, so the `x` handed here is the tensor a
///   family's linear RGB fit was measured against.
///
/// A projection failure inside the hook is swallowed — previews are decorative and never fail a
/// render.
#[allow(clippy::too_many_arguments)]
pub fn run_curated_sampler(
    sampler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    sigmas: &[f32],
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
) -> Result<Tensor> {
    let span = 0..sigmas.len().saturating_sub(1);
    run_curated_sampler_spans(
        sampler_name,
        ms,
        sigmas,
        std::slice::from_ref(&span),
        None,
        false,
        latents,
        seed,
        cancel,
        on_progress,
        preview,
        predict,
    )
}

/// Phase-transition callback invoked between consecutive denoise spans (`phase` -> `phase + 1`)
/// at boundary step `boundary_step = span.end` (`SW-6939`: `PIPE-3`, `PIPE-4`, `PIPE-5`, `HOOK-5`).
pub type CandlePhaseTransitionFn<'a> = dyn FnMut(
        usize,
        usize,
        &CandleLatentOps,
        &dyn gen_core::sampling::ModelSampling,
        &Tensor,
        &mut gen_core::sampling::SolverRunState<CandleLatentOps>,
    ) -> Result<Tensor>
    + 'a;

#[allow(clippy::too_many_arguments)]
pub fn run_curated_sampler_spans(
    sampler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    sigmas: &[f32],
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    // The provider entered phase 0 before preparing its device tensors. The driver still closes it.
    first_phase_active: bool,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
) -> Result<Tensor> {
    run_curated_sampler_with_phase_transition_spans(
        sampler_name,
        ms,
        sigmas,
        spans,
        phase_scope,
        first_phase_active,
        latents,
        seed,
        cancel,
        on_progress,
        preview,
        predict,
        None,
    )
}

/// Unified multi-phase curated sampler driver with an optional phase-transition callback (`SW-6939`).
///
/// Both inactive (`on_phase_boundary = None`, single span `0..M`) and active (`on_phase_boundary = Some(..)`,
/// two spans `0..K` and `K..M`) execute this exact implementation so inactive hooks are byte-identical
/// with zero per-step overhead (`HOOK-5`, `E2`).
#[allow(clippy::too_many_arguments)]
pub fn run_curated_sampler_with_phase_transition_spans(
    sampler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    sigmas: &[f32],
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    // The provider entered phase 0 before preparing its device tensors. The driver still closes it.
    first_phase_active: bool,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    mut predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
    mut on_phase_boundary: Option<&mut CandlePhaseTransitionFn<'_>>,
) -> Result<Tensor> {
    use gen_core::sampling::{denoise as gc_denoise, SolverRunState};

    if let Some(run) = phase_scope {
        if let Some(chained_spec) = run.plan().chained_denoise_passes() {
            return run_candle_chained_from_render_run(
                run,
                chained_spec,
                sampler_name,
                ms,
                sigmas,
                first_phase_active,
                latents,
                seed,
                cancel,
                on_progress,
                preview,
                predict,
            );
        }
    }

    let ops = CandleLatentOps;
    let total = sigmas.len().saturating_sub(1).max(1) as u32;
    // N3: a curated name routes to its solver; an unknown name / non-solver alias falls back to Euler.
    let solver = resolved_solver(sampler_name);
    let sampler = solver.boxed::<CandleLatentOps>();
    let mut state = SolverRunState::new(sampler.solver(), sigmas);
    if let Some(run) = phase_scope {
        if let Some(low_res_plan) = run.plan().low_res_start() {
            state
                .configure_low_res_start(low_res_plan)
                .map_err(CandleError::from)?;
        }
        // A planned render iterates its plan's seeds, not `for_each_image_seed`, so its
        // per-image initial-noise draw is recorded here, before this output's runtime and
        // schedule, as `for_each_image_seed` does: output index = seed - plan base seed.
        let index = seed.wrapping_sub(run.plan().base_seed()) as usize;
        crate::execution::draw("image_initial_noise", seed, index);
    }
    crate::execution::runtime(latents.device(), latents.dtype());
    crate::execution::schedule(solver.name(), sigmas, &format!("{:?}", ms.prediction()));

    // Built HERE, not by the family, so frame numbering can only ever key off the schedule this
    // driver actually integrates. `None` allocates nothing and adds no per-eval work.
    let previews = preview.map(|hook| (hook, PreviewCounter::new(sigmas)));

    let mut out = latents;
    crate::step_cache::reset_cache();
    for (phase, span) in spans.iter().enumerate() {
        if let Some(run) = phase_scope {
            if phase != 0 || !first_phase_active {
                run.begin_denoise_phase(phase).map_err(CandleError::from)?;
            }
        }
        {
            let mut denoise_fn = |x: &Tensor, sigma: f32| -> gen_core::Result<Tensor> {
                if cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                // Progress as the count of schedule nodes already descended past — robust to the multi-eval
                // solvers (heun / dpmpp_sde call this twice per step; the count stays monotone and ≤ total).
                let current = (sigmas.iter().filter(|&&s| s > sigma).count() as u32 + 1).min(total);
                crate::step_cache::begin_step(current.saturating_sub(1) as usize, total as usize);
                on_progress(Progress::Step { current, total });
                // Best-effort preview of the RUNNING latent (not the c_in-scaled `x_in` gc_denoise builds).
                // The counter drops the multi-eval repeat the progress line above deliberately emits twice.
                if let Some((hook, counter)) = &previews {
                    hook.emit(counter, sigmas, sigma, x);
                }
                gc_denoise(&ops, ms, x, sigma, |xin, t| {
                    predict(xin, t).map_err(Into::into)
                })
            };
            out = sampler
                .sample_span(
                    &ops,
                    ms,
                    &mut denoise_fn,
                    out,
                    sigmas,
                    seed,
                    span.clone(),
                    &mut state,
                )
                .map_err(CandleError::from)?;
        }
        if let Some(run) = phase_scope {
            run.end_denoise_phase(phase).map_err(CandleError::from)?;
        }
        if phase + 1 < spans.len() {
            if let Some(transition) = on_phase_boundary.as_deref_mut() {
                out = transition(phase, span.end, &ops, ms, &out, &mut state)?;
            } else if let Some(run) = phase_scope {
                if let Some(low_res_plan) = run.plan().low_res_start().copied() {
                    if span.end == low_res_plan.k {
                        if cancel.is_cancelled() {
                            return Err(CandleError::Canceled);
                        }
                        let sigma_k = sigmas[span.end];
                        let boundary_state = match low_res_plan.estimate_source {
                            gen_core::EstimateSource::EndpointEvaluation => {
                                let x0_low = gc_denoise(&ops, ms, &out, sigma_k, |xin, t| {
                                    predict(xin, t).map_err(Into::into)
                                })
                                .map_err(CandleError::from)?;
                                gen_core::BoundaryState::CleanEstimate {
                                    latent: x0_low,
                                    source: gen_core::EstimateSource::EndpointEvaluation,
                                }
                            }
                            gen_core::EstimateSource::PreviousEvaluation => {
                                let captured = state
                                    .take_captured_primary_estimate(span.end - 1)
                                    .map_err(CandleError::from)?;
                                gen_core::BoundaryState::CleanEstimate {
                                    latent: captured.latent,
                                    source: gen_core::EstimateSource::PreviousEvaluation,
                                }
                            }
                        };
                        let (x0_low, source) = boundary_state
                            .into_clean_estimate()
                            .map_err(CandleError::from)?;
                        let base_seed = run.plan().base_seed();
                        let output_index = seed.wrapping_sub(base_seed) as u32;
                        let pass_index = run.plan().pass_index();
                        let low_f32: Vec<f32> = x0_low
                            .to_dtype(candle_core::DType::F32)?
                            .flatten_all()?
                            .to_vec1()?;
                        let transitioned = match x0_low.dims() {
                            &[b_sz, _low_tokens, packed_channels] => {
                                let patch_size = 2usize;
                                let vae_spatial_scale = 8usize;
                                let channels = packed_channels / (patch_size * patch_size);
                                let repacked = gen_core::transition_packed_clean_estimate_f32(
                                    gen_core::BoundaryState::CleanEstimate {
                                        latent: &low_f32,
                                        source,
                                    },
                                    b_sz,
                                    channels,
                                    patch_size as u32,
                                    vae_spatial_scale as u32,
                                    &low_res_plan,
                                    sigma_k,
                                    ms,
                                    base_seed,
                                    output_index,
                                    pass_index,
                                    0,
                                )
                                .map_err(CandleError::from)?;
                                let full_tokens = ((low_res_plan.full_height as usize)
                                    / (vae_spatial_scale * patch_size))
                                    * ((low_res_plan.full_width as usize)
                                        / (vae_spatial_scale * patch_size));
                                Tensor::from_vec(
                                    repacked,
                                    (b_sz, full_tokens, packed_channels),
                                    x0_low.device(),
                                )?
                            }
                            &[b_sz, channels, low_h, _low_w] => {
                                let vae_spatial_scale =
                                    ((low_res_plan.low_height as usize) / low_h.max(1)).max(1);
                                let noised = gen_core::transition_clean_estimate_f32(
                                    gen_core::BoundaryState::CleanEstimate {
                                        latent: &low_f32,
                                        source,
                                    },
                                    b_sz,
                                    channels,
                                    vae_spatial_scale as u32,
                                    &low_res_plan,
                                    sigma_k,
                                    ms,
                                    base_seed,
                                    output_index,
                                    pass_index,
                                    0,
                                )
                                .map_err(CandleError::from)?;
                                let full_h =
                                    (low_res_plan.full_height as usize) / vae_spatial_scale;
                                let full_w =
                                    (low_res_plan.full_width as usize) / vae_spatial_scale;
                                Tensor::from_vec(
                                    noised,
                                    (b_sz, channels, full_h, full_w),
                                    x0_low.device(),
                                )?
                            }
                            &[b_sz, channels, 1, low_h, _low_w] => {
                                let vae_spatial_scale =
                                    ((low_res_plan.low_height as usize) / low_h.max(1)).max(1);
                                let noised = gen_core::transition_clean_estimate_f32(
                                    gen_core::BoundaryState::CleanEstimate {
                                        latent: &low_f32,
                                        source,
                                    },
                                    b_sz,
                                    channels,
                                    vae_spatial_scale as u32,
                                    &low_res_plan,
                                    sigma_k,
                                    ms,
                                    base_seed,
                                    output_index,
                                    pass_index,
                                    0,
                                )
                                .map_err(CandleError::from)?;
                                let full_h =
                                    (low_res_plan.full_height as usize) / vae_spatial_scale;
                                let full_w =
                                    (low_res_plan.full_width as usize) / vae_spatial_scale;
                                Tensor::from_vec(
                                    noised,
                                    (b_sz, channels, 1, full_h, full_w),
                                    x0_low.device(),
                                )?
                            }
                            other => {
                                return Err(CandleError::from(gen_core::Error::Unsupported(
                                    format!(
                                        "low_res_start transition does not support latent shape {other:?}"
                                    ),
                                )))
                            }
                        };
                        out = if x0_low.dtype() == candle_core::DType::F32 {
                            transitioned
                        } else {
                            transitioned.to_dtype(x0_low.dtype())?
                        };
                        state.note_geometry_change(
                            (low_res_plan.low_width, low_res_plan.low_height),
                            (low_res_plan.full_width, low_res_plan.full_height),
                        );
                        state.note_renoise_transition();
                        state
                            .apply_phase_boundary(gen_core::sampling::PhaseBoundary::Reset, true)
                            .map_err(CandleError::from)?;
                    }
                }
            }
        }
    }
    if state.next_step() != sigmas.len().saturating_sub(1) {
        return Err(CandleError::from(gen_core::Error::Unsupported(
            "sampler spans do not cover the executed schedule".into(),
        )));
    }
    Ok(out)
}

/// Drive a curated solver over a flow-match (rectified-flow) sigma schedule — the thin
/// [`run_curated_sampler`] wrapper for the FLOW cohort (Lens / FLUX / Qwen / Chroma / Z-Image / FLUX.2).
/// `conv` selects whether the model is fed the raw sigma ([`TimestepConvention::Sigma`]) or `1 − σ`
/// ([`TimestepConvention::OneMinusSigma`]); `predict` returns the RAW (already CFG-combined) velocity.
/// `euler` over FLOW reproduces the legacy flow-match Euler loop within the N1 tolerance.
///
/// The time-shift lives entirely in `sigmas` (resolved by [`resolve_flow_schedule`]), so
/// `FlowModelSampling::new(conv)` (mu = 0) is the correct integration contract here — its `timestep` /
/// `denoised_coeffs` are mu-independent.
///
/// `preview` is the optional per-step latent preview hook; see [`run_curated_sampler`] for the full
/// contract. `None` is byte-identical to a run without it.
#[allow(clippy::too_many_arguments)]
pub fn run_flow_sampler(
    sampler_name: Option<&str>,
    conv: TimestepConvention,
    sigmas: &[f32],
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
) -> Result<Tensor> {
    crate::execution::policy("flow_timestep_convention", format!("{conv:?}").into());
    let ms = gen_core::sampling::FlowModelSampling::new(conv);
    run_curated_sampler(
        sampler_name,
        &ms,
        sigmas,
        latents,
        seed,
        cancel,
        on_progress,
        preview,
        predict,
    )
}

/// Sample inside an admitted video phase with raw flow sigma conditioning. The solver requests its
/// own evaluation coordinates, including Heun correctors and off-grid DPM++ SDE midpoints.
pub fn run_video_flow_sampler<S: Copy>(
    phase: &gen_core::render::video::VideoDenoisePhase<S>,
    first_before_guard: Option<f32>,
    latents: Tensor,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    mut predict: impl FnMut(&Tensor, f32, S) -> Result<Tensor>,
) -> Result<Tensor> {
    phase.validate_descending_schedule(first_before_guard)?;
    run_flow_sampler(
        Some(phase.solver.name()),
        TimestepConvention::Sigma,
        &phase.sigmas,
        latents,
        phase.seed,
        cancel,
        on_progress,
        None,
        |x, sigma| {
            crate::check_cancel(cancel)?;
            predict(x, sigma, phase.models.slot(sigma))
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_flow_sampler_spans(
    sampler_name: Option<&str>,
    conv: TimestepConvention,
    sigmas: &[f32],
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    first_phase_active: bool,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
) -> Result<Tensor> {
    run_flow_sampler_with_phase_transition_spans(
        sampler_name,
        conv,
        sigmas,
        spans,
        phase_scope,
        first_phase_active,
        latents,
        seed,
        cancel,
        on_progress,
        preview,
        predict,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_flow_sampler_with_phase_transition_spans(
    sampler_name: Option<&str>,
    conv: TimestepConvention,
    sigmas: &[f32],
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    first_phase_active: bool,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
    on_phase_boundary: Option<&mut CandlePhaseTransitionFn<'_>>,
) -> Result<Tensor> {
    crate::execution::policy("flow_timestep_convention", format!("{conv:?}").into());
    let ms = gen_core::sampling::FlowModelSampling::new(conv);
    run_curated_sampler_with_phase_transition_spans(
        sampler_name,
        &ms,
        sigmas,
        spans,
        phase_scope,
        first_phase_active,
        latents,
        seed,
        cancel,
        on_progress,
        preview,
        predict,
        on_phase_boundary,
    )
}

/// Resolve a descending σ schedule honoring a per-generation curated `scheduler`, over ANY
/// [`gen_core::sampling::ModelSampling`] — the engine-side counterpart to the `sampler` knob: the
/// *scheduler* picks where the steps land, the *sampler* picks how each step advances. An unset /
/// unknown / native-aliased name returns `native` verbatim (the N1 byte-exact default); a curated name
/// builds the schedule via [`gen_core::sampling::schedule_sigmas`] over `ms`, which reads its σ-table /
/// timestep↔sigma map — so `normal` / `karras` / `sgm_uniform` / `simple` / `beta` / `ddim_uniform` /
/// `exponential` land correctly for the ε/DDPM (`DiscreteModelSampling`), EDM (`EdmModelSampling`), and
/// flow (`FlowModelSampling`) contracts alike. A curated scheduler may return a length other than
/// `steps + 1` (`ddim_uniform` / `beta` re-stride), which simply changes the effective step count — the
/// same behaviour ComfyUI / diffusers have.
pub fn resolve_schedule(
    scheduler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    steps: usize,
    native: &[f32],
) -> Vec<f32> {
    use gen_core::sampling::{schedule_sigmas, Scheduler};
    match scheduler_name.and_then(Scheduler::from_name) {
        Some(sched) => schedule_sigmas(sched, ms, steps),
        None => native.to_vec(),
    }
}

/// Resolve the descending flow sigma schedule for an engine, honoring a per-generation curated
/// `scheduler` selection (epic 7114 scheduler axis) — the FLOW [`resolve_schedule`] wrapper.
///
/// - `scheduler_name`: the canonical curated scheduler name (`normal` / `simple` / `karras` /
///   `exponential` / `sgm_uniform` / `beta` / `ddim_uniform`). `None`, an unknown name, or a native
///   alias (e.g. `flow_match` / `flow_match_euler`) falls back to `native` (N3 — never hard-fail a
///   generation over a scheduling knob; the engine's native schedule is the byte-exact default).
/// - `mu`: the engine's time-shift (`compute_mu(image_seq_len, steps)` for the dynamic-shift models,
///   `shift.ln()` for a static-shift model, `0.0` for an unshifted one). The curated schedule is built
///   over a [`gen_core::sampling::FlowModelSampling::with_shift`] carrying this `mu` so `normal` /
///   `sgm_uniform` / … stay consistent with the engine's resolution-/config-dependent shift instead of
///   degrading to a linear σ ramp (which would starve a high-shift model of high-noise steps).
/// - `steps`: the denoise step count.
/// - `native`: the engine's exact native schedule (length `steps + 1`, trailing `0.0`), returned
///   verbatim on the default path so the per-engine N1 default-parity gate holds.
///
/// Schedule construction is **convention-independent** — the σ schedule is the same noise-fraction ramp
/// however the model consumes σ — so this always builds with [`TimestepConvention::Sigma`]; the engine's
/// own conditioning convention is applied separately by [`run_flow_sampler`].
/// Flow schedule resolver that honors an explicit request shift on native and curated grids.
pub fn resolve_flow_schedule_with_shift(
    scheduler_name: Option<&str>,
    shift: Option<f32>,
    mu: f32,
    steps: usize,
    native: &[f32],
) -> gen_core::Result<Vec<f32>> {
    gen_core::sampling::flow_schedule_with_shift(scheduler_name, mu, shift, steps, native)
}

pub fn resolve_flow_schedule(
    scheduler_name: Option<&str>,
    mu: f32,
    steps: usize,
    native: &[f32],
) -> Vec<f32> {
    let ms = gen_core::sampling::FlowModelSampling::with_shift(TimestepConvention::Sigma, mu);
    resolve_schedule(scheduler_name, &ms, steps, native)
}

/// The curated unified-framework **sampler** menu (epic 7114 decision 2) as capability strings — every
/// [`gen_core::sampling::Solver`] name, in menu order. A migrated engine advertises this in its
/// [`gen_core::generator::Capabilities`] `samplers` list (plus any legacy alias it still honors, e.g.
/// `flow_match`) so the per-generation `sampler` knob can select any curated integrator.
pub fn curated_sampler_names() -> Vec<&'static str> {
    gen_core::sampling::Solver::ALL
        .iter()
        .map(|s| s.name())
        .collect()
}

/// The curated unified-framework **scheduler** menu (epic 7114 decision 2) as capability strings —
/// every [`gen_core::sampling::Scheduler`] name, in menu order. Engines that expose the sigma-schedule
/// axis advertise this in their `schedulers` list; selecting one builds the schedule via
/// [`gen_core::sampling::schedule_sigmas`].
pub fn curated_scheduler_names() -> Vec<&'static str> {
    gen_core::sampling::Scheduler::ALL
        .iter()
        .map(|s| s.name())
        .collect()
}

/// The curated `menu` plus any legacy `aliases` an engine still honors (deduped, preserving order).
/// Each alias falls back to euler / the engine's native schedule through the N3 path in
/// [`run_curated_sampler`] / [`resolve_schedule`], so it stays valid against
/// [`gen_core::generator::Capabilities::validate_request`] without changing behaviour. A convenience for
/// building a migrated engine's `samplers` / `schedulers` capability lists (e.g.
/// `menu_with_aliases(curated_sampler_names(), &["flow_match_euler"])`).
pub fn menu_with_aliases(
    mut menu: Vec<&'static str>,
    aliases: &[&'static str],
) -> Vec<&'static str> {
    for &a in aliases {
        if !menu.contains(&a) {
            menu.push(a);
        }
    }
    menu
}

// =================================================================================================
// Joint two-stream (video+audio) curated sampling — LTX's cross-modal denoise (epic 7114 P4, sc-7125).
// The candle twin of mlx-gen's `AvLatents` / `MlxAvLatentOps` / `run_av_curated_sampler`.
// =================================================================================================

/// A joint video+audio latent pair — the [`gen_core::sampling::LatentOps::Latent`] for LTX's
/// cross-modal denoise, whose two streams are integrated **together** by one curated solver each step
/// (the AvDiT couples them via cross-modal attention). The single-`Tensor` [`CandleLatentOps`] cannot
/// represent this, so the two-stream variant exists.
#[derive(Clone)]
pub struct AvLatents {
    pub video: Tensor,
    pub audio: Tensor,
}

/// [`gen_core::sampling::LatentOps`] over [`AvLatents`] — applies each solver op to BOTH streams, so the
/// gen-core curated solvers (Euler / Heun / DPM++ 2M·SDE / UniPC / ancestral / DDIM) drive LTX's joint
/// video+audio denoise. Each per-stream op reuses [`CandleLatentOps`], so the byte-parity rules
/// (`scale(x, 1)` / `axpy(1, …)` elide the multiply) hold per stream.
#[derive(Clone, Copy, Debug, Default)]
pub struct CandleAvLatentOps;

impl LatentOps for CandleAvLatentOps {
    type Latent = AvLatents;

    fn scale(&self, x: &AvLatents, scale: f32) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: CandleLatentOps.scale(&x.video, scale)?,
            audio: CandleLatentOps.scale(&x.audio, scale)?,
        })
    }

    fn add(&self, a: &AvLatents, b: &AvLatents) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: CandleLatentOps.add(&a.video, &b.video)?,
            audio: CandleLatentOps.add(&a.audio, &b.audio)?,
        })
    }

    fn sub(&self, a: &AvLatents, b: &AvLatents) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: CandleLatentOps.sub(&a.video, &b.video)?,
            audio: CandleLatentOps.sub(&a.audio, &b.audio)?,
        })
    }

    fn axpy(&self, a: f32, x: &AvLatents, b: f32, y: &AvLatents) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: CandleLatentOps.axpy(a, &x.video, b, &y.video)?,
            audio: CandleLatentOps.axpy(a, &x.audio, b, &y.audio)?,
        })
    }

    fn randn_like(&self, x: &AvLatents, seed: u64, step: usize) -> gen_core::Result<AvLatents> {
        // Distinct subkeys per stream (the audio seed is XOR-shifted) so the two streams' stochastic
        // noise is decorrelated; each reuses the per-step `StepRng`-equivalent derivation.
        Ok(AvLatents {
            video: CandleLatentOps.randn_like(&x.video, seed, step)?,
            audio: CandleLatentOps.randn_like(&x.audio, seed ^ 0xA5A5_5A5A_C3C3_3C3C, step)?,
        })
    }
}

/// Drive a curated unified solver over LTX's **joint video+audio** flow-match schedule — the two-stream
/// sibling of [`run_flow_sampler`] (epic 7114 P4, sc-7125). The model is velocity-prediction over the
/// FLOW [`TimestepConvention::Sigma`] convention for BOTH streams; `predict(av_in, sigma)` returns the
/// raw `(video_velocity, audio_velocity)` as an [`AvLatents`]. Cancel + progress route through the
/// `denoise` callback exactly as [`run_curated_sampler`]. Used for LTX's distilled T2V+A path (the
/// per-token-σ I2V path with its post-step mask blend stays native).
#[allow(clippy::too_many_arguments)]
pub fn run_av_curated_sampler(
    sampler_name: Option<&str>,
    sigmas: &[f32],
    latents: AvLatents,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    mut predict: impl FnMut(&AvLatents, f32) -> Result<AvLatents>,
) -> Result<AvLatents> {
    use gen_core::sampling::{denoise as gc_denoise, FlowModelSampling};

    crate::step_cache::reset_cache();
    let ops = CandleAvLatentOps;
    let ms = FlowModelSampling::new(TimestepConvention::Sigma);
    let total = sigmas.len().saturating_sub(1).max(1) as u32;
    let solver = resolved_solver(sampler_name);
    let sampler = solver.boxed::<CandleAvLatentOps>();
    crate::execution::runtime(latents.video.device(), latents.video.dtype());
    crate::execution::runtime(latents.audio.device(), latents.audio.dtype());
    crate::execution::schedule(solver.name(), sigmas, "Flow/Sigma/audio-video");

    let mut denoise_fn = |x: &AvLatents, sigma: f32| -> gen_core::Result<AvLatents> {
        if cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        let current = (sigmas.iter().filter(|&&s| s > sigma).count() as u32 + 1).min(total);
        crate::step_cache::begin_step(current.saturating_sub(1) as usize, total as usize);
        on_progress(Progress::Step { current, total });
        gc_denoise(&ops, &ms, x, sigma, |xin, t| {
            predict(xin, t).map_err(Into::into)
        })
    };

    sampler
        .sample(&ops, &ms, &mut denoise_fn, latents, sigmas, seed)
        .map_err(CandleError::from)
}

// =================================================================================================
// SCM / TrigFlow continuous-time-consistency sampler — the CFG-free, 1–4 step SANA-Sprint loop
// (epic 11776, story sc-11781; the candle twin of `mlx-gen-sana::scm` + `denoise_sprint`).
//
// ## Why this is NOT the unified flow-match sampler
//
// The epic-7114 unified framework ([`run_flow_sampler`] / the `Solver` menu) integrates in **sigma
// space** with an `x0 = k_x·x + k_out·output` recombination. SCM is a different parameterization: it
// works in **angle / atan space** (`t ∈ [0, π/2]`, the TrigFlow continuous-time-consistency map),
// predicts `x0 = cos(s)·x − sin(s)·output`, and **renoises** to the next angle
// `x_t = cos(t)·x0 + sin(t)·noise·σ_data`. The model output itself is recombined trigonometrically
// *before* the scheduler step. None of that maps onto the flow-match `ModelSampling` / `Solver`
// contract, so SCM is a dedicated scheduler + driver here (the consistency analog of the curated
// solver menu). What it DOES reuse is the run-loop contract — per-step cancel + monotone progress —
// and [`CandleLatentOps::randn_like`]'s per-step subkey derivation for the between-step renoise, so
// the stochastic noise matches the rest of candle-gen's D6 determinism convention.
//
// ## Guidance axis (epic 7434)
//
// SANA-Sprint is **CFG-free**: a single trunk forward per step with the guidance scale fed as an
// *embedded scalar* (the trunk's guidance embedder). There is no cond/uncond pair to combine, so the
// epic-7434 guidance library (`cfg` / `cfg_rescale` / `apg` / `cfg_pp` — all *combine* operators) does
// not apply; Sprint slots onto the guidance axis as the embedded / CFG-free case. The embedded
// guidance forward lives INSIDE the caller's `predict` closure, so this driver stays trunk-agnostic.
// =================================================================================================

pub use gen_core::sampling::{
    ScmScheduler, SCM_DEFAULT_INTERMEDIATE_TIMESTEP, SCM_DEFAULT_MAX_TIMESTEP, SCM_SIGMA_DATA,
};

/// Typed `FamilyDriver` for Candle's SCM / TrigFlow continuous-time consistency loop (`SW-6969`).
///
/// Generic over its forward-evaluation seam so weights-free Tier 0 conformance tests can verify
/// slicing, read-only boundary clean estimates, cancellation, and typed refusals without weights.
pub struct ScmDriver<F> {
    support: crate::driver::DriverSupport,
    scheduler: ScmScheduler,
    start_step: usize,
    forward: std::cell::RefCell<F>,
}

impl<F> ScmDriver<F>
where
    F: FnMut(&Tensor, f32) -> Result<Tensor>,
{
    /// Construct a Candle SCM driver over `scheduler` starting at `start_step`.
    pub fn new(scheduler: ScmScheduler, start_step: usize, forward: F) -> Self {
        Self {
            support: crate::driver::DriverSupport {
                driver_id: "candle_scm_trigflow",
                arbitrary_slice: true,
                carry_history: true,
                reset_history: true,
                renoise_from_clean: false,
                geometry_change: false,
                read_only_boundary_estimate: true,
                previous_estimate_capture: false,
                uses_global_rng: false,
                refusal_reasons: crate::driver::DriverRefusalReasons {
                    renoise_from_clean: "SCM TrigFlow owns its angle renoise and refuses external Renoise transitions",
                    geometry_change: "SCM TrigFlow does not support mid-trajectory spatial resampling",
                    ..crate::driver::DriverRefusalReasons::default()
                },
            },
            scheduler,
            start_step,
            forward: std::cell::RefCell::new(forward),
        }
    }

    fn trigflow_pred_x0(
        &self,
        latents: &Tensor,
        abs_step: usize,
    ) -> gen_core::Result<(Tensor, f32)> {
        let sd = self.scheduler.sigma_data as f64;
        let s = self.scheduler.timesteps[abs_step];
        let t_next = self.scheduler.timesteps[abs_step + 1];
        let scm_t = self.scheduler.scm_timestep(abs_step);
        let in_scale = self.scheduler.input_scale(abs_step) as f64;

        // model input = (latents / σ_data) · sqrt(scm_t² + (1-scm_t)²).
        let lat_in = latents
            .affine(in_scale / sd, 0.0)
            .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
        let raw = (self.forward.borrow_mut())(&lat_in, scm_t).map_err(gen_core::Error::from)?;

        // diffusers trigflow recombination (uses the SCALED lat_in, not the raw latent):
        //   noise_pred = ((1-2·scm_t)·lat_in + (1-2·scm_t+2·scm_t²)·raw) / in_scale · σ_data.
        let (a, b) = ScmScheduler::trigflow_recombine_weights(scm_t);
        let combined = lat_in
            .affine(a as f64, 0.0)
            .and_then(|lhs| lhs.add(&raw.affine(b as f64, 0.0)?))
            .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
        let model_output = combined
            .affine(sd / in_scale, 0.0)
            .map_err(|e| gen_core::Error::Msg(e.to_string()))?;

        // SCMScheduler.step: pred_x0 = cos(s)·latents − sin(s)·model_output.
        let pred_x0 = latents
            .affine(s.cos() as f64, 0.0)
            .and_then(|lhs| lhs.sub(&model_output.affine(s.sin() as f64, 0.0)?))
            .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
        Ok((pred_x0, t_next))
    }
}

impl<F> crate::driver::FamilyDriver<Tensor> for ScmDriver<F>
where
    F: FnMut(&Tensor, f32) -> Result<Tensor>,
{
    fn support(&self) -> &crate::driver::DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: crate::driver::SliceInput<'_, Tensor>,
        state: &mut crate::driver::DriverRunState,
        hooks: &mut crate::driver::StepHooks<'_, Tensor>,
    ) -> gen_core::Result<gen_core::BoundaryState<Tensor>> {
        self.support.validate_slice(&input, state)?;
        let n = self.scheduler.num_steps();
        let start = self.start_step.min(n);
        let active_steps = n - start;
        if input.total_steps != active_steps {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: total_steps={} does not match active SCM step count={active_steps}",
                self.support.driver_id, input.total_steps
            )));
        }
        state.enter_slice(&input)?;

        let ops = CandleLatentOps;
        let sd = self.scheduler.sigma_data as f64;
        let single_step = self.scheduler.is_single_step();
        let mut latents = match input.state {
            gen_core::BoundaryState::XSigma(x)
            | gen_core::BoundaryState::CleanEstimate { latent: x, .. }
            | gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
        };
        let mut denoised = latents.clone();

        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            let abs_step = start + step;
            let s = self.scheduler.timesteps[abs_step];
            let t_next = self.scheduler.timesteps[abs_step + 1];
            let info = crate::driver::DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: crate::driver::DriverEvaluationKind::Trajectory,
                sigma: s,
                next_sigma: t_next,
            };
            // Best-effort observation of the running (σ_data-scaled) latent entering this step.
            hooks.observe(&info, &latents)?;

            let (pred_x0, next_angle) = self.trigflow_pred_x0(&latents, abs_step)?;
            state.record_evaluation(crate::driver::DriverEvaluationKind::Trajectory);

            // Renoise to the next angle (skipped on the final / single-step transition, matching
            // diffusers `if len(self.timesteps) > 1`). The per-step subkey reuses the shared D6 derivation.
            let is_terminal_step = single_step || abs_step + 1 >= n;
            latents = if is_terminal_step {
                pred_x0
            } else {
                denoised = pred_x0.clone();
                let _draw = state.next_draw_index();
                let noise = ops
                    .randn_like(&latents, input.seed, abs_step)?
                    .affine(sd, 0.0)
                    .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
                pred_x0
                    .affine(next_angle.cos() as f64, 0.0)
                    .and_then(|lhs| lhs.add(&noise.affine(next_angle.sin() as f64, 0.0)?))
                    .map_err(|e| gen_core::Error::Msg(e.to_string()))?
            };
            latents = hooks.post_step(&info, latents)?;
            if is_terminal_step {
                denoised = latents.clone();
            }
            hooks.materialize(&info, &latents)?;
            state.record_outer_step(step);
            hooks.emit_progress(&info);
        }
        state.finish_slice(input.span.end);

        if input.request_boundary_estimate {
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            let est = if input.span.end < input.total_steps {
                let abs_step = start + input.span.end;
                let (pred_x0, _) = self.trigflow_pred_x0(&latents, abs_step)?;
                state.record_evaluation(crate::driver::DriverEvaluationKind::BoundaryEstimate);
                pred_x0
                    .affine(1.0 / sd, 0.0)
                    .map_err(|e| gen_core::Error::Msg(e.to_string()))?
            } else {
                state.record_evaluation(crate::driver::DriverEvaluationKind::BoundaryEstimate);
                denoised
                    .affine(1.0 / sd, 0.0)
                    .map_err(|e| gen_core::Error::Msg(e.to_string()))?
            };
            return Ok(gen_core::BoundaryState::CleanEstimate {
                latent: est,
                source: gen_core::EstimateSource::EndpointEvaluation,
            });
        }

        if input.span.end == input.total_steps {
            let out = denoised
                .affine(1.0 / sd, 0.0)
                .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
            Ok(gen_core::BoundaryState::CleanEstimate {
                latent: out,
                source: gen_core::EstimateSource::EndpointEvaluation,
            })
        } else {
            Ok(gen_core::BoundaryState::XSigma(latents))
        }
    }
}

/// Drive the SCM / TrigFlow **CFG-free few-step** consistency loop — the SANA-Sprint denoise. One
/// trunk forward per step (no CFG uncond pass), a faithful port of diffusers `SanaSprintPipeline`'s
/// denoise + `SCMScheduler.step`:
///
/// 1. pre-scale the seed latent by `sigma_data` (diffusers `latents = latents * sigma_data`);
/// 2. per step `i` over the angle schedule `s = timesteps[i]`:
///    * `scm_t = sin(s)/(cos(s)+sin(s))`; model input = `(latents / σ_data) · sqrt(scm_t²+(1−scm_t)²)`;
///    * ONE `predict(lat_in, scm_t)` (the caller's embedded-guidance trunk forward — CFG-free);
///    * recombine the raw output trigonometrically, `· σ_data`;
///    * `x0 = cos(s)·latents − sin(s)·model_output`; renoise to the next angle
///      `latents = cos(t')·x0 + sin(t')·noise·σ_data` (skipped on the final / single-step transition);
/// 3. return `denoised / σ_data` (the diffusers decode input).
///
/// `predict(lat_in, scm_t)` returns the RAW trunk output; the trigflow recombination + renoise live
/// here, so the driver is trunk-agnostic (the embedded guidance scalar is captured by the closure).
/// Cancel + monotone progress mirror the [`run_curated_sampler`] run-loop contract.
///
/// ## The `preview` seam (epic 16948, sc-16949)
///
/// `preview` is the same opt-in [`crate::preview::PreviewHook`] the curated drivers take, but keyed
/// differently: SCM walks `ScmScheduler` **angle timesteps**, not a descending σ array, so
/// `PreviewCounter::new(sigmas)` does not apply and this driver numbers frames with
/// [`PreviewCounter::with_steps`] on the step index instead. `None` is byte-identical to a run
/// without it; a `Some` hook over an inert sink costs one `is_active()` check per step.
///
/// **The hook receives the running `latents`, which are pre-scaled by `sigma_data`.** This loop
/// multiplies the seed latent by `σ_data` on entry and divides the result back out on exit, so a
/// family's projector must apply the same `1/σ_data` correction before projecting. This mirrors the
/// `inverse_sigma_data` argument the MLX Sprint preview carries.
///
/// An uncorrected frame is **flatter, not brighter** — the direction epic 16948 predicted is the
/// wrong way round, and sc-16959 measured it on real Sprint weights. `σ_data = 0.5` for Sprint, so
/// the pre-scale *shrinks* the latent and the projection collapses *toward* the fit's intercept
/// rather than toward the rails: over SANA-Sprint's SCM prior the uncorrected frame's rail-clipped
/// fraction is **0.0000**, *lower* than the corrected frame's 0.0003 (base SANA's own flow prior sits
/// at 0.0007). Rail-clipping is therefore not the statistic that catches a missing correction on this
/// driver. Contrast about the intercept is, and it comes out at exactly the scale factor: mean |Δ|
/// from the intercept frame is **25.93** corrected against **12.96** uncorrected, a ratio of 2.0008.
/// See `docs/migration/evidence/sc-16959-sana-candle-preview.md`.
pub fn run_scm_sampler(
    scheduler: &ScmScheduler,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
) -> Result<Tensor> {
    let sd = scheduler.sigma_data as f64;
    let latents = latents.affine(sd, 0.0)?;
    run_scm_sampler_from(
        scheduler,
        0,
        latents,
        seed,
        cancel,
        on_progress,
        preview,
        predict,
    )
}

/// Run an SCM/TrigFlow schedule tail from `start_step` over an already `sigma_data`-scaled latent.
/// The caller renoises an encoded source to `scheduler.timesteps[start_step]`; starting at the clean
/// endpoint runs no model steps and returns the source after undoing the scale.
#[allow(clippy::too_many_arguments)] // mirrors the full SCM driver plus an explicit img2img start
pub fn run_scm_sampler_from(
    scheduler: &ScmScheduler,
    start_step: usize,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
) -> Result<Tensor> {
    let n = scheduler.num_steps();
    let start = start_step.min(n);
    let active_steps = n - start;
    let single_step = scheduler.is_single_step();
    crate::execution::runtime(latents.device(), latents.dtype());
    crate::execution::schedule("scm", &scheduler.timesteps[start..], "TrigFlow");
    crate::execution::policy(
        "scm",
        serde_json::json!({"sigma_data_bits":scheduler.sigma_data.to_bits(),"single_step":single_step}),
    );
    // Step-index keyed: this loop has no σ schedule for the sigma-keyed counter to search.
    let previews = preview.map(|hook| (hook, PreviewCounter::with_steps(active_steps)));
    let driver = ScmDriver::new(scheduler.clone(), start, predict);
    let mut run_state = crate::driver::DriverRunState::new();
    let mut on_observe = |info: &crate::driver::DriverStepInfo, latents: &Tensor| {
        if let Some((hook, counter)) = &previews {
            hook.emit_step(counter, info.outer_step, latents);
        }
        Ok(())
    };
    let mut hooks = crate::driver::StepHooks::new(on_progress);
    hooks.on_observe = Some(&mut on_observe);
    let out = crate::driver::run_candle_driver_slices(
        &driver,
        [crate::driver::SliceSpec::full(active_steps)],
        gen_core::BoundaryState::XSigma(latents),
        active_steps,
        seed,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, state, _| Ok(state),
    )?;
    Ok(match out {
        gen_core::BoundaryState::XSigma(x)
        | gen_core::BoundaryState::CleanEstimate { latent: x, .. }
        | gen_core::BoundaryState::RouteSpecific { state: x, .. } => x,
    })
}

// =================================================================================================
// Shared Chained-Pass Execution for Candle Image Routes (`SW-7047`, `FEAT-2`, `PIPE-2..4`, `HOOK-5`)
// =================================================================================================

/// Pass lifecycle and boundary transition callbacks for [`run_candle_chained_denoise_plan`]
/// (`SW-7047`, `PIPE-4`, `PIPE-15`).
pub trait CandleChainedPassCallbacks {
    /// Apply pass-local state (adapter overrides, guidance, guidance_operator) before `pass` runs.
    fn begin_pass(&mut self, _pass: &gen_core::CompiledChainedPass) -> Result<()> {
        Ok(())
    }

    /// Always invoked after `pass` completes, errors, or cancels so pass-local state is reverted.
    fn end_pass(&mut self, _pass: &gen_core::CompiledChainedPass) -> Result<()> {
        Ok(())
    }

    /// Execute a pixel-space `Decode -> resize(width, height) -> Encode` round-trip (used by
    /// `ChainedDenoiseTransitionMode::PixelRoundTrip` and native `hires_fix` composition).
    fn pixel_round_trip(
        &mut self,
        _prev_pass: &gen_core::CompiledChainedPass,
        _next_pass: &gen_core::CompiledChainedPass,
        _x0: Tensor,
        width: u32,
        height: u32,
    ) -> Result<Tensor> {
        Err(CandleError::from(gen_core::Error::Unsupported(format!(
            "chained pass PixelRoundTrip({width}x{height}) requires a shared VAE decode -> resize -> encode callback"
        ))))
    }

    /// Execute an explicit route-owned boundary transition (`ChainedDenoiseTransitionMode::RouteSupplied`).
    fn route_supplied_transition(
        &mut self,
        _prev_pass: &gen_core::CompiledChainedPass,
        _next_pass: &gen_core::CompiledChainedPass,
        route_key: &str,
        _state: gen_core::BoundaryState<Tensor>,
    ) -> Result<gen_core::BoundaryState<Tensor>> {
        Err(CandleError::from(gen_core::Error::Unsupported(format!(
            "chained pass RouteSupplied('{route_key}') requires a route-supplied transition callback"
        ))))
    }
}

/// Default no-op callbacks for chains using only `Start`, `Continue`, `Renoise`, and `LatentResample`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopCandleChainedPassCallbacks;

impl CandleChainedPassCallbacks for NoopCandleChainedPassCallbacks {}

/// Bilinear latent spatial resampler shared by Candle `LatentResample` pass transitions (`SW-7047`).
///
/// Supports `[B, C, H, W]`, `[B, C, 1, H, W]`, and packed `[B, T, C*patch^2]` latents using
/// `gen_core`'s exact half-pixel bilinear resize math, preserving tensor dtype and device.
pub fn resample_candle_latent_bilinear(
    latent: &Tensor,
    prev_geometry: Option<(u32, u32)>,
    spatial_factor: (u16, u16),
    temporal_factor: u16,
) -> Result<Tensor> {
    resample_candle_latent_bilinear_with_geometry(
        latent,
        prev_geometry,
        spatial_factor,
        temporal_factor,
        2,
        8,
    )
}

/// Geometry-parameterized bilinear latent spatial resampler honoring propagated
/// `(patch_size, vae_spatial_scale)` from [`gen_core::CompiledChainedPass`] (`SW-7047`).
pub fn resample_candle_latent_bilinear_with_geometry(
    latent: &Tensor,
    prev_geometry: Option<(u32, u32)>,
    spatial_factor: (u16, u16),
    temporal_factor: u16,
    patch_size: usize,
    vae_spatial_scale: usize,
) -> Result<Tensor> {
    if spatial_factor.0 == 0 || spatial_factor.1 == 0 || temporal_factor == 0 {
        return Err(CandleError::from(gen_core::Error::Unsupported(format!(
            "LatentResample requires non-zero factors, got spatial={spatial_factor:?} temporal={temporal_factor}"
        ))));
    }
    if spatial_factor == (1, 1) && temporal_factor == 1 {
        return Ok(latent.clone());
    }
    if temporal_factor != 1 {
        return Err(CandleError::from(gen_core::Error::Unsupported(format!(
            "image LatentResample does not support temporal_factor={temporal_factor} != 1"
        ))));
    }
    let orig_dtype = latent.dtype();
    let device = latent.device();
    let f32_buf: Vec<f32> = latent
        .to_dtype(candle_core::DType::F32)?
        .flatten_all()?
        .to_vec1()?;
    let resized = match latent.dims() {
        &[b_sz, channels, src_h, src_w] => {
            let dst_h = src_h
                .checked_mul(usize::from(spatial_factor.1))
                .ok_or_else(|| CandleError::Msg("LatentResample dst_h overflow".into()))?;
            let dst_w = src_w
                .checked_mul(usize::from(spatial_factor.0))
                .ok_or_else(|| CandleError::Msg("LatentResample dst_w overflow".into()))?;
            let out = gen_core::resize_bilinear_half_pixel_clamp_f32(
                &f32_buf, b_sz, channels, src_h, src_w, dst_h, dst_w,
            )
            .map_err(CandleError::from)?;
            Tensor::from_vec(out, (b_sz, channels, dst_h, dst_w), device)?
        }
        &[b_sz, channels, 1, src_h, src_w] => {
            let dst_h = src_h
                .checked_mul(usize::from(spatial_factor.1))
                .ok_or_else(|| CandleError::Msg("LatentResample dst_h overflow".into()))?;
            let dst_w = src_w
                .checked_mul(usize::from(spatial_factor.0))
                .ok_or_else(|| CandleError::Msg("LatentResample dst_w overflow".into()))?;
            let out = gen_core::resize_bilinear_half_pixel_clamp_f32(
                &f32_buf, b_sz, channels, src_h, src_w, dst_h, dst_w,
            )
            .map_err(CandleError::from)?;
            Tensor::from_vec(out, (b_sz, channels, 1, dst_h, dst_w), device)?
        }
        &[b_sz, _tokens, packed_channels] => {
            let Some((prev_w, prev_h)) = prev_geometry else {
                return Err(CandleError::from(gen_core::Error::Unsupported(
                    "packed LatentResample requires departing pass geometry".into(),
                )));
            };
            let patch_size = patch_size.max(1);
            let vae_spatial_scale = vae_spatial_scale.max(1);
            let patch_area = patch_size * patch_size;
            if !packed_channels.is_multiple_of(patch_area) {
                return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                    "packed LatentResample packed_channels={packed_channels} is not divisible by patch_size^2={patch_area}"
                ))));
            }
            let channels = packed_channels / patch_area;
            let src_lat_h = (prev_h as usize) / vae_spatial_scale;
            let src_lat_w = (prev_w as usize) / vae_spatial_scale;
            let dst_lat_h = src_lat_h
                .checked_mul(usize::from(spatial_factor.1))
                .ok_or_else(|| CandleError::Msg("packed LatentResample dst_h overflow".into()))?;
            let dst_lat_w = src_lat_w
                .checked_mul(usize::from(spatial_factor.0))
                .ok_or_else(|| CandleError::Msg("packed LatentResample dst_w overflow".into()))?;
            let unpacked = gen_core::unpack_packed_latents_f32(
                &f32_buf, b_sz, channels, src_lat_h, src_lat_w, patch_size,
            )
            .map_err(CandleError::from)?;
            let resized_unpacked = gen_core::resize_bilinear_half_pixel_clamp_f32(
                &unpacked, b_sz, channels, src_lat_h, src_lat_w, dst_lat_h, dst_lat_w,
            )
            .map_err(CandleError::from)?;
            let repacked = gen_core::repack_unpacked_latents_f32(
                &resized_unpacked,
                b_sz,
                channels,
                dst_lat_h,
                dst_lat_w,
                patch_size,
            )
            .map_err(CandleError::from)?;
            let dst_tokens = (dst_lat_h / patch_size) * (dst_lat_w / patch_size);
            Tensor::from_vec(repacked, (b_sz, dst_tokens, packed_channels), device)?
        }
        other => {
            return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                "LatentResample does not support Candle latent shape {other:?}"
            ))));
        }
    };
    if orig_dtype == candle_core::DType::F32 {
        Ok(resized)
    } else {
        Ok(resized.to_dtype(orig_dtype)?)
    }
}

/// Shared [`gen_core::FamilyDriver`] driving one [`gen_core::CompiledChainedPass`] over
/// [`CandleLatentOps`] and any curated [`gen_core::sampling::Solver`] (`SW-7047`).
pub struct CandleCuratedPassDriver<'a, PredictFn> {
    support: crate::driver::DriverSupport,
    pass: gen_core::CompiledChainedPass,
    ms: &'a dyn gen_core::sampling::ModelSampling,
    predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
    preview: Option<(&'a PreviewHook<'a>, std::rc::Rc<PreviewCounter>)>,
}

impl<'a, PredictFn> CandleCuratedPassDriver<'a, PredictFn> {
    pub fn new(
        pass: gen_core::CompiledChainedPass,
        ms: &'a dyn gen_core::sampling::ModelSampling,
        predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
    ) -> Self {
        Self::with_preview(pass, ms, predict, None)
    }

    fn with_preview(
        pass: gen_core::CompiledChainedPass,
        ms: &'a dyn gen_core::sampling::ModelSampling,
        predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
        preview: Option<(&'a PreviewHook<'a>, std::rc::Rc<PreviewCounter>)>,
    ) -> Self {
        Self {
            support: crate::driver::DriverSupport {
                driver_id: "candle_curated_chained_driver",
                arbitrary_slice: true,
                carry_history: true,
                reset_history: true,
                renoise_from_clean: true,
                geometry_change: true,
                read_only_boundary_estimate: true,
                previous_estimate_capture: true,
                uses_global_rng: false,
                refusal_reasons: crate::driver::DriverRefusalReasons::default(),
            },
            pass,
            ms,
            predict,
            preview,
        }
    }
}

impl<'a, PredictFn> crate::driver::FamilyDriver<Tensor> for CandleCuratedPassDriver<'a, PredictFn>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Tensor, f32) -> Result<Tensor>,
{
    fn support(&self) -> &crate::driver::DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: crate::driver::SliceInput<'_, Tensor>,
        state: &mut crate::driver::DriverRunState,
        hooks: &mut crate::driver::StepHooks<'_, Tensor>,
    ) -> gen_core::Result<gen_core::BoundaryState<Tensor>> {
        use gen_core::sampling::{denoise as gc_denoise, SolverRunState};

        self.support.validate_slice(&input, state)?;
        state.enter_slice(&input)?;
        if input.span.start == 0 {
            crate::step_cache::reset_cache();
        }

        let ops = CandleLatentOps;
        let sigmas = self.pass.schedule.sigmas();
        let solver = resolved_solver(Some(&self.pass.sampler));
        let sampler = solver.boxed::<CandleLatentOps>();

        let mut solver_state = if input.history == crate::driver::DriverHistoryPolicy::Carry
            && input.transition == crate::driver::SliceTransition::Continue
        {
            let mut carried = state
                .take_history::<SolverRunState<CandleLatentOps>>()
                .ok_or_else(|| {
                    gen_core::Error::Unsupported(format!(
                        "{}: Continue + Carry requires carried SolverRunState history, but none was present",
                        self.support.driver_id
                    ))
                })?;
            if carried.solver() != solver {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: Continue + Carry solver mismatch (carried '{}', requested '{}')",
                    self.support.driver_id,
                    carried.solver().name(),
                    solver.name()
                )));
            }
            if input.span.start == 0 {
                carried.rebind_for_continued_pass(sigmas.to_vec(), 0, input.seed)?;
            } else if carried.next_step() != input.span.start {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: intra-pass Continue + Carry requires contiguous span start {} == carried next_step {}",
                    self.support.driver_id,
                    input.span.start,
                    carried.next_step()
                )));
            }
            carried
        } else {
            let _ = state.take_history::<SolverRunState<CandleLatentOps>>();
            SolverRunState::new_at_step(solver, sigmas, input.span.start)
        };

        let boundary_est_source = self.pass.boundary_estimate_source_for_phase(input.phase);
        if input.request_boundary_estimate
            && boundary_est_source == gen_core::EstimateSource::PreviousEvaluation
            && input.span.end > 0
            && input.span.end < sigmas.len()
        {
            solver_state.enable_primary_estimate_capture(input.span.end - 1)?;
        }

        let mut x = match input.state {
            gen_core::BoundaryState::XSigma(t)
            | gen_core::BoundaryState::CleanEstimate { latent: t, .. }
            | gen_core::BoundaryState::RouteSpecific { state: t, .. } => t,
        };
        crate::execution::runtime(x.device(), x.dtype());
        if input.phase == 0 {
            crate::execution::schedule(
                solver.name(),
                sigmas,
                &format!("{:?}", self.ms.prediction()),
            );
        }

        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            let sigma = sigmas[step];
            let next_sigma = sigmas[step + 1];
            let info = crate::driver::DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: crate::driver::DriverEvaluationKind::Trajectory,
                sigma,
                next_sigma,
            };

            let mut denoise_fn = |cur: &Tensor, s: f32| -> gen_core::Result<Tensor> {
                if input.cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                crate::step_cache::begin_step(step, input.total_steps);
                if let Some((hook, counter)) = &self.preview {
                    hook.emit_step_with_sigma(counter, self.pass.outer_step_offset + step, s, cur);
                }
                state.record_evaluation(crate::driver::DriverEvaluationKind::Trajectory);
                gc_denoise(&ops, self.ms, cur, s, |xin, t| {
                    with_chained_pass_step_coords(Some((step, input.total_steps)), || {
                        with_pass_guidance_operator(self.pass.guidance_operator, || {
                            with_chained_pass_guidance(self.pass.guidance, || {
                                (self.predict.borrow_mut())(&self.pass, xin, t).map_err(Into::into)
                            })
                        })
                    })
                })
            };

            x = sampler.sample_span(
                &ops,
                self.ms,
                &mut denoise_fn,
                x,
                sigmas,
                input.seed,
                step..(step + 1),
                &mut solver_state,
            )?;
            for _ in 0..stochastic_draws_for_step(solver, sigma, next_sigma) {
                let _draw = state.next_draw_index();
            }

            x = hooks.post_step(&info, x)?;
            hooks.observe(&info, &x)?;
            hooks.materialize(&info, &x)?;
            state.record_outer_step(step);
            hooks.emit_progress(&info);
        }

        let boundary = if input.request_boundary_estimate {
            let sigma_end = sigmas[input.span.end];
            if sigma_end.abs() <= 1e-6 {
                // Terminal clean state (`sigma == 0.0`): already clean x0, zero extra evals.
                gen_core::BoundaryState::CleanEstimate {
                    latent: x,
                    source: gen_core::EstimateSource::PreviousEvaluation,
                }
            } else if boundary_est_source == gen_core::EstimateSource::PreviousEvaluation {
                let captured = solver_state.take_captured_primary_estimate(input.span.end - 1)?;
                gen_core::BoundaryState::CleanEstimate {
                    latent: captured.latent,
                    source: gen_core::EstimateSource::PreviousEvaluation,
                }
            } else {
                // Read-only endpoint clean estimate at `sigma_end`: does NOT advance draws or emit
                // spurious outer-step progress (`PIPE-3`, `PIPE-4`, `DEC-19`).
                if input.cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                state.record_evaluation(crate::driver::DriverEvaluationKind::BoundaryEstimate);
                let x0 = gc_denoise(&ops, self.ms, &x, sigma_end, |xin, t| {
                    let boundary_step = input.span.end.min(input.total_steps.saturating_sub(1));
                    with_chained_pass_step_coords(Some((boundary_step, input.total_steps)), || {
                        with_pass_guidance_operator(self.pass.guidance_operator, || {
                            with_chained_pass_guidance(self.pass.guidance, || {
                                (self.predict.borrow_mut())(&self.pass, xin, t).map_err(Into::into)
                            })
                        })
                    })
                })?;
                gen_core::BoundaryState::CleanEstimate {
                    latent: x0,
                    source: gen_core::EstimateSource::EndpointEvaluation,
                }
            }
        } else {
            gen_core::BoundaryState::XSigma(x)
        };

        state.set_history(solver_state);
        state.finish_slice(input.span.end);
        Ok(boundary)
    }
}

struct SharedCandleChainedHooks<'a, 'r, 'p, 'o, PredictFn, Cb> {
    ms: &'a dyn gen_core::sampling::ModelSampling,
    base_seed: u64,
    sample_index: u32,
    phase_transition_run: Option<&'r gen_core::RenderRun<'p, 'o>>,
    active_render_phase: &'a mut usize,
    predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
    preview: Option<(&'a PreviewHook<'a>, std::rc::Rc<PreviewCounter>)>,
    callbacks: &'a mut Cb,
    active_driver: Option<Box<dyn crate::driver::FamilyDriver<Tensor> + 'a>>,
}

impl<'a, 'r, 'p, 'o, PredictFn, Cb> gen_core::ChainedPassRunnerHooks<Tensor>
    for SharedCandleChainedHooks<'a, 'r, 'p, 'o, PredictFn, Cb>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Tensor, f32) -> Result<Tensor> + 'a,
    Cb: CandleChainedPassCallbacks,
{
    fn driver_for_pass<'b>(
        &'b mut self,
        pass: &gen_core::CompiledChainedPass,
    ) -> gen_core::Result<&'b dyn crate::driver::FamilyDriver<Tensor>> {
        let preview = self
            .preview
            .as_ref()
            .map(|(hook, counter)| (*hook, std::rc::Rc::clone(counter)));
        let driver = CandleCuratedPassDriver::with_preview(
            pass.clone(),
            self.ms,
            std::rc::Rc::clone(&self.predict),
            preview,
        );
        self.active_driver = Some(Box::new(driver));
        Ok(self.active_driver.as_deref().expect("active_driver set"))
    }

    fn begin_pass(&mut self, pass: &gen_core::CompiledChainedPass) -> gen_core::Result<()> {
        crate::execution::output_index(self.sample_index as usize);
        crate::execution::stream("chained_pass_seed", pass.pass_seed);
        self.callbacks.begin_pass(pass).map_err(Into::into)
    }

    fn end_pass(&mut self, pass: &gen_core::CompiledChainedPass) -> gen_core::Result<()> {
        self.active_driver = None;
        self.callbacks.end_pass(pass).map_err(Into::into)
    }

    fn transition_between_passes(
        &mut self,
        prev_pass: &gen_core::CompiledChainedPass,
        next_pass: &gen_core::CompiledChainedPass,
        state: gen_core::BoundaryState<Tensor>,
    ) -> gen_core::Result<gen_core::BoundaryState<Tensor>> {
        if let gen_core::ChainedDenoiseTransitionMode::RouteSupplied { route_key } =
            &next_pass.transition_in
        {
            return self
                .callbacks
                .route_supplied_transition(prev_pass, next_pass, route_key, state)
                .map_err(Into::into);
        }
        let prev_geom = prev_pass.geometry;
        let (patch_size, vae_spatial_scale) = prev_pass.resolved_packed_geometry();
        let callbacks = &mut *self.callbacks;
        gen_core::apply_chained_pass_boundary_transition_with(
            &CandleLatentOps,
            self.ms,
            &next_pass.transition_in,
            state,
            next_pass.schedule.entry_sigma(),
            next_pass.pass_seed,
            None,
            |x0, spatial_factor, temporal_factor| {
                resample_candle_latent_bilinear_with_geometry(
                    &x0,
                    prev_geom,
                    spatial_factor,
                    temporal_factor,
                    patch_size,
                    vae_spatial_scale,
                )
                .map_err(Into::into)
            },
            |x0, width, height| {
                callbacks
                    .pixel_round_trip(prev_pass, next_pass, x0, width, height)
                    .map_err(Into::into)
            },
        )
    }

    fn transition_within_pass(
        &mut self,
        pass: &gen_core::CompiledChainedPass,
        slice_idx: usize,
        state: gen_core::BoundaryState<Tensor>,
        run_state: &mut crate::driver::DriverRunState,
    ) -> gen_core::Result<gen_core::BoundaryState<Tensor>> {
        let Some(departing) = pass.slices.get(slice_idx) else {
            return Ok(state);
        };
        let boundary_step = departing.span.end;
        let low_res_action = pass
            .intra_pass_transitions
            .iter()
            .find(|t| t.step == boundary_step)
            .and_then(|t| {
                t.actions.iter().find_map(|a| match a {
                    gen_core::PhaseTransitionAction::CleanEstimateSpatialResizeRenoise {
                        scale_bits,
                        from_width,
                        from_height,
                        to_width,
                        to_height,
                    } => Some((
                        f32::from_bits(*scale_bits),
                        *from_width,
                        *from_height,
                        *to_width,
                        *to_height,
                    )),
                    _ => None,
                })
            });
        let Some((scale, low_width, low_height, full_width, full_height)) = low_res_action else {
            return Ok(state);
        };
        let (x0_low, source) = state.into_clean_estimate()?;
        let sigma_k = pass.schedule.sigmas()[boundary_step];
        let legal_quantum = pass.resolved_legal_quantum();
        let min_dim = pass.resolved_min_dim(low_width, low_height);
        let low_res_plan = gen_core::ResolvedLowResStartPlan {
            version: 1,
            k: boundary_step,
            scale,
            executed_steps: pass.executed_steps,
            low_width,
            low_height,
            full_width,
            full_height,
            legal_quantum,
            min_dim,
            estimate_source: source,
        };
        let orig_dtype = x0_low.dtype();
        let device = x0_low.device();
        let low_f32: Vec<f32> = x0_low
            .to_dtype(candle_core::DType::F32)
            .map_err(|e| gen_core::Error::from(CandleError::from(e)))?
            .flatten_all()
            .map_err(|e| gen_core::Error::from(CandleError::from(e)))?
            .to_vec1()
            .map_err(|e| gen_core::Error::from(CandleError::from(e)))?;
        let (patch_size, default_vae_scale) = pass.resolved_packed_geometry();
        let transitioned = match x0_low.dims() {
            &[b_sz, _low_tokens, packed_channels] => {
                let vae_spatial_scale = default_vae_scale;
                let patch_area = patch_size * patch_size;
                if !packed_channels.is_multiple_of(patch_area) {
                    return Err(gen_core::Error::Unsupported(format!(
                        "low_res_start packed_channels={packed_channels} is not divisible by patch_size^2={patch_area}"
                    )));
                }
                let channels = packed_channels / patch_area;
                let repacked = gen_core::transition_packed_clean_estimate_f32(
                    gen_core::BoundaryState::CleanEstimate {
                        latent: &low_f32,
                        source,
                    },
                    b_sz,
                    channels,
                    patch_size as u32,
                    vae_spatial_scale as u32,
                    &low_res_plan,
                    sigma_k,
                    self.ms,
                    self.base_seed,
                    self.sample_index,
                    pass.pass_index,
                    slice_idx,
                )?;
                let full_tokens = ((full_height as usize) / (vae_spatial_scale * patch_size))
                    * ((full_width as usize) / (vae_spatial_scale * patch_size));
                Tensor::from_vec(repacked, (b_sz, full_tokens, packed_channels), device)
                    .map_err(|e| gen_core::Error::from(CandleError::from(e)))?
            }
            &[b_sz, channels, low_h, _low_w] => {
                let vae_spatial_scale = ((low_height as usize) / low_h.max(1)).max(1);
                let noised = gen_core::transition_clean_estimate_f32(
                    gen_core::BoundaryState::CleanEstimate {
                        latent: &low_f32,
                        source,
                    },
                    b_sz,
                    channels,
                    vae_spatial_scale as u32,
                    &low_res_plan,
                    sigma_k,
                    self.ms,
                    self.base_seed,
                    self.sample_index,
                    pass.pass_index,
                    slice_idx,
                )?;
                let full_h = (full_height as usize) / vae_spatial_scale;
                let full_w = (full_width as usize) / vae_spatial_scale;
                Tensor::from_vec(noised, (b_sz, channels, full_h, full_w), device)
                    .map_err(|e| gen_core::Error::from(CandleError::from(e)))?
            }
            &[b_sz, channels, 1, low_h, _low_w] => {
                let vae_spatial_scale = ((low_height as usize) / low_h.max(1)).max(1);
                let noised = gen_core::transition_clean_estimate_f32(
                    gen_core::BoundaryState::CleanEstimate {
                        latent: &low_f32,
                        source,
                    },
                    b_sz,
                    channels,
                    vae_spatial_scale as u32,
                    &low_res_plan,
                    sigma_k,
                    self.ms,
                    self.base_seed,
                    self.sample_index,
                    pass.pass_index,
                    slice_idx,
                )?;
                let full_h = (full_height as usize) / vae_spatial_scale;
                let full_w = (full_width as usize) / vae_spatial_scale;
                Tensor::from_vec(noised, (b_sz, channels, 1, full_h, full_w), device)
                    .map_err(|e| gen_core::Error::from(CandleError::from(e)))?
            }
            other => {
                return Err(gen_core::Error::Unsupported(format!(
                    "low_res_start intra-pass transition does not support Candle latent shape {other:?}"
                )));
            }
        };
        let _draw = run_state.next_draw_index();
        if let Some(run) = self.phase_transition_run {
            let current = *self.active_render_phase;
            if current + 1 < run.plan().denoise_spans().len() {
                run.end_denoise_phase(current)?;
                let next = current + 1;
                run.begin_denoise_phase(next)?;
                *self.active_render_phase = next;
            }
        }
        let out = if orig_dtype == candle_core::DType::F32 {
            transitioned
        } else {
            transitioned
                .to_dtype(orig_dtype)
                .map_err(|e| gen_core::Error::from(CandleError::from(e)))?
        };
        Ok(gen_core::BoundaryState::XSigma(out))
    }
}

/// Compile a [`gen_core::ChainedPassRunnerPlan`] from a [`gen_core::RenderPlan`] carrying
/// `chained_denoise_passes: Some(spec)`, preserving pass-0-only `low_res_start` composition and
/// propagated `pixel_stride` geometry (`SW-7047`).
fn compile_candle_chained_plan_from_render_plan(
    plan: &gen_core::RenderPlan,
    chained_spec: &gen_core::ChainedDenoisePassesSpec,
    sampler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    sigmas: &[f32],
    seed: u64,
) -> Result<gen_core::ChainedPassRunnerPlan> {
    let base_seed = plan.base_seed();
    let sample_index = seed.wrapping_sub(base_seed) as u32;
    let sample_count = plan.image_count().max(1);
    let default_steps = u32::try_from(plan.executed_steps()).unwrap_or(1).max(1);
    let default_sampler = sampler_name.unwrap_or_else(|| plan.sampler());
    let (full_w, full_h) = plan.output_size();
    let mut defaults =
        gen_core::ChainedDenoisePassDefaults::new(default_steps, default_sampler, "native")
            .with_prediction(ms.prediction());
    defaults.guidance = Some(plan.guidance());
    if full_w > 0 && full_h > 0 {
        defaults.geometry = Some((full_w, full_h));
    }

    let resolved = gen_core::resolve_chained_denoise_plan_with_limits(
        plan.provider_id(),
        chained_spec,
        base_seed,
        sample_index,
        sample_count,
        None,
        None,
        plan.scheduler(),
        Some(plan.guidance()),
        &defaults,
        &gen_core::WholeJobWorkLimits::v1(),
        |pass_idx, sched_name, schedule_steps| {
            let explicit_sched = chained_spec
                .passes
                .get(pass_idx)
                .is_some_and(|p| p.scheduler.is_some());
            gen_core::build_inherited_pass_schedule(
                plan,
                ms,
                sigmas,
                explicit_sched,
                sched_name,
                schedule_steps,
            )
        },
    )
    .map_err(CandleError::from)?;

    let mut runner_plan = gen_core::ChainedPassRunnerPlan::compile_from_resolved_with_limits(
        &resolved,
        sample_count,
        &gen_core::WholeJobWorkLimits::v1(),
    )
    .map_err(CandleError::from)?;

    let stride = (plan.pixel_stride() > 0).then_some(plan.pixel_stride());
    for pass in &mut runner_plan.passes {
        pass.pixel_stride = stride;
        if let Some(s) = stride {
            let patch = if s >= 16 && s.is_multiple_of(2) { 2 } else { 1 };
            pass.patch_size = Some(patch);
            pass.vae_spatial_scale = Some((s / patch).max(1));
        }
    }

    if let Some(low_res) = plan.low_res_start().copied() {
        let pass0 = runner_plan.passes.first_mut().ok_or_else(|| {
            CandleError::from(gen_core::Error::Unsupported(
                "chained_denoise_passes plan has no pass 0 for low_res_start".into(),
            ))
        })?;
        if low_res.k == 0 || low_res.k >= pass0.executed_steps {
            return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                "{}: low_res_start k={} must lie strictly within pass 0 executed_steps={}",
                plan.provider_id(),
                low_res.k,
                pass0.executed_steps
            ))));
        }
        let orig_req_est = pass0
            .slices
            .last()
            .is_some_and(|s| s.request_boundary_estimate);
        pass0.estimate_source = Some(low_res.estimate_source);
        pass0.pixel_stride = Some(low_res.legal_quantum);
        pass0.min_dim = Some(low_res.min_dim);
        pass0
            .intra_pass_transitions
            .push(gen_core::ComposedPhaseTransition {
                step: low_res.k,
                boundary_sigma: pass0.schedule.sigmas()[low_res.k],
                actions: vec![
                    gen_core::PhaseTransitionAction::CleanEstimateSpatialResizeRenoise {
                        scale_bits: low_res.scale.to_bits(),
                        from_width: low_res.low_width,
                        from_height: low_res.low_height,
                        to_width: low_res.full_width,
                        to_height: low_res.full_height,
                    },
                ],
            });
        pass0.slices = vec![
            crate::driver::SliceSpec {
                pass: pass0.pass_index,
                phase: 0,
                span: 0..low_res.k,
                transition: crate::driver::SliceTransition::Start,
                history: crate::driver::DriverHistoryPolicy::Reset,
                geometry: Some((low_res.low_width, low_res.low_height)),
                request_boundary_estimate: true,
            },
            crate::driver::SliceSpec {
                pass: pass0.pass_index,
                phase: 1,
                span: low_res.k..pass0.executed_steps,
                transition: crate::driver::SliceTransition::Resample,
                history: crate::driver::DriverHistoryPolicy::Reset,
                geometry: Some((low_res.full_width, low_res.full_height)),
                request_boundary_estimate: orig_req_est,
            },
        ];
    }

    Ok(runner_plan)
}

#[allow(clippy::too_many_arguments)]
fn run_candle_chained_from_render_run(
    run: &gen_core::RenderRun<'_, '_>,
    chained_spec: &gen_core::ChainedDenoisePassesSpec,
    sampler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    sigmas: &[f32],
    first_phase_active: bool,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    mut predict: impl FnMut(&Tensor, f32) -> Result<Tensor>,
) -> Result<Tensor> {
    let provider_id = run.plan().provider_id();
    // Fail closed BEFORE pass 0 executes when a pass requires provider-specific hooks not present
    // in the generic `RenderRun` sampler adapter:
    // - `PixelRoundTrip` (requires VAE decode -> resize -> encode callback)
    // - geometry-changing `LatentResample` (requires rebuilding geometry-dependent conditioning/RoPE)
    // - `RouteSupplied` transition (requires route callback)
    // - non-empty per-pass `adapters` overrides (requires provider adapter-switching hook)
    for (idx, entry) in chained_spec.passes.iter().enumerate() {
        if !entry.adapters.is_empty() {
            return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                "{provider_id}: chained_denoise_passes pass {idx} specifies {} per-pass adapter override(s), which require a provider-aware chained pass hook",
                entry.adapters.len()
            ))));
        }
        match entry.resolved_transition(idx) {
            gen_core::ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
                return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {idx} PixelRoundTrip({width}x{height}) requires a shared VAE decode -> resize -> encode callback"
                ))));
            }
            gen_core::ChainedDenoiseTransitionMode::LatentResample {
                spatial_factor,
                temporal_factor,
            } if spatial_factor != (1, 1) || temporal_factor != 1 => {
                return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {idx} LatentResample(spatial={spatial_factor:?}, temporal={temporal_factor}) changes latent geometry and requires a geometry-aware chained pass hook to rebuild conditioning/RoPE tables"
                ))));
            }
            gen_core::ChainedDenoiseTransitionMode::RouteSupplied { route_key } => {
                return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {idx} RouteSupplied({route_key}) requires a provider-aware chained pass hook"
                ))));
            }
            _ => {}
        }
    }

    let runner_plan = compile_candle_chained_plan_from_render_plan(
        run.plan(),
        chained_spec,
        sampler_name,
        ms,
        sigmas,
        seed,
    )?;

    // Align Pass 0's starting latent to Pass 0's compiled entry sigma when `denoise < 1.0`
    // (unless the caller already initialized via `RenderRun::effective_chained_start_sigma`).
    let latents = if !run.pass0_entry_sigma_applied() {
        if let (Some(pass0), Some(&base_sigma0)) = (runner_plan.passes.first(), sigmas.first()) {
            let pass0_entry = pass0.schedule.entry_sigma();
            if (pass0_entry - base_sigma0).abs() > 1e-6 {
                if run.plan().has_source_or_reference_image() {
                    return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                        "{provider_id}: chained_denoise_passes pass 0 entry sigma {pass0_entry} differs from request sigma {base_sigma0} on a reference-conditioned render; initialize the starting latent via RenderRun::effective_chained_start_sigma"
                    ))));
                }
                if base_sigma0 > 0.0 {
                    latents.affine(f64::from(pass0_entry / base_sigma0), 0.0)?
                } else {
                    latents
                }
            } else {
                latents
            }
        } else {
            latents
        }
    } else {
        latents
    };

    let index = seed.wrapping_sub(run.plan().base_seed()) as usize;
    crate::execution::draw("image_initial_noise", seed, index);

    if !first_phase_active {
        run.begin_denoise_phase(0).map_err(CandleError::from)?;
    }
    let request_guidance = run.plan().guidance();
    let mut active_phase = 0usize;
    let mut noop_cb = NoopCandleChainedPassCallbacks;
    let (out, _report) = run_candle_chained_denoise_plan_internal(
        &runner_plan,
        ms,
        latents,
        cancel,
        &[],
        Some(run),
        &mut active_phase,
        on_progress,
        preview,
        &mut noop_cb,
        |pass, x, t| {
            let pass_overrides_guidance = pass
                .guidance
                .is_some_and(|g| (g - request_guidance).abs() > 1e-6);
            reset_active_chained_pass_guidance_consumed();
            let pred = predict(x, t)?;
            if pass_overrides_guidance && !take_active_chained_pass_guidance_consumed() {
                return Err(CandleError::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {} overrides guidance={} (request guidance={request_guidance}), but the predictor closure did not consume per-pass guidance",
                    pass.pass_index,
                    pass.guidance.unwrap_or(request_guidance)
                ))));
            }
            Ok(pred)
        },
    )?;
    run.end_denoise_phase(active_phase)
        .map_err(CandleError::from)?;
    for phase in (active_phase + 1)..run.plan().denoise_spans().len() {
        run.begin_denoise_phase(phase).map_err(CandleError::from)?;
        run.end_denoise_phase(phase).map_err(CandleError::from)?;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_candle_chained_denoise_plan_internal<'a, 'r, 'p, 'o, PredictFn, Cb>(
    plan: &gen_core::ChainedPassRunnerPlan,
    ms: &'a dyn gen_core::sampling::ModelSampling,
    initial_latent: Tensor,
    cancel: &CancelFlag,
    runs: &[&gen_core::RenderRun<'_, '_>],
    phase_transition_run: Option<&'r gen_core::RenderRun<'p, 'o>>,
    active_render_phase: &'a mut usize,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&'a PreviewHook<'a>>,
    callbacks: &'a mut Cb,
    predict: PredictFn,
) -> Result<(Tensor, gen_core::ChainedDenoiseExecutionReport)>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Tensor, f32) -> Result<Tensor> + 'a,
    Cb: CandleChainedPassCallbacks,
{
    let device = initial_latent.device().clone();
    crate::execution::runtime(&device, initial_latent.dtype());
    crate::execution::policy(
        "chained_denoise_passes",
        serde_json::json!({
            "version": plan.version,
            "passes": plan.passes.len(),
            "total_executed_outer_steps": plan.total_executed_outer_steps,
        }),
    );
    let preview_state = preview.map(|hook| {
        (
            hook,
            std::rc::Rc::new(PreviewCounter::with_steps(plan.total_executed_outer_steps)),
        )
    });
    crate::driver::with_pool_retained(&device, || {
        let mut hooks = SharedCandleChainedHooks {
            ms,
            base_seed: plan.base_seed,
            sample_index: plan.sample_index,
            phase_transition_run,
            active_render_phase,
            predict: std::rc::Rc::new(std::cell::RefCell::new(predict)),
            preview: preview_state,
            callbacks,
            active_driver: None,
        };
        let mut run_state = crate::driver::DriverRunState::new();
        let (final_state, report) = gen_core::execute_chained_pass_plan(
            plan,
            gen_core::BoundaryState::XSigma(initial_latent),
            &mut hooks,
            cancel,
            runs,
            &mut run_state,
            on_progress,
        )
        .map_err(CandleError::from)?;
        let latent = match final_state {
            gen_core::BoundaryState::XSigma(t)
            | gen_core::BoundaryState::CleanEstimate { latent: t, .. }
            | gen_core::BoundaryState::RouteSpecific { state: t, .. } => t,
        };
        crate::execution::chained_denoise(report.clone());
        Ok((latent, report))
    })
}

/// Execute a compiled [`gen_core::ChainedPassRunnerPlan`] on Candle through
/// [`gen_core::execute_chained_pass_plan`] (`SW-7047`, `FEAT-2`, `PIPE-2..4`, `DEC-19`).
///
/// Handles fresh per-pass ComfyUI schedules, `Continue`/`Renoise`/`LatentResample`/`PixelRoundTrip`
/// transitions (including Flow vs VE/EDM noise scaling and `CleanEstimate` guards), `low_res_start`
/// pass-0-only intra-pass transitions, native `hires_fix` composition, monotone job-wide progress,
/// cooperative cancellation, and guaranteed `end_pass` cleanup (`PIPE-15`).
#[allow(clippy::too_many_arguments)]
pub fn run_candle_chained_denoise_plan<PredictFn, Cb>(
    plan: &gen_core::ChainedPassRunnerPlan,
    ms: &dyn gen_core::sampling::ModelSampling,
    initial_latent: Tensor,
    cancel: &CancelFlag,
    runs: &[&gen_core::RenderRun<'_, '_>],
    on_progress: &mut dyn FnMut(Progress),
    callbacks: &mut Cb,
    predict: PredictFn,
) -> Result<(Tensor, gen_core::ChainedDenoiseExecutionReport)>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Tensor, f32) -> Result<Tensor>,
    Cb: CandleChainedPassCallbacks,
{
    let mut active_phase = 0usize;
    run_candle_chained_denoise_plan_internal(
        plan,
        ms,
        initial_latent,
        cancel,
        runs,
        None,
        &mut active_phase,
        on_progress,
        None,
        callbacks,
        predict,
    )
}

/// Unified Candle planned denoise dispatch (`SW-7047`, `HOOK-5`):
/// - When `chained_plan` is `None`, runs the exact unchanged existing
///   [`run_curated_sampler_with_phase_transition_spans`] single-pass path with zero per-step
///   overhead and returns `(latent, None)`.
/// - When `chained_plan` is `Some(plan)`, delegates to [`run_candle_chained_denoise_plan`] and
///   returns `(latent, Some(report))`.
#[allow(clippy::too_many_arguments)]
pub fn run_candle_planned_denoise<SinglePredictFn, ChainedPredictFn, Cb>(
    chained_plan: Option<&gen_core::ChainedPassRunnerPlan>,
    sampler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    sigmas: &[f32],
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    first_phase_active: bool,
    latents: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: Option<&PreviewHook<'_>>,
    single_predict: SinglePredictFn,
    on_phase_boundary: Option<&mut CandlePhaseTransitionFn<'_>>,
    chained_runs: &[&gen_core::RenderRun<'_, '_>],
    callbacks: &mut Cb,
    chained_predict: ChainedPredictFn,
) -> Result<(Tensor, Option<gen_core::ChainedDenoiseExecutionReport>)>
where
    SinglePredictFn: FnMut(&Tensor, f32) -> Result<Tensor>,
    ChainedPredictFn: FnMut(&gen_core::CompiledChainedPass, &Tensor, f32) -> Result<Tensor>,
    Cb: CandleChainedPassCallbacks,
{
    match chained_plan {
        None => {
            let out = run_curated_sampler_with_phase_transition_spans(
                sampler_name,
                ms,
                sigmas,
                spans,
                phase_scope,
                first_phase_active,
                latents,
                seed,
                cancel,
                on_progress,
                preview,
                single_predict,
                on_phase_boundary,
            )?;
            Ok((out, None))
        }
        Some(plan) => {
            let mut active_phase = 0usize;
            let (out, report) = run_candle_chained_denoise_plan_internal(
                plan,
                ms,
                latents,
                cancel,
                chained_runs,
                None,
                &mut active_phase,
                on_progress,
                preview,
                callbacks,
                chained_predict,
            )?;
            Ok((out, Some(report)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::max_abs_diff_slices;
    use candle_core::Device;
    use gen_core::sampling::{
        build_flow_sigmas, compute_mu, denoise, image_seq_len, sampler_by_name, Euler,
        FlowModelSampling, Sampler, TimestepConvention,
    };

    fn t(v: &[f32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), v.len(), &Device::Cpu).unwrap()
    }

    /// The planned (spans) path iterates the plan's seeds rather than `for_each_image_seed`, so it
    /// must record each image's initial-noise draw itself; without it a planned render's report is
    /// Unavailable. Tiny CPU latent and a zero-velocity stand-in predictor: no model weights.
    #[test]
    fn planned_spans_path_records_each_image_draw() {
        use gen_core::generator::{ExecutionIdentity, ExecutionRandomness};
        let descriptor = gen_core::ModelDescriptor {
            id: "spans_probe",
            family: "probe",
            backend: "candle",
            modality: gen_core::Modality::Image,
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
            capabilities: gen_core::Capabilities {
                max_count: 2,
                ..Default::default()
            },
        };
        let req = gen_core::GenerationRequest {
            width: 512,
            height: 512,
            count: 2,
            seed: Some(40),
            ..Default::default()
        };
        let plan = gen_core::RenderPlan::base_image(
            &descriptor,
            &req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 0.0,
                sigmas: vec![1.0, 0.5, 0.0],
                executed_steps: 2,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let completed = crate::execution::capture_direct(&descriptor, &req.cancel, || {
            crate::execution::rng_scheme("fixture-metadata-v1");
            let run = gen_core::RenderRun::with_phase_observer(&plan, &req.cancel, None);
            run.encode(|| Ok::<_, gen_core::Error>(()))?;
            let images = run.images_with_denoise_phases(
                &mut |_| {},
                |_seed| Ok::<_, gen_core::Error>(t(&[0.25, -0.5])),
                |seed, latent, progress| {
                    run.begin_denoise_phase(0)?;
                    run_flow_sampler_spans(
                        Some("euler"),
                        TimestepConvention::Sigma,
                        plan.denoise_sigmas(),
                        &plan.denoise_spans(),
                        Some(&run),
                        true,
                        latent,
                        seed,
                        &req.cancel,
                        progress,
                        None,
                        |x, _| x.zeros_like().map_err(Into::into),
                    )
                    .map_err(gen_core::Error::from)
                },
                |_, _, _| {
                    Ok(gen_core::Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0, 0, 0],
                    })
                },
            )?;
            Ok(gen_core::GenerationOutput::Images(images))
        })
        .unwrap();
        let ExecutionIdentity::Resolved { identity } = completed.execution else {
            panic!("unresolved: {:?}", completed.execution)
        };
        let ExecutionRandomness::Draws { draws, .. } = identity.randomness else {
            panic!("draws")
        };
        assert_eq!(
            draws
                .iter()
                .map(|draw| (draw.seed, draw.output_index))
                .collect::<Vec<_>>(),
            [(Some(40), 0), (Some(41), 1)]
        );
    }
    fn vec1(x: &Tensor) -> Vec<f32> {
        x.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }
    /// A constant flow velocity (independent of x) for the exactness check.
    fn const_v() -> Tensor {
        t(&[0.37, -0.12, 0.8, -0.5])
    }

    #[test]
    fn candle_scale_add_sub() {
        let ops = CandleLatentOps;
        let a = t(&[1.0, 2.0, 3.0]);
        let b = t(&[0.5, -1.0, 4.0]);
        assert_eq!(vec1(&ops.scale(&a, 2.0).unwrap()), vec![2.0, 4.0, 6.0]);
        assert_eq!(vec1(&ops.scale(&a, 1.0).unwrap()), vec1(&a)); // 1.0 -> clone
        assert_eq!(vec1(&ops.add(&a, &b).unwrap()), vec![1.5, 1.0, 7.0]);
        assert_eq!(vec1(&ops.sub(&a, &b).unwrap()), vec![0.5, 3.0, -1.0]);
    }

    #[test]
    fn candle_axpy_a1_byte_parity() {
        let ops = CandleLatentOps;
        let x = t(&[0.3, -1.2, 2.5]);
        let y = t(&[0.7, 0.1, -0.4]);
        let got = ops.axpy(1.0, &x, 0.25, &y).unwrap();
        let want = x.add(&y.affine(0.25, 0.0).unwrap()).unwrap();
        assert_eq!(vec1(&got), vec1(&want), "axpy a=1 not byte-identical");
        // General a: 2·x + (−3)·y.
        let got2 = ops.axpy(2.0, &x, -3.0, &y).unwrap();
        let want2 = x
            .affine(2.0, 0.0)
            .unwrap()
            .add(&y.affine(-3.0, 0.0).unwrap())
            .unwrap();
        assert_eq!(vec1(&got2), vec1(&want2));
    }

    #[test]
    fn candle_randn_like_deterministic_shaped() {
        let ops = CandleLatentOps;
        let x = t(&[0.0, 0.0, 0.0, 0.0, 0.0]);
        let a = ops.randn_like(&x, 42, 0).unwrap();
        assert_eq!(a.dims(), x.dims());
        assert_eq!(a.dtype(), x.dtype());
        assert_eq!(vec1(&a), vec1(&ops.randn_like(&x, 42, 0).unwrap()));
        assert_ne!(vec1(&a), vec1(&ops.randn_like(&x, 42, 1).unwrap()));
        assert_ne!(vec1(&a), vec1(&ops.randn_like(&x, 43, 0).unwrap()));
    }

    #[test]
    fn candle_euler_integrates_constant_velocity_exactly() {
        // The rectified-flow ODE dx/dσ = v (constant) is linear, so the unified Euler over
        // CandleLatentOps must land EXACTLY on x_init − v·σ_0. Proves scale/sub/axpy compose right.
        let ops = CandleLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = build_flow_sigmas(10, compute_mu(image_seq_len(1024, 1024), 10));
        let v = const_v();
        let x_init = t(&[0.3, -1.1, 2.0, 0.05]);
        let mut dn = |x: &Tensor, s: f32| denoise(&ops, &ms, x, s, |_xin, _t| Ok(v.clone()));
        let out = Euler
            .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, 0)
            .unwrap();
        let want = x_init
            .sub(&v.affine(sigmas[0] as f64, 0.0).unwrap())
            .unwrap();
        assert!(max_abs_diff_slices(&vec1(&out), &vec1(&want)) < 1e-4);
    }

    #[test]
    fn candle_drives_every_curated_solver_to_finite_output() {
        // The P2 deliverable: every gen-core curated sampler runs end-to-end over candle Tensor.
        let ops = CandleLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = build_flow_sigmas(6, compute_mu(image_seq_len(512, 512), 6));
        let x_init = t(&[0.2, -0.5, 1.0, 0.3]);
        for name in [
            "euler",
            "euler_ancestral",
            "heun",
            "dpmpp_2m",
            "dpmpp_sde",
            "uni_pc",
            "lcm",
            "ddim",
            "er_sde",
            "dpmpp_2m_sde",
        ] {
            let sampler = sampler_by_name::<CandleLatentOps>(name).expect("known solver");
            // Smooth velocity field v = 0.25·x + 0.1.
            let mut dn =
                |x: &Tensor, s: f32| denoise(&ops, &ms, x, s, |xin, _t| ge(xin.affine(0.25, 0.1)));
            let out = sampler
                .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, 7)
                .unwrap();
            assert!(
                vec1(&out).iter().all(|v| v.is_finite()),
                "{name} produced non-finite output"
            );
        }
    }

    // --- Curated-sampler driver (epic 7114 P4, sc-7123): the per-engine adoption seam ---------------

    use super::{run_curated_sampler, run_flow_sampler, run_flow_sampler_spans};
    use candle_core::DType;
    use gen_core::sampling::{AlphaSchedule, DiscreteModelSampling, EdmModelSampling, Scheduler};
    use gen_core::{CancelFlag, Progress};

    #[test]
    fn preopened_first_span_covers_preparation_and_closes_before_next_span() {
        use gen_core::render::{PackedImagePass, RenderPhaseIdentity};
        use gen_core::{
            Capabilities, GenerationRequest, MemoryPhase, Modality, ModelDescriptor, PhaseObserver,
            RenderPlan, RenderRun,
        };
        use std::cell::RefCell;
        use std::rc::Rc;

        struct Observer(Rc<RefCell<Vec<String>>>);
        impl PhaseObserver for Observer {
            fn on_enter_phase(
                &mut self,
                phase: MemoryPhase,
                id: &RenderPhaseIdentity,
            ) -> gen_core::Result<()> {
                self.0
                    .borrow_mut()
                    .push(format!("enter {phase:?} {}", id.phase));
                Ok(())
            }
            fn on_leave_phase(&mut self, phase: MemoryPhase) -> gen_core::Result<()> {
                self.0.borrow_mut().push(format!("leave {phase:?}"));
                Ok(())
            }
        }

        let descriptor = ModelDescriptor {
            id: "phase_scope_fixture",
            backend: "candle",
            family: "test",
            modality: Modality::Image,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
        };
        let req = GenerationRequest::default();
        let plan = RenderPlan::base_image(
            &descriptor,
            &req,
            PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.5, 0.0],
                executed_steps: 2,
                capture_sigma: 0.0,
            },
        )
        .unwrap()
        .with_inert_split_at(1)
        .unwrap();
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut observer = Observer(Rc::clone(&events));
        let run = RenderRun::with_phase_observer(&plan, &req.cancel, Some(&mut observer));
        run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        run.images_with_denoise_phases(
            &mut |_| {},
            |_| Ok::<_, CandleError>(t(&[0.2, -0.5])),
            |seed, latents, progress| {
                run.begin_denoise_phase(0).map_err(CandleError::from)?;
                events.borrow_mut().push("prepare".into());
                run_flow_sampler_spans(
                    Some("euler"),
                    TimestepConvention::Sigma,
                    plan.denoise_sigmas(),
                    &plan.denoise_spans(),
                    Some(&run),
                    true,
                    latents,
                    seed,
                    &req.cancel,
                    progress,
                    None,
                    |x, _| {
                        events.borrow_mut().push("predict".into());
                        Ok(x.affine(0.25, 0.1)?)
                    },
                )
            },
            |_, latents, _| Ok::<_, CandleError>(latents),
        )
        .unwrap();
        assert_eq!(
            &*events.borrow(),
            &[
                "enter Conditioning 0",
                "leave Conditioning",
                "enter Denoise 0",
                "prepare",
                "predict",
                "leave Denoise",
                "enter Denoise 1",
                "predict",
                "leave Denoise",
                "enter Decode 0",
                "leave Decode",
            ]
        );
    }

    /// N1 keystone: `run_flow_sampler` with the default `euler` over a FLOW schedule reproduces the
    /// legacy inline flow-match loop `img += v·(σ_{i+1} − σ_i)` within tolerance (the `to_d` round-trip
    /// is an f32-cancellation). This is the per-engine default-parity contract every flow engine relies
    /// on after routing its denoise through the driver.
    #[test]
    fn run_flow_sampler_euler_matches_inline_flow_loop() {
        let sigmas = build_flow_sigmas(8, compute_mu(image_seq_len(1024, 1024), 8));
        let x_init = t(&[0.3, -1.1, 2.0, 0.05, -0.4, 1.7]);
        // A reference flow velocity `v = 0.3·x + 0.1` (matches the gen-core byte-equiv stub).
        let velocity = |x: &Tensor| -> Result<Tensor> { Ok(x.affine(0.3, 0.1)?) };

        // Legacy inline loop: img += v·(σ_{i+1} − σ_i) over the descending schedule.
        let mut legacy = x_init.clone();
        for w in sigmas.windows(2) {
            let v = velocity(&legacy).unwrap();
            legacy = (&legacy + (v * (w[1] - w[0]) as f64).unwrap()).unwrap();
        }

        // Unified driver, default euler (sampler_name = None).
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_flow_sampler(
            None,
            TimestepConvention::Sigma,
            &sigmas,
            x_init,
            0,
            &cancel,
            &mut progress,
            None,
            |xin, _t| velocity(xin),
        )
        .unwrap();
        assert!(
            max_abs_diff_slices(&vec1(&out), &vec1(&legacy)) < 1e-4,
            "driver euler diverged from inline flow loop"
        );
    }

    #[test]
    fn flow_driver_inert_spans_preserve_every_solver_output_and_progress() {
        let sigmas = [0.96, 0.77, 0.59, 0.34, 0.17, 0.0];
        let initial = t(&[0.2, -0.5, 1.0, 0.3]);
        for solver in gen_core::sampling::Solver::ALL {
            let cancel = CancelFlag::new();
            let mut reference_progress = Vec::new();
            let mut reference_predict = Vec::new();
            let reference = run_flow_sampler(
                Some(solver.name()),
                TimestepConvention::Sigma,
                &sigmas,
                initial.clone(),
                104729,
                &cancel,
                &mut |event| {
                    if let Progress::Step { current, total } = event {
                        reference_progress.push((current, total));
                    }
                },
                None,
                |x, timestep| {
                    reference_predict.push((timestep.to_bits(), vec1(x)));
                    Ok(x.affine(0.25, 0.1)?)
                },
            )
            .unwrap();
            let mut split_progress = Vec::new();
            let mut split_predict = Vec::new();
            let split = run_flow_sampler_spans(
                Some(solver.name()),
                TimestepConvention::Sigma,
                &sigmas,
                &[0..2, 2..4, 4..5],
                None,
                false,
                initial.clone(),
                104729,
                &cancel,
                &mut |event| {
                    if let Progress::Step { current, total } = event {
                        split_progress.push((current, total));
                    }
                },
                None,
                |x, timestep| {
                    split_predict.push((timestep.to_bits(), vec1(x)));
                    Ok(x.affine(0.25, 0.1)?)
                },
            )
            .unwrap();
            assert_eq!(vec1(&split), vec1(&reference), "{} output", solver.name());
            assert_eq!(
                split_progress,
                reference_progress,
                "{} progress",
                solver.name()
            );
            assert_eq!(
                split_predict,
                reference_predict,
                "{} callbacks",
                solver.name()
            );
        }
    }

    /// Keystone: `run_curated_sampler` over a `DiscreteModelSampling` (ε prediction) with `euler`
    /// reproduces the legacy Kolors/diffusers Euler step `x + ε·(σ_{i+1} − σ_i)` EXACTLY for a constant
    /// ε field — the rectified integral is `x_init − ε·σ_0` (the `to_d` round-trip cancels). This is the
    /// equivalence the DDPM cohort's (sc-7124) curated path relies on.
    #[test]
    fn run_curated_sampler_eps_euler_matches_legacy_discrete_step() {
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.5, 0.0];
        let x_init = t(&[0.3, -1.1, 2.0]);
        let eps = [0.7_f32, -0.2, 0.4];
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_curated_sampler(
            Some("euler"),
            &ms,
            &sigmas,
            x_init.clone(),
            0,
            &cancel,
            &mut progress,
            None,
            |_xin, _t| Ok(t(&eps)),
        )
        .unwrap();
        for ((g, &x0), &e) in vec1(&out).iter().zip(&vec1(&x_init)).zip(&eps) {
            let want = x0 - e * sigmas[0]; // x_init − ε·σ_0
            assert!((g - want).abs() < 2e-3, "eps euler: got {g} want {want}");
        }
    }

    /// Keystone: `run_curated_sampler` drives a v-prediction `EdmModelSampling` (SVD's contract, sc-7125)
    /// to finite output over every curated solver — proving the driver is prediction-type-agnostic.
    #[test]
    fn run_curated_sampler_v_prediction_edm_is_finite_every_solver() {
        let ms = EdmModelSampling::svd();
        let sigmas = vec![80.0_f32, 20.0, 5.0, 1.0, 0.2, 0.0];
        let x_init = t(&[0.2, -0.5, 1.0, 0.3]);
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        for name in [
            "euler",
            "euler_ancestral",
            "heun",
            "dpmpp_2m",
            "dpmpp_sde",
            "uni_pc",
            "ddim",
        ] {
            let out = run_curated_sampler(
                Some(name),
                &ms,
                &sigmas,
                x_init.clone(),
                7,
                &cancel,
                &mut progress,
                None,
                // A mild v "model": v = 0.1·x_in (the input is c_in-scaled, keeping it bounded).
                |xin, _t| Ok(xin.affine(0.1, 0.0)?),
            )
            .unwrap();
            assert!(
                vec1(&out).iter().all(|v| v.is_finite()),
                "{name} (v-pred/EDM) produced non-finite output"
            );
        }
    }

    /// N3: an unknown / unset sampler name falls back to euler (never hard-fails), and a curated name
    /// routes to a genuinely different solver (so the knob has an effect).
    #[test]
    fn driver_unknown_sampler_falls_back_to_euler() {
        let sigmas = build_flow_sigmas(6, compute_mu(image_seq_len(512, 512), 6));
        let x0 = t(&[0.2, -0.5, 1.0, 0.3]);
        let run = |name: Option<&str>| {
            let cancel = CancelFlag::new();
            let mut p = |_p: Progress| {};
            run_flow_sampler(
                name,
                TimestepConvention::Sigma,
                &sigmas,
                x0.clone(),
                7,
                &cancel,
                &mut p,
                None,
                |xin, _t| Ok(xin.affine(0.25, 0.1)?),
            )
            .unwrap()
        };
        // Unknown name == default == explicit euler.
        assert_eq!(vec1(&run(Some("nope"))), vec1(&run(None)));
        assert_eq!(vec1(&run(Some("euler"))), vec1(&run(None)));
        // A real solver swap differs from euler.
        assert_ne!(vec1(&run(Some("heun"))), vec1(&run(None)));
    }

    /// The driver bridges cancellation: a flag tripped before the first eval surfaces as the typed
    /// `CandleError::Canceled` (not a stringified `Msg`).
    #[test]
    fn driver_cancellation_bridges_to_typed_canceled() {
        let sigmas = build_flow_sigmas(4, compute_mu(image_seq_len(512, 512), 4));
        let cancel = CancelFlag::new();
        cancel.cancel();
        let mut progress = |_p: Progress| {};
        let err = run_flow_sampler(
            None,
            TimestepConvention::Sigma,
            &sigmas,
            t(&[0.1, 0.2, 0.3, 0.4]),
            0,
            &cancel,
            &mut progress,
            None,
            |xin, _t| Ok(xin.clone()),
        )
        .unwrap_err();
        assert!(matches!(err, CandleError::Canceled));
    }

    /// `resolve_flow_schedule` returns the native schedule verbatim for the default/native-alias path
    /// (N1 byte-exact), and a curated scheduler name builds a distinct descending-to-0 schedule.
    #[test]
    fn resolve_flow_schedule_default_is_native_curated_differs() {
        use super::resolve_flow_schedule;
        let mu = compute_mu(image_seq_len(1024, 1024), 12);
        let native = build_flow_sigmas(12, mu);
        // Default + native alias => byte-identical native.
        assert_eq!(resolve_flow_schedule(None, mu, 12, &native), native);
        assert_eq!(
            resolve_flow_schedule(Some("flow_match"), mu, 12, &native),
            native
        );
        // A curated scheduler builds a real schedule (descending, trailing 0), distinct from native.
        let karras = resolve_flow_schedule(Some("karras"), mu, 12, &native);
        assert_eq!(*karras.last().unwrap(), 0.0);
        assert!(karras.windows(2).all(|w| w[0] >= w[1]));
        assert_ne!(karras, native);
        // Every curated scheduler resolves to a valid descending-to-0 schedule.
        for s in Scheduler::ALL {
            let sigs = resolve_flow_schedule(Some(s.name()), mu, 12, &native);
            assert!(
                sigs.len() >= 2 && *sigs.last().unwrap() == 0.0,
                "{}",
                s.name()
            );
        }
    }

    /// The curated menus expose exactly the gen-core vocabulary (decision 2).
    #[test]
    fn curated_menus_match_vocabulary() {
        use super::{curated_sampler_names, curated_scheduler_names};
        assert_eq!(
            curated_sampler_names(),
            vec![
                "euler",
                "euler_ancestral",
                "heun",
                "dpmpp_2m",
                "dpmpp_sde",
                "uni_pc",
                "lcm",
                "ddim",
                "er_sde",
                "dpmpp_2m_sde"
            ]
        );
        assert_eq!(
            curated_scheduler_names(),
            vec![
                "normal",
                "simple",
                "karras",
                "exponential",
                "sgm_uniform",
                "beta",
                "ddim_uniform",
                "beta57"
            ]
        );
    }

    /// Sanity: the driver runs at the engines' real dtype (bf16) without panicking and stays finite.
    #[test]
    fn driver_runs_in_bf16() {
        let sigmas = build_flow_sigmas(4, compute_mu(image_seq_len(512, 512), 4));
        let x0 = t(&[0.2, -0.5, 1.0, 0.3]).to_dtype(DType::BF16).unwrap();
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_flow_sampler(
            Some("dpmpp_2m"),
            TimestepConvention::Sigma,
            &sigmas,
            x0,
            7,
            &cancel,
            &mut progress,
            None,
            |xin, _t| Ok(xin.affine(0.25, 0.1)?),
        )
        .unwrap();
        assert_eq!(out.dtype(), DType::BF16);
        assert!(vec1(&out.to_dtype(DType::F32).unwrap())
            .iter()
            .all(|v| v.is_finite()));
    }

    // --- Preview seam (epic 16948, sc-16949) ------------------------------------------------------

    use std::sync::{Arc, Mutex};

    use gen_core::{Image, PreviewFrame, PreviewSink};

    /// A sink that records every frame it receives.
    fn collecting_sink() -> (PreviewSink, Arc<Mutex<Vec<PreviewFrame>>>) {
        let frames = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&frames);
        (
            PreviewSink::new(move |frame| crate::lock_recover(&captured).push(frame)),
            frames,
        )
    }

    /// A stand-in for a family's projector: records the tensor it was handed and returns a 1×1 frame.
    /// Real families project through `preview::project_latents`, which needs a `[1, C, h, w]` latent;
    /// these driver tests run 1-D toy latents, so the projection itself is out of scope here.
    fn recording_projector(
        seen: &Arc<Mutex<Vec<Vec<f32>>>>,
    ) -> impl Fn(&Tensor) -> Result<Image> + '_ {
        move |x: &Tensor| {
            crate::lock_recover(seen).push(vec1(x));
            Ok(Image {
                width: 1,
                height: 1,
                pixels: vec![0, 0, 0],
            })
        }
    }

    /// THE candle-specific hazard. `run_curated_sampler` recomputes the step counter on every model
    /// evaluation, and heun / dpmpp_sde evaluate twice per outer step — so the value it feeds
    /// `on_progress` deliberately repeats. An undeduped preview path would burn a projection and push
    /// a duplicate frame. Exactly one frame per outer step must survive: 8, numbered 1..=8, on an
    /// 8-step schedule. Not 16 (undeduped), and not 4 (a counter that swallowed the corrector).
    #[test]
    fn preview_emits_exactly_one_frame_per_outer_step_on_multi_eval_solvers() {
        let sigmas = build_flow_sigmas(8, compute_mu(image_seq_len(512, 512), 8));
        assert_eq!(sigmas.len(), 9, "an 8-step schedule carries 9 sigmas");
        for name in ["euler", "heun", "dpmpp_sde"] {
            let (sink, frames) = collecting_sink();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let hook = PreviewHook::new(&sink, recording_projector(&seen));
            let cancel = CancelFlag::new();
            let mut progress = |_p: Progress| {};
            run_flow_sampler(
                Some(name),
                TimestepConvention::Sigma,
                &sigmas,
                t(&[0.2, -0.5, 1.0, 0.3]),
                7,
                &cancel,
                &mut progress,
                Some(&hook),
                |xin, _t| Ok(xin.affine(0.25, 0.1)?),
            )
            .unwrap();

            let frames = crate::lock_recover(&frames);
            let numbering: Vec<u32> = frames.iter().map(|f| f.current).collect();
            assert_eq!(numbering, (1..=8).collect::<Vec<_>>(), "{name} numbering");
            assert!(frames.iter().all(|f| f.total == 8), "{name} total");
            assert_eq!(
                crate::lock_recover(&seen).len(),
                8,
                "{name}: a deduped position must not burn a projection"
            );
        }
    }

    /// Progress still repeats on a two-eval solver — the dedup belongs to the preview counter, not to
    /// the progress line. Guards against "fixing" the duplicate by changing `on_progress`.
    #[test]
    fn progress_still_repeats_where_preview_dedups() {
        let sigmas = build_flow_sigmas(8, compute_mu(image_seq_len(512, 512), 8));
        let cancel = CancelFlag::new();
        let mut steps = Vec::new();
        let mut progress = |p: Progress| {
            if let Progress::Step { current, .. } = p {
                steps.push(current);
            }
        };
        run_flow_sampler(
            Some("heun"),
            TimestepConvention::Sigma,
            &sigmas,
            t(&[0.2, -0.5, 1.0, 0.3]),
            7,
            &cancel,
            &mut progress,
            None,
            |xin, _t| Ok(xin.affine(0.25, 0.1)?),
        )
        .unwrap();
        assert!(
            steps.len() > 8,
            "heun evaluates more than once per step: {steps:?}"
        );
        assert!(steps.windows(2).all(|w| w[0] <= w[1]) && steps.iter().all(|&c| c <= 8));
    }

    /// N1 for the new seam: attaching a preview hook — inert or active — cannot move a single bit of
    /// the render. Checked on a stochastic solver so a stray RNG draw would show up.
    #[test]
    fn preview_hook_leaves_the_render_byte_identical() {
        let sigmas = build_flow_sigmas(6, compute_mu(image_seq_len(512, 512), 6));
        let run = |preview: Option<&PreviewHook<'_>>| {
            let cancel = CancelFlag::new();
            let mut progress = |_p: Progress| {};
            vec1(
                &run_flow_sampler(
                    Some("dpmpp_sde"),
                    TimestepConvention::Sigma,
                    &sigmas,
                    t(&[0.2, -0.5, 1.0, 0.3]),
                    7,
                    &cancel,
                    &mut progress,
                    preview,
                    |xin, _t| Ok(xin.affine(0.25, 0.1)?),
                )
                .unwrap(),
            )
        };
        let baseline = run(None);
        let inert = PreviewSink::default();
        let seen = Arc::new(Mutex::new(Vec::new()));
        assert_eq!(
            run(Some(&PreviewHook::new(&inert, recording_projector(&seen)))),
            baseline,
            "an inert sink must be byte-identical to no hook at all"
        );
        assert!(
            crate::lock_recover(&seen).is_empty(),
            "an inert sink must not invoke the projection"
        );

        let (active, _frames) = collecting_sink();
        assert_eq!(
            run(Some(&PreviewHook::new(&active, recording_projector(&seen)))),
            baseline,
            "an active sink must not perturb the render either"
        );
        assert_eq!(crate::lock_recover(&seen).len(), 6);
    }

    /// Previews are decorative: a projector that always fails loses its frames and nothing else.
    #[test]
    fn preview_projection_failure_never_fails_the_render() {
        let sigmas = build_flow_sigmas(4, compute_mu(image_seq_len(512, 512), 4));
        let (sink, frames) = collecting_sink();
        let hook = PreviewHook::new(&sink, |_: &Tensor| {
            Err(CandleError::Msg("synthetic projection failure".into()))
        });
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_flow_sampler(
            None,
            TimestepConvention::Sigma,
            &sigmas,
            t(&[0.2, -0.5, 1.0, 0.3]),
            7,
            &cancel,
            &mut progress,
            Some(&hook),
            |xin, _t| Ok(xin.affine(0.25, 0.1)?),
        )
        .unwrap();
        assert!(vec1(&out).iter().all(|v| v.is_finite()));
        assert!(crate::lock_recover(&frames).is_empty());
    }

    /// The hook must see the RUNNING latent `x`, not the `c_in`-scaled model input `x_in`. Proven over
    /// an ε/DDPM `ModelSampling` whose input scale is emphatically not the identity: at σ = 8,
    /// `c_in = 1/sqrt(65) ≈ 0.124`, so the two tensors are unmistakably different.
    #[test]
    fn preview_hook_sees_the_running_latent_not_the_scaled_model_input() {
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.5, 0.0];
        let x_init = t(&[0.3, -1.1, 2.0]);
        let (sink, _frames) = collecting_sink();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let hook = PreviewHook::new(&sink, recording_projector(&seen));
        let inputs = Arc::new(Mutex::new(Vec::new()));
        let recorded_inputs = Arc::clone(&inputs);
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        run_curated_sampler(
            Some("euler"),
            &ms,
            &sigmas,
            x_init.clone(),
            0,
            &cancel,
            &mut progress,
            Some(&hook),
            |xin, _t| {
                crate::lock_recover(&recorded_inputs).push(vec1(xin));
                Ok(t(&[0.7, -0.2, 0.4]))
            },
        )
        .unwrap();

        let seen = crate::lock_recover(&seen);
        let inputs = crate::lock_recover(&inputs);
        assert_eq!(seen[0], vec1(&x_init), "the hook must receive `x`");
        assert_ne!(
            inputs[0], seen[0],
            "this ModelSampling scales its input, so `x_in` != `x` — the test would be vacuous \
             otherwise"
        );
    }

    // --- Two-stream AV driver (epic 7114 P4, sc-7125): LTX's joint video+audio denoise --------------

    use super::{run_av_curated_sampler, AvLatents};

    /// N1 keystone: `run_av_curated_sampler` default euler over a constant per-stream velocity lands
    /// exactly on `x_init − v·σ_0` per stream (the rectified-flow integral) — proving the two-stream
    /// `CandleAvLatentOps` + driver reproduce the legacy per-stream LTX `euler_step`.
    #[test]
    fn run_av_curated_sampler_euler_matches_legacy_per_stream() {
        let sigmas = vec![1.0_f32, 0.75, 0.5, 0.25, 0.0];
        let v_video = [0.7_f32, -0.2, 0.4];
        let v_audio = [0.1_f32, 0.5];
        let init = AvLatents {
            video: t(&[0.3, -1.1, 2.0]),
            audio: t(&[0.05, -0.4]),
        };
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_av_curated_sampler(
            None,
            &sigmas,
            init,
            0,
            &cancel,
            &mut progress,
            |_x, _sigma| {
                Ok(AvLatents {
                    video: t(&v_video),
                    audio: t(&v_audio),
                })
            },
        )
        .unwrap();
        for ((g, &x0), &v) in vec1(&out.video)
            .iter()
            .zip(&[0.3_f32, -1.1, 2.0])
            .zip(&v_video)
        {
            assert!((g - (x0 - v * sigmas[0])).abs() < 2e-3, "video: got {g}");
        }
        for ((g, &x0), &v) in vec1(&out.audio).iter().zip(&[0.05_f32, -0.4]).zip(&v_audio) {
            assert!((g - (x0 - v * sigmas[0])).abs() < 2e-3, "audio: got {g}");
        }
    }

    /// Every curated solver drives the two-stream AV latents to finite output (the stochastic ones too).
    #[test]
    fn run_av_curated_sampler_every_solver_is_finite() {
        let sigmas = build_flow_sigmas(6, compute_mu(image_seq_len(512, 512), 6));
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        for name in [
            "euler",
            "euler_ancestral",
            "heun",
            "dpmpp_2m",
            "dpmpp_sde",
            "uni_pc",
            "ddim",
        ] {
            let init = AvLatents {
                video: t(&[0.2, -0.5, 1.0, 0.3]),
                audio: t(&[0.1, -0.2]),
            };
            let out = run_av_curated_sampler(
                Some(name),
                &sigmas,
                init,
                7,
                &cancel,
                &mut progress,
                |x, _s| {
                    Ok(AvLatents {
                        video: x.video.affine(0.2, 0.0)?,
                        audio: x.audio.affine(0.2, 0.0)?,
                    })
                },
            )
            .unwrap();
            assert!(
                vec1(&out.video).iter().all(|v| v.is_finite())
                    && vec1(&out.audio).iter().all(|v| v.is_finite()),
                "{name} (AV two-stream) produced non-finite output"
            );
        }
    }

    // =============================================================================================
    // SCM / TrigFlow consistency sampler (sc-11781) — the CFG-free few-step SANA-Sprint loop.
    // =============================================================================================

    fn approx(a: f32, b: f32, tol: f32, what: &str) {
        assert!((a - b).abs() < tol, "{what}: got {a} want {b}");
    }

    #[test]
    fn scm_two_step_schedule_is_diffusers_intermediate() {
        // diffusers set_timesteps(2) → [π/2, 1.3, 0].
        let s = ScmScheduler::new(2);
        assert_eq!(s.timesteps.len(), 3);
        approx(s.timesteps[0], SCM_DEFAULT_MAX_TIMESTEP, 1e-4, "max");
        approx(s.timesteps[1], 1.3, 1e-6, "intermediate");
        approx(s.timesteps[2], 0.0, 1e-6, "end");
        assert_eq!(s.num_steps(), 2);
        approx(s.sigma_data, 0.5, 1e-6, "sigma_data");
    }

    #[test]
    fn scm_four_step_schedule_is_linspace() {
        // diffusers set_timesteps(4) → linspace(π/2, 0, 5) = [π/2, 3π/8, π/4, π/8, 0].
        let s = ScmScheduler::new(4);
        assert_eq!(s.timesteps.len(), 5);
        for (i, &tt) in s.timesteps.iter().enumerate() {
            approx(
                tt,
                SCM_DEFAULT_MAX_TIMESTEP * (1.0 - i as f32 / 4.0),
                1e-5,
                "ts",
            );
        }
        assert!(s.timesteps.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn scm_timestep_and_input_scale_match_diffusers_formula() {
        let s = ScmScheduler::new(2);
        // Endpoints: t = π/2 → sin=1, cos=0 → scm = 1; input scale = sqrt(1+0) = 1.
        approx(s.scm_timestep(0), 1.0, 1e-5, "scm at pi/2");
        approx(s.input_scale(0), 1.0, 1e-5, "scale at pi/2");
        // INDEPENDENT hard-coded reference for the mid-angle t=1.3 (Python: sin(1.3)=0.963558,
        // cos(1.3)=0.267499 → scm = 0.782708; input_scale = sqrt(0.782708²+0.217292²) = 0.812310).
        // Non-circular: proves the formula matches reality, not just that the impl matches the formula.
        approx(s.scm_timestep(1), 0.782708, 1e-5, "scm at t=1.3");
        approx(s.input_scale(1), 0.812310, 1e-5, "input_scale at t=1.3");
    }

    #[test]
    fn scm_single_step_flag() {
        assert!(ScmScheduler::new(1).is_single_step());
        assert!(!ScmScheduler::new(2).is_single_step());
        assert!(!ScmScheduler::new(4).is_single_step());
    }

    /// The driver runs EXACTLY one `predict` per step (CFG-free: no uncond pass), reports `num_steps`
    /// progress events, and produces a finite, non-degenerate latent.
    #[test]
    fn run_scm_sampler_one_forward_per_step_finite() {
        let latents = t(&[0.3, -1.1, 2.0, 0.05, -0.4, 1.7]);
        let scheduler = ScmScheduler::new(2);
        let cancel = CancelFlag::new();
        let mut forwards = 0usize;
        let mut steps_seen = 0usize;
        let mut progress = |p: Progress| {
            if matches!(p, Progress::Step { .. }) {
                steps_seen += 1;
            }
        };
        // A trunk stub: a small affine of the (scaled) input, scm_t-dependent so the two steps differ.
        let out = run_scm_sampler(
            &scheduler,
            latents,
            7,
            &cancel,
            &mut progress,
            None,
            |xin, scm_t| {
                forwards += 1;
                Ok(xin.affine(0.2 * scm_t as f64 + 0.1, 0.05)?)
            },
        )
        .unwrap();
        assert_eq!(forwards, 2, "CFG-free: exactly one trunk forward per step");
        assert_eq!(steps_seen, 2, "reports exactly num_steps progress events");
        let v = vec1(&out);
        assert!(v.iter().all(|x| x.is_finite()), "SCM latent non-finite");
        let (lo, hi) = (
            v.iter().cloned().fold(f32::INFINITY, f32::min),
            v.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
        );
        assert!(hi - lo > 1e-6, "SCM latent is constant — graph degenerate");
    }

    #[test]
    fn run_scm_sampler_from_executes_only_the_requested_tail() {
        let scheduler = ScmScheduler::new(4);
        let source = t(&[0.2, -0.4, 0.8, 1.0]);
        let scaled = source.affine(scheduler.sigma_data as f64, 0.0).unwrap();
        let mut forwards = 0;
        let mut progress = Vec::new();
        let out = run_scm_sampler_from(
            &scheduler,
            2,
            scaled,
            7,
            &CancelFlag::default(),
            &mut |p| progress.push(p),
            None,
            |x, _| {
                forwards += 1;
                Ok(x.zeros_like()?)
            },
        )
        .unwrap();
        assert_eq!(forwards, 2);
        assert_eq!(progress.len(), 2);
        assert!(out
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));

        let mut endpoint_forwards = 0;
        let endpoint = run_scm_sampler_from(
            &scheduler,
            scheduler.num_steps(),
            source.affine(scheduler.sigma_data as f64, 0.0).unwrap(),
            7,
            &CancelFlag::default(),
            &mut |_| {},
            None,
            |x, _| {
                endpoint_forwards += 1;
                Ok(x.clone())
            },
        )
        .unwrap();
        assert_eq!(endpoint_forwards, 0);
        assert_eq!(vec1(&endpoint), vec1(&source));
    }

    /// Single-step (num_steps = 1) takes exactly one forward and skips the renoise draw.
    #[test]
    fn run_scm_sampler_single_step_one_forward() {
        let latents = t(&[0.5, -0.2, 0.9, 1.3]);
        let scheduler = ScmScheduler::new(1);
        assert!(scheduler.is_single_step());
        let cancel = CancelFlag::new();
        let mut forwards = 0usize;
        let mut progress = |_p: Progress| {};
        let out = run_scm_sampler(
            &scheduler,
            latents,
            1,
            &cancel,
            &mut progress,
            None,
            |xin, _t| {
                forwards += 1;
                Ok(xin.affine(0.3, 0.0)?)
            },
        )
        .unwrap();
        assert_eq!(forwards, 1, "single-step SCM runs exactly one forward");
        assert!(vec1(&out).iter().all(|x| x.is_finite()));
    }

    /// Determinism: the same seed + schedule + stub reproduces the latent bit-for-bit (the per-step
    /// renoise is seed-derived), and a different seed diverges (the multi-step noise actually mixes in).
    #[test]
    fn run_scm_sampler_is_seed_deterministic() {
        let run = |seed: u64| -> Vec<f32> {
            let scheduler = ScmScheduler::new(4);
            let cancel = CancelFlag::new();
            let mut progress = |_p: Progress| {};
            let out = run_scm_sampler(
                &scheduler,
                t(&[0.3, -1.1, 2.0, 0.05]),
                seed,
                &cancel,
                &mut progress,
                None,
                |xin, scm_t| Ok(xin.affine(0.15 * scm_t as f64 + 0.2, 0.0)?),
            )
            .unwrap();
            vec1(&out)
        };
        assert_eq!(run(7), run(7), "same seed reproduces");
        assert_ne!(run(7), run(8), "different seed diverges (renoise mixes in)");
    }

    /// The SCM seam. Sprint has NO sigma schedule — it walks `ScmScheduler` angle timesteps — so the
    /// σ-keyed `PreviewCounter::new(sigmas)` does not apply and the driver keys frames on the step
    /// index. One frame per step, numbered 1..=n, `total == n`.
    #[test]
    fn scm_preview_emits_one_frame_per_step_keyed_on_the_step_index() {
        for steps in [1, 2, 4] {
            let scheduler = ScmScheduler::new(steps);
            let (sink, frames) = collecting_sink();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let hook = PreviewHook::new(&sink, recording_projector(&seen));
            let cancel = CancelFlag::new();
            let mut progress = |_p: Progress| {};
            run_scm_sampler(
                &scheduler,
                t(&[0.3, -1.1, 2.0, 0.05]),
                7,
                &cancel,
                &mut progress,
                Some(&hook),
                |xin, scm_t| Ok(xin.affine(0.15 * scm_t as f64 + 0.2, 0.0)?),
            )
            .unwrap();

            let frames = crate::lock_recover(&frames);
            let numbering: Vec<u32> = frames.iter().map(|f| f.current).collect();
            assert_eq!(
                numbering,
                (1..=steps as u32).collect::<Vec<_>>(),
                "{steps}-step SCM numbering"
            );
            assert!(
                frames.iter().all(|f| f.total == steps as u32),
                "{steps}-step SCM total"
            );
        }
    }

    /// The SCM hook receives the running latent, which this loop pre-scales by `σ_data` — the detail a
    /// family's projector must undo. Pinned so the contract in the driver docs cannot drift silently.
    #[test]
    fn scm_preview_receives_the_sigma_data_scaled_running_latent() {
        let scheduler = ScmScheduler::new(2);
        let x_init = t(&[0.3, -1.1, 2.0, 0.05]);
        let (sink, _frames) = collecting_sink();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let hook = PreviewHook::new(&sink, recording_projector(&seen));
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        run_scm_sampler(
            &scheduler,
            x_init.clone(),
            7,
            &cancel,
            &mut progress,
            Some(&hook),
            |xin, scm_t| Ok(xin.affine(0.15 * scm_t as f64 + 0.2, 0.0)?),
        )
        .unwrap();

        let seen = crate::lock_recover(&seen);
        let want = vec1(&x_init.affine(scheduler.sigma_data as f64, 0.0).unwrap());
        assert_eq!(seen[0], want, "step 0 sees the σ_data-scaled seed latent");
    }

    /// N1 for the SCM seam: a preview hook — inert or active — leaves the latent byte-identical.
    #[test]
    fn scm_preview_hook_leaves_the_render_byte_identical() {
        let run = |preview: Option<&PreviewHook<'_>>| {
            let scheduler = ScmScheduler::new(4);
            let cancel = CancelFlag::new();
            let mut progress = |_p: Progress| {};
            vec1(
                &run_scm_sampler(
                    &scheduler,
                    t(&[0.3, -1.1, 2.0, 0.05]),
                    7,
                    &cancel,
                    &mut progress,
                    preview,
                    |xin, scm_t| Ok(xin.affine(0.15 * scm_t as f64 + 0.2, 0.0)?),
                )
                .unwrap(),
            )
        };
        let baseline = run(None);
        let inert = PreviewSink::default();
        let seen = Arc::new(Mutex::new(Vec::new()));
        assert_eq!(
            run(Some(&PreviewHook::new(&inert, recording_projector(&seen)))),
            baseline
        );
        assert!(crate::lock_recover(&seen).is_empty());

        let (active, _frames) = collecting_sink();
        assert_eq!(
            run(Some(&PreviewHook::new(&active, recording_projector(&seen)))),
            baseline
        );
        assert_eq!(crate::lock_recover(&seen).len(), 4);
    }

    /// A projector that always fails costs the SCM render nothing.
    #[test]
    fn scm_preview_projection_failure_never_fails_the_render() {
        let scheduler = ScmScheduler::new(4);
        let (sink, frames) = collecting_sink();
        let hook = PreviewHook::new(&sink, |_: &Tensor| {
            Err(CandleError::Msg("synthetic projection failure".into()))
        });
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_scm_sampler(
            &scheduler,
            t(&[0.3, -1.1, 2.0, 0.05]),
            7,
            &cancel,
            &mut progress,
            Some(&hook),
            |xin, scm_t| Ok(xin.affine(0.15 * scm_t as f64 + 0.2, 0.0)?),
        )
        .unwrap();
        assert!(vec1(&out).iter().all(|v| v.is_finite()));
        assert!(crate::lock_recover(&frames).is_empty());
    }

    #[test]
    fn candle_scm_driver_passes_tier0_conformance() {
        use crate::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 19,
            base_geometry: (512, 512),
            alt_geometry: (1024, 1024),
            make_driver: || {
                Box::new(ScmDriver::new(ScmScheduler::new(4), 0, |xin, scm_t| {
                    Ok(xin.affine(0.15 * scm_t as f64 + 0.2, 0.0)?)
                }))
            },
            make_initial: || {
                t(&[0.3, -1.1, 2.0, 0.05])
                    .affine(SCM_SIGMA_DATA as f64, 0.0)
                    .unwrap()
            },
            latents_equal: |a, b| {
                let va = vec1(a);
                let vb = vec1(b);
                va.len() == vb.len()
                    && va
                        .iter()
                        .zip(vb.iter())
                        .all(|(x, y)| x.to_bits() == y.to_bits())
            },
        })
        .expect("Candle ScmDriver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_carry_refusal_or_support);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_boundary_estimate_readonly_or_refusal);
        assert!(report.verified_renoise_and_resample_guards);
        assert!(report.verified_cancellation);
        assert_eq!(report.unsplit_evaluations, 4);
        assert_eq!(report.unsplit_draws, 3);
    }
}

/// Real-backend (candle `Tensor`, CPU) parity for the gen-core guidance library over
/// [`CandleLatentOps`] (sc-7440) — the candle twin of mlx-gen's `guidance_ops_tests`. Proves the
/// trait impl reproduces the bespoke (since-retired) Lens/Bernini combine and `apg @
/// eta=1/nt=0/no-momentum == cfg` on real `Tensor`, not just `CpuLatentOps`.
#[cfg(test)]
mod guidance_ops_tests {
    use super::*;
    use crate::testkit::tensor_max_abs_diff_host;
    use candle_core::Device;
    use gen_core::guidance::{cfg, cfg_rescale, normalized_guidance};

    /// A [B=1, seq=2, C=3] tensor (per-token channel-axis geometry, the Lens case).
    fn t(data: &[f32]) -> Tensor {
        Tensor::from_vec(data.to_vec(), (1usize, 2, 3), &Device::Cpu).unwrap()
    }

    fn pair() -> (Tensor, Tensor) {
        let cond = t(&[3.0, 4.0, 0.0, 1.0, 2.0, 2.0]);
        let uncond = t(&[0.5, -1.0, 0.25, 0.1, 0.3, -0.2]);
        (cond, uncond)
    }

    #[test]
    fn cfg_matches_hand_combine() {
        let ops = CandleLatentOps;
        let (cond, uncond) = pair();
        let got = cfg(&ops, &cond, &uncond, 4.0).unwrap();
        let want = uncond
            .add(&cond.sub(&uncond).unwrap().affine(4.0, 0.0).unwrap())
            .unwrap();
        assert!(
            tensor_max_abs_diff_host(&got, &want) < 1e-4,
            "cfg over candle != hand combine"
        );
    }

    /// gen-core `cfg_rescale` over candle == the bespoke Lens formula (per-token channel-axis rescale).
    #[test]
    fn cfg_rescale_matches_lens_formula() {
        let ops = CandleLatentOps;
        let (cond, uncond) = pair();
        let shape = [1usize, 2, 3];
        let got = cfg_rescale(&ops, &cond, &uncond, 2.0, &shape, &[-1]).unwrap();
        // Hand-rolled Lens reference: comb rescaled to ‖cond‖/‖comb‖ over the channel axis (2).
        let comb = uncond
            .add(&cond.sub(&uncond).unwrap().affine(2.0, 0.0).unwrap())
            .unwrap();
        let norm = |x: &Tensor| x.sqr().unwrap().sum_keepdim(2).unwrap().sqrt().unwrap();
        let cond_norm = norm(&cond);
        let comb_norm = norm(&comb);
        let denom = comb_norm.clamp(1e-12, f32::INFINITY).unwrap();
        let ratio = cond_norm.broadcast_div(&denom).unwrap();
        let want = comb.broadcast_mul(&ratio).unwrap();
        assert!(
            tensor_max_abs_diff_host(&got, &want) < 1e-4,
            "cfg_rescale over candle != Lens formula"
        );
    }

    /// The Bernini invariant on real `Tensor`: APG at eta=1, nt=0, no momentum == plain CFG.
    #[test]
    fn apg_reduces_to_cfg_on_candle() {
        let ops = CandleLatentOps;
        let (cond, uncond) = pair();
        let shape = [1usize, 2, 3];
        let got =
            normalized_guidance(&ops, &cond, &uncond, 4.0, None, 1.0, 0.0, &shape, &[-1]).unwrap();
        let want = cfg(&ops, &cond, &uncond, 4.0).unwrap();
        assert!(
            tensor_max_abs_diff_host(&got, &want) < 1e-4,
            "apg(eta=1,nt=0) over candle != cfg"
        );
    }

    /// eta=0 ⇒ the APG delta is orthogonal to the conditional base: (nd · cond) per token ≈ 0.
    #[test]
    fn apg_eta0_is_orthogonal_on_candle() {
        let ops = CandleLatentOps;
        let (cond, uncond) = pair();
        let shape = [1usize, 2, 3];
        let got =
            normalized_guidance(&ops, &cond, &uncond, 1.0, None, 0.0, 0.0, &shape, &[-1]).unwrap();
        let nd = got.sub(&uncond).unwrap();
        let dot = nd.mul(&cond).unwrap().sum_keepdim(2).unwrap();
        let zeros = dot.zeros_like().unwrap();
        assert!(
            tensor_max_abs_diff_host(&dot, &zeros) < 1e-3,
            "eta=0 not orthogonal to cond on candle"
        );
    }

    #[test]
    fn sana_scm_driver_preserves_terminal_post_step_hook() {
        use crate::driver::{
            DriverHistoryPolicy, DriverRunState, FamilyDriver, SliceInput, SliceTransition,
            StepHooks,
        };
        use candle_core::Device;

        let sched = ScmScheduler::new(1);
        let init = Tensor::from_vec(vec![0.4f32, -0.2, 0.8, 0.1], (1, 1, 2, 2), &Device::Cpu)
            .unwrap()
            .affine(SCM_SIGMA_DATA as f64, 0.0)
            .unwrap();

        let run_case = |request_boundary_estimate: bool, apply_hook: bool| -> Vec<f32> {
            let driver = super::ScmDriver::new(sched.clone(), 0, |lat_in, scm_t| {
                Ok(lat_in.affine(0.25 * scm_t as f64 + 0.1, 0.0)?)
            });
            let mut state = DriverRunState::new();
            let cancel = gen_core::runtime::CancelFlag::new();
            let mut progress = |_| {};
            let mut hooks = StepHooks::new(&mut progress);
            let mut post_step =
                |_info: &crate::driver::DriverStepInfo, x: Tensor| -> gen_core::Result<Tensor> {
                    x.affine(0.5, 1.25)
                        .map_err(|e| gen_core::Error::Msg(e.to_string()))
                };
            if apply_hook {
                hooks.on_post_step = Some(&mut post_step);
            }
            let out = driver
                .run_slice(
                    SliceInput {
                        pass: 0,
                        phase: 0,
                        span: 0..1,
                        total_steps: 1,
                        state: gen_core::BoundaryState::XSigma(init.clone()),
                        transition: SliceTransition::Start,
                        history: DriverHistoryPolicy::Reset,
                        geometry: None,
                        seed: 7,
                        cancel: &cancel,
                        request_boundary_estimate,
                    },
                    &mut state,
                    &mut hooks,
                )
                .unwrap();
            let gen_core::BoundaryState::CleanEstimate { latent, .. } = out else {
                panic!("terminal SCM slice must return CleanEstimate");
            };
            latent.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };

        let baseline = run_case(false, false);
        let expected: Vec<f32> = baseline
            .iter()
            .map(|&v| {
                // `baseline = pred_x0 / sd`, hook maps `pred_x0 -> 0.5 * pred_x0 + 1.25`,
                // then driver divides by `sd`.
                ((v * SCM_SIGMA_DATA) * 0.5 + 1.25) / SCM_SIGMA_DATA
            })
            .collect();
        for request_boundary_estimate in [false, true] {
            let got = run_case(request_boundary_estimate, true);
            for (a, b) in got.iter().zip(expected.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "terminal SCM post-step hook discarded (boundary={request_boundary_estimate}): got {got:?} vs expected {expected:?}"
                );
            }
        }
    }

    #[test]
    fn sw7047_candle_chained_runner_executes_low_res_hires_cancel_cleanup_and_guidance_operator() {
        use gen_core::{
            ChainedDenoisePassEntry, ChainedDenoisePassesFeature, ChainedDenoisePassesSpec,
            ChainedDenoiseTransitionMode, ChainedPassRunnerPlan, ComposedPassPlan,
            ComposedRenderPlan, FeatureInvocation, FeatureParameters, FeatureRegistry,
            FeatureRouteStructure, HiresFixFeature, LowResStartFeature, Modality,
            Pass0ConditioningRequirement, WholeJobWorkLimits,
        };

        let route = FeatureRouteStructure {
            route_id: "candle_sw7047_fixture".into(),
            family: "flux".into(),
            backend: "candle".into(),
            modality: Modality::Image,
            is_diffusion_route: true,
            has_render_plan: true,
            has_packed_image_trajectory: true,
            supports_spatial_unpack_repack: true,
            supports_clean_estimate_renoise_transition: true,
            pass0_conditioning: Pass0ConditioningRequirement::NoiseStartSupported,
            conditioning_modules: Vec::new(),
            supports_multiphase_denoise: false,
            supports_produced_reference_multipass: true,
            supports_expert_switching: false,
            supports_pag: true,
            supports_guidance: true,
            default_executed_steps: Some(4),
            pixel_stride: Some(16),
            token_width: Some(64),
            min_size: Some(32),
            tiling_law: Some(gen_core::latent_codec::KL2D_FLUX2_TILING_LAW),
            supports_bounded_attention: true,
            streamable_block_count: Some(8),
        };
        // Small synthetic image geometry (64x64 -> low_res 32x32, hires_fix 128x128) => tiny CPU tensors!
        let base = ComposedRenderPlan {
            route_id: route.route_id.clone(),
            backend: route.backend.clone(),
            sample_count: 1,
            request_has_phases: false,
            pass0_has_conditioning: false,
            resolved_feature_order: Vec::new(),
            passes: vec![ComposedPassPlan::single_phase(
                0,
                64,
                64,
                16,
                64,
                "euler",
                3.5,
                vec![1.0, 0.75, 0.5, 0.25, 0.0],
                None,
            )
            .unwrap()],
        };
        let composed = FeatureRegistry::standard()
            .compose_with_limits(
                &route,
                base,
                &[
                    FeatureInvocation {
                        feature_id: ChainedDenoisePassesFeature::ID.into(),
                        parameters: FeatureParameters::ChainedDenoisePasses {
                            spec: ChainedDenoisePassesSpec::new(vec![
                                ChainedDenoisePassEntry {
                                    steps: Some(4),
                                    denoise: Some(1.0),
                                    guidance: Some(3.0),
                                    guidance_operator: Some(
                                        gen_core::guidance::GuidanceOperator::PlainCfg,
                                    ),
                                    ..Default::default()
                                },
                                ChainedDenoisePassEntry {
                                    steps: Some(2),
                                    denoise: Some(0.5),
                                    guidance: Some(5.0),
                                    guidance_operator: Some(
                                        gen_core::guidance::GuidanceOperator::CfgRescale,
                                    ),
                                    transition: Some(ChainedDenoiseTransitionMode::Renoise),
                                    ..Default::default()
                                },
                            ]),
                            pass_schedules: Vec::new(),
                        },
                    },
                    FeatureInvocation {
                        feature_id: LowResStartFeature::ID.into(),
                        parameters: FeatureParameters::LowResStart {
                            k: 2,
                            scale: Some(0.5),
                        },
                    },
                    FeatureInvocation {
                        feature_id: HiresFixFeature::ID.into(),
                        parameters: FeatureParameters::HiresFix {
                            width: 128,
                            height: 128,
                            steps: 2,
                            strength: Some(0.5),
                            sigmas: vec![0.5, 0.25, 0.0],
                        },
                    },
                ],
                &WholeJobWorkLimits::v1(),
            )
            .unwrap();

        let runner_plan = ChainedPassRunnerPlan::compile_from_composed(&composed, 777, 0).unwrap();
        // Pass 0 (low_res 32x32 + target 64x64, 4 steps) + Pass 1 (64x64, 2 steps) + Pass 2 hires_fix (128x128, 2 steps) = 8 steps!
        assert_eq!(runner_plan.passes.len(), 3);
        assert_eq!(runner_plan.passes[0].slices.len(), 2);
        assert_eq!(runner_plan.passes[1].slices.len(), 1);
        assert_eq!(runner_plan.passes[2].slices.len(), 1);
        assert_eq!(runner_plan.passes[2].pass_role, "hires_fix");
        assert_eq!(runner_plan.total_executed_outer_steps, 8);

        struct MockImageCallbacks {
            log: Vec<String>,
            pixel_round_trip_dims: Vec<(u32, u32)>,
        }
        impl CandleChainedPassCallbacks for MockImageCallbacks {
            fn begin_pass(&mut self, pass: &gen_core::CompiledChainedPass) -> Result<()> {
                self.log
                    .push(format!("begin:{}:{}", pass.pass_index, pass.pass_role));
                Ok(())
            }
            fn end_pass(&mut self, pass: &gen_core::CompiledChainedPass) -> Result<()> {
                self.log
                    .push(format!("end:{}:{}", pass.pass_index, pass.pass_role));
                Ok(())
            }
            fn pixel_round_trip(
                &mut self,
                _prev_pass: &gen_core::CompiledChainedPass,
                _next_pass: &gen_core::CompiledChainedPass,
                x0: Tensor,
                width: u32,
                height: u32,
            ) -> Result<Tensor> {
                self.pixel_round_trip_dims.push((width, height));
                // Mock VAE decode -> resize -> re-encode to target latent shape [1, 4, H/8, W/8].
                let target_h = (height / 8) as usize;
                let target_w = (width / 8) as usize;
                let data: Vec<f32> = x0.flatten_all()?.to_vec1()?;
                let (b, c, sh, sw) = x0.dims4()?;
                let resized = gen_core::resize_bilinear_half_pixel_clamp_f32(
                    &data, b, c, sh, sw, target_h, target_w,
                )
                .map_err(CandleError::from)?;
                Ok(Tensor::from_vec(
                    resized,
                    (b, c, target_h, target_w),
                    x0.device(),
                )?)
            }
        }

        // Initial low-res latent for 32x32 at /8 VAE => [1, 4, 4, 4]
        let init_low = Tensor::ones((1, 4, 4, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
        let ms = gen_core::sampling::FlowModelSampling::new(TimestepConvention::Sigma);
        let cancel = CancelFlag::new();
        let mut callbacks = MockImageCallbacks {
            log: Vec::new(),
            pixel_round_trip_dims: Vec::new(),
        };
        let mut seen_shapes = Vec::new();
        let mut progress_steps = Vec::new();

        let (final_latent, report) = run_candle_chained_denoise_plan(
            &runner_plan,
            &ms,
            init_low,
            &cancel,
            &[],
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    progress_steps.push((current, total));
                }
            },
            &mut callbacks,
            |pass, x, _t| {
                seen_shapes.push((pass.pass_index, x.dims().to_vec(), pass.guidance_operator));
                let cond = x.affine(0.5, 0.2)?;
                let uncond = x.affine(0.1, -0.1)?;
                combine_pass_guidance(
                    pass.guidance_operator,
                    gen_core::guidance::GuidanceOperator::PlainCfg,
                    &cond,
                    Some(&uncond),
                    gen_core::guidance::GuidanceCombineParams::new(
                        pass.guidance.unwrap_or(1.0),
                        cond.dims(),
                    ),
                )
            },
        )
        .unwrap();

        // Final hires_fix output shape is [1, 4, 16, 16] (128x128 / 8)!
        assert_eq!(final_latent.dims(), &[1, 4, 16, 16]);
        assert_eq!(callbacks.pixel_round_trip_dims, vec![(128, 128)]);
        assert_eq!(
            callbacks.log,
            vec![
                "begin:0:user_pass_0",
                "end:0:user_pass_0",
                "begin:1:user_pass_1",
                "end:1:user_pass_1",
                "begin:2:hires_fix",
                "end:2:hires_fix",
            ]
        );
        // Monotone job-wide outer-step progress 1..=8 (DEC-19)!
        assert_eq!(
            progress_steps,
            vec![
                (1, 8),
                (2, 8),
                (3, 8),
                (4, 8),
                (5, 8),
                (6, 8),
                (7, 8),
                (8, 8)
            ]
        );
        // Verify low_res_start targeted ONLY pass 0 slice 0 ([1,4,4,4]) and then pass 0 slice 1 & pass 1 ran at [1,4,8,8], pass 2 hires_fix at [1,4,16,16]!
        assert_eq!(seen_shapes[0].1, vec![1, 4, 4, 4]);
        assert_eq!(seen_shapes[1].1, vec![1, 4, 4, 4]);
        // Pass 1 never re-triggers low_res_start:
        assert!(seen_shapes
            .iter()
            .filter(|(p, _, _)| *p == 1)
            .all(|(_, dims, _)| dims == &vec![1, 4, 8, 8]));
        // Pass 2 (hires_fix) runs at 128x128 ([1,4,16,16]):
        assert!(seen_shapes
            .iter()
            .filter(|(p, _, _)| *p == 2)
            .all(|(_, dims, _)| dims == &vec![1, 4, 16, 16]));
        assert_eq!(report.total_executed_outer_steps, 8);
        assert_eq!(report.passes.len(), 3);
        assert_eq!(report.passes[0].pass_seed, 777);
        assert_ne!(report.passes[1].pass_seed, 777);

        // Absent feature (None) runs exact single-pass path with report == None!
        let sigmas = [1.0f32, 0.5, 0.0];
        let span = 0..2;
        let single_init =
            Tensor::ones((1, 4, 8, 8), candle_core::DType::F32, &Device::Cpu).unwrap();
        let mut noop_cb = NoopCandleChainedPassCallbacks;
        let (single_out, single_report) = run_candle_planned_denoise(
            None,
            Some("euler"),
            &ms,
            &sigmas,
            std::slice::from_ref(&span),
            None,
            false,
            single_init.clone(),
            777,
            &cancel,
            &mut |_| {},
            None,
            |x, _t| Ok(x.affine(0.5, 0.0)?),
            None,
            &[],
            &mut noop_cb,
            |_, _, _| unreachable!("absent feature must not invoke chained predict"),
        )
        .unwrap();
        assert!(single_report.is_none());
        let direct_out = run_curated_sampler(
            Some("euler"),
            &ms,
            &sigmas,
            single_init,
            777,
            &cancel,
            &mut |_| {},
            None,
            |x, _t| Ok(x.affine(0.5, 0.0)?),
        )
        .unwrap();
        assert_eq!(
            single_out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            direct_out.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        // Mid-pass cancellation guarantees end_pass cleanup!
        let cancel_mid = CancelFlag::new();
        let cancel_mid_handle = cancel_mid.clone();
        let mut cancel_cb = MockImageCallbacks {
            log: Vec::new(),
            pixel_round_trip_dims: Vec::new(),
        };
        let err = run_candle_chained_denoise_plan(
            &runner_plan,
            &ms,
            Tensor::ones((1, 4, 4, 4), candle_core::DType::F32, &Device::Cpu).unwrap(),
            &cancel_mid,
            &[],
            &mut |p| {
                if matches!(p, Progress::Step { current: 5, .. }) {
                    cancel_mid_handle.cancel();
                }
            },
            &mut cancel_cb,
            |_pass, x, _t| Ok(x.affine(0.1, 0.0)?),
        )
        .unwrap_err();
        assert!(matches!(err, CandleError::Canceled));
        assert_eq!(
            cancel_cb.log,
            vec![
                "begin:0:user_pass_0",
                "end:0:user_pass_0",
                "begin:1:user_pass_1",
                "end:1:user_pass_1",
            ]
        );
    }

    #[test]
    fn sw7047_candle_shipping_entry_points_capture_identity_low_res_and_refuse_pixel_round_trip() {
        use candle_core::DType;
        use gen_core::generator::ExecutionIdentity;
        use gen_core::sampling::FlowModelSampling;
        use gen_core::{
            Capabilities, ChainedDenoisePassEntry, ChainedDenoisePassesSpec,
            ChainedDenoiseTransitionMode, EstimateSource, FeatureParams, GenerationOutput,
            GenerationReport, GenerationRequest, Image, LowResStartSpec, Modality, ModelDescriptor,
            RenderPlan, RenderRun,
        };

        let descriptor = ModelDescriptor {
            id: "candle_shipping_chained_probe",
            family: "probe",
            backend: "candle",
            modality: Modality::Image,
            encoder_contract: None,
            denoiser_output_latent_space: Some(&gen_core::latent::SD3_LATENT_SPACE),
            control_kinds: None,
            required_components: &[],
            capabilities: Capabilities {
                max_count: 1,
                supports_low_res_start: true,
                ..Default::default()
            },
        };

        // 1. Real RenderPlan with chained_denoise_passes: Some(...) through shipping
        //    run_flow_sampler_with_phase_transition_spans inside capture_generation!
        let chain_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(3, 1.0),
            ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(0.5),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                estimate_source: Some(EstimateSource::PreviousEvaluation),
                ..Default::default()
            },
        ]);
        let chained_req = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            steps: Some(3),
            seed: Some(901),
            features: FeatureParams {
                chained_denoise_passes: Some(chain_spec.clone()),
                ..Default::default()
            },
            ..Default::default()
        };
        let chained_plan = RenderPlan::base_image(
            &descriptor,
            &chained_req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 16,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.66, 0.33, 0.0],
                executed_steps: 3,
                capture_sigma: 0.0,
            },
        )
        .unwrap();

        let mut progress_steps = Vec::new();
        let mut predict_calls = 0usize;
        let completed = crate::execution::capture_generation(
            &descriptor,
            &chained_req,
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    progress_steps.push((current, total));
                }
            },
            |on_progress| {
                crate::execution::rng_scheme("fixture-metadata-v1");
                let run = RenderRun::with_phase_observer(&chained_plan, &chained_req.cancel, None);
                run.encode(|| Ok::<_, gen_core::Error>(()))?;
                let images = run.images_with_denoise_phases(
                    on_progress,
                    |_seed| {
                        Tensor::ones((1, 4, 8, 8), DType::F32, &Device::Cpu)
                            .map_err(|e| gen_core::Error::from(CandleError::from(e)))
                    },
                    |seed, latent, progress| {
                        run.begin_denoise_phase(0)?;
                        run_flow_sampler_with_phase_transition_spans(
                            Some("euler"),
                            TimestepConvention::Sigma,
                            chained_plan.denoise_sigmas(),
                            &chained_plan.denoise_spans(),
                            Some(&run),
                            true,
                            latent,
                            seed,
                            &chained_req.cancel,
                            progress,
                            None,
                            |x, _t| {
                                predict_calls += 1;
                                Ok(x.affine(0.2, 0.05)?)
                            },
                            None,
                        )
                        .map_err(gen_core::Error::from)
                    },
                    |_, _, _| {
                        Ok(Image {
                            width: 64,
                            height: 64,
                            pixels: vec![0; 64 * 64 * 3],
                        })
                    },
                )?;
                Ok(GenerationReport::from_output(GenerationOutput::Images(
                    images,
                )))
            },
        )
        .unwrap();

        // Both ExecutionIdentity::Resolved AND GenerationReport.chained_denoise are populated!
        assert!(
            matches!(completed.execution, ExecutionIdentity::Resolved { .. }),
            "expected resolved execution identity, got {:?}",
            completed.execution
        );
        let chained_report = completed
            .generation
            .chained_denoise
            .as_ref()
            .expect("GenerationReport.chained_denoise must be populated");
        assert_eq!(chained_report.passes.len(), 2);
        assert_eq!(chained_report.total_executed_outer_steps, 5);
        assert_eq!(predict_calls, 5);
        assert_eq!(progress_steps, vec![(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);
        // Deterministic euler never inflates stochastic_draw_index!
        assert_eq!(chained_report.passes[0].stochastic_draw_index_after_pass, 0);
        assert_eq!(chained_report.passes[1].stochastic_draw_index_after_pass, 0);

        // 2. Absent feature (chained_denoise_passes: None) preserves exact single-pass identity!
        let single_req = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            steps: Some(3),
            seed: Some(901),
            ..Default::default()
        };
        let single_plan = RenderPlan::base_image(
            &descriptor,
            &single_req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 16,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.66, 0.33, 0.0],
                executed_steps: 3,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let mut single_calls = 0usize;
        let single_completed = crate::execution::capture_generation(
            &descriptor,
            &single_req,
            &mut |_| {},
            |on_progress| {
                crate::execution::rng_scheme("fixture-metadata-v1");
                let run = RenderRun::with_phase_observer(&single_plan, &single_req.cancel, None);
                run.encode(|| Ok::<_, gen_core::Error>(()))?;
                let images = run.images_with_denoise_phases(
                    on_progress,
                    |_seed| {
                        Tensor::ones((1, 4, 8, 8), DType::F32, &Device::Cpu)
                            .map_err(|e| gen_core::Error::from(CandleError::from(e)))
                    },
                    |seed, latent, progress| {
                        run.begin_denoise_phase(0)?;
                        run_flow_sampler_with_phase_transition_spans(
                            Some("euler"),
                            TimestepConvention::Sigma,
                            single_plan.denoise_sigmas(),
                            &single_plan.denoise_spans(),
                            Some(&run),
                            true,
                            latent,
                            seed,
                            &single_req.cancel,
                            progress,
                            None,
                            |x, _t| {
                                single_calls += 1;
                                Ok(x.affine(0.2, 0.05)?)
                            },
                            None,
                        )
                        .map_err(gen_core::Error::from)
                    },
                    |_, _, _| {
                        Ok(Image {
                            width: 64,
                            height: 64,
                            pixels: vec![0; 64 * 64 * 3],
                        })
                    },
                )?;
                Ok(GenerationReport::from_output(GenerationOutput::Images(
                    images,
                )))
            },
        )
        .unwrap();
        assert_eq!(single_calls, 3);
        assert!(single_completed.generation.chained_denoise.is_none());

        // 3. low_res_start + chained_denoise_passes via shipping run_flow_sampler_with_phase_transition_spans:
        //    pass 0 slice 0 runs at low-res ([1, 16, 32, 32]), pass 0 slice 1 and pass 1 run at full-res ([1, 16, 64, 64]).
        let lrs_req = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            steps: Some(4),
            seed: Some(902),
            features: FeatureParams {
                low_res_start: Some(
                    LowResStartSpec::new(2, Some(0.5))
                        .with_estimate_source(EstimateSource::PreviousEvaluation),
                ),
                chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry::new(4, 1.0),
                    ChainedDenoisePassEntry::new(2, 0.5),
                ])),
                ..Default::default()
            },
            ..Default::default()
        };
        let lrs_plan = RenderPlan::base_image(
            &descriptor,
            &lrs_req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 16,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
                executed_steps: 4,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let mut lrs_shapes: Vec<Vec<usize>> = Vec::new();
        let run = RenderRun::with_phase_observer(&lrs_plan, &lrs_req.cancel, None);
        run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        let _ = run
            .images_with_denoise_phases(
                &mut |_| {},
                |_seed| {
                    Tensor::ones((1, 16, 32, 32), DType::F32, &Device::Cpu)
                        .map_err(|e| gen_core::Error::from(CandleError::from(e)))
                },
                |seed, latent, progress| {
                    run.begin_denoise_phase(0)?;
                    run_flow_sampler_with_phase_transition_spans(
                        Some("euler"),
                        TimestepConvention::Sigma,
                        lrs_plan.denoise_sigmas(),
                        &lrs_plan.denoise_spans(),
                        Some(&run),
                        true,
                        latent,
                        seed,
                        &lrs_req.cancel,
                        progress,
                        None,
                        |x, _t| {
                            lrs_shapes.push(x.dims().to_vec());
                            Ok(x.affine(0.1, 0.0)?)
                        },
                        None,
                    )
                    .map_err(gen_core::Error::from)
                },
                |_, _, _| {
                    Ok(Image {
                        width: 512,
                        height: 512,
                        pixels: vec![0; 512 * 512 * 3],
                    })
                },
            )
            .unwrap();
        assert_eq!(lrs_shapes.len(), 6);
        assert_eq!(lrs_shapes[0], vec![1, 16, 32, 32]);
        assert_eq!(lrs_shapes[1], vec![1, 16, 32, 32]);
        assert_eq!(lrs_shapes[2], vec![1, 16, 64, 64]);
        assert_eq!(lrs_shapes[3], vec![1, 16, 64, 64]);
        assert_eq!(lrs_shapes[4], vec![1, 16, 64, 64]);
        assert_eq!(lrs_shapes[5], vec![1, 16, 64, 64]);

        // 4. PixelRoundTrip at latent-sampler level refuses cleanly with Error::Unsupported.
        let prt_req = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            steps: Some(2),
            seed: Some(903),
            features: FeatureParams {
                chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry::new(2, 1.0),
                    ChainedDenoisePassEntry {
                        steps: Some(2),
                        denoise: Some(0.5),
                        transition: Some(ChainedDenoiseTransitionMode::PixelRoundTrip {
                            width: 128,
                            height: 128,
                        }),
                        ..Default::default()
                    },
                ])),
                ..Default::default()
            },
            ..Default::default()
        };
        let prt_plan = RenderPlan::base_image(
            &descriptor,
            &prt_req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 16,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.5, 0.0],
                executed_steps: 2,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let prt_run = RenderRun::with_phase_observer(&prt_plan, &prt_req.cancel, None);
        prt_run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        let prt_err = prt_run
            .images_with_denoise_phases(
                &mut |_| {},
                |_seed| {
                    Tensor::ones((1, 4, 4, 4), DType::F32, &Device::Cpu)
                        .map_err(|e| gen_core::Error::from(CandleError::from(e)))
                },
                |seed, latent, progress| {
                    prt_run.begin_denoise_phase(0)?;
                    run_curated_sampler_with_phase_transition_spans(
                        Some("euler"),
                        &FlowModelSampling::new(TimestepConvention::Sigma),
                        prt_plan.denoise_sigmas(),
                        &prt_plan.denoise_spans(),
                        Some(&prt_run),
                        true,
                        latent,
                        seed,
                        &prt_req.cancel,
                        progress,
                        None,
                        |_, _| unreachable!("PixelRoundTrip must refuse before running pass 0"),
                        None,
                    )
                    .map_err(gen_core::Error::from)
                },
                |_, _, _| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(prt_err, gen_core::Error::Unsupported(_)));
    }

    #[test]
    fn sw7047_candle_dpmpp2m_continue_carry_vs_reset_boundary_estimates_guidance_and_draws() {
        use crate::testkit::max_abs_diff_slices;
        use candle_core::DType;
        use gen_core::guidance::{GuidanceCombineParams, GuidanceOperator};
        use gen_core::sampling::{FlowModelSampling, SolverRunState};
        use gen_core::{
            resolve_chained_denoise_plan, ChainedDenoiseHistoryPolicy, ChainedDenoisePassDefaults,
            ChainedDenoisePassEntry, ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode,
            ChainedPassRunnerPlan, EstimateSource,
        };

        let vec1 = |x: &Tensor| -> Vec<f32> { x.flatten_all().unwrap().to_vec1::<f32>().unwrap() };

        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let cancel = CancelFlag::new();
        let init = Tensor::from_vec(vec![0.6f32, -0.4, 1.1, -0.8], (1, 4), &Device::Cpu).unwrap();

        // Non-linear velocity so 2nd-order DPM++ 2M multistep correction differs measurably from 1st-order Reset.
        let velocity_fn =
            |_pass: &gen_core::CompiledChainedPass, x: &Tensor, s: f32| -> Result<Tensor> {
                let sq = x.sqr()?;
                let lin = x.affine(0.35 + 0.4 * f64::from(s), 0.15)?;
                Ok(lin.add(&sq.affine(0.25, 0.0)?)?)
            };

        // 1. Finding 3: dpmpp_2m Continue + Carry genuinely preserves multistep history vs Continue + Reset!
        let make_continue_plan = |history: ChainedDenoiseHistoryPolicy| {
            let spec = ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry {
                    steps: Some(2),
                    sampler: Some("dpmpp_2m".into()),
                    denoise: Some(1.0),
                    ..Default::default()
                },
                ChainedDenoisePassEntry {
                    steps: Some(2),
                    sampler: Some("dpmpp_2m".into()),
                    denoise: Some(1.0),
                    transition: Some(ChainedDenoiseTransitionMode::Continue),
                    history: Some(history),
                    ..Default::default()
                },
            ]);
            let resolved = resolve_chained_denoise_plan(
                "dpmpp2m_carry",
                &spec,
                55,
                0,
                None,
                None,
                None,
                None,
                &ChainedDenoisePassDefaults::new(2, "dpmpp_2m", "normal"),
                |pass_idx, _, _| {
                    if pass_idx == 0 {
                        Ok(vec![1.0, 0.75, 0.5])
                    } else {
                        Ok(vec![0.5, 0.25, 0.0])
                    }
                },
            )
            .unwrap();
            ChainedPassRunnerPlan::compile_from_resolved(&resolved).unwrap()
        };

        let carry_plan = make_continue_plan(ChainedDenoiseHistoryPolicy::Carry);
        let reset_plan = make_continue_plan(ChainedDenoiseHistoryPolicy::Reset);

        let mut noop = NoopCandleChainedPassCallbacks;
        let (carry_out, carry_rep) = run_candle_chained_denoise_plan(
            &carry_plan,
            &ms,
            init.clone(),
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            velocity_fn,
        )
        .unwrap();
        let (reset_out, reset_rep) = run_candle_chained_denoise_plan(
            &reset_plan,
            &ms,
            init.clone(),
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            velocity_fn,
        )
        .unwrap();
        // Single-pass reference over the full [1.0, 0.75, 0.5, 0.25, 0.0] schedule!
        let ref_out = run_curated_sampler(
            Some("dpmpp_2m"),
            &ms,
            &[1.0, 0.75, 0.5, 0.25, 0.0],
            init.clone(),
            55,
            &cancel,
            &mut |_| {},
            None,
            |x, s| {
                let sq = x.sqr()?;
                let lin = x.affine(0.35 + 0.4 * f64::from(s), 0.15)?;
                Ok(lin.add(&sq.affine(0.25, 0.0)?)?)
            },
        )
        .unwrap();

        let diff_carry_vs_reset = max_abs_diff_slices(&vec1(&carry_out), &vec1(&reset_out));
        let diff_carry_vs_ref = max_abs_diff_slices(&vec1(&carry_out), &vec1(&ref_out));
        assert!(
            diff_carry_vs_reset > 1e-4,
            "Continue + Carry must differ from Continue + Reset on multistep dpmpp_2m (got diff={diff_carry_vs_reset})"
        );
        assert!(
            diff_carry_vs_ref < 1e-5,
            "Continue + Carry must match single-pass dpmpp_2m trajectory (got diff={diff_carry_vs_ref})"
        );
        assert_eq!(carry_rep.passes[1].history_resets_after_pass, 0);
        assert_eq!(reset_rep.passes[1].history_resets_after_pass, 1);

        // Verify direct driver enforces fail-closed refusal on missing history or mismatched solver,
        // and preserves history_steps > 0 across Continue + Carry boundary.
        let mut run_state = crate::driver::DriverRunState::new();
        let pred_rc = std::rc::Rc::new(std::cell::RefCell::new(velocity_fn));
        let drv0 = CandleCuratedPassDriver::new(carry_plan.passes[0].clone(), &ms, pred_rc.clone());
        let mut progress_sink = |_: Progress| {};
        let mut hooks = crate::driver::StepHooks::new(&mut progress_sink);
        let mid = crate::driver::FamilyDriver::run_slice(
            &drv0,
            crate::driver::SliceInput {
                pass: 0,
                phase: 0,
                span: 0..2,
                total_steps: 2,
                state: gen_core::BoundaryState::XSigma(init.clone()),
                transition: crate::driver::SliceTransition::Start,
                history: crate::driver::DriverHistoryPolicy::Reset,
                geometry: None,
                seed: 55,
                cancel: &cancel,
                request_boundary_estimate: false,
            },
            &mut run_state,
            &mut hooks,
        )
        .unwrap();
        let after_p0_history = run_state
            .history_ref::<SolverRunState<CandleLatentOps>>()
            .unwrap()
            .history_steps();
        assert_eq!(after_p0_history, 2);

        // Mismatched solver ("euler") with Continue + Carry refuses fail-closed!
        let mut mismatch_pass = carry_plan.passes[1].clone();
        mismatch_pass.sampler = "euler".into();
        let drv_mismatch = CandleCuratedPassDriver::new(mismatch_pass, &ms, pred_rc.clone());
        run_state.last_span_end = None;
        let mismatch_err = crate::driver::FamilyDriver::run_slice(
            &drv_mismatch,
            crate::driver::SliceInput {
                pass: 1,
                phase: 0,
                span: 0..2,
                total_steps: 2,
                state: mid,
                transition: crate::driver::SliceTransition::Continue,
                history: crate::driver::DriverHistoryPolicy::Carry,
                geometry: None,
                seed: 56,
                cancel: &cancel,
                request_boundary_estimate: false,
            },
            &mut run_state,
            &mut hooks,
        );
        assert!(matches!(mismatch_err, Err(gen_core::Error::Unsupported(_))));

        // 2. Finding 4: 3-pass non-terminal [Start, Renoise(PreviousEvaluation), Renoise(EndpointEvaluation)]
        //    verifying exact boundary evaluation counts (pass 0 = 0, pass 1 = 1, pass 2 = 0)!
        let three_pass_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(2, 1.0),
            ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(1.0),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                estimate_source: Some(EstimateSource::PreviousEvaluation),
                ..Default::default()
            },
            ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(1.0),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                estimate_source: Some(EstimateSource::EndpointEvaluation),
                ..Default::default()
            },
        ]);
        let three_resolved = resolve_chained_denoise_plan(
            "three_pass_boundary_est",
            &three_pass_spec,
            77,
            0,
            None,
            None,
            None,
            None,
            &ChainedDenoisePassDefaults::new(2, "euler", "normal"),
            |pass_idx, _, _| match pass_idx {
                0 => Ok(vec![1.0, 0.75, 0.5]), // non-terminal -> pass 1 wants PreviousEvaluation (0 evals)
                1 => Ok(vec![0.6, 0.4, 0.2]), // non-terminal -> pass 2 wants EndpointEvaluation (1 eval)
                _ => Ok(vec![0.4, 0.2, 0.0]), // terminal (0 evals)
            },
        )
        .unwrap();
        let three_runner = ChainedPassRunnerPlan::compile_from_resolved(&three_resolved).unwrap();
        assert_eq!(
            three_runner.passes[0].exit_estimate_source,
            Some(EstimateSource::PreviousEvaluation)
        );
        assert_eq!(
            three_runner.passes[1].exit_estimate_source,
            Some(EstimateSource::EndpointEvaluation)
        );
        assert_eq!(three_runner.passes[2].exit_estimate_source, None);
        let (_, three_rep) = run_candle_chained_denoise_plan(
            &three_runner,
            &ms,
            init.clone(),
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            |_pass, x, _s| Ok(x.affine(0.2, 0.0)?),
        )
        .unwrap();
        assert_eq!(three_rep.passes[0].boundary_evaluations, 0);
        assert_eq!(three_rep.passes[1].boundary_evaluations, 1);
        assert_eq!(three_rep.passes[2].boundary_evaluations, 0);
        assert_eq!(three_rep.total_boundary_evaluations, 1);

        // 3. Finding 6: active_pass_guidance_operator() dispatches through combine_pass_guidance
        //    (and CandleLayerBackend::cfg_combine when feature="backend" is enabled)!
        let op_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry {
                steps: Some(1),
                denoise: Some(1.0),
                guidance_operator: Some(GuidanceOperator::PlainCfg),
                ..Default::default()
            },
            ChainedDenoisePassEntry {
                steps: Some(1),
                denoise: Some(0.5),
                guidance_operator: Some(GuidanceOperator::CfgRescale),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                ..Default::default()
            },
        ]);
        let op_resolved = resolve_chained_denoise_plan(
            "guidance_dispatch",
            &op_spec,
            88,
            0,
            None,
            None,
            None,
            Some(4.0),
            &ChainedDenoisePassDefaults::new(1, "euler", "normal"),
            |_, _, n| Ok((0..=n).map(|i| 1.0 - (i as f32) / (n as f32)).collect()),
        )
        .unwrap();
        let op_runner = ChainedPassRunnerPlan::compile_from_resolved(&op_resolved).unwrap();
        let mut combined_per_pass: Vec<(usize, Vec<f32>)> = Vec::new();
        let cond_ref =
            Tensor::from_vec(vec![1.0f32, 2.0, -1.0, 0.5], (1, 1, 4), &Device::Cpu).unwrap();
        let uncond_ref =
            Tensor::from_vec(vec![0.2f32, -0.5, 0.3, 0.1], (1, 1, 4), &Device::Cpu).unwrap();
        let _ = run_candle_chained_denoise_plan(
            &op_runner,
            &ms,
            Tensor::ones((1, 1, 4), DType::F32, &Device::Cpu).unwrap(),
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            |pass, _x, _s| {
                let c = combine_pass_guidance(
                    active_pass_guidance_operator(),
                    GuidanceOperator::PlainCfg,
                    &cond_ref,
                    Some(&uncond_ref),
                    GuidanceCombineParams::new(4.0, cond_ref.dims()),
                )?;
                #[cfg(feature = "backend")]
                {
                    use gen_backend::TensorBackend;
                    let via_backend = crate::backend::CandleLayerBackend.cfg_combine(
                        &cond_ref,
                        &uncond_ref,
                        4.0,
                    )?;
                    assert_eq!(vec1(&c), vec1(&via_backend));
                }
                combined_per_pass.push((pass.pass_index, vec1(&c)));
                Ok(c)
            },
        )
        .unwrap();
        assert_eq!(combined_per_pass.len(), 2);
        assert!(
            max_abs_diff_slices(&combined_per_pass[0].1, &combined_per_pass[1].1) > 1e-2,
            "shared combiner must dispatch PlainCfg vs CfgRescale per pass"
        );
        // Thread-local operator restored to None after run!
        assert_eq!(active_pass_guidance_operator(), None);

        // 4. Finding 8: stochastic_draw_index is 0 for deterministic heun, > 0 for euler_ancestral,
        //    and non-default geometry (pixel_stride=32 => patch_size=2, vae_spatial_scale=16) propagates.
        let stoch_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry {
                steps: Some(3),
                sampler: Some("heun".into()),
                ..Default::default()
            },
            ChainedDenoisePassEntry {
                steps: Some(3),
                sampler: Some("euler_ancestral".into()),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                ..Default::default()
            },
        ]);
        let stoch_resolved = resolve_chained_denoise_plan(
            "draw_index_test",
            &stoch_spec,
            99,
            0,
            None,
            None,
            None,
            None,
            &ChainedDenoisePassDefaults::new(3, "euler", "normal"),
            |_, _, n| Ok((0..=n).map(|i| 1.0 - (i as f32) / (n as f32)).collect()),
        )
        .unwrap();
        let stoch_runner = ChainedPassRunnerPlan::compile_from_resolved(&stoch_resolved).unwrap();
        let (_, stoch_rep) = run_candle_chained_denoise_plan(
            &stoch_runner,
            &ms,
            init,
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            |_pass, x, _s| Ok(x.affine(0.1, 0.0)?),
        )
        .unwrap();
        assert_eq!(stoch_rep.passes[0].stochastic_draw_index_after_pass, 0);
        // euler_ancestral has 2 non-terminal steps (steps 0 and 1; step 2 ends at sigma=0 -> no noise).
        assert_eq!(stoch_rep.passes[1].stochastic_draw_index_after_pass, 2);

        // Non-default packed geometry (pixel_stride=32, vae_spatial_scale=16, patch_size=2):
        // 128x128 image -> 8x8 latent -> 4x4=16 tokens, 2x spatial resample -> 64 tokens.
        let packed_32 = Tensor::ones((1, 16, 16), DType::F32, &Device::Cpu).unwrap();
        let resampled_32 = resample_candle_latent_bilinear_with_geometry(
            &packed_32,
            Some((128, 128)),
            (2, 2),
            1,
            2,
            16,
        )
        .unwrap();
        assert_eq!(resampled_32.dims(), &[1, 64, 16]);
    }

    /// Regression coverage for all 6 PR #1577 Round 1 review findings on the shipping `RenderRun`
    /// chained-denoise path (`SW-7051`):
    /// 1. Omitted pass `scheduler` inherits request scheduler & flow shift (not hardcoded `"normal"`).
    /// 2. Pass-local `guidance` forwards via `active_chained_pass_guidance` / `CandleLayerBackend::cfg_combine`,
    ///    and fails closed when a predictor closure ignores a pass guidance override.
    /// 3. Non-empty per-pass `adapters` fail closed before pass 0 on the generic `RenderRun` path
    ///    (zero evals), while explicit `CandleChainedPassCallbacks` apply them.
    /// 4. Spatial/temporal geometry-changing `LatentResample` fails closed before pass 0 (zero evals)
    ///    on the fixed-geometry `RenderRun` path (e.g. `krea_2_raw`), while identity `(1, 1)` succeeds.
    /// 5. Preview hooks emit monotone job-wide outer-step frames across all passes with multi-eval dedup.
    /// 6. Pass 0 `denoise < 1.0` aligns starting latent to pass 0's compiled entry sigma without
    ///    double-scaling when `RenderRun::effective_chained_start_sigma` is used, and fails closed
    ///    for reference-conditioned renders that skip it.
    #[test]
    fn sw7051_pr1577_review_round1_shipping_path_regressions() {
        use crate::testkit::max_abs_diff_slices;
        use candle_core::DType;
        use gen_core::sampling::{
            schedule_sigmas, DiscreteModelSampling, FlowModelSampling, ModelSampling, Scheduler,
        };
        use gen_core::{
            ChainedDenoisePassEntry, ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode,
            GenerationRequest, Image, ModelDescriptor, PhaseAdapter, PreviewFrame, PreviewSink,
            RenderPlan, RenderRun,
        };
        use std::sync::{Arc, Mutex};
        let to_vec = |x: &Tensor| -> Vec<f32> { x.flatten_all().unwrap().to_vec1().unwrap() };

        let make_desc = |id: &'static str| ModelDescriptor {
            id,
            family: "probe",
            backend: "candle",
            modality: gen_core::Modality::Image,
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
            capabilities: gen_core::Capabilities {
                max_count: 1,
                ..Default::default()
            },
        };
        let flow_sampling = FlowModelSampling::new(TimestepConvention::Sigma);
        let cancel = CancelFlag::new();

        // --- Finding #4 (4809238737): Inherit request scheduler & shift when pass omits scheduler ---
        {
            let desc = make_desc("sw7051_sched_inherit");
            let spec = ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry {
                    steps: Some(4),
                    denoise: Some(1.0),
                    ..Default::default()
                },
                ChainedDenoisePassEntry {
                    steps: Some(3),
                    denoise: Some(0.5),
                    transition: Some(ChainedDenoiseTransitionMode::Renoise),
                    ..Default::default()
                },
            ]);
            let mut req = GenerationRequest {
                width: 64,
                height: 64,
                steps: Some(4),
                sampler: Some("euler".into()),
                scheduler: Some("karras".into()),
                guidance: Some(4.0),
                seed: Some(101),
                ..Default::default()
            };
            req.features.chained_denoise_passes = Some(spec.clone());
            let karras_4 = schedule_sigmas(Scheduler::Karras, &flow_sampling, 4);
            let karras_6 = schedule_sigmas(Scheduler::Karras, &flow_sampling, 6);
            let normal_4 = schedule_sigmas(Scheduler::Normal, &flow_sampling, 4);
            assert!(
                max_abs_diff_slices(&karras_4, &normal_4) > 1e-2,
                "karras and normal schedules must differ"
            );
            let plan = RenderPlan::base_image(
                &desc,
                &req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 4,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: karras_4.clone(),
                    executed_steps: 4,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let compiled = compile_candle_chained_plan_from_render_plan(
                &plan,
                &spec,
                Some("euler"),
                &flow_sampling,
                &karras_4,
                101,
            )
            .unwrap();
            assert_eq!(compiled.passes[0].scheduler, "karras");
            assert_eq!(compiled.passes[1].scheduler, "karras");
            assert_eq!(compiled.passes[0].schedule.sigmas(), karras_4.as_slice());
            assert_eq!(
                compiled.passes[1].schedule.sigmas(),
                gen_core::terminal_pass_segment(&karras_6, 3)
            );

            // Also verify shifted flow schedule is preserved when pass omits scheduler.
            let mut shift_req = GenerationRequest {
                width: 64,
                height: 64,
                steps: Some(4),
                sampler: Some("euler".into()),
                scheduler: None,
                scheduler_shift: Some(3.0),
                guidance: Some(4.0),
                seed: Some(102),
                ..Default::default()
            };
            shift_req.features.chained_denoise_passes = Some(spec.clone());
            let shifted_sampling =
                FlowModelSampling::with_shift(TimestepConvention::Sigma, 3.0_f32.ln());
            let shifted_4 = schedule_sigmas(Scheduler::Normal, &shifted_sampling, 4);
            assert!(
                max_abs_diff_slices(&shifted_4, &normal_4) > 1e-2,
                "shifted flow schedule must differ from unshifted normal"
            );
            let shift_plan = RenderPlan::base_image(
                &desc,
                &shift_req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 4,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: shifted_4.clone(),
                    executed_steps: 4,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let shift_compiled = compile_candle_chained_plan_from_render_plan(
                &shift_plan,
                &spec,
                Some("euler"),
                &flow_sampling,
                &shifted_4,
                102,
            )
            .unwrap();
            assert_eq!(
                shift_compiled.passes[0].schedule.sigmas(),
                shifted_4.as_slice()
            );
            // Pass 1 (steps=3, denoise=0.5 -> 6-step schedule) must preserve shifted curvature
            // rather than degrading to unshifted linear normal (where entry sigma is 0.5).
            assert!(
                shift_compiled.passes[1].schedule.entry_sigma() > 0.65,
                "expected shifted pass-1 entry sigma > 0.65, got {}",
                shift_compiled.passes[1].schedule.entry_sigma()
            );
        }

        // --- Finding #5 (4809238741): Pass-local guidance forwarded & fail-closed if ignored ---
        {
            let desc = make_desc("sw7051_guidance_forward");
            let spec = ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry {
                    steps: Some(1),
                    denoise: Some(1.0),
                    guidance: Some(7.0),
                    ..Default::default()
                },
                ChainedDenoisePassEntry {
                    steps: Some(1),
                    denoise: Some(0.5),
                    guidance: Some(2.5),
                    transition: Some(ChainedDenoiseTransitionMode::Renoise),
                    ..Default::default()
                },
            ]);
            let mut req = GenerationRequest {
                width: 64,
                height: 64,
                steps: Some(2),
                sampler: Some("euler".into()),
                guidance: Some(4.0),
                seed: Some(201),
                ..Default::default()
            };
            req.features.chained_denoise_passes = Some(spec);
            let sigmas = vec![1.0, 0.5, 0.0];
            let plan = RenderPlan::base_image(
                &desc,
                &req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 4,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: sigmas.clone(),
                    executed_steps: 2,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let run = RenderRun::with_phase_observer(&plan, &cancel, None);
            run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run.begin_rendering().unwrap();
            let cond =
                Tensor::from_vec(vec![1.0f32, 2.0, -1.0, 0.5], (1, 1, 4), &Device::Cpu).unwrap();
            let uncond =
                Tensor::from_vec(vec![0.2f32, -0.5, 0.3, 0.1], (1, 1, 4), &Device::Cpu).unwrap();
            let mut observed_scales: Vec<f32> = Vec::new();
            let mut observed_outputs: Vec<Vec<f32>> = Vec::new();
            let spans = plan.denoise_spans();
            let _ = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &flow_sampling,
                &sigmas,
                &spans,
                Some(&run),
                false,
                Tensor::ones((1, 1, 4), DType::F32, &Device::Cpu).unwrap(),
                201,
                &cancel,
                &mut |_| {},
                None,
                |_x, _t| {
                    let g = resolve_active_chained_pass_guidance(4.0);
                    observed_scales.push(g);
                    #[cfg(feature = "backend")]
                    let combined = {
                        use gen_backend::TensorBackend;
                        crate::backend::CandleLayerBackend.cfg_combine(&cond, &uncond, 4.0)?
                    };
                    #[cfg(not(feature = "backend"))]
                    let combined = gen_core::guidance::cfg(&CandleLatentOps, &cond, &uncond, g)
                        .map_err(CandleError::from)?;
                    observed_outputs.push(to_vec(&combined));
                    Ok(combined)
                },
                None,
            )
            .unwrap();
            assert_eq!(observed_scales, vec![7.0, 2.5]);
            assert!(
                max_abs_diff_slices(&observed_outputs[0], &observed_outputs[1]) > 1.0,
                "pass 0 (g=7.0) and pass 1 (g=2.5) must produce distinct CFG outputs"
            );
            assert_eq!(active_chained_pass_guidance(), None);

            // Predictor that ignores active_chained_pass_guidance must fail closed.
            let run_ignored = RenderRun::with_phase_observer(&plan, &cancel, None);
            run_ignored.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run_ignored.begin_rendering().unwrap();
            let err = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &flow_sampling,
                &sigmas,
                &spans,
                Some(&run_ignored),
                false,
                Tensor::ones((1, 1, 4), DType::F32, &Device::Cpu).unwrap(),
                201,
                &cancel,
                &mut |_| {},
                None,
                |x, _t| Ok(x.clone()),
                None,
            )
            .expect_err("predictor ignoring pass-local guidance override must fail closed");
            assert!(
                err.to_string()
                    .contains("did not consume per-pass guidance"),
                "unexpected error: {err}"
            );
        }

        // --- Finding #6 (4809238746): Per-pass adapters fail closed without provider hook ---
        {
            let desc = make_desc("sw7051_adapter_guard");
            let spec = ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(2, 1.0),
                ChainedDenoisePassEntry {
                    steps: Some(2),
                    denoise: Some(0.5),
                    transition: Some(ChainedDenoiseTransitionMode::Renoise),
                    adapters: vec![PhaseAdapter {
                        adapter: 0,
                        weight: Some(0.5),
                    }],
                    ..Default::default()
                },
            ]);
            let mut req = GenerationRequest {
                width: 64,
                height: 64,
                steps: Some(2),
                sampler: Some("euler".into()),
                guidance: Some(4.0),
                seed: Some(301),
                ..Default::default()
            };
            req.features.chained_denoise_passes = Some(spec);
            let sigmas = vec![1.0, 0.5, 0.0];
            let plan = RenderPlan::base_image(
                &desc,
                &req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 4,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: sigmas.clone(),
                    executed_steps: 2,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let run = RenderRun::with_phase_observer(&plan, &cancel, None);
            run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run.begin_rendering().unwrap();
            let mut evals = 0usize;
            let err = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &flow_sampling,
                &sigmas,
                &plan.denoise_spans(),
                Some(&run),
                false,
                Tensor::ones((1, 4, 4, 4), DType::F32, &Device::Cpu).unwrap(),
                301,
                &cancel,
                &mut |_| {},
                None,
                |x, _t| {
                    evals += 1;
                    Ok(x.clone())
                },
                None,
            )
            .expect_err("generic RenderRun path must refuse per-pass adapters without hook");
            assert_eq!(evals, 0, "must fail closed BEFORE pass 0 executes");
            assert!(
                err.to_string().contains("adapter override"),
                "unexpected error: {err}"
            );
        }

        // --- Finding #7 (4809238752): Spatial LatentResample fails closed BEFORE pass 0 ---
        {
            let desc = make_desc("krea_2_raw");
            let spec = ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(2, 1.0),
                ChainedDenoisePassEntry {
                    steps: Some(2),
                    denoise: Some(0.5),
                    transition: Some(ChainedDenoiseTransitionMode::LatentResample {
                        spatial_factor: (2, 2),
                        temporal_factor: 1,
                    }),
                    ..Default::default()
                },
            ]);
            let mut req = GenerationRequest {
                width: 64,
                height: 64,
                steps: Some(2),
                sampler: Some("euler".into()),
                guidance: Some(4.0),
                seed: Some(401),
                ..Default::default()
            };
            req.features.chained_denoise_passes = Some(spec);
            let sigmas = vec![1.0, 0.5, 0.0];
            let plan = RenderPlan::base_image(
                &desc,
                &req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 4,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: sigmas.clone(),
                    executed_steps: 2,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let run = RenderRun::with_phase_observer(&plan, &cancel, None);
            run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run.begin_rendering().unwrap();
            let mut evals = 0usize;
            let err = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &flow_sampling,
                &sigmas,
                &plan.denoise_spans(),
                Some(&run),
                false,
                Tensor::ones((1, 4, 4, 4), DType::F32, &Device::Cpu).unwrap(),
                401,
                &cancel,
                &mut |_| {},
                None,
                |x, _t| {
                    evals += 1;
                    Ok(x.clone())
                },
                None,
            )
            .expect_err("geometry-changing LatentResample must fail closed before pass 0");
            assert_eq!(evals, 0, "must fail closed BEFORE pass 0 executes");
            assert!(
                err.to_string().contains("LatentResample"),
                "unexpected error: {err}"
            );

            // Identity spatial_factor=(1,1), temporal_factor=1 preserves geometry and succeeds.
            let id_spec = ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(2, 1.0),
                ChainedDenoisePassEntry {
                    steps: Some(1),
                    denoise: Some(0.5),
                    transition: Some(ChainedDenoiseTransitionMode::LatentResample {
                        spatial_factor: (1, 1),
                        temporal_factor: 1,
                    }),
                    ..Default::default()
                },
            ]);
            let mut id_req = req.clone();
            id_req.features.chained_denoise_passes = Some(id_spec);
            let id_plan = RenderPlan::base_image(
                &desc,
                &id_req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 4,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: sigmas.clone(),
                    executed_steps: 2,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let id_run = RenderRun::with_phase_observer(&id_plan, &cancel, None);
            id_run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            id_run.begin_rendering().unwrap();
            let _ = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &flow_sampling,
                &sigmas,
                &id_plan.denoise_spans(),
                Some(&id_run),
                false,
                Tensor::ones((1, 4, 4, 4), DType::F32, &Device::Cpu).unwrap(),
                401,
                &cancel,
                &mut |_| {},
                None,
                |x, _t| Ok(x.affine(0.1, 0.0)?),
                None,
            )
            .unwrap();
        }

        // --- Finding #8 (4809238755): Preview hook emits across all passes with monotone job steps ---
        {
            let desc = make_desc("sw7051_preview_forward");
            let spec = ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry {
                    steps: Some(2),
                    sampler: Some("heun".into()), // multi-eval solver to verify dedup
                    denoise: Some(1.0),
                    ..Default::default()
                },
                ChainedDenoisePassEntry {
                    steps: Some(2),
                    sampler: Some("euler".into()),
                    denoise: Some(0.5),
                    transition: Some(ChainedDenoiseTransitionMode::Renoise),
                    ..Default::default()
                },
            ]);
            let mut req = GenerationRequest {
                width: 64,
                height: 64,
                steps: Some(2),
                sampler: Some("euler".into()),
                guidance: Some(4.0),
                seed: Some(501),
                ..Default::default()
            };
            req.features.chained_denoise_passes = Some(spec);
            let sigmas = vec![1.0, 0.5, 0.0];
            let plan = RenderPlan::base_image(
                &desc,
                &req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 4,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: sigmas.clone(),
                    executed_steps: 2,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let frames: Arc<Mutex<Vec<(u32, u32)>>> = Arc::new(Mutex::new(Vec::new()));
            let frames_cb = Arc::clone(&frames);
            let sink = PreviewSink::new(move |frame: PreviewFrame| {
                crate::lock_recover(&frames_cb).push((frame.current, frame.total));
            });
            let seen_sigmas: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
            let seen_sigmas_cb = Arc::clone(&seen_sigmas);
            let preview_hook = PreviewHook::with_sigma(&sink, move |_latent, sigma| {
                crate::lock_recover(&seen_sigmas_cb).push(sigma.expect("sigma"));
                Ok(Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                })
            });
            let run = RenderRun::with_phase_observer(&plan, &cancel, None);
            run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run.begin_rendering().unwrap();
            let _ = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &flow_sampling,
                &sigmas,
                &plan.denoise_spans(),
                Some(&run),
                false,
                Tensor::ones((1, 4, 4, 4), DType::F32, &Device::Cpu).unwrap(),
                501,
                &cancel,
                &mut |_| {},
                Some(&preview_hook),
                |x, _t| Ok(x.affine(0.1, 0.0)?),
                None,
            )
            .unwrap();
            assert_eq!(
                *crate::lock_recover(&frames),
                vec![(1, 4), (2, 4), (3, 4), (4, 4)],
                "previews must emit once per outer step across both passes with monotone job-wide numbering"
            );
            assert_eq!(crate::lock_recover(&seen_sigmas).len(), 4);
        }

        // --- Finding #9 (4809238758): Pass 0 denoise < 1.0 aligns starting latent to entry sigma ---
        {
            let desc = make_desc("sw7051_pass0_denoise_entry");
            let alpha_sched =
                gen_core::sampling::AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
            let ve_sampling = DiscreteModelSampling::sdxl(&alpha_sched);
            let base_sigmas = schedule_sigmas(Scheduler::Normal, &ve_sampling, 4);
            let spec = ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(0.5),
                ..Default::default()
            }]);
            let mut req = GenerationRequest {
                width: 64,
                height: 64,
                steps: Some(4),
                sampler: Some("euler".into()),
                guidance: Some(4.0),
                seed: Some(601),
                ..Default::default()
            };
            req.features.chained_denoise_passes = Some(spec);
            let plan = RenderPlan::base_image(
                &desc,
                &req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 8,
                    token_width: 8,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: base_sigmas.clone(),
                    executed_steps: 4,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let unit_noise =
                Tensor::from_vec(vec![1.0f32, -0.5, 0.25, 0.75], (1, 1, 4), &Device::Cpu).unwrap();

            // (a) Caller explicitly uses RenderRun::effective_chained_start_sigma -> no double-scale!
            let run_explicit = RenderRun::with_phase_observer(&plan, &cancel, None);
            run_explicit
                .encode(|| Ok::<_, gen_core::Error>(()))
                .unwrap();
            run_explicit.begin_rendering().unwrap();
            let entry_sigma = run_explicit
                .effective_chained_start_sigma(&ve_sampling, &base_sigmas)
                .unwrap();
            assert!(
                entry_sigma < base_sigmas[0] * 0.5,
                "pass 0 denoise=0.5 VE entry sigma {entry_sigma} must be well below request sigma {}",
                base_sigmas[0]
            );
            let mut first_xin_explicit: Option<Vec<f32>> = None;
            let _ = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &ve_sampling,
                &base_sigmas,
                &plan.denoise_spans(),
                Some(&run_explicit),
                false,
                unit_noise.affine(f64::from(entry_sigma), 0.0).unwrap(),
                601,
                &cancel,
                &mut |_| {},
                None,
                |xin, _t| {
                    if first_xin_explicit.is_none() {
                        first_xin_explicit = Some(to_vec(xin));
                    }
                    Ok(xin.zeros_like()?)
                },
                None,
            )
            .unwrap();

            // (b) Caller passes raw `unit_noise * base_sigmas[0]` without calling helper -> rescaled to match (a)!
            let run_auto = RenderRun::with_phase_observer(&plan, &cancel, None);
            run_auto.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run_auto.begin_rendering().unwrap();
            let mut first_xin_auto: Option<Vec<f32>> = None;
            let _ = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &ve_sampling,
                &base_sigmas,
                &plan.denoise_spans(),
                Some(&run_auto),
                false,
                unit_noise.affine(f64::from(base_sigmas[0]), 0.0).unwrap(),
                601,
                &cancel,
                &mut |_| {},
                None,
                |xin, _t| {
                    if first_xin_auto.is_none() {
                        first_xin_auto = Some(to_vec(xin));
                    }
                    Ok(xin.zeros_like()?)
                },
                None,
            )
            .unwrap();

            let expected_c_in = ve_sampling.input_scale(entry_sigma);
            let expected_xin: Vec<f32> = [1.0f32, -0.5, 0.25, 0.75]
                .iter()
                .map(|&v| v * entry_sigma * expected_c_in)
                .collect();
            assert!(
                max_abs_diff_slices(first_xin_explicit.as_ref().unwrap(), &expected_xin) < 1e-5
            );
            assert!(max_abs_diff_slices(first_xin_auto.as_ref().unwrap(), &expected_xin) < 1e-5);

            // (c) Reference-conditioned (img2img) render that skips effective_chained_start_sigma fails closed.
            let mut img2img_req = req.clone();
            img2img_req.source_image = Some(Image {
                width: 64,
                height: 64,
                pixels: vec![128u8; 64 * 64 * 3],
            });
            img2img_req.strength = Some(0.8);
            let img2img_plan = RenderPlan::base_image(
                &desc,
                &img2img_req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 8,
                    token_width: 8,
                    sampler: "euler",
                    guidance: 4.0,
                    sigmas: base_sigmas.clone(),
                    executed_steps: 4,
                    capture_sigma: 0.0,
                },
            )
            .unwrap();
            let run_ref_err = RenderRun::with_phase_observer(&img2img_plan, &cancel, None);
            run_ref_err.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run_ref_err.begin_rendering().unwrap();
            let err = run_curated_sampler_with_phase_transition_spans(
                Some("euler"),
                &ve_sampling,
                &base_sigmas,
                &img2img_plan.denoise_spans(),
                Some(&run_ref_err),
                false,
                unit_noise.clone(),
                601,
                &cancel,
                &mut |_| {},
                None,
                |xin, _t| Ok(xin.zeros_like()?),
                None,
            )
            .expect_err("img2img skipping effective_chained_start_sigma must fail closed");
            assert!(
                err.to_string().contains("effective_chained_start_sigma"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn continue_with_reset_across_discontinuous_zero_to_one_fails_closed() {
        let mut caps = gen_core::Capabilities {
            min_size: 64,
            max_size: 1024,
            max_count: 1,
            supports_guidance: true,
            samplers: vec!["euler"],
            schedulers: vec!["normal"],
            ..Default::default()
        };
        caps.supported_guidance_methods = vec!["cfg"];
        let desc = gen_core::ModelDescriptor {
            id: "test_continue_reset",
            family: "test",
            backend: "candle",
            modality: gen_core::Modality::Image,
            capabilities: caps,
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
        };
        let req = gen_core::GenerationRequest {
            prompt: "continue reset discontinuity".into(),
            width: 64,
            height: 64,
            steps: Some(4),
            seed: Some(71),
            sampler: Some("euler".into()),
            guidance: Some(4.0),
            features: gen_core::FeatureParams {
                chained_denoise_passes: Some(gen_core::ChainedDenoisePassesSpec::new(vec![
                    gen_core::ChainedDenoisePassEntry {
                        steps: Some(2),
                        denoise: Some(1.0),
                        transition: Some(gen_core::ChainedDenoiseTransitionMode::Start),
                        history: Some(gen_core::ChainedDenoiseHistoryPolicy::Reset),
                        ..Default::default()
                    },
                    gen_core::ChainedDenoisePassEntry {
                        steps: Some(2),
                        denoise: Some(1.0),
                        transition: Some(gen_core::ChainedDenoiseTransitionMode::Continue),
                        history: Some(gen_core::ChainedDenoiseHistoryPolicy::Reset),
                        ..Default::default()
                    },
                ])),
                ..Default::default()
            },
            ..Default::default()
        };
        let base_sigmas = vec![1.0_f32, 0.75, 0.5, 0.25, 0.0];
        let plan = gen_core::RenderPlan::base_image(
            &desc,
            &req,
            gen_core::render::PackedImagePass {
                pixel_stride: 8,
                token_width: 8,
                sampler: "euler",
                guidance: 4.0,
                sigmas: base_sigmas.clone(),
                executed_steps: 4,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let cancel = gen_core::CancelFlag::new();
        let run = gen_core::RenderRun::with_phase_observer(&plan, &cancel, None);
        run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        run.begin_rendering().unwrap();

        let flow = gen_core::sampling::FlowModelSampling::new(
            gen_core::sampling::TimestepConvention::Sigma,
        );
        let lat = Tensor::ones((1, 4, 4, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
        let mut evals = 0usize;
        let err = run_curated_sampler_with_phase_transition_spans(
            Some("euler"),
            &flow,
            &base_sigmas,
            &plan.denoise_spans(),
            Some(&run),
            false,
            lat,
            71,
            &cancel,
            &mut |_| {},
            None,
            |xin, _t| {
                evals += 1;
                Ok(xin.zeros_like()?)
            },
            None,
        )
        .expect_err("Continue + Reset across 0.0 -> 1.0 boundary must fail closed");
        assert_eq!(evals, 0, "must fail before any model evaluation");
        assert!(
            err.to_string().contains("schedule continuation"),
            "unexpected error: {err}"
        );
    }
}
