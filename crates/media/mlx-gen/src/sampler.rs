//! Swappable diffusion samplers — the engine-agnostic seam behind the few-step acceleration
//! variants (LCM / SDXL-Lightning / Hyper-SD), sc-2769.
//!
//! As of sc-3722 the **policy** (schedules + per-step affine coefficients) lives in the
//! backend-neutral [`gen_core::sampling`] crate; this module keeps only the thin **tensor
//! application**. Each sampler type below is a wrapper holding a [`gen_core::sampling::SamplerPolicy`]
//! plus the MLX compute dtype, so the family-crate call sites are unchanged (D5). The neutral
//! coefficients (`a_x`/`a_out`/`a_noise`/`c_in`) are applied by one shared `apply_step`; a candle
//! backend implements the same ~5 lines against the same policies.
//!
//! A [`DiffusionSampler`] owns a model's **denoise schedule**: the per-step conditioning timestep,
//! the model-input scaling, the initial-noise scaling, and the per-step update. The generic denoise
//! loop drives `&dyn DiffusionSampler` so a model can swap samplers per request without the loop
//! knowing which one is running. Each model family supplies its own impls:
//! - SDXL's production default is the crate-local ancestral Euler sampler (`mlx-gen-sdxl`), which
//!   folds the input scaling into its step → [`DiffusionSampler::scale_model_input`] is identity.
//! - The acceleration samplers here are faithful ports of the **diffusers** schedulers each method
//!   is trained against (`LCMScheduler`, `EulerDiscreteScheduler(timestep_spacing="trailing")`,
//!   `TCDScheduler`); their schedule math (the DDPM `alphas_cumprod` world) is the policy layer.
//!
//! FLUX-MLX and Qwen-MLX acceleration both drive the shared [`FlowMatchSampler`] (the rectified-flow
//! world, sc-2908 / sc-2909); the Qwen-specific Lightning sigma schedule is built in
//! `mlx-gen-qwen-image` and wrapped in this same sampler (deduped in sc-2950).

use mlx_rs::ops::{add, divide, gt, maximum, minimum, multiply, sqrt, subtract, sum_axes, which};
use mlx_rs::{random, Array, Dtype};

use gen_core::guidance::GuidanceOps;
use gen_core::sampling::{
    LatentOps, LcmPolicy, LightningPolicy, SamplerPolicy, StepCoeffs, StepDtype, TcdPolicy,
    TimestepConvention,
};

use crate::array::scalar;
use crate::{CancelFlag, Progress, Result};

/// The DDPM `alphas_cumprod` noise schedule, re-exported from gen-core at the historical
/// `mlx_gen::sampler::AlphaSchedule` path (SDXL/Kolors build it for the acceleration samplers and
/// training).
pub use gen_core::sampling::{AlphaSchedule, FlowMatchPolicy};

/// A swappable denoise schedule. The generic loop calls, per step `i`:
/// `x_in = scale_model_input(latents, i)` → `eps = model(x_in, timestep(i))` → (CFG) →
/// `latents = step(eps, latents, i)`. The starting latents are `scale_initial_noise(unit_noise)`.
pub trait DiffusionSampler {
    /// Number of denoise iterations (loop count).
    fn num_steps(&self) -> usize;

    /// The conditioning timestep fed to the model at step `i` (the value the U-Net embeds).
    fn timestep(&self, i: usize) -> f32;

    /// Actual scalar state consumed by this instantiated sampler, including truncated terminal
    /// nodes. The encoding is provider-versioned; absent facts must not be inferred from a request.
    fn execution_schedule(&self) -> Option<(&'static str, Vec<f32>)> {
        None
    }

    /// Scale the latents into the model's expected input space at step `i`. The default is identity
    /// (samplers that fold the scaling into [`Self::step`], e.g. the ancestral Euler sampler, and
    /// the flow-match sampler whose `c_in = 1`); diffusers' Euler divides by `√(σ²+1)`.
    fn scale_model_input(&self, x: &Array, _i: usize) -> Result<Array> {
        Ok(x.clone())
    }

    /// Scale unit-normal noise into the sampler's starting latent space (the txt2img prior).
    fn scale_initial_noise(&self, noise: &Array) -> Result<Array>;

    /// One denoise step: latents at step `i` → latents at step `i+1`, given the (already
    /// CFG-combined) model output. `x` is the **un-scaled** latents (NOT the
    /// [`Self::scale_model_input`] output), matching diffusers' `step(model_output, t, sample)`.
    fn step(&self, model_output: &Array, x: &Array, i: usize) -> Result<Array>;
}

/// Numeric encoding v1: initial scale, update dtype (0=f32, 1=latents), input dtype code
/// (0=no input cast), followed by (timestep,c_in,a_x,a_out,a_noise) per step.
fn execution_policy_coefficients(
    policy: &impl SamplerPolicy,
    model_dtype: Option<Dtype>,
) -> Vec<f32> {
    let mut values = vec![
        policy.init_noise_scale(),
        match policy.step_dtype() {
            StepDtype::F32 => 0.0,
            StepDtype::Latents => 1.0,
        },
        model_dtype.map_or(0, sampling_dtype_code) as f32,
    ];
    for i in 0..policy.num_steps() {
        let step = policy.coeffs(i);
        values.extend([step.timestep, step.c_in, step.a_x, step.a_out, step.a_noise]);
    }
    values
}

// =================================================================================================
// Shared tensor application — the only numeric code that stays per-backend (the policy is neutral).
// =================================================================================================

/// Seed-derived per-step noise source (D6). Stochastic samplers (LCM re-noise, TCD `η>0`) draw their
/// between-step noise from a subkey split off the request seed by step index, so the trajectory is
/// deterministic for a given seed regardless of the global RNG draw order (the previous unseeded
/// `random::normal(…, None)` was order-dependent). **Same-backend determinism only** — cross-backend
/// bitwise equality is explicitly NOT a goal (RNG algorithms differ).
pub struct StepRng {
    seed: u64,
}

impl StepRng {
    /// A step-RNG keyed off the request seed. Deterministic samplers pass any value (the byte-parity
    /// branch never draws), so wrappers without a request seed use `StepRng::new(0)`.
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    /// Unit-normal noise for step `step`, drawn from a distinct subkey. The multiplier de-correlates
    /// consecutive steps; the `+1` keeps step 0 off the raw seed used for the init-noise prior.
    fn normal(&self, shape: &[i32], step: usize) -> Result<Array> {
        self.normal_reported(shape, step, "curated_solver_step_normal")
    }

    fn normal_reported(&self, shape: &[i32], step: usize, purpose: &str) -> Result<Array> {
        let sub = self
            .seed
            .wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(step as u64 + 1));
        let key = random::key(sub)?;
        crate::video_execution::draw_current(purpose, sub);
        Ok(random::normal::<f32>(shape, None, None, Some(&key))?)
    }
}

/// DDPM model-input scaling: `cast(c_in · x, model_dtype)`. `c_in = 1` (LCM/TCD) skips the multiply
/// to stay byte-identical to the original `x.as_dtype(model_dtype)`.
fn scale_input(c_in: f32, model_dtype: Dtype, x: &Array) -> Result<Array> {
    let scaled = if c_in == 1.0 {
        x.clone()
    } else {
        multiply(x, scalar(c_in))?
    };
    Ok(scaled.as_dtype(model_dtype)?)
}

/// Scale unit-normal noise by `init_noise_scale` (the txt2img prior). `scale = 1` (LCM/TCD/flow-match)
/// is the identity cast to f32; Lightning multiplies by its max sigma.
fn scale_initial(scale: f32, noise: &Array) -> Result<Array> {
    let n = noise.as_dtype(Dtype::Float32)?;
    if scale == 1.0 {
        Ok(n)
    } else {
        Ok(multiply(&n, scalar(scale))?)
    }
}

/// Apply one neutral [`StepCoeffs`] to the latents: `x_next = a_x·x + a_out·out + a_noise·ε`.
///
/// **Byte-parity rule (§3.3):** when `a_x == 1.0 && a_noise == 0.0`, emit exactly `x + out·a_out`
/// (the original `flow_match_euler_step` / Lightning Euler expression), NOT `x·1.0 + …` — the F-009
/// `scheduler_and_sampler_steps_are_identical` test and the FLUX golden images must stay
/// byte-identical. `StepDtype::F32` upcasts both operands (the DDPM samplers, diffusers parity);
/// `StepDtype::Latents` computes in the latents' dtype (flow-match).
fn apply_step(
    c: &StepCoeffs,
    dt: StepDtype,
    x: &Array,
    out: &Array,
    step: usize,
    rng: &StepRng,
) -> Result<Array> {
    let (x, out) = match dt {
        StepDtype::F32 => (x.as_dtype(Dtype::Float32)?, out.as_dtype(Dtype::Float32)?),
        StepDtype::Latents => (x.clone(), out.clone()),
    };
    if c.uses_unity_noiseless_update() {
        return Ok(add(&x, &multiply(&out, scalar(c.a_out))?)?);
    }
    let mut acc = add(
        &multiply(&x, scalar(c.a_x))?,
        &multiply(&out, scalar(c.a_out))?,
    )?;
    if c.has_noise() {
        let noise = rng.normal(acc.shape(), step)?;
        acc = add(&acc, &multiply(&noise, scalar(c.a_noise))?)?;
    }
    Ok(acc)
}

// =================================================================================================
// Unified framework backend (epic 7114 P2, sc-7118): the gen-core `LatentOps` impl over MLX `Array`.
// =================================================================================================

/// The mlx-gen backend impl of [`gen_core::sampling::LatentOps`] — the tensor primitives the unified
/// curated samplers (Euler / Heun / DPM++ 2M·SDE / UniPC / ancestral / LCM / DDIM, sc-7117) are
/// written against. Carries the same byte-parity rules as the legacy `apply_step` so an engine's
/// DEFAULT sampler stays bit-identical after it migrates onto the unified framework (the N1 gate):
/// `scale(x, 1.0)` and `axpy(1.0, x, b, y) = x + y·b` elide the multiply-by-one, and `randn_like`
/// reuses the seed-derived [`StepRng`] subkey so a stochastic sampler is deterministic per request
/// seed regardless of global RNG draw order.
#[derive(Clone, Copy, Debug, Default)]
pub struct MlxLatentOps;

#[path = "flow_sampling.rs"]
pub mod flow_sampling;
#[path = "solver_memory.rs"]
pub mod solver_memory;

/// The canonical factory selection used by actual curated execution and host-only plans.
/// Legacy low-level callers retain their unknown/None fallback; validated provider projections
/// reject unadvertised names before invoking it.
pub fn canonical_solver(
    name: Option<&str>,
    default: gen_core::sampling::Solver,
) -> gen_core::sampling::Solver {
    name.and_then(gen_core::sampling::Solver::from_name)
        .unwrap_or(default)
}

/// Stable scalar diagnostic dtype vocabulary: 1=F16, 2=BF16, 3=F32, 0=other (reported, never
/// interpreted as zero storage). This is not model::DTYPE or a tensor-value read.
pub fn sampling_dtype_code(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::Float16 => 1,
        Dtype::Bfloat16 => 2,
        Dtype::Float32 => 3,
        _ => 0,
    }
}

/// Observe an ACTUAL argument/return/owned binding at the caller's existing boundary. Counts are
/// logical shape bytes, not ready/backing/donation facts; no clone, eval, values or heap retention.
pub fn diagnostic_sampling_tensor(
    provider: &str,
    kind: &str,
    evaluation: u64,
    rows: u64,
    tensor: &Array,
) {
    let shape = tensor.shape();
    let fields = [
        ("schema", 1),
        ("evaluation", evaluation),
        ("rows", rows),
        ("dtype", sampling_dtype_code(tensor.dtype())),
        ("elements", tensor.size() as u64),
        ("logical_bytes", crate::ios_quantum::bytes(tensor)),
        ("rank", shape.len() as u64),
        ("dim0", shape.first().copied().unwrap_or(0) as u64),
        ("dim1", shape.get(1).copied().unwrap_or(0) as u64),
        ("dim2", shape.get(2).copied().unwrap_or(0) as u64),
        ("dim3", shape.get(3).copied().unwrap_or(0) as u64),
        ("dim4", shape.get(4).copied().unwrap_or(0) as u64),
    ];
    crate::ios_quantum::diagnostic_metadata(provider, kind, &fields);
}

/// Lift a raw MLX op error into the backend-neutral [`gen_core::Error`] (the `LatentOps` trait is
/// declared in gen-core, so its methods return `gen_core::Result`). Routes through the existing
/// mlx-gen bridge: `Exception -> mlx_gen::Error -> gen_core::Error`.
#[inline]
fn ge<T>(r: std::result::Result<T, mlx_rs::error::Exception>) -> gen_core::Result<T> {
    r.map_err(|e| crate::Error::from(e).into())
}

/// iOS quantum label of a curated-solver step boundary.
pub const SAMPLER_STEP_QUANTUM: &str = "sampler step";

/// A solver step boundary: the previous step's lazy guidance combine + solver update materialize
/// here. On a physical iOS device it is a guarded quantum priced by
/// [`crate::ios_quantum::sampler_step_bytes`] over the latents being evaluated (checked before
/// the graph is materialized, then synchronized and drained); everywhere else exactly `eval`.
fn step_eval(arrays: &[&Array]) -> crate::Result<()> {
    if crate::ios_quantum::enabled() {
        let elements = arrays.iter().map(|a| a.size() as u64).sum();
        crate::ios_quantum::before(
            SAMPLER_STEP_QUANTUM,
            crate::ios_quantum::sampler_step_bytes(elements),
        )?;
        crate::ios_quantum::finish(SAMPLER_STEP_QUANTUM, arrays)
    } else {
        mlx_rs::transforms::eval(arrays.iter().copied())?;
        Ok(())
    }
}

/// MLX defers a span's final solver update until it is evaluated. Keep that graph in the
/// span's admitted memory scope, including when a following span has a different identity.
fn evaluate_and_end_denoise_phase<T>(
    run: &gen_core::RenderRun<'_, '_>,
    phase: usize,
    output: &T,
    evaluate: impl FnOnce(&T) -> Result<()>,
) -> Result<()> {
    evaluate(output)?;
    run.end_denoise_phase(phase).map_err(crate::Error::from)
}

/// The per-eval cancel + progress preamble shared by every curated-solver driver
/// ([`run_curated_sampler`], [`run_cfgpp_sampler`], [`run_av_curated_sampler`]) — F-068 dedup. Each
/// driver's `denoise` closure calls this at the top of every model eval, then performs its own
/// (heterogeneous: single- vs two-stream) `eval` boundary.
///
/// - Cancellation: returns [`gen_core::Error::Canceled`] so a mid-render cancel surfaces as the typed
///   variant (not stringified), landing within ~1 model eval.
/// - Progress: `current` is the count of schedule nodes already descended past — monotone and robust
///   to the multi-eval solvers (Heun / DPM++ SDE evaluate twice per step; the count stays ≤ `total`),
///   which is why it is a `σ`-scan rather than a step counter. (F-131: this scan is O(sigmas) per eval;
///   left as-is because a step-index shortcut cannot reproduce the correct value at the midpoint σ the
///   2nd-order solvers pass in — behaviour must stay identical.)
#[inline]
fn step_gate(
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    sigmas: &[f32],
    total: u32,
    sigma: f32,
) -> gen_core::Result<()> {
    if cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    let current = (sigmas.iter().filter(|&&s| s > sigma).count() as u32 + 1).min(total);
    crate::step_cache::begin_step(current.saturating_sub(1) as usize, total as usize);
    on_progress(Progress::Step { current, total });
    // The progress callback is also the worker's phase-boundary cancellation seam. Re-check after
    // it returns so a cancel requested at `Step` stops before the next expensive model evaluation
    // and does not leave that denoise graph for request-scope cleanup to reclaim.
    if cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    Ok(())
}

impl LatentOps for MlxLatentOps {
    type Latent = Array;

    fn observe_solver(&self, event: gen_core::sampling::solvers::SolverObservation<'_, Array>) {
        use gen_core::sampling::solvers::{SolverEvaluation, SolverObservationKind};
        let kind = match event.kind {
            SolverObservationKind::Callback(SolverEvaluation::Primary) => "solver_primary",
            SolverObservationKind::Callback(SolverEvaluation::HeunCorrector) => {
                "solver_heun_corrector"
            }
            SolverObservationKind::Callback(SolverEvaluation::SdeMidpoint) => "solver_sde_midpoint",
            SolverObservationKind::Correction => "solver_correction",
            SolverObservationKind::Update => "solver_update",
        };
        let logical = |owner: Option<&Array>| owner.map(crate::ios_quantum::bytes).unwrap_or(0);
        let fields = [
            ("schema", 1),
            ("solver_code", event.solver as u64),
            ("step", event.step as u64),
            ("sigma_bits", event.sigma.to_bits() as u64),
            ("next_sigma_bits", event.next_sigma.to_bits() as u64),
            ("zero_next", u64::from(event.next_sigma == 0.0)),
            ("state_elements", event.current.size() as u64),
            ("state_dtype", sampling_dtype_code(event.current.dtype())),
            (
                "state_logical_bytes",
                crate::ios_quantum::bytes(event.current),
            ),
            ("history_denoised", u64::from(event.history[0].is_some())),
            ("history_derivative", u64::from(event.history[1].is_some())),
            ("history_sample", u64::from(event.history[2].is_some())),
            ("history_denoised_logical_bytes", logical(event.history[0])),
            (
                "history_derivative_logical_bytes",
                logical(event.history[1]),
            ),
            ("history_sample_logical_bytes", logical(event.history[2])),
            ("outer_x_logical_bytes", logical(event.outer[0])),
            ("outer_x0_logical_bytes", logical(event.outer[1])),
            ("outer_d_logical_bytes", logical(event.outer[2])),
            ("update_order", event.correction_order as u64),
            ("scalar_history", u64::from(event.scalar_history)),
            ("cfg_pp", u64::from(event.cfg_pp)),
            ("terminal_alias", u64::from(event.terminal_alias)),
            ("noise", u64::from(event.noise)),
        ];
        crate::ios_quantum::diagnostic_metadata("curated", kind, &fields);
    }

    fn scale(&self, x: &Array, scale: f32) -> gen_core::Result<Array> {
        if scale == 1.0 {
            return Ok(x.clone());
        }
        let s = ge(scalar(scale).as_dtype(x.dtype()))?;
        ge(multiply(x, s))
    }

    fn add(&self, a: &Array, b: &Array) -> gen_core::Result<Array> {
        ge(add(a, b))
    }

    fn sub(&self, a: &Array, b: &Array) -> gen_core::Result<Array> {
        ge(subtract(a, b))
    }

    fn axpy(&self, a: f32, x: &Array, b: f32, y: &Array) -> gen_core::Result<Array> {
        // Byte-parity with apply_step's a_x==1 branch: emit `x + y·b` (multiply-by-one elided), so a
        // migrated engine's default step is bit-identical to the legacy `flow_match_euler_step`.
        let sb = ge(scalar(b).as_dtype(y.dtype()))?;
        let by = ge(multiply(y, sb))?;
        if a == 1.0 {
            return ge(add(x, &by));
        }
        let sa = ge(scalar(a).as_dtype(x.dtype()))?;
        let ax = ge(multiply(x, sa))?;
        ge(add(&ax, &by))
    }

    fn randn_like(&self, x: &Array, seed: u64, step: usize) -> gen_core::Result<Array> {
        // Reuse the legacy per-step subkey derivation (D6) — same trajectory determinism guarantees.
        // `StepRng::normal` already returns `crate::Result`, which `?` lifts into `gen_core::Error`.
        Ok(StepRng::new(seed).normal(x.shape(), step)?)
    }
}

impl gen_core::guidance::NagOps for MlxLatentOps {
    fn nag_shape_matches(&self, x: &Array, shape: &[usize]) -> bool {
        x.shape()
            .iter()
            .map(|&n| n as usize)
            .eq(shape.iter().copied())
    }
    fn float32(&self, x: &Array) -> gen_core::Result<Array> {
        ge(x.as_dtype(Dtype::Float32))
    }
    fn cast_like(&self, x: &Array, like: &Array) -> gen_core::Result<Array> {
        ge(x.as_dtype(like.dtype()))
    }
    fn channel_l1(&self, x: &Array, _: &[usize]) -> gen_core::Result<Array> {
        ge(sum_axes(&ge(x.abs())?, &[-1], true))
    }
}

/// The guidance-axis op extension (epic 7434 P2, sc-7439) over `mlx_rs::Array` — the twin of the
/// [`LatentOps`] impl above, backing the backend-neutral [`gen_core::guidance`] library (cfg /
/// cfg_rescale / full APG) on the MLX backend. These are the exact `mlx_rs::ops` Lens `cfg_rescale`
/// and Bernini APG used (both providers since retired), now behind the shared trait so the math
/// lives once in gen-core.
///
/// The reductions return the **keepdims** tensor (reduced shape, e.g. `[B,seq,1]`), not a physical
/// full-shape broadcast: MLX broadcasts it natively in the library's downstream elementwise ops, so
/// this is the cheaper equivalent of `CpuLatentOps`'s broadcast-back reference. The `shape` argument
/// is therefore unused on MLX (the `Array` carries its own shape); `axes` may be negative
/// (`sum_axes` accepts `[-1]` per-token and `[0,2,3]` per-frame alike). All ops stay lazy — no
/// `eval` boundary is introduced here (the engine's denoise loop owns per-step `eval`).
impl GuidanceOps for MlxLatentOps {
    fn mul(&self, a: &Array, b: &Array) -> gen_core::Result<Array> {
        ge(multiply(a, b))
    }

    fn div(&self, a: &Array, b: &Array) -> gen_core::Result<Array> {
        ge(divide(a, b))
    }

    fn clamp_min(&self, x: &Array, s: f32) -> gen_core::Result<Array> {
        ge(maximum(x, scalar(s)))
    }

    fn clamp_max(&self, x: &Array, s: f32) -> gen_core::Result<Array> {
        ge(minimum(x, scalar(s)))
    }

    fn select_positive(&self, sel: &Array, a: &Array, b: &Array) -> gen_core::Result<Array> {
        let positive = ge(gt(sel, scalar(0.0)))?;
        ge(which(&positive, a, b))
    }

    fn norm_over(&self, x: &Array, _shape: &[usize], axes: &[i32]) -> gen_core::Result<Array> {
        let sq = ge(multiply(x, x))?;
        ge(sqrt(&ge(sum_axes(&sq, axes, true))?))
    }

    fn dot_over(
        &self,
        a: &Array,
        b: &Array,
        _shape: &[usize],
        axes: &[i32],
    ) -> gen_core::Result<Array> {
        let prod = ge(multiply(a, b))?;
        ge(sum_axes(&prod, axes, true))
    }
}

/// Dispatch any [`gen_core::guidance::GuidanceOperator`] over MLX arrays through `gen-core`'s
/// shared combiner (`SW-7047`, `PIPE-8`, `PAT-1`).
pub fn combine_guidance_operator(
    operator: gen_core::guidance::GuidanceOperator,
    cond: &Array,
    uncond: Option<&Array>,
    params: gen_core::guidance::GuidanceCombineParams<'_, Array>,
) -> Result<Array> {
    gen_core::guidance::apply_guidance_operator(&MlxLatentOps, operator, cond, uncond, params)
        .map_err(crate::Error::from)
}

/// Dispatch `ComposedPassPlan::guidance_operator` (falling back to `default_operator` when `None`)
/// over MLX arrays through `gen-core`'s shared combiner (`SW-7047`, `PIPE-8`, `PAT-1`).
pub fn combine_pass_guidance(
    pass_operator: Option<gen_core::guidance::GuidanceOperator>,
    default_operator: gen_core::guidance::GuidanceOperator,
    cond: &Array,
    uncond: Option<&Array>,
    params: gen_core::guidance::GuidanceCombineParams<'_, Array>,
) -> Result<Array> {
    gen_core::guidance::combine_pass_guidance(
        &MlxLatentOps,
        pass_operator,
        default_operator,
        cond,
        uncond,
        params,
    )
    .map_err(crate::Error::from)
}

std::thread_local! {
    static ACTIVE_PASS_GUIDANCE_OPERATOR: std::cell::Cell<
        Option<gen_core::guidance::GuidanceOperator>,
    > = const { std::cell::Cell::new(None) };
    static ACTIVE_CHAINED_PASS_GUIDANCE: std::cell::Cell<Option<f32>> =
        const { std::cell::Cell::new(None) };
    static ACTIVE_CHAINED_PASS_GUIDANCE_CONSUMED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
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

/// The per-run inputs every curated sampling driver shares (sc-27427): which solver, the σ
/// schedule, the noise seed, the cancel flag and the progress sink.
pub struct SamplerRun<'a> {
    /// Canonical curated solver name (`None` / unknown → the driver's documented fallback).
    pub sampler_name: Option<&'a str>,
    /// Descending σ schedule, length `steps + 1`, trailing `0.0`.
    pub sigmas: &'a [f32],
    /// Noise seed for stochastic solvers (the CFG++ solvers are deterministic and ignore it).
    pub seed: u64,
    pub cancel: &'a CancelFlag,
    pub on_progress: &'a mut dyn FnMut(Progress),
}

/// Drive a curated gen-core unified [`gen_core::sampling::Sampler`] over ANY prediction type — the
/// generalized core behind [`run_flow_sampler`] (epic 7114 P3, the per-engine adoption seam).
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
/// - `run`: the shared [`SamplerRun`] inputs. `run.sampler_name` is the canonical curated solver
///   name; unknown / `None` / a non-solver alias falls back to plain Euler (N3 — never hard-fail a
///   generation over a sampling knob). `run.sigmas` is the descending schedule, length
///   `num_steps + 1`, trailing `0.0`; `run.seed` seeds the stochastic solvers.
/// - `ms`: the engine's prediction-type + noise-schedule contract.
/// - `predict(x_in, timestep)`: the engine's model forward returning the RAW (already CFG-combined)
///   output the prediction type expects — velocity for FLOW, ε for EPS, v for V. `x_in` is the
///   `c_in`-scaled latent (`crate::ModelSampling::input_scale`; identity for FLOW) and `timestep` is the
///   conditioning value the model embeds at this σ (`crate::ModelSampling::timestep`).
///
/// Cancellation, the per-step `eval` (so a mid-render cancel lands within ~1 model eval instead of at
/// VAE decode, and peak graph memory stays bounded — the sc-5399 rationale), and progress all route
/// through the `denoise` callback, the sole per-eval hook the callback-form `Sampler` exposes.
pub fn run_curated_sampler(
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    mut predict: impl FnMut(&Array, f32) -> Result<Array>,
) -> Result<Array> {
    run_curated_sampler_with_latent_hook(run, ms, latents, |_, _| {}, &mut predict)
}

/// Tracks the callback phase for curated solvers that evaluate the model twice per outer step.
///
/// Heun evaluates at the next schedule sigma for its corrector, while DPM++ SDE evaluates at an
/// off-schedule midpoint. Neither evaluation is a new denoise step. Keeping this small adapter at
/// the MLX driver seam avoids widening the backend-neutral sampler trait solely for decorative
/// output while still exposing the exact outer-step cadence to providers.
struct CuratedStepObserver {
    solver: gen_core::sampling::Solver,
    step: usize,
    correction_pending: bool,
}

impl CuratedStepObserver {
    fn new(solver: gen_core::sampling::Solver) -> Self {
        Self {
            solver,
            step: 0,
            correction_pending: false,
        }
    }

    fn is_step_start(&mut self, sigmas: &[f32], sigma: f32) -> bool {
        if self.correction_pending {
            self.correction_pending = false;
            return false;
        }

        let step = self.step;
        self.step = self.step.saturating_add(1);
        let evaluates_twice = match self.solver {
            gen_core::sampling::Solver::Heun | gen_core::sampling::Solver::DpmppSde => true,
            gen_core::sampling::Solver::Euler
            | gen_core::sampling::Solver::EulerAncestral
            | gen_core::sampling::Solver::Dpmpp2m
            | gen_core::sampling::Solver::UniPc
            | gen_core::sampling::Solver::Lcm
            | gen_core::sampling::Solver::Ddim
            | gen_core::sampling::Solver::ErSde
            | gen_core::sampling::Solver::Dpmpp2mSde => false,
        };
        let has_correction = evaluates_twice
            && sigma != 0.0
            && sigmas.get(step + 1).is_some_and(|&next| next != 0.0);
        self.correction_pending = has_correction;
        true
    }
}

/// [`run_curated_sampler`] with a best-effort observer of the raw, unscaled latent at the start of
/// each actual solver step. Heun corrector evaluations and DPM++ SDE midpoint evaluations are
/// deliberately suppressed. The legacy wrapper supplies a no-op hook, preserving the exact
/// numerical integration path and output bytes.
pub fn run_curated_sampler_with_latent_hook(
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    on_latent: impl FnMut(&Array, f32),
    predict: impl FnMut(&Array, f32) -> Result<Array>,
) -> Result<Array> {
    let steps = run.sigmas.len().saturating_sub(1);
    let span = 0..steps;
    run_curated_sampler_with_latent_hook_spans(
        run,
        ms,
        latents,
        std::slice::from_ref(&span),
        None,
        on_latent,
        predict,
    )
}

/// Phase-transition callback invoked between consecutive denoise spans (`phase` -> `phase + 1`)
/// at boundary step `boundary_step = span.end` (`SW-6939`: `PIPE-3`, `PIPE-4`, `PIPE-5`, `HOOK-5`).
pub type MlxPhaseTransitionFn<'a> = dyn FnMut(
        usize,
        usize,
        &MlxLatentOps,
        &dyn gen_core::sampling::ModelSampling,
        &Array,
        &mut gen_core::sampling::SolverRunState<MlxLatentOps>,
    ) -> Result<Array>
    + 'a;

/// One request trajectory over precompiled inert phase spans. All spans use the same callback,
/// progress/preview observers and request-owned solver state.
pub fn run_curated_sampler_with_latent_hook_spans(
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    on_latent: impl FnMut(&Array, f32),
    predict: impl FnMut(&Array, f32) -> Result<Array>,
) -> Result<Array> {
    run_curated_sampler_with_phase_transition_spans(
        run,
        ms,
        latents,
        spans,
        phase_scope,
        on_latent,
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
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    mut on_latent: impl FnMut(&Array, f32),
    mut predict: impl FnMut(&Array, f32) -> Result<Array>,
    mut on_phase_boundary: Option<&mut MlxPhaseTransitionFn<'_>>,
) -> Result<Array> {
    use gen_core::sampling::{denoise as gc_denoise, Sampler, Solver, SolverRunState};

    let SamplerRun {
        sampler_name,
        sigmas,
        seed,
        cancel,
        on_progress,
    } = run;

    if let Some(render_run) = phase_scope {
        if let Some(chained_spec) = render_run.plan().chained_denoise_passes() {
            return run_mlx_chained_from_render_run(
                render_run,
                chained_spec,
                sampler_name,
                ms,
                sigmas,
                latents,
                seed,
                cancel,
                on_progress,
                on_latent,
                predict,
            );
        }
    }

    let ops = MlxLatentOps;
    let total = sigmas.len().saturating_sub(1).max(1) as u32;
    // N3: a curated name routes to its solver; an unknown name / non-solver alias falls back to Euler.
    let solver = canonical_solver(sampler_name, Solver::Euler);
    let sampler: Box<dyn Sampler<MlxLatentOps>> = solver.boxed();
    let mut state = SolverRunState::new(solver, sigmas);
    if let Some(run) = phase_scope {
        if let Some(low_res_plan) = run.plan().low_res_start() {
            state
                .configure_low_res_start(low_res_plan)
                .map_err(crate::Error::from)?;
        }
    }
    let mut step_observer = CuratedStepObserver::new(solver);
    let mut evaluations = 0u64;

    let mut out = latents;
    crate::step_cache::reset_cache();
    for (phase, span) in spans.iter().enumerate() {
        if let Some(run) = phase_scope {
            run.begin_denoise_phase(phase).map_err(crate::Error::from)?;
        }
        {
            let mut denoise_fn = |x: &Array, sigma: f32| -> gen_core::Result<Array> {
                step_gate(cancel, on_progress, sigmas, total, sigma)?;
                // Per-eval compute boundary: force the prior step's lazy graph now (MLX is lazy, so without
                // this the whole denoise is one un-cancellable graph that only runs at VAE decode). Output-
                // neutral. The multistep solvers reuse the previous denoised estimate, but the latent handed
                // back here is always the fresh node to integrate from, so evaluating it is safe.
                step_eval(&[x]).map_err(gen_core::Error::from)?;
                crate::ios_quantum::diagnostic_metadata(
                    "curated",
                    "callback_evaluated",
                    &[
                        ("schema", 1),
                        ("completed_predict_evaluations", evaluations),
                        ("sigma_bits", sigma.to_bits() as u64),
                        ("state_dtype", sampling_dtype_code(x.dtype())),
                        ("state_logical_bytes", crate::ios_quantum::bytes(x)),
                        ("quantum_barrier", u64::from(crate::ios_quantum::enabled())),
                    ],
                );
                if step_observer.is_step_start(sigmas, sigma) {
                    on_latent(x, sigma);
                }
                gc_denoise(&ops, ms, x, sigma, |xin, t| {
                    evaluations += 1;
                    crate::ios_quantum::diagnostic_metadata(
                        "curated",
                        "predict_argument",
                        &[
                            ("schema", 1),
                            ("evaluation", evaluations),
                            ("timestep_bits", t.to_bits() as u64),
                            ("input_dtype", sampling_dtype_code(xin.dtype())),
                            ("input_elements", xin.size() as u64),
                        ],
                    );
                    let prediction = predict(xin, t).map_err(gen_core::Error::from)?;
                    crate::ios_quantum::diagnostic_metadata(
                        "curated",
                        "predict_return",
                        &[
                            ("schema", 1),
                            ("evaluation", evaluations),
                            ("output_dtype", sampling_dtype_code(prediction.dtype())),
                            ("output_elements", prediction.size() as u64),
                        ],
                    );
                    Ok(prediction)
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
                .map_err(crate::Error::from)?;
        }
        if let Some(run) = phase_scope {
            evaluate_and_end_denoise_phase(run, phase, &out, |out| step_eval(&[out]))?;
        }
        if phase + 1 < spans.len() {
            if let Some(transition) = on_phase_boundary.as_deref_mut() {
                out = transition(phase, span.end, &ops, ms, &out, &mut state)?;
            } else if let Some(run) = phase_scope {
                if let Some(low_res_plan) = run.plan().low_res_start().copied() {
                    if span.end == low_res_plan.k {
                        if cancel.is_cancelled() {
                            return Err(crate::Error::Canceled);
                        }
                        let sigma_k = sigmas[span.end];
                        let boundary_state = match low_res_plan.estimate_source {
                            gen_core::EstimateSource::EndpointEvaluation => {
                                let x0_low = gc_denoise(&ops, ms, &out, sigma_k, |xin, t| {
                                    predict(xin, t).map_err(gen_core::Error::from)
                                })
                                .map_err(crate::Error::from)?;
                                gen_core::BoundaryState::CleanEstimate {
                                    latent: x0_low,
                                    source: gen_core::EstimateSource::EndpointEvaluation,
                                }
                            }
                            gen_core::EstimateSource::PreviousEvaluation => {
                                let captured = state
                                    .take_captured_primary_estimate(span.end - 1)
                                    .map_err(crate::Error::from)?;
                                gen_core::BoundaryState::CleanEstimate {
                                    latent: captured.latent,
                                    source: gen_core::EstimateSource::PreviousEvaluation,
                                }
                            }
                        };
                        let (x0_low, source) = boundary_state
                            .into_clean_estimate()
                            .map_err(crate::Error::from)?;
                        let target_dtype = x0_low.dtype();
                        let x0_f32 = crate::array::contiguous(&x0_low.as_dtype(Dtype::Float32)?)?;
                        step_eval(&[&x0_f32])?;
                        let low_slice = x0_f32.as_slice::<f32>();
                        let base_seed = run.plan().base_seed();
                        let output_index = seed.wrapping_sub(base_seed) as u32;
                        let pass_index = run.plan().pass_index();
                        let transitioned = match x0_low.shape() {
                            &[b_sz, _low_tokens, packed_channels] => {
                                let patch_size = 2usize;
                                let vae_spatial_scale = 8usize;
                                let channels =
                                    (packed_channels as usize) / (patch_size * patch_size);
                                let repacked = gen_core::transition_packed_clean_estimate_f32(
                                    gen_core::BoundaryState::CleanEstimate {
                                        latent: low_slice,
                                        source,
                                    },
                                    b_sz as usize,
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
                                .map_err(crate::Error::from)?;
                                let full_tokens = (((low_res_plan.full_height as usize)
                                    / (vae_spatial_scale * patch_size))
                                    * ((low_res_plan.full_width as usize)
                                        / (vae_spatial_scale * patch_size)))
                                    as i32;
                                Array::from_slice(&repacked, &[b_sz, full_tokens, packed_channels])
                            }
                            &[b_sz, channels, low_h, _low_w] => {
                                let vae_spatial_scale = ((low_res_plan.low_height as usize)
                                    / (low_h.max(1) as usize))
                                    .max(1);
                                let noised = gen_core::transition_clean_estimate_f32(
                                    gen_core::BoundaryState::CleanEstimate {
                                        latent: low_slice,
                                        source,
                                    },
                                    b_sz as usize,
                                    channels as usize,
                                    vae_spatial_scale as u32,
                                    &low_res_plan,
                                    sigma_k,
                                    ms,
                                    base_seed,
                                    output_index,
                                    pass_index,
                                    0,
                                )
                                .map_err(crate::Error::from)?;
                                let full_h =
                                    ((low_res_plan.full_height as usize) / vae_spatial_scale) as i32;
                                let full_w =
                                    ((low_res_plan.full_width as usize) / vae_spatial_scale) as i32;
                                Array::from_slice(&noised, &[b_sz, channels, full_h, full_w])
                            }
                            &[b_sz, channels, 1, low_h, _low_w] => {
                                let vae_spatial_scale = ((low_res_plan.low_height as usize)
                                    / (low_h.max(1) as usize))
                                    .max(1);
                                let noised = gen_core::transition_clean_estimate_f32(
                                    gen_core::BoundaryState::CleanEstimate {
                                        latent: low_slice,
                                        source,
                                    },
                                    b_sz as usize,
                                    channels as usize,
                                    vae_spatial_scale as u32,
                                    &low_res_plan,
                                    sigma_k,
                                    ms,
                                    base_seed,
                                    output_index,
                                    pass_index,
                                    0,
                                )
                                .map_err(crate::Error::from)?;
                                let full_h =
                                    ((low_res_plan.full_height as usize) / vae_spatial_scale) as i32;
                                let full_w =
                                    ((low_res_plan.full_width as usize) / vae_spatial_scale) as i32;
                                Array::from_slice(&noised, &[b_sz, channels, 1, full_h, full_w])
                            }
                            other => {
                                return Err(crate::Error::from(gen_core::Error::Unsupported(
                                    format!(
                                        "low_res_start transition does not support latent shape {other:?}"
                                    ),
                                )))
                            }
                        };
                        out = if target_dtype == Dtype::Float32 {
                            transitioned
                        } else {
                            transitioned.as_dtype(target_dtype)?
                        };
                        state.note_geometry_change(
                            (low_res_plan.low_width, low_res_plan.low_height),
                            (low_res_plan.full_width, low_res_plan.full_height),
                        );
                        state.note_renoise_transition();
                        state
                            .apply_phase_boundary(gen_core::sampling::PhaseBoundary::Reset, true)
                            .map_err(crate::Error::from)?;
                    }
                }
            }
        }
    }
    if state.next_step() != sigmas.len().saturating_sub(1) {
        return Err(crate::Error::from(gen_core::Error::Unsupported(
            "sampler spans do not cover the executed schedule".into(),
        )));
    }
    // Legacy unscoped callers retain their exact final evaluation point. Scoped callers have
    // already evaluated each final advancement before leaving its declared denoise phase.
    if phase_scope.is_none() {
        step_eval(&[&out])?;
    }
    crate::ios_quantum::diagnostic_metadata(
        "curated",
        "solve_complete",
        &[
            ("schema", 1),
            ("evaluations", evaluations),
            (
                "declared_transitions",
                sigmas.len().saturating_sub(1) as u64,
            ),
            ("final_dtype", sampling_dtype_code(out.dtype())),
            ("final_elements", out.size() as u64),
        ],
    );
    Ok(out)
}

/// The CFG++ twin of [`run_curated_sampler`] (epic 7434, sc-8256). Drives a
/// [`gen_core::sampling::CfgPpSampler`] — which lands each step on the GUIDED `x0` but renoises from the
/// UNCONDITIONAL `x0` — over the engine's `predict_pair` closure, which surfaces the `(guided, uncond)`
/// raw-model pair the plain CFG path collapses into one output. `run.sampler_name` ([`SamplerRun`]) is
/// the BASE solver the user selected (`euler`/`ddim` → `euler_cfg++`, `dpmpp_2m` → `dpmpp_2m_cfg++`); a base with no
/// paper-validated CFG++ form, or `None`, falls back to `euler_cfg++` (N3 — never hard-fail over the
/// knob). The engine routes here ONLY when `req.guidance_method == "cfg_pp"` and the base solver
/// supports it, so the default path ([`run_curated_sampler`]) is byte-untouched. The CFG++ solvers are
/// deterministic, so `run.seed` is ignored.
///
/// Cancellation, the per-step `eval` boundary, and progress mirror [`run_curated_sampler`] exactly.
pub fn run_cfgpp_sampler(
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    mut predict_pair: impl FnMut(&Array, f32) -> Result<(Array, Array)>,
) -> Result<Array> {
    run_cfgpp_sampler_with_latent_hook(run, ms, latents, |_, _| {}, &mut predict_pair)
}

/// [`run_cfgpp_sampler`] with the same actual-step raw-latent observer offered by
/// [`run_curated_sampler_with_latent_hook`]. Every shipped CFG++ solver performs exactly one model
/// evaluation per outer step, so no correction/midpoint filtering is required here.
pub fn run_cfgpp_sampler_with_latent_hook(
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    on_latent: impl FnMut(&Array, f32),
    predict_pair: impl FnMut(&Array, f32) -> Result<(Array, Array)>,
) -> Result<Array> {
    let steps = run.sigmas.len().saturating_sub(1);
    let span = 0..steps;
    run_cfgpp_sampler_with_phase_transition_spans(
        run,
        ms,
        latents,
        std::slice::from_ref(&span),
        None,
        on_latent,
        predict_pair,
        None,
    )
}

/// Multi-phase CFG++ driver that preserves a single [`gen_core::sampling::SolverRunState`] across
/// inert spans (`with_inert_split_at`) and resets history only when `on_phase_boundary` performs
/// an actual geometry/renoise transition (`SW-6947`).
#[allow(clippy::too_many_arguments)]
pub fn run_cfgpp_sampler_with_phase_transition_spans(
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    mut on_latent: impl FnMut(&Array, f32),
    mut predict_pair: impl FnMut(&Array, f32) -> Result<(Array, Array)>,
    mut on_phase_boundary: Option<&mut MlxPhaseTransitionFn<'_>>,
) -> Result<Array> {
    use gen_core::sampling::{
        base_supports_cfgpp, cfgpp_denoise as gc_cfgpp_denoise, cfgpp_sampler_for, CfgPpSampler,
        Solver, SolverRunState,
    };

    if let Some(render_run) = phase_scope {
        if render_run.plan().chained_denoise_passes().is_some() {
            return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                "{}: chained_denoise_passes is not supported on cfg_pp sampler",
                render_run.plan().provider_id()
            ))));
        }
    }

    // `seed` is unused: every shipped CFG++ solver is deterministic.
    let SamplerRun {
        sampler_name: base_sampler_name,
        sigmas,
        seed: _,
        cancel,
        on_progress,
    } = run;

    let ops = MlxLatentOps;
    let total = sigmas.len().saturating_sub(1).max(1) as u32;
    // N3: route the chosen base to its CFG++ variant; a base with no CFG++ form (or None) → euler_cfg++.
    let base = base_sampler_name
        .and_then(Solver::from_name)
        .filter(|solver| base_supports_cfgpp(*solver))
        .unwrap_or(Solver::Euler);
    let sampler: Box<dyn CfgPpSampler<MlxLatentOps>> = cfgpp_sampler_for::<MlxLatentOps>(base)
        .expect("base_supports_cfgpp(Euler) holds, so a sampler always resolves");
    let mut state = SolverRunState::new_cfg_pp(sampler.base_solver(), sigmas);
    let mut evaluations = 0u64;
    let mut out = latents;

    for (phase, span) in spans.iter().enumerate() {
        if span.start > span.end || span.end > sigmas.len().saturating_sub(1) {
            return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                "invalid cfg_pp sampler span {:?} for {} sigmas",
                span,
                sigmas.len()
            ))));
        }
        if let Some(run) = phase_scope {
            run.begin_denoise_phase(phase).map_err(crate::Error::from)?;
        }
        {
            let mut denoise_fn = |x: &Array, sigma: f32| -> gen_core::Result<(Array, Array)> {
                step_gate(cancel, on_progress, sigmas, total, sigma)?;
                step_eval(&[x]).map_err(gen_core::Error::from)?;
                crate::ios_quantum::diagnostic_metadata(
                    "curated",
                    "callback_evaluated",
                    &[
                        ("schema", 1),
                        ("cfg_pp", 1),
                        ("completed_predict_evaluations", evaluations),
                        ("sigma_bits", sigma.to_bits() as u64),
                        ("state_dtype", sampling_dtype_code(x.dtype())),
                        ("state_logical_bytes", crate::ios_quantum::bytes(x)),
                        ("quantum_barrier", u64::from(crate::ios_quantum::enabled())),
                    ],
                );
                on_latent(x, sigma);
                let denoised = gc_cfgpp_denoise(&ops, ms, x, sigma, |xin, t| {
                    evaluations += 1;
                    let prediction = predict_pair(xin, t).map_err(gen_core::Error::from)?;
                    crate::ios_quantum::diagnostic_metadata(
                        "curated",
                        "predict_pair_return",
                        &[
                            ("schema", 1),
                            ("cfg_pp", 1),
                            ("evaluation", evaluations),
                            ("guided_dtype", sampling_dtype_code(prediction.0.dtype())),
                            ("uncond_dtype", sampling_dtype_code(prediction.1.dtype())),
                            ("guided_elements", prediction.0.size() as u64),
                            ("uncond_elements", prediction.1.size() as u64),
                        ],
                    );
                    Ok(prediction)
                })?;
                crate::ios_quantum::diagnostic_metadata(
                    "curated",
                    "denoised_pair_return",
                    &[
                        ("schema", 1),
                        ("cfg_pp", 1),
                        ("evaluation", evaluations),
                        ("guided_dtype", sampling_dtype_code(denoised.0.dtype())),
                        ("uncond_dtype", sampling_dtype_code(denoised.1.dtype())),
                    ],
                );
                Ok(denoised)
            };
            out = sampler
                .sample_span(&ops, &mut denoise_fn, out, sigmas, span.clone(), &mut state)
                .map_err(crate::Error::from)?;
        }
        if let Some(run) = phase_scope {
            evaluate_and_end_denoise_phase(run, phase, &out, |out| step_eval(&[out]))?;
        }
        if phase + 1 < spans.len() {
            if let Some(transition) = on_phase_boundary.as_deref_mut() {
                out = transition(phase, span.end, &ops, ms, &out, &mut state)?;
            }
        }
    }
    if state.next_step() != sigmas.len().saturating_sub(1) {
        return Err(crate::Error::from(gen_core::Error::Unsupported(
            "cfg_pp sampler spans do not cover the executed schedule".into(),
        )));
    }
    if phase_scope.is_none() {
        step_eval(&[&out])?;
    }
    crate::ios_quantum::diagnostic_metadata(
        "curated",
        "solve_complete",
        &[
            ("schema", 1),
            ("cfg_pp", 1),
            ("evaluations", evaluations),
            (
                "declared_transitions",
                sigmas.len().saturating_sub(1) as u64,
            ),
            ("final_dtype", sampling_dtype_code(out.dtype())),
            ("final_elements", out.size() as u64),
        ],
    );
    Ok(out)
}

/// Drive a curated solver over a flow-match (rectified-flow) sigma schedule — the thin
/// [`run_curated_sampler`] wrapper for the FLOW cohort (FLUX / Qwen / Chroma / Z-Image / Boogu / LTX /
/// Wan). `conv` selects whether the model is fed the raw sigma ([`TimestepConvention::Sigma`]) or
/// `1 − σ` ([`TimestepConvention::OneMinusSigma`]); `run` carries the shared [`SamplerRun`] inputs;
/// `predict` returns the RAW (already CFG-combined) velocity. `euler` over FLOW reproduces the legacy [`FlowMatchSampler`] loop within the N1 tolerance.
///
/// The time-shift lives entirely in `run.sigmas` (resolved by [`resolve_flow_schedule`]), so
/// `FlowModelSampling::new(conv)` (mu = 0) is the correct integration contract here — its `timestep` /
/// `denoised_coeffs` are mu-independent.
pub fn run_flow_sampler(
    run: SamplerRun<'_>,
    conv: TimestepConvention,
    latents: Array,
    predict: impl FnMut(&Array, f32) -> Result<Array>,
) -> Result<Array> {
    run_flow_sampler_with_latent_hook(run, conv, latents, |_, _| {}, predict)
}

/// [`run_flow_sampler`] with a best-effort observer of the raw flow latent at each actual outer
/// solver step. Multi-evaluation solvers expose only their outer-step input: Heun correctors and
/// DPM++ SDE midpoint evaluations are suppressed by [`run_curated_sampler_with_latent_hook`]. The
/// legacy wrapper supplies an inert observer and therefore preserves the numerical path exactly.
pub fn run_flow_sampler_with_latent_hook(
    run: SamplerRun<'_>,
    conv: TimestepConvention,
    latents: Array,
    on_latent: impl FnMut(&Array, f32),
    predict: impl FnMut(&Array, f32) -> Result<Array>,
) -> Result<Array> {
    let ms = gen_core::sampling::FlowModelSampling::new(conv);
    let (sampler, sigmas, seed, dtype) = (run.sampler_name, run.sigmas, run.seed, latents.dtype());
    let output = run_curated_sampler_with_latent_hook(run, &ms, latents, on_latent, predict)?;
    crate::image_execution::sampled_flow(sampler, conv, dtype, sigmas, seed);
    Ok(output)
}

/// Sample inside an admitted video phase with raw flow sigma conditioning. The solver requests its
/// own evaluation coordinates, including Heun correctors and off-grid DPM++ SDE midpoints.
pub fn run_video_flow_sampler<S: Copy>(
    phase: &gen_core::render::video::VideoDenoisePhase<S>,
    first_before_guard: Option<f32>,
    latents: Array,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    mut predict: impl FnMut(&Array, f32, S) -> Result<Array>,
) -> Result<Array> {
    phase.validate_descending_schedule(first_before_guard)?;
    run_flow_sampler(
        SamplerRun {
            sampler_name: Some(phase.solver.name()),
            sigmas: &phase.sigmas,
            seed: phase.seed,
            cancel,
            on_progress,
        },
        TimestepConvention::Sigma,
        latents,
        |x, sigma| predict(x, sigma, phase.models.slot(sigma)),
    )
}

pub fn run_flow_sampler_with_latent_hook_spans(
    run: SamplerRun<'_>,
    conv: TimestepConvention,
    latents: Array,
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    on_latent: impl FnMut(&Array, f32),
    predict: impl FnMut(&Array, f32) -> Result<Array>,
) -> Result<Array> {
    run_flow_sampler_with_phase_transition_spans(
        run,
        conv,
        latents,
        spans,
        phase_scope,
        on_latent,
        predict,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_flow_sampler_with_phase_transition_spans(
    run: SamplerRun<'_>,
    conv: TimestepConvention,
    latents: Array,
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    on_latent: impl FnMut(&Array, f32),
    predict: impl FnMut(&Array, f32) -> Result<Array>,
    on_phase_boundary: Option<&mut MlxPhaseTransitionFn<'_>>,
) -> Result<Array> {
    let ms = gen_core::sampling::FlowModelSampling::new(conv);
    let (sampler, sigmas, seed, dtype) = (run.sampler_name, run.sigmas, run.seed, latents.dtype());
    let chained_active = phase_scope.is_some_and(|r| r.plan().chained_denoise_passes().is_some());
    let output = run_curated_sampler_with_phase_transition_spans(
        run,
        &ms,
        latents,
        spans,
        phase_scope,
        on_latent,
        predict,
        on_phase_boundary,
    )?;
    // The same successful-sampling observation as the unscoped wrapper: a planned render that
    // skipped it would report its device, solver, schedule and seed as unobserved. Chained runs
    // already recorded per-pass observations bound to `sample_index` inside
    // `run_mlx_chained_denoise_plan`.
    if !chained_active {
        crate::image_execution::sampled_flow(sampler, conv, dtype, sigmas, seed);
    }
    Ok(output)
}

// =================================================================================================
// Joint two-stream (video+audio) curated sampling — LTX's cross-modal denoise (epic 7114, sc-7122).
// =================================================================================================

/// A joint video+audio latent pair — the [`gen_core::sampling::LatentOps::Latent`] for LTX's
/// cross-modal denoise, whose two streams (`[B,128,F,H,W]` video + `[B,8,T,16]` audio) are integrated
/// **together** by one curated solver each step (the AvDiT couples them via cross-modal attention). The
/// single-`Array` [`MlxLatentOps`] cannot represent this, so the two-stream variant exists.
#[derive(Clone)]
pub struct AvLatents {
    pub video: Array,
    pub audio: Array,
}

/// [`gen_core::sampling::LatentOps`] over [`AvLatents`] — applies each solver op to BOTH streams, so the
/// gen-core curated solvers (Euler / Heun / DPM++ 2M·SDE / UniPC / ancestral / DDIM) drive LTX's joint
/// video+audio denoise. Each per-stream op reuses [`MlxLatentOps`], so the byte-parity rules
/// (`scale(x,1)`/`axpy(1,…)` elide the multiply) hold per stream.
#[derive(Clone, Copy, Debug, Default)]
pub struct MlxAvLatentOps;

impl LatentOps for MlxAvLatentOps {
    type Latent = AvLatents;

    fn scale(&self, x: &AvLatents, scale: f32) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: MlxLatentOps.scale(&x.video, scale)?,
            audio: MlxLatentOps.scale(&x.audio, scale)?,
        })
    }

    fn add(&self, a: &AvLatents, b: &AvLatents) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: MlxLatentOps.add(&a.video, &b.video)?,
            audio: MlxLatentOps.add(&a.audio, &b.audio)?,
        })
    }

    fn sub(&self, a: &AvLatents, b: &AvLatents) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: MlxLatentOps.sub(&a.video, &b.video)?,
            audio: MlxLatentOps.sub(&a.audio, &b.audio)?,
        })
    }

    fn axpy(&self, a: f32, x: &AvLatents, b: f32, y: &AvLatents) -> gen_core::Result<AvLatents> {
        Ok(AvLatents {
            video: MlxLatentOps.axpy(a, &x.video, b, &y.video)?,
            audio: MlxLatentOps.axpy(a, &x.audio, b, &y.audio)?,
        })
    }

    fn randn_like(&self, x: &AvLatents, seed: u64, step: usize) -> gen_core::Result<AvLatents> {
        // Distinct subkeys per stream (the audio seed is XOR-shifted) so the two streams' stochastic
        // noise is decorrelated; each reuses the per-step `StepRng` derivation.
        Ok(AvLatents {
            video: StepRng::new(seed).normal_reported(
                x.video.shape(),
                step,
                "curated_video_step_normal",
            )?,
            audio: StepRng::new(seed ^ 0xA5A5_5A5A_C3C3_3C3C).normal_reported(
                x.audio.shape(),
                step,
                "curated_audio_xor_step_normal",
            )?,
        })
    }
}

/// Drive a curated unified solver over LTX's **joint video+audio** flow-match schedule — the two-stream
/// sibling of [`run_flow_sampler`] (epic 7114, sc-7122). The model is velocity-prediction over the FLOW
/// [`TimestepConvention::Sigma`] convention for BOTH streams; `predict(av_in, sigma)` returns the raw
/// `(video_velocity, audio_velocity)`. The per-step `eval`/cancel/progress contract matches
/// [`run_curated_sampler`], evaluating both streams each step. Used for LTX's distilled T2V+A path
/// (the per-token-σ I2V path with its post-step `apply_denoise_mask` blend stays native).
pub fn run_av_curated_sampler(
    run: SamplerRun<'_>,
    latents: AvLatents,
    mut predict: impl FnMut(&AvLatents, f32) -> Result<AvLatents>,
) -> Result<AvLatents> {
    use gen_core::sampling::{
        denoise as gc_denoise, sampler_by_name, Euler, FlowModelSampling, Sampler,
    };

    crate::step_cache::reset_cache();
    let SamplerRun {
        sampler_name,
        sigmas,
        seed,
        cancel,
        on_progress,
    } = run;

    let ops = MlxAvLatentOps;
    let ms = FlowModelSampling::new(TimestepConvention::Sigma);
    let total = sigmas.len().saturating_sub(1).max(1) as u32;
    let sampler: Box<dyn Sampler<MlxAvLatentOps>> = sampler_name
        .and_then(sampler_by_name::<MlxAvLatentOps>)
        .unwrap_or_else(|| Box::new(Euler));

    let mut denoise_fn = |x: &AvLatents, sigma: f32| -> gen_core::Result<AvLatents> {
        step_gate(cancel, on_progress, sigmas, total, sigma)?;
        step_eval(&[&x.video, &x.audio]).map_err(gen_core::Error::from)?;
        gc_denoise(&ops, &ms, x, sigma, |xin, t| {
            predict(xin, t).map_err(Into::into)
        })
    };

    let out = sampler
        .sample(&ops, &ms, &mut denoise_fn, latents, sigmas, seed)
        .map_err(crate::Error::from)?;
    step_eval(&[&out.video, &out.audio])?;
    Ok(out)
}

/// Resolve the descending flow sigma schedule for an engine, honoring a per-generation curated
/// `scheduler` selection (epic 7114 scheduler axis, sc-7120). The engine-side counterpart to
/// [`run_flow_sampler`]'s `sampler` knob: the *scheduler* picks the σ-schedule (where the steps land),
/// the *sampler* picks the integrator (how each step advances).
///
/// - `scheduler_name`: the canonical curated scheduler name (`normal` / `simple` / `karras` /
///   `exponential` / `sgm_uniform` / `beta` / `ddim_uniform`). `None`, an unknown name, or a native
///   alias (e.g. `linear` / `flow_match_euler`) falls back to `native` (N3 — never hard-fail a
///   generation over a scheduling knob; the engine's native schedule is the byte-exact default).
/// - `mu`: the engine's time-shift (`mlx_gen::scheduler::compute_mu(image_seq_len, steps)` for the
///   dynamic-shift models, `shift.ln()` for a static-shift model, `0.0` for an unshifted one). A curated
///   schedule is built over a [`gen_core::sampling::FlowModelSampling`] carrying this `mu` so
///   `normal` / `sgm_uniform` / … stay consistent with the engine's resolution-/config-dependent shift
///   instead of degrading to a linear σ ramp (which would starve a high-shift model of high-noise steps).
/// - `steps`: the denoise step count.
/// - `native`: the engine's exact native schedule (length `steps + 1`, trailing `0.0`), returned
///   verbatim on the default path so the per-engine N1 default-parity gate holds byte-for-byte.
///
/// Schedule construction is **convention-independent** — the σ schedule is the same noise-fraction ramp
/// however the model consumes σ — so this always builds with [`TimestepConvention::Sigma`]; the engine's
/// own conditioning convention (`Sigma` / `OneMinusSigma`) is applied separately by [`run_flow_sampler`].
/// A curated scheduler may return a length other than `steps + 1` (`ddim_uniform` / `beta` re-stride),
/// which simply changes the effective step count — the same behaviour ComfyUI / diffusers have.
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

/// Resolve a descending σ schedule honoring a per-generation curated `scheduler`, over ANY
/// [`gen_core::sampling::ModelSampling`] — the generalized core behind [`resolve_flow_schedule`] (epic
/// 7114 scheduler axis). An unset / unknown / native-aliased name returns `native` verbatim (the N1
/// byte-exact default); a curated name builds the schedule via [`gen_core::sampling::schedule_sigmas`]
/// over `ms`, which reads its σ-table / timestep↔sigma map — so `normal` / `karras` / `sgm_uniform` /
/// `simple` / `beta` / `ddim_uniform` / `exponential` land correctly for the ε/DDPM (`DiscreteModelSampling`),
/// EDM (`EdmModelSampling`), and flow (`FlowModelSampling`) contracts alike. A curated scheduler may
/// return a length other than `steps + 1` (`ddim_uniform` / `beta` re-stride), changing the effective
/// step count — the same behaviour ComfyUI / diffusers have.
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

/// The curated unified-framework **sampler** menu (epic 7114 decision 2) as capability strings — every
/// [`gen_core::sampling::Solver`] name, in menu order. A flow-match (or DDPM) engine advertises this
/// in its [`gen_core::generator::Capabilities`] `samplers` list (plus any legacy alias it still
/// honors, e.g. `flow_match`) so the per-generation `sampler` knob can select any curated integrator
/// and [`run_flow_sampler`] routes the name to its solver.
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

// =================================================================================================
// LCM — diffusers `LCMScheduler` (epsilon prediction; SDXL world). Policy: gen_core LcmPolicy.
// =================================================================================================

/// Latent Consistency Model sampler. Predicts `x₀` from `eps`, applies the consistency boundary
/// scalings `c_skip`/`c_out`, and re-noises between steps. ~2–8 steps; CFG ≈ 1.
pub struct LcmSampler {
    policy: LcmPolicy,
    /// The compute dtype the model's forward expects (latents are cast to this in
    /// [`DiffusionSampler::scale_model_input`]); the step math runs f32.
    model_dtype: Dtype,
    rng: StepRng,
}

impl LcmSampler {
    /// Build for `num_steps` inference steps. `original_inference_steps` is diffusers' default 50.
    /// `seed` is the request seed driving the deterministic between-step re-noise (D6).
    pub fn new(
        sched: AlphaSchedule,
        num_train_timesteps: usize,
        original_inference_steps: usize,
        num_steps: usize,
        model_dtype: Dtype,
        seed: u64,
    ) -> Self {
        Self {
            policy: LcmPolicy::new(
                sched,
                num_train_timesteps,
                original_inference_steps,
                num_steps,
            ),
            model_dtype,
            rng: StepRng::new(seed),
        }
    }

    /// The deterministic consistency prediction at step `i` — diffusers' `denoised` (before the
    /// between-step re-noise). Used by the scheduler-isolation parity gate.
    pub fn denoised(&self, model_output: &Array, x: &Array, i: usize) -> Result<Array> {
        apply_step(
            &self.policy.denoised_coeffs(i),
            StepDtype::F32,
            x,
            model_output,
            i,
            &self.rng,
        )
    }
}

impl DiffusionSampler for LcmSampler {
    fn execution_schedule(&self) -> Option<(&'static str, Vec<f32>)> {
        Some((
            "LcmSampler-coefficients-v1",
            execution_policy_coefficients(&self.policy, Some(self.model_dtype)),
        ))
    }

    fn num_steps(&self) -> usize {
        self.policy.num_steps()
    }

    fn timestep(&self, i: usize) -> f32 {
        self.policy.coeffs(i).timestep
    }

    fn scale_model_input(&self, x: &Array, i: usize) -> Result<Array> {
        scale_input(self.policy.coeffs(i).c_in, self.model_dtype, x)
    }

    fn scale_initial_noise(&self, noise: &Array) -> Result<Array> {
        scale_initial(self.policy.init_noise_scale(), noise)
    }

    fn step(&self, model_output: &Array, x: &Array, i: usize) -> Result<Array> {
        apply_step(
            &self.policy.coeffs(i),
            self.policy.step_dtype(),
            x,
            model_output,
            i,
            &self.rng,
        )
    }
}

// =================================================================================================
// SDXL-Lightning — diffusers `EulerDiscreteScheduler(timestep_spacing="trailing")`. Deterministic.
// =================================================================================================

/// SDXL-Lightning sampler: trailing-spaced Euler. The latents live in diffusers' un-normalized
/// (σ-scaled) space; [`DiffusionSampler::scale_model_input`] divides by `√(σ²+1)` before the U-Net.
pub struct LightningSampler {
    policy: LightningPolicy,
    model_dtype: Dtype,
}

impl LightningSampler {
    /// Build for `num_steps` (2/4/8). Trailing-spaced timesteps + interpolated sigmas (policy layer).
    pub fn new(
        sched: &AlphaSchedule,
        num_train_timesteps: usize,
        num_steps: usize,
        model_dtype: Dtype,
    ) -> Self {
        Self {
            policy: LightningPolicy::new(sched, num_train_timesteps, num_steps),
            model_dtype,
        }
    }
}

impl DiffusionSampler for LightningSampler {
    fn execution_schedule(&self) -> Option<(&'static str, Vec<f32>)> {
        Some((
            "LightningSampler-coefficients-v1",
            execution_policy_coefficients(&self.policy, Some(self.model_dtype)),
        ))
    }

    fn num_steps(&self) -> usize {
        self.policy.num_steps()
    }

    fn timestep(&self, i: usize) -> f32 {
        self.policy.coeffs(i).timestep
    }

    fn scale_model_input(&self, x: &Array, i: usize) -> Result<Array> {
        // x · c_in (= 1/√(σ²+1)), then cast to the model's compute dtype.
        scale_input(self.policy.coeffs(i).c_in, self.model_dtype, x)
    }

    fn scale_initial_noise(&self, noise: &Array) -> Result<Array> {
        // latents = randn · init_noise_sigma (the largest sigma).
        scale_initial(self.policy.init_noise_scale(), noise)
    }

    fn step(&self, model_output: &Array, x: &Array, i: usize) -> Result<Array> {
        // Euler ε-pred step, gamma=0: `x + eps·(σ_{i+1} − σ_i)`, upcast to f32 (a_x=1, a_noise=0).
        apply_step(
            &self.policy.coeffs(i),
            self.policy.step_dtype(),
            x,
            model_output,
            i,
            &StepRng::new(0),
        )
    }
}

// =================================================================================================
// Hyper-SD — diffusers `TCDScheduler` (epsilon prediction). Policy: gen_core TcdPolicy.
// =================================================================================================

/// Hyper-SD sampler: Trajectory Consistency Distillation. Like LCM but steps to an intermediate
/// noise level `s = ⌊(1−η)·t_prev⌋` and (for `η>0`) re-noises across the `t_prev`/`s` gap.
pub struct TcdSampler {
    policy: TcdPolicy,
    model_dtype: Dtype,
    rng: StepRng,
}

impl TcdSampler {
    /// Build for `num_steps`. `original_inference_steps` is diffusers' default 50; `eta` is the
    /// stochasticity (`0.0` = deterministic; ByteDance's unified LoRA recommends ~`0.3`). `seed`
    /// drives the deterministic `η>0` re-noise (D6).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sched: AlphaSchedule,
        num_train_timesteps: usize,
        original_inference_steps: usize,
        num_steps: usize,
        eta: f32,
        model_dtype: Dtype,
        seed: u64,
    ) -> Self {
        Self {
            policy: TcdPolicy::new(
                sched,
                num_train_timesteps,
                original_inference_steps,
                num_steps,
                eta,
            ),
            model_dtype,
            rng: StepRng::new(seed),
        }
    }

    /// The deterministic noised prediction `x_s` at step `i` — diffusers' `pred_noised_sample`
    /// (before the `η>0` re-noise). Used by the scheduler-isolation parity gate.
    pub fn pred_noised(&self, model_output: &Array, x: &Array, i: usize) -> Result<Array> {
        apply_step(
            &self.policy.pred_noised_coeffs(i),
            StepDtype::F32,
            x,
            model_output,
            i,
            &self.rng,
        )
    }
}

impl DiffusionSampler for TcdSampler {
    fn execution_schedule(&self) -> Option<(&'static str, Vec<f32>)> {
        Some((
            "TcdSampler-coefficients-v1",
            execution_policy_coefficients(&self.policy, Some(self.model_dtype)),
        ))
    }

    fn num_steps(&self) -> usize {
        self.policy.num_steps()
    }

    fn timestep(&self, i: usize) -> f32 {
        self.policy.coeffs(i).timestep
    }

    fn scale_model_input(&self, x: &Array, i: usize) -> Result<Array> {
        scale_input(self.policy.coeffs(i).c_in, self.model_dtype, x)
    }

    fn scale_initial_noise(&self, noise: &Array) -> Result<Array> {
        scale_initial(self.policy.init_noise_scale(), noise)
    }

    fn step(&self, model_output: &Array, x: &Array, i: usize) -> Result<Array> {
        apply_step(
            &self.policy.coeffs(i),
            self.policy.step_dtype(),
            x,
            model_output,
            i,
            &self.rng,
        )
    }
}

// =================================================================================================
// Flow-match — the rectified-flow world (FLUX.1 / Qwen-Image). Policy: gen_core FlowMatchPolicy.
// =================================================================================================

/// A flow-match (rectified-flow) Euler sampler driven by a precomputed sigma schedule. The schedule
/// is built by the model family (FLUX's `build_linear_sigmas`, Qwen's `qwen_scheduler` and its
/// Lightning builder), so this sampler is family-neutral — it owns only the flow-match update. The
/// model is velocity-prediction, the latents stay f32, and the prior is unit noise.
pub struct FlowMatchSampler {
    policy: FlowMatchPolicy,
}

impl FlowMatchSampler {
    /// Build from a precomputed sigma schedule (length `num_steps + 1`, trailing `0.0`). A schedule
    /// needs at least one step + the terminal `0`; this is debug-asserted here (the downstream `step`
    /// indexing requires it) — previously the doc promised a panic the code never enforced (F-086).
    /// FLUX/Qwen feed the raw sigma as the model timestep ([`TimestepConvention::Sigma`]).
    pub fn new(sigmas: Vec<f32>) -> Self {
        debug_assert!(
            sigmas.len() >= 2,
            "FlowMatchSampler::new: schedule needs >= 2 entries (>=1 step + terminal 0), got {}",
            sigmas.len()
        );
        Self {
            policy: FlowMatchPolicy::new(sigmas, TimestepConvention::Sigma),
        }
    }

    /// The schedule sigma at step `i` (length `num_steps + 1`, trailing `0.0`). For flow-match this
    /// equals [`DiffusionSampler::timestep`]; img2img seeds its noise blend at `sigma(start_step)`.
    pub fn sigma(&self, i: usize) -> f32 {
        self.policy.sigma_at_node(i)
    }
}

impl DiffusionSampler for FlowMatchSampler {
    fn execution_schedule(&self) -> Option<(&'static str, Vec<f32>)> {
        Some((
            "FlowMatchSampler-coefficients-v1",
            execution_policy_coefficients(&self.policy, None),
        ))
    }

    fn num_steps(&self) -> usize {
        self.policy.num_steps()
    }

    fn timestep(&self, i: usize) -> f32 {
        self.policy.coeffs(i).timestep
    }

    fn scale_initial_noise(&self, noise: &Array) -> Result<Array> {
        // init_noise_scale = 1 → identity cast to f32 (FLUX seeds its own noise via `create_noise`).
        scale_initial(self.policy.init_noise_scale(), noise)
    }

    fn step(&self, model_output: &Array, x: &Array, i: usize) -> Result<Array> {
        // Forward Euler on the velocity field: `x + v·(σ_{i+1} − σ_i)` (a_x=1, a_noise=0 → the
        // byte-parity branch, computed in the latents' dtype — identical to `FlowMatchEuler::step`
        // and the original `flow_match_euler_step`, F-009).
        apply_step(
            &self.policy.coeffs(i),
            self.policy.step_dtype(),
            x,
            model_output,
            i,
            &StepRng::new(0),
        )
    }
}

// =================================================================================================
// Shared Chained-Pass Execution for MLX Image Routes (`SW-7047`, `FEAT-2`, `PIPE-2..4`, `HOOK-5`)
// =================================================================================================

/// Pass lifecycle and boundary transition callbacks for [`run_mlx_chained_denoise_plan`]
/// (`SW-7047`, `PIPE-4`, `PIPE-15`).
pub trait MlxChainedPassCallbacks {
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
        _x0: Array,
        width: u32,
        height: u32,
    ) -> Result<Array> {
        Err(crate::Error::from(gen_core::Error::Unsupported(format!(
            "chained pass PixelRoundTrip({width}x{height}) requires a shared VAE decode -> resize -> encode callback"
        ))))
    }

    /// Execute an explicit route-owned boundary transition (`ChainedDenoiseTransitionMode::RouteSupplied`).
    fn route_supplied_transition(
        &mut self,
        _prev_pass: &gen_core::CompiledChainedPass,
        _next_pass: &gen_core::CompiledChainedPass,
        route_key: &str,
        _state: gen_core::BoundaryState<Array>,
    ) -> Result<gen_core::BoundaryState<Array>> {
        Err(crate::Error::from(gen_core::Error::Unsupported(format!(
            "chained pass RouteSupplied('{route_key}') requires a route-supplied transition callback"
        ))))
    }
}

/// Default no-op callbacks for chains using only `Start`, `Continue`, `Renoise`, and `LatentResample`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopMlxChainedPassCallbacks;

impl MlxChainedPassCallbacks for NoopMlxChainedPassCallbacks {}

/// Bilinear latent spatial resampler shared by MLX `LatentResample` pass transitions (`SW-7047`).
///
/// Supports `[B, C, H, W]`, `[B, C, 1, H, W]`, and packed `[B, T, C*patch^2]` latents using
/// `gen_core`'s exact half-pixel bilinear resize math, preserving array dtype.
pub fn resample_mlx_latent_bilinear(
    latent: &Array,
    prev_geometry: Option<(u32, u32)>,
    spatial_factor: (u16, u16),
    temporal_factor: u16,
) -> Result<Array> {
    resample_mlx_latent_bilinear_with_geometry(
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
pub fn resample_mlx_latent_bilinear_with_geometry(
    latent: &Array,
    prev_geometry: Option<(u32, u32)>,
    spatial_factor: (u16, u16),
    temporal_factor: u16,
    patch_size: usize,
    vae_spatial_scale: usize,
) -> Result<Array> {
    if spatial_factor.0 == 0 || spatial_factor.1 == 0 || temporal_factor == 0 {
        return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
            "LatentResample requires non-zero factors, got spatial={spatial_factor:?} temporal={temporal_factor}"
        ))));
    }
    if spatial_factor == (1, 1) && temporal_factor == 1 {
        return Ok(latent.clone());
    }
    if temporal_factor != 1 {
        return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
            "image LatentResample does not support temporal_factor={temporal_factor} != 1"
        ))));
    }
    let orig_dtype = latent.dtype();
    let f32_arr = crate::array::contiguous(&latent.as_dtype(Dtype::Float32)?)?;
    step_eval(&[&f32_arr])?;
    let f32_slice = f32_arr.as_slice::<f32>();
    let resized = match latent.shape() {
        &[b_sz, channels, src_h, src_w] => {
            let dst_h = (src_h as usize)
                .checked_mul(usize::from(spatial_factor.1))
                .ok_or_else(|| crate::Error::Msg("LatentResample dst_h overflow".into()))?;
            let dst_w = (src_w as usize)
                .checked_mul(usize::from(spatial_factor.0))
                .ok_or_else(|| crate::Error::Msg("LatentResample dst_w overflow".into()))?;
            let out = gen_core::resize_bilinear_half_pixel_clamp_f32(
                f32_slice,
                b_sz as usize,
                channels as usize,
                src_h as usize,
                src_w as usize,
                dst_h,
                dst_w,
            )
            .map_err(crate::Error::from)?;
            Array::from_slice(&out, &[b_sz, channels, dst_h as i32, dst_w as i32])
        }
        &[b_sz, channels, 1, src_h, src_w] => {
            let dst_h = (src_h as usize)
                .checked_mul(usize::from(spatial_factor.1))
                .ok_or_else(|| crate::Error::Msg("LatentResample dst_h overflow".into()))?;
            let dst_w = (src_w as usize)
                .checked_mul(usize::from(spatial_factor.0))
                .ok_or_else(|| crate::Error::Msg("LatentResample dst_w overflow".into()))?;
            let out = gen_core::resize_bilinear_half_pixel_clamp_f32(
                f32_slice,
                b_sz as usize,
                channels as usize,
                src_h as usize,
                src_w as usize,
                dst_h,
                dst_w,
            )
            .map_err(crate::Error::from)?;
            Array::from_slice(&out, &[b_sz, channels, 1, dst_h as i32, dst_w as i32])
        }
        &[b_sz, _tokens, packed_channels] => {
            let Some((prev_w, prev_h)) = prev_geometry else {
                return Err(crate::Error::from(gen_core::Error::Unsupported(
                    "packed LatentResample requires departing pass geometry".into(),
                )));
            };
            let patch_size = patch_size.max(1);
            let vae_spatial_scale = vae_spatial_scale.max(1);
            let patch_area = patch_size * patch_size;
            if !(packed_channels as usize).is_multiple_of(patch_area) {
                return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                    "packed LatentResample packed_channels={packed_channels} is not divisible by patch_size^2={patch_area}"
                ))));
            }
            let channels = (packed_channels as usize) / patch_area;
            let src_lat_h = (prev_h as usize) / vae_spatial_scale;
            let src_lat_w = (prev_w as usize) / vae_spatial_scale;
            let dst_lat_h = src_lat_h
                .checked_mul(usize::from(spatial_factor.1))
                .ok_or_else(|| crate::Error::Msg("packed LatentResample dst_h overflow".into()))?;
            let dst_lat_w = src_lat_w
                .checked_mul(usize::from(spatial_factor.0))
                .ok_or_else(|| crate::Error::Msg("packed LatentResample dst_w overflow".into()))?;
            let unpacked = gen_core::unpack_packed_latents_f32(
                f32_slice,
                b_sz as usize,
                channels,
                src_lat_h,
                src_lat_w,
                patch_size,
            )
            .map_err(crate::Error::from)?;
            let resized_unpacked = gen_core::resize_bilinear_half_pixel_clamp_f32(
                &unpacked,
                b_sz as usize,
                channels,
                src_lat_h,
                src_lat_w,
                dst_lat_h,
                dst_lat_w,
            )
            .map_err(crate::Error::from)?;
            let repacked = gen_core::repack_unpacked_latents_f32(
                &resized_unpacked,
                b_sz as usize,
                channels,
                dst_lat_h,
                dst_lat_w,
                patch_size,
            )
            .map_err(crate::Error::from)?;
            let dst_tokens = ((dst_lat_h / patch_size) * (dst_lat_w / patch_size)) as i32;
            Array::from_slice(&repacked, &[b_sz, dst_tokens, packed_channels])
        }
        other => {
            return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                "LatentResample does not support MLX latent shape {other:?}"
            ))));
        }
    };
    if orig_dtype == Dtype::Float32 {
        Ok(resized)
    } else {
        Ok(resized.as_dtype(orig_dtype)?)
    }
}

type SharedMlxLatentHook<'a> = std::rc::Rc<std::cell::RefCell<dyn FnMut(&Array, f32) + 'a>>;

/// Shared [`gen_core::FamilyDriver`] driving one [`gen_core::CompiledChainedPass`] over
/// [`MlxLatentOps`] and any curated [`gen_core::sampling::Solver`] (`SW-7047`).
pub struct MlxCuratedPassDriver<'a, PredictFn> {
    support: crate::driver::DriverSupport,
    pass: gen_core::CompiledChainedPass,
    ms: &'a dyn gen_core::sampling::ModelSampling,
    predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
    on_latent: Option<SharedMlxLatentHook<'a>>,
    total_outer_steps: usize,
}

impl<'a, PredictFn> MlxCuratedPassDriver<'a, PredictFn> {
    pub fn new(
        pass: gen_core::CompiledChainedPass,
        ms: &'a dyn gen_core::sampling::ModelSampling,
        predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
        uses_global_rng: bool,
    ) -> Self {
        let total_outer_steps = pass.executed_steps.max(1);
        Self::with_latent_hook(pass, ms, predict, uses_global_rng, None, total_outer_steps)
    }

    fn with_latent_hook(
        pass: gen_core::CompiledChainedPass,
        ms: &'a dyn gen_core::sampling::ModelSampling,
        predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
        uses_global_rng: bool,
        on_latent: Option<SharedMlxLatentHook<'a>>,
        total_outer_steps: usize,
    ) -> Self {
        Self {
            support: crate::driver::DriverSupport {
                driver_id: "mlx_curated_chained_driver",
                arbitrary_slice: true,
                carry_history: true,
                reset_history: true,
                renoise_from_clean: true,
                geometry_change: true,
                read_only_boundary_estimate: true,
                previous_estimate_capture: true,
                uses_global_rng,
                refusal_reasons: crate::driver::DriverRefusalReasons::default(),
            },
            pass,
            ms,
            predict,
            on_latent,
            total_outer_steps,
        }
    }
}

impl<'a, PredictFn> crate::driver::FamilyDriver<Array> for MlxCuratedPassDriver<'a, PredictFn>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Array, f32) -> Result<Array>,
{
    fn support(&self) -> &crate::driver::DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: crate::driver::SliceInput<'_, Array>,
        state: &mut crate::driver::DriverRunState,
        hooks: &mut crate::driver::StepHooks<'_, Array>,
    ) -> gen_core::Result<gen_core::BoundaryState<Array>> {
        use gen_core::sampling::{denoise as gc_denoise, Sampler, Solver, SolverRunState};

        self.support.validate_slice(&input, state)?;
        state.enter_slice(&input)?;
        if input.span.start == 0 {
            crate::step_cache::reset_cache();
        }

        let ops = MlxLatentOps;
        let sigmas = self.pass.schedule.sigmas();
        let solver = canonical_solver(Some(&self.pass.sampler), Solver::Euler);
        let sampler: Box<dyn Sampler<MlxLatentOps>> = solver.boxed();

        let mut solver_state = if input.history == crate::driver::DriverHistoryPolicy::Carry
            && input.transition == crate::driver::SliceTransition::Continue
        {
            let mut carried = state
                .take_history::<SolverRunState<MlxLatentOps>>()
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
            let _ = state.take_history::<SolverRunState<MlxLatentOps>>();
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

            let mut emitted_preview_for_step = false;
            let mut denoise_fn = |cur: &Array, s: f32| -> gen_core::Result<Array> {
                if input.cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                crate::step_cache::begin_step(step, input.total_steps);
                step_eval(&[cur]).map_err(gen_core::Error::from)?;
                if !emitted_preview_for_step {
                    emitted_preview_for_step = true;
                    if let Some(on_latent) = &self.on_latent {
                        let current = ((self.pass.outer_step_offset + step) as u64 + 1)
                            .min(u32::MAX as u64) as u32;
                        let total = self.total_outer_steps.max(1).min(u32::MAX as usize) as u32;
                        crate::preview::with_chained_preview_step(current, total, || {
                            (on_latent.borrow_mut())(cur, s);
                        });
                    }
                }
                state.record_evaluation(crate::driver::DriverEvaluationKind::Trajectory);
                gc_denoise(&ops, self.ms, cur, s, |xin, t| {
                    with_pass_guidance_operator(self.pass.guidance_operator, || {
                        with_chained_pass_guidance(self.pass.guidance, || {
                            (self.predict.borrow_mut())(&self.pass, xin, t)
                                .map_err(gen_core::Error::from)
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

        step_eval(&[&x]).map_err(gen_core::Error::from)?;

        let boundary = if input.request_boundary_estimate {
            let sigma_end = sigmas[input.span.end];
            if sigma_end.abs() <= 1e-6 {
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
                if input.cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                state.record_evaluation(crate::driver::DriverEvaluationKind::BoundaryEstimate);
                let x0 = gc_denoise(&ops, self.ms, &x, sigma_end, |xin, t| {
                    with_pass_guidance_operator(self.pass.guidance_operator, || {
                        with_chained_pass_guidance(self.pass.guidance, || {
                            (self.predict.borrow_mut())(&self.pass, xin, t)
                                .map_err(gen_core::Error::from)
                        })
                    })
                })?;
                step_eval(&[&x0]).map_err(gen_core::Error::from)?;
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

struct SharedMlxChainedHooks<'a, 'r, 'p, 'o, PredictFn, Cb> {
    ms: &'a dyn gen_core::sampling::ModelSampling,
    base_seed: u64,
    sample_index: u32,
    uses_global_rng: bool,
    total_outer_steps: usize,
    phase_transition_run: Option<&'r gen_core::RenderRun<'p, 'o>>,
    active_render_phase: &'a mut usize,
    predict: std::rc::Rc<std::cell::RefCell<PredictFn>>,
    on_latent: Option<SharedMlxLatentHook<'a>>,
    callbacks: &'a mut Cb,
    active_driver: Option<Box<dyn crate::driver::FamilyDriver<Array> + 'a>>,
}

impl<'a, 'r, 'p, 'o, PredictFn, Cb> gen_core::ChainedPassRunnerHooks<Array>
    for SharedMlxChainedHooks<'a, 'r, 'p, 'o, PredictFn, Cb>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Array, f32) -> Result<Array> + 'a,
    Cb: MlxChainedPassCallbacks,
{
    fn driver_for_pass<'b>(
        &'b mut self,
        pass: &gen_core::CompiledChainedPass,
    ) -> gen_core::Result<&'b dyn crate::driver::FamilyDriver<Array>> {
        let driver = MlxCuratedPassDriver::with_latent_hook(
            pass.clone(),
            self.ms,
            std::rc::Rc::clone(&self.predict),
            self.uses_global_rng,
            self.on_latent.as_ref().map(std::rc::Rc::clone),
            self.total_outer_steps,
        );
        self.active_driver = Some(Box::new(driver));
        Ok(self.active_driver.as_deref().expect("active_driver set"))
    }

    fn begin_pass(&mut self, pass: &gen_core::CompiledChainedPass) -> gen_core::Result<()> {
        self.callbacks
            .begin_pass(pass)
            .map_err(gen_core::Error::from)
    }

    fn end_pass(&mut self, pass: &gen_core::CompiledChainedPass) -> gen_core::Result<()> {
        self.active_driver = None;
        self.callbacks.end_pass(pass).map_err(gen_core::Error::from)
    }

    fn transition_between_passes(
        &mut self,
        prev_pass: &gen_core::CompiledChainedPass,
        next_pass: &gen_core::CompiledChainedPass,
        state: gen_core::BoundaryState<Array>,
    ) -> gen_core::Result<gen_core::BoundaryState<Array>> {
        if let gen_core::ChainedDenoiseTransitionMode::RouteSupplied { route_key } =
            &next_pass.transition_in
        {
            return self
                .callbacks
                .route_supplied_transition(prev_pass, next_pass, route_key, state)
                .map_err(gen_core::Error::from);
        }
        let prev_geom = prev_pass.geometry;
        let (patch_size, vae_spatial_scale) = prev_pass.resolved_packed_geometry();
        let callbacks = &mut *self.callbacks;
        gen_core::apply_chained_pass_boundary_transition_with(
            &MlxLatentOps,
            self.ms,
            &next_pass.transition_in,
            state,
            next_pass.schedule.entry_sigma(),
            next_pass.pass_seed,
            None,
            |x0, spatial_factor, temporal_factor| {
                resample_mlx_latent_bilinear_with_geometry(
                    &x0,
                    prev_geom,
                    spatial_factor,
                    temporal_factor,
                    patch_size,
                    vae_spatial_scale,
                )
                .map_err(gen_core::Error::from)
            },
            |x0, width, height| {
                callbacks
                    .pixel_round_trip(prev_pass, next_pass, x0, width, height)
                    .map_err(gen_core::Error::from)
            },
        )
    }

    fn transition_within_pass(
        &mut self,
        pass: &gen_core::CompiledChainedPass,
        slice_idx: usize,
        state: gen_core::BoundaryState<Array>,
        run_state: &mut crate::driver::DriverRunState,
    ) -> gen_core::Result<gen_core::BoundaryState<Array>> {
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
        let target_dtype = x0_low.dtype();
        let x0_f32 = crate::array::contiguous(
            &x0_low
                .as_dtype(Dtype::Float32)
                .map_err(|e| gen_core::Error::from(crate::Error::from(e)))?,
        )
        .map_err(gen_core::Error::from)?;
        step_eval(&[&x0_f32]).map_err(gen_core::Error::from)?;
        let low_slice = x0_f32.as_slice::<f32>();
        let (patch_size, default_vae_scale) = pass.resolved_packed_geometry();
        let transitioned = match x0_low.shape() {
            &[b_sz, _low_tokens, packed_channels] => {
                let vae_spatial_scale = default_vae_scale;
                let patch_area = patch_size * patch_size;
                if !(packed_channels as usize).is_multiple_of(patch_area) {
                    return Err(gen_core::Error::Unsupported(format!(
                        "low_res_start packed_channels={packed_channels} is not divisible by patch_size^2={patch_area}"
                    )));
                }
                let channels = (packed_channels as usize) / patch_area;
                let repacked = gen_core::transition_packed_clean_estimate_f32(
                    gen_core::BoundaryState::CleanEstimate {
                        latent: low_slice,
                        source,
                    },
                    b_sz as usize,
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
                let full_tokens = (((full_height as usize) / (vae_spatial_scale * patch_size))
                    * ((full_width as usize) / (vae_spatial_scale * patch_size)))
                    as i32;
                Array::from_slice(&repacked, &[b_sz, full_tokens, packed_channels])
            }
            &[b_sz, channels, low_h, _low_w] => {
                let vae_spatial_scale = ((low_height as usize) / (low_h.max(1) as usize)).max(1);
                let noised = gen_core::transition_clean_estimate_f32(
                    gen_core::BoundaryState::CleanEstimate {
                        latent: low_slice,
                        source,
                    },
                    b_sz as usize,
                    channels as usize,
                    vae_spatial_scale as u32,
                    &low_res_plan,
                    sigma_k,
                    self.ms,
                    self.base_seed,
                    self.sample_index,
                    pass.pass_index,
                    slice_idx,
                )?;
                let full_h = ((full_height as usize) / vae_spatial_scale) as i32;
                let full_w = ((full_width as usize) / vae_spatial_scale) as i32;
                Array::from_slice(&noised, &[b_sz, channels, full_h, full_w])
            }
            &[b_sz, channels, 1, low_h, _low_w] => {
                let vae_spatial_scale = ((low_height as usize) / (low_h.max(1) as usize)).max(1);
                let noised = gen_core::transition_clean_estimate_f32(
                    gen_core::BoundaryState::CleanEstimate {
                        latent: low_slice,
                        source,
                    },
                    b_sz as usize,
                    channels as usize,
                    vae_spatial_scale as u32,
                    &low_res_plan,
                    sigma_k,
                    self.ms,
                    self.base_seed,
                    self.sample_index,
                    pass.pass_index,
                    slice_idx,
                )?;
                let full_h = ((full_height as usize) / vae_spatial_scale) as i32;
                let full_w = ((full_width as usize) / vae_spatial_scale) as i32;
                Array::from_slice(&noised, &[b_sz, channels, 1, full_h, full_w])
            }
            other => {
                return Err(gen_core::Error::Unsupported(format!(
                    "low_res_start intra-pass transition does not support MLX latent shape {other:?}"
                )));
            }
        };
        let _draw = run_state.next_draw_index();
        let out = if target_dtype == Dtype::Float32 {
            transitioned
        } else {
            transitioned
                .as_dtype(target_dtype)
                .map_err(|e| gen_core::Error::from(crate::Error::from(e)))?
        };
        if let Some(run) = self.phase_transition_run {
            let current = *self.active_render_phase;
            if current + 1 < run.plan().denoise_spans().len() {
                evaluate_and_end_denoise_phase(run, current, &out, |arr| step_eval(&[arr]))
                    .map_err(gen_core::Error::from)?;
                let next = current + 1;
                run.begin_denoise_phase(next)?;
                *self.active_render_phase = next;
            }
        }
        Ok(gen_core::BoundaryState::XSigma(out))
    }
}

fn compile_mlx_chained_plan_from_render_plan(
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
    .map_err(crate::Error::from)?;

    let mut runner_plan = gen_core::ChainedPassRunnerPlan::compile_from_resolved_with_limits(
        &resolved,
        sample_count,
        &gen_core::WholeJobWorkLimits::v1(),
    )
    .map_err(crate::Error::from)?;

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
            crate::Error::from(gen_core::Error::Unsupported(
                "chained_denoise_passes plan has no pass 0 for low_res_start".into(),
            ))
        })?;
        if low_res.k == 0 || low_res.k >= pass0.executed_steps {
            return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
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
fn run_mlx_chained_from_render_run(
    run: &gen_core::RenderRun<'_, '_>,
    chained_spec: &gen_core::ChainedDenoisePassesSpec,
    sampler_name: Option<&str>,
    ms: &dyn gen_core::sampling::ModelSampling,
    sigmas: &[f32],
    latents: Array,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    on_latent: impl FnMut(&Array, f32),
    mut predict: impl FnMut(&Array, f32) -> Result<Array>,
) -> Result<Array> {
    let provider_id = run.plan().provider_id();
    // Fail closed BEFORE pass 0 executes when a pass requires provider-specific hooks not present
    // in the generic `RenderRun` sampler adapter:
    // - `PixelRoundTrip` (requires VAE decode -> resize -> encode callback)
    // - geometry-changing `LatentResample` (requires rebuilding geometry-dependent conditioning/RoPE)
    // - `RouteSupplied` transition (requires route callback)
    // - non-empty per-pass `adapters` overrides (requires provider adapter-switching hook)
    for (idx, entry) in chained_spec.passes.iter().enumerate() {
        if !entry.adapters.is_empty() {
            return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                "{provider_id}: chained_denoise_passes pass {idx} specifies {} per-pass adapter override(s), which require a provider-aware chained pass hook",
                entry.adapters.len()
            ))));
        }
        match entry.resolved_transition(idx) {
            gen_core::ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
                return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {idx} PixelRoundTrip({width}x{height}) requires a shared VAE decode -> resize -> encode callback"
                ))));
            }
            gen_core::ChainedDenoiseTransitionMode::LatentResample {
                spatial_factor,
                temporal_factor,
            } if spatial_factor != (1, 1) || temporal_factor != 1 => {
                return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {idx} LatentResample(spatial={spatial_factor:?}, temporal={temporal_factor}) changes latent geometry and requires a geometry-aware chained pass hook to rebuild conditioning/RoPE tables"
                ))));
            }
            gen_core::ChainedDenoiseTransitionMode::RouteSupplied { route_key } => {
                return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {idx} RouteSupplied({route_key}) requires a provider-aware chained pass hook"
                ))));
            }
            _ => {}
        }
    }

    let runner_plan = compile_mlx_chained_plan_from_render_plan(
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
                    return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                        "{provider_id}: chained_denoise_passes pass 0 entry sigma {pass0_entry} differs from request sigma {base_sigma0} on a reference-conditioned render; initialize the starting latent via RenderRun::effective_chained_start_sigma"
                    ))));
                }
                if base_sigma0 > 0.0 {
                    let orig_dtype = latents.dtype();
                    let scaled = mlx_rs::ops::multiply(
                        &latents.as_dtype(Dtype::Float32)?,
                        scalar(pass0_entry / base_sigma0),
                    )?;
                    if orig_dtype == Dtype::Float32 {
                        scaled
                    } else {
                        scaled.as_dtype(orig_dtype)?
                    }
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

    run.begin_denoise_phase(0).map_err(crate::Error::from)?;
    let request_guidance = run.plan().guidance();
    let mut active_phase = 0usize;
    let mut noop_cb = NoopMlxChainedPassCallbacks;
    let shared_latent_hook: SharedMlxLatentHook<'_> =
        std::rc::Rc::new(std::cell::RefCell::new(on_latent));
    let (out, _report) = run_mlx_chained_denoise_plan_internal(
        &runner_plan,
        ms,
        latents,
        false,
        cancel,
        &[],
        Some(run),
        &mut active_phase,
        on_progress,
        Some(shared_latent_hook),
        &mut noop_cb,
        |pass, x, t| {
            let pass_overrides_guidance = pass
                .guidance
                .is_some_and(|g| (g - request_guidance).abs() > 1e-6);
            reset_active_chained_pass_guidance_consumed();
            let pred = predict(x, t)?;
            if pass_overrides_guidance && !take_active_chained_pass_guidance_consumed() {
                return Err(crate::Error::from(gen_core::Error::Unsupported(format!(
                    "{provider_id}: chained_denoise_passes pass {} overrides guidance={} (request guidance={request_guidance}), but the predictor closure did not consume per-pass guidance",
                    pass.pass_index,
                    pass.guidance.unwrap_or(request_guidance)
                ))));
            }
            Ok(pred)
        },
    )?;
    evaluate_and_end_denoise_phase(run, active_phase, &out, |arr| step_eval(&[arr]))?;
    for phase in (active_phase + 1)..run.plan().denoise_spans().len() {
        run.begin_denoise_phase(phase).map_err(crate::Error::from)?;
        evaluate_and_end_denoise_phase(run, phase, &out, |arr| step_eval(&[arr]))?;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_mlx_chained_denoise_plan_internal<'a, 'r, 'p, 'o, PredictFn, Cb>(
    plan: &gen_core::ChainedPassRunnerPlan,
    ms: &'a dyn gen_core::sampling::ModelSampling,
    initial_latent: Array,
    uses_global_rng: bool,
    cancel: &CancelFlag,
    runs: &[&gen_core::RenderRun<'_, '_>],
    phase_transition_run: Option<&'r gen_core::RenderRun<'p, 'o>>,
    active_render_phase: &'a mut usize,
    on_progress: &mut dyn FnMut(Progress),
    on_latent: Option<SharedMlxLatentHook<'a>>,
    callbacks: &'a mut Cb,
    predict: PredictFn,
) -> Result<(Array, gen_core::ChainedDenoiseExecutionReport)>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Array, f32) -> Result<Array> + 'a,
    Cb: MlxChainedPassCallbacks,
{
    let latent_dtype = initial_latent.dtype();
    let execute = || -> Result<(Array, gen_core::ChainedDenoiseExecutionReport)> {
        let mut hooks = SharedMlxChainedHooks {
            ms,
            base_seed: plan.base_seed,
            sample_index: plan.sample_index,
            uses_global_rng,
            total_outer_steps: plan.total_executed_outer_steps,
            phase_transition_run,
            active_render_phase,
            predict: std::rc::Rc::new(std::cell::RefCell::new(predict)),
            on_latent,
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
        .map_err(crate::Error::from)?;
        let latent = match final_state {
            gen_core::BoundaryState::XSigma(t)
            | gen_core::BoundaryState::CleanEstimate { latent: t, .. }
            | gen_core::BoundaryState::RouteSpecific { state: t, .. } => t,
        };
        crate::image_execution::policy(
            "chained_denoise_passes",
            serde_json::json!({
                "version": plan.version,
                "passes": plan.passes.len(),
                "total_executed_outer_steps": plan.total_executed_outer_steps,
            }),
        );
        crate::image_execution::with_output_index(plan.sample_index as usize, || {
            for pass in &plan.passes {
                let solver =
                    canonical_solver(Some(&pass.sampler), gen_core::sampling::Solver::Euler);
                crate::image_execution::sampled_native(
                    solver.name(),
                    &format!("{:?}", ms.prediction()),
                    latent_dtype,
                    pass.schedule.sigmas(),
                    pass.pass_seed,
                );
            }
        });
        crate::image_execution::chained_denoise(report.clone());
        Ok((latent, report))
    };
    if uses_global_rng {
        crate::driver::with_global_rng_trajectory(execute)
    } else {
        execute()
    }
}

/// Execute a compiled [`gen_core::ChainedPassRunnerPlan`] on MLX through
/// [`gen_core::execute_chained_pass_plan`] (`SW-7047`, `FEAT-2`, `PIPE-2..4`, `DEC-19`).
///
/// Automatically serializes global-RNG routes via [`crate::driver::with_global_rng_trajectory`]
/// when `uses_global_rng` is true.
#[allow(clippy::too_many_arguments)]
pub fn run_mlx_chained_denoise_plan<PredictFn, Cb>(
    plan: &gen_core::ChainedPassRunnerPlan,
    ms: &dyn gen_core::sampling::ModelSampling,
    initial_latent: Array,
    uses_global_rng: bool,
    cancel: &CancelFlag,
    runs: &[&gen_core::RenderRun<'_, '_>],
    on_progress: &mut dyn FnMut(Progress),
    callbacks: &mut Cb,
    predict: PredictFn,
) -> Result<(Array, gen_core::ChainedDenoiseExecutionReport)>
where
    PredictFn: FnMut(&gen_core::CompiledChainedPass, &Array, f32) -> Result<Array>,
    Cb: MlxChainedPassCallbacks,
{
    let mut active_phase = 0usize;
    run_mlx_chained_denoise_plan_internal(
        plan,
        ms,
        initial_latent,
        uses_global_rng,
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

/// Unified MLX planned denoise dispatch (`SW-7047`, `HOOK-5`):
/// - When `chained_plan` is `None`, runs the exact unchanged existing
///   [`run_curated_sampler_with_phase_transition_spans`] single-pass path with zero per-step
///   overhead and returns `(latent, None)`.
/// - When `chained_plan` is `Some(plan)`, delegates to [`run_mlx_chained_denoise_plan`] and
///   returns `(latent, Some(report))`.
#[allow(clippy::too_many_arguments)]
pub fn run_mlx_planned_denoise<SinglePredictFn, ChainedPredictFn, Cb>(
    chained_plan: Option<&gen_core::ChainedPassRunnerPlan>,
    run: SamplerRun<'_>,
    ms: &dyn gen_core::sampling::ModelSampling,
    latents: Array,
    spans: &[std::ops::Range<usize>],
    phase_scope: Option<&gen_core::RenderRun<'_, '_>>,
    on_latent: impl FnMut(&Array, f32),
    single_predict: SinglePredictFn,
    on_phase_boundary: Option<&mut MlxPhaseTransitionFn<'_>>,
    uses_global_rng: bool,
    chained_runs: &[&gen_core::RenderRun<'_, '_>],
    callbacks: &mut Cb,
    chained_predict: ChainedPredictFn,
) -> Result<(Array, Option<gen_core::ChainedDenoiseExecutionReport>)>
where
    SinglePredictFn: FnMut(&Array, f32) -> Result<Array>,
    ChainedPredictFn: FnMut(&gen_core::CompiledChainedPass, &Array, f32) -> Result<Array>,
    Cb: MlxChainedPassCallbacks,
{
    match chained_plan {
        None => {
            let out = run_curated_sampler_with_phase_transition_spans(
                run,
                ms,
                latents,
                spans,
                phase_scope,
                on_latent,
                single_predict,
                on_phase_boundary,
            )?;
            Ok((out, None))
        }
        Some(plan) => {
            let mut active_phase = 0usize;
            let shared_latent_hook: SharedMlxLatentHook<'_> =
                std::rc::Rc::new(std::cell::RefCell::new(on_latent));
            let (out, report) = run_mlx_chained_denoise_plan_internal(
                plan,
                ms,
                latents,
                uses_global_rng,
                run.cancel,
                chained_runs,
                None,
                &mut active_phase,
                run.on_progress,
                Some(shared_latent_hook),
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

    /// The planned (spans) FLOW path must record the same successful-sampling observation as the
    /// unscoped wrapper; without it a planned render's report is Unavailable. Tiny CPU-sized
    /// latent and a constant-velocity stand-in predictor: no model weights.
    #[test]
    fn flow_spans_path_records_the_sampling_observation() {
        use gen_core::{Capabilities, Modality, ModelDescriptor};
        let descriptor = ModelDescriptor {
            id: "spans_probe",
            family: "probe",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
        };
        let sigmas = [1.0_f32, 0.5, 0.0];
        let cancel = CancelFlag::new();
        let completed =
            crate::image_execution::complete_image_attempt(&descriptor, &cancel, || {
                // A provider always records its own quality policy; the probe stands in for it.
                crate::image_execution::policy("probe.decode", serde_json::json!("untiled"));
                let mut progress = |_: Progress| {};
                run_flow_sampler_with_latent_hook_spans(
                    SamplerRun {
                        sampler_name: Some("euler"),
                        sigmas: &sigmas,
                        seed: 31,
                        cancel: &cancel,
                        on_progress: &mut progress,
                    },
                    TimestepConvention::Sigma,
                    Array::from_slice(&[0.25_f32, -0.5], &[1, 2]),
                    &[0..1, 1..2],
                    None,
                    |_, _| {},
                    |x, _| Ok(x.multiply(Array::from_f32(0.0))?),
                )?;
                Ok(gen_core::GenerationOutput::Images(vec![gen_core::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                }]))
            })
            .unwrap();
        let report = completed
            .execution
            .resolved()
            .unwrap_or_else(|| panic!("unresolved: {:?}", completed.execution));
        let gen_core::generator::ExecutionRandomness::Draws { draws, .. } = &report.randomness
        else {
            panic!("draws")
        };
        assert_eq!(draws[0].seed, Some(31));
    }

    #[test]
    fn scoped_span_evaluates_final_output_before_leaving_its_phase() {
        use std::cell::{Cell, RefCell};
        use std::rc::Rc;

        use gen_core::render::{PackedImagePass, RenderPhaseIdentity};
        use gen_core::{
            Capabilities, GenerationRequest, MemoryPhase, Modality, ModelDescriptor, PhaseObserver,
            RenderPlan, RenderRun,
        };

        struct MockObserver {
            active: Rc<Cell<Option<usize>>>,
            events: Rc<RefCell<Vec<(usize, &'static str)>>>,
        }

        impl PhaseObserver for MockObserver {
            fn on_enter_phase(
                &mut self,
                phase: MemoryPhase,
                identity: &RenderPhaseIdentity,
            ) -> gen_core::Result<()> {
                if phase == MemoryPhase::Denoise {
                    assert!(self.active.replace(Some(identity.phase)).is_none());
                    self.events.borrow_mut().push((identity.phase, "enter"));
                }
                Ok(())
            }

            fn on_leave_phase(&mut self, phase: MemoryPhase) -> gen_core::Result<()> {
                if phase == MemoryPhase::Denoise {
                    let phase = self.active.take().expect("denoise phase active");
                    self.events.borrow_mut().push((phase, "leave"));
                }
                Ok(())
            }
        }

        let request = GenerationRequest::default();
        let descriptor = ModelDescriptor {
            id: "scope_fixture",
            backend: "mock",
            family: "test",
            modality: Modality::Image,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
        };
        let plan = RenderPlan::base_image(
            &descriptor,
            &request,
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
        let active = Rc::new(Cell::new(None));
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut observer = MockObserver {
            active: active.clone(),
            events: events.clone(),
        };
        let run = RenderRun::with_phase_observer(&plan, &request.cancel, Some(&mut observer));
        run.encode(|| Ok::<_, crate::Error>(())).unwrap();
        run.images_with_denoise_phases(
            &mut |_| {},
            Ok::<_, crate::Error>,
            |_, _, _| {
                for phase in 0..2 {
                    run.begin_denoise_phase(phase).map_err(crate::Error::from)?;
                    evaluate_and_end_denoise_phase(&run, phase, &phase, |output| {
                        assert_eq!(active.get(), Some(phase));
                        events.borrow_mut().push((*output, "evaluate"));
                        Ok(())
                    })?;
                }
                Ok::<_, crate::Error>(())
            },
            |_, _, _| Ok::<_, crate::Error>(()),
        )
        .unwrap();
        assert_eq!(active.get(), None);
        assert_eq!(
            *events.borrow(),
            [
                (0, "enter"),
                (0, "evaluate"),
                (0, "leave"),
                (1, "enter"),
                (1, "evaluate"),
                (1, "leave"),
            ]
        );
    }

    fn sdxl_sched() -> AlphaSchedule {
        AlphaSchedule::scaled_linear(1000, 0.00085, 0.012)
    }

    fn scalar1(v: f32) -> Array {
        Array::from_slice(&[v], &[1])
    }
    fn val(a: &Array) -> f32 {
        a.as_dtype(Dtype::Float32).unwrap().as_slice::<f32>()[0]
    }

    #[test]
    fn samplers_report_step_count() {
        let lcm = LcmSampler::new(sdxl_sched(), 1000, 50, 4, Dtype::Float32, 0);
        assert_eq!(lcm.num_steps(), 4);
        let light = LightningSampler::new(&sdxl_sched(), 1000, 2, Dtype::Float32);
        assert_eq!(light.num_steps(), 2);
        let tcd = TcdSampler::new(sdxl_sched(), 1000, 50, 8, 0.0, Dtype::Float32, 0);
        assert_eq!(tcd.num_steps(), 8);
    }

    // The per-step tensor application reproduces the diffusers scalars via the neutral coefficients
    // (the same references the gen_core::sampling policy goldens assert, now through MLX arrays).
    #[test]
    fn lcm_step0_denoised_matches_diffusers() {
        let s = LcmSampler::new(sdxl_sched(), 1000, 50, 4, Dtype::Float32, 0);
        let d = s.denoised(&scalar1(0.7), &scalar1(0.3), 0).unwrap();
        assert!((val(&d) - (-5.835_607)).abs() < 1e-3, "got {}", val(&d));
    }

    #[test]
    fn lightning_step0_matches_diffusers() {
        let s = LightningSampler::new(&sdxl_sched(), 1000, 4, Dtype::Float32);
        let scaled = s.scale_model_input(&scalar1(0.3), 0).unwrap();
        assert!(
            (val(&scaled) - 0.020_479_47).abs() < 1e-4,
            "scaled {}",
            val(&scaled)
        );
        let prev = s.step(&scalar1(0.7), &scalar1(0.3), 0).unwrap();
        assert!(
            (val(&prev) - (-7.073_041)).abs() < 1e-3,
            "prev {}",
            val(&prev)
        );
    }

    #[test]
    fn tcd_eta0_step0_pred_noised_matches_diffusers() {
        let s = TcdSampler::new(sdxl_sched(), 1000, 50, 4, 0.0, Dtype::Float32, 0);
        let pn = s.pred_noised(&scalar1(0.7), &scalar1(0.3), 0).unwrap();
        assert!((val(&pn) - (-0.651_963_8)).abs() < 1e-4, "got {}", val(&pn));
    }

    // Flow-match (FLUX): the sampler must reproduce the proven inline FLUX loop `x + v·(σ_{i+1}−σ_i)`
    // exactly, with `timestep(i)=σ_i` and `num_steps = len-1`. Schnell-style 4-step linear sigmas.
    #[test]
    fn flow_match_step_matches_inline_euler() {
        let sigmas = vec![1.0_f32, 0.75, 0.5, 0.25, 0.0];
        let s = FlowMatchSampler::new(sigmas.clone());
        assert_eq!(s.num_steps(), 4);
        for (i, &sig) in sigmas.iter().take(4).enumerate() {
            assert_eq!(s.timestep(i), sig);
        }
        // step 0: x=0.3, v=0.7 → 0.3 + 0.7·(0.75−1.0) = 0.125 (the exact inline-loop arithmetic).
        let out = s.step(&scalar1(0.7), &scalar1(0.3), 0).unwrap();
        assert!((val(&out) - 0.125).abs() < 1e-6, "got {}", val(&out));
        // last step integrates to σ=0: dt = 0.0 − 0.25 = −0.25.
        let last = s.step(&scalar1(0.4), &scalar1(0.2), 3).unwrap();
        assert!(
            (val(&last) - (0.2 - 0.1)).abs() < 1e-6,
            "got {}",
            val(&last)
        );
    }

    #[test]
    fn flow_match_initial_noise_is_unit_identity_f32() {
        let s = FlowMatchSampler::new(vec![1.0_f32, 0.5, 0.0]);
        let n = Array::from_slice(&[0.3_f32, -0.7, 1.1], &[3]);
        let scaled = s.scale_initial_noise(&n).unwrap();
        // init_noise_sigma = 1 → identity (×1), dtype f32.
        assert_eq!(scaled.dtype(), Dtype::Float32);
        let got = scaled.as_slice::<f32>();
        for (a, b) in got.iter().zip([0.3_f32, -0.7, 1.1]) {
            assert!((a - b).abs() < 1e-7);
        }
    }

    #[test]
    fn step_progress_callback_can_cancel_before_model_evaluation() {
        let cancel = CancelFlag::new();
        let callback_cancel = cancel.clone();
        let result = step_gate(
            &cancel,
            &mut |progress| {
                assert!(matches!(
                    progress,
                    Progress::Step {
                        current: 1,
                        total: 1
                    }
                ));
                callback_cancel.cancel();
            },
            &[1.0, 0.0],
            1,
            1.0,
        );
        assert!(matches!(result, Err(gen_core::Error::Canceled)));
    }

    // --- Unified framework backend: MlxLatentOps (epic 7114 P2, sc-7118) ---------------------------

    use gen_core::sampling::{
        build_flow_sigmas, compute_mu, denoise, image_seq_len, Euler, FlowModelSampling, Sampler,
    };
    use mlx_rs::ops::eq;

    fn arr(v: &[f32]) -> Array {
        Array::from_slice(v, &[v.len() as i32])
    }
    fn arrays_eq(a: &Array, b: &Array) -> bool {
        eq(a, b).unwrap().all(None).unwrap().item::<bool>()
    }
    /// A reference flow velocity model `v = 0.3·x + 0.1` over MLX (matches the gen-core byte-equiv).
    fn stub_velocity(xin: &Array) -> Result<Array> {
        Ok(add(&multiply(xin, scalar(0.3))?, scalar(0.1))?)
    }

    #[test]
    fn mlx_latent_ops_scale_add_sub() {
        let ops = MlxLatentOps;
        let a = arr(&[1.0, 2.0, 3.0]);
        let b = arr(&[0.5, -1.0, 4.0]);
        assert!(arrays_eq(
            &ops.scale(&a, 2.0).unwrap(),
            &arr(&[2.0, 4.0, 6.0])
        ));
        // scale by 1.0 is a byte-identical clone (no kernel).
        assert!(arrays_eq(&ops.scale(&a, 1.0).unwrap(), &a));
        assert!(arrays_eq(&ops.add(&a, &b).unwrap(), &arr(&[1.5, 1.0, 7.0])));
        assert!(arrays_eq(
            &ops.sub(&a, &b).unwrap(),
            &arr(&[0.5, 3.0, -1.0])
        ));
    }

    #[test]
    fn mlx_axpy_a1_is_byte_identical_to_legacy_branch() {
        // axpy(1.0, x, b, y) must equal `x + y·b` exactly (the apply_step byte-parity branch).
        let ops = MlxLatentOps;
        let x = arr(&[0.3, -1.2, 2.5]);
        let y = arr(&[0.7, 0.1, -0.4]);
        let got = ops.axpy(1.0, &x, 0.25, &y).unwrap();
        let want = add(&x, multiply(&y, scalar(0.25)).unwrap()).unwrap();
        assert!(arrays_eq(&got, &want), "axpy a=1 not byte-identical");
        // General a: 2·x + (−3)·y.
        let got2 = ops.axpy(2.0, &x, -3.0, &y).unwrap();
        let want2 = add(
            multiply(&x, scalar(2.0)).unwrap(),
            multiply(&y, scalar(-3.0)).unwrap(),
        )
        .unwrap();
        assert!(arrays_eq(&got2, &want2));
    }

    #[test]
    fn mlx_randn_like_is_deterministic_shaped_and_seed_keyed() {
        let ops = MlxLatentOps;
        let x = arr(&[0.0, 0.0, 0.0, 0.0, 0.0]);
        let a = ops.randn_like(&x, 42, 0).unwrap();
        assert_eq!(a.shape(), &[5]);
        assert!(arrays_eq(&a, &ops.randn_like(&x, 42, 0).unwrap()));
        assert!(!arrays_eq(&a, &ops.randn_like(&x, 42, 1).unwrap()));
        assert!(!arrays_eq(&a, &ops.randn_like(&x, 43, 0).unwrap()));
    }

    #[test]
    fn mlx_unified_euler_matches_legacy_flowmatch() {
        // The N1 proof on the real backend: gen-core Euler over MlxLatentOps + a FLOW ModelSampling
        // reproduces the legacy FlowMatchSampler trajectory (same stub velocity, same sigmas).
        let ops = MlxLatentOps;
        let sigmas = build_flow_sigmas(8, compute_mu(image_seq_len(1024, 1024), 8));
        let x_init = arr(&[0.3, -1.1, 2.0, 0.05, -0.4, 1.7]);

        // Legacy FlowMatchSampler path (the byte-parity apply_step).
        let legacy_sampler = FlowMatchSampler::new(sigmas.clone());
        let mut legacy = x_init.clone();
        for i in 0..legacy_sampler.num_steps() {
            let v = stub_velocity(&legacy).unwrap(); // c_in=1 -> model input = x
            legacy = legacy_sampler.step(&v, &legacy, i).unwrap();
        }

        // Unified Euler over MlxLatentOps.
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let mut dn = |x: &Array, s: f32| {
            denoise(&ops, &ms, x, s, |xin, _t| {
                stub_velocity(xin).map_err(Into::into)
            })
        };
        let unified = Euler
            .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, 0)
            .unwrap();

        let (lg, un) = (legacy.as_slice::<f32>(), unified.as_slice::<f32>());
        let max = lg
            .iter()
            .zip(un)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max < 1e-4,
            "unified Euler diverged from legacy FlowMatch: {max:e}"
        );
    }

    #[test]
    fn mlx_drives_every_curated_solver_to_finite_output() {
        // The P2 deliverable: every gen-core curated sampler runs end-to-end over mlx_rs::Array.
        let ops = MlxLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = build_flow_sigmas(6, compute_mu(image_seq_len(512, 512), 6));
        let x_init = arr(&[0.2, -0.5, 1.0, 0.3]);
        for name in [
            "euler",
            "euler_ancestral",
            "heun",
            "dpmpp_2m",
            "dpmpp_sde",
            "uni_pc",
            "lcm",
            "ddim",
        ] {
            let sampler =
                gen_core::sampling::sampler_by_name::<MlxLatentOps>(name).expect("known solver");
            let mut dn = |x: &Array, s: f32| {
                denoise(&ops, &ms, x, s, |xin, _t| {
                    stub_velocity(xin).map_err(Into::into)
                })
            };
            let out = sampler
                .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, 7)
                .unwrap();
            assert!(
                out.as_slice::<f32>().iter().all(|v| v.is_finite()),
                "{name} produced non-finite output"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn flow_driver_inert_spans_preserve_every_solver_output_and_progress() {
        const CHILD: &str = "MLX_GEN_INERT_SPAN_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "sampler::tests::flow_driver_inert_spans_preserve_every_solver_output_and_progress",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        let sigmas = [0.96, 0.77, 0.59, 0.34, 0.17, 0.0];
        let initial = arr(&[0.2, -0.5, 1.0, 0.3]);
        for solver in gen_core::sampling::Solver::ALL {
            let cancel = CancelFlag::new();
            let mut expected_progress = Vec::new();
            let mut expected_predict = Vec::new();
            let mut expected_latent = Vec::new();
            let expected = run_flow_sampler_with_latent_hook(
                SamplerRun {
                    sampler_name: Some(solver.name()),
                    sigmas: &sigmas,
                    seed: 104729,
                    cancel: &cancel,
                    on_progress: &mut |event| {
                        if let Progress::Step { current, total } = event {
                            expected_progress.push((current, total));
                        }
                    },
                },
                TimestepConvention::Sigma,
                initial.clone(),
                |x, sigma| expected_latent.push((sigma.to_bits(), x.as_slice::<f32>().to_vec())),
                |x, timestep| {
                    expected_predict.push((timestep.to_bits(), x.as_slice::<f32>().to_vec()));
                    stub_velocity(x)
                },
            )
            .unwrap();
            let mut split_progress = Vec::new();
            let mut split_predict = Vec::new();
            let mut split_latent = Vec::new();
            let split = run_flow_sampler_with_latent_hook_spans(
                SamplerRun {
                    sampler_name: Some(solver.name()),
                    sigmas: &sigmas,
                    seed: 104729,
                    cancel: &cancel,
                    on_progress: &mut |event| {
                        if let Progress::Step { current, total } = event {
                            split_progress.push((current, total));
                        }
                    },
                },
                TimestepConvention::Sigma,
                initial.clone(),
                &[0..2, 2..4, 4..5],
                None,
                |x, sigma| split_latent.push((sigma.to_bits(), x.as_slice::<f32>().to_vec())),
                |x, timestep| {
                    split_predict.push((timestep.to_bits(), x.as_slice::<f32>().to_vec()));
                    stub_velocity(x)
                },
            )
            .unwrap();
            assert_eq!(
                split.as_slice::<f32>(),
                expected.as_slice::<f32>(),
                "{}",
                solver.name()
            );
            assert_eq!(
                split_progress,
                expected_progress,
                "{} progress",
                solver.name()
            );
            assert_eq!(
                split_predict,
                expected_predict,
                "{} callbacks",
                solver.name()
            );
            assert_eq!(split_latent, expected_latent, "{} previews", solver.name());
            assert_eq!(
                split_latent.len(),
                sigmas.len() - 1,
                "{} preview count",
                solver.name()
            );
        }
    }

    // --- Keystone: run_curated_sampler drives ε/DDPM (Discrete) + v-pred (EDM), not just FLOW --------

    use gen_core::sampling::{DiscreteModelSampling, EdmModelSampling};

    /// `run_curated_sampler` over a `DiscreteModelSampling` (ε prediction) with `euler` reproduces the
    /// legacy Kolors/diffusers Euler step `x + ε·(σ_{i+1} − σ_i)` EXACTLY: for a constant ε field the
    /// rectified integral is `x_init − ε·σ_0`. This is the keystone equivalence the DDPM cohort's curated
    /// path relies on (the `to_d` round-trip cancels: `d = (x − (x − σ·ε))/σ = ε`).
    #[test]
    fn run_curated_sampler_eps_euler_matches_legacy_discrete_step() {
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        // A descending σ schedule (length steps+1, trailing 0) — not the native table, any valid ramp.
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.5, 0.0];
        let x_init = arr(&[0.3, -1.1, 2.0]);
        // A constant-ε "model" (ignores the scaled input) — the linear field a consistent solver hits
        // exactly. eps must be returned in the EPS sense (the closure yields the raw model output).
        let eps = [0.7_f32, -0.2, 0.4];
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_curated_sampler(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 0,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            &ms,
            x_init.clone(),
            |_xin, _t| Ok(arr(&eps)),
        )
        .unwrap();
        let got = out.as_slice::<f32>();
        let xi = x_init.as_slice::<f32>();
        for ((g, &x0), &e) in got.iter().zip(xi).zip(&eps) {
            let want = x0 - e * sigmas[0]; // x_init − ε·σ_0
            assert!((g - want).abs() < 2e-3, "eps euler: got {g} want {want}");
        }
    }

    /// iOS: every solver step boundary (and the final advancement) is a checked quantum before it
    /// materializes, priced by the shared latent-sized allowance; a refusal stops the denoise before
    /// the next model eval. Off device it is exactly the unguarded eval (byte-identical output).
    #[cfg(target_os = "macos")]
    #[test]
    fn curated_solver_step_guards_preserve_parity_and_refuse_before_evaluation() {
        const CHILD: &str = "MLX_GEN_SAMPLER_STEP_QUANTUM_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "sampler::tests::curated_solver_step_guards_preserve_parity_and_refuse_before_evaluation",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        use crate::ios_quantum::{
            with_cpu_diagnostic_headroom, with_cpu_diagnostic_observer, QuantumEvent,
        };
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
        let x_init = arr(&[0.3, -1.1, 2.0, 0.5]);
        let eps = [0.7_f32, -0.2, 0.4, 0.1];
        let calls = std::cell::Cell::new(0);
        let run = || {
            let cancel = CancelFlag::new();
            run_curated_sampler(
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &sigmas,
                    seed: 0,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &ms,
                x_init.clone(),
                |_xin, _t| {
                    calls.set(calls.get() + 1);
                    Ok(arr(&eps))
                },
            )
        };
        let host = run().unwrap();
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = seen.clone();
        let guarded = with_cpu_diagnostic_headroom(1 << 30, || {
            with_cpu_diagnostic_observer(move |e| sink.borrow_mut().push(e.clone()), run)
        })
        .unwrap();
        assert_eq!(guarded.as_slice::<f32>(), host.as_slice::<f32>());
        let checks: Vec<u64> = seen
            .borrow()
            .iter()
            .filter_map(|e| match e {
                QuantumEvent::Checked { label, scratch } if label == SAMPLER_STEP_QUANTUM => {
                    Some(*scratch)
                }
                _ => None,
            })
            .collect();
        // One boundary per model eval (4 steps) plus the final advancement, each 16 latent buffers.
        assert_eq!(checks, vec![16 * 4 * 4; 5]);
        // A refusal stops before the next model eval.
        calls.set(0);
        let _ = crate::ios_quantum::take_refusal();
        assert!(with_cpu_diagnostic_headroom(0, run).is_err());
        assert_eq!(
            crate::ios_quantum::take_refusal().unwrap().label,
            SAMPLER_STEP_QUANTUM
        );
        assert_eq!(calls.get(), 0, "no model eval past the refused boundary");
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "expensive fixture capture; run through the selected iOS capture workflow"]
    fn curated_solver_steps_are_guarded_quanta() {
        const CHILD: &str = "MLX_GEN_SAMPLER_STEP_CAPTURE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "sampler::tests::curated_solver_steps_are_guarded_quanta",
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("IOS_CAPTURE_IN_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        let x = arr(&[0.3, -1.1, 2.0, 0.5]);
        let eps = [0.7_f32, -0.2, 0.4, 0.1];
        let measured = crate::ios_quantum::measured_peak_bytes(|| {
            let d = mlx_rs::ops::multiply(arr(&eps), Array::from_f32(-4.0))?;
            Ok(vec![mlx_rs::ops::add(&x, &d)?])
        })
        .unwrap();
        assert!(16 * 4 * 4 >= measured, "{measured}");
        eprintln!(
            "IOS_CAPTURE_BODY_COMPLETED sampler::tests::curated_solver_steps_are_guarded_quanta"
        );
    }

    #[test]
    fn raw_latent_hook_observes_only_heun_outer_step_sigmas() {
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
        let mut observed = Vec::new();
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        run_curated_sampler_with_latent_hook(
            SamplerRun {
                sampler_name: Some("heun"),
                sigmas: &sigmas,
                seed: 0,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            &ms,
            arr(&[0.3, -1.1, 2.0]),
            |_latent, sigma| observed.push(sigma),
            |_xin, _t| Ok(arr(&[0.7, -0.2, 0.4])),
        )
        .unwrap();
        assert_eq!(observed, sigmas[..4]);
    }

    #[test]
    fn raw_latent_hook_suppresses_dpmpp_sde_midpoint_evaluations() {
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
        let mut observed = Vec::new();
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        run_curated_sampler_with_latent_hook(
            SamplerRun {
                sampler_name: Some("dpmpp_sde"),
                sigmas: &sigmas,
                seed: 7,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            &ms,
            arr(&[0.3, -1.1, 2.0]),
            |_latent, sigma| observed.push(sigma),
            |_xin, _t| Ok(arr(&[0.7, -0.2, 0.4])),
        )
        .unwrap();
        assert_eq!(observed, sigmas[..4]);
    }

    #[test]
    fn curated_legacy_wrapper_matches_explicit_inert_hook_exactly() {
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
        let init = arr(&[0.3, -1.1, 2.0]);
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let legacy = run_curated_sampler(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 42,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            &ms,
            init.clone(),
            |_xin, _t| Ok(arr(&[0.7, -0.2, 0.4])),
        )
        .unwrap();
        let mut progress = |_p: Progress| {};
        let explicit = run_curated_sampler_with_latent_hook(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 42,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            &ms,
            init,
            |_, _| {},
            |_xin, _t| Ok(arr(&[0.7, -0.2, 0.4])),
        )
        .unwrap();
        assert_eq!(legacy.as_slice::<f32>(), explicit.as_slice::<f32>());
    }

    #[test]
    fn flow_hook_observes_outer_steps_and_inert_wrapper_is_exact() {
        let sigmas = vec![1.0_f32, 0.75, 0.5, 0.25, 0.0];
        let init = arr(&[0.3, -1.1, 2.0]);
        let cancel = CancelFlag::new();

        for solver in ["heun", "dpmpp_sde"] {
            let mut observed = Vec::new();
            let mut progress = |_p: Progress| {};
            run_flow_sampler_with_latent_hook(
                SamplerRun {
                    sampler_name: Some(solver),
                    sigmas: &sigmas,
                    seed: 7,
                    cancel: &cancel,
                    on_progress: &mut progress,
                },
                TimestepConvention::Sigma,
                init.clone(),
                |_latent, sigma| observed.push(sigma),
                |_xin, _t| Ok(arr(&[0.7, -0.2, 0.4])),
            )
            .unwrap();
            assert_eq!(observed, sigmas[..4], "{solver} leaked an inner evaluation");
        }

        let mut progress = |_p: Progress| {};
        let legacy = run_flow_sampler(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 42,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            TimestepConvention::Sigma,
            init.clone(),
            |_xin, _t| Ok(arr(&[0.7, -0.2, 0.4])),
        )
        .unwrap();
        let mut progress = |_p: Progress| {};
        let explicit = run_flow_sampler_with_latent_hook(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 42,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            TimestepConvention::Sigma,
            init,
            |_, _| {},
            |_xin, _t| Ok(arr(&[0.7, -0.2, 0.4])),
        )
        .unwrap();
        assert_eq!(legacy.as_slice::<f32>(), explicit.as_slice::<f32>());
    }

    #[test]
    fn cfgpp_legacy_wrapper_matches_explicit_inert_hook_exactly() {
        let sched = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
        let ms = DiscreteModelSampling::sdxl(&sched);
        let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
        let init = arr(&[0.3, -1.1, 2.0]);
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let legacy = run_cfgpp_sampler(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 0,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            &ms,
            init.clone(),
            |_xin, _t| Ok((arr(&[0.7, -0.2, 0.4]), arr(&[0.1, 0.2, -0.1]))),
        )
        .unwrap();
        let mut progress = |_p: Progress| {};
        let explicit = run_cfgpp_sampler_with_latent_hook(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 0,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            &ms,
            init,
            |_, _| {},
            |_xin, _t| Ok((arr(&[0.7, -0.2, 0.4]), arr(&[0.1, 0.2, -0.1]))),
        )
        .unwrap();
        assert_eq!(legacy.as_slice::<f32>(), explicit.as_slice::<f32>());
    }

    /// `run_av_curated_sampler` drives LTX's joint two-stream (video+audio) FLOW denoise: the curated
    /// Euler over `MlxAvLatentOps` integrates BOTH streams, and for a constant per-stream velocity it
    /// lands exactly on `x_init − v·σ_0` per stream (the rectified-flow integral) — proving the
    /// two-stream `LatentOps` + driver reproduce the legacy per-stream `euler_step`.
    #[test]
    fn run_av_curated_sampler_euler_matches_legacy_per_stream() {
        let sigmas = vec![1.0_f32, 0.75, 0.5, 0.25, 0.0];
        let v_video = [0.7_f32, -0.2, 0.4];
        let v_audio = [0.1_f32, 0.5];
        let init = AvLatents {
            video: arr(&[0.3, -1.1, 2.0]),
            audio: arr(&[0.05, -0.4]),
        };
        let cancel = CancelFlag::new();
        let mut progress = |_p: Progress| {};
        let out = run_av_curated_sampler(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 0,
                cancel: &cancel,
                on_progress: &mut progress,
            },
            init,
            |_x, _sigma| {
                Ok(AvLatents {
                    video: arr(&v_video),
                    audio: arr(&v_audio),
                })
            },
        )
        .unwrap();
        let (gv, ga) = (out.video.as_slice::<f32>(), out.audio.as_slice::<f32>());
        for ((g, &x0), &v) in gv.iter().zip(&[0.3_f32, -1.1, 2.0]).zip(&v_video) {
            assert!((g - (x0 - v * sigmas[0])).abs() < 2e-3, "video: got {g}");
        }
        for ((g, &x0), &v) in ga.iter().zip(&[0.05_f32, -0.4]).zip(&v_audio) {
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
                video: arr(&[0.2, -0.5, 1.0, 0.3]),
                audio: arr(&[0.1, -0.2]),
            };
            let out = run_av_curated_sampler(
                SamplerRun {
                    sampler_name: Some(name),
                    sigmas: &sigmas,
                    seed: 7,
                    cancel: &cancel,
                    on_progress: &mut progress,
                },
                init,
                |x, _s| {
                    Ok(AvLatents {
                        video: multiply(&x.video, scalar(0.2))?,
                        audio: multiply(&x.audio, scalar(0.2))?,
                    })
                },
            )
            .unwrap();
            assert!(
                out.video.as_slice::<f32>().iter().all(|v| v.is_finite())
                    && out.audio.as_slice::<f32>().iter().all(|v| v.is_finite()),
                "{name} (AV two-stream) produced non-finite output"
            );
        }
    }

    /// `run_curated_sampler` drives a v-prediction `EdmModelSampling` (SVD's contract) to finite output
    /// over every curated solver — proving the keystone is prediction-type-agnostic (the V `x0`
    /// recombination flows through `MlxLatentOps`).
    #[test]
    fn run_curated_sampler_v_prediction_edm_is_finite_every_solver() {
        let ms = EdmModelSampling::svd();
        // A short EDM-range descending schedule (σ_max≈700 down to 0), any valid ramp.
        let sigmas = vec![80.0_f32, 20.0, 5.0, 1.0, 0.2, 0.0];
        let x_init = arr(&[0.2, -0.5, 1.0, 0.3]);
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
                SamplerRun {
                    sampler_name: Some(name),
                    sigmas: &sigmas,
                    seed: 7,
                    cancel: &cancel,
                    on_progress: &mut progress,
                },
                &ms,
                x_init.clone(),
                // A mild v "model": v = 0.1·x_in (the input is c_in-scaled, keeping it bounded).
                |xin, _t| Ok(multiply(xin, scalar(0.1))?),
            )
            .unwrap();
            assert!(
                out.as_slice::<f32>().iter().all(|v| v.is_finite()),
                "{name} (v-pred/EDM) produced non-finite output"
            );
        }
    }
}

/// Real-backend (MLX `Array`) parity for the gen-core guidance library over [`MlxLatentOps`]
/// (sc-7439). Proves the trait impl reproduces the bespoke (since-retired) Lens/Bernini MLX combine
/// and the `apg @ eta=1/nt=0/no-momentum == cfg` invariant on real `Array`, not just
/// `CpuLatentOps`.
#[cfg(test)]
mod guidance_ops_tests {
    use super::*;
    use crate::testing::max_abs_diff;
    use gen_core::guidance::{cfg, cfg_rescale, normalized_guidance};

    fn t(data: &[f32], shape: &[i32]) -> Array {
        Array::from_slice(data, shape)
    }

    /// A [B=1, seq=2, C=3] cond/uncond pair (per-token channel-axis geometry, the Lens case).
    fn pair() -> (Array, Array) {
        let cond = t(&[3.0, 4.0, 0.0, 1.0, 2.0, 2.0], &[1, 2, 3]);
        let uncond = t(&[0.5, -1.0, 0.25, 0.1, 0.3, -0.2], &[1, 2, 3]);
        (cond, uncond)
    }

    #[test]
    fn cfg_matches_hand_combine() {
        let ops = MlxLatentOps;
        let (cond, uncond) = pair();
        let got = cfg(&ops, &cond, &uncond, 4.0).unwrap();
        let want = add(
            &uncond,
            multiply(subtract(&cond, &uncond).unwrap(), scalar(4.0)).unwrap(),
        )
        .unwrap();
        assert!(
            max_abs_diff(&got, &want) < 1e-4,
            "cfg over MLX != hand combine"
        );
    }

    /// sc-7443 enabler: with the dtype-preserving `MlxLatentOps::axpy`/`scale`, gen-core `cfg` over a
    /// half-precision (fp16 / bf16) cond/uncond pair reproduces the bespoke engine combine
    /// `uncond + scalar(scale).as_dtype(eps)·(cond − uncond)` (the SDXL/Chroma/Z-Image form) **byte-for-byte
    /// AND keeps the result in the input dtype** — no f32 promotion. This is the N1 proof the unified
    /// combine is a drop-in for the half-precision image cohort. (Without the dtype-preserving change the
    /// f32 `scalar()` would promote the result to f32 and the dtype assert below would fail.)
    #[test]
    fn cfg_half_precision_is_byte_identical_and_preserves_dtype() {
        let ops = MlxLatentOps;
        let (cond_f32, uncond_f32) = pair();
        let cfg_scale = 7.5f32;
        for dt in [Dtype::Float16, Dtype::Bfloat16] {
            let cond = cond_f32.as_dtype(dt).unwrap();
            let uncond = uncond_f32.as_dtype(dt).unwrap();
            // Bespoke engine combine: the scale cast to the eps dtype (SDXL `denoise_core` form).
            let cfg_s = scalar(cfg_scale).as_dtype(dt).unwrap();
            let want = add(
                &uncond,
                multiply(subtract(&cond, &uncond).unwrap(), &cfg_s).unwrap(),
            )
            .unwrap();
            // The unified gen-core path (what sc-7443 routes the cohort through).
            let got = cfg(&ops, &cond, &uncond, cfg_scale).unwrap();
            assert_eq!(
                got.dtype(),
                dt,
                "{dt:?}: cfg must preserve dtype (no f32 promotion)"
            );
            assert_eq!(
                max_abs_diff(&got, &want),
                0.0,
                "{dt:?}: gen-core cfg != bespoke half-precision combine"
            );
        }
    }

    /// gen-core `cfg_rescale` over MLX == the bespoke Lens formula (per-token channel-axis rescale).
    #[test]
    fn cfg_rescale_matches_lens_formula() {
        let ops = MlxLatentOps;
        let (cond, uncond) = pair();
        let shape = [1usize, 2, 3];
        let got = cfg_rescale(&ops, &cond, &uncond, 2.0, &shape, &[-1]).unwrap();
        // Hand-rolled Lens reference (mlx-gen-lens/src/schedule.rs): comb rescaled to ‖cond‖/‖comb‖.
        let comb = add(
            &uncond,
            multiply(subtract(&cond, &uncond).unwrap(), scalar(2.0)).unwrap(),
        )
        .unwrap();
        let norm =
            |x: &Array| sqrt(sum_axes(multiply(x, x).unwrap(), &[-1], true).unwrap()).unwrap();
        let cond_norm = norm(&cond);
        let comb_norm = norm(&comb);
        let ratio = divide(&cond_norm, maximum(&comb_norm, scalar(1e-12)).unwrap()).unwrap();
        // comb_norm > 0 for this pair, so the where-guard is a no-op → want = comb · ratio.
        let want = multiply(&comb, &ratio).unwrap();
        assert!(
            max_abs_diff(&got, &want) < 1e-4,
            "cfg_rescale over MLX != Lens formula"
        );
    }

    /// The Bernini invariant on real `Array`: APG at eta=1, nt=0, no momentum == plain CFG.
    #[test]
    fn apg_reduces_to_cfg_on_mlx() {
        let ops = MlxLatentOps;
        let (cond, uncond) = pair();
        let shape = [1usize, 2, 3];
        let got =
            normalized_guidance(&ops, &cond, &uncond, 4.0, None, 1.0, 0.0, &shape, &[-1]).unwrap();
        let want = cfg(&ops, &cond, &uncond, 4.0).unwrap();
        assert!(
            max_abs_diff(&got, &want) < 1e-4,
            "apg(eta=1,nt=0) over MLX != cfg"
        );
    }

    /// eta=0 ⇒ the APG delta is orthogonal to the conditional base: (nd · cond) per token ≈ 0.
    #[test]
    fn apg_eta0_is_orthogonal_on_mlx() {
        let ops = MlxLatentOps;
        let (cond, uncond) = pair();
        let shape = [1usize, 2, 3];
        // scale=1 so nd is recovered as (got − uncond); eta=0, nt=0.
        let got =
            normalized_guidance(&ops, &cond, &uncond, 1.0, None, 0.0, 0.0, &shape, &[-1]).unwrap();
        let nd = subtract(&got, &uncond).unwrap();
        let dot = sum_axes(multiply(&nd, &cond).unwrap(), &[-1], true).unwrap();
        let zeros = Array::zeros::<f32>(dot.shape()).unwrap();
        assert!(
            max_abs_diff(&dot, &zeros) < 1e-3,
            "eta=0 not orthogonal to cond on MLX"
        );
    }

    #[test]
    fn sw7047_mlx_chained_runner_executes_low_res_hires_cancel_cleanup_and_guidance_operator() {
        use gen_core::{
            ChainedDenoisePassEntry, ChainedDenoisePassesFeature, ChainedDenoisePassesSpec,
            ChainedDenoiseTransitionMode, ChainedPassRunnerPlan, ComposedPassPlan,
            ComposedRenderPlan, FeatureInvocation, FeatureParameters, FeatureRegistry,
            FeatureRouteStructure, HiresFixFeature, LowResStartFeature, Modality,
            Pass0ConditioningRequirement, WholeJobWorkLimits,
        };

        let route = FeatureRouteStructure {
            route_id: "mlx_sw7047_fixture".into(),
            family: "flux".into(),
            backend: "mlx".into(),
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

        let runner_plan = ChainedPassRunnerPlan::compile_from_composed(&composed, 888, 0).unwrap();
        assert_eq!(runner_plan.passes.len(), 3);
        assert_eq!(runner_plan.passes[0].slices.len(), 2);
        assert_eq!(runner_plan.passes[1].slices.len(), 1);
        assert_eq!(runner_plan.passes[2].slices.len(), 1);
        assert_eq!(runner_plan.total_executed_outer_steps, 8);

        struct MockMlxCallbacks {
            log: Vec<String>,
            pixel_round_trip_dims: Vec<(u32, u32)>,
        }
        impl MlxChainedPassCallbacks for MockMlxCallbacks {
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
                x0: Array,
                width: u32,
                height: u32,
            ) -> Result<Array> {
                self.pixel_round_trip_dims.push((width, height));
                let target_h = (height / 8) as usize;
                let target_w = (width / 8) as usize;
                let x0_f32 = crate::array::contiguous(&x0.as_dtype(Dtype::Float32)?)?;
                step_eval(&[&x0_f32])?;
                let sh = x0_f32.shape();
                let (b, c, src_h, src_w) = (
                    sh[0] as usize,
                    sh[1] as usize,
                    sh[2] as usize,
                    sh[3] as usize,
                );
                let resized = gen_core::resize_bilinear_half_pixel_clamp_f32(
                    x0_f32.as_slice::<f32>(),
                    b,
                    c,
                    src_h,
                    src_w,
                    target_h,
                    target_w,
                )
                .map_err(crate::Error::from)?;
                Ok(Array::from_slice(
                    &resized,
                    &[sh[0], sh[1], target_h as i32, target_w as i32],
                ))
            }
        }

        let init_low = Array::ones::<f32>(&[1, 4, 4, 4]).unwrap();
        let ms = gen_core::sampling::FlowModelSampling::new(TimestepConvention::Sigma);
        let cancel = CancelFlag::new();
        let mut callbacks = MockMlxCallbacks {
            log: Vec::new(),
            pixel_round_trip_dims: Vec::new(),
        };
        let mut seen_shapes = Vec::new();
        let mut progress_steps = Vec::new();

        let (final_latent, report) = run_mlx_chained_denoise_plan(
            &runner_plan,
            &ms,
            init_low,
            false,
            &cancel,
            &[],
            &mut |p| {
                if let Progress::Step { current, total } = p {
                    progress_steps.push((current, total));
                }
            },
            &mut callbacks,
            |pass, x, _t| {
                let shape: Vec<usize> = x.shape().iter().map(|&d| d as usize).collect();
                seen_shapes.push((pass.pass_index, shape.clone(), pass.guidance_operator));
                let cond = add(&multiply(x, scalar(0.5))?, scalar(0.2))?;
                let uncond = add(&multiply(x, scalar(0.1))?, scalar(-0.1))?;
                combine_pass_guidance(
                    pass.guidance_operator,
                    gen_core::guidance::GuidanceOperator::PlainCfg,
                    &cond,
                    Some(&uncond),
                    gen_core::guidance::GuidanceCombineParams::new(
                        pass.guidance.unwrap_or(1.0),
                        &shape,
                    ),
                )
            },
        )
        .unwrap();

        assert_eq!(final_latent.shape(), &[1, 4, 16, 16]);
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
        // Pass 0 slice 0 ran low-res [1,4,4,4]; pass 1 stayed target-res [1,4,8,8]; pass 2 hires_fix [1,4,16,16].
        assert_eq!(seen_shapes[0].1, vec![1, 4, 4, 4]);
        assert!(seen_shapes
            .iter()
            .filter(|(p, _, _)| *p == 1)
            .all(|(_, dims, _)| dims == &vec![1, 4, 8, 8]));
        assert!(seen_shapes
            .iter()
            .filter(|(p, _, _)| *p == 2)
            .all(|(_, dims, _)| dims == &vec![1, 4, 16, 16]));
        assert_eq!(report.total_executed_outer_steps, 8);
        assert_eq!(report.passes.len(), 3);
        assert_eq!(report.passes[0].pass_seed, 888);
        assert_ne!(report.passes[1].pass_seed, 888);

        // Absent feature (None) executes exact single-pass path with report == None.
        let sigmas = [1.0f32, 0.5, 0.0];
        let span = 0..2;
        let single_init = Array::ones::<f32>(&[1, 4, 8, 8]).unwrap();
        let mut noop_cb = NoopMlxChainedPassCallbacks;
        let mut progress_noop = |_: Progress| {};
        let (single_out, single_report) = run_mlx_planned_denoise(
            None,
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 888,
                cancel: &cancel,
                on_progress: &mut progress_noop,
            },
            &ms,
            single_init.clone(),
            std::slice::from_ref(&span),
            None,
            |_, _| {},
            |x, _t| Ok(multiply(x, scalar(0.5))?),
            None,
            false,
            &[],
            &mut noop_cb,
            |_, _, _| unreachable!("absent feature must not invoke chained predict"),
        )
        .unwrap();
        assert!(single_report.is_none());
        let mut direct_progress = |_: Progress| {};
        let direct_out = run_curated_sampler(
            SamplerRun {
                sampler_name: Some("euler"),
                sigmas: &sigmas,
                seed: 888,
                cancel: &cancel,
                on_progress: &mut direct_progress,
            },
            &ms,
            single_init,
            |x, _t| Ok(multiply(x, scalar(0.5))?),
        )
        .unwrap();
        assert_eq!(max_abs_diff(&single_out, &direct_out), 0.0);

        // Mid-pass cancellation guarantees end_pass cleanup.
        let cancel_mid = CancelFlag::new();
        let cancel_mid_handle = cancel_mid.clone();
        let mut cancel_cb = MockMlxCallbacks {
            log: Vec::new(),
            pixel_round_trip_dims: Vec::new(),
        };
        let err = run_mlx_chained_denoise_plan(
            &runner_plan,
            &ms,
            Array::ones::<f32>(&[1, 4, 4, 4]).unwrap(),
            false,
            &cancel_mid,
            &[],
            &mut |p| {
                if matches!(p, Progress::Step { current: 5, .. }) {
                    cancel_mid_handle.cancel();
                }
            },
            &mut cancel_cb,
            |_pass, x, _t| Ok(multiply(x, scalar(0.1))?),
        )
        .unwrap_err();
        assert!(matches!(err, crate::Error::Canceled));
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
    fn sw7047_mlx_shipping_entry_points_capture_identity_low_res_and_refuse_pixel_round_trip() {
        use gen_core::generator::ExecutionIdentity;
        use gen_core::{
            Capabilities, ChainedDenoisePassEntry, ChainedDenoisePassesSpec,
            ChainedDenoiseTransitionMode, EstimateSource, FeatureParams, GenerationOutput,
            GenerationReport, GenerationRequest, Image, LowResStartSpec, Modality, ModelDescriptor,
            RenderPlan, RenderRun,
        };

        let descriptor = ModelDescriptor {
            id: "mlx_shipping_chained_probe",
            family: "probe",
            backend: "mlx",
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
        //    run_flow_sampler_with_phase_transition_spans inside complete_image_report_attempt!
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
            seed: Some(911),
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
        let completed = crate::image_execution::complete_image_report_attempt(
            &descriptor,
            &chained_req.cancel,
            || {
                let run = RenderRun::with_phase_observer(&chained_plan, &chained_req.cancel, None);
                run.encode(|| Ok::<_, gen_core::Error>(()))?;
                let mut prog = |p: Progress| {
                    if let Progress::Step { current, total } = p {
                        progress_steps.push((current, total));
                    }
                };
                let images = run.images_with_denoise_phases(
                    &mut prog,
                    |_seed| {
                        Array::ones::<f32>(&[1, 4, 8, 8])
                            .map_err(|e| gen_core::Error::from(crate::Error::from(e)))
                    },
                    |seed, latent, progress| {
                        run_flow_sampler_with_phase_transition_spans(
                            SamplerRun {
                                sampler_name: Some("euler"),
                                sigmas: chained_plan.denoise_sigmas(),
                                seed,
                                cancel: &chained_req.cancel,
                                on_progress: progress,
                            },
                            TimestepConvention::Sigma,
                            latent,
                            &chained_plan.denoise_spans(),
                            Some(&run),
                            |_, _| {},
                            |x, _t| {
                                predict_calls += 1;
                                Ok(multiply(x, scalar(0.2))?)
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
        assert_eq!(chained_report.passes[0].stochastic_draw_index_after_pass, 0);
        assert_eq!(chained_report.passes[1].stochastic_draw_index_after_pass, 0);

        // 2. Absent feature (chained_denoise_passes: None) preserves exact single-pass identity!
        let single_req = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            steps: Some(3),
            seed: Some(911),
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
        let single_completed = crate::image_execution::complete_image_report_attempt(
            &descriptor,
            &single_req.cancel,
            || {
                crate::image_execution::policy("probe.decode", serde_json::json!("untiled"));
                let run = RenderRun::with_phase_observer(&single_plan, &single_req.cancel, None);
                run.encode(|| Ok::<_, gen_core::Error>(()))?;
                let mut prog = |_: Progress| {};
                let images = run.images_with_denoise_phases(
                    &mut prog,
                    |_seed| {
                        Array::ones::<f32>(&[1, 4, 8, 8])
                            .map_err(|e| gen_core::Error::from(crate::Error::from(e)))
                    },
                    |seed, latent, progress| {
                        run_flow_sampler_with_phase_transition_spans(
                            SamplerRun {
                                sampler_name: Some("euler"),
                                sigmas: single_plan.denoise_sigmas(),
                                seed,
                                cancel: &single_req.cancel,
                                on_progress: progress,
                            },
                            TimestepConvention::Sigma,
                            latent,
                            &single_plan.denoise_spans(),
                            Some(&run),
                            |_, _| {},
                            |x, _t| {
                                single_calls += 1;
                                Ok(multiply(x, scalar(0.2))?)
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
        assert!(matches!(
            single_completed.execution,
            ExecutionIdentity::Resolved { .. }
        ));

        // 3. low_res_start + chained_denoise_passes via shipping run_flow_sampler_with_phase_transition_spans!
        let lrs_req = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            steps: Some(4),
            seed: Some(912),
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
        let mut lrs_shapes: Vec<Vec<i32>> = Vec::new();
        let run = RenderRun::with_phase_observer(&lrs_plan, &lrs_req.cancel, None);
        run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        let mut noop_prog = |_: Progress| {};
        let _ = run
            .images_with_denoise_phases(
                &mut noop_prog,
                |_seed| {
                    Array::ones::<f32>(&[1, 16, 32, 32])
                        .map_err(|e| gen_core::Error::from(crate::Error::from(e)))
                },
                |seed, latent, progress| {
                    run_flow_sampler_with_phase_transition_spans(
                        SamplerRun {
                            sampler_name: Some("euler"),
                            sigmas: lrs_plan.denoise_sigmas(),
                            seed,
                            cancel: &lrs_req.cancel,
                            on_progress: progress,
                        },
                        TimestepConvention::Sigma,
                        latent,
                        &lrs_plan.denoise_spans(),
                        Some(&run),
                        |_, _| {},
                        |x, _t| {
                            lrs_shapes.push(x.shape().to_vec());
                            Ok(multiply(x, scalar(0.1))?)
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
            seed: Some(913),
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
        let mut prt_prog = |_: Progress| {};
        let prt_err = prt_run
            .images_with_denoise_phases(
                &mut prt_prog,
                |_seed| {
                    Array::ones::<f32>(&[1, 4, 4, 4])
                        .map_err(|e| gen_core::Error::from(crate::Error::from(e)))
                },
                |seed, latent, progress| {
                    run_curated_sampler_with_phase_transition_spans(
                        SamplerRun {
                            sampler_name: Some("euler"),
                            sigmas: prt_plan.denoise_sigmas(),
                            seed,
                            cancel: &prt_req.cancel,
                            on_progress: progress,
                        },
                        &gen_core::sampling::FlowModelSampling::new(TimestepConvention::Sigma),
                        latent,
                        &prt_plan.denoise_spans(),
                        Some(&prt_run),
                        |_, _| {},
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
    fn sw7047_mlx_dpmpp2m_continue_carry_vs_reset_boundary_estimates_guidance_and_draws() {
        use gen_core::guidance::{GuidanceCombineParams, GuidanceOperator};
        use gen_core::sampling::SolverRunState;
        use gen_core::{
            resolve_chained_denoise_plan, ChainedDenoiseHistoryPolicy, ChainedDenoisePassDefaults,
            ChainedDenoisePassEntry, ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode,
            ChainedPassRunnerPlan, EstimateSource,
        };

        let ms = gen_core::sampling::FlowModelSampling::new(TimestepConvention::Sigma);
        let cancel = CancelFlag::new();
        let init = Array::from_slice(&[0.6f32, -0.4, 1.1, -0.8], &[1, 4]);

        let velocity_fn =
            |_pass: &gen_core::CompiledChainedPass, x: &Array, s: f32| -> Result<Array> {
                let sq = multiply(x, x)?;
                let lin = add(multiply(x, scalar(0.35 + 0.4 * s))?, scalar(0.15))?;
                Ok(add(lin, multiply(sq, scalar(0.25))?)?)
            };

        // 1. Finding 3: dpmpp_2m Continue + Carry preserves multistep history vs Continue + Reset!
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
                "mlx_dpmpp2m_carry",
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

        let mut noop = NoopMlxChainedPassCallbacks;
        let (carry_out, carry_rep) = run_mlx_chained_denoise_plan(
            &carry_plan,
            &ms,
            init.clone(),
            false,
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            velocity_fn,
        )
        .unwrap();
        let (reset_out, reset_rep) = run_mlx_chained_denoise_plan(
            &reset_plan,
            &ms,
            init.clone(),
            false,
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            velocity_fn,
        )
        .unwrap();
        let mut ref_prog = |_: Progress| {};
        let ref_out = run_curated_sampler(
            SamplerRun {
                sampler_name: Some("dpmpp_2m"),
                sigmas: &[1.0, 0.75, 0.5, 0.25, 0.0],
                seed: 55,
                cancel: &cancel,
                on_progress: &mut ref_prog,
            },
            &ms,
            init.clone(),
            |x, s| {
                let sq = multiply(x, x)?;
                let lin = add(multiply(x, scalar(0.35 + 0.4 * s))?, scalar(0.15))?;
                Ok(add(lin, multiply(sq, scalar(0.25))?)?)
            },
        )
        .unwrap();

        let diff_carry_vs_reset = max_abs_diff(&carry_out, &reset_out);
        let diff_carry_vs_ref = max_abs_diff(&carry_out, &ref_out);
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

        // Verify direct driver preserves history_steps > 0 and refuses mismatched solver fail-closed.
        let mut run_state = crate::driver::DriverRunState::new();
        let pred_rc = std::rc::Rc::new(std::cell::RefCell::new(velocity_fn));
        let drv0 =
            MlxCuratedPassDriver::new(carry_plan.passes[0].clone(), &ms, pred_rc.clone(), false);
        let mut prog_sink = |_: Progress| {};
        let mut hooks = crate::driver::StepHooks::new(&mut prog_sink);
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
            .history_ref::<SolverRunState<MlxLatentOps>>()
            .unwrap()
            .history_steps();
        assert_eq!(after_p0_history, 2);

        let mut mismatch_pass = carry_plan.passes[1].clone();
        mismatch_pass.sampler = "euler".into();
        let drv_mismatch = MlxCuratedPassDriver::new(mismatch_pass, &ms, pred_rc.clone(), false);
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
            "mlx_three_pass_boundary_est",
            &three_pass_spec,
            77,
            0,
            None,
            None,
            None,
            None,
            &ChainedDenoisePassDefaults::new(2, "euler", "normal"),
            |pass_idx, _, _| match pass_idx {
                0 => Ok(vec![1.0, 0.75, 0.5]),
                1 => Ok(vec![0.6, 0.4, 0.2]),
                _ => Ok(vec![0.4, 0.2, 0.0]),
            },
        )
        .unwrap();
        let three_runner = ChainedPassRunnerPlan::compile_from_resolved(&three_resolved).unwrap();
        let (_, three_rep) = run_mlx_chained_denoise_plan(
            &three_runner,
            &ms,
            init.clone(),
            false,
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            |_pass, x, _s| Ok(multiply(x, scalar(0.2))?),
        )
        .unwrap();
        assert_eq!(three_rep.passes[0].boundary_evaluations, 0);
        assert_eq!(three_rep.passes[1].boundary_evaluations, 1);
        assert_eq!(three_rep.passes[2].boundary_evaluations, 0);
        assert_eq!(three_rep.total_boundary_evaluations, 1);

        // 3. Finding 6: active_pass_guidance_operator() dispatches through combine_pass_guidance
        //    (and MlxLayerBackend::cfg_combine when feature="backend" is enabled)!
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
            "mlx_guidance_dispatch",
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
        let mut combined_per_pass: Vec<Array> = Vec::new();
        let cond_ref = Array::from_slice(&[1.0f32, 2.0, -1.0, 0.5], &[1, 1, 4]);
        let uncond_ref = Array::from_slice(&[0.2f32, -0.5, 0.3, 0.1], &[1, 1, 4]);
        let _ = run_mlx_chained_denoise_plan(
            &op_runner,
            &ms,
            Array::ones::<f32>(&[1, 1, 4]).unwrap(),
            false,
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            |_pass, _x, _s| {
                let c = combine_pass_guidance(
                    active_pass_guidance_operator(),
                    GuidanceOperator::PlainCfg,
                    &cond_ref,
                    Some(&uncond_ref),
                    GuidanceCombineParams::new(4.0, &[1, 1, 4]),
                )?;
                #[cfg(feature = "backend")]
                {
                    use gen_backend::TensorBackend;
                    let via_backend =
                        crate::backend::MlxLayerBackend.cfg_combine(&cond_ref, &uncond_ref, 4.0)?;
                    assert!(max_abs_diff(&c, &via_backend) < 1e-6);
                }
                combined_per_pass.push(c.clone());
                Ok(c)
            },
        )
        .unwrap();
        assert_eq!(combined_per_pass.len(), 2);
        assert!(
            max_abs_diff(&combined_per_pass[0], &combined_per_pass[1]) > 1e-2,
            "shared combiner must dispatch PlainCfg vs CfgRescale per pass"
        );
        assert_eq!(active_pass_guidance_operator(), None);

        // 4. Finding 8: stochastic_draw_index is 0 for deterministic heun, > 0 for euler_ancestral,
        //    and non-default packed geometry propagates cleanly.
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
            "mlx_draw_index_test",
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
        let (_, stoch_rep) = run_mlx_chained_denoise_plan(
            &stoch_runner,
            &ms,
            init,
            false,
            &cancel,
            &[],
            &mut |_| {},
            &mut noop,
            |_pass, x, _s| Ok(multiply(x, scalar(0.1))?),
        )
        .unwrap();
        assert_eq!(stoch_rep.passes[0].stochastic_draw_index_after_pass, 0);
        assert_eq!(stoch_rep.passes[1].stochastic_draw_index_after_pass, 2);

        let packed_32 = Array::ones::<f32>(&[1, 16, 16]).unwrap();
        let resampled_32 = resample_mlx_latent_bilinear_with_geometry(
            &packed_32,
            Some((128, 128)),
            (2, 2),
            1,
            2,
            16,
        )
        .unwrap();
        assert_eq!(resampled_32.shape(), &[1, 64, 16]);
    }

    /// Regression coverage for all 6 PR #1577 Round 1 review findings on the shipping MLX `RenderRun`
    /// chained-denoise path (`SW-7051`).
    #[test]
    fn sw7051_pr1577_review_round1_shipping_path_regressions() {
        use gen_core::sampling::{
            schedule_sigmas, DiscreteModelSampling, FlowModelSampling, ModelSampling, Scheduler,
        };
        use gen_core::{
            ChainedDenoisePassEntry, ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode,
            GenerationRequest, Image, ModelDescriptor, PhaseAdapter, PreviewFrame, PreviewSink,
            RenderPlan, RenderRun,
        };
        use std::sync::{Arc, Mutex};

        let make_desc = |id: &'static str| ModelDescriptor {
            id,
            family: "probe",
            backend: "mlx",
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
            let desc = make_desc("sw7051_mlx_sched_inherit");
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
            let compiled = compile_mlx_chained_plan_from_render_plan(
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
            let shift_compiled = compile_mlx_chained_plan_from_render_plan(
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
            assert!(
                shift_compiled.passes[1].schedule.entry_sigma() > 0.65,
                "expected shifted pass-1 entry sigma > 0.65, got {}",
                shift_compiled.passes[1].schedule.entry_sigma()
            );
        }

        // --- Finding #5 (4809238741): Pass-local guidance forwarded & fail-closed if ignored ---
        {
            let desc = make_desc("sw7051_mlx_guidance_forward");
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
            let cond = Array::from_slice(&[1.0f32, 2.0, -1.0, 0.5], &[1, 1, 4]);
            let uncond = Array::from_slice(&[0.2f32, -0.5, 0.3, 0.1], &[1, 1, 4]);
            let mut observed_scales: Vec<f32> = Vec::new();
            let mut observed_outputs: Vec<Array> = Vec::new();
            let spans = plan.denoise_spans();
            let _ = run_curated_sampler_with_phase_transition_spans(
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &sigmas,
                    seed: 201,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &flow_sampling,
                Array::ones::<f32>(&[1, 1, 4]).unwrap(),
                &spans,
                Some(&run),
                |_, _| {},
                |_x, _t| {
                    let g = resolve_active_chained_pass_guidance(4.0);
                    observed_scales.push(g);
                    #[cfg(feature = "backend")]
                    let combined = {
                        use gen_backend::TensorBackend;
                        crate::backend::MlxLayerBackend.cfg_combine(&cond, &uncond, 4.0)?
                    };
                    #[cfg(not(feature = "backend"))]
                    let combined = gen_core::guidance::cfg(&MlxLatentOps, &cond, &uncond, g)
                        .map_err(crate::Error::from)?;
                    observed_outputs.push(combined.clone());
                    Ok(combined)
                },
                None,
            )
            .unwrap();
            assert_eq!(observed_scales, vec![7.0, 2.5]);
            assert!(
                max_abs_diff(&observed_outputs[0], &observed_outputs[1]) > 1.0,
                "pass 0 (g=7.0) and pass 1 (g=2.5) must produce distinct CFG outputs"
            );
            assert_eq!(active_chained_pass_guidance(), None);

            // Predictor ignoring pass-local guidance override must fail closed.
            let run_ignored = RenderRun::with_phase_observer(&plan, &cancel, None);
            run_ignored.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run_ignored.begin_rendering().unwrap();
            let err = run_curated_sampler_with_phase_transition_spans(
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &sigmas,
                    seed: 201,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &flow_sampling,
                Array::ones::<f32>(&[1, 1, 4]).unwrap(),
                &spans,
                Some(&run_ignored),
                |_, _| {},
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
            let desc = make_desc("sw7051_mlx_adapter_guard");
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
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &sigmas,
                    seed: 301,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &flow_sampling,
                Array::ones::<f32>(&[1, 4, 4, 4]).unwrap(),
                &plan.denoise_spans(),
                Some(&run),
                |_, _| {},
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
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &sigmas,
                    seed: 401,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &flow_sampling,
                Array::ones::<f32>(&[1, 4, 4, 4]).unwrap(),
                &plan.denoise_spans(),
                Some(&run),
                |_, _| {},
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
        }

        // --- Finding #8 (4809238755): Preview hook emits across all passes with monotone job steps ---
        {
            let desc = make_desc("sw7051_mlx_preview_forward");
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
                frames_cb.lock().unwrap().push((frame.current, frame.total));
            });
            // Intentionally construct a single-pass PreviewCounter(sigmas) just like MLX providers
            // do, proving emit_preview_with_sigma uses chained job-wide step numbering across passes.
            let provider_counter = crate::preview::PreviewCounter::new(&sigmas);
            let run = RenderRun::with_phase_observer(&plan, &cancel, None);
            run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run.begin_rendering().unwrap();
            let _ = run_curated_sampler_with_phase_transition_spans(
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &sigmas,
                    seed: 501,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &flow_sampling,
                Array::ones::<f32>(&[1, 4, 4, 4]).unwrap(),
                &plan.denoise_spans(),
                Some(&run),
                |_latent, sigma| {
                    crate::preview::emit_preview(&sink, &provider_counter, &sigmas, sigma, || {
                        Ok(Image {
                            width: 1,
                            height: 1,
                            pixels: vec![0, 0, 0],
                        })
                    });
                },
                |x, _t| Ok(multiply(x, scalar(0.1))?),
                None,
            )
            .unwrap();
            assert_eq!(
                *frames.lock().unwrap(),
                vec![(1, 4), (2, 4), (3, 4), (4, 4)],
                "MLX previews must emit once per outer step across both passes with monotone job-wide numbering"
            );
        }

        // --- Finding #9 (4809238758): Pass 0 denoise < 1.0 aligns starting latent to entry sigma ---
        {
            let desc = make_desc("sw7051_mlx_pass0_denoise_entry");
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
            let unit_noise = Array::from_slice(&[1.0f32, -0.5, 0.25, 0.75], &[1, 1, 4]);

            // (a) Caller uses RenderRun::effective_chained_start_sigma -> no double-scale!
            let run_explicit = RenderRun::with_phase_observer(&plan, &cancel, None);
            run_explicit
                .encode(|| Ok::<_, gen_core::Error>(()))
                .unwrap();
            run_explicit.begin_rendering().unwrap();
            let entry_sigma = run_explicit
                .effective_chained_start_sigma(&ve_sampling, &base_sigmas)
                .unwrap();
            assert!(entry_sigma < base_sigmas[0] * 0.5);
            let mut first_xin_explicit: Option<Array> = None;
            let _ = run_curated_sampler_with_phase_transition_spans(
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &base_sigmas,
                    seed: 601,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &ve_sampling,
                multiply(&unit_noise, scalar(entry_sigma)).unwrap(),
                &plan.denoise_spans(),
                Some(&run_explicit),
                |_, _| {},
                |xin, _t| {
                    if first_xin_explicit.is_none() {
                        first_xin_explicit = Some(xin.clone());
                    }
                    Ok(Array::zeros::<f32>(xin.shape())?)
                },
                None,
            )
            .unwrap();

            // (b) Caller passes raw `unit_noise * base_sigmas[0]` without calling helper -> rescaled!
            let run_auto = RenderRun::with_phase_observer(&plan, &cancel, None);
            run_auto.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
            run_auto.begin_rendering().unwrap();
            let mut first_xin_auto: Option<Array> = None;
            let _ = run_curated_sampler_with_phase_transition_spans(
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &base_sigmas,
                    seed: 601,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &ve_sampling,
                multiply(&unit_noise, scalar(base_sigmas[0])).unwrap(),
                &plan.denoise_spans(),
                Some(&run_auto),
                |_, _| {},
                |xin, _t| {
                    if first_xin_auto.is_none() {
                        first_xin_auto = Some(xin.clone());
                    }
                    Ok(Array::zeros::<f32>(xin.shape())?)
                },
                None,
            )
            .unwrap();

            let expected_c_in = ve_sampling.input_scale(entry_sigma);
            let expected = Array::from_slice(
                &[
                    1.0 * entry_sigma * expected_c_in,
                    -0.5 * entry_sigma * expected_c_in,
                    0.25 * entry_sigma * expected_c_in,
                    0.75 * entry_sigma * expected_c_in,
                ],
                &[1, 1, 4],
            );
            assert!(max_abs_diff(first_xin_explicit.as_ref().unwrap(), &expected) < 1e-5);
            assert!(max_abs_diff(first_xin_auto.as_ref().unwrap(), &expected) < 1e-5);

            // (c) Reference-conditioned render skipping effective_chained_start_sigma fails closed.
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
                SamplerRun {
                    sampler_name: Some("euler"),
                    sigmas: &base_sigmas,
                    seed: 601,
                    cancel: &cancel,
                    on_progress: &mut |_| {},
                },
                &ve_sampling,
                unit_noise,
                &img2img_plan.denoise_spans(),
                Some(&run_ref_err),
                |_, _| {},
                |xin, _t| Ok(Array::zeros::<f32>(xin.shape())?),
                None,
            )
            .expect_err("img2img skipping effective_chained_start_sigma must fail closed");
            assert!(
                err.to_string().contains("effective_chained_start_sigma"),
                "unexpected error: {err}"
            );
        }
    }
}
