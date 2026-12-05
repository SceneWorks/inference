//! Shared diffusion/flow audio runner over [`gen_core::RenderPlan`], [`gen_core::RenderRun`],
//! [`gen_core::driver::FamilyDriver`], [`gen_core::CancelFlag`], [`gen_core::Progress`], and
//! [`gen_core::PreparedExecutionObserver`] (`SW-7019`, `E2`, `XL-1`, `AP9`, `MIG-2`).
//!
//! All four diffusion/flow audio families (10 routes: `moss_sfx_v2`, `acestep_v15_turbo`,
//! `mmaudio_small_16k`, `mmaudio_large_44k`, and all 6 `stable_audio_3_*` routes) route through
//! this module rather than maintaining bespoke denoising loops, `PipelineProgress` enums, or
//! cancel-closure wrappers.
//!
//! Numerical equivalence (`DEC-7` class (a)):
//! - [`FlowMatchSchedule::descending`] preserves the exact `f64` shifted flow-matching ladder used
//!   by MOSS-SoundEffect v2 (`shift=5.0`, `extra_one_step=true`, `num_train_timesteps=1000`) and
//!   ACE-Step v1.5 (`shift=3.0`, `num_train_timesteps=1`).
//! - [`FlowMatchSchedule::ascending_unit`] preserves the exact `f64` ascending `[0, 1]` ODE ladder
//!   used by MMAudio 16 kHz and 44.1 kHz.
//! - [`EulerUpdateOp::AffineDt`] (`sample + v.affine(dt, 0.0)`) and [`EulerUpdateOp::MulDt`]
//!   (`sample + (v * dt)`) preserve exact step arithmetic with zero ULP drift.

use std::cell::{Cell, RefCell};

use candle_core::{Result as CandleResult, Tensor};
use gen_core::driver::{
    run_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState, DriverStepInfo,
    DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use gen_core::guidance::{
    apply_guidance_operator, combine_pass_guidance, GuidanceCombineParams, GuidanceOperator,
    GuidanceOps,
};
use gen_core::sampling::{CpuLatentOps, FlowModelSampling, LatentOps, TimestepConvention};
use gen_core::{
    apply_chained_pass_boundary_transition, execute_chained_pass_plan,
    resolve_chained_denoise_plan, AudioScheduleDirection, AudioTrack, BoundaryState, CancelFlag,
    ChainedDenoiseExecutionReport, ChainedDenoisePassDefaults, ChainedDenoisePassesSpec,
    ChainedDenoiseTransitionMode, ChainedPassRunnerHooks, ChainedPassRunnerPlan,
    CompiledChainedPass, EstimateSource, GenerationOutput, GenerationReport, GenerationRequest,
    LoadSpec, ModelDescriptor, PhaseObserver, PreparedMemoryExecution, Progress, RenderLoadBinding,
    RenderPlan, RenderRun, RouteRecord,
};

use crate::{AudioError, Result};

#[inline]
fn ge<T>(r: candle_core::Result<T>) -> gen_core::Result<T> {
    r.map_err(|e| AudioError::from(e).into())
}

/// Normalize gen-core's (possibly negative) reduction `axes` to candle `usize` dims for `x`.
fn candle_dims(x: &Tensor, axes: &[i32]) -> Vec<usize> {
    let r = x.rank() as i32;
    axes.iter()
        .map(|&a| (if a < 0 { a + r } else { a }) as usize)
        .collect()
}

/// Shared Candle audio implementation of [`LatentOps`] and [`GuidanceOps`] (`SW-7047`, `PAT-1`).
///
/// Enables the shared audio runner to execute boundary transitions
/// ([`apply_chained_pass_boundary_transition`]) and shared [`GuidanceOperator`] dispatch
/// ([`apply_guidance_operator`]) without adding per-family guidance or chain loops.
#[derive(Clone, Copy, Debug, Default)]
pub struct CandleAudioLatentOps;

impl LatentOps for CandleAudioLatentOps {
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
        let yb = ge(y.affine(b as f64, 0.0))?;
        if a == 1.0 {
            return ge(x.add(&yb));
        }
        let ax = ge(x.affine(a as f64, 0.0))?;
        ge(ax.add(&yb))
    }

    fn randn_like(&self, x: &Tensor, seed: u64, step: usize) -> gen_core::Result<Tensor> {
        let template = vec![0.0_f32; x.elem_count()];
        let data = CpuLatentOps.randn_like(&template, seed, step)?;
        let noise = ge(Tensor::from_vec(data, x.shape().clone(), x.device()))?;
        ge(noise.to_dtype(x.dtype()))
    }
}

impl GuidanceOps for CandleAudioLatentOps {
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

/// Dispatch any [`GuidanceOperator`] on Candle audio tensors through `gen-core`'s shared combiner
/// (`SW-7047`, `PAT-1`).
pub fn combine_audio_guidance_operator(
    operator: GuidanceOperator,
    cond: &Tensor,
    uncond: Option<&Tensor>,
    params: GuidanceCombineParams<'_, Tensor>,
) -> Result<Tensor> {
    apply_guidance_operator(&CandleAudioLatentOps, operator, cond, uncond, params)
        .map_err(AudioError::from)
}

/// Dispatch `CompiledChainedPass::guidance_operator` (or `default_operator` when `None`) on Candle
/// audio tensors through `gen-core`'s shared combiner (`SW-7047`, `PAT-1`).
pub fn combine_audio_pass_guidance(
    pass_operator: Option<GuidanceOperator>,
    default_operator: GuidanceOperator,
    cond: &Tensor,
    uncond: Option<&Tensor>,
    params: GuidanceCombineParams<'_, Tensor>,
) -> Result<Tensor> {
    combine_pass_guidance(
        &CandleAudioLatentOps,
        pass_operator,
        default_operator,
        cond,
        uncond,
        params,
    )
    .map_err(AudioError::from)
}

thread_local! {
    static ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR: Cell<Option<GuidanceOperator>> =
        const { Cell::new(None) };
    static ACTIVE_CHAINED_AUDIO_GUIDANCE: Cell<Option<f32>> =
        const { Cell::new(None) };
    static ACTIVE_CHAINED_AUDIO_GUIDANCE_CONSUMED: Cell<bool> =
        const { Cell::new(false) };
    static ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR_CONSUMED: Cell<bool> =
        const { Cell::new(false) };
}

fn reset_active_audio_pass_guidance_operator_consumed() {
    ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR_CONSUMED.with(|cell| cell.set(false));
}

fn take_active_audio_pass_guidance_operator_consumed() -> bool {
    ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR_CONSUMED.with(|cell| cell.replace(false))
}

/// Return the [`GuidanceOperator`] bound for the currently executing audio chained pass, if any
/// (`SW-7047`, `PAT-1`).
pub fn active_audio_pass_guidance_operator() -> Option<GuidanceOperator> {
    ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR.with(Cell::get)
}

/// Active pass-local guidance scale for the currently executing chained audio pass on this thread,
/// or `None` outside chained execution (`SW-7051`). Marks pass guidance as consumed when `Some`.
pub fn active_chained_audio_guidance() -> Option<f32> {
    let g = ACTIVE_CHAINED_AUDIO_GUIDANCE.with(Cell::get);
    if g.is_some() {
        ACTIVE_CHAINED_AUDIO_GUIDANCE_CONSUMED.with(|cell| cell.set(true));
    }
    g
}

/// Resolve the effective guidance scale for the active chained audio pass, falling back to
/// `default_guidance` outside chained execution (`SW-7051`).
pub fn resolve_active_chained_audio_guidance(default_guidance: f32) -> f32 {
    active_chained_audio_guidance().unwrap_or(default_guidance)
}

/// Run `f` with `guidance` bound as the active chained-pass audio guidance scale on this thread
/// (`SW-7051`). Always restores the prior value on return or unwind.
pub fn with_chained_audio_guidance<R>(guidance: Option<f32>, f: impl FnOnce() -> R) -> R {
    struct ResetGuard(Option<f32>);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            ACTIVE_CHAINED_AUDIO_GUIDANCE.with(|cell| cell.set(self.0));
        }
    }
    let prev = ACTIVE_CHAINED_AUDIO_GUIDANCE.with(|cell| cell.replace(guidance));
    let _guard = ResetGuard(prev);
    f()
}

fn reset_active_chained_audio_guidance_consumed() {
    ACTIVE_CHAINED_AUDIO_GUIDANCE_CONSUMED.with(|cell| cell.set(false));
}

fn take_active_chained_audio_guidance_consumed() -> bool {
    ACTIVE_CHAINED_AUDIO_GUIDANCE_CONSUMED.with(|cell| cell.replace(false))
}

/// Returns `true` when `sampler` is one of the flow-matching / ODE Euler samplers natively
/// implemented by [`AudioFlowEulerDriver`] (`SW-7051`).
pub fn is_flow_euler_audio_sampler(sampler: &str) -> bool {
    matches!(
        sampler.trim().to_ascii_lowercase().as_str(),
        "euler" | "flow-match-euler" | "flow_match_euler" | "mmaudio-euler" | "mmaudio_euler"
    )
}

/// Run `f` with `operator` bound as the active audio pass [`GuidanceOperator`], restoring the
/// previous binding on normal exit or unwind (`SW-7047`, `PAT-1`).
pub fn with_audio_pass_guidance_operator<R>(
    operator: Option<GuidanceOperator>,
    f: impl FnOnce() -> R,
) -> R {
    struct ResetGuard(Option<GuidanceOperator>);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR.with(|cell| cell.set(self.0));
        }
    }
    let prev = ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR.with(|cell| cell.replace(operator));
    let _guard = ResetGuard(prev);
    f()
}

/// Combine audio guidance using the active chained pass's [`GuidanceOperator`] when present,
/// falling back to `default_operator` (`SW-7047`, `PAT-1`).
pub fn combine_active_audio_guidance(
    default_operator: GuidanceOperator,
    cond: &Tensor,
    uncond: Option<&Tensor>,
    params: GuidanceCombineParams<'_, Tensor>,
) -> Result<Tensor> {
    let active = active_audio_pass_guidance_operator();
    if active.is_some() {
        ACTIVE_AUDIO_PASS_GUIDANCE_OPERATOR_CONSUMED.with(|cell| cell.set(true));
    }
    combine_audio_pass_guidance(active, default_operator, cond, uncond, params)
}

type NativeScheduleBuilder = std::sync::Arc<dyn Fn(usize) -> Result<Vec<f32>> + Send + Sync>;

#[derive(Clone)]
enum FlowMatchScheduleLaw {
    DescendingShifted {
        sigma_min: f64,
        shift: f64,
        extra_one_step: bool,
    },
    AscendingUnit,
    Explicit,
    NativeBuilder(NativeScheduleBuilder),
}

impl std::fmt::Debug for FlowMatchScheduleLaw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DescendingShifted {
                sigma_min,
                shift,
                extra_one_step,
            } => f
                .debug_struct("DescendingShifted")
                .field("sigma_min", sigma_min)
                .field("shift", shift)
                .field("extra_one_step", extra_one_step)
                .finish(),
            Self::AscendingUnit => f.write_str("AscendingUnit"),
            Self::Explicit => f.write_str("Explicit"),
            Self::NativeBuilder(_) => f.write_str("NativeBuilder(<fn>)"),
        }
    }
}

impl PartialEq for FlowMatchScheduleLaw {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::DescendingShifted {
                    sigma_min: a1,
                    shift: a2,
                    extra_one_step: a3,
                },
                Self::DescendingShifted {
                    sigma_min: b1,
                    shift: b2,
                    extra_one_step: b3,
                },
            ) => a1 == b1 && a2 == b2 && a3 == b3,
            (Self::AscendingUnit, Self::AscendingUnit) => true,
            (Self::Explicit, Self::Explicit) => true,
            (Self::NativeBuilder(a), Self::NativeBuilder(b)) => std::sync::Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Exact `f64` flow-matching / ODE schedule shared across MOSS-SFX, ACE-Step, and MMAudio.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowMatchSchedule {
    sigmas: Vec<f64>,
    direction: AudioScheduleDirection,
    num_train_timesteps: f64,
    num_train_timesteps_u32: u32,
    law: FlowMatchScheduleLaw,
}

impl FlowMatchSchedule {
    /// Descending shifted flow-matching schedule (`1.0 -> 0.0`), matching MOSS-SoundEffect v2
    /// (`sigma_min`, `shift`, `extra_one_step`, `num_train_timesteps=1000`) and ACE-Step v1.5
    /// (`sigma_min=0.0`, `shift`, `extra_one_step=true`, `num_train_timesteps=1`).
    pub fn descending(
        steps: usize,
        sigma_min: f64,
        shift: f64,
        extra_one_step: bool,
        num_train_timesteps: u32,
    ) -> Self {
        let steps = steps.max(1);
        let denom = if extra_one_step {
            steps as f64
        } else {
            (steps as f64 - 1.0).max(1.0)
        };
        let mut sigmas: Vec<f64> = (0..steps)
            .map(|k| {
                let s = if sigma_min == 0.0 && extra_one_step {
                    1.0 - (k as f64) / (steps as f64)
                } else {
                    1.0 + (sigma_min - 1.0) * (k as f64) / denom
                };
                if (shift - 1.0).abs() < f64::EPSILON {
                    s
                } else {
                    shift * s / (1.0 + (shift - 1.0) * s)
                }
            })
            .collect();
        sigmas.push(0.0);
        Self {
            sigmas,
            direction: AudioScheduleDirection::Descending,
            num_train_timesteps: f64::from(num_train_timesteps),
            num_train_timesteps_u32: num_train_timesteps,
            law: FlowMatchScheduleLaw::DescendingShifted {
                sigma_min,
                shift,
                extra_one_step,
            },
        }
    }

    /// Ascending uniform `[0.0, 1.0]` ODE schedule (`t_i = i / steps`), matching MMAudio 16k and 44k.
    pub fn ascending_unit(steps: usize) -> Self {
        let steps = steps.max(1);
        let sigmas: Vec<f64> = (0..=steps).map(|i| i as f64 / steps as f64).collect();
        Self {
            sigmas,
            direction: AudioScheduleDirection::Ascending,
            num_train_timesteps: 1.0,
            num_train_timesteps_u32: 1,
            law: FlowMatchScheduleLaw::AscendingUnit,
        }
    }

    /// Construct a [`FlowMatchSchedule`] from a compiled pass's canonical descending noise-level
    /// sigma table (`sigma_0 >= ... >= sigma_N >= 0.0`, `SW-7047`).
    ///
    /// - [`AudioScheduleDirection::Descending`]: preserves `sigma_i` verbatim (`1.0 -> 0.0`).
    /// - [`AudioScheduleDirection::Ascending`]: requires `sigma_i in [0.0, 1.0]` and maps noise
    ///   fraction `sigma_i` to ODE time `t_i = 1.0 - sigma_i` (`0.0 -> 1.0`), preserving exact
    ///   Flow noise-law equivalence without producing negative ODE times.
    pub fn from_resolved_sigmas(
        sigmas: &[f32],
        direction: AudioScheduleDirection,
        num_train_timesteps: u32,
    ) -> Result<Self> {
        if sigmas.len() < 2 || sigmas.iter().any(|s| !s.is_finite() || *s < 0.0) {
            return Err(AudioError::Msg(
                "FlowMatchSchedule::from_resolved_sigmas requires at least 2 finite non-negative sigmas"
                    .into(),
            ));
        }
        if direction == AudioScheduleDirection::Ascending && sigmas.iter().any(|s| *s > 1.0) {
            return Err(AudioError::Msg(
                "FlowMatchSchedule::from_resolved_sigmas requires sigmas <= 1.0 for Ascending ODE schedules"
                    .into(),
            ));
        }
        let converted: Vec<f64> = match direction {
            AudioScheduleDirection::Descending => sigmas.iter().map(|&s| f64::from(s)).collect(),
            AudioScheduleDirection::Ascending => {
                sigmas.iter().map(|&s| 1.0 - f64::from(s)).collect()
            }
        };
        Ok(Self {
            sigmas: converted,
            direction,
            num_train_timesteps: f64::from(num_train_timesteps),
            num_train_timesteps_u32: num_train_timesteps,
            law: FlowMatchScheduleLaw::Explicit,
        })
    }

    /// Construct a [`FlowMatchSchedule`] from resolved sigmas together with a native schedule
    /// builder callback so changed-length chained passes and partial-denoise expansions rebuild
    /// through the provider's native schedule law (preserving shift and reference strength,
    /// `SW-7051`).
    pub fn from_resolved_sigmas_with_builder<F>(
        sigmas: &[f32],
        direction: AudioScheduleDirection,
        num_train_timesteps: u32,
        builder: F,
    ) -> Result<Self>
    where
        F: Fn(usize) -> Result<Vec<f32>> + Send + Sync + 'static,
    {
        let mut schedule = Self::from_resolved_sigmas(sigmas, direction, num_train_timesteps)?;
        schedule.law = FlowMatchScheduleLaw::NativeBuilder(std::sync::Arc::new(builder));
        Ok(schedule)
    }

    /// Rebuild a canonical descending noise-level sigma table (`1.0 -> 0.0`) for `steps` using
    /// this schedule's mathematical law, propagating any native builder error (`SW-7051`).
    pub fn try_canonical_sigmas_f32_for_steps(&self, steps: usize) -> Result<Vec<f32>> {
        let steps = steps.max(1);
        match &self.law {
            FlowMatchScheduleLaw::DescendingShifted {
                sigma_min,
                shift,
                extra_one_step,
            } => Ok(Self::descending(
                steps,
                *sigma_min,
                *shift,
                *extra_one_step,
                self.num_train_timesteps_u32,
            )
            .sigmas_f32()),
            FlowMatchScheduleLaw::AscendingUnit => Ok((0..=steps)
                .map(|i| (1.0 - (i as f64 / steps as f64)) as f32)
                .collect()),
            FlowMatchScheduleLaw::NativeBuilder(builder) => {
                let rebuilt = builder(steps)?;
                if rebuilt.len() != steps + 1 || rebuilt.iter().any(|s| !s.is_finite() || *s < 0.0)
                {
                    return Err(AudioError::Msg(format!(
                        "native audio schedule builder returned {} invalid sigmas for {steps} steps",
                        rebuilt.len()
                    )));
                }
                Ok(rebuilt)
            }
            FlowMatchScheduleLaw::Explicit => {
                if steps == self.num_steps() {
                    Ok(match self.direction {
                        AudioScheduleDirection::Descending => self.sigmas_f32(),
                        AudioScheduleDirection::Ascending => self
                            .sigmas
                            .iter()
                            .map(|&t| (1.0 - t).clamp(0.0, 1.0) as f32)
                            .collect(),
                    })
                } else {
                    Ok((0..=steps)
                        .map(|i| (1.0 - (i as f64 / steps as f64)) as f32)
                        .collect())
                }
            }
        }
    }

    /// Rebuild a canonical descending noise-level sigma table (`1.0 -> 0.0`) for `steps` using
    /// this schedule's mathematical law (`SW-7047`).
    pub fn canonical_sigmas_f32_for_steps(&self, steps: usize) -> Vec<f32> {
        let steps = steps.max(1);
        self.try_canonical_sigmas_f32_for_steps(steps)
            .unwrap_or_else(|_| {
                (0..=steps)
                    .map(|i| (1.0 - (i as f64 / steps as f64)) as f32)
                    .collect()
            })
    }

    pub fn num_train_timesteps(&self) -> u32 {
        self.num_train_timesteps_u32
    }

    pub fn num_steps(&self) -> usize {
        self.sigmas.len().saturating_sub(1)
    }

    pub fn direction(&self) -> AudioScheduleDirection {
        self.direction
    }

    pub fn sigmas_f64(&self) -> &[f64] {
        &self.sigmas
    }

    pub fn sigmas_f32(&self) -> Vec<f32> {
        self.sigmas.iter().map(|&s| s as f32).collect()
    }

    /// Schedule coordinate at node `k` (`0..=num_steps()`).
    pub fn sigma(&self, k: usize) -> f64 {
        self.sigmas[k]
    }

    /// Model conditioning timestep at step `k` (`sigma_k * num_train_timesteps`).
    pub fn timestep(&self, k: usize) -> f64 {
        self.sigmas[k] * self.num_train_timesteps
    }

    /// Signed step increment `sigma_{k+1} - sigma_k`.
    pub fn dt(&self, k: usize) -> f64 {
        self.sigmas[k + 1] - self.sigmas[k]
    }

    /// Euler flow-match update via Candle's `affine`: `sample + v.affine(dt, 0.0)`.
    pub fn euler_step_affine(&self, v: &Tensor, sample: &Tensor, k: usize) -> CandleResult<Tensor> {
        sample + v.affine(self.dt(k), 0.0)?
    }

    /// Euler ODE update via scalar tensor multiply: `sample + (v * dt)`.
    pub fn euler_step_mul(&self, v: &Tensor, sample: &Tensor, k: usize) -> CandleResult<Tensor> {
        sample + (v * self.dt(k))?
    }
}

/// Exact Euler tensor update operation to preserve zero-drift numerical equivalence (`DEC-7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EulerUpdateOp {
    /// `sample + velocity.affine(dt, 0.0)` (MOSS-SoundEffect v2, ACE-Step v1.5).
    AffineDt,
    /// `sample + (velocity * dt)` (MMAudio 16k, MMAudio 44k).
    MulDt,
}

/// Shared [`FamilyDriver`] implementation for single-pass audio flow/ODE Euler loops.
///
/// Generic over the latent type `L` so Tier 0 weights-free tests can verify schedule stepping,
/// evaluation accounting, monotone `Progress::Step` traces, and mid-loop `CancelFlag` behavior
/// without loading weights or running tensor compute.
pub struct AudioFlowEulerDriver<L, StepFn> {
    support: DriverSupport,
    schedule: FlowMatchSchedule,
    evals_per_step: u8,
    step_fn: RefCell<StepFn>,
    _latent: std::marker::PhantomData<L>,
}

impl<L, StepFn> AudioFlowEulerDriver<L, StepFn> {
    pub fn new(
        driver_id: &'static str,
        schedule: FlowMatchSchedule,
        evals_per_step: u8,
        step_fn: StepFn,
    ) -> Self {
        Self {
            support: DriverSupport {
                driver_id,
                arbitrary_slice: false,
                carry_history: false,
                reset_history: true,
                renoise_from_clean: true,
                geometry_change: false,
                read_only_boundary_estimate: true,
                previous_estimate_capture: true,
                uses_global_rng: false,
                refusal_reasons: DriverRefusalReasons {
                    arbitrary_slice: "audio flow-Euler driver runs whole pass trajectories only",
                    carry_history:
                        "audio flow-Euler driver is first-order and carries no solver history",
                    reset_history: "",
                    renoise_from_clean: "",
                    geometry_change: "audio routes do not perform spatial geometry changes",
                    read_only_boundary_estimate: "",
                },
            },
            schedule,
            evals_per_step: evals_per_step.max(1),
            step_fn: RefCell::new(step_fn),
            _latent: std::marker::PhantomData,
        }
    }
}

impl<L, StepFn> FamilyDriver<L> for AudioFlowEulerDriver<L, StepFn>
where
    StepFn: FnMut(usize, &L, f64, f64, &CancelFlag) -> Result<L>,
{
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, L>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, L>,
    ) -> gen_core::Result<BoundaryState<L>> {
        self.support.validate_slice(&input, state)?;
        state.enter_slice(&input)?;
        let mut latent = match input.state {
            BoundaryState::XSigma(latent) => latent,
            _ => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: expected noisy BoundaryState::XSigma at trajectory entry",
                    self.support.driver_id
                )))
            }
        };
        let mut step_fn = self.step_fn.borrow_mut();
        for step_idx in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            let sigma = self.schedule.sigma(step_idx);
            let next_sigma = self.schedule.sigma(step_idx + 1);
            let timestep = self.schedule.timestep(step_idx);
            let dt = next_sigma - sigma;
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step_idx,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: sigma as f32,
                next_sigma: next_sigma as f32,
            };
            latent = step_fn(step_idx, &latent, timestep, dt, input.cancel)
                .map_err(gen_core::Error::from)?;
            for _ in 0..self.evals_per_step {
                state.record_evaluation(DriverEvaluationKind::Trajectory);
            }
            latent = hooks.post_step(&info, latent)?;
            hooks.observe(&info, &latent)?;
            hooks.materialize(&info, &latent)?;
            state.record_outer_step(step_idx);
            hooks.emit_progress(&info);
        }
        state.finish_slice(input.span.end);
        if input.request_boundary_estimate {
            let end_coord = self.schedule.sigma(input.span.end);
            let is_terminal = match self.schedule.direction() {
                AudioScheduleDirection::Descending => end_coord.abs() <= 1e-6,
                AudioScheduleDirection::Ascending => (1.0 - end_coord).abs() <= 1e-6,
            };
            if is_terminal {
                Ok(BoundaryState::CleanEstimate {
                    latent,
                    source: EstimateSource::PreviousEvaluation,
                })
            } else {
                if input.cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                // Exact read-only Flow clean estimate x0 from the non-terminal boundary coord:
                // - Descending (x_s = (1-s)*x0 + s*eps, v = eps - x0): x0 = x_s + (-s)*v
                // - Ascending  (x_t = t*x0 + (1-t)*eps, v = x0 - eps): x0 = x_t + (1-t)*v
                let dt_to_clean = match self.schedule.direction() {
                    AudioScheduleDirection::Descending => -end_coord,
                    AudioScheduleDirection::Ascending => 1.0 - end_coord,
                };
                let timestep = self.schedule.timestep(input.span.end);
                let x0 = step_fn(input.span.end, &latent, timestep, dt_to_clean, input.cancel)
                    .map_err(gen_core::Error::from)?;
                for _ in 0..self.evals_per_step {
                    state.record_evaluation(DriverEvaluationKind::BoundaryEstimate);
                }
                Ok(BoundaryState::CleanEstimate {
                    latent: x0,
                    source: EstimateSource::EndpointEvaluation,
                })
            }
        } else {
            Ok(BoundaryState::XSigma(latent))
        }
    }
}

struct ActiveAudioChainedContext {
    provider_id: String,
    spec: ChainedDenoisePassesSpec,
    default_steps: usize,
    default_sampler: Option<String>,
    default_scheduler: String,
    default_guidance: Option<f32>,
    pass0_entry_sigma_applied: Option<f32>,
    report: Option<ChainedDenoiseExecutionReport>,
    consumed: bool,
}

#[derive(Clone)]
struct ActiveAudioChainedSnapshot {
    provider_id: String,
    spec: ChainedDenoisePassesSpec,
    default_steps: usize,
    default_sampler: Option<String>,
    default_scheduler: String,
    default_guidance: Option<f32>,
}

thread_local! {
    static ACTIVE_AUDIO_CHAINED_CONTEXT: RefCell<Option<ActiveAudioChainedContext>> =
        const { RefCell::new(None) };
}

fn record_active_audio_chained_report(report: &ChainedDenoiseExecutionReport) {
    ACTIVE_AUDIO_CHAINED_CONTEXT.with(|cell| {
        if let Some(ctx) = cell.borrow_mut().as_mut() {
            ctx.consumed = true;
            ctx.report = Some(report.clone());
        }
    });
}

fn record_active_audio_pass0_entry_sigma_applied(sigma: f32) {
    ACTIVE_AUDIO_CHAINED_CONTEXT.with(|cell| {
        if let Some(ctx) = cell.borrow_mut().as_mut() {
            ctx.pass0_entry_sigma_applied = Some(sigma);
        }
    });
}

fn take_active_audio_pass0_entry_sigma_applied() -> Option<f32> {
    ACTIVE_AUDIO_CHAINED_CONTEXT.with(|cell| {
        cell.borrow_mut()
            .as_mut()
            .and_then(|ctx| ctx.pass0_entry_sigma_applied.take())
    })
}

/// Returns `true` when an enclosing [`run_audio_render_plan`] has armed an unconsumed
/// `chained_denoise_passes` context on the current thread (`SW-7049`).
pub fn has_active_chained_audio_context() -> bool {
    peek_unconsumed_audio_chained_context().is_some()
}

fn peek_unconsumed_audio_chained_context() -> Option<ActiveAudioChainedSnapshot> {
    ACTIVE_AUDIO_CHAINED_CONTEXT.with(|cell| {
        let borrow = cell.borrow();
        let ctx = borrow.as_ref()?;
        if ctx.consumed {
            return None;
        }
        Some(ActiveAudioChainedSnapshot {
            provider_id: ctx.provider_id.clone(),
            spec: ctx.spec.clone(),
            default_steps: ctx.default_steps,
            default_sampler: ctx.default_sampler.clone(),
            default_scheduler: ctx.default_scheduler.clone(),
            default_guidance: ctx.default_guidance,
        })
    })
}

fn resolve_active_chained_audio_plan(
    snapshot: &ActiveAudioChainedSnapshot,
    schedule: &FlowMatchSchedule,
    fallback_sampler: &str,
    seed: u64,
) -> Result<ChainedPassRunnerPlan> {
    let default_steps_u32 = u32::try_from(snapshot.default_steps.max(1)).unwrap_or(u32::MAX);
    let default_sampler = snapshot
        .default_sampler
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_sampler);
    let resolved = resolve_chained_denoise_plan(
        &snapshot.provider_id,
        &snapshot.spec,
        seed,
        0,
        Some(default_steps_u32),
        Some(default_sampler),
        Some(&snapshot.default_scheduler),
        snapshot.default_guidance,
        &ChainedDenoisePassDefaults::new(
            default_steps_u32,
            default_sampler,
            &snapshot.default_scheduler,
        ),
        |_pass_idx, _sched, schedule_steps| {
            schedule
                .try_canonical_sigmas_f32_for_steps(schedule_steps)
                .map_err(gen_core::Error::from)
        },
    )
    .map_err(AudioError::from)?;
    ChainedPassRunnerPlan::compile_from_resolved(&resolved).map_err(AudioError::from)
}

/// Resolve the effective starting noise-level sigma (`0.0..=1.0`, descending convention) for
/// Pass 0 of the active chained audio context on this thread (`SW-7051`).
///
/// - When no unconsumed chained audio context is active, returns `schedule`'s canonical starting
///   sigma (`canonical_sigmas_f32_for_steps(schedule.num_steps())[0]`).
/// - When a chained audio context is active, resolves Pass 0's compiled schedule using the exact
///   same `schedule.canonical_sigmas_f32_for_steps` law as [`run_tensor_flow_euler`], records Pass
///   0's entry sigma as aligned on the active context, and returns Pass 0's compiled `entry_sigma`.
///
/// Only callers that actually initialize or mix their starting latent at the returned sigma (for
/// example, reference-conditioned routes mixing `(1 - sigma) * init_latents + sigma * noise`)
/// should invoke this helper. Pure-prior routes starting from unit Gaussian noise at `sigma = 1.0`
/// must not claim alignment when Pass 0 has `denoise < 1.0`, so [`run_tensor_flow_euler`] can
/// fail closed instead of evaluating the denoiser with a mismatched noise level.
pub fn effective_chained_audio_start_sigma(
    schedule: &FlowMatchSchedule,
    sampler_name: &str,
    seed: u64,
) -> Result<f32> {
    let base_entry = schedule
        .canonical_sigmas_f32_for_steps(schedule.num_steps())
        .first()
        .copied()
        .unwrap_or(1.0);
    let Some(snapshot) = peek_unconsumed_audio_chained_context() else {
        return Ok(base_entry);
    };
    let runner_plan = resolve_active_chained_audio_plan(&snapshot, schedule, sampler_name, seed)?;
    let pass0_entry = runner_plan
        .passes
        .first()
        .map(|p| p.schedule.entry_sigma())
        .unwrap_or(base_entry);
    record_active_audio_pass0_entry_sigma_applied(pass0_entry);
    Ok(pass0_entry)
}

/// Drive a generic flow-Euler trajectory through [`AudioFlowEulerDriver`] and
/// [`run_driver_slices`], emitting monotone [`Progress::Step`] events and checking `cancel`
/// before every step.
#[allow(clippy::too_many_arguments)]
pub fn run_flow_euler<L, StepFn>(
    driver_id: &'static str,
    sampler_name: &str,
    schedule: &FlowMatchSchedule,
    evals_per_step: u8,
    initial: L,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    step_fn: StepFn,
) -> Result<(L, DriverRunState)>
where
    StepFn: FnMut(usize, &L, f64, f64, &CancelFlag) -> Result<L>,
{
    let steps = schedule.num_steps();
    crate::execution::schedule(sampler_name, schedule.sigmas_f64(), "velocity");
    let driver = AudioFlowEulerDriver::new(driver_id, schedule.clone(), evals_per_step, step_fn);
    let mut state = DriverRunState::new();
    let mut hooks = StepHooks::new(on_progress);
    let out = run_driver_slices(
        &driver,
        [SliceSpec::full(steps)],
        BoundaryState::XSigma(initial),
        steps,
        seed,
        cancel,
        None,
        &mut state,
        &mut hooks,
        |_, out, _| Ok(out),
    )
    .map_err(AudioError::from)?;
    let BoundaryState::XSigma(final_latent) = out else {
        return Err(AudioError::Msg(format!(
            "{driver_id}: unexpected boundary state at trajectory exit"
        )));
    };
    Ok((final_latent, state))
}

/// Drive a Candle [`Tensor`] flow-matching / ODE Euler trajectory through the shared runner.
///
/// When invoked inside [`run_audio_render_plan`] with a [`RenderPlan`] carrying
/// `chained_denoise_passes: Some(...)`, this entry point automatically compiles and executes
/// the multi-pass chain through [`run_chained_audio_flow_euler`] (`SW-7047`, `FEAT-2`).
/// When `chained_denoise_passes` is `None`, it executes the unchanged single-pass path (`HOOK-5`).
#[allow(clippy::too_many_arguments)]
pub fn run_tensor_flow_euler<PredictFn>(
    driver_id: &'static str,
    sampler_name: &str,
    schedule: &FlowMatchSchedule,
    update_op: EulerUpdateOp,
    evals_per_step: u8,
    initial: Tensor,
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    mut predict_velocity: PredictFn,
) -> Result<(Tensor, DriverRunState)>
where
    PredictFn: FnMut(usize, &Tensor, f64, &CancelFlag) -> Result<Tensor>,
{
    if let Some(snapshot) = peek_unconsumed_audio_chained_context() {
        let runner_plan =
            resolve_active_chained_audio_plan(&snapshot, schedule, sampler_name, seed)?;
        let base_entry = schedule
            .canonical_sigmas_f32_for_steps(schedule.num_steps())
            .first()
            .copied()
            .unwrap_or(1.0);
        let pass0_entry = runner_plan
            .passes
            .first()
            .map(|p| p.schedule.entry_sigma())
            .unwrap_or(base_entry);
        let aligned_sigma = take_active_audio_pass0_entry_sigma_applied();
        if let Some(applied) = aligned_sigma {
            if (applied - pass0_entry).abs() > 1e-6 {
                return Err(AudioError::from(gen_core::Error::Unsupported(format!(
                    "{}: chained_denoise_passes pass 0 entry sigma {pass0_entry} disagrees with caller-aligned start sigma {applied}",
                    snapshot.provider_id
                ))));
            }
        } else if (pass0_entry - base_entry).abs() > 1e-6 {
            return Err(AudioError::from(gen_core::Error::Unsupported(format!(
                "{}: chained_denoise_passes pass 0 entry sigma {pass0_entry} differs from base schedule start sigma {base_entry} (pass 0 denoise < 1.0), but the starting latent was not initialized at pass 0's entry sigma via effective_chained_audio_start_sigma",
                snapshot.provider_id
            ))));
        }

        let provider_id = snapshot.provider_id;
        let request_guidance = snapshot.default_guidance;
        let mut life = NoopAudioChainedPassLifecycle;
        let (final_latent, _report, run_state) = run_chained_audio_flow_euler_with_state(
            driver_id,
            schedule.direction(),
            schedule.num_train_timesteps(),
            update_op,
            evals_per_step,
            &runner_plan,
            initial,
            cancel,
            on_progress,
            &mut life,
            |pass, step_idx, latents, timestep, cancel| {
                let pass_overrides_guidance = match (pass.guidance, request_guidance) {
                    (Some(g), Some(base)) => (g - base).abs() > 1e-6,
                    (Some(_), None) => true,
                    (None, _) => false,
                };
                let pass_requests_non_plain_operator = pass
                    .guidance_operator
                    .is_some_and(|op| op != GuidanceOperator::PlainCfg);
                reset_active_chained_audio_guidance_consumed();
                reset_active_audio_pass_guidance_operator_consumed();
                let velocity = predict_velocity(step_idx, latents, timestep, cancel)?;
                if pass_overrides_guidance && !take_active_chained_audio_guidance_consumed() {
                    return Err(AudioError::from(gen_core::Error::Unsupported(format!(
                        "{provider_id}: chained_denoise_passes pass {} overrides guidance={} (request guidance={request_guidance:?}), but the predictor closure did not consume per-pass guidance via resolve_active_chained_audio_guidance",
                        pass.pass_index,
                        pass.guidance.unwrap_or_default()
                    ))));
                }
                if pass_requests_non_plain_operator
                    && !take_active_audio_pass_guidance_operator_consumed()
                {
                    return Err(AudioError::from(gen_core::Error::Unsupported(format!(
                        "{provider_id}: chained_denoise_passes pass {} requests guidance_operator={:?}, but the predictor closure did not dispatch it via combine_active_audio_guidance",
                        pass.pass_index,
                        pass.guidance_operator
                    ))));
                }
                Ok(velocity)
            },
        )?;
        return Ok((final_latent, run_state));
    }

    run_flow_euler(
        driver_id,
        sampler_name,
        schedule,
        evals_per_step,
        initial,
        seed,
        cancel,
        on_progress,
        |step_idx, latents, timestep, dt, cancel| {
            let velocity = predict_velocity(step_idx, latents, timestep, cancel)?;
            let next = match update_op {
                EulerUpdateOp::AffineDt => (latents + velocity.affine(dt, 0.0)?)?,
                EulerUpdateOp::MulDt => (latents + (velocity * dt)?)?,
            };
            Ok(next)
        },
    )
}

/// Record the compiled audio [`RenderPlan`] schedule and pricing metadata into the active
/// `candle_audio::execution` attempt report so runtime evidence reconciles with the plan.
pub fn record_audio_plan_execution(plan: &RenderPlan) {
    if let Some(audio_pass) = plan.audio_pass() {
        let pricing = &audio_pass.pricing;
        crate::execution::policy(
            "audio_runner",
            crate::execution::json!({
                "provider": plan.provider_id(),
                "sampler": audio_pass.sampler,
                "scheduler": audio_pass.scheduler,
                "direction": audio_pass.direction,
                "executed_steps": pricing.executed_steps,
                "model_evaluations": pricing.model_evaluations,
                "cfg_branches": pricing.cfg_branches,
                "stochastic_noise_draws": pricing.stochastic_noise_draws,
                "denoised_duration_secs_bits": pricing.denoised_duration_secs.to_bits(),
                "output_duration_secs_bits": pricing.output_duration_secs.to_bits(),
                "latent_frames": pricing.latent_frames,
                "latent_channels": pricing.latent_channels,
                "latent_elements": pricing.latent_elements,
                "total_host_to_device_elements": pricing.total_host_to_device_elements,
            }),
        );
    }
}

/// Validate an audio [`RenderPlan`] against the route descriptor, request, and loaded [`LoadSpec`]
/// *before* triggering any lazy pipeline or snapshot weight load.
pub fn validate_audio_plan_pre_load(
    plan: &RenderPlan,
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    loaded_spec: &LoadSpec,
) -> gen_core::Result<()> {
    plan.check_request(descriptor, req)?;
    plan.check_load(&RenderLoadBinding::from_spec(loaded_spec))?;
    if !plan.is_audio() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: run_audio_render_plan requires an audio RenderPlan",
            descriptor.id
        )));
    }
    Ok(())
}

/// Execute one diffusion/flow audio [`RenderPlan`] under [`RenderRun`] +
/// [`gen_core::PreparedExecutionObserver`] + cooperative [`CancelFlag`] + [`Progress`].
///
/// Validates request/load bindings before running, opens `MemoryPhase::Conditioning` for `encode`,
/// `MemoryPhase::Denoise` for `denoise` (skipped automatically when `plan.executed_steps() == 0`),
/// emits [`Progress::Decoding`] before `MemoryPhase::Decode` for `decode`, and returns a typed
/// [`GenerationReport`] wrapping [`GenerationOutput::Audio`].
#[allow(clippy::too_many_arguments)]
pub fn run_audio_render_plan<EncOut, InitOut, DenOut, EncFn, InitFn, DenFn, DecFn>(
    route: &RouteRecord,
    loaded_spec: &LoadSpec,
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    plan: &RenderPlan,
    execution: Option<&PreparedMemoryExecution>,
    observer: Option<&mut dyn PhaseObserver>,
    on_progress: &mut dyn FnMut(Progress),
    encode: EncFn,
    init: InitFn,
    denoise: DenFn,
    decode: DecFn,
) -> gen_core::Result<GenerationReport>
where
    EncFn: FnOnce(&mut dyn FnMut(Progress)) -> Result<EncOut>,
    InitFn: FnOnce(u64, &EncOut) -> Result<InitOut>,
    DenFn: FnOnce(u64, &EncOut, InitOut, &mut dyn FnMut(Progress)) -> Result<DenOut>,
    DecFn: FnOnce(u64, &EncOut, DenOut, &mut dyn FnMut(Progress)) -> Result<AudioTrack>,
{
    validate_audio_plan_pre_load(plan, descriptor, req, loaded_spec)?;
    if req.cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }

    record_audio_plan_execution(plan);

    let mut borrowed_observer = match (observer.is_none(), execution) {
        (true, Some(exec)) => Some(exec.observer()),
        _ => None,
    };
    let mut owned_observer = match (observer.is_none(), execution) {
        (true, None) => Some(crate::residency::prepared_audio_execution_observer(
            route,
            loaded_spec,
            req.memory.as_ref(),
        )?),
        _ => None,
    };
    let active_observer: Option<&mut dyn PhaseObserver> = if let Some(obs) = observer {
        Some(obs)
    } else if let Some(obs) = borrowed_observer.as_mut() {
        Some(obs as &mut dyn PhaseObserver)
    } else {
        owned_observer
            .as_mut()
            .map(|obs| obs as &mut dyn PhaseObserver)
    };

    let run = RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
    let encoded = run
        .encode(|| encode(on_progress))
        .map_err(gen_core::Error::from)?;

    struct AudioChainedContextGuard(Option<ActiveAudioChainedContext>);
    impl Drop for AudioChainedContextGuard {
        fn drop(&mut self) {
            let prev = self.0.take();
            ACTIVE_AUDIO_CHAINED_CONTEXT.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }

    let chained_spec = plan.chained_denoise_passes().cloned();
    let _chained_guard = chained_spec.as_ref().map(|spec| {
        let (default_steps, default_sampler, default_scheduler, default_guidance) = plan
            .audio_pass()
            .map(|p| {
                (
                    p.pricing.executed_steps.max(1),
                    Some(p.sampler.clone()),
                    p.scheduler.clone(),
                    Some(p.guidance),
                )
            })
            .unwrap_or_else(|| {
                (
                    plan.executed_steps().max(1),
                    None,
                    "flow-match".to_string(),
                    None,
                )
            });
        let prev = ACTIVE_AUDIO_CHAINED_CONTEXT.with(|cell| {
            cell.borrow_mut().replace(ActiveAudioChainedContext {
                provider_id: plan.provider_id().to_string(),
                spec: spec.clone(),
                default_steps,
                default_sampler,
                default_scheduler,
                default_guidance,
                pass0_entry_sigma_applied: None,
                report: None,
                consumed: false,
            })
        });
        AudioChainedContextGuard(prev)
    });

    let track = run
        .audio(
            on_progress,
            |seed| init(seed, &encoded),
            |seed, initial, progress| denoise(seed, &encoded, initial, progress),
            |seed, denoised, progress| {
                progress(Progress::Decoding);
                decode(seed, &encoded, denoised, progress)
            },
        )
        .map_err(gen_core::Error::from)?;

    let chained_report = if chained_spec.is_some() {
        let (consumed, report) = ACTIVE_AUDIO_CHAINED_CONTEXT.with(|cell| {
            let mut borrow = cell.borrow_mut();
            match borrow.as_mut() {
                Some(ctx) => (ctx.consumed, ctx.report.take()),
                None => (false, None),
            }
        });
        if !consumed {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: chained_denoise_passes was requested on an audio route that did not execute the shared chained audio flow runner",
                descriptor.id
            )));
        }
        report
    } else {
        None
    };

    let mut report = GenerationReport::from_output(GenerationOutput::Audio(track));
    report.chained_denoise = chained_report;
    Ok(report)
}

/// Pass-local lifecycle hooks for [`run_chained_audio_flow_euler`] (`SW-7047`, `PIPE-15`).
pub trait AudioChainedPassLifecycle {
    /// Apply pass-local state (guidance, guidance_operator, adapters) before `pass` runs.
    fn begin_pass(&mut self, _pass: &CompiledChainedPass) -> Result<()> {
        Ok(())
    }

    /// Always invoked after `pass` finishes, errors, or cancels so pass-local state is reverted.
    fn end_pass(&mut self, _pass: &CompiledChainedPass) -> Result<()> {
        Ok(())
    }
}

/// No-op pass lifecycle for callers with no mutable pass-local state.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopAudioChainedPassLifecycle;

impl AudioChainedPassLifecycle for NoopAudioChainedPassLifecycle {}

struct SharedAudioChainedHooks<'a, PredictFn, Life> {
    driver_id: &'static str,
    direction: AudioScheduleDirection,
    num_train_timesteps: u32,
    update_op: EulerUpdateOp,
    evals_per_step: u8,
    predict_velocity: std::rc::Rc<RefCell<PredictFn>>,
    lifecycle: &'a mut Life,
    active_driver: Option<Box<dyn FamilyDriver<Tensor> + 'a>>,
}

impl<'a, PredictFn, Life> ChainedPassRunnerHooks<Tensor>
    for SharedAudioChainedHooks<'a, PredictFn, Life>
where
    PredictFn: FnMut(&CompiledChainedPass, usize, &Tensor, f64, &CancelFlag) -> Result<Tensor> + 'a,
    Life: AudioChainedPassLifecycle,
{
    fn driver_for_pass<'b>(
        &'b mut self,
        pass: &CompiledChainedPass,
    ) -> gen_core::Result<&'b dyn FamilyDriver<Tensor>> {
        if !is_flow_euler_audio_sampler(&pass.sampler) {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: chained_denoise_passes pass {} requests sampler {:?}, which is unsupported by the shared flow-Euler audio runner (supported: euler, flow-match-euler, mmaudio-euler)",
                self.driver_id, pass.pass_index, pass.sampler
            )));
        }
        let schedule = FlowMatchSchedule::from_resolved_sigmas(
            pass.schedule.sigmas(),
            self.direction,
            self.num_train_timesteps,
        )
        .map_err(gen_core::Error::from)?;
        crate::execution::schedule(&pass.sampler, schedule.sigmas_f64(), "velocity");
        let predict = std::rc::Rc::clone(&self.predict_velocity);
        let pass_snapshot = pass.clone();
        let update_op = self.update_op;
        let driver = AudioFlowEulerDriver::new(
            self.driver_id,
            schedule,
            self.evals_per_step,
            move |step_idx: usize,
                  latents: &Tensor,
                  timestep: f64,
                  dt: f64,
                  cancel: &CancelFlag| {
                let velocity =
                    with_audio_pass_guidance_operator(pass_snapshot.guidance_operator, || {
                        with_chained_audio_guidance(pass_snapshot.guidance, || {
                            (predict.borrow_mut())(
                                &pass_snapshot,
                                step_idx,
                                latents,
                                timestep,
                                cancel,
                            )
                        })
                    })?;
                let next = match update_op {
                    EulerUpdateOp::AffineDt => (latents + velocity.affine(dt, 0.0)?)?,
                    EulerUpdateOp::MulDt => (latents + (velocity * dt)?)?,
                };
                Ok(next)
            },
        );
        self.active_driver = Some(Box::new(driver));
        Ok(self.active_driver.as_deref().expect("active_driver set"))
    }

    fn begin_pass(&mut self, pass: &CompiledChainedPass) -> gen_core::Result<()> {
        self.lifecycle
            .begin_pass(pass)
            .map_err(gen_core::Error::from)
    }

    fn end_pass(&mut self, pass: &CompiledChainedPass) -> gen_core::Result<()> {
        self.active_driver = None;
        self.lifecycle.end_pass(pass).map_err(gen_core::Error::from)
    }

    fn transition_between_passes(
        &mut self,
        _prev_pass: &CompiledChainedPass,
        next_pass: &CompiledChainedPass,
        state: BoundaryState<Tensor>,
    ) -> gen_core::Result<BoundaryState<Tensor>> {
        match &next_pass.transition_in {
            ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: audio chained pass {} refuses PixelRoundTrip({width}x{height})",
                    self.driver_id, next_pass.pass_index
                )));
            }
            ChainedDenoiseTransitionMode::LatentResample {
                spatial_factor,
                temporal_factor,
            } => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: audio chained pass {} refuses LatentResample(spatial={spatial_factor:?}, temporal={temporal_factor})",
                    self.driver_id, next_pass.pass_index
                )));
            }
            _ => {}
        }
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        apply_chained_pass_boundary_transition(
            &CandleAudioLatentOps,
            &ms,
            &next_pass.transition_in,
            state,
            next_pass.schedule.entry_sigma(),
            next_pass.pass_seed,
            None,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_chained_audio_flow_euler_with_state<PredictFn, Life>(
    driver_id: &'static str,
    direction: AudioScheduleDirection,
    num_train_timesteps: u32,
    update_op: EulerUpdateOp,
    evals_per_step: u8,
    plan: &ChainedPassRunnerPlan,
    initial: Tensor,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    lifecycle: &mut Life,
    predict_velocity: PredictFn,
) -> Result<(Tensor, ChainedDenoiseExecutionReport, DriverRunState)>
where
    PredictFn: FnMut(&CompiledChainedPass, usize, &Tensor, f64, &CancelFlag) -> Result<Tensor>,
    Life: AudioChainedPassLifecycle,
{
    for pass in &plan.passes {
        if !is_flow_euler_audio_sampler(&pass.sampler) {
            return Err(AudioError::from(gen_core::Error::Unsupported(format!(
                "{driver_id}: chained_denoise_passes pass {} requests sampler {:?}, which is unsupported by the shared flow-Euler audio runner (supported: euler, flow-match-euler, mmaudio-euler)",
                pass.pass_index, pass.sampler
            ))));
        }
    }
    let mut hooks = SharedAudioChainedHooks {
        driver_id,
        direction,
        num_train_timesteps,
        update_op,
        evals_per_step,
        predict_velocity: std::rc::Rc::new(RefCell::new(predict_velocity)),
        lifecycle,
        active_driver: None,
    };
    let mut run_state = DriverRunState::new();
    let (final_state, report) = execute_chained_pass_plan(
        plan,
        BoundaryState::XSigma(initial),
        &mut hooks,
        cancel,
        &[],
        &mut run_state,
        on_progress,
    )
    .map_err(AudioError::from)?;
    let latent = match final_state {
        BoundaryState::XSigma(t)
        | BoundaryState::CleanEstimate { latent: t, .. }
        | BoundaryState::RouteSpecific { state: t, .. } => t,
    };
    crate::execution::chained_denoise(report.clone());
    record_active_audio_chained_report(&report);
    Ok((latent, report, run_state))
}

/// Drive a compiled [`ChainedPassRunnerPlan`] over the shared [`AudioFlowEulerDriver`] across all
/// ENG-14 diffusion/flow audio routes (`SW-7047`, `FEAT-2`, `PIPE-2..4`, `DEC-19`).
///
/// Supports `Start`, `Continue`, and `Renoise` (Flow noise scaling with `CleanEstimate` guard and
/// domain-separated `chained_pass_renoise_seed`), refuses `PixelRoundTrip` and `LatentResample`,
/// emits monotone job-wide outer-step progress, enforces `CancelFlag` at every step and pass
/// boundary, and guarantees `end_pass` cleanup even on fault or cancellation.
#[allow(clippy::too_many_arguments)]
pub fn run_chained_audio_flow_euler<PredictFn, Life>(
    driver_id: &'static str,
    direction: AudioScheduleDirection,
    num_train_timesteps: u32,
    update_op: EulerUpdateOp,
    evals_per_step: u8,
    plan: &ChainedPassRunnerPlan,
    initial: Tensor,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    lifecycle: &mut Life,
    predict_velocity: PredictFn,
) -> Result<(Tensor, ChainedDenoiseExecutionReport)>
where
    PredictFn: FnMut(&CompiledChainedPass, usize, &Tensor, f64, &CancelFlag) -> Result<Tensor>,
    Life: AudioChainedPassLifecycle,
{
    let (latent, report, _state) = run_chained_audio_flow_euler_with_state(
        driver_id,
        direction,
        num_train_timesteps,
        update_op,
        evals_per_step,
        plan,
        initial,
        cancel,
        on_progress,
        lifecycle,
        predict_velocity,
    )?;
    Ok((latent, report))
}

/// Shared diffusion/flow audio render-plan execution with optional compiled chained passes
/// (`SW-7047`, `HOOK-5`, `OPT-6`).
///
/// - When `chained_plan` is `None`, delegates directly to [`run_audio_render_plan`] with zero
///   overhead and `report.chained_denoise == None` (`HOOK-5`).
/// - When `chained_plan` is `Some(plan)`, runs `denoise_chained` under `MemoryPhase::Denoise` and
///   attaches the returned [`ChainedDenoiseExecutionReport`] onto [`GenerationReport::chained_denoise`].
#[allow(clippy::too_many_arguments)]
pub fn run_audio_render_plan_with_chained_passes<
    EncOut,
    InitOut,
    DenOut,
    EncFn,
    InitFn,
    SingleDenFn,
    ChainedDenFn,
    DecFn,
>(
    route: &RouteRecord,
    loaded_spec: &LoadSpec,
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    plan: &RenderPlan,
    chained_plan: Option<&ChainedPassRunnerPlan>,
    execution: Option<&PreparedMemoryExecution>,
    observer: Option<&mut dyn PhaseObserver>,
    on_progress: &mut dyn FnMut(Progress),
    encode: EncFn,
    init: InitFn,
    denoise_single: SingleDenFn,
    denoise_chained: ChainedDenFn,
    decode: DecFn,
) -> gen_core::Result<GenerationReport>
where
    EncFn: FnOnce(&mut dyn FnMut(Progress)) -> Result<EncOut>,
    InitFn: FnOnce(u64, &EncOut) -> Result<InitOut>,
    SingleDenFn: FnOnce(u64, &EncOut, InitOut, &mut dyn FnMut(Progress)) -> Result<DenOut>,
    ChainedDenFn: FnOnce(
        &ChainedPassRunnerPlan,
        &EncOut,
        InitOut,
        &mut dyn FnMut(Progress),
    ) -> Result<(DenOut, ChainedDenoiseExecutionReport)>,
    DecFn: FnOnce(u64, &EncOut, DenOut, &mut dyn FnMut(Progress)) -> Result<AudioTrack>,
{
    let Some(chained) = chained_plan else {
        return run_audio_render_plan(
            route,
            loaded_spec,
            descriptor,
            req,
            plan,
            execution,
            observer,
            on_progress,
            encode,
            init,
            denoise_single,
            decode,
        );
    };

    let chained_report_slot: RefCell<Option<ChainedDenoiseExecutionReport>> = RefCell::new(None);
    let mut report = run_audio_render_plan(
        route,
        loaded_spec,
        descriptor,
        req,
        plan,
        execution,
        observer,
        on_progress,
        encode,
        init,
        |_seed, enc, initial, progress| {
            let (out, rep) = denoise_chained(chained, enc, initial, progress)?;
            record_active_audio_chained_report(&rep);
            *chained_report_slot.borrow_mut() = Some(rep);
            Ok(out)
        },
        decode,
    )?;
    report.chained_denoise = chained_report_slot.into_inner();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{
        AudioPassPricing, AudioPassSpec, AudioStream, AudioSurface, LatentCodecDeclaration,
        MemoryPhase, Modality, ModelBinding, ProductLimits, ResidencyPhaseKind, ResidencyPhaseNode,
        ResidencySurface, RouteBindings, RouteDefaults, RouteStructure, SeedAndBatchSemantics,
        SeedScheme, WeightPlanDeclaration, WeightSourceKind, WeightsSource,
    };
    use std::path::PathBuf;

    fn fixture_route() -> RouteRecord {
        fn desc() -> ModelDescriptor {
            fixture_route().compute_descriptor()
        }
        fn load(_: &LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
            Err(gen_core::Error::Unsupported("fixture".into()))
        }
        RouteRecord {
            route_id: "audio_runner_fixture",
            family: "fixture",
            backend: "candle",
            modality: Modality::Audio,
            mac_only: false,
            structure: RouteStructure {
                denoiser: ModelBinding::family_model(gen_core::FamilyModelSpec::new(
                    "fixture_flow_dit",
                )),
                sampling: gen_core::SamplingSurface {
                    samplers: vec!["flow-match-euler"],
                    ..Default::default()
                },
                latent_codec: LatentCodecDeclaration {
                    codec_id: Some("fixture_vae"),
                    ..Default::default()
                }
                .with_tiling_law(&crate::codec::AUDIO_CODEC_TILING_LAW),
                adapters: gen_core::AdapterSurface::unsupported(),
                residency: ResidencySurface {
                    lifetime_graph: vec![
                        ResidencyPhaseNode::new(
                            ResidencyPhaseKind::PromptEncode,
                            ["fixture_text"],
                            false,
                        ),
                        ResidencyPhaseNode::new(
                            ResidencyPhaseKind::Denoise,
                            ["fixture_flow_dit"],
                            false,
                        ),
                        ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["fixture_vae"], false),
                    ],
                    ..Default::default()
                },
                weight_plan: WeightPlanDeclaration {
                    source_kind: WeightSourceKind::SnapshotDirectory,
                    ..Default::default()
                },
                audio: AudioSurface {
                    sample_rates: vec![48_000],
                    ..Default::default()
                },
                memory_contract: Some(crate::residency::resident_memory_contract_spec(
                    crate::residency::AudioResidentMemoryOptions::default(),
                )),
                ..Default::default()
            },
            limits: ProductLimits {
                max_audio_duration_secs: Some(30.0),
                ..Default::default()
            },
            seed_and_batch: SeedAndBatchSemantics {
                seed_scheme: SeedScheme::DeterministicOffset,
                max_count: 1,
                supports_prompt_batch: false,
            },
            defaults: RouteDefaults {
                steps: Some(4),
                sampler: Some("flow-match-euler"),
                audio_sample_rate: Some(48_000),
                ..Default::default()
            },
            bindings: RouteBindings::generator(desc, load),
        }
    }

    #[test]
    fn descending_and_ascending_schedules_match_exact_reference_math() {
        let moss = FlowMatchSchedule::descending(4, 0.0, 5.0, true, 1000);
        assert_eq!(moss.num_steps(), 4);
        assert_eq!(moss.direction(), AudioScheduleDirection::Descending);
        let expect_moss = [1.0, 0.9375, 5.0 * 0.5 / 3.0, 0.625, 0.0];
        for (k, want) in expect_moss.iter().enumerate() {
            assert!((moss.sigma(k) - want).abs() < 1e-12);
        }
        assert!((moss.timestep(0) - 1000.0).abs() < 1e-9);
        assert!((moss.timestep(1) - 937.5).abs() < 1e-9);

        let acestep = FlowMatchSchedule::descending(2, 0.0, 3.0, true, 1);
        assert!((acestep.sigma(0) - 1.0).abs() < 1e-12);
        assert!((acestep.sigma(1) - 0.75).abs() < 1e-12);
        assert_eq!(acestep.sigma(2), 0.0);
        assert!((acestep.timestep(1) - 0.75).abs() < 1e-12);

        let mmaudio = FlowMatchSchedule::ascending_unit(4);
        assert_eq!(mmaudio.num_steps(), 4);
        assert_eq!(mmaudio.direction(), AudioScheduleDirection::Ascending);
        assert_eq!(mmaudio.sigmas_f64(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert!((mmaudio.dt(0) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn shared_audio_runner_drives_phases_progress_and_mid_loop_cancel() {
        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/nonexistent-audio")));
        let req = GenerationRequest {
            prompt: "rain on tin roof".into(),
            steps: Some(4),
            seed: Some(7),
            ..Default::default()
        };
        let schedule = FlowMatchSchedule::descending(4, 0.0, 5.0, true, 1000);
        let stream = AudioStream {
            sample_rate: 48_000,
            channels: 1,
            latent_frames: 1500,
            latent_channels: 128,
            output_duration_secs: 4.0,
            denoised_duration_secs: 30.0,
        };
        let pricing = AudioPassPricing::flow_euler(4, 2, &stream).unwrap();
        let plan = RenderPlan::audio(
            &desc,
            &req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: schedule.direction(),
                sigmas: schedule.sigmas_f32(),
                executed_steps: 4,
                guidance: 4.0,
                stream,
                pricing,
            },
        )
        .unwrap()
        .bind_load(&spec);

        let mut observer =
            crate::residency::prepared_audio_execution_observer(&route, &spec, None).unwrap();
        let mut events = Vec::new();
        let report = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &req,
            &plan,
            None,
            Some(&mut observer),
            &mut |ev| events.push(ev),
            |progress| gen_core::with_prompt_encoding(progress, || Ok::<_, AudioError>("encoded")),
            |_seed, _enc| Ok(1.0f64),
            |seed, _enc, init, progress| {
                let (val, state) = run_flow_euler(
                    "fixture_flow_euler",
                    "flow-match-euler",
                    &schedule,
                    2,
                    init,
                    seed,
                    &req.cancel,
                    progress,
                    |_idx, x, _t, dt, _cancel| Ok(x + 2.0 * dt),
                )?;
                assert_eq!(state.completed_outer_steps, 4);
                assert_eq!(state.internal_evaluations, 8);
                Ok(val)
            },
            |_seed, _enc, final_val, _progress| {
                Ok(AudioTrack {
                    samples: vec![final_val as f32],
                    sample_rate: 48_000,
                    channels: 1,
                    stems: Vec::new(),
                })
            },
        )
        .unwrap();

        assert_eq!(
            events,
            vec![
                Progress::Loading(gen_core::LoadPhase::EncodingPrompt),
                Progress::PromptEncodingComplete,
                Progress::Step {
                    current: 1,
                    total: 4
                },
                Progress::Step {
                    current: 2,
                    total: 4
                },
                Progress::Step {
                    current: 3,
                    total: 4
                },
                Progress::Step {
                    current: 4,
                    total: 4
                },
                Progress::Decoding,
            ]
        );
        let phases: Vec<MemoryPhase> = observer
            .recorded_render_phases()
            .iter()
            .map(|(phase, _)| *phase)
            .collect();
        assert_eq!(
            phases,
            vec![
                MemoryPhase::Conditioning,
                MemoryPhase::Denoise,
                MemoryPhase::Decode
            ]
        );
        match report.output {
            Some(GenerationOutput::Audio(track)) => {
                // Initial 1.0 + sum(2.0 * dt) where sum(dt) = -1.0 -> -1.0
                assert!((track.samples[0] - (-1.0)).abs() < 1e-5);
            }
            other => panic!("expected AudioTrack, got {other:?}"),
        }

        // Mid-loop cancellation after step 2 returns typed Error::Canceled with only 2 steps emitted.
        let cancel_req = GenerationRequest {
            cancel: CancelFlag::new(),
            ..req.clone()
        };
        let cancel_handle = cancel_req.cancel.clone();
        let mut cancel_events = Vec::new();
        let err = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &cancel_req,
            &plan,
            None,
            None,
            &mut |ev| {
                if matches!(ev, Progress::Step { current: 2, .. }) {
                    cancel_handle.cancel();
                }
                cancel_events.push(ev);
            },
            |progress| gen_core::with_prompt_encoding(progress, || Ok::<_, AudioError>(())),
            |_seed, _| Ok(0.0f64),
            |seed, _, init, progress| {
                let (val, _) = run_flow_euler(
                    "fixture_flow_euler",
                    "flow-match-euler",
                    &schedule,
                    1,
                    init,
                    seed,
                    &cancel_req.cancel,
                    progress,
                    |_idx, x, _t, dt, _cancel| Ok(x + dt),
                )?;
                Ok(val)
            },
            |_seed, _, _, _| unreachable!("decode must not run after mid-loop cancel"),
        )
        .unwrap_err();
        assert!(matches!(err, gen_core::Error::Canceled));
        assert_eq!(
            cancel_events,
            vec![
                Progress::Loading(gen_core::LoadPhase::EncodingPrompt),
                Progress::PromptEncodingComplete,
                Progress::Step {
                    current: 1,
                    total: 4
                },
                Progress::Step {
                    current: 2,
                    total: 4
                },
            ]
        );
    }

    #[test]
    fn validate_audio_plan_pre_load_rejects_mismatched_request_load_or_modality() {
        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/a")));
        let other_spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/models/b")));
        let req = GenerationRequest {
            prompt: "rain on tin roof".into(),
            steps: Some(4),
            seed: Some(7),
            ..Default::default()
        };
        let schedule = FlowMatchSchedule::descending(4, 0.0, 5.0, true, 1000);
        let stream = AudioStream {
            sample_rate: 48_000,
            channels: 1,
            latent_frames: 1500,
            latent_channels: 128,
            output_duration_secs: 4.0,
            denoised_duration_secs: 30.0,
        };
        let pricing = AudioPassPricing::flow_euler(4, 2, &stream).unwrap();
        let plan = RenderPlan::audio(
            &desc,
            &req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: schedule.direction(),
                sigmas: schedule.sigmas_f32(),
                executed_steps: 4,
                guidance: 4.0,
                stream,
                pricing,
            },
        )
        .unwrap()
        .bind_load(&spec);

        assert!(validate_audio_plan_pre_load(&plan, &desc, &req, &spec).is_ok());

        let mut other_req = req.clone();
        other_req.prompt = "different prompt".into();
        assert!(matches!(
            validate_audio_plan_pre_load(&plan, &desc, &other_req, &spec),
            Err(gen_core::Error::Unsupported(_))
        ));

        assert!(matches!(
            validate_audio_plan_pre_load(&plan, &desc, &req, &other_spec),
            Err(gen_core::Error::Unsupported(_))
        ));

        let non_audio_plan =
            RenderPlan::decode_stage(&desc, 64, 64, 1, 7, "pid_sde", vec![0.999, 0.0], 1).unwrap();
        assert!(matches!(
            validate_audio_plan_pre_load(&non_audio_plan, &desc, &req, &spec),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    #[test]
    fn sw7047_shared_audio_chained_runner_executes_renoise_continue_cancel_cleanup_and_guidance() {
        use candle_core::Device;
        use gen_core::{
            resolve_chained_denoise_plan, ChainedDenoisePassDefaults, ChainedDenoisePassEntry,
            ChainedDenoisePassesSpec,
        };

        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(
            "/nonexistent-audio-chain",
        )));

        // 1. Two-pass audio chain (pass 0: 3 steps full; pass 1: 2 steps denoise=0.5 Renoise)
        let chain_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry {
                steps: Some(3),
                denoise: Some(1.0),
                guidance: Some(4.0),
                guidance_operator: Some(GuidanceOperator::PlainCfg),
                ..Default::default()
            },
            ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(0.5),
                guidance: Some(6.0),
                guidance_operator: Some(GuidanceOperator::CfgRescale),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                ..Default::default()
            },
        ]);
        let req = GenerationRequest {
            prompt: "warm analog synth pad".into(),
            steps: Some(3),
            seed: Some(12345),
            features: gen_core::FeatureParams {
                chained_denoise_passes: Some(chain_spec.clone()),
                ..Default::default()
            },
            ..Default::default()
        };

        let schedule0 = FlowMatchSchedule::descending(3, 0.0, 5.0, true, 1000);
        let stream = AudioStream {
            sample_rate: 48_000,
            channels: 1,
            latent_frames: 4,
            latent_channels: 2,
            output_duration_secs: 4.0,
            denoised_duration_secs: 4.0,
        };
        let pricing = AudioPassPricing::flow_euler(3, 2, &stream).unwrap();
        let plan = RenderPlan::audio(
            &desc,
            &req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: schedule0.direction(),
                sigmas: schedule0.sigmas_f32(),
                executed_steps: 3,
                guidance: 4.0,
                stream,
                pricing,
            },
        )
        .unwrap()
        .bind_load(&spec);

        let resolved = resolve_chained_denoise_plan(
            "audio_chain_test",
            &chain_spec,
            plan.base_seed(),
            0,
            req.steps,
            None,
            None,
            Some(4.0),
            &ChainedDenoisePassDefaults::new(3, "flow-match-euler", "flow-match-shifted"),
            |_pass_idx, _sched, schedule_steps| {
                Ok(
                    FlowMatchSchedule::descending(schedule_steps, 0.0, 5.0, true, 1000)
                        .sigmas_f32(),
                )
            },
        )
        .unwrap();
        let runner_plan = ChainedPassRunnerPlan::compile_from_resolved(&resolved).unwrap();
        assert_eq!(runner_plan.total_executed_outer_steps, 5);

        struct RecordingLife {
            log: Vec<String>,
        }
        impl AudioChainedPassLifecycle for RecordingLife {
            fn begin_pass(&mut self, pass: &CompiledChainedPass) -> Result<()> {
                self.log.push(format!("begin:{}", pass.pass_index));
                Ok(())
            }
            fn end_pass(&mut self, pass: &CompiledChainedPass) -> Result<()> {
                self.log.push(format!("end:{}", pass.pass_index));
                Ok(())
            }
        }

        let mut life = RecordingLife { log: Vec::new() };
        let mut events = Vec::new();
        let mut seen_operators = Vec::new();
        let report = run_audio_render_plan_with_chained_passes(
            &route,
            &spec,
            &desc,
            &req,
            &plan,
            Some(&runner_plan),
            None,
            None,
            &mut |ev| events.push(ev),
            |_progress| Ok(()),
            |_seed, _| {
                Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).map_err(Into::into)
            },
            |_seed, _, _, _| unreachable!("chained path must not call single-pass denoise"),
            |chained, _, initial, progress| {
                run_chained_audio_flow_euler(
                    "fixture_audio_chained",
                    AudioScheduleDirection::Descending,
                    1000,
                    EulerUpdateOp::AffineDt,
                    2,
                    chained,
                    initial,
                    &req.cancel,
                    progress,
                    &mut life,
                    |pass, _step_idx, latents, _timestep, _cancel| {
                        seen_operators.push((pass.pass_index, pass.guidance_operator));
                        // Route through the shared guidance-operator seam!
                        let cond = latents.affine(0.5, 0.25)?;
                        let uncond = latents.affine(0.1, -0.05)?;
                        combine_audio_pass_guidance(
                            pass.guidance_operator,
                            GuidanceOperator::PlainCfg,
                            &cond,
                            Some(&uncond),
                            GuidanceCombineParams::new(pass.guidance.unwrap_or(1.0), cond.dims()),
                        )
                    },
                )
            },
            |_seed, _, final_latent, _| {
                let samples = final_latent.flatten_all()?.to_vec1::<f32>()?;
                Ok(AudioTrack {
                    samples,
                    sample_rate: 48_000,
                    channels: 1,
                    stems: Vec::new(),
                })
            },
        )
        .unwrap();

        // Monotone job-wide outer-step progress: 1..=5 then Decoding.
        assert_eq!(
            events,
            vec![
                Progress::Step {
                    current: 1,
                    total: 5
                },
                Progress::Step {
                    current: 2,
                    total: 5
                },
                Progress::Step {
                    current: 3,
                    total: 5
                },
                Progress::Step {
                    current: 4,
                    total: 5
                },
                Progress::Step {
                    current: 5,
                    total: 5
                },
                Progress::Decoding,
            ]
        );
        assert_eq!(life.log, vec!["begin:0", "end:0", "begin:1", "end:1"]);
        assert_eq!(
            seen_operators,
            vec![
                (0, Some(GuidanceOperator::PlainCfg)),
                (0, Some(GuidanceOperator::PlainCfg)),
                (0, Some(GuidanceOperator::PlainCfg)),
                (1, Some(GuidanceOperator::CfgRescale)),
                (1, Some(GuidanceOperator::CfgRescale)),
            ]
        );
        let chained_report = report
            .chained_denoise
            .as_ref()
            .expect("GenerationReport::chained_denoise must be populated");
        assert_eq!(chained_report.total_executed_outer_steps, 5);
        assert_eq!(chained_report.passes.len(), 2);
        assert_eq!(chained_report.passes[0].pass_seed, 12345);
        assert_ne!(chained_report.passes[1].pass_seed, 12345);
        assert_eq!(chained_report.total_internal_evaluations, 10);

        // 2. Ascending direction (MMAudio ODE convention) executes cleanly too.
        let mut asc_life = NoopAudioChainedPassLifecycle;
        let asc_init = Tensor::zeros((1, 2, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
        let (_asc_out, asc_report) = run_chained_audio_flow_euler(
            "fixture_audio_asc",
            AudioScheduleDirection::Ascending,
            1,
            EulerUpdateOp::MulDt,
            1,
            &runner_plan,
            asc_init,
            &CancelFlag::new(),
            &mut |_| {},
            &mut asc_life,
            |_pass, _step_idx, latents, _t, _cancel| Ok(latents.affine(0.25, 0.1)?),
        )
        .unwrap();
        assert_eq!(asc_report.total_executed_outer_steps, 5);

        // 3. Mid-pass cancellation guarantees end_pass cleanup and returns typed Canceled!
        let cancel_flag = CancelFlag::new();
        let cancel_handle = cancel_flag.clone();
        let mut cancel_life = RecordingLife { log: Vec::new() };
        let cancel_init = Tensor::zeros((1, 2, 4), candle_core::DType::F32, &Device::Cpu).unwrap();
        let err = run_chained_audio_flow_euler(
            "fixture_audio_cancel",
            AudioScheduleDirection::Descending,
            1000,
            EulerUpdateOp::AffineDt,
            1,
            &runner_plan,
            cancel_init,
            &cancel_flag,
            &mut |ev| {
                if matches!(ev, Progress::Step { current: 4, .. }) {
                    cancel_handle.cancel();
                }
            },
            &mut cancel_life,
            |_pass, _step, latents, _t, _cancel| Ok(latents.clone()),
        )
        .unwrap_err();
        assert!(matches!(err, AudioError::Canceled));
        // Both pass 0 and cancelled pass 1 MUST have invoked end_pass cleanup!
        assert_eq!(
            cancel_life.log,
            vec!["begin:0", "end:0", "begin:1", "end:1"]
        );

        // 4. Absent feature (chained_plan = None) runs exact single-pass path with chained_denoise == None.
        let single_req = GenerationRequest {
            prompt: "warm analog synth pad".into(),
            steps: Some(3),
            seed: Some(12345),
            ..Default::default()
        };
        let single_plan = RenderPlan::audio(
            &desc,
            &single_req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: schedule0.direction(),
                sigmas: schedule0.sigmas_f32(),
                executed_steps: 3,
                guidance: 4.0,
                stream: AudioStream {
                    sample_rate: 48_000,
                    channels: 1,
                    latent_frames: 4,
                    latent_channels: 2,
                    output_duration_secs: 4.0,
                    denoised_duration_secs: 4.0,
                },
                pricing: AudioPassPricing::flow_euler(
                    3,
                    2,
                    &AudioStream {
                        sample_rate: 48_000,
                        channels: 1,
                        latent_frames: 4,
                        latent_channels: 2,
                        output_duration_secs: 4.0,
                        denoised_duration_secs: 4.0,
                    },
                )
                .unwrap(),
            },
        )
        .unwrap()
        .bind_load(&spec);
        let single_report = run_audio_render_plan_with_chained_passes(
            &route,
            &spec,
            &desc,
            &single_req,
            &single_plan,
            None,
            None,
            None,
            &mut |_| {},
            |_| Ok(()),
            |_, _| Ok(0.0f32),
            |_, _, v, _| Ok(v),
            |_, _, _, _| unreachable!("absent feature must not invoke chained path"),
            |_, _, v, _| {
                Ok(AudioTrack {
                    samples: vec![v],
                    sample_rate: 48_000,
                    channels: 1,
                    stems: Vec::new(),
                })
            },
        )
        .unwrap();
        assert!(single_report.chained_denoise.is_none());

        // 5. Audio RenderPlan refuses spatial PixelRoundTrip and spatial LatentResample before load!
        let bad_pixel_req = GenerationRequest {
            prompt: "bad audio spatial".into(),
            features: gen_core::FeatureParams {
                chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry::new(2, 1.0),
                    ChainedDenoisePassEntry {
                        steps: Some(2),
                        denoise: Some(0.5),
                        transition: Some(ChainedDenoiseTransitionMode::PixelRoundTrip {
                            width: 512,
                            height: 512,
                        }),
                        ..Default::default()
                    },
                ])),
                ..Default::default()
            },
            ..single_req.clone()
        };
        let bad_pixel_stream = AudioStream {
            sample_rate: 48_000,
            channels: 1,
            latent_frames: 4,
            latent_channels: 2,
            output_duration_secs: 4.0,
            denoised_duration_secs: 4.0,
        };
        let bad_pixel_plan = RenderPlan::audio(
            &desc,
            &bad_pixel_req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: schedule0.direction(),
                sigmas: schedule0.sigmas_f32(),
                executed_steps: 3,
                guidance: 4.0,
                stream: bad_pixel_stream.clone(),
                pricing: AudioPassPricing::flow_euler(3, 2, &bad_pixel_stream).unwrap(),
            },
        );
        assert!(bad_pixel_plan.is_err());
    }

    #[test]
    fn sw7047_shipping_audio_entry_point_non_terminal_clean_estimate_and_validation() {
        use candle_core::Device;
        use gen_core::{ChainedDenoisePassEntry, ChainedDenoisePassesSpec};

        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(
            "/nonexistent-audio-shipping-chain",
        )));
        let stream = AudioStream {
            sample_rate: 48_000,
            channels: 1,
            latent_frames: 4,
            latent_channels: 2,
            output_duration_secs: 4.0,
            denoised_duration_secs: 4.0,
        };

        // 1. Shipping entry point (`run_audio_render_plan` + `run_tensor_flow_euler`) automatically
        //    executes multi-pass chains (Descending AND Ascending) with ZERO family chain loops,
        //    populates `GenerationReport.chained_denoise`, and dispatches per-pass `guidance_operator`!
        let chain_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry {
                steps: Some(3),
                denoise: Some(1.0),
                guidance_operator: Some(GuidanceOperator::PlainCfg),
                ..Default::default()
            },
            ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(0.5),
                guidance_operator: Some(GuidanceOperator::CfgRescale),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                ..Default::default()
            },
        ]);

        for (direction, update_op, schedule) in [
            (
                AudioScheduleDirection::Descending,
                EulerUpdateOp::AffineDt,
                FlowMatchSchedule::descending(3, 0.0, 5.0, true, 1000),
            ),
            (
                AudioScheduleDirection::Ascending,
                EulerUpdateOp::MulDt,
                FlowMatchSchedule::ascending_unit(3),
            ),
        ] {
            let req = GenerationRequest {
                prompt: "shipping audio chain".into(),
                steps: Some(3),
                seed: Some(777),
                features: gen_core::FeatureParams {
                    chained_denoise_passes: Some(chain_spec.clone()),
                    ..Default::default()
                },
                ..Default::default()
            };
            let pricing = AudioPassPricing::flow_euler(3, 2, &stream).unwrap();
            let plan = RenderPlan::audio(
                &desc,
                &req,
                AudioPassSpec {
                    sampler: "flow-match-euler",
                    scheduler: "flow-match-shifted",
                    direction,
                    sigmas: schedule.sigmas_f32(),
                    executed_steps: 3,
                    guidance: 4.0,
                    stream: stream.clone(),
                    pricing,
                },
            )
            .unwrap()
            .bind_load(&spec);

            let mut events = Vec::new();
            let mut active_ops = Vec::new();
            let report = run_audio_render_plan(
                &route,
                &spec,
                &desc,
                &req,
                &plan,
                None,
                None,
                &mut |ev| events.push(ev),
                |_| Ok(()),
                |_seed, _| {
                    Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu)
                        .map_err(Into::into)
                },
                |seed, _, initial, progress| {
                    let (out, state) = run_tensor_flow_euler(
                        "shipping_audio_test",
                        "flow-match-euler",
                        &schedule,
                        update_op,
                        2,
                        initial,
                        seed,
                        &req.cancel,
                        progress,
                        |_step, latents, _t, _cancel| {
                            active_ops.push(active_audio_pass_guidance_operator());
                            let cond = latents.affine(0.6, 0.2)?;
                            let uncond = latents.affine(0.1, -0.1)?;
                            combine_active_audio_guidance(
                                GuidanceOperator::PlainCfg,
                                &cond,
                                Some(&uncond),
                                GuidanceCombineParams::new(4.0, cond.dims()),
                            )
                        },
                    )?;
                    assert_eq!(state.completed_outer_steps, 5);
                    Ok(out)
                },
                |_seed, _, final_latent, _| {
                    Ok(AudioTrack {
                        samples: final_latent.flatten_all()?.to_vec1::<f32>()?,
                        sample_rate: 48_000,
                        channels: 1,
                        stems: Vec::new(),
                    })
                },
            )
            .unwrap();

            assert_eq!(active_audio_pass_guidance_operator(), None);
            assert_eq!(
                active_ops,
                vec![
                    Some(GuidanceOperator::PlainCfg),
                    Some(GuidanceOperator::PlainCfg),
                    Some(GuidanceOperator::PlainCfg),
                    Some(GuidanceOperator::CfgRescale),
                    Some(GuidanceOperator::CfgRescale),
                ]
            );
            assert_eq!(
                events,
                vec![
                    Progress::Step {
                        current: 1,
                        total: 5
                    },
                    Progress::Step {
                        current: 2,
                        total: 5
                    },
                    Progress::Step {
                        current: 3,
                        total: 5
                    },
                    Progress::Step {
                        current: 4,
                        total: 5
                    },
                    Progress::Step {
                        current: 5,
                        total: 5
                    },
                    Progress::Decoding,
                ]
            );
            let chained = report
                .chained_denoise
                .as_ref()
                .expect("shipping run_audio_render_plan must populate report.chained_denoise");
            assert_eq!(chained.passes.len(), 2);
            assert_eq!(chained.total_executed_outer_steps, 5);
        }

        // 2. Absent feature (`chained_denoise_passes: None`) preserves exact single-pass identity!
        let single_schedule = FlowMatchSchedule::descending(3, 0.0, 5.0, true, 1000);
        let single_req = GenerationRequest {
            prompt: "single pass audio".into(),
            steps: Some(3),
            seed: Some(777),
            ..Default::default()
        };
        let single_plan = RenderPlan::audio(
            &desc,
            &single_req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: AudioScheduleDirection::Descending,
                sigmas: single_schedule.sigmas_f32(),
                executed_steps: 3,
                guidance: 4.0,
                stream: stream.clone(),
                pricing: AudioPassPricing::flow_euler(3, 1, &stream).unwrap(),
            },
        )
        .unwrap()
        .bind_load(&spec);
        let mut single_calls = 0usize;
        let single_report = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &single_req,
            &single_plan,
            None,
            None,
            &mut |_| {},
            |_| Ok(()),
            |_, _| {
                Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).map_err(Into::into)
            },
            |seed, _, initial, progress| {
                let (out, state) = run_tensor_flow_euler(
                    "shipping_audio_single",
                    "flow-match-euler",
                    &single_schedule,
                    EulerUpdateOp::AffineDt,
                    1,
                    initial,
                    seed,
                    &single_req.cancel,
                    progress,
                    |_step, latents, _t, _cancel| {
                        single_calls += 1;
                        Ok(latents.affine(0.2, 0.0)?)
                    },
                )?;
                assert_eq!(state.completed_outer_steps, 3);
                Ok(out)
            },
            |_, _, final_latent, _| {
                Ok(AudioTrack {
                    samples: final_latent.flatten_all()?.to_vec1::<f32>()?,
                    sample_rate: 48_000,
                    channels: 1,
                    stems: Vec::new(),
                })
            },
        )
        .unwrap();
        assert_eq!(single_calls, 3);
        assert!(single_report.chained_denoise.is_none());

        // 3. Fail-closed refusal when `chained_denoise_passes: Some(...)` is passed to a route
        //    whose denoise closure does not invoke the shared chained runner!
        let unchained_req = GenerationRequest {
            prompt: "bespoke route".into(),
            steps: Some(3),
            seed: Some(777),
            features: gen_core::FeatureParams {
                chained_denoise_passes: Some(chain_spec.clone()),
                ..Default::default()
            },
            ..Default::default()
        };
        let unchained_plan = RenderPlan::audio(
            &desc,
            &unchained_req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: AudioScheduleDirection::Descending,
                sigmas: single_schedule.sigmas_f32(),
                executed_steps: 3,
                guidance: 4.0,
                stream: stream.clone(),
                pricing: AudioPassPricing::flow_euler(3, 1, &stream).unwrap(),
            },
        )
        .unwrap()
        .bind_load(&spec);
        let unchained_err = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &unchained_req,
            &unchained_plan,
            None,
            None,
            &mut |_| {},
            |_| Ok(()),
            |_, _| Ok(0.0f32),
            |_, _, v, _| Ok(v),
            |_, _, v, _| {
                Ok(AudioTrack {
                    samples: vec![v],
                    sample_rate: 48_000,
                    channels: 1,
                    stems: Vec::new(),
                })
            },
        )
        .unwrap_err();
        assert!(matches!(unchained_err, gen_core::Error::Unsupported(_)));

        // 4. Non-terminal Flow clean estimate `x0` works cleanly for BOTH Descending and Ascending!
        //    Check exact mathematical recovery: x0 = 2.0, eps = 6.0.
        //    - Descending at s = 0.5: x_s = 0.5*2 + 0.5*6 = 4.0, v = eps - x0 = 4.0 -> x0 = 4.0 + (-0.5)*4.0 = 2.0.
        //    - Ascending at t = 0.5:  x_t = 0.5*2 + 0.5*6 = 4.0, v = x0 - eps = -4.0 -> x0 = 4.0 + (0.5)*(-4.0) = 2.0.
        let desc_non_terminal = FlowMatchSchedule::from_resolved_sigmas(
            &[1.0, 0.75, 0.5],
            AudioScheduleDirection::Descending,
            1,
        )
        .unwrap();
        let desc_driver = AudioFlowEulerDriver::new(
            "desc_non_terminal",
            desc_non_terminal,
            1,
            |_step: usize, latents: &f64, _t: f64, dt: f64, _cancel: &CancelFlag| -> Result<f64> {
                // Constant velocity v = eps - x0 = 6.0 - 2.0 = 4.0 along exact Flow line.
                Ok(*latents + 4.0 * dt)
            },
        );
        let mut desc_state = DriverRunState::new();
        let mut noop_prog = |_: Progress| {};
        let mut desc_hooks = StepHooks::new(&mut noop_prog);
        let desc_out = desc_driver
            .run_slice(
                SliceInput {
                    pass: 0,
                    phase: 0,
                    span: 0..2,
                    total_steps: 2,
                    transition: gen_core::driver::SliceTransition::Start,
                    history: gen_core::driver::DriverHistoryPolicy::Reset,
                    request_boundary_estimate: true,
                    geometry: None,
                    seed: 1,
                    cancel: &CancelFlag::new(),
                    state: BoundaryState::XSigma(6.0f64),
                },
                &mut desc_state,
                &mut desc_hooks,
            )
            .unwrap();
        match desc_out {
            BoundaryState::CleanEstimate { latent, source } => {
                assert!((latent - 2.0).abs() < 1e-9, "got {latent}");
                assert_eq!(source, EstimateSource::EndpointEvaluation);
            }
            other => panic!("expected CleanEstimate, got {other:?}"),
        }
        assert_eq!(desc_state.boundary_evaluations, 1);
        assert_eq!(desc_state.internal_evaluations, 3);

        let asc_non_terminal = FlowMatchSchedule::from_resolved_sigmas(
            &[1.0, 0.75, 0.5],
            AudioScheduleDirection::Ascending,
            1,
        )
        .unwrap();
        let asc_driver = AudioFlowEulerDriver::new(
            "asc_non_terminal",
            asc_non_terminal,
            1,
            |_step: usize, latents: &f64, _t: f64, dt: f64, _cancel: &CancelFlag| -> Result<f64> {
                // Constant velocity v = x0 - eps = 2.0 - 6.0 = -4.0 along exact Ascending ODE line.
                Ok(*latents + (-4.0) * dt)
            },
        );
        let mut asc_state = DriverRunState::new();
        let mut asc_hooks = StepHooks::new(&mut noop_prog);
        let asc_out = asc_driver
            .run_slice(
                SliceInput {
                    pass: 0,
                    phase: 0,
                    span: 0..2,
                    total_steps: 2,
                    transition: gen_core::driver::SliceTransition::Start,
                    history: gen_core::driver::DriverHistoryPolicy::Reset,
                    request_boundary_estimate: true,
                    geometry: None,
                    seed: 1,
                    cancel: &CancelFlag::new(),
                    state: BoundaryState::XSigma(6.0f64),
                },
                &mut asc_state,
                &mut asc_hooks,
            )
            .unwrap();
        match asc_out {
            BoundaryState::CleanEstimate { latent, source } => {
                assert!((latent - 2.0).abs() < 1e-9, "got {latent}");
                assert_eq!(source, EstimateSource::EndpointEvaluation);
            }
            other => panic!("expected CleanEstimate, got {other:?}"),
        }
        assert_eq!(asc_state.boundary_evaluations, 1);
        assert_eq!(asc_state.internal_evaluations, 3);

        // 5. `FlowMatchSchedule::from_resolved_sigmas` rejects s > 1.0 for Ascending schedules
        //    so ODE time t = 1.0 - s can never go negative!
        assert!(FlowMatchSchedule::from_resolved_sigmas(
            &[1.5, 0.5, 0.0],
            AudioScheduleDirection::Ascending,
            1
        )
        .is_err());

        // 6. Audio validation AND runtime consistently refuse LatentResample with temporal_factor != 1!
        let bad_temporal_req = GenerationRequest {
            prompt: "bad audio temporal resample".into(),
            steps: Some(3),
            seed: Some(12),
            features: gen_core::FeatureParams {
                chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry::new(2, 1.0),
                    ChainedDenoisePassEntry {
                        steps: Some(2),
                        denoise: Some(0.5),
                        transition: Some(ChainedDenoiseTransitionMode::LatentResample {
                            spatial_factor: (1, 1),
                            temporal_factor: 2,
                        }),
                        ..Default::default()
                    },
                ])),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(RenderPlan::audio(
            &desc,
            &bad_temporal_req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: AudioScheduleDirection::Descending,
                sigmas: single_schedule.sigmas_f32(),
                executed_steps: 3,
                guidance: 4.0,
                stream: stream.clone(),
                pricing: AudioPassPricing::flow_euler(3, 1, &stream).unwrap(),
            },
        )
        .is_err());

        let temporal_resolved = resolve_chained_denoise_plan(
            "audio_temporal_runtime_refusal",
            bad_temporal_req
                .features
                .chained_denoise_passes
                .as_ref()
                .unwrap(),
            12,
            0,
            Some(2),
            Some("flow-match-euler"),
            Some("flow-match-shifted"),
            Some(4.0),
            &ChainedDenoisePassDefaults::new(2, "flow-match-euler", "flow-match-shifted"),
            |_, _, n| Ok(FlowMatchSchedule::descending(n, 0.0, 5.0, true, 1000).sigmas_f32()),
        )
        .unwrap();
        let temporal_runner_plan =
            ChainedPassRunnerPlan::compile_from_resolved(&temporal_resolved).unwrap();
        let mut noop_life = NoopAudioChainedPassLifecycle;
        let runtime_temporal_err = run_chained_audio_flow_euler(
            "audio_temporal_runtime_refusal",
            AudioScheduleDirection::Descending,
            1000,
            EulerUpdateOp::AffineDt,
            1,
            &temporal_runner_plan,
            Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).unwrap(),
            &CancelFlag::new(),
            &mut |_| {},
            &mut noop_life,
            |_pass, _step, latents, _t, _cancel| Ok(latents.clone()),
        )
        .unwrap_err();
        assert!(
            runtime_temporal_err.to_string().contains("LatentResample"),
            "unexpected runtime temporal error: {runtime_temporal_err}"
        );
    }

    #[test]
    fn sw7051_audio_chained_runner_rejects_unsupported_non_euler_samplers() {
        use candle_core::Device;
        use gen_core::{ChainedDenoisePassEntry, ChainedDenoisePassesSpec};

        let schedule = FlowMatchSchedule::descending(3, 0.0, 5.0, true, 1000);
        for unsupported in ["pingpong", "rk4", "dpmpp", "dpmpp_2m"] {
            let spec = ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(1.0),
                sampler: Some(unsupported.into()),
                ..Default::default()
            }]);
            let resolved = resolve_chained_denoise_plan(
                "audio_sampler_guard",
                &spec,
                42,
                0,
                Some(2),
                Some("flow-match-euler"),
                Some("flow-match-shifted"),
                Some(4.0),
                &ChainedDenoisePassDefaults::new(2, "flow-match-euler", "flow-match-shifted"),
                |_, _, n| Ok(schedule.canonical_sigmas_f32_for_steps(n)),
            )
            .unwrap();
            let runner_plan = ChainedPassRunnerPlan::compile_from_resolved(&resolved).unwrap();
            let mut life = NoopAudioChainedPassLifecycle;
            let mut evals = 0usize;
            let err = run_chained_audio_flow_euler(
                "audio_sampler_guard",
                AudioScheduleDirection::Descending,
                1000,
                EulerUpdateOp::AffineDt,
                1,
                &runner_plan,
                Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).unwrap(),
                &CancelFlag::new(),
                &mut |_| {},
                &mut life,
                |_pass, _step, latents, _t, _cancel| {
                    evals += 1;
                    Ok(latents.clone())
                },
            )
            .expect_err("non-Euler audio sampler must fail closed");
            assert_eq!(
                evals, 0,
                "unsupported sampler {unsupported} must fail before any model evaluation"
            );
            assert!(
                matches!(err, AudioError::Unsupported(_)),
                "expected Unsupported for {unsupported}, got {err:?}"
            );
        }

        // Shipping Euler sampler names succeed cleanly.
        for supported in [
            "euler",
            "flow-match-euler",
            "flow_match_euler",
            "mmaudio-euler",
        ] {
            assert!(
                is_flow_euler_audio_sampler(supported),
                "{supported} must be recognized as a flow-Euler audio sampler"
            );
            let spec = ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(1.0),
                sampler: Some(supported.into()),
                ..Default::default()
            }]);
            let resolved = resolve_chained_denoise_plan(
                "audio_sampler_ok",
                &spec,
                42,
                0,
                Some(2),
                Some(supported),
                Some("flow-match-shifted"),
                Some(4.0),
                &ChainedDenoisePassDefaults::new(2, supported, "flow-match-shifted"),
                |_, _, n| Ok(schedule.canonical_sigmas_f32_for_steps(n)),
            )
            .unwrap();
            let runner_plan = ChainedPassRunnerPlan::compile_from_resolved(&resolved).unwrap();
            let mut life = NoopAudioChainedPassLifecycle;
            let (_out, report) = run_chained_audio_flow_euler(
                "audio_sampler_ok",
                AudioScheduleDirection::Descending,
                1000,
                EulerUpdateOp::AffineDt,
                1,
                &runner_plan,
                Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).unwrap(),
                &CancelFlag::new(),
                &mut |_| {},
                &mut life,
                |_pass, _step, latents, _t, _cancel| Ok(latents.affine(0.1, 0.0)?),
            )
            .unwrap();
            assert_eq!(report.total_executed_outer_steps, 2);
        }
    }

    #[test]
    fn sw7051_audio_chained_runner_forwards_pass_guidance_and_fails_closed_when_unconsumed() {
        use candle_core::Device;
        use gen_core::{ChainedDenoisePassEntry, ChainedDenoisePassesSpec};

        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(
            "/nonexistent-audio-guidance",
        )));
        let stream = AudioStream {
            sample_rate: 48_000,
            channels: 1,
            latent_frames: 4,
            latent_channels: 2,
            output_duration_secs: 4.0,
            denoised_duration_secs: 4.0,
        };
        let schedule = FlowMatchSchedule::descending(3, 0.0, 5.0, true, 1000);

        let chain_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(1.0),
                guidance: Some(2.5),
                ..Default::default()
            },
            ChainedDenoisePassEntry {
                steps: Some(2),
                denoise: Some(0.5),
                guidance: Some(7.5),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                ..Default::default()
            },
        ]);
        let req = GenerationRequest {
            prompt: "pass-local audio guidance".into(),
            steps: Some(3),
            seed: Some(99),
            features: gen_core::FeatureParams {
                chained_denoise_passes: Some(chain_spec),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = RenderPlan::audio(
            &desc,
            &req,
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: AudioScheduleDirection::Descending,
                sigmas: schedule.sigmas_f32(),
                executed_steps: 3,
                guidance: 4.0,
                stream: stream.clone(),
                pricing: AudioPassPricing::flow_euler(3, 2, &stream).unwrap(),
            },
        )
        .unwrap()
        .bind_load(&spec);

        let mut observed_guidances = Vec::new();
        let report = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &req,
            &plan,
            None,
            None,
            &mut |_| {},
            |_| Ok(()),
            |_, _| {
                Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).map_err(Into::into)
            },
            |seed, _, initial, progress| {
                let (out, _state) = run_tensor_flow_euler(
                    "audio_guidance_test",
                    "flow-match-euler",
                    &schedule,
                    EulerUpdateOp::AffineDt,
                    2,
                    initial,
                    seed,
                    &req.cancel,
                    progress,
                    |_step, latents, _t, _cancel| {
                        let g = resolve_active_chained_audio_guidance(4.0);
                        observed_guidances.push(g);
                        Ok(latents.affine(f64::from(g) * 0.1, 0.0)?)
                    },
                )?;
                Ok(out)
            },
            |_, _, final_latent, _| {
                Ok(AudioTrack {
                    samples: final_latent.flatten_all()?.to_vec1::<f32>()?,
                    sample_rate: 48_000,
                    channels: 1,
                    stems: Vec::new(),
                })
            },
        )
        .unwrap();

        assert_eq!(active_chained_audio_guidance(), None);
        assert_eq!(observed_guidances, vec![2.5, 2.5, 7.5, 7.5]);
        assert!(report.chained_denoise.is_some());

        // A predictor that ignores active chained audio guidance must fail closed on override!
        let unconsumed_err = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &req,
            &plan,
            None,
            None,
            &mut |_| {},
            |_| Ok(()),
            |_, _| {
                Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).map_err(Into::into)
            },
            |seed, _, initial, progress| {
                let (out, _state) = run_tensor_flow_euler(
                    "audio_guidance_unconsumed",
                    "flow-match-euler",
                    &schedule,
                    EulerUpdateOp::AffineDt,
                    2,
                    initial,
                    seed,
                    &req.cancel,
                    progress,
                    |_step, latents, _t, _cancel| Ok(latents.affine(0.4, 0.0)?),
                )?;
                Ok(out)
            },
            |_, _, _, _| unreachable!("decode must not run when guidance override is unconsumed"),
        )
        .expect_err("unconsumed per-pass audio guidance override must fail closed");
        assert!(
            matches!(unconsumed_err, gen_core::Error::Unsupported(_))
                && unconsumed_err
                    .to_string()
                    .contains("did not consume per-pass guidance"),
            "unexpected error: {unconsumed_err:?}"
        );
        assert_eq!(active_chained_audio_guidance(), None);
    }

    #[test]
    fn sw7051_audio_chained_runner_aligns_pass0_denoise_lt_1_and_fails_closed_on_unaligned_prior() {
        use candle_core::Device;
        use gen_core::{ChainedDenoisePassEntry, ChainedDenoisePassesSpec};

        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(
            "/nonexistent-audio-pass0-denoise",
        )));
        let stream = AudioStream {
            sample_rate: 48_000,
            channels: 1,
            latent_frames: 4,
            latent_channels: 2,
            output_duration_secs: 4.0,
            denoised_duration_secs: 4.0,
        };
        let chain_spec = ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry {
            steps: Some(2),
            denoise: Some(0.5),
            ..Default::default()
        }]);

        for (direction, update_op, schedule) in [
            (
                AudioScheduleDirection::Descending,
                EulerUpdateOp::AffineDt,
                FlowMatchSchedule::descending(4, 0.0, 5.0, true, 1000),
            ),
            (
                AudioScheduleDirection::Ascending,
                EulerUpdateOp::MulDt,
                FlowMatchSchedule::ascending_unit(4),
            ),
        ] {
            let req = GenerationRequest {
                prompt: "pass0 denoise < 1.0 audio".into(),
                steps: Some(4),
                seed: Some(321),
                features: gen_core::FeatureParams {
                    chained_denoise_passes: Some(chain_spec.clone()),
                    ..Default::default()
                },
                ..Default::default()
            };
            let plan = RenderPlan::audio(
                &desc,
                &req,
                AudioPassSpec {
                    sampler: "flow-match-euler",
                    scheduler: "flow-match-shifted",
                    direction,
                    sigmas: schedule.sigmas_f32(),
                    executed_steps: 4,
                    guidance: 4.0,
                    stream: stream.clone(),
                    pricing: AudioPassPricing::flow_euler(4, 1, &stream).unwrap(),
                },
            )
            .unwrap()
            .bind_load(&spec);

            // (a) Caller aligns initial latent to Pass 0's compiled entry sigma via
            //     `effective_chained_audio_start_sigma` -> succeeds with exact aligned input!
            let mut captured_entry_val = None;
            let mut captured_start_sigma = None;
            let report = run_audio_render_plan(
                &route,
                &spec,
                &desc,
                &req,
                &plan,
                None,
                None,
                &mut |_| {},
                |_| Ok(()),
                |seed, _| {
                    let start_sigma =
                        effective_chained_audio_start_sigma(&schedule, "flow-match-euler", seed)?;
                    assert!(
                        start_sigma > 0.0 && start_sigma < 1.0,
                        "pass0 denoise=0.5 must start strictly below 1.0, got {start_sigma}"
                    );
                    captured_start_sigma = Some(start_sigma);
                    let clean = Tensor::full(2.0_f32, (1, 2, 4), &Device::Cpu)?;
                    let noise = Tensor::full(10.0_f32, (1, 2, 4), &Device::Cpu)?;
                    let mixed = ((clean * f64::from(1.0 - start_sigma))?
                        + (noise * f64::from(start_sigma))?)?;
                    Ok(mixed)
                },
                |seed, _, initial, progress| {
                    let (out, state) = run_tensor_flow_euler(
                        "audio_pass0_aligned",
                        "flow-match-euler",
                        &schedule,
                        update_op,
                        1,
                        initial,
                        seed,
                        &req.cancel,
                        progress,
                        |step_idx, latents, _t, _cancel| {
                            if step_idx == 0 {
                                captured_entry_val =
                                    Some(latents.flatten_all()?.to_vec1::<f32>()?[0]);
                            }
                            Ok(Tensor::zeros_like(latents)?)
                        },
                    )?;
                    assert_eq!(state.completed_outer_steps, 2);
                    Ok(out)
                },
                |_, _, final_latent, _| {
                    Ok(AudioTrack {
                        samples: final_latent.flatten_all()?.to_vec1::<f32>()?,
                        sample_rate: 48_000,
                        channels: 1,
                        stems: Vec::new(),
                    })
                },
            )
            .unwrap();
            let start_sigma = captured_start_sigma.expect("start_sigma captured");
            let expected_mixed = 2.0 * (1.0 - start_sigma) + 10.0 * start_sigma;
            let got_entry = captured_entry_val.expect("step 0 latent captured");
            assert!(
                (got_entry - expected_mixed).abs() < 1e-5,
                "aligned latent mismatch for {direction:?}: got {got_entry}, expected {expected_mixed}"
            );
            let chained = report.chained_denoise.expect("chained report populated");
            assert_eq!(chained.total_executed_outer_steps, 2);

            // (b) Pure-prior caller skipping `effective_chained_audio_start_sigma` fails closed
            //     with `Error::Unsupported` and 0 model evaluations!
            let mut evals = 0usize;
            let err = run_audio_render_plan(
                &route,
                &spec,
                &desc,
                &req,
                &plan,
                None,
                None,
                &mut |_| {},
                |_| Ok(()),
                |_, _| {
                    Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu)
                        .map_err(Into::into)
                },
                |seed, _, initial, progress| {
                    let (out, _state) = run_tensor_flow_euler(
                        "audio_pass0_unaligned",
                        "flow-match-euler",
                        &schedule,
                        update_op,
                        1,
                        initial,
                        seed,
                        &req.cancel,
                        progress,
                        |_step, latents, _t, _cancel| {
                            evals += 1;
                            Ok(Tensor::zeros_like(latents)?)
                        },
                    )?;
                    Ok(out)
                },
                |_, _, _, _| unreachable!("decode must not run on unaligned pass0 denoise < 1.0"),
            )
            .expect_err("unaligned pure prior with pass0 denoise < 1.0 must fail closed");
            assert_eq!(evals, 0, "must fail before any model evaluation");
            assert!(
                matches!(err, gen_core::Error::Unsupported(_))
                    && err
                        .to_string()
                        .contains("effective_chained_audio_start_sigma"),
                "unexpected error for {direction:?}: {err:?}"
            );
        }
    }

    #[test]
    fn native_schedule_builder_preserves_shift_and_strength_across_changed_pass_lengths() {
        use candle_core::Device;
        use gen_core::{
            ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry, ChainedDenoisePassesSpec,
        };

        let strength = 0.6_f32;
        let shift = 3.0_f32;
        let native_fn = move |steps: usize| -> Result<Vec<f32>> {
            let steps = steps.max(1);
            let mut vals: Vec<f32> = (0..=steps)
                .map(|i| {
                    let t = 1.0 - (i as f32 / steps as f32);
                    let shifted = (shift * t) / (1.0 + (shift - 1.0) * t);
                    shifted * strength
                })
                .collect();
            vals[0] = strength;
            vals[steps] = 0.0;
            Ok(vals)
        };
        let base_sigmas = native_fn(8).unwrap();
        let schedule = FlowMatchSchedule::from_resolved_sigmas_with_builder(
            &base_sigmas,
            AudioScheduleDirection::Descending,
            1,
            native_fn,
        )
        .unwrap();

        let rebuilt_4 = schedule.try_canonical_sigmas_f32_for_steps(4).unwrap();
        let expected_4 = native_fn(4).unwrap();
        assert_eq!(rebuilt_4, expected_4);
        assert!((rebuilt_4[0] - strength).abs() < 1e-6);
        assert!(
            (rebuilt_4[2] - 0.5).abs() > 0.01,
            "must preserve shift & strength, not unshifted ramp"
        );

        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(
            "/nonexistent-sa3-shifted",
        )));
        let req = GenerationRequest {
            prompt: "shifted sa3 chain".into(),
            seed: Some(77),
            steps: Some(8),
            guidance: Some(4.0),
            features: gen_core::FeatureParams {
                chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry {
                        steps: Some(4),
                        denoise: Some(1.0),
                        transition: Some(ChainedDenoiseTransitionMode::Start),
                        history: Some(ChainedDenoiseHistoryPolicy::Reset),
                        ..Default::default()
                    },
                    ChainedDenoisePassEntry {
                        steps: Some(3),
                        denoise: Some(0.5),
                        transition: Some(ChainedDenoiseTransitionMode::Renoise),
                        history: Some(ChainedDenoiseHistoryPolicy::Reset),
                        ..Default::default()
                    },
                ])),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = RenderPlan::audio(
            &desc,
            &req,
            AudioPassSpec {
                sampler: "euler",
                scheduler: "sa3-shifted",
                direction: AudioScheduleDirection::Descending,
                sigmas: base_sigmas.clone(),
                executed_steps: 8,
                guidance: 4.0,
                stream: AudioStream {
                    sample_rate: 44_100,
                    channels: 2,
                    latent_frames: 4,
                    latent_channels: 4,
                    output_duration_secs: 1.0,
                    denoised_duration_secs: 1.0,
                },
                pricing: AudioPassPricing::flow_euler(
                    8,
                    2,
                    &AudioStream {
                        sample_rate: 44_100,
                        channels: 2,
                        latent_frames: 4,
                        latent_channels: 4,
                        output_duration_secs: 1.0,
                        denoised_duration_secs: 1.0,
                    },
                )
                .unwrap(),
            },
        )
        .unwrap()
        .bind_load(&spec);

        let mut observed_timesteps = Vec::<f64>::new();
        let report = run_audio_render_plan(
            &route,
            &spec,
            &desc,
            &req,
            &plan,
            None,
            None,
            &mut |_| {},
            |_| Ok(()),
            |_, _| {
                Tensor::ones((1, 2, 4), candle_core::DType::F32, &Device::Cpu).map_err(Into::into)
            },
            |seed, _, initial, progress| {
                let (out, _state) = run_tensor_flow_euler(
                    "sa3_shifted_test",
                    "euler",
                    &schedule,
                    EulerUpdateOp::MulDt,
                    1,
                    initial,
                    seed,
                    &req.cancel,
                    progress,
                    |_step, latents, t, _cancel| {
                        observed_timesteps.push(t);
                        Ok(Tensor::zeros_like(latents)?)
                    },
                )?;
                Ok(out)
            },
            |_, _, final_latent, _| {
                Ok(AudioTrack {
                    samples: final_latent.flatten_all()?.to_vec1::<f32>()?,
                    sample_rate: 44_100,
                    channels: 2,
                    stems: Vec::new(),
                })
            },
        )
        .unwrap();

        // Pass 0 (4 steps, denoise=1.0) must visit native_fn(4)[0..4], NOT unshifted [1.0, 0.75, 0.5, 0.25].
        let expected_p0: Vec<f64> = expected_4[..4].iter().map(|&s| f64::from(s)).collect();
        // Pass 1 (3 steps, denoise=0.5 -> full_steps=6, tail [3..6]) must visit native_fn(6)[3..6].
        let expected_p1_full = native_fn(6).unwrap();
        let expected_p1: Vec<f64> = expected_p1_full[3..6]
            .iter()
            .map(|&s| f64::from(s))
            .collect();
        assert_eq!(observed_timesteps.len(), 7);
        for (got, exp) in observed_timesteps[..4].iter().zip(&expected_p0) {
            assert!(
                (got - exp).abs() < 1e-5,
                "pass 0 mismatch: got {got}, expected {exp}"
            );
        }
        for (got, exp) in observed_timesteps[4..].iter().zip(&expected_p1) {
            assert!(
                (got - exp).abs() < 1e-5,
                "pass 1 mismatch: got {got}, expected {exp}"
            );
        }
        assert_eq!(
            report.chained_denoise.unwrap().total_executed_outer_steps,
            7
        );
    }

    #[test]
    fn shipping_audio_runner_dispatches_cfg_zero_star_and_fails_closed_when_ignored() {
        use candle_core::Device;
        use gen_core::guidance::{GuidanceCombineParams, GuidanceOperator};
        use gen_core::{
            ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry, ChainedDenoisePassesSpec,
        };

        let route = fixture_route();
        let desc = route.compute_descriptor();
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from(
            "/nonexistent-audio-guidance-op",
        )));
        let schedule = FlowMatchSchedule::ascending_unit(4);

        let run_with_op = |op: GuidanceOperator, honor_op: bool| -> gen_core::Result<Vec<f32>> {
            let req = GenerationRequest {
                prompt: "audio guidance op test".into(),
                seed: Some(91),
                steps: Some(4),
                guidance: Some(4.5),
                features: gen_core::FeatureParams {
                    chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                        ChainedDenoisePassEntry {
                            steps: Some(2),
                            denoise: Some(1.0),
                            guidance: Some(4.5),
                            guidance_operator: Some(op),
                            transition: Some(ChainedDenoiseTransitionMode::Start),
                            history: Some(ChainedDenoiseHistoryPolicy::Reset),
                            ..Default::default()
                        },
                    ])),
                    ..Default::default()
                },
                ..Default::default()
            };
            let plan = RenderPlan::audio(
                &desc,
                &req,
                AudioPassSpec {
                    sampler: "mmaudio-euler",
                    scheduler: "uniform-ode",
                    direction: AudioScheduleDirection::Ascending,
                    sigmas: schedule.sigmas_f32(),
                    executed_steps: 4,
                    guidance: 4.5,
                    stream: AudioStream {
                        sample_rate: 16_000,
                        channels: 1,
                        latent_frames: 2,
                        latent_channels: 4,
                        output_duration_secs: 1.0,
                        denoised_duration_secs: 1.0,
                    },
                    pricing: AudioPassPricing::flow_euler(
                        4,
                        2,
                        &AudioStream {
                            sample_rate: 16_000,
                            channels: 1,
                            latent_frames: 2,
                            latent_channels: 4,
                            output_duration_secs: 1.0,
                            denoised_duration_secs: 1.0,
                        },
                    )
                    .unwrap(),
                },
            )
            .unwrap()
            .bind_load(&spec);

            let report = run_audio_render_plan(
                &route,
                &spec,
                &desc,
                &req,
                &plan,
                None,
                None,
                &mut |_| {},
                |_| Ok(()),
                |_, _| {
                    Tensor::from_vec(vec![0.5_f32; 8], (1, 2, 4), &Device::Cpu).map_err(Into::into)
                },
                |seed, _, initial, progress| {
                    let (out, _state) = run_tensor_flow_euler(
                        "audio_guidance_op_test",
                        "mmaudio-euler",
                        &schedule,
                        EulerUpdateOp::MulDt,
                        2,
                        initial,
                        seed,
                        &req.cancel,
                        progress,
                        |_step, latents, _t, _cancel| {
                            let scale = resolve_active_chained_audio_guidance(4.5);
                            let cond = Tensor::from_vec(
                                vec![2.0_f32, 1.0, 0.5, 3.0, 1.5, -0.5, 2.5, 0.25],
                                latents.shape(),
                                latents.device(),
                            )?;
                            let uncond = Tensor::from_vec(
                                vec![0.5_f32, 0.25, -1.0, 0.5, 0.25, 1.0, 0.5, -0.5],
                                latents.shape(),
                                latents.device(),
                            )?;
                            if honor_op {
                                combine_active_audio_guidance(
                                    GuidanceOperator::PlainCfg,
                                    &cond,
                                    Some(&uncond),
                                    GuidanceCombineParams::new(scale, cond.dims()),
                                )
                            } else {
                                Ok(((&cond * f64::from(scale))?
                                    + (&uncond * (1.0 - f64::from(scale)))?)?)
                            }
                        },
                    )?;
                    Ok(out)
                },
                |_, _, final_latent, _| {
                    Ok(AudioTrack {
                        samples: final_latent.flatten_all()?.to_vec1::<f32>()?,
                        sample_rate: 16_000,
                        channels: 1,
                        stems: Vec::new(),
                    })
                },
            )?;
            let Some(gen_core::GenerationOutput::Audio(track)) = report.output else {
                panic!("expected audio output");
            };
            Ok(track.samples)
        };

        let plain = run_with_op(GuidanceOperator::PlainCfg, true).unwrap();
        let zero_star = run_with_op(GuidanceOperator::CfgZeroStar, true).unwrap();
        let max_diff = plain
            .iter()
            .zip(&zero_star)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "CFG-Zero* must measurably differ from plain CFG at the same scale (max_diff={max_diff})"
        );

        let ignored_err = run_with_op(GuidanceOperator::CfgZeroStar, false)
            .expect_err("predictor ignoring non-plain audio guidance_operator must fail closed");
        assert!(
            matches!(ignored_err, gen_core::Error::Unsupported(_))
                && ignored_err
                    .to_string()
                    .contains("combine_active_audio_guidance"),
            "unexpected error: {ignored_err:?}"
        );
    }
}
