//! Backend-generic Supra2 uniform Euler rectified-flow sampling loop (`SGA Pilot A`, `SW-7023`)
//! routed through [`gen_core::driver::FamilyDriver`].

use gen_backend::{LayerBackend, TensorBackend};
use gen_core::driver::{
    run_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState, DriverStepInfo,
    DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use gen_core::error::Error as CoreError;
use gen_core::exec_policy::ExecPolicy as _;
use gen_core::{BoundaryState, CancelFlag, Progress};
use gen_core_checkpoint::supra2::{euler_dt, euler_timesteps};

use crate::dit::SupraDit;

/// A batch of text conditioning: context `[B, M, ctx_dim]` and its additive mask `[B, 1, 1, M]`.
pub struct ContextBatch<'a, T> {
    pub context: &'a T,
    pub mask: &'a T,
}

impl<T> Clone for ContextBatch<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ContextBatch<'_, T> {}

/// Repeat one prompt's `[1, M, D]` context and `0/1` mask `n` times, returning `(ctx, mask)`.
pub fn broadcast<B: LayerBackend>(
    backend: &B,
    context: &B::Tensor,
    mask01: &[f32],
    n: usize,
) -> Result<(B::Tensor, B::Tensor), B::Error> {
    let ctx = backend.repeat(context, &[n, 1, 1])?;
    let device = backend.device(context)?;
    let mask = SupraDit::additive_mask(backend, &mask01.repeat(n), n, mask01.len(), &device)?;
    Ok((ctx, mask))
}

/// Static driver metadata identifying a backend realization of Supra2 uniform-Euler flow sampling.
#[derive(Clone, Copy, Debug)]
pub struct Supra2DriverMeta {
    pub driver_id: &'static str,
    pub renoise_from_clean: &'static str,
    pub geometry_change: &'static str,
    pub read_only_boundary_estimate: &'static str,
}

/// Conditional velocity plus optional unconditional velocity returned by one model pass.
pub type VelocityPair<T> = (T, Option<T>);

/// Forward evaluation seam for Supra2 uniform-Euler flow denoising (`SW-6970`, `PIPE-7`).
pub trait Supra2VelocityForward<T> {
    type Error: Into<CoreError>;

    /// Predict the conditional velocity and optional unconditional velocity `[B, C, S, S]` at
    /// flow time `t` and 0-based `step_index`.
    fn predict_velocity(
        &self,
        z: &T,
        t: f32,
        step_index: usize,
    ) -> Result<VelocityPair<T>, Self::Error>;
}

/// Evaluate one conditional (+ optional batched unconditional) DiT velocity pass.
pub fn predict_velocity_with_dit<B: LayerBackend>(
    dit: &SupraDit<B>,
    z: &B::Tensor,
    t: f32,
    cond: ContextBatch<'_, B::Tensor>,
    uncond: Option<ContextBatch<'_, B::Tensor>>,
) -> Result<VelocityPair<B::Tensor>, B::Error> {
    let b = dit.backend();
    let n = b.dims(z)?[0];
    match uncond {
        Some(u) => {
            let z2 = b.cat(&[z, z], 0)?;
            let tf = dit.timestep_features(&vec![t; 2 * n])?;
            let ctx = b.cat(&[cond.context, u.context], 0)?;
            let mask = b.cat(&[cond.mask, u.mask], 0)?;
            let both = dit.forward(&z2, &tf, &ctx, &mask)?;
            let [vc, vu] = b.split_two(&both, 0)?;
            Ok((vc, Some(vu)))
        }
        None => {
            let tf = dit.timestep_features(&vec![t; n])?;
            Ok((dit.forward(z, &tf, cond.context, cond.mask)?, None))
        }
    }
}

/// One CFG-combined velocity evaluation over [`SupraDit<B>`].
pub fn velocity<B: LayerBackend>(
    dit: &SupraDit<B>,
    z: &B::Tensor,
    t: f32,
    cond: ContextBatch<'_, B::Tensor>,
    uncond: Option<ContextBatch<'_, B::Tensor>>,
    guidance: f32,
) -> Result<B::Tensor, B::Error> {
    let (vc, vu) = predict_velocity_with_dit(dit, z, t, cond, uncond)?;
    match vu {
        Some(vu) => dit.backend().cfg_combine(&vc, &vu, guidance),
        None => Ok(vc),
    }
}

/// Backend-generic [`FamilyDriver`] for Supra2-IMG uniform-Euler rectified-flow denoising.
pub struct Supra2EulerDriver<B: TensorBackend, F> {
    backend: B,
    timesteps: Vec<f32>,
    dt: f32,
    guidance: f32,
    forward: F,
    support: DriverSupport,
}

impl<B: TensorBackend, F: Supra2VelocityForward<B::Tensor>> Supra2EulerDriver<B, F> {
    fn build_support(meta: Supra2DriverMeta) -> DriverSupport {
        DriverSupport {
            driver_id: meta.driver_id,
            arbitrary_slice: true,
            carry_history: true,
            reset_history: true,
            renoise_from_clean: false,
            geometry_change: false,
            read_only_boundary_estimate: false,
            previous_estimate_capture: false,
            uses_global_rng: false,
            refusal_reasons: DriverRefusalReasons {
                renoise_from_clean: meta.renoise_from_clean,
                geometry_change: meta.geometry_change,
                read_only_boundary_estimate: meta.read_only_boundary_estimate,
                ..DriverRefusalReasons::default()
            },
        }
    }

    /// Construct a uniform Euler flow driver over `steps` steps (`steps >= 1`).
    pub fn new(
        backend: B,
        meta: Supra2DriverMeta,
        steps: u32,
        guidance: f32,
        forward: F,
    ) -> Result<Self, B::Error> {
        if steps == 0 {
            return Err(CoreError::Unsupported("supra2: steps must be at least 1".into()).into());
        }
        Ok(Self {
            backend,
            timesteps: euler_timesteps(steps),
            dt: euler_dt(steps),
            guidance,
            forward,
            support: Self::build_support(meta),
        })
    }

    /// Number of uniform Euler steps in this schedule.
    pub fn num_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Uniform flow timesteps (`0, 1/steps, ..., (steps-1)/steps`).
    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    /// Uniform step size `1 / steps`.
    pub fn dt(&self) -> f32 {
        self.dt
    }
}

impl<B: TensorBackend, F: Supra2VelocityForward<B::Tensor>> FamilyDriver<B::Tensor>
    for Supra2EulerDriver<B, F>
{
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, B::Tensor>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, B::Tensor>,
    ) -> gen_core::Result<BoundaryState<B::Tensor>> {
        self.support.validate_slice(&input, state)?;
        state.enter_slice(&input)?;
        if input.span.end > self.timesteps.len() {
            return Err(CoreError::Unsupported(format!(
                "{}: slice span {:?} exceeds {} steps",
                self.support.driver_id,
                input.span,
                self.timesteps.len()
            )));
        }

        let mut z = match input.state {
            BoundaryState::XSigma(x)
            | BoundaryState::CleanEstimate { latent: x, .. }
            | BoundaryState::RouteSpecific { state: x, .. } => x,
        };

        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(CoreError::Canceled);
            }
            let t = self.timesteps[step];
            let next_t = if step + 1 < self.timesteps.len() {
                self.timesteps[step + 1]
            } else {
                1.0
            };
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: t,
                next_sigma: next_t,
            };
            hooks.observe(&info, &z)?;

            let (vc, vu) = self
                .forward
                .predict_velocity(&z, t, step)
                .map_err(Into::into)?;
            let v = match vu {
                Some(vu) => self
                    .backend
                    .cfg_combine(&vc, &vu, self.guidance)
                    .map_err(Into::into)?,
                None => vc,
            };
            state.record_evaluation(DriverEvaluationKind::Trajectory);

            let step_delta = self.backend.mul_f32(&v, self.dt).map_err(Into::into)?;
            z = self.backend.add(&z, &step_delta).map_err(Into::into)?;
            z = hooks.post_step(&info, z)?;
            hooks.materialize(&info, &z)?;
            state.record_outer_step(step);
            hooks.emit_progress(&info);
        }

        state.finish_slice(input.span.end);
        Ok(BoundaryState::XSigma(z))
    }
}

struct ProductionSupra2Forward<'a, B: LayerBackend> {
    dit: &'a SupraDit<B>,
    cond: ContextBatch<'a, B::Tensor>,
    uncond: Option<ContextBatch<'a, B::Tensor>>,
}

impl<B: LayerBackend> Supra2VelocityForward<B::Tensor> for ProductionSupra2Forward<'_, B> {
    type Error = B::Error;

    fn predict_velocity(
        &self,
        z: &B::Tensor,
        t: f32,
        _step_index: usize,
    ) -> Result<(B::Tensor, Option<B::Tensor>), B::Error> {
        predict_velocity_with_dit(self.dit, z, t, self.cond, self.uncond)
    }
}

/// Integrate `z0` over `steps` uniform Euler steps (`z += dt · v`) via [`Supra2EulerDriver`],
/// materializing each step through `B`'s [`ExecPolicy`](gen_backend::ExecPolicy).
#[allow(clippy::too_many_arguments)]
pub fn denoise<B: LayerBackend>(
    dit: &SupraDit<B>,
    meta: Supra2DriverMeta,
    z0: B::Tensor,
    steps: u32,
    guidance: f32,
    cond: ContextBatch<'_, B::Tensor>,
    uncond: Option<ContextBatch<'_, B::Tensor>>,
    cancel: &CancelFlag,
    progress: &mut dyn FnMut(Progress),
) -> Result<B::Tensor, B::Error> {
    denoise_with_forward(
        dit.backend().clone(),
        dit.device(),
        meta,
        z0,
        steps,
        guidance,
        ProductionSupra2Forward { dit, cond, uncond },
        cancel,
        progress,
    )
}

/// Same as [`denoise`] over an arbitrary [`Supra2VelocityForward`] (used by streamed-block and
/// attention-budgeted denoiser wrappers).
#[allow(clippy::too_many_arguments)]
pub fn denoise_with_forward<B, F>(
    backend: B,
    device: &B::Device,
    meta: Supra2DriverMeta,
    z0: B::Tensor,
    steps: u32,
    guidance: f32,
    forward: F,
    cancel: &CancelFlag,
    progress: &mut dyn FnMut(Progress),
) -> Result<B::Tensor, B::Error>
where
    B: LayerBackend,
    F: Supra2VelocityForward<B::Tensor, Error = B::Error>,
{
    let exec = backend.exec(device);
    let driver = Supra2EulerDriver::new(backend, meta, steps, guidance, forward)?;
    let total_steps = steps as usize;
    let mut state = DriverRunState::new();
    let mut on_materialize = |_info: &DriverStepInfo, latent: &B::Tensor| -> gen_core::Result<()> {
        exec.materialize(latent).map_err(Into::into)
    };
    let mut hooks = StepHooks::new(progress);
    hooks.on_materialize = Some(&mut on_materialize);
    let out = run_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(z0),
        total_steps,
        0,
        cancel,
        None,
        &mut state,
        &mut hooks,
        |_, out, _| Ok(out),
    )
    .map_err(B::Error::from)?;
    Ok(match out {
        BoundaryState::XSigma(x)
        | BoundaryState::CleanEstimate { latent: x, .. }
        | BoundaryState::RouteSpecific { state: x, .. } => x,
    })
}
