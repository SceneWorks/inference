//! Backend-generic FLUX 3 `[klein]` flow-map and CFG Euler sampling loops (`SGA Pilot B`,
//! `SW-7024`), preserving exact `dt · velocity` compute-dtype rounding, optional PAG,
//! `ExecPolicy` materialization boundaries, and typed [`FamilyDriver`] execution.

use gen_backend::DType;
use gen_core::driver::{
    run_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState, DriverStepInfo,
    DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use gen_core::error::Error as CoreError;
use gen_core::exec_policy::ExecPolicy as _;
use gen_core::{BoundaryState, CancelFlag, NagConfig, PagResolved, Progress};
use gen_core_flux3::{base_cfg_off_with_pag, latent_ids, scaled_image_ids};

use crate::dit::{promote_add, Flux3Dit, Flux3Nag, SampleTokens};
use crate::Flux3Backend;

/// Text conditioning tokens and 4-D positional ids `[Lt, 4]`.
pub struct TextTokens<'a, T> {
    pub tokens: &'a T,
    pub ids: &'a [[f32; 4]],
}

impl<T> Clone for TextTokens<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for TextTokens<'_, T> {}

/// Reference conditioning (`image_cond`) tokens and 4-D positional ids.
pub struct ReferenceTokens<'a, T> {
    pub tokens: &'a T,
    pub ids: &'a [[f32; 4]],
}

impl<T> Clone for ReferenceTokens<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ReferenceTokens<'_, T> {}

impl<'a, T> ReferenceTokens<'a, T> {
    #[inline]
    pub fn as_pair(self) -> (&'a T, &'a [[f32; 4]]) {
        (self.tokens, self.ids)
    }
}

/// The image ids of a `(h, w)` token grid, scaled for the DiT (`scaled_ids(latent_ids(h, w))`).
pub fn image_ids(h: usize, w: usize, image_rope_scale: f32) -> Vec<[f32; 4]> {
    scaled_image_ids(&latent_ids(h, w), image_rope_scale)
}

/// Driver support metadata shared across FLUX.3 flow-map and base CFG drivers.
pub fn flux3_driver_support(driver_id: &'static str) -> DriverSupport {
    DriverSupport {
        driver_id,
        arbitrary_slice: true,
        carry_history: true,
        reset_history: true,
        renoise_from_clean: false,
        geometry_change: false,
        read_only_boundary_estimate: false,
        previous_estimate_capture: false,
        uses_global_rng: false,
        refusal_reasons: DriverRefusalReasons {
            renoise_from_clean:
                "FLUX.3 flow-map/base Euler driver does not re-noise from clean estimates",
            geometry_change:
                "FLUX.3 flow-map/base Euler driver does not support geometry-changing phase boundaries",
            read_only_boundary_estimate:
                "FLUX.3 flow-map/base Euler driver does not expose read-only boundary clean estimates",
            ..DriverRefusalReasons::default()
        },
    }
}

/// Forward-evaluation seam for [`Flux3FlowMapDriver`], enabling weights-free conformance testing
/// alongside production [`Flux3Dit`] denoising.
pub trait Flux3FlowMapForward<T> {
    type Error: Into<CoreError>;

    /// Evaluate the DiT at `(timestep, target_timestep)` with optional PAG perturbation layers.
    fn forward_pag(
        &self,
        x: &T,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<T, Self::Error>;
}

#[inline]
fn to_dtype_if_needed<B: Flux3Backend>(
    b: &B,
    t: &B::Tensor,
    target: DType,
) -> Result<B::Tensor, B::Error> {
    if b.dtype(t)? == target {
        Ok(t.clone())
    } else {
        b.to_dtype(t, target)
    }
}

/// Apply Perturbed-Attention Guidance `base + step_pag * (cond - pert)` with compute-dtype
/// rounding after subtraction, scaling, and addition (matching upstream PyTorch autocast).
pub fn apply_pag<B: Flux3Backend>(
    b: &B,
    base: &B::Tensor,
    cond: &B::Tensor,
    pert: &B::Tensor,
    step_pag: f32,
    compute: DType,
) -> Result<B::Tensor, B::Error> {
    let cond_f32 = to_dtype_if_needed(b, cond, DType::F32)?;
    let pert_f32 = to_dtype_if_needed(b, pert, DType::F32)?;
    let diff = to_dtype_if_needed(b, &b.sub(&cond_f32, &pert_f32)?, compute)?;
    let diff_f32 = to_dtype_if_needed(b, &diff, DType::F32)?;
    let scaled = to_dtype_if_needed(b, &b.mul_f32(&diff_f32, step_pag)?, compute)?;
    let base_f32 = to_dtype_if_needed(b, base, DType::F32)?;
    let scaled_f32 = to_dtype_if_needed(b, &scaled, DType::F32)?;
    to_dtype_if_needed(b, &b.add(&base_f32, &scaled_f32)?, compute)
}

/// Apply one FLUX.3 Euler update: `dt · velocity` runs in F32 opmath, the product is rounded to
/// `compute`, and the running state `x` accumulates in F32 (`AP13 class (a)`).
pub fn flux3_euler_step<B: Flux3Backend>(
    b: &B,
    x: &B::Tensor,
    velocity: &B::Tensor,
    dt: f32,
    compute: DType,
) -> Result<B::Tensor, B::Error> {
    let v_f32 = to_dtype_if_needed(b, velocity, DType::F32)?;
    let scaled = to_dtype_if_needed(b, &b.mul_f32(&v_f32, dt)?, compute)?;
    let next = promote_add(b, x, &scaled)?;
    to_dtype_if_needed(b, &next, DType::F32)
}

/// Typed [`FamilyDriver`] for FLUX.3's distilled flow-map Euler integrator, preserving
/// `(schedule[step], Some(schedule[step + 1]))`, optional PAG, compute-dtype rounding on
/// `dt · velocity`, and an `F32` running latent.
pub struct Flux3FlowMapDriver<B: Flux3Backend, F> {
    backend: B,
    schedule: Vec<f32>,
    compute: DType,
    pag: Option<PagResolved>,
    forward: F,
    support: DriverSupport,
}

impl<B: Flux3Backend, F: Flux3FlowMapForward<B::Tensor>> Flux3FlowMapDriver<B, F> {
    pub fn new(
        backend: B,
        driver_id: &'static str,
        schedule: &[f32],
        compute: DType,
        pag: Option<PagResolved>,
        forward: F,
    ) -> Result<Self, B::Error> {
        if schedule.len() < 2 {
            return Err(CoreError::Msg(format!(
                "flux3: a schedule needs at least two points, got {}",
                schedule.len()
            ))
            .into());
        }
        Ok(Self {
            backend,
            schedule: schedule.to_vec(),
            compute,
            pag,
            forward,
            support: flux3_driver_support(driver_id),
        })
    }

    pub fn total_steps(&self) -> usize {
        self.schedule.len() - 1
    }
}

impl<B: Flux3Backend, F: Flux3FlowMapForward<B::Tensor>> FamilyDriver<B::Tensor>
    for Flux3FlowMapDriver<B, F>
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
        let total_steps = self.total_steps();
        if input.total_steps != total_steps || input.span.end > total_steps {
            return Err(CoreError::Unsupported(format!(
                "{}: slice {:?} / total_steps={} disagrees with FLUX.3 flow-map schedule length {}",
                self.support.driver_id, input.span, input.total_steps, total_steps
            )));
        }
        state.enter_slice(&input)?;
        let init = match input.state {
            BoundaryState::XSigma(x)
            | BoundaryState::CleanEstimate { latent: x, .. }
            | BoundaryState::RouteSpecific { state: x, .. } => x,
        };
        let mut x = to_dtype_if_needed(&self.backend, &init, DType::F32).map_err(Into::into)?;
        let device = self.backend.device(&x).map_err(Into::into)?;
        let exec = self.backend.exec(&device);

        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(CoreError::Canceled);
            }
            let t = self.schedule[step];
            let target = self.schedule[step + 1];
            let dt = target - t;
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: t,
                next_sigma: target,
            };
            hooks.observe(&info, &x)?;
            let cond = self
                .forward
                .forward_pag(&x, t, Some(target), None)
                .map_err(Into::into)?;
            state.record_evaluation(DriverEvaluationKind::Trajectory);
            let step_pag = self
                .pag
                .as_ref()
                .map_or(0.0, |p| p.step_scale(step, total_steps));
            let velocity = if step_pag > 0.0 {
                exec.materialize(&cond).map_err(Into::into)?;
                let layers = self
                    .pag
                    .as_ref()
                    .map_or(&[][..], |p| p.step_layers(step, total_steps));
                let pert = self
                    .forward
                    .forward_pag(&x, t, Some(target), Some(layers))
                    .map_err(Into::into)?;
                state.record_evaluation(DriverEvaluationKind::Trajectory);
                apply_pag(&self.backend, &cond, &cond, &pert, step_pag, self.compute)
                    .map_err(Into::into)?
            } else {
                cond
            };
            x = flux3_euler_step(&self.backend, &x, &velocity, dt, self.compute)
                .map_err(Into::into)?;
            x = hooks.post_step(&info, x)?;
            exec.materialize(&x).map_err(Into::into)?;
            hooks.materialize(&info, &x)?;
            state.record_outer_step(step);
            hooks.emit_progress(&info);
        }
        state.finish_slice(input.span.end);
        Ok(BoundaryState::XSigma(x))
    }
}

/// Typed [`FamilyDriver`] for FLUX.3's base CFG Euler loop (`target_timestep: None`), sharing
/// slice contracts, `dt`-rounded Euler accumulation, cancellation, and progress emission.
pub struct Flux3BaseDriver<B: Flux3Backend, F> {
    backend: B,
    schedule: Vec<f32>,
    compute: DType,
    predict_velocity: F,
    support: DriverSupport,
}

impl<B: Flux3Backend, F> Flux3BaseDriver<B, F>
where
    F: Fn(&B::Tensor, usize, usize, f32) -> Result<B::Tensor, B::Error>,
{
    pub fn new(
        backend: B,
        driver_id: &'static str,
        schedule: &[f32],
        compute: DType,
        predict_velocity: F,
    ) -> Result<Self, B::Error> {
        if schedule.len() < 2 {
            return Err(CoreError::Msg("flux3: CFG schedule needs two points".into()).into());
        }
        Ok(Self {
            backend,
            schedule: schedule.to_vec(),
            compute,
            predict_velocity,
            support: flux3_driver_support(driver_id),
        })
    }
}

impl<B: Flux3Backend, F> FamilyDriver<B::Tensor> for Flux3BaseDriver<B, F>
where
    F: Fn(&B::Tensor, usize, usize, f32) -> Result<B::Tensor, B::Error>,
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
        let total_steps = self.schedule.len() - 1;
        if input.total_steps != total_steps || input.span.end > total_steps {
            return Err(CoreError::Unsupported(format!(
                "{}: slice {:?} / total_steps={} disagrees with FLUX.3 CFG schedule length {}",
                self.support.driver_id, input.span, input.total_steps, total_steps
            )));
        }
        state.enter_slice(&input)?;
        let init = match input.state {
            BoundaryState::XSigma(x)
            | BoundaryState::CleanEstimate { latent: x, .. }
            | BoundaryState::RouteSpecific { state: x, .. } => x,
        };
        let mut x = to_dtype_if_needed(&self.backend, &init, DType::F32).map_err(Into::into)?;
        let device = self.backend.device(&x).map_err(Into::into)?;
        let exec = self.backend.exec(&device);

        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(CoreError::Canceled);
            }
            let t = self.schedule[step];
            let target = self.schedule[step + 1];
            let dt = target - t;
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: t,
                next_sigma: target,
            };
            hooks.observe(&info, &x)?;
            let velocity = (self.predict_velocity)(&x, step, total_steps, t).map_err(Into::into)?;
            state.record_evaluation(DriverEvaluationKind::Trajectory);
            x = flux3_euler_step(&self.backend, &x, &velocity, dt, self.compute)
                .map_err(Into::into)?;
            x = hooks.post_step(&info, x)?;
            exec.materialize(&x).map_err(Into::into)?;
            hooks.materialize(&info, &x)?;
            state.record_outer_step(step);
            hooks.emit_progress(&info);
        }
        state.finish_slice(input.span.end);
        Ok(BoundaryState::XSigma(x))
    }
}

struct DitFlowMapForward<'a, B: Flux3Backend> {
    dit: &'a Flux3Dit<B>,
    text_tokens: &'a B::Tensor,
    text_ids: &'a [[f32; 4]],
    image_ids: &'a [[f32; 4]],
    references: Option<ReferenceTokens<'a, B::Tensor>>,
    nag: Option<(TextTokens<'a, B::Tensor>, &'a NagConfig)>,
}

impl<B: Flux3Backend> Flux3FlowMapForward<B::Tensor> for DitFlowMapForward<'_, B> {
    type Error = B::Error;

    fn forward_pag(
        &self,
        x: &B::Tensor,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<B::Tensor, B::Error> {
        let sample = SampleTokens {
            text: self.text_tokens,
            text_ids: self.text_ids,
            image: x,
            image_ids: self.image_ids,
            image_cond: self.references.map(ReferenceTokens::as_pair),
            timestep,
            target_timestep,
        };
        let negatives = self.nag.map(|(negative, _)| [negative]);
        let nag = self
            .nag
            .zip(negatives.as_ref())
            .map(|((_, config), negatives)| Flux3Nag { negatives, config });
        self.dit
            .forward_guided(std::slice::from_ref(&sample), pag_layers, nag)
    }
}

/// Flow-map Euler trajectory with optional references and optional PAG.
#[allow(clippy::too_many_arguments)]
pub fn denoise_flow_map_with_references_pag<B: Flux3Backend>(
    dit: &Flux3Dit<B>,
    driver_id: &'static str,
    text: TextTokens<'_, B::Tensor>,
    noise: &B::Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    references: Option<ReferenceTokens<'_, B::Tensor>>,
    pag: Option<&PagResolved>,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<B::Tensor, B::Error> {
    denoise_flow_map_guided(
        dit, driver_id, text, noise, image_ids, schedule, references, pag, None, cancel, on_step,
    )
}

/// [`denoise_flow_map_with_references_pag`] with optional Normalized Attention Guidance: the
/// negative caption is read inside every DiT evaluation (NAG refuses active PAG).
#[allow(clippy::too_many_arguments)]
pub fn denoise_flow_map_guided<B: Flux3Backend>(
    dit: &Flux3Dit<B>,
    driver_id: &'static str,
    text: TextTokens<'_, B::Tensor>,
    noise: &B::Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    references: Option<ReferenceTokens<'_, B::Tensor>>,
    pag: Option<&PagResolved>,
    nag: Option<(TextTokens<'_, B::Tensor>, &NagConfig)>,
    cancel: &CancelFlag,
    mut on_step: impl FnMut(usize),
) -> Result<B::Tensor, B::Error> {
    if !dit.is_flow_map() {
        return Err(CoreError::Unsupported(
            "flux3: denoise_flow_map needs a flow-map DiT (the base checkpoint samples with CFG, \
             sc-26239)"
                .into(),
        )
        .into());
    }
    let b = dit.backend();
    let compute = dit.compute_dtype();
    let device = dit.device();
    let init = to_dtype_if_needed(b, &b.ensure_on_device(noise, device)?, DType::F32)?;
    let text_tokens = b.ensure_on_device(text.tokens, device)?;
    let nag_tokens = nag
        .map(|(negative, _)| b.ensure_on_device(negative.tokens, device))
        .transpose()?;
    let driver = Flux3FlowMapDriver::new(
        b.clone(),
        driver_id,
        schedule,
        compute,
        pag.cloned(),
        DitFlowMapForward {
            dit,
            text_tokens: &text_tokens,
            text_ids: text.ids,
            image_ids,
            references,
            nag: nag
                .zip(nag_tokens.as_ref())
                .map(|((negative, config), tokens)| {
                    (
                        TextTokens {
                            tokens,
                            ids: negative.ids,
                        },
                        config,
                    )
                }),
        },
    )?;
    let total_steps = driver.total_steps();
    let mut state = DriverRunState::new();
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { current, .. } = progress {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = run_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(init),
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

/// Base checkpoint Euler CFG (or positive-only PAG when `guidance == 1.0` with PAG active) with
/// optional references and optional PAG.
#[allow(clippy::too_many_arguments)]
pub fn denoise_base_with_references_pag<B: Flux3Backend>(
    dit: &Flux3Dit<B>,
    driver_id: &'static str,
    text: TextTokens<'_, B::Tensor>,
    negative: Option<TextTokens<'_, B::Tensor>>,
    noise: &B::Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    guidance: f32,
    references: Option<ReferenceTokens<'_, B::Tensor>>,
    pag: Option<&PagResolved>,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<B::Tensor, B::Error> {
    denoise_base_guided(
        dit, driver_id, text, negative, noise, image_ids, schedule, guidance, references, pag,
        None, cancel, on_step,
    )
}

/// [`denoise_base_with_references_pag`] with optional Normalized Attention Guidance. Active NAG
/// runs with CFG off (`guidance == 1.0`, enforced by the resolved request): one positive
/// evaluation per step that reads `negative` (the NAG caption) inside its attention.
#[allow(clippy::too_many_arguments)]
pub fn denoise_base_guided<B: Flux3Backend>(
    dit: &Flux3Dit<B>,
    driver_id: &'static str,
    text: TextTokens<'_, B::Tensor>,
    negative: Option<TextTokens<'_, B::Tensor>>,
    noise: &B::Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    guidance: f32,
    references: Option<ReferenceTokens<'_, B::Tensor>>,
    pag: Option<&PagResolved>,
    nag: Option<&NagConfig>,
    cancel: &CancelFlag,
    mut on_step: impl FnMut(usize),
) -> Result<B::Tensor, B::Error> {
    if dit.is_flow_map() || !guidance.is_finite() || guidance < 0.0 {
        return Err(CoreError::Unsupported(
            "flux3: CFG needs a base DiT and finite non-negative guidance".into(),
        )
        .into());
    }
    let b = dit.backend();
    let compute = dit.compute_dtype();
    let device = dit.device();
    if nag.is_some() && (guidance != 1.0 || negative.is_none()) {
        return Err(CoreError::Unsupported(
            "flux3: NAG needs CFG off (guidance 1.0) and its encoded negative caption".into(),
        )
        .into());
    }
    let cfg_off_with_pag = base_cfg_off_with_pag(guidance, pag) || nag.is_some();
    let init = to_dtype_if_needed(b, &b.ensure_on_device(noise, device)?, DType::F32)?;
    let text_tokens = b.ensure_on_device(text.tokens, device)?;
    let neg_tokens = negative
        .map(|n| b.ensure_on_device(n.tokens, device))
        .transpose()?;
    let exec = b.exec(device);

    let driver = Flux3BaseDriver::new(
        b.clone(),
        driver_id,
        schedule,
        compute,
        |x: &B::Tensor, step: usize, total_steps: usize, t: f32| {
            let step_pag = pag.map_or(0.0, |p| p.step_scale(step, total_steps));
            let layers = pag.map_or(&[][..], |p| p.step_layers(step, total_steps));
            if cfg_off_with_pag {
                let pos_sample = SampleTokens {
                    text: &text_tokens,
                    text_ids: text.ids,
                    image: x,
                    image_ids,
                    image_cond: references.map(ReferenceTokens::as_pair),
                    timestep: t,
                    target_timestep: None,
                };
                let nag_negatives =
                    nag.and(negative)
                        .zip(neg_tokens.as_ref())
                        .map(|(negative, tokens)| {
                            [TextTokens {
                                tokens,
                                ids: negative.ids,
                            }]
                        });
                let cond = dit.forward_guided(
                    std::slice::from_ref(&pos_sample),
                    None,
                    nag.zip(nag_negatives.as_ref())
                        .map(|(config, negatives)| Flux3Nag { negatives, config }),
                )?;
                if step_pag > 0.0 {
                    exec.materialize(&cond)?;
                    let pert = dit.forward_pag(std::slice::from_ref(&pos_sample), Some(layers))?;
                    apply_pag(b, &cond, &cond, &pert, step_pag, compute)
                } else {
                    Ok(cond)
                }
            } else {
                let negative = negative.ok_or_else(|| {
                    CoreError::Unsupported(
                        "flux3: base CFG needs independently encoded negative conditioning".into(),
                    )
                })?;
                let neg_tokens = neg_tokens.as_ref().expect("encoded negative tokens");
                let samples = [
                    SampleTokens {
                        text: neg_tokens,
                        text_ids: negative.ids,
                        image: x,
                        image_ids,
                        image_cond: references.map(ReferenceTokens::as_pair),
                        timestep: t,
                        target_timestep: None,
                    },
                    SampleTokens {
                        text: &text_tokens,
                        text_ids: text.ids,
                        image: x,
                        image_ids,
                        image_cond: references.map(ReferenceTokens::as_pair),
                        timestep: t,
                        target_timestep: None,
                    },
                ];
                let prediction = dit.forward(&samples)?;
                let [u, c] = b.split_two(&prediction, 0)?;
                let pred_cfg = b.flux3_cfg_combine(&c, &u, guidance, compute)?;
                if step_pag > 0.0 {
                    exec.materialize_all([&pred_cfg, &c])?;
                    let pos_sample = SampleTokens {
                        text: &text_tokens,
                        text_ids: text.ids,
                        image: x,
                        image_ids,
                        image_cond: references.map(ReferenceTokens::as_pair),
                        timestep: t,
                        target_timestep: None,
                    };
                    let pert = dit.forward_pag(std::slice::from_ref(&pos_sample), Some(layers))?;
                    apply_pag(b, &pred_cfg, &c, &pert, step_pag, compute)
                } else {
                    Ok(pred_cfg)
                }
            }
        },
    )?;
    let total_steps = schedule.len() - 1;
    let mut state = DriverRunState::new();
    let mut on_progress = |progress: Progress| {
        if let Progress::Step { current, .. } = progress {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = run_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(init),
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

/// Dispatch generation denoising between base CFG (`guidance: Some`) and distilled flow map
/// (`guidance: None`). With active `nag`, `negative` is the NAG caption (CFG is off).
#[allow(clippy::too_many_arguments)]
pub fn denoise_with_references<B: Flux3Backend>(
    dit: &Flux3Dit<B>,
    flow_map_driver_id: &'static str,
    base_cfg_driver_id: &'static str,
    text: TextTokens<'_, B::Tensor>,
    negative: Option<TextTokens<'_, B::Tensor>>,
    noise: &B::Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    guidance: Option<f32>,
    references: Option<ReferenceTokens<'_, B::Tensor>>,
    pag: Option<&PagResolved>,
    nag: Option<&NagConfig>,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<B::Tensor, B::Error> {
    match guidance {
        Some(g) => denoise_base_guided(
            dit,
            base_cfg_driver_id,
            text,
            negative,
            noise,
            image_ids,
            schedule,
            g,
            references,
            pag,
            nag,
            cancel,
            on_step,
        ),
        None => {
            let nag = match nag {
                Some(config) => Some((
                    negative.ok_or_else(|| {
                        CoreError::Unsupported(
                            "flux3: NAG needs its encoded negative caption".into(),
                        )
                    })?,
                    config,
                )),
                None => None,
            };
            denoise_flow_map_guided(
                dit,
                flow_map_driver_id,
                text,
                noise,
                image_ids,
                schedule,
                references,
                pag,
                nag,
                cancel,
                on_step,
            )
        }
    }
}
