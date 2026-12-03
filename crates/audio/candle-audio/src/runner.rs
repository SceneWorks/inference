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

use std::cell::RefCell;

use candle_core::{Result as CandleResult, Tensor};
use gen_core::driver::{
    run_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState, DriverStepInfo,
    DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use gen_core::{
    AudioScheduleDirection, AudioTrack, BoundaryState, CancelFlag, GenerationOutput,
    GenerationReport, GenerationRequest, LoadSpec, ModelDescriptor, PhaseObserver,
    PreparedMemoryExecution, Progress, RenderLoadBinding, RenderPlan, RenderRun, RouteRecord,
};

use crate::{AudioError, Result};

/// Exact `f64` flow-matching / ODE schedule shared across MOSS-SFX, ACE-Step, and MMAudio.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowMatchSchedule {
    sigmas: Vec<f64>,
    direction: AudioScheduleDirection,
    num_train_timesteps: f64,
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
        }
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
                reset_history: false,
                renoise_from_clean: false,
                geometry_change: false,
                read_only_boundary_estimate: false,
                previous_estimate_capture: false,
                uses_global_rng: false,
                refusal_reasons: DriverRefusalReasons {
                    arbitrary_slice: "audio flow-Euler driver runs whole trajectories only",
                    carry_history:
                        "audio flow-Euler driver is first-order and carries no solver history",
                    reset_history:
                        "audio flow-Euler driver does not split trajectories into sub-slices",
                    renoise_from_clean:
                        "audio flow-Euler driver does not re-noise from clean boundary estimates",
                    geometry_change: "audio routes do not perform spatial geometry changes",
                    read_only_boundary_estimate:
                        "audio flow-Euler driver does not evaluate read-only boundary estimates",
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
        Ok(BoundaryState::XSigma(latent))
    }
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
    Ok(GenerationReport::from_output(GenerationOutput::Audio(
        track,
    )))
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
}
