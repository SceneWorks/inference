//! The distilled few-step pixel-diffusion sampler — faithful port of
//! `pid_distill_model.py::_student_sample_loop` (+ `_velocity_to_x0`). The released students run the
//! **SDE / velocity-prediction** schedule (`student_t_list=[0.999,0.866,0.634,0.342,0.0]`,
//! `fm_timescale=1000`, cfg 1 — no classifier-free guidance). PiD denoises directly in high-res
//! **pixel** space: `noise`/`x` are `[B, 3, H, W]` at the *output* resolution, conditioned on the LQ
//! latent + caption + degrade σ.
//!
//! Per step `(t_cur, t_next)`: `v = net(x, t_cur·timescale, …)`, `x0 = x − t_cur·v`; then for an SDE
//! interior step `x = (1−t_next)·x0 + t_next·ε` (fresh noise), and the final `t_next=0` step takes
//! `x = x0`. Output is clamped to `[-1, 1]`.
//!
//! The step math is RNG-free and deterministic — [`Sampler::run`] takes the initial noise and the
//! per-step ε injected, so it parity-tests bit-for-bit against the torch loop. [`Sampler::sample`]
//! draws them from MLX's PRNG for production (cross-backend RNG does not match torch — a same-backend
//! decode, per the repo's full-trajectory chaos note).

use mlx_rs::ops::{add, clip, multiply, subtract};
use mlx_rs::{random, Array};

use mlx_gen::array::scalar;
use mlx_gen::driver::{
    run_mlx_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState,
    DriverStepInfo, DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::{self, BoundaryState, RenderRun};
use mlx_gen::{CancelFlag, Error, Result};

use crate::config::{SampleType, SamplerConfig};
use crate::lq::PidNet;
use crate::tiling::{forward_tiled, FeatherCache};

/// Prediction seam for [`PidSamplerDriver`], allowing production `PidNet` forwards (whole-image or
/// spatially tiled) and weights-free mocked forwards to execute identically under [`FamilyDriver`].
pub trait PidVelocityForward {
    fn predict(&self, x: &Array, t_scaled: &Array) -> Result<Array>;
}

impl<F> PidVelocityForward for F
where
    F: Fn(&Array, &Array) -> Result<Array>,
{
    fn predict(&self, x: &Array, t_scaled: &Array) -> Result<Array> {
        self(x, t_scaled)
    }
}

fn core_err(err: Error) -> gen_core::Error {
    err.into()
}

pub(crate) fn pid_driver_support() -> DriverSupport {
    DriverSupport {
        driver_id: "mlx_pid_sampler",
        arbitrary_slice: false,
        carry_history: false,
        reset_history: false,
        renoise_from_clean: false,
        geometry_change: false,
        read_only_boundary_estimate: false,
        previous_estimate_capture: false,
        uses_global_rng: false,
        refusal_reasons: DriverRefusalReasons::default(),
    }
}

/// Typed [`FamilyDriver`] executing PiD's pixel-diffusion sampler schedule (`Sde` or `Ode`).
pub struct PidSamplerDriver<F> {
    t_list: Vec<f32>,
    timescale: f32,
    sde: bool,
    eps: Vec<Array>,
    forward: F,
    support: DriverSupport,
    run_cancel: Option<CancelFlag>,
}

impl<F> PidSamplerDriver<F> {
    /// Construct a PiD inner sampler driver over explicit schedule parameters and pre-drawn ε tensors.
    pub fn new(t_list: Vec<f32>, timescale: f32, sde: bool, eps: Vec<Array>, forward: F) -> Self {
        Self {
            t_list,
            timescale,
            sde,
            eps,
            forward,
            support: pid_driver_support(),
            run_cancel: None,
        }
    }

    /// Construct a [`PidSamplerDriver`] from a [`Sampler`] configuration and pre-drawn ε slice.
    pub fn from_sampler(sampler: &Sampler, eps: Vec<Array>, forward: F) -> Self {
        Self::new(
            sampler.t_list.clone(),
            sampler.timescale,
            sampler.sde,
            eps,
            forward,
        )
    }

    /// Bind an auxiliary cooperative cancellation flag (such as an enclosing `RenderRun::cancel()`)
    /// checked at every step alongside `SliceInput::cancel`.
    pub fn with_run_cancel(mut self, cancel: CancelFlag) -> Self {
        self.run_cancel = Some(cancel);
        self
    }

    fn is_canceled(&self, input_cancel: &CancelFlag) -> bool {
        input_cancel.is_cancelled()
            || self
                .run_cancel
                .as_ref()
                .is_some_and(CancelFlag::is_cancelled)
    }
}

#[cfg(test)]
impl<F> PidSamplerDriver<F> {
    pub(crate) fn with_arbitrary_slice(mut self, allow: bool) -> Self {
        self.support.arbitrary_slice = allow;
        self
    }
}

impl<F: PidVelocityForward> FamilyDriver<Array> for PidSamplerDriver<F> {
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Array>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Array>,
    ) -> gen_core::Result<BoundaryState<Array>> {
        self.support.validate_slice(&input, state)?;
        if self.is_canceled(input.cancel) {
            return Err(gen_core::Error::Canceled);
        }
        if !self.support.arbitrary_slice && input.span.end != input.total_steps {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: {}",
                self.support.driver_id, self.support.refusal_reasons.arbitrary_slice
            )));
        }
        if self.t_list.len() < 2
            || self.t_list.len() != input.total_steps + 1
            || self.t_list.len() <= input.span.end
        {
            return Err(gen_core::Error::Msg(format!(
                "pid sampler: schedule length {} does not match total_steps={} for span {:?}",
                self.t_list.len(),
                input.total_steps,
                input.span
            )));
        }
        // F-100: validate pre-drawn ε count up front so no interior SDE step panics OOB.
        let required_eps = if !self.sde {
            0
        } else {
            (1..=input.span.end)
                .filter(|&idx| self.t_list[idx] > 0.0)
                .count()
        };
        if self.eps.len() < required_eps {
            return Err(gen_core::Error::Msg(format!(
                "pid sampler: need {required_eps} eps draws for this schedule, got {}",
                self.eps.len()
            )));
        }
        state.enter_slice(&input)?;
        let mut x = match input.state {
            BoundaryState::XSigma(latent)
            | BoundaryState::CleanEstimate { latent, .. }
            | BoundaryState::RouteSpecific { state: latent, .. } => latent,
        };
        let b = x.shape()[0];
        for i in input.span.clone() {
            if self.is_canceled(input.cancel) {
                return Err(gen_core::Error::Canceled);
            }
            let t_cur = self.t_list[i];
            let t_next = self.t_list[i + 1];
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: i,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: t_cur,
                next_sigma: t_next,
            };
            hooks.observe(&info, &x)?;
            let t_scaled = Array::from_slice(&vec![t_cur * self.timescale; b as usize], &[b]);
            let v = self.forward.predict(&x, &t_scaled).map_err(core_err)?;
            state.record_evaluation(DriverEvaluationKind::Trajectory);
            if t_next > 0.0 {
                if self.sde {
                    let x0 = Sampler::velocity_to_x0(&x, &v, t_cur).map_err(core_err)?;
                    let ei = state.next_draw_index() as usize;
                    let e = self.eps.get(ei).ok_or_else(|| {
                        gen_core::Error::Msg(format!(
                            "pid sampler: missing eps draw at index {ei} (have {})",
                            self.eps.len()
                        ))
                    })?;
                    x = add(
                        &multiply(&x0, scalar(1.0 - t_next))
                            .map_err(Error::from)
                            .map_err(core_err)?,
                        &multiply(e, scalar(t_next))
                            .map_err(Error::from)
                            .map_err(core_err)?,
                    )
                    .map_err(Error::from)
                    .map_err(core_err)?;
                } else {
                    // ODE: x = x + (t_next − t_cur)·v (velocity prediction).
                    x = add(
                        &x,
                        &multiply(&v, scalar(t_next - t_cur))
                            .map_err(Error::from)
                            .map_err(core_err)?,
                    )
                    .map_err(Error::from)
                    .map_err(core_err)?;
                }
            } else {
                x = Sampler::velocity_to_x0(&x, &v, t_cur).map_err(core_err)?;
            }
            x = hooks.post_step(&info, x)?;
            hooks.materialize(&info, &x)?;
            // Materialize this step so a cancel between steps is actually observed (MLX is lazy),
            // and to bound transient peak memory (F-013): the 4-step graph no longer schedules at once.
            MlxExecPolicy::new().materialize(&x).map_err(core_err)?;
            state.record_outer_step(i);
            hooks.emit_progress(&info);
            if self.is_canceled(input.cancel) {
                return Err(gen_core::Error::Canceled);
            }
        }
        let out = if input.span.end == input.total_steps {
            clip(&x, (-1.0, 1.0))
                .map_err(Error::from)
                .map_err(core_err)?
        } else {
            x
        };
        state.finish_slice(input.span.end);
        Ok(BoundaryState::XSigma(out))
    }
}

/// The distilled few-step sampler.
pub struct Sampler {
    t_list: Vec<f32>,
    timescale: f32,
    sde: bool,
    /// Per-decode cache of the tiled path's feather-weight tables (F-153) — deterministic across the
    /// 4 steps, so each tile shape's feather is built once. Lives here (one `Sampler` per decode) so it
    /// persists across the per-step `forward_tiled` calls without leaking across generations.
    pub(crate) feather_cache: FeatherCache,
}

impl Sampler {
    pub fn new(cfg: &SamplerConfig) -> Self {
        Self {
            t_list: cfg.student_t_list.clone(),
            timescale: cfg.fm_timescale,
            sde: cfg.sample_type == SampleType::Sde,
            feather_cache: FeatherCache::default(),
        }
    }

    pub(crate) fn t_list(&self) -> &[f32] {
        &self.t_list
    }

    pub(crate) fn timescale(&self) -> f32 {
        self.timescale
    }

    pub(crate) fn sample_type(&self) -> SampleType {
        if self.sde {
            SampleType::Sde
        } else {
            SampleType::Ode
        }
    }

    /// Host metadata from this actual sampler; no model execution is needed to test the receipt.
    pub(crate) fn observe_execution(&self, seed: u64) {
        mlx_gen::image_execution::scalar("pid_timescale", self.timescale);
        mlx_gen::image_execution::policy_debug("pid_epsilon_draws", &self.num_eps());
        mlx_gen::image_execution::policy_debug("pid_output_clamp", &"[-1,1]");
        mlx_gen::image_execution::policy_debug("pid_dtypes", &"network=bf16;noise=f32");
        mlx_gen::image_execution::sampled_decode(
            if self.sde { "pid_sde" } else { "pid_ode" }.into(),
            &self.t_list, seed,
            "mlx-split-key-normal-v1;noise=split(key(seed),2).0;epsilon=repeated-split(rest,2).0;full-image-noise-independent-of-tiling",
        );
    }

    /// Number of denoising steps (`len(t_list) − 1`).
    pub fn steps(&self) -> usize {
        self.t_list.len().saturating_sub(1)
    }

    /// Number of fresh-noise draws the SDE loop consumes (one per interior step with `t_next>0`).
    pub fn num_eps(&self) -> usize {
        if !self.sde {
            return 0;
        }
        (1..self.t_list.len())
            .filter(|&i| self.t_list[i] > 0.0)
            .count()
    }

    /// velocity-prediction `x0 = x − t·v`.
    fn velocity_to_x0(x: &Array, v: &Array, t: f32) -> Result<Array> {
        Ok(subtract(x, &multiply(v, scalar(t))?)?)
    }

    /// Execute [`PidSamplerDriver`] through [`run_mlx_driver_slices`] into `driver_state`,
    /// binding an optional `run_cancel` (e.g. from an enclosing `RenderRun::cancel()`) alongside
    /// `cancel`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn drive_with_driver_state<F: Fn(&Array, &Array) -> Result<Array>>(
        &self,
        noise: &Array,
        eps: Vec<Array>,
        seed: u64,
        cancel: Option<&CancelFlag>,
        run_cancel: Option<&CancelFlag>,
        driver_state: &mut DriverRunState,
        forward: F,
    ) -> Result<Array> {
        let total_steps = self.steps();
        let mut driver = PidSamplerDriver::from_sampler(self, eps, forward);
        if let Some(rc) = run_cancel {
            driver = driver.with_run_cancel(rc.clone());
        }
        let fallback_cancel = CancelFlag::new();
        let cancel = cancel.unwrap_or(&fallback_cancel);
        let sh = noise.shape();
        let geometry = (sh.len() >= 4).then(|| (sh[3] as u32, sh[2] as u32));
        let mut on_progress = |_| {};
        let mut hooks = StepHooks::new(&mut on_progress);
        let mut spec = SliceSpec::full(total_steps);
        spec.geometry = geometry;
        let out_state = run_mlx_driver_slices(
            &driver,
            [spec],
            BoundaryState::XSigma(noise.clone()),
            total_steps,
            seed,
            cancel,
            None,
            driver_state,
            &mut hooks,
            |_, out, _| Ok(out),
        )?;
        let BoundaryState::XSigma(out) = out_state else {
            return Err(Error::Msg(
                "pid sampler driver returned non-XSigma state".into(),
            ));
        };
        Ok(out)
    }

    /// Execute [`PidSamplerDriver`] through [`run_mlx_driver_slices`], optionally hosted inside an
    /// active S10 [`RenderRun`] `Decode` stage.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn drive_with_forward<F: Fn(&Array, &Array) -> Result<Array>>(
        &self,
        noise: &Array,
        eps: Vec<Array>,
        seed: u64,
        cancel: Option<&CancelFlag>,
        run: Option<&RenderRun<'_, '_>>,
        forward: F,
    ) -> Result<Array> {
        match run {
            Some(render_run) => {
                let support = pid_driver_support();
                render_run.decode_phase_with_driver_with(&support, self.steps(), |driver_state| {
                    self.drive_with_driver_state(
                        noise,
                        eps,
                        seed,
                        cancel,
                        Some(render_run.cancel()),
                        driver_state,
                        forward,
                    )
                })
            }
            None => {
                let mut driver_state = DriverRunState::new();
                self.drive_with_driver_state(
                    noise,
                    eps,
                    seed,
                    cancel,
                    None,
                    &mut driver_state,
                    forward,
                )
            }
        }
    }

    /// Deterministic loop with the initial `noise` and the per-step `eps` injected (one ε per SDE
    /// interior step, in order). `caption`/`lq_latent`/`sigma` condition the net every step.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        net: &PidNet,
        noise: &Array,
        eps: &[Array],
        caption: &Array,
        lq_latent: &Array,
        sigma: &Array,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.drive_with_forward(noise, eps.to_vec(), 0, cancel, None, |x, t_scaled| {
            net.forward(x, t_scaled, caption, lq_latent, sigma)
        })
    }

    /// Like [`Self::run`] but the per-step **velocity** forward is spatially tiled (sc-10087):
    /// [`crate::tiling::forward_tiled`] runs the net on overlapping `tile`-px pixel windows and
    /// feather-blends them, so the whole-image `PidNet::forward` peak (and its single long Metal command
    /// buffer) never materializes.
    #[allow(clippy::too_many_arguments)]
    pub fn run_tiled(
        &self,
        net: &PidNet,
        noise: &Array,
        eps: &[Array],
        caption: &Array,
        lq_latent: &Array,
        sigma: &Array,
        tile: i32,
        overlap: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.drive_with_forward(noise, eps.to_vec(), 0, cancel, None, |x, t_scaled| {
            forward_tiled(
                net,
                x,
                t_scaled,
                caption,
                lq_latent,
                sigma,
                tile,
                overlap,
                &self.feather_cache,
            )
        })
    }

    /// Draw the seeded initial noise + per-step ε from MLX's PRNG — the single source of truth for the
    /// RNG stream both [`Self::sample`] and [`Self::sample_tiled`] consume (F-155).
    pub(crate) fn draw_noise_eps(
        &self,
        b: i32,
        h: i32,
        w: i32,
        seed: u64,
    ) -> Result<(Array, Vec<Array>)> {
        let (k_noise, mut k_rest) = random::split(&random::key(seed)?, 2)?;
        let noise = random::normal::<f32>(&[b, 3, h, w], None, None, Some(&k_noise))?;
        let mut eps = Vec::with_capacity(self.num_eps());
        for _ in 0..self.num_eps() {
            let (k_e, k_n) = random::split(&k_rest, 2)?;
            eps.push(random::normal::<f32>(
                &[b, 3, h, w],
                None,
                None,
                Some(&k_e),
            )?);
            k_rest = k_n;
        }
        Ok((noise, eps))
    }

    /// Production entry: draw the initial noise + per-step ε from MLX's PRNG (seeded), then run the
    /// loop. Returns clamped pixels `[B, 3, H, W]`. `cancel` is threaded into [`Self::run`] (F-006).
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &self,
        net: &PidNet,
        caption: &Array,
        lq_latent: &Array,
        sigma: &Array,
        b: i32,
        h: i32,
        w: i32,
        seed: u64,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let (noise, eps) = self.draw_noise_eps(b, h, w, seed)?;
        let out = self.run(net, &noise, &eps, caption, lq_latent, sigma, cancel)?;
        mlx_gen::image_execution::policy_debug("pid_forward_tiled", &false);
        self.observe_execution(seed);
        Ok(out)
    }

    /// Tiled production entry (sc-10087): identical seeded noise/ε draw as [`Self::sample`], then
    /// [`Self::run_tiled`] with the spatial `tile` / `overlap`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_tiled(
        &self,
        net: &PidNet,
        caption: &Array,
        lq_latent: &Array,
        sigma: &Array,
        b: i32,
        h: i32,
        w: i32,
        seed: u64,
        tile: i32,
        overlap: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let (noise, eps) = self.draw_noise_eps(b, h, w, seed)?;
        let out = self.run_tiled(
            net, &noise, &eps, caption, lq_latent, sigma, tile, overlap, cancel,
        )?;
        self.observe_execution(seed);
        Ok(out)
    }
}

#[cfg(test)]
mod execution_tests {
    use super::*;
    use mlx_gen::gen_core::generator::{ExecutionFact, ExecutionRandomness, NumericScheduleDigest};
    use mlx_gen::{Capabilities, GenerationOutput, Image, Modality, ModelDescriptor};

    #[test]
    fn completed_pid_observation_uses_sampler_schedule_and_shared_decoder_seed() {
        let descriptor = ModelDescriptor {
            id: "pid_probe",
            family: "probe",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
        };
        for sample_type in [SampleType::Sde, SampleType::Ode] {
            let mut cfg = SamplerConfig::distill_4step();
            cfg.sample_type = sample_type;
            cfg.student_t_list = vec![0.9, 0.4, 0.0];
            cfg.fm_timescale = 321.0;
            let sampler = Sampler::new(&cfg);
            let report = mlx_gen::image_execution::complete_image_attempt(
                &descriptor,
                &CancelFlag::new(),
                || {
                    for seed in [9, 10] {
                        mlx_gen::image_execution::sampled_native(
                            "euler",
                            "Sigma",
                            mlx_rs::Dtype::Float32,
                            &[1.0, 0.0],
                            seed,
                        );
                    }
                    // Production shares one PiD decoder (and therefore its seed) across the count loop.
                    sampler.observe_execution(9);
                    sampler.observe_execution(9);
                    Ok(GenerationOutput::Images(vec![
                        Image {
                            width: 1,
                            height: 1,
                            pixels: vec![0; 3]
                        };
                        2
                    ]))
                },
            )
            .unwrap();
            let resolved = report.execution.resolved().unwrap();
            let ExecutionRandomness::Draws { draws, scheme } = &resolved.randomness else {
                panic!()
            };
            assert_eq!(
                draws
                    .iter()
                    .map(|draw| (draw.output_index, draw.seed))
                    .collect::<Vec<_>>(),
                vec![(0, Some(9)), (1, Some(10)), (0, Some(9)), (1, Some(9))]
            );
            assert!(scheme.contains("full-image-noise-independent-of-tiling"));
            assert_eq!(
                resolved.provider_choices["pid_timescale"],
                ExecutionFact::f32_bits(321.0).unwrap()
            );
            let ExecutionFact::Resolved { value: stages } =
                &resolved.provider_choices["auxiliary_decode"]
            else {
                panic!()
            };
            assert_eq!(
                stages[0]["schedule"]["sha256"],
                NumericScheduleDigest::f32_values(&cfg.student_t_list)
                    .unwrap()
                    .sha256
            );
            assert_eq!(
                stages[0]["sampling"],
                if sample_type == SampleType::Sde {
                    "pid_sde"
                } else {
                    "pid_ode"
                }
            );
        }
    }
}

#[cfg(test)]
mod driver_conformance_tests {
    use super::*;
    use mlx_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

    fn make_constant(val: f32) -> Array {
        Array::from_slice(&[val; 3 * 2 * 2], &[1, 3, 2, 2])
    }

    fn eval_and_vec(a: &Array) -> Vec<f32> {
        a.eval().unwrap();
        a.as_slice::<f32>().to_vec()
    }

    #[test]
    fn pid_sampler_driver_passes_tier0_conformance_for_sde_and_ode() {
        for sample_type in [SampleType::Sde, SampleType::Ode] {
            let mut cfg = SamplerConfig::distill_4step();
            cfg.sample_type = sample_type;
            let eps = if sample_type == SampleType::Sde {
                vec![make_constant(0.1), make_constant(-0.2), make_constant(0.3)]
            } else {
                Vec::new()
            };
            let t_list = cfg.student_t_list.clone();
            let timescale = cfg.fm_timescale;
            let sde = cfg.sample_type == SampleType::Sde;

            let report = verify_driver_conformance(ConformanceCase {
                total_steps: 4,
                split_at: 2,
                seed: 7,
                base_geometry: (64, 64),
                alt_geometry: (128, 128),
                make_driver: move || {
                    let t_list = t_list.clone();
                    let eps = eps.clone();
                    Box::new(PidSamplerDriver::new(
                        t_list,
                        timescale,
                        sde,
                        eps,
                        |x: &Array, t_scaled: &Array| {
                            let scale = Array::from_f32(t_scaled.as_slice::<f32>()[0] * 1e-4);
                            Ok(multiply(x, &scale)?)
                        },
                    ))
                },
                make_initial: || make_constant(0.5),
                latents_equal: |a, b| {
                    let va = eval_and_vec(a);
                    let vb = eval_and_vec(b);
                    va.len() == vb.len()
                        && va.iter().zip(vb).all(|(x, y)| x.to_bits() == y.to_bits())
                },
            })
            .expect("MLX PidSamplerDriver passes Tier 0 conformance");
            assert_eq!(report.driver_id, "mlx_pid_sampler");
            assert_eq!(report.total_steps, 4);
            assert!(report.verified_cancellation);
            assert_eq!(
                report.unsplit_draws,
                if sample_type == SampleType::Sde { 3 } else { 0 }
            );
        }
    }

    #[test]
    fn pid_sampler_driver_preserves_analytic_math_and_hosted_s10_run() {
        // Exact analytical verification without learned weights:
        // Constant velocity v = 0.25 with x_0 = 0.5, ODE steps [1.0, 0.5, 0.0]:
        //   step 0: x_1 = 0.5 + (0.5 - 1.0) * 0.25 = 0.375
        //   step 1: x0 = x_1 - 0.5 * 0.25 = 0.25 -> clamped [-1, 1] = 0.25
        let ode_driver = PidSamplerDriver::new(
            vec![1.0, 0.5, 0.0],
            1000.0,
            false,
            Vec::new(),
            |_x: &Array, _t: &Array| Ok(make_constant(0.25)),
        );
        let cancel = CancelFlag::new();
        let mut st = DriverRunState::new();
        let mut ticks = Vec::new();
        let mut on_progress = |p: mlx_gen::Progress| ticks.push(p);
        let mut hooks = StepHooks::new(&mut on_progress);
        let out = run_mlx_driver_slices(
            &ode_driver,
            [SliceSpec::full(2)],
            BoundaryState::XSigma(make_constant(0.5)),
            2,
            11,
            &cancel,
            None,
            &mut st,
            &mut hooks,
            |_, out, _| Ok(out),
        )
        .unwrap();
        let BoundaryState::XSigma(arr) = out else {
            panic!("expected XSigma");
        };
        let vals = eval_and_vec(&arr);
        assert!(vals.iter().all(|&v| (v - 0.25).abs() < 1e-6));
        assert_eq!(ticks.len(), 2);

        // Insufficient eps draws for SDE must refuse cleanly before running.
        let bad_sde = PidSamplerDriver::new(
            vec![0.999, 0.866, 0.634, 0.342, 0.0],
            1000.0,
            true,
            vec![make_constant(0.0)], // needs 3
            |_x: &Array, _t: &Array| Ok(make_constant(0.0)),
        );
        let mut st_bad = DriverRunState::new();
        let mut on_p = |_| {};
        let mut h_bad = StepHooks::new(&mut on_p);
        assert!(run_mlx_driver_slices(
            &bad_sde,
            [SliceSpec::full(4)],
            BoundaryState::XSigma(make_constant(0.0)),
            4,
            11,
            &cancel,
            None,
            &mut st_bad,
            &mut h_bad,
            |_, out, _| Ok(out),
        )
        .is_err());

        // Host PidSamplerDriver inside a real S10 Decode RenderPlan / RenderRun.
        let mut plan_req_cfg = SamplerConfig::distill_4step();
        plan_req_cfg.sample_type = SampleType::Sde;
        let decode_plan = crate::plan::PidDecodePlan::compile_for_fields(
            "pid",
            &crate::config::PidConfig::sr4x(),
            &plan_req_cfg,
            None,
            16,
            16,
            1,
            0.0,
            42,
            64.0,
            None,
        )
        .unwrap();
        let s10 = decode_plan.render_plan(64, 64, 1).unwrap();
        let sde_driver = PidSamplerDriver::new(
            plan_req_cfg.student_t_list.clone(),
            plan_req_cfg.fm_timescale,
            true,
            vec![make_constant(0.2), make_constant(-0.1), make_constant(0.05)],
            |_x: &Array, _t: &Array| Ok(make_constant(0.1)),
        );
        let run = RenderRun::with_phase_observer(&s10, &cancel, None);
        let out_hosted = run
            .decode_phase_with_driver_with(sde_driver.support(), 4, |driver_state| {
                let mut cb = |_| {};
                let mut hooks = StepHooks::new(&mut cb);
                run_mlx_driver_slices(
                    &sde_driver,
                    [SliceSpec::full(4)],
                    BoundaryState::XSigma(make_constant(0.5)),
                    4,
                    42,
                    &cancel,
                    None,
                    driver_state,
                    &mut hooks,
                    |_, out, _| Ok(out),
                )
            })
            .unwrap();
        let finished = run.finish_output::<_, Error>(out_hosted).unwrap();
        assert!(matches!(finished, BoundaryState::XSigma(_)));
        let execs = run.decode_driver_executions();
        assert_eq!(execs.len(), 1);
        assert_eq!(execs[0].completed_outer_steps, 4);
        assert_eq!(execs[0].stochastic_draw_index, 3);
    }

    #[test]
    fn pid_sampler_driver_rejects_short_or_mismatched_schedule_without_panicking() {
        let cancel = CancelFlag::new();
        for (t_list, total_steps) in [
            (Vec::<f32>::new(), 0usize),
            (Vec::<f32>::new(), 1usize),
            (vec![0.0], 0usize),
            (vec![1.0], 1usize),
            (vec![0.9, 0.0], 4usize),
            (vec![0.999, 0.866, 0.634, 0.342, 0.0], 2usize),
        ] {
            let driver = PidSamplerDriver::new(
                t_list,
                1000.0,
                false,
                Vec::new(),
                |_x: &Array, _t: &Array| Ok(make_constant(0.0)),
            );
            let mut st = DriverRunState::new();
            let mut on_p = |_| {};
            let mut hooks = StepHooks::new(&mut on_p);
            let input = SliceInput::full_trajectory(make_constant(0.5), total_steps, 1, &cancel);
            let res = driver.run_slice(input, &mut st, &mut hooks);
            assert!(
                matches!(res, Err(gen_core::Error::Msg(_))),
                "invalid schedule must return Err(Msg) instead of panicking (total_steps={total_steps})"
            );
        }
    }

    #[test]
    fn pid_sampler_driver_clamps_only_final_slice_and_refuses_partial_when_unsupported() {
        let cancel = CancelFlag::new();
        // Default support (`arbitrary_slice: false`) refuses a non-final partial slice.
        let strict_driver = PidSamplerDriver::new(
            vec![1.0, 0.5, 0.0],
            1000.0,
            false,
            Vec::new(),
            |_x: &Array, _t: &Array| Ok(make_constant(0.0)),
        );
        let mut st_strict = DriverRunState::new();
        let mut on_p = |_| {};
        let mut hooks = StepHooks::new(&mut on_p);
        let mut partial = SliceInput::full_trajectory(make_constant(2.0), 2, 1, &cancel);
        partial.span = 0..1;
        assert!(matches!(
            strict_driver.run_slice(partial, &mut st_strict, &mut hooks),
            Err(gen_core::Error::Unsupported(_))
        ));

        // When partial slicing is enabled for testing, intermediate slices preserve values outside
        // `[-1.0, 1.0]` and only the terminal slice (`span.end == total_steps`) applies the clamp.
        let sliceable = PidSamplerDriver::new(
            vec![1.0, 0.5, 0.0],
            1000.0,
            false,
            Vec::new(),
            |_x: &Array, _t: &Array| Ok(make_constant(0.0)),
        )
        .with_arbitrary_slice(true);

        let mut st = DriverRunState::new();
        let mut on_p1 = |_| {};
        let mut hooks1 = StepHooks::new(&mut on_p1);
        let mut first = SliceInput::full_trajectory(make_constant(2.0), 2, 1, &cancel);
        first.span = 0..1;
        let BoundaryState::XSigma(mid) = sliceable.run_slice(first, &mut st, &mut hooks1).unwrap()
        else {
            panic!("expected XSigma");
        };
        let mid_vals = eval_and_vec(&mid);
        assert!(
            mid_vals.iter().all(|&v| (v - 2.0).abs() < 1e-6),
            "partial slice must NOT clamp values before final step: {mid_vals:?}"
        );

        let mut on_p2 = |_| {};
        let mut hooks2 = StepHooks::new(&mut on_p2);
        let mut second = SliceInput::full_trajectory(mid, 2, 1, &cancel);
        second.span = 1..2;
        let BoundaryState::XSigma(final_out) =
            sliceable.run_slice(second, &mut st, &mut hooks2).unwrap()
        else {
            panic!("expected XSigma");
        };
        let final_vals = eval_and_vec(&final_out);
        assert!(
            final_vals.iter().all(|&v| (v - 1.0).abs() < 1e-6),
            "final slice must clamp output to [-1.0, 1.0]: {final_vals:?}"
        );
    }

    #[test]
    fn pid_sampler_driver_checks_run_cancel_between_steps() {
        let input_cancel = CancelFlag::new();
        let run_cancel = CancelFlag::new();
        let steps_seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let steps_cb = steps_seen.clone();
        let flag_cb = run_cancel.clone();
        let driver = PidSamplerDriver::new(
            vec![1.0, 0.5, 0.2, 0.0],
            1000.0,
            false,
            Vec::new(),
            move |_x: &Array, _t: &Array| {
                steps_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                flag_cb.cancel();
                Ok(make_constant(0.0))
            },
        )
        .with_run_cancel(run_cancel);

        let mut st = DriverRunState::new();
        let mut on_p = |_| {};
        let mut hooks = StepHooks::new(&mut on_p);
        let input = SliceInput::full_trajectory(make_constant(0.5), 3, 1, &input_cancel);
        let err = driver.run_slice(input, &mut st, &mut hooks);
        assert!(matches!(err, Err(gen_core::Error::Canceled)));
        assert_eq!(steps_seen.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
