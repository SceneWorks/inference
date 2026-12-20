//! The curated callback-solver library (epic 7114, P1, sc-7117): the integration-method half of the
//! unified framework. Each solver is a [`Sampler`] impl driving a `denoise(x, σ) -> x0` callback over
//! a sigma schedule, advancing the latents through [`LatentOps`] only — backend-neutral, prediction-
//! type-agnostic (the [`super::model_sampling::ModelSampling`] already mapped the raw output to `x0`).
//!
//! Faithful ports of ComfyUI / k-diffusion in the unified VE-sigma space (`λ = −ln σ`, `sigma_fn(t) =
//! e^{−t}`): `euler` (in [`super::unified`]), `euler_ancestral`, `heun`, `dpmpp_2m`, `dpmpp_sde`,
//! `uni_pc`, `lcm`, `ddim` (decision 2). The multistep solvers (`dpmpp_2m`, `uni_pc`) lift the structure
//! of Wan's flow-mode `dpmpp_2m`/`uni_pc` (`mlx-gen-wan/src/scheduler.rs`) generalised to VE space —
//! where each reduces to plain Euler at first order, so a constant-velocity field integrates EXACTLY
//! (the per-solver coherence test).

use super::unified::{is_terminal, to_d, DenoiseFn, Euler, Sampler, SolverRunState};
use super::LatentOps;
use crate::Result;
use std::ops::Range;

// =================================================================================================
// Scalar helpers (host f64) — the VE-sigma `λ = −ln σ` time and the ancestral noise split.
// =================================================================================================

/// `λ(σ) = −ln σ` — the VE half-log-SNR "time" the DPM/UniPC multistep solvers integrate in.
#[inline]
pub(super) fn lambda(sigma: f32) -> f64 {
    -(sigma.max(1e-12) as f64).ln()
}

/// `σ(λ) = e^{−λ}` — inverse of [`lambda`].
#[inline]
fn sigma_of(l: f64) -> f64 {
    (-l).exp()
}

/// k-diffusion `get_ancestral_step`: split the `σ_from -> σ_to` step into a deterministic descent to
/// `σ_down` plus `σ_up` of fresh noise, scaled by `eta`. `σ_to == 0` -> `(0, 0)` (no noise on the
/// terminal step).
fn ancestral_step(sigma_from: f32, sigma_to: f32, eta: f32) -> (f32, f32) {
    if sigma_to <= 0.0 {
        return (0.0, 0.0);
    }
    let (sf, st) = (sigma_from as f64, sigma_to as f64);
    let su = (eta as f64 * (st * st * (sf * sf - st * st) / (sf * sf)).max(0.0).sqrt()).min(st);
    let sd = (st * st - su * su).max(0.0).sqrt();
    (sd as f32, su as f32)
}

// =================================================================================================
// euler_ancestral — k-diffusion `sample_euler_ancestral` (1st order, stochastic).
// =================================================================================================

/// Ancestral Euler: a forward-Euler descent to `σ_down` plus `σ_up` of fresh noise each step
/// (`eta = 1`). The added noise makes it non-deterministic-in-σ but seed-reproducible.
#[derive(Clone, Copy, Debug)]
pub struct EulerAncestral {
    /// Stochasticity scale (k-diffusion default `1.0`).
    pub eta: f32,
}

impl Default for EulerAncestral {
    fn default() -> Self {
        Self { eta: 1.0 }
    }
}

impl<L: LatentOps> Sampler<L> for EulerAncestral {
    fn solver(&self) -> Solver {
        Solver::EulerAncestral
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(
            Solver::EulerAncestral,
            _ms,
            sigmas,
            seed,
            [self.eta.to_bits(), 0, 0],
            &span,
        )?;
        for i in span.clone() {
            let sigma = sigmas[i];
            ops.observe_solver(SolverObservation::callback(
                Solver::EulerAncestral,
                i,
                sigma,
                sigmas[i + 1],
                SolverEvaluation::Primary,
                &x,
            ));
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);
            if is_terminal(sigma) {
                x = x0;
                ops.observe_solver(SolverObservation::update(
                    Solver::EulerAncestral,
                    i,
                    sigma,
                    sigmas[i + 1],
                    &x,
                    true,
                    false,
                ));
                continue;
            }
            let (sd, su) = ancestral_step(sigma, sigmas[i + 1], self.eta);
            let d = to_d(ops, &x, sigma, &x0)?;
            x = ops.axpy(1.0, &x, sd - sigma, &d)?;
            if su > 0.0 {
                let noise = ops.randn_like(&x, seed, i)?;
                x = ops.axpy(1.0, &x, su, &noise)?;
            }
            ops.observe_solver(SolverObservation::update(
                Solver::EulerAncestral,
                i,
                sigma,
                sigmas[i + 1],
                &x,
                false,
                su > 0.0,
            ));
        }
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// heun — k-diffusion `sample_heun` (2nd order, deterministic; 2 model evals/step).
// =================================================================================================

/// Heun's method: an Euler predictor to `σ_{i+1}`, a second model eval there, then a step with the
/// averaged derivative `(d + d')/2`. The terminal step (`σ_{i+1} = 0`) falls back to plain Euler.
#[derive(Clone, Copy, Debug, Default)]
pub struct Heun;

impl<L: LatentOps> Sampler<L> for Heun {
    fn solver(&self) -> Solver {
        Solver::Heun
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        _seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(Solver::Heun, _ms, sigmas, _seed, [0; 3], &span)?;
        for i in span.clone() {
            let sigma = sigmas[i];
            let s_next = sigmas[i + 1];
            ops.observe_solver(SolverObservation::callback(
                Solver::Heun,
                i,
                sigma,
                s_next,
                SolverEvaluation::Primary,
                &x,
            ));
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);
            if is_terminal(sigma) {
                x = x0;
                ops.observe_solver(SolverObservation::update(
                    Solver::Heun,
                    i,
                    sigma,
                    s_next,
                    &x,
                    true,
                    false,
                ));
                continue;
            }
            let d = to_d(ops, &x, sigma, &x0)?;
            let dt = s_next - sigma;
            if s_next == 0.0 {
                x = ops.axpy(1.0, &x, dt, &d)?;
            } else {
                let x2 = ops.axpy(1.0, &x, dt, &d)?;
                ops.observe_solver(
                    SolverObservation::callback(
                        Solver::Heun,
                        i,
                        s_next,
                        s_next,
                        SolverEvaluation::HeunCorrector,
                        &x2,
                    )
                    .outer(Some(&x), Some(&x0), Some(&d)),
                );
                let x0_2 = denoise(&x2, s_next)?;
                let d2 = to_d(ops, &x2, s_next, &x0_2)?;
                let d_prime = ops.axpy(0.5, &d, 0.5, &d2)?;
                x = ops.axpy(1.0, &x, dt, &d_prime)?;
            }
            ops.observe_solver(SolverObservation::update(
                Solver::Heun,
                i,
                sigma,
                s_next,
                &x,
                false,
                false,
            ));
        }
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// dpmpp_2m — k-diffusion `sample_dpmpp_2m` (DPM-Solver++(2M), 2nd-order multistep).
// =================================================================================================

/// DPM-Solver++(2M): a multistep solver that reuses the previous step's denoised estimate for a
/// 2nd-order update with a single model eval per step. Falls back to 1st order on the first and
/// terminal steps. Wan's flow-mode `dpmpp_2m` is the structural reference (generalised to VE space).
#[derive(Clone, Copy, Debug, Default)]
pub struct Dpmpp2m;

impl<L: LatentOps> Sampler<L> for Dpmpp2m {
    fn solver(&self) -> Solver {
        Solver::Dpmpp2m
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        _seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(Solver::Dpmpp2m, _ms, sigmas, _seed, [0; 3], &span)?;
        let mut old_x0 = state.previous_denoised.take();
        let mut last_h = state.previous_interval.take();
        let mut history_steps = state.history_steps;
        for i in span.clone() {
            let sigma = sigmas[i];
            let s_next = sigmas[i + 1];
            ops.observe_solver(
                SolverObservation::callback(
                    Solver::Dpmpp2m,
                    i,
                    sigma,
                    s_next,
                    SolverEvaluation::Primary,
                    &x,
                )
                .history(old_x0.as_ref(), None, None),
            );
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);
            if is_terminal(sigma) {
                // Degenerate leading σ==0 (no real schedule starts here): land on x0, avoid the
                // λ(0)/coeff_x = s_next/σ division. Mirrors every sibling solver's leading guard.
                x = x0.clone();
                old_x0 = Some(x0);
                history_steps += 1;
                ops.observe_solver(
                    SolverObservation::update(Solver::Dpmpp2m, i, sigma, s_next, &x, true, false)
                        .history(old_x0.as_ref(), None, None),
                );
                continue;
            }
            if s_next == 0.0 {
                // Terminal: land on the denoised estimate (the 1st-order limit).
                x = x0.clone();
                old_x0 = Some(x0);
                history_steps += 1;
                ops.observe_solver(
                    SolverObservation::update(Solver::Dpmpp2m, i, sigma, s_next, &x, true, false)
                        .history(old_x0.as_ref(), None, None),
                );
                continue;
            }
            let t = lambda(sigma);
            let t_next = lambda(s_next);
            let h = t_next - t;
            let coeff_x = s_next / sigma; // sigma_fn(t_next)/sigma_fn(t)
            let coeff_x0 = (-(-h).exp_m1()) as f32; // −expm1(−h)
            let prev_h = if i > 0 {
                Some(t - lambda(sigmas[i - 1]))
            } else {
                last_h
            };
            let denoised_d = match (&old_x0, prev_h) {
                (Some(old), Some(h_last)) if h != 0.0 && h_last != 0.0 => {
                    let r = h_last / h;
                    // denoised_d = (1 + 1/(2r))·x0 − (1/(2r))·old_x0
                    let a = 1.0 + 1.0 / (2.0 * r);
                    let b = -1.0 / (2.0 * r);
                    let corrected = ops.axpy(a as f32, &x0, b as f32, old)?;
                    ops.observe_solver(
                        SolverObservation::update(
                            Solver::Dpmpp2m,
                            i,
                            sigma,
                            s_next,
                            &corrected,
                            false,
                            false,
                        )
                        .history(old_x0.as_ref(), None, None)
                        .stage(2)
                        .correction(),
                    );
                    corrected
                }
                _ => x0.clone(),
            };
            x = ops.axpy(coeff_x, &x, coeff_x0, &denoised_d)?;
            old_x0 = Some(x0);
            last_h = Some(h);
            history_steps += 1;
            ops.observe_solver(
                SolverObservation::update(Solver::Dpmpp2m, i, sigma, s_next, &x, false, false)
                    .history(old_x0.as_ref(), None, None),
            );
        }
        state.previous_denoised = old_x0;
        state.previous_interval = last_h;
        state.history_steps = history_steps;
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// dpmpp_sde — k-diffusion `sample_dpmpp_sde` (stochastic midpoint, 2nd order; 2 evals/step).
// =================================================================================================

/// DPM-Solver++ SDE (midpoint, `r = 1/2`): a stochastic 2nd-order solver — a noised half-step, a
/// second model eval there, then a noised full step using the midpoint denoised. Seed-reproducible.
#[derive(Clone, Copy, Debug)]
pub struct DpmppSde {
    /// Stochasticity scale (k-diffusion default `1.0`).
    pub eta: f32,
}

impl Default for DpmppSde {
    fn default() -> Self {
        Self { eta: 1.0 }
    }
}

impl<L: LatentOps> Sampler<L> for DpmppSde {
    fn solver(&self) -> Solver {
        Solver::DpmppSde
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(
            Solver::DpmppSde,
            _ms,
            sigmas,
            seed,
            [self.eta.to_bits(), 0, 0],
            &span,
        )?;
        const R: f64 = 0.5;
        for i in span.clone() {
            let sigma = sigmas[i];
            let s_next = sigmas[i + 1];
            ops.observe_solver(SolverObservation::callback(
                Solver::DpmppSde,
                i,
                sigma,
                s_next,
                SolverEvaluation::Primary,
                &x,
            ));
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);
            if is_terminal(sigma) {
                x = x0;
                ops.observe_solver(SolverObservation::update(
                    Solver::DpmppSde,
                    i,
                    sigma,
                    s_next,
                    &x,
                    true,
                    false,
                ));
                continue;
            }
            if s_next == 0.0 {
                // Terminal: plain Euler onto the denoised estimate.
                let d = to_d(ops, &x, sigma, &x0)?;
                x = ops.axpy(1.0, &x, s_next - sigma, &d)?;
                ops.observe_solver(SolverObservation::update(
                    Solver::DpmppSde,
                    i,
                    sigma,
                    s_next,
                    &x,
                    false,
                    false,
                ));
                continue;
            }
            let t = lambda(sigma);
            let t_next = lambda(s_next);
            let h = t_next - t;
            let s = t + h * R; // midpoint time
            let sigma_s = sigma_of(s) as f32;

            // Half-step to the midpoint (noised).
            let (sd1, su1) = ancestral_step(sigma, sigma_s, self.eta);
            let s_lam = lambda(sd1);
            let coeff_x = (sigma_of(s_lam) / sigma_of(t)) as f32; // sd1/sigma
            let coeff_x0 = -(t - s_lam).exp_m1() as f32;
            let mut x2 = ops.axpy(coeff_x, &x, coeff_x0, &x0)?;
            if su1 > 0.0 {
                let noise1 = ops.randn_like(&x2, seed, 2 * i)?;
                x2 = ops.axpy(1.0, &x2, su1, &noise1)?;
            }
            ops.observe_solver(
                SolverObservation::callback(
                    Solver::DpmppSde,
                    i,
                    sigma_s,
                    s_next,
                    SolverEvaluation::SdeMidpoint,
                    &x2,
                )
                .outer(Some(&x), Some(&x0), None),
            );
            let x0_2 = denoise(&x2, sigma_s)?;

            // Full step using the midpoint denoised (fac = 1/(2r) = 1 -> denoised_d = x0_2), noised.
            let (sd2, su2) = ancestral_step(sigma, s_next, self.eta);
            let t_next_lam = lambda(sd2);
            let coeff_x = (sigma_of(t_next_lam) / sigma_of(t)) as f32; // sd2/sigma
            let coeff_x0 = -(t - t_next_lam).exp_m1() as f32;
            x = ops.axpy(coeff_x, &x, coeff_x0, &x0_2)?;
            if su2 > 0.0 {
                let noise2 = ops.randn_like(&x, seed, 2 * i + 1)?;
                x = ops.axpy(1.0, &x, su2, &noise2)?;
            }
            ops.observe_solver(SolverObservation::update(
                Solver::DpmppSde,
                i,
                sigma,
                s_next,
                &x,
                false,
                su1 > 0.0 || su2 > 0.0,
            ));
        }
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// uni_pc — UniPC predictor-corrector (order 2, bh2). Wan's flow-mode uni_pc generalised to VE space.
// =================================================================================================

/// UniPC (order 2): a multistep predictor-corrector. Each step refines the previous prediction with
/// the fresh denoised estimate (the corrector, a trapezoidal blend), then predicts the next sample
/// with a 2nd-order extrapolation. At order 1 / constant denoised it reduces to Euler. Wan's flow-mode
/// `uni_pc` is the structural reference (generalised to VE `λ = −ln σ`, `α = 1`).
#[derive(Clone, Copy, Debug, Default)]
pub struct UniPc;

impl<L: LatentOps> Sampler<L> for UniPc {
    fn solver(&self) -> Solver {
        Solver::UniPc
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        _seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(Solver::UniPc, _ms, sigmas, _seed, [0; 3], &span)?;
        let mut prev_x0 = state.previous_denoised.take(); // x0_{i-1}
        let mut last_sample = state.previous_sample.take(); // corrected x_{i-1}
        let mut prev_sigmas = state.previous_sigmas;
        let mut history_steps = state.history_steps;
        for i in span.clone() {
            let sigma = sigmas[i];
            let s_next = sigmas[i + 1];
            ops.observe_solver(
                SolverObservation::callback(
                    Solver::UniPc,
                    i,
                    sigma,
                    s_next,
                    SolverEvaluation::Primary,
                    &x,
                )
                .history(prev_x0.as_ref(), None, last_sample.as_ref()),
            );
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);

            if is_terminal(sigma) {
                // A zero-leading or repeated zero node has no valid integration interval.
                x = x0;
                prev_x0 = None;
                last_sample = None;
                prev_sigmas = [Some(sigma), prev_sigmas[0]];
                history_steps += 1;
                ops.observe_solver(SolverObservation::update(
                    Solver::UniPc,
                    i,
                    sigma,
                    s_next,
                    &x,
                    true,
                    false,
                ));
                if s_next == 0.0 {
                    break;
                }
                continue;
            }
            let prev_sigma = if i > 0 {
                Some(sigmas[i - 1])
            } else {
                prev_sigmas[0]
            }
            .filter(|s| !is_terminal(*s));

            // Corrector: refine x_i (predicted at step i-1) using the fresh x0_i. Order-2 corrector
            // is the trapezoidal blend 0.5·(x0_{i-1} + x0_i).
            if let (Some(prev), Some(ls), Some(s_prev)) = (&prev_x0, &last_sample, prev_sigma) {
                let phi = (sigma / s_prev) - 1.0; // expm1(−h_corr)
                let blend = ops.axpy(0.5, prev, 0.5, &x0)?; // 0.5·(x0_{i-1}+x0_i)
                x = ops.axpy(sigma / s_prev, ls, -phi, &blend)?;
                ops.observe_solver(
                    SolverObservation::update(Solver::UniPc, i, sigma, s_next, &x, false, false)
                        .history(prev_x0.as_ref(), None, last_sample.as_ref())
                        .stage(2)
                        .correction(),
                );
            }

            if s_next == 0.0 {
                // Terminal: land on the (corrected-then-)denoised estimate.
                x = x0;
                history_steps += 1;
                prev_sigmas = [Some(sigma), prev_sigmas[0]];
                ops.observe_solver(
                    SolverObservation::update(Solver::UniPc, i, sigma, s_next, &x, true, false)
                        .history(prev_x0.as_ref(), None, last_sample.as_ref()),
                );
                break;
            }

            // Predictor: σ_i -> σ_{i+1}, 2nd order when history is available.
            let t = lambda(sigma);
            let t_next = lambda(s_next);
            let h = t_next - t;
            let phi = (s_next / sigma) - 1.0; // expm1(−h)
            let mut x_next = ops.axpy(s_next / sigma, &x, -phi, &x0)?;
            if let (Some(prev), Some(s_prev)) =
                (&prev_x0, prev_sigma.filter(|s| h != 0.0 && lambda(*s) != t))
            {
                let r = (lambda(s_prev) - t) / h; // (λ_{i-1} − λ_i)/h
                let d1 = ops.axpy((1.0 / r) as f32, prev, (-1.0 / r) as f32, &x0)?; // (x0_{i-1}−x0_i)/r
                x_next = ops.axpy(1.0, &x_next, -phi * 0.5, &d1)?;
            }

            prev_x0 = Some(x0);
            last_sample = Some(x);
            prev_sigmas = [Some(sigma), prev_sigmas[0]];
            history_steps += 1;
            x = x_next;
            ops.observe_solver(
                SolverObservation::update(Solver::UniPc, i, sigma, s_next, &x, false, false)
                    .history(prev_x0.as_ref(), None, last_sample.as_ref()),
            );
        }
        state.previous_denoised = prev_x0;
        state.previous_sample = last_sample;
        state.previous_sigmas = prev_sigmas;
        state.history_steps = history_steps;
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// lcm — ComfyUI `sample_lcm` (consistency: x <- denoised, re-noise between steps).
// =================================================================================================

/// Latent Consistency Model sampler (ComfyUI `sample_lcm`): each step jumps straight to the denoised
/// estimate, then re-noises to `σ_{i+1}`. ~2–8 steps. (Distinct from the legacy diffusers-faithful
/// `LcmPolicy` accel path, which the engines keep for distilled LoRAs; this is the user-selectable
/// curated sampler.)
#[derive(Clone, Copy, Debug, Default)]
pub struct Lcm;

impl<L: LatentOps> Sampler<L> for Lcm {
    fn solver(&self) -> Solver {
        Solver::Lcm
    }

    fn sample_span(
        &self,
        ops: &L,
        ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(Solver::Lcm, ms, sigmas, seed, [0; 3], &span)?;
        for i in span.clone() {
            ops.observe_solver(SolverObservation::callback(
                Solver::Lcm,
                i,
                sigmas[i],
                sigmas[i + 1],
                SolverEvaluation::Primary,
                &x,
            ));
            let x0 = denoise(&x, sigmas[i])?;
            state.record_primary_estimate_if_targeted(i, sigmas[i], &x0);
            x = x0;
            let s_next = sigmas[i + 1];
            if s_next > 0.0 {
                let noise = ops.randn_like(&x, seed, i)?;
                // Re-noise through the model's own noise_scaling (ComfyUI `sample_lcm`): `x = k_x0·x0 +
                // k_noise·noise`. VE/EDM/DDPM keep x0 at full scale (k_x0 = 1, k_noise = σ); FLOW uses the
                // convex blend (k_x0 = 1−σ, k_noise = σ) so a flow-distilled student is re-noised in its
                // training regime instead of the OOD VE form (sc-7491).
                let (k_noise, k_x0) = ms.noise_scaling_coeffs(s_next);
                x = ops.axpy(k_x0, &x, k_noise, &noise)?;
            }
            ops.observe_solver(SolverObservation::update(
                Solver::Lcm,
                i,
                sigmas[i],
                s_next,
                &x,
                s_next <= 0.0,
                s_next > 0.0,
            ));
        }
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// ddim — DDIM (η = 0): the deterministic x0-interpolation step.
// =================================================================================================

/// DDIM (η = 0): the deterministic update `x_{i+1} = (σ_{i+1}/σ_i)·x_i + (1 − σ_{i+1}/σ_i)·x0`. In the
/// unified VE-sigma space this coincides with Euler, but is exposed as a named curated sampler.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ddim;

impl<L: LatentOps> Sampler<L> for Ddim {
    fn solver(&self) -> Solver {
        Solver::Ddim
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        _seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(Solver::Ddim, _ms, sigmas, _seed, [0; 3], &span)?;
        for i in span.clone() {
            let sigma = sigmas[i];
            let s_next = sigmas[i + 1];
            ops.observe_solver(SolverObservation::callback(
                Solver::Ddim,
                i,
                sigma,
                s_next,
                SolverEvaluation::Primary,
                &x,
            ));
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);
            if is_terminal(sigma) {
                x = x0;
                ops.observe_solver(SolverObservation::update(
                    Solver::Ddim,
                    i,
                    sigma,
                    s_next,
                    &x,
                    true,
                    false,
                ));
                continue;
            }
            let ratio = s_next / sigma;
            x = ops.axpy(ratio, &x, 1.0 - ratio, &x0)?;
            ops.observe_solver(SolverObservation::update(
                Solver::Ddim,
                i,
                sigma,
                s_next,
                &x,
                false,
                false,
            ));
        }
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// er_sde — ComfyUI / k-diffusion `sample_er_sde` (Extended Reverse-Time SDE, ER-SDE-Solver-3).
// =================================================================================================

/// The ER-SDE noise scaler `φ(λ) = λ·(e^{λ^{0.3}} + 10)` (ComfyUI `default_er_sde_noise_scaler`). In
/// the unified VE-sigma space the ER-SDE "λ" IS the schedule σ (`er_lambda_t = σ_t/α_t`, `α = 1`), so
/// this is evaluated at σ.
#[inline]
fn er_sde_noise_scaler(l: f64) -> f64 {
    l * (l.powf(0.3).exp() + 10.0)
}

/// Extended Reverse-Time SDE solver (ER-SDE-Solver-3): a faithful port of ComfyUI / k-diffusion
/// `sample_er_sde` reduced to the unified VE-sigma space (`α = 1`, so `er_lambda_t = σ_t` and the
/// per-step `alpha_t` factors drop out). A stochastic multistep solver — a 1st-order (Euler-like)
/// blend `x ← r·x + (1−r)·x0` with `r = φ(σ_{i+1})/φ(σ_i)`, then 2nd- and 3rd-order corrections built
/// from finite-difference denoised derivatives and a 200-point σ-integral of `1/φ`, then fresh
/// per-step Gaussian noise. Anima's recommended sampler. Reference:
/// <https://github.com/QinpengCui/ER-SDE-Solver> (arXiv:2309.06169) via ComfyUI's `sample_er_sde`.
#[derive(Clone, Copy, Debug)]
pub struct ErSde {
    /// Fresh-noise scale (ComfyUI default `1.0`; `0` makes the solver deterministic).
    pub s_noise: f32,
    /// Highest correction order to use (ComfyUI `max_stage`, default `3` = ER-SDE-Solver-3).
    pub max_stage: u8,
}

impl Default for ErSde {
    fn default() -> Self {
        Self {
            s_noise: 1.0,
            max_stage: 3,
        }
    }
}

impl<L: LatentOps> Sampler<L> for ErSde {
    fn solver(&self) -> Solver {
        Solver::ErSde
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(
            Solver::ErSde,
            _ms,
            sigmas,
            seed,
            [self.s_noise.to_bits(), u32::from(self.max_stage), 0],
            &span,
        )?;
        const NUM_INTEGRATION_POINTS: usize = 200;
        let max_stage = self.max_stage.max(1) as usize;
        let mut old_denoised = state.previous_denoised.take();
        let mut old_denoised_d = state.previous_derivative.take();
        let mut prev_sigmas = state.previous_sigmas;
        let mut history_steps = state.history_steps;
        for i in span.clone() {
            let sigma = sigmas[i];
            let s_next = sigmas[i + 1];
            let stage_used = max_stage.min(history_steps + 1);
            history_steps += 1;
            ops.observe_solver(
                SolverObservation::callback(
                    Solver::ErSde,
                    i,
                    sigma,
                    s_next,
                    SolverEvaluation::Primary,
                    &x,
                )
                .history(old_denoised.as_ref(), old_denoised_d.as_ref(), None)
                .stage(if is_terminal(sigma) || s_next == 0.0 {
                    0
                } else {
                    stage_used as u8
                }),
            );
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);
            if is_terminal(sigma) || s_next == 0.0 {
                // Terminal (or degenerate leading σ==0): land on the denoised estimate, no noise.
                x = x0.clone();
                old_denoised = Some(x0);
                prev_sigmas = [Some(sigma), prev_sigmas[0]];
                ops.observe_solver(
                    SolverObservation::update(Solver::ErSde, i, sigma, s_next, &x, true, false)
                        .history(old_denoised.as_ref(), old_denoised_d.as_ref(), None),
                );
                continue;
            }
            // VE-sigma space: er_lambda == σ, α == 1 (so r_alpha == 1 and the α_t prefactors drop out).
            let lam_s = sigma as f64;
            let lam_t = s_next as f64;
            let phi_s = er_sde_noise_scaler(lam_s);
            let phi_t = er_sde_noise_scaler(lam_t);
            let r = phi_t / phi_s;

            // Stage 1 (Euler): x = r·x + (1 − r)·x0.
            let mut x_next = ops.axpy(r as f32, &x, (1.0 - r) as f32, &x0)?;

            let s_prev1 = if i >= 1 {
                Some(sigmas[i - 1])
            } else {
                prev_sigmas[0]
            };
            let s_prev2 = if i >= 2 {
                Some(sigmas[i - 2])
            } else {
                prev_sigmas[1]
            };

            if stage_used >= 2 {
                if let (Some(old), Some(sp1)) =
                    (old_denoised.as_ref(), s_prev1.filter(|s| sigma != *s))
                {
                    let dt = lam_t - lam_s; // < 0 (σ descends)
                    let step = -dt / NUM_INTEGRATION_POINTS as f64; // > 0
                                                                    // 200-point Riemann integrals over [σ_{i+1}, σ_i): λ_pos[k] = σ_{i+1} + k·step.
                    let (mut s_int, mut s_u_int) = (0.0_f64, 0.0_f64);
                    for k in 0..NUM_INTEGRATION_POINTS {
                        let lp = lam_t + k as f64 * step;
                        let phi = er_sde_noise_scaler(lp);
                        s_int += 1.0 / phi;
                        s_u_int += (lp - lam_s) / phi;
                    }
                    s_int *= step;
                    s_u_int *= step;

                    // Stage 2: denoised_d = (x0 − old_x0)/(σ_i − σ_{i-1}); x += (dt + s·φ(σ_{i+1}))·denoised_d.
                    let inv_d = 1.0 / (lam_s - sp1 as f64);
                    let denoised_d = ops.axpy(inv_d as f32, &x0, -inv_d as f32, old)?;
                    let c2 = (dt + s_int * phi_t) as f32;
                    x_next = ops.axpy(1.0, &x_next, c2, &denoised_d)?;
                    ops.observe_solver(
                        SolverObservation::update(
                            Solver::ErSde,
                            i,
                            sigma,
                            s_next,
                            &x_next,
                            false,
                            false,
                        )
                        .history(old_denoised.as_ref(), old_denoised_d.as_ref(), None)
                        .stage(2)
                        .correction(),
                    );

                    if stage_used >= 3 {
                        if let (Some(old_d), Some(sp2)) =
                            (old_denoised_d.as_ref(), s_prev2.filter(|s| sigma != *s))
                        {
                            // Stage 3: denoised_u = (denoised_d − old_denoised_d)/((σ_i − σ_{i-2})/2);
                            //          x += (dt²/2 + s_u·φ(σ_{i+1}))·denoised_u.
                            let inv_u = 1.0 / ((lam_s - sp2 as f64) / 2.0);
                            let denoised_u =
                                ops.axpy(inv_u as f32, &denoised_d, -inv_u as f32, old_d)?;
                            let c3 = (dt * dt / 2.0 + s_u_int * phi_t) as f32;
                            x_next = ops.axpy(1.0, &x_next, c3, &denoised_u)?;
                            ops.observe_solver(
                                SolverObservation::update(
                                    Solver::ErSde,
                                    i,
                                    sigma,
                                    s_next,
                                    &x_next,
                                    false,
                                    false,
                                )
                                .history(old_denoised.as_ref(), old_denoised_d.as_ref(), None)
                                .stage(3)
                                .correction(),
                            );
                        }
                    }
                    old_denoised_d = Some(denoised_d);
                } else {
                    old_denoised_d = None;
                }
            }

            // Fresh per-step noise: x += s_noise·√max(σ_{i+1}² − σ_i²·r², 0)·ε (nan_to_num guard).
            x = x_next;
            let mut noise_drawn = false;
            if self.s_noise > 0.0 {
                let var = lam_t * lam_t - lam_s * lam_s * r * r;
                let noise_coeff = self.s_noise as f64 * var.max(0.0).sqrt();
                if noise_coeff != 0.0 {
                    let noise = ops.randn_like(&x, seed, i)?;
                    x = ops.axpy(1.0, &x, noise_coeff as f32, &noise)?;
                    noise_drawn = true;
                }
            }
            old_denoised = Some(x0);
            prev_sigmas = [Some(sigma), prev_sigmas[0]];
            ops.observe_solver(
                SolverObservation::update(Solver::ErSde, i, sigma, s_next, &x, false, noise_drawn)
                    .history(old_denoised.as_ref(), old_denoised_d.as_ref(), None)
                    .stage(stage_used as u8),
            );
        }
        state.previous_denoised = old_denoised;
        state.previous_derivative = old_denoised_d;
        state.previous_sigmas = prev_sigmas;
        state.history_steps = history_steps;
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// dpmpp_2m_sde — ComfyUI / k-diffusion `sample_dpmpp_2m_sde` (DPM-Solver++(2M) SDE, midpoint).
// =================================================================================================

/// DPM-Solver++(2M) SDE (midpoint variant): a faithful port of ComfyUI / k-diffusion
/// `sample_dpmpp_2m_sde` reduced to the unified VE-sigma space (`α_t = 1`). A stochastic 2nd-order
/// multistep solver — like [`Dpmpp2m`] it reuses the previous step's denoised estimate for the
/// 2nd-order term, but adds an `η`-scaled SDE contraction plus fresh Gaussian noise each step. Anima's
/// creative alternative (`dpmpp_2m_sde_gpu`). Falls back to 1st order on the first step and to a plain
/// denoise on the terminal step. Reference: ComfyUI `sample_dpmpp_2m_sde` (`solver_type='midpoint'`).
#[derive(Clone, Copy, Debug)]
pub struct Dpmpp2mSde {
    /// SDE stochasticity scale (ComfyUI default `1.0`).
    pub eta: f32,
    /// Fresh-noise scale (ComfyUI default `1.0`).
    pub s_noise: f32,
}

impl Default for Dpmpp2mSde {
    fn default() -> Self {
        Self {
            eta: 1.0,
            s_noise: 1.0,
        }
    }
}

impl<L: LatentOps> Sampler<L> for Dpmpp2mSde {
    fn solver(&self) -> Solver {
        Solver::Dpmpp2mSde
    }

    fn sample_span(
        &self,
        ops: &L,
        _ms: &dyn super::ModelSampling,
        denoise: &mut DenoiseFn<'_, L>,
        mut x: L::Latent,
        sigmas: &[f32],
        seed: u64,
        span: Range<usize>,
        state: &mut SolverRunState<L>,
    ) -> Result<L::Latent> {
        state.check_span(
            Solver::Dpmpp2mSde,
            _ms,
            sigmas,
            seed,
            [self.eta.to_bits(), self.s_noise.to_bits(), 0],
            &span,
        )?;
        let eta = self.eta as f64;
        let mut old_denoised = state.previous_denoised.take();
        let mut h_last = state.previous_interval.take();
        let mut history_steps = state.history_steps;
        for i in span.clone() {
            let sigma = sigmas[i];
            let s_next = sigmas[i + 1];
            ops.observe_solver(
                SolverObservation::callback(
                    Solver::Dpmpp2mSde,
                    i,
                    sigma,
                    s_next,
                    SolverEvaluation::Primary,
                    &x,
                )
                .history(old_denoised.as_ref(), None, None)
                .scalar_history(h_last.is_some()),
            );
            let x0 = denoise(&x, sigma)?;
            state.record_primary_estimate_if_targeted(i, sigma, &x0);
            if is_terminal(sigma) || s_next == 0.0 {
                // Terminal (or degenerate leading σ==0): land on the denoised estimate, no noise.
                x = x0.clone();
                old_denoised = Some(x0);
                history_steps += 1;
                ops.observe_solver(
                    SolverObservation::update(
                        Solver::Dpmpp2mSde,
                        i,
                        sigma,
                        s_next,
                        &x,
                        true,
                        false,
                    )
                    .history(old_denoised.as_ref(), None, None)
                    .scalar_history(h_last.is_some()),
                );
                continue;
            }
            // VE-sigma space: λ = −ln σ, α_t = 1.
            let h = lambda(s_next) - lambda(sigma); // > 0
            let h_eta = h * (eta + 1.0);
            // x = (σ_{i+1}/σ_i)·e^{−ηh}·x + (1 − e^{−(η+1)h})·x0.
            let coeff_x = (s_next as f64 / sigma as f64 * (-eta * h).exp()) as f32;
            let coeff_d = (-(-h_eta).exp_m1()) as f32; // 1 − e^{−h_eta}
            let mut x_next = ops.axpy(coeff_x, &x, coeff_d, &x0)?;
            // Midpoint 2nd-order correction once a previous denoised estimate exists.
            if let (Some(old), Some(hl)) =
                (&old_denoised, h_last.filter(|hl| h != 0.0 && *hl != 0.0))
            {
                let r = hl / h; // h_last / h
                let c = (0.5 * (-(-h_eta).exp_m1()) / r) as f32;
                let diff = ops.axpy(1.0, &x0, -1.0, old)?; // x0 − old_x0
                x_next = ops.axpy(1.0, &x_next, c, &diff)?;
                ops.observe_solver(
                    SolverObservation::update(
                        Solver::Dpmpp2mSde,
                        i,
                        sigma,
                        s_next,
                        &x_next,
                        false,
                        false,
                    )
                    .history(old_denoised.as_ref(), None, None)
                    .scalar_history(h_last.is_some())
                    .stage(2)
                    .correction(),
                );
            }
            // Fresh per-step noise: x += σ_{i+1}·√(1 − e^{−2ηh})·s_noise·ε.
            x = x_next;
            let mut noise_drawn = false;
            if eta > 0.0 && self.s_noise > 0.0 {
                let noise_coeff =
                    s_next as f64 * (-(-2.0 * eta * h).exp_m1()).sqrt() * self.s_noise as f64;
                if noise_coeff != 0.0 {
                    let noise = ops.randn_like(&x, seed, i)?;
                    x = ops.axpy(1.0, &x, noise_coeff as f32, &noise)?;
                    noise_drawn = true;
                }
            }
            old_denoised = Some(x0);
            h_last = Some(h);
            history_steps += 1;
            ops.observe_solver(
                SolverObservation::update(
                    Solver::Dpmpp2mSde,
                    i,
                    sigma,
                    s_next,
                    &x,
                    false,
                    noise_drawn,
                )
                .history(old_denoised.as_ref(), None, None)
                .scalar_history(h_last.is_some()),
            );
        }
        state.previous_denoised = old_denoised;
        state.previous_interval = h_last;
        state.history_steps = history_steps;
        state.next_step = span.end;
        Ok(x)
    }
}

// =================================================================================================
// Registry — name <-> solver, the per-request selection seam the worker/engine drives (sc-7127).
// =================================================================================================

/// The curated sampler vocabulary (epic 7114 decision 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    Euler,
    EulerAncestral,
    Heun,
    Dpmpp2m,
    DpmppSde,
    UniPc,
    Lcm,
    Ddim,
    ErSde,
    Dpmpp2mSde,
}

impl Solver {
    /// Parse the canonical lowercase name (the UI / recipe vocabulary). Unknown -> `None` (callers
    /// fall back to the model default + emit an event, N3).
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "euler" => Self::Euler,
            "euler_ancestral" => Self::EulerAncestral,
            "heun" => Self::Heun,
            "dpmpp_2m" => Self::Dpmpp2m,
            "dpmpp_sde" => Self::DpmppSde,
            "uni_pc" => Self::UniPc,
            "lcm" => Self::Lcm,
            "ddim" => Self::Ddim,
            "er_sde" => Self::ErSde,
            "dpmpp_2m_sde" => Self::Dpmpp2mSde,
            _ => return None,
        })
    }

    /// The canonical lowercase name (round-trips with [`Self::from_name`]).
    pub fn name(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::EulerAncestral => "euler_ancestral",
            Self::Heun => "heun",
            Self::Dpmpp2m => "dpmpp_2m",
            Self::DpmppSde => "dpmpp_sde",
            Self::UniPc => "uni_pc",
            Self::Lcm => "lcm",
            Self::Ddim => "ddim",
            Self::ErSde => "er_sde",
            Self::Dpmpp2mSde => "dpmpp_2m_sde",
        }
    }

    /// Whether the solver draws fresh per-step noise (needs a request seed for reproducibility).
    pub fn is_stochastic(self) -> bool {
        matches!(
            self,
            Self::EulerAncestral | Self::DpmppSde | Self::Lcm | Self::ErSde | Self::Dpmpp2mSde
        )
    }

    /// Nominal model evaluations per non-terminal solver step (`1` for 1-stage solvers,
    /// `2` for 2-stage solvers `Heun` and `DpmppSde`).
    pub const fn stages_per_step(self) -> u32 {
        match self {
            Self::Heun | Self::DpmppSde => 2,
            Self::Euler
            | Self::EulerAncestral
            | Self::Dpmpp2m
            | Self::UniPc
            | Self::Lcm
            | Self::Ddim
            | Self::ErSde
            | Self::Dpmpp2mSde => 1,
        }
    }

    /// Smallest complete transition sequence that reaches this default factory's warm-up,
    /// steady/nonterminal update and final branch. Capture PLANNING only; real observations must
    /// independently witness the required history/correction/noise branches in the chosen mode.
    pub fn minimum_capture_transitions(self) -> usize {
        match self {
            Self::ErSde => 4, // third-order correction at i=2 must have a nonzero next node
            Self::Dpmpp2m | Self::Dpmpp2mSde | Self::UniPc => 3,
            Self::Euler
            | Self::EulerAncestral
            | Self::Heun
            | Self::DpmppSde
            | Self::Lcm
            | Self::Ddim => 2, // first/nonterminal + steady/final
        }
    }

    /// Every curated solver, in menu order.
    pub const ALL: [Solver; 10] = [
        Self::Euler,
        Self::EulerAncestral,
        Self::Heun,
        Self::Dpmpp2m,
        Self::DpmppSde,
        Self::UniPc,
        Self::Lcm,
        Self::Ddim,
        Self::ErSde,
        Self::Dpmpp2mSde,
    ];

    /// Box the matching [`Sampler`] for a backend `L`.
    pub fn boxed<L: LatentOps + 'static>(self) -> Box<dyn Sampler<L>> {
        match self {
            Self::Euler => Box::new(Euler),
            Self::EulerAncestral => Box::new(EulerAncestral::default()),
            Self::Heun => Box::new(Heun),
            Self::Dpmpp2m => Box::new(Dpmpp2m),
            Self::DpmppSde => Box::new(DpmppSde::default()),
            Self::UniPc => Box::new(UniPc),
            Self::Lcm => Box::new(Lcm),
            Self::Ddim => Box::new(Ddim),
            Self::ErSde => Box::new(ErSde::default()),
            Self::Dpmpp2mSde => Box::new(Dpmpp2mSde::default()),
        }
    }
}

/// A borrowed ACTUAL execution event, emitted by the solver implementation, never by its plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverObservationKind {
    Callback(SolverEvaluation),
    Correction,
    Update,
}
pub struct SolverObservation<'a, T> {
    pub solver: Solver,
    pub step: usize,
    pub sigma: f32,
    pub next_sigma: f32,
    pub kind: SolverObservationKind,
    pub current: &'a T,
    /// Actual Option occupancy: previous denoised, previous derivative, previous sample.
    pub history: [Option<&'a T>; 3],
    /// Actual borrowed outer x/x0/d held across a second evaluation.
    pub outer: [Option<&'a T>; 3],
    pub correction_order: u8,
    /// Actual h_last Option occupancy for DPM++2M-SDE (a scalar, not a tensor allocation).
    pub scalar_history: bool,
    pub cfg_pp: bool,
    pub terminal_alias: bool,
    pub noise: bool,
}
impl<'a, T> SolverObservation<'a, T> {
    pub fn callback(
        solver: Solver,
        step: usize,
        sigma: f32,
        next_sigma: f32,
        evaluation: SolverEvaluation,
        current: &'a T,
    ) -> Self {
        Self {
            solver,
            step,
            sigma,
            next_sigma,
            kind: SolverObservationKind::Callback(evaluation),
            current,
            history: [None, None, None],
            outer: [None, None, None],
            correction_order: 0,
            scalar_history: false,
            cfg_pp: false,
            terminal_alias: false,
            noise: false,
        }
    }
    pub fn update(
        solver: Solver,
        step: usize,
        sigma: f32,
        next_sigma: f32,
        current: &'a T,
        terminal_alias: bool,
        noise: bool,
    ) -> Self {
        Self {
            solver,
            step,
            sigma,
            next_sigma,
            kind: SolverObservationKind::Update,
            current,
            history: [None, None, None],
            outer: [None, None, None],
            correction_order: 0,
            scalar_history: false,
            cfg_pp: false,
            terminal_alias,
            noise,
        }
    }
    pub fn history(
        mut self,
        denoised: Option<&'a T>,
        derivative: Option<&'a T>,
        sample: Option<&'a T>,
    ) -> Self {
        self.history = [denoised, derivative, sample];
        self
    }
    pub fn outer(mut self, x: Option<&'a T>, x0: Option<&'a T>, d: Option<&'a T>) -> Self {
        self.outer = [x, x0, d];
        self
    }
    pub fn stage(mut self, stage: u8) -> Self {
        self.correction_order = stage;
        self
    }
    pub fn correction(mut self) -> Self {
        self.kind = SolverObservationKind::Correction;
        self
    }
    pub fn scalar_history(mut self, present: bool) -> Self {
        self.scalar_history = present;
        self
    }
    pub fn cfg_pp(mut self) -> Self {
        self.cfg_pp = true;
        self
    }
}

/// One callback's logical lifetime facts for the DEFAULT factory produced by `Solver::boxed`.
/// Handles are not disjoint physical allocations. Provider-owned input casts, conditioning,
/// serial completed outputs and enclosing initialization owners are deliberately outside this scope.
#[derive(Clone, Debug, PartialEq)]
pub struct SolverEpoch {
    pub step: usize,
    pub sigma: f32,
    pub next_sigma: f32,
    pub evaluation: SolverEvaluation,
    pub previous_denoised: bool,
    pub previous_derivative: bool,
    pub previous_sample: bool,
    /// Additional outer x/x0/d owners across a second callback (Heun=3, SDE=2).
    pub outer_owners: u8,
    /// ER-SDE's actual stage_used; not a user-exposed solver-order knob.
    pub correction_order: u8,
    pub corrector_after_callback: bool,
    /// Actual clone/assignment alias in the update, not algebraic x0 equivalence.
    pub state_aliases_denoised_after_step: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverEvaluation {
    Primary,
    HeunCorrector,
    SdeMidpoint,
}

impl SolverEpoch {
    pub fn history_owners(&self) -> u8 {
        u8::from(self.previous_denoised)
            + u8::from(self.previous_derivative)
            + u8::from(self.previous_sample)
    }
}

impl Solver {
    /// Metadata for the exact supplied transition sequence, including repeats, zero-leading
    /// windows, strength tails and nonzero final nodes. Every shipped solver calls denoise BEFORE
    /// testing its leading-zero guard. `[0]` has no transition/callback; `[0,0]` has one.
    pub fn logical_epochs(self, sigmas: &[f32]) -> Result<Vec<SolverEpoch>> {
        if sigmas.is_empty() || sigmas.iter().any(|s| !s.is_finite() || *s < 0.0) {
            return Err(crate::Error::Msg("invalid solver sigma sequence".into()));
        }
        let (mut old, mut derivative, mut sample) = (false, false, false);
        let mut out = Vec::new();
        for (i, pair) in sigmas.windows(2).enumerate() {
            let (sigma, next) = (pair[0], pair[1]);
            let terminal = is_terminal(sigma);
            let correction_order = if self == Self::ErSde && !terminal && next != 0.0 {
                (i + 1).min(ErSde::default().max_stage as usize) as u8
            } else {
                0
            };
            let aliases = match self {
                Self::Dpmpp2m | Self::ErSde | Self::Dpmpp2mSde => terminal || next == 0.0,
                Self::UniPc => terminal || next == 0.0,
                Self::Lcm => next == 0.0,
                _ => terminal,
            };
            out.push(SolverEpoch {
                step: i,
                sigma,
                next_sigma: next,
                evaluation: SolverEvaluation::Primary,
                previous_denoised: old,
                previous_derivative: derivative,
                previous_sample: sample,
                outer_owners: 0,
                correction_order,
                corrector_after_callback: self == Self::UniPc && !terminal && old && sample,
                state_aliases_denoised_after_step: aliases,
            });
            if !terminal && next != 0.0 {
                let secondary = match self {
                    Self::Heun => Some((SolverEvaluation::HeunCorrector, next, 3)),
                    Self::DpmppSde => {
                        let t = lambda(sigma);
                        let t_next = lambda(next);
                        Some((
                            SolverEvaluation::SdeMidpoint,
                            sigma_of(t + (t_next - t) * 0.5) as f32,
                            2,
                        ))
                    }
                    _ => None,
                };
                if let Some((evaluation, sigma, outer_owners)) = secondary {
                    out.push(SolverEpoch {
                        step: i,
                        sigma,
                        next_sigma: next,
                        evaluation,
                        previous_denoised: false,
                        previous_derivative: false,
                        previous_sample: false,
                        outer_owners,
                        correction_order: 0,
                        corrector_after_callback: false,
                        state_aliases_denoised_after_step: false,
                    });
                }
            }
            match self {
                Self::Dpmpp2m | Self::Dpmpp2mSde => old = true,
                Self::ErSde => {
                    old = true;
                    if correction_order >= 2 {
                        derivative = i > 0 && sigmas[i - 1] != sigma;
                    }
                }
                Self::UniPc if terminal => {
                    old = false;
                    sample = false;
                }
                Self::UniPc if next != 0.0 => {
                    old = true;
                    sample = true;
                }
                _ => {}
            }
            if self == Self::UniPc && next == 0.0 {
                break;
            }
        }
        Ok(out)
    }
}

/// Build the [`Sampler`] for a canonical solver name, or `None` if unknown (N3 fallback).
pub fn sampler_by_name<L: LatentOps + 'static>(name: &str) -> Option<Box<dyn Sampler<L>>> {
    Solver::from_name(name).map(Solver::boxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::model_sampling::{denoise, FlowModelSampling};
    use crate::sampling::{
        build_flow_sigmas, compute_mu, image_seq_len, CpuLatentOps, TimestepConvention,
    };

    fn flow_sigmas(steps: usize) -> Vec<f32> {
        build_flow_sigmas(steps, compute_mu(image_seq_len(1024, 1024), steps))
    }

    /// Drive a solver over a FLOW model with a CONSTANT velocity `v` (independent of x and t). The
    /// rectified-flow ODE `dx/dσ = v` is linear, so every *consistent* deterministic solver must land
    /// EXACTLY on `x_init + v·(σ_final − σ_init) = x_init − v·σ_0` (σ_final = 0). This catches any
    /// coefficient sign/scale bug.
    fn run_const_velocity<S: Sampler<CpuLatentOps>>(
        solver: &S,
        steps: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = flow_sigmas(steps);
        let v = vec![0.37_f32, -0.12, 0.8, -0.5];
        let x_init = vec![0.3_f32, -1.1, 2.0, 0.05];
        let mut dn = |xx: &Vec<f32>, s: f32| denoise(&ops, &ms, xx, s, |_xin, _t| Ok(v.clone()));
        let got = solver
            .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, 0)
            .unwrap();
        // Exact: x_init − v·σ_0.
        let want: Vec<f32> = x_init
            .iter()
            .zip(&v)
            .map(|(&xi, &vi)| xi - vi * sigmas[0])
            .collect();
        (got, want)
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        let max = got
            .iter()
            .zip(want)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max < tol, "{label}: max abs diff {max:e} (tol {tol:e})");
    }

    // =============================================================================================
    // Independent Python golden (sc-10519, adversarial-review fix). The er_sde / dpmpp_2m_sde
    // trajectories below are pinned against numbers produced by ComfyUI's OWN `sample_er_sde` /
    // `sample_dpmpp_2m_sde` (vendored verbatim, driven in VE space, s_noise=0), NOT by re-reading
    // this Rust — so a sign/coefficient error in a Stage-2/3 or midpoint term is caught. Fixture +
    // generator + the verbatim ComfyUI source live in `gen-core/tests/fixtures/`.
    // =============================================================================================

    /// f32-appropriate trajectory tolerance. The golden is float64; the Rust port carries latents in
    /// f32, yet the measured max drift over the whole 6-step schedule is ~1.2e-7 (a single f32 ULP at
    /// O(1) — pure CPU scalar math, so the agreement is essentially exact). `1e-5` keeps ~80x headroom
    /// for cross-platform f32 rounding while staying two orders TIGHTER than a Metal-grade 1e-3 fudge.
    /// A real sign/coefficient bug moves a step by O(1e-2..1e0), far above this (verified by mutation).
    const GOLDEN_TOL: f32 = 1e-5;

    /// The toy denoiser mirrored bit-for-bit from `gen-core/tests/fixtures/gen_sde_solver_golden.py`:
    /// `denoised = 0.5·x + 0.25·sin(1.3·x) + 0.2·σ·cos(0.7·x) − 0.1·σ`. A NON-constant field in both
    /// `x` and `σ`, so the higher-order terms genuinely engage. Computed in f64 (matching the float64
    /// reference) then demoted, isolating the SOLVER's f32 arithmetic as the only source of drift.
    fn toy_denoised(x: &[f32], sigma: f32) -> Vec<f32> {
        let sig = sigma as f64;
        x.iter()
            .map(|&xj| {
                let xj = xj as f64;
                (0.5 * xj + 0.25 * (1.3 * xj).sin() + 0.2 * sig * (0.7 * xj).cos() - 0.1 * sig)
                    as f32
            })
            .collect()
    }

    fn load_golden() -> serde_json::Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/sde_solver_golden.json"
        );
        let text = std::fs::read_to_string(path).expect("read sde_solver_golden.json fixture");
        serde_json::from_str(&text).expect("parse sde_solver_golden.json")
    }

    fn json_vec(v: &serde_json::Value) -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    fn json_rows(v: &serde_json::Value) -> Vec<Vec<f32>> {
        v.as_array().unwrap().iter().map(json_vec).collect()
    }

    /// Drive `solver` over the golden schedule with a recording denoiser, returning the full
    /// trajectory `[x_0, x_1, …, x_N]` — the pre-step latent captured at each `denoise` call plus the
    /// final returned latent, exactly mirroring the Python generator's capture.
    fn run_recorded_trajectory<S: Sampler<CpuLatentOps>>(
        solver: &S,
        x_init: &[f32],
        sigmas: &[f32],
    ) -> Vec<Vec<f32>> {
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let mut recorded: Vec<Vec<f32>> = Vec::new();
        let final_x = {
            let mut dn = |xx: &Vec<f32>, s: f32| -> Result<Vec<f32>> {
                recorded.push(xx.clone());
                Ok(toy_denoised(xx, s))
            };
            solver
                .sample(&ops, &ms, &mut dn, x_init.to_vec(), sigmas, 0)
                .unwrap()
        };
        recorded.push(final_x);
        recorded
    }

    #[test]
    fn deterministic_solvers_integrate_constant_velocity_exactly() {
        // Euler (from unified) + the deterministic curated solvers must all hit the exact solution.
        let (g, w) = run_const_velocity(&Euler, 12);
        assert_close(&g, &w, 1e-4, "euler");
        let (g, w) = run_const_velocity(&Heun, 12);
        assert_close(&g, &w, 1e-4, "heun");
        let (g, w) = run_const_velocity(&Dpmpp2m, 12);
        assert_close(&g, &w, 1e-4, "dpmpp_2m");
        let (g, w) = run_const_velocity(&UniPc, 12);
        assert_close(&g, &w, 1e-4, "uni_pc");
        let (g, w) = run_const_velocity(&Ddim, 12);
        assert_close(&g, &w, 1e-4, "ddim");
    }

    #[test]
    fn stochastic_solvers_are_finite_and_seed_reproducible() {
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = flow_sigmas(10);
        let x_init = vec![0.3_f32, -1.1, 2.0, 0.05, 0.9, -0.3];
        let run = |solver: &dyn Sampler<CpuLatentOps>, seed: u64| {
            let mut dn = |xx: &Vec<f32>, s: f32| {
                denoise(&ops, &ms, xx, s, |xin, _t| {
                    Ok(xin.iter().map(|&v| 0.2 * v + 0.05).collect())
                })
            };
            solver
                .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, seed)
                .unwrap()
        };
        for solver in [
            &EulerAncestral::default() as &dyn Sampler<CpuLatentOps>,
            &DpmppSde::default(),
            &Lcm,
            &ErSde::default(),
            &Dpmpp2mSde::default(),
        ] {
            let a = run(solver, 7);
            let b = run(solver, 7);
            let c = run(solver, 8);
            assert!(a.iter().all(|v| v.is_finite()), "non-finite output");
            assert_eq!(a, b, "same seed must reproduce");
            assert_ne!(a, c, "different seed must differ");
        }
    }

    /// Both SDE solvers must inject NO noise on the terminal step (`σ_next == 0`): a single-step
    /// schedule `[σ, 0]` lands EXACTLY on the denoised estimate, seed-independently (the invariant the
    /// story pins — a stochastic solver must degrade to a plain denoise at the clean node).
    #[test]
    fn sde_solvers_add_no_noise_on_terminal_step() {
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = [0.5_f32, 0.0];
        let x_init = vec![0.2_f32, -0.6, 1.1];
        let v = vec![0.4_f32, 0.4, -0.2];
        // Flow denoise: x0 at σ=0.5 = x − 0.5·v.
        let want: Vec<f32> = x_init
            .iter()
            .zip(&v)
            .map(|(&xi, &vi)| xi - 0.5 * vi)
            .collect();
        for solver in [
            &ErSde::default() as &dyn Sampler<CpuLatentOps>,
            &Dpmpp2mSde::default(),
        ] {
            let run = |seed: u64| {
                let mut dn =
                    |xx: &Vec<f32>, s: f32| denoise(&ops, &ms, xx, s, |_xin, _t| Ok(v.clone()));
                solver
                    .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, seed)
                    .unwrap()
            };
            let a = run(1);
            let b = run(999);
            assert_eq!(
                a, b,
                "terminal step must not inject noise (seed-independent)"
            );
            assert_close(&a, &want, 1e-6, "terminal step lands on x0");
        }
    }

    /// er_sde reproduces ComfyUI's `sample_er_sde` step-by-step over a 6-step VE schedule (deterministic,
    /// `s_noise=0`) — reaching Stage-3 (`i>=2`) so the 200-point Riemann integrals and the Stage-2/3
    /// finite-difference corrections are all exercised against the INDEPENDENT float64 golden, not a
    /// re-transcription of this Rust. Catches a sign/coefficient error anywhere in the higher-order path.
    #[test]
    fn er_sde_matches_python_golden_trajectory() {
        let g = load_golden();
        let sigmas = json_vec(&g["sigmas"]);
        let x_init = json_vec(&g["x_init"]);
        let want = json_rows(&g["er_sde"]["trajectory"]);
        let solver = ErSde {
            s_noise: 0.0,
            max_stage: 3,
        };
        let got = run_recorded_trajectory(&solver, &x_init, &sigmas);
        assert_eq!(got.len(), want.len(), "er_sde golden trajectory length");
        assert_eq!(
            got.len(),
            7,
            "6 steps + trailing terminal => 7 latent snapshots"
        );
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_close(a, b, GOLDEN_TOL, &format!("er_sde golden step {k}"));
        }
    }

    /// dpmpp_2m_sde reproduces ComfyUI's `sample_dpmpp_2m_sde` (`solver_type='midpoint'`, `η=1`)
    /// step-by-step over the same schedule (deterministic, `s_noise=0`) — exercising the midpoint
    /// 2nd-order correction against the INDEPENDENT float64 golden.
    #[test]
    fn dpmpp_2m_sde_matches_python_golden_trajectory() {
        let g = load_golden();
        let sigmas = json_vec(&g["sigmas"]);
        let x_init = json_vec(&g["x_init"]);
        let want = json_rows(&g["dpmpp_2m_sde"]["trajectory"]);
        let solver = Dpmpp2mSde {
            eta: 1.0,
            s_noise: 0.0,
        };
        let got = run_recorded_trajectory(&solver, &x_init, &sigmas);
        assert_eq!(
            got.len(),
            want.len(),
            "dpmpp_2m_sde golden trajectory length"
        );
        assert_eq!(
            got.len(),
            7,
            "6 steps + trailing terminal => 7 latent snapshots"
        );
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            assert_close(a, b, GOLDEN_TOL, &format!("dpmpp_2m_sde golden step {k}"));
        }
    }

    /// er_sde's first step (`i==0`, Stage-1) pinned against the INDEPENDENT golden value (`s_noise=0`),
    /// then the noise term proven wired by its EXACT linearity in `s_noise` — the noise vector is drawn
    /// on the (s_noise-independent) deterministic `x_next`, so `out(s_noise) − det = s_noise·(coeff·ε)`,
    /// i.e. doubling `s_noise` must exactly double the deviation. No hand-transcription of the coeff.
    #[test]
    fn er_sde_first_step_matches_python_golden_and_scales_noise() {
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let g = load_golden();
        let sigmas = json_vec(&g["sigmas"]);
        let x_init = json_vec(&g["x_init"]);
        let want_x1 = json_rows(&g["er_sde"]["trajectory"])[1].clone();
        let two = [sigmas[0], sigmas[1]];

        let run = |s_noise: f32| {
            let mut dn = |xx: &Vec<f32>, s: f32| Ok(toy_denoised(xx, s));
            ErSde {
                s_noise,
                max_stage: 3,
            }
            .sample(&ops, &ms, &mut dn, x_init.clone(), &two, 3)
            .unwrap()
        };
        // Deterministic first step == the independent golden (non-tautological value check at i=0).
        let det = run(0.0);
        assert_close(&det, &want_x1, GOLDEN_TOL, "er_sde first step golden");
        // Noise term is present and scales linearly with s_noise.
        let o1 = run(1.0);
        let o2 = run(2.0);
        assert_ne!(o1, det, "er_sde must inject noise when s_noise>0");
        let d1: Vec<f32> = o1.iter().zip(&det).map(|(&a, &b)| a - b).collect();
        let d2: Vec<f32> = o2.iter().zip(&det).map(|(&a, &b)| a - b).collect();
        let twice: Vec<f32> = d1.iter().map(|&v| 2.0 * v).collect();
        assert_close(&d2, &twice, 1e-6, "er_sde noise term linear in s_noise");
    }

    /// Regression test (`SW-7051`, PR #1577 Finding 4809507843): ER-SDE `Continue + Carry` across
    /// pass boundaries must match the unbroken whole-schedule trajectory at Stage 3, including at
    /// local step `i == 1` of the continued pass where `s_prev2` must read `prev_sigmas[1]`
    /// (two evaluations back) rather than `prev_sigmas[0]`.
    #[test]
    fn er_sde_carried_passes_match_whole_schedule_at_stage_3() {
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let g = load_golden();
        let sigmas = json_vec(&g["sigmas"]);
        let x_init = json_vec(&g["x_init"]);
        let solver = ErSde {
            s_noise: 0.0,
            max_stage: 3,
        };

        let mut whole_dn = |xx: &Vec<f32>, s: f32| Ok(toy_denoised(xx, s));
        let whole_out = solver
            .sample(&ops, &ms, &mut whole_dn, x_init.clone(), &sigmas, 0)
            .unwrap();

        let total_steps = sigmas.len() - 1;
        for split in [1usize, 2, 3] {
            let pass0_sigmas = sigmas[..=split].to_vec();
            let pass1_sigmas = sigmas[split..].to_vec();
            assert!(
                pass1_sigmas.len() >= 3,
                "split {split} must leave >= 2 steps in pass 1 so local i == 1 executes Stage 3"
            );

            let mut state = SolverRunState::new(Solver::ErSde, &pass0_sigmas);
            let mut dn = |xx: &Vec<f32>, s: f32| Ok(toy_denoised(xx, s));
            let mid = solver
                .sample_span(
                    &ops,
                    &ms,
                    &mut dn,
                    x_init.clone(),
                    &pass0_sigmas,
                    0,
                    0..split,
                    &mut state,
                )
                .unwrap();
            state
                .rebind_for_continued_pass(pass1_sigmas.clone(), 0, 0)
                .unwrap();
            let carried_out = solver
                .sample_span(
                    &ops,
                    &ms,
                    &mut dn,
                    mid,
                    &pass1_sigmas,
                    0,
                    0..(total_steps - split),
                    &mut state,
                )
                .unwrap();
            assert_close(
                &carried_out,
                &whole_out,
                1e-6,
                &format!("er_sde carried pass split={split} vs whole schedule"),
            );
        }
    }

    /// dpmpp_2m_sde's first step (`i==0`, no history) pinned against the INDEPENDENT golden value
    /// (`η=1`, `s_noise=0`), then the SDE noise term proven wired by its exact linearity in `s_noise`.
    #[test]
    fn dpmpp_2m_sde_first_step_matches_python_golden_and_scales_noise() {
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let g = load_golden();
        let sigmas = json_vec(&g["sigmas"]);
        let x_init = json_vec(&g["x_init"]);
        let want_x1 = json_rows(&g["dpmpp_2m_sde"]["trajectory"])[1].clone();
        let two = [sigmas[0], sigmas[1]];

        let run = |s_noise: f32| {
            let mut dn = |xx: &Vec<f32>, s: f32| Ok(toy_denoised(xx, s));
            Dpmpp2mSde { eta: 1.0, s_noise }
                .sample(&ops, &ms, &mut dn, x_init.clone(), &two, 5)
                .unwrap()
        };
        let det = run(0.0);
        assert_close(&det, &want_x1, GOLDEN_TOL, "dpmpp_2m_sde first step golden");
        let o1 = run(1.0);
        let o2 = run(2.0);
        assert_ne!(o1, det, "dpmpp_2m_sde must inject noise when s_noise>0");
        let d1: Vec<f32> = o1.iter().zip(&det).map(|(&a, &b)| a - b).collect();
        let d2: Vec<f32> = o2.iter().zip(&det).map(|(&a, &b)| a - b).collect();
        let twice: Vec<f32> = d1.iter().map(|&v| 2.0 * v).collect();
        assert_close(
            &d2,
            &twice,
            1e-6,
            "dpmpp_2m_sde noise term linear in s_noise",
        );
    }

    #[test]
    fn ddim_equals_euler_on_flow() {
        // In VE-sigma space DDIM(η=0) coincides with Euler — verify on a non-trivial velocity field.
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = flow_sigmas(8);
        let x_init = vec![0.4_f32, -0.7, 1.3];
        let mut model = |xx: &Vec<f32>, _t: f32| -> Result<Vec<f32>> {
            Ok(xx.iter().map(|&v| 0.3 * v + 0.1).collect())
        };
        let mut dn_e = |xx: &Vec<f32>, s: f32| denoise(&ops, &ms, xx, s, &mut model);
        let euler = Euler
            .sample(&ops, &ms, &mut dn_e, x_init.clone(), &sigmas, 0)
            .unwrap();
        let mut dn_d = |xx: &Vec<f32>, s: f32| denoise(&ops, &ms, xx, s, &mut model);
        let ddim = Ddim
            .sample(&ops, &ms, &mut dn_d, x_init.clone(), &sigmas, 0)
            .unwrap();
        assert_close(&euler, &ddim, 1e-5, "ddim_vs_euler");
    }

    #[test]
    fn second_order_solvers_track_euler_on_smooth_field() {
        // dpmpp_2m / uni_pc / heun should produce sane (finite, close-to-Euler) trajectories on a
        // smooth field — not identical (they're higher order) but in the same neighbourhood.
        let ops = CpuLatentOps;
        let ms = FlowModelSampling::new(TimestepConvention::Sigma);
        let sigmas = flow_sigmas(16);
        let x_init = vec![0.4_f32, -0.7, 1.3, 0.2, -0.9];
        let model = |xx: &Vec<f32>, t: f32| -> Vec<f32> {
            xx.iter().map(|&v| 0.25 * v + 0.1 * (t).sin()).collect()
        };
        let mut dn_e =
            |xx: &Vec<f32>, s: f32| denoise(&ops, &ms, xx, s, |xin, t| Ok(model(xin, t)));
        let euler = Euler
            .sample(&ops, &ms, &mut dn_e, x_init.clone(), &sigmas, 0)
            .unwrap();
        for solver in [&Heun as &dyn Sampler<CpuLatentOps>, &Dpmpp2m, &UniPc] {
            let mut dn =
                |xx: &Vec<f32>, s: f32| denoise(&ops, &ms, xx, s, |xin, t| Ok(model(xin, t)));
            let out = solver
                .sample(&ops, &ms, &mut dn, x_init.clone(), &sigmas, 0)
                .unwrap();
            assert!(out.iter().all(|v| v.is_finite()));
            assert_close(&out, &euler, 0.5, "2nd-order near euler");
        }
    }

    #[test]
    fn registry_round_trips_and_boxes_all() {
        for s in Solver::ALL {
            assert_eq!(Solver::from_name(s.name()), Some(s));
            let _boxed: Box<dyn Sampler<CpuLatentOps>> = s.boxed();
        }
        assert_eq!(
            Solver::ALL.len(),
            10,
            "curated solver set is 10 (added er_sde + dpmpp_2m_sde)"
        );
        assert!(sampler_by_name::<CpuLatentOps>("euler").is_some());
        assert!(sampler_by_name::<CpuLatentOps>("er_sde").is_some());
        assert!(sampler_by_name::<CpuLatentOps>("dpmpp_2m_sde").is_some());
        assert!(sampler_by_name::<CpuLatentOps>("nope").is_none());
        assert!(Solver::Lcm.is_stochastic());
        assert!(!Solver::Heun.is_stochastic());
        // Both new SDE solvers draw fresh per-step noise -> stochastic.
        assert!(Solver::ErSde.is_stochastic());
        assert!(Solver::Dpmpp2mSde.is_stochastic());
        // dpmpp_2m_sde must NOT be confused with the distinct dpmpp_sde solver.
        assert_ne!(Solver::Dpmpp2mSde, Solver::DpmppSde);
    }
}
