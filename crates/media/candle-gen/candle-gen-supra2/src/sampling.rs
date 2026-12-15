//! Candle uniform-Euler sampling facade delegating to the shared [`gen_model_supra2::sampling`]
//! driver graph (`SGA Pilot A`, `SW-7023`).

use candle_gen::candle_core::Tensor;
use candle_gen::driver::{DriverRunState, DriverSupport, FamilyDriver, SliceInput, StepHooks};
use candle_gen::gen_core::{self, CancelFlag, Progress};
use candle_gen::{CandleError as Error, Result};
use gen_model_supra2::sampling as shared;
use gen_model_supra2::Supra2DriverMeta;

use crate::dit::{Supra2Nag, SupraDit};
use candle_gen::backend::CandleLayerBackend;

/// A batch of text conditioning: context `[B, M, ctx_dim]` and its additive mask `[B, 1, 1, M]`.
pub type ContextBatch<'a> = gen_model_supra2::ContextBatch<'a, Tensor>;

const CANDLE_META: Supra2DriverMeta = Supra2DriverMeta {
    driver_id: "candle_supra2_euler",
    renoise_from_clean:
        "native Candle Supra2 Euler driver does not re-noise from clean boundary estimates",
    geometry_change:
        "native Candle Supra2 Euler driver runs at fixed 256x256 geometry and refuses geometry changes",
    read_only_boundary_estimate:
        "native Candle Supra2 Euler driver does not expose read-only boundary clean estimates",
};

/// Repeat one prompt's `[1, M, D]` context and 0/1 mask `n` times (upstream's
/// `[prompt] * n` / `.expand(n, …)`), returning the context and its additive mask (on the
/// context's device).
pub fn broadcast(context: &Tensor, mask01: &[f32], n: usize) -> Result<(Tensor, Tensor)> {
    shared::broadcast(&CandleLayerBackend, context, mask01, n)
}

/// Forward evaluation seam for Candle Supra2 uniform-Euler flow denoising (`SW-6970`, `PIPE-7`).
pub trait Supra2VelocityForward {
    /// Predict the conditional velocity and optional unconditional velocity `[B, C, S, S]` at flow
    /// time `t` and 0-based `step_index`. When `Some(vu)` is returned, [`Supra2EulerDriver`]
    /// combines `(vc, vu)` through shared [`gen_core::guidance::cfg`] (`PIPE-8`).
    fn predict_velocity(
        &self,
        z: &Tensor,
        t: f32,
        step_index: usize,
    ) -> Result<(Tensor, Option<Tensor>)>;
}

struct ForwardBridge<F>(F);

impl<F: Supra2VelocityForward> gen_model_supra2::Supra2VelocityForward<Tensor>
    for ForwardBridge<F>
{
    type Error = Error;

    fn predict_velocity(
        &self,
        z: &Tensor,
        t: f32,
        step_index: usize,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.0.predict_velocity(z, t, step_index)
    }
}

struct CandleDitForward<'a> {
    dit: &'a SupraDit,
    cond: ContextBatch<'a>,
    uncond: Option<ContextBatch<'a>>,
    nag: Option<&'a Supra2Nag>,
}

impl gen_model_supra2::Supra2VelocityForward<Tensor> for CandleDitForward<'_> {
    type Error = Error;

    fn predict_velocity(
        &self,
        z: &Tensor,
        t: f32,
        _step_index: usize,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let n = z.dim(0)?;
        match self.uncond {
            Some(u) => {
                let z2 = Tensor::cat(&[z, z], 0)?;
                let tf = self.dit.timestep_features(&vec![t; 2 * n])?;
                let ctx = Tensor::cat(&[self.cond.context, u.context], 0)?;
                let mask = Tensor::cat(&[self.cond.mask, u.mask], 0)?;
                let both = self.dit.forward(&z2, &tf, &ctx, &mask)?;
                let vc = both.narrow(0, 0, n)?;
                let vu = both.narrow(0, n, n)?;
                Ok((vc, Some(vu)))
            }
            None => {
                let tf = self.dit.timestep_features(&vec![t; n])?;
                Ok((
                    self.dit
                        .forward_nag(z, &tf, self.cond.context, self.cond.mask, self.nag)?,
                    None,
                ))
            }
        }
    }
}

/// One velocity evaluation, upstream's loop body: with `uncond`, the conditional and unconditional
/// halves run as one `2B` batch and mix via [`gen_core::guidance::cfg`] (`v_u + g·(v_c − v_u)`);
/// without, a plain conditional pass.
pub fn velocity(
    dit: &SupraDit,
    z: &Tensor,
    t: f32,
    cond: ContextBatch<'_>,
    uncond: Option<ContextBatch<'_>>,
    guidance: f32,
) -> Result<Tensor> {
    let fwd = CandleDitForward {
        dit,
        cond,
        uncond,
        nag: None,
    };
    let (vc, vu) = gen_model_supra2::Supra2VelocityForward::predict_velocity(&fwd, z, t, 0)?;
    match vu {
        Some(vu) => Ok((&vu + &((&vc - &vu)? * f64::from(guidance))?)?),
        None => Ok(vc),
    }
}

/// Typed [`FamilyDriver`] for Candle Supra2-IMG uniform-Euler rectified-flow denoising (`SW-6970`,
/// `PIPE-7`, `PIPE-8`).
pub struct Supra2EulerDriver<F: Supra2VelocityForward>(
    gen_model_supra2::Supra2EulerDriver<CandleLayerBackend, ForwardBridge<F>>,
);

impl<F: Supra2VelocityForward> Supra2EulerDriver<F> {
    pub fn new(steps: u32, guidance: f32, forward: F) -> Result<Self> {
        gen_model_supra2::Supra2EulerDriver::new(
            CandleLayerBackend,
            CANDLE_META,
            steps,
            guidance,
            ForwardBridge(forward),
        )
        .map(Self)
    }

    /// Number of uniform Euler steps in this schedule.
    pub fn num_steps(&self) -> usize {
        self.0.num_steps()
    }

    /// The uniform flow timesteps (`0, 1/steps, ..., (steps-1)/steps`).
    pub fn timesteps(&self) -> &[f32] {
        self.0.timesteps()
    }

    /// The uniform step size `1 / steps`.
    pub fn dt(&self) -> f32 {
        self.0.dt()
    }
}

impl<F: Supra2VelocityForward> FamilyDriver<Tensor> for Supra2EulerDriver<F> {
    fn support(&self) -> &DriverSupport {
        self.0.support()
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Tensor>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Tensor>,
    ) -> gen_core::Result<gen_core::BoundaryState<Tensor>> {
        self.0.run_slice(input, state, hooks)
    }
}

/// Integrate `z0` over `steps` uniform Euler steps (`z += dt · v`) via [`Supra2EulerDriver`].
/// CFG runs iff `uncond` is supplied — callers pass it exactly when
/// [`cfg_enabled`](gen_core_checkpoint::supra2::cfg_enabled) holds for `guidance`. Checks
/// `cancel` before every step and reports 1-based step progress.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    dit: &SupraDit,
    z0: Tensor,
    steps: u32,
    guidance: f32,
    cond: ContextBatch<'_>,
    uncond: Option<ContextBatch<'_>>,
    cancel: &CancelFlag,
    progress: &mut dyn FnMut(Progress),
) -> Result<Tensor> {
    denoise_nag(
        dit, z0, steps, guidance, cond, uncond, None, cancel, progress,
    )
}

/// [`denoise`] with the NAG negative text bound on the DiT text cross-attention. NAG replaces
/// classifier-free guidance, so it refuses an unconditional branch.
#[allow(clippy::too_many_arguments)]
pub fn denoise_nag(
    dit: &SupraDit,
    z0: Tensor,
    steps: u32,
    guidance: f32,
    cond: ContextBatch<'_>,
    uncond: Option<ContextBatch<'_>>,
    nag: Option<&Supra2Nag>,
    cancel: &CancelFlag,
    progress: &mut dyn FnMut(Progress),
) -> Result<Tensor> {
    if nag.is_some() && uncond.is_some() {
        return Err(Error::Unsupported(
            "supra2: NAG requires CFG off (guidance 1.0)".into(),
        ));
    }
    let dt = gen_core_checkpoint::supra2::euler_dt(steps) as f64;
    let timesteps = gen_core_checkpoint::supra2::euler_timesteps(steps);
    candle_gen::execution::runtime(z0.device(), z0.dtype());
    candle_gen::execution::schedule("supra2-euler", &timesteps, "flow-velocity");
    candle_gen::execution::policy(
        "supra2_guidance",
        serde_json::json!({"guidance_bits":guidance.to_bits(),"cfg":uncond.is_some(),"dt_bits":dt.to_bits()}),
    );
    shared::denoise_with_forward(
        CandleLayerBackend,
        dit.device(),
        CANDLE_META,
        z0,
        steps,
        guidance,
        CandleDitForward {
            dit,
            cond,
            uncond,
            nag,
        },
        cancel,
        progress,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;
    use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};
    use candle_gen::driver::{run_candle_driver_slices, SliceSpec};
    use gen_core_checkpoint::supra2::{euler_dt, euler_timesteps};

    struct MockSupra2Forward {
        with_uncond: bool,
    }

    impl Supra2VelocityForward for MockSupra2Forward {
        fn predict_velocity(
            &self,
            z: &Tensor,
            t: f32,
            step_index: usize,
        ) -> Result<(Tensor, Option<Tensor>)> {
            let scale_c = (0.2 + 0.1 * t + 0.01 * (step_index as f32)) as f64;
            let vc = z.affine(scale_c, 0.15)?;
            if !self.with_uncond {
                return Ok((vc, None));
            }
            let scale_u = (-0.05 + 0.04 * t - 0.005 * (step_index as f32)) as f64;
            let vu = z.affine(scale_u, -0.05)?;
            Ok((vc, Some(vu)))
        }
    }

    fn tensors_bit_equal(a: &Tensor, b: &Tensor) -> bool {
        let va = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let vb = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        va.len() == vb.len() && va.iter().zip(vb).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn supra2_euler_driver_cfg_passes_tier0_conformance() {
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 6,
            split_at: 3,
            seed: 13,
            base_geometry: (256, 256),
            alt_geometry: (512, 512),
            make_driver: || {
                Box::new(
                    Supra2EulerDriver::new(6, 3.0, MockSupra2Forward { with_uncond: true })
                        .unwrap(),
                )
            },
            make_initial: || {
                Tensor::from_vec(vec![0.25f32, -0.5, 0.75, -1.0], (1, 1, 2, 2), &Device::Cpu)
                    .unwrap()
            },
            latents_equal: tensors_bit_equal,
        })
        .expect("Candle Supra2 CFG driver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_carry_refusal_or_support);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_boundary_estimate_readonly_or_refusal);
        assert!(report.verified_renoise_and_resample_guards);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn supra2_euler_driver_unguided_passes_tier0_conformance() {
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 29,
            base_geometry: (256, 256),
            alt_geometry: (512, 512),
            make_driver: || {
                Box::new(
                    Supra2EulerDriver::new(4, 1.0, MockSupra2Forward { with_uncond: false })
                        .unwrap(),
                )
            },
            make_initial: || {
                Tensor::from_vec(vec![-0.4f32, 0.6, 0.1, -0.8], (1, 1, 2, 2), &Device::Cpu).unwrap()
            },
            latents_equal: tensors_bit_equal,
        })
        .expect("Candle Supra2 unguided driver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn supra2_euler_driver_preserves_euler_cfg_and_zero_step_refusal_bit_exact() {
        assert!(matches!(
            Supra2EulerDriver::new(0, 3.0, MockSupra2Forward { with_uncond: true }),
            Err(Error::Unsupported(_))
        ));

        let steps = 5u32;
        let guidance = 3.5f32;
        let z0 =
            Tensor::from_vec(vec![0.5f32, -0.25, 0.75, -1.25], (1, 1, 2, 2), &Device::Cpu).unwrap();
        let mock = MockSupra2Forward { with_uncond: true };

        let dt = euler_dt(steps) as f64;
        let mut expected = z0.clone();
        for (i, t) in euler_timesteps(steps).into_iter().enumerate() {
            let (vc, vu) = mock.predict_velocity(&expected, t, i).unwrap();
            let vu = vu.unwrap();
            let v = (&vu + ((vc - &vu).unwrap() * guidance as f64).unwrap()).unwrap();
            expected = (&expected + (v * dt).unwrap()).unwrap();
        }

        let driver =
            Supra2EulerDriver::new(steps, guidance, MockSupra2Forward { with_uncond: true })
                .unwrap();
        let cancel = CancelFlag::new();
        let mut state = DriverRunState::new();
        let mut on_progress = |_p: Progress| {};
        let mut hooks = StepHooks::new(&mut on_progress);
        let out = run_candle_driver_slices(
            &driver,
            [SliceSpec::full(steps as usize)],
            gen_core::BoundaryState::XSigma(z0),
            steps as usize,
            0,
            &cancel,
            None,
            &mut state,
            &mut hooks,
            |_, out, _| Ok(out),
        )
        .unwrap();
        let got = match out {
            gen_core::BoundaryState::XSigma(x) => x,
            _ => panic!("expected XSigma"),
        };
        assert!(
            tensors_bit_equal(&got, &expected),
            "Candle Supra2 driver must be bit-identical to pre-migration Euler+CFG loop"
        );
    }
}
