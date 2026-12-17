//! MLX uniform-Euler sampling facade delegating to the shared [`gen_model_supra2::sampling`]
//! driver graph (`SGA Pilot A`, `SW-7023`).

use gen_model_supra2::sampling as shared;
use gen_model_supra2::Supra2DriverMeta;
use mlx_gen::driver::{DriverRunState, DriverSupport, FamilyDriver, SliceInput, StepHooks};
use mlx_gen::gen_core;
use mlx_gen::{CancelFlag, Progress, Result};
use mlx_rs::Array;

use crate::dit::{Supra2Nag, SupraDit};
use mlx_gen::backend::MlxLayerBackend;

/// A batch of text conditioning: context `[B, M, ctx_dim]` and its additive mask `[B, 1, 1, M]`.
pub type ContextBatch<'a> = gen_model_supra2::ContextBatch<'a, Array>;

const MLX_META: Supra2DriverMeta = Supra2DriverMeta {
    driver_id: "mlx_supra2_euler",
    renoise_from_clean:
        "native MLX Supra2 Euler driver does not re-noise from clean boundary estimates",
    geometry_change:
        "native MLX Supra2 Euler driver runs at fixed 256x256 geometry and refuses geometry changes",
    read_only_boundary_estimate:
        "native MLX Supra2 Euler driver does not expose read-only boundary clean estimates",
};

/// Repeat one prompt's `[1, M, D]` context and 0/1 mask `n` times (upstream's
/// `[prompt] * n` / `.expand(n, …)`), returning the context and its additive mask.
pub fn broadcast(context: &Array, mask01: &[f32], n: usize) -> Result<(Array, Array)> {
    shared::broadcast(&MlxLayerBackend, context, mask01, n)
}

/// Forward evaluation seam for MLX Supra2 uniform-Euler flow denoising (`SW-6970`, `PIPE-7`).
pub trait Supra2VelocityForward {
    /// Predict the conditional velocity and optional unconditional velocity `[B, C, S, S]` at flow
    /// time `t` and 0-based `step_index`. When `Some(vu)` is returned, [`Supra2EulerDriver`]
    /// combines `(vc, vu)` through shared [`gen_core::guidance::cfg`] (`PIPE-8`).
    fn predict_velocity(
        &self,
        z: &Array,
        t: f32,
        step_index: usize,
    ) -> Result<(Array, Option<Array>)>;
}

struct ForwardBridge<F>(F);

impl<F: Supra2VelocityForward> gen_model_supra2::Supra2VelocityForward<Array> for ForwardBridge<F> {
    type Error = mlx_gen::Error;

    fn predict_velocity(
        &self,
        z: &Array,
        t: f32,
        step_index: usize,
    ) -> Result<(Array, Option<Array>)> {
        self.0.predict_velocity(z, t, step_index)
    }
}

struct DitVelocityForward<'a> {
    dit: &'a SupraDit,
    cond: ContextBatch<'a>,
    uncond: Option<ContextBatch<'a>>,
    nag: Option<&'a Supra2Nag>,
}

impl gen_model_supra2::Supra2VelocityForward<Array> for DitVelocityForward<'_> {
    type Error = mlx_gen::Error;

    fn predict_velocity(
        &self,
        z: &Array,
        t: f32,
        _step_index: usize,
    ) -> Result<(Array, Option<Array>)> {
        let batch = z.shape()[0] as usize;
        match self.uncond {
            None => {
                let t_feat = self.dit.timestep_features(&vec![t; batch]);
                let v = self.dit.forward_nag(
                    z,
                    &t_feat,
                    self.cond.context,
                    self.cond.mask,
                    self.nag,
                )?;
                Ok((v, None))
            }
            Some(uncond) => {
                let t_feat = self.dit.timestep_features(&vec![t; 2 * batch]);
                let z2 = mlx_rs::ops::concatenate_axis(&[z, z], 0)?;
                let ctx2 = mlx_rs::ops::concatenate_axis(&[self.cond.context, uncond.context], 0)?;
                let mask2 = mlx_rs::ops::concatenate_axis(&[self.cond.mask, uncond.mask], 0)?;
                let v = self.dit.forward(&z2, &t_feat, &ctx2, &mask2)?;
                let mut parts = v.split_axis(&[batch as i32], 0)?;
                let v_uncond = parts.pop().ok_or_else(|| {
                    mlx_gen::Error::Msg("supra2: CFG split missing unconditional half".into())
                })?;
                let v_cond = parts.pop().ok_or_else(|| {
                    mlx_gen::Error::Msg("supra2: CFG split missing conditional half".into())
                })?;
                Ok((v_cond, Some(v_uncond)))
            }
        }
    }
}

/// One velocity evaluation, upstream's loop body: with `uncond`, the conditional and unconditional
/// halves run as one `2B` batch and mix via [`gen_core::guidance::cfg`] (`v_u + g·(v_c − v_u)`);
/// without, a plain conditional pass.
pub fn velocity(
    dit: &SupraDit,
    z: &Array,
    t: f32,
    cond: ContextBatch<'_>,
    uncond: Option<ContextBatch<'_>>,
    guidance: f32,
) -> Result<Array> {
    let fwd = DitVelocityForward {
        dit,
        cond,
        uncond,
        nag: None,
    };
    let (v_cond, v_uncond) = <DitVelocityForward<'_> as gen_model_supra2::Supra2VelocityForward<
        Array,
    >>::predict_velocity(&fwd, z, t, 0)?;
    match v_uncond {
        None => Ok(v_cond),
        Some(vu) => {
            let diff = mlx_rs::ops::subtract(&v_cond, &vu)?;
            let scaled = mlx_rs::ops::multiply(&diff, Array::from_f32(guidance))?;
            Ok(mlx_rs::ops::add(&vu, &scaled)?)
        }
    }
}

/// Typed [`FamilyDriver`] for MLX Supra2-IMG uniform-Euler rectified-flow denoising (`SW-6970`,
/// `PIPE-7`, `PIPE-8`).
pub struct Supra2EulerDriver<F: Supra2VelocityForward>(
    gen_model_supra2::Supra2EulerDriver<MlxLayerBackend, ForwardBridge<F>>,
);

impl<F: Supra2VelocityForward> Supra2EulerDriver<F> {
    pub fn new(steps: u32, guidance: f32, forward: F) -> Result<Self> {
        gen_model_supra2::Supra2EulerDriver::new(
            MlxLayerBackend,
            MLX_META,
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
}

impl<F: Supra2VelocityForward> FamilyDriver<Array> for Supra2EulerDriver<F> {
    fn support(&self) -> &DriverSupport {
        self.0.support()
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Array>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Array>,
    ) -> gen_core::Result<gen_core::BoundaryState<Array>> {
        self.0.run_slice(input, state, hooks)
    }
}

/// Integrate `z0` over `steps` uniform Euler steps (`z += dt · v`) via [`Supra2EulerDriver`].
/// CFG runs iff `uncond` is supplied — callers pass it exactly when
/// [`cfg_enabled`](gen_core_checkpoint::supra2::cfg_enabled) holds for `guidance`. Checks `cancel`
/// before every step and reports 1-based step progress.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    dit: &SupraDit,
    z0: Array,
    steps: u32,
    guidance: f32,
    cond: ContextBatch<'_>,
    uncond: Option<ContextBatch<'_>>,
    cancel: &CancelFlag,
    progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_nag(
        dit, z0, steps, guidance, cond, uncond, None, cancel, progress,
    )
}

/// [`denoise`] with the NAG negative text bound on the DiT text cross-attention. NAG replaces
/// classifier-free guidance, so it refuses an unconditional branch.
#[allow(clippy::too_many_arguments)]
pub fn denoise_nag(
    dit: &SupraDit,
    z0: Array,
    steps: u32,
    guidance: f32,
    cond: ContextBatch<'_>,
    uncond: Option<ContextBatch<'_>>,
    nag: Option<&Supra2Nag>,
    cancel: &CancelFlag,
    progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    if nag.is_some() && uncond.is_some() {
        return Err(mlx_gen::Error::Unsupported(
            "supra2: NAG requires CFG off (guidance 1.0)".into(),
        ));
    }
    shared::denoise_with_forward(
        MlxLayerBackend,
        &(),
        MLX_META,
        z0,
        steps,
        guidance,
        DitVelocityForward {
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
    use gen_core_checkpoint::supra2::{euler_dt, euler_timesteps};
    use mlx_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};
    use mlx_gen::driver::{run_mlx_driver_slices, DriverStepInfo, SliceSpec};
    use mlx_gen::Error;
    use mlx_rs::ops::{add, multiply, subtract};
    use mlx_rs::transforms::eval;

    struct MockSupra2Forward {
        with_uncond: bool,
    }

    impl Supra2VelocityForward for MockSupra2Forward {
        fn predict_velocity(
            &self,
            z: &Array,
            t: f32,
            step_index: usize,
        ) -> Result<(Array, Option<Array>)> {
            let scale_c = Array::from_f32(0.2 + 0.1 * t + 0.01 * (step_index as f32));
            let vc = add(multiply(z, &scale_c)?, Array::from_f32(0.15))?;
            if !self.with_uncond {
                return Ok((vc, None));
            }
            let scale_u = Array::from_f32(-0.05 + 0.04 * t - 0.005 * (step_index as f32));
            let vu = add(multiply(z, &scale_u)?, Array::from_f32(-0.05))?;
            Ok((vc, Some(vu)))
        }
    }

    fn arrays_bit_equal(a: &Array, b: &Array) -> bool {
        let a = mlx_gen::array::contiguous(a).unwrap();
        let b = mlx_gen::array::contiguous(b).unwrap();
        eval([&a, &b]).unwrap();
        let sa = a.as_slice::<f32>();
        let sb = b.as_slice::<f32>();
        sa.len() == sb.len() && sa.iter().zip(sb).all(|(x, y)| x.to_bits() == y.to_bits())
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
            make_initial: || Array::from_slice(&[0.25f32, -0.5, 0.75, -1.0], &[1, 1, 2, 2]),
            latents_equal: arrays_bit_equal,
        })
        .expect("MLX Supra2 CFG driver must pass Tier 0 conformance");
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
            make_initial: || Array::from_slice(&[-0.4f32, 0.6, 0.1, -0.8], &[1, 1, 2, 2]),
            latents_equal: arrays_bit_equal,
        })
        .expect("MLX Supra2 unguided driver must pass Tier 0 conformance");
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
        let z0 = Array::from_slice(&[0.5f32, -0.25, 0.75, -1.25], &[1, 1, 2, 2]);
        let mock = MockSupra2Forward { with_uncond: true };

        let dt = Array::from_f32(euler_dt(steps));
        let g = Array::from_f32(guidance);
        let mut expected = z0.clone();
        for (i, t) in euler_timesteps(steps).into_iter().enumerate() {
            let (vc, vu) = mock.predict_velocity(&expected, t, i).unwrap();
            let vu = vu.unwrap();
            let v = add(&vu, multiply(&g, subtract(&vc, &vu).unwrap()).unwrap()).unwrap();
            expected = add(&expected, multiply(&dt, &v).unwrap()).unwrap();
            eval([&expected]).unwrap();
        }

        let driver =
            Supra2EulerDriver::new(steps, guidance, MockSupra2Forward { with_uncond: true })
                .unwrap();
        let cancel = CancelFlag::new();
        let mut state = DriverRunState::new();
        let mut mat_count = 0usize;
        let mut on_progress = |_p: Progress| {};
        let mut on_materialize = |_info: &DriverStepInfo, latent: &Array| -> gen_core::Result<()> {
            mat_count += 1;
            eval([latent]).unwrap();
            Ok(())
        };
        let mut hooks = StepHooks::new(&mut on_progress);
        hooks.on_materialize = Some(&mut on_materialize);
        let out = run_mlx_driver_slices(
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
        assert_eq!(mat_count, steps as usize);
        assert!(
            arrays_bit_equal(&got, &expected),
            "MLX Supra2 driver must be bit-identical to pre-migration Euler+CFG loop"
        );
    }
}
