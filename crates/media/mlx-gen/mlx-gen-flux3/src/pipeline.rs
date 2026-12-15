//! `Pipeline.generate` MLX facade delegating the flow-map / CFG Euler denoising graphs to
//! [`gen_model_flux3::pipeline`] (`SGA Pilot B`, `SW-7024`).

use gen_core_flux3::GenerationParams;
pub(crate) use gen_model_flux3::flux3_driver_support;
use gen_model_flux3::pipeline as shared;
use gen_model_flux3::{ReferenceTokens, TextTokens};
use mlx_gen::backend::from_mlx_dtype;
use mlx_gen::driver::{DriverRunState, DriverSupport, FamilyDriver, SliceInput, StepHooks};
use mlx_gen::exec_policy::materialize;
use mlx_gen::{CancelFlag, Error, Image, Result};
use mlx_rs::{random, Array, Dtype};

use crate::autoencoder::Flux3AutoEncoder;
use crate::dit::{Flux3Dit, MlxFlux3Backend};
use crate::references::ReferenceConditioning;
use crate::text_encoder::TextConditioning;

/// `torch.randn((h·w, C), generator=seed).to(bfloat16).float()`: the repo's seeded MLX normal,
/// rounded through bf16 and held as f32.
pub fn noise(seed: u64, h: usize, w: usize, channels: usize) -> Result<Array> {
    let key = random::key(seed)?;
    let shape = [(h * w) as i32, channels as i32];
    Ok(random::normal::<f32>(&shape[..], None, None, Some(&key))?
        .as_dtype(Dtype::Bfloat16)?
        .as_dtype(Dtype::Float32)?)
}

/// `denoise_flow_map(dit, packed, schedule)` for one text-to-image sample.
#[allow(clippy::too_many_arguments)]
pub fn denoise_flow_map(
    dit: &Flux3Dit,
    text: &TextConditioning,
    noise: &Array,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Array> {
    denoise_flow_map_with_references(dit, text, noise, image_ids, schedule, None, cancel, on_step)
}

/// Forward-evaluation seam for [`Flux3FlowMapDriver`] (`SW-6968`, `PIPE-7`).
pub trait Flux3FlowMapForward {
    /// Evaluate the DiT at `(timestep, target_timestep)` with optional PAG perturbation layers.
    fn forward_pag(
        &self,
        x: &Array,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<Array>;
}

impl<F> Flux3FlowMapForward for F
where
    F: Fn(&Array, f32, Option<f32>, Option<&[u32]>) -> Result<Array>,
{
    fn forward_pag(
        &self,
        x: &Array,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<Array> {
        self(x, timestep, target_timestep, pag_layers)
    }
}

struct ForwardBridge<F>(F);

impl<F: Flux3FlowMapForward> shared::Flux3FlowMapForward<Array> for ForwardBridge<F> {
    type Error = Error;

    fn forward_pag(
        &self,
        x: &Array,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<Array> {
        self.0.forward_pag(x, timestep, target_timestep, pag_layers)
    }
}

/// Typed [`FamilyDriver`] for MLX FLUX.3's native flow-map Euler integrator (`SW-6968`, `PIPE-7`).
pub struct Flux3FlowMapDriver<F: Flux3FlowMapForward>(
    shared::Flux3FlowMapDriver<MlxFlux3Backend, ForwardBridge<F>>,
);

impl<F: Flux3FlowMapForward> Flux3FlowMapDriver<F> {
    pub fn new(
        driver_id: &'static str,
        schedule: &[f32],
        compute: Dtype,
        pag: Option<mlx_gen::gen_core::PagResolved>,
        forward: F,
    ) -> Result<Self> {
        shared::Flux3FlowMapDriver::new(
            MlxFlux3Backend::default(),
            driver_id,
            schedule,
            from_mlx_dtype(compute)?,
            pag,
            ForwardBridge(forward),
        )
        .map(Self)
    }

    pub fn total_steps(&self) -> usize {
        self.0.total_steps()
    }
}

impl<F: Flux3FlowMapForward> FamilyDriver<Array> for Flux3FlowMapDriver<F> {
    fn support(&self) -> &DriverSupport {
        self.0.support()
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Array>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Array>,
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::BoundaryState<Array>> {
        self.0.run_slice(input, state, hooks)
    }
}

/// Same frozen integrator with immutable AE conditioning shared by both CFG branches.
#[allow(clippy::too_many_arguments)]
pub fn denoise_flow_map_with_references(
    dit: &Flux3Dit,
    text: &TextConditioning,
    noise: &Array,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    references: Option<&ReferenceConditioning>,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    shared::denoise_flow_map_with_references_pag(
        dit.inner(),
        "flux3_flow_map_mlx",
        TextTokens {
            tokens: &text.tokens,
            ids: &text.ids,
        },
        noise,
        image_ids,
        schedule,
        references.map(|r| ReferenceTokens {
            tokens: &r.tokens,
            ids: &r.ids,
        }),
        None,
        cancel,
        on_step,
    )
}

/// Base Euler CFG with independent unconditional/conditional samples in that order.
#[allow(clippy::too_many_arguments)]
pub fn denoise_cfg(
    dit: &Flux3Dit,
    text: &TextConditioning,
    negative: &TextConditioning,
    noise: &Array,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    guidance: f32,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Array> {
    denoise_cfg_with_references(
        dit, text, negative, noise, image_ids, schedule, guidance, None, cancel, on_step,
    )
}

/// Same frozen integrator with immutable AE conditioning shared by both CFG branches.
#[allow(clippy::too_many_arguments)]
pub fn denoise_cfg_with_references(
    dit: &Flux3Dit,
    text: &TextConditioning,
    negative: &TextConditioning,
    noise: &Array,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    guidance: f32,
    references: Option<&ReferenceConditioning>,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    shared::denoise_base_with_references_pag(
        dit.inner(),
        "flux3_base_cfg_mlx",
        TextTokens {
            tokens: &text.tokens,
            ids: &text.ids,
        },
        Some(TextTokens {
            tokens: &negative.tokens,
            ids: &negative.ids,
        }),
        noise,
        image_ids,
        schedule,
        guidance,
        references.map(|r| ReferenceTokens {
            tokens: &r.tokens,
            ids: &r.ids,
        }),
        None,
        cancel,
        on_step,
    )
}

/// The image ids of a `(h, w)` token grid, scaled for the DiT (`scaled_ids(latent_ids(h, w))`).
pub fn image_ids(h: usize, w: usize, image_rope_scale: f32) -> Vec<[f32; 4]> {
    shared::image_ids(h, w, image_rope_scale)
}

/// The packed tokens of one image: noise from `seed` → [`denoise_flow_map`] over the request's
/// schedule. `on_step(i)` fires per Euler step.
pub fn denoise_one(
    dit: &Flux3Dit,
    text: &TextConditioning,
    params: &GenerationParams,
    seed: u64,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Array> {
    denoise_one_conditioned(dit, text, None, params, seed, cancel, on_step)
}

/// Render tokens with an independently encoded negative caption for CFG.
pub fn denoise_one_conditioned(
    dit: &Flux3Dit,
    text: &TextConditioning,
    negative: Option<&TextConditioning>,
    params: &GenerationParams,
    seed: u64,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Array> {
    denoise_one_with_references(dit, text, negative, None, params, seed, cancel, on_step)
}

/// Generate fresh noise, while reference tokens remain pinned image_cond (not img2img).
#[allow(clippy::too_many_arguments)]
pub fn denoise_one_with_references(
    dit: &Flux3Dit,
    text: &TextConditioning,
    negative: Option<&TextConditioning>,
    references: Option<&ReferenceConditioning>,
    params: &GenerationParams,
    seed: u64,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let (h, w) = params.latent_shape()?;
    let channels = dit.config().image_in_channels;
    let ids = image_ids(h, w, dit.config().image_rope_scale as f32);
    let z = noise(seed, h, w, channels)?;
    let schedule = params.schedule()?;
    let output = shared::denoise_with_references(
        dit.inner(),
        "flux3_flow_map_mlx",
        "flux3_base_cfg_mlx",
        TextTokens {
            tokens: &text.tokens,
            ids: &text.ids,
        },
        negative.map(|n| TextTokens {
            tokens: &n.tokens,
            ids: &n.ids,
        }),
        &z,
        &ids,
        &schedule,
        params.guidance,
        references.map(|r| ReferenceTokens {
            tokens: &r.tokens,
            ids: &r.ids,
        }),
        params.pag.as_ref(),
        params.nag.as_ref(),
        cancel,
        on_step,
    )?;
    mlx_gen::image_execution::sampled_native_with_rng(
        if params.guidance.is_some() {
            "flux3-euler-cfg-v1"
        } else {
            "flux3-flow-map-v1"
        },
        "native-timestep-and-target",
        output.dtype(),
        &schedule,
        seed,
        "mlx-keyed-normal-f32-v1;initial=output-seed;no-step-draws",
    );
    mlx_gen::image_execution::policy_debug("flux3.compute_dtype", &dit.compute_dtype());
    mlx_gen::image_execution::policy_debug("flux3.reference_tokens", &references.is_some());
    mlx_gen::image_execution::policy_debug("flux3.pag", &params.pag);
    if let Some(guidance) = params.guidance {
        mlx_gen::image_execution::scalar("flux3.guidance", guidance);
    }
    Ok(output)
}

/// Render one image: [`denoise_one`] → decode → RGB8 (the caller reports `Decoding`).
pub fn generate_one(
    dit: &Flux3Dit,
    ae: &Flux3AutoEncoder,
    text: &TextConditioning,
    params: &GenerationParams,
    seed: u64,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Image> {
    let (h, w) = params.latent_shape()?;
    if ae.latent_channels() as usize != dit.config().image_in_channels {
        return Err(Error::Msg(format!(
            "flux3: the autoencoder packs {} channels per token, the DiT reads {}",
            ae.latent_channels(),
            dit.config().image_in_channels
        )));
    }
    let tokens = denoise_one(dit, text, params, seed, cancel, on_step)?;
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    decode_tokens(ae, &tokens, h, w)
}

/// `to_pil(autoencoder.decode(tokens, ids))`: decode the packed tokens and convert the `[−1, 1]`
/// float image to RGB8 (`clamp(−1, 1)`, `(x + 1) · 127.5`, truncated to u8).
pub fn decode_tokens(ae: &Flux3AutoEncoder, tokens: &Array, h: usize, w: usize) -> Result<Image> {
    decode_tokens_with_tiling(ae, tokens, h, w, None, None)
}

pub fn decode_tokens_with_tiling(
    ae: &Flux3AutoEncoder,
    tokens: &Array,
    h: usize,
    w: usize,
    tiling: Option<&mlx_gen::tiling::TilingConfig>,
    cancel: Option<&CancelFlag>,
) -> Result<Image> {
    let image = ae.decode_with_tiling(tokens, h as i32, w as i32, tiling, cancel)?;
    float_image_to_rgb8(&image)
}

/// `to_pil`: `((image.clamp(−1, 1) + 1) · 127.5).to(uint8)` — torch's float→uint8 cast
/// **truncates**, so this is `floor`, not the round-half-up of `decoded_to_image`.
pub fn float_image_to_rgb8(image: &Array) -> Result<Image> {
    let sh = image.shape();
    if sh.len() != 4 || sh[0] != 1 || sh[3] != 3 {
        return Err(Error::Msg(format!(
            "flux3: a decoded image must be [1, H, W, 3], got {sh:?}"
        )));
    }
    let (height, width) = (sh[1] as u32, sh[2] as u32);
    let scaled = mlx_rs::ops::clip(&image.as_dtype(Dtype::Float32)?, (-1.0f32, 1.0f32))?
        .add(Array::from_f32(1.0))?
        .multiply(Array::from_f32(127.5))?;
    let flat = scaled.reshape(&[-1])?;
    materialize(&flat)?;
    let values = flat.as_slice::<f32>();
    let pixels: Vec<u8> = values.iter().map(|v| v.clamp(0.0, 255.0) as u8).collect();
    Ok(Image {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::exec_policy::materialize_all;

    fn mlx_bit_equal(a: &Array, b: &Array) -> bool {
        materialize_all([a, b]).unwrap();
        let sa = a.as_slice::<f32>();
        let sb = b.as_slice::<f32>();
        sa.len() == sb.len() && sa.iter().zip(sb).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn base_cfg_off_shortcut_only_skips_negative_at_exact_guidance_one() {
        let cap = gen_core_flux3::flux3_pag_capability(false);
        let resolved = cap
            .resolve(Some(&mlx_gen::gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            }))
            .unwrap();
        for (guidance, expect_neg, expect_cfg_off) in [
            (0.0_f32, true, false),
            (0.5, true, false),
            (1.0, false, true),
            (3.5, true, false),
        ] {
            assert_eq!(
                gen_core_flux3::base_requires_negative_prompt(Some(guidance), Some(&resolved)),
                expect_neg,
                "guidance={guidance}"
            );
            assert_eq!(
                gen_core_flux3::base_cfg_off_with_pag(guidance, Some(&resolved)),
                expect_cfg_off,
                "guidance={guidance}"
            );
            assert!(
                gen_core_flux3::base_requires_negative_prompt(Some(guidance), None),
                "without PAG, base always encodes negative at guidance={guidance}"
            );
            assert!(!gen_core_flux3::base_cfg_off_with_pag(guidance, None));
        }
    }

    #[test]
    fn flux3_flow_map_driver_passes_conformance() {
        use mlx_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let schedule = gen_core_flux3::flow_map_schedule(4, gen_core_flux3::DEFAULT_ALPHA).unwrap();
        let sched_clone = schedule.clone();
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 19,
            base_geometry: (64, 64),
            alt_geometry: (128, 128),
            make_driver: move || {
                Box::new(
                    Flux3FlowMapDriver::new(
                        "flux3_flow_map_mlx_test",
                        &sched_clone,
                        Dtype::Bfloat16,
                        None,
                        |x: &Array, t: f32, target: Option<f32>, _pag: Option<&[u32]>| {
                            let target = target.expect("flow-map must pass Some(target_timestep)");
                            let coeff = 0.25 + 0.5 * t - 0.1 * target;
                            Ok(x.multiply(Array::from_f32(coeff))?
                                .add(Array::from_f32(0.05))?
                                .as_dtype(Dtype::Bfloat16)?)
                        },
                    )
                    .unwrap(),
                )
            },
            make_initial: || {
                Array::from_slice(&[0.5_f32, -0.75, 1.25, -0.25], &[2, 2])
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap()
                    .as_dtype(Dtype::Float32)
                    .unwrap()
            },
            latents_equal: mlx_bit_equal,
        })
        .expect("FLUX.3 MLX flow-map driver passes Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn flux3_flow_map_driver_preserves_target_timesteps_rounding_and_pag() {
        use mlx_gen::driver::{DriverRunState, FamilyDriver, SliceInput, StepHooks};
        use mlx_gen::gen_core::{BoundaryState, PagConfig, Progress};

        assert!(Flux3FlowMapDriver::new(
            "flux3_short",
            &[1.0],
            Dtype::Bfloat16,
            None,
            |x: &Array, _: f32, _: Option<f32>, _: Option<&[u32]>| Ok(x.clone()),
        )
        .is_err());

        let schedule = gen_core_flux3::flow_map_schedule(4, gen_core_flux3::DEFAULT_ALPHA).unwrap();
        let pag = gen_core_flux3::flux3_pag_capability(true)
            .resolve(Some(&PagConfig {
                scale: 1.2,
                ..Default::default()
            }))
            .unwrap();
        let seen_calls =
            std::cell::RefCell::new(Vec::<(f32, Option<f32>, Option<Vec<u32>>)>::new());
        let driver = Flux3FlowMapDriver::new(
            "flux3_flow_map_mlx_pag_test",
            &schedule,
            Dtype::Bfloat16,
            Some(pag.clone()),
            |x: &Array, t: f32, target: Option<f32>, layers: Option<&[u32]>| {
                assert_eq!(x.dtype(), Dtype::Float32, "running latent x must stay F32");
                seen_calls
                    .borrow_mut()
                    .push((t, target, layers.map(|l| l.to_vec())));
                let factor = if layers.is_some() { 0.15 } else { 0.45 };
                Ok(x.multiply(Array::from_f32(factor + 0.1 * t))?
                    .add(Array::from_f32(target.unwrap_or(0.0) * 0.2))?
                    .as_dtype(Dtype::Bfloat16)?)
            },
        )
        .unwrap();

        let init = Array::from_slice(&[0.5_f32, -0.75, 1.25, -0.25], &[2, 2]);
        let cancel = CancelFlag::default();
        let mut state = DriverRunState::new();
        let mut ticks = Vec::new();
        let out = {
            let mut on_progress = |p: Progress| ticks.push(p);
            let mut hooks = StepHooks::new(&mut on_progress);
            driver
                .run_slice(
                    SliceInput::full_trajectory(init.clone(), 4, 7, &cancel),
                    &mut state,
                    &mut hooks,
                )
                .unwrap()
        };
        let BoundaryState::XSigma(driver_x) = out else {
            panic!("expected XSigma");
        };
        assert_eq!(driver_x.dtype(), Dtype::Float32);

        let backend = MlxFlux3Backend::default();
        let mut ref_x = init.as_dtype(Dtype::Float32).unwrap();
        let mut expected_calls = Vec::new();
        for step in 0..4 {
            let t = schedule[step];
            let target = schedule[step + 1];
            let dt = target - t;
            expected_calls.push((t, Some(target), None));
            let cond = ref_x
                .multiply(Array::from_f32(0.45 + 0.1 * t))
                .unwrap()
                .add(Array::from_f32(target * 0.2))
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let step_pag = pag.step_scale(step, 4);
            let velocity = if step_pag > 0.0 {
                let layers = pag.step_layers(step, 4);
                expected_calls.push((t, Some(target), Some(layers.to_vec())));
                let pert = ref_x
                    .multiply(Array::from_f32(0.15 + 0.1 * t))
                    .unwrap()
                    .add(Array::from_f32(target * 0.2))
                    .unwrap()
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap();
                shared::apply_pag(
                    &backend,
                    &cond,
                    &cond,
                    &pert,
                    step_pag,
                    gen_backend::DType::BF16,
                )
                .unwrap()
            } else {
                cond
            };
            let scaled = velocity
                .as_dtype(Dtype::Float32)
                .unwrap()
                .multiply(Array::from_f32(dt))
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            ref_x = ref_x
                .add(&scaled)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap();
            materialize(&ref_x).unwrap();
        }
        assert!(mlx_bit_equal(&driver_x, &ref_x));
        assert_eq!(*seen_calls.borrow(), expected_calls);
        assert_eq!(
            ticks,
            vec![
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
            ]
        );
    }

    #[test]
    fn flux3_base_driver_passes_conformance() {
        use mlx_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let schedule = gen_core_flux3::flow_map_schedule(4, gen_core_flux3::DEFAULT_ALPHA).unwrap();
        let sched_clone = schedule.clone();
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 23,
            base_geometry: (64, 64),
            alt_geometry: (128, 128),
            make_driver: move || {
                Box::new(
                    shared::Flux3BaseDriver::new(
                        MlxFlux3Backend::default(),
                        "flux3_base_cfg_mlx_test",
                        &sched_clone,
                        gen_backend::DType::BF16,
                        |x: &Array, _step: usize, _total: usize, t: f32| {
                            Ok(x.multiply(Array::from_f32(0.3 + 0.2 * t))?
                                .as_dtype(Dtype::Bfloat16)?)
                        },
                    )
                    .unwrap(),
                )
            },
            make_initial: || Array::from_slice(&[0.25_f32, -0.5, 0.75, -1.0], &[2, 2]),
            latents_equal: mlx_bit_equal,
        })
        .expect("FLUX.3 MLX base CFG driver passes Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_cancellation);
    }
}
