//! `Pipeline.generate` Candle facade delegating the flow-map / CFG Euler denoising graphs to
//! [`gen_model_flux3::pipeline`] (`SGA Pilot B`, `SW-7024`).

use candle_gen::backend::from_candle_dtype;
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::driver::{DriverRunState, DriverSupport, FamilyDriver, SliceInput, StepHooks};
use candle_gen::gen_core::{CancelFlag, Image};
use candle_gen::{CandleError as Error, Result};
use gen_core_flux3::GenerationParams;
pub(crate) use gen_model_flux3::flux3_driver_support;
use gen_model_flux3::pipeline as shared;
use gen_model_flux3::{ReferenceTokens, TextTokens};
use rand::SeedableRng;

use crate::autoencoder::Flux3AutoEncoder;
use crate::dit::{CandleFlux3Backend, Flux3Dit};
use crate::references::ReferenceConditioning;
use crate::text_encoder::TextConditioning;

/// `torch.randn((h·w, C), generator=seed).to(bfloat16).float()`: launch-portable seeded CPU normal
/// rounded through bf16 and held as f32, moved to `device`.
pub fn noise(seed: u64, h: usize, w: usize, channels: usize, device: &Device) -> Result<Tensor> {
    candle_gen::execution::rng_scheme("candle-stdrng-box-muller-bf16-f32-v1");
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let values = candle_gen::seed::seeded_normal_vec(&mut rng, h * w * channels);
    Ok(Tensor::from_vec(values, (h * w, channels), &Device::Cpu)?
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?
        .to_device(device)?)
}

/// `denoise_flow_map(dit, packed, schedule)` for one text-to-image sample.
#[allow(clippy::too_many_arguments)]
pub fn denoise_flow_map(
    dit: &Flux3Dit,
    text: &TextConditioning,
    noise: &Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Tensor> {
    denoise_flow_map_with_references(dit, text, noise, image_ids, schedule, None, cancel, on_step)
}

/// Same frozen integrator with immutable AE conditioning shared by both CFG branches.
#[allow(clippy::too_many_arguments)]
pub fn denoise_flow_map_with_references(
    dit: &Flux3Dit,
    text: &TextConditioning,
    noise: &Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    references: Option<&ReferenceConditioning>,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Tensor> {
    shared::denoise_flow_map_with_references_pag(
        dit.inner(),
        "flux3_flow_map_candle",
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

/// Forward-evaluation seam for [`Flux3FlowMapDriver`] (`SW-6968`, `PIPE-7`).
pub trait Flux3FlowMapForward {
    /// Evaluate the DiT at `(timestep, target_timestep)` with optional PAG perturbation layers.
    fn forward_pag(
        &self,
        x: &Tensor,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<Tensor>;
}

impl<F> Flux3FlowMapForward for F
where
    F: Fn(&Tensor, f32, Option<f32>, Option<&[u32]>) -> Result<Tensor>,
{
    fn forward_pag(
        &self,
        x: &Tensor,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<Tensor> {
        self(x, timestep, target_timestep, pag_layers)
    }
}

struct ForwardBridge<F>(F);

impl<F: Flux3FlowMapForward> shared::Flux3FlowMapForward<Tensor> for ForwardBridge<F> {
    type Error = Error;

    fn forward_pag(
        &self,
        x: &Tensor,
        timestep: f32,
        target_timestep: Option<f32>,
        pag_layers: Option<&[u32]>,
    ) -> Result<Tensor> {
        self.0.forward_pag(x, timestep, target_timestep, pag_layers)
    }
}

/// Typed [`FamilyDriver`] for Candle FLUX.3's native flow-map Euler integrator (`SW-6968`, `PIPE-7`).
pub struct Flux3FlowMapDriver<F: Flux3FlowMapForward>(
    shared::Flux3FlowMapDriver<CandleFlux3Backend, ForwardBridge<F>>,
);

impl<F: Flux3FlowMapForward> Flux3FlowMapDriver<F> {
    pub fn new(
        driver_id: &'static str,
        schedule: &[f32],
        compute: DType,
        pag: Option<candle_gen::gen_core::PagResolved>,
        forward: F,
    ) -> Result<Self> {
        shared::Flux3FlowMapDriver::new(
            CandleFlux3Backend::default(),
            driver_id,
            schedule,
            from_candle_dtype(compute)?,
            pag,
            ForwardBridge(forward),
        )
        .map(Self)
    }

    pub fn total_steps(&self) -> usize {
        self.0.total_steps()
    }
}

impl<F: Flux3FlowMapForward> FamilyDriver<Tensor> for Flux3FlowMapDriver<F> {
    fn support(&self) -> &DriverSupport {
        self.0.support()
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Tensor>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Tensor>,
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::BoundaryState<Tensor>> {
        self.0.run_slice(input, state, hooks)
    }
}

/// Base checkpoint Euler CFG, preserving `[unconditional, conditional]` packing.
#[allow(clippy::too_many_arguments)]
pub fn denoise_cfg(
    dit: &Flux3Dit,
    text: &TextConditioning,
    negative: &TextConditioning,
    noise: &Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    guidance: f32,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Tensor> {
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
    noise: &Tensor,
    image_ids: &[[f32; 4]],
    schedule: &[f32],
    guidance: f32,
    references: Option<&ReferenceConditioning>,
    cancel: &CancelFlag,
    on_step: impl FnMut(usize),
) -> Result<Tensor> {
    shared::denoise_base_with_references_pag(
        dit.inner(),
        "flux3_base_cfg_candle",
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
) -> Result<Tensor> {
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
) -> Result<Tensor> {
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
) -> Result<Tensor> {
    let (h, w) = params.latent_shape()?;
    let channels = dit.config().image_in_channels;
    let ids = image_ids(h, w, dit.config().image_rope_scale as f32);
    let z = noise(seed, h, w, channels, dit.device())?;
    let schedule = params.schedule()?;
    let output = shared::denoise_with_references(
        dit.inner(),
        "flux3_flow_map_candle",
        "flux3_base_cfg_candle",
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
    candle_gen::execution::schedule(
        if params.guidance.is_some() {
            "flux3-euler-cfg-v1"
        } else {
            "flux3-flow-map-v1"
        },
        &schedule,
        "native-timestep-and-target",
    );
    candle_gen::execution::runtime(dit.device(), dit.compute_dtype());
    candle_gen::execution::policy(
        "flux3.compute_dtype",
        format!("{:?}", dit.compute_dtype()).into(),
    );
    candle_gen::execution::policy(
        "flux3.reference_tokens",
        serde_json::json!(references.is_some()),
    );
    candle_gen::execution::policy(
        "flux3.pag",
        serde_json::to_value(&params.pag).unwrap_or(serde_json::Value::Null),
    );
    if let Some(guidance) = params.guidance {
        candle_gen::execution::f32_policy("flux3.guidance", guidance);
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
    if ae.latent_channels() != dit.config().image_in_channels {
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
pub fn decode_tokens(ae: &Flux3AutoEncoder, tokens: &Tensor, h: usize, w: usize) -> Result<Image> {
    decode_tokens_with_tiling(ae, tokens, h, w, None, None)
}

pub fn decode_tokens_with_tiling(
    ae: &Flux3AutoEncoder,
    tokens: &Tensor,
    h: usize,
    w: usize,
    tiling: Option<&candle_gen::gen_core::tiling::TilingConfig>,
    cancel: Option<&CancelFlag>,
) -> Result<Image> {
    candle_gen::execution::component_runtime("autoencoder", tokens.device(), DType::F32);
    let image = ae.decode_with_tiling(tokens, h, w, tiling, cancel)?;
    float_image_to_rgb8(&image)
}

/// `to_pil`: `((image.clamp(−1, 1) + 1) · 127.5).to(uint8)` — torch's float→uint8 cast
/// **truncates**, so this is `floor`. `image` is `[1, 3, H, W]` f32 (NCHW).
pub fn float_image_to_rgb8(image: &Tensor) -> Result<Image> {
    let dims = image.dims().to_vec();
    if dims.len() != 4 || dims[0] != 1 || dims[1] != 3 {
        return Err(Error::Msg(format!(
            "flux3: a decoded image must be [1, 3, H, W], got {dims:?}"
        )));
    }
    let (height, width) = (dims[2] as u32, dims[3] as u32);
    let scaled = image
        .to_dtype(DType::F32)?
        .clamp(-1f32, 1f32)?
        .affine(127.5, 127.5)?
        .squeeze(0)?
        .permute((1, 2, 0))?
        .contiguous()?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let pixels: Vec<u8> = scaled.iter().map(|v| v.clamp(0.0, 255.0) as u8).collect();
    Ok(Image {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::to;

    #[test]
    fn noise_is_bf16_valued_f32_and_seeded() {
        let dev = Device::Cpu;
        let a = noise(7, 2, 3, 4, &dev).unwrap();
        let b = noise(7, 2, 3, 4, &dev).unwrap();
        let c = noise(8, 2, 3, 4, &dev).unwrap();
        assert_eq!(a.dims(), &[6, 4]);
        assert_eq!(a.dtype(), DType::F32);
        let av = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(av, b.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        assert_ne!(av, c.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        for v in &av {
            assert_eq!(v.to_bits() & 0xffff, 0, "{v} is not bf16-representable");
        }
        assert!(
            av.iter().any(|v| v.fract() != 0.0),
            "a normal draw, not integers"
        );
    }

    #[test]
    fn rgb8_conversion_truncates_and_clamps() {
        let dev = Device::Cpu;
        let image = Tensor::new(
            &[
                -2.0f32, -1.0, -0.5, 0.0, 0.999, 1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            &dev,
        )
        .unwrap()
        .reshape((1, 3, 2, 2))
        .unwrap();
        let rgb = float_image_to_rgb8(&image).unwrap();
        assert_eq!((rgb.width, rgb.height), (2, 2));
        assert_eq!(rgb.pixels[0], 0);
        assert_eq!(rgb.pixels[3], 0);
        assert_eq!(rgb.pixels[6], 63);
        assert_eq!(rgb.pixels[9], 127);
        assert_eq!(rgb.pixels[1], 254);
        assert_eq!(rgb.pixels[4], 255);
        assert_eq!(rgb.pixels[7], 255);
        assert_eq!(rgb.pixels[10], 127);
        assert!(float_image_to_rgb8(&image.reshape((1, 2, 2, 3)).unwrap()).is_err());
    }

    #[test]
    fn base_cfg_off_shortcut_only_skips_negative_at_exact_guidance_one() {
        let cap = gen_core_flux3::flux3_pag_capability(false);
        let resolved = cap
            .resolve(Some(&candle_gen::gen_core::PagConfig {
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

    fn tensor_bit_equal(a: &Tensor, b: &Tensor) -> bool {
        let va = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let vb = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        va.len() == vb.len() && va.iter().zip(vb).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn flux3_flow_map_driver_passes_conformance() {
        use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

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
                        "flux3_flow_map_candle_test",
                        &sched_clone,
                        DType::BF16,
                        None,
                        |x: &Tensor, t: f32, target: Option<f32>, _pag: Option<&[u32]>| {
                            let target = target.expect("flow-map must pass Some(target_timestep)");
                            let coeff = 0.25 + 0.5 * f64::from(t) - 0.1 * f64::from(target);
                            to(&x.affine(coeff, 0.05)?, DType::BF16)
                        },
                    )
                    .unwrap(),
                )
            },
            make_initial: || {
                Tensor::new(&[0.5_f32, -0.75, 1.25, -0.25], &Device::Cpu)
                    .unwrap()
                    .reshape((2, 2))
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
            },
            latents_equal: tensor_bit_equal,
        })
        .expect("FLUX.3 Candle flow-map driver passes Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn flux3_flow_map_driver_preserves_target_timesteps_rounding_and_pag() {
        use candle_gen::driver::{DriverRunState, FamilyDriver, SliceInput, StepHooks};
        use candle_gen::gen_core::{BoundaryState, PagConfig, Progress};

        assert!(Flux3FlowMapDriver::new(
            "flux3_short",
            &[1.0],
            DType::BF16,
            None,
            |x: &Tensor, _: f32, _: Option<f32>, _: Option<&[u32]>| Ok(x.clone()),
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
            "flux3_flow_map_candle_pag_test",
            &schedule,
            DType::BF16,
            Some(pag.clone()),
            |x: &Tensor, t: f32, target: Option<f32>, layers: Option<&[u32]>| {
                assert_eq!(x.dtype(), DType::F32, "running latent x must stay F32");
                seen_calls
                    .borrow_mut()
                    .push((t, target, layers.map(|l| l.to_vec())));
                let factor = if layers.is_some() { 0.15 } else { 0.45 };
                to(
                    &x.affine(
                        factor + 0.1 * f64::from(t),
                        f64::from(target.unwrap_or(0.0)) * 0.2,
                    )?,
                    DType::BF16,
                )
            },
        )
        .unwrap();

        let init = Tensor::new(&[0.5_f32, -0.75, 1.25, -0.25], &Device::Cpu)
            .unwrap()
            .reshape((2, 2))
            .unwrap();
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
        assert_eq!(driver_x.dtype(), DType::F32);

        let backend = CandleFlux3Backend::default();
        let mut ref_x = to(&init, DType::F32).unwrap();
        let mut expected_calls = Vec::new();
        for step in 0..4 {
            let t = schedule[step];
            let target = schedule[step + 1];
            let dt = target - t;
            expected_calls.push((t, Some(target), None));
            let cond = to(
                &ref_x
                    .affine(0.45 + 0.1 * f64::from(t), f64::from(target) * 0.2)
                    .unwrap(),
                DType::BF16,
            )
            .unwrap();
            let step_pag = pag.step_scale(step, 4);
            let velocity = if step_pag > 0.0 {
                let layers = pag.step_layers(step, 4);
                expected_calls.push((t, Some(target), Some(layers.to_vec())));
                let pert = to(
                    &ref_x
                        .affine(0.15 + 0.1 * f64::from(t), f64::from(target) * 0.2)
                        .unwrap(),
                    DType::BF16,
                )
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
            let scaled = to(
                &to(&velocity, DType::F32)
                    .unwrap()
                    .affine(dt as f64, 0.0)
                    .unwrap(),
                DType::BF16,
            )
            .unwrap();
            ref_x = to(
                &ref_x.add(&to(&scaled, DType::F32).unwrap()).unwrap(),
                DType::F32,
            )
            .unwrap();
        }
        assert!(tensor_bit_equal(&driver_x, &ref_x));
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
        use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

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
                        CandleFlux3Backend::default(),
                        "flux3_base_cfg_candle_test",
                        &sched_clone,
                        gen_backend::DType::BF16,
                        |x: &Tensor, _step: usize, _total: usize, t: f32| {
                            to(&x.affine(0.3 + 0.2 * f64::from(t), 0.0)?, DType::BF16)
                        },
                    )
                    .unwrap(),
                )
            },
            make_initial: || {
                Tensor::new(&[0.25_f32, -0.5, 0.75, -1.0], &Device::Cpu)
                    .unwrap()
                    .reshape((2, 2))
                    .unwrap()
            },
            latents_equal: tensor_bit_equal,
        })
        .expect("FLUX.3 Candle base CFG driver passes Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_cancellation);
    }
}
