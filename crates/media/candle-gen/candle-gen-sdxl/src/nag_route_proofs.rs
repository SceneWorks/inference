//! Route-level Normalized Attention Guidance proofs for the composed SDXL edit, detail and ControlNet
//! routes, on a tiny synthetic UNet and ControlNet with fixed weights.
//!
//! Each proof shows, for the route's own denoise entry point:
//! - NAG off is bit-identical to the verbatim pre-NAG code (copied below as the oracle);
//! - NAG on reproduces an independent oracle loop that evaluates the UNet's target latent rows against
//!   the positive caption and the separately bound negative caption, with every ControlNet branch fed
//!   the positive caption only;
//! - a negative caption equal to the positive reproduces the unguided render, a distinct one moves it;
//! - the image-side branches (the inpaint blend, the ControlNet residuals) stay outside the guidance;
//! - NAG is refused alongside CFG.
//!
//! The attention-level two-branch identity `(1 + phi) * positive - phi * negative` is proven by
//! `unet::attention::nag_tests::nag_guides_only_the_text_cross_attention`. These proofs are gated from
//! ordinary CI and registered in `scripts/ci/model-inference-proofs.json`.

use candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::SamplerPolicy;
use candle_gen::gen_core::{NagConfig, PreviewSink, Progress};
use candle_gen::CandleError;
use candle_nn::{VarBuilder, VarMap};
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::denoise::{
    denoise_curated, denoise_curated_nag, denoise_ip_control, denoise_ip_multi_control_nag,
    ControlContext, Denoiser,
};
use crate::sampler::EulerAncestralSampler;
use crate::unet::{
    BlockConfig, ControlNet, ControlNetConfig, ControlResiduals, UNet2DConditionModel,
    UNet2DConditionModelConfig,
};
use crate::NagText;

const CROSS_DIM: usize = 16;
const ADD_TIME_DIM: usize = 8;
/// pooled (16) + time_ids (2) * 8.
const PROJ_DIM: usize = 32;

fn unet_cfg() -> UNet2DConditionModelConfig {
    UNet2DConditionModelConfig {
        center_input_sample: false,
        flip_sin_to_cos: true,
        freq_shift: 0.,
        blocks: vec![
            BlockConfig {
                out_channels: 32,
                use_cross_attn: None,
                attention_head_dim: 8,
            },
            BlockConfig {
                out_channels: 64,
                use_cross_attn: Some(1),
                attention_head_dim: 8,
            },
        ],
        layers_per_block: 1,
        downsample_padding: 1,
        mid_block_scale_factor: 1.,
        norm_num_groups: 32,
        norm_eps: 1e-5,
        cross_attention_dim: CROSS_DIM,
        use_linear_projection: false,
    }
}

fn wave(shape: &[usize], step: f32, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let values: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * step).sin() + 0.3 * (i as f32 * 0.17).cos()) * scale)
        .collect();
    Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
}

/// Replace every variable's random initialization with a fixed wave, so the proof is reproducible.
fn fix_weights(varmap: &VarMap) {
    let vars = candle_gen::lock_recover(varmap.data());
    let mut names: Vec<&String> = vars.keys().collect();
    names.sort();
    for (index, name) in names.into_iter().enumerate() {
        let var = &vars[name];
        let n = var.elem_count();
        let step = 0.07 + index as f32 * 0.013;
        // Fan-in-scaled projections and convolutions, unit-centred normalization gains, small biases.
        let (scale, offset) = match (name.ends_with("weight"), var.rank()) {
            (true, 1) => (0.1, 1.0),
            (true, _) => (
                1.0 / (var.elem_count() as f32 / var.dims()[0] as f32).sqrt(),
                0.0,
            ),
            _ => (0.05, 0.0),
        };
        let values: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * step).sin() + 0.25 * (i as f32 * 0.31).cos()) * scale + offset)
            .collect();
        var.set(&Tensor::from_vec(values, var.shape(), var.device()).unwrap())
            .unwrap();
    }
}

/// The tiny SDXL-shaped UNet (with the `add_embedding` head) and a ControlNet over the same geometry.
struct Fixture {
    unet: UNet2DConditionModel,
    controlnet: ControlNet,
    /// The control image's conditioning embedding (single row: CFG off).
    cond_embed: Tensor,
    /// The single positive row of the text conditioning.
    positive: Tensor,
    pooled: Tensor,
    time_ids: Tensor,
    /// A distinct negative caption (a different token count, as the cross layout allows).
    negative: Tensor,
    /// The CFG-batched `[negative, positive]` conditioning for the CFG-on bypass checks.
    batched: Tensor,
    batched_pooled: Tensor,
    batched_time_ids: Tensor,
}

fn fixture() -> Fixture {
    let device = Device::Cpu;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let unet = UNet2DConditionModel::new(vb.pp("unet"), 4, 4, false, unet_cfg())
        .unwrap()
        .with_add_embedding(vb.pp("unet"), ADD_TIME_DIM, PROJ_DIM)
        .unwrap();
    let controlnet = ControlNet::new(
        vb.pp("controlnet"),
        &ControlNetConfig {
            unet: unet_cfg(),
            addition_time_embed_dim: ADD_TIME_DIM,
            projection_class_embeddings_input_dim: PROJ_DIM,
            conditioning_channels: 3,
            cond_block_out_channels: vec![4, 8, 16, 32],
        },
    )
    .unwrap();
    fix_weights(&varmap);
    let cond_embed = controlnet
        .embed_cond(&wave(&[1, 3, 64, 64], 0.013, 0.5).affine(1.0, 0.5).unwrap())
        .unwrap();
    let positive = wave(&[1, 5, CROSS_DIM], 0.21, 0.8);
    let pooled = wave(&[1, CROSS_DIM], 0.33, 0.6);
    let time_ids = wave(&[1, 2], 0.9, 0.4);
    let uncond = wave(&[1, 5, CROSS_DIM], 0.47, 0.8);
    Fixture {
        unet,
        controlnet,
        cond_embed,
        batched: Tensor::cat(&[&uncond, &positive], 0).unwrap(),
        batched_pooled: Tensor::cat(&[&pooled.affine(0.5, 0.0).unwrap(), &pooled], 0).unwrap(),
        batched_time_ids: Tensor::cat(&[&time_ids, &time_ids], 0).unwrap(),
        positive,
        pooled,
        time_ids,
        negative: wave(&[1, 7, CROSS_DIM], 0.59, 0.8),
    }
}

fn nag_text(negative: &Tensor) -> NagText {
    NagText::new(
        "sdxl",
        negative.clone(),
        // A strong, unclipped setting so the guidance is visible through the tiny UNet.
        NagConfig {
            negative_prompt: "blurry".into(),
            phi: 4.0,
            tau: 20.0,
            alpha: 1.0,
        },
    )
}

fn values(x: &Tensor) -> Vec<f32> {
    x.flatten_all().unwrap().to_vec1().unwrap()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar()
        .unwrap()
}

fn close(got: &Tensor, expected: &Tensor, tolerance: f32, what: &str) {
    let diff = max_diff(got, expected);
    assert!(diff <= tolerance, "{what}: max |diff| {diff}");
}

fn moved(got: &Tensor, unguided: &Tensor, what: &str) {
    let diff = max_diff(got, unguided);
    assert!(
        diff > 1e-2,
        "{what}: NAG must move the render (max |diff| {diff})"
    );
}

/// The SDXL ancestral reference: the UNet with the NAG text bound on the target latent rows, every
/// ControlNet fed the positive caption, then the same seeded ancestral step and post-step hook as the
/// production driver.
#[allow(clippy::too_many_arguments)]
fn ancestral_oracle(
    unet: &UNet2DConditionModel,
    sampler: &EulerAncestralSampler,
    mut latents: Tensor,
    positive: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    controls: &[ControlContext],
    nag: &NagText,
    steps: &[(f64, f64)],
    seed: u64,
    post_step: impl Fn(usize, Tensor) -> Tensor,
) -> Tensor {
    let mut rng = StdRng::seed_from_u64(seed);
    let (_, c, h, w) = latents.dims4().unwrap();
    for (index, &(t, t_prev)) in steps.iter().enumerate() {
        let residuals = controls
            .iter()
            .fold(None, |sum: Option<ControlResiduals>, cc| {
                let residuals = cc
                    .controlnet
                    .forward(
                        &latents,
                        &cc.cond_embed,
                        t,
                        positive,
                        pooled,
                        time_ids,
                        cc.scale,
                    )
                    .unwrap();
                Some(match sum {
                    None => residuals,
                    Some(previous) => previous.add(&residuals).unwrap(),
                })
            });
        let eps = unet
            .forward_instantid_nag(
                &latents,
                t,
                positive,
                pooled,
                time_ids,
                residuals.as_ref().map(|r| r.down.as_slice()),
                residuals.as_ref().map(|r| &r.mid),
                Some(nag),
            )
            .unwrap();
        let noise = candle_gen::seeded_noise_nchw(&mut rng, c, h, w, &Device::Cpu).unwrap();
        latents = sampler.step(&eps, &latents, t, t_prev, &noise).unwrap();
        latents = post_step(index, latents);
    }
    latents
}

/// The pre-NAG `SdxlEdit::denoise_edit` method, verbatim, on a stand-in carrying the fields it reads.
mod legacy_edit {
    use super::*;
    use crate::edit_provider::observe_component_compute;

    const DTYPE: DType = DType::F32;

    pub(super) struct SdxlEdit<'a> {
        pub(super) unet: &'a UNet2DConditionModel,
        pub(super) sampler: EulerAncestralSampler,
        pub(super) device: Device,
    }

    impl SdxlEdit<'_> {
        /// The edit denoise loop: plain-SDXL `forward_instantid` (IP inert, no controls) + CFG + the
        /// ancestral step, with an optional per-step inpaint blend. Mirrors
        /// [`crate::denoise::denoise_ip_multi_control`] minus the ControlNet/IP machinery (the edit path has
        /// neither), plus the mask compositing.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn denoise_edit(
            &self,
            latents: Tensor,
            x0: &Tensor,
            init_noise: &Tensor,
            mask: Option<&Tensor>,
            conditioning: &Tensor,
            pooled: &Tensor,
            time_ids: &Tensor,
            cfg: f64,
            steps: &[(f64, f64)],
            rng: &mut StdRng,
            cancel: &CancelFlag,
            on_progress: &mut dyn FnMut(Progress),
            preview: &PreviewSink,
        ) -> candle_gen::Result<Tensor> {
            let denoiser = crate::denoise::Denoiser {
                unet: self.unet,
                sampler: &self.sampler,
            };
            crate::denoise::denoise_ancestral_core(
                &denoiser,
                latents,
                conditioning,
                pooled,
                time_ids,
                cfg,
                steps,
                rng,
                cancel,
                on_progress,
                preview,
                &[],
                conditioning,
                "sdxl/edit_provider/cfg_on",
                None,
                || observe_component_compute("unet", &self.device, DTYPE),
                |step_idx, latents| {
                    // Inpaint: pin the kept (mask=0) region to the source re-noised to this step's
                    // `t_prev`, leaving the repaint (mask=1) region freely denoised.
                    if let Some(mask) = mask {
                        let (_, t_prev) = steps[step_idx];
                        let init_noised = self.sampler.add_noise(x0, init_noise, t_prev)?;
                        let keep = init_noised
                            .broadcast_mul(&mask.affine(-1.0, 1.0).map_err(CandleError::from)?)
                            .map_err(CandleError::from)?;
                        let repaint = latents.broadcast_mul(mask).map_err(CandleError::from)?;
                        Ok((keep + repaint).map_err(CandleError::from)?)
                    } else {
                        Ok(latents)
                    }
                },
            )
        }
    }
}

/// The pre-NAG Lightning ControlNet denoise of `control_provider`, verbatim (its `DTYPE` is the
/// fixture's f32).
mod legacy_lightning {
    use super::*;
    use crate::denoise::seeded_sigma_prior;
    use crate::pipeline::lightning_policy;
    use candle_gen::gen_core;
    use candle_gen::Result;

    const DTYPE: DType = DType::F32;

    #[allow(clippy::too_many_arguments)]
    pub(super) fn denoise_lightning_control(
        unet: &UNet2DConditionModel,
        conditioning: &Tensor,
        pooled: &Tensor,
        time_ids: &Tensor,
        controls: &[ControlContext],
        seed: u64,
        width: u32,
        height: u32,
        device: &Device,
        steps: usize,
        cancel: &gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &gen_core::PreviewSink,
    ) -> Result<Tensor> {
        struct ControlLightningForward<'a> {
            unet: &'a UNet2DConditionModel,
            conditioning: &'a Tensor,
            pooled: &'a Tensor,
            time_ids: &'a Tensor,
            controls: &'a [ControlContext<'a>],
        }
        impl crate::pipeline::SdxlLightningForward for ControlLightningForward<'_> {
            fn predict_eps(
                &self,
                input: &Tensor,
                timestep: f64,
                _step_index: usize,
            ) -> Result<Tensor> {
                let mut combined: Option<ControlResiduals> = None;
                for control in self.controls {
                    let residuals = control.controlnet.forward(
                        input,
                        &control.cond_embed,
                        timestep,
                        self.conditioning,
                        self.pooled,
                        self.time_ids,
                        control.scale,
                    )?;
                    combined = Some(match combined {
                        None => residuals,
                        Some(previous) => previous.add(&residuals)?,
                    });
                }
                let residuals =
                    combined.expect("admission requires one Control conditioning per checkpoint");
                Ok(self.unet.forward_instantid(
                    input,
                    timestep,
                    self.conditioning,
                    self.pooled,
                    self.time_ids,
                    Some(&residuals.down),
                    Some(&residuals.mid),
                )?)
            }
        }

        let policy = lightning_policy(steps)?;
        let latents = seeded_sigma_prior(seed, width, height, policy.init_noise_scale(), device)?;
        crate::pipeline::run_lightning_with_forward(
            latents,
            &policy,
            DTYPE,
            ControlLightningForward {
                unet,
                conditioning,
                pooled,
                time_ids,
                controls,
            },
            cancel,
            None,
            on_progress,
            preview,
        )
    }
}

/// `sdxl_edit`: the img2img and inpaint ancestral edit denoise.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn edit_nag_guides_the_text_and_keeps_the_inpaint_blend_outside() {
    use crate::edit_provider::{denoise_edit, edit_strength_steps, EditDenoise};

    let f = fixture();
    let sampler = EulerAncestralSampler::sdxl();
    let strength = 0.6;
    let start_time = sampler.max_time() * strength;
    let steps = sampler.timesteps(edit_strength_steps(5, strength), start_time);
    assert_eq!(steps.len(), 3);
    let x0 = wave(&[1, 4, 8, 8], 0.11, 0.7);
    let init_noise = wave(&[1, 4, 8, 8], 0.29, 1.0);
    let x_t = sampler.add_noise(&x0, &init_noise, start_time).unwrap();
    // Repaint the left half (mask = 1), keep the right half.
    let mask_values: Vec<f32> = (0..64).map(|i| if i % 8 < 4 { 1.0 } else { 0.0 }).collect();
    let mask = Tensor::from_vec(mask_values, (1, 1, 8, 8), &Device::Cpu).unwrap();
    let keep = mask.affine(-1.0, 1.0).unwrap();
    let legacy = legacy_edit::SdxlEdit {
        unet: &f.unet,
        sampler: EulerAncestralSampler::sdxl(),
        device: Device::Cpu,
    };
    let seed = 41;

    let edit = |mask: Option<&Tensor>, cfg: f64, nag: Option<&NagText>| {
        let (conditioning, pooled, time_ids) = if cfg > 1.0 {
            (&f.batched, &f.batched_pooled, &f.batched_time_ids)
        } else {
            (&f.positive, &f.pooled, &f.time_ids)
        };
        denoise_edit(
            EditDenoise {
                unet: &f.unet,
                sampler: &sampler,
                x0: &x0,
                init_noise: &init_noise,
                mask,
                conditioning,
                pooled,
                time_ids,
                cfg,
                steps: &steps,
                nag,
            },
            x_t.clone(),
            &mut StdRng::seed_from_u64(seed),
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
            || {},
        )
    };

    for mask in [None, Some(&mask)] {
        // NAG off is the pre-NAG edit, bit for bit, with CFG off and on.
        for cfg in [1.0, 5.0] {
            let (conditioning, pooled, time_ids) = if cfg > 1.0 {
                (&f.batched, &f.batched_pooled, &f.batched_time_ids)
            } else {
                (&f.positive, &f.pooled, &f.time_ids)
            };
            let oracle = __model_proof_output!(legacy.denoise_edit(
                x_t.clone(),
                &x0,
                &init_noise,
                mask,
                conditioning,
                pooled,
                time_ids,
                cfg,
                &steps,
                &mut StdRng::seed_from_u64(seed),
                &CancelFlag::new(),
                &mut |_| {},
                &PreviewSink::default(),
            ))
            .unwrap();
            assert_eq!(values(&edit(mask, cfg, None).unwrap()), values(&oracle));
        }
        // NAG replaces CFG.
        assert!(matches!(
            edit(mask, 5.0, Some(&nag_text(&f.negative))),
            Err(CandleError::Unsupported(_))
        ));

        let unguided = edit(mask, 1.0, None).unwrap();
        let nag = nag_text(&f.negative);
        let guided = __model_proof_output!(edit(mask, 1.0, Some(&nag))).unwrap();
        moved(&guided, &unguided, "edit");
        let neutral = edit(mask, 1.0, Some(&nag_text(&f.positive))).unwrap();
        close(
            &neutral,
            &unguided,
            1e-4,
            "edit: a negative equal to the positive",
        );
        let oracle = ancestral_oracle(
            &f.unet,
            &sampler,
            x_t.clone(),
            &f.positive,
            &f.pooled,
            &f.time_ids,
            &[],
            &nag,
            &steps,
            seed,
            |index, latents| match mask {
                Some(mask) => {
                    let (_, t_prev) = steps[index];
                    let kept = sampler
                        .add_noise(&x0, &init_noise, t_prev)
                        .unwrap()
                        .broadcast_mul(&keep)
                        .unwrap();
                    (kept + latents.broadcast_mul(mask).unwrap()).unwrap()
                }
                None => latents,
            },
        );
        close(&guided, &oracle, 1e-5, "edit: two-caption oracle");
        if let Some(mask) = mask {
            // The inpaint blend pins the kept region outside the guidance: guided and unguided agree
            // there exactly, and differ in the repainted region.
            let kept = |x: &Tensor| values(&x.broadcast_mul(&keep).unwrap());
            assert_eq!(kept(&guided), kept(&unguided));
            moved(
                &guided.broadcast_mul(mask).unwrap(),
                &unguided.broadcast_mul(mask).unwrap(),
                "edit repaint region",
            );
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_route_proofs::edit_nag_guides_the_text_and_keeps_the_inpaint_blend_outside"
    );
}

/// `sdxl_detail`: the tile-ControlNet strength-truncated ancestral refinement.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn detail_nag_guides_the_text_and_leaves_the_tile_controlnet_unguided() {
    let f = fixture();
    let sampler = EulerAncestralSampler::sdxl();
    let steps = sampler.timesteps(3, sampler.max_time() * 0.55);
    let d = Denoiser {
        unet: &f.unet,
        sampler: &sampler,
    };
    let x_t = wave(&[1, 4, 8, 8], 0.23, 1.0);
    let batched_embed = Tensor::cat(&[&f.cond_embed, &f.cond_embed], 0).unwrap();
    let seed = 17;
    let control = |cond_embed: &Tensor| ControlContext {
        controlnet: &f.controlnet,
        cond_embed: cond_embed.clone(),
        scale: 0.8,
    };

    // NAG off is the pre-NAG `denoise_ip_control` call, bit for bit, with CFG off and on.
    for (cfg, conditioning, pooled, time_ids, cond_embed) in [
        (1.0, &f.positive, &f.pooled, &f.time_ids, &f.cond_embed),
        (
            5.0,
            &f.batched,
            &f.batched_pooled,
            &f.batched_time_ids,
            &batched_embed,
        ),
    ] {
        let cc = control(cond_embed);
        let oracle = __model_proof_output!(denoise_ip_control(
            &d,
            x_t.clone(),
            conditioning,
            pooled,
            time_ids,
            cfg,
            &steps,
            &mut StdRng::seed_from_u64(seed),
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
            &cc,
            conditioning,
        ))
        .unwrap();
        let off = denoise_ip_multi_control_nag(
            &d,
            x_t.clone(),
            conditioning,
            pooled,
            time_ids,
            cfg,
            &steps,
            &mut StdRng::seed_from_u64(seed),
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
            std::slice::from_ref(&cc),
            conditioning,
            None,
        )
        .unwrap();
        assert_eq!(values(&off), values(&oracle));
    }

    let cc = control(&f.cond_embed);
    let detail = |cfg: f64, nag: Option<&NagText>| {
        denoise_ip_multi_control_nag(
            &d,
            x_t.clone(),
            &f.positive,
            &f.pooled,
            &f.time_ids,
            cfg,
            &steps,
            &mut StdRng::seed_from_u64(seed),
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
            std::slice::from_ref(&cc),
            &f.positive,
            nag,
        )
    };
    assert!(matches!(
        detail(5.0, Some(&nag_text(&f.negative))),
        Err(CandleError::Unsupported(_))
    ));
    let unguided = detail(1.0, None).unwrap();
    let nag = nag_text(&f.negative);
    let guided = __model_proof_output!(detail(1.0, Some(&nag))).unwrap();
    moved(&guided, &unguided, "detail");
    close(
        &detail(1.0, Some(&nag_text(&f.positive))).unwrap(),
        &unguided,
        1e-4,
        "detail: a negative equal to the positive",
    );
    // The tile ControlNet reads the positive caption only; the UNet's text cross-attention alone is
    // guided against the negative.
    let oracle = ancestral_oracle(
        &f.unet,
        &sampler,
        x_t.clone(),
        &f.positive,
        &f.pooled,
        &f.time_ids,
        std::slice::from_ref(&cc),
        &nag,
        &steps,
        seed,
        |_, latents| latents,
    );
    close(&guided, &oracle, 1e-5, "detail: two-caption oracle");

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_route_proofs::detail_nag_guides_the_text_and_leaves_the_tile_controlnet_unguided"
    );
}

/// `sdxl_control` (and the base route loaded with a ControlNet): the curated schedule and the
/// Lightning trailing Euler.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn control_nag_guides_the_text_and_leaves_the_controlnet_unguided() {
    use crate::control_provider::denoise_lightning_control;
    use candle_gen::gen_core::sampling::{AlphaSchedule, DiscreteModelSampling};

    let f = fixture();
    let cc = ControlContext {
        controlnet: &f.controlnet,
        cond_embed: f.cond_embed.clone(),
        scale: 0.9,
    };
    let controls = std::slice::from_ref(&cc);
    let nag = nag_text(&f.negative);
    let same = nag_text(&f.positive);

    // Curated schedule.
    let schedule = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
    let sampling = DiscreteModelSampling::sdxl(&schedule);
    let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
    let prior = wave(&[1, 4, 8, 8], 0.19, 8.0);
    let batched_embed = Tensor::cat(&[&f.cond_embed, &f.cond_embed], 0).unwrap();
    for (cfg, conditioning, pooled, time_ids, cond_embed) in [
        (1.0, &f.positive, &f.pooled, &f.time_ids, &f.cond_embed),
        (
            5.0,
            &f.batched,
            &f.batched_pooled,
            &f.batched_time_ids,
            &batched_embed,
        ),
    ] {
        let cc = ControlContext {
            controlnet: &f.controlnet,
            cond_embed: cond_embed.clone(),
            scale: 0.9,
        };
        let curated = |nag: Option<&NagText>| {
            denoise_curated_nag(
                &f.unet,
                Some("euler"),
                &sampling,
                &sigmas,
                prior.clone(),
                conditioning,
                pooled,
                time_ids,
                cfg,
                DType::F32,
                5,
                &CancelFlag::new(),
                &mut |_| {},
                None,
                std::slice::from_ref(&cc),
                conditioning,
                nag,
            )
        };
        // NAG off is the pre-NAG `denoise_curated` call, bit for bit.
        let oracle = __model_proof_output!(denoise_curated(
            &f.unet,
            Some("euler"),
            &sampling,
            &sigmas,
            prior.clone(),
            conditioning,
            pooled,
            time_ids,
            cfg,
            DType::F32,
            5,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            std::slice::from_ref(&cc),
            conditioning,
        ))
        .unwrap();
        assert_eq!(values(&curated(None).unwrap()), values(&oracle));
        if cfg > 1.0 {
            assert!(matches!(
                curated(Some(&nag)),
                Err(CandleError::Unsupported(_))
            ));
        } else {
            let guided = curated(Some(&nag)).unwrap();
            moved(&guided, &oracle, "control curated");
            close(
                &curated(Some(&same)).unwrap(),
                &oracle,
                1e-4,
                "control curated: a negative equal to the positive",
            );
        }
    }

    // Lightning trailing Euler.
    let (seed, width, height, steps) = (23, 64, 64, 4);
    let lightning = |nag: Option<&NagText>| {
        denoise_lightning_control(
            &f.unet,
            &f.positive,
            &f.pooled,
            &f.time_ids,
            controls,
            nag,
            DType::F32,
            seed,
            width,
            height,
            &Device::Cpu,
            steps,
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
        )
    };
    let oracle = __model_proof_output!(legacy_lightning::denoise_lightning_control(
        &f.unet,
        &f.positive,
        &f.pooled,
        &f.time_ids,
        controls,
        seed,
        width,
        height,
        &Device::Cpu,
        steps,
        &CancelFlag::new(),
        &mut |_| {},
        &PreviewSink::default(),
    ))
    .unwrap();
    let unguided = lightning(None).unwrap();
    assert_eq!(values(&unguided), values(&oracle));
    let guided = __model_proof_output!(lightning(Some(&nag))).unwrap();
    moved(&guided, &unguided, "control lightning");
    close(
        &lightning(Some(&same)).unwrap(),
        &unguided,
        1e-4,
        "control lightning: a negative equal to the positive",
    );

    // The two-caption reference: the same Lightning schedule, with the ControlNet fed the positive
    // caption and the UNet's text cross-attention guided against the bound negative.
    struct Reference<'a> {
        f: &'a Fixture,
        cc: &'a ControlContext<'a>,
        nag: &'a NagText,
    }
    impl crate::pipeline::SdxlLightningForward for Reference<'_> {
        fn predict_eps(
            &self,
            input: &Tensor,
            timestep: f64,
            _step_index: usize,
        ) -> candle_gen::Result<Tensor> {
            let residuals = self.cc.controlnet.forward(
                input,
                &self.cc.cond_embed,
                timestep,
                &self.f.positive,
                &self.f.pooled,
                &self.f.time_ids,
                self.cc.scale,
            )?;
            Ok(self.f.unet.forward_instantid_nag(
                input,
                timestep,
                &self.f.positive,
                &self.f.pooled,
                &self.f.time_ids,
                Some(&residuals.down),
                Some(&residuals.mid),
                Some(self.nag),
            )?)
        }
    }
    let policy = crate::pipeline::lightning_policy(steps).unwrap();
    let reference = crate::pipeline::run_lightning_with_forward(
        crate::denoise::seeded_sigma_prior(
            seed,
            width,
            height,
            policy.init_noise_scale(),
            &Device::Cpu,
        )
        .unwrap(),
        &policy,
        DType::F32,
        Reference {
            f: &f,
            cc: &cc,
            nag: &nag,
        },
        &CancelFlag::new(),
        None,
        &mut |_| {},
        &PreviewSink::default(),
    )
    .unwrap();
    close(
        &guided,
        &reference,
        1e-5,
        "control lightning: two-caption oracle",
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED nag_route_proofs::control_nag_guides_the_text_and_leaves_the_controlnet_unguided"
    );
}
