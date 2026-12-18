//! Route-level Normalized Attention Guidance proofs for the Kolors IP-Adapter and pose ControlNet
//! routes, on a tiny synthetic vendored UNet, `encoder_hid_proj` pair and ControlNet with fixed
//! weights. A child of [`crate::control`] so the pre-NAG control oracle reads its denoise phase.
//!
//! Each proof shows, for the route's native leading-Euler denoise and its curated path:
//! - NAG off is bit-identical to the verbatim pre-NAG code (copied below as the oracle);
//! - the negative caption's raw ChatGLM3 context is projected by the UNet's own `encoder_hid_proj`
//!   (an unprojected context cannot be bound), and NAG on reproduces an independent oracle that
//!   evaluates the UNet's target latent rows against the projected positive and negative captions;
//! - a negative caption equal to the positive reproduces the unguided render, a distinct one moves it;
//! - the IP image tokens and the ControlNet (fed its own projection of the positive caption) stay
//!   outside the guidance;
//! - NAG is refused alongside CFG.
//!
//! The attention-level two-branch identity is proven by
//! `candle-gen-sdxl/unet::attention::nag_tests::nag_guides_only_the_text_cross_attention`. These
//! proofs are gated from ordinary CI and registered in `scripts/ci/model-inference-proofs.json`.

use candle_gen::candle_core::{DType, Device, Module, Tensor};
use candle_gen::candle_nn::{self as nn, Linear, VarBuilder, VarMap};
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::{AlphaSchedule, DiscreteModelSampling};
use candle_gen::gen_core::{NagConfig, PreviewSink, Progress};
use candle_gen::quant::{DenseLinear, QLinear};
use candle_gen::{CandleError, Result};
use candle_gen_sdxl::{
    denoise_curated, denoise_curated_nag, BlockConfig, ControlContext, ControlNet,
    ControlNetConfig, NagText, UNet2DConditionModel, UNet2DConditionModelConfig,
};

use super::{denoise_control_native, ControlDenoisePhase, ControlDenoiseText};
use crate::ip_provider::{denoise_ip_native, IpDenoiseText};
use crate::pipeline::project_nag_text;
use crate::sampler::{KolorsEulerSampler, KolorsLeadingEulerForward};

/// The tiny stand-in for the ChatGLM3 context width (4096 in Kolors).
const CONTEXT_DIM: usize = 24;
/// The tiny stand-in for the UNet cross-attention width (2048 in Kolors).
const CROSS_DIM: usize = 16;
const ADD_TIME_DIM: usize = 8;
/// pooled (16) + time_ids (2) * 8.
const PROJ_DIM: usize = 32;
const STEPS: usize = 4;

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

/// Replace every variable's random initialization with a fixed wave: fan-in-scaled projections and
/// convolutions, unit-centred normalization gains, small biases.
fn fix_weights(varmap: &VarMap) {
    let vars = candle_gen::lock_recover(varmap.data());
    let mut names: Vec<&String> = vars.keys().collect();
    names.sort();
    for (index, name) in names.into_iter().enumerate() {
        let var = &vars[name];
        let n = var.elem_count();
        let step = 0.07 + index as f32 * 0.013;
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

/// The tiny Kolors denoise stack: the vendored UNet with its `encoder_hid_proj`, the pose ControlNet
/// with its own projection, four IP-Adapter K/V pairs, and the raw (unprojected) caption contexts.
struct Fixture {
    phase: ControlDenoisePhase,
    cond_embed: Tensor,
    /// Raw single-row positive and negative ChatGLM3 contexts and their pooled/time ids.
    positive_raw: Tensor,
    negative_raw: Tensor,
    pooled: Tensor,
    time_ids: Tensor,
    /// The raw CFG-batched `[negative, positive]` context for the CFG-on bypass checks.
    batched_raw: Tensor,
    batched_pooled: Tensor,
    batched_time_ids: Tensor,
    /// The IP image tokens: one row (CFG off) and the CFG-batched pair.
    ip_tokens: Tensor,
    batched_ip_tokens: Tensor,
}

fn fixture() -> Fixture {
    let device = Device::Cpu;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let mut unet = UNet2DConditionModel::new(vb.pp("unet"), 4, 4, false, unet_cfg())
        .unwrap()
        .with_add_embedding(vb.pp("unet"), ADD_TIME_DIM, PROJ_DIM)
        .unwrap();
    let encoder_hid_proj = nn::linear(CONTEXT_DIM, CROSS_DIM, vb.pp("encoder_hid_proj")).unwrap();
    let cn_encoder_hid_proj =
        nn::linear(CONTEXT_DIM, CROSS_DIM, vb.pp("cn_encoder_hid_proj")).unwrap();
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
    // inner = 64 for every cross-attention; K/V map the token width (16) to it.
    let pairs = (0..4)
        .map(|i| {
            let step = 0.05 + i as f32 * 0.02;
            (
                Linear::new(wave(&[64, CROSS_DIM], step, 0.25), None),
                Linear::new(wave(&[64, CROSS_DIM], step + 0.01, 0.25), None),
            )
        })
        .collect();
    unet.install_ip_adapter(pairs).unwrap();
    let cond_embed = controlnet
        .embed_cond(&wave(&[1, 3, 64, 64], 0.013, 0.5).affine(1.0, 0.5).unwrap())
        .unwrap();
    let positive_raw = wave(&[1, 5, CONTEXT_DIM], 0.21, 0.8);
    let uncond_raw = wave(&[1, 5, CONTEXT_DIM], 0.47, 0.8);
    let pooled = wave(&[1, CROSS_DIM], 0.33, 0.6);
    let time_ids = wave(&[1, 2], 0.9, 0.4);
    let ip_tokens = wave(&[1, 3, CROSS_DIM], 0.37, 0.8);
    Fixture {
        phase: ControlDenoisePhase {
            encoder_hid_proj: QLinear::Dense(DenseLinear::Linear(encoder_hid_proj)),
            unet,
            cn_encoder_hid_proj,
            controlnet,
        },
        cond_embed,
        batched_raw: Tensor::cat(&[&uncond_raw, &positive_raw], 0).unwrap(),
        batched_pooled: Tensor::cat(&[&pooled.affine(0.5, 0.0).unwrap(), &pooled], 0).unwrap(),
        batched_time_ids: Tensor::cat(&[&time_ids, &time_ids], 0).unwrap(),
        batched_ip_tokens: Tensor::cat(&[&ip_tokens.zeros_like().unwrap(), &ip_tokens], 0).unwrap(),
        positive_raw,
        negative_raw: wave(&[1, 7, CONTEXT_DIM], 0.59, 0.8),
        pooled,
        time_ids,
        ip_tokens,
    }
}

/// A strong, unclipped setting so the guidance is visible through the tiny UNet.
fn nag_config() -> NagConfig {
    NagConfig {
        negative_prompt: "blurry".into(),
        phi: 4.0,
        tau: 20.0,
        alpha: 1.0,
    }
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
        "{what}: must move the render (max |diff| {diff})"
    );
}

fn prior() -> Tensor {
    wave(&[1, 4, 8, 8], 0.19, 6.0)
}

/// The two-caption reference forward: an optional ControlNet fed `cn_context` (the positive caption's
/// ControlNet projection), then the UNet with its target latent rows guided against `nag`.
struct Reference<'a> {
    unet: &'a UNet2DConditionModel,
    control: Option<(&'a ControlNet, &'a Tensor, &'a Tensor)>,
    projected: &'a Tensor,
    pooled: &'a Tensor,
    time_ids: &'a Tensor,
    nag: &'a NagText,
}

impl KolorsLeadingEulerForward for Reference<'_> {
    fn predict_eps(&self, model_in: &Tensor, timestep: f64, _step_index: usize) -> Result<Tensor> {
        let residuals = self
            .control
            .map(|(controlnet, cond_embed, cn_context)| {
                controlnet.forward(
                    model_in,
                    cond_embed,
                    timestep,
                    cn_context,
                    self.pooled,
                    self.time_ids,
                    0.9,
                )
            })
            .transpose()?;
        Ok(self.unet.forward_instantid_nag(
            model_in,
            timestep,
            self.projected,
            self.pooled,
            self.time_ids,
            residuals.as_ref().map(|r| r.down.as_slice()),
            residuals.as_ref().map(|r| &r.mid),
            Some(self.nag),
        )?)
    }
}

fn reference(forward: Reference<'_>) -> Tensor {
    crate::sampler::run_leading_euler(
        &KolorsEulerSampler::new(STEPS).unwrap(),
        prior(),
        false,
        1.0,
        forward,
        &CancelFlag::new(),
        None,
        &mut |_| {},
        &PreviewSink::default(),
    )
    .unwrap()
}

/// The pre-NAG native denoise of `ip_provider`, verbatim.
#[allow(clippy::too_many_arguments)]
fn legacy_denoise_ip_native(
    sampler: &KolorsEulerSampler,
    latents: Tensor,
    unet: &UNet2DConditionModel,
    projected: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    use_guide: bool,
    guidance: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Tensor> {
    struct IpForward<'a> {
        unet: &'a UNet2DConditionModel,
        projected: &'a Tensor,
        pooled: &'a Tensor,
        time_ids: &'a Tensor,
    }
    impl crate::sampler::KolorsLeadingEulerForward for IpForward<'_> {
        fn predict_eps(
            &self,
            model_in: &Tensor,
            timestep: f64,
            _step_index: usize,
        ) -> Result<Tensor> {
            Ok(self.unet.forward_instantid(
                model_in,
                timestep,
                self.projected,
                self.pooled,
                self.time_ids,
                None,
                None,
            )?)
        }
    }
    crate::sampler::run_leading_euler(
        sampler,
        latents,
        use_guide,
        guidance,
        IpForward {
            unet,
            projected,
            pooled,
            time_ids,
        },
        cancel,
        None,
        on_progress,
        preview,
    )
}

/// The pre-NAG native denoise of `control`, verbatim.
#[allow(clippy::too_many_arguments)]
fn legacy_denoise_control_native(
    sampler: &KolorsEulerSampler,
    latents: Tensor,
    denoise: &ControlDenoisePhase,
    cond_embed: &Tensor,
    cn_context: &Tensor,
    projected: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    control_scale: f64,
    use_guide: bool,
    guidance: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Tensor> {
    struct ControlForward<'a> {
        denoise: &'a ControlDenoisePhase,
        cond_embed: &'a Tensor,
        cn_context: &'a Tensor,
        projected: &'a Tensor,
        pooled: &'a Tensor,
        time_ids: &'a Tensor,
        control_scale: f64,
    }
    impl crate::sampler::KolorsLeadingEulerForward for ControlForward<'_> {
        fn predict_eps(
            &self,
            model_in: &Tensor,
            timestep: f64,
            _step_index: usize,
        ) -> Result<Tensor> {
            let residuals = self.denoise.controlnet.forward(
                model_in,
                self.cond_embed,
                timestep,
                self.cn_context,
                self.pooled,
                self.time_ids,
                self.control_scale,
            )?;
            Ok(self.denoise.unet.forward_instantid(
                model_in,
                timestep,
                self.projected,
                self.pooled,
                self.time_ids,
                Some(residuals.down.as_slice()),
                Some(&residuals.mid),
            )?)
        }
    }
    crate::sampler::run_leading_euler(
        sampler,
        latents,
        use_guide,
        guidance,
        ControlForward {
            denoise,
            cond_embed,
            cn_context,
            projected,
            pooled,
            time_ids,
            control_scale,
        },
        cancel,
        None,
        on_progress,
        preview,
    )
}

/// The production native IP denoise over the fixture's single-row text (CFG off).
fn ip_native(
    unet: &UNet2DConditionModel,
    projected: &Tensor,
    f: &Fixture,
    nag: Option<&NagText>,
) -> Result<Tensor> {
    denoise_ip_native(
        &KolorsEulerSampler::new(STEPS).unwrap(),
        prior(),
        IpDenoiseText {
            unet,
            projected,
            pooled: &f.pooled,
            time_ids: &f.time_ids,
            nag,
        },
        false,
        1.0,
        &CancelFlag::new(),
        &mut |_| {},
        &PreviewSink::default(),
    )
}

/// `kolors_ip_adapter` / `candle_kolors_ipadapter`: the native leading-Euler and curated IP denoise.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ip_adapter_nag_projects_the_negative_and_leaves_the_ip_tokens_unguided() {
    // The IP route's UNet is the fixture's; the proof sets and clears its IP tokens, so it takes it
    // out of the (here unused) control phase.
    let mut f = fixture();
    let placeholder = VarMap::new();
    let mut unet = std::mem::replace(
        &mut f.phase.unet,
        UNet2DConditionModel::new(
            VarBuilder::from_varmap(&placeholder, DType::F32, &Device::Cpu),
            4,
            4,
            false,
            unet_cfg(),
        )
        .unwrap(),
    );
    let f = f;
    let encoder_hid_proj = &f.phase.encoder_hid_proj;
    let projected = encoder_hid_proj.forward(&f.positive_raw).unwrap();
    let batched_projected = encoder_hid_proj.forward(&f.batched_raw).unwrap();
    let sampler = KolorsEulerSampler::new(STEPS).unwrap();

    // NAG off is the pre-NAG native denoise, bit for bit, with CFG off and on.
    for (use_guide, tokens, projected, pooled, time_ids) in [
        (false, &f.ip_tokens, &projected, &f.pooled, &f.time_ids),
        (
            true,
            &f.batched_ip_tokens,
            &batched_projected,
            &f.batched_pooled,
            &f.batched_time_ids,
        ),
    ] {
        unet.set_ip_context(Some(tokens), 0.7).unwrap();
        let guidance = if use_guide { 5.0 } else { 1.0 };
        let oracle = __model_proof_output!(legacy_denoise_ip_native(
            &sampler,
            prior(),
            &unet,
            projected,
            pooled,
            time_ids,
            use_guide,
            guidance,
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
        ))
        .unwrap();
        let ip = |nag: Option<&NagText>| {
            denoise_ip_native(
                &sampler,
                prior(),
                IpDenoiseText {
                    unet: &unet,
                    projected,
                    pooled,
                    time_ids,
                    nag,
                },
                use_guide,
                guidance,
                &CancelFlag::new(),
                &mut |_| {},
                &PreviewSink::default(),
            )
        };
        assert_eq!(values(&ip(None).unwrap()), values(&oracle));
        if use_guide {
            let nag = project_nag_text(
                "kolors_ip_adapter",
                encoder_hid_proj,
                &f.negative_raw,
                &nag_config(),
            )
            .unwrap();
            assert!(matches!(ip(Some(&nag)), Err(CandleError::Unsupported(_))));
        }
    }

    // NAG on: the single-row prompt and the single-row IP tokens.
    let bind = |raw: &Tensor| {
        project_nag_text("kolors_ip_adapter", encoder_hid_proj, raw, &nag_config()).unwrap()
    };
    let nag = bind(&f.negative_raw);
    unet.set_ip_context(Some(&f.ip_tokens), 0.7).unwrap();
    let unguided = ip_native(&unet, &projected, &f, None).unwrap();
    let guided = __model_proof_output!(ip_native(&unet, &projected, &f, Some(&nag))).unwrap();
    moved(&guided, &unguided, "ip: NAG");
    // The negative is the projected raw context: an unprojected ChatGLM3 context cannot be bound.
    let raw = NagText::new("kolors_ip_adapter", f.negative_raw.clone(), nag_config());
    assert!(ip_native(&unet, &projected, &f, Some(&raw)).is_err());
    close(
        &ip_native(&unet, &projected, &f, Some(&bind(&f.positive_raw))).unwrap(),
        &unguided,
        1e-4,
        "ip: a negative equal to the positive",
    );
    let independent = NagText::new(
        "kolors_ip_adapter",
        encoder_hid_proj.forward(&f.negative_raw).unwrap(),
        nag_config(),
    );
    let oracle = reference(Reference {
        unet: &unet,
        control: None,
        projected: &projected,
        pooled: &f.pooled,
        time_ids: &f.time_ids,
        nag: &independent,
    });
    close(&guided, &oracle, 1e-5, "ip: two-caption oracle");

    // The curated IP path.
    let schedule = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
    let sampling = DiscreteModelSampling::sdxl(&schedule);
    let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
    let curated = |nag: Option<&NagText>| {
        denoise_curated_nag(
            &unet,
            Some("euler"),
            &sampling,
            &sigmas,
            prior(),
            &projected,
            &f.pooled,
            &f.time_ids,
            1.0,
            DType::F32,
            5,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            &[],
            &projected,
            nag,
        )
        .unwrap()
    };
    let oracle = denoise_curated(
        &unet,
        Some("euler"),
        &sampling,
        &sigmas,
        prior(),
        &projected,
        &f.pooled,
        &f.time_ids,
        1.0,
        DType::F32,
        5,
        &CancelFlag::new(),
        &mut |_| {},
        None,
        &[],
        &projected,
    )
    .unwrap();
    assert_eq!(values(&curated(None)), values(&oracle));
    moved(&curated(Some(&nag)), &oracle, "ip curated: NAG");
    close(
        &curated(Some(&bind(&f.positive_raw))),
        &oracle,
        1e-4,
        "ip curated: a negative equal to the positive",
    );

    // The IP image term contributes under NAG and stays outside the guidance: without the IP tokens
    // the guided render changes, and with a neutral negative it is the unguided render either way.
    unet.set_ip_context(None, 0.0).unwrap();
    moved(
        &guided,
        &ip_native(&unet, &projected, &f, Some(&nag)).unwrap(),
        "ip: the IP term",
    );
    close(
        &ip_native(&unet, &projected, &f, Some(&bind(&f.positive_raw))).unwrap(),
        &ip_native(&unet, &projected, &f, None).unwrap(),
        1e-4,
        "ip off: a negative equal to the positive",
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED control::nag_route_proofs::ip_adapter_nag_projects_the_negative_and_leaves_the_ip_tokens_unguided"
    );
}

/// `kolors_control` / `candle_kolors_control`: the native leading-Euler and curated pose denoise.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn control_nag_projects_the_negative_and_leaves_the_pose_controlnet_unguided() {
    let f = fixture();
    let phase = &f.phase;
    let projected = phase.encoder_hid_proj.forward(&f.positive_raw).unwrap();
    let cn_context = phase.cn_encoder_hid_proj.forward(&f.positive_raw).unwrap();
    let batched_projected = phase.encoder_hid_proj.forward(&f.batched_raw).unwrap();
    let batched_cn_context = phase.cn_encoder_hid_proj.forward(&f.batched_raw).unwrap();
    let batched_embed = Tensor::cat(&[&f.cond_embed, &f.cond_embed], 0).unwrap();
    let sampler = KolorsEulerSampler::new(STEPS).unwrap();
    let scale = 0.9;

    // NAG off is the pre-NAG native denoise, bit for bit, with CFG off and on.
    for (use_guide, cond_embed, cn_context, projected, pooled, time_ids) in [
        (
            false,
            &f.cond_embed,
            &cn_context,
            &projected,
            &f.pooled,
            &f.time_ids,
        ),
        (
            true,
            &batched_embed,
            &batched_cn_context,
            &batched_projected,
            &f.batched_pooled,
            &f.batched_time_ids,
        ),
    ] {
        let guidance = if use_guide { 5.0 } else { 1.0 };
        let oracle = __model_proof_output!(legacy_denoise_control_native(
            &sampler,
            prior(),
            phase,
            cond_embed,
            cn_context,
            projected,
            pooled,
            time_ids,
            scale,
            use_guide,
            guidance,
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
        ))
        .unwrap();
        let control = |nag: Option<&NagText>| {
            denoise_control_native(
                &sampler,
                prior(),
                ControlDenoiseText {
                    unet: &phase.unet,
                    controlnet: &phase.controlnet,
                    cond_embed,
                    cn_context,
                    projected,
                    pooled,
                    time_ids,
                    control_scale: scale,
                    nag,
                },
                use_guide,
                guidance,
                &CancelFlag::new(),
                &mut |_| {},
                &PreviewSink::default(),
            )
        };
        assert_eq!(values(&control(None).unwrap()), values(&oracle));
        if use_guide {
            let nag = project_nag_text(
                "kolors_control",
                &phase.encoder_hid_proj,
                &f.negative_raw,
                &nag_config(),
            )
            .unwrap();
            assert!(matches!(
                control(Some(&nag)),
                Err(CandleError::Unsupported(_))
            ));
        }
    }

    let bind = |raw: &Tensor| {
        project_nag_text(
            "kolors_control",
            &phase.encoder_hid_proj,
            raw,
            &nag_config(),
        )
        .unwrap()
    };
    let nag = bind(&f.negative_raw);
    let control = |nag: Option<&NagText>| {
        denoise_control_native(
            &sampler,
            prior(),
            ControlDenoiseText {
                unet: &phase.unet,
                controlnet: &phase.controlnet,
                cond_embed: &f.cond_embed,
                cn_context: &cn_context,
                projected: &projected,
                pooled: &f.pooled,
                time_ids: &f.time_ids,
                control_scale: scale,
                nag,
            },
            false,
            1.0,
            &CancelFlag::new(),
            &mut |_| {},
            &PreviewSink::default(),
        )
    };
    let unguided = control(None).unwrap();
    let guided = __model_proof_output!(control(Some(&nag))).unwrap();
    moved(&guided, &unguided, "control: NAG");
    let raw = NagText::new("kolors_control", f.negative_raw.clone(), nag_config());
    assert!(control(Some(&raw)).is_err());
    close(
        &control(Some(&bind(&f.positive_raw))).unwrap(),
        &unguided,
        1e-4,
        "control: a negative equal to the positive",
    );
    // The ControlNet reads its own projection of the positive caption; only the UNet's text
    // cross-attention is guided, against the UNet-projected negative.
    let independent = NagText::new(
        "kolors_control",
        phase.encoder_hid_proj.forward(&f.negative_raw).unwrap(),
        nag_config(),
    );
    let oracle = reference(Reference {
        unet: &phase.unet,
        control: Some((&phase.controlnet, &f.cond_embed, &cn_context)),
        projected: &projected,
        pooled: &f.pooled,
        time_ids: &f.time_ids,
        nag: &independent,
    });
    close(&guided, &oracle, 1e-5, "control: two-caption oracle");

    // The curated pose path.
    let schedule = AlphaSchedule::scaled_linear(1000, 0.00085, 0.012);
    let sampling = DiscreteModelSampling::sdxl(&schedule);
    let sigmas = vec![8.0_f32, 4.0, 2.0, 1.0, 0.0];
    let cc = ControlContext {
        controlnet: &phase.controlnet,
        cond_embed: f.cond_embed.clone(),
        scale,
    };
    let curated = |nag: Option<&NagText>| {
        denoise_curated_nag(
            &phase.unet,
            Some("euler"),
            &sampling,
            &sigmas,
            prior(),
            &projected,
            &f.pooled,
            &f.time_ids,
            1.0,
            DType::F32,
            5,
            &CancelFlag::new(),
            &mut |_| {},
            None,
            std::slice::from_ref(&cc),
            &cn_context,
            nag,
        )
        .unwrap()
    };
    let oracle = denoise_curated(
        &phase.unet,
        Some("euler"),
        &sampling,
        &sigmas,
        prior(),
        &projected,
        &f.pooled,
        &f.time_ids,
        1.0,
        DType::F32,
        5,
        &CancelFlag::new(),
        &mut |_| {},
        None,
        std::slice::from_ref(&cc),
        &cn_context,
    )
    .unwrap();
    assert_eq!(values(&curated(None)), values(&oracle));
    moved(&curated(Some(&nag)), &oracle, "control curated: NAG");
    close(
        &curated(Some(&bind(&f.positive_raw))),
        &oracle,
        1e-4,
        "control curated: a negative equal to the positive",
    );

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED control::nag_route_proofs::control_nag_projects_the_negative_and_leaves_the_pose_controlnet_unguided"
    );
}
