//! SDXL tile-ControlNet img2img provider for the image-detail utility.
//!
//! The registered SDXL generator deliberately remains txt2img-only. Image detail is a bespoke
//! worker route: it VAE-encodes one source tile, uses that same-sized tile (or another caller-supplied
//! image) as a diffusers SDXL ControlNet condition, denoises the strength-truncated ancestral
//! schedule, and decodes one refined image. Keeping this surface explicit prevents the generic
//! descriptor from advertising arbitrary ControlNet requests that this provider does not implement.

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::imageops::resize_lanczos_u8;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::{
    AdapterSpec, Image, LoadSpec, MemoryRunContext, PreviewSink, Progress, WeightsSource,
};
use candle_gen::{CandleError, Result, STEP_RNG_SALT};
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::conditioning::SdxlConditioner;
use crate::denoise::{
    decode_image_with_tiling, denoise_ip_multi_control_nag, preprocess_control_image,
    text_time_ids, ControlContext, Denoiser,
};
use crate::loaders::{
    load_instantid_unet_with_adapters, load_sdxl_controlnet, load_sdxl_vae, load_sdxl_vae_encoder,
};
use crate::sampler::EulerAncestralSampler;
use crate::unet::{ControlNet, UNet2DConditionModel, VaeMomentsEncoder};
use crate::{SdxlArtifactSeal, SdxlVaeDecoder, SIZE_MULTIPLE};

const DTYPE: DType = DType::F16;

/// Caller-staged components for one SDXL-family tile detail model.
pub struct SdxlDetailPaths {
    /// SDXL, RealVisXL, or Illustrious diffusers snapshot root.
    pub sdxl_base: PathBuf,
    pub tokenizer_clip_l: WeightsSource,
    pub tokenizer_clip_bigg: WeightsSource,
    pub vae_fp16_fix: WeightsSource,
    /// The diffusers SDXL tile ControlNet checkpoint.
    pub tile_controlnet: WeightsSource,
    /// Optional user SDXL-family adapters, applied to the UNet with per-file apply-or-reject.
    pub adapters: Vec<AdapterSpec>,
}

/// One source-tile refinement request.
#[derive(Clone)]
pub struct SdxlDetailRequest {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance: f32,
    /// Fraction of the ancestral schedule used for the img2img denoise.
    pub strength: f32,
    pub control_scale: f32,
    pub seed: u64,
    pub cancel: CancelFlag,
    pub preview: PreviewSink,
    /// Normalized Attention Guidance on the UNet's text cross-attention (`None` or an inactive
    /// setting = off, the ordinary refinement). NAG replaces classifier-free guidance (`guidance`
    /// must be 1.0); the tile ControlNet reads the positive caption only and stays unguided.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
}

impl Default for SdxlDetailRequest {
    fn default() -> Self {
        Self {
            prompt: "ultra detailed, sharp focus, fine texture, high quality".to_owned(),
            negative: "blurry, soft, lowres, smooth, plastic".to_owned(),
            width: 1024,
            height: 1024,
            steps: 24,
            guidance: 5.0,
            strength: 0.55,
            control_scale: 0.7,
            seed: 7,
            cancel: CancelFlag::default(),
            preview: PreviewSink::default(),
            nag: None,
        }
    }
}

/// Loaded SDXL img2img + tile-ControlNet stack.
pub struct SdxlDetail {
    conditioner: SdxlConditioner,
    unet: UNet2DConditionModel,
    vae: SdxlVaeDecoder,
    vae_encoder: VaeMomentsEncoder,
    controlnet: ControlNet,
    sampler: EulerAncestralSampler,
    device: Device,
    memory_admission: Option<(SdxlArtifactSeal, MemoryRunContext)>,
    /// The UNet loader applied this selected stack or refused the load. It does not retain a
    /// byte-bound receipt of the targets and strengths that ran.
    unobserved_adapter_count: usize,
}

impl SdxlDetail {
    /// The request-wide CLIP window count the conditioner encodes `prompt` and `negative` at
    /// (tokenizers only), for the NAG price (SW-7522).
    pub(crate) fn common_window_count(&self, prompt: &str, negative: &str) -> Result<usize> {
        self.conditioner.common_window_count(prompt, negative)
    }

    pub fn load(paths: &SdxlDetailPaths) -> Result<Self> {
        let device = candle_gen::default_device()?;
        let root = paths.sdxl_base.as_path();
        let conditioner = SdxlConditioner::load(
            root,
            &device,
            DTYPE,
            &paths.tokenizer_clip_l,
            &paths.tokenizer_clip_bigg,
        )?;
        let unet = load_instantid_unet_with_adapters(root, &device, DTYPE, &paths.adapters)?;
        let vae = load_sdxl_vae(&paths.vae_fp16_fix, &device, DTYPE)?;
        let vae_encoder = load_sdxl_vae_encoder(&paths.vae_fp16_fix, &device, DTYPE)?;
        let controlnet = load_sdxl_controlnet(&paths.tile_controlnet, &device, DTYPE)?;
        Ok(Self {
            conditioner,
            unet,
            vae,
            vae_encoder,
            controlnet,
            sampler: EulerAncestralSampler::sdxl(),
            device,
            memory_admission: None,
            unobserved_adapter_count: paths.adapters.len(),
        })
    }

    /// Load from the exact selector-authorized base/tile-ControlNet/component/adapter assembly.
    pub fn load_admitted(
        paths: &SdxlDetailPaths,
        spec: &LoadSpec,
        context: MemoryRunContext,
    ) -> Result<Self> {
        crate::memory_strategy::validate_detail_spec(paths, spec)?;
        let seal = SdxlArtifactSeal::capture_for(spec, crate::SdxlSurface::Bespoke)?;
        crate::memory_strategy::validate_context(seal.contract(), &context, &seal)?;
        crate::memory_strategy::validate_bespoke_context(&context)?;
        let mut model = Self::load(paths)?;
        model.memory_admission = Some((seal, context));
        Ok(model)
    }

    /// Refine `source` while using `control` as the SDXL tile-ControlNet condition.
    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &SdxlDetailRequest,
        source: &Image,
        control: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        capture_detail_execution(&req.cancel, self.unobserved_adapter_count, || {
            let image = self
                .generate(req, source, control, &mut report_progress)
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok(candle_gen::gen_core::GenerationOutput::Images(vec![image]))
        })
    }

    pub fn generate(
        &self,
        req: &SdxlDetailRequest,
        source: &Image,
        control: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        validate_detail_request(req, source, control)?;
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let memory = if let Some((seal, context)) = &self.memory_admission {
            crate::memory_strategy::validate_bespoke_request(
                seal,
                context,
                req.width,
                req.height,
                1,
                false,
                "image_detail",
            )?;
            seal.contract().generation_memory(&context.selection)
        } else {
            None
        };
        let _attention = crate::enter_attention_memory(memory);

        let cfg_on = req.guidance > 1.0;
        candle_gen::execution::policy("sdxl/detail_provider/cfg_on", format!("{cfg_on:?}").into());
        let (conditioning, pooled, nag) = self.conditioner.encode_guided(
            &req.prompt,
            &req.negative,
            cfg_on,
            req.nag.as_ref(),
            "sdxl_detail",
        )?;
        let batch = conditioning.dim(0)?;
        let time_ids = text_time_ids(batch, &self.device, DTYPE)?;

        let x0 = self.encode_source(source, req.width, req.height)?;
        let (_, channels, latent_h, latent_w) = x0.dims4()?;
        let strength =
            candle_gen::execution::f64_policy("sdxl/detail_strength", req.strength as f64);
        let start_time = self.sampler.max_time() * strength;
        let mut init_rng = StdRng::seed_from_u64(candle_gen::execution::seed(
            "sdxl/detail_provider",
            req.seed,
        ));
        let init_noise = candle_gen::seeded_noise_nchw(
            &mut init_rng,
            channels,
            latent_h,
            latent_w,
            &self.device,
        )?;
        let x_t = self.sampler.add_noise(&x0, &init_noise, start_time)?;

        let control = preprocess_control_image(control, req.width, req.height, &self.device)?
            .to_dtype(DTYPE)?;
        let control = if cfg_on {
            Tensor::cat(&[&control, &control], 0)?
        } else {
            control
        };
        let control_ctx = ControlContext {
            controlnet: &self.controlnet,
            cond_embed: self.controlnet.embed_cond(&control)?,
            scale: candle_gen::execution::f64_policy(
                "sdxl/detail_control_scale",
                req.control_scale as f64,
            ),
        };

        let effective_steps = ancestral_strength_steps(req.steps, req.strength);
        let steps = self.sampler.timesteps(effective_steps, start_time);
        let denoiser = Denoiser {
            unet: &self.unet,
            sampler: &self.sampler,
        };
        let mut step_rng = StdRng::seed_from_u64(candle_gen::execution::seed(
            "sdxl/detail_provider",
            req.seed.wrapping_add(STEP_RNG_SALT),
        ));
        // The tile ControlNet cross-attends to the positive caption (`conditioning`); NAG guides only
        // the UNet's text cross-attention.
        let latents = denoise_ip_multi_control_nag(
            &denoiser,
            x_t,
            &conditioning,
            &pooled,
            &time_ids,
            req.guidance as f64,
            &steps,
            &mut step_rng,
            &req.cancel,
            on_progress,
            &req.preview,
            std::slice::from_ref(&control_ctx),
            &conditioning,
            nag.as_ref(),
        )?;
        on_progress(Progress::Decoding);
        let tiling = crate::denoise::decode_tiling(memory)?;
        decode_image_with_tiling(&self.vae, &latents, None, Some(&req.cancel), tiling)
    }

    fn encode_source(&self, source: &Image, width: u32, height: u32) -> Result<Tensor> {
        let (source_w, source_h) = (source.width as usize, source.height as usize);
        let expected =
            candle_gen::gen_core::imageops::checked_image_buffer_len(source_w, source_h, 3)
                .unwrap_or(usize::MAX);
        if source.pixels.len() != expected {
            return Err(CandleError::Msg(format!(
                "sdxl detail: source pixel buffer {} != {source_w}x{source_h}x3",
                source.pixels.len()
            )));
        }
        let (target_w, target_h) = (width as usize, height as usize);
        let resized = resize_lanczos_u8(&source.pixels, source_h, source_w, target_h, target_w)?;
        let data: Vec<f32> = resized.iter().map(|&value| value / 127.5 - 1.0).collect();
        let hwc = Tensor::from_vec(data, (target_h, target_w, 3), &self.device)?;
        let nchw = hwc
            .permute((2, 0, 1))?
            .unsqueeze(0)?
            .contiguous()?
            .to_dtype(DTYPE)?;
        self.vae_encoder.encode_mean(&nchw)
    }
}

/// A selected adapter stack is not an installation receipt. Keep this fact in the same attempt as
/// the bespoke detail output so an adapted completion cannot claim a resolved execution identity.
fn capture_detail_execution(
    cancel: &CancelFlag,
    unobserved_adapter_count: usize,
    body: impl FnOnce() -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationOutput>,
) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
    candle_gen::execution::capture_direct(&crate::descriptor(), cancel, || {
        candle_gen::execution::unobserved_adapters(unobserved_adapter_count, "SdxlDetail");
        candle_gen::execution::policy("direct_route", "sdxl/detail_provider/generate".into());
        body()
    })
}

/// Match the authoritative MLX img2img schedule: strength selects a truncated prefix length.
/// Rust's float-to-integer cast floors finite non-negative values, which is deliberate here.
pub(crate) fn ancestral_strength_steps(steps: usize, strength: f32) -> usize {
    (steps as f32 * strength) as usize
}

fn validate_detail_request(req: &SdxlDetailRequest, source: &Image, control: &Image) -> Result<()> {
    if req.steps == 0 {
        return Err(CandleError::Msg(
            "sdxl detail: steps must be at least 1".to_owned(),
        ));
    }
    if req.width == 0
        || req.height == 0
        || !req.width.is_multiple_of(SIZE_MULTIPLE)
        || !req.height.is_multiple_of(SIZE_MULTIPLE)
    {
        return Err(CandleError::Msg(format!(
            "sdxl detail: width/height must be nonzero multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if !req.guidance.is_finite() || req.guidance < 1.0 {
        return Err(CandleError::Msg(
            "sdxl detail: guidance must be finite and at least 1".to_owned(),
        ));
    }
    if !req.strength.is_finite() || !(0.0..=1.0).contains(&req.strength) {
        return Err(CandleError::Msg(
            "sdxl detail: strength must be finite and in [0, 1]".to_owned(),
        ));
    }
    if !req.control_scale.is_finite() || req.control_scale < 0.0 {
        return Err(CandleError::Msg(
            "sdxl detail: control_scale must be finite and non-negative".to_owned(),
        ));
    }
    for (name, image) in [("source", source), ("control", control)] {
        let expected = candle_gen::gen_core::imageops::checked_image_buffer_len(
            image.width as usize,
            image.height as usize,
            3,
        )
        .unwrap_or(usize::MAX);
        if image.pixels.len() != expected {
            return Err(CandleError::Msg(format!(
                "sdxl detail: {name} pixel buffer {} != {}x{}x3",
                image.pixels.len(),
                image.width,
                image.height
            )));
        }
    }
    if (control.width, control.height) != (req.width, req.height) {
        return Err(CandleError::Msg(format!(
            "sdxl detail: control image is {}x{} but request is {}x{}",
            control.width, control.height, req.width, req.height
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::generator::ExecutionIdentity;

    fn fake_completed_detail(
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationOutput> {
        candle_gen::execution::rng_scheme("sdxl-detail-report-fixture");
        candle_gen::execution::draw("initial_noise", 7, 0);
        candle_gen::execution::without_schedule("fixture", "single-step", "ancestral");
        candle_gen::execution::runtime(&Device::Cpu, DType::F32);
        Ok(candle_gen::gen_core::GenerationOutput::Images(vec![
            Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            },
        ]))
    }

    #[test]
    fn detail_report_refuses_adapted_completion_and_clears_on_clean_retry() {
        let cancel = CancelFlag::default();
        let adapted = capture_detail_execution(&cancel, 2, fake_completed_detail).unwrap();
        let ExecutionIdentity::Unavailable { reason } = adapted.execution else {
            panic!("an adapted detail output needs an installation receipt")
        };
        assert_eq!(reason.code, "candle_execution_observation_incomplete");
        assert!(reason
            .missing_facts
            .iter()
            .any(|fact| fact.contains("selected adapter count 2")));

        let clean = capture_detail_execution(&cancel, 0, fake_completed_detail).unwrap();
        assert!(matches!(
            clean.execution,
            ExecutionIdentity::Resolved { .. }
        ));
    }

    fn image(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            pixels: vec![127; (width * height * 3) as usize],
        }
    }

    #[test]
    fn detail_contract_accepts_exact_tile_and_rejects_silent_drops() {
        let source = image(64, 64);
        let control = image(64, 64);
        let mut req = SdxlDetailRequest {
            width: 64,
            height: 64,
            ..Default::default()
        };
        validate_detail_request(&req, &source, &control).unwrap();

        req.steps = 0;
        assert!(validate_detail_request(&req, &source, &control)
            .unwrap_err()
            .to_string()
            .contains("steps"));
        req.steps = 1;
        req.strength = f32::NAN;
        assert!(validate_detail_request(&req, &source, &control).is_err());
        req.strength = 0.5;
        req.control_scale = f32::INFINITY;
        assert!(validate_detail_request(&req, &source, &control).is_err());
        req.control_scale = 0.7;
        assert!(validate_detail_request(&req, &source, &image(56, 64))
            .unwrap_err()
            .to_string()
            .contains("control image"));
    }

    #[test]
    fn detail_contract_allows_resized_source_but_requires_valid_rgb() {
        let req = SdxlDetailRequest {
            width: 64,
            height: 64,
            ..Default::default()
        };
        validate_detail_request(&req, &image(32, 48), &image(64, 64)).unwrap();
        let bad = Image {
            width: 32,
            height: 48,
            pixels: vec![0; 3],
        };
        assert!(validate_detail_request(&req, &bad, &image(64, 64))
            .unwrap_err()
            .to_string()
            .contains("source pixel buffer"));
    }

    #[test]
    fn detail_strength_schedule_truncates_like_mlx() {
        assert_eq!(ancestral_strength_steps(30, 0.55), 16);
        assert_eq!(ancestral_strength_steps(30, 0.0), 0);
        assert_eq!(ancestral_strength_steps(30, 1.0), 30);
        assert_eq!(ancestral_strength_steps(1, 0.999), 0);
    }
}
