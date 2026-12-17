//! Registered SDXL ControlNet path.
//!
//! The generic candle SDXL generator used to reject every `Conditioning::Control` request even
//! though this crate already carried the packed-aware vendored UNet, stock SDXL `ControlNet` loader,
//! and conditioned curated denoiser for InstantID and tile detail.  This module joins those proven
//! primitives at the registered `sdxl` boundary.  A control overlay is therefore never accepted and
//! ignored: the load spec must contain one base control checkpoint plus zero or more ordered extra
//! checkpoints, and a request must contain exactly the same number of ordered control images.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::sampling::{
    schedule_sigmas, DiscreteModelSampling, SamplerPolicy, Scheduler,
};
use candle_gen::gen_core::{
    self, AcceptedControlKinds, Conditioning, ConditioningKind, GenerationOutput,
    GenerationRequest, Generator, LoadSpec, ModelDescriptor, Progress, WeightsSource,
};
use candle_gen::{CandleError, Result};

use crate::conditioning::SdxlConditioner;
use crate::denoise::{
    decode_image_with_tiling, denoise_curated_nag, seeded_sigma_prior, text_time_ids,
    ControlContext,
};
use crate::loaders::{load_instantid_unet_with_adapters, load_sdxl_controlnet, load_sdxl_vae};
use crate::pipeline::{lightning_policy, sdxl_alpha_schedule, SdxlComponents, SdxlTokenizers};
use crate::unet::{ControlNet, ControlResiduals, UNet2DConditionModel};
use crate::{SdxlArtifactSeal, SdxlVaeDecoder, MODEL_ID, SIZE_MULTIPLE};

const DTYPE: DType = DType::F16;
const DEFAULT_STEPS: usize = 30;
const DEFAULT_GUIDANCE: f64 = 7.0;
const LIGHTNING_DEFAULT_STEPS: usize = 4;
const DEFAULT_CONTROL_SCALE: f32 = 1.0;

fn observe_component_compute(component: &str, device: &Device, dtype: DType) {
    candle_gen::execution::runtime(device, dtype);
    candle_gen::execution::policy(
        &format!("sdxl/control/{component}_compute"),
        serde_json::json!({"device": format!("{:?}", device.location()), "dtype": format!("{dtype:?}")}),
    );
}

/// Resolve the guidance actually used by the selected denoise loop. Lightning is trained and run
/// CFG-free, so an omitted value means `1.0`; ordinary SDXL retains its production default `7.0`.
/// The Lightning default is [`crate::lightning_default_guidance`], which the route also declares as
/// its NAG selected default.
fn effective_guidance(req: &GenerationRequest) -> f64 {
    req.guidance
        .or_else(|| crate::lightning_default_guidance(req))
        .unwrap_or(DEFAULT_GUIDANCE as f32) as f64
}

/// The denoise steps a request runs: Lightning's few-step default, else the ordinary SDXL default.
fn resolved_steps(req: &GenerationRequest) -> usize {
    req.steps
        .unwrap_or(if req.sampler.as_deref() == Some("lightning") {
            LIGHTNING_DEFAULT_STEPS as u32
        } else {
            DEFAULT_STEPS as u32
        }) as usize
}

/// The NAG receipt of a ControlNet render: the resolved settings over every curated or Lightning step
/// (the ControlNet branch itself stays unguided).
fn control_nag_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    let steps = resolved_steps(req);
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps as u32)))
}

/// The loaded, prompt-independent SDXL ControlNet graph.  The CLIP conditioner deliberately stays
/// outside this cache: it is loaded, used, and dropped before the UNet/control/VAE group, preserving
/// the existing staged peak-memory ordering.
#[derive(Clone)]
struct ControlComponents {
    denoise: ControlDenoiseComponents,
    vae: Arc<SdxlVaeDecoder>,
}

#[derive(Clone)]
struct ControlDenoiseComponents {
    unet: Arc<UNet2DConditionModel>,
    controls: Arc<Vec<ControlNet>>,
}

/// One request's text conditioning: the UNet/ControlNet context and pooled text (uncond-first under
/// CFG, else the prompt row), and the NAG negative text bound on the UNet text cross-attention.
struct ControlText {
    conditioning: Tensor,
    pooled: Tensor,
    nag: Option<crate::NagText>,
}

/// The registered generic SDXL ControlNet generator.  It serves ordinary SDXL-family snapshots
/// (SDXL, RealVisXL, RealVisXL Lightning routing when it selects a supported sampler, and
/// Illustrious XL) with a stock diffusers-shaped ControlNet overlay.
pub(super) struct SdxlControlGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    device: Device,
    component_paths: SdxlComponents,
    controls: Vec<WeightsSource>,
    adapters: Vec<gen_core::AdapterSpec>,
    file_pin_spec: LoadSpec,
    components: Mutex<Option<ControlComponents>>,
    conditioner: Mutex<Option<Arc<SdxlConditioner>>>,
    /// The dual CLIP tokenizers alone, cached for the NAG price (SW-7522): the conditioner above
    /// carries the CLIP weights and is dropped between staged requests, the tokenizers carry none.
    tokenizers: Mutex<Option<Arc<SdxlTokenizers>>>,
    request: Mutex<()>,
    memory_contract: Option<gen_core::MemoryProviderContract>,
    artifact_seal: Option<SdxlArtifactSeal>,
}

impl SdxlControlGenerator {
    pub(super) fn new(
        spec: &LoadSpec,
        component_paths: SdxlComponents,
        device: Device,
        artifact_seal: Option<SdxlArtifactSeal>,
    ) -> gen_core::Result<Self> {
        let root = match &spec.weights {
            WeightsSource::Dir(root) => root.clone(),
            WeightsSource::File(_) => {
                return Err(gen_core::Error::Unsupported(
                    "sdxl: ControlNet requires a diffusers snapshot directory; imported fused checkpoints do not carry the vendored add-embedding graph".into(),
                ));
            }
        };
        if spec.ip_adapter.is_some() {
            return Err(gen_core::Error::Unsupported(
                "sdxl: generic ControlNet does not combine an IP-Adapter overlay; use the dedicated provider".into(),
            ));
        }
        if spec.pid.is_some() {
            return Err(gen_core::Error::Unsupported(
                "sdxl: generic ControlNet does not support a PiD overlay".into(),
            ));
        }

        let mut controls = Vec::with_capacity(1 + spec.extra_controls.len());
        controls.push(
            spec.control
                .clone()
                .expect("control mode is constructed only when LoadSpec::control is present"),
        );
        controls.extend(spec.extra_controls.iter().cloned());

        let memory_contract = artifact_seal.as_ref().map(|seal| seal.contract().clone());
        Ok(Self {
            descriptor: control_descriptor(),
            root,
            device,
            component_paths,
            controls,
            adapters: spec.adapters.clone(),
            file_pin_spec: spec.clone(),
            components: Mutex::new(None),
            conditioner: Mutex::new(None),
            tokenizers: Mutex::new(None),
            request: Mutex::new(()),
            memory_contract,
            artifact_seal,
        })
    }

    pub(super) fn with_descriptor(mut self, descriptor: ModelDescriptor) -> Self {
        self.descriptor = descriptor;
        self
    }

    fn components(&self) -> gen_core::Result<ControlComponents> {
        let mut guard = candle_gen::lock_recover(&self.components);
        if let Some(components) = guard.as_ref() {
            return Ok(components.clone());
        }
        let built = ControlComponents {
            denoise: self.load_denoise()?,
            vae: self.load_vae()?,
        };
        *guard = Some(built.clone());
        Ok(built)
    }

    fn load_denoise(&self) -> Result<ControlDenoiseComponents> {
        crate::verify_artifacts(&self.artifact_seal)?;
        self.file_pin_spec.read_prepared_files_unchanged(|| {
            let unet =
                load_instantid_unet_with_adapters(&self.root, &self.device, DTYPE, &self.adapters)?;
            let controls = self
                .controls
                .iter()
                .map(|source| load_sdxl_controlnet(source, &self.device, DTYPE))
                .collect::<Result<Vec<_>>>()?;
            Ok(ControlDenoiseComponents {
                unet: Arc::new(unet),
                controls: Arc::new(controls),
            })
        })
    }

    fn load_vae(&self) -> Result<Arc<SdxlVaeDecoder>> {
        crate::verify_artifacts(&self.artifact_seal)?;
        self.file_pin_spec.read_prepared_files_unchanged(|| {
            let source = self.component_paths.vae_fp16_fix.as_ref().ok_or_else(|| {
                CandleError::Msg(
                    "sdxl: ControlNet snapshot requires the staged fp16-fix VAE".into(),
                )
            })?;
            Ok(Arc::new(load_sdxl_vae(source, &self.device, DTYPE)?))
        })
    }

    /// The cached dual CLIP tokenizers, loaded from the staged components on a miss.
    fn tokenizers(&self) -> gen_core::Result<Arc<SdxlTokenizers>> {
        self.file_pin_spec.read_prepared_files_unchanged(|| {
            candle_gen::cached(&self.tokenizers, || {
                Ok(Arc::new(SdxlTokenizers::load(
                    &self.component_paths.tokenizer_clip_l,
                    &self.component_paths.tokenizer_clip_bigg,
                )?))
            })
        })
    }

    fn load_conditioner(&self) -> Result<Arc<SdxlConditioner>> {
        crate::verify_artifacts(&self.artifact_seal)?;
        self.file_pin_spec.read_prepared_files_unchanged(|| {
            Ok(Arc::new(SdxlConditioner::load(
                &self.root,
                &self.device,
                DTYPE,
                &self.component_paths.tokenizer_clip_l,
                &self.component_paths.tokenizer_clip_bigg,
            )?))
        })
    }

    fn denoise_images(
        &self,
        req: &GenerationRequest,
        text: &ControlText,
        components: &ControlDenoiseComponents,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Tensor>> {
        let ControlText {
            conditioning,
            pooled,
            nag,
        } = text;
        let (conditioning, pooled, nag) = (conditioning, pooled, nag.as_ref());
        let lightning = req.sampler.as_deref() == Some("lightning");
        let guidance = effective_guidance(req);
        candle_gen::execution::policy(
            "sdxl/control_provider/guidance",
            format!("{guidance:?}").into(),
        );
        let cfg_on = !lightning && guidance > 1.0;
        candle_gen::execution::policy("sdxl/control_provider/cfg_on", format!("{cfg_on:?}").into());
        let steps = resolved_steps(req);
        let controls = self.control_requests(req).map_err(CandleError::from)?;
        let time_ids = text_time_ids(if cfg_on { 2 } else { 1 }, &self.device, DTYPE)?;
        observe_component_compute("controlnet", &self.device, DTYPE);
        observe_component_compute("unet", &self.device, DTYPE);
        let contexts = controls
            .iter()
            .zip(components.controls.iter())
            .map(|((image, scale), controlnet)| {
                let image =
                    preprocess_generic_control_image(image, req.width, req.height, &self.device)?
                        .to_dtype(DTYPE)?;
                let image = if cfg_on {
                    Tensor::cat(&[&image, &image], 0)?
                } else {
                    image
                };
                Ok(ControlContext {
                    controlnet,
                    cond_embed: controlnet.embed_cond(&image)?,
                    scale: *scale as f64,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let seed = req.seed.unwrap_or_else(gen_core::default_seed);

        let mut images = Vec::with_capacity(req.count as usize);
        crate::with_request_attention_budget(req, || -> Result<()> {
            for index in 0..req.count {
                if req.cancel.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                let image_seed = seed.wrapping_add(index as u64);
                let latents = if lightning {
                    denoise_lightning_control(
                        &components.unet,
                        conditioning,
                        pooled,
                        &time_ids,
                        &contexts,
                        nag,
                        DTYPE,
                        image_seed,
                        req.width,
                        req.height,
                        &self.device,
                        steps,
                        &req.cancel,
                        on_progress,
                        &req.preview,
                    )?
                } else {
                    let schedule = sdxl_alpha_schedule()?;
                    let sampling = DiscreteModelSampling::sdxl(&schedule);
                    let native = schedule_sigmas(Scheduler::Normal, &sampling, steps);
                    let sigmas = candle_gen::resolve_schedule(
                        req.scheduler.as_deref(),
                        &sampling,
                        steps,
                        &native,
                    );
                    let preview = crate::preview::ve_hook(&req.preview);
                    let latents = seeded_sigma_prior(
                        image_seed,
                        req.width,
                        req.height,
                        sigmas[0],
                        &self.device,
                    )?;
                    // Every ControlNet cross-attends to the positive caption (`conditioning`); NAG
                    // guides only the UNet's text cross-attention.
                    denoise_curated_nag(
                        &components.unet,
                        req.sampler.as_deref().or(Some("ddim")),
                        &sampling,
                        &sigmas,
                        latents,
                        conditioning,
                        pooled,
                        &time_ids,
                        guidance,
                        DTYPE,
                        image_seed,
                        &req.cancel,
                        on_progress,
                        Some(&preview),
                        &contexts,
                        conditioning,
                        nag,
                    )?
                };
                images.push(latents);
            }
            Ok(())
        })?;
        Ok(images)
    }

    fn decode_images(
        &self,
        req: &GenerationRequest,
        latents: &[Tensor],
        vae: &SdxlVaeDecoder,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<gen_core::Image>> {
        observe_component_compute("vae", &self.device, DTYPE);
        latents
            .iter()
            .map(|latent| {
                on_progress(Progress::Decoding);
                decode_image_with_tiling(
                    vae,
                    latent,
                    None,
                    Some(&req.cancel),
                    crate::denoise::decode_tiling(req.memory)?,
                )
            })
            .collect()
    }

    fn control_requests<'a>(
        &self,
        req: &'a GenerationRequest,
    ) -> gen_core::Result<Vec<(&'a gen_core::Image, f32)>> {
        let controls: Vec<_> = req
            .conditioning
            .iter()
            .filter_map(|conditioning| match conditioning {
                Conditioning::Control { image, scale, .. } => {
                    Some((image, scale.unwrap_or(DEFAULT_CONTROL_SCALE)))
                }
                _ => None,
            })
            .collect();
        if controls.len() != self.controls.len() {
            return Err(gen_core::Error::Msg(format!(
                "sdxl: {} Control conditioning(s) passed but the model was loaded with {} ControlNet checkpoint(s) (set LoadSpec::control + extra_controls, one per Control, in order)",
                controls.len(),
                self.controls.len()
            )));
        }
        Ok(controls)
    }
}

impl Generator for SdxlControlGenerator {
    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let output = self.generate(req, on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = control_nag_report(&self.descriptor, req)?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.adapters.len(),
                "SDXL control loaded adapters",
            );
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// The long-prompt chunker reads `77 x windows` caption rows on both NAG captions; price the
    /// exact request-wide window count from the cached tokenizers (no weights).
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        gen_core_family::sdxl_nag::clip_windowed_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
            &req.prompt,
            |prompt, negative| {
                Some(
                    self.tokenizers()
                        .and_then(|toks| Ok(toks.common_window_count(prompt, negative)? as u64)),
                )
            },
        )
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_contract.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(contract) = self.memory_contract.as_ref() else {
            return gen_core::MemorySafetyDecision::Accept;
        };
        crate::memory_strategy::safety_check(contract, context, self.artifact_seal.as_ref())
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some(contract) = self.memory_contract.as_ref() else {
            return Ok(None);
        };
        let seal = self.artifact_seal.as_ref().ok_or_else(|| {
            gen_core::Error::Unsupported("sdxl control: authoritative contract has no seal".into())
        })?;
        seal.ensure_unchanged()?;
        crate::memory_strategy::validate_context(contract, context, seal)?;
        crate::memory_strategy::prepare_admitted_execution(self.device.clone(), contract, context)
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        if req.features.low_res_start.is_some() {
            return Err(gen_core::Error::Unsupported(
                "sdxl: low_res_start conflicts with pass-0 ControlNet conditioning".into(),
            ));
        }
        self.descriptor
            .capabilities
            .validate_request(MODEL_ID, req)?;
        if req.prompt.is_empty() {
            return Err(gen_core::Error::Msg(
                "sdxl: prompt must not be empty".into(),
            ));
        }
        if req.steps == Some(0) {
            return Err(gen_core::Error::Msg(
                "sdxl: steps must be >= 1 (an explicit 0 renders undenoised noise)".into(),
            ));
        }
        if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
            return Err(gen_core::Error::Msg(format!(
                "sdxl: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
                req.width, req.height
            )));
        }
        if req.use_pid() {
            return Err(gen_core::Error::Unsupported(
                "sdxl: generic ControlNet does not support the PiD decoder".into(),
            ));
        }
        if req.control_scale.is_some() {
            return Err(gen_core::Error::Unsupported(
                "sdxl: set Control conditioning `scale` per image; request-level control_scale is not part of this ControlNet contract".into(),
            ));
        }
        if req.sampler.as_deref() == Some("lightning") {
            if req.guidance.is_some_and(|guidance| guidance > 1.0) {
                return Err(gen_core::Error::Unsupported(
                    "sdxl: ControlNet with the CFG-free `lightning` sampler requires guidance <= 1.0"
                        .into(),
                ));
            }
            if let Some(scheduler) = req.scheduler.as_deref() {
                let recognized = gen_core::sampling::Scheduler::from_name(scheduler);
                if recognized.is_some_and(|scheduler| scheduler != Scheduler::Normal) {
                    return Err(gen_core::Error::Unsupported(format!(
                        "sdxl: the `lightning` sampler uses its own fixed trailing schedule and ignores the `scheduler` axis (got `{scheduler}`)"
                    )));
                }
            }
        }
        self.control_requests(req)?;
        Ok(())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        if let Some(seal) = &self.artifact_seal {
            seal.ensure_unchanged()?;
        }
        let _request = candle_gen::lock_recover(&self.request);
        let staged = crate::staged_execution(self.file_pin_spec.offload_policy, req.memory);
        let mut effective_req = req.clone();
        effective_req.seed = Some(req.seed.unwrap_or_else(gen_core::default_seed));
        if staged {
            effective_req
                .memory
                .get_or_insert_with(|| gen_core::GenerationMemory {
                    tile_vae_decode: crate::vae_tiling_enabled(),
                    ..Default::default()
                })
                .stage_residency = true;
        }
        let req = &effective_req;
        candle_gen::residency::check_cancel(&req.cancel)?;
        let cfg_on = req.sampler.as_deref() != Some("lightning") && effective_guidance(req) > 1.0;
        candle_gen::execution::policy("sdxl/control_provider/cfg_on", format!("{cfg_on:?}").into());
        let negative = req.negative_prompt.as_deref().unwrap_or("");
        // NAG encodes its own negative prompt once and binds it to the UNet text cross-attention;
        // the denoise then runs CFG off over the prompt row.
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let encode = |conditioner: &SdxlConditioner| -> Result<ControlText> {
            let (conditioning, pooled, nag) =
                conditioner.encode_guided(&req.prompt, negative, cfg_on, nag, "sdxl_control")?;
            Ok(ControlText {
                conditioning,
                pooled,
                nag,
            })
        };
        if staged {
            crate::clear_resident_caches(&self.components, &self.conditioner, || {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            })?;
        }
        let images = if staged {
            let mut state = (None, Vec::new(), on_progress);
            candle_gen::residency::run_three_stage_sequential(
                &mut state,
                |_| self.load_conditioner(),
                |conditioner, state| {
                    candle_gen::residency::check_cancel(&req.cancel)?;
                    observe_component_compute("text_conditioner", &self.device, DTYPE);
                    state.0 = Some(candle_gen::gen_core::with_prompt_encoding(state.2, || {
                        encode(conditioner)
                    })?);
                    Ok(())
                },
                |_| {
                    candle_gen::residency::check_cancel(&req.cancel)?;
                    self.load_denoise()
                },
                |components, state| {
                    let text = state.0.as_ref().ok_or_else(|| {
                        CandleError::Msg("sdxl: missing control text phase".into())
                    })?;
                    state.1 = self.denoise_images(req, text, components, state.2)?;
                    state.0.take();
                    Ok(())
                },
                |_| {
                    candle_gen::residency::check_cancel(&req.cancel)?;
                    self.load_vae()
                },
                |vae, state| self.decode_images(req, &state.1, vae, state.2),
                || {
                    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                        &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                    )
                },
            )?
        } else {
            let conditioner = candle_gen::cached(&self.conditioner, || self.load_conditioner())?;
            let components = self.components()?;
            let result = (|| -> Result<_> {
                observe_component_compute("text_conditioner", &self.device, DTYPE);
                let text = candle_gen::gen_core::with_prompt_encoding(on_progress, || {
                    encode(&conditioner)
                })?;
                let latents = self.denoise_images(req, &text, &components.denoise, on_progress)?;
                self.decode_images(req, &latents, &components.vae, on_progress)
            })();
            candle_gen::residency::synchronize_result(&self.device, result)?
        };
        Ok(GenerationOutput::Images(images))
    }
}

/// Prepare an arbitrary caller-supplied SDXL ControlNet map. Generic ControlNet follows the MLX and
/// diffusers API contract: resize the RGB map to the requested render geometry with Lanczos, then
/// normalize `[0, 255]` to `[0, 1]` NCHW. This is intentionally separate from
/// [`crate::denoise::preprocess_control_image`], whose exact-size rejection belongs to the
/// InstantID kps/OpenPose renderers that always draw at target size.
fn preprocess_generic_control_image(
    image: &gen_core::Image,
    target_width: u32,
    target_height: u32,
    device: &Device,
) -> Result<Tensor> {
    let (source_width, source_height) = (image.width as usize, image.height as usize);
    let expected = gen_core::imageops::checked_image_buffer_len(source_width, source_height, 3)
        .unwrap_or(usize::MAX);
    if image.pixels.len() != expected {
        return Err(CandleError::Msg(format!(
            "sdxl control image pixel buffer {} != {source_width}x{source_height}x3",
            image.pixels.len()
        )));
    }

    let (target_width, target_height) = (target_width as usize, target_height as usize);
    let resized = if (source_width, source_height) == (target_width, target_height) {
        image.pixels.iter().map(|&pixel| pixel as f32).collect()
    } else {
        gen_core::imageops::resize_lanczos_u8(
            &image.pixels,
            source_height,
            source_width,
            target_height,
            target_width,
        )?
    };
    let normalized: Vec<f32> = resized.into_iter().map(|pixel| pixel / 255.0).collect();
    let hwc = Tensor::from_vec(normalized, (target_height, target_width, 3), device)?;
    Ok(hwc.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?)
}

pub(crate) fn control_descriptor() -> ModelDescriptor {
    // The ControlNet denoise binds NAG on the UNet text cross-attention exactly like the plain
    // route, so it keeps the route's declared capability; the ControlNets stay unguided.
    let mut descriptor = crate::route_sdxl().compute_descriptor();
    descriptor.control_kinds = Some(AcceptedControlKinds::Any);
    descriptor.capabilities.conditioning = vec![ConditioningKind::Control];
    descriptor
}

/// The CFG-free RealVisXL-Lightning control path.  The base Lightning loop already establishes the
/// correct trailing-Euler coefficients; this is its ControlNet-shaped twin, retaining the same
/// `[1, ...]` conditioned batch and injecting the summed residuals before every UNet prediction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_lightning_control(
    unet: &UNet2DConditionModel,
    conditioning: &Tensor,
    pooled: &Tensor,
    time_ids: &Tensor,
    controls: &[ControlContext],
    nag: Option<&crate::NagText>,
    compute_dtype: DType,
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
        nag: Option<&'a crate::NagText>,
    }
    impl crate::pipeline::SdxlLightningForward for ControlLightningForward<'_> {
        fn predict_eps(&self, input: &Tensor, timestep: f64, _step_index: usize) -> Result<Tensor> {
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
            Ok(self.unet.forward_instantid_nag(
                input,
                timestep,
                self.conditioning,
                self.pooled,
                self.time_ids,
                Some(&residuals.down),
                Some(&residuals.mid),
                self.nag,
            )?)
        }
    }

    let policy = lightning_policy(steps)?;
    let latents = seeded_sigma_prior(seed, width, height, policy.init_noise_scale(), device)?;
    crate::pipeline::run_lightning_with_forward(
        latents,
        &policy,
        compute_dtype,
        ControlLightningForward {
            unet,
            conditioning,
            pooled,
            time_ids,
            controls,
            nag,
        },
        cancel,
        None,
        on_progress,
        preview,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{ControlKind, Image, Quant};

    #[test]
    fn component_precision_report_control_records_f16_models_beside_f32_sampler() {
        let attempt = candle_gen::execution::Attempt::begin();
        candle_gen::execution::rng_scheme("sdxl-control-test-noise");
        candle_gen::execution::draw("initial_noise", 3, 0);
        candle_gen::execution::schedule("ddim", &[1.0, 0.0], "epsilon");
        candle_gen::execution::runtime(&Device::Cpu, DType::F32);
        for component in ["text_conditioner", "controlnet", "unet", "vae"] {
            observe_component_compute(component, &Device::Cpu, DTYPE);
        }
        let output = GenerationOutput::Images(vec![Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        }]);
        let gen_core::generator::ExecutionIdentity::Resolved { identity } =
            attempt.finish_image(&control_descriptor(), &output)
        else {
            panic!("complete weights-free component observations should resolve");
        };
        let gen_core::generator::ExecutionFact::Resolved { value } = identity.quality_policy else {
            panic!("quality policy should be resolved");
        };
        for component in ["text_conditioner", "controlnet", "unet", "vae"] {
            let key = format!("sdxl/control/{component}_compute");
            assert_eq!(value["operations"][&key][0]["value"]["dtype"], "F16");
        }
        assert_eq!(value["compute"][0]["dtype"], "F32");
        assert_eq!(value["compute"][1]["dtype"], "F16");
    }

    fn spec() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/nonexistent/sdxl".into()))
            .with_control(WeightsSource::Dir("/nonexistent/control".into()))
            .with_component(
                "tokenizer_clip_l",
                WeightsSource::File("/nonexistent/clip-l-tokenizer.json".into()),
            )
            .with_component(
                "tokenizer_clip_bigg",
                WeightsSource::File("/nonexistent/clip-g-tokenizer.json".into()),
            )
            .with_component(
                "vae_fp16_fix",
                WeightsSource::File("/nonexistent/vae.safetensors".into()),
            )
    }

    fn control() -> Conditioning {
        Conditioning::Control {
            image: Image {
                width: 512,
                height: 512,
                pixels: vec![0; 512 * 512 * 3],
            },
            kind: ControlKind::Pose,
            scale: None,
        }
    }

    #[test]
    fn control_descriptor_is_truthful_and_includes_lightning() {
        let descriptor = control_descriptor();
        assert_eq!(
            descriptor.capabilities.conditioning,
            vec![ConditioningKind::Control]
        );
        assert_eq!(descriptor.control_kinds, Some(AcceptedControlKinds::Any));
        assert!(descriptor.capabilities.samplers.contains(&"ddim"));
        assert!(descriptor.capabilities.samplers.contains(&"lightning"));
    }

    /// The ControlNet route (and the base route loaded with a ControlNet) advertises the SDXL NAG
    /// capability, receipts every curated or Lightning step, and refuses NAG under CFG. Lightning
    /// runs CFG-free, so its declared selected default (1.0) lets NAG omit `guidance` there, while
    /// an explicit CFG scale is still refused.
    #[test]
    fn control_nag_receipt_counts_every_step_and_refuses_cfg() {
        let descriptor = control_descriptor();
        assert_eq!(
            descriptor.capabilities.nag,
            Some(crate::sdxl_nag_capability())
        );
        let nag =
            |sampler: Option<&str>, steps: Option<u32>, guidance: Option<f32>| GenerationRequest {
                prompt: "a studio portrait".into(),
                conditioning: vec![control()],
                sampler: sampler.map(Into::into),
                steps,
                guidance,
                features: gen_core::FeatureParams {
                    nag: Some(gen_core::NagConfig {
                        negative_prompt: "blurry".into(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
        let active = |req: &GenerationRequest| {
            control_nag_report(&descriptor, req)
                .unwrap()
                .map(|report| report.active_steps)
        };
        assert_eq!(active(&nag(None, None, Some(1.0))), Some(30));
        assert_eq!(active(&nag(Some("lightning"), None, Some(1.0))), Some(4));
        assert_eq!(active(&nag(None, Some(12), Some(1.0))), Some(12));
        let mut off = nag(None, None, Some(1.0));
        off.features.nag.as_mut().unwrap().alpha = 0.0;
        assert_eq!(active(&off), None);
        assert_eq!(
            descriptor.capabilities.nag_selected_default,
            Some(crate::SDXL_NAG_SELECTED_DEFAULT)
        );
        let omitted = nag(Some("lightning"), None, None);
        assert!((effective_guidance(&omitted) - 1.0).abs() < f64::EPSILON);
        assert_eq!(active(&omitted), Some(4));
        assert!(descriptor
            .capabilities
            .validate_request("sdxl_control", &omitted)
            .is_ok());
        assert!(control_nag_report(&descriptor, &nag(Some("lightning"), None, Some(7.0))).is_err());
        assert!(control_nag_report(&descriptor, &nag(None, None, Some(7.0))).is_err());
        assert!(descriptor
            .capabilities
            .validate_request("sdxl_control", &nag(None, None, None))
            .is_err());
    }

    #[test]
    fn control_admission_requires_exact_ordered_branch_count() {
        let generator = SdxlControlGenerator::new(
            &spec(),
            SdxlComponents::from_spec(&spec(), MODEL_ID).unwrap(),
            Device::Cpu,
            None,
        )
        .unwrap();
        let request = GenerationRequest {
            prompt: "a studio portrait".into(),
            conditioning: vec![control()],
            ..Default::default()
        };
        assert!(generator.validate(&request).is_ok());

        let missing = GenerationRequest {
            prompt: "a studio portrait".into(),
            ..Default::default()
        };
        assert!(generator
            .validate(&missing)
            .unwrap_err()
            .to_string()
            .contains("0 Control conditioning"));

        let mut extra = request.clone();
        extra.conditioning.push(control());
        assert!(generator
            .validate(&extra)
            .unwrap_err()
            .to_string()
            .contains("2 Control conditioning"));
    }

    #[test]
    fn control_admission_rejects_unwired_axes_and_preserves_packed_tiers() {
        let generator = SdxlControlGenerator::new(
            &spec(),
            SdxlComponents::from_spec(&spec(), MODEL_ID).unwrap(),
            Device::Cpu,
            None,
        )
        .unwrap();
        let base = GenerationRequest {
            prompt: "a studio portrait".into(),
            conditioning: vec![control()],
            ..Default::default()
        };

        let mut lightning = base.clone();
        lightning.sampler = Some("lightning".into());
        // The registered Lightning contract is CFG-free by default: omitted guidance resolves to
        // 1.0, not the ordinary SDXL default 7.0, and therefore must validate.
        lightning.guidance = None;
        assert!(generator.validate(&lightning).is_ok());
        assert!((effective_guidance(&lightning) - 1.0).abs() < f64::EPSILON);
        lightning.guidance = Some(1.0);
        assert!(generator.validate(&lightning).is_ok());
        lightning.guidance = Some(7.0);
        assert!(generator.validate(&lightning).is_err());

        let mut scalar = base.clone();
        scalar.control_scale = Some(0.5);
        assert!(generator.validate(&scalar).is_err());

        assert_eq!(
            generator.descriptor().capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8],
            "control uses the existing packed-aware vendored UNet loader"
        );
    }

    #[test]
    fn generic_control_resizes_and_normalizes_but_instantid_stays_exact_size() {
        let source = Image {
            width: 2,
            height: 1,
            pixels: vec![255; 2 * 3],
        };
        let resized = preprocess_generic_control_image(&source, 4, 2, &Device::Cpu).unwrap();
        assert_eq!(resized.dims4().unwrap(), (1, 3, 2, 4));
        let values = resized.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(values.len(), 4 * 2 * 3);
        assert!(
            values
                .iter()
                .all(|value| (*value - 1.0).abs() < f32::EPSILON),
            "an all-white map must remain normalized white after Lanczos resize"
        );

        // The generic helper must not weaken the InstantID-specific kps/OpenPose contract: those
        // callers draw at target size and a mismatch remains an error there.
        assert!(crate::denoise::preprocess_control_image(&source, 4, 2, &Device::Cpu).is_err());
    }
}
