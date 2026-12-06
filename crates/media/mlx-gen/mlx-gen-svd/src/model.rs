//! `mlx-gen-svd` model entry: the `svd_xt` Stable-Video-Diffusion descriptor, the `load` from a
//! checkpoint snapshot (the `vae/` + `unet/` + `image_encoder/` subdirs), and the [`Generator`] that
//! drives the S4 [`SvdPipeline`] for image→video.
//!
//! image→video is wired via a single [`Conditioning::Reference`] image: it is CLIP-encoded for the
//! UNet cross-attention conditioning and (noise-augmented) VAE-encoded into the per-frame image
//! latent that is channel-concatenated into the UNet input. `motion_bucket_id` / `noise_aug_strength` /
//! `conditioning_fps` (the motion cadence baked into `added_time_ids`) / `decode_chunk_size` /
//! `frames` / `steps` / the CFG ceiling come from the request (each falling back to the reference
//! default); `req.fps` is the decoupled output/playback cadence (sc-3764).
//!
//! Preprocessing (sc-3412): the CLIP image is resized with the faithful diffusers
//! `_resize_with_antialiasing` (gaussian-blur + align-corners bicubic, in `[-1,1]` space — see
//! [`crate::preprocess`]); the VAE conditioning image is resized with PIL lanczos
//! (`mlx_gen::image::resize_lanczos_u8`), matching diffusers' `VideoProcessor.preprocess`
//! (`config.resample = "lanczos"`). Both are identity when the input already matches the target
//! size (the production case) and byte-faithful to the reference when they differ.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use mlx_rs::ops::{add, broadcast_to, divide, multiply, subtract};
use mlx_rs::{random, Array, Dtype};

use mlx_gen::gen_core::{self, OffloadPolicy};
use mlx_gen::weights::Weights;
use mlx_gen::{
    curated_sampler_names, default_seed, Conditioning, ConditioningKind, Error, GenerationOutput,
    GenerationRequest, Generator, Image, LoadSpec, Modality, ModelDescriptor, Precision, Progress,
    Result, StepSupport, WeightsSource,
};

use crate::config::{ImageEncoderConfig, SchedulerConfig, UnetConfig, VaeConfig};
use crate::image_encoder::SvdImageEncoder;
use crate::pipeline::{SvdParams, SvdPipeline};
use crate::scheduler::EdmSchedule;
use crate::unet::SvdUnet;
use crate::vae::SvdVae;

/// Public provider id: `"svd_xt"`.
pub const MODEL_ID: &str = "svd_xt";

/// OpenCLIP ViT-H image-normalization mean/std (the SVD `feature_extractor`). The canonical CLIP
/// constants carry more digits than f32 resolves (the extra precision is harmless — they round to the
/// nearest f32 either way), so the excessive-precision lint is allowed to keep the recognizable values.
#[allow(clippy::excessive_precision)]
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
#[allow(clippy::excessive_precision)]
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
use gen_core_family::svd::CLIP_SIZE;
/// VAE spatial compression (8×).
pub use gen_core_family::svd::VAE_SCALE;
/// Latent channels the `AutoencoderKLTemporalDecoder` produces and the U-Net consumes. Fixed by the
/// weight shapes rather than by [`crate::config::VaeConfig`], which carries only the block topology.
pub const LATENT_CHANNELS: u32 = 4;
/// Upper bound on a `Reference` image's dimensions. The reference is resized to the output size, but
/// the source buffer (and the resize's intermediate f32 work) scale with the *input* dims, so an
/// unbounded reference drives multi-GB host allocations (F-164). 8192 is far above any real photo
/// while capping the source at a few hundred MB.
pub(crate) const MAX_REFERENCE_DIM: u32 = 8192;
/// Output `width`/`height` must be divisible by this: VAE 8× spatial compression then the UNet's 3
/// stride-2 downsamples / nearest-2× upsamples (another 8×). An unaligned size fails deep in
/// `UpBlock::forward` on a skip-concat shape mismatch instead of at validation (F-165). Exposed as
/// the pinned-engine stride SceneWorks ties `requiresDimensionsMultipleOf` to (sc-12587); mirrors
/// candle's `candle_gen_svd::config::SIZE_ALIGN` (same `= 64` on both backends).
pub const SIZE_ALIGN: u32 = VAE_SCALE * 8;
/// Upper bound on requested output `frames`. SVD-XT is the 25-frame variant; the per-frame latents +
/// `added_time_ids` scale linearly, so an unbounded count drives a giant allocation. 64 leaves
/// generous headroom over the default without letting the request balloon memory.
const MAX_FRAMES: u32 = 64;
/// Upper bound on requested denoise `steps` — generous over the default 25; guards a pathological
/// value from pinning the GPU for an unbounded time.
const MAX_STEPS: u32 = 200;

/// Primary typed route declaration for SVD-XT (`REG-1`, `AP5`).
pub(crate) fn route_svd() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "svd",
        backend: "mlx",
        modality: Modality::Video,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface::default(),
            conditioning: gen_core::ConditioningSurface {
                // image->video is a single `Reference` image.
                kinds: vec![ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::RequiresReference,
                supports_negative_prompt: false,
                modules: vec!["clip_vit_h14"],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: curated_sampler_names(),
                schedulers: Vec::new(),
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(gen_core::FamilyModelSpec::new(
                "svd_unet_spatiotemporal",
            )),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("svd_temporal_vae"),
                output_latent_space: Some(&mlx_gen::gen_core::SVD_LATENT_SPACE),
                pixel_stride: Some(SIZE_ALIGN),
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&mlx_gen::codecs::SVD_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::ConditioningEncode,
                        ["clip_vit_h14", "svd_temporal_vae"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["svd_unet_spatiotemporal"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["svd_temporal_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::svd_memory_contract_spec()),
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::svd_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 256,
            max_size: 1024,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: StepSupport::Range {
                min: 1,
                max: MAX_STEPS,
            },
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::BackendGlobalSeeded,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(25),
            guidance: Some(3.0),
            sampler: Some("euler"),
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((1024, 576)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, |spec| {
            load(spec).map_err(Into::into)
        })
        .with_video_plan(gen_core::VideoPlanRegistration {
            provider_id: MODEL_ID,
            compile: compile_video_plan,
        })
        .with_memory_registration(crate::memory_strategy::MEMORY_REGISTRATION)
        .with_memory_execution_registration(crate::memory_strategy::memory_execution()),
    }
}

/// Stable identity + advertised capabilities for SVD-XT (image→video, no audio).
pub fn descriptor() -> ModelDescriptor {
    route_svd().compute_descriptor()
}

/// The loaded SVD model: the assembled resident pipeline (or deferred staged root) + descriptor.
pub struct Svd {
    root: PathBuf,
    compute_dtype: Dtype,
    offload: OffloadPolicy,
    scheduler: SchedulerConfig,
    resident: RefCell<Option<SvdPipeline>>,
    descriptor: ModelDescriptor,
    load_binding: gen_core::RenderLoadBinding,
    memory: Option<crate::memory_strategy::PreparedSvdMemory>,
}

fn load_component_weights(root: &Path, sub: &str, stem: &str, dtype: Dtype) -> Result<Weights> {
    let dir = root.join(sub);
    let path = if dtype == Dtype::Float16 {
        let fp16 = dir.join(format!("{stem}.fp16.safetensors"));
        if fp16.exists() {
            fp16
        } else {
            dir.join(format!("{stem}.safetensors"))
        }
    } else {
        dir.join(format!("{stem}.safetensors"))
    };
    let plan = crate::weight_plan::svd_component_plan(sub);
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        sub,
        &WeightsSource::File(path.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| {
            let mut w = Weights::from_file(&path)?;
            w.cast_all(dtype)?;
            Ok(w)
        },
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |w, _receipt| Ok(w),
    )
}

fn load_vae_component(root: &Path) -> Result<SvdVae> {
    let vae_w = load_component_weights(root, "vae", "diffusion_pytorch_model", Dtype::Float32)?;
    let vae = SvdVae::from_weights(&vae_w, &VaeConfig::default())?;
    vae_w.materialize_accessed()?;
    Ok(vae)
}

fn load_unet_component(root: &Path, dense: Dtype) -> Result<SvdUnet> {
    let unet_w = load_component_weights(root, "unet", "diffusion_pytorch_model", dense)?;
    let unet = SvdUnet::from_weights(&unet_w, &UnetConfig::default())?;
    unet_w.materialize_accessed()?;
    Ok(unet)
}

fn load_image_encoder_component(root: &Path, dense: Dtype) -> Result<SvdImageEncoder> {
    let image_encoder_w = load_component_weights(root, "image_encoder", "model", dense)?;
    let image_encoder =
        SvdImageEncoder::from_weights(&image_encoder_w, &ImageEncoderConfig::default())?;
    image_encoder_w.materialize_accessed()?;
    Ok(image_encoder)
}

fn load_resident_pipeline(root: &Path, dense: Dtype) -> Result<SvdPipeline> {
    let vae = load_vae_component(root)?;
    let unet = load_unet_component(root, dense)?;
    let image_encoder = load_image_encoder_component(root, dense)?;
    Ok(SvdPipeline::new(
        image_encoder,
        vae,
        unet,
        SchedulerConfig::default(),
    ))
}

fn validate_load_options(spec: &LoadSpec) -> Result<()> {
    if spec.quantize.is_some()
        || !spec.adapters.is_empty()
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.components.is_empty()
    {
        return Err(Error::Unsupported(
            "svd_xt: quantization, adapters, controls, identity, and extra components are unsupported"
                .into(),
        ));
    }
    Ok(())
}

/// Load every component from a checkpoint snapshot dir (`vae/` + `unet/` + `image_encoder/`).
///
/// **Precision.** The dense path (`Precision::Bf16`, the registry's dense sentinel) runs the UNet +
/// image encoder in **fp16** — the production dtype (SVD ships an fp16 variant and runs
/// `torch_dtype=float16`); this is the fast path (≈½ the resident weights + half-precision matmuls,
/// with the fp16-sensitive reductions — GroupNorm via fused `layer_norm`, attention via fused SDPA —
/// upcast internally by MLX). `Precision::Fp32` selects the full-precision quality path (the
/// S1/S3/S4 parity-validated precision). The **VAE always stays f32** (`force_upcast=True`).
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    validate_load_options(spec)?;
    let memory = if spec.prepared_file_pins().is_prepared() {
        Some(crate::memory_strategy::PreparedSvdMemory::prepare(spec)?)
    } else {
        None
    };
    if let Some(memory) = &memory {
        memory.ensure_unchanged()?;
    }
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p,
        WeightsSource::File(_) => {
            return Err(Error::Msg(
                "svd_xt: expected a checkpoint directory (vae/ + unet/ + image_encoder/)".into(),
            ))
        }
    };

    let dense = match spec.precision {
        Precision::Bf16 => Dtype::Float16,
        Precision::Fp32 => Dtype::Float32,
    };

    // Materialize eagerly on Resident loads (sc-24245); keep Sequential loads staged so
    // conditioning -> UNet -> VAE never co-reside.
    let resident = if spec.offload_policy == OffloadPolicy::Resident {
        Some(load_resident_pipeline(root, dense)?)
    } else {
        None
    };
    if let Some(memory) = &memory {
        memory.ensure_unchanged()?;
    }

    Ok(Box::new(Svd {
        root: root.to_path_buf(),
        compute_dtype: dense,
        offload: spec.offload_policy,
        scheduler: SchedulerConfig::default(),
        resident: RefCell::new(resident),
        descriptor: descriptor(),
        load_binding: gen_core::RenderLoadBinding::from_video_spec(spec),
        memory,
    }))
}

fn validated_reference<'a>(
    descriptor: &ModelDescriptor,
    req: &'a GenerationRequest,
) -> gen_core::Result<&'a Image> {
    // Shared capability floor: size range (256..=1024), count, unsupported negative-prompt /
    // true_cfg / sampler / scheduler, and conditioning (`Reference` only). `guidance` IS supported
    // — it overrides the frame-wise CFG ceiling.
    descriptor.capabilities.validate_request(MODEL_ID, req)?;
    // Model-specific alignment + knob bounds the core contract leaves to each model (F-165).
    validate_output_params(req)?;
    // image→video needs the single Reference input — the one input not covered by the shared
    // size-range validation, so bound it here (F-164).
    let img = Svd::reference(req)?;
    validate_reference_image(img)?;
    Ok(img)
}

pub(crate) fn compile_video_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::VideoPlanLayout>> {
    validate_load_options(spec)?;
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(gen_core::Error::Unsupported(
            "SVD video plans require directory weights".into(),
        ));
    }
    let reference = validated_reference(&descriptor(), req)?;
    let params = SvdParams::from_request(req);
    let frames = params.num_frames as u32;
    let schedule = EdmSchedule::karras(params.num_inference_steps, &SchedulerConfig::default());
    gen_core_family::svd::plan_layout(
        req,
        reference,
        frames,
        params.decode_chunk_size.max(1) as u32,
        schedule.sigmas,
        gen_core::MemoryBudgetDomain::UnifiedMemory,
        (
            gen_core_family::svd::Execution::Mlx,
            ImageEncoderConfig::default().projection_dim,
        ),
    )
    .map(Some)
}

impl SvdParams {
    fn from_request(req: &GenerationRequest) -> Self {
        let mut params = SvdParams::default();
        if let Some(f) = req.frames {
            params.num_frames = f as i32;
            // Default the decode chunk to the full clip (diffusers' `decode_chunk_size = num_frames`)
            // unless the request overrides it below.
            params.decode_chunk_size = f as i32;
        }
        if let Some(s) = req.steps {
            params.num_inference_steps = s as usize;
        }
        // `params.fps` is the MOTION-conditioning cadence baked into `added_time_ids` (the value the
        // model was trained on, ~7) — it comes from `conditioning_fps`, NOT `req.fps`. `req.fps` is the
        // OUTPUT/playback cadence and is applied below at return time, so the two are decoupled
        // (diffusers `StableVideoDiffusionPipeline(fps=…)` vs `export_to_video(fps=…)`; sc-3764).
        if let Some(svd) = req.extensions.svd.as_ref() {
            if let Some(cfps) = svd.conditioning_fps {
                params.fps = cfps as i32;
            }
            if let Some(m) = svd.motion_bucket_id {
                params.motion_bucket_id = m;
            }
            if let Some(n) = svd.noise_aug_strength {
                params.noise_aug_strength = n;
            }
            if let Some(c) = svd.decode_chunk_size {
                params.decode_chunk_size = c as i32;
            }
        }
        if let Some(g) = req.guidance {
            params.max_guidance_scale = g;
        }
        params
    }
}

/// The SVD-specific request validation the core `Capabilities::validate_request` leaves to each model
/// (size alignment + the allocation/compute knob bounds) — F-165. Pulled out so it is unit-testable
/// without a loaded model.
fn validate_output_params(req: &GenerationRequest) -> Result<()> {
    // The SVD UNet needs `width`/`height` divisible by `SIZE_ALIGN`; an unaligned size fails deep in
    // `UpBlock::forward` on a skip-concat shape mismatch mid-denoise instead of at validation.
    if !req.width.is_multiple_of(SIZE_ALIGN) || !req.height.is_multiple_of(SIZE_ALIGN) {
        return Err(Error::Msg(format!(
            "svd_xt: {}x{} must be a multiple of {SIZE_ALIGN} (VAE 8× × UNet 8×)",
            req.width, req.height
        )));
    }
    if let Some(frames) = req.frames {
        if frames == 0 || frames > MAX_FRAMES {
            return Err(Error::Msg(format!(
                "svd_xt: frames {frames} out of range 1..={MAX_FRAMES}"
            )));
        }
    }
    if let Some(steps) = req.steps {
        if steps == 0 || steps > MAX_STEPS {
            return Err(Error::Msg(format!(
                "svd_xt: steps {steps} out of range 1..={MAX_STEPS}"
            )));
        }
    }
    // The motion-conditioning fps is baked into `added_time_ids` as `fps − 1`; a 0 would feed −1.0 to
    // the model (a silently degenerate micro-conditioning) rather than erroring. Reject it here at the
    // request boundary (L-E).
    let svd = req.extensions.svd.as_ref();
    if let Some(fps) = svd.and_then(|s| s.conditioning_fps) {
        if fps == 0 {
            return Err(Error::Msg(
                "svd_xt: conditioning_fps must be >= 1 (added_time_ids encodes fps − 1)".into(),
            ));
        }
    }
    // F-160: the SVD float micro-conditioning knobs bake directly into `added_time_ids`; a NaN/±Inf
    // poisons the VAE image latent and every frame decodes to garbage-as-success (the F-053 class at a
    // provider-specific knob). Require both finite, and `noise_aug_strength >= 0` (it scales added
    // Gaussian noise). Finiteness is also enforced centrally by the shared floor, but the checks here
    // keep `validate_output_params` self-contained/unit-testable without a loaded model.
    if let Some(m) = svd.and_then(|s| s.motion_bucket_id) {
        if !m.is_finite() {
            return Err(Error::Msg(format!(
                "svd_xt: motion_bucket_id must be finite (got {m})"
            )));
        }
    }
    if let Some(n) = svd.and_then(|s| s.noise_aug_strength) {
        if !n.is_finite() || n < 0.0 {
            return Err(Error::Msg(format!(
                "svd_xt: noise_aug_strength must be finite and >= 0 (got {n})"
            )));
        }
    }
    Ok(())
}

/// Reject a `Reference` image with zero/oversized dims or a pixel buffer that isn't `w*h*3` RGB8,
/// using usize math so the length never wraps (F-164). Run once at the request boundary in
/// [`Svd::validate`] so the downstream resizes can't panic OOB or balloon host memory.
fn validate_reference_image(img: &Image) -> Result<()> {
    if img.width == 0 || img.height == 0 {
        return Err(Error::Msg(format!(
            "svd_xt: reference image has a zero dimension ({}x{})",
            img.width, img.height
        )));
    }
    if img.width > MAX_REFERENCE_DIM || img.height > MAX_REFERENCE_DIM {
        return Err(Error::Msg(format!(
            "svd_xt: reference image {}x{} exceeds the {MAX_REFERENCE_DIM}px dimension cap",
            img.width, img.height
        )));
    }
    if img.pixels.len()
        != mlx_gen::gen_core::imageops::checked_image_buffer_len(
            img.width as usize,
            img.height as usize,
            3,
        )
        .unwrap_or(usize::MAX)
    {
        return Err(Error::Msg(format!(
            "svd_xt: reference image pixel buffer {} != {}x{}x3 (RGB8)",
            img.pixels.len(),
            img.width,
            img.height
        )));
    }
    Ok(())
}

/// An RGB8 [`Image`] → NHWC f32 `[1, out_h, out_w, 3]` in `[0, 1]` for the VAE conditioning image:
/// PIL **lanczos** resize (matching diffusers' `VideoProcessor.preprocess`, `resample = "lanczos"`),
/// then rescale to `[0, 1]`. (Identity when the input already matches the target size.)
fn image_to_unit_nhwc(img: &Image, out_h: usize, out_w: usize) -> Result<Array> {
    // usize math: `width * height * 3` in u32 wraps for large dims (e.g. 65536² → 0), which would let
    // an empty/short buffer pass and then index OOB in the resize (F-164).
    if img.pixels.len()
        != mlx_gen::gen_core::imageops::checked_image_buffer_len(
            img.width as usize,
            img.height as usize,
            3,
        )
        .unwrap_or(usize::MAX)
    {
        return Err(Error::Msg("svd_xt: reference image must be RGB8".into()));
    }
    let resized = mlx_gen::image::resize_lanczos_u8(
        &img.pixels,
        img.height as usize,
        img.width as usize,
        out_h,
        out_w,
    )?; // f32 HWC in [0,255]
    let arr = Array::from_slice(&resized, &[1, out_h as i32, out_w as i32, 3]);
    Ok(divide(&arr, mlx_gen::array::scalar(255.0))?)
}

impl Svd {
    /// Resolve the single conditioning reference image (image→video input).
    fn reference(req: &GenerationRequest) -> Result<&Image> {
        match req.conditioning.as_slice() {
            [Conditioning::Reference {
                image,
                strength: None,
            }] => Ok(image),
            _ => Err(Error::Msg(
                "svd_xt: image→video requires exactly one strength-free Reference image".into(),
            )),
        }
    }

    /// CLIP `image_embeds` `[1, 1, 1024]` from the reference: diffusers `_resize_with_antialiasing`
    /// to 224 (gaussian-blur + align-corners bicubic, in `[-1,1]`) → CLIP mean/std normalize.
    fn clip_embeds_with(image_encoder: &SvdImageEncoder, img: &Image) -> Result<Array> {
        if img.pixels.len()
            != mlx_gen::gen_core::imageops::checked_image_buffer_len(
                img.width as usize,
                img.height as usize,
                3,
            )
            .unwrap_or(usize::MAX)
        {
            return Err(Error::Msg("svd_xt: reference image must be RGB8".into()));
        }
        let unit = crate::preprocess::resize_with_antialiasing_unit(
            &img.pixels,
            img.height as usize,
            img.width as usize,
            CLIP_SIZE,
            CLIP_SIZE,
        ); // HWC [224,224,3] in [0,1]
        let unit = Array::from_slice(&unit, &[1, CLIP_SIZE as i32, CLIP_SIZE as i32, 3]);
        let mean = Array::from_slice(&CLIP_MEAN, &[1, 1, 1, 3]);
        let std = Array::from_slice(&CLIP_STD, &[1, 1, 1, 3]);
        let normed = divide(&subtract(&unit, &mean)?, &std)?;
        let embeds = image_encoder.image_embeds(&normed)?; // [1, 1024]
        let s = embeds.shape();
        Ok(embeds.reshape(&[s[0], 1, s[1]])?) // [1, 1, 1024]
    }

    /// Per-frame VAE image latent `[1, F, h, w, 4]`: preprocess to `[-1,1]`, add `noise_aug·N(0,1)`,
    /// VAE-encode (`mode()`), repeat over frames.
    fn image_latents_with(
        vae: &SvdVae,
        img: &Image,
        height: u32,
        width: u32,
        num_frames: i32,
        noise_aug: f32,
        seed: u64,
    ) -> Result<Array> {
        let unit = image_to_unit_nhwc(img, height as usize, width as usize)?; // [1,H,W,3] in [0,1]
        let centered = subtract(
            &multiply(&unit, mlx_gen::array::scalar(2.0))?,
            mlx_gen::array::scalar(1.0),
        )?; // [-1,1]
        let key = random::key(seed.wrapping_add(7))?;
        mlx_gen::video_execution::draw(
            0,
            "svd_conditioning_augmentation_normal",
            seed.wrapping_add(7),
        );
        let noise = random::normal::<f32>(centered.shape(), None, None, Some(&key))?;
        let augmented = add(
            &centered,
            &multiply(&noise, mlx_gen::array::scalar(noise_aug))?,
        )?;
        let latent = vae.encode_mode(&augmented)?; // [1,h,w,4]
        let s = latent.shape();
        let l5 = latent.reshape(&[s[0], 1, s[1], s[2], s[3]])?;
        Ok(broadcast_to(&l5, &[s[0], num_frames, s[1], s[2], s[3]])?)
    }
}

impl Generator for Svd {
    fn generate_with_execution_report(
        &self,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer()),
            _ => None,
        };
        let active_observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn mlx_gen::gen_core::PhaseObserver),
        };
        mlx_gen::video_execution::complete(self.descriptor(), &req.cancel, || {
            self.generate_impl(req, active_observer, &mut |event| {
                mlx_gen::video_execution::without_capture(|| on_progress(event));
            })
            .map(mlx_gen::gen_core::GenerationReport::from_output)
            .map_err(Into::into)
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        self.validate_impl(req).map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        mlx_gen::video_execution::without_capture(|| {
            self.generate_impl(req, None, on_progress)
                .map_err(Into::into)
        })
    }

    fn video_load_binding(&self) -> Option<&gen_core::RenderLoadBinding> {
        Some(&self.load_binding)
    }

    fn video_memory_evidence_tier(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<gen_core::MemoryNumericTier>> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        plan.check_inputs(req)?;
        let Some(prepared) = &self.memory else {
            return Ok(None);
        };
        if crate::memory_strategy::validate_memory_request(req).is_err() {
            return Ok(None);
        }
        prepared.ensure_unchanged()?;
        Ok(Some(prepared.numeric_tier()))
    }

    fn project_video_memory_context(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
        context: &mut gen_core::MemoryRunContext,
    ) -> gen_core::Result<bool> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        plan.check_inputs(req)?;
        let Some(prepared) = &self.memory else {
            return Ok(false);
        };
        crate::memory_strategy::project_video_context(prepared, plan, req, context)
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        self.memory.as_ref().map(|prepared| &prepared.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        self.memory.as_ref().map_or_else(
            || mlx_gen::gen_core::MemorySafetyDecision::Reject {
                reason: "svd_xt: loaded generator has no sealed memory receipt".into(),
            },
            |prepared| crate::memory_strategy::safety_check(prepared, context),
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        let prepared = self.memory.as_ref().ok_or_else(|| {
            Error::Msg("svd_xt: loaded generator has no sealed memory receipt".into())
        })?;
        crate::memory_strategy::prepare_execution(prepared, context)
    }
}

impl Svd {
    fn validate_impl(&self, req: &GenerationRequest) -> Result<()> {
        validated_reference(&self.descriptor, req)?;
        if req.memory.is_some() {
            let prepared = self.memory.as_ref().ok_or_else(|| {
                Error::Msg("svd_xt: memory request requires a sealed physical receipt".into())
            })?;
            crate::memory_strategy::validate_memory_request(req)?;
            crate::memory_strategy::validate_active_request(prepared, req)?;
        }
        Ok(())
    }

    fn generate_impl(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        self.validate(req)?;
        let img = Self::reference(req)?;

        let params = SvdParams::from_request(req);
        let seed = req.seed.unwrap_or_else(default_seed);
        let staged = self.offload == OffloadPolicy::Sequential
            || req.memory.is_some_and(|memory| memory.stage_residency);
        let spatial_cap = req
            .memory
            .filter(|memory| memory.tile_vae_decode)
            .map(|memory| {
                (
                    memory.decode_tile_edge.unwrap_or(
                        *crate::vae::DECODE_TILE_EDGES
                            .last()
                            .expect("svd decode edges"),
                    ),
                    memory.decode_overlap.unwrap_or(crate::vae::DECODE_OVERLAP),
                )
            });

        let added_time_ids = SvdPipeline::added_time_ids(&params);
        let sched = EdmSchedule::karras(params.num_inference_steps, &self.scheduler);
        mlx_gen::video_execution::schedule("svd_karras", &sched.sigmas);
        let (h, w) = (
            (req.height / VAE_SCALE) as i32,
            (req.width / VAE_SCALE) as i32,
        );
        let key = random::key(seed)?;
        mlx_gen::video_execution::draw(0, "svd_initial_or_augmentation_normal", seed);
        let noise = random::normal::<f32>(
            &[1, params.num_frames, h, w, LATENT_CHANNELS as i32],
            None,
            None,
            Some(&key),
        )?;
        let latents = multiply(&noise, mlx_gen::array::scalar(sched.init_noise_sigma()))?;
        let total_steps = params.num_inference_steps as u32;

        let decoded = if staged {
            if let Some(memory) = &self.memory {
                memory.ensure_unchanged()?;
            }
            // Drop any previously cached resident aggregate before staged execution begins.
            *self.resident.borrow_mut() = None;
            mlx_rs::memory::clear_cache();

            // Phase 1: Conditioning (CLIP image encoder + VAE encoder), then release.
            let (image_embeds, image_latents) = {
                let image_encoder = load_image_encoder_component(&self.root, self.compute_dtype)?;
                let vae = load_vae_component(&self.root)?;
                let image_embeds = Self::clip_embeds_with(&image_encoder, img)?;
                let image_latents = Self::image_latents_with(
                    &vae,
                    img,
                    req.height,
                    req.width,
                    params.num_frames,
                    params.noise_aug_strength,
                    seed,
                )?;
                mlx_gen::exec_policy::materialize_all([&image_embeds, &image_latents])?;
                (image_embeds, image_latents)
            };
            mlx_rs::memory::clear_cache();

            // Phase 2: UNet denoise, then release.
            on_progress(Progress::Step {
                current: 0,
                total: total_steps,
            });
            let final_latents = {
                let unet = load_unet_component(&self.root, self.compute_dtype)?;
                let out = crate::pipeline::denoise_unet_observed(
                    &unet,
                    sched,
                    req.sampler.as_deref(),
                    seed,
                    &latents,
                    &image_embeds,
                    &image_latents,
                    &added_time_ids,
                    params.num_frames,
                    params.min_guidance_scale,
                    params.max_guidance_scale,
                    &req.cancel,
                    observer,
                    on_progress,
                )?;
                mlx_gen::exec_policy::materialize(&out)?;
                out
            };
            drop((image_embeds, image_latents));
            mlx_rs::memory::clear_cache();

            // Phase 3: Temporal VAE decode (with optional spatial tiling), then release.
            on_progress(Progress::Decoding);
            mlx_gen::video_execution::policy(
                "svd_decode",
                serde_json::json!({"decode_chunk_size":params.decode_chunk_size,"spatial_cap":spatial_cap,"staged":true,"noise_aug_bits":params.noise_aug_strength.to_bits(),"motion_bucket_id":params.motion_bucket_id,"conditioning_fps":params.fps,"compute_dtype":format!("{:?}",self.compute_dtype),"vae_dtype":"Float32"}),
            );
            let decoded = {
                let vae = load_vae_component(&self.root)?;
                crate::pipeline::decode_frames_with_tiling(
                    &vae,
                    &final_latents,
                    params.num_frames,
                    params.decode_chunk_size,
                    spatial_cap,
                    &req.cancel,
                    &mut || on_progress(Progress::Decoding),
                )?
            };
            mlx_rs::memory::clear_cache();
            decoded
        } else {
            if self.resident.borrow().is_none() {
                if let Some(memory) = &self.memory {
                    memory.ensure_unchanged()?;
                }
                *self.resident.borrow_mut() =
                    Some(load_resident_pipeline(&self.root, self.compute_dtype)?);
            }
            let resident_ref = self.resident.borrow();
            let pipeline = resident_ref
                .as_ref()
                .expect("resident SVD pipeline populated");
            let image_embeds = Self::clip_embeds_with(&pipeline.image_encoder, img)?;
            let image_latents = Self::image_latents_with(
                &pipeline.vae,
                img,
                req.height,
                req.width,
                params.num_frames,
                params.noise_aug_strength,
                seed,
            )?;
            on_progress(Progress::Step {
                current: 0,
                total: total_steps,
            });
            let final_latents = pipeline.denoise_observed(
                sched,
                req.sampler.as_deref(),
                seed,
                &latents,
                &image_embeds,
                &image_latents,
                &added_time_ids,
                params.num_frames,
                params.min_guidance_scale,
                params.max_guidance_scale,
                &req.cancel,
                observer,
                on_progress,
            )?;

            on_progress(Progress::Decoding);
            mlx_gen::video_execution::policy(
                "svd_decode",
                serde_json::json!({"decode_chunk_size":params.decode_chunk_size,"spatial_cap":spatial_cap,"staged":false,"noise_aug_bits":params.noise_aug_strength.to_bits(),"motion_bucket_id":params.motion_bucket_id,"conditioning_fps":params.fps,"compute_dtype":format!("{:?}",self.compute_dtype),"vae_dtype":"Float32"}),
            );
            pipeline.decode_with_tiling(
                &final_latents,
                params.num_frames,
                params.decode_chunk_size,
                spatial_cap,
                &req.cancel,
                &mut || on_progress(Progress::Decoding),
            )?
        }; // [1,F,H,W,3]
        let frames = frames_to_images(&decoded)?;

        Ok(GenerationOutput::Video {
            frames,
            // Output/playback cadence = `req.fps` (decoupled from the motion-conditioning fps in
            // `params.fps`); falls back to the conditioning fps when the caller left it unset.
            fps: req.fps.unwrap_or(params.fps as u32),
            audio: None,
        })
    }
}

/// Decoded frames NHWC `[1, F, H, W, 3]` (roughly `[-1,1]`) → `Vec<Image>` (`clip(x·0.5+0.5)·255`).
/// The per-frame split is the shared [`mlx_gen::image::u8_frames_to_images`] (sc-27319): its
/// frame-major `[F, H·W·3]` readback carries the sc-12748 / sc-5326 i32-overflow guard this copy
/// introduced, plus rank/shape validation. The rounded `[0, 255]` values convert to u8 on device;
/// for every finite value and NaN that matches the host `v as u8` cast this replaced (probed on the
/// pinned MLX: NaN → 0, as Rust's saturating cast gives).
fn frames_to_images(decoded: &Array) -> Result<Vec<Image>> {
    use mlx_rs::ops::{maximum, minimum, round};
    let sh = decoded.shape();
    if sh.len() != 5 || sh[0] != 1 {
        return Err(Error::Msg(format!(
            "svd frames_to_images: expected a [1, F, H, W, 3] decode, got {sh:?}"
        )));
    }
    let half = mlx_gen::array::scalar(0.5);
    let x = add(&multiply(decoded, &half)?, &half)?;
    let x = minimum(
        &maximum(&x, mlx_gen::array::scalar(0.0))?,
        mlx_gen::array::scalar(1.0),
    )?;
    let x = round(&multiply(&x, mlx_gen::array::scalar(255.0))?, 0)?;
    mlx_gen::image::u8_frames_to_images(&x.squeeze_axes(&[0])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_advertises_curated_samplers_no_scheduler() {
        // epic 7114 (sc-7122): SVD exposes the curated SAMPLER axis (over EDM v-prediction) but NO
        // scheduler (it keeps its native Karras EDM schedule). A non-empty scheduler list would be a
        // false capability (there is no scheduler-selection path).
        let caps = descriptor().capabilities;
        for s in ["euler", "heun", "dpmpp_2m", "dpmpp_sde", "uni_pc", "ddim"] {
            assert!(
                caps.samplers.contains(&s),
                "curated sampler {s:?} should be advertised"
            );
        }
        assert!(
            caps.schedulers.is_empty(),
            "SVD is sampler-only (no scheduler axis)"
        );
        // The default (no sampler) is the native EDM Euler — `euler` is in the menu and reproduces it.
        assert!(caps.samplers.contains(&"euler"));
    }

    fn img(w: u32, h: u32, len: usize) -> Image {
        Image {
            width: w,
            height: h,
            pixels: vec![0u8; len],
        }
    }

    #[test]
    fn validate_output_params_enforces_alignment_and_bounds() {
        // F-165: 64-aligned sizes pass; an unaligned one is rejected at validation (not deep in
        // UpBlock), and frames/steps are bounded.
        let req = |w: u32, h: u32, frames: Option<u32>, steps: Option<u32>| GenerationRequest {
            width: w,
            height: h,
            frames,
            steps,
            ..Default::default()
        };
        assert!(validate_output_params(&req(1024, 576, None, None)).is_ok()); // 576 = 9×64
        let err = validate_output_params(&req(700, 704, None, None))
            .unwrap_err()
            .to_string();
        assert!(err.contains("multiple of 64"), "got: {err}");
        assert!(validate_output_params(&req(704, 700, None, None)).is_err()); // height unaligned

        // The stride is `SIZE_ALIGN` (VAE 8× × UNet 8× = 64), NOT the bare VAE scale: a multiple of
        // 32 that is not a multiple of SIZE_ALIGN is still rejected. Pin the value SceneWorks ties
        // `requiresDimensionsMultipleOf` to (sc-12587) and mutation-check it.
        assert_eq!(SIZE_ALIGN, 64);
        // 736 = 23×32 — a multiple of 32 but not SIZE_ALIGN (64).
        let off_align = validate_output_params(&req(736, 704, None, None))
            .unwrap_err()
            .to_string();
        assert!(off_align.contains("multiple of 64"), "got: {off_align}");

        // frames / steps bounds.
        assert!(validate_output_params(&req(512, 512, Some(MAX_FRAMES), None)).is_ok());
        assert!(validate_output_params(&req(512, 512, Some(MAX_FRAMES + 1), None)).is_err());
        assert!(validate_output_params(&req(512, 512, Some(0), None)).is_err());
        assert!(validate_output_params(&req(512, 512, None, Some(MAX_STEPS + 1))).is_err());
        assert!(validate_output_params(&req(512, 512, None, Some(0))).is_err());
    }

    /// sc-19559 — the step ceiling this model has always had is now on the advertised surface, so
    /// a consumer can read it without loading a single weight, and the SHARED floor refuses an
    /// over-ceiling count rather than only `validate_output_params` doing so privately.
    ///
    /// Both halves matter. Reading `ceiling()` alone would pass against a descriptor nothing
    /// enforces (the declared-but-unread defect this epic keeps hitting); asserting only the
    /// refusal would pass against a bound that stays undiscoverable, which is the state this
    /// story found.
    #[test]
    fn the_step_ceiling_is_advertised_and_enforced_by_the_shared_floor() {
        let caps = descriptor().capabilities;
        assert_eq!(
            caps.supported_steps.ceiling(),
            Some(MAX_STEPS),
            "the descriptor must advertise the engine's own ceiling, weights-free"
        );
        assert_eq!(caps.supported_steps.floor(), Some(1));

        let at = |steps: u32| {
            caps.validate_request(
                MODEL_ID,
                &GenerationRequest {
                    width: 512,
                    height: 512,
                    count: 1,
                    steps: Some(steps),
                    conditioning: vec![Conditioning::Reference {
                        image: img(512, 512, 512 * 512 * 3),
                        strength: None,
                    }],
                    ..Default::default()
                },
            )
        };
        assert!(
            at(MAX_STEPS).is_ok(),
            "the advertised ceiling itself must be renderable"
        );
        let err = at(MAX_STEPS + 1)
            .expect_err("the shared floor must refuse an over-ceiling count")
            .to_string();
        assert!(
            err.contains(MODEL_ID) && err.contains(&format!("1..={MAX_STEPS}")),
            "the refusal must name the model and the advertised range: {err}"
        );
    }

    #[test]
    fn validate_rejects_non_finite_micro_conditioning() {
        // F-160: `motion_bucket_id` / `noise_aug_strength` bake into `added_time_ids`; a NaN/±Inf
        // poisons the image latent and every frame decodes to garbage-as-success. Reject non-finite
        // (and negative `noise_aug_strength`).
        let mk = |m: Option<f32>, n: Option<f32>| GenerationRequest {
            width: 512,
            height: 512,
            extensions: mlx_gen::gen_core::FamilyExtensions {
                svd: Some(mlx_gen::gen_core::SvdExtension {
                    motion_bucket_id: m,
                    noise_aug_strength: n,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = validate_output_params(&mk(Some(bad), None))
                .unwrap_err()
                .to_string();
            assert!(e.contains("motion_bucket_id"), "motion {bad} got: {e}");
            let e = validate_output_params(&mk(None, Some(bad)))
                .unwrap_err()
                .to_string();
            assert!(e.contains("noise_aug_strength"), "noise {bad} got: {e}");
        }
        // A negative noise_aug_strength is also rejected.
        assert!(validate_output_params(&mk(None, Some(-0.1))).is_err());
        // Finite, in-range values pass.
        assert!(validate_output_params(&mk(Some(127.0), Some(0.02))).is_ok());
    }

    #[test]
    fn validate_reference_image_guards_size_and_buffer() {
        // F-164: the old `(w*h*3) as u32` wraps to 0 at 65536², so an empty buffer would pass and the
        // resize would index OOB. usize math makes the length check honest and rejects it.
        let overflow = img(65536, 65536, 0);
        assert_eq!(
            65536u32.wrapping_mul(65536).wrapping_mul(3),
            0,
            "the u32 product really does wrap to 0"
        );
        assert!(validate_reference_image(&overflow).is_err());

        // Oversized but self-consistent dims are rejected by the cap (unbounded host allocation).
        let huge = MAX_REFERENCE_DIM + 1;
        assert!(validate_reference_image(&img(huge, 1, huge as usize * 3)).is_err());

        // Zero dimension and a short/long buffer are rejected.
        assert!(validate_reference_image(&img(0, 8, 0)).is_err());
        assert!(validate_reference_image(&img(8, 8, 8 * 8 * 3 - 1)).is_err());

        // A well-formed in-range RGB8 reference passes.
        assert!(validate_reference_image(&img(64, 48, 64 * 48 * 3)).is_ok());
        // Exactly at the cap is allowed.
        assert!(validate_reference_image(&img(
            MAX_REFERENCE_DIM,
            1,
            MAX_REFERENCE_DIM as usize * 3
        ))
        .is_ok());
    }
}
