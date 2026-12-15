//! # candle-gen-svd
//!
//! **Stable Video Diffusion (img2vid-xt)** image-to-video provider for [`candle-gen`](candle_gen) —
//! the candle (Windows/CUDA) sibling of `mlx-gen-svd`. SVD has **no** `candle-transformers` reference:
//! the `UNetSpatioTemporalConditionModel` ([`unet`]), the `AutoencoderKLTemporalDecoder` temporal VAE
//! ([`vae`], built on a from-scratch causal conv3d since candle ships none), the OpenCLIP ViT-H
//! `CLIPVisionModelWithProjection` image encoder ([`image_encoder`]), and the EDM `EulerDiscreteScheduler`
//! ([`scheduler`]) are all ported here from the `stabilityai/stable-video-diffusion-img2vid-xt`
//! checkpoint.
//!
//! **img2vid (sc-5493):** a single [`Conditioning::Reference`] image is CLIP-encoded for the UNet
//! cross-attention conditioning and (noise-augmented) VAE-encoded into the per-frame image latent that
//! is channel-concatenated into the UNet input. `motion_bucket_id` / `noise_aug_strength` /
//! `conditioning_fps` / `decode_chunk_size` / `frames` / `steps` / the CFG ceiling come from the
//! request; `req.fps` is the decoupled output/playback cadence.
//!
//! **Dtypes:** every component defaults to **f32** — the VAE always (`force_upcast=True`), and the
//! UNet + image encoder too, because fp16 overflows to NaN in the deep spatio-temporal UNet and bf16's
//! coarse mantissa collapses the wide-σ EDM denoise (see `Components::load` for the full rationale).
//! The experimental fp16/bf16 paths are reachable only via the `SVD_FORCE_F16` / `SVD_FORCE_BF16` env
//! vars (the sc-5493 GPU follow-up). `backend = "candle"`, `mac_only = false`.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod config;
pub mod conv3d;
pub mod embeddings;
pub mod image_encoder;
pub mod memory_strategy;
pub mod pipeline;
pub mod preprocess;
pub mod scheduler;
pub mod transformer;
pub mod unet;
pub mod vae;
pub mod weight_plan;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::runtime::LoadPhase;
use candle_gen::gen_core::{
    self, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, Modality, ModelDescriptor, OffloadPolicy, PerComponentBytes, Progress, StepSupport,
    WeightsSource,
};
use candle_gen::{check_cancel, run_three_stage_sequential, CandleError, Result as CResult};

use config::{
    ImageEncoderConfig, SchedulerConfig, UnetConfig, VaeConfig, MODEL_ID, SIZE_ALIGN, VAE_SCALE,
};
use gen_core_family::svd::CLIP_SIZE;
use image_encoder::SvdImageEncoder;
use pipeline::SvdParams;
use scheduler::EdmSchedule;
use unet::SvdUnet;
/// The concrete VAE assigned to the SVD-XT route.
pub type ProviderVae = vae::SvdVae;
/// Provider-facing SVD geometry, derived from the decoder implementation.
pub const VAE_TILING: candle_gen::gen_core::tiling::VaeTiling = ProviderVae::VAE_TILING;

/// OpenCLIP ViT-H image-normalization mean/std (the SVD `feature_extractor`).
#[allow(clippy::excessive_precision)]
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
#[allow(clippy::excessive_precision)]
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// The lazily-loaded SVD components (image encoder + VAE + UNet), cached behind the generator's
/// `Mutex` for the worker's `Arc<dyn Generator>` reuse.
#[derive(Clone)]
struct Components {
    image_encoder: Arc<SvdImageEncoder>,
    vae: Arc<ProviderVae>,
    unet: Arc<SvdUnet>,
}

struct ConditioningComponents {
    image_encoder: SvdImageEncoder,
    vae: ProviderVae,
}

fn load_image_encoder(root: &Path, device: &Device) -> CResult<SvdImageEncoder> {
    SvdImageEncoder::new(
        &ImageEncoderConfig::default(),
        component_vb(root, "image_encoder", "model", dense_dtype(), device)?,
    )
    .map_err(Into::into)
}

fn load_vae(root: &Path, device: &Device) -> CResult<ProviderVae> {
    ProviderVae::new(
        &VaeConfig::default(),
        component_vb(root, "vae", "diffusion_pytorch_model", DType::F32, device)?,
    )
    .map_err(Into::into)
}

fn load_unet(root: &Path, device: &Device) -> CResult<SvdUnet> {
    SvdUnet::new(
        &UnetConfig::default(),
        component_vb(
            root,
            "unet",
            "diffusion_pytorch_model",
            dense_dtype(),
            device,
        )?,
    )
    .map_err(Into::into)
}

impl ConditioningComponents {
    fn load(root: &Path, device: &Device) -> CResult<Self> {
        Ok(Self {
            image_encoder: load_image_encoder(root, device)?,
            vae: load_vae(root, device)?,
        })
    }
}

impl Components {
    /// Load every component from a checkpoint snapshot dir (`vae/` + `unet/` + `image_encoder/`). Every
    /// component defaults to **f32** (the VAE always does, `force_upcast=True`; the UNet + image encoder
    /// too — see the rationale below). The experimental fp16/bf16 paths are opt-in via `SVD_FORCE_F16` /
    /// `SVD_FORCE_BF16`.
    fn load(root: &Path, device: &Device) -> CResult<Self> {
        let vae = load_vae(root, device)?;
        let unet = load_unet(root, device)?;
        let image_encoder = load_image_encoder(root, device)?;
        Ok(Self {
            image_encoder: Arc::new(image_encoder),
            vae: Arc::new(vae),
            unet: Arc::new(unet),
        })
    }
}

/// The dtype the UNet + image encoder load at.
///
/// The UNet + image encoder run **f32** (the VAE always does). SVD ships an fp16 checkpoint, but the
/// candle GPU dtype story is a tradeoff this provider can't yet square at fp16: fp16's narrow exponent
/// range overflows to NaN in the deep spatio-temporal UNet (max-abs climbs to Inf at the last up-block —
/// candle accumulates fp16 conv/matmul in fp16 where torch's cudnn/cublas use f32), while bf16's 8-bit
/// mantissa is too coarse for the wide-σ (700→0.002) EDM denoise and collapses to noise. f32 is the only
/// dtype that produces correct video today. The fp16 path with targeted f32-upcast of the overflowing ops
/// (so native-res clips fit in VRAM) is the sc-5493 GPU follow-up. `SVD_FORCE_F16` / `SVD_FORCE_BF16`
/// reach those paths for that work.
///
/// Read by BOTH the load path and [`component_footprint`], so the footprint sizes the file the loader
/// will actually pick — including under the env escapes (sc-12397).
fn dense_dtype() -> DType {
    if candle_gen::gen_core::env_flag("SVD_FORCE_F16") {
        DType::F16
    } else if candle_gen::gen_core::env_flag("SVD_FORCE_BF16") {
        DType::BF16
    } else {
        DType::F32
    }
}

/// Resolve the ONE `.safetensors` a component loads, preferring the on-disk `.fp16` variant when loading
/// at [`DType::F16`] (half the load IO), else the full-precision file.
///
/// **The single source of truth for which file a component reads** — [`component_vb`] mmaps whatever this
/// returns and [`component_footprint`] sizes it (sc-12397). Keeping the selection here is the whole point:
/// the upstream `stabilityai/stable-video-diffusion-img2vid-xt` snapshot ships `{stem}.safetensors` AND
/// `{stem}.fp16.safetensors` side by side in every component dir, so a consumer that sums the DIRECTORY
/// roughly DOUBLES the model and can false-reject a card that runs it fine. Only the provider knows which
/// of the pair loads, which is exactly what `gen_core::PerComponentBytes` exists to let it say.
fn component_file(root: &Path, sub: &str, stem: &str, dtype: DType) -> CResult<PathBuf> {
    let dir = root.join(sub);
    if !dir.is_dir() {
        return Err(CandleError::Msg(format!(
            "svd_xt: snapshot is missing the {sub}/ dir (expected a \
             stable-video-diffusion-img2vid-xt snapshot at {})",
            root.display()
        )));
    }
    let fp16 = dir.join(format!("{stem}.fp16.safetensors"));
    let full = dir.join(format!("{stem}.safetensors"));
    if dtype == DType::F16 && fp16.exists() {
        Ok(fp16)
    } else if full.exists() {
        Ok(full)
    } else if fp16.exists() {
        Ok(fp16)
    } else {
        Err(CandleError::Msg(format!(
            "svd_xt: no {stem}.safetensors in {sub}/ (at {})",
            dir.display()
        )))
    }
}

/// Build a `VarBuilder` over the component file [`component_file`] resolves.
fn component_vb(
    root: &Path,
    sub: &str,
    stem: &str,
    dtype: DType,
    device: &Device,
) -> CResult<VarBuilder<'static>> {
    let path = component_file(root, sub, stem, dtype)?;
    let plan = crate::weight_plan::component_load_plan(sub);
    let source = WeightsSource::File(path.clone());
    let cancel = gen_core::CancelFlag::default();
    let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
    let (vb, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        sub,
        &source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::mmap_var_builder(&[path], dtype, device),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |vb, receipt| Ok((vb, receipt)),
    )?;
    Ok(vb)
}

/// The provider-owned per-component on-disk footprint (sc-12397, epic 1788) — the size of the exact
/// files [`Components::load`] will mmap, NOT a directory sum.
///
/// Lets a pre-load fit gate size an SVD job honestly. The consumer (`sceneworks-worker`'s candle video
/// VRAM gate) cannot compute this itself: each component dir ships both a full-precision and an `.fp16`
/// file, and only this crate knows the [`dense_dtype`] + [`component_file`] rules that pick one.
///
/// Mapping onto [`PerComponentBytes`]' three slots: `text_encoder` = the OpenCLIP ViT-H **image**
/// encoder. SVD is image-conditioned and has no prompt encoder, but `image_encoder/` is the phase-A
/// conditioning encoder — it runs once over the driving frame before the denoise — which is the slot's
/// role. Under sequential residency the image encoder and source-image VAE encode are phase A, the
/// UNet is phase B, and a reloaded VAE decode is phase C.
///
/// A component whose file cannot be resolved contributes `0` rather than erroring: the footprint is a
/// pre-load ADMISSION signal, and reporting no signal (⇒ the caller admits) is always safer than
/// refusing a job over an unreadable path. `Components::load` reports the real error moments later.
pub(crate) fn component_footprint(spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(p) => p
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| p.clone()),
    };
    let dense = dense_dtype();
    let bytes = |sub: &str, stem: &str, dtype: DType| -> u64 {
        component_file(&root, sub, stem, dtype)
            .map(gen_core::safetensors_path_bytes)
            .unwrap_or(0)
    };
    Ok(PerComponentBytes {
        text_encoder: bytes("image_encoder", "model", dense),
        dit: bytes("unet", "diffusion_pytorch_model", dense),
        // The VAE always loads f32 (`force_upcast=True`), regardless of the dense dtype.
        vae: bytes("vae", "diffusion_pytorch_model", DType::F32),
    })
}

/// Upper bound on a `Reference` image's dimensions (caps host allocations on the input buffer + the
/// resize's f32 intermediates). 8192 is far above any real photo (F-164).
pub(crate) const MAX_REFERENCE_DIM: u32 = 8192;
/// Upper bound on requested output `frames` — SVD-XT is the 25-frame variant; per-frame latents +
/// `added_time_ids` scale linearly, so cap the allocation.
const MAX_FRAMES: u32 = 64;
/// Upper bound on requested denoise `steps` (guards a pathological value pinning the GPU).
const MAX_STEPS: u32 = 200;

/// Primary typed route declaration for Candle SVD-XT (`REG-1`, `AP5`).
pub(crate) fn route() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "svd",
        backend: "candle",
        modality: Modality::Video,
        mac_only: false,
        structure: gen_core::RouteStructure {
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                pass0_requirement: gen_core::Pass0ConditioningRequirement::RequiresReference,
                supports_negative_prompt: false,
                modules: vec!["clip_vit_h_14"],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::curated_sampler_names(),
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(gen_core::FamilyModelSpec::new(
                "svd_xt_unet",
            )),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("svd_temporal_vae"),
                output_latent_space: Some(&candle_gen::gen_core::SVD_LATENT_SPACE),
                tiling_law: Some(&candle_gen::codecs::SVD_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::ConditioningEncode,
                        ["clip_vit_h_14", "svd_temporal_vae"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["svd_xt_unet"],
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
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                plan: Some(crate::weight_plan::svd_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec()),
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
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(config::DEFAULT_STEPS),
            guidance: Some(3.0),
            sampler: Some("euler"),
            dimensions: Some((1024, 576)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_footprint(component_footprint)
            .with_video_plan(gen_core::VideoPlanRegistration {
                provider_id: MODEL_ID,
                compile: compile_video_plan,
            })
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_runtime_facts(memory_strategy::runtime_facts)
            .with_memory_load_validation(memory_strategy::validate_load)
            .with_memory_registration(memory_strategy::MEMORY_REGISTRATION)
            .with_memory_execution_registration(memory_strategy::memory_execution()),
    }
}

/// SVD-XT img2vid descriptor — computed from `route`.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// The lazy candle SVD generator. Components (image encoder + VAE + UNet) are loaded on first
/// `generate` and cached behind a `Mutex` for the worker's `Arc<dyn Generator>` cache.
pub struct SvdGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    device: Device,
    /// Resolved once at load. Resident preserves the historical warm aggregate; Sequential loads
    /// conditioner → UNet → VAE in disjoint phases through the shared Candle lifecycle.
    offload: OffloadPolicy,
    components: Mutex<Option<Components>>,
    load_binding: gen_core::RenderLoadBinding,
    memory: Option<memory_strategy::PreparedSvdMemory>,
}

fn validated_reference<'a>(
    descriptor: &ModelDescriptor,
    req: &'a GenerationRequest,
) -> gen_core::Result<&'a Image> {
    // Shared capability floor: size range (256..=1024), count, unsupported negative-prompt /
    // true_cfg / sampler / scheduler, and conditioning (`Reference` only). `guidance` IS supported
    // — it overrides the frame-wise CFG ceiling.
    descriptor.capabilities.validate_request(MODEL_ID, req)?;
    validate_output_params(req)?;
    let img = SvdGenerator::reference(req)?;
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
        candle_gen::default_memory_budget_domain(),
        (
            gen_core_family::svd::Execution::Candle {
                cfg: params.max_guidance_scale > 1.0,
            },
            ImageEncoderConfig::default().projection_dim,
        ),
    )
    .map(Some)
}

impl SvdParams {
    fn from_request(req: &GenerationRequest) -> Self {
        let mut params = SvdParams::default();
        if let Some(f) = req.frames {
            params.num_frames = f as usize;
            // Default the decode chunk to the full clip unless the request overrides it below.
            params.decode_chunk_size = f as usize;
        }
        if let Some(s) = req.steps {
            params.num_inference_steps = s as usize;
        }
        // `params.fps` is the MOTION-conditioning cadence (from `conditioning_fps`), distinct from
        // `req.fps` (the output/playback cadence applied at return time).
        if let Some(svd) = req.extensions.svd.as_ref() {
            if let Some(cfps) = svd.conditioning_fps {
                params.fps = cfps;
            }
            if let Some(m) = svd.motion_bucket_id {
                params.motion_bucket_id = m;
            }
            if let Some(n) = svd.noise_aug_strength {
                params.noise_aug_strength = n;
            }
            if let Some(c) = svd.decode_chunk_size {
                params.decode_chunk_size = c as usize;
            }
        }
        if let Some(g) = req.guidance {
            params.max_guidance_scale = g;
        }
        params
    }
}

/// The SVD-specific request validation the core `Capabilities::validate_request` leaves to each model
/// (size alignment + the allocation/compute knob bounds) — F-165.
fn validate_output_params(req: &GenerationRequest) -> gen_core::Result<()> {
    if !req.width.is_multiple_of(SIZE_ALIGN) || !req.height.is_multiple_of(SIZE_ALIGN) {
        return Err(gen_core::Error::Msg(format!(
            "svd_xt: {}x{} must be a multiple of {SIZE_ALIGN} (VAE 8× × UNet 8×)",
            req.width, req.height
        )));
    }
    if let Some(frames) = req.frames {
        if frames == 0 || frames > MAX_FRAMES {
            return Err(gen_core::Error::Msg(format!(
                "svd_xt: frames {frames} out of range 1..={MAX_FRAMES}"
            )));
        }
    }
    if let Some(steps) = req.steps {
        if steps == 0 || steps > MAX_STEPS {
            return Err(gen_core::Error::Msg(format!(
                "svd_xt: steps {steps} out of range 1..={MAX_STEPS}"
            )));
        }
    }
    Ok(())
}

/// Reject a `Reference` image with zero/oversized dims or a buffer that isn't `w*h*3` RGB8 (usize math
/// so the length never wraps — F-164).
fn validate_reference_image(img: &Image) -> gen_core::Result<()> {
    if img.width == 0 || img.height == 0 {
        return Err(gen_core::Error::Msg(format!(
            "svd_xt: reference image has a zero dimension ({}x{})",
            img.width, img.height
        )));
    }
    if img.width > MAX_REFERENCE_DIM || img.height > MAX_REFERENCE_DIM {
        return Err(gen_core::Error::Msg(format!(
            "svd_xt: reference image {}x{} exceeds the {MAX_REFERENCE_DIM}px dimension cap",
            img.width, img.height
        )));
    }
    if img.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(
            img.width as usize,
            img.height as usize,
            3,
        )
        .unwrap_or(usize::MAX)
    {
        return Err(gen_core::Error::Msg(format!(
            "svd_xt: reference image pixel buffer {} != {}x{}x3 (RGB8)",
            img.pixels.len(),
            img.width,
            img.height
        )));
    }
    Ok(())
}

impl SvdGenerator {
    /// Resolve the single conditioning reference image (image→video input).
    fn reference(req: &GenerationRequest) -> gen_core::Result<&Image> {
        match req.conditioning.as_slice() {
            [Conditioning::Reference {
                image,
                strength: None,
            }] => Ok(image),
            _ => Err(gen_core::Error::Msg(
                "svd_xt: image→video requires exactly one strength-free Reference image".into(),
            )),
        }
    }

    /// Lazily load + cache the SVD components. `cached` recovers a poisoned lock (sc-9015) internally.
    fn components(&self) -> CResult<Components> {
        if let Some(memory) = &self.memory {
            memory.ensure_unchanged()?;
        }
        candle_gen::cached(&self.components, || {
            Components::load(&self.root, &self.device)
        })
    }

    /// CLIP `image_embeds` `[1, 1, 1024]` from the reference: diffusers `_resize_with_antialiasing` to
    /// 224 (gaussian-blur + align-corners bicubic, in `[-1,1]`) → CLIP mean/std normalize.
    fn clip_embeds(&self, image_encoder: &SvdImageEncoder, img: &Image) -> CResult<Tensor> {
        let unit = preprocess::resize_with_antialiasing_unit(
            &img.pixels,
            img.height as usize,
            img.width as usize,
            CLIP_SIZE,
            CLIP_SIZE,
        ); // HWC [224,224,3] in [0,1]
        let plane = CLIP_SIZE * CLIP_SIZE;
        let mut chw = vec![0f32; 3 * plane];
        for y in 0..CLIP_SIZE {
            for x in 0..CLIP_SIZE {
                for c in 0..3 {
                    let v = unit[(y * CLIP_SIZE + x) * 3 + c];
                    chw[c * plane + y * CLIP_SIZE + x] = (v - CLIP_MEAN[c]) / CLIP_STD[c];
                }
            }
        }
        let pix = Tensor::from_vec(chw, (1, 3, CLIP_SIZE, CLIP_SIZE), &self.device)?;
        let embeds = image_encoder.image_embeds(&pix)?; // [1, 1024]
        let d = embeds.dim(1)?;
        Ok(embeds.reshape((1, 1, d))?)
    }

    /// Per-frame VAE image latent `[1, F, 4, h, w]`: lanczos resize to the output size, scale to
    /// `[-1,1]`, add `noise_aug·N(0,1)`, VAE-encode (`mode()`), repeat over frames.
    #[allow(clippy::too_many_arguments)]
    fn image_latents(
        &self,
        vae: &ProviderVae,
        img: &Image,
        height: u32,
        width: u32,
        num_frames: usize,
        noise_aug: f32,
        seed: u64,
    ) -> CResult<Tensor> {
        let (oh, ow) = (height as usize, width as usize);
        let resized = candle_gen::gen_core::imageops::resize_lanczos_u8(
            &img.pixels,
            img.height as usize,
            img.width as usize,
            oh,
            ow,
        )?; // HWC [0,255] f32
        let plane = oh * ow;
        let mut chw = vec![0f32; 3 * plane];
        for y in 0..oh {
            for x in 0..ow {
                for c in 0..3 {
                    chw[c * plane + y * ow + x] = resized[(y * ow + x) * 3 + c] / 255.0;
                }
            }
        }
        let unit = Tensor::from_vec(chw, (1, 3, oh, ow), &self.device)?;
        let centered = unit.affine(2.0, -1.0)?; // [-1,1]
        let noise = pipeline::seeded_normal(seed.wrapping_add(7), (1, 3, oh, ow), &self.device)?;
        let augmented = (centered + noise.affine(noise_aug as f64, 0.0)?)?;
        let latent = vae.encode_mode(&augmented)?; // [1, 4, h, w]
        let (b, c, lh, lw) = latent.dims4()?;
        latent
            .reshape((b, 1, c, lh, lw))?
            .broadcast_as((b, num_frames, c, lh, lw))?
            .contiguous()
            .map_err(Into::into)
    }
}

struct SequentialState<'a, 'o> {
    active: Option<candle_gen::execution::ActiveVideoDenoiseObserver<'o>>,
    image_embeds: Option<Tensor>,
    image_latents: Option<Tensor>,
    latents: Option<Tensor>,
    on_progress: &'a mut dyn FnMut(Progress),
}

impl<'o> SequentialState<'_, 'o> {
    fn load_denoiser<T>(
        &mut self,
        phase: &gen_core::render::video::VideoDenoisePhase<(), Option<&str>>,
        observer: Option<&'o mut dyn gen_core::PhaseObserver>,
        cancel: &gen_core::CancelFlag,
        load: impl FnOnce() -> CResult<T>,
    ) -> CResult<T> {
        self.active = Some(candle_gen::execution::enter_video_phase(
            phase, cancel, observer,
        )?);
        load_after_progress(cancel, self.on_progress, LoadPhase::Renderer, load)
    }

    fn finish_denoiser(&mut self) -> CResult<()> {
        if let Some(active) = self.active.take() {
            active.finish()?;
        }
        Ok(())
    }
}

fn load_after_progress<T>(
    cancel: &gen_core::CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    component: LoadPhase,
    load: impl FnOnce() -> CResult<T>,
) -> CResult<T> {
    check_cancel(cancel)?;
    on_progress(Progress::Loading(component));
    check_cancel(cancel)?;
    load()
}

/// Production residency-policy dispatch seam. Passing the mutable request state into only the
/// selected closure keeps the two routes mutually exclusive and makes that selection hermetically
/// testable without loading model weights.
fn dispatch_svd_offload<T, S: ?Sized>(
    offload: OffloadPolicy,
    state: &mut S,
    resident: impl FnOnce(&mut S) -> CResult<T>,
    sequential: impl FnOnce(&mut S) -> CResult<T>,
) -> CResult<T> {
    match offload {
        OffloadPolicy::Resident => resident(state),
        OffloadPolicy::Sequential => sequential(state),
    }
}

impl Generator for SvdGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validated_reference(&self.descriptor, req)?;
        if req.memory.is_some() {
            let memory = self.memory.as_ref().ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "svd_xt: memory request requires a sealed physical receipt".into(),
                )
            })?;
            memory_strategy::validate_memory_request(req)?;
            memory_strategy::validate_active_request(memory, req)?;
        }
        Ok(())
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        candle_gen::execution::capture_generation(self.descriptor(), req, on_progress, |progress| {
            self.generate_with_observer(req, observer, progress)
                .map(gen_core::GenerationReport::from_output)
        })
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_observer(req, None, on_progress)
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

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory.as_ref().map(|prepared| &prepared.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        self.memory.as_ref().map_or_else(
            || gen_core::MemorySafetyDecision::Reject {
                reason: "svd_xt: loaded generator has no sealed memory receipt".into(),
            },
            |prepared| memory_strategy::safety_check(prepared, context),
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let memory = self.memory.as_ref().ok_or_else(|| {
            gen_core::Error::Unsupported(
                "svd_xt: loaded generator has no sealed memory receipt".into(),
            )
        })?;
        memory_strategy::prepare_execution(memory, self.device.clone(), context)
    }
}

impl SvdGenerator {
    fn generate_with_observer(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        let img = Self::reference(req)?;

        let params = SvdParams::from_request(req);
        candle_gen::execution::policy(
            "svd_resolved",
            serde_json::json!({
                "decode_chunk_size": params.decode_chunk_size.max(1),
                "conditioning_fps": params.fps, "motion_bucket_id": params.motion_bucket_id,
                "noise_aug_strength_bits": params.noise_aug_strength.to_bits(),
                "min_guidance_bits": params.min_guidance_scale.to_bits(),
                "max_guidance_bits": params.max_guidance_scale.to_bits(),
                "offload": format!("{:?}", self.offload)
            }),
        );
        let seed = req.seed.unwrap_or_else(gen_core::default_seed);

        // Opt-in tensor diagnostics (`SVD_DEBUG=1`) — localizes any degeneracy (NaN / all-constant)
        // across the conditioning / denoise / decode boundaries during GPU bring-up.
        let dbg = |name: &str, t: &Tensor| {
            if std::env::var("SVD_DEBUG").is_err() {
                return;
            }
            match t
                .to_dtype(DType::F32)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
            {
                Ok(v) => {
                    let n = v.len();
                    let nan = v.iter().filter(|x| x.is_nan()).count();
                    let (mut mn, mut mx, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0f64);
                    for &x in &v {
                        if x.is_finite() {
                            mn = mn.min(x);
                            mx = mx.max(x);
                            sum += x as f64;
                        }
                    }
                    eprintln!(
                        "[svd_dbg] {name}: n={n} nan={nan} min={mn:.5} max={mx:.5} mean={:.5}",
                        sum / n as f64
                    );
                }
                Err(e) => eprintln!("[svd_dbg] {name}: stats err {e}"),
            }
        };

        let atid = pipeline::added_time_ids(&params, &self.device)?;

        // Seeded init noise scaled by `init_noise_sigma`; shared by both residency policies.
        let sched_cfg = SchedulerConfig::default();
        let sched = EdmSchedule::karras(params.num_inference_steps, &sched_cfg);
        let lh = (req.height / VAE_SCALE) as usize;
        let lw = (req.width / VAE_SCALE) as usize;
        let noise = pipeline::create_noise(seed, params.num_frames, lh, lw, &self.device)?;
        let latents = noise
            .affine(sched.init_noise_sigma() as f64, 0.0)
            .map_err(CandleError::from)?;
        dbg("init_latents", &latents);

        let phase = pipeline::video_phase(
            latents.dims5().map_err(CandleError::from)?,
            req.sampler.as_deref(),
            sched.sigmas,
            seed,
        )?;
        let denoise = |unet: &unet::SvdUnet,
                       latents: &Tensor,
                       embeds: &Tensor,
                       image_latents: &Tensor,
                       progress: &mut dyn FnMut(Progress)| {
            pipeline::denoise_phase(
                &phase,
                latents,
                embeds,
                image_latents,
                params.num_frames,
                params.min_guidance_scale,
                params.max_guidance_scale,
                &req.cancel,
                progress,
                |input, time, embeds| {
                    Ok(unet.forward(input, time, embeds, &atid, params.num_frames)?)
                },
            )
        };
        let effective_offload = if req.memory.is_some_and(|memory| memory.stage_residency) {
            OffloadPolicy::Sequential
        } else {
            self.offload
        };
        let spatial_cap = req
            .memory
            .filter(|memory| memory.tile_vae_decode)
            .map(|memory| {
                (
                    memory
                        .decode_tile_edge
                        .unwrap_or(*vae::DECODE_TILE_EDGES.last().expect("svd decode edges")),
                    memory.decode_overlap.unwrap_or(vae::DECODE_OVERLAP),
                )
            });
        if effective_offload == OffloadPolicy::Sequential {
            // Release any previously cached resident aggregate before staged execution begins.
            if candle_gen::lock_recover(&self.components).take().is_some() {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )?;
            }
        }
        let mut dispatch_state = (on_progress, Some(latents), observer);
        let frames = dispatch_svd_offload(
            effective_offload,
            &mut dispatch_state,
            |dispatch| {
                let (on_progress, latents, observer) = dispatch;
                let comps = self.components()?;
                let image_embeds = self.clip_embeds(&comps.image_encoder, img)?;
                dbg("image_embeds", &image_embeds);
                let image_latents = self.image_latents(
                    &comps.vae,
                    img,
                    req.height,
                    req.width,
                    params.num_frames,
                    params.noise_aug_strength,
                    seed,
                )?;
                dbg("image_latents", &image_latents);
                let final_latents = candle_gen::execution::run_video_phase(
                    &phase,
                    &req.cancel,
                    observer.take(),
                    || {
                        denoise(
                            &comps.unet,
                            latents
                                .as_ref()
                                .expect("init latents seeded before residency dispatch"),
                            &image_embeds,
                            &image_latents,
                            &mut **on_progress,
                        )
                    },
                )?;
                dbg("final_latents", &final_latents);
                pipeline::decode_to_images_incremental_with_tiling(
                    &comps.vae,
                    &final_latents,
                    params.num_frames,
                    params.decode_chunk_size,
                    spatial_cap,
                    &req.cancel,
                    &mut **on_progress,
                )
            },
            |dispatch| {
                let (on_progress, latents, observer) = dispatch;
                let mut state = SequentialState {
                    active: None,
                    image_embeds: None,
                    image_latents: None,
                    latents: latents.take(),
                    on_progress: &mut **on_progress,
                };
                run_three_stage_sequential(
                    &mut state,
                    |st| {
                        load_after_progress(
                            &req.cancel,
                            st.on_progress,
                            LoadPhase::TextEncoder,
                            || ConditioningComponents::load(&self.root, &self.device),
                        )
                    },
                    |conditioners, st| {
                        let image_embeds = self.clip_embeds(&conditioners.image_encoder, img)?;
                        dbg("image_embeds", &image_embeds);
                        let image_latents = self.image_latents(
                            &conditioners.vae,
                            img,
                            req.height,
                            req.width,
                            params.num_frames,
                            params.noise_aug_strength,
                            seed,
                        )?;
                        dbg("image_latents", &image_latents);
                        st.image_embeds = Some(image_embeds);
                        st.image_latents = Some(image_latents);
                        Ok(())
                    },
                    |st| {
                        st.load_denoiser(&phase, observer.take(), &req.cancel, || {
                            load_unet(&self.root, &self.device)
                        })
                    },
                    |unet, st| {
                        let final_latents = denoise(
                            unet,
                            st.latents
                                .as_ref()
                                .expect("init latents seeded before staging"),
                            st.image_embeds
                                .as_ref()
                                .expect("image embeds produced in conditioning phase"),
                            st.image_latents
                                .as_ref()
                                .expect("image latents produced in conditioning phase"),
                            st.on_progress,
                        )?;
                        dbg("final_latents", &final_latents);
                        st.latents = Some(final_latents);
                        Ok(())
                    },
                    |st| {
                        // The denoise boundary sync has completed before this closure runs, so the
                        // conditioning tensors can release before the decoder weights materialize.
                        st.finish_denoiser()?;
                        st.image_embeds.take();
                        st.image_latents.take();
                        load_after_progress(
                            &req.cancel,
                            st.on_progress,
                            LoadPhase::Renderer,
                            || load_vae(&self.root, &self.device),
                        )
                    },
                    |vae, st| {
                        pipeline::decode_to_images_incremental_with_tiling(
                            vae,
                            st.latents
                                .as_ref()
                                .expect("denoised latents produced in UNet phase"),
                            params.num_frames,
                            params.decode_chunk_size,
                            spatial_cap,
                            &req.cancel,
                            st.on_progress,
                        )
                    },
                    || {
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )
                    },
                )
            },
        )?;

        Ok(GenerationOutput::Video {
            frames,
            // Output/playback cadence = `req.fps` (decoupled from the motion-conditioning fps); falls
            // back to the conditioning fps when unset.
            fps: req.fps.unwrap_or(params.fps),
            audio: None,
        })
    }
}

fn validate_load_options(spec: &LoadSpec) -> gen_core::Result<()> {
    if !spec.adapters.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "candle svd does not support LoRA/LoKr".into(),
        ));
    }
    if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle svd does not support quantization".into(),
        ));
    }
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(
            "candle svd does not support control / IP-adapter overlays".into(),
        ));
    }
    Ok(())
}

fn load_generator(spec: &LoadSpec) -> gen_core::Result<SvdGenerator> {
    let memory = if spec.prepared_file_pins().is_prepared() {
        Some(memory_strategy::PreparedSvdMemory::prepare(spec)?)
    } else {
        None
    };
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "svd_xt: expected a checkpoint directory (vae/ + unet/ + image_encoder/), not a \
                 single .safetensors file"
                    .into(),
            ));
        }
    };
    validate_load_options(spec)?;
    let device = candle_gen::default_device()?;
    // The public prepared route advertises request-scoped Resident and Sequential authority.
    // Materialize sealed components eagerly on Resident loads so cache snapshots attribute the
    // F32 residency; keep Sequential loads staged so components load per phase.
    let components = if memory.is_some() && spec.offload_policy == OffloadPolicy::Resident {
        Some(Components::load(&root, &device)?)
    } else {
        None
    };
    if let Some(memory) = &memory {
        memory.ensure_unchanged()?;
    }
    Ok(SvdGenerator {
        descriptor: descriptor(),
        root,
        device,
        offload: spec.offload_policy,
        components: Mutex::new(components),
        load_binding: gen_core::RenderLoadBinding::from_video_spec(spec),
        memory,
    })
}

/// Construct a lazy candle SVD generator. `spec.weights` must be a [`WeightsSource::Dir`] pointing at a
/// `stabilityai/stable-video-diffusion-img2vid-xt` snapshot (`vae/` + `unet/` + `image_encoder/`).
/// Adapters / quantization / control overlays are rejected (SVD is image→video only).
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(load_generator(spec)?))
}

/// Add the Candle SVD provider to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry.register_route(route())
}

/// Register SVD-XT's dense Resident memory route and its explicit weights-free witness.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry.register_memory_strategy(memory_strategy::MEMORY_REGISTRATION)
}

/// Build the complete explicit Candle SVD provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

/// Resolve the load-bearing VAE geometry for the Candle SVD generator id.
///
/// The write cap applies to one actual VAE decode pass. With the library default, the 25-frame clip
/// is one 25-frame decode pass and therefore exceeds the 14-frame cap at both shipped 1024x576 and
/// 576x1024 geometries. SceneWorks, however, resolves both product lanes to an 8-frame chunk, which
/// is below this write cap (although the live-memory budget can still require spatial tiling).
/// Consumers must therefore classify the pass using
/// `min(request_frames, max(1, decode_chunk_size))`, not the whole clip length. Neither "the
/// shipped default is always tiled" nor "an SVD clip is always single-pass" is a truthful model.
pub fn vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    (provider_id == MODEL_ID).then_some(VAE_TILING)
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        assert_eq!(explicit, ["svd_xt"]);
    }

    #[test]
    fn provider_id_resolves_to_the_concrete_decoder_geometry() {
        assert_eq!(super::VAE_TILING, super::ProviderVae::VAE_TILING);
        assert_eq!(
            super::vae_tiling(super::MODEL_ID),
            Some(super::ProviderVae::VAE_TILING)
        );
        assert_eq!(super::vae_tiling("not_svd"), None);
        for (width, height) in [(1024, 576), (576, 1024)] {
            assert_eq!(
                super::VAE_TILING.writable_frame_cap(height, width),
                14,
                "{width}x{height}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_and_resolves_as_candle_video() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .expect("svd is registered");
        assert_eq!(g.descriptor().id, MODEL_ID);
        assert_eq!(g.descriptor().family, "svd");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Video);
    }

    #[test]
    fn descriptor_surface() {
        let d = descriptor();
        assert!(d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        // sc-7125: curated sampler menu (default euler); NO scheduler axis (decision 3b).
        assert_eq!(d.capabilities.samplers, candle_gen::curated_sampler_names());
        assert!(d.capabilities.schedulers.is_empty());
        assert_eq!(d.capabilities.min_size, 256);
        assert_eq!(d.capabilities.max_size, 1024);
        assert!(
            d.capabilities.supports_sequential_offload,
            "svd_xt must advertise the staged conditioner → UNet → VAE lifecycle"
        );
    }

    /// sc-19559 — the candle twin of `mlx-gen-svd`'s ceiling test. The bound both lanes have
    /// always enforced privately is now readable off the descriptor and rejected by the SHARED
    /// floor, so the two lanes refuse the same counts from the same declaration.
    ///
    /// Reading `ceiling()` alone would pass against a descriptor nothing enforces; asserting only
    /// the refusal would pass against a bound that stays undiscoverable. Both are asserted.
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
    fn load_honors_requested_sequential_policy_without_populating_resident_cache() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_offload_policy(OffloadPolicy::Sequential);
        let generator = load_generator(&spec).unwrap();
        assert_eq!(generator.offload, OffloadPolicy::Sequential);
        assert!(
            candle_gen::lock_recover(&generator.components).is_none(),
            "the sequential route must not populate the all-resident component aggregate"
        );
    }

    #[test]
    fn scoped_unet_refusal_and_loading_cancellation_precede_weight_load() {
        use std::cell::RefCell;

        struct AdmittedObserver(gen_core::MemoryGeometry);
        impl gen_core::PhaseObserver for AdmittedObserver {
            fn on_enter_phase(
                &mut self,
                _phase: gen_core::MemoryPhase,
                _identity: &gen_core::render::RenderPhaseIdentity,
            ) -> gen_core::Result<()> {
                Ok(())
            }

            fn on_enter_video_phase(
                &mut self,
                identity: &gen_core::render::RenderPhaseIdentity,
                _latent_frames: u32,
            ) -> gen_core::Result<()> {
                if identity.geometry != self.0 {
                    return Err(gen_core::Error::Unsupported(
                        "video phase geometry mismatch".into(),
                    ));
                }
                Ok(())
            }

            fn on_leave_phase(&mut self, _phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
                Ok(())
            }
        }

        for reject_geometry in [true, false] {
            let geometry = gen_core::MemoryGeometry {
                width: 256,
                height: 256,
                frames: 2,
                batch: 1,
                reference_count: 1,
            };
            let phase = gen_core::render::video::VideoDenoisePhase::fixed(
                geometry,
                2,
                None,
                vec![2., 0.],
                9,
            );
            let mut admitted = geometry;
            if reject_geometry {
                admitted.frames = 1;
            }
            let mut observer = AdmittedObserver(admitted);
            let cancel = gen_core::CancelFlag::new();
            let events = RefCell::new(Vec::new());
            let mut progress = |event| {
                assert!(matches!(event, Progress::Loading(LoadPhase::Renderer)));
                events.borrow_mut().push("loading");
                cancel.cancel();
            };
            let mut state = SequentialState {
                active: None,
                image_embeds: None,
                image_latents: None,
                latents: None,
                on_progress: &mut progress,
            };
            let result = state.load_denoiser(&phase, Some(&mut observer), &cancel, || {
                events.borrow_mut().push("weight-load");
                Ok(())
            });
            if reject_geometry {
                assert!(matches!(result, Err(CandleError::Unsupported(_))));
                assert!(events.borrow().is_empty());
                assert!(state.active.is_none());
            } else {
                assert!(matches!(result, Err(CandleError::Canceled)));
                assert_eq!(*events.borrow(), ["loading"]);
                assert!(state.active.is_some());
            }
        }
    }

    /// Engine-level drop-order witness for the exact SVD phases. The conditioning aggregate contains
    /// the image encoder + source-image VAE encode; it must release before the UNet loads, and the
    /// UNet must release before the decode VAE reloads. An all-resident mutation raises `max_live`.
    #[test]
    fn sequential_svd_phases_never_make_conditioner_unet_and_decoder_co_resident() {
        use std::cell::{Cell, RefCell};

        struct Phase<'a> {
            name: &'static str,
            live: &'a Cell<usize>,
            log: &'a RefCell<Vec<&'static str>>,
        }
        impl Drop for Phase<'_> {
            fn drop(&mut self) {
                self.live.set(self.live.get() - 1);
                self.log.borrow_mut().push(match self.name {
                    "conditioner" => "drop-conditioner",
                    "unet" => "drop-unet",
                    "decoder" => "drop-decoder",
                    _ => unreachable!(),
                });
            }
        }

        let live = Cell::new(0usize);
        let max_live = Cell::new(0usize);
        let log = RefCell::new(Vec::new());
        let load = |name: &'static str| {
            let next = live.get() + 1;
            live.set(next);
            max_live.set(max_live.get().max(next));
            log.borrow_mut().push(match name {
                "conditioner" => "load-conditioner",
                "unet" => "load-unet",
                "decoder" => "load-decoder",
                _ => unreachable!(),
            });
            Phase {
                name,
                live: &live,
                log: &log,
            }
        };
        let phase = gen_core::render::video::VideoDenoisePhase::fixed(
            gen_core::MemoryGeometry {
                width: 8,
                height: 8,
                frames: 2,
                batch: 1,
                reference_count: 1,
            },
            2,
            None,
            vec![1., 0.],
            1,
        );
        let cancel = gen_core::CancelFlag::new();
        let mut progress = |_| log.borrow_mut().push("unet-progress");
        let mut state = SequentialState {
            active: None,
            image_embeds: None,
            image_latents: None,
            latents: None,
            on_progress: &mut progress,
        };
        dispatch_svd_offload(
            OffloadPolicy::Sequential,
            &mut state,
            |_| {
                log.borrow_mut().push("resident-route");
                Err(CandleError::Msg(
                    "the sequential policy selected the resident route".into(),
                ))
            },
            |state| {
                run_three_stage_sequential(
                    state,
                    |_| Ok(load("conditioner")),
                    |_, _| {
                        log.borrow_mut().push("use-conditioner");
                        Ok(())
                    },
                    |st| st.load_denoiser(&phase, None, &cancel, || Ok(load("unet"))),
                    |_, st| {
                        assert!(st.active.is_some());
                        log.borrow_mut().push("use-unet");
                        Ok(())
                    },
                    |st| {
                        assert!(st.active.is_some());
                        assert_eq!(log.borrow().last(), Some(&"drop-unet"));
                        st.finish_denoiser()?;
                        log.borrow_mut().push("leave-denoise");
                        Ok(load("decoder"))
                    },
                    |_, _| {
                        log.borrow_mut().push("use-decoder");
                        Ok(())
                    },
                    || {
                        log.borrow_mut().push("sync");
                        Ok(())
                    },
                )
            },
        )
        .unwrap();

        assert_eq!(max_live.get(), 1, "no two SVD phases may be co-resident");
        assert_eq!(
            *log.borrow(),
            vec![
                "load-conditioner",
                "use-conditioner",
                "sync",
                "drop-conditioner",
                "unet-progress",
                "load-unet",
                "use-unet",
                "sync",
                "drop-unet",
                "leave-denoise",
                "load-decoder",
                "use-decoder",
                "sync",
                "drop-decoder"
            ]
        );
    }

    fn ref_req(w: u32, h: u32) -> GenerationRequest {
        GenerationRequest {
            width: w,
            height: h,
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: w,
                    height: h,
                    pixels: vec![0u8; w as usize * h as usize * 3],
                },
                strength: None,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn validate_accepts_img2vid_and_rejects_unsupported() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        // 1024×576 = 16×64 / 9×64 with a well-formed reference passes.
        assert!(g.validate(&ref_req(1024, 576)).is_ok());
        // Missing reference image.
        assert!(g
            .validate(&GenerationRequest {
                width: 512,
                height: 512,
                ..Default::default()
            })
            .is_err());
        // Unaligned size (not a multiple of 64).
        assert!(g.validate(&ref_req(700, 704)).is_err());
        // sc-12587: `SIZE_ALIGN` is the pinned stride SceneWorks ties `requiresDimensionsMultipleOf`
        // to. A multiple of 32 that is not a multiple of SIZE_ALIGN (64) is still rejected — pin the
        // value and mutation-check it (the stride is VAE 8× × UNet 8×, not the bare VAE scale).
        assert_eq!(SIZE_ALIGN, 64);
        // 736 = 23×32 — a multiple of 32 but not SIZE_ALIGN (64).
        let off_align = g.validate(&ref_req(736, 576)).unwrap_err().to_string();
        assert!(off_align.contains("multiple of 64"), "got: {off_align}");

        // Out-of-range frames.
        assert!(g
            .validate(&GenerationRequest {
                frames: Some(MAX_FRAMES + 1),
                ..ref_req(512, 512)
            })
            .is_err());
    }

    #[test]
    fn load_rejects_unwired_surfaces() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec, Quant};
        let lora = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_adapters(vec![
            AdapterSpec::new("/lora.safetensors".into(), 1.0, AdapterKind::Lora),
        ]);
        assert!(matches!(
            load(&lora).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
        let quant = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_quant(Quant::Q8);
        assert!(matches!(
            load(&quant).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
    }

    #[test]
    fn load_rejects_single_file_source() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/w.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("checkpoint directory"), "got: {err}");
    }

    /// sc-12397: the footprint must size the ONE file per component that [`component_vb`] mmaps — NOT the
    /// directory.
    ///
    /// This is the whole reason SVD owns its own footprint rather than letting the consumer sum subdirs.
    /// The upstream `stabilityai/stable-video-diffusion-img2vid-xt` snapshot ships `X.safetensors` AND
    /// `X.fp16.safetensors` side by side in every component dir, so a directory sum roughly DOUBLES a
    /// ~8.9 GiB model — enough for a pre-load VRAM gate to false-reject a card that renders it fine today.
    ///
    /// Kills the mutation that matters: swapping `component_file` for a `safetensors_dir_bytes(dir)` sum
    /// makes every field here read `full + fp16` and the assert fails.
    #[test]
    fn component_footprint_sizes_the_selected_file_not_the_whole_dir() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        // Both dtype variants side by side, as the real snapshot ships them.
        for (sub, stem, full, fp16) in [
            ("unet", "diffusion_pytorch_model", 6_000_u64, 3_000_u64),
            ("vae", "diffusion_pytorch_model", 400, 200),
            ("image_encoder", "model", 2_500, 1_250),
        ] {
            let dir = root.join(sub);
            std::fs::create_dir_all(&dir).unwrap();
            for (name, len) in [
                (format!("{stem}.safetensors"), full),
                (format!("{stem}.fp16.safetensors"), fp16),
            ] {
                std::fs::File::create(dir.join(name))
                    .unwrap()
                    .set_len(len)
                    .unwrap();
            }
        }

        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let fp = component_footprint(&spec).expect("footprint");
        // Default dtype is F32 ⇒ every component takes the FULL file, never the fp16 sibling…
        assert_eq!(fp.dit, 6_000, "unet: the f32 file, not full+fp16 (9_000)");
        assert_eq!(fp.vae, 400, "vae: always f32");
        assert_eq!(fp.text_encoder, 2_500, "image_encoder: the f32 file");
        // …so the total is the load, not the directory. A dir sum would read 13_350.
        assert_eq!(fp.text_encoder + fp.dit + fp.vae, 8_900);
    }

    /// A component the loader cannot resolve contributes `0`, and never errors: the footprint is a
    /// pre-load ADMISSION signal, so "no signal" (⇒ the caller admits) beats refusing a job over an
    /// unreadable path. `Components::load` surfaces the real error moments later.
    #[test]
    fn component_footprint_reports_no_signal_rather_than_failing() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-svd-snapshot".into()));
        let fp = component_footprint(&spec).expect("a missing snapshot is not a footprint error");
        assert_eq!(
            (fp.text_encoder, fp.dit, fp.vae),
            (0, 0, 0),
            "an unreadable snapshot must read as no signal"
        );
    }
}

/// SW-7522: SVD has no text prompt: it conditions on the CLIP image embedding of its reference
/// frame, so no attention reads a caption for NAG to guide. No route declares a NAG capability, and the shared request floor every request passes refuses an active NAG
/// request with a typed `Unsupported` before any weight access, never ignores it. `phi` 0 or
/// `alpha` 0 is the unchanged ordinary path.
#[cfg(test)]
mod nag_refusal_tests {
    use candle_gen::gen_core::{self, FeatureParams, GenerationRequest, NagConfig};

    fn with_nag(phi: f32, alpha: f32) -> GenerationRequest {
        GenerationRequest {
            prompt: "".into(),
            width: 512,
            height: 512,
            frames: None,
            features: FeatureParams {
                nag: Some(NagConfig {
                    negative_prompt: "blurry, distorted, watermark".into(),
                    phi,
                    tau: 2.5,
                    alpha,
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn routes_declare_no_nag_and_the_floor_refuses_active_nag() {
        let registry = super::provider_registry().unwrap();
        let mut routes = 0;
        for route in registry.route_records() {
            let id = route.route_id;
            let capabilities = route.compute_descriptor().capabilities;
            assert!(capabilities.nag.is_none(), "{id}");
            for guidance in [None, Some(1.0)] {
                let active = GenerationRequest {
                    guidance,
                    ..with_nag(4.0, 0.25)
                };
                let error = capabilities
                    .resolve_nag(&active)
                    .expect_err("an active NAG request must be refused");
                assert!(
                    matches!(error, gen_core::Error::Unsupported(_)),
                    "{id}/{guidance:?}: typed Unsupported, got {error:?}"
                );
                assert!(error.to_string().contains("NAG"), "{id}: {error}");
            }
            for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
                let bypass = with_nag(phi, alpha);
                let bypass = capabilities.resolve_nag(&bypass);
                assert!(
                    matches!(bypass, Ok(None)),
                    "{id}: phi {phi} alpha {alpha} is the ordinary path"
                );
            }
            routes += 1;
        }
        assert!(routes > 0);
    }
}
