//! The **`minimax_h3_image` generator**: prompt (and up to 16 reference slots) → image,
//! `MiniMaxAI/MiniMax-H3-Image` on MLX.
//!
//! # Tasks
//!
//! * **`text2image`** — no reference: the phases below.
//! * **`edit`** — 1 to 16 `Conditioning::Reference` / `Conditioning::MultiReference` images,
//!   in request order (`<Picture 1>` is the first). Each reference takes two paths, as upstream:
//!   resized to a 1024 short edge, it goes through H3's Qwen3-VL vision tower and is spliced into the
//!   `Picture i: ` + vision-block presentation ([`MiniMaxH3Tokenizer::image_edit_ids`]);
//!   resized into a `[1024, 2048]` short edge, it is VAE-encoded on its own latent grid
//!   ([`MiniMaxH3ImageVaeEncoder`]), noised to `t = 0.999` and packed in front of the generated
//!   rows ([`ImageLayout::edit`]), held there for every step. The output size is the request's.
//! * **RefMods** (SW-7366) — stored H3 video-VAE latents, one slot per latent frame per copy, packed
//!   after the native references exactly as a native reference's latent is
//!   ([`gen_core_h3::h3_image_refmod`]). They reach neither the vision tower nor the prompt, so a
//!   RefMod-only request encodes its prompt as `text2image` does. RefMods that contribute nothing
//!   leave the request the one it is without them. The composition's denoising-step curve (SW-7368)
//!   re-mixes every slot, native references too, toward its blur per step, as on H3 video.
//!
//! * **NAG** (SW-7517) — with any of the above, an active `nag` config suppresses its negative
//!   prompt inside the same six steps. The negative prompt is encoded through the same text encoder
//!   in the `text2image` presentation, behind an edit's positive vision rows
//!   ([`gen_core_h3::h3_image_nag`]), and bound to the denoiser ([`ImageDenoiser`]). `guidance` and
//!   `negative_prompt` stay unsupported.
//!
//! # Phases (staged; nothing is co-resident)
//!
//! 1. **Conditioning.** The prompt is tokenized verbatim — no chat template, no special tokens —
//!    and truncated to 4096 tokens ([`mlx_gen::gen_core::h3_image::t2i_prompt_ids`]); H3's Qwen3-VL-32B text
//!    encoder runs over it and the layer-50 hidden state is the context. The text encoder is
//!    byte-identical to `MiniMaxAI/MiniMax-H3`'s, so it is read from the staged
//!    [`TEXT_ENCODER_COMPONENT`] (an H3 snapshot's `text_encoder/`) when one is given, else from the
//!    snapshot's own copy. Forced, then released.
//! 2. **Denoise.** `transformer_diffusers/` ([`MiniMaxH3ImageDit`]) over the `[text | image]`
//!    sequence, six fixed steps on [`SigmaSchedule::h3_image_distilled`], step `i` through head `i`,
//!    velocity Euler. Released.
//!
//! Under rung 4 (a [`mlx_gen::gen_core::LoadShape::DeferredMaterialization`] load and a request
//! whose memory block streams, SW-7094) phases 1 and 2 run H3's deferred text encoder and
//! [`MiniMaxH3ImageDit::load_dir_deferred`] one layer / block at a time
//! ([`MiniMaxH3Image::requested_transformer_window`]).
//!
//! 3. **Decode.** `vae_diffusers/` ([`MiniMaxH3ImageVae`]), tiled at the shipped 256 / 64; pixel
//!    normalization reverted; 8-bit by truncation (decoders.py); resized back to the requested size
//!    with Lanczos when the canvas differs.
//!
//! # Size
//!
//! Any positive size. The generation canvas is
//! [`mlx_gen::gen_core::h3_image::generation_canvas`] at upstream's default 4 MP
//! minimum area: a smaller request is generated larger at the same aspect and resized back. None
//! of H3 video's caps (1.03 MP canvas, 2016 px edge, 17n+5 frames) apply.

use std::path::{Path, PathBuf};

use mlx_rs::ops::{add, clip, multiply};
use mlx_rs::{Array, Dtype};

use mlx_gen::gen_core::h3_image::{
    edit_reference_images, latent_grid, reference_noise_seed, reference_vae_size,
    reference_vision_size, request_sampler, request_scheduler, t2i_prompt_ids,
    validate_request as validate_h3_image, FIXED_GUIDANCE, FIXED_STEPS, REFERENCE_AUG_STREAM,
    REFERENCE_NOISE_AUG, REFERENCE_POSTERIOR_STREAM, VAE_SPATIAL_RATIO,
};
use mlx_gen::gen_core::{
    reject_unknown_components, AdapterInstallPolicy, AdapterSurface, Capabilities,
    ConditioningKind, ConditioningSurface, FamilyDriverSpec, GenerationOutput, GenerationRequest,
    Generator, LatentCodecDeclaration, LoadSpec, Modality, ModelBinding, ModelDescriptor,
    NagConfig, NagExecutionReport, OutputSurface, Pass0ConditioningRequirement, Precision,
    PreviewSupport, ProductLimits, Progress, Quant, ResidencyPhaseKind, ResidencyPhaseNode,
    ResidencySurface, RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SamplingSurface,
    SeedAndBatchSemantics, SeedScheme, SizeFloor, StepSupport, TextEncoderDeclaration,
    TextEncoderSurface, WeightPlanDeclaration, WeightSourceKind, WeightsSource,
};
use mlx_gen::{default_seed, Error, Result};

use crate::config::LATENT_CHANNELS;
use crate::denoise::schedule::SigmaSchedule;
use crate::h3_image::dit::{ImageDenoiser, MiniMaxH3ImageDit, NegativeText, IMAGE_DIT_COMPONENT};
use crate::h3_image::layout::ImageLayout;
use crate::image_vae::{MiniMaxH3ImageVae, MiniMaxH3ImageVaeEncoder, IMAGE_VAE_COMPONENT};
use crate::model::TEXT_ENCODER_COMPONENT;
use crate::pipeline::{patchify_video_latents, unpatchify_video_rows, PIXEL_MEAN, PIXEL_STD};
use crate::spatial_tiling::SpatialTiling;
use crate::text_encoder::{
    GroundedVision, MiniMaxH3TeConfig, MiniMaxH3TextEncoder, MiniMaxH3Tokenizer, LM_PREFIX,
    VISION_PREFIX,
};
use gen_core_h3::h3_image_nag::vision_prefix_rows;
use gen_core_h3::h3_image_refmod::H3ImageStepRows;

/// The published provider id.
pub const IMAGE_MODEL_ID: &str = "minimax_h3_image";

/// The descriptor family (the latent space and decoder are this family's own).
pub const FAMILY: &str = "minimax_h3_image";

/// Images one request may ask for. Each is its own packed sequence (upstream packs one request
/// into one sequence), so a count renders sequentially over one encoded prompt and one loaded DiT.
pub const MAX_COUNT: u32 = 8;

/// The loaded generator — paths and precision, no tensors (every phase maps and releases its own).
pub struct MiniMaxH3Image {
    descriptor: ModelDescriptor,
    root: PathBuf,
    dit_dir: PathBuf,
    text_encoder_dir: PathBuf,
    dtype: Dtype,
    memory_strategy: mlx_gen::gen_core::MemoryProviderContract,
    memory_tier: mlx_gen::gen_core::MemoryNumericTier,
    /// LoRA / LoKr adapters (SW-7096), installed on the DiT each time it is mapped for a render
    /// and released with it.
    adapters: Vec<mlx_gen::gen_core::AdapterSpec>,
    /// The load shape this generator was loaded at — the one field rung 4's declaration and its
    /// runtime admission ([`MiniMaxH3Image::requested_transformer_window`]) both read, so the two
    /// cannot disagree about whether the rung exists (SW-7094).
    load_shape: mlx_gen::gen_core::LoadShape,
    /// The sources' header-derived weight bytes, which price a request's RefMod slots
    /// and NAG rows
    /// ([`crate::h3_image::memory::admit_unpriced_rows`]). `None` when the headers cannot be read.
    memory_facts: Option<crate::h3_image::admission::ImageMemoryFacts>,
}

/// Primary typed route declaration for MiniMax-H3-Image (`REG-1`, `AP5`).
pub fn route() -> RouteRecord {
    RouteRecord {
        route_id: IMAGE_MODEL_ID,
        family: FAMILY,
        backend: "mlx",
        modality: Modality::Image,
        mac_only: false,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![TextEncoderDeclaration::new(
                    "qwen3_vl_32b",
                    Some(mlx_gen::gen_core::h3_image::MAX_PROMPT_TOKENS as u32),
                )],
                encoder_contract: None,
                max_prompt_tokens: Some(mlx_gen::gen_core::h3_image::MAX_PROMPT_TOKENS as u32),
                supports_caption_overflow_policy: false,
                supports_prompt_enhancement: false,
                ..Default::default()
            },
            conditioning: ConditioningSurface {
                kinds: vec![
                    ConditioningKind::Reference,
                    ConditioningKind::MultiReference,
                    ConditioningKind::RefModLatent,
                ],
                control_kinds: None,
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec![],
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: mlx_gen::gen_core::h3_image::SAMPLER_NAMES.to_vec(),
                schedulers: mlx_gen::gen_core::h3_image::SCHEDULER_NAMES.to_vec(),
                guidance_methods: vec![],
                supports_guidance: false,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: true,
            },
            denoiser: ModelBinding::family_driver(
                FamilyDriverSpec::new(crate::drivers::h3_driver_support(IMAGE_MODEL_ID))
                    .with_pag(mlx_gen::gen_core::h3_image::minimax_h3_image_pag_capability())
                    .with_nag(mlx_gen::gen_core::h3_image::minimax_h3_image_nag_capability()),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("minimax_h3_image_vae"),
                output_latent_space: None,
                pixel_stride: Some(VAE_SPATIAL_RATIO * 2),
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&mlx_gen::codecs::H3_IMAGE_TILING_LAW),
                normalization: Some(mlx_gen::codecs::H3_LEARNED_NORMALIZATION),
            },
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
                .with_routing(mlx_gen::gen_core::CanonicalAdapterRouting::new(
                    "minimax-h3-image-mlx",
                    "transformer",
                    mlx_gen::gen_core::adapter_routing::families::minimax_h3_alias_table(),
                    true,
                )),
            residency: ResidencySurface {
                lifetime_graph: vec![
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl_32b"],
                        true,
                    ),
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::Denoise,
                        ["minimax_h3_image_dit"],
                        true,
                    ),
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::Decode,
                        ["minimax_h3_image_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: false,
                unconditionally_engages_staged_residency: true,
                ..Default::default()
            },
            weight_plan: WeightPlanDeclaration {
                source_kind: WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::minimax_h3_image_weight_plan()),
                ..Default::default()
            },
            output: OutputSurface {
                preview: PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            supported_family_extensions: vec![mlx_gen::gen_core::FamilyExtensionKind::H3RefMods],
            memory_contract: Some(crate::h3_image::memory::image_memory_contract_spec()),
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: 1,
            max_size: u32::MAX,
            size_floor: SizeFloor::RangeChecked,
            supported_steps: StepSupport::Exact(vec![FIXED_STEPS]),
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: MAX_COUNT,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(FIXED_STEPS),
            guidance: None,
            sampler: Some(mlx_gen::gen_core::h3_image::SAMPLER_NAMES[0]),
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_memory_registration(crate::h3_image::memory::IMAGE_MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::h3_image::memory::runtime_facts)
            .with_memory_execution_registration(crate::h3_image::memory::IMAGE_MEMORY_EXECUTION),
    }
}

/// The identity, modality and capability surface, computed from `route`.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// Resolve the text-encoder directory: the staged [`TEXT_ENCODER_COMPONENT`] (an H3 snapshot's
/// `text_encoder/`, byte-identical to this repository's) or `root/text_encoder`.
fn resolve_text_encoder_dir(root: &Path, spec: &LoadSpec) -> PathBuf {
    match spec.components.get(TEXT_ENCODER_COMPONENT) {
        Some(WeightsSource::Dir(p)) => p.clone(),
        _ => root.join(TEXT_ENCODER_COMPONENT),
    }
}

/// Load the generator from a `MiniMaxAI/MiniMax-H3-Image` snapshot root. Probes every file the
/// render reads and reads no tensor.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Ok(Box::new(load_image(spec)?))
}

/// [`load`] without the box — the trainer (SW-7097) encodes its dataset and renders its previews
/// through the generator's own phases.
#[doc(hidden)]
pub fn load_image(spec: &LoadSpec) -> Result<MiniMaxH3Image> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(Error::Msg(format!(
                "{IMAGE_MODEL_ID}: expected a MiniMax-H3-Image snapshot directory (the dir holding \
                 `{IMAGE_DIT_COMPONENT}/`), not a single file"
            )))
        }
    };
    reject_unknown_components(
        spec,
        &[TEXT_ENCODER_COMPONENT, IMAGE_DIT_COMPONENT],
        IMAGE_MODEL_ID,
    )?;
    let text_encoder_dir = resolve_text_encoder_dir(&root, spec);
    let dit_dir = crate::h3_image::tier::resolve_dit_dir(&root, spec);
    let mut probes: Vec<PathBuf> = vec![
        dit_dir.join("config.json"),
        root.join(IMAGE_VAE_COMPONENT).join("config.json"),
        root.join("tokenizer").join("tokenizer.json"),
        root.join("tokenizer").join("tokenizer_config.json"),
    ];
    probes.extend(
        crate::text_encoder::TE_SHARDS
            .map(|i| text_encoder_dir.join(format!("model-{i:05}-of-00014.safetensors"))),
    );
    for path in probes {
        if !path.is_file() {
            return Err(Error::Msg(format!(
                "{IMAGE_MODEL_ID}: missing {} — point at a MiniMax-H3-Image snapshot root holding \
                 `{IMAGE_DIT_COMPONENT}/`, `{IMAGE_VAE_COMPONENT}/` and `tokenizer/`, and stage \
                 MiniMax-H3's `text_encoder/` as the '{TEXT_ENCODER_COMPONENT}' component when \
                 this snapshot does not carry it",
                path.display()
            )));
        }
    }
    crate::h3_image::tier::reconcile(&dit_dir, &text_encoder_dir, spec)?;
    let dtype = match spec.precision {
        Precision::Fp32 => Dtype::Float32,
        _ => Dtype::Bfloat16,
    };
    let memory_strategy = crate::h3_image::memory::contract_for(spec).map_err(Error::from)?;
    Ok(MiniMaxH3Image {
        descriptor: descriptor(),
        root,
        dit_dir,
        text_encoder_dir,
        dtype,
        memory_strategy,
        memory_tier: mlx_gen::request_scope::loaded_tier(spec),
        adapters: spec.adapters.clone(),
        load_shape: spec.load_shape,
        memory_facts: crate::h3_image::admission::ImageMemoryFacts::resolve(spec).ok(),
    })
}

/// Reject a request this model cannot serve, before any weight is read: the family contract
/// (gen-core's `h3_image` refusals) first, then the shared floor.
pub fn validate_request(caps: &Capabilities, req: &GenerationRequest) -> Result<()> {
    if req.prompt.trim().is_empty() {
        return Err(Error::Msg(format!(
            "{IMAGE_MODEL_ID}: prompt must not be empty"
        )));
    }
    let references = edit_reference_images(&req.conditioning)
        .map_err(|r| Error::from(mlx_gen::gen_core::Error::from(r)))?;
    validate_h3_image(
        req.width,
        req.height,
        None,
        req.steps.unwrap_or(FIXED_STEPS),
        req.guidance,
        req.negative_prompt
            .as_deref()
            .is_some_and(|n| !n.trim().is_empty()),
        references.len(),
    )
    .map_err(|r| Error::from(mlx_gen::gen_core::Error::from(r)))?;
    request_sampler(req).map_err(|r| Error::from(mlx_gen::gen_core::Error::from(r)))?;
    request_scheduler(req).map_err(|r| Error::from(mlx_gen::gen_core::Error::from(r)))?;
    // Guidance 1.0 is the family's documented no-op, admitted above; the shared floor refuses any
    // guidance on a model without CFG, so it sees the request without it.
    if req.guidance == Some(FIXED_GUIDANCE) {
        let mut floor = req.clone();
        floor.guidance = None;
        caps.validate_request(IMAGE_MODEL_ID, &floor)?;
    } else {
        caps.validate_request(IMAGE_MODEL_ID, req)?;
    }
    let _plan = crate::drivers::render_image_plan_for_request(req)?;
    Ok(())
}

/// The tiling one request decodes at: always the shipped 256 / 64. A request naming that pair
/// gets it; one naming anything else is refused, not clamped.
pub fn decode_tiling_for(req: &GenerationRequest) -> Result<SpatialTiling> {
    let Some(memory) = req.memory else {
        return Ok(SpatialTiling::default());
    };
    if !memory.tile_vae_decode {
        return Ok(SpatialTiling::default());
    }
    let edge = memory
        .decode_tile_edge
        .unwrap_or(crate::image_vae::IMAGE_DECODE_TILE_EDGE);
    let overlap = memory
        .decode_overlap
        .unwrap_or(crate::image_vae::IMAGE_DECODE_OVERLAP);
    crate::h3_image::memory::validate_decode_geometry(edge, overlap).map_err(Error::from)?;
    Ok(SpatialTiling::square(edge as i32, overlap as i32))
}

/// Seeded noise for one image, drawn as `[1, C, 1, H, W]` and patchified (before_denoise.py draws
/// the latent tensor, then packs it).
pub fn initial_rows(layout: &ImageLayout, seed: u64) -> Result<Array> {
    let key = mlx_rs::random::key(seed)?;
    let noise = mlx_rs::random::normal::<f32>(
        &[
            1,
            LATENT_CHANNELS as i32,
            1,
            layout.latent_height(),
            layout.latent_width(),
        ],
        None,
        None,
        Some(&key),
    )?;
    patchify_video_latents(&noise, layout.patch())
}

/// `[1, 3, H, W]` ImageNet-normalized RGB → one 8-bit RGB image, reverting the normalization,
/// clamping, and quantizing by **truncation** as the released pipeline does (decoders.py:156-161).
pub fn decoded_to_image(decoded: &Array) -> Result<mlx_gen::media::Image> {
    let s = decoded.shape();
    if s.len() != 4 || s[0] != 1 || s[1] != 3 {
        return Err(Error::Msg(format!(
            "{IMAGE_MODEL_ID} decode: expected [1, 3, H, W], got {s:?}"
        )));
    }
    let x = decoded.as_dtype(Dtype::Float32)?;
    let mean = Array::from_slice(&PIXEL_MEAN, &[1, 3, 1, 1]);
    let std = Array::from_slice(&PIXEL_STD, &[1, 3, 1, 1]);
    let px = clip(&add(&multiply(&x, &std)?, &mean)?, (0.0, 1.0))?;
    let px = mlx_rs::ops::floor(&clip(
        &multiply(&px, Array::from_f32(255.0))?,
        (0.0, 255.0),
    )?)?
    .as_dtype(Dtype::Uint8)?
    .transpose_axes(&[0, 2, 3, 1])?;
    // The shared splitter forces logical C-order before reading the host buffer.
    mlx_gen::image::u8_frames_to_images(&px)?
        .pop()
        .ok_or_else(|| Error::Msg(format!("{IMAGE_MODEL_ID} decode: no image decoded")))
}

/// Resize an 8-bit RGB image to `width x height` with PIL-equivalent Lanczos, as the released
/// pipeline's `VaeImageProcessor.resize` does; a same-size image is returned unchanged.
pub fn resize_to_request(
    image: mlx_gen::media::Image,
    width: u32,
    height: u32,
) -> Result<mlx_gen::media::Image> {
    if (image.width, image.height) == (width, height) {
        return Ok(image);
    }
    let resized = mlx_gen::gen_core::imageops::resize_lanczos_u8(
        &image.pixels,
        image.height as usize,
        image.width as usize,
        height as usize,
        width as usize,
    )?;
    Ok(mlx_gen::media::Image {
        width,
        height,
        pixels: resized
            .into_iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect(),
    })
}

/// One reference resized for one of its consumers, PIL-Lanczos as `VaeImageProcessor.resize`
/// does; a reference already at `(width, height)` keeps its pixels.
pub fn resize_reference(
    image: &mlx_gen::media::Image,
    (width, height): (u32, u32),
) -> Result<mlx_gen::media::Image> {
    resize_to_request(image.clone(), width, height)
}

/// The VAE copy's pixels: cropped at the top left to whole [`VAE_SPATIAL_RATIO`] cells, then
/// ImageNet-normalized to `[1, 3, H, W]` (`MiniMaxH3ImageEditVaeEncoderStep`).
pub fn reference_vae_pixels(image: &mlx_gen::media::Image) -> Result<Array> {
    let r = VAE_SPATIAL_RATIO;
    let (w, h) = (image.width / r * r, image.height / r * r);
    if w == 0 || h == 0 {
        return Err(Error::Msg(format!(
            "{IMAGE_MODEL_ID}: a {}x{} reference holds no whole {r}px VAE cell",
            image.width, image.height
        )));
    }
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h as usize {
        let row = y * image.width as usize * 3;
        pixels.extend_from_slice(&image.pixels[row..row + w as usize * 3]);
    }
    let cropped = mlx_gen::media::Image {
        width: w,
        height: h,
        pixels,
    };
    Ok(crate::keyframe::keyframe_to_vae_pixels(&cropped)?.reshape(&[1, 3, h as i32, w as i32])?)
}

/// Seeded `[shape]` standard-normal noise for an edit's per-reference draws: the posterior
/// sample ([`REFERENCE_POSTERIOR_STREAM`]) and the conditioning augmentation
/// ([`REFERENCE_AUG_STREAM`]) of reference slot `index`, each keyed by [`reference_noise_seed`].
pub fn reference_noise(seed: u64, stream: u64, index: usize, shape: &[i32]) -> Result<Array> {
    let key = mlx_rs::random::key(reference_noise_seed(seed, stream, index))?;
    Ok(mlx_rs::random::normal::<f32>(
        shape,
        None,
        None,
        Some(&key),
    )?)
}

/// An edit's conditioning rows: every reference latent `[1, 24, h, w]` noised to
/// [`REFERENCE_NOISE_AUG`] with its `noise` (`scale_noise`, `t · x + (1 - t) · n` in float32),
/// patchified as one latent frame, and concatenated in packed order —
/// `MiniMaxH3ImageEditPrepareLatentsStep`. Returns `[1, num_reference_rows, 96]`.
pub fn reference_condition_rows(
    latents: &[Array],
    noise: &[Array],
    patch: [i32; 3],
) -> Result<Array> {
    if latents.len() != noise.len() || latents.is_empty() {
        return Err(Error::Msg(format!(
            "{IMAGE_MODEL_ID}: {} reference latents for {} noise tensors",
            latents.len(),
            noise.len()
        )));
    }
    let mut rows = Vec::with_capacity(latents.len());
    for (latent, n) in latents.iter().zip(noise) {
        let latent = latent.as_dtype(Dtype::Float32)?;
        let noised = crate::conditioning::scale_noise(&latent, REFERENCE_NOISE_AUG, n)?;
        rows.push(patchify_video_latents(&noised.expand_dims(2)?, patch)?);
    }
    Ok(mlx_rs::ops::concatenate_axis(&rows, 1)?)
}

/// Every reference slot's latent, `[1, 24, h, w]`, in packed order: the native references' encoded
/// ones, then the RefMods' stored ones. Under a denoising-step curve it also holds each latent's blur
/// and the curve's mix per step, so a render cannot have one without the other.
struct SlotLatents {
    clean: Vec<Array>,
    curve: Option<(Vec<Array>, Vec<f32>)>,
}

impl SlotLatents {
    fn new(
        natives: Vec<Array>,
        slots: &gen_core_h3::h3_image_refmod::H3ImageSlots,
        conditioning: &[mlx_gen::gen_core::Conditioning],
        timesteps: &[f32],
    ) -> Result<Self> {
        let to_device = |l: &mlx_gen::gen_core::refmod::RefModLatentTensor| {
            Array::from_slice(
                l.data(),
                &[1, l.channels() as i32, l.height() as i32, l.width() as i32],
            )
        };
        let mixes = slots.remixed_steps(timesteps);
        let refmods = slots.refmod_latents(conditioning, mixes.is_some())?;
        let curve = refmods
            .blurred
            .zip(mixes)
            .map(|(blurred, mixes)| -> Result<_> {
                let mut all = natives
                    .iter()
                    .map(|l| {
                        let blurred = crate::step_curve::blurred_latent(&l.expand_dims(2)?)?;
                        Ok(blurred.squeeze_axes(&[2])?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                all.extend(blurred.iter().map(to_device));
                Ok((all, mixes))
            })
            .transpose()?;
        let mut clean = natives;
        clean.extend(refmods.clean.iter().map(to_device));
        Ok(Self { clean, curve })
    }

    /// The image seeded `seed`'s packed rows, and its reference rows per step under a curve. The slots'
    /// rows lead the packed image stream, noised to 0.999 with one draw per slot after the generated
    /// image's own `noise`; the blurred rows take the same draws.
    fn pack(
        &self,
        noise: Array,
        seed: u64,
        patch: [i32; 3],
    ) -> Result<(Array, Option<H3ImageStepRows<Array>>)> {
        if self.clean.is_empty() {
            return Ok((noise, None));
        }
        let aug = self
            .clean
            .iter()
            .enumerate()
            .map(|(i, l)| reference_noise(seed, REFERENCE_AUG_STREAM, i, l.shape()))
            .collect::<Result<Vec<_>>>()?;
        let clean = reference_condition_rows(&self.clean, &aug, patch)?;
        let packed = mlx_rs::ops::concatenate_axis(&[clean.clone(), noise], 1)?;
        let step_rows = match &self.curve {
            None => None,
            Some((blurred, mixes)) => Some(H3ImageStepRows::new(
                clean,
                reference_condition_rows(blurred, &aug, patch)?,
                mixes.clone(),
            )),
        };
        Ok((packed, step_rows))
    }
}

/// Drop a component and drain MLX's allocator cache (H3's retried drain).
fn release<T>(component: T) {
    drop(component);
    mlx_gen::residency::drain_allocator_cache();
}

/// One caption's layer-50 context, with the vision rows `grounded` fills when it has image pads.
/// Forced before it returns: a lazy context still references every encoder weight. Forced inside
/// the prompt encoding, so that its progress events bound the encoder's work.
fn encode_caption(
    te: &MiniMaxH3TextEncoder,
    ids: &[i32],
    grounded: Option<&GroundedVision>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    let len = ids.len() as i32;
    let input_ids = Array::from_slice(ids, &[1, len]);
    let mask = Array::from_slice(&vec![1i32; ids.len()], &[1, len]);
    mlx_gen::gen_core::with_prompt_encoding(on_progress, || {
        let context = match grounded {
            None => te.forward(&input_ids, &mask),
            Some(grounded) => te.forward_with_images(
                &input_ids,
                &mask,
                &grounded.embeds,
                &grounded.deepstack,
                &grounded.grids,
            ),
        }?;
        mlx_gen::exec_policy::materialize(&context)?;
        Ok(context)
    })
}

/// The negative caption as text alone, in the `text2image` presentation.
fn encode_text_negative(
    te: &MiniMaxH3TextEncoder,
    tok: &MiniMaxH3Tokenizer,
    prompt: &str,
    cancel: &mlx_gen::CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<NegativeText> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let ids = t2i_prompt_ids(tok.ids(prompt)?)?;
    Ok(NegativeText {
        context: encode_caption(te, &ids, None, on_progress)?,
        tags: vec![mlx_gen::gen_core::h3_image::TEXT_TAG; ids.len()],
        shared_rows: 0,
    })
}

/// Put the positive edit caption's rows through its last vision block in front of `text`, to be
/// shared by both branches.
fn reuse_vision(context: &Array, tags: &[i32], text: NegativeText) -> Result<NegativeText> {
    let shared_rows = vision_prefix_rows(tags);
    let prefix = crate::tensor::slice_axis(context, 1, 0, shared_rows as i32)?;
    let context = mlx_rs::ops::concatenate_axis(&[&prefix, &text.context], 1)?;
    mlx_gen::exec_policy::materialize(&context)?;
    Ok(NegativeText {
        context,
        tags: [&tags[..shared_rows], &text.tags[..]].concat(),
        shared_rows,
    })
}

/// NAG as a request asks for it (SW-7517): resolved once through the shared policy
/// ([`Capabilities::resolve_nag`]), before any encode or weight access. `generate_impl` reads NAG
/// only through this — the negative caption it encodes, what it binds to the denoiser and what it
/// reports. An inactive config (`phi = 0` or `alpha = 0`, SW-F405 E2) resolves to no NAG: it is the
/// NAG-off request, with nothing encoded, bound or reported.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestNag<'a> {
    config: Option<&'a NagConfig>,
}

impl<'a> RequestNag<'a> {
    /// What `req` asks of NAG under `capabilities`; a request the policy refuses is an error.
    pub(crate) fn resolve(capabilities: &Capabilities, req: &'a GenerationRequest) -> Result<Self> {
        Ok(Self {
            config: capabilities.resolve_nag(req)?,
        })
    }

    /// The negative caption to encode beside the prompt; `None` encodes none.
    pub(crate) fn negative_prompt(&self) -> Option<&'a str> {
        self.config.map(|nag| nag.negative_prompt.as_str())
    }

    /// Bind `negative`, the encoded [`Self::negative_prompt`], to `denoiser`. Without NAG nothing is
    /// bound.
    pub(crate) fn bind(
        &self,
        denoiser: &mut ImageDenoiser,
        negative: Option<&NegativeText>,
    ) -> Result<()> {
        if let Some((config, negative)) = self.config.zip(negative) {
            denoiser.bind_negative(negative, config)?;
        }
        Ok(())
    }

    /// The report of NAG over `steps` steps; `None` without NAG.
    pub(crate) fn execution_report(&self, steps: u32) -> Option<NagExecutionReport> {
        self.config.map(|nag| nag.execution_report(steps))
    }
}

impl MiniMaxH3Image {
    /// The snapshot root this generator reads.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The resolved DiT directory (the staged tier's `transformer_diffusers/`).
    pub fn dit_dir(&self) -> &Path {
        &self.dit_dir
    }

    /// The resolved text-encoder directory.
    pub fn text_encoder_dir(&self) -> &Path {
        &self.text_encoder_dir
    }

    /// Build the request's text encoder at the residency [`Self::requested_transformer_window`]
    /// admitted: resident over the mapped shards, or H3's deferred encoder with a per-window
    /// layer rebuild (rung 4, SW-7094). One constructor for both presentations, so `text2image`
    /// cannot stream while `edit` silently stays resident.
    fn build_te(
        &self,
        w: Option<&mlx_gen::weights::Weights>,
        cfg: &MiniMaxH3TeConfig,
        window: Option<u32>,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<MiniMaxH3TextEncoder> {
        match (window, w) {
            (None, Some(w)) => MiniMaxH3TextEncoder::from_weights(w, LM_PREFIX, cfg),
            (Some(window), None) => {
                let mut te = MiniMaxH3TextEncoder::from_dir_deferred(
                    &self.text_encoder_dir,
                    LM_PREFIX,
                    cfg,
                )?;
                te.set_block_window(window as usize, cancel.clone())?;
                Ok(te)
            }
            _ => Err(Error::Msg(format!(
                "{IMAGE_MODEL_ID}: a resident text encoder builds from mapped shards and a \
                 windowed one from none"
            ))),
        }
    }

    /// Encode the prompt (layer-50 hidden state) and release the text encoder. `window` is the
    /// rung-4 layer window, `None` for the resident encoder.
    pub fn encode_prompt(
        &self,
        prompt: &str,
        window: Option<u32>,
        cancel: &mlx_gen::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        Ok(self
            .encode_prompts(prompt, None, window, cancel, on_progress)?
            .0)
    }

    /// [`Self::encode_prompt`], and the negative caption of active NAG through the same text
    /// encoder.
    fn encode_prompts(
        &self,
        prompt: &str,
        negative: Option<&str>,
        window: Option<u32>,
        cancel: &mlx_gen::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Array, Option<NegativeText>)> {
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let ids = t2i_prompt_ids(tok.ids(prompt)?)?;
        // Under a window the shard map is skipped: `from_dir_deferred` reads only `embed_tokens`,
        // and a retained map would keep every layer tensor reachable across the windowed walk.
        let w = match window {
            None => Some(crate::text_encoder::map_shards(
                &self.text_encoder_dir,
                false,
            )?),
            Some(_) => None,
        };
        let cfg = MiniMaxH3TeConfig::qwen3_vl_32b();
        let te = self.build_te(w.as_ref(), &cfg, window, cancel)?;
        let context = encode_caption(&te, &ids, None, on_progress)?;
        let negative = negative
            .map(|prompt| encode_text_negative(&te, &tok, prompt, cancel, on_progress))
            .transpose()?;
        release((te, w));
        Ok((context, negative))
    }

    /// The `edit` presentation (`MiniMaxH3ImageEditTextEncoderStep`): H3's Qwen3-VL vision tower
    /// over every vision-resized reference, spliced into the `Picture i: ` + vision-block
    /// presentation, then the layer-50 context. Returns the context and its per-row tags.
    pub fn encode_edit_prompt(
        &self,
        prompt: &str,
        vision_images: &[mlx_gen::media::Image],
        window: Option<u32>,
        cancel: &mlx_gen::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Array, Vec<i32>)> {
        let (context, tags, _) =
            self.encode_edit_prompts(prompt, None, vision_images, window, cancel, on_progress)?;
        Ok((context, tags))
    }

    /// [`Self::encode_edit_prompt`], and the negative caption of active NAG: its prompt through the
    /// same text encoder alone, behind the positive caption's vision rows.
    fn encode_edit_prompts(
        &self,
        prompt: &str,
        negative: Option<&str>,
        vision_images: &[mlx_gen::media::Image],
        window: Option<u32>,
        cancel: &mlx_gen::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Array, Vec<i32>, Option<NegativeText>)> {
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let shard = self.text_encoder_dir.join(format!(
            "model-{:05}-of-00014.safetensors",
            crate::text_encoder::VISION_SHARD
        ));
        if !shard.is_file() {
            return Err(Error::Msg(format!(
                "{IMAGE_MODEL_ID}: an edit reads the vision tower from {} (MiniMax-H3's \
                 text_encoder/ shard {}), which is missing",
                shard.display(),
                crate::text_encoder::VISION_SHARD
            )));
        }
        let mut w = crate::text_encoder::map_shards(&self.text_encoder_dir, true)?;
        let vision = crate::text_encoder::load_vision_tower_from_weights(
            &w,
            VISION_PREFIX,
            crate::model::VISION_GROUP_SIZE,
        )?;
        w.materialize_accessed()?;
        let refs: Vec<&mlx_gen::media::Image> = vision_images.iter().collect();
        let grounded = crate::text_encoder::run_vision(&vision, &refs)?;
        let mut forced: Vec<&Array> = grounded.embeds.iter().collect();
        forced.extend(grounded.deepstack.iter().flatten());
        mlx_gen::exec_policy::materialize_all(forced)?;
        release(vision);
        w.remove_prefix(VISION_PREFIX);

        let (ids, tags) = tok.image_edit_ids(prompt, &grounded.counts)?;
        let cfg = MiniMaxH3TeConfig::qwen3_vl_32b();
        // Under a window the mapped shards are released before the encoder is built: the deferred
        // loader reopens the staged directory per window (H3's `encode_prompt_grounded`).
        let w = match window {
            None => Some(w),
            Some(_) => {
                release(w);
                None
            }
        };
        let te = self.build_te(w.as_ref(), &cfg, window, cancel)?;
        let context = encode_caption(&te, &ids, Some(&grounded), on_progress)?;
        if context.shape()[1] != tags.len() as i32 {
            return Err(Error::Msg(format!(
                "{IMAGE_MODEL_ID}: the edit context has {} rows but {} modality tags",
                context.shape()[1],
                tags.len()
            )));
        }
        // The negative prompt alone, behind the positive caption's vision rows
        // (`gen_core_h3::h3_image_nag`).
        let negative = negative
            .map(|prompt| {
                let text = encode_text_negative(&te, &tok, prompt, cancel, on_progress)?;
                reuse_vision(&context, &tags, text)
            })
            .transpose()?;
        release((te, w, grounded));
        Ok((context, tags, negative))
    }

    /// Every VAE-resized reference's conditioning latent `[1, 24, h, w]` on its own grid
    /// (`MiniMaxH3ImageEditVaeEncoderStep`), the posterior sampled with [`reference_noise`]
    /// stream 0. The encoder is loaded, used and released here.
    pub fn encode_reference_latents(
        &self,
        vae_images: &[mlx_gen::media::Image],
        seed: u64,
        patch: [i32; 3],
    ) -> Result<Vec<Array>> {
        let encoder = MiniMaxH3ImageVaeEncoder::load(&self.root)?;
        let mut latents = Vec::with_capacity(vae_images.len());
        for (i, image) in vae_images.iter().enumerate() {
            let posterior = encoder.encode(&reference_vae_pixels(image)?)?;
            let noise = reference_noise(
                seed,
                REFERENCE_POSTERIOR_STREAM,
                i,
                posterior.mean().shape(),
            )?;
            let latent = encoder.reference_latent(&posterior, &noise, (patch[1], patch[2]))?;
            mlx_gen::exec_policy::materialize(&latent)?;
            latents.push(latent);
        }
        release(encoder);
        Ok(latents)
    }

    /// The rung-4 admission for one request (SW-7094): `Some(window)` routes the render through
    /// the deferred loaders ([`MiniMaxH3ImageDit::load_dir_deferred`],
    /// [`MiniMaxH3TextEncoder::from_dir_deferred`]), `None` is the resident staged path.
    ///
    /// Each guard mirrors a declaration clause of [`crate::h3_image::memory`], because a request
    /// the contract refuses must be refused here even without a request scope, and one it admits
    /// must not be silently downgraded:
    ///
    /// * the load shape must be [`mlx_gen::gen_core::LoadShape::DeferredMaterialization`] — rung
    ///   4's prerequisite, and what `memory::streamable` resolves `Implemented` on;
    /// * the component must be [`mlx_gen::gen_core::TransformerComponent::Both`] — the only
    ///   declared arm (the conditioning phase is the taller one at every tier);
    /// * the window must be the published singleton
    ///   [`crate::h3_image::memory::IMAGE_TRANSFORMER_WINDOW_SIZE`].
    ///
    /// Adapters are admitted: the block stream re-applies them to every rebuilt block (SW-7096).
    pub fn requested_transformer_window(&self, req: &GenerationRequest) -> Result<Option<u32>> {
        use mlx_gen::gen_core::{LoadShape, TransformerComponent};
        let Some(memory) = req.memory.filter(|memory| memory.stream_transformer_blocks) else {
            return Ok(None);
        };
        if self.load_shape != LoadShape::DeferredMaterialization {
            return Err(Error::Unsupported(format!(
                "{IMAGE_MODEL_ID}: transformer streaming (rung 4) requires a \
                 LoadShape::DeferredMaterialization load; this generator was loaded resident, \
                 where the rung is declared Missing"
            )));
        }
        let component = memory
            .transformer_window_component
            .unwrap_or(TransformerComponent::Dit);
        if component != TransformerComponent::Both {
            return Err(Error::Unsupported(format!(
                "{IMAGE_MODEL_ID}: transformer streaming is declared for TransformerComponent::Both \
                 only — got {component:?}"
            )));
        }
        let size = memory
            .transformer_window_size
            .unwrap_or(crate::h3_image::memory::IMAGE_TRANSFORMER_WINDOW_SIZE);
        if size != crate::h3_image::memory::IMAGE_TRANSFORMER_WINDOW_SIZE {
            return Err(Error::Unsupported(format!(
                "{IMAGE_MODEL_ID}: transformer window {size} is outside the published domain [{}]",
                crate::h3_image::memory::IMAGE_TRANSFORMER_WINDOW_SIZE
            )));
        }
        Ok(Some(size))
    }

    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<mlx_gen::gen_core::GenerationReport> {
        self.validate(req)?;
        let resolved_pag = self
            .descriptor
            .capabilities
            .resolve_pag(IMAGE_MODEL_ID, req)?;
        let nag = RequestNag::resolve(&self.descriptor.capabilities, req)?;
        let negative_prompt = nag.negative_prompt();
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let retries_before = mlx_gen::coherence::retries();
        // Resolved before any weight maps, so an unadmitted geometry or window is a request error.
        let tiling = decode_tiling_for(req)?;
        let window = self.requested_transformer_window(req)?;
        // Rung 3: an undeclared chunk size is refused here; the budget itself depends on the
        // packed sequence and is resolved once the layout is known.
        crate::h3_image::memory::requested_bounded_attention(req.memory, 0).map_err(Error::from)?;
        // The same canvas admission sized this request's resources from.
        let (canvas_w, canvas_h) = crate::h3_image::memory::admission_canvas(req.width, req.height)
            .map_err(Error::from)?;
        let (latent_h, latent_w) = latent_grid(canvas_w, canvas_h)?;
        let seed = req.seed.unwrap_or_else(default_seed);
        let count = req.count.max(1);
        let sampler =
            request_sampler(req).map_err(|r| Error::from(mlx_gen::gen_core::Error::from(r)))?;
        let scheduler =
            request_scheduler(req).map_err(|r| Error::from(mlx_gen::gen_core::Error::from(r)))?;
        mlx_gen::image_execution::policy(
            "h3_image_scheduler",
            serde_json::json!({ "scheduler": scheduler.name() }),
        );

        let references = edit_reference_images(&req.conditioning)
            .map_err(|r| Error::from(mlx_gen::gen_core::Error::from(r)))?;
        let schedule = SigmaSchedule::h3_image(scheduler)?;
        let slots = gen_core_h3::h3_image_refmod::request_image_slots(req)?;
        if !slots.is_empty() {
            let image_seeds: Vec<u64> = (0..count)
                .map(|n| seed.wrapping_add(u64::from(n)))
                .collect();
            mlx_gen::image_execution::policy(
                "h3_image_reference_slots",
                slots.execution_fact(&image_seeds, schedule.timesteps()),
            );
        }
        mlx_gen::image_execution::policy(
            "h3_image_residency",
            serde_json::json!({
                "transformer_window": window,
                "dtype": format!("{:?}", self.dtype),
                "canvas": [canvas_w, canvas_h],
                "reference_count": references.len(),
            }),
        );
        mlx_gen::image_execution::policy_debug("h3_image_decode_tiling", &tiling);
        if let Some(pag) = resolved_pag.as_ref() {
            mlx_gen::image_execution::policy_debug("h3_image_pag", pag);
        }
        let patch = crate::dit::config::MiniMaxH3ImageDitConfig::default()
            .base
            .patch_size;

        // --- 1. conditioning ---------------------------------------------------------------
        // An edit's references are resized once per consumer; neither copy is resized to the
        // generated image's size.
        on_progress(Progress::Loading(mlx_gen::gen_core::LoadPhase::TextEncoder));
        let (context, text_tags, negative, native_latents) = if references.is_empty() {
            let (context, negative) = self.encode_prompts(
                &req.prompt,
                negative_prompt,
                window,
                &req.cancel,
                on_progress,
            )?;
            let n = context.shape()[1];
            (
                context,
                vec![mlx_gen::gen_core::h3_image::TEXT_TAG; n as usize],
                negative,
                Vec::new(),
            )
        } else {
            let vision_images = references
                .iter()
                .map(|r| resize_reference(r, reference_vision_size(r.width, r.height)))
                .collect::<Result<Vec<_>>>()?;
            let (context, tags, negative) = self.encode_edit_prompts(
                &req.prompt,
                negative_prompt,
                &vision_images,
                window,
                &req.cancel,
                on_progress,
            )?;
            drop(vision_images);
            if req.cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let vae_images = references
                .iter()
                .map(|r| resize_reference(r, reference_vae_size(r.width, r.height)))
                .collect::<Result<Vec<_>>>()?;
            let latents = self.encode_reference_latents(&vae_images, seed, patch)?;
            (context, tags, negative, latents)
        };
        // RefMod slots follow every native slot; from here on a slot is a slot.
        let slot_latents = SlotLatents::new(
            native_latents,
            &slots,
            &req.conditioning,
            schedule.timesteps(),
        )?;
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        // --- 2. denoise --------------------------------------------------------------------
        on_progress(Progress::Loading(mlx_gen::gen_core::LoadPhase::Renderer));
        let mut dit = match window {
            None => MiniMaxH3ImageDit::load_dir(&self.dit_dir, self.dtype)?,
            Some(_) => MiniMaxH3ImageDit::load_dir_deferred(&self.dit_dir, self.dtype)?,
        };
        if !self.adapters.is_empty() {
            // Strict, like H3 video: an unmatched target or a file that matched nothing fails the
            // render here rather than producing an image the LoRA barely touched. Under rung 4 the
            // block residuals land in the stream's overlay and are forced once here. The image
            // entry's absent-alpha fallback is `alpha = rank` (the diffusers/PEFT convention).
            crate::adapters::apply_minimax_h3_image_adapters(&mut dit, &self.adapters)?;
            dit.materialize_streamed_adapters()?;
        }
        debug_assert_eq!(patch, dit.config().base.patch_size);
        let layout = if slot_latents.clean.is_empty() {
            ImageLayout::t2i(
                context.shape()[1],
                latent_h as i32,
                latent_w as i32,
                dit.config().base.patch_size,
            )?
        } else {
            let grids: Vec<(i32, i32)> = slot_latents
                .clean
                .iter()
                .map(|l| (l.shape()[2], l.shape()[3]))
                .collect();
            ImageLayout::edit(
                &text_tags,
                &grids,
                latent_h as i32,
                latent_w as i32,
                dit.config().base.patch_size,
            )?
        };
        let mut denoiser = match window {
            None => ImageDenoiser::new(dit, layout.clone(), &context, schedule)?,
            Some(window) => ImageDenoiser::new_windowed(
                dit,
                layout.clone(),
                &context,
                schedule,
                window as usize,
                req.cancel.clone(),
            )?,
        };
        nag.bind(&mut denoiser, negative.as_ref())?;
        // Rung 3 (SW-7094): every block's attention on whole heads, resident or windowed.
        if let Some((budget, axis)) = crate::h3_image::memory::requested_bounded_attention(
            req.memory,
            denoiser.packed_rows() as u64,
        )
        .map_err(Error::from)?
        {
            denoiser.set_bounded_attention(budget, axis);
        }
        release((context, negative));
        let steps = denoiser.num_steps() as u32;
        let total = steps * count;
        let mut latents = Vec::with_capacity(count as usize);
        for n in 0..count {
            let image_seed = seed.wrapping_add(u64::from(n));
            let noise = initial_rows(&layout, image_seed)?;
            let (packed, step_rows) = slot_latents.pack(noise, image_seed, patch)?;
            let done = n * steps;
            // Image `n`'s LCM noise is seeded from its own seed, like its initial latent.
            let rows = denoiser.denoise_with_step_curve(
                &sampler,
                resolved_pag.as_ref(),
                image_seed,
                &packed,
                step_rows,
                &req.cancel,
                &mut |s| {
                    on_progress(Progress::Step {
                        current: done + s as u32,
                        total,
                    })
                },
            )?;
            let rng_scheme = match sampler {
                mlx_gen::gen_core::h3_image::H3ImageSampler::Euler => {
                    "mlx-keyed-normal-v1;initial=image_seed;ref_posterior=seed*phi+(0<<32)+(i+1);ref_aug=image_seed*phi+(1<<32)+(i+1)"
                }
                mlx_gen::gen_core::h3_image::H3ImageSampler::Lcm { .. } => {
                    "mlx-keyed-normal-v1;initial=image_seed;ref_posterior=seed*phi+(0<<32)+(i+1);ref_aug=image_seed*phi+(1<<32)+(i+1);step=lcm_noise_seed(image_seed,step)"
                }
                mlx_gen::gen_core::h3_image::H3ImageSampler::EulerAncestral => {
                    "mlx-keyed-normal-v1;initial=image_seed;ref_posterior=seed*phi+(0<<32)+(i+1);ref_aug=image_seed*phi+(1<<32)+(i+1);step=ancestral_noise_seed(image_seed,step)"
                }
            };
            let sampler_fact = match sampler {
                mlx_gen::gen_core::h3_image::H3ImageSampler::Euler => serde_json::json!({
                    "solver": "euler",
                    "timestep_convention": "velocity",
                    "latent_dtype": "Float32",
                    "rng_scheme": rng_scheme,
                }),
                mlx_gen::gen_core::h3_image::H3ImageSampler::Lcm {
                    s_noise,
                    s_noise_end,
                    noise_clip_std,
                } => serde_json::json!({
                    "solver": "lcm",
                    "s_noise_bits": s_noise.to_bits(),
                    "s_noise_end_bits": s_noise_end.to_bits(),
                    "noise_clip_std_bits": noise_clip_std.to_bits(),
                    "timestep_convention": "velocity",
                    "latent_dtype": "Float32",
                    "rng_scheme": rng_scheme,
                }),
                mlx_gen::gen_core::h3_image::H3ImageSampler::EulerAncestral => serde_json::json!({
                    "solver": "euler_ancestral",
                    "eta_bits": mlx_gen::gen_core::h3_image::ANCESTRAL_ETA.to_bits(),
                    "s_noise_bits": mlx_gen::gen_core::h3_image::ANCESTRAL_S_NOISE.to_bits(),
                    "timestep_convention": "velocity",
                    "latent_dtype": "Float32",
                    "rng_scheme": rng_scheme,
                }),
            };
            mlx_gen::image_execution::sampled(
                sampler_fact,
                denoiser.schedule().sigmas(),
                image_seed,
            );
            let rows = denoiser.generated_rows(&rows)?;
            let latent = unpatchify_video_rows(
                &rows,
                LATENT_CHANNELS as i32,
                1,
                layout.latent_height(),
                layout.latent_width(),
                layout.patch(),
            )?
            .reshape(&[
                1,
                LATENT_CHANNELS as i32,
                layout.latent_height(),
                layout.latent_width(),
            ])?;
            mlx_gen::exec_policy::materialize(&latent)?;
            latents.push(latent);
        }
        release((denoiser, slot_latents));

        // --- 3. decode ---------------------------------------------------------------------
        on_progress(Progress::Decoding);
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let vae = MiniMaxH3ImageVae::load(&self.root, self.dtype)?.with_tiling(tiling);
        let mut images = Vec::with_capacity(latents.len());
        for latent in &latents {
            if req.cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let decoded = vae.decode(latent)?;
            images.push(resize_to_request(
                decoded_to_image(&decoded)?,
                req.width,
                req.height,
            )?);
        }
        release((vae, latents));
        let retries = mlx_gen::coherence::retries().saturating_sub(retries_before);
        let mut report =
            mlx_gen::gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        report.pag = resolved_pag.as_ref().map(|pag| pag.execution_report(steps));
        report.nag = nag.execution_report(steps);
        if retries != 0 {
            report.warnings.push(mlx_gen::gen_core::GenerationWarning {
                code: crate::model::GPU_VISIBILITY_RECOVERED.to_owned(),
                message: format!(
                    "GPU weight visibility recovered after {retries} verification retries; \
                     generation was not retried"
                ),
            });
        }
        Ok(report)
    }
}

impl Generator for MiniMaxH3Image {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        validate_request(&self.descriptor.capabilities, req).map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| {
            let report = self.generate_impl(req, on_progress)?;
            report.output.ok_or_else(|| {
                Error::Msg(format!("{IMAGE_MODEL_ID}: the render produced no output"))
            })
        })
        .map_err(Into::into)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| self.generate_impl(req, on_progress))
            .map_err(Into::into)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        _observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        mlx_gen::image_execution::complete_image_report_attempt(
            self.descriptor(),
            &req.cancel,
            || {
                mlx_gen::image_execution::policy_debug(
                    "MiniMaxH3Image.load_shape",
                    &self.load_shape,
                );
                mlx_gen::image_execution::policy_debug("MiniMaxH3Image.dtype", &self.dtype);
                mlx_gen::image_execution::policy_debug(
                    "MiniMaxH3Image.memory_tier",
                    &self.memory_tier,
                );
                mlx_gen::image_execution::applied_adapter_controls(
                    "MiniMaxH3Image.applied_adapter_controls",
                    &self.adapters,
                );
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                self.generate_impl(req, &mut progress).map_err(Into::into)
            },
        )
    }

    /// SW-7522: the caller's peak is NAG-off (its geometry carries no negative caption), so this is
    /// the whole NAG increment the provider's own estimate adds, at the canvas and slots it renders.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> mlx_gen::gen_core::Result<Option<u64>> {
        crate::h3_image::admission::request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            self.memory_facts.as_ref(),
            req,
        )
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        crate::h3_image::memory::safety_check_at_tier(
            &self.memory_strategy,
            self.memory_tier,
            context,
        )
    }

    fn prepare_memory_execution(
        &self,
        request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        crate::h3_image::memory::admit_unpriced_rows(
            self.memory_facts.as_ref(),
            &self.memory_strategy,
            context,
            request,
        )?;
        crate::h3_image::memory::prepare_execution(&self.memory_strategy, self.memory_tier, context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(width: u32, height: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "a lighthouse at dusk".into(),
            width,
            height,
            count: 1,
            ..Default::default()
        }
    }

    /// Its own id, an IMAGE descriptor, and none of H3 video's flags (Video modality, mac_only,
    /// max_count 1, H3's canvas caps).
    #[test]
    fn the_descriptor_is_its_own_image_model() {
        let d = descriptor();
        assert_eq!(d.id, "minimax_h3_image");
        assert_ne!(d.id, crate::MODEL_ID);
        assert_eq!(d.modality, Modality::Image);
        assert!(!d.capabilities.mac_only);
        assert!(d.capabilities.max_count > 1);
        assert_eq!(d.capabilities.supported_steps, StepSupport::Exact(vec![6]));
        assert!(d.capabilities.max_size > crate::pipeline::MAX_CANVAS_EDGE);
        assert!(d.capabilities.unconditionally_engages_staged_residency);
        let h3 = crate::model::descriptor();
        assert_eq!(
            h3.modality,
            Modality::Video,
            "H3 video's descriptor is unchanged"
        );
        assert!(h3.capabilities.mac_only);
        assert_eq!(h3.capabilities.max_count, 1);
    }

    #[test]
    fn the_fixed_sampler_and_cfg_refusals_hold() {
        let caps = descriptor().capabilities;
        validate_request(&caps, &req(2048, 2048)).unwrap();
        let ok = GenerationRequest {
            steps: Some(6),
            guidance: Some(1.0),
            ..req(1000, 1001)
        };
        validate_request(&caps, &ok).unwrap();
        for bad in [
            GenerationRequest {
                steps: Some(8),
                ..req(2048, 2048)
            },
            GenerationRequest {
                guidance: Some(4.0),
                ..req(2048, 2048)
            },
            GenerationRequest {
                negative_prompt: Some("blurry".into()),
                ..req(2048, 2048)
            },
            GenerationRequest {
                prompt: "  ".into(),
                ..req(2048, 2048)
            },
            req(0, 2048),
            GenerationRequest {
                sampler: Some("dpmpp_2m".into()),
                ..req(2048, 2048)
            },
            GenerationRequest {
                extensions: mlx_gen::gen_core::FamilyExtensions {
                    h3: Some(mlx_gen::gen_core::H3Extension {
                        image_sampler: Some(mlx_gen::gen_core::h3_image::H3ImageSampler::lcm(0.0)),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..req(2048, 2048)
            },
            GenerationRequest {
                sampler: Some("euler".into()),
                extensions: mlx_gen::gen_core::FamilyExtensions {
                    h3: Some(mlx_gen::gen_core::H3Extension {
                        image_sampler: Some(
                            mlx_gen::gen_core::h3_image::H3ImageSampler::lcm_default(),
                        ),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..req(2048, 2048)
            },
        ] {
            assert!(validate_request(&caps, &bad).is_err(), "{bad:?}");
        }
        // SW-7106: both samplers are admitted, by name or by block.
        for good in [
            GenerationRequest {
                sampler: Some("lcm".into()),
                ..req(2048, 2048)
            },
            GenerationRequest {
                sampler: Some("euler".into()),
                ..req(2048, 2048)
            },
            GenerationRequest {
                extensions: mlx_gen::gen_core::FamilyExtensions {
                    h3: Some(mlx_gen::gen_core::H3Extension {
                        image_sampler: Some(mlx_gen::gen_core::h3_image::H3ImageSampler::Lcm {
                            s_noise: 1.1,
                            s_noise_end: 0.9,
                            noise_clip_std: 2.0,
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..req(2048, 2048)
            },
        ] {
            validate_request(&caps, &good).unwrap();
        }
        assert_eq!(caps.samplers, vec!["euler", "lcm", "euler_ancestral"]);
        // SW-7224: euler_ancestral by name and every advertised scheduler are admitted; an
        // unadvertised scheduler is refused.
        assert_eq!(
            caps.schedulers,
            vec!["simple", "sgm_uniform", "beta", "normal", "beta_1_1"]
        );
        for scheduler in ["simple", "sgm_uniform", "beta", "normal", "beta_1_1"] {
            validate_request(
                &caps,
                &GenerationRequest {
                    sampler: Some("euler_ancestral".into()),
                    scheduler: Some(scheduler.into()),
                    ..req(2048, 2048)
                },
            )
            .unwrap();
        }
        assert!(validate_request(
            &caps,
            &GenerationRequest {
                scheduler: Some("karras".into()),
                ..req(2048, 2048)
            },
        )
        .is_err());
        // Above H3 video's 1.03 MP canvas and 2016 px edge: admitted for this family.
        validate_request(&caps, &req(4736, 3552)).unwrap();
    }

    /// The decode geometry is the shipped one or a refusal.
    #[test]
    fn decode_tiling_admits_only_the_shipped_geometry() {
        let mut r = req(2048, 2048);
        assert_eq!(decode_tiling_for(&r).unwrap(), SpatialTiling::default());
        r.memory = Some(mlx_gen::gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(256),
            decode_overlap: Some(64),
            ..Default::default()
        });
        assert_eq!(
            decode_tiling_for(&r).unwrap(),
            SpatialTiling::square(256, 64)
        );
        r.memory = Some(mlx_gen::gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(512),
            decode_overlap: Some(64),
            ..Default::default()
        });
        assert!(decode_tiling_for(&r).is_err());
    }

    fn generator(shape: mlx_gen::gen_core::LoadShape) -> MiniMaxH3Image {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-minimax-h3-image".into()));
        spec.load_shape = shape;
        MiniMaxH3Image {
            descriptor: descriptor(),
            root: "/nonexistent-minimax-h3-image".into(),
            dit_dir: "/nonexistent-minimax-h3-image/transformer_diffusers".into(),
            text_encoder_dir: "/nonexistent-minimax-h3-image/text_encoder".into(),
            dtype: Dtype::Bfloat16,
            memory_strategy: crate::h3_image::memory::weights_free_contract(&spec).unwrap(),
            memory_tier: mlx_gen::request_scope::loaded_tier(&spec),
            adapters: Vec::new(),
            load_shape: shape,
            memory_facts: None,
        }
    }

    /// SW-7094: rung 4's runtime admission mirrors the declaration — the generation memory the
    /// contract derives for its own rung-4 selection is admitted with window 1; a resident load,
    /// a DiT-only scope or another window is refused rather than silently run resident.
    #[test]
    fn transformer_streaming_is_admitted_exactly_as_declared() {
        use mlx_gen::gen_core::{
            GenerationMemory, LoadShape, MemorySelection, MemoryStrategy, MemoryStrategyParameters,
            TransformerComponent,
        };
        let deferred = generator(LoadShape::DeferredMaterialization);
        let selection = MemorySelection {
            strategy: MemoryStrategy::BoundedTransformerResidency,
            parameters: MemoryStrategyParameters {
                decode_tile_edge: Some(256),
                decode_overlap: Some(64),
                transformer_window_size: Some(1),
                transformer_window_component: Some(TransformerComponent::Both),
                attention_chunk_size: Some(crate::h3_image::memory::IMAGE_ATTENTION_CHUNK_SIZE),
                ..Default::default()
            },
            tier: deferred.memory_tier,
        };
        let declared = deferred.memory_strategy.generation_memory(&selection);
        let streamed = GenerationRequest {
            memory: declared,
            ..req(4096, 4096)
        };
        assert_eq!(
            deferred.requested_transformer_window(&streamed).unwrap(),
            Some(1)
        );
        assert_eq!(
            deferred
                .requested_transformer_window(&req(4096, 4096))
                .unwrap(),
            None
        );
        let with = |memory: GenerationMemory| GenerationRequest {
            memory: Some(memory),
            ..req(4096, 4096)
        };
        let both = GenerationMemory {
            stream_transformer_blocks: true,
            transformer_window_component: Some(TransformerComponent::Both),
            ..Default::default()
        };
        assert_eq!(
            deferred.requested_transformer_window(&with(both)).unwrap(),
            Some(1)
        );
        for refused in [
            GenerationMemory {
                transformer_window_component: Some(TransformerComponent::Dit),
                ..both
            },
            GenerationMemory {
                transformer_window_component: None,
                ..both
            },
            GenerationMemory {
                transformer_window_size: Some(2),
                ..both
            },
        ] {
            assert!(deferred
                .requested_transformer_window(&with(refused))
                .is_err());
        }
        let resident = generator(LoadShape::EagerMaterialization);
        let e = resident
            .requested_transformer_window(&with(both))
            .unwrap_err()
            .to_string();
        assert!(e.contains("DeferredMaterialization"), "{e}");
        // Declaration and admission agree: the resident contract does not admit the selection.
        assert!(resident
            .memory_strategy
            .validate_selection(&selection)
            .is_err());
    }

    /// A missing component is a load-time error naming the path, and only the text-encoder
    /// component key is accepted.
    #[test]
    fn load_probes_the_snapshot_and_rejects_unknown_components() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-minimax-h3-image".into()));
        let e = load(&spec).err().unwrap().to_string();
        assert!(e.contains(IMAGE_DIT_COMPONENT), "{e}");
        let mut spec = spec;
        spec.components.insert(
            "transformer".into(),
            WeightsSource::Dir("/nonexistent".into()),
        );
        let e = load(&spec).err().unwrap().to_string();
        assert!(e.contains("transformer"), "{e}");
    }

    #[test]
    fn resize_is_identity_at_the_canvas_and_lanczos_otherwise() {
        let px = vec![10u8; 4 * 4 * 3];
        let image = |pixels| mlx_gen::media::Image {
            width: 4,
            height: 4,
            pixels,
        };
        let same = resize_to_request(image(px.clone()), 4, 4).unwrap();
        assert_eq!(same.pixels, px);
        let down = resize_to_request(image(px), 2, 3).unwrap();
        assert_eq!((down.width, down.height), (2, 3));
        assert_eq!(down.pixels, vec![10u8; 2 * 3 * 3]);
    }

    fn image(w: u32, h: u32) -> mlx_gen::media::Image {
        mlx_gen::media::Image {
            width: w,
            height: h,
            pixels: (0..w * h * 3).map(|v| (v % 251) as u8).collect(),
        }
    }

    fn with_refs(n: usize, w: u32, h: u32) -> GenerationRequest {
        GenerationRequest {
            conditioning: vec![mlx_gen::gen_core::Conditioning::MultiReference {
                images: (0..n).map(|_| image(w, h)).collect(),
            }],
            ..req(1024, 1024)
        }
    }

    /// `edit` is advertised as reference images, and the validator admits 1..=16 references of
    /// at least 32 px a side and refuses 17 or a 31 px one.
    #[test]
    fn edit_admits_one_to_sixteen_references_of_at_least_32_px() {
        let caps = descriptor().capabilities;
        assert!(caps.conditioning.contains(&ConditioningKind::Reference));
        assert!(caps
            .conditioning
            .contains(&ConditioningKind::MultiReference));
        validate_request(&caps, &with_refs(1, 32, 32)).unwrap();
        validate_request(&caps, &with_refs(16, 64, 40)).unwrap();
        let e = validate_request(&caps, &with_refs(17, 64, 64))
            .unwrap_err()
            .to_string();
        assert!(e.contains("17"), "{e}");
        let e = validate_request(&caps, &with_refs(2, 31, 64))
            .unwrap_err()
            .to_string();
        assert!(e.contains("32"), "{e}");
    }

    /// A `[24, t, 4, 8]` RefMod whose values name their frame.
    fn refmod(t: usize, strength: f32, copies: u32) -> mlx_gen::gen_core::Conditioning {
        use mlx_gen::gen_core::refmod::{
            RefModEntryOptions, RefModLatentTensor, RefModSourceDtype,
        };
        let data = (0..24 * t * 32)
            .map(|i| (i / 32 % t) as f32 + (i % 7) as f32 * 0.125)
            .collect();
        mlx_gen::gen_core::Conditioning::RefModLatent {
            latent: RefModLatentTensor::new([24, t, 4, 8], data, RefModSourceDtype::F16).unwrap(),
            strength,
            options: RefModEntryOptions {
                copies,
                ..Default::default()
            },
        }
    }

    /// SW-7366: RefMods validate alone and beside native references, up to 16 slots in all; the
    /// one that goes over is named. The composition's denoising-step curve is admitted (SW-7368).
    #[test]
    fn refmods_validate_alone_and_with_references_up_to_sixteen_slots() {
        use mlx_gen::gen_core::refmod::{RefModComposition, RefModCurveEnvelope};
        let caps = descriptor().capabilities;
        let admit = |r: GenerationRequest| validate_request(&caps, &r);
        let with = |refs: usize, refmods: Vec<mlx_gen::gen_core::Conditioning>| {
            let mut r = with_refs(refs, 64, 64);
            r.conditioning.extend(refmods);
            r
        };
        admit(with(0, vec![refmod(16, 1.0, 1)])).unwrap();
        admit(with(8, vec![refmod(1, 1.0, 2), refmod(6, 0.5, 1)])).unwrap();
        admit(with(16, vec![refmod(4, 0.0, 10)])).unwrap();
        let e = admit(with(8, vec![refmod(1, 1.0, 2), refmod(7, 0.5, 1)]))
            .unwrap_err()
            .to_string();
        assert!(e.contains("RefMod 1 ") && e.contains("needs 7"), "{e}");
        let mut r = with(0, vec![refmod(2, 1.0, 1)]);
        r.extensions.h3_mut().refmods = Some(RefModComposition {
            retention: 0.5,
            ..Default::default()
        });
        admit(r.clone()).unwrap();
        r.extensions.h3_mut().refmods = Some(RefModComposition {
            step_curve: Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT),
            ..Default::default()
        });
        admit(r).unwrap();
    }

    /// SW-7366: RefMod slots are packed exactly as native reference slots are, after them. The
    /// other backend's test of this name pins the same request to the same numbers.
    #[test]
    fn refmod_slots_pack_after_the_native_references() {
        let mut r = with_refs(1, 64, 64);
        r.conditioning.insert(0, refmod(2, 1.0, 1));
        let slots = gen_core_h3::h3_image_refmod::request_image_slots(&r).unwrap();
        // The native reference's own latent grid leads: 4x4 here.
        let mut grids = vec![(4, 4)];
        grids.extend(
            slots
                .refmod_grids()
                .iter()
                .map(|&(h, w)| (h as i32, w as i32)),
        );
        assert_eq!(grids, [(4, 4), (4, 8), (4, 8)]);
        let layout = ImageLayout::edit(&[1; 3], &grids, 4, 4, [1, 2, 2]).unwrap();
        assert_eq!(layout.num_reference_rows(), 4 + 8 + 8);
        // PAG's conditioning prefix: the text and every reference slot.
        assert_eq!(layout.num_conditioning_rows(), 3 + 20);
        assert_eq!(layout.seq_len(), 3 + 20 + 4);
        let mut classes = vec![0; 3];
        classes.extend([1; 20]);
        classes.extend([0; 4]);
        assert_eq!(crate::h3_image::dit::image_row_classes(&layout), classes);
        let rows = crate::h3_image::layout::edit_position_rows(3, &grids, 4, 4, [1, 2, 2]).unwrap();
        // One rotary time slot each, then the target; a 4x8 frame spans its own normalized grid.
        for (row, t) in [(3, 3.0), (7, 4.0), (15, 5.0), (23, 6.0)] {
            assert_eq!(rows[row][0], t);
        }
        assert_eq!(rows[7][1..], rows[15][1..]);
        assert!((rows[7][2] - (1.0 - 8.0 / 32f64.sqrt()) / 2.0 * 32.0).abs() < 1e-12);
        // The stored latent reaches the rows unchanged, one slot per frame.
        let native = Array::from_slice(&[0.5f32; 24 * 16], &[1, 24, 4, 4]);
        let latents = SlotLatents::new(vec![native], &slots, &r.conditioning, &[0.0]).unwrap();
        assert!(latents.curve.is_none() && latents.clean.len() == 3);
        let mlx_gen::gen_core::Conditioning::RefModLatent { latent, .. } = &r.conditioning[0]
        else {
            unreachable!()
        };
        for (frame, l) in latents.clean[1..].iter().enumerate() {
            assert_eq!(l.shape(), &[1, 24, 4, 8]);
            assert_eq!(
                l.as_slice::<f32>(),
                latent.select_frames(&[frame]).unwrap().data()
            );
        }
        // Noise indices continue the native references'.
        let fact = slots.execution_fact(&[7], &[0.0]);
        for slot in 0..3 {
            assert_eq!(
                fact["augmentation_seeds"][0][slot],
                mlx_gen::gen_core::h3_image::reference_noise_seed(7, 1, slot)
            );
        }
    }

    /// SW-7368: a request's step curve reaches the render's own rows. The packed rows start with the
    /// clean reference rows, and each step mixes toward the rows of every slot's blur, native
    /// references too, under the same augmentation noise, by the mix the report lists. The other
    /// backend's test of this name checks the same request.
    #[test]
    fn a_request_s_step_curve_reaches_its_rows_with_the_same_noise() {
        use mlx_gen::gen_core::refmod::{blur_latent, RefModComposition, RefModCurveEnvelope};
        let mut r = with_refs(1, 64, 64);
        r.conditioning.insert(0, refmod(2, 1.0, 1));
        let schedule =
            SigmaSchedule::h3_image(mlx_gen::gen_core::h3_image::H3ImageScheduler::Published)
                .unwrap();
        let ramp: Vec<f32> = (0..24 * 16).map(|i| (i % 11) as f32 * 0.25).collect();
        // Through a reshape, so a lazy transpose is read in row-major order.
        let host = |a: &Array| a.reshape(&[-1]).unwrap().as_slice::<f32>().to_vec();
        let native = Array::from_slice(&ramp, &[1, 24, 4, 4]);
        let build = |curve| {
            let mut r = r.clone();
            r.extensions.h3_mut().refmods = Some(RefModComposition {
                step_curve: Some(curve),
                ..Default::default()
            });
            let slots = gen_core_h3::h3_image_refmod::request_image_slots(&r).unwrap();
            let fact = slots.execution_fact(&[7], schedule.timesteps());
            let latents = SlotLatents::new(
                vec![native.clone()],
                &slots,
                &r.conditioning,
                schedule.timesteps(),
            )
            .unwrap();
            (latents, fact)
        };
        let noise = Array::from_slice(&[0.25f32; 4 * 96], &[1, 4, 96]);
        let (latents, fact) = build(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT);
        let (packed, step_rows) = latents.pack(noise.clone(), 7, [1, 2, 2]).unwrap();
        // Built from the stored latents here, not from what the render assembled.
        let rows = |blur: bool| {
            let mut stored = vec![(ramp.clone(), [4, 4])];
            let mlx_gen::gen_core::Conditioning::RefModLatent { latent, .. } = &r.conditioning[0]
            else {
                unreachable!()
            };
            for frame in 0..2 {
                stored.push((
                    latent.select_frames(&[frame]).unwrap().data().to_vec(),
                    [4, 8],
                ));
            }
            let (mut slots, mut draws) = (Vec::new(), Vec::new());
            for (i, (data, [h, w])) in stored.into_iter().enumerate() {
                let data = if blur {
                    blur_latent(&data, [24, 1, h, w])
                } else {
                    data
                };
                let shape = [1, 24, h as i32, w as i32];
                slots.push(Array::from_slice(&data, &shape));
                draws.push(reference_noise(7, 1, i, &shape).unwrap());
            }
            host(&reference_condition_rows(&slots, &draws, [1, 2, 2]).unwrap())
        };
        let (clean, blurred) = (rows(false), rows(true));
        assert_ne!(clean, blurred);
        let packed = host(&packed);
        assert_eq!(packed[..clean.len()], clean);
        assert_eq!(packed[clean.len()..], host(&noise));
        let mut step_rows = step_rows.expect("a fading curve has rows per step");
        let mut remixed = 0;
        for step in 0..schedule.num_evals() {
            let want = f32::from_bits(fact["step_mix_bits"][step].as_u64().unwrap() as u32);
            let mut used = None;
            step_rows
                .at(step, |c, b, s| {
                    used = Some(s);
                    assert_eq!((host(c), host(b)), (clean.clone(), blurred.clone()));
                    Ok::<_, mlx_gen::gen_core::Error>(c.clone())
                })
                .unwrap();
            assert_eq!(used.unwrap_or(1.0), want, "step {step}");
            remixed += usize::from(used.is_some());
        }
        assert!(remixed >= 4, "{remixed}");
        // A flat curve: the same packed rows and nothing to mix.
        let (flat, _) = build(RefModCurveEnvelope::FLAT);
        let (flat, none) = flat.pack(noise, 7, [1, 2, 2]).unwrap();
        assert!(none.is_none());
        assert_eq!(host(&flat), packed);
    }

    /// The VAE copy is cropped at the top left to whole 16 px cells before normalization.
    #[test]
    fn reference_vae_pixels_crop_to_whole_cells() {
        let img = image(40, 35);
        let px = reference_vae_pixels(&img).unwrap();
        assert_eq!(px.shape(), &[1, 3, 32, 32]);
        // Pixel (y=1, x=2) red channel survives the crop at the same place.
        let want = (f32::from(img.pixels[(40 + 2) * 3]) / 255.0 - PIXEL_MEAN[0]) / PIXEL_STD[0];
        let got: Vec<f32> = px
            .as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        assert!((got[32 + 2] - want).abs() < 1e-6);
        assert!(reference_vae_pixels(&image(15, 64)).is_err());
    }

    /// Reference rows: `0.999 · x + 0.001 · n`, one latent frame each, concatenated in order.
    #[test]
    fn reference_condition_rows_noise_then_pack_in_order() {
        let a = Array::from_slice(&vec![1.0f32; 24 * 2 * 4], &[1, 24, 2, 4]);
        let b = Array::from_slice(&vec![2.0f32; 24 * 4 * 2], &[1, 24, 4, 2]);
        let za = Array::from_slice(&vec![0.0f32; 24 * 8], &[1, 24, 2, 4]);
        let zb = Array::from_slice(&vec![1000.0f32; 24 * 8], &[1, 24, 4, 2]);
        let rows = reference_condition_rows(&[a, b], &[za, zb], [1, 2, 2]).unwrap();
        assert_eq!(rows.shape(), &[1, 2 + 2, 96]);
        let v: Vec<f32> = rows.as_slice::<f32>().to_vec();
        assert!((v[0] - 0.999).abs() < 1e-6);
        assert!((v[2 * 96] - (2.0 * 0.999 + 1000.0 * (1.0 - 0.999f32))).abs() < 1e-3);
        assert!(reference_condition_rows(&[], &[], [1, 2, 2]).is_err());
    }

    /// Distinct references and streams draw distinct noise; the same key draws the same noise.
    #[test]
    fn reference_noise_streams_are_distinct_and_deterministic() {
        let draw = |seed, stream, i| -> Vec<f32> {
            reference_noise(seed, stream, i, &[1, 4])
                .unwrap()
                .as_slice::<f32>()
                .to_vec()
        };
        assert_eq!(draw(7, 0, 0), draw(7, 0, 0));
        assert_ne!(draw(7, 0, 0), draw(7, 1, 0));
        assert_ne!(draw(7, 0, 0), draw(7, 0, 1));
        assert_ne!(draw(7, 0, 0), draw(8, 0, 0));
    }

    #[test]
    fn pag_capability_validates_blocks_zero_to_49_while_preserving_no_cfg_contract() {
        let d = descriptor();
        assert!(mlx_gen::gen_core::registry::model_descriptor_errors(&d).is_empty());
        assert!(!d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        let pag_cap = d.capabilities.pag.as_ref().expect("PAG advertised");
        assert_eq!(
            pag_cap,
            &mlx_gen::gen_core::h3_image::minimax_h3_image_pag_capability()
        );
        assert_eq!(pag_cap.num_blocks, 50);
        assert_eq!(pag_cap.default_layers, vec![25]);

        // T2I and 1..=16 reference edit accept active PAG while keeping guidance=1.0 / no negative prompt.
        let t2i_pag = GenerationRequest {
            guidance: Some(1.0),
            features: mlx_gen::gen_core::FeatureParams {
                pag: Some(mlx_gen::gen_core::PagConfig {
                    scale: pag_cap.recommended_scale,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..req(2048, 2048)
        };
        validate_request(&d.capabilities, &t2i_pag).unwrap();
        let resolved = d
            .capabilities
            .resolve_pag(IMAGE_MODEL_ID, &t2i_pag)
            .unwrap()
            .expect("active PAG");
        assert_eq!(resolved.layers, vec![25]);
        assert_eq!(resolved.active_steps(FIXED_STEPS), 4);
        assert_eq!(
            resolved.execution_report(FIXED_STEPS),
            mlx_gen::gen_core::PagExecutionReport {
                layers: vec![25],
                active_steps: 4,
                total_steps: FIXED_STEPS,
                scale: 1.2,
                adaptive_scale: 0.0,
                start: 0.0,
                stop: 0.66,
            }
        );

        let mut edit_pag = with_refs(16, 64, 64);
        edit_pag.features.pag = Some(mlx_gen::gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![49, 0, 25]),
            ..Default::default()
        });
        validate_request(&d.capabilities, &edit_pag).unwrap();
        assert_eq!(
            d.capabilities
                .resolve_pag(IMAGE_MODEL_ID, &edit_pag)
                .unwrap()
                .unwrap()
                .layers,
            vec![0, 25, 49]
        );

        // Zero scale resolves to None; block 50 is rejected even at scale 0.
        let zero_pag = GenerationRequest {
            features: mlx_gen::gen_core::FeatureParams {
                pag: Some(mlx_gen::gen_core::PagConfig {
                    scale: 0.0,
                    layers: Some(vec![25]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..req(2048, 2048)
        };
        validate_request(&d.capabilities, &zero_pag).unwrap();
        assert!(d
            .capabilities
            .resolve_pag(IMAGE_MODEL_ID, &zero_pag)
            .unwrap()
            .is_none());

        for bad in [
            GenerationRequest {
                features: mlx_gen::gen_core::FeatureParams {
                    pag: Some(mlx_gen::gen_core::PagConfig {
                        scale: 0.0,
                        layers: Some(vec![50]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..req(2048, 2048)
            },
            GenerationRequest {
                features: mlx_gen::gen_core::FeatureParams {
                    pag: Some(mlx_gen::gen_core::PagConfig {
                        scale: 1.2,
                        layers: Some(vec![50]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..req(2048, 2048)
            },
            GenerationRequest {
                guidance: Some(3.5),
                ..t2i_pag.clone()
            },
            GenerationRequest {
                negative_prompt: Some("low quality".into()),
                ..t2i_pag
            },
        ] {
            assert!(validate_request(&d.capabilities, &bad).is_err(), "{bad:?}");
        }
    }

    /// Active NAG is accepted for `text2image` and `edit` on the shared capability alone. CFG, the
    /// ordinary negative prompt, PAG and phases stay refused beside it, and settings that change
    /// nothing resolve to the ordinary path.
    #[test]
    fn nag_capability_matches_shared_contract_and_refuses_pag_cfg_and_phases() {
        use mlx_gen::gen_core::{GenerationPhase, NagConfig, PagConfig};
        let d = descriptor();
        assert!(mlx_gen::gen_core::registry::model_descriptor_errors(&d).is_empty());
        let caps = d.capabilities;
        assert_eq!(
            caps.nag,
            Some(mlx_gen::gen_core::h3_image::minimax_h3_image_nag_capability())
        );
        assert!(!caps.supports_guidance && !caps.supports_negative_prompt);

        let nag = NagConfig {
            negative_prompt: "a red car".into(),
            ..Default::default()
        };
        let with = |base: GenerationRequest, nag: &NagConfig| {
            let mut r = base;
            r.features.nag = Some(nag.clone());
            r
        };
        let t2i = with(req(2048, 2048), &nag);
        for ok in [
            t2i.clone(),
            GenerationRequest {
                guidance: Some(1.0),
                ..t2i.clone()
            },
            with(with_refs(16, 64, 64), &nag),
        ] {
            validate_request(&caps, &ok).unwrap();
            assert_eq!(caps.resolve_nag(&ok).unwrap(), Some(&nag));
        }

        let pag = |scale| PagConfig {
            scale,
            ..Default::default()
        };
        let mut with_pag = t2i.clone();
        with_pag.features.pag = Some(pag(1.2));
        let mut with_phases = t2i.clone();
        with_phases.features.phases = Some(vec![GenerationPhase {
            steps: 6,
            guidance: Some(1.0),
            ..Default::default()
        }]);
        for bad in [
            with_pag.clone(),
            with_phases,
            GenerationRequest {
                guidance: Some(4.0),
                ..t2i.clone()
            },
            GenerationRequest {
                negative_prompt: Some("blurry".into()),
                ..t2i.clone()
            },
            with(
                req(2048, 2048),
                &NagConfig {
                    negative_prompt: " ".into(),
                    ..nag.clone()
                },
            ),
        ] {
            assert!(validate_request(&caps, &bad).is_err(), "{bad:?}");
        }

        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            with_pag.features.nag = Some(NagConfig {
                phi,
                alpha,
                ..nag.clone()
            });
            validate_request(&caps, &with_pag).unwrap();
            assert!(caps.resolve_nag(&with_pag).unwrap().is_none());
        }
    }

    /// The reused vision rows lead the negative caption with their own tags, and only they are
    /// shared.
    #[test]
    fn reused_vision_rows_lead_the_negative_caption() {
        let rows = |values: &[f32]| Array::from_slice(values, &[1, values.len() as i32, 1]);
        let text = NegativeText {
            context: rows(&[8.0, 9.0]),
            tags: vec![1, 1],
            shared_rows: 0,
        };
        let negative =
            reuse_vision(&rows(&[0.0, 1.0, 2.0, 3.0, 4.0]), &[1, 0, 0, 1, 1], text).unwrap();
        assert_eq!(
            negative.context.as_slice::<f32>(),
            &[0.0, 1.0, 2.0, 8.0, 9.0]
        );
        assert_eq!(negative.tags, [1, 0, 0, 1, 1]);
        assert_eq!(negative.shared_rows, 3);
    }
}
