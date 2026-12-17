//! The **`minimax_h3_image`** generator on candle/CUDA (SW-7091): MiniMax-H3-Image
//! text-to-image at bf16, prompt → one image.
//!
//! Its own engine id, [`IMAGE_MODEL_ID`], with an **image** descriptor — none of H3 video's
//! audio/video, frame, keyframe or reference surface, and none of its canvas caps
//! (`CANVAS_MAX_PIXELS`, `MAX_CANVAS_EDGE`): the request contract is `gen_core::h3_image`.
//!
//! # Phases
//!
//! A staged render runs exactly as H3's does — at bf16 the layer-50 Qwen3-VL-32B conditioner
//! (~58 GB at the tap) and the 66 GB DiT cannot be resident together on a 96 GB card:
//!
//! 1. **conditioning** — tokenize the prompt verbatim (no chat template, no special tokens,
//!    truncated to 4096 tokens), run H3's text-only conditioner pass over the byte-identical
//!    `text_encoder/` (this snapshot's, or MiniMax-H3's staged as the `text_encoder` component) (`crate::model::with_conditioner`), drop it and synchronize;
//! 2. **denoise** — map `transformer_diffusers/` (no audio tensors), evict `adaln_proj` after
//!    projecting the six fixed timesteps' modulation ([`crate::dit::ImageDit`]), run the six-step
//!    velocity loop ([`crate::image_pipeline::denoise_image`]) with step `i` through head `i`,
//!    drop it and synchronize;
//! 3. **decode** — map `vae_diffusers/`'s decode half ([`MiniMaxH3ImageVae`]), decode with its
//!    shipped 256 / 64 tiling, and resize back from the generation canvas to the requested size.
//!
//! A request whose admitted selection stages or streams (`GenerationMemory::stage_residency` /
//! `stream_transformer_blocks`) always runs those phases. A **resident** request (no request
//! memory, or one that neither stages nor streams) keeps components warm instead when they fit
//! on the device: the conditioner, the DiT after its AdaLN precompute-and-evict, the VAE decode
//! half and, once an edit has run, the vision tower and the VAE encode half stay in
//! [`MiniMaxH3Image`] between requests, so the next render reuses them rather than re-reading them
//! from disk. "Fit" is the header-derived `admission::warm_estimate` plus a 2 GiB reserve against
//! the device's free memory plus what is already held warm, priced for what the request will
//! actually run (`admission::WarmPlan`): a held DiT that already serves the request's timesteps is
//! denoised from, so its phase carries no cold-load constructor or precompute peak. The generator
//! tries, in order (an edit tries 1 and 2 with its two reference encoders, then without them):
//!
//! 1. **full**: every component stays warm, with the DiT already prepared or loaded beside a
//!    conditioner that is already held;
//! 2. **DiT first**: the same warm set, but a cold DiT is loaded before the conditioner is, so the
//!    load's transient (the cold q8 load's source map and derived weights alone are ~70 GB) never
//!    coexists with it. With neither held this comes first;
//! 3. **conditioner-transient**: the DiT and decoder stay warm, and the conditioner is released
//!    once conditioning is done;
//! 4. **staged**: any warm components are released and the request runs staged (bf16 on a 96 GB
//!    card: ~126 GB warm), which is why rung 0 is admitted at the staged price.
//!
//! A warm DiT's modulation always holds the reference rows' timestep, so it serves text-to-image
//! and edits alike. A host that moves to another load of this provider (another adapter stack, say)
//! asks through [`Generator::try_reconfigure_sources`], which keeps every component both loads read
//! from the same files; changed adapters are exchanged on the warm DiT.
//!
//! # Reference slots
//!
//! An edit's references and a request's RefMods (SW-7366) are both reference slots of the packed
//! sequence: a native reference is encoded by the vision tower and the image VAE, a RefMod is a
//! stored H3 video-VAE latent that takes one slot per latent frame per copy after every native slot
//! (`gen_core_h3::h3_image_refmod`) and reaches neither encoder. A RefMod-only request encodes its
//! prompt as text-to-image does; RefMods that contribute nothing leave the request unchanged. The
//! composition's denoising-step curve (SW-7368) re-mixes every slot, native references too, toward
//! its blur per step, as on H3 video.
//!
//! # Streamed route (rung 4, SW-7095)
//!
//! On a [`LoadShape::DeferredMaterialization`] load, a request whose admitted selection streams
//! the transformer blocks keeps the text encoder and the DiT on the host in runtime format and
//! runs each through a one-block device window (`crate::residency`); the DiT's root modules
//! and six heads stay on the device, and the AdaLN precompute projects one block at a time.
//!
//! # Size
//!
//! Any positive size: the image is generated on `gen_core::h3_image::generation_canvas` (a
//! 32-multiple canvas at least `min_generation_area` = 4 MP by default) and resized back. A
//! `0 x 0` request is the upstream 2048 x 2048 default.

use std::path::{Path, PathBuf};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::h3_image as contract;
use candle_gen::gen_core::{
    self, ConditioningKind, GenerationOutput, GenerationRequest, Generator, LoadShape, LoadSpec,
    MemoryProviderContract, Modality, ModelDescriptor, OffloadPolicy, Precision, Progress, Quant,
    SizeFloor, StepSupport, WeightsSource,
};
use candle_gen::{CandleError, Result};
use gen_core_h3::h3_image_nag::vision_prefix_rows;
use gen_core_h3::h3_image_refmod::H3ImageStepRows;
use gen_core_h3::h3_schedule::SigmaSchedule;

use crate::dit::{ImageDit, MiniMaxH3Dit, NegativeText, PreparedImageDit};
use crate::image_memory_strategy::admission::WarmPlan;
use crate::image_pipeline::{
    decoded_to_image, denoise_image_with_pag, initial_image_rows, latent_grid,
    reference_condition_rows, reference_noise, reference_vae_pixels, resize_reference,
    unpack_image_rows, ImageLayout,
};
use crate::image_vae::{MiniMaxH3ImageVae, MiniMaxH3ImageVaeEncoder, IMAGE_VAE_COMPONENT};
use crate::model::{
    conditioner_forward, require_component_shards, resolve_seed, with_conditioner, PhaseLog,
};
use crate::text_encoder::MiniMaxH3Tokenizer;

/// Caption context, per-row modality tags, and ordered reference latents.
type ImageConditioning = (Tensor, Vec<u32>, Vec<Tensor>);

/// The engine id. A separate family from H3 video (`minimax_h3`): a different checkpoint, a
/// different modality and a different request contract.
pub const IMAGE_MODEL_ID: &str = "minimax_h3_image";

/// The DiT partition: the diffusers-converted `MiniMaxH3ImageTransformer2DModel`. The native
/// `transformer/` copy is never read.
pub const IMAGE_DIT_PARTITION: &str = "transformer_diffusers";

/// The conditioner partition — the same Qwen3-VL-32B shards MiniMax-H3 ships — and the
/// `LoadSpec::components` key that stages it from elsewhere (an H3 snapshot's `text_encoder/`),
/// the MLX twin's `TEXT_ENCODER_COMPONENT`.
pub const IMAGE_TEXT_ENCODER: &str = "text_encoder";

/// The conditioner directory a load reads: the staged [`IMAGE_TEXT_ENCODER`] component when it is
/// a directory, else `root/text_encoder`.
pub fn resolve_text_encoder_dir(root: &Path, spec: &LoadSpec) -> PathBuf {
    match spec.components.get(IMAGE_TEXT_ENCODER) {
        Some(WeightsSource::Dir(dir)) => dir.clone(),
        _ => root.join(IMAGE_TEXT_ENCODER),
    }
}

/// The DiT directory a load reads: the staged [`IMAGE_DIT_PARTITION`] component (a packed tier's
/// `transformer_diffusers/`, SW-7093) when it is a directory, else `root/transformer_diffusers`.
pub fn resolve_dit_dir(root: &Path, spec: &LoadSpec) -> PathBuf {
    match spec.components.get(IMAGE_DIT_PARTITION) {
        Some(WeightsSource::Dir(dir)) => dir.clone(),
        _ => root.join(IMAGE_DIT_PARTITION),
    }
}

/// The upstream default output size when a request names none (`height = width = 2048`).
pub const DEFAULT_SIZE: u32 = 2048;

/// The largest edge the descriptor advertises. Upstream has **no** maximum; gen-core needs a
/// finite range, and the memory admission is the real bound, so this is a generous ceiling
/// rather than a published limit.
pub const MAX_EDGE: u32 = 16_384;

/// Primary typed route declaration for Candle MiniMax-H3-Image (`SW-6979`, `REG-1`).
pub(crate) fn route_image() -> gen_core::RouteRecord {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(image_descriptor, load_image)
        .with_snapshot_architecture(crate::image_memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(crate::image_memory_strategy::runtime_facts)
        .with_memory_load_validation(crate::image_memory_strategy::validate_load);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(crate::image_memory_strategy::IMAGE_MEMORY_REGISTRATION)
            .with_memory_execution_registration(
                crate::image_memory_strategy::image_memory_execution(),
            );
    }

    gen_core::RouteRecord {
        route_id: IMAGE_MODEL_ID,
        family: "minimax_h3_image",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "qwen3_vl_32b",
                    Some(4096),
                )],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![
                    ConditioningKind::Reference,
                    ConditioningKind::MultiReference,
                    ConditioningKind::RefModLatent,
                ],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: contract::SAMPLER_NAMES.to_vec(),
                schedulers: contract::SCHEDULER_NAMES.to_vec(),
                guidance_methods: vec![],
                supports_guidance: false,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: true,
            },
            denoiser: gen_core::ModelBinding::family_driver(
                gen_core::FamilyDriverSpec::new(crate::drivers::h3_driver_support(
                    "candle_minimax_h3_image",
                ))
                .with_pag(contract::minimax_h3_image_pag_capability())
                .with_nag(contract::minimax_h3_image_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("minimax_h3_image_vae"),
                output_latent_space: None,
                pixel_stride: None,
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&candle_gen::codecs::H3_IMAGE_TILING_LAW),
                normalization: Some(candle_gen::codecs::H3_LEARNED_NORMALIZATION),
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "minimax-h3-image-candle",
                crate::weight_plan::DIT_COMPONENT_ID,
                gen_core::adapter_routing::families::minimax_h3_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl_32b"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["minimax_h3_image_dit"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["minimax_h3_image_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::minimax_h3_image_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            supported_family_extensions: vec![gen_core::FamilyExtensionKind::H3RefMods],
            memory_contract: Some(crate::image_memory_strategy::image_memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 1,
            max_size: MAX_EDGE,
            size_floor: SizeFloor::RangeChecked,
            supported_steps: StepSupport::Exact(vec![contract::FIXED_STEPS]),
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(contract::FIXED_STEPS),
            guidance: None,
            sampler: Some(contract::SAMPLER_NAMES[0]),
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((DEFAULT_SIZE, DEFAULT_SIZE)),
            ..Default::default()
        },
        bindings,
    }
}

/// The identity, modality and capability surface, computed from `route_image`.
pub fn image_descriptor() -> ModelDescriptor {
    route_image().compute_descriptor()
}

/// A DiT kept after the AdaLN precompute-and-evict, keyed on the timesteps its modulation was
/// projected for (always with the reference rows' `0.999`, so it serves text-to-image and edits).
struct WarmDit {
    prepared: PreparedImageDit,
    /// Whether the generator's adapter stack is on it. An in-place move to another load
    /// ([`MiniMaxH3Image::adopt`]) removes the previous stack and leaves installing the new one to
    /// the next request.
    adapters_installed: bool,
}

/// The components a resident request keeps on the device between requests.
#[derive(Default)]
struct WarmComponents {
    /// The layer-50 conditioner.
    conditioner: Option<crate::text_encoder::MiniMaxH3TextEncoder>,
    /// The vision tower an edit's references are grounded through.
    vision: Option<crate::text_encoder::VisionTower>,
    /// The evicted DiT.
    dit: Option<WarmDit>,
    /// The image VAE's decode half.
    decoder: Option<MiniMaxH3ImageVae>,
    /// The image VAE's encode half, which an edit's references are encoded through.
    encoder: Option<MiniMaxH3ImageVaeEncoder>,
    /// The per-component warm weights of the resident request that last kept this set.
    priced: Option<crate::image_memory_strategy::admission::WarmWeights>,
}

impl WarmComponents {
    fn is_empty(&self) -> bool {
        self.conditioner.is_none()
            && self.vision.is_none()
            && self.dit.is_none()
            && self.decoder.is_none()
            && self.encoder.is_none()
    }

    fn holds_reference_encoders(&self) -> bool {
        self.vision.is_some() || self.encoder.is_some()
    }

    /// The held components' bytes at `weights`.
    fn held_bytes(&self, weights: &crate::image_memory_strategy::admission::WarmWeights) -> u64 {
        [
            self.conditioner.as_ref().map(|_| weights.conditioner),
            self.vision.as_ref().map(|_| weights.vision),
            self.dit.as_ref().map(|dit| {
                let adapters = if dit.adapters_installed {
                    weights.adapters
                } else {
                    0
                };
                weights.dit.saturating_add(adapters)
            }),
            self.decoder.as_ref().map(|_| weights.decoder),
            self.encoder.as_ref().map(|_| weights.encoder),
        ]
        .into_iter()
        .flatten()
        .fold(0u64, u64::saturating_add)
    }
}

/// Whether a request may keep its components warm: one whose request memory neither stages nor
/// streams ([`crate::warm::keeps_components_warm`]), or one with no request memory (a resident
/// admission carries none) on a generator not loaded with [`OffloadPolicy::Sequential`]. Without
/// request memory the load-time policy stands, and a sequential load asked for each component to
/// be dropped after its phase.
fn keeps_components_warm(req: &GenerationRequest, load_policy: OffloadPolicy) -> bool {
    match req.memory {
        Some(_) => crate::warm::keeps_components_warm(req),
        None => load_policy != OffloadPolicy::Sequential,
    }
}

/// The warm plans of one request, most kept first. The whole set comes before any reduced one. A DiT
/// that must be loaded is loaded before the conditioner, which costs nothing while neither is held
/// and keeps the load's peak off the conditioner; only a conditioner already held is worth loading it
/// beside, when that fits. An edit's encoders are given up before the conditioner is.
fn warm_plans(
    dit_prepared: bool,
    conditioner_held: bool,
    reference_encoders: bool,
) -> Vec<WarmPlan> {
    let mut plans = Vec::new();
    let encoders: &[bool] = if reference_encoders {
        &[true, false]
    } else {
        &[false]
    };
    for &reference_encoders in encoders {
        let beside = WarmPlan {
            dit_prepared,
            reference_encoders,
            ..WarmPlan::default()
        };
        if dit_prepared || conditioner_held {
            plans.push(beside);
        }
        if !dit_prepared {
            plans.push(WarmPlan {
                dit_first: true,
                ..beside
            });
        }
    }
    plans.push(WarmPlan {
        dit_prepared,
        conditioner_transient: true,
        ..WarmPlan::default()
    });
    plans
}

/// What `plan` keeps resident, for the decision log.
fn kept_components(plan: &WarmPlan) -> &'static str {
    match (plan.conditioner_transient, plan.reference_encoders) {
        (true, _) => "DiT and VAE decoder (the text encoder only for conditioning)",
        (false, true) => "text encoder, vision tower, DiT, VAE encoder and VAE decoder",
        (false, false) => "text encoder, DiT and VAE decoder",
    }
}

/// The mode `plan` is logged as.
fn warm_mode_name(plan: &WarmPlan) -> &'static str {
    if plan.conditioner_transient {
        "ConditionerTransient"
    } else if plan.dit_first && !plan.dit_prepared {
        "DitFirst"
    } else {
        "Full"
    }
}

/// The loaded components one conditioning phase may run through; `None` maps and releases that
/// component inside the phase.
#[derive(Clone, Copy, Default)]
struct ConditioningModels<'a> {
    conditioner: Option<&'a crate::text_encoder::MiniMaxH3TextEncoder>,
    vision: Option<&'a crate::text_encoder::VisionTower>,
    encoder: Option<&'a MiniMaxH3ImageVaeEncoder>,
}

/// The prompts one conditioning phase encodes; `negative` is that of an active NAG request.
#[derive(Clone, Copy)]
struct Prompts<'a> {
    positive: &'a str,
    negative: Option<&'a str>,
}

/// One request's NAG, resolved once through the route's capability before any encode (SW-F405 E2):
/// the negative caption the conditioning phase encodes after the positive one, and the config its
/// rows are bound to the DiT with. `generate_impl` reads NAG only through this. `phi = 0` or
/// `alpha = 0` resolves like no config: nothing is encoded or bound, so the request runs the
/// NAG-off path bit for bit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RequestNag<'a>(Option<&'a gen_core::NagConfig>);

impl<'a> RequestNag<'a> {
    pub(crate) fn resolve(
        capabilities: &gen_core::Capabilities,
        req: &'a GenerationRequest,
    ) -> Result<Self> {
        Ok(Self(capabilities.resolve_nag(req)?))
    }

    /// The caption to encode after the positive one.
    pub(crate) fn negative_prompt(self) -> Option<&'a str> {
        self.0.map(|nag| nag.negative_prompt.as_str())
    }

    /// Bind the encoded negative caption's rows to `model` when NAG runs.
    pub(crate) fn bind(self, model: &mut ImageDit, negative: Option<&NegativeText>) -> Result<()> {
        if let Some((negative, nag)) = negative.zip(self.0) {
            model.bind_negative(negative, nag)?;
        }
        Ok(())
    }

    /// The receipt of a render that ran `active_steps` steps.
    pub(crate) fn execution_report(
        self,
        active_steps: u32,
    ) -> Option<gen_core::NagExecutionReport> {
        self.0.map(|nag| nag.execution_report(active_steps))
    }
}

/// One tokenized caption.
struct Caption<'a> {
    ids: Tensor,
    mask: Tensor,
    /// The modality tag of every row.
    tags: Vec<u32>,
    /// The vision output an edit's caption is grounded in.
    grounded: Option<&'a crate::text_encoder::GroundedVision>,
}

/// The filesystem identity of a set of source files: each file's name and resolved target. `None`
/// when one could not be read, which matches nothing.
type SourceStamp = Option<Vec<(std::ffi::OsString, gen_core::core_llm::FileStatFingerprint)>>;

/// The sources a loaded generator's components are read from, taken when the load validated them,
/// so an in-place move to another load keeps a component only while its files are the same ones.
#[derive(Default)]
struct SourceStamps {
    text_encoder: SourceStamp,
    dit: SourceStamp,
    vae: SourceStamp,
    adapters: SourceStamp,
}

impl SourceStamps {
    fn of(root: &Path, dit_dir: &Path, text_encoder_dir: &Path, spec: &LoadSpec) -> Self {
        Self {
            text_encoder: directory_stamp(text_encoder_dir),
            dit: directory_stamp(dit_dir),
            vae: directory_stamp(&root.join(IMAGE_VAE_COMPONENT)),
            adapters: file_stamps(spec.adapters.iter().map(|adapter| adapter.path.clone())),
        }
    }
}

fn same_source(a: &SourceStamp, b: &SourceStamp) -> bool {
    a.is_some() && a == b
}

/// Every file directly inside `dir`, by name.
fn directory_stamp(dir: &Path) -> SourceStamp {
    let mut files = std::fs::read_dir(dir)
        .ok()?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()
        .ok()?;
    files.retain(|path| !path.is_dir());
    files.sort();
    file_stamps(files)
}

fn file_stamps(files: impl IntoIterator<Item = PathBuf>) -> SourceStamp {
    files
        .into_iter()
        .map(|path| {
            let identity = gen_core::core_llm::source::stat_fingerprint(&path, true).ok()?;
            Some((path.file_name()?.to_owned(), identity))
        })
        .collect()
}

/// The loaded `minimax_h3_image` provider. A staged or streamed request maps and releases each
/// component in its own phase; a resident request keeps them warm in its `warm` field (see the
/// module docs).
pub struct MiniMaxH3Image {
    descriptor: ModelDescriptor,
    root: PathBuf,
    dit_dir: PathBuf,
    text_encoder_dir: PathBuf,
    device: Device,
    contract: MemoryProviderContract,
    spec: LoadSpec,
    /// [`LoadShape::DeferredMaterialization`] when the source supports rung 4 (SW-7095): a
    /// request that selects it keeps the text encoder and DiT blocks on the host and runs them
    /// through a one-block device window.
    load_shape: LoadShape,
    /// The header-only facts admission prices each request's phases from (SW-7095).
    memory_facts: Option<crate::image_memory_strategy::admission::ImageMemoryFacts>,
    /// The files behind the components, as this load validated them.
    sources: SourceStamps,
    /// The components a resident request left on the device for the next one.
    warm: std::sync::Mutex<WarmComponents>,
    /// Immutable source bytes retained in system RAM while GPU components stage by phase.
    /// Owned by this generator, so the worker's ordinary idle/model eviction releases them.
    host_weights: candle_gen::loader::host_cache::HostWeightCache,
}

impl MiniMaxH3Image {
    /// Validate the snapshot and record the paths a render reads: `transformer_diffusers/`,
    /// `text_encoder/` and `vae_diffusers/` with shards, plus `tokenizer/`.
    pub fn load(spec: &LoadSpec) -> Result<Self> {
        Self::load_on_device(spec, candle_gen::default_device()?)
    }

    /// [`Self::load`] on a device already held: warm components stay usable only on the device
    /// handle they were loaded through.
    fn load_on_device(spec: &LoadSpec, device: Device) -> Result<Self> {
        refuse_precision_override(spec)?;
        let root = match &spec.weights {
            WeightsSource::Dir(p) => p.clone(),
            WeightsSource::File(p) => p
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| p.clone()),
        };
        let dit_dir = resolve_dit_dir(&root, spec);
        require_component_shards(&dit_dir, IMAGE_DIT_PARTITION)?;
        require_component_shards(&root.join(IMAGE_VAE_COMPONENT), IMAGE_VAE_COMPONENT)?;
        let text_encoder_dir = resolve_text_encoder_dir(&root, spec);
        require_component_shards(&text_encoder_dir, IMAGE_TEXT_ENCODER)?;
        // The tier is an assertion about what is staged (the marker is authoritative); `None`
        // asserts nothing and the loaders auto-detect from `.scales`. The group size is checked
        // either way, and for the text encoder -- MiniMax-H3's own tier artifact -- by H3's check.
        let tier =
            crate::model::requested_tier(spec).map_err(|e| CandleError::Msg(e.to_string()))?;
        crate::tier::require_partition(&dit_dir, tier, IMAGE_DIT_PARTITION)?;
        crate::tier::MiniMaxH3TierPaths::resolve(&root, None, Some(&text_encoder_dir))
            .require_text_encoder()?;
        if !root.join("tokenizer").join("tokenizer.json").is_file() {
            return Err(CandleError::Msg(format!(
                "{IMAGE_MODEL_ID}: the snapshot has no tokenizer/tokenizer.json at {}",
                root.display()
            )));
        }
        // The partition must be the IMAGE transformer: H3 video's `transformer/` config would
        // load and run with an audio stream this pipeline never feeds.
        let cfg = image_dit_config_at(&dit_dir)?;
        if cfg.num_pdd_heads() != Some(contract::FIXED_STEPS as usize) {
            return Err(CandleError::Msg(format!(
                "{IMAGE_MODEL_ID}: `{IMAGE_DIT_PARTITION}` carries {:?} per-step heads; the fixed \
                 sampler runs {} steps",
                cfg.num_pdd_heads(),
                contract::FIXED_STEPS
            )));
        }
        if spec.load_shape == LoadShape::DeferredMaterialization
            && !image_streaming_supported(spec)?
        {
            return Err(CandleError::Msg(format!(
                "{IMAGE_MODEL_ID}: this source does not support runtime-format block migration; \
                 use the resident load"
            )));
        }
        Ok(Self {
            descriptor: image_descriptor(),
            sources: SourceStamps::of(&root, &dit_dir, &text_encoder_dir, spec),
            root,
            dit_dir,
            text_encoder_dir,
            device,
            contract: crate::image_memory_strategy::contract_for(spec)
                .map_err(|e| CandleError::Msg(e.to_string()))?,
            spec: spec.clone(),
            load_shape: spec.load_shape,
            memory_facts: crate::image_memory_strategy::facts_for(spec),
            warm: std::sync::Mutex::new(WarmComponents::default()),
            host_weights: candle_gen::loader::host_cache::HostWeightCache::new(
                gen_core::core_llm::available_host_memory_bytes().unwrap_or(0) / 2,
            ),
        })
    }

    /// The resolved DiT's config — the staged tier directory when `LoadSpec.components` names
    /// one, which is the directory [`Self::load`] validated and the denoise loads, not the snapshot
    /// root's `transformer_diffusers/`.
    fn dit_config(&self) -> Result<crate::dit::MiniMaxH3DitConfig> {
        image_dit_config_at(&self.dit_dir)
    }

    /// The snapshot root a render reads from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The requested output size: the upstream 2048 x 2048 default for `0 x 0`.
    fn output_size(req: &GenerationRequest) -> (u32, u32) {
        if req.width == 0 && req.height == 0 {
            (DEFAULT_SIZE, DEFAULT_SIZE)
        } else {
            (req.width, req.height)
        }
    }

    /// The `edit` conditioning (SW-7092): H3's Qwen3-VL vision tower over every vision-resized
    /// reference (a 1024 short edge), spliced into the `Picture i: ` + vision-block presentation
    /// and run through the layer-50 conditioner; then every VAE-resized reference (a
    /// `[1024, 2048]` short edge) encoded on its own latent grid, its posterior sampled with
    /// [`reference_noise`] stream 0. A component `models` does not hold is mapped, used, dropped and
    /// released in turn.
    /// Returns the context, its per-row tags and the reference latents `[1, 24, h, w]`, and the
    /// negative caption of a NAG request.
    fn encode_edit(
        &self,
        models: ConditioningModels<'_>,
        prompts: Prompts<'_>,
        references: &[&candle_gen::gen_core::Image],
        seed: u64,
        cancel: &gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(ImageConditioning, Option<NegativeText>)> {
        let vision_images = references
            .iter()
            .map(|r| resize_reference(r, contract::reference_vision_size(r.width, r.height)))
            .collect::<Result<Vec<_>>>()?;
        let phase = PhaseLog::start("vision_tower");
        let mapped = match models.vision {
            Some(_) => None,
            None => Some(crate::text_encoder::load_vision_tower(
                &self.text_encoder_dir,
                &self.device,
            )?),
        };
        let vision = models
            .vision
            .or(mapped.as_ref())
            .expect("the vision tower is held or was just mapped");
        let refs: Vec<&candle_gen::gen_core::Image> = vision_images.iter().collect();
        let grounded = crate::text_encoder::run_vision(vision, &refs, &self.device)?;
        drop(mapped);
        drop(vision_images);
        crate::dit::release_device_memory(&self.device)?;
        phase.done();

        let phase = PhaseLog::start("text_encoder");
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let grounded_caption = |prompt: &str| -> Result<Caption<'_>> {
            let (ids, mask, tags) =
                tok.encode_image_edit(prompt, &grounded.counts, &self.device)?;
            Ok(Caption {
                ids,
                mask,
                tags,
                grounded: Some(&grounded),
            })
        };
        let positive = grounded_caption(prompts.positive)?;
        // The negative prompt alone, behind the positive caption's vision rows
        // (`gen_core_h3::h3_image_nag`).
        let negative = prompts
            .negative
            .map(|prompt| -> Result<_> {
                Ok((
                    self.text_caption(&tok, prompt)?,
                    vision_prefix_rows(&positive.tags),
                ))
            })
            .transpose()?;
        let (context, negative) =
            self.encode_captions(models.conditioner, &positive, negative, cancel, on_progress)?;
        let tags = positive.tags;
        drop((positive.ids, positive.mask));
        drop(grounded);
        phase.done();
        if context.dims()[1] != tags.len() {
            return Err(CandleError::Msg(format!(
                "{IMAGE_MODEL_ID}: the edit context has {} rows but {} modality tags",
                context.dims()[1],
                tags.len()
            )));
        }

        let phase = PhaseLog::start("image_vae_encode");
        let patch = self.dit_config()?.patch_size;
        let mapped = match models.encoder {
            Some(_) => None,
            None => Some(MiniMaxH3ImageVaeEncoder::load(&self.root, &self.device)?),
        };
        let encoder = models
            .encoder
            .or(mapped.as_ref())
            .expect("the VAE encoder is held or was just mapped");
        let mut latents = Vec::with_capacity(references.len());
        for (i, r) in references.iter().enumerate() {
            let image = resize_reference(r, contract::reference_vae_size(r.width, r.height))?;
            let posterior = encoder.encode(&reference_vae_pixels(&image, &self.device)?)?;
            let noise = reference_noise(seed, 0, i, posterior.mean().dims(), &self.device)?;
            latents.push(encoder.reference_latent(&posterior, &noise, (patch[1], patch[2]))?);
        }
        drop(mapped);
        crate::dit::release_device_memory(&self.device)?;
        phase.done();
        Ok(((context, tags, latents), negative))
    }

    /// The text-to-image presentation of `prompt`.
    fn text_caption(&self, tok: &MiniMaxH3Tokenizer, prompt: &str) -> Result<Caption<'static>> {
        let (ids, mask) =
            tok.encode_prompt_truncated(prompt, contract::MAX_PROMPT_TOKENS, &self.device)?;
        Ok(Caption {
            tags: vec![contract::TEXT_TAG as u32; ids.dim(1)?],
            ids,
            mask,
            grounded: None,
        })
    }

    /// Run the positive caption, then a NAG request's negative one with the leading positive rows
    /// it shares, through one conditioner: `held`, or one mapped and released here.
    fn encode_captions(
        &self,
        held: Option<&crate::text_encoder::MiniMaxH3TextEncoder>,
        positive: &Caption<'_>,
        negative: Option<(Caption<'_>, usize)>,
        cancel: &gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Tensor, Option<NegativeText>)> {
        let encode = |te: &crate::text_encoder::MiniMaxH3TextEncoder| {
            let mut forward = |caption: &Caption<'_>| {
                let Caption { ids, mask, .. } = caption;
                conditioner_forward(te, ids, mask, caption.grounded, on_progress)
            };
            let context = forward(positive)?;
            let Some((caption, shared_rows)) = negative else {
                return Ok((context, None));
            };
            if cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            let negative = NegativeText::after_shared(
                (&context, &positive.tags),
                shared_rows,
                forward(&caption)?,
                &caption.tags,
            )?;
            Ok((context, Some(negative)))
        };
        match held {
            Some(te) => encode(te),
            None => with_conditioner(&self.text_encoder_dir, &self.device, encode),
        }
    }

    /// The conditioning phase (step 1 of a render): the prompt through the layer-50 conditioner,
    /// or — for an edit — the vision tower, the conditioner and every reference's VAE latent
    /// ([`Self::encode_edit`], posterior noise from `seed`). Returns the context, its per-row tags
    /// and the reference latents (empty for text-to-image). The trainer (SW-7098) encodes its
    /// dataset through this same phase.
    pub(crate) fn encode_conditioning(
        &self,
        prompt: &str,
        references: &[&candle_gen::gen_core::Image],
        seed: u64,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<ImageConditioning> {
        let prompts = Prompts {
            positive: prompt,
            negative: None,
        };
        let (conditioning, _) = self.encode_conditioning_with(
            ConditioningModels::default(),
            prompts,
            references,
            seed,
            &gen_core::CancelFlag::default(),
            on_progress,
        )?;
        Ok(conditioning)
    }

    /// [`Self::encode_conditioning`] through the components `models` already holds (a resident
    /// request's warm set), mapping and releasing the others for this call. The negative prompt of a
    /// NAG request goes through the same conditioner.
    fn encode_conditioning_with(
        &self,
        models: ConditioningModels<'_>,
        prompts: Prompts<'_>,
        references: &[&candle_gen::gen_core::Image],
        seed: u64,
        cancel: &gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(ImageConditioning, Option<NegativeText>)> {
        if !references.is_empty() {
            return self.encode_edit(models, prompts, references, seed, cancel, on_progress);
        }
        let phase = PhaseLog::start("text_encoder");
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let positive = self.text_caption(&tok, prompts.positive)?;
        let negative = prompts
            .negative
            .map(|prompt| Ok::<_, CandleError>((self.text_caption(&tok, prompt)?, 0)))
            .transpose()?;
        let (context, negative) =
            self.encode_captions(models.conditioner, &positive, negative, cancel, on_progress)?;
        phase.done();
        Ok(((context, positive.tags, Vec::new()), negative))
    }

    /// Cache a text-to-image dataset with one tokenizer and one host-resident conditioner.
    /// No VAE or DiT is loaded until the entire caption phase has released the encoder.
    pub(crate) fn encode_training_captions(
        &self,
        items: &[candle_gen::gen_core::train::TrainingItem],
        cancel: &candle_gen::gen_core::CancelFlag,
        mut on_caption: impl FnMut(usize),
    ) -> Result<Vec<ImageConditioning>> {
        if cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let phase = PhaseLog::start("text_encoder");
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let result = with_conditioner(&self.text_encoder_dir, &self.device, |te| {
            let mut contexts = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                let (ids, mask) = tok.encode_prompt_truncated(
                    &item.caption,
                    contract::MAX_PROMPT_TOKENS,
                    &self.device,
                )?;
                let context = __model_proof_output!(te.forward(&ids, &mask))?;
                let n = context.dims()[1];
                contexts.push((context, vec![contract::TEXT_TAG as u32; n], Vec::new()));
                on_caption(index + 1);
            }
            Ok(contexts)
        });
        phase.done();
        result
    }

    /// Map the validated DiT partition onto `device` with its block stack at `dtype` — the one
    /// image DiT load site, shared by the render and the trainer (SW-7098).
    pub(crate) fn load_dit(&self, device: &Device, dtype: DType) -> Result<MiniMaxH3Dit> {
        let plan = crate::weight_plan::transformer_load_plan();
        let source = WeightsSource::Dir(self.dit_dir.clone());
        let cancel = gen_core::CancelFlag::default();
        let mut hooks = gen_core::weight_plan::NoopLifecycleHooks;
        let (dit, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &plan,
            crate::weight_plan::DIT_COMPONENT_ID,
            &source,
            self.spec.quantize,
            None,
            &cancel,
            &mut hooks,
            |_compiled| MiniMaxH3Dit::load_from_dir(&self.dit_dir, device, dtype),
            |_compiled, dit| Ok(dit),
            |_compiled, dit| Ok(dit),
            |_compiled, dit| Ok(dit),
            |_compiled, dit| Ok(dit),
            |_compiled, dit| Ok(dit),
            |dit, receipt| Ok((dit, receipt)),
        )?;
        Ok(dit)
    }

    /// The DiT partition directory this load validated.
    pub(crate) fn dit_dir(&self) -> &Path {
        &self.dit_dir
    }

    /// The compute device.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// The DiT this load renders with, ready to denoise: mapped (onto the host when the request
    /// streams its blocks), adapted, and precomputed for `timesteps`, with the reference rows'
    /// timestep under `reference_row`.
    fn load_prepared_dit(
        &self,
        timesteps: &[f32],
        reference_row: bool,
    ) -> Result<PreparedImageDit> {
        let phase = PhaseLog::start("dit_load");
        // Streamed (rung 4): the stack is built on the host in runtime format and only the root
        // modules (projections, refiner, the six heads) move to the device; each block is copied in
        // for its window. The adapters are installed on the host copy first, so every window
        // carries its block's factors.
        let policy = crate::residency::current();
        let load_device = if policy.is_some() {
            &Device::Cpu
        } else {
            &self.device
        };
        let mut dit = self.load_dit(load_device, DType::BF16)?;
        if !self.spec.adapters.is_empty() {
            // Strict, like H3 video: an unmatched target or a file that matched nothing fails the
            // render here rather than producing an image the LoRA barely touched. The image entry's
            // absent-alpha fallback is `alpha = rank` (the diffusers/PEFT convention).
            crate::adapters::apply_minimax_h3_image_adapters(&mut dit, &self.spec.adapters)?;
        }
        if let Some(policy) = policy {
            if policy.cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            dit.prepare_streamed(&self.device, policy.window)?;
        }
        let prepared = PreparedImageDit::prepare(dit, timesteps, reference_row)?;
        phase.done();
        Ok(prepared)
    }

    /// The warm plan this request runs (see the module docs), logging the figures the decision
    /// used; `None` stages it. Each plan is priced against what the request will actually run: a
    /// held DiT that already serves `timesteps` is denoised from, not reloaded, so its phase carries
    /// no constructor or precompute peak. The first of [`warm_plans`] that fits wins. `None` too when
    /// the sources' headers could not be read.
    fn warm_plan_now(
        &self,
        req: &GenerationRequest,
        warm: &mut WarmComponents,
        timesteps: &[f32],
    ) -> Option<WarmPlan> {
        use crate::image_memory_strategy::admission::{
            decimal_gb, ladder, warm_estimate, warm_weights, ImageRequestShape,
        };
        let facts = self.memory_facts.as_ref()?;
        let tier = candle_gen::gen_core::MemoryNumericTier {
            precision: self.spec.precision,
            quant: self.spec.quantize,
            component_precision_floors: &[],
        };
        let priced = ImageRequestShape::from_request(req).and_then(|shape| {
            let selection = ladder(&self.contract, tier)
                .into_iter()
                .find(|s| s.strategy == candle_gen::gen_core::MemoryStrategy::Resident)
                .ok_or_else(|| {
                    candle_gen::gen_core::Error::Unsupported(format!(
                        "{IMAGE_MODEL_ID}: the contract offers no resident rung"
                    ))
                })?;
            let dit_prepared = warm
                .dit
                .as_ref()
                .is_some_and(|dit| dit.prepared.serves(timesteps, shape.has_slots()));
            let edits = !contract::edit_reference_images(&req.conditioning)?.is_empty();
            let encoders = edits || warm.holds_reference_encoders();
            warm_plans(dit_prepared, warm.conditioner.is_some(), encoders)
                .into_iter()
                .map(|plan| {
                    warm_estimate(&self.contract, facts, &shape, &selection, plan)
                        .map(|estimate| (plan, estimate.peak_device_bytes()))
                })
                .collect::<candle_gen::gen_core::Result<Vec<_>>>()
        });
        let plans = match priced {
            Ok(plans) => plans,
            Err(error) => {
                tracing::info!(%error, "minimax-h3-image: no warm estimate; staging this request");
                return None;
            }
        };
        let weights = warm_weights(facts);
        let held = warm.held_bytes(&weights);
        let (first, first_peak) = *plans.first()?;
        let decided = crate::warm::WarmDecision::decide(first_peak, held, &self.device);
        let chosen = plans.iter().copied().find(|(_, peak)| {
            crate::warm::warm_set_fits(*peak, held, decided.free, decided.admitted)
        });
        let (logged, need) = chosen.unwrap_or((first, first_peak));
        crate::warm::WarmDecision {
            keep_warm: chosen.is_some(),
            need,
            ..decided
        }
        .log(
            "minimax_h3_image_warm_decision",
            "minimax-h3-image",
            kept_components(&logged),
        );
        tracing::info!(
            event = "minimax_h3_image_warm_mode",
            mode = chosen.map_or("Staged", |(plan, _)| warm_mode_name(&plan)),
            dit_prepared = first.dit_prepared,
            reference_encoders = chosen.is_some_and(|(plan, _)| plan.reference_encoders),
            full_warm_peak_gb = decimal_gb(first_peak),
            chosen_warm_peak_gb = decimal_gb(need),
            "minimax-h3-image: warm mode"
        );
        warm.priced = chosen.is_some().then_some(weights);
        chosen.map(|(plan, _)| plan)
    }

    /// Become the generator `next` is, keeping the warm components both loads read from the same
    /// files. A changed adapter stack alone keeps everything: the factors are exchanged on the warm
    /// DiT by the next request. `false`, with nothing changed, when nothing warm carries over.
    fn adopt(&mut self, next: Self) -> bool {
        let adapters_kept = self.spec.adapters == next.spec.adapters
            && same_source(&self.sources.adapters, &next.sources.adapters);
        let touches_modulation = |image: &Self| {
            // Unreadable headers prove nothing about the stack.
            image
                .memory_facts
                .as_ref()
                .map_or(!image.spec.adapters.is_empty(), |facts| {
                    facts.adapters_touch_modulation()
                })
        };
        let keep_text = same_source(&self.sources.text_encoder, &next.sources.text_encoder);
        let keep_vae = same_source(&self.sources.vae, &next.sources.vae);
        let keep_dit = same_source(&self.sources.dit, &next.sources.dit)
            && self.spec.quantize == next.spec.quantize
            && self.load_shape == next.load_shape
            && (adapters_kept || !(touches_modulation(self) || touches_modulation(&next)));
        let warm = self
            .warm
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let carries = (keep_text && (warm.conditioner.is_some() || warm.vision.is_some()))
            || (keep_vae && (warm.decoder.is_some() || warm.encoder.is_some()))
            || (keep_dit && warm.dit.is_some());
        if !carries {
            return false;
        }
        let mut kept = std::mem::take(warm);
        if !keep_text {
            kept.conditioner = None;
            kept.vision = None;
        }
        if !keep_vae {
            kept.decoder = None;
            kept.encoder = None;
        }
        if !keep_dit {
            kept.dit = None;
        }
        if let Some(dit) = kept.dit.as_mut().filter(|_| !adapters_kept) {
            dit.prepared.clear_adapters();
            dit.adapters_installed = next.spec.adapters.is_empty();
        }
        kept.priced = next
            .memory_facts
            .as_ref()
            .map(crate::image_memory_strategy::admission::warm_weights);
        tracing::info!(
            event = "minimax_h3_image_warm_set_adopted",
            conditioner_kept = kept.conditioner.is_some(),
            dit_kept = kept.dit.is_some(),
            decoder_kept = kept.decoder.is_some(),
            adapters_changed = !adapters_kept,
            "minimax-h3-image: moved to another load, keeping the components both share"
        );
        let device = self.device.clone();
        *self = Self {
            warm: std::sync::Mutex::new(kept),
            device,
            ..next
        };
        if let Err(release) = crate::dit::release_device_memory(&self.device) {
            tracing::warn!(%release, "minimax-h3-image: releasing the components the new load replaced");
        }
        true
    }

    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<candle_gen::gen_core::GenerationReport> {
        // Rung 4 (SW-7095): a request whose admitted selection streams the transformer blocks
        // installs the one-block window policy for this request only; the text encoder
        // (`with_conditioner`) and the DiT load below read it.
        let _stream_request =
            crate::residency::RequestGuard::enter(req, self.load_shape, &self.device)?;
        Generator::validate(self, req)?;
        let resolved_pag = self
            .descriptor
            .capabilities
            .resolve_pag(IMAGE_MODEL_ID, req)?;
        let nag = RequestNag::resolve(&self.descriptor.capabilities, req)?;
        // Admission priced the references by count; re-price the admitted selection at their
        // actual sizes before any phase runs (a non-square reference outgrows the count bound).
        if let Some(context) = crate::memory_strategy::active_context() {
            crate::image_memory_strategy::admit_exact_request(
                self.memory_facts.as_ref(),
                &self.contract,
                &context,
                req,
            )?;
        }
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let (width, height) = Self::output_size(req);
        // The same canvas admission sized this request's resources from.
        let (canvas_w, canvas_h) = crate::image_memory_strategy::admission_canvas(width, height)?;
        let (latent_h, latent_w) = latent_grid(canvas_w, canvas_h)?;
        let scheduler =
            contract::request_scheduler(req).map_err(|r| CandleError::Msg(r.to_string()))?;
        let schedule =
            SigmaSchedule::h3_image(scheduler).map_err(|e| CandleError::Msg(e.to_string()))?;
        candle_gen::execution::policy(
            "h3_image_scheduler",
            serde_json::json!({ "scheduler": scheduler.name() }),
        );
        let seed = resolve_seed(req);
        let sampler =
            contract::request_sampler(req).map_err(|r| CandleError::Msg(r.to_string()))?;
        tracing::info!(
            width,
            height,
            canvas_w,
            canvas_h,
            seed,
            "minimax-h3-image: text-to-image request"
        );

        let references = contract::edit_reference_images(&req.conditioning)
            .map_err(|r| CandleError::Msg(r.to_string()))?;
        let slots = gen_core_h3::h3_image_refmod::request_image_slots(req)?;
        if !slots.is_empty() {
            candle_gen::execution::policy(
                "h3_image_reference_slots",
                slots.execution_fact(&[seed], schedule.timesteps()),
            );
        }

        // Resident requests whose warm set fits reuse (and leave behind) the warm components; any
        // other request releases them first, so its staged phases have the device to themselves.
        let mut warm = candle_gen::lock_recover(&self.warm);
        let plan = if keeps_components_warm(req, self.spec.offload_policy)
            && crate::residency::current().is_none()
        {
            self.warm_plan_now(req, &mut warm, schedule.timesteps())
        } else {
            None
        };
        let resident = plan.is_some();
        let plan = plan.unwrap_or_default();
        candle_gen::execution::policy(
            "h3_image_residency",
            serde_json::json!({
                "resident": resident,
                "streamed": crate::residency::current().is_some(),
                "quantize": self.spec.quantize.map(|q| format!("{q:?}")),
            }),
        );
        if !resident && !warm.is_empty() {
            *warm = WarmComponents::default();
            crate::dit::release_device_memory(&self.device)?;
            tracing::info!("minimax-h3-image: released the warm components for a staged request");
        }
        // BF16 staging preserves the source bytes on the host, not GPU tensor handles.
        // All phases still use their shared loaders and release device weights as before.
        let _host_weights = if !resident && self.spec.quantize.is_none() && self.device.is_cuda() {
            Some(self.host_weights.enter(&req.cancel))
        } else {
            self.host_weights.clear();
            None
        };
        if resident {
            tracing::info!(
                conditioner_warm = warm.conditioner.is_some(),
                vision_warm = warm.vision.is_some(),
                dit_warm = warm.dit.is_some(),
                decoder_warm = warm.decoder.is_some(),
                encoder_warm = warm.encoder.is_some(),
                "minimax-h3-image: resident request; reusing warm components"
            );
            if !plan.reference_encoders && warm.holds_reference_encoders() {
                warm.vision = None;
                warm.encoder = None;
                crate::dit::release_device_memory(&self.device)?;
                tracing::info!("minimax-h3-image: released the warm reference encoders");
            }
        }

        // --- 0. a cold DiT the plan loads before the conditioner ---------------------------
        if resident && plan.dit_first && !plan.dit_prepared {
            // Whatever is held of either was priced as released before this load.
            warm.conditioner = None;
            warm.dit = None;
            crate::dit::release_device_memory(&self.device)?;
            warm.dit = Some(WarmDit {
                prepared: self.load_prepared_dit(schedule.timesteps(), true)?,
                adapters_installed: true,
            });
            crate::dit::release_device_memory(&self.device)?;
            if req.cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
        }

        // --- 1. conditioning ---------------------------------------------------------------
        if resident && warm.conditioner.is_none() {
            let phase = PhaseLog::start("text_encoder_load");
            warm.conditioner = Some(crate::model::load_conditioner(
                &self.text_encoder_dir,
                &self.device,
            )?);
            phase.done();
        }
        if plan.reference_encoders && !references.is_empty() {
            if warm.vision.is_none() {
                let phase = PhaseLog::start("vision_tower_load");
                warm.vision = Some(crate::text_encoder::load_vision_tower(
                    &self.text_encoder_dir,
                    &self.device,
                )?);
                phase.done();
            }
            if warm.encoder.is_none() {
                let phase = PhaseLog::start("image_vae_encoder_load");
                warm.encoder = Some(MiniMaxH3ImageVaeEncoder::load(&self.root, &self.device)?);
                phase.done();
            }
        }
        let ((context, text_tags, native_latents), negative) = self.encode_conditioning_with(
            ConditioningModels {
                conditioner: warm.conditioner.as_ref(),
                vision: warm.vision.as_ref(),
                encoder: warm.encoder.as_ref(),
            },
            Prompts {
                positive: &req.prompt,
                negative: nag.negative_prompt(),
            },
            &references,
            seed,
            &req.cancel,
            on_progress,
        )?;
        // RefMod slots follow every native slot; from here on a slot is a slot.
        let slot_latents = SlotLatents::new(
            native_latents,
            &slots,
            &req.conditioning,
            schedule.timesteps(),
            &self.device,
        )?;
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }

        // A conditioner-transient request priced its DiT phase without the conditioner.
        if plan.conditioner_transient && warm.conditioner.take().is_some() {
            crate::dit::release_device_memory(&self.device)?;
            tracing::info!("minimax-h3-image: released the text encoder before the DiT phase");
        }

        // --- 2. denoise --------------------------------------------------------------------
        let has_slots = !slot_latents.clean.is_empty();
        let timesteps = schedule.timesteps();
        let warm_dit = warm
            .dit
            .take()
            .filter(|dit| dit.prepared.serves(timesteps, has_slots));
        // A warm DiT prepared for other timesteps was dropped by the filter above; synchronize so
        // its memory is reusable before the reload.
        crate::dit::release_device_memory(&self.device)?;
        let prepared = match warm_dit {
            Some(WarmDit {
                mut prepared,
                adapters_installed,
            }) => {
                if !adapters_installed {
                    let phase = PhaseLog::start("adapter_install");
                    prepared.replace_adapters(&self.spec.adapters)?;
                    phase.done();
                }
                prepared
            }
            None => {
                // The plan priced a warm, serving DiT; a cold load was never priced beside the
                // conditioner, so release it first rather than run past the estimate.
                if plan.dit_prepared && warm.conditioner.take().is_some() {
                    crate::dit::release_device_memory(&self.device)?;
                    tracing::warn!(
                        "minimax-h3-image: the warm DiT did not serve this request as \
                         planned; released the text encoder before reloading it"
                    );
                }
                // A DiT that stays warm holds the reference rows' timestep whatever this request
                // has, so the next request may be either an edit or text-to-image.
                self.load_prepared_dit(timesteps, has_slots || resident)?
            }
        };
        let patch = prepared.dit().config().patch_size;
        let layout = if slot_latents.clean.is_empty() {
            ImageLayout::text_to_image(context.dims()[1], latent_h, latent_w, patch)?
        } else {
            let grids = slot_latents
                .clean
                .iter()
                .map(|l| {
                    let d = l.dims();
                    (d[2], d[3])
                })
                .collect::<Vec<_>>();
            ImageLayout::edit(&text_tags, &grids, latent_h, latent_w, patch)?
        };
        tracing::info!(
            seq_len = layout.seq_len(),
            text = layout.num_text_tokens(),
            image = layout.num_image_rows(),
            "minimax-h3-image: packed DiT sequence"
        );
        let mut model = ImageDit::from_prepared(prepared, &layout, &context)?;
        model.set_cancel(&req.cancel);
        nag.bind(&mut model, negative.as_ref())?;
        drop((context, negative));
        let noise = initial_image_rows(latent_h, latent_w, patch, seed, &self.device)?;
        let (initial, step_rows) = slot_latents.pack(noise, seed, patch, &self.device)?;
        drop(slot_latents);
        let total = schedule.num_evals() as u32;
        let phase = PhaseLog::start("denoise");
        // The step curve wraps the DiT for this render only: the warm DiT never holds its rows.
        let mut curved = crate::step_curve::StepCurveImageVelocity::new(&mut model, step_rows);
        let rows = denoise_image_with_pag(
            &mut curved,
            &schedule,
            &sampler,
            seed,
            &initial,
            layout.num_reference_rows(),
            &self.device,
            &req.cancel,
            resolved_pag.as_ref(),
            &mut |completed| {
                on_progress(Progress::Step {
                    current: completed as u32,
                    total,
                })
            },
        );
        drop(curved);
        // Back into the warm set before the outcome is read: a render cancelled mid-denoise leaves
        // the DiT as whole as a finished one does (a failed one clears the set in
        // `generate_with_report`).
        if resident {
            warm.dit = Some(WarmDit {
                prepared: model.into_prepared(),
                adapters_installed: true,
            });
        } else {
            drop(model);
        }
        let rows = rows?;
        phase.done();
        drop(initial);
        crate::dit::release_device_memory(&self.device)?;

        // --- 3. decode ---------------------------------------------------------------------
        on_progress(Progress::Decoding);
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let phase = PhaseLog::start("image_vae_decode");
        let latents = unpack_image_rows(&rows, &layout)?;
        drop(rows);
        let staged_vae;
        let vae = if resident {
            if warm.decoder.is_none() {
                warm.decoder = Some(MiniMaxH3ImageVae::load(
                    &self.root,
                    &self.device,
                    DType::F32,
                )?);
            }
            warm.decoder
                .as_ref()
                .expect("the warm decoder was just loaded")
        } else {
            staged_vae = MiniMaxH3ImageVae::load(&self.root, &self.device, DType::F32)?;
            &staged_vae
        };
        candle_gen::execution::component_runtime("image_vae_decode", latents.device(), DType::F32);
        let decoded = vae.decode(&latents)?;
        drop(latents);
        crate::dit::release_device_memory(&self.device)?;
        let image = decoded_to_image(&decoded, width, height)?;
        phase.done();
        let mut report =
            candle_gen::gen_core::GenerationReport::from_output(GenerationOutput::Images(vec![
                image,
            ]));
        report.pag = resolved_pag.as_ref().map(|pag| pag.execution_report(total));
        report.nag = nag.execution_report(total);
        Ok(report)
    }
}

/// Every reference slot's latent, `[1, 24, h, w]`, in packed order: the native references' encoded
/// ones, then the RefMods' stored ones. Under a denoising-step curve it also holds each latent's blur
/// and the curve's mix per step, so a render cannot have one without the other.
struct SlotLatents {
    clean: Vec<Tensor>,
    curve: Option<(Vec<Tensor>, Vec<f32>)>,
}

impl SlotLatents {
    fn new(
        natives: Vec<Tensor>,
        slots: &gen_core_h3::h3_image_refmod::H3ImageSlots,
        conditioning: &[candle_gen::gen_core::Conditioning],
        timesteps: &[f32],
        device: &Device,
    ) -> Result<Self> {
        let to_device = |l: &candle_gen::gen_core::refmod::RefModLatentTensor| -> Result<Tensor> {
            let shape = (1, l.channels(), l.height(), l.width());
            Ok(Tensor::from_slice(l.data(), shape, device)?)
        };
        let mixes = slots.remixed_steps(timesteps);
        let refmods = slots.refmod_latents(conditioning, mixes.is_some())?;
        let curve = refmods
            .blurred
            .zip(mixes)
            .map(|(blurred, mixes)| -> Result<_> {
                let natives = natives.iter().map(|l| {
                    Ok(crate::step_curve::blurred_latent(&l.unsqueeze(2)?, device)?.squeeze(2)?)
                });
                let all = natives.chain(blurred.iter().map(to_device));
                Ok((all.collect::<Result<Vec<_>>>()?, mixes))
            })
            .transpose()?;
        let mut clean = natives;
        for l in &refmods.clean {
            clean.push(to_device(l)?);
        }
        Ok(Self { clean, curve })
    }

    /// The image seeded `seed`'s packed rows, and its reference rows per step under a curve. The slots'
    /// rows lead the packed image stream, noised to 0.999 with one draw per slot after the generated
    /// image's own `noise`; the blurred rows take the same draws.
    fn pack(
        &self,
        noise: Tensor,
        seed: u64,
        patch: [usize; 3],
        device: &Device,
    ) -> Result<(Tensor, Option<H3ImageStepRows<Tensor>>)> {
        if self.clean.is_empty() {
            return Ok((noise, None));
        }
        let aug = self
            .clean
            .iter()
            .enumerate()
            .map(|(i, l)| {
                reference_noise(seed, contract::REFERENCE_AUG_STREAM, i, l.dims(), device)
            })
            .collect::<Result<Vec<_>>>()?;
        let clean = reference_condition_rows(&self.clean, &aug, patch)?;
        let packed = Tensor::cat(&[&clean, &noise], 1)?;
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

/// Whether the resolved DiT and text encoder sources support byte-preserving host-to-device block
/// migration (rung 4) — header-only, shared by the contract declaration and the load boundary.
pub(crate) fn image_streaming_supported(spec: &LoadSpec) -> Result<bool> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.as_path(),
        WeightsSource::File(p) => p.parent().unwrap_or(p),
    };
    Ok(
        crate::residency::component_supported(&resolve_dit_dir(root, spec))?
            && crate::residency::component_supported(&resolve_text_encoder_dir(root, spec))?,
    )
}

/// Parse `transformer_diffusers/config.json` of a snapshot root and require it to be the image
/// transformer.
pub fn image_dit_config(root: &Path) -> Result<crate::dit::MiniMaxH3DitConfig> {
    image_dit_config_at(&root.join(IMAGE_DIT_PARTITION))
}

/// [`image_dit_config`] against an already-resolved (possibly staged tier) DiT directory.
pub fn image_dit_config_at(dit_dir: &Path) -> Result<crate::dit::MiniMaxH3DitConfig> {
    let path = dit_dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| {
        CandleError::Msg(format!("{IMAGE_MODEL_ID}: reading {}: {e}", path.display()))
    })?;
    crate::dit::MiniMaxH3DitConfig::from_image_diffusers_json(&text)
}

impl Generator for MiniMaxH3Image {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// The warm set a resident request left on the device, at the weights that request priced it
    /// at. `None` when nothing is held, or while a render holds the set (no credit is the safe
    /// answer).
    fn retained_weight_bytes(&self) -> Option<u64> {
        let warm = match self.warm.try_lock() {
            Ok(warm) => warm,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        let held = warm
            .priced
            .as_ref()
            .map_or(0, |weights| warm.held_bytes(weights));
        (held > 0).then_some(held)
    }

    fn supports_source_reconfiguration(&self) -> bool {
        self.spec.offload_policy == OffloadPolicy::Resident
    }

    /// Move to another load of this provider (other adapters, or another root, tier or text
    /// encoder) without reloading the warm components both loads read from the same files.
    fn try_reconfigure_sources(&mut self, spec: &LoadSpec) -> candle_gen::gen_core::Result<bool> {
        if !self.supports_source_reconfiguration() || spec.offload_policy != OffloadPolicy::Resident
        {
            return Ok(false);
        }
        // Exactly what a cold load of `spec` checks.
        check_image_spec(spec)?;
        let next = Self::load_on_device(spec, self.device.clone())?;
        Ok(self.adopt(next))
    }

    fn validate(&self, req: &GenerationRequest) -> candle_gen::gen_core::Result<()> {
        validate_image_request(&self.descriptor, req)
    }

    /// SW-7522: the caller's peak is NAG-off (its geometry carries no negative caption), so this is
    /// the whole NAG increment the provider's own estimate adds, at the canvas and slots it renders.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> candle_gen::gen_core::Result<Option<u64>> {
        crate::image_memory_strategy::admission::request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
        )
    }

    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        Some(&self.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> candle_gen::gen_core::MemorySafetyDecision {
        crate::image_memory_strategy::safety_check_with(
            self.memory_facts.as_ref(),
            &self.spec,
            &self.contract,
            context,
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &candle_gen::gen_core::MemoryRunContext,
        _plan: Option<&candle_gen::gen_core::RenderPlan>,
    ) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::MemoryRunHandle<'_>>> {
        crate::image_memory_strategy::registered_prepare_execution(
            self.memory_facts.as_ref(),
            self.device.clone(),
            &self.spec,
            &self.contract,
            context,
        )
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<GenerationOutput> {
        let report = self.generate_with_report(req, on_progress)?;
        report.output.ok_or_else(|| {
            candle_gen::gen_core::Error::Msg(format!(
                "{IMAGE_MODEL_ID}: the render produced no output"
            ))
        })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        let result = self.generate_impl(req, on_progress).map_err(|error| {
            if req.cancel.is_cancelled() {
                CandleError::Canceled
            } else {
                error
            }
        });
        if matches!(&result, Err(error) if !matches!(error, CandleError::Canceled)) {
            // A failed render (an out-of-memory load among them) leaves no half-built warm set
            // behind for the next request to inherit; a cancelled one keeps what it loaded.
            *candle_gen::lock_recover(&self.warm) = WarmComponents::default();
            self.host_weights.clear();
            if let Err(release) = crate::dit::release_device_memory(&self.device) {
                tracing::warn!(%release, "minimax-h3-image: releasing the warm set after a failed render");
            }
        }
        Ok(result?)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.spec.adapters.len(),
                "candle-gen-minimax-h3/src/image_model.rs",
            );
        })
    }
}

/// The request floor plus the H3-Image contract: a non-empty prompt, any positive size (or the
/// `0 x 0` default), exactly six steps, no guidance other than 1, no negative prompt, references of
/// at least 32 px a side with no per-reference strength, and RefMods, at most 16 slots in all
/// (`gen_core_h3::h3_image_refmod`, through the render plan).
pub fn validate_image_request(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> candle_gen::gen_core::Result<()> {
    if req.prompt.trim().is_empty() {
        return Err(candle_gen::gen_core::Error::Msg(format!(
            "{IMAGE_MODEL_ID}: prompt must not be empty"
        )));
    }
    let (width, height) = MiniMaxH3Image::output_size(req);
    contract::validate_request(
        width,
        height,
        None,
        req.steps.unwrap_or(contract::FIXED_STEPS),
        req.guidance,
        req.negative_prompt
            .as_deref()
            .is_some_and(|n| !n.trim().is_empty()),
        contract::edit_reference_images(&req.conditioning)?.len(),
    )?;
    contract::request_sampler(req)?;
    contract::request_scheduler(req)?;
    let mut sized = req.clone();
    sized.width = width;
    sized.height = height;
    // `guidance = 1.0` is the contract's "no CFG" value and already passed it; the shared floor
    // refuses ANY guidance on a model without CFG, so the admitted 1.0 is not handed to it.
    sized.guidance = None;
    descriptor
        .capabilities
        .validate_request(IMAGE_MODEL_ID, &sized)?;
    let _plan = crate::drivers::render_image_plan_for_request_size(req, width, height)?;
    Ok(())
}

/// Registry entry point: refuse every `LoadSpec` slot this provider does not read, then load.
pub fn load_image(spec: &LoadSpec) -> candle_gen::gen_core::Result<Box<dyn Generator>> {
    check_image_spec(spec)?;
    Ok(Box::new(MiniMaxH3Image::load(spec)?))
}

/// Refuse every `LoadSpec` slot this provider does not read.
fn check_image_spec(spec: &LoadSpec) -> candle_gen::gen_core::Result<()> {
    // Q4 / Q8 are the published MLX-affine tiers; NVFP4 and FP8 are different formats and are
    // refused by name rather than reconciled against a q4/q8 marker.
    crate::model::requested_tier(spec)?;
    candle_gen::gen_core::reject_unknown_components(
        spec,
        &[IMAGE_TEXT_ENCODER, IMAGE_DIT_PARTITION],
        IMAGE_MODEL_ID,
    )?;
    crate::model::reject_unread_slots_for(spec, IMAGE_MODEL_ID)
}

/// Refuse a `precision` override: this route does not wire one.
///
/// [`Precision::Bf16`] is gen-core's "provider default, no override" sentinel (see
/// [`candle_gen::gen_core::Precision`]); only [`Precision::Fp32`] is an ask. The candle route
/// loads the DiT at the checkpoint's bf16 block store (float32 heads), the conditioner at bf16 and
/// the VAE at f32 whatever the spec says, and its block stream, q8/q4 tiers and memory contract are
/// all sized for that. Honoring the ask would mean an f32 DiT through every one of those paths,
/// so, as gen-core's contract prescribes for an unwired override, it is refused with a typed
/// [`candle_gen::gen_core::Error::Unsupported`] rather than rendered (and priced) as bf16. The MLX
/// twin does wire it: its loaders take the requested dtype.
pub(crate) fn refuse_precision_override(spec: &LoadSpec) -> candle_gen::gen_core::Result<()> {
    if spec.precision == Precision::Bf16 {
        return Ok(());
    }
    Err(candle_gen::gen_core::Error::Unsupported(format!(
        "{IMAGE_MODEL_ID}: the candle route does not wire a precision override; it loads the \
         checkpoint's bf16 DiT block store (float32 heads) and an f32 VAE. Got {:?}; drop the \
         override (or use the MLX backend, which honors Fp32)",
        spec.precision
    )))
}

candle_gen::register_generators! {
    pub const IMAGE_REGISTRATION = image_descriptor => load_image
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::Conditioning;

    fn request(width: u32, height: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "a lighthouse at dusk".into(),
            width,
            height,
            ..Default::default()
        }
    }

    /// A generator loaded with `OffloadPolicy::Sequential` keeps nothing warm for a request with
    /// no request memory: the load asked for each component to be dropped after its phase. A
    /// request's own memory policy still decides when it carries one.
    #[test]
    fn a_sequential_load_keeps_nothing_warm_without_request_memory() {
        use candle_gen::gen_core::GenerationMemory;
        let sequential = OffloadPolicy::Sequential;
        let mut req = request(2048, 2048);
        assert!(
            !keeps_components_warm(&req, sequential),
            "a sequential load stages a request with no request memory"
        );
        req.memory = Some(GenerationMemory::default());
        assert!(
            keeps_components_warm(&req, sequential),
            "an explicit resident request memory overrides the load default"
        );
    }

    /// The descriptor is its own image family — not H3 video's id, modality or flags.
    #[test]
    fn the_descriptor_is_an_image_family_of_its_own() {
        let d = image_descriptor();
        assert_eq!(d.id, IMAGE_MODEL_ID);
        assert_ne!(d.id, crate::MODEL_ID);
        assert_eq!(d.modality, Modality::Image);
        assert_eq!(d.backend, "candle");
        let c = &d.capabilities;
        assert!(!c.supports_negative_prompt && !c.supports_guidance && !c.supports_true_cfg);
        assert_eq!(
            c.conditioning,
            vec![
                ConditioningKind::Reference,
                ConditioningKind::MultiReference,
                ConditioningKind::RefModLatent,
            ]
        );
        assert!(c.supports_family_extension(gen_core::FamilyExtensionKind::H3RefMods));
        assert_eq!(c.supported_steps, StepSupport::Exact(vec![6]));
        assert_eq!(c.max_count, 1);
        // Not H3 video's 1.03 MP / 2016 caps.
        assert!(c.max_size > crate::MAX_CANVAS_EDGE);
        assert_eq!(c.min_size, 1);
        assert!(candle_gen::gen_core::registry::model_descriptor_errors(&d).is_empty());
    }

    /// The H3-Image contract at the engine boundary: 2048² and odd sizes pass, steps other than
    /// six, guidance other than 1, a negative prompt and an empty prompt are refused.
    #[test]
    fn validate_enforces_the_h3_image_contract() {
        let d = image_descriptor();
        validate_image_request(&d, &request(2048, 2048)).unwrap();
        validate_image_request(&d, &request(0, 0)).unwrap();
        validate_image_request(&d, &request(1000, 1001)).unwrap();
        let mut r = request(2048, 2048);
        r.steps = Some(6);
        r.guidance = Some(1.0);
        validate_image_request(&d, &r).unwrap();
        r.steps = Some(8);
        assert!(validate_image_request(&d, &r).is_err());
        let mut r = request(2048, 2048);
        r.guidance = Some(4.0);
        assert!(validate_image_request(&d, &r).is_err());
        let mut r = request(2048, 2048);
        r.negative_prompt = Some("blurry".into());
        assert!(validate_image_request(&d, &r).is_err());
        let mut r = request(2048, 2048);
        r.prompt = "  ".into();
        assert!(validate_image_request(&d, &r).is_err());
        assert!(validate_image_request(&d, &request(0, 2048)).is_err());
        // SW-7106: euler / lcm by name or block; a bad LCM parameter, an unknown name and a
        // name that contradicts the block are refused.
        assert_eq!(
            d.capabilities.samplers,
            vec!["euler", "lcm", "euler_ancestral"]
        );
        // SW-7224: euler_ancestral by name, the advertised schedulers, and no other scheduler.
        assert_eq!(
            d.capabilities.schedulers,
            vec!["simple", "sgm_uniform", "beta", "normal", "beta_1_1"]
        );
        let mut r = request(2048, 2048);
        r.sampler = Some("euler_ancestral".into());
        for scheduler in ["simple", "sgm_uniform", "beta", "normal", "beta_1_1"] {
            r.scheduler = Some(scheduler.into());
            validate_image_request(&d, &r).unwrap();
        }
        r.scheduler = Some("karras".into());
        assert!(validate_image_request(&d, &r).is_err());
        let mut r = request(2048, 2048);
        r.sampler = Some("lcm".into());
        validate_image_request(&d, &r).unwrap();
        r.extensions.h3_mut().image_sampler = Some(contract::H3ImageSampler::Lcm {
            s_noise: 1.1,
            s_noise_end: 0.9,
            noise_clip_std: 2.0,
        });
        validate_image_request(&d, &r).unwrap();
        r.sampler = Some("euler".into());
        assert!(validate_image_request(&d, &r).is_err());
        r.sampler = None;
        r.extensions.h3_mut().image_sampler = Some(contract::H3ImageSampler::lcm(-1.0));
        assert!(validate_image_request(&d, &r).is_err());
        let mut r = request(2048, 2048);
        r.sampler = Some("dpmpp_2m".into());
        assert!(validate_image_request(&d, &r).is_err());
        let mut r = request(2048, 2048);
        r.conditioning.push(Conditioning::Reference {
            image: candle_gen::gen_core::Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            },
            strength: None,
        });
        assert!(validate_image_request(&d, &r).is_err());
    }

    /// A 2048² request generates on a 2048² canvas (128² latent); a 1024² request generates at
    /// 4 MP and is resized back.
    #[test]
    fn the_canvas_comes_from_the_h3_image_contract() {
        let (w, h) = MiniMaxH3Image::output_size(&request(0, 0));
        assert_eq!((w, h), (2048, 2048));
        let canvas = contract::generation_canvas(w, h, contract::MIN_GENERATION_AREA_DEFAULT);
        assert_eq!(latent_grid(canvas.0, canvas.1).unwrap(), (128, 128));
        let canvas = contract::generation_canvas(1024, 1024, contract::MIN_GENERATION_AREA_DEFAULT);
        assert_eq!(canvas, (2048, 2048));
    }

    /// An `Fp32` precision override is refused with a typed `Unsupported` on every entry point
    /// before any path is touched — the registry load, the generator's own loader and the memory
    /// contract — instead of loading and pricing the route's bf16 DiT as though it were honored.
    /// The `Bf16` sentinel passes the precision check (and then fails on the missing snapshot).
    #[test]
    fn an_fp32_precision_override_is_refused_not_ignored() {
        use candle_gen::gen_core::Error as GenError;
        let bf16 = LoadSpec::new(WeightsSource::Dir("/nonexistent-h3-image".into()));
        let mut fp32 = bf16.clone();
        fp32.precision = Precision::Fp32;
        assert!(refuse_precision_override(&bf16).is_ok());
        assert!(matches!(
            refuse_precision_override(&fp32),
            Err(GenError::Unsupported(m)) if m.contains("precision")
        ));
        assert!(matches!(load_image(&fp32), Err(GenError::Unsupported(_))));
        assert!(matches!(
            MiniMaxH3Image::load(&fp32),
            Err(CandleError::Unsupported(m)) if m.contains("precision")
        ));
        assert!(matches!(
            crate::image_memory_strategy::contract_for(&fp32),
            Err(GenError::Unsupported(m)) if m.contains("precision")
        ));
        assert!(!matches!(
            MiniMaxH3Image::load(&bf16),
            Err(CandleError::Unsupported(m)) if m.contains("precision")
        ));
    }

    /// Every slot the provider does not read is refused before any path is touched.
    #[test]
    fn unread_load_slots_are_refused() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-h3-image".into()));
        // NVFP4 is a different format from the published MLX-affine tiers.
        let mut q = spec.clone();
        q.quantize = Some(candle_gen::gen_core::Quant::Nvfp4);
        assert!(matches!(
            load_image(&q),
            Err(candle_gen::gen_core::Error::Unsupported(_))
        ));
        // SW-7096: adapters are a read slot now — an adapter spec over a missing snapshot fails
        // at the component check, not as an unsupported slot.
        let mut a = spec.clone();
        a.adapters.push(candle_gen::gen_core::AdapterSpec::new(
            "/x.safetensors".into(),
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        ));
        let e = load_image(&a).err().expect("missing snapshot");
        assert!(e.to_string().contains(IMAGE_DIT_PARTITION), "{e}");
        // SW-7095: a deferred load is a read slot too — over a missing snapshot it fails at the
        // component check, not as an unsupported slot.
        let mut d = spec.clone();
        d.load_shape = LoadShape::DeferredMaterialization;
        let e = load_image(&d).err().expect("missing snapshot");
        assert!(e.to_string().contains(IMAGE_DIT_PARTITION), "{e}");
        // A plain spec over a missing snapshot fails at the component check, naming the path.
        let e = load_image(&spec).err().expect("missing snapshot");
        assert!(e.to_string().contains(IMAGE_DIT_PARTITION), "{e}");
    }

    fn with_refs(n: usize, w: u32, h: u32) -> GenerationRequest {
        let mut r = request(1024, 1024);
        r.conditioning.push(Conditioning::MultiReference {
            images: (0..n)
                .map(|_| candle_gen::gen_core::Image {
                    width: w,
                    height: h,
                    pixels: vec![0; (w * h * 3) as usize],
                })
                .collect(),
        });
        r
    }

    /// A `[24, t, 4, 8]` RefMod whose values name their frame.
    fn refmod(t: usize, strength: f32, copies: u32) -> candle_gen::gen_core::Conditioning {
        use candle_gen::gen_core::refmod::{
            RefModEntryOptions, RefModLatentTensor, RefModSourceDtype,
        };
        let data = (0..24 * t * 32)
            .map(|i| (i / 32 % t) as f32 + (i % 7) as f32 * 0.125)
            .collect();
        candle_gen::gen_core::Conditioning::RefModLatent {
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
        use candle_gen::gen_core::refmod::{RefModComposition, RefModCurveEnvelope};
        let d = image_descriptor();
        let admit = |r: GenerationRequest| validate_image_request(&d, &r);
        let with = |refs: usize, refmods: Vec<candle_gen::gen_core::Conditioning>| {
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
        grids.extend(slots.refmod_grids());
        assert_eq!(grids, [(4, 4), (4, 8), (4, 8)]);
        let layout = ImageLayout::edit(&[1; 3], &grids, 4, 4, [1, 2, 2]).unwrap();
        assert_eq!(layout.num_reference_rows(), 4 + 8 + 8);
        // PAG's conditioning prefix: the text and every reference slot.
        assert_eq!(layout.num_conditioning_rows(), 3 + 20);
        assert_eq!(layout.seq_len(), 3 + 20 + 4);
        let mut classes = vec![0; 3];
        classes.extend([1; 20]);
        classes.extend([0; 4]);
        assert_eq!(layout.row_classes(), classes);
        let rows = layout.position_ids();
        // One rotary time slot each, then the target; a 4x8 frame spans its own normalized grid.
        for (row, t) in [(3, 3.0), (7, 4.0), (15, 5.0), (23, 6.0)] {
            assert_eq!(rows[row][0], t);
        }
        assert_eq!(rows[7][1..], rows[15][1..]);
        assert!((rows[7][2] - (1.0 - 8.0 / 32f64.sqrt()) / 2.0 * 32.0).abs() < 1e-12);
        // The stored latent reaches the rows unchanged, one slot per frame.
        let host = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let native = Tensor::full(0.5f32, (1, 24, 4, 4), &Device::Cpu).unwrap();
        let latents =
            SlotLatents::new(vec![native], &slots, &r.conditioning, &[0.0], &Device::Cpu).unwrap();
        assert!(latents.curve.is_none() && latents.clean.len() == 3);
        let candle_gen::gen_core::Conditioning::RefModLatent { latent, .. } = &r.conditioning[0]
        else {
            unreachable!()
        };
        for (frame, l) in latents.clean[1..].iter().enumerate() {
            assert_eq!(l.dims(), &[1, 24, 4, 8]);
            assert_eq!(host(l), latent.select_frames(&[frame]).unwrap().data());
        }
        // Noise indices continue the native references'.
        let fact = slots.execution_fact(&[7], &[0.0]);
        for slot in 0..3 {
            assert_eq!(
                fact["augmentation_seeds"][0][slot],
                candle_gen::gen_core::h3_image::reference_noise_seed(7, 1, slot)
            );
        }
    }

    /// SW-7368: a request's step curve reaches the render's own rows. The packed rows start with the
    /// clean reference rows, and each step mixes toward the rows of every slot's blur, native
    /// references too, under the same augmentation noise, by the mix the report lists. The other
    /// backend's test of this name checks the same request.
    #[test]
    fn a_request_s_step_curve_reaches_its_rows_with_the_same_noise() {
        use candle_gen::gen_core::refmod::{blur_latent, RefModComposition, RefModCurveEnvelope};
        let mut r = with_refs(1, 64, 64);
        r.conditioning.insert(0, refmod(2, 1.0, 1));
        let schedule =
            SigmaSchedule::h3_image(candle_gen::gen_core::h3_image::H3ImageScheduler::Published)
                .unwrap();
        let ramp: Vec<f32> = (0..24 * 16).map(|i| (i % 11) as f32 * 0.25).collect();
        let host = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let native = Tensor::from_slice(&ramp, (1, 24, 4, 4), &Device::Cpu).unwrap();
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
                &Device::Cpu,
            )
            .unwrap();
            (latents, fact)
        };
        let noise = Tensor::full(0.25f32, (1, 4, 96), &Device::Cpu).unwrap();
        let (latents, fact) = build(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT);
        let (packed, step_rows) = latents
            .pack(noise.clone(), 7, [1, 2, 2], &Device::Cpu)
            .unwrap();
        // Built from the stored latents here, not from what the render assembled.
        let rows = |blur: bool| {
            let mut stored = vec![(ramp.clone(), [4, 4])];
            let candle_gen::gen_core::Conditioning::RefModLatent { latent, .. } =
                &r.conditioning[0]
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
                let shape = [1, 24, h, w];
                slots.push(Tensor::from_vec(data, &shape, &Device::Cpu).unwrap());
                draws.push(reference_noise(7, 1, i, &shape, &Device::Cpu).unwrap());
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
                    Ok::<_, candle_gen::gen_core::Error>(c.clone())
                })
                .unwrap();
            assert_eq!(used.unwrap_or(1.0), want, "step {step}");
            remixed += usize::from(used.is_some());
        }
        assert!(remixed >= 4, "{remixed}");
        // A flat curve: the same packed rows and nothing to mix.
        let (flat, _) = build(RefModCurveEnvelope::FLAT);
        let (flat, none) = flat.pack(noise, 7, [1, 2, 2], &Device::Cpu).unwrap();
        assert!(none.is_none());
        assert_eq!(host(&flat), packed);
    }

    /// `edit` admits 1..=16 references of at least 32 px a side and refuses 17 or a 31 px one.
    #[test]
    fn edit_admits_one_to_sixteen_references_of_at_least_32_px() {
        let d = image_descriptor();
        validate_image_request(&d, &with_refs(1, 32, 32)).unwrap();
        validate_image_request(&d, &with_refs(16, 64, 40)).unwrap();
        let e = validate_image_request(&d, &with_refs(17, 64, 64))
            .unwrap_err()
            .to_string();
        assert!(e.contains("17"), "{e}");
        let e = validate_image_request(&d, &with_refs(2, 31, 64))
            .unwrap_err()
            .to_string();
        assert!(e.contains("32"), "{e}");
    }

    /// SW-7093: Q4 and Q8 are advertised, and the staged `transformer_diffusers` component -- not the
    /// snapshot root -- is the DiT a tier load reads.
    #[test]
    fn the_packed_tiers_are_advertised_and_staged_as_the_dit_component() {
        assert_eq!(
            image_descriptor().capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8]
        );
        let mut spec = LoadSpec::new(WeightsSource::Dir("/snap".into()));
        assert_eq!(
            resolve_dit_dir(Path::new("/snap"), &spec),
            Path::new("/snap/transformer_diffusers")
        );
        spec.components.insert(
            IMAGE_DIT_PARTITION.into(),
            WeightsSource::Dir("/tiers/q4/transformer_diffusers".into()),
        );
        assert_eq!(
            resolve_dit_dir(Path::new("/snap"), &spec),
            Path::new("/tiers/q4/transformer_diffusers")
        );
        // The staged key is accepted; any other component is still refused.
        let mut other = spec.clone();
        other
            .components
            .insert("transformer".into(), WeightsSource::Dir("/x".into()));
        assert!(load_image(&other).is_err());
    }

    /// Small real tensor/tokenizer fixture: exercise the production batch and loader on CPU.
    fn caption_fixture() -> (tempfile::TempDir, MiniMaxH3Image) {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        let te_dir = root.join(IMAGE_TEXT_ENCODER);
        let tok_dir = root.join("tokenizer");
        std::fs::create_dir_all(&te_dir).unwrap();
        std::fs::create_dir_all(&tok_dir).unwrap();
        std::fs::write(
            te_dir.join("config.json"),
            r#"{
            "hidden_size":8,"num_hidden_layers":50,"num_attention_heads":2,
            "num_key_value_heads":1,"head_dim":4,"intermediate_size":12,"vocab_size":16,
            "rope_scaling":{"mrope_section":[1,1,0],"mrope_interleaved":true}
        }"#,
        )
        .unwrap();
        std::fs::write(
            tok_dir.join("tokenizer.json"),
            r#"{
            "version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
            "post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"red":1,"blue":2},"unk_token":"[UNK]"}
        }"#,
        )
        .unwrap();
        std::fs::write(
            tok_dir.join("tokenizer_config.json"),
            r#"{"additional_special_tokens":["<d>"]}"#,
        )
        .unwrap();
        let mut weights = std::collections::HashMap::new();
        let mut add = |name: String, shape: &[usize]| {
            let values: Vec<f32> = (0..shape.iter().product())
                .map(|i| (i as f32 * 0.37 + 0.1).sin() * 0.02)
                .collect();
            weights.insert(name, Tensor::from_vec(values, shape, &Device::Cpu).unwrap());
        };
        let prefix = crate::text_encoder::LM_PREFIX;
        add(format!("{prefix}.embed_tokens.weight"), &[16, 8]);
        for i in 0..50 {
            let layer = format!("{prefix}.layers.{i}");
            for (name, shape) in [
                ("input_layernorm", vec![8]),
                ("post_attention_layernorm", vec![8]),
                ("self_attn.q_proj", vec![8, 8]),
                ("self_attn.k_proj", vec![4, 8]),
                ("self_attn.v_proj", vec![4, 8]),
                ("self_attn.o_proj", vec![8, 8]),
                ("self_attn.q_norm", vec![4]),
                ("self_attn.k_norm", vec![4]),
                ("mlp.gate_proj", vec![12, 8]),
                ("mlp.up_proj", vec![12, 8]),
                ("mlp.down_proj", vec![8, 12]),
            ] {
                add(format!("{layer}.{name}.weight"), &shape);
            }
        }
        candle_gen::candle_core::safetensors::save(&weights, te_dir.join("model.safetensors"))
            .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let model = MiniMaxH3Image {
            descriptor: image_descriptor(),
            root: root.clone(),
            dit_dir: root.join(IMAGE_DIT_PARTITION),
            text_encoder_dir: te_dir,
            device: Device::Cpu,
            contract: crate::image_memory_strategy::weights_free_contract(&spec).unwrap(),
            spec,
            load_shape: LoadShape::DeferredMaterialization,
            sources: Default::default(),
            warm: Default::default(),
            host_weights: candle_gen::loader::host_cache::HostWeightCache::new(0),
            memory_facts: None,
        };
        (tmp, model)
    }

    /// The whole warm set is tried before any reduced one, and a held DiT that serves the request
    /// is never planned as a load.
    #[test]
    fn the_whole_warm_set_is_planned_before_any_reduced_one() {
        let names = |prepared, conditioner, encoders| -> Vec<(&'static str, bool)> {
            warm_plans(prepared, conditioner, encoders)
                .iter()
                .map(|plan| (warm_mode_name(plan), plan.reference_encoders))
                .collect()
        };
        assert_eq!(
            names(false, false, false),
            [("DitFirst", false), ("ConditionerTransient", false)],
            "with neither held, the DiT never loads beside the conditioner"
        );
        assert_eq!(
            names(false, true, false),
            [
                ("Full", false),
                ("DitFirst", false),
                ("ConditionerTransient", false)
            ]
        );
        assert_eq!(
            names(false, true, true),
            [
                ("Full", true),
                ("DitFirst", true),
                ("Full", false),
                ("DitFirst", false),
                ("ConditionerTransient", false)
            ]
        );
        assert_eq!(
            names(true, true, true),
            [
                ("Full", true),
                ("Full", false),
                ("ConditionerTransient", false)
            ]
        );
        assert!(warm_plans(true, true, true)
            .iter()
            .all(|plan| plan.dit_prepared));
    }

    /// Another load of the caption fixture's sources, with `adapters` installed.
    fn another_load(
        model: &MiniMaxH3Image,
        adapters: Vec<gen_core::AdapterSpec>,
    ) -> MiniMaxH3Image {
        let mut spec = model.spec.clone();
        spec.adapters = adapters;
        MiniMaxH3Image {
            descriptor: image_descriptor(),
            sources: SourceStamps::of(&model.root, &model.dit_dir, &model.text_encoder_dir, &spec),
            root: model.root.clone(),
            dit_dir: model.dit_dir.clone(),
            text_encoder_dir: model.text_encoder_dir.clone(),
            device: Device::Cpu,
            contract: crate::image_memory_strategy::weights_free_contract(&spec).unwrap(),
            spec,
            load_shape: model.load_shape,
            warm: Default::default(),
            host_weights: candle_gen::loader::host_cache::HostWeightCache::new(0),
            memory_facts: None,
        }
    }

    /// A changed adapter stack keeps the conditioner and takes on the new load; a conditioner whose
    /// files changed, or an empty warm set, is an ordinary cold load that leaves the generator as it
    /// was.
    #[test]
    fn another_load_keeps_only_components_read_from_the_same_files() {
        let (tmp, fixture) = caption_fixture();
        let mut model = another_load(&fixture, Vec::new());
        let lora = tmp.path().join("style.safetensors");
        std::fs::write(&lora, b"lora").unwrap();
        let adapters = vec![gen_core::AdapterSpec::new(
            lora,
            0.8,
            gen_core::AdapterKind::Lora,
        )];

        let next = another_load(&model, adapters.clone());
        assert!(!model.adopt(next), "nothing warm carries over");
        assert!(model.spec.adapters.is_empty());

        let conditioner =
            crate::model::load_conditioner(&model.text_encoder_dir, &Device::Cpu).unwrap();
        model.warm.get_mut().unwrap().conditioner = Some(conditioner);
        let next = another_load(&model, adapters.clone());
        assert!(model.adopt(next));
        assert_eq!(model.spec.adapters, adapters);
        assert!(model.warm.get_mut().unwrap().conditioner.is_some());

        // The same paths, rewritten: the loaded conditioner is no longer what they hold.
        let config = model.text_encoder_dir.join("config.json");
        let mut rewritten = std::fs::read(&config).unwrap();
        rewritten.push(b'\n');
        std::fs::write(&config, rewritten).unwrap();
        let next = another_load(&model, Vec::new());
        assert!(
            !model.adopt(next),
            "its only component was read from other files"
        );
        assert_eq!(model.spec.adapters, adapters, "a refusal changes nothing");
        assert!(model.warm.get_mut().unwrap().conditioner.is_some());
    }

    /// A source that cannot be read matches nothing, itself included.
    #[test]
    fn an_unreadable_source_is_never_the_same_source() {
        let missing = directory_stamp(Path::new("/no/such/h3/component"));
        assert!(missing.is_none());
        assert!(!same_source(&missing, &missing));
        // No adapters is a readable, equal source.
        assert!(same_source(&file_stamps([]), &file_stamps([])));
    }

    /// A provider that holds nothing warm grants no reclaimable credit.
    #[test]
    fn an_empty_warm_set_retains_nothing() {
        let (_tmp, model) = caption_fixture();
        assert_eq!(model.retained_weight_bytes(), None);
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn training_captions_reuse_one_encoder_and_match_individual_conditioning() {
        let (_tmp, model) = caption_fixture();
        let items: Vec<_> = ["red", "blue red", "red"]
            .iter()
            .map(|caption| {
                candle_gen::gen_core::train::TrainingItem::captioned(
                    "unused.png".into(),
                    (*caption).into(),
                )
            })
            .collect();
        let mut noop = |_| {};
        let expected: Vec<_> = items
            .iter()
            .map(|item| {
                model
                    .encode_conditioning(&item.caption, &[], 0, &mut noop)
                    .unwrap()
            })
            .collect();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let mut progress = Vec::new();
        let req = crate::training::preview_request("", 0, (0, 0), &[], cancel.clone());
        let _scope =
            crate::StreamedRequestScope::enter(&req, model.load_shape, &model.device).unwrap();
        let actual = model
            .encode_training_captions(&items, &cancel, |current| {
                progress.push(current);
                if current == 1 {
                    // A second load would now fail. The prepared host stack must serve the rest.
                    std::fs::remove_file(model.text_encoder_dir.join("model.safetensors")).unwrap();
                    std::fs::remove_file(model.root.join("tokenizer/tokenizer.json")).unwrap();
                }
            })
            .unwrap();
        assert_eq!(progress, vec![1, 2, 3]);
        for ((context, tags, refs), (expected, expected_tags, _)) in actual.iter().zip(expected) {
            assert_eq!(
                context.to_vec3::<f32>().unwrap(),
                expected.to_vec3::<f32>().unwrap()
            );
            assert_eq!(*tags, expected_tags);
            assert!(refs.is_empty());
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED image_model::tests::training_captions_reuse_one_encoder_and_match_individual_conditioning");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_nag_request_encodes_both_prompts_as_separate_requests_would() {
        let (_tmp, model) = caption_fixture();
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let encode = |negative: Option<&str>, on_progress: &mut dyn FnMut(Progress)| {
            model.encode_conditioning_with(
                ConditioningModels::default(),
                Prompts {
                    positive: "red",
                    negative,
                },
                &[],
                0,
                &cancel,
                on_progress,
            )
        };
        let bits = |x: &Tensor| x.to_vec3::<f32>().unwrap();
        let ((plain, ..), none) = encode(None, &mut |_| {}).unwrap();
        assert!(none.is_none());
        let ((positive, tags, _), negative) = encode(Some("blue red"), &mut |_| {}).unwrap();
        let negative = negative.unwrap();
        let (alone, alone_tags, _) = model
            .encode_conditioning("blue red", &[], 0, &mut |_| {})
            .unwrap();
        assert_eq!((bits(&positive), tags), (bits(&plain), vec![1]));
        assert_eq!(
            (bits(&negative.context), negative.tags, negative.shared_rows),
            (bits(&alone), alone_tags, 0)
        );

        // A cancellation during the first prompt stops before the second.
        let mut finished = 0;
        let cancelled = encode(Some("blue red"), &mut |progress| {
            finished += usize::from(matches!(progress, Progress::PromptEncodingComplete));
            cancel.cancel();
        });
        assert!(matches!(cancelled, Err(CandleError::Canceled)));
        assert_eq!(finished, 1);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED image_model::tests::a_nag_request_encodes_both_prompts_as_separate_requests_would");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn training_caption_cancellation_stops_before_the_next_item() {
        let (_tmp, model) = caption_fixture();
        let items = vec![
            candle_gen::gen_core::train::TrainingItem::captioned(
                "unused.png".into(),
                "red".into()
            );
            2
        ];
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let mut progress = Vec::new();
        let result = model.encode_training_captions(&items, &cancel, |current| {
            progress.push(current);
            cancel.cancel();
        });
        assert!(matches!(result, Err(CandleError::Canceled)));
        assert_eq!(progress, vec![1]);
        // Pre-cancelled input must not load tokenizer or encoder assets.
        std::fs::remove_file(model.root.join("tokenizer/tokenizer_config.json")).unwrap();
        assert!(matches!(
            model.encode_training_captions(&items, &cancel, |_| {}),
            Err(CandleError::Canceled)
        ));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED image_model::tests::training_caption_cancellation_stops_before_the_next_item");
    }

    /// The edit reads its VAE patch size from the resolved DiT — a staged tier directory — so a
    /// snapshot root that holds only the VAE and tokenizer assets still edits, as it text-to-images.
    #[test]
    fn the_edit_patch_size_comes_from_the_staged_dit() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("root");
        std::fs::create_dir_all(&root).unwrap();
        let dit_dir = tmp.path().join("q4").join(IMAGE_DIT_PARTITION);
        std::fs::create_dir_all(&dit_dir).unwrap();
        std::fs::write(
            dit_dir.join("config.json"),
            r#"{
                "_class_name": "MiniMaxH3ImageTransformer2DModel",
                "num_attention_heads": 56, "attention_head_dim": 128, "hidden_size": 5376,
                "num_layers": 50, "num_refiner_layers": 2, "ffn_dim": 14336, "in_channels": 24,
                "patch_size": [1, 2, 2], "text_dim": 5120, "freq_dim": 256,
                "time_embed_hidden_dim": 5376, "time_embed_dim": 2688, "rope_freq_dim": 16,
                "rope_theta": 10000.0, "norm_eps": 1e-05, "qk_norm_eps": 1e-05,
                "final_norm_eps": 1e-05, "num_pdd_heads": 6
            }"#,
        )
        .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let image = MiniMaxH3Image {
            descriptor: image_descriptor(),
            root: root.clone(),
            dit_dir,
            text_encoder_dir: root.join(IMAGE_TEXT_ENCODER),
            device: Device::Cpu,
            contract: crate::image_memory_strategy::weights_free_contract(&spec).unwrap(),
            spec,
            load_shape: LoadShape::EagerMaterialization,
            memory_facts: None,
            sources: Default::default(),
            warm: Default::default(),
            host_weights: candle_gen::loader::host_cache::HostWeightCache::new(0),
        };
        assert_eq!(image.dit_config().unwrap().patch_size, [1, 2, 2]);
        // The root has no `transformer_diffusers/`: reading it there is what failed every edit.
        assert!(image_dit_config(&root).is_err());
    }

    /// The on-disk `quantization` marker is authoritative: a q4 DiT staged under a Q8 request is
    /// refused before any tensor is read, and the text encoder resolves to the staged H3 artifact.
    #[test]
    fn a_staged_tier_must_agree_with_the_request() {
        let tmp = tempfile::tempdir().unwrap();
        let comp = |dir: &Path, config: &str| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("config.json"), config).unwrap();
            std::fs::write(dir.join("m.safetensors"), b"").unwrap();
        };
        let root = tmp.path().join("root");
        comp(&root.join(IMAGE_VAE_COMPONENT), "{}");
        let dit = tmp.path().join("q4").join(IMAGE_DIT_PARTITION);
        comp(&dit, r#"{"quantization": {"bits": 4, "group_size": 64}}"#);
        let te = tmp.path().join("q4").join(IMAGE_TEXT_ENCODER);
        comp(&te, r#"{"quantization": {"bits": 4, "group_size": 64}}"#);
        let mut spec = LoadSpec::new(WeightsSource::Dir(root));
        spec.components
            .insert(IMAGE_DIT_PARTITION.into(), WeightsSource::Dir(dit));
        spec.components
            .insert(IMAGE_TEXT_ENCODER.into(), WeightsSource::Dir(te.clone()));
        assert_eq!(resolve_text_encoder_dir(Path::new("/unused"), &spec), te);
        spec.quantize = Some(Quant::Q8);
        let e = load_image(&spec).err().expect("q4 staged, q8 asked");
        assert!(e.to_string().contains("bits 4"), "{e}");
    }

    #[test]
    fn nag_capability_matches_shared_contract_and_refuses_pag_cfg_and_phases() {
        use candle_gen::gen_core::{NagConfig, NagExecutionReport, PagConfig};
        let d = image_descriptor();
        let capability = contract::minimax_h3_image_nag_capability();
        assert_eq!(d.capabilities.nag, Some(capability));
        let dit = crate::dit::MiniMaxH3DitConfig::image();
        let workspace = capability.workspace.unwrap();
        assert_eq!(
            [
                workspace.hidden_size,
                workspace.intermediate_size,
                workspace.text_embedding_width
            ],
            [
                dit.num_attention_heads * dit.attention_head_dim,
                dit.ffn_dim,
                dit.text_dim
            ]
            .map(|n| n as u32)
        );

        let guided = |mut req: GenerationRequest| {
            req.features.nag = Some(NagConfig {
                negative_prompt: "blur".into(),
                ..Default::default()
            });
            req
        };
        for guidance in [None, Some(contract::FIXED_GUIDANCE)] {
            for mut req in [guided(request(2048, 2048)), guided(with_refs(16, 64, 64))] {
                req.guidance = guidance;
                validate_image_request(&d, &req).unwrap();
                let nag = d.capabilities.resolve_nag(&req).unwrap().unwrap();
                assert_eq!(
                    nag.execution_report(contract::FIXED_STEPS),
                    NagExecutionReport {
                        phi: 4.0,
                        tau: 2.5,
                        alpha: 0.25,
                        active_steps: 6,
                    }
                );
            }
        }
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let mut off = guided(request(2048, 2048));
            let nag = off.features.nag.as_mut().unwrap();
            (nag.phi, nag.alpha) = (phi, alpha);
            validate_image_request(&d, &off).unwrap();
            assert!(d.capabilities.resolve_nag(&off).unwrap().is_none());
        }

        type Change = fn(&mut GenerationRequest);
        let refused: [(&str, Change); 5] = [
            ("CFG", |r| r.guidance = Some(4.0)),
            ("a CFG negative prompt", |r| {
                r.negative_prompt = Some("low quality".into())
            }),
            ("PAG", |r| {
                r.features.pag = Some(PagConfig {
                    scale: 1.2,
                    ..Default::default()
                })
            }),
            ("phases", |r| {
                r.features.phases = Some(vec![gen_core::GenerationPhase::default()])
            }),
            ("a blank NAG prompt", |r| {
                r.features.nag.as_mut().unwrap().negative_prompt = " ".into()
            }),
        ];
        for (what, change) in refused {
            let mut req = guided(request(2048, 2048));
            change(&mut req);
            assert!(validate_image_request(&d, &req).is_err(), "{what}");
        }
    }

    #[test]
    fn pag_capability_matches_shared_contract_and_preserves_no_cfg_contract() {
        use candle_gen::gen_core::{PagConfig, PagExecutionReport};

        let d = image_descriptor();
        assert!(!d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert_eq!(
            d.capabilities.pag,
            Some(contract::minimax_h3_image_pag_capability())
        );

        let mut t2i_pag = request(2048, 2048);
        t2i_pag.features.pag = Some(PagConfig {
            scale: 1.2,
            ..Default::default()
        });
        validate_image_request(&d, &t2i_pag).unwrap();
        let resolved = d
            .capabilities
            .resolve_pag(IMAGE_MODEL_ID, &t2i_pag)
            .unwrap()
            .expect("active PAG");
        assert_eq!(
            resolved.execution_report(contract::FIXED_STEPS),
            PagExecutionReport {
                layers: vec![25],
                active_steps: 4,
                total_steps: 6,
                scale: 1.2,
                adaptive_scale: 0.0,
                start: 0.0,
                stop: 0.66,
            }
        );

        let mut edit_16_pag = with_refs(16, 64, 64);
        edit_16_pag.features.pag = Some(PagConfig {
            scale: 2.0,
            layers: Some(vec![0, 25, 49]),
            start: Some(0.0),
            stop: Some(0.5),
            adaptive_scale: Some(0.25),
        });
        validate_image_request(&d, &edit_16_pag).unwrap();

        let mut zero_pag = request(2048, 2048);
        zero_pag.features.pag = Some(PagConfig {
            scale: 0.0,
            layers: Some(vec![25]),
            ..Default::default()
        });
        validate_image_request(&d, &zero_pag).unwrap();
        assert!(d
            .capabilities
            .resolve_pag(IMAGE_MODEL_ID, &zero_pag)
            .unwrap()
            .is_none());

        for bad in [
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    pag: Some(PagConfig {
                        scale: 0.0,
                        layers: Some(vec![50]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..request(2048, 2048)
            },
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    pag: Some(PagConfig {
                        scale: 1.2,
                        layers: Some(vec![50]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..request(2048, 2048)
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
            assert!(validate_image_request(&d, &bad).is_err(), "{bad:?}");
        }
    }
}
