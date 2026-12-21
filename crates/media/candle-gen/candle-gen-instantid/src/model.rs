//! InstantID provider (sc-5491, epic 5480) — identity-preserving SDXL T2I, the candle (Windows/CUDA)
//! sibling of `mlx-gen-instantid::model`. Composes the candle SDXL building blocks
//! ([`candle_gen_sdxl`]) + the native face stack ([`candle_gen_face`]) the earlier phases built, rather
//! than re-implementing them. One denoise step applies **both** identity paths driven by the reference
//! face (the vendored `StableDiffusionXLInstantIDPipeline`):
//! - the **face IP tokens** (ArcFace 512 → 16×2048 via the InstantID [`Resampler`]) injected into every
//!   UNet cross-attention at `ip_adapter_scale`;
//! - the **IdentityNet** (a stock SDXL ControlNet) on the 5-keypoint `draw_kps` control image, its
//!   cross-attention conditioned on the *same* face tokens, residuals added into the UNet.
//!
//! **Two candle-specific divergences from the mlx crate** (the design set in sc-5491 phases 2c–2e):
//!  1. **CFG is uncond-first** (`[negative, prompt]`), matching the candle txt2img + `denoise`
//!     convention — so the uncond face row is `Resampler(zeros)` stacked *first*. (mlx is positive-first.)
//!  2. **The face IP tokens live on the UNet** ([`UNet2DConditionModel::set_ip_context`]), set once per
//!     generation before the denoise loop — so the `generate*` methods take `&mut self`. mlx instead
//!     threads the tokens into `forward_with_ip_control` each step. Determinism is a seeded CPU `StdRng`
//!     (the launch-portable sc-3673 contract), seeded per request.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::diffusion_schedule::{SDXL_BETA_END, SDXL_BETA_START, SDXL_TRAIN_STEPS};
use candle_gen::gen_core::imageops::resize_lanczos_u8;
use candle_gen::gen_core::render::RenderPhaseIdentity;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::{
    schedule_sigmas, AlphaSchedule, DiscreteModelSampling, Scheduler, Solver,
};
use candle_gen::gen_core::{
    reject_unknown_components, require_component, AdapterSpec, ComponentLifetimes, DetectedFace,
    FaceEmbedder, Image, LoadSpec, MemoryGeometry, MemoryPhase, MemoryRunContext, MemoryRunHandle,
    MemoryStrategy, PhaseObserver, PidWeights, PreparedExecutionObserver, Progress, WeightsSource,
};
// Shared ancestral-step RNG salt (`seed + STEP_RNG_SALT`) — one home in `candle-gen` (sc-9043 / F-059).
// `LatentDecoder` is the decode seam the optional PiD student implements (epic 7840, sc-8373).
use candle_gen::{CandleError, LatentDecoder, Result, STEP_RNG_SALT};

use candle_gen_face::CandleFaceAnalysis;
use candle_gen_pid::{PidDecoder, PidEngine};
use candle_gen_sdxl::ip_adapter::{load_ip_kv_pairs, Resampler, ResamplerConfig};
use candle_gen_sdxl::weights::Weights;
use candle_gen_sdxl::{
    denoise_curated_nag, denoise_ip_multi_control_nag, load_instantid_unet,
    load_instantid_unet_with_adapters, load_sdxl_controlnet, load_sdxl_vae,
    preprocess_control_image, seeded_prior, seeded_sigma_prior, text_time_ids, ControlContext,
    ControlNet, Denoiser, EulerAncestralSampler, NagText, SdxlConditioner, SdxlVaeDecoder,
    UNet2DConditionModel, PID_BACKBONE,
};

use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::kps;
use crate::openpose::{self, BodyPoint, STICKWIDTH};
use crate::restore;

/// The InstantID compute dtype — fp16, matching the production SDXL path (the VAE is the f16-stable
/// `madebyollin/sdxl-vae-fp16-fix`; the face stack runs f32 inside [`candle_gen_face`]).
pub(crate) const DTYPE: DType = DType::F16;

/// ArcFace embedding width.
const EMBEDDING_DIM: usize = 512;
/// Number of face landmarks `draw_kps` indexes (`[left_eye, right_eye, nose, mouth_left, mouth_right]`).
const FACE_KP_COUNT: usize = 5;

/// Default `ip_adapter_scale` (the vendored pipeline's `set_ip_adapter_scale(0.8)`).
pub const DEFAULT_IP_SCALE: f32 = 0.8;

/// Shared composite conditioning module specification for InstantID (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until InstantID executes runtime
/// `low_res_start`.
pub fn instantid_module_spec() -> candle_gen::conditioning::ConditioningModuleSpec {
    candle_gen::conditioning::ConditioningModuleSpec::instantid(
        "instantid_composite",
        candle_gen::conditioning::BoundaryRebuildSupport::Supported,
    )
}

/// Grid-aligned InstantID IdentityNet keypoint hint carried inside
/// [`candle_gen::conditioning::BackendRefBundle`].
#[derive(Clone, Debug)]
pub struct InstantIdKeypointHint {
    /// 5 face landmarks in pixel coordinates of the active [`PhaseGeometry`](candle_gen::conditioning::PhaseGeometry).
    pub kps: Vec<(f32, f32)>,
    /// Rendered `draw_kps` RGB control image at the active phase geometry.
    pub image: Image,
}

/// Assemble a composite InstantID [`candle_gen::conditioning::BackendRefBundle`] holding the
/// geometry-free face IP tokens alongside the grid-aligned 5-keypoint IdentityNet hint.
pub fn build_instantid_ref_bundle<F>(
    face_ip: F,
    kps: Vec<(f32, f32)>,
    geometry: candle_gen::conditioning::PhaseGeometry,
) -> Result<candle_gen::conditioning::BackendRefBundle<InstantIdKeypointHint, F>> {
    geometry
        .validate()
        .map_err(|e| CandleError::from(candle_gen::gen_core::Error::from(e)))?;
    validate_kps(&kps)?;
    let image = kps::draw_kps(geometry.width, geometry.height, &kps)?;
    let mut bundle = candle_gen::conditioning::BackendRefBundle::new();
    bundle.inner_mut().push_instantid_composite(
        "instantid.face_ip",
        face_ip,
        "instantid.identitynet_kps",
        geometry,
        candle_gen::conditioning::BoundaryRebuildSupport::Supported,
        InstantIdKeypointHint { kps, image },
    );
    Ok(bundle)
}

/// Transition a composite InstantID [`candle_gen::conditioning::BackendRefBundle`] across a phase
/// geometry boundary: carries the face IP tokens untouched (`GeometryFree`) while rescaling the 5
/// landmarks and re-rendering the IdentityNet control map via [`kps::draw_kps`] (`GridAligned`).
pub fn transition_instantid_ref_bundle<F>(
    bundle: candle_gen::conditioning::BackendRefBundle<InstantIdKeypointHint, F>,
    from: candle_gen::conditioning::PhaseGeometry,
    to: candle_gen::conditioning::PhaseGeometry,
) -> Result<(
    candle_gen::conditioning::BackendRefBundle<InstantIdKeypointHint, F>,
    candle_gen::conditioning::BoundaryTransitionPlan,
)> {
    bundle.execute_boundary_transition(from, to, |entry, target| {
        let sx = target.width as f32 / entry.geometry.width as f32;
        let sy = target.height as f32 / entry.geometry.height as f32;
        let scaled_kps: Vec<(f32, f32)> = entry
            .data
            .kps
            .iter()
            .map(|&(x, y)| (x * sx, y * sy))
            .collect();
        let image = kps::draw_kps(target.width, target.height, &scaled_kps)?;
        Ok(InstantIdKeypointHint {
            kps: scaled_kps,
            image,
        })
    })
}
/// Default IdentityNet `controlnet_conditioning_scale` (the vendored default 0.8).
pub const DEFAULT_CONTROLNET_SCALE: f32 = 0.8;
/// Default OpenPose `controlnet_conditioning_scale` in pose mode (the worker's `openPoseScale` 0.7).
pub const DEFAULT_OPENPOSE_SCALE: f32 = 0.7;
/// The no-face-visible OpenPose scale floor (`instantid_adapter.py:425` `max(openPoseScale, 0.85)`).
const NO_FACE_OPENPOSE_FLOOR: f32 = 0.85;
/// Default face-restoration prompt (sc-3380), **gender-neutral by design** (the worker's hardcoded
/// "the woman's face" is a latent bug; the native port neutralizes it). Callers may override.
pub const FACE_RESTORE_PROMPT: &str =
    "close-up portrait of the face, soft natural light, photorealistic, sharp focus";
/// The face-restore crop padding factor (`instantid_adapter.py:483` `* 1.9`).
const FACE_RESTORE_CROP_PAD: f32 = 1.9;

/// Reject a caller-supplied `kps` slice shorter than [`FACE_KP_COUNT`] with a typed error (without it,
/// `kps::draw_kps` would panic on a truncated landmark list — F-079).
fn validate_kps(kps: &[(f32, f32)]) -> Result<()> {
    if kps.len() < FACE_KP_COUNT {
        return Err(CandleError::Msg(format!(
            "instantid: need {FACE_KP_COUNT} face keypoints, got {}",
            kps.len()
        )));
    }
    Ok(())
}

/// Reject `steps == 0` with a typed error instead of running zero denoise iterations and VAE-decoding
/// the pure scaled prior noise (sc-9016, F-032). Mirrors the registered `SdxlGenerator::validate` steps
/// floor; the worker-driven InstantID path has no gen-core capability floor upstream of it. The default
/// entries (`generate`, `generate_angle`, `generate_with_kps`) funnel through `generate_with`; the
/// worker-driven pose path (`generate_pose`, `generate_pose_with`, sc-3117) bypasses `generate_with` and
/// runs its own `run_identity_denoise`, so it calls `check_steps` directly. Both `run_identity_denoise`
/// callers are guarded.
fn check_steps(steps: usize) -> Result<()> {
    if steps == 0 {
        return Err(CandleError::Msg(
            "instantid: steps must be >= 1 (an explicit 0 renders undenoised noise)".into(),
        ));
    }
    Ok(())
}

/// Reject a non-512-d ArcFace embedding with a typed error.
fn check_embedding(embedding: &[f32]) -> Result<()> {
    if embedding.len() != EMBEDDING_DIM {
        return Err(CandleError::Msg(format!(
            "instantid: ArcFace embedding must be {EMBEDDING_DIM}-d, got {}",
            embedding.len()
        )));
    }
    Ok(())
}

/// The InstantID model id, woven into the component-gate error messages. There is no registered
/// [`gen_core::ModelDescriptor`](candle_gen::gen_core::ModelDescriptor) for InstantID — it is a bespoke
/// utility crate (`candle_gen_catalog::BESPOKE_UTILITY_CRATES`) driven directly through
/// [`InstantId::load`] + the `generate*` entry points, not a registry `Generator` — so
/// [`REQUIRED_COMPONENTS`] is its component *advertisement* (the bespoke-crate analogue of a
/// descriptor's `required_components`).
pub const MODEL_ID: &str = "instantid";

/// The `tokenizer_clip_l` component id — the CLIP-L tokenizer InstantID's reused
/// [`candle_gen_sdxl::SdxlConditioner`] needs.
pub const COMPONENT_TOKENIZER_CLIP_L: &str = "tokenizer_clip_l";
/// The `tokenizer_clip_bigg` component id — the CLIP-bigG tokenizer.
pub const COMPONENT_TOKENIZER_CLIP_BIGG: &str = "tokenizer_clip_bigg";
/// The `vae_fp16_fix` component id — the fp16-stable VAE (`madebyollin/sdxl-vae-fp16-fix`).
pub const COMPONENT_VAE_FP16_FIX: &str = "vae_fp16_fix";

/// InstantID's **required, caller-staged** SDXL components (epic 13657, sc-13739), in advertised order
/// — the two model-agnostic CLIP tokenizers + the fp16-stable VAE, the **verbatim** ids the registered
/// SDXL generator advertises (`candle_gen_sdxl::descriptor().required_components`). InstantID reuses
/// `candle-gen-sdxl`'s shared conditioner/VAE, which never self-fetch these; the consumer stages each on
/// [`gen_core::LoadSpec::components`](candle_gen::gen_core::LoadSpec::components) (via `with_component`)
/// and [`SdxlComponents::from_spec`] gates them at load. This const is the single source of truth
/// SceneWorks reads to provision them descriptor-driven — the bespoke-crate analogue of
/// [`gen_core::ModelDescriptor::required_components`](candle_gen::gen_core::ModelDescriptor::required_components).
pub const REQUIRED_COMPONENTS: &[&str] = &[
    COMPONENT_TOKENIZER_CLIP_L,
    COMPONENT_TOKENIZER_CLIP_BIGG,
    COMPONENT_VAE_FP16_FIX,
];

/// A report-only identity for the bespoke InstantID route. This does not register InstantID as a
/// generic generator; its direct entry points still own loading and execution.
fn report_descriptor() -> candle_gen::gen_core::ModelDescriptor {
    let mut descriptor = candle_gen_sdxl::descriptor();
    descriptor.id = MODEL_ID;
    descriptor.family = "instantid";
    descriptor.required_components = REQUIRED_COMPONENTS;
    descriptor
}

fn record_loaded_unet_compute(device: &Device) {
    // Both the initial load and resident reload construct the UNet on this device at DTYPE.
    candle_gen::execution::runtime(device, DTYPE);
}

fn capture_instantid_action(
    cancel: &CancelFlag,
    action: &'static str,
    selected_adapters: usize,
    on_progress: &mut dyn FnMut(Progress),
    run: impl FnOnce(&mut dyn FnMut(Progress)) -> Result<Image>,
) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
    let descriptor = report_descriptor();
    let mut report_progress = |event| candle_gen::execution::outside_attempt(|| on_progress(event));
    candle_gen::execution::capture_direct(&descriptor, cancel, || {
        candle_gen::execution::policy("direct_route", action.into());
        candle_gen::execution::unobserved_adapters(selected_adapters, "instantid/loaded_sdxl_unet");
        let image = run(&mut report_progress).map_err(candle_gen::gen_core::Error::from)?;
        Ok(candle_gen::gen_core::GenerationOutput::Images(vec![image]))
    })
}

/// The three SDXL component sources InstantID needs (the CLIP tokenizers + the fp16-fix VAE), resolved
/// **and validated** from a [`gen_core::LoadSpec`](candle_gen::gen_core::LoadSpec) at load via
/// [`SdxlComponents::from_spec`]. Fields are private: `from_spec` is the ONLY constructor, so an
/// [`InstantIdPaths`] can never carry an unvalidated (or self-fetched) component set. Each is the raw
/// [`WeightsSource`] the caller staged; the concrete weight file is resolved by the shared
/// `candle_gen_sdxl` loaders ([`candle_gen_sdxl::SdxlConditioner::load`] /
/// [`candle_gen_sdxl::load_sdxl_vae`]) at the point of use, so a `Dir` or a direct `File` both work.
#[derive(Clone, Debug)]
pub struct SdxlComponents {
    tokenizer_clip_l: WeightsSource,
    tokenizer_clip_bigg: WeightsSource,
    vae_fp16_fix: WeightsSource,
}

impl SdxlComponents {
    /// The resolved fp16-fix VAE source. Read by [`crate::memory_strategy::asset_facts`], which
    /// lives outside this module and so cannot reach the private field.
    pub fn vae_fp16_fix(&self) -> &WeightsSource {
        &self.vae_fp16_fix
    }

    /// Fixture constructor for the sibling test modules, which cannot reach the private fields.
    #[cfg(test)]
    pub(crate) fn for_test(
        tokenizer_clip_l: WeightsSource,
        tokenizer_clip_bigg: WeightsSource,
        vae_fp16_fix: WeightsSource,
    ) -> Self {
        Self {
            tokenizer_clip_l,
            tokenizer_clip_bigg,
            vae_fp16_fix,
        }
    }
}

impl SdxlComponents {
    /// Resolve + validate the three SDXL components from a [`LoadSpec`] at load time (epic 13657,
    /// sc-13739) — the same gate `candle_gen_sdxl::load` runs, via the shared gen-core validators.
    /// Rejects any component key InstantID does not declare ([`reject_unknown_components`], typed
    /// `Unsupported`), then requires each of the three ([`require_component`]), producing a
    /// caller-actionable load-time error naming the model, the missing id, and the `with_component`
    /// builder — never a mid-render fetch. Weights-free: it reads the component *keys*, not the staged
    /// paths.
    pub fn from_spec(spec: &LoadSpec) -> candle_gen::gen_core::Result<Self> {
        reject_unknown_components(spec, REQUIRED_COMPONENTS, MODEL_ID)?;
        let tokenizer_clip_l = require_component(
            spec,
            COMPONENT_TOKENIZER_CLIP_L,
            MODEL_ID,
            "CLIP-L tokenizer",
        )?
        .clone();
        let tokenizer_clip_bigg = require_component(
            spec,
            COMPONENT_TOKENIZER_CLIP_BIGG,
            MODEL_ID,
            "CLIP-bigG tokenizer",
        )?
        .clone();
        let vae_fp16_fix =
            require_component(spec, COMPONENT_VAE_FP16_FIX, MODEL_ID, "fp16-fix VAE")?.clone();
        Ok(Self {
            tokenizer_clip_l,
            tokenizer_clip_bigg,
            vae_fp16_fix,
        })
    }
}

/// Paths to the InstantID checkpoints.
#[derive(Clone)]
pub struct InstantIdPaths {
    /// SDXL base snapshot dir (`unet/`, `text_encoder{,_2}/`, …).
    pub sdxl_base: PathBuf,
    /// IdentityNet `ControlNetModel` — a dir (`diffusion_pytorch_model(.fp16).safetensors`) or a file.
    pub identitynet: WeightsSource,
    /// Converted `ip-adapter.safetensors` (`image_proj.*` Resampler + `ip_adapter.*` K/V pairs).
    pub ip_adapter: PathBuf,
    /// User LoRA/LoKr style/character adapters to merge onto the SDXL UNet at load (sc-6038).
    /// InstantID runs on a stock SDXL (RealVisXL) UNet, so SDXL-family LoRAs apply on top of the
    /// IdentityNet + face IP-Adapter. Empty (the common case) is a no-op. Distinct from
    /// [`ip_adapter`](Self::ip_adapter), which is the InstantID identity IP-Adapter.
    pub adapters: Vec<AdapterSpec>,
    /// The three passed-in SDXL components (epic 13657, sc-13739) — the CLIP tokenizers + the fp16-fix
    /// VAE InstantID reuses via [`candle_gen_sdxl`]. Built (and gated) with [`SdxlComponents::from_spec`]
    /// from a caller-staged [`LoadSpec::components`](candle_gen::gen_core::LoadSpec::components), so a
    /// missing or unknown component is a load-time contract error — never a mid-render self-fetch.
    pub sdxl: SdxlComponents,
    /// The OpenPose SDXL ControlNet (`xinsir/controlnet-openpose-sdxl-1.0`) pose mode holds resident
    /// alongside IdentityNet, or `None` for the identity/angle routes that never load it.
    ///
    /// This lives on the priced composition rather than only on the builder because
    /// [`InstantId::with_openpose`] loads a **whole second SDXL ControlNet** — a network the memory
    /// contract has to charge in `overlay_bytes` (epic SC-22657, E1). Setting it here prices it at
    /// [`InstantId::load_with_memory_context`]; calling `with_openpose` afterwards re-seals the
    /// contract onto the same composition.
    pub openpose: Option<WeightsSource>,
    /// Dir holding the [`candle_gen_face`] SCRFD + ArcFace stack (`candle_gen_face::load_on`), or
    /// `None` when the caller supplies its own face embedding.
    ///
    /// Priced for the same reason as [`openpose`](Self::openpose): the stack is resident for the
    /// whole request and loads at **f32**, so leaving it off the composition under-declared it
    /// entirely.
    pub face_dir: Option<PathBuf>,
}

/// One InstantID generation request.
#[derive(Clone)]
pub struct InstantIdRequest {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    /// Classifier-free guidance scale (the vendored default 5.0).
    pub guidance: f32,
    pub ip_adapter_scale: f32,
    pub controlnet_scale: f32,
    /// OpenPose `controlnet_conditioning_scale` — used only by [`InstantId::generate_pose`].
    pub openpose_scale: f32,
    /// Curated unified-sampler selection (epic 7114, sc-7297). `None` (or `euler_ancestral`) keeps
    /// InstantID's bespoke ancestral default byte-exact (N1); a curated [`Solver`] name routes the
    /// dual-conditioning denoise through [`candle_gen_sdxl::denoise_curated`] over the SDXL [`DiscreteModelSampling`].
    pub sampler: Option<String>,
    /// Curated σ-schedule selection (epic 7114). `None` ⇒ the discrete default; a [`Scheduler`] name
    /// re-shapes σ over the schedule. A non-default scheduler alone also engages the curated path.
    pub scheduler: Option<String>,
    pub seed: u64,
    /// Opt into the PiD super-resolving decoder (epic 7840, sc-8373) for this generation: when `true`
    /// **and** the model was loaded with [`with_pid`](InstantId::with_pid), the final latent is decoded
    /// by the `sdxl` PiD student (4× SR → 2K/4K) instead of the native VAE. `false` (the default) keeps
    /// the byte-exact VAE decode. The face-restore re-render always stays on the VAE regardless (its
    /// paste-back assumes a native-resolution crop) — see [`restore_face`](InstantId::restore_face).
    pub use_pid: bool,
    /// Cooperative cancellation, checked before each denoise step + between phases (the engine
    /// contract every provider honors). `Clone` shares the flag so the caller keeps a cancel handle.
    pub cancel: CancelFlag,
    /// Normalized Attention Guidance on the UNet's text cross-attention (`None` = off). Resolved by
    /// the route from the request; NAG replaces classifier-free guidance, so `guidance` must be 1.0.
    /// The face IP tokens and the ControlNets stay unguided.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
}

impl Default for InstantIdRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: String::new(),
            width: 1024,
            height: 1024,
            steps: 30,
            guidance: 5.0,
            ip_adapter_scale: DEFAULT_IP_SCALE,
            controlnet_scale: DEFAULT_CONTROLNET_SCALE,
            openpose_scale: DEFAULT_OPENPOSE_SCALE,
            sampler: None,
            scheduler: None,
            seed: 0,
            use_pid: false,
            cancel: CancelFlag::default(),
            nag: None,
        }
    }
}

/// Loaded InstantID model: the SDXL backbone (the vendored UNet with the face IP K/V pairs installed +
/// the `add_embedding` head) + the dual-CLIP conditioner + the IdentityNet + the face Resampler + the
/// f16 VAE + the ancestral sampler, plus optional OpenPose CN (pose mode) and face-analysis stack.
pub struct InstantId {
    conditioner: Option<SdxlConditioner>,
    unet: Option<UNet2DConditionModel>,
    identitynet: Option<ControlNet>,
    /// The OpenPose ControlNet for pose mode (sc-3117), attached via [`with_openpose`](Self::with_openpose).
    openpose: Option<ControlNet>,
    resampler: Option<Resampler>,
    vae: Option<SdxlVaeDecoder>,
    sampler: EulerAncestralSampler,
    /// SDXL ε-prediction α-cumprod schedule (`scaled_linear`), built once at load — the
    /// [`DiscreteModelSampling`] source for the curated unified-sampler path (epic 7114, sc-7297).
    alpha_schedule: AlphaSchedule,
    face: Option<CandleFaceAnalysis>,
    reference_face_cache: kps::ReferenceFaceCache<DetectedFace>,
    /// Optional PiD super-resolving decoder (epic 7840, sc-8373), attached via [`with_pid`](Self::with_pid).
    /// `Some` ⇒ a `req.use_pid` generation decodes the final SDXL latent through the `sdxl` PiD student
    /// (4× SR) instead of the native VAE. InstantID composes the SDXL VAE, so it loads the SAME `sdxl`
    /// checkpoint ([`PID_BACKBONE`]) as the registered SDXL provider — there is no InstantID-specific PiD.
    pid: Option<PidEngine>,
    device: Device,
    reload: InstantIdReload,
    staged_residency: bool,
    memory_contract: Option<candle_gen::gen_core::MemoryProviderContract>,
    memory_identity: Option<(
        crate::memory_strategy::InstantIdMemoryIdentity,
        candle_gen::gen_core::MemoryNumericTier,
    )>,
    active_memory_observer: RefCell<Option<Rc<SharedMemoryObserver>>>,
    active_decode_tiling: Option<candle_gen::gen_core::tiling::TilingConfig>,
    active_attention_memory: Option<candle_gen::gen_core::GenerationMemory>,
    active_stream_window: Option<usize>,
}

struct SharedMemoryObserver {
    inner: RefCell<Box<dyn PhaseObserver>>,
    geometry: MemoryGeometry,
    active: Cell<bool>,
    phase: Cell<Option<MemoryPhase>>,
}

fn drop_resident_component<T>(slot: &mut Option<T>) {
    drop(slot.take());
}

fn reload_resident_component<T, E>(
    slot: &mut Option<T>,
    load: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<(), E> {
    if slot.is_none() {
        *slot = Some(load()?);
    }
    Ok(())
}

fn transition_shared_memory_observer(
    active_observer: &RefCell<Option<Rc<SharedMemoryObserver>>>,
    next: Option<MemoryPhase>,
) -> Result<()> {
    let Some(shared) = active_observer.borrow().as_ref().cloned() else {
        return Ok(());
    };
    if !shared.active.get() || shared.phase.get() == next {
        return Ok(());
    }
    let current = shared.phase.get();
    let mut observer = shared.inner.borrow_mut();
    if let Some(phase) = current {
        observer.on_leave_phase(phase)?;
    }
    if let Some(phase) = next {
        let identity = RenderPhaseIdentity {
            pass: 0,
            phase: 0,
            geometry: shared.geometry,
        };
        observer.on_enter_phase(phase, &identity)?;
    }
    drop(observer);
    shared.phase.set(next);
    Ok(())
}

#[derive(Clone)]
struct InstantIdReload {
    /// The priced composition. The OpenPose ControlNet and the face-stack dir live HERE rather than
    /// beside it: they used to be reload-only fields, which meant a staged reload re-materialized
    /// two networks the memory contract had never been shown (epic SC-22657, E1).
    paths: InstantIdPaths,
    tier: Option<candle_gen::gen_core::MemoryNumericTier>,
    pid: Option<PidWeights>,
}

impl InstantIdReload {
    fn new(paths: &InstantIdPaths) -> Self {
        Self {
            paths: paths.clone(),
            tier: None,
            pid: None,
        }
    }
}

/// The published quantized backbone uses Candle's packed SDXL loaders. IdentityNet and
/// OpenPose start from upstream dense artifacts and use the shared ControlNet projection fold,
/// matching the MLX route's load-time overlay quantization without a dense GPU staging copy.
fn load_controlnet_for_tier(
    source: &WeightsSource,
    device: &Device,
    tier: candle_gen::gen_core::MemoryNumericTier,
) -> Result<ControlNet> {
    if let Some(quant) = tier.quant {
        let mut controlnet = load_sdxl_controlnet(source, &Device::Cpu, DTYPE)?;
        controlnet.quantize_onto(quant, device)?;
        Ok(controlnet)
    } else {
        load_sdxl_controlnet(source, device, DTYPE)
    }
}

impl InstantId {
    /// The request-wide CLIP window count the resident conditioner encodes `prompt` and `negative`
    /// at (tokenizers only), for the NAG price (SW-7522); `None` while the conditioner is released
    /// between staged phases.
    pub(crate) fn common_window_count(
        &self,
        prompt: &str,
        negative: &str,
    ) -> Option<Result<usize>> {
        self.conditioner
            .as_ref()
            .map(|conditioner| conditioner.common_window_count(prompt, negative))
    }

    fn transition_memory_phase(&self, next: Option<MemoryPhase>) -> Result<()> {
        transition_shared_memory_observer(&self.active_memory_observer, next)
    }

    fn require<'a, T>(value: &'a Option<T>, component: &str) -> Result<&'a T> {
        value.as_ref().ok_or_else(|| {
            CandleError::Msg(format!(
                "instantid: {component} is not resident in the active memory phase"
            ))
        })
    }

    fn load_conditioning_components(&mut self) -> Result<()> {
        if self.conditioner.is_some() {
            return Ok(());
        }
        let paths = &self.reload.paths;
        let root = paths.sdxl_base.as_path();
        let conditioner = SdxlConditioner::load(
            root,
            &self.device,
            DTYPE,
            &paths.sdxl.tokenizer_clip_l,
            &paths.sdxl.tokenizer_clip_bigg,
        )?;
        let ipa = Weights::from_file(&paths.ip_adapter, &self.device, DTYPE).map_err(|e| {
            CandleError::Msg(format!(
                "instantid: load ip-adapter {:?} (run tools/convert_instantid.py): {e}",
                paths.ip_adapter
            ))
        })?;
        let resampler =
            Resampler::from_weights(&ipa, "image_proj", &ResamplerConfig::instantid_face())?;
        let face = match &self.reload.paths.face_dir {
            Some(dir) => Some(candle_gen_face::load_on(dir, &self.device)?),
            None => None,
        };
        self.conditioner = Some(conditioner);
        self.resampler = Some(resampler);
        self.face = face;
        Ok(())
    }

    fn load_denoise_components(&mut self) -> Result<()> {
        if self.unet.is_some() {
            return Ok(());
        }
        let tier = match self.reload.tier {
            Some(tier) => tier,
            None => crate::memory_strategy::resolved_backbone_tier(&self.reload.paths.sdxl_base)
                .map_err(CandleError::from)?,
        };
        self.reload.tier = Some(tier);
        let paths = &self.reload.paths;
        let root = paths.sdxl_base.as_path();
        let mut unet = if let Some(window_size) = self.active_stream_window {
            if !paths.adapters.is_empty() {
                return Err(CandleError::Msg(
                    "instantid: transformer block streaming does not support runtime adapters"
                        .into(),
                ));
            }
            candle_gen_sdxl::loaders::load_instantid_unet_streamed(
                root,
                &self.device,
                DTYPE,
                window_size,
            )?
        } else if paths.adapters.is_empty() {
            load_instantid_unet(root, &self.device, DTYPE)?
        } else {
            load_instantid_unet_with_adapters(root, &self.device, DTYPE, &paths.adapters)?
        };
        let identitynet = load_controlnet_for_tier(&paths.identitynet, &self.device, tier)?;
        let ipa = Weights::from_file(&paths.ip_adapter, &self.device, DTYPE).map_err(|e| {
            CandleError::Msg(format!(
                "instantid: load ip-adapter {:?} (run tools/convert_instantid.py): {e}",
                paths.ip_adapter
            ))
        })?;
        unet.install_ip_adapter(load_ip_kv_pairs(&ipa)?)?;
        let openpose = match &self.reload.paths.openpose {
            Some(source) => Some(load_controlnet_for_tier(source, &self.device, tier)?),
            None => None,
        };
        self.unet = Some(unet);
        self.identitynet = Some(identitynet);
        self.openpose = openpose;
        Ok(())
    }

    fn load_decode_components(&mut self, use_pid: bool) -> Result<()> {
        let vae_source = self.reload.paths.sdxl.vae_fp16_fix.clone();
        let device = self.device.clone();
        reload_resident_component(&mut self.vae, || load_sdxl_vae(&vae_source, &device, DTYPE))?;
        if use_pid && self.pid.is_none() {
            let pid = self.reload.pid.as_ref().ok_or_else(|| {
                CandleError::Msg(
                    "instantid: use_pid was requested but no PiD decoder is configured (call with_pid)"
                        .into(),
                )
            })?;
            self.pid = Some(PidEngine::from_spec(pid, PID_BACKBONE, &self.device)?);
        }
        Ok(())
    }

    fn synchronize_phase(&self) -> Result<()> {
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )
    }

    fn release_conditioning_components(&mut self) -> Result<()> {
        if self.staged_residency {
            self.synchronize_phase()?;
            drop_resident_component(&mut self.conditioner);
            drop_resident_component(&mut self.resampler);
            drop_resident_component(&mut self.face);
        }
        Ok(())
    }

    fn release_denoise_components(&mut self) -> Result<()> {
        if self.staged_residency {
            self.synchronize_phase()?;
            drop_resident_component(&mut self.unet);
            drop_resident_component(&mut self.identitynet);
            drop_resident_component(&mut self.openpose);
        }
        Ok(())
    }

    fn release_decode_components(&mut self) -> Result<()> {
        if self.staged_residency {
            self.synchronize_phase()?;
            drop_resident_component(&mut self.vae);
            drop_resident_component(&mut self.pid);
        }
        self.transition_memory_phase(None)
    }

    fn release_all_staged_components(&mut self) -> Result<()> {
        self.release_conditioning_components()?;
        self.release_denoise_components()?;
        self.release_decode_components()
    }

    fn prepare_conditioning_phase(&mut self) -> Result<()> {
        self.transition_memory_phase(Some(MemoryPhase::Conditioning))?;
        if self.staged_residency {
            self.release_denoise_components()?;
            self.release_decode_components()?;
        }
        self.load_conditioning_components()
    }

    fn finish_conditioning_phase(&mut self) -> Result<()> {
        if self.staged_residency {
            self.release_conditioning_components()?;
            self.load_denoise_components()?;
        }
        self.transition_memory_phase(Some(MemoryPhase::Denoise))?;
        Ok(())
    }

    fn finish_denoise_phase(&mut self, use_pid: bool) -> Result<()> {
        if self.staged_residency {
            self.release_denoise_components()?;
            self.load_decode_components(use_pid)?;
        }
        self.transition_memory_phase(Some(MemoryPhase::Decode))?;
        Ok(())
    }

    /// Load the SDXL backbone + dual-CLIP conditioner + IdentityNet + face Resampler, installing the
    /// decoupled-cross-attn K/V pairs into the UNet. The face-analysis stack attaches separately via
    /// [`with_face`](Self::with_face).
    ///
    /// The three passed-in SDXL components ([`InstantIdPaths::sdxl`]) were resolved + validated at
    /// [`SdxlComponents::from_spec`] when the caller assembled `paths` — a missing or unknown component
    /// is a load-time contract error there (epic 13657, sc-13739), so this reads them verbatim and never
    /// self-fetches the tokenizers or VAE.
    pub fn load(paths: &InstantIdPaths) -> Result<Self> {
        let tier = crate::memory_strategy::resolved_backbone_tier(&paths.sdxl_base)
            .map_err(CandleError::from)?;
        Self::load_resolved(paths, tier)
    }

    fn load_resolved(
        paths: &InstantIdPaths,
        tier: candle_gen::gen_core::MemoryNumericTier,
    ) -> Result<Self> {
        let device = candle_gen::default_device()?;
        let root = paths.sdxl_base.as_path();

        let conditioner = SdxlConditioner::load(
            root,
            &device,
            DTYPE,
            &paths.sdxl.tokenizer_clip_l,
            &paths.sdxl.tokenizer_clip_bigg,
        )?;
        // User LoRA/LoKr (sc-6038) folds into the dense UNet weights before the IP-Adapter K/V pairs
        // install below — SDXL-family LoRAs apply to the InstantID RealVisXL backbone just like the
        // registry SDXL path. Empty is the mmap fast path.
        let mut unet = if paths.adapters.is_empty() {
            load_instantid_unet(root, &device, DTYPE)?
        } else {
            load_instantid_unet_with_adapters(root, &device, DTYPE, &paths.adapters)?
        };
        let identitynet = load_controlnet_for_tier(&paths.identitynet, &device, tier)?;

        // Face IP-Adapter: the Resampler (`image_proj.*`) + the decoupled K/V pairs (`ip_adapter.*`),
        // both from the converted bundle (loaded directly at the UNet dtype).
        let ipa = Weights::from_file(&paths.ip_adapter, &device, DTYPE).map_err(|e| {
            CandleError::Msg(format!(
                "instantid: load ip-adapter {:?} (run tools/convert_instantid.py): {e}",
                paths.ip_adapter
            ))
        })?;
        let resampler =
            Resampler::from_weights(&ipa, "image_proj", &ResamplerConfig::instantid_face())?;
        let pairs = load_ip_kv_pairs(&ipa)?;
        unet.install_ip_adapter(pairs)?;

        let vae = load_sdxl_vae(&paths.sdxl.vae_fp16_fix, &device, DTYPE)?;
        Ok(Self {
            conditioner: Some(conditioner),
            unet: Some(unet),
            identitynet: Some(identitynet),
            openpose: None,
            resampler: Some(resampler),
            vae: Some(vae),
            sampler: EulerAncestralSampler::sdxl(),
            alpha_schedule: AlphaSchedule::scaled_linear(
                SDXL_TRAIN_STEPS,
                SDXL_BETA_START,
                SDXL_BETA_END,
            ),
            face: None,
            reference_face_cache: Default::default(),
            pid: None,
            device,
            reload: InstantIdReload {
                tier: Some(tier),
                ..InstantIdReload::new(paths)
            },
            staged_residency: false,
            memory_contract: None,
            memory_identity: None,
            active_memory_observer: RefCell::new(None),
            active_decode_tiling: None,
            active_attention_memory: None,
            active_stream_window: None,
        })
    }

    pub(crate) fn is_staged_residency(&self) -> bool {
        self.staged_residency
    }

    /// Create the reloadable phase-staged model without opening resident components.
    pub(crate) fn load_staged(paths: &InstantIdPaths) -> Result<Self> {
        Ok(Self {
            conditioner: None,
            unet: None,
            identitynet: None,
            openpose: None,
            resampler: None,
            vae: None,
            sampler: EulerAncestralSampler::sdxl(),
            alpha_schedule: AlphaSchedule::scaled_linear(
                SDXL_TRAIN_STEPS,
                SDXL_BETA_START,
                SDXL_BETA_END,
            ),
            face: None,
            reference_face_cache: Default::default(),
            pid: None,
            device: candle_gen::default_device()?,
            reload: InstantIdReload::new(paths),
            staged_residency: true,
            memory_contract: None,
            memory_identity: None,
            active_memory_observer: RefCell::new(None),
            active_decode_tiling: None,
            active_attention_memory: None,
            active_stream_window: None,
        })
    }

    /// Load and retain the exact request-scoped admission identity for the bespoke route.
    pub fn load_with_memory_context(
        paths: &InstantIdPaths,
        identity: crate::memory_strategy::InstantIdMemoryIdentity,
        context: MemoryRunContext,
    ) -> Result<Self> {
        let load_shape = context.load_shape;
        let offload_policy = if load_shape
            == candle_gen::gen_core::LoadShape::DeferredMaterialization
            || matches!(
                context.selection.strategy,
                MemoryStrategy::StagedResidency | MemoryStrategy::BoundedTransformerResidency
            ) {
            candle_gen::gen_core::OffloadPolicy::Sequential
        } else {
            candle_gen::gen_core::OffloadPolicy::Resident
        };
        let tier = crate::memory_strategy::resolved_backbone_tier(&paths.sdxl_base)
            .map_err(CandleError::from)?;
        let contract = crate::memory_strategy::provider_contract_for_resolved_tier(
            paths,
            tier,
            offload_policy,
            load_shape,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        crate::memory_strategy::validate_context_for_tier(&contract, tier, &identity, &context)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let staged_residency =
            contract.engages(context.selection.strategy, MemoryStrategy::StagedResidency);
        let mut model = if staged_residency {
            Self::load_staged(paths)?
        } else {
            Self::load_resolved(paths, tier)?
        };
        model.reload.tier = Some(tier);
        model.memory_contract = Some(contract);
        model.memory_identity = Some((identity, tier));
        Ok(model)
    }

    /// Revalidate the exact route/geometry handshake and create the cleanup-owning execution handle.
    /// Dropping the returned handle on an error or cancellation synchronizes the device and clears
    /// active phase observation.
    pub fn prepare_memory_execution(
        &mut self,
        context: &MemoryRunContext,
        identity: &crate::memory_strategy::InstantIdMemoryIdentity,
        req: &InstantIdRequest,
        route: crate::memory_strategy::InstantIdRoute,
    ) -> Result<MemoryRunHandle<'static>> {
        let (loaded_identity, loaded_tier) = self.memory_identity.as_ref().ok_or_else(|| {
            CandleError::Msg("instantid: model was not loaded with a memory context".into())
        })?;
        let contract = self
            .memory_contract
            .as_ref()
            .ok_or_else(|| {
                CandleError::Msg("instantid: loaded model lost its memory contract".into())
            })?
            .clone();
        if loaded_identity != identity || identity.route != route {
            return Err(CandleError::Msg(
                "instantid: request crossed its admitted route/composition context".into(),
            ));
        }
        if (req.width, req.height, req.use_pid)
            != (
                context.geometry.width,
                context.geometry.height,
                context.use_pid,
            )
        {
            return Err(CandleError::Msg(
                "instantid: request geometry/PiD route changed after admission".into(),
            ));
        }
        crate::memory_strategy::validate_context_for_tier(
            &contract,
            *loaded_tier,
            identity,
            context,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        let staged = contract.engages(context.selection.strategy, MemoryStrategy::StagedResidency);
        let next_decode_tiling =
            if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
                let edge = context
                    .selection
                    .parameters
                    .decode_tile_edge
                    .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE);
                let overlap = context
                    .selection
                    .parameters
                    .decode_overlap
                    .unwrap_or(crate::memory_strategy::DECODE_OVERLAP);
                Some(candle_gen::gen_core::tiling::TilingConfig::spatial_only(
                    edge as i32,
                    overlap as i32,
                ))
            } else {
                None
            };
        let next_attention_memory =
            if contract.engages(context.selection.strategy, MemoryStrategy::BoundedAttention) {
                Some(candle_gen::gen_core::GenerationMemory {
                    stage_residency: staged,
                    chunk_attention: true,
                    attention_chunk_size: Some(
                        context
                            .selection
                            .parameters
                            .attention_chunk_size
                            .unwrap_or(crate::memory_strategy::ATTENTION_CHUNK_SIZE),
                    ),
                    ..Default::default()
                })
            } else if staged {
                Some(candle_gen::gen_core::GenerationMemory {
                    stage_residency: true,
                    ..Default::default()
                })
            } else {
                None
            };
        let next_stream_window = if contract.engages(
            context.selection.strategy,
            MemoryStrategy::BoundedTransformerResidency,
        ) {
            if !self.reload.paths.adapters.is_empty() {
                return Err(CandleError::Msg(
                    "instantid: transformer block streaming does not support runtime adapters"
                        .into(),
                ));
            }
            Some(
                context
                    .selection
                    .parameters
                    .transformer_window_size
                    .unwrap_or(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE)
                    as usize,
            )
        } else {
            None
        };
        let stream_changed = next_stream_window != self.active_stream_window;
        self.active_decode_tiling = next_decode_tiling;
        self.active_attention_memory = next_attention_memory;
        self.active_stream_window = next_stream_window;
        if staged != self.staged_residency || stream_changed {
            if staged {
                self.staged_residency = true;
                self.release_all_staged_components()?;
            } else {
                if stream_changed && self.unet.is_some() {
                    self.synchronize_phase()?;
                    drop_resident_component(&mut self.unet);
                }
                let load = (|| {
                    self.load_conditioning_components()?;
                    self.load_denoise_components()?;
                    self.load_decode_components(req.use_pid)
                })();
                if let Err(error) = load {
                    self.release_all_staged_components()?;
                    return Err(error);
                }
                self.staged_residency = false;
            }
        }
        let lifetimes = ComponentLifetimes::from_residency_surface(
            &crate::registry::route_instantid().structure.residency,
        );
        let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
            crate::memory_strategy::PROVIDER_ID,
            self.device.clone(),
            &contract,
            context,
        )?
        .with_component_lifetimes(Some(lifetimes))
        .with_transformer_blocks(70)?;
        let shared = Rc::new(SharedMemoryObserver {
            inner: RefCell::new(Box::new(
                PreparedExecutionObserver::owned(plan.execution.clone()).with_decode_validator(
                    |use_pid, edge, overlap| {
                        if use_pid {
                            return Err(candle_gen::gen_core::Error::Unsupported(
                                "instantid: PiD decode is not supported on the Candle route".into(),
                            ));
                        }
                        if !crate::memory_strategy::DECODE_TILE_EDGES.contains(&edge)
                            || overlap != crate::memory_strategy::DECODE_OVERLAP
                        {
                            return Err(candle_gen::gen_core::Error::Unsupported(format!(
                                "instantid: decode tile geometry ({edge}, {overlap}) is outside published domain"
                            )));
                        }
                        Ok(())
                    },
                ),
            )),
            geometry: context.geometry,
            active: Cell::new(true),
            phase: Cell::new(None),
        });
        *self.active_memory_observer.borrow_mut() = Some(Rc::clone(&shared));
        let device = self.device.clone();
        Ok(plan.into_handle_with_action(move |_outcome| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
            )
            .map_err(candle_gen::gen_core::Error::from);
            shared.active.set(false);
            shared.phase.set(None);
            sync
        }))
    }

    /// Attach the OpenPose ControlNet for pose mode (sc-3117) — a stock diffusers SDXL ControlNet
    /// (`xinsir/controlnet-openpose-sdxl-1.0`), loaded via the same [`load_sdxl_controlnet`] as
    /// IdentityNet. Required by [`generate_pose`](Self::generate_pose).
    ///
    /// Attaching it CHANGES the priced composition, so the sealed memory contract is re-priced over
    /// the new [`InstantIdPaths`] (epic SC-22657, E1) — a second SDXL ControlNet resident on the
    /// admitted route must not be charged in no field. Nothing else about the seal moves: only
    /// the contract's `asset_facts` are replaced, so the calibration identity and every
    /// declared capability stay byte-identical to what [`load_with_memory_context`](Self::load_with_memory_context)
    /// admitted.
    pub fn with_openpose(mut self, openpose: &WeightsSource) -> Result<Self> {
        self.reload.paths.openpose = Some(openpose.clone());
        self.reprice_sealed_contract()?;
        if !self.staged_residency {
            let tier = self.reload.tier.ok_or_else(|| {
                CandleError::Msg("instantid: missing loaded backbone tier".into())
            })?;
            self.openpose = Some(load_controlnet_for_tier(openpose, &self.device, tier)?);
        }
        Ok(self)
    }

    /// Re-price the sealed contract's [`MemoryAssetFacts`] after the composition gained a network.
    ///
    /// A no-op on a model loaded without a memory context (nothing was sealed). Every other field of
    /// the sealed contract — calibration fingerprint, strategies, formula, lifecycle — is left
    /// exactly as admitted, so re-pricing cannot silently move the contract's identity; only the
    /// bytes it declares grow to cover what is now resident.
    fn reprice_sealed_contract(&mut self) -> Result<()> {
        let Some(contract) = self.memory_contract.as_mut() else {
            return Ok(());
        };
        let tier = self
            .reload
            .tier
            .ok_or_else(|| CandleError::Msg("instantid: missing admitted backbone tier".into()))?;
        contract.asset_facts =
            crate::memory_strategy::asset_facts_for_tier(&self.reload.paths, tier)
                .map_err(|error| CandleError::Msg(error.to_string()))?;
        Ok(())
    }

    /// Attach the native face-analysis stack (SCRFD detector + ArcFace embedder) so `generate` can
    /// take a raw reference image. `dir` holds `scrfd_10g.safetensors` + `arcface_iresnet100.safetensors`
    /// (the [`candle_gen_face`] layout). The stack loads onto this model's device.
    ///
    /// Like [`with_openpose`](Self::with_openpose), this changes the priced composition and re-prices
    /// the sealed contract's asset facts (and nothing else) over the new [`InstantIdPaths`].
    pub fn with_face(mut self, dir: &Path) -> Result<Self> {
        self.reference_face_cache = Default::default();
        self.reload.paths.face_dir = Some(dir.to_path_buf());
        self.reprice_sealed_contract()?;
        if !self.staged_residency {
            self.face = Some(candle_gen_face::load_on(dir, &self.device)?);
        }
        Ok(self)
    }

    /// Attach the optional PiD super-resolving decoder (epic 7840, sc-8373). `pid` is the same
    /// [`PidWeights`] load-spec the registry SDXL provider consumes (`LoadSpec::pid`): a
    /// [`WeightsSource::File`] converted `sdxl` student checkpoint + a [`WeightsSource::Dir`] Gemma-2
    /// caption-encoder snapshot. InstantID composes the SDXL VAE, so it loads the **same** [`PID_BACKBONE`]
    /// (`sdxl`) tag — there is no InstantID-specific PiD checkpoint. After this, a request with
    /// `use_pid = true` decodes through the student (4× SR → 2K/4K) instead of the native VAE; without it,
    /// `use_pid` errors loudly (the engine never silently falls back). Call after [`load`](Self::load).
    pub fn with_pid(mut self, pid: &PidWeights) -> Result<Self> {
        self.reload.pid = Some(pid.clone());
        if !self.staged_residency {
            self.pid = Some(PidEngine::from_spec(pid, PID_BACKBONE, &self.device)?);
        }
        Ok(self)
    }

    /// Mint the per-generation PiD decoder when the request opted in (`use_pid`) and a student is
    /// loaded; `None` keeps the native VAE decode. Errors loudly if `use_pid` is set without a prior
    /// [`with_pid`](Self::with_pid) (never a silent VAE fallback — matches the registry SDXL provider's
    /// `resolve_pid_decoder` contract). InstantID runs a full denoise (no `from_ldm` early-stop), so the
    /// latent sits at the clean σ=0; the prompt is the PiD caption and the seed comes from the request.
    /// The request cancel threads into the decoder so the ~4-step SR decode stays cancellable per step.
    fn pid_decoder_for(&self, req: &InstantIdRequest) -> Result<Option<PidDecoder>> {
        // Route through the shared guarded seam (sc-11242 / F-091) so the SR decode is budgeted
        // (F-013 sc-9095) and spatially tiled (sc-10087) — a large `use_pid` decode (4× SR) otherwise
        // ran the whole-image forward and reproduced the CUDA sysmem-fallback silent hang. InstantID
        // runs a full denoise to the clean σ=0 latent (count=1, single image).
        candle_gen_pid::resolve_pid_decoder_for_fields(
            self.pid.as_ref(),
            req.use_pid,
            &req.prompt,
            1,
            req.width,
            req.height,
            &req.cancel,
            req.seed,
            "instantid",
            0.0,
        )
    }

    /// Detect + embed the largest face in `image` (the reference): bbox + 5 kps + 512-d ArcFace
    /// embedding. Requires [`with_face`](Self::with_face).
    pub fn largest_face(&mut self, image: &Image) -> Result<DetectedFace> {
        self.prepare_conditioning_phase()?;
        let result = largest_face_from(self.face.as_ref(), image);
        self.release_conditioning_components()?;
        result
    }

    // Each generation attempt retains its existing device admission and report. Only the host
    // reference face may be reused, so a staged face stack need not reload for each angle/pose.
    fn reference_face(
        &mut self,
        reference: &Image,
        width: u32,
        height: u32,
    ) -> Result<DetectedFace> {
        let mut cache = std::mem::take(&mut self.reference_face_cache);
        let result = cache.prepare(reference, width, height, |canvas| self.largest_face(canvas));
        self.reference_face_cache = cache;
        result
    }

    pub fn generate_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/generate",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| self.generate(req, reference, progress),
        )
    }

    pub fn generate_angle_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        view_angle: &str,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/generate_angle",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| self.generate_angle(req, reference, view_angle, progress),
        )
    }

    pub fn generate_with_kps_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        kps_norm: &[(f32, f32)],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/generate_with_kps",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| self.generate_with_kps(req, reference, kps_norm, progress),
        )
    }

    pub fn generate_with_parameters_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        embedding: &[f32],
        kps: &[(f32, f32)],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/generate_with",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| self.generate_with(req, embedding, kps, progress),
        )
    }

    pub fn generate_pose_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        keypoints: &[BodyPoint],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/generate_pose",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| self.generate_pose(req, reference, keypoints, progress),
        )
    }

    pub fn generate_pose_with_parameters_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        embedding: &[f32],
        face_kps: Option<&[(f32, f32)]>,
        keypoints: &[BodyPoint],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/generate_pose_with",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| self.generate_pose_with(req, embedding, face_kps, keypoints, progress),
        )
    }

    pub fn restore_face_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        base: &Image,
        embedding: &[f32],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/restore_face",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| {
                candle_gen::execution::unavailable(
                    "instantid/restore_face composites a prior base image whose execution identity is not supplied to this route",
                );
                self.restore_face(req, base, embedding, progress)
            },
        )
    }

    /// Full T2I: letterbox the reference to the output size (the sc-2009 kps-distortion rule), detect
    /// the largest face, then generate. Requires [`with_face`](Self::with_face).
    pub fn generate(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let face = self.reference_face(reference, req.width, req.height)?;
        let kps: Vec<(f32, f32)> = face.kps.iter().map(|p| (p[0], p[1])).collect();
        self.generate_with(req, &face.embedding, &kps, on_progress)
    }

    /// **Multi-view angle generation** (sc-3117) from the canonical [`kps::VIEW_ANGLE_KPS`] pack: the
    /// reference supplies identity (its ArcFace embedding), the pack supplies the IdentityNet pose. The
    /// canvas is square (`req.width` = side; `req.height` ignored). Requires [`with_face`](Self::with_face).
    pub fn generate_angle(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        view_angle: &str,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let side = req.width;
        let view = kps::view_angle_kps(view_angle, side).ok_or_else(|| {
            CandleError::Msg(format!(
                "instantid: unknown view angle {view_angle:?} (see VIEW_ANGLE_KPS)"
            ))
        })?;
        let face = self.reference_face(reference, side, side)?;
        let kps: Vec<(f32, f32)> = view.to_vec();
        let sq = InstantIdRequest {
            width: side,
            height: side,
            ..req.clone()
        };
        self.generate_with(&sq, &face.embedding, &kps, on_progress)
    }

    /// **Multi-view angle generation from caller-supplied landmarks** (sc-4425): identical square-canvas
    /// pipeline, but the 5-point kps come from the caller (`kps_norm`, normalized `0.0..=1.0`) so
    /// SceneWorks owns the angle presets. Requires [`with_face`](Self::with_face).
    pub fn generate_with_kps(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        kps_norm: &[(f32, f32)],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        validate_kps(kps_norm)?;
        let side = req.width;
        let kps: Vec<(f32, f32)> = kps_norm
            .iter()
            .map(|(x, y)| (x * side as f32, y * side as f32))
            .collect();
        let face = self.reference_face(reference, side, side)?;
        let sq = InstantIdRequest {
            width: side,
            height: side,
            ..req.clone()
        };
        self.generate_with(&sq, &face.embedding, &kps, on_progress)
    }

    /// Core generate from a precomputed ArcFace `embedding` (512-d) + 5 `kps` (output-canvas pixel
    /// coords) — the face-stack-independent path (also the engine seam: `ip_adapter_scale = 0` +
    /// `controlnet_scale = 0` reduces to plain SDXL txt2img).
    pub fn generate_with(
        &mut self,
        req: &InstantIdRequest,
        embedding: &[f32],
        kps: &[(f32, f32)],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let result = self.generate_with_loaded(req, embedding, kps, on_progress);
        self.release_all_staged_components()?;
        result
    }

    fn generate_with_loaded(
        &mut self,
        req: &InstantIdRequest,
        embedding: &[f32],
        kps: &[(f32, f32)],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        check_steps(req.steps)?;
        check_embedding(embedding)?;
        validate_kps(kps)?;
        self.prepare_conditioning_phase()?;
        let cfg_on = req.guidance > 1.0;

        // Everything that borrows `&self`, computed into owned values BEFORE the `&mut self.unet`
        // `set_ip_context` (so the disjoint-field borrows don't overlap).
        let (conditioning, pooled, nag) = self.encode_text(req, cfg_on, on_progress)?;
        let batch = conditioning.dim(0)?;
        let time_ids = text_time_ids(batch, &self.device, DTYPE)?;
        let face_tokens = self.face_tokens(embedding, cfg_on)?;
        self.synchronize_phase()?;
        self.finish_conditioning_phase()?;
        let kps_image = kps::draw_kps(req.width, req.height, kps)?;
        let id_cond_embed = self.cond_embed(
            Self::require(&self.identitynet, "IdentityNet")?,
            &kps_image,
            req.width,
            req.height,
            cfg_on,
        )?;

        // Set the face IP tokens on the UNet (constant across the denoise — phase 2c/2e design).
        self.unet
            .as_mut()
            .ok_or_else(|| CandleError::Msg("instantid: UNet is not resident".into()))?
            .set_ip_context(
                Some(&face_tokens),
                candle_gen::execution::f64_policy(
                    "instantid/ip_adapter_scale",
                    req.ip_adapter_scale as f64,
                ),
            )?;

        let control_ctx = ControlContext {
            controlnet: Self::require(&self.identitynet, "IdentityNet")?,
            cond_embed: id_cond_embed,
            scale: req.controlnet_scale as f64,
        };
        let latents = self.run_identity_denoise(
            req,
            req.width,
            req.height,
            std::slice::from_ref(&control_ctx),
            &conditioning,
            &pooled,
            &time_ids,
            &face_tokens, // the IdentityNet cross-attn conditioning = the face tokens
            nag.as_ref(),
            on_progress,
        )?;
        self.synchronize_phase()?;
        self.finish_denoise_phase(req.use_pid)?;
        on_progress(Progress::Decoding);
        // Decode the final latent: the native SDXL VAE by default, or the `sdxl` PiD student (4× SR)
        // when this generation opted in (`req.use_pid`) and `with_pid` loaded one (epic 7840, sc-8373).
        let pid_decoder = self.pid_decoder_for(req)?;
        candle_gen::execution::policy(
            "instantid/decoder",
            if pid_decoder.is_some() {
                "pid-sdxl"
            } else {
                "native-sdxl-vae"
            }
            .into(),
        );
        let pid_ref = pid_decoder.as_ref().map(|d| d as &dyn LatentDecoder);
        let image = candle_gen_sdxl::denoise::decode_image_with_tiling(
            Self::require(&self.vae, "VAE")?,
            &latents,
            pid_ref,
            Some(&req.cancel),
            self.active_decode_tiling,
        )?;
        self.release_decode_components()?;
        Ok(image)
    }

    /// Build the CFG-batched face tokens from a 512-d ArcFace `embedding`. **Uncond-first**: under CFG
    /// the uncond row is `Resampler(zeros)` (the zero embedding through the Resampler — the reference's
    /// `_encode_prompt_image_emb`, NOT literal zero tokens) stacked *before* the positive row.
    fn face_tokens(&self, embedding: &[f32], cfg_on: bool) -> Result<Tensor> {
        let embed = Tensor::from_vec(embedding.to_vec(), (1, 1, EMBEDDING_DIM), &self.device)?
            .to_dtype(DTYPE)?;
        let input = if cfg_on {
            let z = Tensor::zeros((1, 1, EMBEDDING_DIM), DTYPE, &self.device)?;
            Tensor::cat(&[&z, &embed], 0)? // uncond (zeros) first, then cond
        } else {
            embed
        };
        Self::require(&self.resampler, "face resampler")?.forward(&input) // [B, 16, 2048]
    }

    /// Preprocess a control image → the step-invariant ControlNet conditioning embedding, CFG-batched to
    /// match the UNet input (the same control on both rows; the IdentityNet conditions the uncond row
    /// too). Returns the owned `cond_embed` (so the caller can hold a `&self.controlnet` borrow + the
    /// `&mut self.unet` IP-set disjointly).
    fn cond_embed(
        &self,
        controlnet: &ControlNet,
        image: &Image,
        width: u32,
        height: u32,
        cfg_on: bool,
    ) -> Result<Tensor> {
        let c = preprocess_control_image(image, width, height, &self.device)?.to_dtype(DTYPE)?;
        let control = if cfg_on {
            Tensor::cat(&[&c, &c], 0)?
        } else {
            c
        };
        controlnet.embed_cond(&control)
    }

    /// Seed a `StdRng` and sample the prior latents for a `width × height` render (split out so both
    /// the prior and the per-step ancestral noise — drawn from a *separate* per-step stream — are
    /// reproducible). The prior stream is keyed by `seed`; the step stream by `seed + STEP_RNG_SALT`.
    fn seeded_prior_with(&self, seed: u64, width: u32, height: u32) -> Result<Tensor> {
        let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed("instantid/prior", seed));
        seeded_prior(&self.sampler, &mut rng, width, height, &self.device, DTYPE)
    }

    /// Run the InstantID dual-conditioning denoise — the bespoke ancestral default (byte-exact N1) or,
    /// when the request names a curated sampler/scheduler (epic 7114, sc-7297), the additive
    /// k-diffusion [`candle_gen_sdxl::denoise_curated`] over the SDXL [`DiscreteModelSampling`]. BOTH carry the SAME dual
    /// conditioning: the IdentityNet (+ OpenPose) ControlNet residuals via `controls` + the face IP
    /// tokens already set on the UNet ([`UNet2DConditionModel::set_ip_context`] — the shared
    /// precondition of `denoise_ip_multi_control` and `denoise_curated`). A curated name only swaps the
    /// integrator; `euler_ancestral` (the default) and no curated knob stay on the vendored ancestral
    /// loop. `controls` is one branch for [`Self::generate_with`], two (IdentityNet + OpenPose) for pose
    /// mode; `controlnet_encoder` is the face tokens both branches cross-attend to.
    #[allow(clippy::too_many_arguments)]
    fn run_identity_denoise(
        &self,
        req: &InstantIdRequest,
        width: u32,
        height: u32,
        controls: &[ControlContext],
        conditioning: &Tensor,
        pooled: &Tensor,
        time_ids: &Tensor,
        controlnet_encoder: &Tensor,
        nag: Option<&NagText>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Tensor> {
        candle_gen_sdxl::with_attention_memory(self.active_attention_memory, || {
            self.run_identity_denoise_inner(
                req,
                width,
                height,
                controls,
                conditioning,
                pooled,
                time_ids,
                controlnet_encoder,
                nag,
                on_progress,
            )
        })
    }

    /// Encode the prompt for one render: the `[negative, prompt]` CFG batch, the single positive row
    /// with CFG off, or — with NAG — the positive row plus the NAG negative prompt bound as the
    /// UNet's text cross-attention negative ([`NagText`]). NAG replaces CFG and is refused with it.
    fn encode_text(
        &self,
        req: &InstantIdRequest,
        cfg_on: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Tensor, Tensor, Option<NagText>)> {
        if req.nag.is_some() && cfg_on {
            return Err(CandleError::Unsupported(
                "instantid: NAG requires CFG off (guidance 1.0)".into(),
            ));
        }
        candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let conditioner = Self::require(&self.conditioner, "dual CLIP conditioner")?;
                match &req.nag {
                    Some(config) => {
                        let (conditioning, pooled, nag) =
                            conditioner.encode_nag(&req.prompt, config, "instantid")?;
                        Ok((conditioning, pooled, Some(nag)))
                    }
                    None => {
                        let (conditioning, pooled) =
                            conditioner.encode(&req.prompt, &req.negative, cfg_on)?;
                        Ok((conditioning, pooled, None))
                    }
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_identity_denoise_inner(
        &self,
        req: &InstantIdRequest,
        width: u32,
        height: u32,
        controls: &[ControlContext],
        conditioning: &Tensor,
        pooled: &Tensor,
        time_ids: &Tensor,
        controlnet_encoder: &Tensor,
        nag: Option<&NagText>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Tensor> {
        let unet = Self::require(&self.unet, "UNet")?;
        record_loaded_unet_compute(&self.device);
        if let Some(tier) = self.reload.tier {
            if let Some(label) = candle_gen::gen_core::Quant::affine_tier_label(tier.quant) {
                candle_gen::execution::policy("instantid/backbone_tier", label.into());
            }
        }
        let sampler_name = req.sampler.as_deref().unwrap_or("euler_ancestral");
        let scheduler_curated = req
            .scheduler
            .as_deref()
            .and_then(Scheduler::from_name)
            .is_some();
        // A curated solver name (other than the bespoke `euler_ancestral` default) OR a non-discrete
        // scheduler routes to the additive k-diffusion path; everything else stays byte-exact ancestral
        // (the N1 default gate). Mirrors the base candle SDXL pipeline's curated decision.
        let sampler_curated =
            Solver::from_name(sampler_name).is_some() && sampler_name != "euler_ancestral";
        if sampler_curated || scheduler_curated {
            // Curated unified-sampler path (epic 7114, sc-7297): k-diffusion VE-σ sampling over the SDXL
            // `DiscreteModelSampling`. The latents live in raw σ-space (`ε·σ_max`); `denoise_curated`
            // applies the IdentityNet residuals (`controls`) + the face IP tokens (preconditioned on the
            // UNet) each step, exactly as the ancestral loop — only the integrator differs.
            let ms = DiscreteModelSampling::sdxl(&self.alpha_schedule);
            // Native curated schedule = ComfyUI's SDXL default (`normal`); the scheduler axis overrides.
            let native = schedule_sigmas(Scheduler::Normal, &ms, req.steps);
            let sigmas =
                candle_gen::resolve_schedule(req.scheduler.as_deref(), &ms, req.steps, &native);
            let prior = seeded_sigma_prior(req.seed, width, height, sigmas[0], &self.device)?;
            denoise_curated_nag(
                unet,
                Some(sampler_name),
                &ms,
                &sigmas,
                prior,
                conditioning,
                pooled,
                time_ids,
                req.guidance as f64,
                DTYPE,
                req.seed,
                &req.cancel,
                on_progress,
                // Deliberately dark (epic 16948, sc-16954). InstantID registers no
                // `gen_core::ModelDescriptor` at all -- it is a `BESPOKE_UTILITY_CRATES` member and
                // `candle-gen-catalog` actively forbids it acquiring one -- so there is no
                // `supports_preview` to advertise and `InstantIdRequest` carries no sink to forward.
                // MLX left InstantID unadvertised for the same reason. Wiring it means adding a
                // `preview` field to `InstantIdRequest` and a worker that sets it; until then a `None`
                // here is honest, where an invented always-inert sink would look wired and not be.
                None,
                controls,
                controlnet_encoder,
                nag,
            )
        } else {
            // Bespoke ancestral default (byte-exact N1): InstantID's production EulerAncestral over the
            // seeded prior, dual conditioning via `denoise_ip_multi_control` (a single branch is
            // bit-identical to the historical `denoise_ip_control`).
            let prior = self.seeded_prior_with(req.seed, width, height)?;
            let d = Denoiser {
                unet,
                sampler: &self.sampler,
            };
            let steps = self.sampler.timesteps(req.steps, self.sampler.max_time());
            let mut rng = StdRng::seed_from_u64(candle_gen::execution::seed(
                "instantid/ancestral_step_noise",
                req.seed.wrapping_add(STEP_RNG_SALT),
            ));
            denoise_ip_multi_control_nag(
                &d,
                prior,
                conditioning,
                pooled,
                time_ids,
                req.guidance as f64,
                &steps,
                &mut rng,
                &req.cancel,
                on_progress,
                // Deliberately dark -- see the curated branch above (sc-16954).
                &candle_gen::gen_core::PreviewSink::default(),
                controls,
                controlnet_encoder,
                nag,
            )
        }
    }

    /// **Pose mode** (sc-3117): generate the character in one pose on a square canvas. The OpenPose
    /// skeleton drives the body; IdentityNet + the face IP tokens anchor the face when the head is
    /// visible. `req.width` is the side; requires [`with_face`](Self::with_face) +
    /// [`with_openpose`](Self::with_openpose).
    pub fn generate_pose(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        keypoints: &[BodyPoint],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let side = req.width;
        let face = self.reference_face(reference, side, side)?;
        // Place the reference's 5 face landmarks at the pose's head box (when the head is visible).
        let face_kps = openpose::face_box_from_keypoints(keypoints)
            .map(|(cx, cy, face_h_frac)| place_face_kps(&face, cx, cy, face_h_frac, side));
        let sq = InstantIdRequest {
            width: side,
            height: side,
            ..req.clone()
        };
        self.generate_pose_with(
            &sq,
            &face.embedding,
            face_kps.as_deref(),
            keypoints,
            on_progress,
        )
    }

    /// Core pose-mode generate (face-stack-independent): MultiControlNet over `[IdentityNet(face_kps),
    /// OpenPose(skeleton)]` + the face IP tokens. `Some` `face_kps` (head visible) drives IdentityNet +
    /// IP at the request scales; `None` (back/occluded) zeroes them and boosts OpenPose to
    /// `max(openpose_scale, 0.85)`. Requires [`with_openpose`](Self::with_openpose).
    pub fn generate_pose_with(
        &mut self,
        req: &InstantIdRequest,
        embedding: &[f32],
        face_kps: Option<&[(f32, f32)]>,
        keypoints: &[BodyPoint],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let result =
            self.generate_pose_with_loaded(req, embedding, face_kps, keypoints, on_progress);
        self.release_all_staged_components()?;
        result
    }

    fn generate_pose_with_loaded(
        &mut self,
        req: &InstantIdRequest,
        embedding: &[f32],
        face_kps: Option<&[(f32, f32)]>,
        keypoints: &[BodyPoint],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        check_steps(req.steps)?;
        check_embedding(embedding)?;
        if let Some(kps) = face_kps {
            validate_kps(kps)?;
        }
        if self.reload.paths.openpose.is_none() && self.openpose.is_none() {
            return Err(CandleError::Msg(
                "instantid: pose mode needs the OpenPose ControlNet (with_openpose)".into(),
            ));
        }
        self.prepare_conditioning_phase()?;
        let side = req.width;
        let cfg_on = req.guidance > 1.0;

        let (conditioning, pooled, nag) = self.encode_text(req, cfg_on, on_progress)?;
        let batch = conditioning.dim(0)?;
        let time_ids = text_time_ids(batch, &self.device, DTYPE)?;
        let face_tokens = self.face_tokens(embedding, cfg_on)?;
        self.synchronize_phase()?;
        self.finish_conditioning_phase()?;
        let skeleton = openpose::draw_bodypose(side, side, keypoints, STICKWIDTH);

        // Face landmark control image + per-branch scales. No visible face ⇒ blank kps, IdentityNet + IP
        // zeroed, OpenPose boosted (the shared seed/prompt carry hair/wardrobe continuity).
        let (face_image, id_scale, op_scale, ip_scale) = match face_kps {
            Some(kps) => (
                kps::draw_kps(side, side, kps)?,
                req.controlnet_scale as f64,
                req.openpose_scale as f64,
                req.ip_adapter_scale as f64,
            ),
            None => (
                Image {
                    width: side,
                    height: side,
                    pixels: vec![0u8; (side as usize) * (side as usize) * 3],
                },
                0.0,
                req.openpose_scale.max(NO_FACE_OPENPOSE_FLOOR) as f64,
                0.0,
            ),
        };
        let id_cond_embed = self.cond_embed(
            Self::require(&self.identitynet, "IdentityNet")?,
            &face_image,
            side,
            side,
            cfg_on,
        )?;
        let op_cond_embed = {
            let op = self.openpose.as_ref().expect("openpose checked above");
            self.cond_embed(op, &skeleton, side, side, cfg_on)?
        };

        // No-face mode zeros the IP scale; the head-visible path uses the request scale. Set on the
        // UNet (constant across the denoise) before the shared `run_identity_denoise`.
        self.unet
            .as_mut()
            .ok_or_else(|| CandleError::Msg("instantid: UNet is not resident".into()))?
            .set_ip_context(
                Some(&face_tokens),
                candle_gen::execution::f64_policy("instantid/ip_adapter_scale", ip_scale),
            )?;

        let op = self.openpose.as_ref().expect("openpose checked above");
        // MultiControlNet branch order matches the reference: [IdentityNet(kps), OpenPose(skeleton)].
        let controls = [
            ControlContext {
                controlnet: Self::require(&self.identitynet, "IdentityNet")?,
                cond_embed: id_cond_embed,
                scale: id_scale,
            },
            ControlContext {
                controlnet: op,
                cond_embed: op_cond_embed,
                scale: op_scale,
            },
        ];
        let latents = self.run_identity_denoise(
            req,
            side,
            side,
            &controls,
            &conditioning,
            &pooled,
            &time_ids,
            &face_tokens, // both branches' cross-attn conditioning = the face tokens
            nag.as_ref(),
            on_progress,
        )?;
        self.synchronize_phase()?;
        self.finish_denoise_phase(req.use_pid)?;
        on_progress(Progress::Decoding);
        // Decode the final latent: the native SDXL VAE by default, or the `sdxl` PiD student (4× SR)
        // when this generation opted in (`req.use_pid`) and `with_pid` loaded one (epic 7840, sc-8373).
        let pid_decoder = self.pid_decoder_for(req)?;
        candle_gen::execution::policy(
            "instantid/decoder",
            if pid_decoder.is_some() {
                "pid-sdxl"
            } else {
                "native-sdxl-vae"
            }
            .into(),
        );
        let pid_ref = pid_decoder.as_ref().map(|d| d as &dyn LatentDecoder);
        let image = candle_gen_sdxl::denoise::decode_image_with_tiling(
            Self::require(&self.vae, "VAE")?,
            &latents,
            pid_ref,
            Some(&req.cancel),
            self.active_decode_tiling,
        )?;
        self.release_decode_components()?;
        Ok(image)
    }

    /// **Face-restoration pass** (sc-3380): ADetailer-style identity recovery at full-body framing.
    /// Detect the largest face in `base`, crop it with `1.9×` padding, re-render that crop through the
    /// single-control `generate_with` path with the reference `embedding`, then paste it back with a
    /// feathered elliptical mask. A no-op (returns `base`) when no face is found or the crop is
    /// degenerate. Requires [`with_face`](Self::with_face).
    pub fn restore_face(
        &mut self,
        req: &InstantIdRequest,
        base: &Image,
        embedding: &[f32],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        // Detect (no embed — only the box/landmarks are used; the identity is the `embedding` param).
        self.prepare_conditioning_phase()?;
        let dets = restore_face_detections(self.face.as_ref(), base);
        self.release_conditioning_components()?;
        let dets = dets?;
        let Some(f) = dets.first() else {
            candle_gen::execution::policy("instantid/restore_result", "no_face".into());
            candle_gen::execution::unavailable(
                "instantid/restore_face: no face was rendered; output is the input image",
            );
            return Ok(base.clone()); // no face to restore — leave the base untouched
        };

        // Crop box: a square-ish window around the face center, padded ×1.9, clamped to the image.
        let [x1, y1, x2, y2] = f.bbox;
        for (key, value) in [
            ("instantid/restore_face_x1", x1),
            ("instantid/restore_face_y1", y1),
            ("instantid/restore_face_x2", x2),
            ("instantid/restore_face_y2", y2),
        ] {
            candle_gen::execution::f32_policy(key, value);
        }
        let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
        let half = (x2 - x1).max(y2 - y1) * FACE_RESTORE_CROP_PAD / 2.0;
        let ax = (cx - half).max(0.0) as usize;
        let ay = (cy - half).max(0.0) as usize;
        let right = (cx + half).min(base.width as f32) as usize;
        let bottom = (cy + half).min(base.height as f32) as usize;
        let (crop_w, crop_h) = (right.saturating_sub(ax), bottom.saturating_sub(ay));
        candle_gen::execution::policy(
            "instantid/restore_crop",
            format!("{ax},{ay},{crop_w},{crop_h}").into(),
        );
        if crop_w < 16 || crop_h < 16 {
            candle_gen::execution::policy("instantid/restore_result", "degenerate_crop".into());
            candle_gen::execution::unavailable(
                "instantid/restore_face: crop was degenerate; output is the input image",
            );
            return Ok(base.clone()); // degenerate crop — skip
        }

        // Re-place the detected face's 5 kps into the crop, scaled to the square re-render side.
        let side = req.width;
        let (sx, sy) = (side as f32 / crop_w as f32, side as f32 / crop_h as f32);
        let kps: Vec<(f32, f32)> = f
            .kps
            .iter()
            .map(|&[kx, ky]| ((kx - ax as f32) * sx, (ky - ay as f32) * sy))
            .collect();

        // Re-render the crop (IdentityNet only) imposing the reference identity, then downscale back.
        // Force the native VAE here regardless of the caller's `use_pid` (epic 7840, sc-8373): the
        // paste-back below resizes the re-render as exactly `side×side`, but a PiD decode would emit it
        // at 4× — so PiD-decoding the crop would corrupt the resize. The base image keeps whatever decode
        // the top-level generate used.
        let restore_req = InstantIdRequest {
            width: side,
            height: side,
            use_pid: false,
            ..req.clone()
        };
        let restored = self.generate_with(&restore_req, embedding, &kps, on_progress)?;
        let (restored_h, restored_w) = restored_image_dims(&restored);
        let small_f = resize_lanczos_u8(&restored.pixels, restored_h, restored_w, crop_h, crop_w)?;
        let small: Vec<u8> = small_f.iter().map(|&v| v as u8).collect();

        // Feathered elliptical paste-back onto a copy of the base.
        let alpha = restore::feather_mask(crop_w, crop_h);
        let mut out = base.clone();
        restore::paste_alpha(&mut out, &small, crop_w, crop_h, ax, ay, &alpha);
        candle_gen::execution::policy("instantid/restore_result", "composited".into());
        Ok(out)
    }
}

/// Validate the concrete RGB [`Image`] before either InstantID face entry point consults the
/// optional face stack. The face backend repeats this check at its own public boundary; keeping the
/// cheap guard here makes `largest_face` and `restore_face` reject malformed/zero images even when
/// `with_face` was not attached yet.
fn validate_face_image(image: &Image) -> Result<()> {
    let (w, h) = (image.width as usize, image.height as usize);
    if w == 0 || h == 0 {
        return Err(CandleError::Msg(format!(
            "instantid: face image has a zero dimension ({w}×{h})"
        )));
    }
    let expected =
        candle_gen::gen_core::imageops::checked_image_buffer_len(w, h, 3).ok_or_else(|| {
            CandleError::Msg(format!(
                "instantid: face image RGB buffer size overflows for {w}×{h}"
            ))
        })?;
    if image.pixels.len() != expected {
        return Err(CandleError::Msg(format!(
            "instantid: face image buffer must contain exactly {expected} bytes for {w}×{h}×3, got {}",
            image.pixels.len()
        )));
    }
    Ok(())
}

/// Full public `largest_face` boundary implementation, factored so validation ordering is testable
/// without loading the multi-gigabyte diffusion stack.
fn largest_face_from(face: Option<&CandleFaceAnalysis>, image: &Image) -> Result<DetectedFace> {
    validate_face_image(image)?;
    let face = face
        .ok_or_else(|| CandleError::Msg("instantid: face stack not attached (with_face)".into()))?;
    face.largest_face(image)
        .map_err(|e| CandleError::Msg(e.to_string()))
}

/// Validation + detect-only prefix of the public `restore_face` path.
fn restore_face_detections(
    face: Option<&CandleFaceAnalysis>,
    image: &Image,
) -> Result<Vec<DetectedFace>> {
    validate_face_image(image)?;
    let face = face
        .ok_or_else(|| CandleError::Msg("instantid: face stack not attached (with_face)".into()))?;
    face.detect(image)
        .map_err(|e| CandleError::Msg(e.to_string()))
}

fn restored_image_dims(image: &Image) -> (usize, usize) {
    (image.height as usize, image.width as usize)
}

/// Re-place a detected face's 5-point landmarks at a pose's head box (the vendored
/// `instantid_adapter.py::_run_pose` / `_normalized_kps`): normalize the reference kps to its detected
/// bbox, then scale/translate to the head box `(cx, cy)` (normalized canvas coords) at height
/// `face_h_frac` of the canvas, preserving the face aspect. Returns canvas-pixel coords. A free fn (no
/// `&self`) so it composes cleanly under the `&mut self` generate.
fn place_face_kps(
    face: &DetectedFace,
    cx: f64,
    cy: f64,
    face_h_frac: f64,
    side: u32,
) -> Vec<(f32, f32)> {
    let [x1, y1, x2, y2] = face.bbox;
    let (ox, oy) = (x1 as f64, y1 as f64);
    let sw = (x2 - x1).max(1.0) as f64;
    let sh = (y2 - y1).max(1.0) as f64;
    let aspect = sw / sh;
    let canvas = side as f64;
    let face_h = canvas * face_h_frac;
    let face_w = face_h * aspect;
    face.kps
        .iter()
        .map(|&[kx, ky]| {
            let nx = (kx as f64 - ox) / sw;
            let ny = (ky as f64 - oy) / sh;
            let px = cx * canvas + (nx - 0.5) * face_w;
            let py = cy * canvas + (ny - 0.5) * face_h;
            (px as f32, py as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bespoke_report_capture_keeps_attempts_isolated_and_refuses_unobserved_adapters() {
        use candle_gen::gen_core::generator::ExecutionIdentity;

        let descriptor = report_descriptor();
        assert_eq!(descriptor.id, MODEL_ID);
        assert_eq!(descriptor.backend, "candle");

        let image = || Image {
            width: 1,
            height: 1,
            pixels: vec![0, 0, 0],
        };
        let observed = || {
            candle_gen::execution::rng_scheme("fixture-std-rng");
            candle_gen::execution::seed("instantid/prior", 7);
            candle_gen::execution::schedule("fixture-ancestral", &[1.0, 0.0], "epsilon");
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            Ok(image())
        };
        let cancel = CancelFlag::new();
        let first = capture_instantid_action(&cancel, "instantid/generate", 0, &mut |_| {}, |_| {
            observed()
        })
        .expect("completed fixture image");
        assert!(matches!(
            first.execution,
            ExecutionIdentity::Resolved { .. }
        ));

        let missing =
            capture_instantid_action(&cancel, "instantid/generate_pose", 0, &mut |_| {}, |_| {
                Ok(image())
            })
            .expect("completed fixture image");
        assert!(matches!(
            missing.execution,
            ExecutionIdentity::Unavailable { .. }
        ));

        let adapter =
            capture_instantid_action(&cancel, "instantid/restore_face", 1, &mut |_| {}, |_| {
                observed()
            })
            .expect("completed fixture image");
        assert!(matches!(
            adapter.execution,
            ExecutionIdentity::Unavailable { .. }
        ));
    }

    #[test]
    fn direct_report_records_loaded_unet_precision_in_its_own_attempt() {
        use candle_gen::gen_core::generator::{ExecutionFact, ExecutionIdentity};

        let cancel = CancelFlag::new();
        let complete = |record_unet| {
            capture_instantid_action(&cancel, "instantid/generate", 0, &mut |_| {}, |_| {
                candle_gen::execution::rng_scheme("fixture-std-rng");
                candle_gen::execution::seed("instantid/prior", 7);
                candle_gen::execution::schedule("fixture-ancestral", &[1.0, 0.0], "epsilon");
                if record_unet {
                    record_loaded_unet_compute(&Device::Cpu);
                }
                candle_gen::execution::runtime(&Device::Cpu, DType::F32);
                Ok(Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                })
            })
            .expect("completed fixture image")
        };

        let with_unet = complete(true);
        let ExecutionIdentity::Resolved { identity } = with_unet.execution else {
            panic!("the observed direct action should have a resolved identity")
        };
        let ExecutionFact::Resolved { value } = identity.quality_policy else {
            panic!("compute policy should be resolved")
        };
        assert_eq!(value["compute"].as_array().map(Vec::len), Some(2));
        assert_eq!(value["compute"][0]["device"].as_str(), Some("Cpu"));
        assert_eq!(value["compute"][0]["dtype"].as_str(), Some("F16"));
        assert_eq!(value["compute"][1]["device"].as_str(), Some("Cpu"));
        assert_eq!(value["compute"][1]["dtype"].as_str(), Some("F32"));

        let without_unet = complete(false);
        let ExecutionIdentity::Resolved { identity } = without_unet.execution else {
            panic!("the later fixture action should have a resolved identity")
        };
        let ExecutionFact::Resolved { value } = identity.quality_policy else {
            panic!("compute policy should be resolved")
        };
        assert_eq!(value["compute"].as_array().map(Vec::len), Some(1));
        assert_eq!(value["compute"][0]["device"].as_str(), Some("Cpu"));
        assert_eq!(value["compute"][0]["dtype"].as_str(), Some("F32"));
    }

    struct RecordingObserver(Rc<RefCell<Vec<String>>>);

    impl PhaseObserver for RecordingObserver {
        fn on_enter_phase(
            &mut self,
            phase: MemoryPhase,
            _identity: &RenderPhaseIdentity,
        ) -> candle_gen::gen_core::Result<()> {
            self.0.borrow_mut().push(format!("enter:{phase:?}"));
            Ok(())
        }
        fn on_leave_phase(&mut self, phase: MemoryPhase) -> candle_gen::gen_core::Result<()> {
            self.0.borrow_mut().push(format!("leave:{phase:?}"));
            Ok(())
        }
        fn on_configure_decode(
            &mut self,
            _tile_edge: u32,
            _overlap: u32,
            _geometry: MemoryGeometry,
        ) -> candle_gen::gen_core::Result<()> {
            Ok(())
        }
        fn on_configure_attention(&mut self, _chunk_size: u32) -> candle_gen::gen_core::Result<()> {
            Ok(())
        }
        fn on_materialize_transformer_window(
            &mut self,
            _first_block: u32,
            _block_count: u32,
        ) -> candle_gen::gen_core::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn provider_scope_tracks_conditioning_denoise_decode_and_terminal_cleanup() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let shared = Rc::new(SharedMemoryObserver {
            inner: RefCell::new(Box::new(RecordingObserver(Rc::clone(&events)))),
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: 1,
            },
            active: Cell::new(true),
            phase: Cell::new(None),
        });
        let active = RefCell::new(Some(shared));
        for phase in [
            Some(MemoryPhase::Conditioning),
            Some(MemoryPhase::Denoise),
            Some(MemoryPhase::Decode),
            None,
        ] {
            transition_shared_memory_observer(&active, phase).unwrap();
        }
        assert_eq!(
            &*events.borrow(),
            &[
                "enter:Conditioning",
                "leave:Conditioning",
                "enter:Denoise",
                "leave:Denoise",
                "enter:Decode",
                "leave:Decode",
            ]
        );
    }

    #[test]
    fn staged_component_primitive_drops_reloads_and_cleans_up_after_error() {
        #[derive(Clone)]
        struct DropProbe(Rc<Cell<usize>>);
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }

        let drops = Rc::new(Cell::new(0));
        let loads = Cell::new(0);
        let mut slot = Some(DropProbe(Rc::clone(&drops)));
        drop_resident_component(&mut slot);
        assert!(slot.is_none());
        assert_eq!(drops.get(), 1, "conditioning owner must physically drop");

        reload_resident_component(&mut slot, || {
            loads.set(loads.get() + 1);
            Ok::<_, &'static str>(DropProbe(Rc::clone(&drops)))
        })
        .unwrap();
        assert!(slot.is_some());
        assert_eq!(loads.get(), 1, "the next request reloads the component");
        drop_resident_component(&mut slot);
        assert_eq!(drops.get(), 2, "terminal cleanup drops the reloaded owner");

        let error = reload_resident_component(&mut slot, || Err::<DropProbe, _>("load failed"));
        assert_eq!(error, Err("load failed"));
        assert!(
            slot.is_none(),
            "a failed reload cannot leave a partial resident"
        );
    }

    #[test]
    fn staged_to_resident_switch_is_transactional_when_reload_fails() {
        use candle_gen::gen_core::{MemoryBehaviorRoute, MemoryMode};

        let tier = crate::memory_strategy::resolved_numeric_tier();
        let identity = crate::memory_strategy::InstantIdMemoryIdentity {
            route: crate::memory_strategy::InstantIdRoute::Identity,
            adapter_count: 0,
            use_pid: false,
            face_restore: false,
            artifact_fingerprint: "fixture".into(),
        };
        let contract = crate::memory_strategy::provider_contract();
        let make_context = |strategy| {
            let mut context = candle_gen::gen_core::standard_memory_behavior_context(
                &contract,
                strategy,
                tier,
                MemoryBehaviorRoute {
                    mode: MemoryMode::Other("character_image".into()),
                    reference_count: 1,
                    use_pid: false,
                    has_phases: false,
                    overlay: Some(identity.overlay_key()),
                },
            )
            .unwrap();
            context.evidence_revision = crate::memory_strategy::REQUEST_EVIDENCE_REVISION.into();
            context
        };
        // The composition is a synthetic tree of tiny safetensors rather than a missing path: the
        // memory contract now prices its declared asset/overlay bytes from the inventory (header
        // reads only). Its tensors are still nothing SDXL can build, so the resident reload below
        // remains a genuine load failure.
        let temp = tempfile::tempdir().unwrap();
        let (paths, ..) = crate::memory_strategy::tests::priced_paths(&temp);
        let mut model = InstantId::load_with_memory_context(
            &paths,
            identity.clone(),
            make_context(MemoryStrategy::StagedResidency),
        )
        .expect("staged construction must not touch weights");
        assert!(model.staged_residency);
        assert!(model.conditioner.is_none() && model.unet.is_none() && model.vae.is_none());
        assert_eq!(
            model.memory_contract.as_ref().unwrap().asset_facts,
            crate::memory_strategy::asset_facts(&paths).unwrap(),
            "the retained contract must carry the priced inventory, not a zeroed placeholder"
        );

        let error = model.prepare_memory_execution(
            &make_context(MemoryStrategy::Resident),
            &identity,
            &InstantIdRequest::default(),
            crate::memory_strategy::InstantIdRoute::Identity,
        );
        assert!(error.is_err(), "resident switch must attempt a real reload");
        assert!(model.staged_residency, "failed switch rolls back strategy");
        assert!(model.conditioner.is_none() && model.unet.is_none() && model.vae.is_none());
    }

    /// AC (epic SC-22657, E1): `with_openpose` / `with_face` change what the served generator holds
    /// resident, so the sealed contract is re-priced to cover them — and NOTHING else about the seal
    /// moves. A contract that kept its load-time asset facts here would let the pose route render
    /// with two networks charged in no field.
    #[test]
    fn attaching_openpose_and_the_face_stack_reseals_the_contract_without_moving_its_identity() {
        use candle_gen::gen_core::{MemoryBehaviorRoute, MemoryMode, MemoryProviderContract};

        let identity = crate::memory_strategy::InstantIdMemoryIdentity {
            route: crate::memory_strategy::InstantIdRoute::Pose,
            adapter_count: 0,
            use_pid: false,
            face_restore: false,
            artifact_fingerprint: "fixture".into(),
        };
        let contract = crate::memory_strategy::provider_contract();
        let mut context = candle_gen::gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            crate::memory_strategy::resolved_numeric_tier(),
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("character_image".into()),
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: Some(identity.overlay_key()),
            },
        )
        .unwrap();
        context.evidence_revision = crate::memory_strategy::REQUEST_EVIDENCE_REVISION.into();

        let temp = tempfile::tempdir().unwrap();
        let (paths, ..) = crate::memory_strategy::tests::priced_paths(&temp);
        let (openpose, face, openpose_bytes, face_bytes) =
            crate::memory_strategy::tests::priced_extras(&temp);
        // Staged construction touches no weights, so `with_*` below re-prices without loading.
        let model = InstantId::load_with_memory_context(&paths, identity.clone(), context).unwrap();
        let sealed = model.memory_contract.clone().unwrap();

        let model = model.with_openpose(&openpose).unwrap();
        let after_pose = model.memory_contract.clone().unwrap();
        assert_eq!(
            after_pose.asset_facts.overlay_bytes,
            sealed.asset_facts.overlay_bytes + openpose_bytes,
            "the second SDXL ControlNet must be charged the moment it joins the composition"
        );

        let model = model.with_face(&face).unwrap();
        let after_face = model.memory_contract.clone().unwrap();
        assert_eq!(
            after_face.asset_facts.overlay_bytes,
            sealed.asset_facts.overlay_bytes + openpose_bytes + face_bytes
        );
        assert_eq!(
            after_face.asset_facts,
            crate::memory_strategy::asset_facts(&model.reload.paths).unwrap()
        );
        // The base trunk is untouched: re-pricing adds overlays, it does not restate the model.
        assert_eq!(
            after_face.asset_facts.base_bytes,
            sealed.asset_facts.base_bytes
        );

        // Seal invariants: only the asset facts moved. Identity, capabilities and formula are the
        // ones admission validated.
        assert_eq!(after_face.calibration, sealed.calibration);
        assert_eq!(after_face.strategies, sealed.strategies);
        assert_eq!(after_face.formula, sealed.formula);
        assert_eq!(after_face.lifecycle, sealed.lifecycle);
        assert_eq!(after_face.architecture_facts, sealed.architecture_facts);
        assert_eq!(
            MemoryProviderContract {
                asset_facts: sealed.asset_facts,
                ..after_face
            },
            sealed,
            "re-pricing must move NOTHING but the declared asset facts"
        );
    }

    #[test]
    fn restore_resize_uses_generated_image_dimensions() {
        let image = Image {
            width: 7,
            height: 5,
            pixels: vec![0; 7 * 5 * 3],
        };
        assert_eq!(restored_image_dims(&image), (5, 7));
    }

    #[test]
    fn largest_face_and_restore_face_public_paths_reject_zero_before_face_stack() {
        for (width, height) in [(0, 0), (0, 2), (3, 0)] {
            let image = Image {
                width,
                height,
                pixels: Vec::new(),
            };
            for err in [
                largest_face_from(None, &image).unwrap_err().to_string(),
                restore_face_detections(None, &image)
                    .unwrap_err()
                    .to_string(),
            ] {
                assert!(err.contains("zero dimension"), "{width}×{height}: {err}");
                assert!(!err.contains("not attached"), "{err}");
            }
        }
    }

    #[test]
    fn largest_face_and_restore_face_public_paths_reject_extra_before_face_stack() {
        let valid = Image {
            width: 3,
            height: 2,
            pixels: vec![0; 18],
        };
        for len in [19] {
            let malformed = Image {
                pixels: vec![0; len],
                ..valid.clone()
            };
            for err in [
                largest_face_from(None, &malformed).unwrap_err().to_string(),
                restore_face_detections(None, &malformed)
                    .unwrap_err()
                    .to_string(),
            ] {
                assert!(err.contains("exactly 18 bytes"), "len {len}: {err}");
                assert!(!err.contains("not attached"), "{err}");
            }
        }
    }

    #[test]
    fn validate_kps_rejects_short_slices() {
        for len in 0..FACE_KP_COUNT {
            let kps = vec![(0.0f32, 0.0f32); len];
            let err = validate_kps(&kps).unwrap_err().to_string();
            assert!(
                err.contains("need 5 face keypoints"),
                "len {len} got: {err}"
            );
        }
        assert!(validate_kps(&[(0.0, 0.0); FACE_KP_COUNT]).is_ok());
        assert!(validate_kps(&[(0.0, 0.0); FACE_KP_COUNT + 1]).is_ok());
    }

    #[test]
    fn check_embedding_enforces_512() {
        assert!(check_embedding(&vec![0.0; 512]).is_ok());
        assert!(check_embedding(&vec![0.0; 511]).is_err());
        assert!(check_embedding(&[]).is_err());
    }

    /// `steps == 0` is rejected with a fast, actionable error (never decoded as undenoised noise);
    /// a valid step count passes (sc-9016, F-032).
    #[test]
    fn check_steps_rejects_zero() {
        let err = check_steps(0).unwrap_err().to_string();
        assert!(err.contains("steps must be >= 1"), "got: {err}");
        assert!(check_steps(1).is_ok());
        assert!(check_steps(30).is_ok());
    }

    /// The worker-driven pose entry (`generate_pose`/`generate_pose_with`, sc-3117) bypasses
    /// `generate_with` and runs its own `run_identity_denoise`, so it must guard `steps == 0` itself.
    /// It applies `check_steps(req.steps)` right after the cancel check — assert that call rejects a
    /// zero-step pose request before any denoise/VAE-decode of undenoised noise (sc-9016, F-032).
    #[test]
    fn pose_entry_rejects_zero_steps() {
        let req = InstantIdRequest {
            steps: 0,
            ..Default::default()
        };
        // The exact guard `generate_pose_with` now runs on its request.
        let err = check_steps(req.steps).unwrap_err().to_string();
        assert!(err.contains("steps must be >= 1"), "got: {err}");
        // A worker-typical pose step count passes the same guard.
        let ok = InstantIdRequest {
            steps: 30,
            ..Default::default()
        };
        assert!(check_steps(ok.steps).is_ok());
    }

    /// `place_face_kps` centers the face landmarks at the head box and scales by the face-height frac:
    /// the bbox center maps to `(cx, cy)·side`, and the landmark spread scales with `face_h_frac`.
    #[test]
    fn place_face_kps_centers_and_scales() {
        // A face whose bbox is [10,10,30,30] (20×20, square) with kps at the bbox center + corners.
        let face = DetectedFace {
            bbox: [10.0, 10.0, 30.0, 30.0],
            kps: [
                [20.0, 20.0],
                [10.0, 10.0],
                [30.0, 30.0],
                [20.0, 10.0],
                [10.0, 30.0],
            ],
            det_score: 1.0,
            embedding: Vec::new(),
        };
        let side = 100u32;
        // Head box centered at (0.5, 0.5) of the canvas, face height 0.5 of the canvas.
        let placed = place_face_kps(&face, 0.5, 0.5, 0.5, side);
        // The bbox-center landmark (20,20) → canvas center (50,50).
        assert!((placed[0].0 - 50.0).abs() < 1e-3 && (placed[0].1 - 50.0).abs() < 1e-3);
        // aspect = 1, face_h = face_w = 50. The corner (10,10) is at norm (-0.5,-0.5) of the bbox →
        // 50 + (-0.5)*50 = 25.
        assert!((placed[1].0 - 25.0).abs() < 1e-3 && (placed[1].1 - 25.0).abs() < 1e-3);
        // The corner (30,30) is at norm (+0.5,+0.5) → 75.
        assert!((placed[2].0 - 75.0).abs() < 1e-3 && (placed[2].1 - 75.0).abs() < 1e-3);
    }

    /// A LoadSpec staging all three declared SDXL components under nonexistent placeholder paths — the
    /// gate only reads the component *keys*, so the paths are never touched (weights-free).
    fn staged_sdxl_spec() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/nonexistent/sdxl".into()))
            .with_component(
                COMPONENT_TOKENIZER_CLIP_L,
                WeightsSource::File("/nonexistent/clip_l/tokenizer.json".into()),
            )
            .with_component(
                COMPONENT_TOKENIZER_CLIP_BIGG,
                WeightsSource::File("/nonexistent/clip_bigg/tokenizer.json".into()),
            )
            .with_component(
                COMPONENT_VAE_FP16_FIX,
                WeightsSource::File("/nonexistent/vae.safetensors".into()),
            )
    }

    /// InstantID reuses candle-gen-sdxl's shared conditioner/VAE, so its advertised component ids MUST
    /// stay **verbatim**-equal to the SDXL generator's — a drift would stage the wrong keys and the gate
    /// would reject a correctly-provisioned load (sc-13739).
    #[test]
    fn required_components_match_sdxl_verbatim() {
        assert_eq!(
            REQUIRED_COMPONENTS,
            &["tokenizer_clip_l", "tokenizer_clip_bigg", "vae_fp16_fix"]
        );
        assert_eq!(
            REQUIRED_COMPONENTS,
            candle_gen_sdxl::descriptor().required_components,
            "InstantID's SDXL component ids drifted from candle-gen-sdxl's descriptor"
        );
    }

    /// epic 13657 (sc-13739): the SDXL-component **load gate**. `SdxlComponents::from_spec` resolves the
    /// three declared components from a `LoadSpec`, and a missing OR unknown component is a
    /// caller-actionable **load-time** error (never a mid-render fetch). Weights-free — `from_spec` reads
    /// only the component keys, so the nonexistent placeholder paths are never opened. This is the
    /// bespoke-crate analogue of the testkit `check_component_load_gate` the registered SDXL generator
    /// uses (InstantID has no registry `Generator`/`load(&LoadSpec)`, so the gate is asserted directly).
    #[test]
    fn sdxl_components_gate_missing_and_unknown_at_load() {
        // Fully staged → the gate clears.
        assert!(
            SdxlComponents::from_spec(&staged_sdxl_spec()).is_ok(),
            "a fully-staged spec must clear the gate"
        );

        // Each required component, removed in turn, fails — and the error NAMES the missing id (so the
        // failure is provably the component gate) and points at the `with_component` builder fix.
        for &missing in REQUIRED_COMPONENTS {
            let mut spec = staged_sdxl_spec();
            spec.components.remove(missing);
            let err = SdxlComponents::from_spec(&spec)
                .expect_err(&format!("missing '{missing}' must fail at load"))
                .to_string();
            assert!(
                err.contains(missing),
                "error must name the missing component '{missing}': {err}"
            );
            assert!(
                err.contains("with_component"),
                "error must name the builder fix for '{missing}': {err}"
            );
        }

        // A component key InstantID does not declare is rejected at load (reject_unknown_components).
        let mut spec = staged_sdxl_spec();
        spec.components.insert(
            "bogus_component".to_owned(),
            WeightsSource::File("/dev/null".into()),
        );
        let err = SdxlComponents::from_spec(&spec)
            .expect_err("an unknown component key must fail at load")
            .to_string();
        assert!(
            err.contains("bogus_component"),
            "error must name the unknown component key: {err}"
        );
    }

    #[test]
    fn instantid_composite_ref_bundle_rebuilds_kps_and_preserves_face_ip_at_boundary() {
        let spec = instantid_module_spec();
        assert!(spec.kind.is_composite());
        assert!(spec.supports_geometry_transition());

        let low = candle_gen::conditioning::PhaseGeometry::image(512, 512, 8, 1);
        let full = candle_gen::conditioning::PhaseGeometry::image(1024, 1024, 8, 1);
        let kps_512 = vec![
            (180.0, 200.0),
            (330.0, 200.0),
            (256.0, 270.0),
            (200.0, 350.0),
            (310.0, 350.0),
        ];
        let face_ip = vec![0.125f32; 16];
        let bundle = build_instantid_ref_bundle(face_ip.clone(), kps_512, low).unwrap();
        assert_eq!(bundle.inner().grid_aligned()[0].data.image.width, 512);

        let (rebuilt, plan) = transition_instantid_ref_bundle(bundle, low, full).unwrap();
        assert_eq!(plan.rebuilds_required(), 1);
        assert_eq!(plan.carried_forward_count(), 1);
        assert_eq!(rebuilt.inner().geometry_free()[0].data, face_ip);
        let hint = &rebuilt.inner().grid_aligned()[0].data;
        assert_eq!(hint.image.width, 1024);
        assert_eq!(hint.image.height, 1024);
        assert_eq!(hint.kps[0], (360.0, 400.0));
        assert_eq!(hint.kps[2], (512.0, 540.0));
    }

    #[test]
    fn build_instantid_ref_bundle_rejects_zero_geometry() {
        let zero = candle_gen::conditioning::PhaseGeometry::image(0, 0, 8, 1);
        let kps = vec![
            (10.0, 10.0),
            (20.0, 10.0),
            (15.0, 15.0),
            (12.0, 20.0),
            (18.0, 20.0),
        ];
        assert!(build_instantid_ref_bundle(vec![0.0f32; 4], kps, zero).is_err());
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_instantid_unet_and_chunked_attention_parity() {
        use candle_gen::candle_core::{DType, Device, Tensor};
        use candle_gen::candle_nn::{VarBuilder, VarMap};
        use candle_gen_sdxl::{BlockConfig, UNet2DConditionModel, UNet2DConditionModelConfig};
        let dev = Device::Cpu;
        let cfg = UNet2DConditionModelConfig {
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
            cross_attention_dim: 16,
            use_linear_projection: false,
        };
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let resident = UNet2DConditionModel::new(vb.clone(), 4, 4, false, cfg.clone())
            .unwrap()
            .with_add_embedding(vb, 8, 32)
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("instantid_unet_tiny.safetensors");
        vm.save(&path).unwrap();

        let source = std::sync::Arc::new(candle_gen_sdxl::SpatialTransformerStreamSource {
            files: vec![path.clone()],
            dtype: DType::F32,
            device: dev.clone(),
            group_size: 64,
            window_size: 1,
        });
        let streamed =
            candle_gen_sdxl::with_spatial_transformer_stream_source(Some(source), || {
                // SAFETY: freshly written temp safetensors owned by this test.
                let vb_s = unsafe {
                    VarBuilder::from_mmaped_safetensors(&[path.as_path()], DType::F32, &dev)
                }
                .unwrap();
                UNet2DConditionModel::new(vb_s.clone(), 4, 4, false, cfg.clone())?
                    .with_add_embedding(vb_s, 8, 32)
            })
            .unwrap();

        let x = Tensor::randn(0f32, 0.5f32, (1, 4, 16, 16), &dev).unwrap();
        let ehs = Tensor::randn(0f32, 0.5f32, (1, 5, 16), &dev).unwrap();
        let pooled = Tensor::randn(0f32, 0.5f32, (1, 16), &dev).unwrap();
        let time_ids = Tensor::randn(0f32, 0.5f32, (1, 2), &dev).unwrap();

        let want = resident
            .forward_instantid(&x, 500.0, &ehs, &pooled, &time_ids, None, None)
            .unwrap();
        let mem = candle_gen::gen_core::GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(64),
            ..Default::default()
        };
        let got = candle_gen_sdxl::with_attention_memory(Some(mem), || {
            streamed.forward_instantid(&x, 500.0, &ehs, &pooled, &time_ids, None, None)
        })
        .unwrap();
        let max_diff = (&want - &got)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-5,
            "instantid resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::resident_vs_optimized_streamed_instantid_unet_and_chunked_attention_parity");
    }
}
