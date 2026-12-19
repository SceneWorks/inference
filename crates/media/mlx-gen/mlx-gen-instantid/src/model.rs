//! InstantID provider (epic 3109, sc-3113/3114/3115) — identity-preserving SDXL T2I.
//!
//! Composes the existing SDXL building blocks (`mlx-gen-sdxl`) and the native face stack
//! (`mlx-gen-face`) rather than re-implementing them. One denoise step applies **both** conditioning
//! paths driven by the reference face (the vendored `StableDiffusionXLInstantIDPipeline`):
//! - the **face IP tokens** (ArcFace 512 → 16×2048 via [`ResamplerConfig::instantid_face`]) injected
//!   into every UNet cross-attention at `ip_adapter_scale`;
//! - the **IdentityNet** (a stock SDXL ControlNet) on the 5-keypoint `draw_kps` control image, its
//!   cross-attention conditioned on the *same* face tokens, residuals added into the UNet.
//!
//! CFG is positive-first (`[cond, uncond]`, matching the SDXL crate): the uncond face tokens are
//! `Resampler(zeros)` — the zero embedding run through the Resampler, NOT literal zero tokens — exactly
//! as the reference `_encode_prompt_image_emb` does it.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

use mlx_rs::ops::{concatenate_axis, multiply, zeros};
use mlx_rs::{Array, Dtype};

use mlx_gen::array::scalar;
use mlx_gen::gen_core::generator::{CompletedGeneration, ExecutionFact};
use mlx_gen::gen_core::render::RenderPhaseIdentity;
use mlx_gen::gen_core::{
    MemoryGeometry, MemoryNumericTier, MemoryPhase, MemoryRunContext, MemoryRunHandle,
    MemoryStrategy, PhaseObserver, PreparedExecutionObserver,
};
use mlx_gen::media::Image;
use mlx_gen::weights::Weights;
use mlx_gen::{
    schedule_sigmas, AdapterSpec, AlphaSchedule, CancelFlag, DiscreteModelSampling, Error,
    LatentDecoder, PidWeights, Progress, Result, Scheduler, Solver, WeightsSource,
};
use mlx_gen_pid::{mint_planned_decoder, PidDecoder, PidEngine};

use mlx_gen_face::{Face, FaceAnalysis};
use mlx_gen_sdxl::config::DiffusionConfig;
use mlx_gen_sdxl::ip_adapter::{load_ip_kv_pairs, Resampler, ResamplerConfig};
use mlx_gen_sdxl::sampler::{AncestralEuler, EulerSampler};
use mlx_gen_sdxl::text_encoder::ClipTextEncoder;
use mlx_gen_sdxl::tokenizer::ClipBpeTokenizer;
use mlx_gen_sdxl::unet::{ControlNet, UNet2DConditionModel};
use mlx_gen_sdxl::vae::Autoencoder;
use mlx_gen_sdxl::{
    apply_sdxl_adapters_with, denoise_ip_multi_control, encode_conditioning_windows,
    load_controlnet, load_text_encoder_1_dtype, load_text_encoder_2_dtype, load_tokenizer,
    load_unet_dtype, load_vae, preprocess_control_image, seeded_prior, text_time_ids,
    ControlContext, Denoiser, LoraCoverage, PID_BACKBONE,
};

use mlx_gen::image::resize_lanczos_u8;

use crate::kps;
use crate::openpose::{self, BodyPoint, STICKWIDTH};
use crate::restore;

/// The InstantID compute dtype — fp16, matching the production SDXL path (the VAE stays f32 inside
/// the SDXL loader).
const DTYPE: Dtype = Dtype::Float16;

/// Descriptor used only to validate a completed report from the direct InstantID API.
fn report_descriptor() -> mlx_gen::gen_core::ModelDescriptor {
    let mut descriptor = mlx_gen_sdxl::descriptor();
    descriptor.id = crate::memory_strategy::PROVIDER_ID;
    descriptor.family = "instantid";
    descriptor
}

fn capture_instantid_action(
    cancel: &CancelFlag,
    action: &'static str,
    selected_adapters: usize,
    on_progress: &mut dyn FnMut(Progress),
    run: impl FnOnce(&mut dyn FnMut(Progress)) -> Result<Image>,
) -> mlx_gen::gen_core::Result<CompletedGeneration> {
    let descriptor = report_descriptor();
    let mut progress = |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
    mlx_gen::image_execution::complete_image_attempt(&descriptor, cancel, || {
        mlx_gen::image_execution::choice("instantid.direct_route", ExecutionFact::resolved(action));
        if selected_adapters != 0 {
            mlx_gen::image_execution::unavailable(
                "instantid_adapter_application_unobserved",
                "loaded SDXL adapters have no per-target application report on this direct route",
                "loaded_adapter_application",
            );
        }
        let image = run(&mut progress)?;
        Ok(mlx_gen::gen_core::GenerationOutput::Images(vec![image]))
    })
}

/// Number of face landmarks `draw_kps` indexes (`[left_eye, right_eye, nose, mouth_left,
/// mouth_right]`).
const FACE_KP_COUNT: usize = 5;

/// Reject a caller-supplied `kps` slice shorter than [`FACE_KP_COUNT`] with a typed error, mirroring
/// the 512-d embedding check in the public seams. Without this, `kps::draw_kps` asserts and panics the
/// process on a truncated landmark list (F-079).
fn validate_kps(kps: &[(f32, f32)]) -> Result<()> {
    if kps.len() < FACE_KP_COUNT {
        return Err(Error::Msg(format!(
            "instantid: need {FACE_KP_COUNT} face keypoints, got {}",
            kps.len()
        )));
    }
    Ok(())
}

/// Both image dims must be multiples of **8** — the SDXL UNet/VAE downsample factor. Exposed as the
/// pinned-engine stride SceneWorks ties each advertised InstantID image bucket to (sc-12612).
/// `validate_request_params` enforces exactly this value, so the const cannot drift from the check.
pub const SIZE_MULTIPLE: u32 = 8;

/// Default `ip_adapter_scale` (the vendored pipeline's `set_ip_adapter_scale(0.8)`).
pub const DEFAULT_IP_SCALE: f32 = 0.8;

/// Shared composite conditioning module specification for InstantID (`COMP-5` / `SW-7008`).
///
/// InstantID decomposes into:
/// - a [`ConditioningGeometryClass::GeometryFree`](mlx_gen::conditioning::ConditioningGeometryClass::GeometryFree)
///   ArcFace face IP-Adapter branch (carried forward untouched across phase geometry changes), and
/// - a [`ConditioningGeometryClass::GridAligned`](mlx_gen::conditioning::ConditioningGeometryClass::GridAligned)
///   5-keypoint IdentityNet ControlNet branch (rebuilt deterministically via [`kps::draw_kps`] at
///   the new target geometry).
///
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until InstantID executes runtime
/// `low_res_start`.
pub fn instantid_module_spec() -> mlx_gen::conditioning::ConditioningModuleSpec {
    mlx_gen::conditioning::ConditioningModuleSpec::instantid(
        "instantid_composite",
        mlx_gen::conditioning::BoundaryRebuildSupport::Supported,
    )
}

/// Grid-aligned InstantID IdentityNet keypoint hint carried inside [`mlx_gen::conditioning::BackendRefBundle`].
#[derive(Clone, Debug)]
pub struct InstantIdKeypointHint {
    /// 5 face landmarks in pixel coordinates of the active [`PhaseGeometry`](mlx_gen::conditioning::PhaseGeometry).
    pub kps: Vec<(f32, f32)>,
    /// Rendered `draw_kps` RGB control image at the active phase geometry.
    pub image: Image,
}

/// Assemble a composite InstantID [`mlx_gen::conditioning::BackendRefBundle`] holding the
/// geometry-free face IP tokens alongside the grid-aligned 5-keypoint IdentityNet hint.
pub fn build_instantid_ref_bundle<F>(
    face_ip: F,
    kps: Vec<(f32, f32)>,
    geometry: mlx_gen::conditioning::PhaseGeometry,
) -> Result<mlx_gen::conditioning::BackendRefBundle<InstantIdKeypointHint, F>> {
    geometry
        .validate()
        .map_err(|e| Error::from(mlx_gen::gen_core::Error::from(e)))?;
    validate_kps(&kps)?;
    let image = kps::draw_kps(geometry.width, geometry.height, &kps)?;
    let mut bundle = mlx_gen::conditioning::BackendRefBundle::new();
    bundle.inner_mut().push_instantid_composite(
        "instantid.face_ip",
        face_ip,
        "instantid.identitynet_kps",
        geometry,
        mlx_gen::conditioning::BoundaryRebuildSupport::Supported,
        InstantIdKeypointHint { kps, image },
    );
    Ok(bundle)
}

/// Transition a composite InstantID [`mlx_gen::conditioning::BackendRefBundle`] across a phase
/// geometry boundary: carries the face IP tokens untouched (`GeometryFree`) while rescaling the 5
/// landmarks and re-rendering the IdentityNet control map via [`kps::draw_kps`] (`GridAligned`).
pub fn transition_instantid_ref_bundle<F>(
    bundle: mlx_gen::conditioning::BackendRefBundle<InstantIdKeypointHint, F>,
    from: mlx_gen::conditioning::PhaseGeometry,
    to: mlx_gen::conditioning::PhaseGeometry,
) -> Result<(
    mlx_gen::conditioning::BackendRefBundle<InstantIdKeypointHint, F>,
    mlx_gen::conditioning::BoundaryTransitionPlan,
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
/// Default face-restoration prompt (sc-3380). **Gender-neutral by design** — the worker's
/// `_FACE_RESTORE_PROMPT` is hardcoded "the woman's face" and applied to every character (a latent
/// bug); the native port neutralizes it ("the face"). Callers may pass a character-specific prompt.
pub const FACE_RESTORE_PROMPT: &str =
    "close-up portrait of the face, soft natural light, photorealistic, sharp focus";
/// The face-restore crop padding factor (`instantid_adapter.py:483` `* 1.9`).
const FACE_RESTORE_CROP_PAD: f32 = 1.9;

/// Paths to the InstantID checkpoints.
#[derive(Clone)]
pub struct InstantIdPaths {
    /// SDXL base snapshot dir (`unet/`, `text_encoder{,_2}/`, `vae/`, `tokenizer/`).
    pub sdxl_base: PathBuf,
    /// IdentityNet `ControlNetModel` — a dir (with `diffusion_pytorch_model.safetensors`) or a file.
    pub identitynet: WeightsSource,
    /// Converted `ip-adapter.safetensors` (`image_proj.*` + `ip_adapter.*`; see
    /// `tools/convert_instantid.py`).
    pub ip_adapter: PathBuf,
    /// User LoRA/LoKr style/character adapters to merge onto the SDXL UNet at load (sc-6038).
    /// InstantID runs on a stock SDXL (RealVisXL) UNet, so SDXL-family LoRAs apply on top of the
    /// IdentityNet + face IP-Adapter — exactly as `mlx_gen_sdxl::model::load` merges `spec.adapters`.
    /// Empty (the common case) is a no-op. Distinct from [`ip_adapter`](Self::ip_adapter), which is
    /// the InstantID identity IP-Adapter (not a user style/character LoRA).
    pub adapters: Vec<AdapterSpec>,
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
    /// InstantID's bespoke ancestral default byte-exact; a curated `Solver` name routes the dual-
    /// conditioning denoise through `denoise_curated` over the SDXL `DiscreteModelSampling`.
    pub sampler: Option<String>,
    /// Curated σ-schedule selection (epic 7114). `None` ⇒ the discrete default; a [`Scheduler`] name
    /// re-shapes σ over the schedule. A non-default scheduler alone also engages the curated path.
    pub scheduler: Option<String>,
    pub seed: u64,
    /// Opt into the PiD super-resolving decoder (epic 7840, sc-8370) for this generation: when `true`
    /// **and** the model was loaded with [`with_pid`](InstantId::with_pid), the final latent is decoded
    /// by the `sdxl` PiD student (4× SR) instead of the native VAE. `false` (the default) keeps the
    /// byte-exact VAE decode. The face-restore re-render always stays on the VAE regardless (its
    /// paste-back assumes a native-resolution crop) — see [`restore_face`](InstantId::restore_face).
    pub use_pid: bool,
    /// Cooperative cancellation, checked before each denoise step and between phases (sc-4380;
    /// the engine contract every registry provider honors — see F-096). `Clone` shares the flag,
    /// so the caller keeps a handle to cancel an in-flight generation.
    pub cancel: CancelFlag,
    /// Normalized Attention Guidance on the U-Net's text cross-attention (`None` = off). Resolved by
    /// the route from the request; NAG replaces classifier-free guidance, so `guidance` must be 1.0.
    /// The face IP tokens and the ControlNets stay unguided. Mirrors `candle-gen-instantid`.
    pub nag: Option<mlx_gen::gen_core::NagConfig>,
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

/// Loaded InstantID model: the SDXL backbone (UNet with the face IP K/V pairs installed) + the
/// IdentityNet + the face Resampler, plus an optional native face-analysis stack.
pub struct InstantId {
    tokenizer: Option<ClipBpeTokenizer>,
    te1: Option<ClipTextEncoder>,
    te2: Option<ClipTextEncoder>,
    unet: Option<UNet2DConditionModel>,
    identitynet: Option<ControlNet>,
    /// The OpenPose ControlNet for pose mode (sc-3117), attached via [`with_openpose`](Self::with_openpose).
    openpose: Option<ControlNet>,
    resampler: Option<Resampler>,
    vae: Option<Autoencoder>,
    sampler: EulerSampler,
    /// SDXL ε-prediction α-cumprod schedule (`scaled_linear`), built once at load — the
    /// `DiscreteModelSampling` source for the curated unified-sampler path (epic 7114, sc-7297).
    alpha_schedule: AlphaSchedule,
    face: Option<FaceAnalysis>,
    reference_face_cache: kps::ReferenceFaceCache<Face>,
    /// Optional PiD super-resolving decoder (epic 7840, sc-8370), attached via
    /// [`with_pid`](Self::with_pid). `Some` ⇒ a `req.use_pid` generation decodes the final SDXL latent
    /// through the `sdxl` PiD student (4× SR) instead of the native VAE. InstantID composes the SDXL
    /// VAE, so it shares the same `sdxl` checkpoint as the registered SDXL provider (sc-7848).
    pid: Option<PidEngine>,
    /// The SDXL base snapshot dir ([`InstantIdPaths::sdxl_base`]), kept so [`quantize`](Self::quantize)
    /// can reject a requested-vs-packed tier mismatch (F-144, sc-11129) — `quantize()` no-ops on an
    /// already-packed U-Net, so a Q4 request over a pre-quantized Q8 snapshot would otherwise serve Q8.
    sdxl_root: PathBuf,
    reload: InstantIdReload,
    staged_residency: bool,
    memory_contract: Option<mlx_gen::gen_core::MemoryProviderContract>,
    memory_tier: Option<MemoryNumericTier>,
    memory_identity: Option<crate::memory_strategy::InstantIdMemoryIdentity>,
    active_phase_observer: RefCell<Option<Rc<SharedPhaseObserver>>>,
    active_decode_tiling: Option<mlx_gen::tiling::TilingConfig>,
    active_stream_window: Option<usize>,
}

struct SharedPhaseObserver {
    observer: RefCell<Box<dyn PhaseObserver>>,
    geometry: MemoryGeometry,
    active: Cell<bool>,
    phase: Cell<Option<MemoryPhase>>,
}

struct ActiveObserverReset(Rc<SharedPhaseObserver>);

impl Drop for ActiveObserverReset {
    fn drop(&mut self) {
        self.0.active.set(false);
        self.0.phase.set(None);
    }
}

/// Build the SCRFD + ArcFace face-analysis stack and materialize its weights at load: left lazy,
/// the first detection's command buffers wait on the safetensors reads — past the GPU watchdog on a
/// cold page cache (sc-24245; see `mlx_gen_qwen_image::loader::load_transformer_with`).
fn load_face_analysis(scrfd: &Weights, arcface: &Weights) -> Result<FaceAnalysis> {
    let face = FaceAnalysis::load(scrfd, arcface)?;
    scrfd.materialize_accessed()?;
    arcface.materialize_accessed()?;
    Ok(face)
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

fn transition_shared_phase_observer(
    active_observer: &RefCell<Option<Rc<SharedPhaseObserver>>>,
    next: Option<MemoryPhase>,
) -> Result<()> {
    let Some(shared) = active_observer.borrow().as_ref().cloned() else {
        return Ok(());
    };
    if !shared.active.get() || shared.phase.get() == next {
        return Ok(());
    }
    let current = shared.phase.get();
    let mut observer = shared.observer.borrow_mut();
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
    paths: InstantIdPaths,
    openpose: Option<WeightsSource>,
    face_paths: Option<(PathBuf, PathBuf)>,
    pid: Option<PidWeights>,
    quant_bits: Option<i32>,
}

impl InstantIdReload {
    fn new(paths: &InstantIdPaths) -> Self {
        Self {
            paths: paths.clone(),
            openpose: None,
            face_paths: None,
            pid: None,
            quant_bits: None,
        }
    }
}

impl InstantId {
    /// The request-wide CLIP window count the resident tokenizer splits `prompt` and `negative`
    /// into, for the NAG price (SW-7522); `None` while the tokenizer is released between staged
    /// phases.
    pub(crate) fn common_window_count(
        &self,
        prompt: &str,
        negative: &str,
    ) -> Option<Result<usize>> {
        self.tokenizer
            .as_ref()
            .map(|tokenizer| tokenizer.window_count(prompt, Some(negative)))
    }

    fn transition_memory_phase(&self, next: Option<MemoryPhase>) -> Result<()> {
        transition_shared_phase_observer(&self.active_phase_observer, next)
    }

    fn require<'a, T>(value: &'a Option<T>, component: &str) -> Result<&'a T> {
        value.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "instantid: {component} is not resident in the active memory phase"
            ))
        })
    }

    fn load_conditioning_components(&mut self) -> Result<()> {
        if self.tokenizer.is_some() {
            return Ok(());
        }
        let root = self.reload.paths.sdxl_base.as_path();
        let tokenizer = load_tokenizer(root)?;
        let mut te1 = load_text_encoder_1_dtype(root, DTYPE)?;
        let mut te2 = load_text_encoder_2_dtype(root, DTYPE)?;
        if let Some(bits) = self.reload.quant_bits {
            te1.quantize(bits)?;
            te2.quantize(bits)?;
        }
        let ip_plan = crate::weight_plan::instantid_ip_adapter_plan();
        let cancel = CancelFlag::new();
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let resampler = mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
            &ip_plan,
            "ip_adapter",
            &WeightsSource::File(self.reload.paths.ip_adapter.clone()),
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| {
                let mut ipa = Weights::from_file(&self.reload.paths.ip_adapter).map_err(|e| {
                    Error::Msg(format!(
                        "instantid: load ip-adapter {:?} (run tools/convert_instantid.py): {e}",
                        self.reload.paths.ip_adapter
                    ))
                })?;
                ipa.cast_all(DTYPE)?;
                Ok(ipa)
            },
            |_compiled, ipa| Ok(ipa),
            |_compiled, ipa| Ok(ipa),
            |_compiled, ipa| Ok(ipa),
            |_compiled, ipa| {
                let resampler = Resampler::from_weights(
                    &ipa,
                    "image_proj",
                    &ResamplerConfig::instantid_face(),
                )?;
                // Materialize at load (sc-24245; see `load_face_analysis`).
                ipa.materialize_accessed()?;
                Ok(resampler)
            },
            |_compiled, resampler| Ok(resampler),
            |resampler, _receipt| Ok(resampler),
        )?;
        let face = match &self.reload.face_paths {
            Some((scrfd, arcface)) => Some(load_face_analysis(
                &Weights::from_file(scrfd)?,
                &Weights::from_file(arcface)?,
            )?),
            None => None,
        };
        self.tokenizer = Some(tokenizer);
        self.te1 = Some(te1);
        self.te2 = Some(te2);
        self.resampler = Some(resampler);
        self.face = face;
        Ok(())
    }

    fn load_denoise_components(&mut self) -> Result<()> {
        if self.unet.is_some() {
            return Ok(());
        }
        let root = self.reload.paths.sdxl_base.as_path();
        let mut unet = if self.active_stream_window.is_some() {
            mlx_gen_sdxl::load_unet_with_config_streamed(
                root,
                DTYPE,
                &mlx_gen_sdxl::UNetConfig::sdxl_base(),
                true,
            )?
        } else {
            load_unet_dtype(root, DTYPE)?
        };
        if !self.reload.paths.adapters.is_empty() {
            let surface = crate::registry::route_instantid().structure.adapters;
            let _plan = mlx_gen::adapters::loader::enforce_adapter_install_policy(
                &surface,
                "instantid",
                &self.reload.paths.adapters,
                false,
            )?;
            let coverage = if mlx_gen::gen_core::env_flag("SDXL_LORA_VENDORED") {
                LoraCoverage::Vendored
            } else {
                LoraCoverage::Complete
            };
            apply_sdxl_adapters_with(&mut unet, &self.reload.paths.adapters, coverage)?;
        }
        let ip_plan = crate::weight_plan::instantid_ip_adapter_plan();
        let cancel = CancelFlag::new();
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let pairs = mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
            &ip_plan,
            "ip_adapter",
            &WeightsSource::File(self.reload.paths.ip_adapter.clone()),
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| {
                let mut ipa = Weights::from_file(&self.reload.paths.ip_adapter).map_err(|e| {
                    Error::Msg(format!(
                        "instantid: load ip-adapter {:?} (run tools/convert_instantid.py): {e}",
                        self.reload.paths.ip_adapter
                    ))
                })?;
                ipa.cast_all(DTYPE)?;
                Ok(ipa)
            },
            |_compiled, ipa| Ok(ipa),
            |_compiled, ipa| Ok(ipa),
            |_compiled, ipa| Ok(ipa),
            |_compiled, ipa| {
                let pairs = load_ip_kv_pairs(&ipa)?;
                // Materialize at load, before the pairs quantize with the U-Net (sc-24245).
                ipa.materialize_accessed()?;
                Ok(pairs)
            },
            |_compiled, pairs| Ok(pairs),
            |pairs, _receipt| Ok(pairs),
        )?;
        unet.install_ip_adapter(pairs)?;
        let mut identitynet = load_controlnet(&self.reload.paths.identitynet, DTYPE)?;
        let mut openpose = match &self.reload.openpose {
            Some(source) => Some(load_controlnet(source, DTYPE)?),
            None => None,
        };
        if let Some(bits) = self.reload.quant_bits {
            unet.quantize(bits)?;
            identitynet.quantize(bits)?;
            if let Some(value) = &mut openpose {
                value.quantize(bits)?;
            }
        }
        if self.active_stream_window.is_some() {
            // Arm ladder rung 4 LAST — after adapters, IP-Adapter K/V projections, and load-time
            // quantization — so each streamed block captures the finished resident state.
            let unet_file = mlx_gen_sdxl::resolve_unet_weight_file(root, DTYPE)?;
            unet.arm_block_streams(
                &WeightsSource::File(unet_file),
                DTYPE,
                self.reload.quant_bits,
            );
            if !unet.can_stream_blocks() {
                return Err(Error::Msg(
                    "instantid: arming ladder rung 4 left at least one Transformer2D without a re-openable block stream"
                        .into(),
                ));
            }
        }
        self.unet = Some(unet);
        self.identitynet = Some(identitynet);
        self.openpose = openpose;
        Ok(())
    }

    fn load_decode_components(&mut self, use_pid: bool) -> Result<()> {
        let sdxl_base = self.reload.paths.sdxl_base.clone();
        reload_resident_component(&mut self.vae, || load_vae(&sdxl_base))?;
        if use_pid && self.pid.is_none() {
            let pid = self.reload.pid.as_ref().ok_or_else(|| {
                Error::Msg(
                    "instantid: use_pid was requested but no PiD decoder is configured (call with_pid)"
                        .into(),
                )
            })?;
            self.pid = Some(PidEngine::from_spec(pid, PID_BACKBONE)?);
        }
        Ok(())
    }

    fn release_conditioning_components(&mut self) {
        if self.staged_residency {
            drop_resident_component(&mut self.tokenizer);
            drop_resident_component(&mut self.te1);
            drop_resident_component(&mut self.te2);
            drop_resident_component(&mut self.resampler);
            drop_resident_component(&mut self.face);
            mlx_gen::residency::drain_allocator_cache();
        }
    }

    fn release_denoise_components(&mut self) {
        if self.staged_residency {
            drop_resident_component(&mut self.unet);
            drop_resident_component(&mut self.identitynet);
            drop_resident_component(&mut self.openpose);
            mlx_gen::residency::drain_allocator_cache();
        }
    }

    fn release_decode_components(&mut self) -> Result<()> {
        if self.staged_residency {
            drop_resident_component(&mut self.vae);
            drop_resident_component(&mut self.pid);
            mlx_gen::residency::drain_allocator_cache();
        }
        self.transition_memory_phase(None)
    }

    fn release_all_staged_components(&mut self) -> Result<()> {
        self.release_conditioning_components();
        self.release_denoise_components();
        self.release_decode_components()
    }

    fn prepare_conditioning_phase(&mut self) -> Result<()> {
        self.transition_memory_phase(Some(MemoryPhase::Conditioning))?;
        if self.staged_residency {
            self.release_denoise_components();
            self.release_decode_components()?;
        }
        self.load_conditioning_components()
    }

    fn finish_conditioning_phase(&mut self, arrays: &[&Array]) -> Result<()> {
        if self.staged_residency {
            mlx_gen::exec_policy::materialize_all(arrays.iter().copied())?;
            self.release_conditioning_components();
            self.load_denoise_components()?;
        }
        self.transition_memory_phase(Some(MemoryPhase::Denoise))?;
        Ok(())
    }

    fn finish_denoise_phase(&mut self, latents: &Array, use_pid: bool) -> Result<()> {
        if self.staged_residency {
            mlx_gen::exec_policy::materialize(latents)?;
            self.release_denoise_components();
            self.load_decode_components(use_pid)?;
        }
        self.transition_memory_phase(Some(MemoryPhase::Decode))?;
        Ok(())
    }

    /// Load the SDXL backbone + IdentityNet + face Resampler, installing the decoupled-cross-attn
    /// K/V pairs into the UNet. The face-analysis stack is attached separately via
    /// [`with_face`](Self::with_face) (it needs the converted SCRFD + ArcFace weights).
    pub fn load(paths: &InstantIdPaths) -> Result<Self> {
        let root = paths.sdxl_base.as_path();
        let tokenizer = load_tokenizer(root)?;
        let te1 = load_text_encoder_1_dtype(root, DTYPE)?;
        let te2 = load_text_encoder_2_dtype(root, DTYPE)?;
        let vae = load_vae(root)?; // f32
        let mut unet = load_unet_dtype(root, DTYPE)?;

        // User LoRA/LoKr (sc-6038) — merge into the dense fp16 UNet here, BEFORE `install_ip_adapter`
        // and before the worker's later `.quantize()`, exactly as `mlx_gen_sdxl::model::load` does
        // (LoRA folds into the float16 weights ahead of the IP K/V pairs + quant). The IdentityNet +
        // face IP-Adapter ride on top — they target separate modules, so the merge order is immaterial
        // to them, but keeping it pre-IP/pre-quant mirrors the SDXL path 1:1. COMPLETE coverage
        // (mid_block + GEGLU FF) with the `SDXL_LORA_VENDORED` escape hatch — identical policy to the
        // registry SDXL provider so an SDXL LoRA behaves the same whether the backbone is plain SDXL or
        // InstantID. A non-empty spec that matches nothing errors (it never renders an unadapted image
        // silently); the empty common case is a no-op.
        if !paths.adapters.is_empty() {
            let surface = crate::registry::route_instantid().structure.adapters;
            let _plan = mlx_gen::adapters::loader::enforce_adapter_install_policy(
                &surface,
                "instantid",
                &paths.adapters,
                false,
            )?;
            let coverage = if mlx_gen::gen_core::env_flag("SDXL_LORA_VENDORED") {
                LoraCoverage::Vendored
            } else {
                LoraCoverage::Complete
            };
            apply_sdxl_adapters_with(&mut unet, &paths.adapters, coverage)?;
        }

        // IdentityNet — a stock diffusers SDXL ControlNet (sc-3112), no conversion.
        let identitynet = load_controlnet(&paths.identitynet, DTYPE)?;

        // Face IP-Adapter: the Resampler (`image_proj.*`) + the 70 decoupled K/V pairs (`ip_adapter.*`),
        // both from the converted bundle. Cast to the UNet dtype so the pairs quantize/run with it.
        let mut ipa = Weights::from_file(&paths.ip_adapter).map_err(|e| {
            Error::Msg(format!(
                "instantid: load ip-adapter {:?} (run tools/convert_instantid.py): {e}",
                paths.ip_adapter
            ))
        })?;
        ipa.cast_all(DTYPE)?;
        let resampler =
            Resampler::from_weights(&ipa, "image_proj", &ResamplerConfig::instantid_face())?;
        let pairs = load_ip_kv_pairs(&ipa)?;
        // Materialize at load, before the pairs quantize with the U-Net (sc-24245).
        ipa.materialize_accessed()?;
        unet.install_ip_adapter(pairs)?;

        let cfg = DiffusionConfig::sdxl_base();
        Ok(Self {
            tokenizer: Some(tokenizer),
            te1: Some(te1),
            te2: Some(te2),
            unet: Some(unet),
            identitynet: Some(identitynet),
            openpose: None,
            resampler: Some(resampler),
            vae: Some(vae),
            sampler: EulerSampler::new_with_dtype(&cfg, true, DTYPE)?,
            alpha_schedule: AlphaSchedule::scaled_linear(
                cfg.num_train_steps,
                cfg.beta_start,
                cfg.beta_end,
            ),
            face: None,
            reference_face_cache: Default::default(),
            pid: None,
            sdxl_root: root.to_path_buf(),
            reload: InstantIdReload::new(paths),
            staged_residency: false,
            memory_contract: None,
            memory_tier: None,
            memory_identity: None,
            active_phase_observer: RefCell::new(None),
            active_decode_tiling: None,
            active_stream_window: None,
        })
    }

    pub(crate) fn is_staged_residency(&self) -> bool {
        self.staged_residency
    }

    /// Create the reloadable phase-staged model without opening resident components.
    pub(crate) fn load_staged(paths: &InstantIdPaths) -> Result<Self> {
        let cfg = DiffusionConfig::sdxl_base();
        Ok(Self {
            tokenizer: None,
            te1: None,
            te2: None,
            unet: None,
            identitynet: None,
            openpose: None,
            resampler: None,
            vae: None,
            sampler: EulerSampler::new_with_dtype(&cfg, true, DTYPE)?,
            alpha_schedule: AlphaSchedule::scaled_linear(
                cfg.num_train_steps,
                cfg.beta_start,
                cfg.beta_end,
            ),
            face: None,
            reference_face_cache: Default::default(),
            pid: None,
            sdxl_root: paths.sdxl_base.clone(),
            reload: InstantIdReload::new(paths),
            staged_residency: true,
            memory_contract: None,
            memory_tier: None,
            memory_identity: None,
            active_phase_observer: RefCell::new(None),
            active_decode_tiling: None,
            active_stream_window: None,
        })
    }

    /// Load and retain the exact request-scoped admission identity for the bespoke MLX route.
    pub fn load_with_memory_context(
        paths: &InstantIdPaths,
        tier: MemoryNumericTier,
        identity: crate::memory_strategy::InstantIdMemoryIdentity,
        context: MemoryRunContext,
    ) -> Result<Self> {
        let load_shape = context.load_shape;
        let offload_policy = if load_shape == mlx_gen::gen_core::LoadShape::DeferredMaterialization
            || matches!(
                context.selection.strategy,
                MemoryStrategy::StagedResidency | MemoryStrategy::BoundedTransformerResidency
            ) {
            mlx_gen::gen_core::OffloadPolicy::Sequential
        } else {
            mlx_gen::gen_core::OffloadPolicy::Resident
        };
        // SC-22667: the LOADED contract prices what this load materializes. `provider_contract`
        // takes only a numeric tier and published `MemoryAssetFacts::default()` — five zeros for a
        // route that holds a whole SDXL base plus the IdentityNet and face IP-Adapter.
        let contract = crate::memory_strategy::provider_contract_for_paths_with_load_shape(
            paths,
            tier,
            offload_policy,
            load_shape,
        );
        crate::memory_strategy::validate_context(&contract, tier, &identity, &context)?;
        let staged_residency =
            contract.engages(context.selection.strategy, MemoryStrategy::StagedResidency);
        let mut model = if staged_residency {
            Self::load_staged(paths)?
        } else {
            Self::load(paths)?
        };
        model.memory_contract = Some(contract);
        model.memory_tier = Some(tier);
        model.memory_identity = Some(identity);
        Ok(model)
    }

    /// Revalidate the exact route/geometry handshake and create the cleanup-owning Metal handle.
    /// Its `Drop` path evaluates pending work and clears request-local MLX allocations.
    pub fn prepare_memory_execution(
        &mut self,
        context: &MemoryRunContext,
        identity: &crate::memory_strategy::InstantIdMemoryIdentity,
        req: &InstantIdRequest,
        route: crate::memory_strategy::InstantIdRoute,
    ) -> Result<MemoryRunHandle<'static>> {
        let loaded_identity = self.memory_identity.as_ref().ok_or_else(|| {
            Error::Msg("instantid: model was not loaded with a memory context".into())
        })?;
        let tier = self
            .memory_tier
            .ok_or_else(|| Error::Msg("instantid: loaded model lost its numeric tier".into()))?;
        let contract = self
            .memory_contract
            .clone()
            .ok_or_else(|| Error::Msg("instantid: loaded model lost its memory contract".into()))?;
        if loaded_identity != identity || identity.route != route {
            return Err(Error::Msg(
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
            return Err(Error::Msg(
                "instantid: request geometry/PiD route changed after admission".into(),
            ));
        }
        crate::memory_strategy::validate_context(&contract, tier, identity, context)?;
        let staged = contract.engages(context.selection.strategy, MemoryStrategy::StagedResidency);
        let next_decode_tiling = if contract
            .engages(context.selection.strategy, MemoryStrategy::BoundedDecode)
            && !req.use_pid
        {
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
            Some(mlx_gen::tiling::TilingConfig::spatial_only(
                edge as i32,
                overlap as i32,
            ))
        } else {
            None
        };
        let next_stream_window = if contract.engages(
            context.selection.strategy,
            MemoryStrategy::BoundedTransformerResidency,
        ) {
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
        self.active_stream_window = next_stream_window;
        if staged != self.staged_residency || stream_changed {
            if staged {
                self.staged_residency = true;
                self.release_all_staged_components()?;
            } else {
                if stream_changed && self.unet.is_some() {
                    drop_resident_component(&mut self.unet);
                    mlx_gen::residency::drain_allocator_cache();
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
        let plan = mlx_gen::request_scope::MlxExecutionPlan::from_contract(
            crate::memory_strategy::PROVIDER_ID,
            &contract,
            context,
        )?
        .with_transformer_blocks(70)?;
        let shared = Rc::new(SharedPhaseObserver {
            observer: RefCell::new(Box::new(
                PreparedExecutionObserver::owned(plan.execution.clone()).with_decode_validator(
                    |use_pid, edge, overlap| {
                        if use_pid {
                            if edge != 2048
                                || overlap != mlx_gen_pid::budget::DEFAULT_TILE_OVERLAP as u32
                            {
                                return Err(mlx_gen::gen_core::Error::Unsupported(format!(
                                    "instantid: PiD decode tile geometry ({edge}, {overlap}) is outside published domain"
                                )));
                            }
                            return Ok(());
                        }
                        if !crate::memory_strategy::DECODE_TILE_EDGES.contains(&edge)
                            || overlap != crate::memory_strategy::DECODE_OVERLAP
                        {
                            return Err(mlx_gen::gen_core::Error::Unsupported(format!(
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
        *self.active_phase_observer.borrow_mut() = Some(Rc::clone(&shared));
        let reset = ActiveObserverReset(Rc::clone(&shared));
        let handle = plan.into_handle_with_action(move |_outcome| {
            reset.0.active.set(false);
            reset.0.phase.set(None);
            mlx_gen::request_scope::mlx_device_cleanup()
        });
        Ok(handle)
    }

    /// Attach the OpenPose ControlNet for pose mode (sc-3117) — a stock diffusers SDXL ControlNet
    /// (`xinsir/controlnet-openpose-sdxl-1.0`), loaded via the same generic [`load_controlnet`] as
    /// IdentityNet (no conversion). Required by [`generate_pose`](Self::generate_pose). Call after
    /// [`load`](Self::load); call before [`quantize`](Self::quantize) so it quantizes with the stack.
    pub fn with_openpose(mut self, openpose: &WeightsSource) -> Result<Self> {
        self.reload.openpose = Some(openpose.clone());
        if !self.staged_residency {
            self.openpose = Some(load_controlnet(openpose, DTYPE)?);
        }
        Ok(self)
    }

    /// Attach the native face-analysis stack (SCRFD detector + ArcFace embedder) so [`Self::generate`] can
    /// take a raw reference image. Weights come from `tools/convert_scrfd.py` / `convert_glintr100.py`.
    pub fn with_face(mut self, scrfd: &Weights, arcface: &Weights) -> Result<Self> {
        if self.staged_residency {
            return Err(Error::Msg(
                "instantid: staged residency requires with_face_paths so the face stack is reloadable"
                    .into(),
            ));
        }
        self.reference_face_cache = Default::default();
        self.face = Some(load_face_analysis(scrfd, arcface)?);
        Ok(self)
    }

    /// Attach reloadable face-analysis sources. This is the required seam for staged residency.
    pub fn with_face_paths(
        mut self,
        scrfd: &std::path::Path,
        arcface: &std::path::Path,
    ) -> Result<Self> {
        self.reference_face_cache = Default::default();
        self.reload.face_paths = Some((scrfd.to_path_buf(), arcface.to_path_buf()));
        if !self.staged_residency {
            let scrfd_weights = Weights::from_file(scrfd)?;
            let arcface_weights = Weights::from_file(arcface)?;
            self.face = Some(load_face_analysis(&scrfd_weights, &arcface_weights)?);
        }
        Ok(self)
    }

    /// Attach the optional PiD super-resolving decoder (epic 7840, sc-8370). `pid` is the same
    /// [`PidWeights`] load-spec the registry SDXL provider consumes (`LoadSpec::pid`): a
    /// `WeightsSource::File` converted `sdxl` student checkpoint + a `WeightsSource::Dir` Gemma-2
    /// caption-encoder snapshot. InstantID composes the SDXL VAE, so it loads the **same** `sdxl`
    /// backbone tag — there is no InstantID-specific PiD checkpoint. After this, a request with
    /// `use_pid = true` decodes through the student (4× SR → 2K/4K) instead of the native VAE; without
    /// it, `use_pid` errors loudly (the engine never silently falls back). Call after [`load`](Self::load).
    pub fn with_pid(mut self, pid: &PidWeights) -> Result<Self> {
        self.reload.pid = Some(pid.clone());
        if !self.staged_residency {
            self.pid = Some(PidEngine::from_spec(pid, PID_BACKBONE)?);
        }
        Ok(self)
    }

    /// Mint the per-generation PiD decoder when the request opted in (`use_pid`) and a student is
    /// loaded; `None` keeps the native VAE decode. Errors loudly if `use_pid` is set without a prior
    /// [`with_pid`](Self::with_pid) (never a silent VAE fallback — matches the registry SDXL provider's
    /// `resolve_pid_decoder` contract). InstantID runs a full denoise (no `from_ldm` early-stop), so the
    /// latent sits at the clean σ=0; the prompt is the PiD caption and the seed comes from the request.
    fn pid_decoder_for(&self, req: &InstantIdRequest) -> Result<Option<PidDecoder>> {
        if !req.use_pid {
            return Ok(None);
        }
        let engine = self.pid.as_ref().ok_or_else(|| {
            Error::Msg(
                "instantid: use_pid was requested but no PiD decoder is loaded (call with_pid)"
                    .into(),
            )
        })?;
        // Route through the shared PiD mint seam (F-149) so the F-013 budget guard + sc-10087 watchdog
        // tiling travel here too — InstantID validates only multiple-of-8 dims, so a 1536² request
        // super-resolves at 6144² and MUST tile or refuse rather than run one whole-image forward into a
        // Metal watchdog abort / OOM. Clean σ=0 (full denoise, no from_ldm early-stop); the request cancel
        // is threaded in for the per-step contract (F-006). InstantID shares `mlx_gen::Error`, so the
        // pid crate's `Result` bridges with a bare `?`.
        Ok(Some(mint_planned_decoder(
            engine,
            "instantid",
            &req.prompt,
            req.width,
            req.height,
            0.0,
            req.seed,
            req.cancel.clone(),
        )?))
    }

    /// Quantize the stack to `bits` (8 or 4) — Q8/Q4 (sc-3116), the same scope as the SDXL provider
    /// (sc-2641): the UNet (with the now-installed face IP K/V pairs), both CLIP text encoders, and the
    /// IdentityNet ControlNet. The face **Resampler** stays fp16 (tiny, runs once per generation) and
    /// the **VAE** stays f32. Call after [`load`](Self::load) (so the IP pairs quantize with the UNet),
    /// before [`with_face`](Self::with_face).
    pub fn quantize(mut self, bits: i32) -> Result<Self> {
        // F-144 (sc-11129): reject a requested-vs-packed tier mismatch before quantizing. `quantize()`
        // silently no-ops on an already-packed U-Net, so a Q4 request over a pre-quantized Q8 snapshot
        // would serve Q8 with no diagnostic. Reuses the SDXL-family marker check on the base snapshot
        // (the U-Net `unet/config.json` is the representative heavy component).
        mlx_gen::quant::needs_load_time_quant(&self.sdxl_root, "unet", bits, "instantid")?;
        self.reload.quant_bits = Some(bits);
        if self.staged_residency {
            return Ok(self);
        }
        self.unet
            .as_mut()
            .ok_or_else(|| Error::Msg("instantid: UNet is not resident".into()))?
            .quantize(bits)?;
        self.te1
            .as_mut()
            .ok_or_else(|| Error::Msg("instantid: CLIP-L is not resident".into()))?
            .quantize(bits)?;
        self.te2
            .as_mut()
            .ok_or_else(|| Error::Msg("instantid: CLIP-bigG is not resident".into()))?
            .quantize(bits)?;
        self.identitynet
            .as_mut()
            .ok_or_else(|| Error::Msg("instantid: IdentityNet is not resident".into()))?
            .quantize(bits)?;
        if let Some(op) = &mut self.openpose {
            op.quantize(bits)?;
        }
        Ok(self)
    }

    /// Detect the largest face in `img` (RGB `u8` HWC, `h×w`) and return it (bbox + 5 kps + 512-d
    /// embedding). Requires [`with_face`](Self::with_face).
    pub fn largest_face(&mut self, img: &[u8], h: usize, w: usize) -> Result<Face> {
        self.prepare_conditioning_phase()?;
        let result = largest_face_from(self.face.as_ref(), img, h, w);
        self.release_conditioning_components();
        result
    }

    // Each generation attempt retains its existing device admission and report. Only the host
    // reference face may be reused, so a staged face stack need not reload for each angle/pose.
    fn reference_face(&mut self, reference: &Image, width: u32, height: u32) -> Result<Face> {
        let mut cache = std::mem::take(&mut self.reference_face_cache);
        let result = cache.prepare(reference, width, height, |canvas| {
            self.largest_face(
                &canvas.pixels,
                canvas.height as usize,
                canvas.width as usize,
            )
        });
        self.reference_face_cache = cache;
        result
    }

    /// Generate one identity image with observations from this exact provider attempt.
    pub fn generate_with_execution_report(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<CompletedGeneration> {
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
    ) -> mlx_gen::gen_core::Result<CompletedGeneration> {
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
    ) -> mlx_gen::gen_core::Result<CompletedGeneration> {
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
    ) -> mlx_gen::gen_core::Result<CompletedGeneration> {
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
    ) -> mlx_gen::gen_core::Result<CompletedGeneration> {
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
    ) -> mlx_gen::gen_core::Result<CompletedGeneration> {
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
    ) -> mlx_gen::gen_core::Result<CompletedGeneration> {
        capture_instantid_action(
            &req.cancel,
            "instantid/restore_face",
            self.reload.paths.adapters.len(),
            on_progress,
            |progress| {
                mlx_gen::image_execution::unavailable(
                "instantid_restore_base_identity_unobserved",
                "face restoration composites a caller-supplied base image without its execution identity",
                "base_image_execution",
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

    /// **Multi-view angle generation** (sc-3117): rotate the reference identity to a named view from
    /// the canonical [`kps::VIEW_ANGLE_KPS`] pack. The reference supplies *identity* (its ArcFace
    /// embedding); the pack supplies the IdentityNet *pose* (the view-angle landmarks). The canvas is
    /// **square** (`req.width` is the side; the pack kps are normalized to a square — the sc-2009
    /// kps-distortion rule). `req.height` is ignored (forced to the side). Requires
    /// [`with_face`](Self::with_face); errors on an unknown `view_angle`.
    pub fn generate_angle(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        view_angle: &str,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let side = req.width;
        let view = kps::view_angle_kps(view_angle, side).ok_or_else(|| {
            Error::Msg(format!(
                "instantid: unknown view angle {view_angle:?} (see VIEW_ANGLE_KPS)"
            ))
        })?;
        // Identity from the reference (letterboxed to the square canvas).
        let face = self.reference_face(reference, side, side)?;
        let kps: Vec<(f32, f32)> = view.to_vec();
        let sq = InstantIdRequest {
            width: side,
            height: side,
            ..req.clone()
        };
        self.generate_with(&sq, &face.embedding, &kps, on_progress)
    }

    /// **Multi-view angle generation from caller-supplied landmarks** (sc-4425): the data-driven
    /// sibling of [`Self::generate_angle`]. Identical pipeline and square-canvas contract, but the 5-point
    /// kps come from the caller (`kps_norm`, normalized to a square `0.0..=1.0`) instead of the
    /// canonical [`kps::VIEW_ANGLE_KPS`] table. This lets SceneWorks own the angle/framing presets
    /// (built-in plus user-defined) so the engine no longer needs a hardcoded angle table. The
    /// reference supplies *identity* (its ArcFace embedding) while `kps_norm` supplies the IdentityNet
    /// pose/framing. The canvas is **square** (`req.width` is the side; `req.height` is forced to the
    /// side, per the sc-2009 kps-distortion rule). Requires [`with_face`](Self::with_face).
    pub fn generate_with_kps(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        kps_norm: &[(f32, f32)],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        validate_kps(kps_norm)?;
        let side = req.width;
        // Scale the normalized landmarks to square-canvas pixels (mirrors `kps::view_angle_kps`).
        let kps: Vec<(f32, f32)> = kps_norm
            .iter()
            .map(|(x, y)| (x * side as f32, y * side as f32))
            .collect();
        // Identity from the reference (letterboxed to the square canvas).
        let face = self.reference_face(reference, side, side)?;
        let sq = InstantIdRequest {
            width: side,
            height: side,
            ..req.clone()
        };
        self.generate_with(&sq, &face.embedding, &kps, on_progress)
    }

    /// F-024: validate the public `InstantIdRequest` fields the struct API exposes (it is not a
    /// `Generator`, so `Capabilities::validate_request` never runs). `steps == 0` builds an empty
    /// schedule and the pipeline VAE-decodes pure scaled noise as a "successful" image (the F-073
    /// failure SDXL rejects); non-multiple-of-8 / zero dims fail deep in convs. Mirror the SDXL
    /// `Capabilities` floor: steps ≥ 1, positive multiple-of-8 dims.
    fn validate_request_params(req: &InstantIdRequest) -> Result<()> {
        if req.steps == 0 {
            return Err(Error::Msg(
                "instantid: steps must be >= 1 (0 decodes pure noise as a success)".into(),
            ));
        }
        if req.width == 0 || req.height == 0 {
            return Err(Error::Msg(format!(
                "instantid: width and height must be positive, got {}x{}",
                req.width, req.height
            )));
        }
        if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
            return Err(Error::Msg(format!(
                "instantid: width and height must be multiples of {SIZE_MULTIPLE} (SDXL UNet/VAE), got {}x{}",
                req.width, req.height
            )));
        }
        Ok(())
    }

    /// Core generate from a precomputed ArcFace `embedding` (512-d) and 5 `kps` (output-canvas pixel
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
        // Honor the engine cancellation contract (sc-4380 / F-096): bail before any tensor work.
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        Self::validate_request_params(req)?;
        if embedding.len() != 512 {
            return Err(Error::Msg(format!(
                "instantid: ArcFace embedding must be 512-d, got {}",
                embedding.len()
            )));
        }
        validate_kps(kps)?;
        self.prepare_conditioning_phase()?;
        let cfg_on = req.guidance > 1.0;

        // Conditioning draws no RNG; global MLX seeding happens atomically inside
        // `run_identity_denoise` under `mlx_gen::with_global_rng_trajectory` (B3 / PIPE-14).
        // sc-20528: a prompt past CLIP's 77-token context is split into windows (one request-wide
        // count, both CFG rows aligned), not truncated — the same path `mlx_gen_sdxl::Sdxl::generate`
        // and the candle `SdxlConditioner` take. A request whose rows both fit is a single window,
        // which is the pre-sc-20528 encoding unchanged.
        let (conditioning, pooled, nag_negative) = self.encode_text(req, cfg_on)?;
        let time_ids = text_time_ids(pooled.shape()[0]);

        // Face tokens via the Resampler (CFG positive-first; uncond = Resampler(zeros)).
        let face_tokens = self.face_tokens(embedding, cfg_on)?; // [B, 16, 2048]

        let mut encoded = vec![&conditioning, &pooled, &time_ids, &face_tokens];
        encoded.extend(nag_negative.as_ref());
        self.finish_conditioning_phase(&encoded)?;

        // kps control image (sc-3111) → IdentityNet ControlContext.
        let kps_image = kps::draw_kps(req.width, req.height, kps)?;
        let latents = {
            let control_ctx = self.control_ctx(
                Self::require(&self.identitynet, "IdentityNet")?,
                &kps_image,
                req.width,
                req.height,
                req.controlnet_scale,
                cfg_on,
            )?;
            self.run_identity_denoise(
                req,
                req.width,
                req.height,
                std::slice::from_ref(&control_ctx),
                &conditioning,
                &pooled,
                &time_ids,
                &face_tokens,
                req.ip_adapter_scale,
                nag_negative.as_ref(),
                on_progress,
            )?
        };
        self.finish_denoise_phase(&latents, req.use_pid)?;
        on_progress(Progress::Decoding);
        // Decode the final latent: the native SDXL VAE by default, or the `sdxl` PiD student (4× SR)
        // when this generation opted in (`req.use_pid`) and `with_pid` loaded one (epic 7840, sc-8370).
        let pid_decoder = self.pid_decoder_for(req)?;
        let pid_ref = pid_decoder.as_ref().map(|d| d as &dyn LatentDecoder);
        let image = mlx_gen_sdxl::decode_image_tiled(
            Self::require(&self.vae, "VAE")?,
            &latents,
            pid_ref,
            self.active_decode_tiling.as_ref(),
            Some(&req.cancel),
        )?;
        self.release_decode_components()?;
        Ok(image)
    }

    /// Encode the prompt for one render: the `[prompt, negative]` CFG batch, the single prompt row
    /// with CFG off, or — with NAG — the prompt row plus the NAG negative prompt's row, returned
    /// separately as the U-Net text cross-attention's negative text. Pooled text stays positive.
    /// NAG replaces CFG and is refused with it.
    fn encode_text(
        &self,
        req: &InstantIdRequest,
        cfg_on: bool,
    ) -> Result<(Array, Array, Option<Array>)> {
        if req.nag.is_some() && cfg_on {
            return Err(Error::Unsupported(
                "instantid: NAG requires classifier-free guidance off (guidance 1.0)".into(),
            ));
        }
        // sc-20528: a prompt past CLIP's 77-token context is split into windows (one request-wide
        // count, both rows aligned), not truncated.
        let second_row = match &req.nag {
            Some(config) => Some(config.negative_prompt.as_str()),
            None if cfg_on => Some(req.negative.as_str()),
            None => None,
        };
        let tokens = Self::require(&self.tokenizer, "tokenizer")?
            .tokenize_windows(&req.prompt, second_row)?;
        let (conditioning, pooled) = encode_conditioning_windows(
            Self::require(&self.te1, "CLIP-L")?,
            Self::require(&self.te2, "CLIP-bigG")?,
            &tokens,
        )?;
        if req.nag.is_none() {
            return Ok((conditioning, pooled, None));
        }
        let row = |a: &Array, k: i32| -> Result<Array> {
            Ok(a.take_axis(Array::from_slice(&[k], &[1]), 0)?)
        };
        Ok((
            row(&conditioning, 0)?,
            row(&pooled, 0)?,
            Some(row(&conditioning, 1)?),
        ))
    }

    /// Run the InstantID dual-conditioning denoise — the bespoke ancestral default (byte-exact N1) or,
    /// when the request names a curated sampler/scheduler (epic 7114, sc-7297), the additive
    /// k-diffusion [`denoise_curated`] over the SDXL [`DiscreteModelSampling`]. BOTH carry the SAME dual
    /// conditioning (IdentityNet residuals via `controls` + the face IP `face_tokens`), so a curated
    /// name only swaps the integrator; `euler_ancestral` (the default) and no curated knob stay on the
    /// vendored ancestral loop. `controls` is one branch for [`Self::generate_with`], two (IdentityNet +
    /// OpenPose) for pose mode — `denoise_ip_multi_control` with a single branch is bit-identical to the
    /// historical `denoise_ip_control`, so the default path is unchanged.
    #[allow(clippy::too_many_arguments)]
    fn run_identity_denoise(
        &self,
        req: &InstantIdRequest,
        width: u32,
        height: u32,
        controls: &[ControlContext],
        conditioning: &Array,
        pooled: &Array,
        time_ids: &Array,
        face_tokens: &Array,
        ip_scale: f32,
        nag_negative: Option<&Array>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        mlx_gen::image_execution::policy_debug(
            "instantid.quantize_requested_bits",
            &self.reload.quant_bits,
        );
        mlx_gen::image_execution::policy_debug(
            "instantid.staged_residency",
            &self.staged_residency,
        );
        mlx_gen::image_execution::policy_debug(
            "instantid.adapter_count",
            &self.reload.paths.adapters.len(),
        );
        mlx_gen::image_execution::policy_debug("instantid.control_branches", &controls.len());
        mlx_gen::image_execution::policy_debug("instantid.pid_decode", &req.use_pid);
        let sampler_name = req.sampler.as_deref().unwrap_or("euler_ancestral");
        let scheduler_curated = req
            .scheduler
            .as_deref()
            .and_then(Scheduler::from_name)
            .is_some();
        // A curated solver name (other than the bespoke `euler_ancestral` default) OR a non-`discrete`
        // scheduler routes to the additive k-diffusion path; everything else stays byte-exact ancestral
        // (the N1 default gate). Mirrors `mlx_gen_sdxl::Sdxl::generate`'s `use_curated` decision.
        let sampler_curated =
            Solver::from_name(sampler_name).is_some() && sampler_name != "euler_ancestral";
        // B3 / PIPE-14: InstantID seeds MLX's process-global RNG and draws initial + ancestral
        // step noise lazily. Serialize the whole trajectory (seed → draws → materialization) on
        // the shared MLX global-RNG gate so concurrent requests cannot interleave seeds/draws.
        let forward_plan = mlx_gen_sdxl::plan::SdxlForwardPlan::UNBOUNDED
            .with_window(self.active_stream_window.map(|size| {
                mlx_gen_sdxl::plan::SdxlBlockWindow {
                    size,
                    cancel: &req.cancel,
                }
            }))
            // NAG binds to the U-Net's text cross-attention only; the IdentityNet/OpenPose branches
            // build their own plan without it and the face IP tokens stay a separate, unguided term.
            .with_nag(
                req.nag
                    .as_ref()
                    .zip(nag_negative)
                    .map(|(config, negative)| mlx_gen_sdxl::plan::SdxlNag { negative, config }),
            );
        mlx_gen::with_global_rng_trajectory(|| -> Result<Array> {
            let latents = if sampler_curated || scheduler_curated {
                // Curated unified-sampler path (epic 7114, sc-7297): k-diffusion VE-σ sampling over the SDXL
                // `DiscreteModelSampling`. The latents live in raw σ-space (`ε·σ_max`); `denoise_curated`
                // applies the IdentityNet residuals (`controls`) + face IP tokens (`ip`/`control_encoder`)
                // each step, exactly as the ancestral loop does — so identity conditioning is unchanged, only
                // the integrator differs. Seeded so the first draw is the init noise (mirrors the SDXL crate).
                let ms = DiscreteModelSampling::sdxl(&self.alpha_schedule);
                let sched = req
                    .scheduler
                    .as_deref()
                    .and_then(Scheduler::from_name)
                    .unwrap_or(Scheduler::Normal);
                let sigmas = schedule_sigmas(sched, &ms, req.steps);
                let latent_shape = [1, (height / 8) as i32, (width / 8) as i32, 4];
                mlx_rs::random::seed(req.seed)?;
                let noise = mlx_rs::random::normal::<f32>(&latent_shape, None, None, None)?;
                let init = multiply(&noise, scalar(sigmas[0]))?;
                let span = 0..sigmas.len().saturating_sub(1);
                let preview = mlx_gen::PreviewSink::default();
                mlx_gen::image_execution::with_primary_seed(req.seed, || {
                    mlx_gen_sdxl::pipeline::denoise_curated_planned(
                        Self::require(&self.unet, "UNet")?,
                        Some(sampler_name),
                        &ms,
                        &sigmas,
                        std::slice::from_ref(&span),
                        None,
                        init,
                        conditioning,
                        pooled,
                        time_ids,
                        req.guidance,
                        req.seed,
                        &req.cancel,
                        on_progress,
                        &preview,
                        controls,
                        Some((face_tokens, ip_scale)),
                        Some(face_tokens),
                        forward_plan,
                    )
                })?
            } else {
                // Bespoke ancestral default (byte-exact N1): InstantID's production EulerAncestral over the
                // seeded prior, dual conditioning via `denoise_ip_multi_control` (routed through
                // `mlx_gen_sdxl::SdxlDiscreteDriver`).
                let prior = seeded_prior(&self.sampler, req.seed, width, height)?;
                let ancestral =
                    AncestralEuler::new(&self.sampler, req.steps, self.sampler.max_time())?;
                let d = Denoiser::with_plan(
                    Self::require(&self.unet, "UNet")?,
                    &ancestral,
                    forward_plan,
                );
                mlx_gen::image_execution::with_primary_seed(req.seed, || {
                    denoise_ip_multi_control(
                        &d,
                        prior,
                        conditioning,
                        pooled,
                        time_ids,
                        req.guidance,
                        &req.cancel,
                        on_progress,
                        controls,
                        face_tokens,
                        face_tokens,
                        ip_scale,
                    )
                })?
            };
            // Materialize lazy MLX RNG draws before releasing the global-RNG trajectory lease.
            mlx_gen::exec_policy::materialize(&latents)?;
            Ok(latents)
        })
    }

    /// Build the CFG-batched face tokens from a 512-d ArcFace `embedding` (positive-first; the uncond
    /// row is `Resampler(zeros)` — the reference's zero-embed-through-Resampler, not literal zeros).
    fn face_tokens(&self, embedding: &[f32], cfg_on: bool) -> Result<Array> {
        let embed = Array::from_slice(embedding, &[1, 1, 512]).as_dtype(DTYPE)?;
        // The Resampler input — positive embed, plus (under CFG) the zero-embed uncond row stacked
        // along the batch — NOT a single positive projection, despite the historical `proj_in` name
        // (F-079).
        let resampler_input = if cfg_on {
            let z = zeros::<f32>(&[1, 1, 512])?.as_dtype(DTYPE)?;
            concatenate_axis(&[&embed, &z], 0)?
        } else {
            embed
        };
        Self::require(&self.resampler, "face resampler")?.forward(&resampler_input)
        // [B, 16, 2048]
    }

    /// Build a [`ControlContext`] for a control image: rasterized image → `[0,1]` NHWC, cast to the
    /// compute dtype, CFG-batched (the negative pass sees the same control image, matching the
    /// reference's duplicated control batch).
    fn control_ctx<'a>(
        &self,
        controlnet: &'a ControlNet,
        image: &Image,
        width: u32,
        height: u32,
        scale: f32,
        cfg_on: bool,
    ) -> Result<ControlContext<'a>> {
        let c = preprocess_control_image(image, width, height)?.as_dtype(DTYPE)?;
        let control_image = if cfg_on {
            concatenate_axis(&[&c, &c], 0)?
        } else {
            c
        };
        Ok(ControlContext {
            // Precompute the step-invariant conditioning embedding once per run (F-069).
            cond_embed: controlnet.embed_cond(&control_image)?,
            controlnet,
            scale,
        })
    }

    /// **Pose mode** (sc-3117): generate the character in one library pose on a square canvas. The
    /// OpenPose skeleton (rendered from the pre-supplied `keypoints`) drives the body pose, while
    /// IdentityNet and the face IP tokens anchor the face when the head is visible. The reference
    /// supplies *identity* (its ArcFace embedding); the face landmarks are re-placed at the pose head.
    ///
    /// `req.width` is the square side (`req.height` ignored — the OpenPose/kps control images are
    /// square-canonical, the kps-distortion rule). Requires [`with_face`](Self::with_face) +
    /// [`with_openpose`](Self::with_openpose). The face-restoration pass (sc-3380) is a separate step.
    pub fn generate_pose(
        &mut self,
        req: &InstantIdRequest,
        reference: &Image,
        keypoints: &[BodyPoint],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let side = req.width;
        // Identity from the reference (letterboxed to the square canvas).
        let face = self.reference_face(reference, side, side)?;
        // Place the reference's 5 face landmarks at the pose's head position (when the head is
        // visible). `None` ⇒ a back/occluded view: the no-face branch zeroes IdentityNet + IP.
        let face_kps = openpose::face_box_from_keypoints(keypoints)
            .map(|(cx, cy, face_h_frac)| self.place_face_kps(&face, cx, cy, face_h_frac, side));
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

    /// Re-place the reference's 5-point face landmarks at a pose's head box. Mirrors
    /// `instantid_adapter.py::_run_pose` + `_normalized_kps`: normalize the reference kps to its
    /// detected bbox, then scale/translate to the head box `(cx, cy)` (normalized canvas coords) at
    /// height `face_h_frac` of the canvas, preserving the face aspect. Returns canvas-pixel coords.
    fn place_face_kps(
        &self,
        face: &Face,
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

    /// Core pose-mode generate (face-stack-independent): MultiControlNet over `[IdentityNet(face_kps),
    /// OpenPose(skeleton)]` with the face IP tokens. A `Some` `face_kps` (head visible) drives
    /// IdentityNet and the IP tokens at the request scales; `None` (back/occluded) zeroes IdentityNet
    /// and the IP tokens and boosts OpenPose to `max(openpose_scale, 0.85)`, matching
    /// `instantid_adapter.py:424-426`. `req.width` is the square side; requires
    /// [`with_openpose`](Self::with_openpose).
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
        // Honor the engine cancellation contract (sc-4380 / F-096): bail before any tensor work.
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        Self::validate_request_params(req)?;
        if embedding.len() != 512 {
            return Err(Error::Msg(format!(
                "instantid: ArcFace embedding must be 512-d, got {}",
                embedding.len()
            )));
        }
        if let Some(kps) = face_kps {
            validate_kps(kps)?;
        }
        self.prepare_conditioning_phase()?;
        let side = req.width;
        let cfg_on = req.guidance > 1.0;

        // Conditioning draws no RNG; global MLX seeding happens atomically inside
        // `run_identity_denoise` under `mlx_gen::with_global_rng_trajectory` (B3 / PIPE-14).
        // sc-20528: a prompt past CLIP's 77-token context is split into windows (one request-wide
        // count, both CFG rows aligned), not truncated — the same path `mlx_gen_sdxl::Sdxl::generate`
        // and the candle `SdxlConditioner` take. A request whose rows both fit is a single window,
        // which is the pre-sc-20528 encoding unchanged.
        let (conditioning, pooled, nag_negative) = self.encode_text(req, cfg_on)?;
        let time_ids = text_time_ids(pooled.shape()[0]);
        let face_tokens = self.face_tokens(embedding, cfg_on)?;

        let mut encoded = vec![&conditioning, &pooled, &time_ids, &face_tokens];
        encoded.extend(nag_negative.as_ref());
        self.finish_conditioning_phase(&encoded)?;

        let openpose = self.openpose.as_ref().ok_or_else(|| {
            Error::Msg("instantid: pose mode needs the OpenPose ControlNet (with_openpose)".into())
        })?;

        // OpenPose skeleton control image (sc-3379), always at the requested pose scale.
        let skeleton = openpose::draw_bodypose(side, side, keypoints, STICKWIDTH);

        // Face landmark control image + per-branch scales. No visible face ⇒ blank kps, IdentityNet +
        // IP zeroed, OpenPose boosted (the shared seed/prompt carry hair/wardrobe continuity).
        let (face_image, id_scale, op_scale, ip_scale) = match face_kps {
            Some(kps) => (
                kps::draw_kps(side, side, kps)?,
                req.controlnet_scale,
                req.openpose_scale,
                req.ip_adapter_scale,
            ),
            None => (
                Image {
                    width: side,
                    height: side,
                    pixels: vec![0u8; (side as usize) * (side as usize) * 3],
                },
                0.0,
                req.openpose_scale.max(NO_FACE_OPENPOSE_FLOOR),
                0.0,
            ),
        };
        mlx_gen::image_execution::policy_debug("instantid.pose_face_visible", &face_kps.is_some());
        // MultiControlNet branch order matches the reference: [IdentityNet(kps), OpenPose(skeleton)].
        let latents = {
            let id_ctx = self.control_ctx(
                Self::require(&self.identitynet, "IdentityNet")?,
                &face_image,
                side,
                side,
                id_scale,
                cfg_on,
            )?;
            let op_ctx = self.control_ctx(openpose, &skeleton, side, side, op_scale, cfg_on)?;
            let controls = [id_ctx, op_ctx];
            self.run_identity_denoise(
                req,
                side,
                side,
                &controls,
                &conditioning,
                &pooled,
                &time_ids,
                &face_tokens,
                ip_scale,
                nag_negative.as_ref(),
                on_progress,
            )?
        };
        self.finish_denoise_phase(&latents, req.use_pid)?;
        on_progress(Progress::Decoding);
        // Decode the final latent: the native SDXL VAE by default, or the `sdxl` PiD student (4× SR)
        // when this generation opted in (`req.use_pid`) and `with_pid` loaded one (epic 7840, sc-8370).
        let pid_decoder = self.pid_decoder_for(req)?;
        let pid_ref = pid_decoder.as_ref().map(|d| d as &dyn LatentDecoder);
        let image = mlx_gen_sdxl::decode_image_tiled(
            Self::require(&self.vae, "VAE")?,
            &latents,
            pid_ref,
            self.active_decode_tiling.as_ref(),
            Some(&req.cancel),
        )?;
        self.release_decode_components()?;
        Ok(image)
    }

    /// **Face-restoration pass** (sc-3380): ADetailer-style identity recovery at full-body framing.
    /// Detect the largest face in `base`, crop it with `1.9×` padding, re-render that crop through the
    /// InstantID pipe (IdentityNet only — the OpenPose branch is a no-op at restore time, so this is
    /// the single-control [`Self::generate_with`] path) with the reference `embedding`, then paste it back
    /// with a feathered elliptical mask. Recovers ArcFace identity from ~0.38 to ~0.88 at full-body
    /// framing. A no-op (returns `base` unchanged) when no face is found or the crop is degenerate.
    ///
    /// `req.prompt` is the restore prompt — pass [`FACE_RESTORE_PROMPT`] (gender-neutral) or a
    /// character-specific one; `req.width` is the (square) re-render side (1024 in production). The
    /// other request fields (negative, steps, guidance, scales, seed) drive the crop re-render.
    /// Requires [`with_face`](Self::with_face).
    pub fn restore_face(
        &mut self,
        req: &InstantIdRequest,
        base: &Image,
        embedding: &[f32],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // Cancel between phases (sc-4380): the restore re-render is a full second denoise pass.
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        // Only the box/landmarks are used here (the identity embedding is a separate parameter), so
        // detect without embedding any face (F-090).
        self.prepare_conditioning_phase()?;
        let dets = restore_face_detections(self.face.as_ref(), base);
        self.release_conditioning_components();
        let dets = dets?;
        if dets.is_empty() {
            return Ok(base.clone()); // no face to restore — leave the base untouched
        }
        let f = &dets[0]; // detect() sorts largest-first

        // Crop box: a square-ish window around the face center, padded ×1.9, clamped to the image.
        let [x1, y1, x2, y2] = f.bbox;
        let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
        let half = (x2 - x1).max(y2 - y1) * FACE_RESTORE_CROP_PAD / 2.0;
        let a = (cx - half).max(0.0) as usize;
        let b = (cy - half).max(0.0) as usize;
        let c = (cx + half).min(base.width as f32) as usize;
        let d = (cy + half).min(base.height as f32) as usize;
        let (crop_w, crop_h) = (c.saturating_sub(a), d.saturating_sub(b));
        if crop_w < 16 || crop_h < 16 {
            return Ok(base.clone()); // degenerate crop — skip
        }

        // Re-place the detected face's 5 kps into the crop, scaled to the square re-render side.
        let side = req.width;
        let (sx, sy) = (side as f32 / crop_w as f32, side as f32 / crop_h as f32);
        let kps: Vec<(f32, f32)> = f
            .kps
            .iter()
            .map(|&[kx, ky]| ((kx - a as f32) * sx, (ky - b as f32) * sy))
            .collect();

        // Re-render the crop (IdentityNet only) imposing the reference identity, then downscale back.
        // Force the native VAE here regardless of the caller's `use_pid` (epic 7840, sc-8370): the
        // paste-back below assumes the re-render is exactly `side×side` (`resize_lanczos_u8` to the
        // crop), but a PiD decode would emit it at 4× — so PiD-decoding the crop would corrupt the
        // resize. The base image keeps whatever decode the top-level generate used.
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
        restore::paste_alpha(&mut out, &small, crop_w, crop_h, a, b, &alpha);
        Ok(out)
    }
}

/// Validate an InstantID face image before consulting the optional face stack. Raw face primitives
/// intentionally accept a larger backing slice, but these InstantID entry points consume a concrete
/// image payload and therefore require non-zero dimensions and exactly one interleaved RGB image.
fn validate_face_rgb(img: &[u8], h: usize, w: usize) -> Result<()> {
    if h == 0 || w == 0 {
        return Err(Error::Msg(format!(
            "instantid: face image has a zero dimension ({h}×{w})"
        )));
    }
    let expected =
        mlx_gen::gen_core::imageops::checked_image_buffer_len(w, h, 3).ok_or_else(|| {
            Error::Msg(format!(
                "instantid: face image RGB buffer size overflows for {h}×{w}"
            ))
        })?;
    if img.len() != expected {
        return Err(Error::Msg(format!(
            "instantid: face image buffer must contain exactly {expected} bytes for {h}×{w}×3, got {}",
            img.len()
        )));
    }
    Ok(())
}

/// Full public `largest_face` boundary implementation, factored so validation ordering is testable
/// without loading the multi-gigabyte diffusion stack.
fn largest_face_from(face: Option<&FaceAnalysis>, img: &[u8], h: usize, w: usize) -> Result<Face> {
    validate_face_rgb(img, h, w)?;
    let face =
        face.ok_or_else(|| Error::Msg("instantid: face stack not attached (with_face)".into()))?;
    let dets = face.detect(img, h, w)?;
    if dets.is_empty() {
        return Err(Error::Msg(
            "instantid: no face detected in the reference".into(),
        ));
    }
    face.embed(img, h, w, &dets[0])
}

/// Validation + detect-only prefix of the public `restore_face` path.
fn restore_face_detections(
    face: Option<&FaceAnalysis>,
    image: &Image,
) -> Result<Vec<mlx_gen_face::Detection>> {
    let (w, h) = (image.width as usize, image.height as usize);
    validate_face_rgb(&image.pixels, h, w)?;
    let face =
        face.ok_or_else(|| Error::Msg("instantid: face stack not attached (with_face)".into()))?;
    face.detect(&image.pixels, h, w)
}

fn restored_image_dims(image: &Image) -> (usize, usize) {
    (image.height as usize, image.width as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_report_requires_same_attempt_sampler_and_refuses_unbound_restore() {
        use mlx_gen::gen_core::generator::{ExecutionIdentity, ExecutionRandomness};

        let image = || Image {
            width: 1,
            height: 1,
            pixels: vec![0, 0, 0],
        };
        let cancel = CancelFlag::new();
        let first = capture_instantid_action(&cancel, "instantid/generate", 0, &mut |_| {}, |_| {
            mlx_gen::image_execution::policy_debug("instantid.fixture_controls", &1usize);
            mlx_gen::image_execution::with_primary_seed(7, || {
                mlx_gen::image_execution::sampled_native_from_primary_seed(
                    "euler_ancestral",
                    "native-sampler-scalar-state",
                    DTYPE,
                    &[1.0, 0.0],
                    "mlx-global-normal-initial-v1;subsequent-draws=resolved-sampler-policy",
                );
            });
            Ok(image())
        })
        .unwrap();
        assert!(matches!(
            first.execution,
            ExecutionIdentity::Resolved { .. }
        ));
        let resolved = first.execution.resolved().unwrap();
        assert_eq!(resolved.output_units, 1);
        assert!(matches!(
            &resolved.randomness,
            ExecutionRandomness::Draws { draws, .. }
                if draws.len() == 1 && draws[0].output_index == 0 && draws[0].seed == Some(7)
        ));
        assert_eq!(
            resolved.provider_choices["instantid.direct_route"],
            ExecutionFact::resolved("instantid/generate")
        );

        let missing =
            capture_instantid_action(&cancel, "instantid/generate_pose", 0, &mut |_| {}, |_| {
                Ok(image())
            })
            .unwrap();
        assert!(matches!(
            missing.execution,
            ExecutionIdentity::Unavailable { .. }
        ));

        let adapters =
            capture_instantid_action(&cancel, "instantid/generate", 1, &mut |_| {}, |_| {
                Ok(image())
            })
            .unwrap();
        assert!(matches!(
            adapters.execution,
            ExecutionIdentity::Unavailable { ref reason }
                if reason.code == "instantid_adapter_application_unobserved"
        ));

        let restore =
            capture_instantid_action(&cancel, "instantid/restore_face", 0, &mut |_| {}, |_| {
                mlx_gen::image_execution::unavailable(
                    "instantid_restore_base_identity_unobserved",
                    "base image execution identity was not supplied",
                    "base_image_execution",
                );
                Ok(image())
            })
            .unwrap();
        assert!(matches!(
            restore.execution,
            ExecutionIdentity::Unavailable { ref reason }
                if reason.code == "instantid_restore_base_identity_unobserved"
        ));
    }

    struct RecordingObserver(Rc<RefCell<Vec<String>>>);

    impl PhaseObserver for RecordingObserver {
        fn on_enter_phase(
            &mut self,
            phase: MemoryPhase,
            _identity: &RenderPhaseIdentity,
        ) -> mlx_gen::gen_core::Result<()> {
            self.0.borrow_mut().push(format!("enter:{phase:?}"));
            Ok(())
        }
        fn on_leave_phase(&mut self, phase: MemoryPhase) -> mlx_gen::gen_core::Result<()> {
            self.0.borrow_mut().push(format!("leave:{phase:?}"));
            Ok(())
        }
    }

    #[test]
    fn provider_scope_tracks_conditioning_denoise_decode_and_terminal_cleanup() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let shared = Rc::new(SharedPhaseObserver {
            observer: RefCell::new(Box::new(RecordingObserver(Rc::clone(&events)))),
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
            transition_shared_phase_observer(&active, phase).unwrap();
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
        use mlx_gen::gen_core::{MemoryBehaviorRoute, MemoryMode};

        let tier = crate::memory_strategy::dense_numeric_tier();
        let identity = crate::memory_strategy::InstantIdMemoryIdentity {
            route: crate::memory_strategy::InstantIdRoute::Identity,
            adapter_count: 0,
            use_pid: false,
            face_restore: false,
            artifact_fingerprint: "fixture".into(),
        };
        let contract = crate::memory_strategy::provider_contract(tier);
        let make_context = |strategy| {
            let mut context = mlx_gen::gen_core::standard_memory_behavior_context(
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
        let missing = PathBuf::from("/definitely-missing/instantid");
        let paths = InstantIdPaths {
            sdxl_base: missing.clone(),
            identitynet: WeightsSource::Dir(missing.clone()),
            ip_adapter: missing,
            adapters: Vec::new(),
        };
        let mut model = InstantId::load_with_memory_context(
            &paths,
            tier,
            identity.clone(),
            make_context(MemoryStrategy::StagedResidency),
        )
        .expect("staged construction must not touch weights");
        assert!(model.staged_residency);
        assert!(model.tokenizer.is_none() && model.unet.is_none() && model.vae.is_none());

        let error = model.prepare_memory_execution(
            &make_context(MemoryStrategy::Resident),
            &identity,
            &InstantIdRequest::default(),
            crate::memory_strategy::InstantIdRoute::Identity,
        );
        assert!(error.is_err(), "resident switch must attempt a real reload");
        assert!(model.staged_residency, "failed switch rolls back strategy");
        assert!(model.tokenizer.is_none() && model.unet.is_none() && model.vae.is_none());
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
    fn largest_face_and_restore_face_public_paths_reject_malformed_before_face_stack() {
        for (h, w) in [(0, 0), (0, 2), (3, 0)] {
            let image = Image {
                width: w as u32,
                height: h as u32,
                pixels: Vec::new(),
            };
            for err in [
                largest_face_from(None, &[], h, w).unwrap_err().to_string(),
                restore_face_detections(None, &image)
                    .unwrap_err()
                    .to_string(),
            ] {
                assert!(err.contains("zero dimension"), "{h}×{w}: {err}");
                assert!(!err.contains("not attached"), "{err}");
            }
        }
        let image = Image {
            width: 3,
            height: 2,
            pixels: vec![0; 19],
        };
        for err in [
            largest_face_from(None, &image.pixels, 2, 3)
                .unwrap_err()
                .to_string(),
            restore_face_detections(None, &image)
                .unwrap_err()
                .to_string(),
        ] {
            assert!(err.contains("exactly 18 bytes"), "{err}");
            assert!(!err.contains("not attached"), "{err}");
        }
    }

    #[test]
    fn validate_kps_rejects_short_slices() {
        // F-079: a truncated landmark list from the public seam must return a typed error rather than
        // tripping draw_kps's assert and panicking the worker.
        for len in 0..FACE_KP_COUNT {
            let kps = vec![(0.0f32, 0.0f32); len];
            let err = validate_kps(&kps).unwrap_err().to_string();
            assert!(
                err.contains("need 5 face keypoints"),
                "len {len} got: {err}"
            );
        }
        // Exactly 5 (and more) is accepted.
        assert!(validate_kps(&[(0.0, 0.0); FACE_KP_COUNT]).is_ok());
        assert!(validate_kps(&[(0.0, 0.0); FACE_KP_COUNT + 1]).is_ok());
    }

    #[test]
    fn validate_request_params_pins_size_multiple_stride() {
        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised InstantID
        // image bucket to. Pin the value and mutation-check that a size which is a multiple of 4 (a
        // lower divisor) but not SIZE_MULTIPLE (8) is still rejected with the stride error, and an
        // on-stride size passes.
        assert_eq!(SIZE_MULTIPLE, 8);
        let off_stride = InstantId::validate_request_params(&InstantIdRequest {
            width: 1020, // 255×4 — a multiple of 4 but not SIZE_MULTIPLE
            ..Default::default()
        })
        .unwrap_err()
        .to_string();
        assert!(
            off_stride.contains("multiples of 8"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(InstantId::validate_request_params(&InstantIdRequest {
            width: 1024, // 128×8 — on-stride
            ..Default::default()
        })
        .is_ok());
    }

    #[test]
    fn instantid_global_rng_trajectory_serialization_prevents_cross_thread_interleaving() {
        // B3 / PIPE-14 (weights-free Tier 0): concurrent trajectories using MLX's global RNG
        // under `mlx_gen::with_global_rng_trajectory` (seed -> multi-step draws -> eval) must
        // match single-threaded seeded draws bit-for-bit without cross-thread interleaving.
        fn run_seeded_draws(seed: u64) -> Vec<f32> {
            mlx_gen::with_global_rng_trajectory(|| {
                mlx_rs::random::seed(seed).unwrap();
                let mut acc =
                    mlx_rs::random::normal::<f32>(&[1, 2, 2, 4], None, None, None).unwrap();
                for _ in 0..4 {
                    let step_noise =
                        mlx_rs::random::normal::<f32>(&[1, 2, 2, 4], None, None, None).unwrap();
                    acc = acc.add(&step_noise).unwrap();
                    std::thread::yield_now();
                }
                acc.eval().unwrap();
                acc.as_slice::<f32>().to_vec()
            })
        }

        let expected_a = run_seeded_draws(11);
        let expected_b = run_seeded_draws(22);
        assert_ne!(expected_a, expected_b);

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let b1 = barrier.clone();
        let h1 = std::thread::spawn(move || {
            b1.wait();
            run_seeded_draws(11)
        });
        let h2 = std::thread::spawn(move || {
            barrier.wait();
            run_seeded_draws(22)
        });
        assert_eq!(h1.join().unwrap(), expected_a);
        assert_eq!(h2.join().unwrap(), expected_b);
    }

    #[test]
    fn instantid_composite_ref_bundle_rebuilds_kps_and_preserves_face_ip_at_boundary() {
        let spec = instantid_module_spec();
        assert!(spec.kind.is_composite());
        assert!(spec.supports_geometry_transition());

        let low = mlx_gen::conditioning::PhaseGeometry::image(512, 512, 8, 1);
        let full = mlx_gen::conditioning::PhaseGeometry::image(1024, 1024, 8, 1);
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
        assert_eq!(bundle.inner().grid_aligned()[0].data.image.height, 512);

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
        let zero = mlx_gen::conditioning::PhaseGeometry::image(0, 0, 8, 1);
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
    fn resident_vs_optimized_streamed_unet_parity() {
        let cfg = mlx_gen_sdxl::test_support::tiny_unet_config();
        let weights = mlx_gen_sdxl::test_support::tiny_unet_weights(7).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("instantid_unet_tiny.safetensors");
        let keys: Vec<String> = weights.keys().map(str::to_owned).collect();
        let named: Vec<(&str, &Array)> = keys
            .iter()
            .map(|k| (k.as_str(), weights.get(k).unwrap()))
            .collect();
        Array::save_safetensors(named, None, &path).unwrap();

        let resident = mlx_gen_sdxl::UNet2DConditionModel::from_weights(&weights, &cfg).unwrap();
        let mut streamed = mlx_gen_sdxl::UNet2DConditionModel::from_weights(
            &mlx_gen::weights::Weights::from_file(&path).unwrap(),
            &cfg,
        )
        .unwrap();
        streamed.arm_block_streams(&mlx_gen::WeightsSource::File(path), Dtype::Float32, None);
        assert!(
            streamed.can_stream_blocks(),
            "mlx instantid streamed UNet must arm every Transformer2D block stream"
        );

        let x = Array::ones::<f32>(&[1, 8, 8, 4]).unwrap();
        let ctx_dim = cfg.cross_attention_dim[0];
        let ctx = Array::ones::<f32>(&[1, 4, ctx_dim]).unwrap();
        let pooled_dim = cfg.projection_class_embeddings_input_dim.unwrap()
            - 6 * cfg.addition_time_embed_dim.unwrap();
        let pooled = Array::ones::<f32>(&[1, pooled_dim]).unwrap();
        let time_ids = Array::from_slice(&[512.0f32, 512.0, 0.0, 0.0, 512.0, 512.0], &[1, 6]);
        let cancel = CancelFlag::new();
        let plan = mlx_gen_sdxl::plan::SdxlForwardPlan::UNBOUNDED.with_window(Some(
            mlx_gen_sdxl::plan::SdxlBlockWindow {
                size: 1,
                cancel: &cancel,
            },
        ));

        let want = resident
            .forward(&x, 500.0, &ctx, &pooled, &time_ids)
            .unwrap();
        let got = streamed
            .forward_planned(&x, 500.0, &ctx, &pooled, &time_ids, None, None, plan)
            .unwrap();
        let max_diff = want
            .subtract(&got)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            max_diff < 1e-5,
            "mlx instantid resident vs streamed UNet max_diff={max_diff}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::resident_vs_optimized_streamed_unet_parity");
    }
}
