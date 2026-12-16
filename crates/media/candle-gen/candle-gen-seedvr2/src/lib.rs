//! # candle-gen-seedvr2
//!
//! The **SeedVR2** provider crate for [`candle-gen`](candle_gen) — the Windows/CUDA sibling of
//! `mlx-gen-seedvr2` (epic 4811 / sc-5157). A native-candle port of the ByteDance one-step
//! diffusion-transformer super-resolution upscaler:
//!
//! 1. **DiT** ([`dit`]) — a dual-stream MMDiT with adaptive **spatiotemporal window attention**
//!    (`window=(T,H,W)=(4,3,3)`, shifted on odd layers), 3D axial RoPE, QK-norm, SwiGLU, AdaLN.
//! 2. **3D causal video VAE** ([`vae`]) — `CausalConv3d` (candle has no conv3d → conv2d temporal-sum,
//!    see [`conv3d`]) encoder/decoder with `temporal_down/up_blocks=2`, GroupNorm, per-frame attention.
//! 3. **One-step Euler** + a precomputed negative-prompt embedding (bundled, no runtime text encoder).
//!
//! **Surface (`Modality::Both`): a one-step super-resolution upscaler over image AND video**,
//! dispatched on the request's conditioning — a `Reference` LR image → `GenerationOutput::Images`
//! (sc-5157, the 3B engine), or a `VideoClip` LR frame sequence → `GenerationOutput::Video` (sc-5926:
//! the 5-D temporal pass with chunking/overlap cross-fade, a VRAM-budgeted chunk sizer, and HD spatial
//! tiling; see [`video`] + [`pipeline`]). 7B + int8/int4 quant is sc-5927; worker wiring/gating is
//! sc-5928. `backend = "candle"`, `mac_only = false`.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod color;
pub mod config;
pub mod conv3d;
pub mod convert;
pub mod dit;
pub mod nn;
pub mod pipeline;
pub mod quant;
pub mod vae;
pub mod video;
pub mod weight_plan;
pub mod weights;

use std::path::PathBuf;
use std::sync::Mutex;

use candle_gen::candle_core::{DType, Device};
use candle_gen::gen_core::{
    self, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest, Generator, Image,
    LoadShape, LoadSpec, Modality, ModelDescriptor, OffloadPolicy, Precision, Progress, Quant,
    WeightsSource,
};

pub use config::{DitConfig, TIMESTEP, VAE_SCALE};
pub use pipeline::{
    Seedvr2Driver, Seedvr2Forward, Seedvr2Pipeline, Seedvr2ResidencyConfig,
    Seedvr2StageStatsSnapshot, Seedvr2StagedPipeline,
};
pub use video::{Seedvr2OutputLifecycle, Seedvr2RenderPlan, Seedvr2Route};

pub const MODEL_ID: &str = "seedvr2";
pub const MODEL_ID_3B: &str = "seedvr2_3b";
pub const MODEL_ID_7B: &str = "seedvr2_7b";
const DIT_FILE_3B: &str = "seedvr2_ema_3b_fp16.safetensors";
const DIT_FILE_7B: &str = "seedvr2_ema_7b_fp16.safetensors";
/// Output fps when the request omits one (the worker normally supplies the source cadence).
const DEFAULT_FPS: u32 = 24;

/// The DiT checkpoint file + transformer config for a registered id (3B default; 7B is the
/// pixel-mode-RoPE variant — sc-5927). The VAE is shared across both.
fn variant(id: &str) -> (&'static str, DitConfig) {
    if id == MODEL_ID_7B {
        (DIT_FILE_7B, DitConfig::seedvr2_7b())
    } else {
        (DIT_FILE_3B, DitConfig::seedvr2_3b())
    }
}

pub(crate) fn route_for(id: &'static str) -> gen_core::RouteRecord {
    let bindings = if id == MODEL_ID_7B {
        gen_core::RouteBindings::generator(descriptor_7b, load_registered_7b)
    } else if id == MODEL_ID_3B {
        gen_core::RouteBindings::generator(descriptor_3b, load_registered_3b)
    } else {
        gen_core::RouteBindings::generator(descriptor, load_registered)
    };
    let dit_id = if id == MODEL_ID_7B {
        "seedvr2_7b_dit"
    } else {
        "seedvr2_3b_dit"
    };
    gen_core::RouteRecord {
        route_id: id,
        family: "seedvr2",
        backend: "candle",
        modality: Modality::Both,
        mac_only: false,
        structure: gen_core::RouteStructure {
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![ConditioningKind::Reference, ConditioningKind::VideoClip],
                pass0_requirement: gen_core::Pass0ConditioningRequirement::RequiresReference,
                supports_negative_prompt: false,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec!["seedvr2_euler"],
                schedulers: vec!["seedvr2_euler"],
                supports_guidance: false,
                supports_true_cfg: false,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(gen_core::FamilyModelSpec::new(dit_id)),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("seedvr2_video_vae"),
                output_latent_space: Some(&candle_gen::gen_core::SEEDVR2_VIDEO_LATENT_SPACE),
                tiling_law: Some(&candle_gen::codecs::SEEDVR2_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::ConditioningEncode,
                        ["seedvr2_video_vae"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        [dit_id],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["seedvr2_video_vae"],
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
                plan: Some(crate::weight_plan::seedvr2_weight_plan(&format!(
                    "{id}_candle"
                ))),
                ..Default::default()
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: VAE_SCALE,
            max_size: 4096,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(1),
            sampler: Some("seedvr2_euler"),
            schedule: Some("seedvr2_euler"),
            ..Default::default()
        },
        bindings,
    }
}

fn descriptor_for(id: &'static str) -> ModelDescriptor {
    route_for(id).compute_descriptor()
}

pub fn descriptor() -> ModelDescriptor {
    descriptor_for(MODEL_ID)
}
pub fn descriptor_3b() -> ModelDescriptor {
    descriptor_for(MODEL_ID_3B)
}
pub fn descriptor_7b() -> ModelDescriptor {
    descriptor_for(MODEL_ID_7B)
}

#[derive(Debug, Clone)]
enum ExecutionPath {
    Resident {
        vae_tiling: Option<gen_core::tiling::TilingConfig>,
    },
    Staged(Seedvr2ResidencyConfig),
}

/// Select resident vs staged execution without ever letting a warm resident pipeline coexist with
/// a staged pipeline (`SW-7450` / `OPT-23`):
///
/// - When `!residency.uses_staged_or_streamed()` (including a `tile_vae_decode`-only request),
///   keep the warm resident cache and pass `residency.vae_tiling` directly as a per-request decode
///   override instead of loading a second pipeline in staged mode.
/// - When `residency.uses_staged_or_streamed()`, evict the warm resident cache unconditionally
///   before entering [`Seedvr2StagedPipeline`].
fn resolve_execution_path<T>(
    resident_cache: &Mutex<Option<T>>,
    residency: Seedvr2ResidencyConfig,
) -> ExecutionPath {
    if residency.uses_staged_or_streamed() {
        let mut guard = resident_cache.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
        ExecutionPath::Staged(residency)
    } else {
        ExecutionPath::Resident {
            vae_tiling: residency.vae_tiling,
        }
    }
}

/// The lazy candle SeedVR2 generator (one-step image/video upscaler). The pipeline is loaded on first
/// `generate` and cached behind a `Mutex` for the worker's `Arc<dyn Generator>` reuse. `dit_file`/`cfg`
/// select the 3B (default) or 7B variant; `quant` applies int8/int4 DiT quantization at load (sc-5927);
/// `offload_policy` / `load_shape` (plus per-request `req.memory`) select staged VAE/DiT residency,
/// 1-block `CandleBlockStack` DiT streaming, and bounded VAE decode tiling (`SW-7450` / `OPT-23`).
pub struct Seedvr2Generator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    device: Device,
    dtype: DType,
    dit_file: &'static str,
    cfg: DitConfig,
    quant: Option<Quant>,
    offload_policy: OffloadPolicy,
    load_shape: LoadShape,
    pipe: Mutex<Option<std::sync::Arc<Seedvr2Pipeline>>>,
}

/// The LR input image carried by the request's `Reference` conditioning.
fn reference_image(req: &GenerationRequest) -> Option<&Image> {
    req.conditioning.iter().find_map(|c| match c {
        Conditioning::Reference { image, .. } => Some(image),
        _ => None,
    })
}

fn fold_tile_progress(
    image_idx: usize,
    tile_idx: usize,
    n_tiles: usize,
    count: usize,
) -> (u32, u32) {
    let total = count * n_tiles.max(1);
    let current = (image_idx * n_tiles.max(1) + tile_idx).min(total);
    (current as u32, total as u32)
}

impl Seedvr2Generator {
    fn pipeline(&self) -> gen_core::Result<std::sync::Arc<Seedvr2Pipeline>> {
        // `cached` recovers a poisoned lock (sc-9015) internally; the inner `?` bridges the
        // candle-side load/quantize errors into `gen_core::Error`.
        candle_gen::cached(&self.pipe, || {
            let mut p = Seedvr2Pipeline::load(
                &self.root,
                self.dit_file,
                &self.cfg,
                self.dtype,
                &self.device,
            )?;
            // sc-5927: int8/int4 quantize the DiT Linears at load (the VAE stays dense).
            if let Some(q) = self.quant {
                p.quantize(q)?;
            }
            Ok(std::sync::Arc::new(p))
        })
    }

    fn resolve_residency(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Seedvr2ResidencyConfig> {
        Seedvr2ResidencyConfig::from_load_and_request(
            self.descriptor.id,
            self.offload_policy,
            self.load_shape,
            req,
        )
    }

    fn current_weights_bytes(&self, residency: &Seedvr2ResidencyConfig) -> usize {
        if !residency.uses_staged_or_streamed() {
            if let Some(bytes) = self
                .pipe
                .lock()
                .ok()
                .and_then(|guard| guard.as_ref().map(|pipe| pipe.weights_bytes()))
            {
                return bytes;
            }
        }
        let total = video::estimated_weights_bytes(self.descriptor.id);
        let vae_est = 500_000_000usize.min(total / 4);
        let dit_est = total.saturating_sub(vae_est);
        residency.effective_weights_bytes(vae_est, dit_est, self.cfg.num_layers)
    }

    fn compile_render_plan(
        &self,
        req: &GenerationRequest,
        weights_bytes: usize,
    ) -> gen_core::Result<Seedvr2RenderPlan> {
        Seedvr2RenderPlan::compile(
            &self.descriptor,
            req,
            weights_bytes,
            video::safe_budget_gib(),
            None,
        )
    }

    fn validate_and_plan(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<(Seedvr2RenderPlan, Seedvr2ResidencyConfig)> {
        let residency = self.resolve_residency(req)?;
        let plan = self.compile_render_plan(req, self.current_weights_bytes(&residency))?;
        Ok((plan, residency))
    }
}

impl Generator for Seedvr2Generator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        self.validate_and_plan(req)?;
        Ok(())
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture(self, req, on_progress)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let (pre_plan, residency) = self.validate_and_plan(req)?;
        match resolve_execution_path(&self.pipe, residency) {
            ExecutionPath::Staged(residency) => {
                let staged = Seedvr2StagedPipeline::from_checkpoint_dir(
                    &self.root,
                    self.dit_file,
                    &self.cfg,
                    self.dtype,
                    &self.device,
                    self.quant,
                    residency,
                )?;
                let plan = pre_plan.with_live_budget(
                    &self.descriptor,
                    req,
                    staged.weights_bytes(),
                    video::safe_budget_gib(),
                    None,
                )?;
                let base_seed = plan.base_seed;
                let softness = plan.softness;

                if let Some(clip) = req.video_clips().into_iter().find(|c| !c.frames.is_empty()) {
                    if req.cancel.is_cancelled() {
                        return Err(gen_core::Error::Canceled);
                    }
                    let mut on_step = |done: usize, total: usize| {
                        on_progress(Progress::Step {
                            current: done as u32,
                            total: total as u32,
                        });
                    };
                    let frames = staged.generate_video_for_route(
                        clip.frames,
                        req.width as usize,
                        req.height as usize,
                        base_seed,
                        softness,
                        &plan.route,
                        Some(&req.cancel),
                        Some(&mut on_step),
                    )?;
                    on_progress(Progress::Decoding);
                    return plan.finish_output(GenerationOutput::Video {
                        frames,
                        fps: req.fps.unwrap_or(DEFAULT_FPS),
                        audio: None,
                    });
                }

                let image = reference_image(req).ok_or_else(|| {
                    gen_core::Error::Msg(format!(
                        "{}: requires a Reference image (image upscale)",
                        self.descriptor.id
                    ))
                })?;
                let count = req.count as usize;
                let mut idx = 0usize;
                let out = candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
                    if req.cancel.is_cancelled() {
                        return Err(gen_core::Error::Canceled);
                    }
                    let image_idx = idx;
                    idx += 1;
                    let mut step_cb = |tile_idx: usize, n_tiles: usize| {
                        let (current, total) =
                            fold_tile_progress(image_idx, tile_idx, n_tiles, count);
                        on_progress(Progress::Step { current, total });
                    };
                    Ok(staged.generate_still_for_route(
                        image,
                        req.width as usize,
                        req.height as usize,
                        seed,
                        softness,
                        &plan.route,
                        Some(&req.cancel),
                        Some(&mut step_cb),
                    )?)
                })?;
                on_progress(Progress::Decoding);
                plan.finish_output(GenerationOutput::Images(out))
            }
            ExecutionPath::Resident { vae_tiling } => {
                let pipe = self.pipeline()?;
                let plan = pre_plan.with_live_budget(
                    &self.descriptor,
                    req,
                    pipe.weights_bytes(),
                    video::safe_budget_gib(),
                    None,
                )?;
                let base_seed = plan.base_seed;
                let softness = plan.softness;

                if let Some(clip) = req.video_clips().into_iter().find(|c| !c.frames.is_empty()) {
                    if req.cancel.is_cancelled() {
                        return Err(gen_core::Error::Canceled);
                    }
                    let mut on_step = |done: usize, total: usize| {
                        on_progress(Progress::Step {
                            current: done as u32,
                            total: total as u32,
                        });
                    };
                    let frames = pipe.generate_video_for_route_with_tiling(
                        clip.frames,
                        req.width as usize,
                        req.height as usize,
                        base_seed,
                        softness,
                        &plan.route,
                        vae_tiling.as_ref(),
                        Some(&req.cancel),
                        Some(&mut on_step),
                    )?;
                    on_progress(Progress::Decoding);
                    return plan.finish_output(GenerationOutput::Video {
                        frames,
                        fps: req.fps.unwrap_or(DEFAULT_FPS),
                        audio: None,
                    });
                }

                let image = reference_image(req).ok_or_else(|| {
                    gen_core::Error::Msg(format!(
                        "{}: requires a Reference image (image upscale)",
                        self.descriptor.id
                    ))
                })?;
                let count = req.count as usize;
                let mut idx = 0usize;
                let out = candle_gen::for_each_image_seed(base_seed, req.count, |seed| {
                    if req.cancel.is_cancelled() {
                        return Err(gen_core::Error::Canceled);
                    }
                    let image_idx = idx;
                    idx += 1;
                    let mut step_cb = |tile_idx: usize, n_tiles: usize| {
                        let (current, total) =
                            fold_tile_progress(image_idx, tile_idx, n_tiles, count);
                        on_progress(Progress::Step { current, total });
                    };
                    Ok(pipe.generate_still_for_route_with_tiling(
                        image,
                        req.width as usize,
                        req.height as usize,
                        seed,
                        softness,
                        &plan.route,
                        vae_tiling.as_ref(),
                        Some(&req.cancel),
                        Some(&mut step_cb),
                    )?)
                })?;
                on_progress(Progress::Decoding);
                plan.finish_output(GenerationOutput::Images(out))
            }
        }
    }
}

/// Construct a lazy candle SeedVR2 generator.
fn load_with(spec: &LoadSpec, id: &'static str) -> gen_core::Result<Box<dyn Generator>> {
    Seedvr2RenderPlan::validate_load_spec(id, spec)?;
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{id}: expects a numz/SeedVR2_comfyUI checkpoint directory, not a single file"
            )))
        }
    };
    let device = candle_gen::default_device()?;
    // Precision::Bf16 is the "native dense" sentinel → bf16 on GPU, f32 on CPU (the parity dtype);
    // Fp32 forces full precision everywhere.
    let dtype = match spec.precision {
        Precision::Fp32 => DType::F32,
        Precision::Bf16 if device.is_cpu() => DType::F32,
        Precision::Bf16 => DType::BF16,
    };
    let (dit_file, cfg) = variant(id);
    Ok(Box::new(Seedvr2Generator {
        descriptor: descriptor_for(id),
        root,
        device,
        dtype,
        dit_file,
        cfg,
        quant: spec.quantize,
        offload_policy: spec.offload_policy,
        load_shape: spec.load_shape,
        pipe: Mutex::new(None),
    }))
}

fn load_registered(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_with(spec, MODEL_ID)
}
fn load_registered_3b(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_with(spec, MODEL_ID_3B)
}
fn load_registered_7b(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_with(spec, MODEL_ID_7B)
}

/// Add all Candle SeedVR2 generators to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_for(MODEL_ID))
        .register_route(route_for(MODEL_ID_3B))
        .register_route(route_for(MODEL_ID_7B))
}

/// Build the complete explicit Candle SeedVR2 provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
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

        assert_eq!(explicit, ["seedvr2", "seedvr2_3b", "seedvr2_7b"]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_is_seedvr2_image_and_video() {
        let d = descriptor();
        assert_eq!(d.id, MODEL_ID);
        assert_eq!(d.family, "seedvr2");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modality, Modality::Both); // image (Reference) + video (VideoClip)
        assert!(!d.capabilities.mac_only);
        assert!(!d.capabilities.supports_guidance);
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.accepts(ConditioningKind::VideoClip));
        assert_eq!(d.capabilities.min_size, VAE_SCALE);
        // sc-5927: int8/int4 DiT quant is now advertised.
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
    }

    #[test]
    fn all_ids_resolve_in_registry() {
        for id in [MODEL_ID, MODEL_ID_3B, MODEL_ID_7B] {
            let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/seedvr2".into()));
            let g = crate::provider_registry()
                .unwrap()
                .load(id, &spec)
                .expect("seedvr2 is registered");
            assert_eq!(g.descriptor().family, "seedvr2");
            assert_eq!(g.descriptor().backend, "candle");
        }
    }

    #[test]
    fn variant_selects_7b_config_and_file() {
        let (file_3b, cfg_3b) = variant(MODEL_ID_3B);
        assert_eq!(file_3b, DIT_FILE_3B);
        assert_eq!(cfg_3b.num_layers, 32);
        assert!(!cfg_3b.rope_pixel);

        let (file_7b, cfg_7b) = variant(MODEL_ID_7B);
        assert_eq!(file_7b, DIT_FILE_7B);
        assert_eq!(cfg_7b.num_layers, 36);
        assert_eq!(cfg_7b.vid_dim, 3072);
        assert!(cfg_7b.rope_pixel); // pixel-mode RoPE — the 7B delta (sc-5197)
        assert!(!cfg_7b.rope_on_text);
        assert!(!cfg_7b.swiglu_mlp); // GELU MLP
    }

    #[test]
    fn load_accepts_quant_rejects_single_file() {
        use candle_gen::gen_core::Quant;
        // Quant is now wired (sc-5927) — load succeeds lazily and carries the level.
        for q in [Quant::Q4, Quant::Q8] {
            let spec = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_quant(q);
            let g = load_with(&spec, MODEL_ID).expect("quant is wired");
            assert_eq!(g.descriptor().family, "seedvr2");
        }
        // A single-file weights source is still rejected.
        let file = LoadSpec::new(WeightsSource::File("/w.safetensors".into()));
        assert!(load_with(&file, MODEL_ID).is_err());
    }

    fn frame() -> Image {
        Image {
            width: 16,
            height: 16,
            pixels: vec![0u8; 16 * 16 * 3],
        }
    }

    /// An upscale request whose (single) VideoClip carries the given sc-20263 knob values.
    fn clip_request(frame_idx: i32, strength: f32) -> GenerationRequest {
        GenerationRequest {
            width: 32,
            height: 32,
            count: 1,
            conditioning: vec![Conditioning::VideoClip {
                frames: vec![frame()],
                frame_idx,
                strength,
            }],
            ..Default::default()
        }
    }

    /// A lazily-loaded generator — `validate` runs entirely before any weight is touched, so the
    /// bogus snapshot dir never matters.
    fn unloaded() -> Box<dyn Generator> {
        load_with(
            &LoadSpec::new(WeightsSource::Dir("/nonexistent-seedvr2".into())),
            MODEL_ID,
        )
        .expect("the seedvr2 loader is lazy")
    }

    /// sc-20263 — `VideoClip.strength` and `frame_idx` were silently dropped (`generate` binds only
    /// `clip.frames`). Each is now a typed `Unsupported` naming the field and the model, raised
    /// through `Generator::validate` — the seam `generate` calls first.
    ///
    /// Non-default values throughout: at the contract defaults the refusal must not fire, which the
    /// companion test pins.
    #[test]
    fn non_default_video_clip_knobs_are_refused_by_name() {
        let g = unloaded();
        for (req, field) in [
            (clip_request(0, 0.6), "strength"),
            (clip_request(4, 1.0), "frame_idx"),
        ] {
            let err = g
                .validate(&req)
                .expect_err("a non-default knob must be refused");
            assert!(
                matches!(err, gen_core::Error::Unsupported(_)),
                "{field}: typed Unsupported, got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains(field), "{field}: names the field: {msg}");
            assert!(msg.contains(MODEL_ID), "{field}: names the model: {msg}");
        }
    }

    /// sc-20263 — the refusal must inspect **every** clip, not the first. `generate` selects the
    /// first NON-empty clip, so a bad value on clip two is exactly the one that would otherwise
    /// stay silently dropped.
    #[test]
    fn a_bad_knob_on_the_second_clip_is_still_refused() {
        let req = GenerationRequest {
            width: 32,
            height: 32,
            count: 1,
            conditioning: vec![
                Conditioning::VideoClip {
                    frames: Vec::new(),
                    frame_idx: 0,
                    strength: 1.0,
                },
                Conditioning::VideoClip {
                    frames: vec![frame()],
                    frame_idx: 7,
                    strength: 1.0,
                },
            ],
            ..Default::default()
        };
        let err = unloaded()
            .validate(&req)
            .expect_err("clip two's frame_idx must be refused");
        assert!(err.to_string().contains("frame_idx"), "got: {err}");
    }

    /// sc-20263 — the refusal fires only on a value a caller actually set. The contract defaults
    /// (`strength = 1.0`, `frame_idx = 0`) — every request SceneWorks builds today — validate, as
    /// does an image-upscale request that carries no clip at all.
    #[test]
    fn default_video_clip_knobs_still_pass_unchanged() {
        let g = unloaded();
        g.validate(&clip_request(0, 1.0))
            .expect("a default-valued VideoClip must still validate");
        g.validate(&GenerationRequest {
            width: 32,
            height: 32,
            count: 1,
            conditioning: vec![Conditioning::Reference {
                image: frame(),
                strength: None,
            }],
            ..Default::default()
        })
        .expect("an image upscale carries no clip and is unaffected");
    }

    #[test]
    fn seedvr2_render_plan_resolves_all_five_routes_and_validates_pre_load() {
        let g = unloaded();
        let desc = g.descriptor();
        let lr = frame();
        let wb = (7.3 * video::GIB) as usize;

        let still_req = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            conditioning: vec![Conditioning::Reference {
                image: lr.clone(),
                strength: None,
            }],
            ..Default::default()
        };
        g.validate(&still_req).unwrap();
        let p_single = Seedvr2RenderPlan::compile(desc, &still_req, wb, 64.0, None).unwrap();
        assert_eq!(p_single.route, Seedvr2Route::StillSinglePass);

        let large_still = GenerationRequest {
            width: 2048,
            height: 2048,
            ..still_req
        };
        g.validate(&large_still).unwrap();
        let p_still_tiled =
            Seedvr2RenderPlan::compile(desc, &large_still, wb, 256.0, None).unwrap();
        assert!(matches!(
            p_still_tiled.route,
            Seedvr2Route::StillSpatialTiled { .. }
        ));

        let p_chunked = Seedvr2RenderPlan::compile(
            desc,
            &GenerationRequest {
                width: 512,
                height: 512,
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![lr.clone(); 20],
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..clip_request(0, 1.0)
            },
            wb,
            108.0,
            None,
        )
        .unwrap();
        assert!(matches!(
            p_chunked.route,
            Seedvr2Route::VideoTemporalChunked { .. }
        ));

        let p_per_frame = Seedvr2RenderPlan::compile(
            desc,
            &GenerationRequest {
                width: 1024,
                height: 1024,
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![lr.clone(); 8],
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..clip_request(0, 1.0)
            },
            wb,
            20.0,
            None,
        )
        .unwrap();
        assert!(matches!(
            p_per_frame.route,
            Seedvr2Route::VideoPerFrame { frame_count: 8 }
        ));

        let p_vid_tiled = Seedvr2RenderPlan::compile(
            desc,
            &GenerationRequest {
                width: 2048,
                height: 2048,
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![lr; 4],
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..clip_request(0, 1.0)
            },
            wb,
            256.0,
            None,
        )
        .unwrap();
        assert!(matches!(
            p_vid_tiled.route,
            Seedvr2Route::VideoSpatialTiled { frame_count: 4, .. }
        ));
    }

    #[test]
    fn seedvr2_routes_advertise_sequential_offload_and_streamable_blocks() {
        for (id, expected_layers) in [(MODEL_ID, 32usize), (MODEL_ID_3B, 32), (MODEL_ID_7B, 36)] {
            let route = route_for(id);
            assert!(
                route.structure.residency.supports_sequential_offload,
                "{id}: must advertise sequential offload for staged VAE/DiT residency"
            );
            assert_eq!(route.structure.residency.lifetime_graph.len(), 3);
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("weight plan");
            let dit = plan
                .components
                .iter()
                .find(|c| c.component_id == "transformer")
                .expect("transformer component");
            assert!(
                matches!(
                    &dit.block_layout,
                    gen_core::weight_plan::BlockLayout::IndexedBlocks {
                        prefix,
                        count,
                        streamable: true,
                    } if prefix == "blocks." && *count == expected_layers
                ),
                "{id}: expected streamable {expected_layers}-block layout, got {:?}",
                dit.block_layout
            );
        }
    }

    #[test]
    fn generator_validate_refuses_invalid_memory_knobs_pre_load() {
        let g = unloaded();
        let bad_window = GenerationRequest {
            width: 32,
            height: 32,
            count: 1,
            conditioning: vec![Conditioning::Reference {
                image: frame(),
                strength: None,
            }],
            memory: Some(gen_core::GenerationMemory {
                stream_transformer_blocks: true,
                transformer_window_size: Some(0),
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = g
            .validate(&bad_window)
            .expect_err("transformer_window_size=0 must be refused pre-load");
        assert!(matches!(err, gen_core::Error::Unsupported(_)));
    }

    #[test]
    fn tile_vae_decode_only_reuses_warm_resident_and_staged_evicts_resident_cache() {
        let base_req = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            conditioning: vec![Conditioning::Reference {
                image: frame(),
                strength: None,
            }],
            ..Default::default()
        };

        // 1. tile_vae_decode-only request keeps warm resident cache intact and passes the
        //    per-request TilingConfig override into the warm resident pipeline (never loads a
        //    second pipeline in staged mode).
        let tile_only_req = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(64),
                ..Default::default()
            }),
            ..base_req.clone()
        };
        let tile_residency = Seedvr2ResidencyConfig::from_load_and_request(
            MODEL_ID,
            OffloadPolicy::Resident,
            LoadShape::EagerMaterialization,
            &tile_only_req,
        )
        .unwrap();
        assert!(!tile_residency.uses_staged_or_streamed());
        assert!(tile_residency.vae_tiling.is_some());

        let warm_cache = Mutex::new(Some("warm_resident_pipeline"));
        let path = resolve_execution_path(&warm_cache, tile_residency.clone());
        assert!(
            matches!(
                path,
                ExecutionPath::Resident {
                    vae_tiling: Some(cfg),
                } if cfg.spatial.map(|s| (s.tile_px, s.overlap_px)) == Some((512, 64))
                    && cfg.temporal.is_none()
            ),
            "tile_vae_decode-only must stay on warm resident pipeline with per-request tiling, got {path:?}"
        );
        assert!(
            candle_gen::lock_recover(&warm_cache).is_some(),
            "tile_vae_decode-only must not evict warm resident cache"
        );

        // 2. stage_residency and stream_transformer_blocks evict the warm resident cache before
        //    entering Seedvr2StagedPipeline.
        for mem in [
            gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            },
            gen_core::GenerationMemory {
                stream_transformer_blocks: true,
                ..Default::default()
            },
        ] {
            let staged_req = GenerationRequest {
                memory: Some(mem),
                ..base_req.clone()
            };
            let staged_residency = Seedvr2ResidencyConfig::from_load_and_request(
                MODEL_ID,
                OffloadPolicy::Resident,
                LoadShape::EagerMaterialization,
                &staged_req,
            )
            .unwrap();
            assert!(staged_residency.uses_staged_or_streamed());

            let cache = Mutex::new(Some("warm_resident_pipeline"));
            let path = resolve_execution_path(&cache, staged_residency.clone());
            assert!(
                matches!(path, ExecutionPath::Staged(ref r) if r == &staged_residency),
                "expected Staged({staged_residency:?}), got {path:?}"
            );
            assert!(
                candle_gen::lock_recover(&cache).is_none(),
                "staged/streamed request must evict warm resident cache before staged load"
            );
        }
    }
}

/// SW-7522: SeedVR2 has no runtime text encoder: its text stream is a fixed precomputed
/// embedding shipped with the weights, so there is no request caption or negative prompt for NAG
/// to attend. No route declares a NAG capability, and the shared request floor every request passes refuses an active NAG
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
