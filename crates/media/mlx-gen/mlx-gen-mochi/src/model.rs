//! Mochi 1 provider — the `Generator` seam: stable identity + advertised [`Capabilities`],
//! request `validate_request`, model [`load`], and the explicit `REGISTRATION` that
//! [`crate::register_providers`] exposes to the MLX catalog.
//!
//! Mochi is **text-to-video only** in the base preview (no audio, no I2V — those are epic 1788
//! follow-ons sc-11998/sc-11997). It is **not** distilled, so it exposes **true CFG**
//! (negative prompt + `guidance` scale). Quant tiers ship as **pre-quantized per-tier checkpoints**
//! (epic 1788 architecture / A6 sc-11990), *not* on-the-fly requant, so [`Capabilities::supported_quants`]
//! is empty: the tier dir's `split_model.json` *is* the quant selection. `load` reads that manifest
//! and, when a caller does pass `spec.quantize`, only *asserts* it against the manifest (a mismatch is
//! a hard error — never a silent bf16 run or an on-the-fly requant). The denoise/decode itself lives
//! in [`crate::pipeline`].

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use mlx_rs::{random, Dtype};

use gen_core_family::mochi::{MochiVideo, LATENT_CHANNELS, MOCHI_SHIFT};
use mlx_gen::attention::AttentionBudget;
use mlx_gen::gen_core::{self, LoadShape, OffloadPolicy, RenderLoadBinding, VideoPlanLayout};
use mlx_gen::towers::t5::T5TextEncoder;
use mlx_gen::{
    default_seed, Capabilities, Error, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, Modality, ModelDescriptor, Precision, Progress, Result, WeightsSource,
};

use crate::config::{MochiSplitModel, MochiVaeConfig};
use crate::memory_strategy::{self, MochiExecution};
use crate::text_encoder::{encode_prompt, load_t5_encoder};
use crate::tokenizer::{load_tokenizer, MochiTokenizer};
use crate::transformer::{
    load_transformer_weights, MochiBlockStream, MochiDitConfig, MochiQuant, MochiTransformer3DModel,
};
use crate::vae::{load_vae_decoder_with_config, MochiVaeDecoder};

static STAGED_TEXT_ENCODER_DROPS: AtomicU64 = AtomicU64::new(0);

/// Number of completed staged-residency T5 drops before AsymmDiT load on MLX (`SW-7441`).
pub fn staged_text_encoder_drops() -> u64 {
    STAGED_TEXT_ENCODER_DROPS.load(Ordering::Relaxed)
}

/// Reset the staged text-encoder drop counter prior to a bounded-memory observation.
pub fn reset_staged_text_encoder_drops() {
    STAGED_TEXT_ENCODER_DROPS.store(0, Ordering::Relaxed);
}

/// Public provider id: `"mochi_1"`.
pub const MODEL_ID: &str = "mochi_1";

/// The request width/height multiple `validate_request` enforces (Mochi's AsymmVAE spatial grid).
/// Exposed as the pinned-engine stride SceneWorks ties `requiresDimensionsMultipleOf` to (sc-12587);
/// mirrors candle's `candle_gen_mochi::SIZE_MULTIPLE` and `wan::config::SIZE_MULTIPLE_14B`.
pub use gen_core_family::mochi::SIZE_MULTIPLE;

/// Diffusers `MochiPipeline` default `guidance_scale`.
const DEFAULT_GUIDANCE: f32 = gen_core_family::mochi::DEFAULT_GUIDANCE;
/// Mochi renders ~30 fps.
const DEFAULT_FPS: u32 = 30;

/// Primary typed route declaration for Mochi 1 (`REG-1`, `AP5`).
pub(crate) fn route_mochi() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "mochi",
        backend: "mlx",
        modality: Modality::Video,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("t5_xxl", Some(256))],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                // Text-to-video only in the base preview (I2V = sc-11998, a follow-on).
                kinds: Vec::new(),
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                // Not distilled -> true classifier-free guidance over a [neg, pos] batch.
                supports_negative_prompt: true,
                modules: Vec::new(),
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                // A single fixed flow-match Euler integrator; a selectable sampler/scheduler axis is
                // not wired for Mochi, so advertising one would be a false capability.
                samplers: Vec::new(),
                schedulers: Vec::new(),
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: true,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            // NAG over the joint caption attention (SW-7522), declared once for both backends.
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("mochi_asymm_dit")
                    .with_nag(gen_core_family::mochi::mochi_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("mochi_asymm_vae"),
                output_latent_space: Some(&mlx_gen::gen_core::MOCHI_VIDEO_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&mlx_gen::codecs::MOCHI_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["t5_xxl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["mochi_asymm_dit"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["mochi_asymm_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                // Quant tiers are pre-quantized per-tier checkpoints (epic 1788 / A6 sc-11990),
                // selected by pointing `WeightsSource` at the tier dir -- NOT on-the-fly requant.
                supported_quants: &[],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::mochi_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            memory_contract: Some(memory_strategy::memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            // Width/height must be divisible by SIZE_MULTIPLE (VAE 8x spatial x DiT patch 2).
            // 480p target = 848x480.
            min_size: 16,
            max_size: 1280,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::BackendGlobalSeeded,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(64),
            guidance: Some(DEFAULT_GUIDANCE),
            sampler: None,
            schedule: None,
            shift: Some(MOCHI_SHIFT),
            strength: None,
            dimensions: Some((848, 480)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, |spec| {
            load(spec).map_err(Into::into)
        })
        .with_video_plan(gen_core::VideoPlanRegistration {
            provider_id: MODEL_ID,
            compile: compile_video_plan,
        })
        .with_memory_registration(memory_strategy::MEMORY_REGISTRATION)
        .with_memory_execution_registration(memory_strategy::memory_execution())
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(memory_strategy::runtime_facts)
        .with_memory_load_validation(memory_strategy::validate_load),
    }
}

/// Stable identity + advertised capabilities for Mochi 1 (text-to-video, true CFG, no audio).
pub fn descriptor() -> ModelDescriptor {
    route_mochi().compute_descriptor()
}

struct ResidentMochi {
    key: MochiExecution,
    tokenizer: MochiTokenizer,
    t5: T5TextEncoder,
    transformer: MochiTransformer3DModel,
    vae: MochiVaeDecoder,
}

/// The loaded Mochi 1 model supporting both eager resident execution and 3-phase staged sequential
/// residency with bounded decode, chunked attention, and windowed block streaming (`SW-7441`).
pub struct Mochi {
    load_binding: RenderLoadBinding,
    load_spec: LoadSpec,
    root: PathBuf,
    te_root: PathBuf,
    vae_root: PathBuf,
    dit_cfg: MochiDitConfig,
    compute_dtype: Dtype,
    descriptor: ModelDescriptor,
    vae_config: MochiVaeConfig,
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    resident: RefCell<Option<ResidentMochi>>,
}

fn load_transformer_for_execution(
    root: &Path,
    dit_cfg: &MochiDitConfig,
    compute_dtype: Dtype,
    load_shape: LoadShape,
    execution: MochiExecution,
) -> Result<MochiTransformer3DModel> {
    let use_streamed = execution.is_streamed() || load_shape == LoadShape::DeferredMaterialization;
    let dit_w = load_transformer_weights(root)?;
    let mut transformer = if use_streamed {
        let stream = MochiBlockStream::from_root(root, *dit_cfg, compute_dtype)?;
        MochiTransformer3DModel::from_weights_streamed(&dit_w, stream, dit_cfg, compute_dtype)?
    } else {
        let model = MochiTransformer3DModel::from_weights(&dit_w, dit_cfg, compute_dtype)?;
        // Materialize at load: left lazy, the first denoise step's command buffers wait on the ~20 GB
        // DiT read — past the GPU watchdog on a cold page cache (sc-24245).
        dit_w.materialize_accessed()?;
        model
    };
    if let Some(chunk) = execution.attention_chunk_size {
        transformer.set_attention_budget(AttentionBudget::from_score_elements(chunk as u64, true));
    }
    if let Some(window) = execution.transformer_window_size {
        transformer.set_transformer_window(window as usize)?;
    }
    Ok(transformer)
}

/// Assemble the Mochi 1 model from a snapshot directory (T5-XXL text encoder + AsymmDiT
/// transformer + AsymmVAE decoder). When `spec.offload_policy == OffloadPolicy::Sequential` or
/// `spec.load_shape == LoadShape::DeferredMaterialization`, heavy component loads are deferred to
/// request execution so staged residency and block streaming never allocate resident duplicates.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    let (root, vae_root, quant, vae_config) = read_layout(spec)?;
    let te_root = resolve_component_root(&root, "text_encoder");
    let dit_cfg = MochiDitConfig {
        quantization: quant,
        ..Default::default()
    };

    let compute_dtype = match spec.precision {
        Precision::Bf16 => Dtype::Bfloat16,
        Precision::Fp32 => Dtype::Float32,
    };

    let memory_strategy = Some(memory_strategy::contract_for_loaded(spec)?);
    let resident = if spec.offload_policy == OffloadPolicy::Sequential
        || spec.load_shape == LoadShape::DeferredMaterialization
    {
        None
    } else {
        let tokenizer = load_tokenizer()?;
        let t5 = load_t5_encoder(&te_root)?;
        let transformer = load_transformer_for_execution(
            &root,
            &dit_cfg,
            compute_dtype,
            spec.load_shape,
            MochiExecution::default(),
        )?;
        let vae = load_vae_decoder_with_config(&vae_root, &vae_config)?;
        Some(ResidentMochi {
            key: MochiExecution::default(),
            tokenizer,
            t5,
            transformer,
            vae,
        })
    };

    Ok(Box::new(Mochi {
        load_binding: RenderLoadBinding::from_video_spec(spec),
        load_spec: spec.clone(),
        root,
        te_root,
        vae_root,
        dit_cfg,
        compute_dtype,
        descriptor: descriptor(),
        vae_config,
        memory_strategy,
        resident: RefCell::new(resident),
    }))
}

pub(crate) fn read_layout(
    spec: &LoadSpec,
) -> Result<(PathBuf, PathBuf, Option<MochiQuant>, MochiVaeConfig)> {
    let root =
        match &spec.weights {
            WeightsSource::Dir(p) => p.clone(),
            WeightsSource::File(_) => return Err(Error::Msg(
                "mochi_1: expected a model directory (split-weight snapshot), not a single file"
                    .into(),
            )),
        };
    // The quant geometry rides on the tier dir's `split_model.json` (epic 1788: self-contained
    // pre-quantized q4/q8/bf16 tier dirs, A6 sc-11990) — a tier dir *is* the quant selection, so
    // on-the-fly requant is never done. The raw snapshot / `bf16/` tier carries no manifest → dense.
    let split = MochiSplitModel::from_model_dir(&root)?;
    // `spec.quantize`, when set, only *asserts* the expected level (LTX behavior). Mochi can't
    // re-quantize a dense checkpoint — it ships pre-packed from `convert.rs` — so a mismatch is a hard
    // load error rather than a silent bf16 run while the caller believed it asked for Q4.
    if let Some(q) = spec.quantize {
        if !split.quantized {
            return Err(Error::Msg(format!(
                "mochi_1: spec.quantize={q:?} but {} carries no split_model.json quant manifest — \
                 Mochi quant is tier-dir-driven; point WeightsSource at the q4/q8 tier dir",
                root.display()
            )));
        }
        if q.bits() != split.bits {
            return Err(Error::Msg(format!(
                "mochi_1: spec.quantize={q:?} (bits {}) disagrees with the tier's split_model.json \
                 (bits {})",
                q.bits(),
                split.bits
            )));
        }
    }
    let quant = split.quantized.then_some(MochiQuant {
        bits: split.bits,
        group: split.group,
    });

    // The T5-XXL text encoder + AsymmVAE are **shared** across tiers (sibling dirs, not duplicated
    // per tier — the A6 layout). Resolve them from the tier dir, falling back to its parent when the
    // tier dir carries only `transformer/` + the manifest. A fully self-contained dir (the raw
    // snapshot) resolves to itself, so the parity suites are unaffected.
    let vae_root = resolve_component_root(&root, "vae");

    let vae_config = MochiVaeConfig::from_model_dir(&vae_root)?;
    Ok((root, vae_root, quant, vae_config))
}

pub(crate) fn compile_video_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<VideoPlanLayout>> {
    validate_request(&descriptor().capabilities, req)?;
    let (_, _, _, cfg) = read_layout(spec)?;
    video_layout(req, &cfg).map(Some)
}

fn video_layout(
    req: &GenerationRequest,
    cfg: &MochiVaeConfig,
) -> gen_core::Result<VideoPlanLayout> {
    let video = MochiVideo::new(
        req,
        &cfg.temporal_expansions,
        &cfg.spatial_expansions,
        req.seed.unwrap_or_default(),
    )?;
    video.layout(
        crate::DEFAULT_DECODE_CHUNK_FRAMES,
        gen_core_family::mochi::MochiDecoder::Mlx,
        gen_core::MemoryBudgetDomain::UnifiedMemory,
    )
}

/// Resolve the directory that actually holds a shared component (`vae` / `text_encoder`): the tier
/// `root` when it contains `<root>/<component>`, else its parent when that does (the A6 shared-sibling
/// tier layout), else `root` (let the downstream loader emit the specific missing-file error).
pub(crate) fn resolve_component_root(root: &Path, component: &str) -> PathBuf {
    if root.join(component).is_dir() {
        return root.to_path_buf();
    }
    if let Some(parent) = root.parent() {
        if parent.join(component).is_dir() {
            return parent.to_path_buf();
        }
    }
    root.to_path_buf()
}

/// Reject a request Mochi cannot serve: the shared capability floor (size range, count,
/// negative/guidance/true_cfg gating, sampler/scheduler membership, conditioning allowlist) plus the
/// model-specific constraints — non-empty prompt, 16-divisible width/height, and `num_frames = 1 + 6·k`.
pub(crate) fn validate_request(caps: &Capabilities, req: &GenerationRequest) -> Result<()> {
    gen_core_family::mochi::validate_request(caps, req).map_err(Into::into)
}

impl Mochi {
    fn ensure_resident(&self, cache_key: MochiExecution) -> Result<()> {
        let mut slot = self.resident.borrow_mut();
        if slot.as_ref().is_none_or(|r| r.key != cache_key) {
            *slot = None;
            mlx_rs::memory::clear_cache();
            let tokenizer = load_tokenizer()?;
            let t5 = load_t5_encoder(&self.te_root)?;
            let transformer = load_transformer_for_execution(
                &self.root,
                &self.dit_cfg,
                self.compute_dtype,
                self.load_spec.load_shape,
                cache_key,
            )?;
            let vae = load_vae_decoder_with_config(&self.vae_root, &self.vae_config)?;
            *slot = Some(ResidentMochi {
                key: cache_key,
                tokenizer,
                t5,
                transformer,
                vae,
            });
        }
        Ok(())
    }

    /// The rich-`Result` body behind [`Generator::generate`]: T5-XXL masked encode (positive + CFG
    /// unconditional) → seeded latents → the flow-match true-CFG denoise loop → VAE decode →
    /// `Vec<Image>`, executing either 3-phase staged sequential residency or cached resident mode.
    fn generate_impl(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        self.validate(req)?;
        // The shared policy: an active NAG with CFG off, refused typed otherwise, before any weight.
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        // Honor a cancel before the (unbounded) text-encode stage.
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        let execution = memory_strategy::execution_for_request(
            req,
            self.load_spec.offload_policy,
            self.memory_strategy.as_ref(),
        )?;
        let seed = req.seed.unwrap_or_else(default_seed);
        let video = MochiVideo::new(
            req,
            &self.vae_config.temporal_expansions,
            &self.vae_config.spatial_expansions,
            seed,
        )?;
        let phase = &video.phase;
        let active = mlx_gen::video_execution::enter_video_phase_with_observer(
            phase,
            &req.cancel,
            observer,
        )?;
        let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE);

        if execution.stage_residency {
            // Release any resident cache before staged execution.
            *self.resident.borrow_mut() = None;
            mlx_rs::memory::clear_cache();

            // Phase 1: T5-XXL only -> encode [neg, pos] (or the positive and the NAG negative
            // caption) -> materialize -> drop T5 -> clear_cache.
            let conditioning = {
                let tokenizer = load_tokenizer()?;
                let t5 = load_t5_encoder(&self.te_root)?;
                let conditioning = mlx_gen::gen_core::with_prompt_encoding(
                    on_progress,
                    || -> std::result::Result<_, mlx_gen::Error> {
                        crate::pipeline::conditioning_from(req, nag, |prompt| {
                            encode_prompt(&tokenizer, &t5, prompt)
                        })
                    },
                )?;
                mlx_gen::exec_policy::materialize_all(conditioning.arrays())?;
                drop(t5);
                drop(tokenizer);
                mlx_rs::memory::clear_cache();
                STAGED_TEXT_ENCODER_DROPS.fetch_add(1, Ordering::Relaxed);
                conditioning
            };

            // Phase 2: AsymmDiT only -> denoise -> materialize -> drop DiT -> clear_cache.
            let key = random::key(seed)?;
            mlx_gen::video_execution::policy(
                "mochi_precision",
                serde_json::json!({
                    "compute_dtype": format!("{:?}", self.compute_dtype),
                    "staged_residency": true
                }),
            );
            mlx_gen::video_execution::draw(0, "mochi_initial_normal", seed);
            let init = random::normal::<f32>(
                &[
                    1,
                    LATENT_CHANNELS as i32,
                    phase.latent_frames as i32,
                    video.latent_height as i32,
                    video.latent_width as i32,
                ],
                None,
                None,
                Some(&key),
            )?;
            let latents = {
                let transformer = load_transformer_for_execution(
                    &self.root,
                    &self.dit_cfg,
                    self.compute_dtype,
                    self.load_spec.load_shape,
                    execution,
                )?;
                let latents = crate::pipeline::denoise_schedule(
                    &transformer,
                    &init,
                    &conditioning.enc,
                    &conditioning.enc_mask,
                    &phase.sigmas,
                    conditioning.step_guidance(guidance, nag)?,
                    MOCHI_SHIFT,
                    &req.cancel,
                    on_progress,
                )?;
                mlx_gen::exec_policy::materialize(&latents)?;
                drop(transformer);
                mlx_rs::memory::clear_cache();
                latents
            };
            drop((conditioning, init));
            active.finish()?;

            // Phase 3: AsymmVAE only -> decode -> materialize -> drop VAE -> clear_cache.
            on_progress(Progress::Decoding);
            let frames_arr = {
                let vae = load_vae_decoder_with_config(&self.vae_root, &self.vae_config)?;
                let frames_arr = crate::pipeline::decode_to_frames_with_tiling(
                    &vae,
                    &latents,
                    execution.decode_cap,
                    &req.cancel,
                )?;
                mlx_gen::exec_policy::materialize(&frames_arr)?;
                drop(vae);
                mlx_rs::memory::clear_cache();
                frames_arr
            };
            drop(latents);
            let images: Vec<Image> = crate::pipeline::frames_to_images(&frames_arr)?;
            return Ok(GenerationOutput::Video {
                frames: images,
                fps: req.fps.unwrap_or(DEFAULT_FPS),
                audio: None,
            });
        }

        let cache_key = MochiExecution {
            stage_residency: false,
            decode_cap: None,
            ..execution
        };
        self.ensure_resident(cache_key)?;
        let guard = self.resident.borrow();
        let res = guard.as_ref().expect("resident Mochi populated");

        // T5-XXL masked encode (`_get_t5_prompt_embeds`): positive + the CFG-unconditional branch,
        // or positive + the NAG negative caption.
        let conditioning = mlx_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, mlx_gen::Error> {
                crate::pipeline::conditioning_from(req, nag, |prompt| {
                    encode_prompt(&res.tokenizer, &res.t5, prompt)
                })
            },
        )?;
        let key = random::key(seed)?;
        mlx_gen::video_execution::policy(
            "mochi_precision",
            serde_json::json!({
                "compute_dtype": format!("{:?}", self.compute_dtype),
                "staged_residency": false
            }),
        );
        mlx_gen::video_execution::draw(0, "mochi_initial_normal", seed);
        let init = random::normal::<f32>(
            &[
                1,
                LATENT_CHANNELS as i32,
                phase.latent_frames as i32,
                video.latent_height as i32,
                video.latent_width as i32,
            ],
            None,
            None,
            Some(&key),
        )?;

        let latents = crate::pipeline::denoise_schedule(
            &res.transformer,
            &init,
            &conditioning.enc,
            &conditioning.enc_mask,
            &phase.sigmas,
            conditioning.step_guidance(guidance, nag)?,
            MOCHI_SHIFT,
            &req.cancel,
            on_progress,
        )?;

        drop((conditioning, init));
        active.finish()?;
        on_progress(Progress::Decoding);
        let frames_arr = crate::pipeline::decode_to_frames_with_tiling(
            &res.vae,
            &latents,
            execution.decode_cap,
            &req.cancel,
        )?;
        drop(latents);
        let images: Vec<Image> = crate::pipeline::frames_to_images(&frames_arr)?;
        Ok(GenerationOutput::Video {
            frames: images,
            fps: req.fps.unwrap_or(DEFAULT_FPS),
            audio: None,
        })
    }
}

impl mlx_gen::Generator for Mochi {
    fn video_load_binding(&self) -> Option<&RenderLoadBinding> {
        Some(&self.load_binding)
    }

    fn validate_video_plan(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> gen_core::Result<()> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        self.validate(req)?;
        gen_core_family::mochi::check_layout(plan, &video_layout(req, &self.vae_config)?)
    }

    fn generate_with_report(
        &self,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        let (out, step_cache) = mlx_gen::step_cache::with_step_cache(req.step_cache, || {
            mlx_gen::video_execution::without_capture(|| self.generate_impl(req, None, on_progress))
        });
        let mut report = mlx_gen::gen_core::GenerationReport::from_output(out?);
        report.step_cache = step_cache;
        report.nag =
            gen_core_family::mochi::nag_execution_report(&self.descriptor.capabilities, req)?;
        Ok(report)
    }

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
        let mut default_observer = if observer.is_none() {
            execution.map(|exec| exec.observer())
        } else {
            None
        };
        let active_observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn mlx_gen::gen_core::PhaseObserver),
        };
        mlx_gen::video_execution::complete(self.descriptor(), &req.cancel, || {
            let (out, step_cache) = mlx_gen::step_cache::with_step_cache(req.step_cache, || {
                self.generate_impl(req, active_observer, &mut |event| {
                    mlx_gen::video_execution::without_capture(|| on_progress(event));
                })
            });
            let mut report = mlx_gen::gen_core::GenerationReport::from_output(out?);
            report.step_cache = step_cache;
            report.nag =
                gen_core_family::mochi::nag_execution_report(&self.descriptor.capabilities, req)?;
            Ok(report)
        })
    }

    fn descriptor(&self) -> &mlx_gen::ModelDescriptor {
        &self.descriptor
    }
    /// The active NAG workspace at the clip this provider renders: an omitted `frames` is the
    /// default clip, never refused or priced as one frame. The caller adds it to the peak it admits.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> mlx_gen::gen_core::Result<Option<u64>> {
        gen_core_family::mochi::mochi_request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
        )
    }
    fn validate(&self, req: &mlx_gen::GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        validate_request(&self.descriptor.capabilities, req)?;
        memory_strategy::execution_for_request(
            req,
            self.load_spec.offload_policy,
            self.memory_strategy.as_ref(),
        )?;
        Ok(())
    }
    fn generate(
        &self,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::GenerationOutput> {
        mlx_gen::step_cache::with_step_cache(req.step_cache, || {
            mlx_gen::video_execution::without_capture(|| {
                self.generate_impl(req, None, on_progress)
                    .map_err(Into::into)
            })
        })
        .0
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return gen_core::MemorySafetyDecision::Reject {
                reason: format!("{MODEL_ID}: loaded route has no memory strategy contract"),
            };
        };
        memory_strategy::safety_check(&self.load_spec, contract, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return Ok(None);
        };
        let decision = memory_strategy::safety_check(&self.load_spec, contract, context);
        if !matches!(decision, gen_core::MemorySafetyDecision::Accept) {
            return mlx_gen::request_scope::prepare_mlx_execution(
                decision, MODEL_ID, contract, context, Ok,
            );
        }
        memory_strategy::prepare_admitted_execution(contract, context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::CancelFlag;

    fn base_req() -> GenerationRequest {
        GenerationRequest {
            prompt: "a calico kitten".into(),
            width: 64,
            height: 64,
            count: 1,
            frames: Some(7),
            ..Default::default()
        }
    }

    #[test]
    fn descriptor_identity_and_capabilities() {
        let d = descriptor();
        assert_eq!(d.id, "mochi_1");
        assert_eq!(d.family, "mochi");
        assert_eq!(d.backend, "mlx");
        assert_eq!(d.modality, Modality::Video);
        let c = &d.capabilities;
        assert!(c.supports_negative_prompt);
        assert!(c.supports_guidance);
        assert!(c.supports_true_cfg);
        assert!(c.mac_only);
        assert_eq!(c.max_count, 1);
        assert!(c.conditioning.is_empty(), "t2v-only: no conditioning kinds");
        assert!(c.supported_quants.is_empty(), "no on-the-fly requant");
    }

    #[test]
    fn validate_accepts_a_well_formed_request() {
        let caps = descriptor().capabilities;
        validate_request(&caps, &base_req()).expect("well-formed request should validate");
    }

    #[test]
    fn validate_rejects_empty_prompt() {
        let caps = descriptor().capabilities;
        let req = GenerationRequest {
            prompt: String::new(),
            ..base_req()
        };
        assert!(validate_request(&caps, &req).is_err());
    }

    #[test]
    fn validate_rejects_misaligned_size() {
        let caps = descriptor().capabilities;
        // 72 is a multiple of 8 but not `SIZE_MULTIPLE` (16); it must be rejected and the error must
        // name the stride — this is the pinned value SceneWorks ties `requiresDimensionsMultipleOf`
        // to (sc-12587), so pin it and mutation-check the rejection rather than a bare `is_err`.
        assert_eq!(SIZE_MULTIPLE, 16);
        let req = GenerationRequest {
            width: 72, // multiple of 8, not of SIZE_MULTIPLE
            ..base_req()
        };
        let err = validate_request(&caps, &req)
            .expect_err("a non-SIZE_MULTIPLE width must be rejected")
            .to_string();
        assert!(err.contains("divisible by 16"), "got: {err}");
    }

    #[test]
    fn validate_rejects_bad_frame_count() {
        let caps = descriptor().capabilities;
        let req = GenerationRequest {
            frames: Some(8), // not 1 + 6·k
            ..base_req()
        };
        assert!(validate_request(&caps, &req).is_err());
        let ok = GenerationRequest {
            frames: Some(13), // 1 + 6·2
            ..base_req()
        };
        validate_request(&caps, &ok).expect("13 = 1 + 6·2 is valid");
    }

    #[test]
    fn validate_rejects_guidance_only_when_unsupported() {
        // Mochi supports guidance + negative prompt, so a request carrying them must pass the floor.
        let caps = descriptor().capabilities;
        let req = GenerationRequest {
            negative_prompt: Some("blurry".into()),
            guidance: Some(4.5),
            true_cfg: Some(1.0),
            ..base_req()
        };
        validate_request(&caps, &req).expect("guidance/negative are advertised");
    }

    /// Codex review: an active NAG request without `frames` renders the default 19-frame clip, so
    /// the provider prices it there on its real capabilities instead of the shared video guard
    /// refusing it; a refused clip length returns the provider's refusal; inactive NAG is free.
    #[test]
    fn nag_workspace_prices_the_default_clip_and_the_provider_refusal() {
        let caps = descriptor().capabilities;
        let nag = |frames, phi, alpha| GenerationRequest {
            frames,
            guidance: Some(1.0),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    phi,
                    alpha,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..base_req()
        };
        let price = |req: &GenerationRequest| {
            gen_core_family::mochi::mochi_request_nag_workspace_bytes(&caps, req)
        };
        let omitted = price(&nag(None, 4.0, 0.25)).unwrap();
        assert!(omitted.is_some());
        assert_eq!(omitted, price(&nag(Some(19), 4.0, 0.25)).unwrap());
        // The generator's override prices through the route's own resolver (no weights read).
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/mochi".into()));
        let unloaded = Mochi {
            load_binding: RenderLoadBinding::from_video_spec(&spec),
            load_spec: spec.clone(),
            root: "/nonexistent/mochi".into(),
            te_root: "/nonexistent/mochi".into(),
            vae_root: "/nonexistent/mochi".into(),
            dit_cfg: MochiDitConfig::default(),
            compute_dtype: Dtype::Bfloat16,
            descriptor: descriptor(),
            vae_config: MochiVaeConfig::default(),
            memory_strategy: None,
            resident: RefCell::new(None),
        };
        assert_eq!(
            Generator::request_nag_workspace_bytes(&unloaded, &nag(None, 4.0, 0.25)).unwrap(),
            omitted
        );
        assert!(price(&nag(Some(25), 4.0, 0.25)).unwrap() > omitted);
        assert!(price(&nag(Some(20), 4.0, 0.25)).is_err(), "not 1 + 6k");
        assert_eq!(price(&nag(None, 0.0, 0.25)).unwrap(), None);
        assert_eq!(price(&base_req()).unwrap(), None);
    }

    #[test]
    fn load_rejects_single_file_source() {
        let spec = LoadSpec::new(WeightsSource::File(
            "/tmp/does-not-exist.safetensors".into(),
        ));
        assert!(load(&spec).is_err(), "single-file source must be rejected");
    }

    #[test]
    fn load_rejects_quant_against_dense_manifest() {
        // `spec.quantize` only *asserts* the tier's level; a dir with no `split_model.json` quant
        // manifest is dense, so asking for Q4 there is a hard error (never a silent bf16 run / an
        // on-the-fly requant — that is not the Mochi tier mechanism).
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let spec = LoadSpec::new(WeightsSource::Dir(dir.clone())).with_quant(mlx_gen::Quant::Q4);
        assert!(
            load(&spec).is_err(),
            "Q4 against a dense (manifest-less) dir must error"
        );
    }

    #[test]
    fn cancel_flag_field_is_reachable() {
        // Sanity: the cooperative-cancel field used by generate_impl exists and is default-false.
        let req = base_req();
        let _c: &CancelFlag = &req.cancel;
        assert!(!req.cancel.is_cancelled());
    }
}
