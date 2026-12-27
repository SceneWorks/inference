//! SCAIL-2 provider: capability surface, registration, snapshot/config resolution, and the
//! [`Generator`] entrypoint.
//!
//! [`Generator::generate`] maps the [`GenerationRequest`] conditioning onto the SCAIL-2 inputs and
//! runs the live [`crate::generate()`] denoise pipeline: the primary **reference character** is a
//! [`Conditioning::Reference`] image paired with its color-coded [`Conditioning::Mask`]; the
//! **driving video + per-frame color masks** are a [`Conditioning::ControlClip`]; `video_mode ==
//! "replacement"` toggles the cross-identity `replace_flag` (else animation). Inference LoRA(s) from
//! [`LoadSpec::adapters`] (the Bias-Aware DPO refinement LoRA + a lightx2v step-distill lightning
//! LoRA, sc-5451) install onto the DiT as forward-time residuals. Animation accepts up to six ordered character/mask pairs.

use std::path::PathBuf;

use mlx_gen::gen_core;
use mlx_gen::{
    default_seed, AdapterSpec, Capabilities, Conditioning, ConditioningKind, Error,
    GenerationOutput, GenerationRequest, Generator, Image, LoadSpec, Modality, ModelDescriptor,
    Progress, Quant, ReplacementMode, Result, SizeFloor, WeightsSource,
};
use mlx_gen_wan::config::MAX_AREA_14B;
use mlx_gen_wan::pipeline::reject_over_area_dims;
use mlx_gen_wan::SolverKind;

use crate::config::Scail2Config;
use crate::generate::{align, Scail2Job, DIM_ALIGN};

use gen_core_family::scail2::{SEGMENT_LEN, SEGMENT_OVERLAP};
/// Upstream `generate()` sampler defaults: 40 steps, shift 5.0 (3.0 at 480p), guide 5.0, 16 fps.
const DEFAULT_STEPS: u32 = 40;
const DEFAULT_SHIFT: f32 = 5.0;
const DEFAULT_GUIDANCE: f32 = 5.0;
const DEFAULT_FPS: u32 = 16;

/// SceneWorks/engine model id. A still image is `num_frames == 1`.
pub const MODEL_ID: &str = "scail2_14b";

/// Direct, behavior-bearing files in every canonical `SceneWorks/scail2-mlx` tier.
pub const SHARED_TIER_FILES: &[&str] = &[
    "config.json",
    "dit.safetensors",
    "t5_encoder.safetensors",
    "tokenizer.json",
    "clip.safetensors",
    "vae.safetensors",
];

/// Primary typed route declaration for SCAIL-2 (`REG-1`, `AP5`).
pub(crate) fn route_scail2() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "scail2",
        backend: "mlx",
        modality: Modality::Video,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("umt5_xxl", None)],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                // Reference character image + its color-coded segmentation mask; driving video +
                // per-frame color masks map to ControlClip.
                kinds: vec![
                    ConditioningKind::Reference,
                    ConditioningKind::Mask,
                    ConditioningKind::ControlClip,
                ],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::RequiresReference,
                supports_negative_prompt: true,
                modules: vec!["clip_vit_h14"],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec!["uni_pc", "dpmpp_2m", "unipc", "dpm++"],
                schedulers: Vec::new(),
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("scail2_wan_dit").with_nag(scail2_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("wan_z16_vae"),
                output_latent_space: Some(&mlx_gen::gen_core::WAN_Z16_VIDEO_LATENT_SPACE),
                pixel_stride: Some(DIM_ALIGN),
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&gen_core::SCAIL2_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "scail2-mlx",
                "transformer",
                gen_core::adapter_routing::families::scail2_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["umt5_xxl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::ConditioningEncode,
                        ["clip_vit_h14", "wan_z16_vae"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["scail2_wan_dit"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["wan_z16_vae"],
                        true,
                    ),
                ],
                // The root-only provider always stages UMT5 + CLIP ahead of the DiT and has no
                // request-selectable Resident mode. This is physical staging, not a shared control.
                supports_sequential_offload: false,
                unconditionally_engages_staged_residency: true,
                supports_kv_cache: true,
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::scail2_memory_contract_spec()),
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::scail2_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            // sc-18317: the graph-evaluation cadence + FFN chunk this provider's shared Wan
            // `DitMemoryConfig` consumes.
            execution: crate::generate::EXECUTION_SURFACE,
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 32,
            max_size: 1280,
            size_floor: SizeFloor::ResolvedDownstreamExplicitGrid {
                multiple: DIM_ALIGN,
            },
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::BackendGlobalSeeded,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS),
            guidance: Some(DEFAULT_GUIDANCE),
            sampler: Some("uni_pc"),
            schedule: None,
            shift: Some(DEFAULT_SHIFT),
            strength: None,
            dimensions: Some((832, 480)),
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
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
        .with_memory_execution_registration(crate::memory_strategy::MEMORY_EXECUTION),
    }
}

/// Stable identity + advertised capabilities for SCAIL-2 (Wan2.1-14B I2V end-to-end character
/// animation: reference image + driving video + color-coded masks → animated/identity-replaced video;
/// plain single-scale CFG; packed-token conditioning + per-source RoPE + CLIP image cross-attn).
pub fn descriptor() -> ModelDescriptor {
    route_scail2().compute_descriptor()
}

/// The loaded SCAIL-2 model: resolved config + snapshot dir + optional load-time quant. The heavy
/// components (DiT / VAE / UMT5 / CLIP) are staged per-stage inside [`crate::generate()`].
pub struct Scail2 {
    load_binding: gen_core::RenderLoadBinding,
    descriptor: ModelDescriptor,
    config: Scail2Config,
    root: PathBuf,
    /// Q4/Q8 load-time quant (sc-5445) — applied to the DiT in [`crate::generate::generate`].
    quant: Option<Quant>,
    /// Inference LoRA(s) from [`LoadSpec::adapters`] (the Bias-Aware DPO / lightx2v lightning LoRA,
    /// sc-5451) — installed onto the DiT as forward-time residuals in [`crate::generate::generate`].
    adapters: Vec<AdapterSpec>,
    memory_strategy: Option<crate::memory_strategy::PreparedMemory>,
}

/// Load SCAIL-2 from a converted MLX snapshot directory (`dit.safetensors` + `config.json` +
/// `Wan2.1_VAE.pth` + `umt5-xxl/` + the open-CLIP XLM-RoBERTa ViT-H/14 visual encoder), as published
/// to `SceneWorks/scail2-mlx`.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    let root =
        match &spec.weights {
            WeightsSource::Dir(p) => p.clone(),
            WeightsSource::File(_) => return Err(Error::Msg(
                "scail2: expected a model directory (converted MLX snapshot), not a single file"
                    .into(),
            )),
        };
    if !root.exists() {
        return Err(Error::Msg(format!(
            "scail2: snapshot dir does not exist: {}",
            root.display()
        )));
    }
    // A snapshot outside the canonical public-animation artifact — a non-canonical revision, or a
    // packed Q4/Q8 tier this provider still advertises in `supported_quants` — carries no public
    // memory evidence, but it must still load and render. A hard `?` here made every such load
    // fail. The memory seams fail closed on `None` (`memory_strategy_safety_check` Rejects, and
    // `validate` refuses a request that asks for memory), so dropping the receipt admits nothing.
    let memory_strategy = crate::memory_strategy::PreparedMemory::prepare(spec).ok();
    let config = Scail2Config::from_model_dir(&root)?;
    if let Some(memory) = &memory_strategy {
        memory.ensure_unchanged(&spec.adapters)?;
    }
    Ok(Box::new(Scail2 {
        load_binding: gen_core::RenderLoadBinding::from_video_spec(spec),
        descriptor: descriptor(),
        config,
        root,
        quant: spec.quantize,
        adapters: spec.adapters.clone(),
        memory_strategy,
    }))
}

impl Scail2 {
    fn generate_execution_attempt(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        if let Some(memory) = &self.memory_strategy {
            memory.ensure_unchanged(&self.adapters)?;
        }
        let output = self.run(req, observer, on_progress)?;
        if let Some(memory) = &self.memory_strategy {
            memory.ensure_unchanged(&self.adapters)?;
        }
        Ok(output)
    }
}

fn registered_inputs<'a>(
    descriptor: &ModelDescriptor,
    req: &'a GenerationRequest,
) -> Result<(
    gen_core::generator::Scail2CharacterReferences<'a>,
    gen_core::ControlClipRef<'a>,
    (u32, u32),
)> {
    descriptor
        .capabilities
        .validate_request(descriptor.id, req)?;
    let characters =
        gen_core::generator::Scail2CharacterReferences::from_request(descriptor.id, req)?;
    let driving = req.control_clip().ok_or_else(|| {
        Error::Msg(
            "scail2: a ControlClip (driving video frames + per-frame color masks) is required"
                .into(),
        )
    })?;
    reject_unimplemented_control_clip_knobs(req)?;

    // Explicit geometry is already on the advertised 32-pixel grid. A `0x0` sentinel first
    // resolves to the driving frame's native size, then is aligned below while that source-media
    // origin is still known.
    let first: &Image = driving
        .frames
        .first()
        .ok_or_else(|| Error::Msg("scail2: the ControlClip has no driving frames".into()))?;
    let (resolved_width, resolved_height) = resolve_target_size(req, first);
    // The second half of `SizeFloor::ResolvedDownstream` (sc-16167). `impl_generator!`'s
    // `generate` does not call `validate`, so this must run here and not only there — the same
    // reason the shared floor is re-checked at the top of this function.
    reject_unrenderable_geometry(
        &descriptor.capabilities,
        req,
        resolved_width,
        resolved_height,
    )?;
    // Preserve the source-media origin distinction exactly once: a sentinel-resolved geometry
    // may be floored to the render lattice, while an explicit off-grid request has already been
    // rejected by the advertised floor above. `Scail2Job` itself accepts exact geometry only.
    let (width, height) = if req.width == 0 && req.height == 0 {
        (align(resolved_width) as u32, align(resolved_height) as u32)
    } else {
        (resolved_width, resolved_height)
    };

    Ok((characters, driving, (width, height)))
}

pub(crate) fn compile_video_plan(
    _spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::VideoPlanLayout>> {
    registered_layout(req).map(Some)
}

/// MLX's windowing: full windows only, an incomplete trailing window dropped
/// ([`crate::generate::job_segments`]). The one source of the tail: the price, the plan layout,
/// and the rendered windows all read it.
pub(crate) const SEGMENT_TAIL: gen_core_family::scail2::SegmentTail =
    gen_core_family::scail2::SegmentTail::FullWindows;

fn registered_layout(req: &GenerationRequest) -> gen_core::Result<gen_core::VideoPlanLayout> {
    let descriptor = descriptor();
    let (characters, driving, size) = registered_inputs(&descriptor, req)?;
    gen_core_family::scail2::video_layout(
        SEGMENT_TAIL,
        gen_core::MemoryBudgetDomain::UnifiedMemory,
        size,
        1 + characters.additional.len(),
        driving,
    )
}

/// SW-7522: the extra bytes an active NAG request adds, priced at the geometry this provider
/// renders rather than the raw request. The canvas comes from [`registered_inputs`] (a `0x0`
/// request resolves from the first driving frame onto the 32 lattice, bounded by
/// [`reject_unrenderable_geometry`]), the frames from the driving clip cut into this backend's
/// windows, and the reference rows from the packed characters and half-resolution poses the DiT
/// carries beside the target. Inactive NAG costs nothing and resolves nothing.
fn scail2_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    gen_core_family::scail2::request_nag_workspace_bytes(
        &descriptor.capabilities,
        req,
        SEGMENT_TAIL,
        || {
            let (characters, driving, size) = registered_inputs(descriptor, req)?;
            Ok((size, 1 + characters.additional.len(), driving))
        },
    )
}

impl Generator for Scail2 {
    fn video_load_binding(&self) -> Option<&gen_core::RenderLoadBinding> {
        Some(&self.load_binding)
    }

    fn validate_video_plan(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> gen_core::Result<()> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        if &registered_layout(req)? != plan.layout() {
            return Err(gen_core::Error::Unsupported(
                "scail2: compiled video layout differs from this decoder and source".into(),
            ));
        }
        Ok(())
    }

    fn video_memory_evidence_tier(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<gen_core::MemoryNumericTier>> {
        self.validate_video_plan(plan, req)?;
        Ok(self
            .memory_strategy
            .as_ref()
            .filter(|_| crate::memory_strategy::validate_generation_request(req).is_ok())
            .map(|memory| memory.structural_evidence.tier))
    }

    fn project_video_memory_context(
        &self,
        plan: &gen_core::VideoRenderPlan,
        req: &GenerationRequest,
        context: &mut gen_core::MemoryRunContext,
    ) -> gen_core::Result<bool> {
        self.validate_video_plan(plan, req)?;
        let Some(memory) = &self.memory_strategy else {
            return Ok(false);
        };
        if crate::memory_strategy::validate_generation_request(req).is_err() {
            return Ok(false);
        }
        plan.check_inputs(req)?;
        memory.ensure_unchanged(&self.adapters)?;
        let revision = crate::memory_strategy::request_evidence_revision(
            &memory.structural_evidence,
            req,
            context.selection,
        )?;
        gen_core_family::scail2::project_catalog_context(
            self.descriptor.backend,
            req,
            plan.geometry(),
            &memory.contract,
            &memory.structural_evidence,
            revision,
            context,
        )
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
            let output = self.generate_execution_attempt(req, active_observer, &mut |event| {
                mlx_gen::video_execution::without_capture(|| on_progress(event));
            })?;
            let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
            report.nag = scail2_nag_report(&self.descriptor, req)?;
            Ok(report)
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> mlx_gen::gen_core::Result<Option<u64>> {
        scail2_nag_workspace_bytes(&self.descriptor, req)
    }

    fn validate(&self, req: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        // Gate on `req.memory`, mirroring the Candle sibling (and the since-retired SVD). Running
        // the exact Resident envelope for *every* request hard-rejected the documented `0x0`
        // resolve-from-clip sentinel and the multi-character Reference/Mask pairs this pipeline
        // still accepts.
        if req.memory.is_some() {
            let memory = self.memory_strategy.as_ref().ok_or_else(|| {
                mlx_gen::gen_core::Error::Unsupported(format!(
                    "{MODEL_ID}: memory request requires the sealed canonical receipt"
                ))
            })?;
            crate::memory_strategy::validate_generation_request(req)?;
            // The executing request must be the one the admitted scope opened.
            crate::memory_strategy::validate_active_request(memory, req)?;
        }
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, req)?;
        // SW-7522: NAG refuses CFG and PAG with a typed reason before any work.
        self.descriptor.capabilities.resolve_nag(req)?;
        // Preflight also accepts incomplete requests for geometry-only probes. Once character
        // entries are supplied, they must form the same ordered pairs the renderer consumes.
        if req.conditioning.iter().any(|entry| {
            matches!(
                entry,
                Conditioning::Reference { .. }
                    | Conditioning::Mask { .. }
                    | Conditioning::MultiReference { .. }
            )
        }) {
            gen_core::generator::Scail2CharacterReferences::from_request(self.descriptor.id, req)?;
        }
        // sc-20262 — refuse the ControlClip knobs this pipeline does not implement, rather than
        // silently dropping them. Runs on BOTH seams (`impl_generator!`'s `generate` does not call
        // `validate`), same as the geometry gate below.
        reject_unimplemented_control_clip_knobs(req)?;
        // The RESOLVED geometry, which the shared floor above cannot see (sc-16167). Only the `0x0`
        // sentinel needs the driving clip to resolve; an EXPLICIT size is checkable with no clip at
        // all, and must be — candle's `validate` area-checks `req` unconditionally, so gating the
        // whole thing behind a clip would leave the pre-flight divergent whenever the conditioning is
        // not attached yet. `None` only when the sentinel has nothing to resolve against, which `run`
        // reports as its own missing-ControlClip error rather than as a geometry one.
        resolve_pre_flight_size(req).map_or(Ok(()), |(w, h)| {
            Ok(reject_unrenderable_geometry(
                &self.descriptor.capabilities,
                req,
                w,
                h,
            )?)
        })
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        mlx_gen::video_execution::without_capture(|| {
            self.generate_execution_attempt(req, None, on_progress)
        })
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref().map(|memory| &memory.contract)
    }

    fn structural_resident_evidence(
        &self,
    ) -> Option<&mlx_gen::gen_core::MemoryStructuralResidentEvidence> {
        self.memory_strategy
            .as_ref()
            .map(|memory| &memory.structural_evidence)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        self.memory_strategy.as_ref().map_or_else(
            || mlx_gen::gen_core::MemorySafetyDecision::Reject {
                reason: format!("{MODEL_ID}: legacy snapshot has no public memory evidence"),
            },
            |memory| crate::memory_strategy::safety_check(memory, context),
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        let Some(memory) = &self.memory_strategy else {
            return Ok(None);
        };
        crate::memory_strategy::prepare_execution(memory, context)
    }
}

/// The geometry the pipeline will actually render: the request's `width`/`height` where non-zero,
/// else the driving clip's first frame (SCAIL-2's "match the driving video" convention). Per axis,
/// matching [`Scail2::run`] — only the zero axis is filled from the frame.
fn resolve_target_size(req: &GenerationRequest, first: &Image) -> (u32, u32) {
    (
        if req.width > 0 {
            req.width
        } else {
            first.width
        },
        if req.height > 0 {
            req.height
        } else {
            first.height
        },
    )
}

/// [`resolve_target_size`] for the pre-flight, where the driving clip may not be attached yet:
/// `None` exactly when the request needs one and has none.
///
/// A half-sentinel (`0x512`) still needs the clip, and cannot reach here anyway — the shared floor
/// range-checks it, since only `0x0` is exempt.
fn resolve_pre_flight_size(req: &GenerationRequest) -> Option<(u32, u32)> {
    if req.width > 0 && req.height > 0 {
        return Some((req.width, req.height));
    }
    req.control_clip()
        .and_then(|c| c.frames.first())
        .map(|first| resolve_target_size(req, first))
}

/// Refuse the [`Conditioning::ControlClip`] knobs SCAIL-2 does not implement (sc-20262).
///
/// SCAIL-2 consumes the ControlClip as a **driving video + per-frame color masks** — `run` reads
/// `frames` and `mask` and nothing else. The other three fields belong to the LTX / Wan-VACE
/// replace_person mask-injection mechanism, which this pipeline does not have:
///
/// * `masking_strength` weights a mask-injection step count (`ceil(steps · masking_strength)`) —
///   SCAIL-2 has no mask-injection stage to weight; the driving masks are consumed as color-coded
///   region labels, not as a blend.
/// * `start_frame` aligns the clip to an output latent frame — SCAIL-2's segmented driving loop
///   starts at frame 0 by construction (`SEGMENT_LEN` / `SEGMENT_OVERLAP`).
/// * `mode` is the replacement granularity — SCAIL-2 re-renders the whole tracked person, so there
///   is no face-only vs full-person branch here to select.
///
/// Until sc-20262 these were silently dropped: a caller who set one got a render that ignored it
/// with no diagnostic. The sc-19571 rule is that a control either works or is refused with a clear
/// error, so this is the refusal. It fires **only on a non-default value** — a request carrying the
/// contract defaults (`1.0` / `0` / [`ReplacementMode::default`]) passes through unchanged, which is
/// every request SceneWorks builds today.
///
/// Typed [`Error::Unsupported`], not [`Error::Msg`]: the worker classifies `Unsupported` as a
/// user-facing invalid-payload refusal and `Msg` as an opaque internal engine failure.
fn reject_unimplemented_control_clip_knobs(req: &GenerationRequest) -> Result<()> {
    let Some(clip) = req.control_clip() else {
        return Ok(());
    };
    if clip.masking_strength != 1.0 {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} does not implement masking_strength (got {}); remove it or leave it at the \
             default 1.0 — SCAIL-2 consumes the ControlClip masks as color-coded region labels and \
             has no mask-injection stage to weight",
            clip.masking_strength
        )));
    }
    if clip.start_frame != 0 {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} does not implement start_frame (got {}); remove it or leave it at the \
             default 0 — SCAIL-2's segmented driving loop starts at frame 0 by construction",
            clip.start_frame
        )));
    }
    if clip.mode != ReplacementMode::default() {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} does not implement mode (got {:?}); remove it or leave it at the default \
             {:?} — SCAIL-2 re-renders the whole tracked person, so there is no replacement \
             granularity to select",
            clip.mode,
            ReplacementMode::default()
        )));
    }
    Ok(())
}

/// Refuse a geometry SCAIL-2 does not advertise, **before** the render — the second half of the
/// [`SizeFloor::ResolvedDownstream`] contract (sc-16167).
///
/// The shared floor deliberately exempts the `0x0` sentinel from its size-range check, because `0`
/// means "resolve from the driving video" and range-checking it would reject the convention. That
/// exemption promises the provider re-checks what it resolved to; until this function existed, no
/// provider did, so an auto-sized request was bounded by nothing at all: a 4K driving clip resolved
/// to `3840x2160` against declared bounds of `32..=1280` and rendered. Nothing downstream would have
/// caught it — [`crate::generate::align`] only snaps to the [`DIM_ALIGN`] lattice, so 4K becomes
/// `3840x2144`, not a working resolution. On a 14B DiT with a packed conditioning sequence over 2x
/// the plain token count, that is minutes of GPU time ending in an OOM instead of a fast refusal.
///
/// Both bounds are checked, because neither implies the other:
///
/// * the **range**, per edge, against the descriptor's own `min_size`/`max_size` — read from
///   [`Capabilities`] rather than re-typed here, so the check can never drift from the advertisement
///   a weights-free consumer holds;
/// * the **area**, via the shared [`reject_over_area_dims`], because `max_size` alone bounds each
///   edge independently — `1280x1280` is 1.64 Mpx with both edges inside `max_size`. That half is
///   what the candle twin has enforced since sc-11215 and MLX never did (F-090's edge, epic 11146's
///   "class-wide sweeps have edges"), so it bites on an **explicit** size too, not only the sentinel.
///
/// The range half, by contrast, is new **only** on the sentinel path: an explicit out-of-range size
/// was already refused by the shared floor above, which exempts `0x0` and nothing else.
///
/// # Explicit-grid and sentinel parity
///
/// The **area** halves now agree: both measure the lattice-aligned geometry — what actually renders.
/// candle used to measure `req.width * req.height` raw, so a request between the two, e.g. `1280x730`
/// (934 400 raw, 901 120 once `730` floors to `704`), was refused there and accepted here; sc-16197
/// moved `candle-gen-scail2`'s area helper onto its render lattice.
///
/// sc-16198 then removed the observable explicit-request band: both backends advertise the 32-pixel
/// grid and reject an off-grid explicit size before either area calculation. MLX still measures
/// lattice-aligned geometry here because this function also checks a size resolved from the driving
/// clip, whose source-media geometry may be off-grid.
///
/// sc-16199 subsequently brought the Candle sibling onto this same safe sentinel contract: both
/// backends now resolve `0x0` from the driving clip and bound the resolved geometry before rendering.
///
/// The paired [`reject_off_grid`](mlx_gen_wan::pipeline::reject_off_grid) from the `model_vace.rs`
/// site cannot be applied to this *resolved* geometry unchanged: it would refuse an ordinary
/// `640x360` driving clip that renders at `640x352`, even though the caller never chose that size.
/// The asymmetry is now explicit in
/// [`SizeFloor::ResolvedDownstreamExplicitGrid`](mlx_gen::gen_core::SizeFloor::ResolvedDownstreamExplicitGrid):
/// explicit sizes are exact-or-rejected; resolved source-media sizes retain the alignment.
///
/// Deliberately a refusal, not a downscale. Silently rendering a geometry the caller did not ask for
/// is the exact shape epic 15448 exists to eliminate, and `resolve_capped_dims`' silent refit was
/// already removed from the wan family for that reason (sc-12308). The message instead **names** the
/// largest in-envelope geometry at the source aspect ([`suggest_in_envelope`]), so the caller re-sends
/// with an explicit `width`/`height` and keeps the same driving clip — `run` resizes the driving
/// frames to the target either way. That suggestion is a statement about what this engine will
/// *accept*, not a measured memory fit.
///
/// sc-15807 is building the typed carrier for exactly this shape (inference#333, draft at time of
/// writing): `Error::GeometryRefused { reason, requested_width, requested_height, alternative:
/// Option<(u32, u32)> }`. [`suggest_in_envelope`] already returns that `Option<(u32, u32)>`, so the
/// upgrade here is swapping the [`Error::Msg`] below for that variant — the refusal itself, and the
/// decision to refuse rather than downscale, do not change. What changes is that the alternative
/// stops being prose a caller has to parse.
fn reject_unrenderable_geometry(
    caps: &Capabilities,
    req: &GenerationRequest,
    width: u32,
    height: u32,
) -> Result<()> {
    // Which half of the request produced this geometry, so the caller knows where to change it.
    let origin = if req.width == 0 && req.height == 0 {
        "resolved from the driving video"
    } else {
        "requested"
    };
    let range = width < caps.min_size
        || width > caps.max_size
        || height < caps.min_size
        || height > caps.max_size;
    let area = reject_over_area_dims(MODEL_ID, width, height, DIM_ALIGN, DIM_ALIGN, MAX_AREA_14B);
    if !range && area.is_ok() {
        return Ok(());
    }
    let reason = if range {
        format!(
            "each edge must be within {}..={}",
            caps.min_size, caps.max_size
        )
    } else {
        // The area the gate measured, not `width × height` — those differ off-lattice, and quoting
        // the raw product would send the caller looking for an off-by-one that isn't there. Every
        // sibling refusal reports the measured area the same way (`mlx-gen-wan/src/pipeline.rs`).
        let (aw, ah) = (
            width / DIM_ALIGN * DIM_ALIGN,
            height / DIM_ALIGN * DIM_ALIGN,
        );
        format!(
            "the rendered {aw}×{ah} is {} px, over the max area {MAX_AREA_14B} px",
            aw as usize * ah as usize
        )
    };
    let advice = match suggest_in_envelope(width, height, caps.min_size, caps.max_size) {
        Some((sw, sh)) => format!(
            "pass an explicit width/height — the largest geometry this engine accepts at this aspect \
             is {sw}×{sh} (the same driving clip is resized to whatever target you set)"
        ),
        None => "pass an explicit width/height inside the advertised range".to_string(),
    };
    Err(Error::Msg(format!(
        "{MODEL_ID}: {width}×{height} ({origin}) is outside this model's advertised size envelope — \
         {reason}; {advice}"
    )))
}

/// The largest geometry inside SCAIL-2's advertised envelope that holds `w`/`h`'s aspect ratio and
/// lands on the [`DIM_ALIGN`] lattice the pipeline renders on — the actionable half of
/// [`reject_unrenderable_geometry`]'s message.
///
/// A descending walk of the lattice rather than the obvious `w · min(max_size/w, √(max_area/w·h))`,
/// because that form is a float round-trip feeding a **truncating** `as u32`: whenever the product
/// lands at `x.999…` rather than exactly `x`, the truncation drops a whole [`DIM_ALIGN`] step and the
/// suggestion comes out one lattice narrower than the right answer. Whether a given ratio trips it
/// depends on `f64` rounding — not a property worth depending on. The walk is at most
/// `max_size / DIM_ALIGN` (40) iterations of integer arithmetic and cannot drift at all.
///
/// At each candidate width the aspect-derived height is tried **rounded up** to the lattice before
/// rounded down, taking the larger of the two whenever it still fits. That tie-break is what keeps
/// the suggestion on a bucket a user recognises: a `1080x1920` phone clip yields `704x1280`, which is
/// a resolution the model manifest actually advertises, where preferring the rounded-down `704x1248`
/// would name a geometry on no menu entry anywhere in the product. Landing off every advertised
/// bucket is precisely the failure sc-12308 exists to prevent, and it would be perverse to reproduce
/// it in the message telling the caller how to avoid it.
///
/// The widest candidate is the **source** snapped down onto the lattice, never `max_size`: a
/// suggestion that upscales past the driving clip is not an answer to "this is too big". A source
/// below `min_size` therefore yields no candidate and returns `None`, which is honest — no
/// in-envelope geometry matches its aspect at or below its own size — and the caller falls back to
/// the generic "inside the advertised range" advice. `None` also covers a degenerate zero edge,
/// which has no aspect to preserve.
fn suggest_in_envelope(w: u32, h: u32, min_size: u32, max_size: u32) -> Option<(u32, u32)> {
    if w == 0 || h == 0 {
        return None;
    }
    let step = u64::from(DIM_ALIGN);
    let clamp = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    // `min_size` can never be below one lattice step here, so the `-=` below cannot underflow.
    let floor = min_size.max(DIM_ALIGN);
    let mut sw = clamp(u64::from(w.min(max_size)) / step * step);
    while sw >= floor {
        // The exact aspect target `sw·h/w`, taken to the lattice both ways. Integer throughout: a
        // float round-trip through a truncating `as u32` can drop a whole step on an `x.999…`.
        let (num, den) = (u64::from(sw) * u64::from(h), u64::from(w));
        let up = clamp(num.div_ceil(den * step) * step);
        let down = clamp(num / den / step * step);
        for sh in [up, down] {
            if sh >= min_size && sh <= max_size && sw as usize * sh as usize <= MAX_AREA_14B {
                return Some((sw, sh));
            }
        }
        sw -= DIM_ALIGN;
    }
    None
}

impl Scail2 {
    /// Map the request conditioning onto a [`Scail2Job`] and run the denoise pipeline.
    fn run(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        let neg = req.negative_prompt.clone().unwrap_or_default();
        let job = scail2_job(&self.descriptor, req, &neg)?;
        crate::generate::generate_observed(
            &self.root,
            &self.config,
            &job,
            self.quant,
            &self.adapters,
            &req.cancel,
            observer,
            on_progress,
        )
    }
}

/// SCAIL-2's NAG on its DiT text cross-attention (SW-7522): the shared route declaration, CFG off
/// at guidance 1.0, one 14B Wan DiT workspace.
pub fn scail2_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::scail2_nag_capability()
}

/// The NAG receipt of a finished render: every denoise step of every window ran NAG.
fn scail2_nag_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    let Some(config) = descriptor.capabilities.resolve_nag(req)? else {
        return Ok(None);
    };
    let job = scail2_job(descriptor, req, "")?;
    let windows = crate::generate::job_segments(&job)?.len();
    let steps = job.steps.saturating_mul(windows);
    Ok(Some(config.execution_report(
        u32::try_from(steps).unwrap_or(u32::MAX),
    )))
}

/// Map the request conditioning onto a [`Scail2Job`].
fn scail2_job<'a>(
    descriptor: &ModelDescriptor,
    req: &'a GenerationRequest,
    negative_prompt: &'a str,
) -> Result<Scail2Job<'a>> {
    let (characters, driving, (width, height)) = registered_inputs(descriptor, req)?;
    Ok(Scail2Job {
        prompt: &req.prompt,
        negative_prompt,
        width,
        height,
        reference: characters.primary,
        additional: characters.additional,
        driving_frames: driving.frames,
        driving_masks: driving.mask,
        replace_flag: replace_flag_for_request(req),
        seed: req.seed.unwrap_or_else(default_seed),
        steps: req.steps.unwrap_or(DEFAULT_STEPS) as usize,
        shift: req.scheduler_shift.unwrap_or(DEFAULT_SHIFT),
        guidance: req.guidance.unwrap_or(DEFAULT_GUIDANCE),
        sampler: SolverKind::from_name(req.sampler.as_deref().unwrap_or("uni_pc")),
        fps: req.fps.unwrap_or(DEFAULT_FPS),
        segment_len: SEGMENT_LEN,
        segment_overlap: SEGMENT_OVERLAP,
        // sc-18317: carry the request's typed execution selections into the engine-internal job.
        memory: req.memory,
        nag: descriptor.capabilities.resolve_nag(req)?,
    })
}

/// SCAIL-2's provider mode is the engine's cross-identity switch. Legacy requests that predate the
/// explicit mode remain animation; the memory-backed public surface validates the only two accepted
/// values before this mapping is reached.
fn replace_flag_for_request(req: &GenerationRequest) -> bool {
    req.video_mode.as_deref() == Some("replacement")
}

#[cfg(test)]
mod tests {
    /// SW-7522: SCAIL-2 declares NAG on its DiT with CFG off at guidance 1.0. CFG on (explicitly
    /// or by the route default) and PAG refuse with a typed error, phi 0 / alpha 0 resolve to no
    /// guidance, and a job carrying NAG with CFG on is refused before any work.
    #[test]
    fn scail2_declares_nag_and_refuses_cfg_and_pag() {
        use super::gen_core;
        let d = super::descriptor();
        assert_eq!(d.capabilities.nag, Some(super::scail2_nag_capability()));
        assert_eq!(
            super::DEFAULT_GUIDANCE,
            gen_core_family::wan_nag::SCAIL2_DEFAULT_GUIDANCE,
            "the shared declaration carries this route's default"
        );
        let request = |guidance: Option<f32>| super::GenerationRequest {
            prompt: "a dancer".into(),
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
        assert!(d
            .capabilities
            .resolve_nag(&request(Some(1.0)))
            .unwrap()
            .is_some());
        assert!(d.capabilities.resolve_nag(&request(Some(5.0))).is_err());
        assert!(d.capabilities.resolve_nag(&request(None)).is_err());
        let mut pag = request(Some(1.0));
        pag.features.pag = Some(gen_core::PagConfig {
            scale: 1.5,
            ..Default::default()
        });
        assert!(d.capabilities.resolve_nag(&pag).is_err());
        let mut off = request(Some(1.0));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        assert!(d.capabilities.resolve_nag(&off).unwrap().is_none());
        let mut off = request(Some(1.0));
        off.features.nag.as_mut().unwrap().alpha = 0.0;
        assert!(d.capabilities.resolve_nag(&off).unwrap().is_none());
    }

    #[test]
    fn scail2_video_plan_projects_only_the_sealed_worker_request() {
        use crate::memory_strategy::{tests, PreparedMemory};
        let (_temp, spec) = tests::fixture_spec("bf16", None);
        let memory = PreparedMemory::prepare(&spec).unwrap();
        let req = tests::request("animation", 832, 480, 45);
        let context = tests::admitted_context(&memory, &req, gen_core::MemoryCacheState::Warm);
        let mut generator = unloaded();
        generator.load_binding = gen_core::RenderLoadBinding::from_video_spec(&spec);
        generator.adapters = spec.adapters.clone();
        generator.memory_strategy = Some(memory);
        gen_core_testkit::scail2::assert_projected_context(
            crate::provider_registry().unwrap(),
            &generator,
            &spec,
            &req,
            context,
        );
    }

    /// The fully optimized composition the app selects when the resident one does not fit: accepted
    /// on a deferred load without adapters, refused where the loaded contract cannot stream blocks.
    #[test]
    fn scail2_video_plan_projects_the_optimized_composition_only_where_it_can_run() {
        use crate::memory_strategy::{tests, PreparedMemory};
        let optimize = |context: &mut gen_core::MemoryRunContext,
                        memory: &PreparedMemory,
                        req: &GenerationRequest| {
            context.selection.strategy = gen_core::MemoryStrategy::BoundedTransformerResidency;
            context.selection.parameters = gen_core::MemoryStrategyParameters {
                stage_residency: Some(true),
                decode_tile_edge: Some(192),
                decode_overlap: Some(64),
                attention_chunk_size: Some(crate::memory_strategy::SCAIL2_ATTENTION_CHUNK_SIZES[0]),
                transformer_window_size: Some(1),
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
            };
            context.optimization_authority = gen_core::MemoryOptimizationAuthority::Estimated;
            context.evidence_revision = crate::memory_strategy::request_evidence_revision(
                &memory.structural_evidence,
                req,
                context.selection,
            )
            .unwrap();
        };
        let build = |spec: &LoadSpec, memory: PreparedMemory| {
            let mut generator = unloaded();
            generator.load_binding = gen_core::RenderLoadBinding::from_video_spec(spec);
            generator.adapters = spec.adapters.clone();
            generator.memory_strategy = Some(memory);
            generator
        };
        for mode in ["animation", "replacement"] {
            let (_temp, spec) = tests::fixture_spec("bf16", None);
            let spec = spec.with_load_shape(gen_core::LoadShape::DeferredMaterialization);
            let memory = PreparedMemory::prepare(&spec).unwrap();
            let req = tests::request(mode, 1280, 704, 77);
            let mut context =
                tests::admitted_context(&memory, &req, gen_core::MemoryCacheState::Cold);
            context.overlay = None;
            optimize(&mut context, &memory, &req);
            gen_core_testkit::scail2::assert_projected_context(
                crate::provider_registry().unwrap(),
                &build(&spec, memory),
                &spec,
                &req,
                context,
            );
        }

        // Eager loads and adapter loads cannot stream transformer blocks.
        let (_eager_temp, eager) = tests::fixture_spec("bf16", None);
        let (_adapter_temp, adapted) =
            tests::fixture_spec("bf16", Some(("lora", gen_core::AdapterKind::Lora)));
        let adapted = adapted.with_load_shape(gen_core::LoadShape::DeferredMaterialization);
        for spec in [eager, adapted] {
            let memory = PreparedMemory::prepare(&spec).unwrap();
            let req = tests::request("animation", 832, 480, 45);
            let mut context =
                tests::admitted_context(&memory, &req, gen_core::MemoryCacheState::Cold);
            context.overlay = (!spec.adapters.is_empty()).then(|| "adapter".to_owned());
            optimize(&mut context, &memory, &req);
            let plan = crate::provider_registry()
                .unwrap()
                .compile_video_plan(MODEL_ID, &spec, &req)
                .unwrap()
                .unwrap();
            let error = build(&spec, memory)
                .project_video_memory_context(&plan, &req, &mut context)
                .unwrap_err()
                .to_string();
            assert!(error.contains("BoundedTransformerResidency"), "{error}");
        }
    }

    #[test]
    fn scail2_video_plan_tracks_registered_characters_and_backend_windows() {
        let generator = unloaded();
        gen_core_testkit::scail2::assert_registered_characters_and_windows(
            crate::provider_registry().unwrap(),
            &generator,
            |req| registered_inputs(generator.descriptor(), req).unwrap().0,
        );
    }

    use super::*;
    use mlx_gen::ReplacementMode;

    /// sc-20799: the Resident receipt is one exact canonical dense-bf16 artifact, but that is a
    /// *memory* surface. Hard-`?`-ing `PreparedMemory::prepare` in `load` made every other
    /// snapshot — a non-canonical revision, and every packed Q4/Q8 tier this provider still
    /// advertises in `supported_quants` — unloadable.
    #[test]
    fn a_non_canonical_or_packed_snapshot_still_loads_without_memory_evidence() {
        for quant in [None, Some(Quant::Q4), Some(Quant::Q8)] {
            let tmp = tempfile::tempdir().unwrap();
            std::fs::write(tmp.path().join("config.json"), "{}").unwrap();
            let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
            spec.quantize = quant;
            let generator = load(&spec).expect("non-canonical snapshot must stay loadable");
            assert!(
                generator.memory_strategy_contract().is_none(),
                "{quant:?}: an unsealed snapshot has no public memory evidence"
            );
            // ...and it fails closed: a request that asks for memory is refused, not admitted.
            let mut memory_request = GenerationRequest {
                video_mode: Some("animation".into()),
                ..Default::default()
            };
            memory_request.memory = Some(mlx_gen::gen_core::GenerationMemory::default());
            assert!(generator.validate(&memory_request).is_err(), "{quant:?}");
        }
    }

    #[test]
    fn provider_mode_selects_the_exact_engine_replace_flag() {
        for (mode, expected) in [
            (Some("animation"), false),
            (Some("replacement"), true),
            (None, false),
        ] {
            let request = GenerationRequest {
                video_mode: mode.map(Into::into),
                ..Default::default()
            };
            assert_eq!(replace_flag_for_request(&request), expected, "{mode:?}");
        }
    }

    /// **sc-18317 — the declared execution domains are exactly the ones this provider consumes.**
    ///
    /// SCAIL-2 consumes the shared Wan `DitMemoryConfig`'s graph-evaluation cadence and FFN chunk
    /// (`generate::SCAIL2_MEM_DEFAULT` ships a non-`OFF` production value for both), so both numeric
    /// domains are declared and admitted on the production `validate` path. CFG batching is refused:
    /// the shared Wan solver exposes no batching axis. The attention query chunk is deliberately not a
    /// request domain at all — bounding attention scratch is the memory ladder's rung 3.
    #[test]
    fn execution_domains_are_declared_exactly_where_this_provider_consumes_them() {
        let caps = descriptor().capabilities;
        assert!(caps.execution.declaration_errors().is_empty());
        assert!(caps.execution.graph_eval_cadence_blocks.is_supported());
        assert!(caps.execution.ffn_chunk_rows.is_supported());
        assert!(!caps.execution.cfg_batching.is_supported());

        // The resolve-downstream sentinel: SCAIL-2 sizes from its driving frames.
        let request = |memory| mlx_gen::GenerationRequest {
            prompt: "a fox".into(),
            width: 0,
            height: 0,
            count: 1,
            steps: Some(1),
            memory: Some(memory),
            ..Default::default()
        };

        caps.validate_request(
            MODEL_ID,
            &request(mlx_gen::gen_core::GenerationMemory {
                graph_eval_cadence: Some(mlx_gen::gen_core::GraphEvalCadence::new(5).unwrap()),
                ffn_chunk: Some(mlx_gen::gen_core::FfnChunk::new(8192).unwrap()),
                ..Default::default()
            }),
        )
        .expect("both declared domains must be admitted on the production floor");
        caps.validate_request(
            MODEL_ID,
            &request(mlx_gen::gen_core::GenerationMemory::default()),
        )
        .expect("an unset execution selection must validate");

        let error = caps
            .validate_request(
                MODEL_ID,
                &request(mlx_gen::gen_core::GenerationMemory {
                    cfg_batching: Some(mlx_gen::gen_core::CfgBatching::Batched),
                    ..Default::default()
                }),
            )
            .expect_err("SCAIL-2 must refuse a CFG batching selection");
        assert!(matches!(error, mlx_gen::gen_core::Error::Unsupported(_)));
        let message = error.to_string();
        assert!(message.contains("cfg_batching"), "{message}");
        assert!(message.contains("unset"), "{message}");
    }

    #[test]
    fn declares_unconditional_staged_residency_without_a_selectable_control() {
        let capabilities = descriptor().capabilities;
        assert!(!capabilities.supports_sequential_offload);
        assert!(capabilities.unconditionally_engages_staged_residency);
        assert_eq!(
            capabilities.staged_residency_availability(),
            mlx_gen::StagedResidencyAvailability::UnconditionallyEngaged,
        );
    }

    /// A weights-free [`Scail2`] whose [`Scail2::run`] hits the shared floor before any load. Sound
    /// because every check under test runs before `root` is touched, and a *passing* request errors
    /// further in regardless — on the missing conditioning, the undecodable stub pixels, or finally
    /// `root` itself. Used to prove the floor rejects an out-of-surface request on the auto-size path
    /// without weights. Positive cases therefore assert the *specific* later error they should reach
    /// ([`CLEARED_THE_FLOOR`] / [`CLEARED_THE_GEOMETRY_GATE`]), never a bare `is_err`.
    fn unloaded() -> Scail2 {
        Scail2 {
            load_binding: gen_core::RenderLoadBinding::from_video_spec(&LoadSpec::new(
                WeightsSource::Dir(PathBuf::from("/nonexistent-scail2-snapshot")),
            )),
            descriptor: descriptor(),
            config: Scail2Config::default(),
            root: PathBuf::from("/nonexistent-scail2-snapshot"),
            quant: None,
            adapters: Vec::new(),
            memory_strategy: None,
        }
    }

    /// F-158: with `width == height == 0` (scail2's "match the driving-video size" sentinel), `run`
    /// routes through `validate_request_skip_size` — so the whole shared floor except the size-range
    /// check still fires. An oversized count and an unadvertised sampler are both rejected on the
    /// auto-size path, before any weight load.
    #[test]
    fn floor_fires_on_auto_size_path() {
        let m = unloaded();
        let mut noop = |_: Progress| {};

        // Oversized count (max_count == 1) — rejected even though dims are the 0x0 auto sentinel.
        let bad_count = GenerationRequest {
            width: 0,
            height: 0,
            count: 4,
            ..Default::default()
        };
        let err = m
            .run(&bad_count, None, &mut noop)
            .expect_err("oversized count must be rejected on the auto-size path");
        assert!(
            err.to_string().contains("count"),
            "expected a count-range rejection, got: {err}"
        );

        // Unadvertised sampler (scail2 advertises two curated samplers and their legacy spellings); count == 1 so the sampler is
        // the failing check.
        let bad_sampler = GenerationRequest {
            width: 0,
            height: 0,
            count: 1,
            sampler: Some("euler".into()),
            ..Default::default()
        };
        let err = m
            .run(&bad_sampler, None, &mut noop)
            .expect_err("unadvertised sampler must be rejected on the auto-size path");
        assert!(
            err.to_string().contains("sampler"),
            "expected an unsupported-sampler rejection, got: {err}"
        );
    }

    /// The first conditioning lookup `run` performs after the shared floor. Reaching it is proof the
    /// floor **passed** — which is what makes the positive cases below non-vacuous: every weights-free
    /// `run` ends in an error, so `is_err()` alone would assert nothing at all.
    const CLEARED_THE_FLOOR: &str = "a Reference character image is required";

    /// F-158 read the other way round: an **explicit** size is still range-checked, and only the full
    /// `0x0` sentinel is exempt.
    ///
    /// This is the integration-level gate for the regression that motivated advertising
    /// [`SizeFloor::ResolvedDownstream`](mlx_gen::gen_core::SizeFloor::ResolvedDownstream). Reading
    /// that variant as a blanket opt-out deletes SCAIL-2's explicit-size rejection outright, and
    /// nothing downstream catches it: `min_size`/`max_size` appear nowhere in this crate outside
    /// [`descriptor`], so an out-of-range explicit size flows straight into [`Scail2Job`] and is
    /// rendered. gen-core's unit tests pin [`Capabilities`] in isolation; this pins that SCAIL-2's own
    /// `generate` — the thing a caller actually invokes — still gets the rejection.
    ///
    /// The half-sentinel rows are a behaviour **change**, not a re-assertion. The hand-rolled branch
    /// this replaced tested `req.width > 0 && req.height > 0`, so `0x4096` took the size-skipping path
    /// and its explicit 4096 height was accepted against declared bounds of 32..=1280.
    ///
    /// Weights-free: `run` validates before it touches `self.root`, so a rejected request never loads.
    #[test]
    fn run_range_checks_explicit_sizes_and_exempts_only_the_full_sentinel() {
        let m = unloaded();
        let mut noop = |_: Progress| {};

        for (w, h, why) in [
            (16, 16, "below min_size"),
            (4096, 4096, "above max_size"),
            (
                0,
                4096,
                "half-sentinel: the height is explicit and above max_size",
            ),
            (
                4096,
                0,
                "half-sentinel: the width is explicit and above max_size",
            ),
            (
                0,
                16,
                "half-sentinel: the height is explicit and below min_size",
            ),
        ] {
            let req = GenerationRequest {
                width: w,
                height: h,
                ..Default::default()
            };
            let err = m
                .run(&req, None, &mut noop)
                .expect_err("an out-of-range explicit size must never reach the pipeline")
                .to_string();
            assert!(
                err.contains("outside supported range"),
                "{w}x{h} ({why}) must be rejected by the advertised size range, got: {err}"
            );
        }

        for (w, h, why) in [
            (0, 0, "the resolve-from-the-driving-video sentinel"),
            (512, 512, "an in-range explicit size"),
            (32, 1280, "the inclusive bounds themselves"),
        ] {
            let req = GenerationRequest {
                width: w,
                height: h,
                ..Default::default()
            };
            let err = m
                .run(&req, None, &mut noop)
                .expect_err("no request renders without weights")
                .to_string();
            assert!(
                err.contains(CLEARED_THE_FLOOR),
                "{w}x{h} ({why}) must clear the size floor and fail later on missing conditioning, \
                 got: {err}"
            );
        }
    }

    #[test]
    fn explicit_off_grid_size_is_refused() {
        let m = unloaded();
        for (width, height) in [(1280, 730), (730, 1280)] {
            let req = GenerationRequest {
                width,
                height,
                count: 1,
                ..Default::default()
            };

            let err = Generator::validate(&m, &req)
                .expect_err("an explicit off-grid size must be refused before generation")
                .to_string();
            assert!(
                err.contains("multiples of 32") && err.contains(&format!("{width}×{height}")),
                "the refusal must name the required grid and requested size, got: {err}"
            );
        }
        assert_eq!(
            descriptor()
                .capabilities
                .size_floor
                .explicit_size_multiple(),
            Some(DIM_ALIGN)
        );
    }

    /// All three size verdicts a caller can obtain must be the **same** verdict.
    ///
    /// The point of putting `size_floor` on [`Capabilities`] is that a consumer can type-check a
    /// request before paying for a multi-gigabyte load and get the provider's *real* answer. That
    /// holds only while three separately-reachable paths agree, and until this change two of them
    /// did not:
    ///
    /// 1. the published [`descriptor`]'s capabilities — what a consumer has **before** any load;
    /// 2. [`Generator::validate`] — the pre-flight on a loaded provider (`impl_generator!` routes it
    ///    to the plain [`Capabilities::validate_request`], and always has);
    /// 3. the floor `generate` runs on itself — the only one that can actually stop a render.
    ///
    /// (2) and (3) disagreed about the sentinel: `validate` range-checked `0x0` and said **no**,
    /// while `generate` hand-rolled the exemption and rendered it. And (1) and (3) disagreed about
    /// half-sentinels: the hand-rolled predicate `req.width > 0 && req.height > 0` is *looser* than
    /// the advertisement, so `0x512` and `4096x0` skipped the size check entirely while a consumer
    /// reading the descriptor was told they would be rejected. Those rows go red if the branch comes
    /// back — which is the regression class this test exists for.
    ///
    /// Deliberately NOT covered here: a wrong `size_floor` **value** on the descriptor. Flip it to
    /// `RangeChecked` and all three move together — they read one field — so this stays green and
    /// [`run_range_checks_explicit_sizes_and_exempts_only_the_full_sentinel`] is what fails. The two
    /// are complementary: that one pins the absolute behaviour, this one pins the coupling.
    #[test]
    fn every_reachable_size_verdict_is_the_same_verdict() {
        let m = unloaded();
        let mut noop = |_: Progress| {};
        let published = descriptor();

        for (w, h) in [
            (0, 0),
            (512, 512),
            (16, 16),
            (4096, 4096),
            (0, 512),
            (512, 0),
            (32, 1280),
            (1280, 730),
            (730, 1280),
        ] {
            let req = GenerationRequest {
                width: w,
                height: h,
                ..Default::default()
            };
            // (1) what a weights-free consumer computes from the published descriptor,
            let advertised_ok = published
                .capabilities
                .validate_request(MODEL_ID, &req)
                .is_ok();
            // (2) what the loaded provider's own pre-flight says,
            let validate_ok = Generator::validate(&m, &req).is_ok();
            // (3) and what the floor inside `generate` actually enforces. `run` always errors without
            // weights, so "the floor accepted it" is read off the message, not off `is_ok`.
            let enforced_ok = m
                .run(&req, None, &mut noop)
                .expect_err("no request renders without weights")
                .to_string()
                .contains(CLEARED_THE_FLOOR);
            assert_eq!(
                (advertised_ok, validate_ok),
                (enforced_ok, enforced_ok),
                "{w}x{h}: descriptor accepted={advertised_ok}, Generator::validate \
                 accepted={validate_ok}, the floor inside generate accepted={enforced_ok} — a \
                 caller that trusts either pre-flight would be wrong about this request",
            );
        }
    }

    // ---------------------------------------------------------------------------------------
    // sc-16167: the RESOLVED geometry is bounded.
    // ---------------------------------------------------------------------------------------

    /// An `w`x`h` image with an empty pixel buffer. Sound for these tests because the geometry gate
    /// reads `width`/`height` only and runs before any pixel decode — materializing 4K RGB buffers
    /// (~25 MB each) would test nothing. A request that *clears* the gate then dies on these stub
    /// pixels inside `crate::generate::generate` (`image_to_chw` decodes all four inputs before the
    /// first file read), which is what [`CLEARED_THE_GEOMETRY_GATE`] matches — the snapshot dir is
    /// never reached.
    fn img(w: u32, h: u32) -> Image {
        Image {
            width: w,
            height: h,
            pixels: Vec::new(),
        }
    }

    /// A single-frame driving clip at `w`x`h`.
    fn clip(w: u32, h: u32) -> Conditioning {
        Conditioning::ControlClip {
            frames: vec![img(w, h)],
            mask: vec![img(w, h)],
            masking_strength: 1.0,
            start_frame: 0,
            mode: ReplacementMode::default(),
        }
    }

    /// The full SCAIL-2 conditioning set: reference character + its color mask + a `w`x`h` driving
    /// clip. `run` looks all three up **before** it resolves the geometry, so a request missing any
    /// of them dies on the lookup and never reaches the gate — which would make every assertion
    /// about the gate inside `generate` vacuous.
    fn conditioning(w: u32, h: u32) -> Vec<Conditioning> {
        vec![
            Conditioning::Reference {
                image: img(64, 64),
                strength: None,
            },
            Conditioning::Mask { image: img(64, 64) },
            clip(w, h),
        ]
    }

    /// An auto-sized request (`0x0`) whose driving clip is `w`x`h`.
    fn auto_sized(w: u32, h: u32) -> GenerationRequest {
        GenerationRequest {
            width: 0,
            height: 0,
            count: 1,
            conditioning: conditioning(w, h),
            ..Default::default()
        }
    }

    #[test]
    fn missing_adapter_refuses_before_pixel_or_component_preparation() {
        let root = tempfile::tempdir().unwrap();
        let mut model = unloaded();
        model.root = root.path().to_owned();
        model.adapters.push(mlx_gen::AdapterSpec::new(
            model.root.join("missing-adapter.safetensors"),
            1.0,
            mlx_gen::AdapterKind::Lora,
        ));
        // The empty root cannot supply any component, and the sized input contains
        // no RGB bytes. The first error must identify the unreadable adapter.
        let error = model
            .generate(&auto_sized(32, 32), &mut |_| {
                panic!("prepared an invalid request")
            })
            .unwrap_err()
            .to_string();
        let header_error = crate::lora::has_diff_patch_keys(&model.adapters[0].path).unwrap_err();
        assert_eq!(
            error,
            mlx_gen::gen_core::Error::from(header_error).to_string()
        );
        model.adapters.clear();
        let pixel_error = model
            .generate(&auto_sized(32, 32), &mut |_| {
                panic!("encoded invalid pixels")
            })
            .unwrap_err()
            .to_string();
        assert!(
            pixel_error.contains(CLEARED_THE_GEOMETRY_GATE),
            "{pixel_error}"
        );
        assert_ne!(error, pixel_error);
    }

    /// The substring that identifies this gate's refusal, distinct from the shared floor's
    /// "outside supported range".
    const REFUSED: &str = "advertised size envelope";

    /// The error a request reaches once it has cleared the geometry gate — the stub pixel buffers
    /// failing to decode inside `crate::generate::generate`. The positive counterpart of
    /// [`REFUSED`], and the reason the accepting cases below are not vacuous: every weights-free
    /// `run` errors, so "did not produce the refusal" alone would also pass if the request had died
    /// *earlier* (a missing Reference, a floor rejection) and never reached the gate at all.
    const CLEARED_THE_GEOMETRY_GATE: &str = "image pixel buffer";

    /// The story's headline case: a 4K driving clip on the `0x0` sentinel resolves to `3840x2160`
    /// against declared bounds of `32..=1280` and used to render. The shared floor cannot catch it —
    /// [`SizeFloor::ResolvedDownstream`] exempts the sentinel by design, and `align()` only snaps 4K
    /// to `3840x2144`, so nothing downstream bounded it either.
    ///
    /// Both the `Generator::validate` pre-flight and the floor inside `generate` must refuse, because
    /// `impl_generator!`'s `generate` does not call `validate` — a gate on only one of them leaves
    /// the other path unbounded.
    #[test]
    fn auto_size_refuses_an_over_envelope_driving_clip() {
        let m = unloaded();
        let mut noop = |_: Progress| {};

        for (w, h, why) in [
            (3840, 2160, "4K — 8.29 Mpx, 9x the area cap"),
            (
                1920,
                1080,
                "1080p — 2.07 Mpx, both over the cap and over max_size",
            ),
            (
                2560,
                720,
                "at the area cap but the long edge is over max_size",
            ),
        ] {
            let req = auto_sized(w, h);
            let pre = Generator::validate(&m, &req)
                .expect_err("the pre-flight must refuse an over-envelope resolved geometry")
                .to_string();
            assert!(
                pre.contains(REFUSED) && pre.contains(&format!("{w}×{h}")),
                "{w}x{h} ({why}) must be refused by validate naming the resolved size, got: {pre}"
            );
            assert!(
                pre.contains("resolved from the driving video"),
                "{w}x{h} ({why}): the refusal must say the size came from the clip, got: {pre}"
            );

            let ran = m
                .run(&req, None, &mut noop)
                .expect_err("the render path must refuse it too")
                .to_string();
            assert!(
                ran.contains(REFUSED),
                "{w}x{h} ({why}) must be refused inside generate, not only by validate, got: {ran}"
            );
        }
    }

    /// The complement, and what stops the gate from being "refuse everything". A clip inside the
    /// envelope resolves and proceeds.
    ///
    /// Two rows carry weight beyond "an ordinary size passes":
    ///
    /// * `1280x720` — the family's canonical 720p, `921_600` px **as typed**, which is
    ///   `MAX_AREA_14B` exactly. It passes for a reason worth pinning: the cap is measured on the
    ///   geometry that actually renders, and `720` floors onto the `DIM_ALIGN` lattice to `704`, so
    ///   the measured area is `901_120`. A gate that judged the raw request instead would sit one
    ///   pixel of slack away from refusing the model's own headline resolution.
    /// * `960x960` — both edges already on the lattice, so the measured area *is* `921_600`. That is
    ///   the row that pins the cap as a strict `>`; relaxing it to `>=` refuses this and only this.
    #[test]
    fn auto_size_accepts_an_in_envelope_driving_clip() {
        let m = unloaded();
        let mut noop = |_: Progress| {};

        for (w, h, why) in [
            (832, 480, "the model's default bucket"),
            (
                640,
                360,
                "an ordinary off-grid source clip whose resolved geometry is aligned downstream",
            ),
            (1280, 704, "the widest advertised bucket"),
            (
                1280,
                720,
                "canonical 720p — at the cap as typed, under it once lattice-aligned",
            ),
            (
                960,
                960,
                "EXACTLY at MAX_AREA_14B once aligned — the cap is a strict >",
            ),
            (480, 832, "portrait"),
        ] {
            let req = auto_sized(w, h);
            Generator::validate(&m, &req)
                .unwrap_or_else(|e| panic!("{w}x{h} ({why}) must clear the pre-flight, got: {e}"));
            // `run` errors regardless (no weights), so the assertion is the POSITIVE marker of
            // having got past the gate — not merely the absence of its message, which a request
            // that died earlier would also satisfy.
            let ran = m
                .run(&req, None, &mut noop)
                .expect_err("no request renders without weights")
                .to_string();
            assert!(
                ran.contains(CLEARED_THE_GEOMETRY_GATE),
                "{w}x{h} ({why}) must clear the geometry gate inside generate, got: {ran}"
            );
        }
    }

    /// The gate judges the **rendered** geometry, so it covers an explicit size too — closing a
    /// candle/MLX divergence that has nothing to do with the sentinel.
    ///
    /// `1280x1280` has both edges inside `max_size` and so clears the shared range check, but it is
    /// 1.64 Mpx — 1.8x the area cap. The candle twin has rejected it since sc-11215
    /// (`candle-gen-scail2/src/pipeline.rs`'s `reject_over_area`); MLX had no area check at all, so
    /// one manifest entry meant two different things per backend.
    #[test]
    fn explicit_over_area_is_refused_even_though_both_edges_are_in_range() {
        let m = unloaded();
        let over = GenerationRequest {
            width: 1280,
            height: 1280,
            count: 1,
            conditioning: conditioning(832, 480),
            ..Default::default()
        };
        // The shared range check passes it — proof this test is not just re-asserting the floor.
        descriptor()
            .capabilities
            .validate_request(MODEL_ID, &over)
            .expect("1280x1280 is within min_size..=max_size on both edges");

        let err = Generator::validate(&m, &over)
            .expect_err("1280x1280 is 1.8x the area cap and must be refused")
            .to_string();
        assert!(
            err.contains(REFUSED) && err.contains(&MAX_AREA_14B.to_string()),
            "expected an area refusal naming the cap, got: {err}"
        );
        assert!(
            err.contains("requested"),
            "an explicit size must not be reported as resolved from the clip, got: {err}"
        );

        // And with NO conditioning at all. Only the `0x0` sentinel needs the clip to resolve, so
        // gating the whole check behind one would leave the pre-flight blind exactly when a consumer
        // uses it as intended — type-checking a geometry before assembling multi-megabyte
        // conditioning. candle's `validate` area-checks unconditionally; this is that parity.
        let bare = GenerationRequest {
            width: 1280,
            height: 1280,
            count: 1,
            ..Default::default()
        };
        let err = Generator::validate(&m, &bare)
            .expect_err("an explicit over-area size must be refused with no clip attached")
            .to_string();
        assert!(
            err.contains(REFUSED),
            "expected the area refusal without conditioning, got: {err}"
        );
    }

    /// The refusal has to be actionable, so the suggested geometry must itself be one the gate would
    /// accept — a suggestion that would be refused in turn is worse than none.
    ///
    /// The expected pairs are pinned exactly, not merely bounds-checked. Three rows carry an argument
    /// beyond "it fits":
    ///
    /// * `1920x1080` and `3840x2160` both land on `1280x704`, and `1080x1920` on `704x1280` — all
    ///   resolutions the model manifest actually advertises. The round-up-before-round-down tie-break
    ///   is what buys the portrait row: rounding the aspect target down instead gives `704x1248`,
    ///   in-envelope but on no menu entry in the product.
    /// * `1280x1280` lands on `960x960`, `921_600` px — the cap exactly, so this row also pins the
    ///   cap as a strict `>`.
    #[test]
    fn the_suggested_geometry_is_itself_in_envelope() {
        let caps = descriptor().capabilities;
        for (w, h, want) in [
            (1920, 1080, Some((1280, 704))),
            (3840, 2160, Some((1280, 704))),
            (1280, 1280, Some((960, 960))),
            (2560, 720, Some((1280, 384))),
            (1080, 1920, Some((704, 1280))),
            // Below `min_size`: no in-envelope geometry at or under the source, so no suggestion
            // rather than an invented upscale.
            (16, 16, None),
            (0, 0, None),
        ] {
            let got = suggest_in_envelope(w, h, caps.min_size, caps.max_size);
            assert_eq!(got, want, "suggestion for {w}x{h}");

            if let Some((sw, sh)) = got {
                let req = GenerationRequest {
                    width: sw,
                    height: sh,
                    count: 1,
                    ..Default::default()
                };
                // It must clear BOTH the shared floor and this gate.
                caps.validate_request(MODEL_ID, &req).unwrap_or_else(|e| {
                    panic!("suggestion {sw}x{sh} for {w}x{h} fails the shared floor: {e}")
                });
                reject_unrenderable_geometry(&caps, &req, sw, sh).unwrap_or_else(|e| {
                    panic!("suggestion {sw}x{sh} for {w}x{h} would itself be refused: {e}")
                });
                assert_eq!(
                    (sw % DIM_ALIGN, sh % DIM_ALIGN),
                    (0, 0),
                    "suggestion {sw}x{sh} for {w}x{h} is off the {DIM_ALIGN} lattice"
                );
                assert!(
                    sw <= w && sh <= h,
                    "suggestion {sw}x{sh} upscales the {w}x{h} source"
                );
            }
        }
    }

    /// The refusal must name a way forward. An over-envelope clip whose aspect has an in-envelope
    /// geometry gets it named; one that does not falls back to the generic advice instead of
    /// suggesting nothing at all.
    #[test]
    fn the_refusal_names_a_usable_alternative() {
        let m = unloaded();
        let err = Generator::validate(&m, &auto_sized(3840, 2160))
            .expect_err("4K must be refused")
            .to_string();
        assert!(
            err.contains("1280×704"),
            "the refusal must name the largest in-envelope geometry, got: {err}"
        );

        // A clip below `min_size` on both edges has no in-envelope geometry at or under its own
        // size, so the message carries the generic advice rather than an invented upscale.
        let tiny = Generator::validate(&m, &auto_sized(16, 16))
            .expect_err("a 16x16 clip is below min_size and must be refused")
            .to_string();
        assert!(
            tiny.contains("inside the advertised range") && !tiny.contains("largest advertised"),
            "a sub-min clip must fall back to the generic advice, got: {tiny}"
        );
    }

    /// `Generator::validate` and the floor inside `generate` must agree about the **resolved**
    /// geometry, exactly as [`every_reachable_size_verdict_is_the_same_verdict`] pins them for the
    /// requested one. A consumer that pre-flights with `validate` and then calls `generate` must not
    /// get two different answers — and `impl_generator!` routes them through different code (its
    /// `generate` does not call `validate`), so this coupling is not free: dropping the gate from
    /// either call site alone makes this red.
    ///
    /// Deliberately NOT covered here, same blind spot its sibling documents: deleting the gate from
    /// **both** sites leaves them agreeing on "accept everything" and this stays green.
    /// [`auto_size_refuses_an_over_envelope_driving_clip`] is what fails then. The two are
    /// complementary — that one pins the absolute behaviour, this one pins the coupling.
    #[test]
    fn validate_and_generate_agree_on_the_resolved_geometry() {
        let m = unloaded();
        let mut noop = |_: Progress| {};

        for (w, h) in [
            (832, 480),
            (1280, 720),
            (1280, 736),
            (1920, 1080),
            (3840, 2160),
            (1312, 480),
        ] {
            let req = auto_sized(w, h);
            let validate_ok = Generator::validate(&m, &req).is_ok();
            let generate_ok = !m
                .run(&req, None, &mut noop)
                .expect_err("no request renders without weights")
                .to_string()
                .contains(REFUSED);
            assert_eq!(
                validate_ok, generate_ok,
                "{w}x{h}: validate accepted={validate_ok} but the gate inside generate \
                 accepted={generate_ok}",
            );
        }
    }

    /// A 640x480 request whose driving ControlClip carries one non-default sc-20262 knob.
    fn with_clip_knobs(
        masking_strength: f32,
        start_frame: i32,
        mode: ReplacementMode,
    ) -> GenerationRequest {
        let mut req = GenerationRequest {
            width: 640,
            height: 480,
            count: 1,
            conditioning: conditioning(640, 480),
            ..Default::default()
        };
        if let Some(Conditioning::ControlClip {
            masking_strength: ms,
            start_frame: sf,
            mode: m,
            ..
        }) = req
            .conditioning
            .iter_mut()
            .find(|c| matches!(c, Conditioning::ControlClip { .. }))
        {
            *ms = masking_strength;
            *sf = start_frame;
            *m = mode;
        }
        req
    }

    /// sc-20262 — `masking_strength` / `start_frame` / `mode` were silently dropped. Each is now a
    /// typed [`Error::Unsupported`] naming the field and the model, on **both** seams
    /// (`impl_generator!`'s `generate` does not call `validate`).
    ///
    /// Every case uses a genuinely NON-default value: at the contract defaults the refusal must not
    /// fire at all, which the companion test pins.
    #[test]
    fn non_default_control_clip_knobs_are_refused_by_name_on_both_seams() {
        let m = unloaded();
        let mut noop = |_: Progress| {};

        for (req, field) in [
            (
                with_clip_knobs(0.5, 0, ReplacementMode::default()),
                "masking_strength",
            ),
            (
                with_clip_knobs(1.0, 3, ReplacementMode::default()),
                "start_frame",
            ),
            (
                with_clip_knobs(1.0, 0, ReplacementMode::FullPersonReplaceOutfit),
                "mode",
            ),
        ] {
            // `Generator::validate` is the backend-neutral seam, so the refusal must arrive as the
            // typed `gen_core::Error::Unsupported` — the variant the worker classifies as a
            // user-facing invalid payload rather than an opaque engine failure.
            let err =
                Generator::validate(&m, &req).expect_err("a non-default knob must be refused");
            assert!(
                matches!(err, mlx_gen::gen_core::Error::Unsupported(_)),
                "{field}: typed Unsupported, got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains(field), "{field}: names the field: {msg}");
            assert!(msg.contains(MODEL_ID), "{field}: names the model: {msg}");

            // The `generate` seam refuses it too, rather than only the pre-flight.
            let msg = m
                .run(&req, None, &mut noop)
                .expect_err("no request renders without weights")
                .to_string();
            assert!(
                msg.contains(field) && msg.contains(MODEL_ID),
                "{field}: generate must refuse it too, got: {msg}"
            );
        }
    }

    /// sc-20262 — the refusal fires **only** on a value a caller actually set. A request carrying
    /// the contract defaults (`1.0` / `0` / [`ReplacementMode::default`]) — which is every request
    /// SceneWorks builds today — validates, and inside `generate` reaches the pixel decode, proving
    /// it cleared the new gate rather than dying earlier.
    #[test]
    fn default_control_clip_knobs_still_pass_unchanged() {
        let m = unloaded();
        let mut noop = |_: Progress| {};
        let req = with_clip_knobs(1.0, 0, ReplacementMode::default());

        Generator::validate(&m, &req).expect("a default-valued ControlClip must still validate");
        let msg = m
            .run(&req, None, &mut noop)
            .expect_err("no request renders without weights")
            .to_string();
        assert!(
            msg.contains(CLEARED_THE_GEOMETRY_GATE),
            "a default request must reach the pixel decode, got: {msg}"
        );
    }

    // -------------------------------------------------------------------------------------------
    // SW-7522: active NAG is priced at the geometry this provider renders. Weights-free: the price
    // is arithmetic over the provider's own resolver and windowing.
    // -------------------------------------------------------------------------------------------

    /// A `width` x `height` request with active NAG (CFG off), `characters` ordered character
    /// pairs and a `frames`-frame driving clip whose frames are `clip`. Stub pixels: the resolver
    /// reads only geometry.
    fn nag_request(
        width: u32,
        height: u32,
        clip: (u32, u32),
        frames: usize,
        characters: usize,
    ) -> GenerationRequest {
        let mut conditioning = Vec::new();
        for _ in 0..characters {
            conditioning.push(Conditioning::Reference {
                image: img(64, 64),
                strength: None,
            });
            conditioning.push(Conditioning::Mask { image: img(64, 64) });
        }
        conditioning.push(Conditioning::ControlClip {
            frames: vec![img(clip.0, clip.1); frames],
            mask: vec![img(clip.0, clip.1); frames],
            masking_strength: 1.0,
            start_frame: 0,
            mode: ReplacementMode::default(),
        });
        GenerationRequest {
            prompt: "a dancer".into(),
            width,
            height,
            count: 1,
            guidance: Some(1.0),
            video_mode: Some("animation".into()),
            conditioning,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn nag_price(req: &GenerationRequest) -> gen_core::Result<Option<u64>> {
        let priced = scail2_nag_workspace_bytes(&descriptor(), req);
        // The trait seam the worker calls is this function.
        assert_eq!(
            format!("{priced:?}"),
            format!("{:?}", unloaded().request_nag_workspace_bytes(req))
        );
        priced
    }

    /// The declared workspace at `size` with `frames` target frames and `reference_rows` beside.
    fn nag_expected(size: (u32, u32), frames: u32, reference_rows: u64) -> u64 {
        scail2_nag_capability()
            .incremental_workspace_bytes(size.0, size.1, Some(frames), 1, 512, 512, reference_rows)
            .unwrap()
    }

    /// Half-resolution pose rows of one latent frame at 832x480: (240 / 16) x (416 / 16).
    const POSE_ROWS_832X480: u64 = 15 * 26;

    #[test]
    fn nag_prices_the_auto_sized_canvas_resolved_from_the_driving_clip() {
        let workspace = gen_core_family::wan_nag::WAN_14B_NAG_WORKSPACE;
        let auto = nag_request(0, 0, (832, 480), 45, 1);
        let priced = nag_price(&auto).unwrap().expect("active NAG is priced");
        assert_eq!(
            nag_price(&nag_request(832, 480, (832, 480), 45, 1)).unwrap(),
            Some(priced),
            "0x0 renders the clip's 832x480"
        );
        // 12 latent frames of 1,560 target rows; one canvas of character rows plus 12
        // half-resolution pose frames beside them.
        assert_eq!(workspace.frame_target_rows(832, 480), 1_560);
        assert_eq!(
            workspace.frame_target_rows(416, 240),
            POSE_ROWS_832X480,
            "pose rows"
        );
        let reference_rows = 1_560 + 12 * POSE_ROWS_832X480;
        assert_eq!(
            priced,
            workspace.incremental_target_workspace_bytes(18_720, 1, 512, 512, reference_rows)
        );
        assert_eq!(priced, nag_expected((832, 480), 45, reference_rows));
        // The trait default priced the 0x0 canvas as one row per latent frame (12 target rows).
        let mut framed = nag_request(0, 0, (832, 480), 45, 1);
        framed.frames = Some(45);
        let default = gen_core::nag_request_workspace_bytes(
            &descriptor().capabilities,
            &framed,
            gen_core::NagRequestShape::of(&framed),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            default,
            workspace.incremental_target_workspace_bytes(12, 1, 512, 512, 1),
            "the default priced 12 target rows and one reference row"
        );
        assert!(priced > default);
    }

    #[test]
    fn nag_prices_the_clip_when_frames_is_unset() {
        let unset = nag_request(832, 480, (832, 480), 45, 1);
        assert_eq!(unset.frames, None);
        let priced = nag_price(&unset)
            .expect("an unset clip length is the driving clip's, never an error")
            .expect("active NAG is priced");
        let mut set = nag_request(832, 480, (832, 480), 45, 1);
        set.frames = Some(45);
        assert_eq!(nag_price(&set).unwrap(), Some(priced));
        assert_eq!(
            priced,
            nag_expected((832, 480), 45, 1_560 + 12 * POSE_ROWS_832X480)
        );
    }

    #[test]
    fn nag_prices_one_window_of_a_long_clip() {
        let window = nag_price(&nag_request(832, 480, (832, 480), SEGMENT_LEN, 1))
            .unwrap()
            .unwrap();
        assert_eq!(
            window,
            nag_expected((832, 480), 81, 1_560 + 21 * POSE_ROWS_832X480)
        );
        for frames in [82usize, 120, 157, 161, 200, 400] {
            assert_eq!(
                nag_price(&nag_request(832, 480, (832, 480), frames, 1)).unwrap(),
                Some(window),
                "{frames} driving frames run windows of exactly {SEGMENT_LEN}"
            );
            let segments = gen_core_family::scail2::resolve_segments(
                SEGMENT_TAIL,
                gen_core::MemoryGeometry {
                    width: 832,
                    height: 480,
                    frames: frames as u32,
                    batch: 1,
                    reference_count: 1,
                },
                SEGMENT_LEN,
                SEGMENT_OVERLAP,
            )
            .unwrap();
            assert!(
                segments
                    .iter()
                    .all(|segment| segment.identity.geometry.frames as usize == SEGMENT_LEN),
                "{frames}: MLX runs only full windows"
            );
        }
    }

    #[test]
    fn nag_prices_an_off_lattice_auto_size_at_the_aligned_canvas() {
        let auto = nag_price(&nag_request(0, 0, (850, 500), 45, 1))
            .unwrap()
            .unwrap();
        assert_eq!(
            nag_price(&nag_request(832, 480, (850, 500), 45, 1)).unwrap(),
            Some(auto)
        );
        assert_eq!(
            auto,
            nag_expected((832, 480), 45, 1_560 + 12 * POSE_ROWS_832X480)
        );
    }

    #[test]
    fn nag_prices_every_character_canvas() {
        let one = nag_price(&nag_request(832, 480, (832, 480), 45, 1))
            .unwrap()
            .unwrap();
        let two = nag_price(&nag_request(832, 480, (832, 480), 45, 2))
            .unwrap()
            .unwrap();
        assert_eq!(
            two,
            nag_expected((832, 480), 45, 2 * 1_560 + 12 * POSE_ROWS_832X480),
            "a second character packs one more canvas of reference rows"
        );
        assert!(two > one);
        // Replacement consumes exactly one character: it prices like animation, and a second
        // pair is the provider's own refusal.
        let mut replacement = nag_request(832, 480, (832, 480), 45, 1);
        replacement.video_mode = Some("replacement".into());
        assert_eq!(nag_price(&replacement).unwrap(), Some(one));
        let mut crowded = nag_request(832, 480, (832, 480), 45, 2);
        crowded.video_mode = Some("replacement".into());
        let refused = nag_price(&crowded).unwrap_err().to_string();
        assert!(
            refused.contains("too many reference/mask pairs"),
            "{refused}"
        );
    }

    #[test]
    fn inactive_nag_costs_nothing_and_resolves_nothing() {
        let mut absent = nag_request(0, 0, (832, 480), 45, 1);
        absent.features.nag = None;
        absent.guidance = None;
        let mut phi = nag_request(0, 0, (832, 480), 45, 1);
        phi.features.nag.as_mut().unwrap().phi = 0.0;
        let mut alpha = nag_request(0, 0, (832, 480), 45, 1);
        alpha.features.nag.as_mut().unwrap().alpha = 0.0;
        for req in [absent, phi, alpha] {
            assert_eq!(nag_price(&req).unwrap(), None);
            // No geometry is resolved: the same request without its clip is still free.
            let mut bare = req.clone();
            bare.conditioning.pop();
            assert_eq!(nag_price(&bare).unwrap(), None);
        }
    }

    #[test]
    fn a_request_the_provider_refuses_returns_the_nag_provider_error() {
        let mut no_clip = nag_request(0, 0, (832, 480), 45, 1);
        no_clip.conditioning.pop();
        let provider = gen_core::Error::from(
            registered_inputs(&descriptor(), &no_clip)
                .map(|_| ())
                .expect_err("SCAIL-2 needs a driving clip"),
        )
        .to_string();
        assert!(provider.contains("ControlClip"), "{provider}");
        assert_eq!(nag_price(&no_clip).unwrap_err().to_string(), provider);
        // An auto size the provider refuses, and NAG the route refuses (CFG on).
        let over = nag_price(&nag_request(0, 0, (3840, 2160), 45, 1))
            .unwrap_err()
            .to_string();
        assert!(over.contains(REFUSED), "{over}");
        let mut cfg = nag_request(832, 480, (832, 480), 45, 1);
        cfg.guidance = Some(5.0);
        assert!(nag_price(&cfg).is_err());
    }
}
