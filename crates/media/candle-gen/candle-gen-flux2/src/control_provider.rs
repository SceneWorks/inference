//! FLUX.2-dev **strict-pose ControlNet** provider (sc-7460, epic 6564) — the candle (Windows/CUDA)
//! sibling of mlx-gen-flux2's `flux2_dev_control` (sc-2292). Strict pose (and the union's
//! canny/depth/hed/mlsd/scribble/gray) on FLUX.2-dev via `alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union`,
//! a VACE-style control branch overlaid on the dev base DiT.
//!
//! **How it conditions:** the pose/union control image is VAE-encoded into the packed transformer
//! latent ([`Flux2Vae::encode_packed`]), packed to `[1, seq, 128]`, then concatenated with a zero
//! inpaint **mask** (4) + a zero **inpaint latent** (128) → the 260-ch control context (the union
//! ControlNet's pose-only channel layout). [`Flux2ControlTransformer`] runs the parity-proven dev DiT
//! plus the control branch ([`Flux2ControlBranch`]): per-block hints are computed once from the
//! post-embedder streams and added into the base image stream after base double blocks `[0, 2, 4, 6]`,
//! scaled by `control_scale` (dev README sweet spot 0.65–0.80). The control context is clean + constant
//! across the denoise (encoded once). dev is guidance-distilled — a single embedded-guidance forward,
//! no true-CFG / negative pass.
//!
//! Bespoke provider (NOT gen-core-registered), worker-invoked by name — the candle pattern for
//! conditioned surfaces (mirrors [`crate::edit_provider`] / the SDXL control providers). The dev base
//! is the 32B flagship, so it loads via the CPU-stage → quantize-onto-GPU path ([`crate::quant`]); the
//! ~8 GB bf16 control overlay loads dense on the device and quantizes in place. Determinism is the
//! candle-lane contract (sc-3673): the seeded CPU init noise reuses [`pipeline::create_noise`].

use std::path::{Path, PathBuf};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{
    GenerationMemory, Image, MemoryProviderContract, MemoryRunContext, PidWeights, PreviewSink,
    Progress, Quant,
};
// `LatentDecoder` brings the `PidDecoder::decode` trait method into scope (sc-8044).
use candle_gen::{CandleError, Result};
use candle_gen_pid::{PidDecoder, PidEngine};

use crate::config::{Flux2Variant, DEFAULT_GUIDANCE_DEV, DEFAULT_STEPS_DEV, SIZE_MULTIPLE};
use crate::edit_provider::preprocess_ref;
use crate::text_encoder::Flux2PromptEncoder;
use crate::transformer::{Flux2ControlBranch, Flux2ControlTransformer};
use crate::vae::Flux2Vae;
use crate::{pipeline, to_image, Pipeline, PID_BACKBONE};

/// Default `control_context_scale` — the dev Fun-Controlnet-Union README sweet spot is 0.65–0.80; the
/// mlx worker defaults to 0.75. Strong pose lock without over-constraining the base.
pub const DEFAULT_CONTROL_SCALE: f32 = 0.75;

/// Paths to the FLUX.2-dev control checkpoints: the dev snapshot dir (`text_encoder/`, `transformer/`,
/// `vae/`, `tokenizer/`) + the Fun-Controlnet-Union overlay (a single `.safetensors` file, e.g.
/// `FLUX.2-dev-Fun-Controlnet-Union-2602.safetensors`, or a dir holding it).
pub struct Flux2ControlPaths {
    /// FLUX.2-dev diffusers snapshot dir.
    pub root: PathBuf,
    /// The Fun-Controlnet-Union control checkpoint (`.safetensors` file or a dir containing it).
    pub control: PathBuf,
    pub adapters: Vec<candle_gen::gen_core::AdapterSpec>,
}

/// One FLUX.2-dev strict-pose control request. dev is guidance-distilled — `guidance` is the embedded
/// scalar (single forward, no negative prompt).
#[derive(Clone)]
pub struct Flux2ControlRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub scheduler_shift: Option<f32>,
    /// Embedded guidance scale (dev default ≈ 4.0).
    pub guidance: f32,
    /// `control_context_scale` — how strongly the control branch locks the base (≈ 0.65–0.80).
    pub control_scale: f32,
    pub seed: u64,
    /// Opt into the PiD super-resolving decoder (epic 7840, sc-8044): when `true` **and** the model was
    /// loaded with [`with_pid`](Flux2Control::with_pid), the final latent is decoded by the `flux2` PiD
    /// student (4× SR → 2K/4K) instead of the native FLUX.2 VAE. `false` (default) keeps the VAE decode.
    pub use_pid: bool,
    /// Per-step latent-preview sink (epic 16948, sc-16955) — the bespoke-request twin of
    /// [`gen_core::GenerationRequest::preview`](candle_gen::gen_core::GenerationRequest::preview),
    /// which this provider cannot carry because it is worker-invoked by name rather than through a
    /// registered descriptor. Default is inert, and an inert sink makes a seeded render
    /// byte-identical to one with no preview at all.
    pub preview: PreviewSink,
    /// Optional Perturbed-Attention Guidance configuration for control-conditioned FLUX.2-dev.
    pub pag: Option<candle_gen::gen_core::PagConfig>,
    /// Optional Normalized Attention Guidance (dev's embedded guidance is not CFG); refuses active
    /// PAG. The control branch reads the positive caption only.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
    /// Cooperative cancellation, checked before each denoise step (the engine contract).
    pub cancel: CancelFlag,
}

impl Default for Flux2ControlRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: DEFAULT_STEPS_DEV as usize,
            sampler: None,
            scheduler: None,
            scheduler_shift: None,
            guidance: DEFAULT_GUIDANCE_DEV,
            control_scale: DEFAULT_CONTROL_SCALE,
            seed: 0,
            use_pid: false,
            preview: PreviewSink::default(),
            pag: None,
            nag: None,
            cancel: CancelFlag::default(),
        }
    }
}

/// A loaded FLUX.2-dev control model: the Mistral text encoder + the dev DiT wrapped in its control
/// branch ([`Flux2ControlTransformer`]) + the VAE **with the encoder** (the control-image encode).
/// `generate` takes `&self` (no per-call mutation), so one load serves many renders.
pub struct Flux2Control {
    pipe: Pipeline,
    te: Option<Flux2PromptEncoder>,
    /// Prompt tokenizer, loaded+parsed **once** at load and reused across encodes (sc-8991 / F-011)
    /// instead of re-parsing `tokenizer.json` per prompt.
    tokenizer: gen_core_tokenizer::TextTokenizer,
    transformer: Option<Flux2ControlTransformer>,
    vae: Option<Flux2Vae>,
    control_path: PathBuf,
    quant: Option<Quant>,
    memory: GenerationMemory,
    memory_contract: Option<MemoryProviderContract>,
    admitted_context: Option<MemoryRunContext>,
    lifecycle: std::sync::Mutex<()>,
    /// Optional PiD super-resolving decoder (epic 7840, sc-8044), attached via [`with_pid`](Self::with_pid).
    /// FLUX.2 control composes the FLUX.2 VAE, so it loads the SAME `flux2` student ([`PID_BACKBONE`]) as
    /// the registered FLUX.2 provider.
    pid: Option<PidEngine>,
    /// Complete caller-prepared identity retained across deferred request materialization.
    prepared_spec: Option<candle_gen::gen_core::LoadSpec>,
}

pub(crate) fn route_control() -> candle_gen::gen_core::RouteRecord {
    let mut route = crate::route_base(Flux2Variant::Dev);
    route.route_id = crate::config::FLUX2_DEV_CONTROL_ID;
    route.structure.conditioning.kinds = vec![candle_gen::gen_core::ConditioningKind::Control];
    route.structure.conditioning.control_kinds =
        Some(candle_gen::gen_core::AcceptedControlKinds::Any);
    route.structure.conditioning.pass0_requirement =
        candle_gen::gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["flux2_controlnet_union"];
    route.structure.conditioning.module_specs =
        vec![crate::transformer::flux2_controlnet_module_spec()];
    route.structure.weight_plan.requires_control_overlay = true;
    route.structure.memory_contract = None;
    route.structure.weight_plan.plan = Some(crate::weight_plan::flux2_control_weight_plan());
    route.structure.denoiser = candle_gen::gen_core::ModelBinding::family_model(
        candle_gen::gen_core::FamilyModelSpec::new("flux2_mmdit")
            .with_pag(Flux2Variant::Dev.pag_capability())
            .with_nag(Flux2Variant::Dev.nag_capability()),
    );
    route.bindings =
        candle_gen::gen_core::RouteBindings::generator(control_report_descriptor, load_control)
            .with_feature_route(Some(crate::config::FLUX2_DEV_ID), control_report_descriptor)
            .with_render_plan(compile_control_feature_route);
    route
}

struct Flux2ControlGenerator {
    descriptor: candle_gen::gen_core::ModelDescriptor,
    spec: candle_gen::gen_core::LoadSpec,
    model: Flux2Control,
}

impl candle_gen::gen_core::Generator for Flux2ControlGenerator {
    fn descriptor(&self) -> &candle_gen::gen_core::ModelDescriptor {
        &self.descriptor
    }

    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        if let Some(plan) = compile_control_feature_route(&self.spec, req)? {
            return self.generate_planned_with_execution(req, &plan, None, None, on_progress);
        }
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::policy("flux2/control_route", self.descriptor.id.into());
        })
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &candle_gen::gen_core::RenderPlan,
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let (report_res, step_cache) =
            candle_gen::step_cache::with_step_cache(req.step_cache, || {
                self.generate_planned_inner(req, plan, execution, observer, on_progress)
            });
        let mut report = report_res?;
        report.step_cache = step_cache;
        Ok(report)
    }

    fn generate_planned_with_execution(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &candle_gen::gen_core::RenderPlan,
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                candle_gen::execution::policy("flux2/control_route", self.descriptor.id.into());
            },
        )
    }

    fn validate(
        &self,
        request: &candle_gen::gen_core::GenerationRequest,
    ) -> candle_gen::gen_core::Result<()> {
        let _ = compile_control_feature_route(&self.spec, request)?;
        Ok(())
    }

    fn generate_with_report(
        &self,
        request: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        if request.features.chained_denoise_passes.is_some() {
            if let Some(plan) = compile_control_feature_route(&self.spec, request)? {
                return self.generate_planned_with_memory_execution(
                    request,
                    &plan,
                    None,
                    None,
                    on_progress,
                );
            }
        }
        let (report, step_cache) =
            candle_gen::step_cache::with_step_cache(request.step_cache, || {
                self.generate_with_optional_run(request, None, on_progress)
            });
        let mut report = report?;
        report.step_cache = step_cache;
        Ok(report)
    }

    fn generate(
        &self,
        request: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationOutput> {
        self.generate_with_report(request, on_progress)?
            .output
            .ok_or_else(|| {
                candle_gen::gen_core::Error::Msg(
                    "flux2_dev_control: generator returned no output".into(),
                )
            })
    }
}

impl Flux2ControlGenerator {
    fn generate_with_optional_run(
        &self,
        request: &candle_gen::gen_core::GenerationRequest,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        <Self as candle_gen::gen_core::Generator>::validate(self, request)?;
        let (control_image, scale) = match request.conditioning.as_slice() {
            [candle_gen::gen_core::Conditioning::Control { image, scale, .. }] => (image, *scale),
            _ => {
                return Err(candle_gen::gen_core::Error::Unsupported(
                    "flux2_dev_control requires exactly one Control conditioning image".into(),
                ));
            }
        };
        let steps = request
            .steps
            .map(|s| s as usize)
            .unwrap_or(DEFAULT_STEPS_DEV as usize);
        let guidance = request.guidance.unwrap_or(DEFAULT_GUIDANCE_DEV);
        let control_scale = scale
            .or(request.control_scale)
            .unwrap_or(DEFAULT_CONTROL_SCALE);
        let base_seed = run.map_or_else(|| request.seed.unwrap_or(0), |r| r.plan().base_seed());
        if let Some(run) = run {
            run.begin_conditioning()?;
            run.end_conditioning()?;
            run.begin_rendering()?;
        }
        let mut images = Vec::with_capacity(request.count as usize);
        // The PAG/NAG receipts the model-level report carries; every image of the request shares
        // them (only the seed differs). A planned run counts the plan's denoise steps.
        let mut guidance_reports = None;
        for idx in 0..request.count {
            if let Some(run) = run {
                run.reset_image_denoise_phases();
            }
            let control_req = Flux2ControlRequest {
                prompt: request.prompt.clone(),
                width: request.width,
                height: request.height,
                steps,
                sampler: request.sampler.as_deref().map(str::to_owned),
                scheduler: request.scheduler.as_deref().map(str::to_owned),
                scheduler_shift: request.scheduler_shift,
                guidance,
                control_scale,
                seed: base_seed.wrapping_add(idx as u64),
                use_pid: request.use_pid(),
                preview: request.preview.clone(),
                pag: request.features.pag.clone(),
                nag: request.features.nag.clone(),
                cancel: request.cancel.clone(),
            };
            if guidance_reports.is_none() {
                let reports = match run {
                    Some(run) => control_reports_for_steps(
                        &control_req,
                        run.plan().denoise_sigmas().len().saturating_sub(1) as u32,
                    ),
                    None => resolve_control_reports(&control_req),
                };
                guidance_reports = Some(reports.map_err(candle_gen::gen_core::Error::from)?);
            }
            images.push(
                self.model
                    .generate_with_run(&control_req, control_image, run, on_progress)
                    .map_err(candle_gen::gen_core::Error::from)?,
            );
            if let Some(run) = run {
                run.finish_image_denoise_phases()?;
            }
        }
        if let Some(run) = run {
            run.finish_rendering();
        }
        let mut report = candle_gen::gen_core::GenerationReport::from_output(
            candle_gen::gen_core::GenerationOutput::Images(images),
        );
        if let Some((pag, nag)) = guidance_reports {
            report.pag = pag;
            report.nag = nag;
        }
        Ok(report)
    }

    fn generate_planned_inner(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &candle_gen::gen_core::RenderPlan,
        _execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        <Self as candle_gen::gen_core::Generator>::validate(self, req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&candle_gen::gen_core::RenderLoadBinding::from_spec(
            &self.spec,
        ))?;
        let run = candle_gen::gen_core::RenderRun::with_phase_observer(plan, &req.cancel, observer);
        self.generate_with_optional_run(req, Some(&run), on_progress)
    }
}

pub(crate) fn load_control(
    spec: &candle_gen::gen_core::LoadSpec,
) -> candle_gen::gen_core::Result<Box<dyn candle_gen::gen_core::Generator>> {
    spec.validate_prepared_file_pins()?;
    candle_gen::gen_core::reject_unknown_components(spec, &[], control_report_descriptor().id)?;
    if !spec.extra_controls.is_empty() || spec.identity.is_some() || spec.ip_adapter.is_some() {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "flux2_dev_control does not accept extra control, identity, or IP-Adapter overlays"
                .into(),
        ));
    }
    let root = match &spec.weights {
        candle_gen::gen_core::WeightsSource::Dir(root) => root.clone(),
        candle_gen::gen_core::WeightsSource::File(_) => {
            return Err(candle_gen::gen_core::Error::Msg(
                "flux2_dev_control requires a FLUX.2-dev snapshot directory".into(),
            ));
        }
    };
    let control = match &spec.control {
        Some(
            candle_gen::gen_core::WeightsSource::File(path)
            | candle_gen::gen_core::WeightsSource::Dir(path),
        ) => path.clone(),
        None => {
            return Err(candle_gen::gen_core::Error::Msg(
                "flux2_dev_control requires spec.control".into(),
            ));
        }
    };
    let paths = Flux2ControlPaths {
        root,
        control,
        adapters: spec.adapters.clone(),
    };
    let mut model = Flux2Control::load_with_memory_spec(
        &paths,
        spec.quantize,
        spec,
        GenerationMemory::default(),
    )
    .map_err(candle_gen::gen_core::Error::from)?;
    if let Some(pid) = &spec.pid {
        model = model
            .with_pid(pid)
            .map_err(candle_gen::gen_core::Error::from)?;
    }
    Ok(Box::new(Flux2ControlGenerator {
        descriptor: control_report_descriptor(),
        spec: spec.clone(),
        model,
    }))
}

pub fn control_report_descriptor() -> candle_gen::gen_core::ModelDescriptor {
    route_control().compute_descriptor()
}

pub(crate) fn compile_control_feature_route(
    spec: &candle_gen::gen_core::LoadSpec,
    req: &candle_gen::gen_core::GenerationRequest,
) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::RenderPlan>> {
    let descriptor = control_report_descriptor();
    descriptor
        .capabilities
        .validate_request(descriptor.id, req)?;
    if !matches!(
        req.conditioning.as_slice(),
        [candle_gen::gen_core::Conditioning::Control { .. }]
    ) || spec.control.is_none()
    {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "flux2_dev_control requires a Control conditioning input and control weights".into(),
        ));
    }
    crate::compile_conditioned_plan(Flux2Variant::Dev, &descriptor, spec, req).map(Some)
}

impl Flux2Control {
    pub fn descriptor(&self) -> candle_gen::gen_core::ModelDescriptor {
        control_report_descriptor()
    }
    /// Load the dev base (CPU-stage → quantize-onto-GPU when `quant` is set; dense otherwise — fixture
    /// only, the 32B does not fit dense), the Fun-Controlnet-Union control overlay (dense on the device
    /// → quantized in place), and the VAE with its encoder. `quant` (Q4/Q8) is required in practice for
    /// the real 32B weights.
    pub fn load(paths: &Flux2ControlPaths, quant: Option<Quant>) -> Result<Self> {
        Self::load_with_memory(paths, quant, GenerationMemory::default())
    }

    pub fn load_with_memory(
        paths: &Flux2ControlPaths,
        quant: Option<Quant>,
        memory: GenerationMemory,
    ) -> Result<Self> {
        let mut spec = candle_gen::gen_core::LoadSpec::new(
            candle_gen::gen_core::WeightsSource::Dir(paths.root.clone()),
        );
        spec.quantize = quant;
        Self::load_with_memory_spec_inner(paths, quant, &spec, memory)
    }

    /// Load without a request-scoped ladder context while preserving the complete caller-authored
    /// spec, including the validated text-encoder substitution. Constrained memory still requires
    /// [`Self::load_with_memory_context`].
    pub fn load_with_memory_spec(
        paths: &Flux2ControlPaths,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        memory: GenerationMemory,
    ) -> Result<Self> {
        let mut model = spec.read_prepared_files_unchanged(|| {
            Self::load_with_memory_spec_inner(paths, quant, spec, memory)
        })?;
        model.prepared_spec = Some(spec.clone());
        Ok(model)
    }

    fn load_with_memory_spec_inner(
        paths: &Flux2ControlPaths,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        memory: GenerationMemory,
    ) -> Result<Self> {
        validate_memory_authority(memory, None, "flux2 control")?;
        validate_control_load_spec(spec)?;
        validate_admitted_paths(paths, spec)?;
        let loaded_quant = crate::memory_strategy::resolved_quant(spec)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        if quant.is_some() && quant != loaded_quant {
            return Err(CandleError::Msg(format!(
                "flux2 control: requested {quant:?} but the authored snapshot resolves to {loaded_quant:?}"
            )));
        }
        let text_encoder_source = Flux2Variant::Dev
            .encoder_contract()
            .source_for_load(spec, &paths.root)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        text_encoder_source
            .load_time_quant_bits(
                loaded_quant.map(Quant::bits),
                crate::config::FLUX2_DEV_CONTROL_ID,
            )
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_bound(paths, loaded_quant, memory, None, None, text_encoder_source)
    }

    fn load_bound(
        paths: &Flux2ControlPaths,
        loaded_quant: Option<Quant>,
        memory: GenerationMemory,
        memory_contract: Option<MemoryProviderContract>,
        admitted_context: Option<MemoryRunContext>,
        text_encoder_source: candle_gen::gen_core::ValidatedEncoderSource,
    ) -> Result<Self> {
        validate_memory_authority(memory, admitted_context.as_ref(), "flux2 control")?;
        let optimized =
            memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks;
        if optimized && !memory.stage_residency {
            return Err(CandleError::Msg(
                "flux2 control: optimized memory rungs require staged residency".into(),
            ));
        }
        let device = candle_gen::default_device()?;
        // PiD (super-resolving decode) is wired only through the txt2img render path (epic 7840 /
        // sc-7853); the control provider passes `None`.
        let pipe = Pipeline::load_with_text_encoder(
            Flux2Variant::Dev,
            loaded_quant,
            &paths.root,
            text_encoder_source,
            &device,
            None,
            paths.adapters.clone(),
        );

        // Base DiT + Mistral TE. Packed MLX tier → build directly on the GPU from the packed parts
        // (sc-9087, no ~105 GB dense CPU staging); dense tier → stage dense in CPU RAM and quantize each
        // projection onto the GPU. Shared TE+DiT loader with txt2img / edit (F-024, sc-9004); the control
        // branch overlay below (`Flux2ControlBranch` → `Flux2ControlTransformer`) is the per-site addition.
        let (te, transformer, vae) = if memory.stage_residency {
            (None, None, None)
        } else {
            let (te, base) = pipe.load_te_and_dit()?;

            // The control overlay is small (~8 GB bf16) and fits on the GPU; load it dense on-device and
            // quantize in place (the 260-ch `control_img_in` stays dense — 260 ∤ 32).
            let control_vb = control_var_builder(&paths.control, pipe.dtype, &device)?;
            let mut branch = Flux2ControlBranch::new(&pipe.cfg, control_vb)?;
            if let Some(q) = loaded_quant {
                branch.quantize(q, &device)?;
            }
            let transformer = Flux2ControlTransformer::new(base, branch);

            let vae = Flux2Vae::new_with_encoder(pipe.component_vb("vae")?)?;
            (Some(te), Some(transformer), Some(vae))
        };
        let tokenizer = pipe.build_tokenizer()?;
        Ok(Self {
            pipe,
            te,
            tokenizer,
            transformer,
            vae,
            control_path: paths.control.clone(),
            quant: loaded_quant,
            memory,
            memory_contract,
            admitted_context,
            lifecycle: std::sync::Mutex::new(()),
            pid: None,
            prepared_spec: None,
        })
    }

    pub fn load_with_memory_context(
        paths: &Flux2ControlPaths,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        let mut model = spec.read_prepared_files_unchanged(|| {
            Self::load_with_memory_context_inner(paths, quant, spec, context)
        })?;
        model.prepared_spec = Some(spec.clone());
        Ok(model)
    }

    fn load_with_memory_context_inner(
        paths: &Flux2ControlPaths,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        validate_control_load_spec(spec)?;
        validate_admitted_paths(paths, spec)?;
        let loaded_quant = crate::memory_strategy::resolved_quant(spec)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let contract = crate::memory_strategy::composed_provider_contract_for(
            crate::config::FLUX2_DEV_ID,
            spec,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        crate::memory_strategy::validate_context(&contract, context, loaded_quant)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        if quant.is_some() && quant != loaded_quant {
            return Err(CandleError::Msg(format!(
                "flux2 control: requested {quant:?} but the admitted snapshot resolves to {loaded_quant:?}"
            )));
        }
        let memory = contract
            .generation_memory(&context.selection)
            .unwrap_or_default();
        let text_encoder_source = Flux2Variant::Dev
            .encoder_contract()
            .source_for_load(spec, &paths.root)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        text_encoder_source
            .load_time_quant_bits(
                loaded_quant.map(Quant::bits),
                crate::config::FLUX2_DEV_CONTROL_ID,
            )
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_bound(
            paths,
            loaded_quant,
            memory,
            Some(contract),
            Some(context.clone()),
            text_encoder_source,
        )
    }

    /// Attach the optional PiD super-resolving decoder (epic 7840, sc-8044). Same [`PidWeights`] load-spec
    /// as the registry FLUX.2 provider; control composes the FLUX.2 VAE so it loads the **same**
    /// `PID_BACKBONE` (`flux2`) student. A `use_pid = true` request then decodes through it (4× SR)
    /// instead of the native VAE; without it, `use_pid` errors loudly. Call after [`load`](Self::load).
    pub fn with_pid(mut self, pid: &PidWeights) -> Result<Self> {
        validate_prepared_pid(self.prepared_spec.as_ref(), pid, "flux2 control")?;
        self.pid = Some(read_with_prepared_spec(
            self.prepared_spec.as_ref(),
            || PidEngine::from_spec(pid, PID_BACKBONE, &self.pipe.device),
        )?);
        Ok(self)
    }

    /// Mint the per-generation PiD decoder when the request opted in (`use_pid`) and a student is loaded;
    /// `None` keeps the native VAE decode. Errors loudly if `use_pid` is set without a prior
    /// [`with_pid`](Self::with_pid). A clean-latent (σ=0) decoder bound to the prompt + seed; the request
    /// cancel threads in for a cancellable SR decode.
    fn pid_decoder_for(&self, req: &Flux2ControlRequest) -> Result<Option<PidDecoder>> {
        // Route through the shared guarded seam (sc-11242 / F-091) so the SR decode is budgeted
        // (F-013 sc-9095) and spatially tiled (sc-10087). Clean-latent σ=0 decode, single image.
        candle_gen_pid::resolve_pid_decoder_for_fields(
            self.pid.as_ref(),
            req.use_pid,
            &req.prompt,
            1,
            req.width,
            req.height,
            &req.cancel,
            req.seed,
            "flux2 control",
            0.0,
        )
    }

    /// Generate one strict-pose-conditioned image. `control_image` is the pose/union skeleton (the
    /// worker pre-fits it to the render size; this re-resizes defensively).
    /// Bind a completed image to observations from this same control attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &Flux2ControlRequest,
        control_image: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        crate::complete_bespoke_image_with_guidance(
            &control_report_descriptor(),
            &req.cancel,
            "flux2/control_provider/generate",
            "candle-gen-flux2/src/control_provider.rs: loaded control overlay and decoder choices have no complete execution receipt",
            || {
                let (pag, nag) = resolve_control_reports(req)?;
                let image = self.generate(req, control_image, &mut report_progress)?;
                Ok((image, pag, nag))
            },
        )
    }

    pub fn generate_with_report(
        &self,
        req: &Flux2ControlRequest,
        control_image: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<candle_gen::gen_core::GenerationReport> {
        let (pag, nag) = resolve_control_reports(req)?;
        let image = self.generate(req, control_image, on_progress)?;
        let mut report = candle_gen::gen_core::GenerationReport::from_output(
            candle_gen::gen_core::GenerationOutput::Images(vec![image]),
        );
        report.pag = pag;
        report.nag = nag;
        Ok(report)
    }

    pub fn generate(
        &self,
        req: &Flux2ControlRequest,
        control_image: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.generate_with_run(req, control_image, None, on_progress)
    }

    pub(crate) fn generate_with_run(
        &self,
        req: &Flux2ControlRequest,
        control_image: &Image,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        crate::run_bespoke_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    ensure_ordinary_generate_allowed(
                        self.admitted_context.as_ref(),
                        "flux2 control",
                    )?;
                    validate_memory_authority(
                        self.memory,
                        self.admitted_context.as_ref(),
                        "flux2 control",
                    )?;
                    self.generate_inner(req, control_image, run, on_progress)
                })
            },
            || crate::sync_device(&self.pipe.device),
        )
    }

    /// Execute the exact control request admitted at load. Context identity, geometry, PiD, and the
    /// certified overlay binding are rechecked immediately before the serialized request.
    /// Bind an admitted control render's output to observations from that same attempt.
    pub fn generate_with_memory_context_with_execution_report(
        &self,
        context: &MemoryRunContext,
        req: &Flux2ControlRequest,
        control_image: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        crate::complete_bespoke_image_with_guidance(
            &control_report_descriptor(),
            &req.cancel,
            "flux2/control_provider/generate_with_memory_context",
            "candle-gen-flux2/src/control_provider.rs: loaded control overlay and decoder choices have no complete execution receipt",
            || {
                let (pag, nag) = resolve_control_reports(req)?;
                let image = self.generate_with_memory_context(
                    context,
                    req,
                    control_image,
                    &mut report_progress,
                )?;
                Ok((image, pag, nag))
            },
        )
    }

    pub fn generate_with_memory_context(
        &self,
        context: &MemoryRunContext,
        req: &Flux2ControlRequest,
        control_image: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        crate::run_bespoke_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    let admitted = self.admitted_context.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "flux2 control: model was not loaded with a memory context".to_owned(),
                        )
                    })?;
                    let contract = self.memory_contract.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "flux2 control: admitted model lost its memory contract".to_owned(),
                        )
                    })?;
                    validate_admitted_context(admitted, context, "flux2 control")?;
                    validate_memory_request(context, req)?;
                    crate::memory_strategy::validate_context(contract, context, self.quant)
                        .map_err(|error| CandleError::Msg(error.to_string()))?;
                    self.generate_inner(req, control_image, None, on_progress)
                })
            },
            || crate::sync_device(&self.pipe.device),
        )
    }

    fn generate_inner(
        &self,
        req: &Flux2ControlRequest,
        control_image: &Image,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        validate_request(req)?;

        if self.memory.stage_residency && req.use_pid {
            return Err(CandleError::Msg(
                "flux2 control: optimized native-VAE memory rungs do not support PiD".into(),
            ));
        }

        let device = &self.pipe.device;
        let cfg = &self.pipe.cfg;

        // Prompt embeds (text-only Mistral) + the packed 260-ch control context are seed-independent:
        // encode once. Active NAG encodes its negative caption with the prompt.
        let nag = resolve_control_nag(req)?;
        let encode = |te: &Flux2PromptEncoder| -> Result<(Tensor, Option<Tensor>)> {
            let prompt = self.pipe.encode(te, &self.tokenizer, &req.prompt)?;
            let negative = nag
                .as_ref()
                .map(|nag| self.pipe.encode(te, &self.tokenizer, &nag.negative_prompt))
                .transpose()?;
            Ok((prompt, negative))
        };
        let (prompt_embeds, negative_embeds) = if let Some(te) = self.te.as_ref() {
            encode(te)?
        } else {
            candle_gen::check_cancel(&req.cancel)?;
            let te = self.pipe.load_te_seq()?;
            let result = encode(&te);
            let result = candle_gen::synchronize_result(&self.pipe.device, result);
            drop(te);
            result?
        };
        let negative_ids = negative_embeds
            .as_ref()
            .map(|negative| negative.dim(1).map(pipeline::prepare_text_ids))
            .transpose()?;
        let control_context = if let Some(vae) = self.vae.as_ref() {
            self.encode_control_context(vae, control_image, req.width, req.height)?
        } else {
            candle_gen::check_cancel(&req.cancel)?;
            let vae = Flux2Vae::new_with_encoder(self.pipe.component_vb("vae")?)?;
            let result = self.encode_control_context(&vae, control_image, req.width, req.height);
            let result = candle_gen::synchronize_result(&self.pipe.device, result);
            drop(vae);
            result?
        };

        let staged_transformer = if self.transformer.is_none() {
            candle_gen::check_cancel(&req.cancel)?;
            let base = self
                .pipe
                .load_dit_seq_with_memory(self.memory.stream_transformer_blocks)?;
            let control_vb =
                control_var_builder(&self.control_path, self.pipe.dtype, &self.pipe.device)?;
            let mut branch = Flux2ControlBranch::new(&self.pipe.cfg, control_vb)?;
            if let Some(quant) = self.quant {
                branch.quantize(quant, &self.pipe.device)?;
            }
            Some(Flux2ControlTransformer::new(base, branch))
        } else {
            None
        };
        let staged_vae = if self.vae.is_none() {
            let vae_device = if self.memory.tile_vae_decode {
                Device::Cpu
            } else {
                self.pipe.device.clone()
            };
            Some(Flux2Vae::new(
                self.pipe.component_vb_on("vae", &vae_device)?,
            )?)
        } else {
            None
        };
        let transformer = self
            .transformer
            .as_ref()
            .or(staged_transformer.as_ref())
            .expect("resident or staged transformer");
        let vae = self
            .vae
            .as_ref()
            .or(staged_vae.as_ref())
            .expect("resident or staged vae");

        let (lat_h, lat_w) = pipeline::latent_dims(req.width, req.height);
        let img_ids = pipeline::prepare_grid_ids(lat_h, lat_w);
        let txt_ids = pipeline::prepare_text_ids(cfg.max_sequence_length);

        // Curated sampler/scheduler routing (epic 7114 P4) — the same driver the txt2img/edit paths use.
        // No per-request sampler/scheduler knob, so this runs the default (`None`) euler over the native
        // empirical-mu schedule (the N1 no-op reproducing the legacy flow-match loop within tolerance).
        let mu = pipeline::compute_mu(pipeline::image_seq_len(req.width, req.height), req.steps);
        let native = pipeline::schedule(req.steps, req.width, req.height);
        let sigmas = candle_gen::resolve_flow_schedule_with_shift(
            req.scheduler.as_deref(),
            req.scheduler_shift,
            mu,
            req.steps,
            &native,
        )?;

        let latents = pipeline::create_noise(cfg, req.seed, req.width, req.height, device)?;
        // Per-step latent preview (epic 16948, sc-16955), bound to the same `(lat_h, lat_w)` the decode
        // tail below unpacks against. `control_context` is a closure capture, constant across steps and
        // never part of the running latent, so the control hint cannot reach a frame.
        let preview = crate::preview::hook(&req.preview, vae, lat_h, lat_w);
        let attention_budget = if self.memory.chunk_attention {
            self.memory
                .attention_chunk_size
                .unwrap_or(crate::memory_strategy::ATTENTION_CHUNK_SIZE) as u64
        } else {
            candle_gen::ATTN_SCORES_BUDGET as u64
        };
        let attention_plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(
            attention_budget,
            false,
        ));
        let attention_plan = if self.memory.chunk_attention {
            attention_plan.with_cancel(&req.cancel)
        } else {
            attention_plan
        };
        let transformer_window = self
            .memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW);
        let pag = resolve_control_pag(req)?;
        candle_gen::execution::policy(
            "flux2.pag",
            serde_json::to_value(&pag).unwrap_or(serde_json::Value::Null),
        );
        let canonical_solver =
            candle_gen::gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
        let total_steps = sigmas.len().saturating_sub(1);
        let mut eval_idx = 0usize;
        let spans = run.map_or_else(
            || std::iter::once(0..total_steps).collect(),
            |run| run.plan().denoise_spans(),
        );
        // The driver does cancel + progress + the integrator step. The control forward lives inside the
        // predict closure so a multi-eval solver re-runs it. dev is guidance-distilled: a single forward
        // feeding the embedded guidance scalar (no negative pass). FLUX.2 embeds σ×1000.
        let latents = candle_gen::run_flow_sampler_spans(
            req.sampler.as_deref(),
            TimestepConvention::Sigma,
            &sigmas,
            &spans,
            run,
            false,
            latents,
            req.seed,
            &req.cancel,
            on_progress,
            Some(&preview),
            |latents, sigma| -> Result<Tensor> {
                let ts = sigma * 1000.0;
                let current_eval = eval_idx;
                eval_idx += 1;
                let step_idx = candle_gen::gen_core::sampling::step_index_for_eval(
                    canonical_solver,
                    current_eval,
                    total_steps,
                );
                let step_pag = pag
                    .as_ref()
                    .map_or(0.0, |p| p.step_scale(step_idx, total_steps));
                let target_rows = latents.dim(1)?;
                let step_nag = negative_embeds
                    .as_ref()
                    .zip(negative_ids.as_deref())
                    .zip(nag.as_ref())
                    .map(
                        |((negative, negative_ids), config)| crate::transformer::Flux2Nag {
                            negative,
                            negative_ids,
                            target_rows,
                            config,
                        },
                    );
                let pos = transformer
                    .forward_with_memory_pag(
                        latents,
                        &prompt_embeds,
                        &img_ids,
                        &txt_ids,
                        ts,
                        Some(req.guidance),
                        &control_context,
                        req.control_scale,
                        attention_plan,
                        transformer_window,
                        &req.cancel,
                        None,
                        step_nag,
                    )
                    .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                if step_pag > 0.0 {
                    let pag_layers = pag
                        .as_ref()
                        .map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
                    let pert = transformer
                        .forward_with_memory_pag(
                            latents,
                            &prompt_embeds,
                            &img_ids,
                            &txt_ids,
                            ts,
                            Some(req.guidance),
                            &control_context,
                            req.control_scale,
                            attention_plan,
                            transformer_window,
                            &req.cancel,
                            Some(pag_layers),
                            None,
                        )
                        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                    Ok((&pos + ((&pos - &pert)? * step_pag as f64)?)?)
                } else {
                    Ok(pos)
                }
            },
        )?;

        on_progress(Progress::Decoding);
        let packed = pipeline::unpack_latents(&latents, req.width, req.height)?;
        // Decode the final latent: native FLUX.2 VAE by default, or the `flux2` PiD student (4× SR) when
        // this generation opted in (`req.use_pid`) and `with_pid` loaded one (sc-8044). Both take the same
        // packed-grid latent and emit `[-1, 1]` pixels (PiD at 4×); `to_image` reads the size from the tensor.
        let pid_decoder = self.pid_decoder_for(req)?;
        let decoded = match &pid_decoder {
            Some(pid) => {
                candle_gen::ensure_decoder_layout(
                    Some(&candle_gen::gen_core::FLUX2_PACKED_LATENT_SPACE),
                    pid,
                )?;
                pid.decode(&packed)? // [1,3,4H,4W]
            }
            None if self.memory.tile_vae_decode => {
                <Flux2Vae as candle_gen::codecs::LatentCodec>::decode_tiled(
                    vae,
                    &packed,
                    &candle_gen::gen_core::tiling::TilingConfig::spatial_only(
                        self.memory
                            .decode_tile_edge
                            .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE)
                            as i32,
                        self.memory
                            .decode_overlap
                            .unwrap_or(crate::memory_strategy::DECODE_OVERLAP)
                            as i32,
                    ),
                    Some(&req.cancel),
                )?
            }
            None => vae.decode_packed(&packed)?, // [1,3,H,W] in [-1,1]
        };
        to_image(&decoded)
    }

    /// Build the packed control context `[1, seq, 260]` from the pose/union control image (the fork's
    /// `pipeline_flux2_control.py`): VAE-encode → 2×2 patchify → BN-normalize → pack (`control_latents`,
    /// 128), concatenated with a zero inpaint **mask** (4) + a zero **inpaint latent** (128). For pure
    /// pose (no inpaint image / mask) the fork's mask + inpaint latent are all-zero. `seq` equals the
    /// target latent sequence (built at the same `width`/`height`), so the control context aligns 1:1
    /// with the base image tokens.
    fn encode_control_context(
        &self,
        vae: &Flux2Vae,
        image: &Image,
        width: u32,
        height: u32,
    ) -> Result<Tensor> {
        let cfg = &self.pipe.cfg;
        let device = &self.pipe.device;
        let nchw = preprocess_ref(image, width, height, device, self.pipe.dtype)?;
        let packed = vae.encode_packed(&nchw)?; // [1, 128, H/16, W/16]
        let control_packed = pipeline::pack_nchw(&packed)?; // [1, seq, 128]
        let (_, seq, _) = control_packed.dims3()?;
        // Union pose-only layout: zero mask (in_channels / num_latent_channels = 128/32 = 4, the 2×2
        // patch) + zero inpaint latent (in_channels, 128) → concatenated on the channel axis = 260.
        let in_ch = cfg.in_channels;
        let mask_ch = in_ch / cfg.num_latent_channels;
        let mask = Tensor::zeros((1, seq, mask_ch), DType::F32, device)?;
        let inpaint = Tensor::zeros((1, seq, in_ch), DType::F32, device)?;
        let cc = Tensor::cat(&[&control_packed, &mask, &inpaint], 2)?;
        debug_assert_eq!(
            cc.dim(2)?,
            crate::transformer::CONTROL_IN_DIM,
            "control context must be 260ch"
        );
        Ok(cc)
    }
}

fn read_with_prepared_spec<T>(
    spec: Option<&candle_gen::gen_core::LoadSpec>,
    read: impl FnOnce() -> Result<T>,
) -> Result<T> {
    match spec {
        Some(spec) => spec.read_prepared_files_unchanged(read),
        None => read(),
    }
}

fn validate_prepared_pid(
    spec: Option<&candle_gen::gen_core::LoadSpec>,
    requested: &PidWeights,
    label: &str,
) -> Result<()> {
    let Some(spec) = spec else {
        return Ok(());
    };
    let admitted = spec.pid.as_ref().ok_or_else(|| {
        CandleError::Msg(format!(
            "{label}: cannot attach PiD outside the prepared load specification"
        ))
    })?;
    if admitted.checkpoint != requested.checkpoint || admitted.gemma != requested.gemma {
        return Err(CandleError::Msg(format!(
            "{label}: requested PiD weights differ from the prepared load specification"
        )));
    }
    Ok(())
}

fn source_path(source: &candle_gen::gen_core::WeightsSource) -> &Path {
    match source {
        candle_gen::gen_core::WeightsSource::Dir(path)
        | candle_gen::gen_core::WeightsSource::File(path) => path,
    }
}

fn validate_admitted_paths(
    paths: &Flux2ControlPaths,
    spec: &candle_gen::gen_core::LoadSpec,
) -> Result<()> {
    match &spec.weights {
        candle_gen::gen_core::WeightsSource::Dir(root) if root == &paths.root => {}
        candle_gen::gen_core::WeightsSource::Dir(root) => {
            return Err(CandleError::Msg(format!(
                "flux2 control: runtime base {} differs from admitted base {}",
                paths.root.display(),
                root.display()
            )));
        }
        candle_gen::gen_core::WeightsSource::File(_) => {
            return Err(CandleError::Msg(
                "flux2 control: admitted base must be the runtime snapshot directory".to_owned(),
            ));
        }
    }
    let admitted_control = spec.control.as_ref().ok_or_else(|| {
        CandleError::Msg("flux2 control: admission spec has no control overlay".to_owned())
    })?;
    if source_path(admitted_control) != paths.control {
        return Err(CandleError::Msg(format!(
            "flux2 control: runtime overlay {} differs from admitted overlay {}",
            paths.control.display(),
            source_path(admitted_control).display()
        )));
    }
    if !paths.control.exists() {
        return Err(CandleError::Msg(format!(
            "flux2 control: admitted overlay {} is missing",
            paths.control.display()
        )));
    }
    let overlay_bytes = candle_gen::gen_core::weightsmeta::safetensors_path_bytes(&paths.control);
    if overlay_bytes == 0 {
        return Err(CandleError::Msg(format!(
            "flux2 control: admitted overlay {} has zero safetensors bytes",
            paths.control.display()
        )));
    }
    Ok(())
}

fn validate_control_load_spec(spec: &candle_gen::gen_core::LoadSpec) -> Result<()> {
    let mut unsupported = Vec::new();
    if !spec.adapters.is_empty() {
        unsupported.push("adapters");
    }
    if !spec.extra_controls.is_empty() {
        unsupported.push("extra_controls");
    }
    if spec.ip_adapter.is_some() {
        unsupported.push("ip_adapter");
    }
    // PiD is the one intentional two-step component: the prepared constructor retains this exact
    // spec, then `with_pid` checks argument equality and loads it under the same receipt.
    if spec.identity.is_some() {
        unsupported.push("identity");
    }
    if !spec.components.is_empty() {
        unsupported.push("components");
    }
    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(CandleError::Msg(format!(
            "flux2 control route does not realize LoadSpec fields: {}",
            unsupported.join(", ")
        )))
    }
}

fn ensure_ordinary_generate_allowed(
    admitted_context: Option<&MemoryRunContext>,
    label: &str,
) -> Result<()> {
    if admitted_context.is_some() {
        Err(CandleError::Msg(format!(
            "{label}: admitted model requires generate_with_memory_context"
        )))
    } else {
        Ok(())
    }
}

fn validate_memory_authority(
    memory: GenerationMemory,
    admitted_context: Option<&MemoryRunContext>,
    label: &str,
) -> Result<()> {
    if memory != GenerationMemory::default() && admitted_context.is_none() {
        Err(CandleError::Msg(format!(
            "{label}: constrained memory requires an exact admitted context"
        )))
    } else {
        Ok(())
    }
}

fn validate_admitted_context(
    admitted: &MemoryRunContext,
    runtime: &MemoryRunContext,
    label: &str,
) -> Result<()> {
    if admitted != runtime {
        Err(CandleError::Msg(format!(
            "{label}: request memory context changed after provider load"
        )))
    } else {
        Ok(())
    }
}

fn validate_memory_request(context: &MemoryRunContext, req: &Flux2ControlRequest) -> Result<()> {
    if context.geometry.width != req.width
        || context.geometry.height != req.height
        || context.geometry.batch != 1
        || context.geometry.frames != 1
        || context.geometry.reference_count != 0
        || context.has_reference
        || context.use_pid != req.use_pid
    {
        return Err(CandleError::Msg(format!(
            "flux2 control: request changed after admission (admitted={}x{} batch={} frames={} references={} has_reference={} use_pid={}; runtime={}x{} batch=1 frames=1 references=0 has_reference=false use_pid={})",
            context.geometry.width,
            context.geometry.height,
            context.geometry.batch,
            context.geometry.frames,
            context.geometry.reference_count,
            context.has_reference,
            context.use_pid,
            req.width,
            req.height,
            req.use_pid,
        )));
    }
    Ok(())
}

fn resolve_control_pag(
    req: &Flux2ControlRequest,
) -> Result<Option<candle_gen::gen_core::PagResolved>> {
    let desc = control_report_descriptor();
    let mut pag_req = candle_gen::gen_core::GenerationRequest::default();
    pag_req.features.pag = req.pag.clone();
    desc.capabilities
        .resolve_pag(desc.id, &pag_req)
        .map_err(CandleError::from)
}

/// The active NAG of a control request, refused with active PAG.
fn resolve_control_nag(
    req: &Flux2ControlRequest,
) -> Result<Option<candle_gen::gen_core::NagConfig>> {
    let desc = control_report_descriptor();
    let mut nag_req = candle_gen::gen_core::GenerationRequest {
        guidance: Some(req.guidance),
        ..Default::default()
    };
    nag_req.features.pag = req.pag.clone();
    nag_req.features.nag = req.nag.clone();
    Ok(desc
        .capabilities
        .resolve_nag(&nag_req)
        .map_err(CandleError::from)?
        .cloned())
}

#[cfg(test)]
fn resolve_control_pag_report(
    req: &Flux2ControlRequest,
) -> Result<Option<candle_gen::gen_core::PagExecutionReport>> {
    Ok(resolve_control_reports(req)?.0)
}

fn resolve_control_reports(req: &Flux2ControlRequest) -> Result<crate::GuidanceReports> {
    let total_steps = u32::try_from(req.steps)
        .map_err(|_| CandleError::Msg("flux2 control: step count overflow".into()))?;
    control_reports_for_steps(req, total_steps)
}

/// PAG and NAG receipts of a control request that denoised `total_steps` steps.
fn control_reports_for_steps(
    req: &Flux2ControlRequest,
    total_steps: u32,
) -> Result<crate::GuidanceReports> {
    Ok((
        resolve_control_pag(req)?.map(|p| p.execution_report(total_steps)),
        resolve_control_nag(req)?.map(|nag| nag.execution_report(total_steps)),
    ))
}

/// Validate the seed-independent request knobs before any tensor work. The empty-prompt guard
/// (sc-8987, the sc-8646 bug class) mirrors the registered txt2img `validate` and the flux1 control
/// provider: `gen_core::TextTokenizer::tokenize("")` short-circuits to a (1, 0) encoding BEFORE the
/// chat template runs, so an empty prompt would reach the TE as a zero-length sequence and surface
/// as a deep tensor-shape error (or degenerate conditioning) instead of a clean validation error.
fn validate_request(req: &Flux2ControlRequest) -> Result<()> {
    if req.prompt.trim().is_empty() {
        return Err(CandleError::Msg("flux2 control: prompt is required".into()));
    }
    resolve_control_pag(req)?;
    resolve_control_nag(req)?;
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(CandleError::Msg(format!(
            "flux2 control: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if req.steps == 0 {
        return Err(CandleError::Msg("flux2 control: steps must be >= 1".into()));
    }
    Ok(())
}

/// Open a VarBuilder over the Fun-Controlnet-Union checkpoint — a single `.safetensors` `File` or a
/// `Dir` containing the `.safetensors` shards — on `device` at `dtype`.
fn control_var_builder(path: &Path, dtype: DType, device: &Device) -> Result<VarBuilder<'static>> {
    candle_gen::load_path_mmap(path, dtype, device, "flux2 control")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_report_identifies_the_control_route() {
        let descriptor = control_report_descriptor();
        assert_eq!(descriptor.id, "flux2_dev_control");
        assert_eq!(descriptor.backend, "candle");
    }

    fn admitted_control_context() -> MemoryRunContext {
        let mut spec = candle_gen::gen_core::LoadSpec::new(
            candle_gen::gen_core::WeightsSource::Dir(PathBuf::from("/flux2-dev")),
        )
        .with_quant(Quant::Q4)
        .with_control(candle_gen::gen_core::WeightsSource::File(PathBuf::from(
            "/control.safetensors",
        )));
        spec.load_shape = candle_gen::gen_core::LoadShape::DeferredMaterialization;
        let contract = crate::memory_strategy::composed_provider_contract_for(
            crate::config::FLUX2_DEV_ID,
            &spec,
        )
        .unwrap();
        candle_gen::gen_core::standard_memory_behavior_context(
            &contract,
            candle_gen::gen_core::MemoryStrategy::BoundedDecode,
            crate::memory_strategy::resolved_numeric_tier(&spec).unwrap(),
            candle_gen::gen_core::MemoryBehaviorRoute {
                mode: candle_gen::gen_core::MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: Some(crate::memory_strategy::CONTROL_OVERLAY.to_owned()),
            },
        )
        .unwrap()
    }

    #[test]
    fn admitted_control_rejects_ordinary_generate_and_context_mutation() {
        let admitted = admitted_control_context();
        assert!(ensure_ordinary_generate_allowed(Some(&admitted), "flux2 control").is_err());
        assert!(ensure_ordinary_generate_allowed(None, "flux2 control").is_ok());
        let mut mutated = admitted.clone();
        mutated.overlay = None;
        assert!(validate_admitted_context(&admitted, &mutated, "flux2 control").is_err());
        assert!(validate_admitted_context(&admitted, &admitted, "flux2 control").is_ok());
        let constrained = GenerationMemory {
            tile_vae_decode: true,
            ..Default::default()
        };
        assert!(validate_memory_authority(constrained, None, "flux2 control").is_err());
        assert!(validate_memory_authority(constrained, Some(&admitted), "flux2 control").is_ok());
        assert!(
            validate_memory_authority(GenerationMemory::default(), None, "flux2 control").is_ok()
        );
    }

    #[test]
    fn admitted_control_binds_geometry_and_pid() {
        let context = admitted_control_context();
        let mut request = Flux2ControlRequest {
            prompt: "pose".to_owned(),
            ..Default::default()
        };
        assert!(validate_memory_request(&context, &request).is_ok());
        request.height = 512;
        assert!(validate_memory_request(&context, &request).is_err());
        request.height = 1024;
        request.use_pid = true;
        assert!(validate_memory_request(&context, &request).is_err());
    }

    #[test]
    fn admitted_control_exact_binds_nonempty_overlay() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let overlay = root.join("control.safetensors");
        std::fs::write(&overlay, b"nonempty").unwrap();
        let paths = Flux2ControlPaths {
            root: root.clone(),
            control: overlay.clone(),
            adapters: Vec::new(),
        };
        let matching = candle_gen::gen_core::LoadSpec::new(
            candle_gen::gen_core::WeightsSource::Dir(root.clone()),
        )
        .with_control(candle_gen::gen_core::WeightsSource::File(overlay.clone()));
        assert!(validate_admitted_paths(&paths, &matching).is_ok());

        let absent = candle_gen::gen_core::LoadSpec::new(candle_gen::gen_core::WeightsSource::Dir(
            root.clone(),
        ));
        assert!(validate_admitted_paths(&paths, &absent).is_err());

        let mismatch = matching
            .clone()
            .with_control(candle_gen::gen_core::WeightsSource::File(
                root.join("other.safetensors"),
            ));
        assert!(validate_admitted_paths(&paths, &mismatch).is_err());

        std::fs::remove_file(&overlay).unwrap();
        assert!(validate_admitted_paths(&paths, &matching).is_err());
        std::fs::write(&overlay, []).unwrap();
        assert!(validate_admitted_paths(&paths, &matching).is_err());
    }

    #[test]
    fn control_route_accepts_only_the_exact_prepared_pid_binding() {
        use candle_gen::gen_core::WeightsSource;

        let admitted = PidWeights {
            checkpoint: WeightsSource::File(PathBuf::from("pid.safetensors")),
            gemma: WeightsSource::Dir(PathBuf::from("gemma")),
        };
        let mut spec =
            candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(PathBuf::from("/flux2-dev")));
        spec.pid = Some(admitted.clone());
        assert!(validate_control_load_spec(&spec).is_ok());
        assert!(validate_prepared_pid(Some(&spec), &admitted, "flux2 control").is_ok());

        let mismatched = PidWeights {
            checkpoint: WeightsSource::File(PathBuf::from("other-pid.safetensors")),
            gemma: admitted.gemma.clone(),
        };
        assert!(validate_prepared_pid(Some(&spec), &mismatched, "flux2 control").is_err());
        let no_pid =
            candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(PathBuf::from("/flux2-dev")));
        assert!(validate_prepared_pid(Some(&no_pid), &admitted, "flux2 control").is_err());
        assert!(validate_prepared_pid(None, &admitted, "flux2 control").is_ok());
    }

    #[test]
    fn legacy_control_constructor_rejects_constrained_memory_without_context() {
        let paths = Flux2ControlPaths {
            root: PathBuf::from("/missing-flux2-dev"),
            control: PathBuf::from("/missing-control.safetensors"),
            adapters: Vec::new(),
        };
        let error = Flux2Control::load_with_memory(
            &paths,
            Some(Quant::Q4),
            GenerationMemory {
                stage_residency: true,
                ..Default::default()
            },
        )
        .err()
        .expect("legacy constrained control load must fail");
        assert!(error.to_string().contains("exact admitted context"));
    }

    #[test]
    fn control_spec_loader_consumes_authored_text_encoder_before_device_load() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("base");
        let selected = tmp.path().join("selected");
        let control = tmp.path().join("control.safetensors");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&control, b"nonempty").unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &selected,
            Flux2Variant::Dev.encoder_contract(),
        )
        .unwrap();
        let config_path = selected.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["hidden_size"] = serde_json::json!(7);
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let paths = Flux2ControlPaths {
            root: root.clone(),
            control: control.clone(),
            adapters: Vec::new(),
        };
        let spec =
            candle_gen::gen_core::LoadSpec::new(candle_gen::gen_core::WeightsSource::Dir(root))
                .with_control(candle_gen::gen_core::WeightsSource::File(control))
                .with_text_encoder(candle_gen::gen_core::WeightsSource::Dir(selected));
        let error =
            Flux2Control::load_with_memory_spec(&paths, None, &spec, GenerationMemory::default())
                .err()
                .expect("authored wrong-shape encoder must reject before device load")
                .to_string();
        assert!(error.contains("field hidden_size"), "{error}");
    }

    /// The request defaults match the dev control production knobs (1024², 28 steps, guidance 4.0,
    /// control scale 0.75).
    #[test]
    fn request_defaults() {
        let r = Flux2ControlRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, DEFAULT_STEPS_DEV as usize);
        assert_eq!(r.guidance, DEFAULT_GUIDANCE_DEV);
        assert_eq!(r.control_scale, DEFAULT_CONTROL_SCALE);
        assert!(!r.cancel.is_cancelled());
    }

    /// The empty-prompt guard (sc-8987, sc-8646 bug class): an empty or whitespace-only prompt is a
    /// clean validation error, never a zero-length TE sequence; a real prompt passes.
    #[test]
    fn validate_request_rejects_empty_prompt() {
        let empty = Flux2ControlRequest::default();
        let err = validate_request(&empty).unwrap_err();
        assert!(err.to_string().contains("prompt is required"), "{err}");

        let whitespace = Flux2ControlRequest {
            prompt: " \t\n".into(),
            ..Default::default()
        };
        let err = validate_request(&whitespace).unwrap_err();
        assert!(err.to_string().contains("prompt is required"), "{err}");

        let ok = Flux2ControlRequest {
            prompt: "a dancer mid-leap".into(),
            ..Default::default()
        };
        assert!(validate_request(&ok).is_ok());
    }

    /// The size/steps guards moved into `validate_request` still fire (no regression from the
    /// sc-8987 refactor).
    #[test]
    fn validate_request_keeps_size_and_steps_guards() {
        let odd = Flux2ControlRequest {
            prompt: "a dancer".into(),
            height: 1000,
            ..Default::default()
        };
        assert!(validate_request(&odd)
            .unwrap_err()
            .to_string()
            .contains("multiples"));

        let zero_steps = Flux2ControlRequest {
            prompt: "a dancer".into(),
            steps: 0,
            ..Default::default()
        };
        assert!(validate_request(&zero_steps)
            .unwrap_err()
            .to_string()
            .contains("steps"));
    }

    #[test]
    fn control_pag_validation_report_and_completion_preserve_dev_contract() {
        use candle_gen::gen_core::PagConfig;

        let valid = Flux2ControlRequest {
            prompt: "a dancer".into(),
            steps: 4,
            pag: Some(PagConfig {
                scale: 1.5,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(validate_request(&valid).is_ok());
        let report = resolve_control_pag_report(&valid)
            .unwrap()
            .expect("active pag report");
        assert_eq!(report.layers, vec![28]);
        assert_eq!(report.active_steps, 4);
        assert_eq!(report.total_steps, 4);

        let completed = crate::complete_bespoke_image_with_pag(
            &control_report_descriptor(),
            &CancelFlag::default(),
            "flux2/control_provider/test",
            "test-missing",
            || {
                Ok((
                    Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0, 0, 0],
                    },
                    Some(report.clone()),
                ))
            },
        )
        .unwrap();
        assert_eq!(completed.generation.pag, Some(report));

        let invalid_layer = Flux2ControlRequest {
            prompt: "a dancer".into(),
            pag: Some(PagConfig {
                scale: 1.5,
                layers: Some(vec![56]),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(validate_request(&invalid_layer).is_err());
    }
}
