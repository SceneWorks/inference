//! FLUX.2-klein **reference-image edit** provider (sc-5487, epic 5480) — Kontext-style edit / identity
//! conditioning on FLUX.2-klein-9B off-Mac (Windows/CUDA), the candle sibling of the `mlx-gen-flux2`
//! edit variant (`flux2_klein_9b_edit`) and the **provider half** that unblocks the worker wiring.
//! FLUX.2-klein has no torch path (it is diffusers/MLX-only), so this lane retires the worker's
//! `edit_image` → torch deferral for `flux2_klein_9b`.
//!
//! **How it conditions (no transformer change):** each reference image is VAE-encoded into the packed,
//! bn-normalized transformer latent ([`Flux2Vae::encode_packed`]) and packed to tokens, then
//! concatenated AFTER the noised target tokens on the sequence axis — the joint image stream
//! `[target, ref0, ref1, …]`. The reference grid ids are offset at `t = 10 + 10·i` (the mlx fork's
//! per-reference temporal coordinate) so the 4-axis RoPE keeps the references positionally distinct
//! from the `t = 0` target grid. The existing [`Flux2Transformer::forward`] already accepts arbitrary
//! `img_ids`, so it runs the full joint sequence unchanged; the provider keeps the leading `target_seq`
//! velocity tokens and steps only the target. The reference tokens are clean and constant across the
//! denoise (re-concatenated each step, never noised).
//!
//! Bespoke provider (NOT gen-core-registered), worker-invoked by name — mirroring the SDXL edit /
//! IP-Adapter / InstantID / PuLID providers. Determinism is the candle-lane contract (sc-3673): the
//! seeded CPU init noise reuses [`pipeline::create_noise`]. Distilled klein runs CFG-free (guidance
//! 1.0); guidance > 1 adds a classifier-free negative pass (the same convention as txt2img). No
//! `strength`: FLUX.2 edit conditions via reference token concat (a full denoise from noise), not an
//! img2img noise blend.

use std::path::PathBuf;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::conditioning::{
    ReferenceConcatPlacement, ReferenceConcatPlan, ReferenceTokenConcatenator, ReferenceTokenInput,
};
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::imageops::resize_lanczos_u8;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{
    GenerationMemory, Image, MemoryProviderContract, MemoryRunContext, PidWeights, PreviewSink,
    Progress, PromptEnhancementSink, Quant,
};
// `LatentDecoder` brings the `PidDecoder::decode` trait method into scope (sc-8044).
use candle_gen::{CandleError, Result};
use candle_gen_pid::{PidDecoder, PidEngine};

use crate::caption_upsample::CaptionUpsampler;
use crate::config::{Flux2Variant, DEFAULT_GUIDANCE, DEFAULT_STEPS, SIZE_MULTIPLE};
use crate::text_encoder::Flux2PromptEncoder;
use crate::transformer::Flux2Transformer;
use crate::vae::Flux2Vae;
use crate::{pipeline, to_image, Pipeline, PID_BACKBONE};

/// Path to the FLUX.2 edit snapshot — just the diffusers snapshot dir (`text_encoder/`,
/// `transformer/`, `vae/`, `tokenizer/`), the same snapshot the txt2img path loads. klein at
/// `black-forest-labs/FLUX.2-klein-9B` ([`Flux2Edit::load`]); dev at `black-forest-labs/FLUX.2-dev`
/// ([`Flux2Edit::load_dev`], sc-7460).
pub struct Flux2EditPaths {
    /// FLUX.2 diffusers snapshot dir (klein or dev).
    pub root: PathBuf,
    pub adapters: Vec<candle_gen::gen_core::AdapterSpec>,
}

/// One FLUX.2-klein edit request.
#[derive(Clone)]
pub struct Flux2EditRequest {
    pub prompt: String,
    /// Classifier-free negative prompt — used only when `guidance > 1` (distilled klein runs CFG-free).
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub scheduler_shift: Option<f32>,
    /// Guidance scale. 1.0 (klein default) = a single CFG-free forward; > 1.0 adds a negative pass.
    pub guidance: f32,
    pub seed: u64,
    pub enhance_prompt: bool,
    pub enhance_max_tokens: Option<u32>,
    pub enhance_temperature: Option<f32>,
    pub prompt_enhancement: PromptEnhancementSink,
    /// Opt into the PiD super-resolving decoder (epic 7840, sc-8044): when `true` **and** the model was
    /// loaded with [`with_pid`](Flux2Edit::with_pid), the final latent is decoded by the `flux2` PiD
    /// student (4× SR → 2K/4K) instead of the native FLUX.2 VAE. `false` (default) keeps the VAE decode.
    pub use_pid: bool,
    /// Per-step latent-preview sink (epic 16948, sc-16955) — the bespoke-request twin of
    /// [`gen_core::GenerationRequest::preview`](candle_gen::gen_core::GenerationRequest::preview),
    /// which this provider cannot carry because it is worker-invoked by name rather than through a
    /// registered descriptor. Default is inert, and an inert sink makes a seeded render
    /// byte-identical to one with no preview at all.
    ///
    /// The frames project the **target** token stream only: the reference tokens are concatenated
    /// inside the predict closure and sliced back off, so they are never part of the running latent.
    pub preview: PreviewSink,
    /// Optional Perturbed-Attention Guidance configuration for reference-conditioned edit.
    pub pag: Option<candle_gen::gen_core::PagConfig>,
    /// Optional Normalized Attention Guidance: the negative caption guides the target tokens while
    /// the references stay context of both branches. Requires CFG off (klein guidance 1.0) and no
    /// active PAG.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
    /// Cooperative cancellation, checked before each denoise step (the engine contract).
    pub cancel: CancelFlag,
}

impl Default for Flux2EditRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: String::new(),
            width: 1024,
            height: 1024,
            steps: DEFAULT_STEPS as usize,
            sampler: None,
            scheduler: None,
            scheduler_shift: None,
            guidance: DEFAULT_GUIDANCE,
            seed: 0,
            enhance_prompt: false,
            enhance_max_tokens: None,
            enhance_temperature: None,
            prompt_enhancement: PromptEnhancementSink::default(),
            use_pid: false,
            preview: PreviewSink::default(),
            pag: None,
            nag: None,
            cancel: CancelFlag::default(),
        }
    }
}

/// Loaded FLUX.2-klein edit model: the Qwen3 text encoder + the MMDiT + the VAE **with the encoder**
/// (the reference encode), plus the txt2img `Pipeline` handle (snapshot mmap + prompt encode + the
/// latent geometry/dtype). `generate` takes `&self` (no per-call mutation), so one load serves many
/// edits.
pub struct Flux2Edit {
    pipe: Pipeline,
    variant: Flux2Variant,
    /// Directory-backed snapshot identity retained so an armed campaign can inventory the exact
    /// product weights it just loaded. Ordinary edits never read this through the observer.
    campaign_snapshot_root: PathBuf,
    te: Option<Flux2PromptEncoder>,
    upsampler: Option<CaptionUpsampler>,
    /// Prompt tokenizer, loaded+parsed **once** at load and reused across encodes (sc-8991 / F-011)
    /// instead of re-parsing `tokenizer.json` per prompt/branch.
    tokenizer: gen_core_tokenizer::TextTokenizer,
    transformer: Option<Flux2Transformer>,
    vae: Option<Flux2Vae>,
    memory: GenerationMemory,
    loaded_quant: Option<Quant>,
    memory_contract: Option<MemoryProviderContract>,
    admitted_context: Option<MemoryRunContext>,
    lifecycle: std::sync::Mutex<()>,
    /// Optional PiD super-resolving decoder (epic 7840, sc-8044), attached via [`with_pid`](Self::with_pid).
    /// FLUX.2 edit composes the FLUX.2 VAE, so it loads the SAME `flux2` student ([`PID_BACKBONE`]) as the
    /// registered FLUX.2 provider.
    pid: Option<PidEngine>,
    /// Complete caller-prepared identity retained across deferred request materialization.
    prepared_spec: Option<candle_gen::gen_core::LoadSpec>,
}

pub(crate) fn route_edit(variant: Flux2Variant) -> candle_gen::gen_core::RouteRecord {
    let mut route = crate::route_base(variant);
    route.route_id = match variant {
        Flux2Variant::Klein9b => crate::sc20686_observer::PRODUCT_ROUTE_ID,
        Flux2Variant::Dev => crate::config::FLUX2_DEV_EDIT_ID,
    };
    route.structure.conditioning.kinds = vec![
        candle_gen::gen_core::ConditioningKind::Reference,
        candle_gen::gen_core::ConditioningKind::MultiReference,
    ];
    route.structure.conditioning.pass0_requirement =
        candle_gen::gen_core::Pass0ConditioningRequirement::RequiresEdit;
    route.structure.conditioning.modules = vec!["flux2_ref_token_concat"];
    route.structure.conditioning.module_specs =
        vec![crate::transformer::flux2_ref_concat_module_spec()];
    route.structure.denoiser = candle_gen::gen_core::ModelBinding::family_model(
        candle_gen::gen_core::FamilyModelSpec::new("flux2_mmdit")
            .with_pag(variant.pag_capability())
            .with_nag(variant.nag_capability()),
    );
    route.structure.memory_contract = None;
    route.bindings = match variant {
        Flux2Variant::Klein9b => candle_gen::gen_core::RouteBindings::generator(
            edit_report_descriptor_klein,
            load_edit_klein,
        )
        .with_feature_route(
            Some(crate::config::FLUX2_KLEIN_9B_ID),
            edit_report_descriptor_klein,
        )
        .with_render_plan(|spec, req| compile_edit_feature_route(Flux2Variant::Klein9b, spec, req)),
        Flux2Variant::Dev => candle_gen::gen_core::RouteBindings::generator(
            edit_report_descriptor_dev,
            load_edit_dev,
        )
        .with_feature_route(
            Some(crate::config::FLUX2_DEV_ID),
            edit_report_descriptor_dev,
        )
        .with_render_plan(|spec, req| compile_edit_feature_route(Flux2Variant::Dev, spec, req)),
    };
    route
}

struct Flux2EditGenerator {
    descriptor: candle_gen::gen_core::ModelDescriptor,
    variant: Flux2Variant,
    spec: candle_gen::gen_core::LoadSpec,
    model: Flux2Edit,
}

fn extract_edit_references(
    req: &candle_gen::gen_core::GenerationRequest,
    route_id: &str,
) -> candle_gen::gen_core::Result<Vec<Image>> {
    let mut refs = Vec::new();
    for cond in &req.conditioning {
        match cond {
            candle_gen::gen_core::Conditioning::Reference { image, .. } => refs.push(image.clone()),
            candle_gen::gen_core::Conditioning::MultiReference { images } => {
                refs.extend(images.iter().cloned());
            }
            _ => {
                return Err(candle_gen::gen_core::Error::Unsupported(format!(
                    "{route_id} only accepts Reference or MultiReference conditioning"
                )));
            }
        }
    }
    if refs.is_empty() {
        return Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{route_id} requires at least one reference image"
        )));
    }
    Ok(refs)
}

impl candle_gen::gen_core::Generator for Flux2EditGenerator {
    fn descriptor(&self) -> &candle_gen::gen_core::ModelDescriptor {
        &self.descriptor
    }

    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        if let Some(plan) = compile_edit_feature_route(self.variant, &self.spec, req)? {
            return self.generate_planned_with_execution(req, &plan, None, None, on_progress);
        }
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::policy("flux2/edit_route", self.descriptor.id.into());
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
                candle_gen::execution::policy("flux2/edit_route", self.descriptor.id.into());
            },
        )
    }

    fn validate(
        &self,
        request: &candle_gen::gen_core::GenerationRequest,
    ) -> candle_gen::gen_core::Result<()> {
        let _ = compile_edit_feature_route(self.variant, &self.spec, request)?;
        Ok(())
    }

    fn generate_with_report(
        &self,
        request: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        if request.features.chained_denoise_passes.is_some() {
            if let Some(plan) = compile_edit_feature_route(self.variant, &self.spec, request)? {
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
                candle_gen::gen_core::Error::Msg(format!(
                    "{}: generator returned no output",
                    self.descriptor.id
                ))
            })
    }
}

impl Flux2EditGenerator {
    fn generate_with_optional_run(
        &self,
        request: &candle_gen::gen_core::GenerationRequest,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        <Self as candle_gen::gen_core::Generator>::validate(self, request)?;
        let references = extract_edit_references(request, self.descriptor.id)?;
        let default_steps = match self.variant {
            Flux2Variant::Klein9b => DEFAULT_STEPS as usize,
            Flux2Variant::Dev => crate::config::DEFAULT_STEPS_DEV as usize,
        };
        let default_guidance = match self.variant {
            Flux2Variant::Klein9b => DEFAULT_GUIDANCE,
            Flux2Variant::Dev => crate::config::DEFAULT_GUIDANCE_DEV,
        };
        let steps = request.steps.map(|s| s as usize).unwrap_or(default_steps);
        let guidance = request.guidance.unwrap_or(default_guidance);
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
            let edit_req = Flux2EditRequest {
                prompt: request.prompt.clone(),
                negative: request.negative_prompt.clone().unwrap_or_default(),
                width: request.width,
                height: request.height,
                steps,
                sampler: request.sampler.as_deref().map(str::to_owned),
                scheduler: request.scheduler.as_deref().map(str::to_owned),
                scheduler_shift: request.scheduler_shift,
                guidance,
                seed: base_seed.wrapping_add(idx as u64),
                enhance_prompt: request.enhance_prompt,
                enhance_max_tokens: request.enhance_max_tokens,
                enhance_temperature: request.enhance_temperature,
                prompt_enhancement: request.prompt_enhancement.clone(),
                use_pid: request.use_pid(),
                preview: request.preview.clone(),
                pag: request.features.pag.clone(),
                nag: request.features.nag.clone(),
                cancel: request.cancel.clone(),
            };
            if guidance_reports.is_none() {
                let reports = match run {
                    Some(run) => edit_reports_for_steps(
                        &edit_req,
                        self.variant,
                        run.plan().denoise_sigmas().len().saturating_sub(1) as u32,
                    ),
                    None => resolve_edit_reports(&edit_req, self.variant),
                };
                guidance_reports = Some(reports.map_err(candle_gen::gen_core::Error::from)?);
            }
            images.push(
                self.model
                    .generate_with_run(&edit_req, &references, run, on_progress)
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

fn load_edit_variant(
    variant: Flux2Variant,
    spec: &candle_gen::gen_core::LoadSpec,
) -> candle_gen::gen_core::Result<Box<dyn candle_gen::gen_core::Generator>> {
    let descriptor = edit_report_descriptor(variant);
    spec.validate_prepared_file_pins()?;
    candle_gen::gen_core::reject_unknown_components(spec, &[], descriptor.id)?;
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.identity.is_some()
        || spec.ip_adapter.is_some()
    {
        return Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{} does not accept control, identity, or IP-Adapter overlays",
            descriptor.id
        )));
    }
    let root = match &spec.weights {
        candle_gen::gen_core::WeightsSource::Dir(root) => root.clone(),
        candle_gen::gen_core::WeightsSource::File(_) => {
            return Err(candle_gen::gen_core::Error::Msg(format!(
                "{} requires a FLUX.2 snapshot directory",
                descriptor.id
            )));
        }
    };
    let paths = Flux2EditPaths {
        root,
        adapters: spec.adapters.clone(),
    };
    let mut model = match variant {
        Flux2Variant::Klein9b => {
            Flux2Edit::load_klein_with_memory_spec(&paths, spec, GenerationMemory::default())
        }
        Flux2Variant::Dev => Flux2Edit::load_dev_with_memory_spec(
            &paths,
            spec.quantize,
            spec,
            GenerationMemory::default(),
        ),
    }
    .map_err(candle_gen::gen_core::Error::from)?;
    if let Some(pid) = &spec.pid {
        model = model
            .with_pid(pid)
            .map_err(candle_gen::gen_core::Error::from)?;
    }
    Ok(Box::new(Flux2EditGenerator {
        descriptor,
        variant,
        spec: spec.clone(),
        model,
    }))
}

pub(crate) fn load_edit_klein(
    spec: &candle_gen::gen_core::LoadSpec,
) -> candle_gen::gen_core::Result<Box<dyn candle_gen::gen_core::Generator>> {
    load_edit_variant(Flux2Variant::Klein9b, spec)
}

pub(crate) fn load_edit_dev(
    spec: &candle_gen::gen_core::LoadSpec,
) -> candle_gen::gen_core::Result<Box<dyn candle_gen::gen_core::Generator>> {
    load_edit_variant(Flux2Variant::Dev, spec)
}

fn edit_report_descriptor_klein() -> candle_gen::gen_core::ModelDescriptor {
    edit_report_descriptor(Flux2Variant::Klein9b)
}

fn edit_report_descriptor_dev() -> candle_gen::gen_core::ModelDescriptor {
    edit_report_descriptor(Flux2Variant::Dev)
}

pub fn edit_report_descriptor(variant: Flux2Variant) -> candle_gen::gen_core::ModelDescriptor {
    route_edit(variant).compute_descriptor()
}

pub(crate) fn compile_edit_feature_route(
    variant: Flux2Variant,
    spec: &candle_gen::gen_core::LoadSpec,
    req: &candle_gen::gen_core::GenerationRequest,
) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::RenderPlan>> {
    let descriptor = edit_report_descriptor(variant);
    descriptor
        .capabilities
        .validate_request(descriptor.id, req)?;
    if req.conditioning.is_empty()
        || !req.conditioning.iter().all(|c| {
            matches!(
                c,
                candle_gen::gen_core::Conditioning::Reference { .. }
                    | candle_gen::gen_core::Conditioning::MultiReference { .. }
            )
        })
    {
        return Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{} requires at least one reference image",
            descriptor.id
        )));
    }
    crate::compile_conditioned_plan(variant, &descriptor, spec, req).map(Some)
}

impl Flux2Edit {
    pub fn descriptor(&self) -> candle_gen::gen_core::ModelDescriptor {
        edit_report_descriptor(self.variant)
    }

    fn variant_descriptor(&self) -> candle_gen::gen_core::ModelDescriptor {
        edit_report_descriptor(self.variant)
    }

    /// Load the **klein** edit backbone (dense) with the VAE encoder enabled (the reference encode);
    /// distilled — guidance 1.0 (CFG-free), > 1 adds a negative pass.
    pub fn load(paths: &Flux2EditPaths) -> Result<Self> {
        Self::load_variant(paths, Flux2Variant::Klein9b, None)
    }

    /// Load the **dev** edit backbone (sc-7460): the 32B flagship via the CPU-stage → quantize-onto-GPU
    /// loader (`quant` Q4/Q8 required in practice — the dense 32B does not fit the GPU), guidance-
    /// distilled (embedded scalar, no negative pass), text-only Mistral prompt + reference token concat.
    pub fn load_dev(paths: &Flux2EditPaths, quant: Option<Quant>) -> Result<Self> {
        Self::load_variant(paths, Flux2Variant::Dev, quant)
    }

    /// Load the dev edit lane with the exact request-scoped memory realization selected by the
    /// shared ladder. Staged loads retain only the lightweight snapshot handle and tokenizer;
    /// conditioning and heavy components are materialized in disjoint generation phases.
    pub fn load_dev_with_memory(
        paths: &Flux2EditPaths,
        quant: Option<Quant>,
        memory: GenerationMemory,
    ) -> Result<Self> {
        Self::load_variant_with_memory(paths, Flux2Variant::Dev, quant, memory)
    }

    /// Load the dev edit lane without a request-scoped ladder context while preserving the complete
    /// caller-authored [`LoadSpec`](candle_gen::gen_core::LoadSpec), including a validated text
    /// encoder substitution. Constrained memory still requires the context-bearing constructor.
    pub fn load_dev_with_memory_spec(
        paths: &Flux2EditPaths,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        memory: GenerationMemory,
    ) -> Result<Self> {
        Self::load_variant_with_memory_spec(paths, Flux2Variant::Dev, quant, spec, memory)
    }

    /// Klein counterpart to [`Self::load_dev_with_memory_spec`].
    pub fn load_klein_with_memory_spec(
        paths: &Flux2EditPaths,
        spec: &candle_gen::gen_core::LoadSpec,
        memory: GenerationMemory,
    ) -> Result<Self> {
        Self::load_variant_with_memory_spec(paths, Flux2Variant::Klein9b, None, spec, memory)
    }

    /// Context-bearing ladder entry point used by bespoke worker routes. This preserves the same
    /// ABI/fingerprint/tier/route fail-closed boundary as the registered generator before reducing
    /// the admitted selection to its execution knobs.
    pub fn load_dev_with_memory_context(
        paths: &Flux2EditPaths,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        Self::load_with_memory_context(paths, Flux2Variant::Dev, quant, spec, context)
    }

    /// Klein counterpart to [`Self::load_dev_with_memory_context`]. All four worker route surfaces
    /// (edit, character, reference, and style) enter this one provider primitive; their evidence and
    /// catalog calibration remain distinct in SceneWorks.
    pub fn load_klein_with_memory_context(
        paths: &Flux2EditPaths,
        spec: &candle_gen::gen_core::LoadSpec,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        Self::load_with_memory_context(paths, Flux2Variant::Klein9b, None, spec, context)
    }

    fn load_with_memory_context(
        paths: &Flux2EditPaths,
        variant: Flux2Variant,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        let mut model = spec.read_prepared_files_unchanged(|| {
            Self::load_with_memory_context_inner(paths, variant, quant, spec, context)
        })?;
        model.prepared_spec = Some(spec.clone());
        Ok(model)
    }

    fn load_with_memory_context_inner(
        paths: &Flux2EditPaths,
        variant: Flux2Variant,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        context: &candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        validate_base_binding(paths, spec)?;
        validate_memory_load_spec(variant, spec)?;
        let loaded_quant = crate::memory_strategy::resolved_quant(spec)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let contract = crate::memory_strategy::contract_for_variant(variant, spec)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        crate::memory_strategy::validate_context(&contract, context, loaded_quant)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        if quant.is_some() && quant != loaded_quant {
            return Err(CandleError::Msg(format!(
                "flux2 edit: requested {quant:?} but the admitted snapshot resolves to {loaded_quant:?}"
            )));
        }
        let memory = contract
            .generation_memory(&context.selection)
            .unwrap_or_default();
        let text_encoder_source = variant
            .encoder_contract()
            .source_for_load(spec, &paths.root)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        text_encoder_source
            .load_time_quant_bits(
                variant
                    .is_dev()
                    .then_some(loaded_quant)
                    .flatten()
                    .map(Quant::bits),
                variant.id(),
            )
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_variant_bound(
            paths,
            variant,
            loaded_quant,
            memory,
            Some(contract),
            Some(context.clone()),
            text_encoder_source,
        )
    }

    /// Shared loader: the backbone for `variant` with the VAE encoder enabled (the reference encode).
    /// The dev quant path stages the TE + DiT dense in CPU RAM and quantizes each projection onto the
    /// GPU; klein (and dev on a fixture) loads dense on-device. f32 compute (parity-sensitive).
    fn load_variant(
        paths: &Flux2EditPaths,
        variant: Flux2Variant,
        quant: Option<Quant>,
    ) -> Result<Self> {
        Self::load_variant_with_memory(paths, variant, quant, GenerationMemory::default())
    }

    fn load_variant_with_memory(
        paths: &Flux2EditPaths,
        variant: Flux2Variant,
        quant: Option<Quant>,
        memory: GenerationMemory,
    ) -> Result<Self> {
        let mut spec = candle_gen::gen_core::LoadSpec::new(
            candle_gen::gen_core::WeightsSource::Dir(paths.root.clone()),
        );
        spec.quantize = quant;
        Self::load_variant_with_memory_spec_inner(paths, variant, quant, &spec, memory)
    }

    fn load_variant_with_memory_spec(
        paths: &Flux2EditPaths,
        variant: Flux2Variant,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        memory: GenerationMemory,
    ) -> Result<Self> {
        let mut model = spec.read_prepared_files_unchanged(|| {
            Self::load_variant_with_memory_spec_inner(paths, variant, quant, spec, memory)
        })?;
        model.prepared_spec = Some(spec.clone());
        Ok(model)
    }

    fn load_variant_with_memory_spec_inner(
        paths: &Flux2EditPaths,
        variant: Flux2Variant,
        quant: Option<Quant>,
        spec: &candle_gen::gen_core::LoadSpec,
        memory: GenerationMemory,
    ) -> Result<Self> {
        validate_memory_authority(memory, None, "flux2 edit")?;
        validate_base_binding(paths, spec)?;
        validate_memory_load_spec(variant, spec)?;
        let loaded_quant = crate::memory_strategy::resolved_quant(spec)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        if quant.is_some() && quant != loaded_quant {
            return Err(CandleError::Msg(format!(
                "flux2 edit: requested {quant:?} but the authored snapshot resolves to {loaded_quant:?}"
            )));
        }
        let text_encoder_source = variant
            .encoder_contract()
            .source_for_load(spec, &paths.root)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        text_encoder_source
            .load_time_quant_bits(
                variant
                    .is_dev()
                    .then_some(loaded_quant)
                    .flatten()
                    .map(Quant::bits),
                variant.id(),
            )
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_variant_bound(
            paths,
            variant,
            loaded_quant,
            memory,
            None,
            None,
            text_encoder_source,
        )
    }

    fn load_variant_bound(
        paths: &Flux2EditPaths,
        variant: Flux2Variant,
        loaded_quant: Option<Quant>,
        memory: GenerationMemory,
        memory_contract: Option<MemoryProviderContract>,
        admitted_context: Option<MemoryRunContext>,
        text_encoder_source: candle_gen::gen_core::ValidatedEncoderSource,
    ) -> Result<Self> {
        validate_memory_authority(memory, admitted_context.as_ref(), "flux2 edit")?;
        let optimized =
            memory.tile_vae_decode || memory.chunk_attention || memory.stream_transformer_blocks;
        if optimized && !memory.stage_residency {
            return Err(CandleError::Msg(
                "flux2 edit: optimized memory rungs require staged residency".into(),
            ));
        }
        let device = candle_gen::default_device()?;
        // PiD (super-resolving decode) is wired only through the txt2img render path (epic 7840 /
        // sc-7853); the edit provider passes `None`.
        let pipe = Pipeline::load_with_text_encoder(
            variant,
            loaded_quant,
            &paths.root,
            text_encoder_source,
            &device,
            None,
            paths.adapters.clone(),
        );
        // Packed MLX tier → build directly on the GPU from the packed parts (sc-9087, no ~105 GB dense
        // CPU staging); dense tier → the legacy CPU-stage → quantize-onto-GPU path. Shared TE+DiT loader
        // with txt2img / control (F-024, sc-9004). The VAE *with encoder* (the reference encode) is the
        // per-site addition.
        let (te, upsampler, transformer, vae) = if memory.stage_residency {
            (None, None, None, None)
        } else {
            let (te, transformer) = pipe.load_te_and_dit()?;
            let upsampler = pipe.load_caption_upsampler(true)?;
            let vae = Flux2Vae::new_with_encoder(pipe.component_vb("vae")?)?;
            (Some(te), upsampler, Some(transformer), Some(vae))
        };
        let tokenizer = pipe.build_tokenizer()?;
        Ok(Self {
            pipe,
            variant,
            campaign_snapshot_root: paths.root.clone(),
            te,
            upsampler,
            tokenizer,
            transformer,
            vae,
            memory,
            loaded_quant,
            memory_contract,
            admitted_context,
            lifecycle: std::sync::Mutex::new(()),
            pid: None,
            prepared_spec: None,
        })
    }

    /// Attach the optional PiD super-resolving decoder (epic 7840, sc-8044). Same [`PidWeights`] load-spec
    /// as the registry FLUX.2 provider; edit composes the FLUX.2 VAE so it loads the **same**
    /// `PID_BACKBONE` (`flux2`) student. A `use_pid = true` request then decodes through it (4× SR)
    /// instead of the native VAE; without it, `use_pid` errors loudly. Call after [`load`](Self::load).
    pub fn with_pid(mut self, pid: &PidWeights) -> Result<Self> {
        validate_prepared_pid(self.prepared_spec.as_ref(), pid, "flux2 edit")?;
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
    fn pid_decoder_for(&self, req: &Flux2EditRequest) -> Result<Option<PidDecoder>> {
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
            "flux2 edit",
            0.0,
        )
    }

    /// Generate one edited image. `references` (≥ 1) condition the denoise via reference token concat;
    /// the worker pre-fits them to the render size, but this re-resizes defensively.
    /// Bind a completed image to observations from this same edit attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &Flux2EditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        crate::complete_bespoke_image_with_guidance(
            &self.variant_descriptor(),
            &req.cancel,
            "flux2/edit_provider/generate",
            "candle-gen-flux2/src/edit_provider.rs: loaded reference/adapter and decoder choices have no complete execution receipt",
            || {
                let (pag, nag) = resolve_edit_reports(req, self.variant)?;
                let image = self.generate(req, references, &mut report_progress)?;
                Ok((image, pag, nag))
            },
        )
    }

    pub fn generate_with_report(
        &self,
        req: &Flux2EditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<candle_gen::gen_core::GenerationReport> {
        let (pag, nag) = resolve_edit_reports(req, self.variant)?;
        let image = self.generate(req, references, on_progress)?;
        let mut report = candle_gen::gen_core::GenerationReport::from_output(
            candle_gen::gen_core::GenerationOutput::Images(vec![image]),
        );
        report.pag = pag;
        report.nag = nag;
        Ok(report)
    }

    pub fn generate(
        &self,
        req: &Flux2EditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.generate_with_run(req, references, None, on_progress)
    }

    pub(crate) fn generate_with_run(
        &self,
        req: &Flux2EditRequest,
        references: &[Image],
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        crate::run_bespoke_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    ensure_ordinary_generate_allowed(self.admitted_context.as_ref(), "flux2 edit")?;
                    validate_memory_authority(
                        self.memory,
                        self.admitted_context.as_ref(),
                        "flux2 edit",
                    )?;
                    self.generate_inner(req, references, run, on_progress)
                })
            },
            || crate::sync_device(&self.pipe.device),
        )
    }

    /// Execute the exact edit request admitted at load. The context identity and request geometry are
    /// rechecked immediately before execution; the request is serialized and the device is fenced on
    /// success, cancellation, and error.
    /// Bind an admitted edit's output to observations from that same attempt.
    pub fn generate_with_memory_context_with_execution_report(
        &self,
        context: &MemoryRunContext,
        req: &Flux2EditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        crate::complete_bespoke_image_with_guidance(
            &self.variant_descriptor(),
            &req.cancel,
            "flux2/edit_provider/generate_with_memory_context",
            "candle-gen-flux2/src/edit_provider.rs: loaded reference/adapter and decoder choices have no complete execution receipt",
            || {
                let (pag, nag) = resolve_edit_reports(req, self.variant)?;
                let image = self.generate_with_memory_context(
                    context,
                    req,
                    references,
                    &mut report_progress,
                )?;
                Ok((image, pag, nag))
            },
        )
    }

    pub fn generate_with_memory_context(
        &self,
        context: &MemoryRunContext,
        req: &Flux2EditRequest,
        references: &[Image],
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        crate::run_bespoke_request(
            &self.lifecycle,
            || {
                read_with_prepared_spec(self.prepared_spec.as_ref(), || {
                    let admitted = self.admitted_context.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "flux2 edit: model was not loaded with a memory context".to_owned(),
                        )
                    })?;
                    let contract = self.memory_contract.as_ref().ok_or_else(|| {
                        CandleError::Msg(
                            "flux2 edit: admitted model lost its memory contract".to_owned(),
                        )
                    })?;
                    validate_admitted_context(admitted, context, "flux2 edit")?;
                    validate_memory_request(context, req, references.len())?;
                    crate::memory_strategy::validate_context(contract, context, self.loaded_quant)
                        .map_err(|error| CandleError::Msg(error.to_string()))?;
                    self.generate_inner(req, references, None, on_progress)
                })
            },
            || crate::sync_device(&self.pipe.device),
        )
    }

    fn generate_inner(
        &self,
        req: &Flux2EditRequest,
        references: &[Image],
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        if references.is_empty() {
            return Err(CandleError::Msg(
                "flux2 edit: at least one reference image is required".into(),
            ));
        }
        validate_request(req, self.variant)?;

        // This is inert unless the product CLI armed an output request. The route, snapshot,
        // variant and request facts all come from the loaded provider, not campaign arguments.
        let _campaign = crate::sc20686_observer::activate_requested(
            &self.campaign_snapshot_root,
            &req.cancel,
            crate::sc20686_observer::PRODUCT_ROUTE_ID,
            req.width,
            req.height,
            &req.prompt,
            req.guidance,
            u32::try_from(references.len())
                .map_err(|_| CandleError::Msg("flux2 edit: reference count overflow".into()))?,
        )
        .map_err(|error| CandleError::Msg(format!("flux2 edit: arm SC-20686 campaign: {error}")))?;

        if self.memory.stage_residency && req.use_pid {
            return Err(CandleError::Msg(
                "flux2 edit: optimized native-VAE memory rungs do not support PiD".into(),
            ));
        }

        let device = &self.pipe.device;
        let cfg = &self.pipe.cfg;
        let guidance = req.guidance;
        // dev is guidance-distilled (embedded scalar, single forward); klein is distilled / true-CFG
        // (a classifier-free negative pass only when guidance > 1).
        let embedded_guidance = self.variant.uses_embedded_guidance();
        let cfg_on = !embedded_guidance && guidance > 1.0;
        // Active NAG (CFG off, no PAG) encodes its negative caption in the CFG negative's place.
        let nag = resolve_edit_nag(req, self.variant)?;

        // Prompt embeds are seed-independent: encode once. Negative only under klein CFG.
        let mut encode_prompt = |te: &Flux2PromptEncoder,
                                 upsampler: Option<&CaptionUpsampler>|
         -> Result<(Tensor, Option<Tensor>)> {
            let enhancement_request = candle_gen::gen_core::GenerationRequest {
                prompt: req.prompt.clone(),
                seed: Some(req.seed),
                enhance_prompt: req.enhance_prompt,
                enhance_max_tokens: req.enhance_max_tokens,
                enhance_temperature: req.enhance_temperature,
                prompt_enhancement: req.prompt_enhancement.clone(),
                cancel: req.cancel.clone(),
                ..Default::default()
            };
            let effective = self.pipe.effective_prompt(
                te,
                &self.tokenizer,
                upsampler,
                &enhancement_request,
                references,
            )?;
            candle_gen::check_cancel(&req.cancel)?;
            let (prompt, negative) = candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let prompt = self.pipe.encode(te, &self.tokenizer, &effective)?;
                    let negative = if let Some(nag) = &nag {
                        Some(
                            self.pipe
                                .encode(te, &self.tokenizer, &nag.negative_prompt)?,
                        )
                    } else if cfg_on {
                        let neg = if req.negative.trim().is_empty() {
                            " "
                        } else {
                            req.negative.as_str()
                        };
                        Some(self.pipe.encode(te, &self.tokenizer, neg)?)
                    } else {
                        None
                    };
                    Ok((prompt, negative))
                },
            )?;
            Ok((prompt, negative))
        };
        let (prompt_embeds, negative) = if let Some(te) = self.te.as_ref() {
            encode_prompt(te, self.upsampler.as_ref())?
        } else {
            candle_gen::check_cancel(&req.cancel)?;
            let te = self.pipe.load_te_seq()?;
            let upsampler = self.pipe.load_caption_upsampler(true)?;
            let result = encode_prompt(&te, upsampler.as_ref());
            let result = candle_gen::synchronize_result(&self.pipe.device, result);
            drop(upsampler);
            drop(te);
            result?
        };

        // Reference conditioning: VAE-encode each ref → packed tokens [1, seq_ref, 128] + grid ids at
        // t = 10 + 10·i, all concatenated on the sequence axis. Clean + constant across the denoise.
        let (ref_tokens, ref_ids) = if let Some(vae) = self.vae.as_ref() {
            self.encode_references(vae, references, req.width, req.height)?
        } else {
            candle_gen::check_cancel(&req.cancel)?;
            let vae = Flux2Vae::new_with_encoder(self.pipe.component_vb("vae")?)?;
            let result = self.encode_references(&vae, references, req.width, req.height);
            let result = candle_gen::synchronize_result(&self.pipe.device, result);
            drop(vae);
            result?
        };

        // The staged heavy phase starts only after both conditioning owners have synchronized and
        // dropped. The base DiT may be a one-block window over host-backed weights; the decode VAE
        // stays on CPU for the bounded rung so it contributes no accelerator residency spike.
        let staged_transformer = if self.transformer.is_none() {
            candle_gen::check_cancel(&req.cancel)?;
            Some(
                self.pipe
                    .load_dit_seq_with_memory(self.memory.stream_transformer_blocks)?,
            )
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
        let target_seq = lat_h * lat_w;
        // The joint image-stream ids: the t=0 target grid followed by the reference grids.
        let mut img_ids = pipeline::prepare_grid_ids(lat_h, lat_w);
        img_ids.extend_from_slice(&ref_ids);
        let txt_ids = pipeline::prepare_text_ids(cfg.max_sequence_length);

        // Curated sampler/scheduler routing (epic 7114 P4, sc-7123) — the same driver the txt2img path
        // uses. The bespoke edit request carries no per-generation sampler/scheduler knob, so this runs
        // the default (`None`) euler over the native empirical-mu schedule: the N1 no-op that reproduces
        // the legacy `euler_step` flow-match loop within tolerance.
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
        let (_, reference_sq, _) = ref_tokens.dims3()?;
        let (latent_height, latent_width) = pipeline::latent_dims(req.width, req.height);
        let layer_count = u32::try_from(cfg.num_double_layers)
            .map_err(|_| CandleError::Msg("flux2 edit: transformer layer count overflow".into()))?;
        crate::sc20686_observer::bind_edit_geometry(
            layer_count,
            u32::try_from(ref_tokens.dim(0)?)
                .map_err(|_| CandleError::Msg("flux2 edit: batch overflow".into()))?,
            u32::try_from(cfg.num_heads)
                .map_err(|_| CandleError::Msg("flux2 edit: head count overflow".into()))?,
            u32::try_from(cfg.head_dim)
                .map_err(|_| CandleError::Msg("flux2 edit: head dimension overflow".into()))?,
            u64::try_from(target_seq)
                .map_err(|_| CandleError::Msg("flux2 edit: target sequence overflow".into()))?,
            u64::try_from(reference_sq)
                .map_err(|_| CandleError::Msg("flux2 edit: reference sequence overflow".into()))?,
            u32::try_from(latent_height)
                .map_err(|_| CandleError::Msg("flux2 edit: latent height overflow".into()))?,
            u32::try_from(latent_width)
                .map_err(|_| CandleError::Msg("flux2 edit: latent width overflow".into()))?,
            format!("{:?}", ref_tokens.dtype()),
        );
        // Per-step latent preview (epic 16948, sc-16955), bound to the same `(lat_h, lat_w)` the decode
        // tail below unpacks against. The sampler's running latent is the TARGET token grid alone —
        // `ref_tokens` is concatenated and sliced back off inside the predict closure — so the hook
        // structurally cannot project a reference image.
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
        let pag = resolve_edit_pag(req, self.variant)?;
        candle_gen::execution::policy(
            "flux2.pag",
            serde_json::to_value(&pag).unwrap_or(serde_json::Value::Null),
        );
        let (negative, nag_negative) = match (&nag, negative) {
            (Some(config), Some(negative)) => {
                let ids = pipeline::prepare_text_ids(negative.dim(1)?);
                (None, Some((negative, ids, config)))
            }
            // Never run an advertised NAG request unguided.
            (Some(_), None) => {
                return Err(CandleError::Msg(
                    "flux2 edit: active NAG requires the encoded negative caption".into(),
                ))
            }
            (None, negative) => (negative, None),
        };
        let nag_caption = nag_negative
            .as_ref()
            .map(|(negative, ids, config)| (negative, ids.as_slice(), *config));
        let canonical_solver =
            candle_gen::gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
        let total_steps = sigmas.len().saturating_sub(1);
        let mut eval_idx = 0usize;
        let spans = run.map_or_else(
            || std::iter::once(0..total_steps).collect(),
            |run| run.plan().denoise_spans(),
        );
        // The driver does cancel + progress + the integrator step. The joint `[target, refs]` concat,
        // the transformer forward, the target-slice, and the guidance>1 CFG blend all live inside the
        // predict closure so a multi-eval solver re-runs them. FLUX.2 uses the Sigma convention but the
        // model embeds σ×1000, so feed `sigma * 1000.0` to the transformer.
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
                let pag_layers = pag
                    .as_ref()
                    .map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
                // Joint image stream [target, refs] assembled through the shared
                // `ReferenceTokenConcatenator` (`SW-7008` / `COMP-5`).
                let (hidden, ref_plan) = ReferenceTokenConcatenator::concat_tokens(
                    latents,
                    &[ReferenceTokenInput::own_geometry(
                        "flux2_ref",
                        &ref_tokens,
                        [10, 0, 0, 0],
                    )],
                    ReferenceConcatPlacement::Suffix,
                )?;
                if embedded_guidance {
                    // dev: a single forward feeding the embedded guidance scalar to the DiT.
                    let pos = self.velocity(
                        transformer,
                        &hidden,
                        &prompt_embeds,
                        &img_ids,
                        &txt_ids,
                        ts,
                        Some(guidance),
                        &ref_plan,
                        attention_plan,
                        transformer_window,
                        &req.cancel,
                        None,
                        nag_caption,
                    )?;
                    if step_pag > 0.0 {
                        let pert = self.velocity(
                            transformer,
                            &hidden,
                            &prompt_embeds,
                            &img_ids,
                            &txt_ids,
                            ts,
                            Some(guidance),
                            &ref_plan,
                            attention_plan,
                            transformer_window,
                            &req.cancel,
                            Some(pag_layers),
                            None,
                        )?;
                        return Ok((&pos + ((&pos - &pert)? * step_pag as f64)?)?);
                    }
                    return Ok(pos);
                }
                // klein: distilled (CFG-free) or true-CFG via a negative pass when guidance > 1.
                let v = self.velocity(
                    transformer,
                    &hidden,
                    &prompt_embeds,
                    &img_ids,
                    &txt_ids,
                    ts,
                    None,
                    &ref_plan,
                    attention_plan,
                    transformer_window,
                    &req.cancel,
                    None,
                    nag_caption,
                )?;
                let base = match &negative {
                    Some(neg) => {
                        let vn = self.velocity(
                            transformer,
                            &hidden,
                            neg,
                            &img_ids,
                            &txt_ids,
                            ts,
                            None,
                            &ref_plan,
                            attention_plan,
                            transformer_window,
                            &req.cancel,
                            None,
                            None,
                        )?;
                        // vn + guidance·(v − vn)
                        (&vn + ((&v - &vn)? * guidance as f64)?)?
                    }
                    None => v.clone(),
                };
                if step_pag > 0.0 {
                    let v_pert = self.velocity(
                        transformer,
                        &hidden,
                        &prompt_embeds,
                        &img_ids,
                        &txt_ids,
                        ts,
                        None,
                        &ref_plan,
                        attention_plan,
                        transformer_window,
                        &req.cancel,
                        Some(pag_layers),
                        None,
                    )?;
                    Ok((&base + ((&v - &v_pert)? * step_pag as f64)?)?)
                } else {
                    Ok(base)
                }
            },
        );
        let latents = match latents {
            Ok(latents) => latents,
            Err(error) => {
                if matches!(error, CandleError::Canceled) {
                    crate::sc20686_observer::observe_cancelled();
                }
                return Err(error);
            }
        };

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
        let image = to_image(&decoded)?;
        crate::sc20686_observer::observe("generation-end", 0, 0, 0);
        Ok(image)
    }

    /// Run the transformer on the joint `[target, refs]` image stream and keep the leading
    /// `target_seq` velocity tokens (the target image stream; `proj_out` is per-token, so the slice is
    /// exact). `guidance` is `Some(scale)` for dev (embedded guidance) and `None` for klein (distilled
    /// / true-CFG via the caller's negative pass).
    #[allow(clippy::too_many_arguments)]
    fn velocity(
        &self,
        transformer: &Flux2Transformer,
        hidden: &Tensor,
        embeds: &Tensor,
        img_ids: &[[i64; 4]],
        txt_ids: &[[i64; 4]],
        ts: f32,
        guidance: Option<f32>,
        ref_plan: &ReferenceConcatPlan,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &CancelFlag,
        pag_layers: Option<&[u32]>,
        nag: Option<(&Tensor, &[[i64; 4]], &candle_gen::gen_core::NagConfig)>,
    ) -> Result<Tensor> {
        let target_seq = ref_plan.target_len();
        let out = transformer
            .forward_with_memory_pag(
                hidden,
                embeds,
                img_ids,
                txt_ids,
                ts,
                guidance,
                attention_plan,
                transformer_window,
                cancel,
                pag_layers.map(|layers| (layers, target_seq)),
                nag.map(
                    |(negative, negative_ids, config)| crate::transformer::Flux2Nag {
                        negative,
                        negative_ids,
                        target_rows: target_seq,
                        config,
                    },
                ),
            )
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        ReferenceTokenConcatenator::slice_target_tokens(&out, ref_plan)
    }

    /// Encode N reference images into packed transformer tokens + their grid ids. Each: Lanczos-resize
    /// to the render size → normalize to `[-1,1]` NCHW → [`Flux2Vae::encode_packed`] (the mean encode +
    /// 2×2 patchify + bn-normalize the transformer space expects) → pack to `[1, seq, 128]`, tagged
    /// with grid ids at `t = 10 + 10·i`. Returns the concatenated `([1, Σseq, 128], Σ grid ids)`.
    fn encode_references(
        &self,
        vae: &Flux2Vae,
        references: &[Image],
        width: u32,
        height: u32,
    ) -> Result<(Tensor, Vec<[i64; 4]>)> {
        let (lat_h, lat_w) = pipeline::latent_dims(width, height);
        let mut tokens: Vec<Tensor> = Vec::with_capacity(references.len());
        let mut ids: Vec<[i64; 4]> = Vec::with_capacity(references.len() * lat_h * lat_w);
        for (i, image) in references.iter().enumerate() {
            let nchw = preprocess_ref(image, width, height, &self.pipe.device, self.pipe.dtype)?;
            let packed = vae.encode_packed(&nchw)?; // [1, 128, H/16, W/16]
            tokens.push(pipeline::pack_nchw(&packed)?); // [1, seq, 128]
            ids.extend(pipeline::prepare_grid_ids_t(
                lat_h,
                lat_w,
                10 + 10 * i as i64,
            ));
        }
        Ok((Tensor::cat(&tokens, 1)?, ids))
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

fn validate_base_binding(
    paths: &Flux2EditPaths,
    spec: &candle_gen::gen_core::LoadSpec,
) -> Result<()> {
    match &spec.weights {
        candle_gen::gen_core::WeightsSource::Dir(root) if root == &paths.root => Ok(()),
        candle_gen::gen_core::WeightsSource::Dir(root) => Err(CandleError::Msg(format!(
            "flux2 edit: runtime base {} differs from admitted base {}",
            paths.root.display(),
            root.display()
        ))),
        candle_gen::gen_core::WeightsSource::File(_) => Err(CandleError::Msg(
            "flux2 edit: admitted base must be the runtime snapshot directory".to_owned(),
        )),
    }
}

fn validate_memory_load_spec(
    variant: Flux2Variant,
    spec: &candle_gen::gen_core::LoadSpec,
) -> Result<()> {
    let mut unsupported = Vec::new();
    if spec.control.is_some() {
        unsupported.push("control");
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
            "{} edit memory route does not realize LoadSpec fields: {}",
            variant.id(),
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

fn validate_memory_request(
    context: &MemoryRunContext,
    req: &Flux2EditRequest,
    reference_count: usize,
) -> Result<()> {
    let expected_references = u32::try_from(reference_count).map_err(|_| {
        CandleError::Msg("flux2 edit: reference count exceeds the admitted domain".to_owned())
    })?;
    if context.geometry.width != req.width
        || context.geometry.height != req.height
        || context.geometry.batch != 1
        || context.geometry.frames != 1
        || context.geometry.reference_count != expected_references
        || !context.has_reference
        || context.use_pid != req.use_pid
    {
        return Err(CandleError::Msg(format!(
            "flux2 edit: request changed after admission (admitted={}x{} batch={} frames={} references={} has_reference={} use_pid={}; runtime={}x{} batch=1 frames=1 references={} has_reference=true use_pid={})",
            context.geometry.width,
            context.geometry.height,
            context.geometry.batch,
            context.geometry.frames,
            context.geometry.reference_count,
            context.has_reference,
            context.use_pid,
            req.width,
            req.height,
            expected_references,
            req.use_pid,
        )));
    }
    Ok(())
}

fn resolve_edit_pag(
    req: &Flux2EditRequest,
    variant: Flux2Variant,
) -> Result<Option<candle_gen::gen_core::PagResolved>> {
    let desc = edit_report_descriptor(variant);
    let mut pag_req = candle_gen::gen_core::GenerationRequest::default();
    pag_req.features.pag = req.pag.clone();
    desc.capabilities
        .resolve_pag(desc.id, &pag_req)
        .map_err(CandleError::from)
}

/// The active NAG of an edit request, refused unless CFG is off and PAG inactive.
fn resolve_edit_nag(
    req: &Flux2EditRequest,
    variant: Flux2Variant,
) -> Result<Option<candle_gen::gen_core::NagConfig>> {
    let desc = edit_report_descriptor(variant);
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
fn resolve_edit_pag_report(
    req: &Flux2EditRequest,
    variant: Flux2Variant,
) -> Result<Option<candle_gen::gen_core::PagExecutionReport>> {
    Ok(resolve_edit_reports(req, variant)?.0)
}

fn resolve_edit_reports(
    req: &Flux2EditRequest,
    variant: Flux2Variant,
) -> Result<crate::GuidanceReports> {
    let total_steps = u32::try_from(req.steps)
        .map_err(|_| CandleError::Msg("flux2 edit: step count overflow".into()))?;
    edit_reports_for_steps(req, variant, total_steps)
}

/// PAG and NAG receipts of an edit request that denoised `total_steps` steps.
fn edit_reports_for_steps(
    req: &Flux2EditRequest,
    variant: Flux2Variant,
    total_steps: u32,
) -> Result<crate::GuidanceReports> {
    Ok((
        resolve_edit_pag(req, variant)?.map(|p| p.execution_report(total_steps)),
        resolve_edit_nag(req, variant)?.map(|nag| nag.execution_report(total_steps)),
    ))
}

/// Validate the seed-independent request knobs before any tensor work. The empty-prompt guard
/// (sc-8987, the sc-8646 bug class) mirrors the registered txt2img `validate` and the flux1 control
/// provider: `gen_core::TextTokenizer::tokenize("")` short-circuits to a (1, 0) encoding BEFORE the
/// chat template runs, so an empty prompt would reach the TE as a zero-length sequence and surface
/// as a deep tensor-shape error (or degenerate conditioning) instead of a clean validation error.
fn validate_request(req: &Flux2EditRequest, variant: Flux2Variant) -> Result<()> {
    if req.prompt.trim().is_empty() {
        return Err(CandleError::Msg("flux2 edit: prompt is required".into()));
    }
    resolve_edit_pag(req, variant)?;
    resolve_edit_nag(req, variant)?;
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(CandleError::Msg(format!(
            "flux2 edit: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if req.steps == 0 {
        return Err(CandleError::Msg("flux2 edit: steps must be >= 1".into()));
    }
    if req.enhance_prompt && !variant.is_dev() {
        return Err(CandleError::Msg(
            "flux2 klein edit: prompt enhancement is not supported".into(),
        ));
    }
    if let Some(tokens) = req.enhance_max_tokens {
        if !req.enhance_prompt {
            return Err(CandleError::Msg(
                "flux2 edit: enhance_max_tokens requires enhance_prompt=true".into(),
            ));
        }
        if tokens == 0 || tokens > candle_gen::gen_core::generator::MAX_ENHANCE_TOKENS {
            return Err(CandleError::Msg(format!(
                "flux2 edit: enhance_max_tokens {tokens} outside supported range 1..={}",
                candle_gen::gen_core::generator::MAX_ENHANCE_TOKENS
            )));
        }
    }
    if let Some(temperature) = req.enhance_temperature {
        if !req.enhance_prompt {
            return Err(CandleError::Msg(
                "flux2 edit: enhance_temperature requires enhance_prompt=true".into(),
            ));
        }
        if !temperature.is_finite()
            || !(0.0..=candle_gen::gen_core::generator::MAX_ENHANCE_TEMPERATURE)
                .contains(&temperature)
        {
            return Err(CandleError::Msg(format!(
                "flux2 edit: enhance_temperature {temperature} outside supported range 0..={}",
                candle_gen::gen_core::generator::MAX_ENHANCE_TEMPERATURE
            )));
        }
    }
    Ok(())
}

/// Lanczos-resize a reference [`Image`] (RGB8) to the render size, normalize `[0,255] → [-1,1]`, lay
/// out as NCHW `[1, 3, H, W]` — the input [`Flux2Vae::encode_packed`] expects. Mirrors the mlx
/// `preprocess_ref_image` (`2·x − 1`). A no-op resize when the source is already the render size.
/// `pub(crate)` so the control provider ([`crate::control_provider`]) reuses it to VAE-encode the
/// pose/union control image (sc-7460).
pub(crate) fn preprocess_ref(
    image: &Image,
    width: u32,
    height: u32,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let (iw, ih) = (image.width as usize, image.height as usize);
    if image.pixels.len()
        != candle_gen::gen_core::imageops::checked_image_buffer_len(iw, ih, 3).unwrap_or(usize::MAX)
    {
        return Err(CandleError::Msg(format!(
            "flux2 edit: reference pixel buffer {} != {iw}x{ih}x3",
            image.pixels.len()
        )));
    }
    let (rw, rh) = (width as usize, height as usize);
    let resized: Vec<f32> = if (ih, iw) == (rh, rw) {
        image.pixels.iter().map(|&v| v as f32).collect()
    } else {
        resize_lanczos_u8(&image.pixels, ih, iw, rh, rw)? // HWC f32 [0,255]
    };
    // [0,255] → [-1,1], then HWC → NCHW.
    let data: Vec<f32> = resized.iter().map(|&v| 2.0 * (v / 255.0) - 1.0).collect();
    let hwc = Tensor::from_vec(data, (rh, rw, 3), device)?;
    let nchw = hwc.permute((2, 0, 1))?.unsqueeze(0)?.contiguous()?;
    Ok(nchw.to_dtype(dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_report_identifies_the_edit_route() {
        assert_eq!(
            edit_report_descriptor(Flux2Variant::Klein9b).id,
            "flux2_klein_9b_edit"
        );
        assert_eq!(
            edit_report_descriptor(Flux2Variant::Dev).id,
            "flux2_dev_edit"
        );
        for variant in [Flux2Variant::Klein9b, Flux2Variant::Dev] {
            assert_eq!(edit_report_descriptor(variant).backend, "candle");
        }
    }

    fn admitted_edit_context(reference_count: u32) -> MemoryRunContext {
        let mut spec = candle_gen::gen_core::LoadSpec::new(
            candle_gen::gen_core::WeightsSource::Dir(PathBuf::from("/flux2-dev")),
        )
        .with_quant(Quant::Q4);
        spec.load_shape = candle_gen::gen_core::LoadShape::DeferredMaterialization;
        let contract = crate::memory_strategy::provider_contract(&spec).unwrap();
        candle_gen::gen_core::standard_memory_behavior_context(
            &contract,
            candle_gen::gen_core::MemoryStrategy::BoundedDecode,
            crate::memory_strategy::resolved_numeric_tier(&spec).unwrap(),
            candle_gen::gen_core::MemoryBehaviorRoute {
                mode: candle_gen::gen_core::MemoryMode::Edit,
                reference_count,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap()
    }

    #[test]
    fn admitted_edit_rejects_ordinary_generate_and_context_mutation() {
        let admitted = admitted_edit_context(2);
        assert!(ensure_ordinary_generate_allowed(Some(&admitted), "flux2 edit").is_err());
        assert!(ensure_ordinary_generate_allowed(None, "flux2 edit").is_ok());

        let mut mutated = admitted.clone();
        mutated.mode = candle_gen::gen_core::MemoryMode::Other("style_variations".to_owned());
        assert!(validate_admitted_context(&admitted, &mutated, "flux2 edit").is_err());
        assert!(validate_admitted_context(&admitted, &admitted, "flux2 edit").is_ok());
        let constrained = GenerationMemory {
            stage_residency: true,
            ..Default::default()
        };
        assert!(validate_memory_authority(constrained, None, "flux2 edit").is_err());
        assert!(validate_memory_authority(constrained, Some(&admitted), "flux2 edit").is_ok());
        assert!(validate_memory_authority(GenerationMemory::default(), None, "flux2 edit").is_ok());
    }

    #[test]
    fn admitted_edit_binds_geometry_reference_count_and_pid() {
        let context = admitted_edit_context(2);
        let mut request = Flux2EditRequest {
            prompt: "edit".to_owned(),
            ..Default::default()
        };
        assert!(validate_memory_request(&context, &request, 2).is_ok());
        request.width = 512;
        assert!(validate_memory_request(&context, &request, 2).is_err());
        request.width = 1024;
        assert!(validate_memory_request(&context, &request, 1).is_err());
        request.use_pid = true;
        assert!(validate_memory_request(&context, &request, 2).is_err());
    }

    #[test]
    fn admitted_edit_binds_the_runtime_base_path() {
        let paths = Flux2EditPaths {
            root: PathBuf::from("/runtime"),
            adapters: Vec::new(),
        };
        let matching = candle_gen::gen_core::LoadSpec::new(
            candle_gen::gen_core::WeightsSource::Dir(paths.root.clone()),
        );
        assert!(validate_base_binding(&paths, &matching).is_ok());
        let mismatched = candle_gen::gen_core::LoadSpec::new(
            candle_gen::gen_core::WeightsSource::Dir(PathBuf::from("/admitted")),
        );
        assert!(validate_base_binding(&paths, &mismatched).is_err());
    }

    #[test]
    fn admitted_klein_edit_rejects_every_unrealized_load_spec_field() {
        use candle_gen::gen_core::{
            AdapterKind, AdapterSpec, IdentityWeights, PidWeights, WeightsSource,
        };

        let base =
            || candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(PathBuf::from("/klein")));
        assert!(validate_memory_load_spec(Flux2Variant::Klein9b, &base()).is_ok());

        let mut adapters = base();
        adapters.adapters.push(AdapterSpec::new(
            PathBuf::from("adapter.safetensors"),
            1.0,
            AdapterKind::Lora,
        ));
        assert!(validate_memory_load_spec(Flux2Variant::Klein9b, &adapters).is_ok());
        let mut control = base();
        control.control = Some(WeightsSource::File(PathBuf::from("control.safetensors")));
        let mut extra_controls = base();
        extra_controls
            .extra_controls
            .push(WeightsSource::File(PathBuf::from(
                "extra-control.safetensors",
            )));
        let mut ip_adapter = base();
        ip_adapter.ip_adapter = Some(WeightsSource::Dir(PathBuf::from("ip-adapter")));
        let mut pid = base();
        let admitted_pid = PidWeights {
            checkpoint: WeightsSource::File(PathBuf::from("pid.safetensors")),
            gemma: WeightsSource::Dir(PathBuf::from("gemma")),
        };
        pid.pid = Some(admitted_pid.clone());
        assert!(
            validate_memory_load_spec(Flux2Variant::Klein9b, &pid).is_ok(),
            "the edit provider realizes PiD through the bound with_pid step"
        );
        assert!(validate_prepared_pid(Some(&pid), &admitted_pid, "flux2 edit").is_ok());
        let mismatched_pid = PidWeights {
            checkpoint: WeightsSource::File(PathBuf::from("other-pid.safetensors")),
            gemma: admitted_pid.gemma.clone(),
        };
        assert!(validate_prepared_pid(Some(&pid), &mismatched_pid, "flux2 edit").is_err());
        assert!(validate_prepared_pid(Some(&base()), &admitted_pid, "flux2 edit").is_err());
        assert!(validate_prepared_pid(None, &admitted_pid, "flux2 edit").is_ok());
        let mut identity = base();
        identity.identity = Some(IdentityWeights::default());
        let mut text_encoder = base();
        text_encoder.text_encoder = Some(WeightsSource::Dir(PathBuf::from("external-te")));
        assert!(
            validate_memory_load_spec(Flux2Variant::Klein9b, &text_encoder).is_ok(),
            "typed encoder substitutions are realized by the edit memory route"
        );
        let components = base().with_component(
            "unwired_component",
            WeightsSource::File(PathBuf::from("component.safetensors")),
        );

        for (field, spec) in [
            ("control", control),
            ("extra_controls", extra_controls),
            ("ip_adapter", ip_adapter),
            ("identity", identity),
            ("components", components),
        ] {
            let error = validate_memory_load_spec(Flux2Variant::Klein9b, &spec)
                .expect_err("unrealized LoadSpec field must fail before weight load");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
    }

    #[test]
    fn legacy_edit_constructor_rejects_constrained_memory_without_context() {
        let paths = Flux2EditPaths {
            root: PathBuf::from("/missing-flux2-dev"),
            adapters: Vec::new(),
        };
        let error = Flux2Edit::load_dev_with_memory(
            &paths,
            Some(Quant::Q4),
            GenerationMemory {
                stage_residency: true,
                ..Default::default()
            },
        )
        .err()
        .expect("legacy constrained edit load must fail");
        assert!(error.to_string().contains("exact admitted context"));
    }

    #[test]
    fn edit_spec_loader_consumes_authored_text_encoder_before_device_load() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("base");
        let selected = tmp.path().join("selected");
        std::fs::create_dir_all(&root).unwrap();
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
        let paths = Flux2EditPaths {
            root: root.clone(),
            adapters: Vec::new(),
        };
        let spec =
            candle_gen::gen_core::LoadSpec::new(candle_gen::gen_core::WeightsSource::Dir(root))
                .with_text_encoder(candle_gen::gen_core::WeightsSource::Dir(selected));
        let error =
            Flux2Edit::load_dev_with_memory_spec(&paths, None, &spec, GenerationMemory::default())
                .err()
                .expect("authored wrong-shape encoder must reject before device load")
                .to_string();
        assert!(error.contains("field hidden_size"), "{error}");
    }

    #[test]
    fn planning_without_tokenizer_is_metadata_only_but_load_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("base");
        let selected = tmp.path().join("selected-component");
        std::fs::create_dir_all(&root).unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &selected,
            Flux2Variant::Dev.encoder_contract(),
        )
        .unwrap();
        let paths = Flux2EditPaths {
            root: root.clone(),
            adapters: Vec::new(),
        };
        let spec =
            candle_gen::gen_core::LoadSpec::new(candle_gen::gen_core::WeightsSource::Dir(root))
                .with_text_encoder(candle_gen::gen_core::WeightsSource::Dir(selected));

        crate::memory_strategy::provider_contract(&spec)
            .expect("memory planning must not require a runtime tokenizer receipt");
        let error =
            Flux2Edit::load_dev_with_memory_spec(&paths, None, &spec, GenerationMemory::default())
                .err()
                .expect("actual load must require the retained tokenizer receipt")
                .to_string();
        assert!(error.contains("no retained tokenizer artifact"), "{error}");
    }

    /// The request defaults match the klein edit production knobs (1024², 4 distilled steps, CFG-free).
    #[test]
    fn request_defaults() {
        let r = Flux2EditRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, DEFAULT_STEPS as usize);
        assert_eq!(r.guidance, DEFAULT_GUIDANCE);
        assert!(!r.cancel.is_cancelled());
    }

    /// The empty-prompt guard (sc-8987, sc-8646 bug class): an empty or whitespace-only prompt is a
    /// clean validation error, never a zero-length TE sequence; a real prompt passes.
    #[test]
    fn validate_request_rejects_empty_prompt() {
        let empty = Flux2EditRequest::default();
        let err = validate_request(&empty, Flux2Variant::Klein9b).unwrap_err();
        assert!(err.to_string().contains("prompt is required"), "{err}");

        let whitespace = Flux2EditRequest {
            prompt: " \t\n".into(),
            ..Default::default()
        };
        let err = validate_request(&whitespace, Flux2Variant::Klein9b).unwrap_err();
        assert!(err.to_string().contains("prompt is required"), "{err}");

        let ok = Flux2EditRequest {
            prompt: "a portrait".into(),
            ..Default::default()
        };
        assert!(validate_request(&ok, Flux2Variant::Klein9b).is_ok());
    }

    /// The size/steps guards moved into `validate_request` still fire (no regression from the
    /// sc-8987 refactor).
    #[test]
    fn validate_request_keeps_size_and_steps_guards() {
        let odd = Flux2EditRequest {
            prompt: "a portrait".into(),
            width: 1000,
            ..Default::default()
        };
        assert!(validate_request(&odd, Flux2Variant::Klein9b)
            .unwrap_err()
            .to_string()
            .contains("multiples"));

        let zero_steps = Flux2EditRequest {
            prompt: "a portrait".into(),
            steps: 0,
            ..Default::default()
        };
        assert!(validate_request(&zero_steps, Flux2Variant::Klein9b)
            .unwrap_err()
            .to_string()
            .contains("steps"));
    }

    #[test]
    fn prompt_enhancement_is_dev_edit_only_and_tuning_is_bounded() {
        let enhanced = Flux2EditRequest {
            prompt: "make the portrait cinematic".into(),
            enhance_prompt: true,
            enhance_max_tokens: Some(512),
            enhance_temperature: Some(0.15),
            ..Default::default()
        };
        assert!(validate_request(&enhanced, Flux2Variant::Dev).is_ok());
        let error = validate_request(&enhanced, Flux2Variant::Klein9b)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not supported"), "{error}");

        for request in [
            Flux2EditRequest {
                prompt: "edit".into(),
                enhance_max_tokens: Some(512),
                ..Default::default()
            },
            Flux2EditRequest {
                prompt: "edit".into(),
                enhance_prompt: true,
                enhance_max_tokens: Some(2049),
                ..Default::default()
            },
            Flux2EditRequest {
                prompt: "edit".into(),
                enhance_prompt: true,
                enhance_temperature: Some(f32::INFINITY),
                ..Default::default()
            },
        ] {
            assert!(validate_request(&request, Flux2Variant::Dev).is_err());
        }
    }

    /// `preprocess_ref` lays a same-size RGB8 reference out as NCHW `[1,3,H,W]` in `[-1,1]`: white → 1,
    /// black → −1 (the `2·x − 1` normalization), with the channel axis moved to front.
    #[test]
    fn preprocess_ref_normalizes_and_lays_out_nchw() {
        let dev = Device::Cpu;
        // 2×2 image: top-left white, the rest black.
        let pixels = vec![
            255, 255, 255, 0, 0, 0, // row 0: white, black
            0, 0, 0, 0, 0, 0, // row 1: black, black
        ];
        let img = Image {
            width: 2,
            height: 2,
            pixels,
        };
        let t = preprocess_ref(&img, 2, 2, &dev, DType::F32).unwrap();
        assert_eq!(t.dims(), &[1, 3, 2, 2]);
        // Channel 0 (R), row-major after the HWC→NCHW move: [1, −1, −1, −1].
        let r = t
            .narrow(1, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(r, vec![1.0, -1.0, -1.0, -1.0]);
    }

    #[test]
    fn nag_capability_follows_each_variants_guidance_and_refuses_cfg_and_pag() {
        use candle_gen::gen_core::{NagConfig, NagGuidance, PagConfig};
        let nag = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        // Declared capability: klein's guidance is CFG, dev's (edit and control) is the embedding.
        for (desc, guidance) in [
            (
                edit_report_descriptor(Flux2Variant::Klein9b),
                NagGuidance::Cfg,
            ),
            (
                edit_report_descriptor(Flux2Variant::Dev),
                NagGuidance::Embedded,
            ),
            (
                crate::control_provider::control_report_descriptor(),
                NagGuidance::Embedded,
            ),
            (crate::descriptor_klein(), NagGuidance::Cfg),
            (crate::descriptor_dev(), NagGuidance::Embedded),
        ] {
            let capability = desc.capabilities.nag.expect("nag capability");
            assert_eq!(capability.guidance, guidance, "{}", desc.id);
            assert!(capability.workspace.is_some(), "{}", desc.id);
        }
        let request = |guidance: f32| Flux2EditRequest {
            prompt: "a cat".into(),
            steps: 4,
            guidance,
            nag: Some(nag.clone()),
            ..Default::default()
        };
        // klein at guidance 1.0 (CFG off) and dev at its embedded 4.0 both run NAG.
        let klein = request(1.0);
        assert!(validate_request(&klein, Flux2Variant::Klein9b).is_ok());
        let (pag, report) = resolve_edit_reports(&klein, Flux2Variant::Klein9b).unwrap();
        assert!(pag.is_none());
        assert_eq!(report.expect("nag report").active_steps, 4);
        let dev = request(4.0);
        assert!(validate_request(&dev, Flux2Variant::Dev).is_ok());
        assert!(resolve_edit_nag(&dev, Flux2Variant::Dev).unwrap().is_some());
        // klein CFG (guidance 2.0) and active PAG are refused with NAG.
        assert!(validate_request(&request(2.0), Flux2Variant::Klein9b).is_err());
        let with_pag = Flux2EditRequest {
            pag: Some(PagConfig {
                scale: 1.5,
                ..Default::default()
            }),
            ..request(4.0)
        };
        assert!(validate_request(&with_pag, Flux2Variant::Dev).is_err());
        // phi 0 / alpha 0 is the exact bypass: no NAG, no report.
        for inactive in [
            NagConfig {
                phi: 0.0,
                ..nag.clone()
            },
            NagConfig {
                alpha: 0.0,
                ..nag.clone()
            },
        ] {
            let bypass = Flux2EditRequest {
                nag: Some(inactive),
                ..request(2.0)
            };
            assert!(resolve_edit_nag(&bypass, Flux2Variant::Klein9b)
                .unwrap()
                .is_none());
            assert!(resolve_edit_reports(&bypass, Flux2Variant::Klein9b)
                .unwrap()
                .1
                .is_none());
        }
    }

    #[test]
    fn pag_capability_validation_and_report_cover_flux2_edit_and_control() {
        use candle_gen::gen_core::PagConfig;

        for (desc, blocks, layers, stop, rec) in [
            (
                crate::descriptor_klein(),
                32u32,
                vec![20u32],
                0.75f32,
                1.2f32,
            ),
            (
                edit_report_descriptor(Flux2Variant::Klein9b),
                32,
                vec![20],
                0.75,
                1.2,
            ),
            (crate::descriptor_dev(), 56, vec![28], 1.0, 1.5),
            (
                edit_report_descriptor(Flux2Variant::Dev),
                56,
                vec![28],
                1.0,
                1.5,
            ),
            (
                crate::control_provider::control_report_descriptor(),
                56,
                vec![28],
                1.0,
                1.5,
            ),
        ] {
            let pag = desc.capabilities.pag.expect("pag capability");
            assert_eq!(pag.num_blocks, blocks, "{}", desc.id);
            assert_eq!(pag.block_domain.as_ref(), "flux2_blocks");
            assert_eq!(pag.default_layers, layers);
            assert_eq!((pag.default_start, pag.default_stop), (0.0, stop));
            assert_eq!((pag.recommended_scale, pag.max_scale), (rec, 15.0));
        }

        let valid_klein = Flux2EditRequest {
            prompt: "edit".into(),
            steps: 4,
            pag: Some(PagConfig {
                scale: 1.2,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(validate_request(&valid_klein, Flux2Variant::Klein9b).is_ok());
        let report = resolve_edit_pag_report(&valid_klein, Flux2Variant::Klein9b)
            .unwrap()
            .expect("active pag report");
        assert_eq!(report.layers, vec![20]);
        assert_eq!(report.active_steps, 3);
        assert_eq!(report.total_steps, 4);

        let completed = crate::complete_bespoke_image_with_pag(
            &edit_report_descriptor(Flux2Variant::Klein9b),
            &CancelFlag::default(),
            "flux2/edit_provider/test",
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

        // Zero scale is a strict no-op (`None` execution report).
        let noop = Flux2EditRequest {
            prompt: "edit".into(),
            pag: Some(PagConfig {
                scale: 0.0,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            resolve_edit_pag_report(&noop, Flux2Variant::Klein9b).unwrap(),
            None
        );

        // Block 32 is out of range for Klein (32 blocks: 0..32) and valid for Dev (56 blocks: 0..56).
        let layer32 = Flux2EditRequest {
            prompt: "edit".into(),
            pag: Some(PagConfig {
                scale: 1.5,
                layers: Some(vec![32]),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(validate_request(&layer32, Flux2Variant::Klein9b).is_err());
        assert!(validate_request(&layer32, Flux2Variant::Dev).is_ok());
    }
}
