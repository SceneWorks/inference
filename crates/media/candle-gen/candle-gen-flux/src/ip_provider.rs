//! The XLabs FLUX **IP-Adapter** provider (sc-5872, epic 5480) — reference-image (identity)
//! conditioning on FLUX.1 `dev`/`schnell`, the candle (Windows/CUDA) sibling of `mlx-gen-flux`'s XLabs
//! IP path. It composes the reused FLUX text encoders / VAE / flow-match schedule with the forked DiT
//! ([`crate::transformer::FluxDit`], the only FLUX DiT with an IP seam) + the XLabs adapter
//! ([`crate::ip_adapter`]) + the pooled CLIP-ViT-L image encoder ([`crate::ip_image_encoder`]).
//!
//! **Single distilled forward** (no true-CFG): FLUX is guidance/timestep-distilled, so — like the
//! candle txt2img path — each denoise step is a single DiT forward (dev embeds the guidance scalar;
//! schnell ignores it), with the XLabs IP residual injected per double block. The reference's identity
//! tokens are computed **once** (constant across the denoise) and bound into a [`FluxIpInjector`] at
//! `ip_adapter_scale`; at `scale = 0` the forked DiT is byte-identical to the stock FLUX path — the
//! no-IP arm of the validation ablation (`crate::ip_validate`).
//!
//! The provider is a plain struct driven **directly** by the worker (a bespoke reference stream, like
//! `candle_gen_sdxl::IpAdapterSdxl`), not a gen-core-registered `Generator` — the
//! registered `flux1_*` descriptors stay txt2img-only.

use candle_core::{DType, Device, Tensor};
use candle_transformers::models::flux::sampling::State;
use std::path::{Path, PathBuf};

use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{
    AdapterSpec, Conditioning, ConditioningKind, GenerationMemory, GenerationRequest, Image,
    LoadSpec, MemoryGeometry, MemoryProviderContract, MemoryRunContext, MemoryRunOutcome,
    ModelDescriptor, PhaseObserver, PreviewSink, Progress, RenderLoadBinding, RenderPlan,
    RenderRun, WeightsSource,
};
use candle_gen::preview::PreviewHook;
use candle_gen::weights::Weights;
use candle_gen::{CandleError, Result};

use crate::flux1_load;
use crate::ip_adapter::{FluxIpAdapter, FluxIpInjector};
use crate::ip_image_encoder::FluxIpImageEncoder;
use crate::ref_backbone::{FluxRefBackbone, FluxRefHeavy};
use crate::Variant;

/// FLUX runs at bf16.
const DTYPE: DType = DType::BF16;
/// FLUX latent channel count (the raw VAE latent / initial noise; the DiT packs it 2×2 to 64).
const LATENT_CHANNELS: usize = 16;
// FLUX dev's flow-match time-shift endpoints (`BASE_SHIFT`/`MAX_SHIFT`) are shared from
// `crate::pipeline` (sc-11249 / F-140) rather than re-declared here.

/// Default `ip_adapter_scale` for the XLabs FLUX IP-Adapter (mlx-gen-flux `DEFAULT_IP_SCALE`).
pub const DEFAULT_IP_SCALE: f32 = 0.7;

/// FLUX packs the /8 VAE latent 2×2, so both render dims must be multiples of 16 (matching the flux1
/// txt2img `validate` and the control/edit siblings). Single source of truth = the crate-root
/// [`crate::SIZE_MULTIPLE`] (sc-12612).
use crate::SIZE_MULTIPLE;

/// Paths to the FLUX IP-Adapter checkpoints.
#[derive(Clone)]
pub struct IpAdapterFluxPaths {
    /// The black-forest-labs FLUX.1 snapshot dir (`flux1-{dev,schnell}.safetensors`, `ae.safetensors`,
    /// `text_encoder/`, `text_encoder_2/`, `tokenizer_2/`). The variant is detected from which DiT file
    /// is present.
    pub flux_base: PathBuf,
    /// The XLabs adapter (`XLabs-AI/flux-ip-adapter` `ip_adapter.safetensors`: `ip_adapter_proj_model.*`
    /// + `double_blocks.{0..18}.processor.ip_adapter_double_stream_{k,v}_proj.*`).
    pub ip_adapter: PathBuf,
    /// The CLIP ViT-L/14 image encoder (`openai/clip-vit-large-patch14`) — a dir (`model.safetensors`)
    /// or the file directly.
    pub image_encoder: PathBuf,
    pub adapters: Vec<AdapterSpec>,
}

/// One FLUX IP-Adapter generation request.
#[derive(Clone)]
pub struct IpAdapterFluxRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    pub scheduler_shift: Option<f32>,
    /// Guidance scale — embedded by the dev DiT, inert on schnell.
    pub guidance: f32,
    /// IP-Adapter scale (the decoupled-cross-attn weight on the reference image tokens).
    pub ip_adapter_scale: f32,
    pub seed: u64,
    /// Shared FLUX memory ladder selected by worker admission.
    pub memory: GenerationMemory,
    /// Per-step latent-preview sink (epic 16948, sc-16956) — the bespoke-request twin of
    /// [`gen_core::GenerationRequest::preview`](candle_gen::gen_core::GenerationRequest::preview),
    /// which this provider cannot carry because it is worker-invoked by name rather than through a
    /// registered descriptor. Default is inert, and an inert sink makes a seeded render byte-identical
    /// to one with no preview at all.
    pub preview: PreviewSink,
    /// Optional Perturbed-Attention Guidance configuration for IP-conditioned FLUX.1.
    pub pag: Option<candle_gen::gen_core::PagConfig>,
    /// Optional Normalized Attention Guidance against a negative caption.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
    /// Cooperative cancellation, checked before each denoise step (the engine contract).
    pub cancel: CancelFlag,
}

impl Default for IpAdapterFluxRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 25,
            sampler: None,
            scheduler: None,
            scheduler_shift: None,
            guidance: 3.5,
            ip_adapter_scale: DEFAULT_IP_SCALE,
            seed: 0,
            memory: GenerationMemory::default(),
            preview: PreviewSink::default(),
            pag: None,
            nag: None,
            cancel: CancelFlag::default(),
        }
    }
}

/// Resolve the CLIP image-encoder weight file from a dir-or-file path (a file is used directly; a dir
/// resolves `model.safetensors` then `model.fp16.safetensors`).
fn resolve_image_encoder(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    for name in ["model.safetensors", "model.fp16.safetensors"] {
        let p = path.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(CandleError::Msg(format!(
        "flux ip-adapter: CLIP image encoder not found under {} (expected a model.safetensors or a \
         direct .safetensors file)",
        path.display()
    )))
}

/// Detect the FLUX variant from the snapshot by which DiT checkpoint is present (dev preferred if both).
fn detect_variant(flux_base: &Path) -> Result<Variant> {
    if flux_base.join(Variant::Dev.transformer_file()).is_file() {
        Ok(Variant::Dev)
    } else if flux_base
        .join(Variant::Schnell.transformer_file())
        .is_file()
    {
        Ok(Variant::Schnell)
    } else if flux_base.join("transformer/config.json").is_file() {
        let path = flux_base.join("transformer/config.json");
        let bytes = candle_gen::gen_core::__model_input_reader!(
std::fs::read(&path),
"crates/media/candle-gen/candle-gen-flux/src/ip_provider.rs::detect_variant::std::fs::read@6286",
ArtifactInput,
&path,
|__model_input_path| std::fs::read(__model_input_path)
)
        .map_err(|error| {
            CandleError::Msg(format!(
                "flux ip-adapter: read packed transformer config {}: {error}",
                path.display()
            ))
        })?;
        let config: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
            CandleError::Msg(format!(
                "flux ip-adapter: parse packed transformer config {}: {error}",
                path.display()
            ))
        })?;
        Ok(
            if config
                .get("guidance_embeds")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                Variant::Dev
            } else {
                Variant::Schnell
            },
        )
    } else {
        Err(CandleError::Msg(format!(
            "flux ip-adapter: no BFL checkpoint or packed transformer/config.json in {}",
            flux_base.display()
        )))
    }
}

/// The loaded FLUX IP-Adapter model: the reused FLUX text encoders + VAE, the forked IP DiT, the XLabs
/// adapter, and the CLIP ViT-L image encoder.
pub struct IpAdapterFlux {
    variant: Variant,
    device: Device,
    dtype: DType,
    backbone: FluxRefBackbone,
    ip_encoder: FluxIpImageEncoder,
    adapter: FluxIpAdapter,
    loaded_spec: LoadSpec,
    memory: GenerationMemory,
    memory_contract: Option<MemoryProviderContract>,
    admitted_context: Option<MemoryRunContext>,
}

fn validate_ip_memory_context(context: &MemoryRunContext) -> Result<()> {
    if !crate::memory_strategy::accepts_ip_public_mode(&context.mode)
        || context.overlay.as_deref() != Some("identity")
        || !context.has_reference
        || context.use_pid
        || context.has_phases
        || context.geometry.batch != 1
        || context.geometry.frames != 1
        || context.geometry.reference_count != 1
    {
        return Err(CandleError::Msg(
            "FLUX.1 IP memory context is not one supported public identity reference".into(),
        ));
    }
    Ok(())
}

fn validate_ip_spec(
    paths: &IpAdapterFluxPaths,
    spec: &LoadSpec,
) -> candle_gen::gen_core::Result<()> {
    if spec.weights != WeightsSource::Dir(paths.flux_base.clone())
        || spec.ip_adapter != Some(WeightsSource::File(paths.ip_adapter.clone()))
        || !matches!(spec.components.get("flux_ip_image_encoder"), Some(WeightsSource::Dir(path) | WeightsSource::File(path)) if *path == paths.image_encoder)
        || spec.components.len() != 1
        || spec.adapters != paths.adapters
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.identity.is_some()
        || spec.pid.is_some()
        || spec.text_encoder.is_some()
        || spec.quantize.is_some()
        || spec.precision != candle_gen::gen_core::Precision::Bf16
    {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "FLUX.1 IP load contract differs from resolved paths".into(),
        ));
    }
    Ok(())
}

pub(crate) fn route_ip(variant: Variant) -> candle_gen::gen_core::RouteRecord {
    let mut route = crate::route_base(variant);
    route.structure.memory_contract = None;
    route.route_id = if variant.is_dev() {
        "flux1_dev_ip_adapter"
    } else {
        "flux1_schnell_ip_adapter"
    };
    route.structure.sampling.samplers = candle_gen::menu_with_aliases(
        std::mem::take(&mut route.structure.sampling.samplers),
        &["flow_match", "flow_match_euler"],
    );
    route.structure.sampling.schedulers = candle_gen::menu_with_aliases(
        std::mem::take(&mut route.structure.sampling.schedulers),
        &["native", "flow_match", "flow_match_euler"],
    );
    // IP Adapter's existing render contract is the FLUX pack stride, without
    // the registered txt2img route's 256..=2048 size restriction.
    route.limits.min_size = SIZE_MULTIPLE;
    route.limits.max_size = u32::MAX;
    route.limits.size_floor = candle_gen::gen_core::SizeFloor::RangeCheckedOnGridArea {
        multiple: SIZE_MULTIPLE,
        max_cells: u32::MAX,
    };
    route.structure.conditioning.kinds = vec![ConditioningKind::Reference];
    route.structure.conditioning.pass0_requirement =
        candle_gen::gen_core::Pass0ConditioningRequirement::RequiresReference;
    route.structure.conditioning.modules = vec!["xlabs_ip_adapter"];
    route.structure.conditioning.module_specs =
        vec![crate::ip_adapter::flux_ip_adapter_module_spec()];
    route
        .structure
        .conditioning
        .low_res_start_forbids_reference_conditioning = false;
    route.structure.denoiser = candle_gen::gen_core::ModelBinding::family_model(
        candle_gen::gen_core::FamilyModelSpec::new("flux1_mmdit")
            .with_pag(variant.pag_capability())
            .with_nag(crate::nag_capability()),
    );
    route.structure.weight_plan.requires_ip_adapter_overlay = true;
    route.structure.weight_plan.plan =
        Some(crate::weight_plan::flux1_ip_weight_plan(match variant {
            Variant::Dev => "flux1_dev_ip_adapter_candle",
            Variant::Schnell => "flux1_schnell_ip_adapter_candle",
        }));
    route.seed_and_batch.max_count = 1;
    route.defaults.strength = Some(DEFAULT_IP_SCALE);
    route.bindings = match variant {
        Variant::Dev => {
            candle_gen::gen_core::RouteBindings::generator(ip_descriptor_dev, load_ip_dev)
                .with_feature_route(Some(crate::FLUX1_DEV_ID), ip_descriptor_dev)
                .with_render_plan(|spec, req| compile_ip_feature_route(Variant::Dev, spec, req))
        }
        Variant::Schnell => {
            candle_gen::gen_core::RouteBindings::generator(ip_descriptor_schnell, load_ip_schnell)
                .with_feature_route(Some(crate::FLUX1_SCHNELL_ID), ip_descriptor_schnell)
                .with_render_plan(|spec, req| compile_ip_feature_route(Variant::Schnell, spec, req))
        }
    };
    route
}

struct FluxIpAdapterGenerator {
    descriptor: ModelDescriptor,
    variant: Variant,
    spec: LoadSpec,
    model: IpAdapterFlux,
}

impl candle_gen::gen_core::Generator for FluxIpAdapterGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        self.validate(req)?;
        let plan = compile_ip_feature_route(self.variant, &self.spec, req)?.ok_or_else(|| {
            candle_gen::gen_core::Error::Msg(format!(
                "{}: failed to compile IP render plan",
                self.descriptor.id
            ))
        })?;
        self.generate_planned_with_execution(req, &plan, None, None, on_progress)
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &candle_gen::gen_core::RenderPlan,
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        self.generate_planned_with_execution(req, plan, execution, observer, on_progress)
            .map(|completed| completed.generation)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &candle_gen::gen_core::RenderPlan,
        execution: Option<&candle_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&candle_gen::gen_core::RenderLoadBinding::from_spec(
            &self.spec,
        ))?;
        let (reference, strength) = match req.conditioning.as_slice() {
            [Conditioning::Reference { image, strength }] => (image, *strength),
            _ => {
                return Err(candle_gen::gen_core::Error::Unsupported(format!(
                    "{} requires exactly one Reference conditioning image",
                    self.descriptor.id
                )));
            }
        };
        let default_steps = if self.variant.is_dev() { 25 } else { 4 };
        let ip_req = IpAdapterFluxRequest {
            prompt: req.prompt.clone(),
            width: req.width,
            height: req.height,
            steps: req.steps.map(|s| s as usize).unwrap_or(default_steps),
            sampler: req.sampler.as_deref().map(str::to_owned),
            scheduler: req.scheduler.as_deref().map(str::to_owned),
            scheduler_shift: req.scheduler_shift,
            guidance: req.guidance.unwrap_or(3.5),
            ip_adapter_scale: strength.or(req.strength).unwrap_or(DEFAULT_IP_SCALE),
            seed: req.seed.unwrap_or(0),
            memory: req.memory.unwrap_or_default(),
            preview: req.preview.clone(),
            pag: req.features.pag.clone(),
            nag: req.features.nag.clone(),
            cancel: req.cancel.clone(),
        };
        let mut default_observer = if observer.is_none() {
            execution.map(candle_gen::gen_core::PreparedMemoryExecution::observer)
        } else {
            None
        };
        let active_observer: Option<&mut dyn candle_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn candle_gen::gen_core::PhaseObserver),
        };
        self.model.render_with_execution_report_with_observer(
            &ip_req,
            reference,
            plan,
            active_observer,
            on_progress,
        )
    }

    fn validate(&self, request: &GenerationRequest) -> candle_gen::gen_core::Result<()> {
        let _ = compile_ip_feature_route(self.variant, &self.spec, request)?;
        Ok(())
    }

    /// The report the execution path built, PAG and NAG receipts included. The trait default would
    /// rebuild a bare report from `generate`'s output and drop them.
    fn generate_with_report(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationReport> {
        self.generate_with_execution_report(request, on_progress)
            .map(|completed| completed.generation)
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::GenerationOutput> {
        self.generate_with_report(request, on_progress)?
            .output
            .ok_or_else(|| {
                candle_gen::gen_core::Error::Msg(format!(
                    "{}: generation produced no output",
                    self.descriptor.id
                ))
            })
    }
}

fn resolve_ip_load_contract(
    variant: Variant,
    spec: &LoadSpec,
) -> candle_gen::gen_core::Result<(IpAdapterFluxPaths, LoadSpec)> {
    let descriptor = ip_descriptor(variant);
    spec.validate_prepared_file_pins()?;
    candle_gen::gen_core::reject_unknown_components(
        spec,
        &["flux_ip_image_encoder"],
        descriptor.id,
    )?;
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.identity.is_some()
        || spec.pid.is_some()
        || spec.text_encoder.is_some()
    {
        return Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{} does not accept control, identity, PiD, or text-encoder overlays",
            descriptor.id
        )));
    }
    if spec.quantize.is_some() {
        return Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{} does not accept on-the-fly quantization overrides",
            descriptor.id
        )));
    }
    if spec.precision != candle_gen::gen_core::Precision::Bf16 {
        return Err(candle_gen::gen_core::Error::Unsupported(format!(
            "{} requires Precision::Bf16",
            descriptor.id
        )));
    }
    let flux_base = match &spec.weights {
        WeightsSource::Dir(root) => root.clone(),
        WeightsSource::File(_) => {
            return Err(candle_gen::gen_core::Error::Msg(format!(
                "{} requires a FLUX.1 snapshot directory",
                descriptor.id
            )));
        }
    };
    let ip_adapter = match &spec.ip_adapter {
        Some(WeightsSource::File(path)) => path.clone(),
        Some(WeightsSource::Dir(_)) => {
            return Err(candle_gen::gen_core::Error::Unsupported(format!(
                "{} requires spec.ip_adapter to be WeightsSource::File",
                descriptor.id
            )));
        }
        None => {
            return Err(candle_gen::gen_core::Error::Msg(format!(
                "{} requires spec.ip_adapter",
                descriptor.id
            )));
        }
    };
    let (image_encoder, canonical_spec) = match spec.components.get("flux_ip_image_encoder") {
        Some(WeightsSource::Dir(path) | WeightsSource::File(path)) => (path.clone(), spec.clone()),
        None => {
            let fallback = flux_base.join("image_encoder");
            let encoder_source = if fallback.is_dir() {
                WeightsSource::Dir(fallback.clone())
            } else {
                WeightsSource::File(fallback.clone())
            };
            let mut normalized = spec.clone();
            normalized
                .components
                .insert("flux_ip_image_encoder".into(), encoder_source);
            (fallback, normalized)
        }
    };
    let paths = IpAdapterFluxPaths {
        flux_base,
        ip_adapter,
        image_encoder,
        adapters: spec.adapters.clone(),
    };
    validate_ip_spec(&paths, &canonical_spec)?;
    Ok((paths, canonical_spec))
}

fn load_ip_variant(
    variant: Variant,
    spec: &LoadSpec,
) -> candle_gen::gen_core::Result<Box<dyn candle_gen::gen_core::Generator>> {
    let descriptor = ip_descriptor(variant);
    let (paths, canonical_spec) = resolve_ip_load_contract(variant, spec)?;
    let model =
        IpAdapterFlux::load_with_memory_spec(&paths, GenerationMemory::default(), &canonical_spec)
            .map_err(candle_gen::gen_core::Error::from)?;
    Ok(Box::new(FluxIpAdapterGenerator {
        descriptor,
        variant,
        spec: canonical_spec,
        model,
    }))
}

pub(crate) fn load_ip_dev(
    spec: &LoadSpec,
) -> candle_gen::gen_core::Result<Box<dyn candle_gen::gen_core::Generator>> {
    load_ip_variant(Variant::Dev, spec)
}

pub(crate) fn load_ip_schnell(
    spec: &LoadSpec,
) -> candle_gen::gen_core::Result<Box<dyn candle_gen::gen_core::Generator>> {
    load_ip_variant(Variant::Schnell, spec)
}

pub(crate) fn ip_descriptor_dev() -> ModelDescriptor {
    route_ip(Variant::Dev).compute_descriptor()
}

pub(crate) fn ip_descriptor_schnell() -> ModelDescriptor {
    route_ip(Variant::Schnell).compute_descriptor()
}

pub(crate) fn ip_descriptor(variant: Variant) -> ModelDescriptor {
    route_ip(variant).compute_descriptor()
}

pub(crate) fn compile_ip_feature_route(
    variant: Variant,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> candle_gen::gen_core::Result<Option<RenderPlan>> {
    let descriptor = ip_descriptor(variant);
    descriptor
        .capabilities
        .validate_request(descriptor.id, req)?;
    if !matches!(
        req.conditioning.as_slice(),
        [Conditioning::Reference { .. }]
    ) || spec.ip_adapter.is_none()
    {
        return Err(candle_gen::gen_core::Error::Unsupported(
            "FLUX.1 IP-Adapter requires a Reference conditioning input and ip_adapter weights"
                .into(),
        ));
    }
    crate::compile_conditioned_plan(variant, &descriptor, spec, req).map(Some)
}

fn typed_ip_request(
    req: &IpAdapterFluxRequest,
    reference: &Image,
    variant: Variant,
) -> candle_gen::gen_core::Result<GenerationRequest> {
    let steps = u32::try_from(req.steps).map_err(|_| {
        candle_gen::gen_core::Error::Unsupported("FLUX.1 IP step count exceeds u32".into())
    })?;
    Ok(GenerationRequest {
        prompt: req.prompt.clone(),
        width: req.width,
        height: req.height,
        count: 1,
        steps: Some(steps),
        seed: Some(req.seed),
        guidance: variant.supports_guidance().then_some(req.guidance),
        sampler: req.sampler.clone().map(Into::into),
        scheduler: req.scheduler.clone().map(Into::into),
        scheduler_shift: req.scheduler_shift,
        conditioning: vec![Conditioning::Reference {
            image: reference.clone(),
            strength: Some(req.ip_adapter_scale),
        }],
        memory: Some(req.memory),
        preview: req.preview.clone(),
        features: candle_gen::gen_core::FeatureParams {
            pag: req.pag.clone(),
            nag: req.nag.clone(),
            ..Default::default()
        },
        cancel: req.cancel.clone(),
        ..Default::default()
    })
}

/// The load contract [`IpAdapterFlux::load`] / [`IpAdapterFlux::load_with_memory`] bind, so a caller
/// of those paths-only loaders can compile [`compile_ip_plan`] before loading.
pub fn ip_load_spec(paths: &IpAdapterFluxPaths) -> LoadSpec {
    let encoder = if paths.image_encoder.is_dir() {
        WeightsSource::Dir(paths.image_encoder.clone())
    } else {
        WeightsSource::File(paths.image_encoder.clone())
    };
    LoadSpec::new(WeightsSource::Dir(paths.flux_base.clone()))
        .with_ip_adapter(WeightsSource::File(paths.ip_adapter.clone()))
        .with_component("flux_ip_image_encoder", encoder)
        .with_adapters(paths.adapters.clone())
}

/// Freeze the XLabs reference, encoder, adapter, variant and native trajectory before load.
pub fn compile_ip_plan(
    paths: &IpAdapterFluxPaths,
    spec: &LoadSpec,
    req: &IpAdapterFluxRequest,
    reference: &Image,
) -> candle_gen::gen_core::Result<RenderPlan> {
    validate_ip_spec(paths, spec)?;
    let variant = detect_variant(&paths.flux_base)
        .map_err(|error| candle_gen::gen_core::Error::Unsupported(error.to_string()))?;
    let typed = typed_ip_request(req, reference, variant)?;
    let descriptor = ip_descriptor(variant);
    descriptor
        .capabilities
        .validate_request(descriptor.id, &typed)?;
    validate_request(req)
        .map_err(|error| candle_gen::gen_core::Error::Unsupported(error.to_string()))?;
    if req.cancel.is_cancelled() {
        return Err(candle_gen::gen_core::Error::Canceled);
    }
    crate::compile_conditioned_plan(variant, &descriptor, spec, &typed)
}

impl IpAdapterFlux {
    /// Load the FLUX backbone (text encoders + forked DiT + VAE) + the XLabs adapter + the CLIP ViT-L
    /// image encoder from a FLUX snapshot, the XLabs `ip_adapter.safetensors`, and a CLIP image encoder.
    pub fn load(paths: &IpAdapterFluxPaths) -> Result<Self> {
        Self::load_with_memory(paths, GenerationMemory::default())
    }

    pub fn load_with_memory(paths: &IpAdapterFluxPaths, memory: GenerationMemory) -> Result<Self> {
        Self::load_with_memory_spec(paths, memory, &ip_load_spec(paths))
    }

    pub fn load_with_memory_spec(
        paths: &IpAdapterFluxPaths,
        memory: GenerationMemory,
        spec: &LoadSpec,
    ) -> Result<Self> {
        Self::load_internal(paths, memory, None, None, spec)
    }

    pub fn load_with_memory_context_spec(
        paths: &IpAdapterFluxPaths,
        context: MemoryRunContext,
        spec: &LoadSpec,
    ) -> Result<Self> {
        validate_ip_spec(paths, spec)?;
        validate_ip_memory_context(&context)?;
        let variant = detect_variant(&paths.flux_base)?;
        let provider_id = variant.model_id();
        let contract = crate::memory_strategy::provider_contract(provider_id, spec)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let tier = crate::memory_strategy::resolved_numeric_tier(spec, provider_id)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        crate::memory_strategy::validate_context(&contract, &context, tier.quant)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let memory = contract
            .generation_memory(&context.selection)
            .unwrap_or_default();
        Self::load_internal(paths, memory, Some(contract), Some(context), spec)
    }

    fn load_internal(
        paths: &IpAdapterFluxPaths,
        memory: GenerationMemory,
        memory_contract: Option<MemoryProviderContract>,
        admitted_context: Option<MemoryRunContext>,
        spec: &LoadSpec,
    ) -> Result<Self> {
        validate_ip_spec(paths, spec)?;
        let device = candle_gen::default_device()?;
        let dtype = DTYPE;
        let root = paths.flux_base.clone();
        let variant = detect_variant(&root)?;

        // CLIP-L + T5-XXL text encoders (shared FLUX.1 backbone load, sc-9003).
        let backbone = FluxRefBackbone::load_with_memory(
            &root,
            variant,
            &device,
            dtype,
            memory,
            paths.adapters.clone(),
        )?;

        // The forked FLUX DiT (the IP seam) from the root BFL checkpoint — the genuine per-provider drift
        // (FluxDit, not the stock Flux), so the wrapper choice stays here over the shared mmap.
        // XLabs adapter weights (`ip_adapter.safetensors`).
        let ipa = Weights::from_file(&paths.ip_adapter, &device, dtype).map_err(|e| {
            CandleError::Msg(format!(
                "flux ip-adapter: load adapter {:?}: {e}",
                paths.ip_adapter
            ))
        })?;
        let adapter = FluxIpAdapter::from_weights(&ipa)?;
        if adapter.num_blocks() != 19 {
            return Err(CandleError::Msg(format!(
                "flux ip-adapter: adapter has {} double-block pairs but FLUX.1 has 19 double blocks",
                adapter.num_blocks(),
            )));
        }

        // CLIP ViT-L/14 image encoder (`vision_model.*` + `visual_projection.*`).
        let enc_path = resolve_image_encoder(&paths.image_encoder)?;
        let enc_w = Weights::from_file(&enc_path, &device, dtype).map_err(|e| {
            CandleError::Msg(format!(
                "flux ip-adapter: load CLIP image encoder {enc_path:?}: {e}"
            ))
        })?;
        let ip_encoder = FluxIpImageEncoder::from_weights(&enc_w)?;

        Ok(Self {
            variant,
            device,
            dtype,
            backbone,
            ip_encoder,
            adapter,
            loaded_spec: spec.clone(),
            memory,
            memory_contract,
            admitted_context,
        })
    }

    /// Reference-image T2I from a pre-load plan, completed with observations from this same attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &IpAdapterFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        self.render_with_execution_report_with_observer(req, reference, plan, None, on_progress)
    }

    pub(crate) fn render_with_execution_report_with_observer(
        &self,
        req: &IpAdapterFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        observer: Option<&mut dyn PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        if self.admitted_context.is_some() {
            return Err(candle_gen::gen_core::Error::Msg(
                "FLUX.1 IP admitted model requires a memory context".into(),
            ));
        }
        let (pag, nag) = resolve_ip_reports(self.variant, req, plan)?;
        self.complete_ip_image(
            &req.cancel,
            "flux/ip_provider/generate",
            nag,
            on_progress,
            |progress| {
                let image =
                    self.generate_planned_scoped(req, reference, plan, observer, progress)?;
                Ok((image, pag))
            },
        )
    }

    /// The admitted entry, completed with observations from this same attempt — including the
    /// work inside its Conditioning/Denoise/Decode scopes.
    pub fn generate_with_memory_context_with_execution_report(
        &self,
        context: &MemoryRunContext,
        req: &IpAdapterFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let (pag, nag) = resolve_ip_reports(self.variant, req, plan)?;
        self.complete_ip_image(
            &req.cancel,
            "flux/ip_provider/generate_with_memory_context",
            nag,
            on_progress,
            |progress| {
                let image = self.generate_with_memory_context_planned(
                    context, req, reference, plan, progress,
                )?;
                Ok((image, pag))
            },
        )
    }

    fn complete_ip_image(
        &self,
        cancel: &CancelFlag,
        route: &'static str,
        nag: Option<candle_gen::gen_core::NagExecutionReport>,
        on_progress: &mut dyn FnMut(Progress),
        run: impl FnOnce(
            &mut dyn FnMut(Progress),
        ) -> Result<(Image, Option<candle_gen::gen_core::PagExecutionReport>)>,
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct_report(
            &crate::descriptor_for(self.variant),
            cancel,
            || {
                candle_gen::execution::policy("direct_route", route.into());
                let (image, pag) =
                    run(&mut report_progress).map_err(candle_gen::gen_core::Error::from)?;
                let mut report = candle_gen::gen_core::GenerationReport::from_output(
                    candle_gen::gen_core::GenerationOutput::Images(vec![image]),
                );
                report.pag = pag;
                report.nag = nag;
                Ok(report)
            },
        )
    }

    /// Reference-image T2I from the trajectory [`compile_ip_plan`] froze before load: condition the
    /// FLUX generation on `reference`'s CLIP-ViT-L identity tokens at `req.ip_adapter_scale` (a single
    /// distilled forward per step — no true-CFG).
    pub fn generate_planned(
        &self,
        req: &IpAdapterFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if self.admitted_context.is_some() {
            return Err(CandleError::Msg(
                "FLUX.1 IP admitted model requires a memory context".into(),
            ));
        }
        self.generate_planned_scoped(req, reference, plan, None, on_progress)
    }

    pub fn generate_with_memory_context_planned(
        &self,
        context: &MemoryRunContext,
        req: &IpAdapterFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let admitted = self.admitted_context.as_ref().ok_or_else(|| {
            CandleError::Msg("FLUX.1 IP model has no admitted memory context".into())
        })?;
        let contract = self
            .memory_contract
            .as_ref()
            .ok_or_else(|| CandleError::Msg("FLUX.1 IP model lost its memory contract".into()))?;
        validate_ip_memory_context(context)?;
        if admitted != context
            || context.geometry
                != (MemoryGeometry {
                    width: req.width,
                    height: req.height,
                    batch: 1,
                    frames: 1,
                    reference_count: 1,
                })
            || req.memory != self.memory
        {
            return Err(CandleError::Msg(
                "FLUX.1 IP request changed after memory admission".into(),
            ));
        }
        contract
            .validate_selection(&context.selection)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let mut handle = crate::memory_strategy::prepare_admitted_execution(
            self.variant.model_id(),
            self.device.clone(),
            contract,
            context,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?
        .ok_or_else(|| CandleError::Msg("FLUX.1 IP admitted execution handle missing".into()))?;
        let result = {
            let mut observer = handle.execution.observer().with_decode_validator(
                crate::memory_strategy::decode_validator(self.variant.model_id()),
            );
            self.generate_planned_scoped(req, reference, plan, Some(&mut observer), on_progress)
        };
        let outcome = match &result {
            Ok(_) => MemoryRunOutcome::Complete,
            Err(CandleError::Canceled) => MemoryRunOutcome::Canceled,
            Err(error) => MemoryRunOutcome::Error {
                message: error.to_string(),
            },
        };
        let cleanup = handle
            .finish(outcome)
            .map_err(|error| CandleError::Msg(error.to_string()));
        match (result, cleanup) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(image), Ok(())) => Ok(image),
        }
    }

    fn generate_planned_scoped(
        &self,
        req: &IpAdapterFluxRequest,
        reference: &Image,
        plan: &RenderPlan,
        observer: Option<&mut dyn PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let typed = typed_ip_request(req, reference, self.variant)?;
        plan.check_request(&ip_descriptor(self.variant), &typed)?;
        plan.check_load(&RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let run = RenderRun::with_phase_observer(plan, &req.cancel, observer);
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        validate_request(req)?;
        resolve_ip_pag(self.variant, req).map_err(|e| CandleError::Msg(e.to_string()))?;
        let nag = resolve_ip_nag(self.variant, req)?;

        // Conditioning: text (T5 seq + CLIP pooled) and the reference image tokens (computed once).
        self.backbone
            .validate_native_vae_request(false, &req.cancel)?;
        let (t5_emb, clip_emb, negative_t5, tokens) = run.encode(|| {
            let (t5, clip) = self.backbone.encode_text_with_memory_and_progress(
                &req.prompt,
                &req.cancel,
                on_progress,
            )?;
            candle_gen::check_cancel(&req.cancel)?;
            // Active NAG: the raw T5 rows of the negative caption. Its pooled CLIP vector is unused;
            // global conditioning stays positive.
            let negative_t5 = nag
                .map(|config| {
                    self.backbone
                        .encode_text_with_memory_and_progress(
                            &config.negative_prompt,
                            &req.cancel,
                            on_progress,
                        )
                        .map(|(t5, _)| t5)
                })
                .transpose()?;
            candle_gen::check_cancel(&req.cancel)?;
            let embeds = self
                .ip_encoder
                .image_embeds(reference)?
                .to_dtype(self.dtype)?;
            candle_gen::check_cancel(&req.cancel)?;
            let tokens = self.adapter.tokens(&embeds)?;
            // Finish the queued encoder kernels inside Conditioning.
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )?;
            Ok::<_, CandleError>((t5, clip, negative_t5, tokens))
        })?;
        let injector = FluxIpInjector::new(&self.adapter, tokens, req.ip_adapter_scale as f64);
        let heavy = self.backbone.load_heavy(&req.cancel)?;

        // candle's get_noise geometry: latent is /8 of a multiple-of-16 request. sc-3673 parity:
        // deterministic, launch-portable CPU-seeded initial noise (shared FLUX.1 helper, sc-9003).
        let lat_h = (req.height as usize).div_ceil(16) * 2;
        let lat_w = (req.width as usize).div_ceil(16) * 2;
        self.variant.resolved_guidance(Some(req.guidance));
        let images = run.images_with_denoise_phases(
            on_progress,
            |seed| {
                flux1_load::seeded_noise(
                    seed,
                    LATENT_CHANNELS,
                    lat_h,
                    lat_w,
                    &self.device,
                    self.dtype,
                )
            },
            |seed, noise, on_progress| {
                run.begin_denoise_phase(0)?;
                let state = State::new(&t5_emb, &clip_emb, &noise)?;
                if state.img.dim(1)? != plan.packed_tokens() {
                    return Err(CandleError::Msg(
                        "FLUX.1 IP packed geometry changed after planning".into(),
                    ));
                }
                let preview = crate::preview::hook(&req.preview, req.width, req.height);
                self.denoise(
                    req,
                    &state,
                    nag.zip(negative_t5.as_ref()),
                    plan,
                    &run,
                    &injector,
                    heavy.as_ref(),
                    seed,
                    &preview,
                    &req.cancel,
                    on_progress,
                )
            },
            |_, latents, on_progress| {
                on_progress(Progress::Decoding);
                self.backbone.decode_with_memory(
                    heavy.as_ref(),
                    &latents,
                    req.height as usize,
                    req.width as usize,
                    None,
                    &req.cancel,
                )
            },
        )?;
        images
            .into_iter()
            .next()
            .ok_or_else(|| CandleError::Msg("FLUX.1 IP plan produced no image".into()))
    }

    /// The flow-match denoise with the XLabs IP injector, routed through the unified curated
    /// sampler/scheduler driver (epic 7114 P4, sc-7123) — the IP twin of the txt2img
    /// [`crate::pipeline`] `denoise`. The `scheduler` axis re-strides FLUX's native `get_schedule(..)`
    /// over the time-shift `mu`; the `sampler` axis picks the integrator. The forked
    /// [`crate::FluxDit::forward`] (`Some(injector)`) replaces the stock FLUX forward, and the XLabs IP residual
    /// injection stays INSIDE the `predict` closure so a multi-eval solver re-runs the whole step. The
    /// DEFAULT (`euler` over the native schedule) is the N1 no-op for the legacy inline flow-match Euler
    /// loop `img += pred·(σ_{i+1} − σ_i)`. FLUX feeds the raw timestep (`Sigma` convention: `t == σ`);
    /// guidance is a per-batch tensor only embedded by the dev DiT. The provider request carries no
    /// sampler/scheduler knob (the worker drives this stream directly), so it defaults to the native
    /// flow-match Euler path. Cancellation + progress are owned by the driver.
    #[allow(clippy::too_many_arguments)]
    fn denoise(
        &self,
        req: &IpAdapterFluxRequest,
        state: &State,
        nag: Option<(&candle_gen::gen_core::NagConfig, &Tensor)>,
        render_plan: &RenderPlan,
        run: &RenderRun<'_, '_>,
        injector: &FluxIpInjector,
        heavy: Option<&FluxRefHeavy>,
        seed: u64,
        preview: &PreviewHook<'_>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Tensor> {
        candle_gen::check_cancel(cancel)?;
        let pag = resolve_ip_pag(self.variant, req).map_err(|e| CandleError::Msg(e.to_string()))?;
        candle_gen::execution::policy(
            "flux.pag",
            serde_json::to_value(&pag).unwrap_or(serde_json::Value::Null),
        );
        let canonical_solver =
            candle_gen::gen_core::sampling::canonical_solver_or_euler(Some(render_plan.sampler()));
        let total_steps = render_plan.denoise_sigmas().len().saturating_sub(1);
        let mut eval_idx = 0usize;
        let b_sz = state.img.dim(0)?;
        let guidance_t = Tensor::full(render_plan.guidance(), b_sz, &self.device)?;
        let nag = nag
            .map(|(config, negative)| {
                self.backbone
                    .bind_nag(heavy, &state.img_ids, &state.txt_ids, negative, config)
            })
            .transpose()?;
        let prepared = self
            .backbone
            .prepare_conditioning(
                heavy,
                &state.img,
                &state.img_ids,
                &state.txt,
                &state.txt_ids,
            )?
            .with_nag(nag);
        candle_gen::run_flow_sampler_spans(
            Some(render_plan.sampler()),
            TimestepConvention::Sigma,
            render_plan.denoise_sigmas(),
            &render_plan.denoise_spans(),
            Some(run),
            true,
            state.img.clone(),
            seed,
            cancel,
            on_progress,
            Some(preview),
            |img, t| -> Result<Tensor> {
                // The forked DiT forward returns a `candle_core::Result`; `?` bridges it into the
                // driver's `CandleError`. The XLabs IP residual injection lives inside this closure.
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
                let t_vec = Tensor::full(t, b_sz, &self.device)?;
                let pos = self.backbone.forward_ip_prepared_with_memory_pag(
                    heavy,
                    img,
                    &state.img_ids,
                    &state.txt,
                    &state.txt_ids,
                    &t_vec,
                    &state.vec,
                    Some(&guidance_t),
                    injector,
                    &prepared,
                    cancel,
                    None,
                )?;
                if step_pag > 0.0 {
                    let layers = pag
                        .as_ref()
                        .map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
                    let pert = self.backbone.forward_ip_prepared_with_memory_pag(
                        heavy,
                        img,
                        &state.img_ids,
                        &state.txt,
                        &state.txt_ids,
                        &t_vec,
                        &state.vec,
                        Some(&guidance_t),
                        injector,
                        &prepared,
                        cancel,
                        Some(layers),
                    )?;
                    crate::apply_pag_blend(&pos, &pert, step_pag)
                } else {
                    Ok(pos)
                }
            },
        )
    }
}

/// The guidance features of an IP request, as the route's typed request carries them.
fn guidance_request(variant: Variant, req: &IpAdapterFluxRequest) -> GenerationRequest {
    let mut typed = GenerationRequest {
        guidance: variant.supports_guidance().then_some(req.guidance),
        ..Default::default()
    };
    typed.features.pag = req.pag.clone();
    typed.features.nag = req.nag.clone();
    typed
}

fn resolve_ip_pag(
    variant: Variant,
    req: &IpAdapterFluxRequest,
) -> candle_gen::gen_core::Result<Option<candle_gen::gen_core::PagResolved>> {
    let descriptor = ip_descriptor(variant);
    let mut pag_req = GenerationRequest::default();
    pag_req.features.pag = req.pag.clone();
    descriptor.capabilities.resolve_pag(descriptor.id, &pag_req)
}

/// Active NAG of an IP request, refused with active PAG like on the base route.
fn resolve_ip_nag(
    variant: Variant,
    req: &IpAdapterFluxRequest,
) -> candle_gen::gen_core::Result<Option<&candle_gen::gen_core::NagConfig>> {
    ip_descriptor(variant)
        .capabilities
        .resolve_nag(&guidance_request(variant, req))?;
    Ok(req.nag.as_ref().filter(|nag| nag.is_active()))
}

fn resolve_ip_reports(
    variant: Variant,
    req: &IpAdapterFluxRequest,
    plan: &RenderPlan,
) -> candle_gen::gen_core::Result<(
    Option<candle_gen::gen_core::PagExecutionReport>,
    Option<candle_gen::gen_core::NagExecutionReport>,
)> {
    let total_steps = u32::try_from(plan.denoise_sigmas().len().saturating_sub(1))
        .map_err(|_| candle_gen::gen_core::Error::Unsupported("step count overflow".into()))?;
    let pag = resolve_ip_pag(variant, req)?.map(|pag| pag.execution_report(total_steps));
    let nag = ip_descriptor(variant)
        .capabilities
        .resolve_nag(&guidance_request(variant, req))?
        .map(|nag| nag.execution_report(total_steps));
    Ok((pag, nag))
}

/// Validate the seed-independent request knobs before any tensor work. The empty-prompt guard
/// (sc-9171, the sc-8646 bug class) mirrors the flux1 **control** provider
/// ([`crate::control_provider`]) and the registered flux1 txt2img `validate`. flux1-IP conditions on
/// **T5 + CLIP** (`encode_text`): an empty prompt reaches the T5 encoder as an all-pad sequence and
/// CLIP as bare BOS/EOS, i.e. degenerate identity-free conditioning rather than the intended
/// text-plus-reference blend. Rejecting it up front turns a silent quality collapse (or, on the CLIP
/// side, the deeper `"empty CLIP tokenization"` error in `encode_text`) into a clean, actionable
/// validation error. The provider is a single distilled forward (no true-CFG), so there is no
/// negative/uncond prompt — the exposure is solely the positive prompt.
fn validate_request(req: &IpAdapterFluxRequest) -> Result<()> {
    if req.prompt.trim().is_empty() {
        return Err(CandleError::Msg(
            "flux ip-adapter: prompt is required".into(),
        ));
    }
    // Bring this lane up to parity with its three siblings (flux1 txt2img/control/edit): a
    // multiple-of-16 size floor and a `steps == 0` reject. Without them `get_schedule(0, …)` builds an
    // empty flow-match trajectory (zero sampler steps ⇒ pure seeded noise decoded and returned as
    // success), burning GPU time for garbage rather than the fast typed error the siblings give
    // (sc-9016/F-032 established the guard; sc-11182/F-102 sweeps it here).
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(CandleError::Msg(format!(
            "flux ip-adapter: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if req.steps == 0 {
        return Err(CandleError::Msg(
            "flux ip-adapter: steps must be >= 1 (an explicit 0 renders undenoised noise)".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ip_plan_binds_reference_and_encoder_before_loading_weights() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join(Variant::Dev.transformer_file()),
            b"header only",
        )
        .unwrap();
        let paths = IpAdapterFluxPaths {
            flux_base: root.path().to_path_buf(),
            ip_adapter: "/missing/ip.safetensors".into(),
            image_encoder: "/missing/clip".into(),
            adapters: Vec::new(),
        };
        let spec = LoadSpec::new(WeightsSource::Dir(paths.flux_base.clone()))
            .with_ip_adapter(WeightsSource::File(paths.ip_adapter.clone()))
            .with_component(
                "flux_ip_image_encoder",
                WeightsSource::Dir(paths.image_encoder.clone()),
            );
        let req = IpAdapterFluxRequest {
            prompt: "a portrait".into(),
            width: 512,
            height: 512,
            steps: 4,
            seed: 13,
            ..Default::default()
        };
        let mut reference = Image {
            width: 16,
            height: 16,
            pixels: vec![3; 16 * 16 * 3],
        };
        let plan = compile_ip_plan(&paths, &spec, &req, &reference).unwrap();
        assert_eq!(plan.base_seed(), 13);
        let large = IpAdapterFluxRequest {
            width: 2304,
            height: 1024,
            ..req.clone()
        };
        compile_ip_plan(&paths, &spec, &large, &reference).unwrap();
        for variant in [Variant::Dev, Variant::Schnell] {
            let descriptor = ip_descriptor(variant);
            assert_eq!(descriptor.capabilities.min_size, SIZE_MULTIPLE);
            assert_eq!(descriptor.capabilities.max_size, u32::MAX);
            assert_eq!(
                descriptor.capabilities.size_floor,
                candle_gen::gen_core::SizeFloor::RangeCheckedOnGridArea {
                    multiple: SIZE_MULTIPLE,
                    max_cells: u32::MAX
                }
            );
        }
        for name in ["flow_match", "flow_match_euler"] {
            let mut alias = req.clone();
            alias.sampler = Some(name.into());
            assert_eq!(
                compile_ip_plan(&paths, &spec, &alias, &reference)
                    .unwrap()
                    .sampler(),
                name
            );
        }
        for name in ["native", "flow_match", "flow_match_euler"] {
            let mut alias = req.clone();
            alias.scheduler = Some(name.into());
            assert_eq!(
                compile_ip_plan(&paths, &spec, &alias, &reference)
                    .unwrap()
                    .denoise_sigmas(),
                plan.denoise_sigmas()
            );
        }
        for (sampler, scheduler) in [(Some("unknown"), None), (None, Some("unknown"))] {
            let mut invalid = req.clone();
            invalid.sampler = sampler.map(str::to_owned);
            invalid.scheduler = scheduler.map(str::to_owned);
            assert!(compile_ip_plan(&paths, &spec, &invalid, &reference).is_err());
        }
        crate::memory_strategy::assert_conditioned_plan_trace(&plan, &req.cancel);
        reference.pixels[0] ^= 1;
        assert!(plan
            .check_request(
                &ip_descriptor(Variant::Dev),
                &typed_ip_request(&req, &reference, Variant::Dev).unwrap()
            )
            .is_err());
        let mut changed = spec.clone();
        changed.components.insert(
            "flux_ip_image_encoder".into(),
            WeightsSource::Dir("/other/clip".into()),
        );
        assert!(plan
            .check_load(&RenderLoadBinding::from_spec(&changed))
            .is_err());
        let mut missing_overlay = spec.clone();
        missing_overlay.ip_adapter = None;
        assert!(compile_ip_plan(&paths, &missing_overlay, &req, &reference).is_err());
        let mut invalid = req.clone();
        invalid.steps = 0;
        assert!(compile_ip_plan(&paths, &spec, &invalid, &reference).is_err());
        invalid.steps = req.steps;
        invalid.width = 513;
        assert!(compile_ip_plan(&paths, &spec, &invalid, &reference).is_err());
    }

    /// The empty-prompt guard (sc-9171, the sc-8646 bug class): an empty or whitespace-only prompt is
    /// a clean validation error — never a degenerate all-pad T5 / bare CLIP encode — while a real
    /// prompt passes. flux1-IP conditions on T5+CLIP, so this is a genuinely degenerate site (unlike
    /// the CLIP-fixed-pad SDXL edit/IP or ChatGLM-framed Kolors-IP siblings audited in sc-9171).
    #[test]
    fn validate_request_rejects_empty_prompt() {
        let empty = IpAdapterFluxRequest::default();
        assert!(empty.prompt.is_empty());
        let err = validate_request(&empty).unwrap_err();
        assert!(err.to_string().contains("prompt is required"), "{err}");

        let whitespace = IpAdapterFluxRequest {
            prompt: " \t\n".into(),
            ..Default::default()
        };
        let err = validate_request(&whitespace).unwrap_err();
        assert!(err.to_string().contains("prompt is required"), "{err}");

        let ok = IpAdapterFluxRequest {
            prompt: "a portrait".into(),
            ..Default::default()
        };
        assert!(validate_request(&ok).is_ok());
    }

    /// Parity with the three flux1 siblings (sc-11182, F-102): `steps == 0` and a non-multiple-of-16
    /// size are fast typed errors (never a decoded pure-noise "success"); the defaults pass.
    #[test]
    fn validate_request_floors_steps_and_size() {
        let base = IpAdapterFluxRequest {
            prompt: "a portrait".into(),
            ..Default::default()
        };

        let zero_steps = IpAdapterFluxRequest {
            steps: 0,
            ..base.clone()
        };
        let err = validate_request(&zero_steps).unwrap_err();
        assert!(err.to_string().contains("steps must be >= 1"), "{err}");

        let bad_size = IpAdapterFluxRequest {
            width: 1000, // not a multiple of 16
            ..base.clone()
        };
        let err = validate_request(&bad_size).unwrap_err();
        assert!(err.to_string().contains("multiples of 16"), "{err}");

        assert!(validate_request(&base).is_ok());
    }

    /// The request defaults match the FLUX dev IP-Adapter knobs (1024², 25 steps, guidance 3.5, ip 0.7).
    #[test]
    fn request_defaults() {
        let r = IpAdapterFluxRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, 25);
        assert_eq!(r.guidance, 3.5);
        assert_eq!(r.ip_adapter_scale, DEFAULT_IP_SCALE);
        assert_eq!(r.pag, None);
        assert!(!r.cancel.is_cancelled());
    }

    #[test]
    fn ip_pag_resolution_and_validation_match_flux1_variants() {
        let req = IpAdapterFluxRequest {
            prompt: "a portrait".into(),
            steps: 4,
            pag: Some(candle_gen::gen_core::PagConfig {
                scale: 1.2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let dev = resolve_ip_pag(Variant::Dev, &req)
            .unwrap()
            .expect("dev pag")
            .execution_report(4);
        assert_eq!(
            (dev.layers, dev.active_steps, dev.total_steps),
            (vec![28], 4, 4)
        );

        let schnell = resolve_ip_pag(Variant::Schnell, &req)
            .unwrap()
            .expect("schnell pag")
            .execution_report(4);
        assert_eq!(
            (schnell.layers, schnell.active_steps, schnell.total_steps),
            (vec![28], 3, 4)
        );

        let bad = IpAdapterFluxRequest {
            pag: Some(candle_gen::gen_core::PagConfig {
                scale: 1.2,
                layers: Some(vec![57]),
                ..Default::default()
            }),
            ..req
        };
        assert!(resolve_ip_pag(Variant::Dev, &bad).is_err());
    }

    /// `resolve_image_encoder`: a directory resolves `model.safetensors`; a missing dir errors loudly;
    /// a direct file is used as-is.
    #[test]
    fn image_encoder_resolution() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        assert!(resolve_image_encoder(&dir).is_err());
        let f = dir.join("model.safetensors");
        std::fs::write(&f, b"x").unwrap();
        assert_eq!(resolve_image_encoder(&dir).unwrap(), f);
        assert_eq!(resolve_image_encoder(&f).unwrap(), f);
    }

    /// `detect_variant` keys off the DiT checkpoint filename and errors when neither is present.
    #[test]
    fn variant_detection() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        assert!(detect_variant(&dir).is_err());
        std::fs::write(dir.join(Variant::Schnell.transformer_file()), b"x").unwrap();
        assert_eq!(detect_variant(&dir).unwrap(), Variant::Schnell);
        std::fs::write(dir.join(Variant::Dev.transformer_file()), b"x").unwrap();
        assert_eq!(detect_variant(&dir).unwrap(), Variant::Dev); // dev preferred if both

        // Clear the checkpoint files so the next leg exercises the transformer/config.json
        // route rather than re-reading the filenames above. A reset, not cleanup.
        std::fs::remove_file(dir.join(Variant::Schnell.transformer_file())).unwrap();
        std::fs::remove_file(dir.join(Variant::Dev.transformer_file())).unwrap();
        std::fs::create_dir_all(dir.join("transformer")).unwrap();
        std::fs::write(
            dir.join("transformer/config.json"),
            br#"{"guidance_embeds":false}"#,
        )
        .unwrap();
        assert_eq!(detect_variant(&dir).unwrap(), Variant::Schnell);
        std::fs::write(
            dir.join("transformer/config.json"),
            br#"{"guidance_embeds":true}"#,
        )
        .unwrap();
        assert_eq!(detect_variant(&dir).unwrap(), Variant::Dev);
    }

    #[test]
    fn load_ip_variant_contract_validates_canonical_fallback_and_rejects_bad_specs() {
        let tmp = tempfile::tempdir().unwrap();
        let flux_base = tmp.path().join("flux-dev");
        let ip_adapter = tmp.path().join("ip_adapter.safetensors");
        let custom_encoder = tmp.path().join("clip-vit-l");
        let fallback_encoder = flux_base.join("image_encoder");
        std::fs::create_dir_all(&fallback_encoder).unwrap();
        std::fs::create_dir_all(&custom_encoder).unwrap();
        std::fs::write(&ip_adapter, b"x").unwrap();

        for variant in [Variant::Dev, Variant::Schnell] {
            // Canonical ip_load_spec passes load_ip_variant contract and validate_ip_spec.
            let expected_paths = IpAdapterFluxPaths {
                flux_base: flux_base.clone(),
                ip_adapter: ip_adapter.clone(),
                image_encoder: custom_encoder.clone(),
                adapters: Vec::new(),
            };
            let canonical_input = ip_load_spec(&expected_paths);
            let (paths, canonical_spec) =
                resolve_ip_load_contract(variant, &canonical_input).expect("canonical spec");
            assert_eq!(paths.flux_base, flux_base);
            assert_eq!(paths.ip_adapter, ip_adapter);
            assert_eq!(paths.image_encoder, custom_encoder);
            assert!(validate_ip_spec(&paths, &canonical_spec).is_ok());

            // Omitting flux_ip_image_encoder normalizes to flux_base/image_encoder and passes validate_ip_spec.
            let fallback_input = LoadSpec::new(WeightsSource::Dir(flux_base.clone()))
                .with_ip_adapter(WeightsSource::File(ip_adapter.clone()));
            let (fb_paths, fb_spec) =
                resolve_ip_load_contract(variant, &fallback_input).expect("fallback spec");
            assert_eq!(fb_paths.image_encoder, fallback_encoder);
            assert_eq!(
                fb_spec.components.get("flux_ip_image_encoder"),
                Some(&WeightsSource::Dir(fallback_encoder.clone()))
            );
            assert!(validate_ip_spec(&fb_paths, &fb_spec).is_ok());

            // Legacy wrong component name ("image_encoder") and unknown components are rejected.
            let wrong_key = LoadSpec::new(WeightsSource::Dir(flux_base.clone()))
                .with_ip_adapter(WeightsSource::File(ip_adapter.clone()))
                .with_component("image_encoder", WeightsSource::Dir(custom_encoder.clone()));
            assert!(resolve_ip_load_contract(variant, &wrong_key).is_err());

            // Directory ip_adapter source fails closed before load.
            let dir_ip = LoadSpec::new(WeightsSource::Dir(flux_base.clone()))
                .with_ip_adapter(WeightsSource::Dir(tmp.path().to_path_buf()));
            let err = resolve_ip_load_contract(variant, &dir_ip)
                .err()
                .expect("directory ip_adapter must fail");
            assert!(
                matches!(err, candle_gen::gen_core::Error::Unsupported(_)),
                "expected Unsupported for WeightsSource::Dir ip_adapter, got {err:?}"
            );
        }
    }
}
