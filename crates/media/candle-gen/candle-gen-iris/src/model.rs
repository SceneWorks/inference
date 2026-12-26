//! `Iris3b` — the Iris-3B text-to-image [`Generator`] on Candle: descriptor, load, request
//! validation and the staged generate (text encoder → backbone), registered as [`MODEL_ID`]. The
//! request/load surface is the MLX twin's, field for field (both read `gen_core_iris`).

use std::path::Path;
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device};
use candle_gen::gen_core::{
    self, default_seed, AdapterApplyReport, AdapterSpec, GenerationOutput, GenerationReport,
    GenerationRequest, GenerationWarning, Generator, LoadSpec, Modality, ModelDescriptor,
    Precision, Progress, Quant, SizeFloor,
};
use candle_gen::residency::Residency;
use candle_gen::{CandleError as Error, Result};
use gen_core_iris::{
    validate_generation_request, GenerationParams, GenerationResources, IrisConfig, IrisTask,
    BACKBONE_WEIGHTS_FILE, FAMILY, GENERATION_MODEL_ID, SAMPLERS, TEXT_ENCODER_COMPONENT,
};

use crate::dit::IrisDiT;
use crate::nn::{safetensors_shapes, BackboneQuant, Checkpoint};
use crate::pipeline::{denoise, encode, noise_batch, to_device, to_images, Conditioning};
use crate::text_encoder::IrisTextEncoder;

/// Registry id (the SceneWorks worker's `payload.model`).
pub const MODEL_ID: &str = GENERATION_MODEL_ID;
/// Output sides must be multiples of the patch size (load refuses a patch that does not divide it).
pub const SIZE_MULTIPLE: u32 = gen_core_iris::SIZE_MULTIPLE;
/// Smallest side: one patch.
pub const MIN_SIZE: u32 = 16;
/// Largest side served (the release renders ~1 MP; 2048² is the pixel-space attention ceiling
/// this route admits — the same bound as the MLX twin).
pub const MAX_SIZE: u32 = 2048;
/// Images per request.
pub const MAX_COUNT: u32 = 8;

/// Primary typed route declaration for Candle Iris-3B generation (`SW-6979`, `REG-1`).
pub(crate) fn route_generation() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: FAMILY,
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3_vl", None)],
                encoder_contract: None,
                max_prompt_tokens: None,
                supports_caption_overflow_policy: true,
                supports_prompt_enhancement: false,
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                // CFG against the negative prompt run through the same template (default "").
                supports_negative_prompt: true,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                // The FlowDPM-Solver++ in its two upstream orders: `dpmpp_2m` (order 2, the
                // default) and `euler` (order 1).
                samplers: SAMPLERS.to_vec(),
                schedulers: Vec::new(),
                guidance_methods: vec![],
                // `guidance` is upstream's `cfg_scale` (default 3.0; 1.0 = CFG off).
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: true,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            // NAG (SW-7519) over the trunk attention, with guidance at 1.0.
            denoiser: gen_core::ModelBinding::family_driver(
                gen_core::FamilyDriverSpec::new(crate::solver::flow_dpm_driver_support(false))
                    .with_nag(gen_core_iris::nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: None,
                // Pixel space: there is no latent and no VAE.
                output_latent_space: None,
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: None,
                supports_diffusion_decoder: false,
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            // LoRA / LoKr (and LyCORIS-layout LoHa) as forward-time residuals on the projections.
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "iris-candle",
                "transformer",
                gen_core::adapter_routing::families::iris_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["iris_dit"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                // sc-26266: q8 / q4, quantized at load from the dense release (GGML Q8_0 / Q4_0).
                supported_quants: &[Quant::Q8, Quant::Q4],
                component_precision_floors: &[],
                // The Qwen3-VL text encoder is a load-time component
                // (`components["text_encoder"]`); `load` refuses without it.
                required_components: &[TEXT_ENCODER_COMPONENT],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::iris_generation_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                // Pixel space: every step's predicted clean image is the preview, decoded exactly.
                preview: gen_core::PreviewSupport::PixelSpace,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            memory_contract: Some(crate::memory_strategy::generation_memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: MIN_SIZE,
            max_size: MAX_SIZE,
            size_floor: SizeFloor::RangeCheckedOnGrid {
                multiple: SIZE_MULTIPLE,
            },
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: MAX_COUNT,
            supports_prompt_batch: true,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(gen_core_iris::DEFAULT_STEPS),
            guidance: Some(gen_core_iris::DEFAULT_CFG_SCALE),
            sampler: Some(SAMPLERS[0]),
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_snapshot_architecture(crate::memory_strategy::snapshot_architecture_facts)
            .with_memory_load_validation(|_, spec| Ok(refuse_unsupported_spec(spec)?))
            .with_memory_runtime_facts(crate::memory_strategy::generation_runtime_facts)
            .with_memory_registration(crate::memory_strategy::MEMORY_REGISTRATION)
            .with_memory_execution_registration(
                crate::memory_strategy::memory_execution_registration(),
            ),
    }
}

/// Identity + capabilities, constructible without weights, computed from `route_generation`.
pub fn descriptor() -> ModelDescriptor {
    route_generation().compute_descriptor()
}

/// The backbone half of the generation task.
pub struct Heavy {
    pub dit: IrisDiT,
}

/// A loaded Iris-3B generator.
pub struct Iris3b {
    descriptor: ModelDescriptor,
    config: IrisConfig,
    device: Device,
    residency: Residency<IrisTextEncoder, Heavy>,
    /// One report per installed adapter file, from the most recent backbone load.
    adapter_reports: Arc<Mutex<Vec<AdapterApplyReport>>>,
    /// The spec this generator was loaded from — the load identity the memory-strategy seam checks
    /// a request selection against.
    spec: LoadSpec,
    /// The loaded memory contract ([`crate::memory_strategy::generation_contract`] over the
    /// resources on disk), published through [`Generator::memory_strategy_contract`].
    memory_strategy: gen_core::MemoryProviderContract,
}

/// The compute dtype a load spec selects: the release's bf16 autocast by default, upstream's FP32
/// CPU path on an explicit `Precision::Fp32`.
pub fn compute_dtype(spec: &LoadSpec) -> DType {
    match spec.precision {
        Precision::Bf16 => DType::BF16,
        Precision::Fp32 => DType::F32,
    }
}

/// Load the backbone from its directory (`config.yaml` already parsed) onto `device`. Tensors are
/// read from the mmap one at a time and cast to the compute dtype as they are consumed, so the load
/// peak is the compute-dtype model plus a single FP32 tensor.
pub fn load_backbone(
    dir: &Path,
    config: &IrisConfig,
    compute: DType,
    device: &Device,
) -> Result<IrisDiT> {
    Ok(load_backbone_with_adapters(
        dir,
        config,
        compute,
        device,
        &[],
        IrisTask::Generation,
        MODEL_ID,
    )?
    .0)
}

/// [`load_backbone`] with `adapters` installed (in order) as forward-time residuals on its
/// projections for `task` on `base_model` (see [`crate::adapters`]); returns one report per adapter
/// file.
pub fn load_backbone_with_adapters(
    dir: &Path,
    config: &IrisConfig,
    compute: DType,
    device: &Device,
    adapters: &[AdapterSpec],
    task: IrisTask,
    base_model: &str,
) -> Result<(IrisDiT, Vec<AdapterApplyReport>)> {
    load_backbone_quantized(
        dir, config, compute, device, adapters, task, base_model, None,
    )
}

/// [`load_backbone_with_adapters`] at a quantization tier (sc-26266): `quant` packs every
/// projection [`crate::nn::ProjectionLayout::of`] selects to GGML Q8_0 / Q4_0 at load, straight
/// from the checkpoint's stored values; `None` is the dense tier. Adapters stay forward-time
/// residuals over the packed base; an adapted load packs the same projections as a plain one
/// ([`BackboneQuant::for_load`]).
/// Load the Iris backbone in block-streamed mode via [`candle_gen::block_stack::CandleBlockStack`] (`SW-7439` / OPT-12).
pub fn load_backbone_streamed(
    dir: &Path,
    config: &IrisConfig,
    compute: DType,
    device: &Device,
    quant: Option<Quant>,
    window_size: usize,
) -> Result<IrisDiT> {
    let quant = BackboneQuant::for_load(quant)?;
    let path = dir.join(BACKBONE_WEIGHTS_FILE);
    IrisDiT::from_checkpoint_streamed(
        &path,
        "",
        &config.model,
        compute,
        device,
        config.model.in_channels,
        quant,
        window_size,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn load_backbone_quantized(
    dir: &Path,
    config: &IrisConfig,
    compute: DType,
    device: &Device,
    adapters: &[AdapterSpec],
    task: IrisTask,
    base_model: &str,
    quant: Option<Quant>,
) -> Result<(IrisDiT, Vec<AdapterApplyReport>)> {
    let quant = BackboneQuant::for_load(quant)?;
    let path = dir.join(BACKBONE_WEIGHTS_FILE);
    let checkpoint = Checkpoint::open(&path, device)
        .map_err(|e| Error::Msg(format!("iris: loading {}: {e}", path.display())))?;
    let (checkpoint, reports) = if adapters.is_empty() {
        (checkpoint, Vec::new())
    } else {
        let merged = crate::adapters::merge_adapters(
            &safetensors_shapes(&path)?,
            adapters,
            task,
            base_model,
        )?;
        (checkpoint.with_residuals(merged.residuals)?, merged.reports)
    };
    let dit =
        IrisDiT::from_checkpoint_quantized(&checkpoint, &config.model, compute, device, quant)?;
    Ok((dit, reports))
}

pub(crate) fn refuse_unsupported_spec(spec: &LoadSpec) -> Result<()> {
    crate::memory_strategy::refuse_unloadable_quant(MODEL_ID, spec)?;
    let refusals: [(&str, bool); 6] = [
        ("text_encoder", spec.text_encoder.is_some()),
        ("control", spec.control.is_some()),
        ("extra_controls", !spec.extra_controls.is_empty()),
        ("ip_adapter", spec.ip_adapter.is_some()),
        ("pid", spec.pid.is_some()),
        ("identity", spec.identity.is_some()),
    ];
    for (field, set) in refusals {
        if set {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: LoadSpec::{field} is not supported by the Iris-3B generation route \
                 (the text encoder is the '{TEXT_ENCODER_COMPONENT}' component)"
            )));
        }
    }
    Ok(())
}

/// Construct the generator from its task resources: `spec.weights` = the backbone directory
/// (`config.yaml` + `model.safetensors`), `spec.components["text_encoder"]` = the
/// `Qwen/Qwen3-VL-4B-Instruct` snapshot. `Resident` (default) loads both now; `Sequential` loads
/// the encoder, encodes, drops it, then loads the backbone, per request. Both run on the build's
/// device ([`candle_gen::default_device`]: `cuda:0` on a CUDA build).
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(load_inner(spec)?))
}

fn load_inner(spec: &LoadSpec) -> Result<Iris3b> {
    refuse_unsupported_spec(spec)?;
    let resources = GenerationResources::from_spec(spec, MODEL_ID)?;
    let config = IrisConfig::from_dir(&resources.backbone_dir)?;
    config.validate_supported()?;
    let compute = compute_dtype(spec);
    // The loaded contract is priced from tensor headers BEFORE any weight is read, so a spec the
    // registration refuses is the same refusal through `load`. It is also the load-time admission
    // on every offload policy: `Sequential` defers both components to the first render, so without
    // this a missing text-encoder shard, an adapter the loader would refuse, or a deferred
    // materialization shape no Iris loader has would pass `load` and fail mid-generate.
    let memory_strategy = crate::memory_strategy::generation_contract(spec)?;
    let device = candle_gen::default_device()?;
    let te_dir = resources.text_encoder_dir.clone();
    let te_cfg = config.text_encoder.clone();
    let te_device = device.clone();
    let bb_dir = resources.backbone_dir.clone();
    let bb_cfg = config.clone();
    let bb_device = device.clone();
    let adapters = spec.adapters.clone();
    // One tier for the whole pipeline: the text tower and the backbone load at the same width.
    let quant = spec.quantize;
    let adapter_reports = Arc::new(Mutex::new(Vec::new()));
    let reports_sink = Arc::clone(&adapter_reports);
    let stream_by_default =
        spec.load_shape == gen_core::LoadShape::DeferredMaterialization && adapters.is_empty();
    let residency = Residency::from_policy(
        spec.offload_policy,
        move || IrisTextEncoder::load_quantized(&te_dir, &te_cfg, &te_device, quant),
        move |_use_pid| {
            if stream_by_default {
                let dit = load_backbone_streamed(
                    &bb_dir,
                    &bb_cfg,
                    compute,
                    &bb_device,
                    quant,
                    crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW,
                )?;
                return Ok(Heavy { dit });
            }
            let (dit, reports) = load_backbone_quantized(
                &bb_dir,
                &bb_cfg,
                compute,
                &bb_device,
                &adapters,
                IrisTask::Generation,
                MODEL_ID,
                quant,
            )?;
            if let Ok(mut sink) = reports_sink.lock() {
                *sink = reports;
            }
            Ok(Heavy { dit })
        },
    )?;
    Ok(Iris3b {
        descriptor: descriptor(),
        config,
        device,
        residency,
        adapter_reports,
        spec: spec.clone(),
        memory_strategy,
    })
}

/// Whether one request runs staged (text encoder loaded, encoded and dropped before the backbone
/// loads): the request's admitted `GenerationMemory::stage_residency`, written by the
/// memory-strategy scope, OR a `Sequential` load policy. A request can stage a warm-loaded
/// generator, never un-stage a sequential one.
pub(crate) fn stage_residency_for(spec: &LoadSpec, req: &GenerationRequest) -> bool {
    req.memory.is_some_and(|memory| memory.stage_residency)
        || spec.offload_policy == gen_core::OffloadPolicy::Sequential
}

/// The attention score budget a request selected (`GenerationMemory::chunk_attention` with its
/// admitted `attention_chunk_size`), or `None` for the unbounded forward.
pub(crate) fn attention_budget_for(req: &GenerationRequest) -> Option<usize> {
    req.memory
        .filter(|memory| memory.chunk_attention)
        .map(|memory| {
            memory
                .attention_chunk_size
                .unwrap_or(crate::memory_strategy::ATTENTION_CHUNK_SIZE) as usize
        })
}

/// Observe the loaded Qwen3-VL tower at the encoding operation. Its compute dtype can differ from
/// the DiT's, especially on CPU, and both facts belong to the same completed render attempt.
fn observe_text_encode<T>(
    device: &Device,
    dtype: DType,
    body: impl FnOnce() -> Result<T>,
) -> Result<T> {
    candle_gen::execution::runtime(device, dtype);
    body()
}

impl Iris3b {
    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationReport> {
        self.validate_impl(req)?;
        let params = GenerationParams::resolve(req, default_seed(), &self.config)?;
        let rows = params.prompts.len() as u32;
        let total = (params.steps as u32) * req.count;
        let flow = self.config.flow.clone();
        let device = self.device.clone();
        let attention_budget = attention_budget_for(req);
        candle_gen::execution::policy(
            "iris/model/attention_budget",
            format!("{attention_budget:?}").into(),
        );
        let stage_residency = stage_residency_for(&self.spec, req);
        let driver = self.residency.stage_driver(
            None,
            crate::memory_strategy::iris_component_lifetimes(),
            stage_residency,
            false,
        )?;
        let sync_device = self.device.clone();
        let (images, warnings) = driver.run_two_phase(
            &req.cancel,
            false,
            on_progress,
            |te: &IrisTextEncoder| -> Result<Conditioning> {
                observe_text_encode(te.device(), te.dtype(), || encode(te, &params))
            },
            |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
                )
            },
            |heavy: &Heavy, conditioning: Conditioning, on_progress| {
                let conditioning = to_device(conditioning, heavy.dit.device())?;
                let channels = heavy.dit.config().in_channels;
                let mut samples = Vec::with_capacity(req.count as usize);
                // One batched solve over the whole prompt batch per `count` repetition; image
                // `k = c·rows + j` draws its noise from `image_seed(seed, k)`.
                for c in 0..req.count {
                    let seeds: Vec<u64> = (0..rows)
                        .map(|j| {
                            let index = c * rows + j;
                            let seed = candle_gen::image_seed(params.seed, index);
                            candle_gen::execution::draw("pixel_noise", seed, index as usize);
                            seed
                        })
                        .collect();
                    let z = noise_batch(&seeds, channels, params.width, params.height, &device)?;
                    let done = c * params.steps as u32;
                    let x =
                        crate::nn::with_attention_budget(attention_budget, &req.cancel, || {
                            denoise(
                                &heavy.dit,
                                &flow,
                                &conditioning,
                                &z,
                                &params,
                                &req.cancel,
                                |step| {
                                    on_progress(Progress::Step {
                                        current: done + step as u32,
                                        total,
                                    })
                                },
                                &req.preview,
                            )
                        })?;
                    samples.push(x);
                }
                // Pixel space: the "decode" is only the [−1, 1] → RGB8 conversion.
                on_progress(Progress::Decoding);
                if req.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let mut images = Vec::with_capacity((rows * req.count) as usize);
                for x in &samples {
                    images.extend(to_images(x)?);
                }
                Ok((images, conditioning.warnings))
            },
        )?;
        Ok(GenerationReport {
            output: Some(GenerationOutput::Images(images)),
            artifacts: None,
            warnings: warnings
                .into_iter()
                .map(|message| GenerationWarning {
                    code: "caption_truncated".into(),
                    message,
                })
                .collect(),
            prefix_kv_cache: None,
            pag: None,
            nag: self
                .descriptor
                .capabilities
                .resolve_nag(req)?
                .filter(|_| params.steps > 0)
                .map(|nag| nag.execution_report(params.steps as u32)),
            low_res_start: None,
            edit_regions: Vec::new(),
            chained_denoise: None,
            step_cache: None,
            adapter_apply_reports: Vec::new(),
            family_report: None,
        })
    }

    fn validate_impl(&self, req: &GenerationRequest) -> Result<()> {
        self.descriptor
            .capabilities
            .validate_request(MODEL_ID, req)?;
        validate_generation_request(MODEL_ID, req, &self.config)?;
        validate_generation_memory(&self.spec, req)?;
        Ok(())
    }
}

/// Validate the generation route's actual memory controls before execution. Iris has no VAE
/// decoder to tile; staged residency, bounded attention and the deferred streamed backbone are
/// supported by the generation loader.
fn validate_generation_memory(spec: &gen_core::LoadSpec, req: &GenerationRequest) -> Result<()> {
    let Some(memory) = req.memory else {
        return Ok(());
    };
    let refusals = [
        ("tile_vae_decode", memory.tile_vae_decode),
        (
            "chunk_attention without an attention_chunk_size",
            memory.chunk_attention && memory.attention_chunk_size.is_none(),
        ),
    ];
    for (control, set) in refusals {
        if set {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: GenerationMemory::{control} is not a memory strategy of the Iris-3B \
                 generation route (it stages residency, bounds attention and streams transformer blocks)"
            )));
        }
    }
    if !memory.chunk_attention && memory.attention_chunk_size.is_some() {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: attention_chunk_size was provided with chunk_attention=false"
        )));
    }
    if !memory.stream_transformer_blocks
        && (memory.transformer_window_size.is_some()
            || memory.transformer_window_component.is_some())
    {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: transformer window parameters were provided with stream_transformer_blocks=false"
        )));
    }
    if memory.stream_transformer_blocks {
        if !spec.adapters.is_empty() {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: GenerationMemory::stream_transformer_blocks is unavailable when runtime adapters are attached"
            )));
        }
        if spec.load_shape != gen_core::LoadShape::DeferredMaterialization {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: GenerationMemory::stream_transformer_blocks requires LoadShape::DeferredMaterialization"
            )));
        }
        if let Some(size) = memory.transformer_window_size {
            if !crate::memory_strategy::TRANSFORMER_WINDOW_SIZES.contains(&size) {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: transformer_window_size={size} is outside {:?}",
                    crate::memory_strategy::TRANSFORMER_WINDOW_SIZES
                )));
            }
        }
        if let Some(comp) = memory.transformer_window_component {
            if comp != gen_core::TransformerComponent::Dit {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: transformer_window_component={comp:?} is unsupported (expected Dit)"
                )));
            }
        }
    }
    Ok(())
}

impl Generator for Iris3b {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.spec.adapters.len(),
                "candle-gen-iris/src/model.rs",
            );
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        self.validate_impl(req).map_err(Into::into)
    }

    /// The contract for the spec this generator was loaded from — the same one
    /// [`crate::memory_strategy::MEMORY_REGISTRATION`] builds for it.
    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::generation_safety_check(&self.spec, &self.memory_strategy, context)
    }

    /// The registered executable seam on the loaded generator: its `apply_to_request` writes the
    /// admitted `GenerationMemory` onto the request, which [`Self::generate`] then honours.
    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::generation_prepare_execution(
            &self.spec,
            &self.memory_strategy,
            context,
        )
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let report = self.generate_impl(req, on_progress)?;
        report
            .output
            .ok_or_else(|| gen_core::Error::Msg("iris: the render produced no output".into()))
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        let mut report = self.generate_impl(req, on_progress)?;
        report.adapter_apply_reports = self
            .adapter_reports
            .lock()
            .map(|reports| reports.clone())
            .unwrap_or_default();
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{generator::ExecutionIdentity, Image, WeightsSource};

    #[test]
    fn generation_request_admits_only_supported_transformer_streaming() {
        let deferred = gen_core::LoadSpec::new(WeightsSource::Dir("fixture".into()))
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization);
        let valid = gen_core::GenerationMemory {
            stream_transformer_blocks: true,
            transformer_window_size: Some(1),
            transformer_window_component: Some(gen_core::TransformerComponent::Dit),
            chunk_attention: true,
            attention_chunk_size: Some(crate::memory_strategy::ATTENTION_CHUNK_SIZE),
            ..Default::default()
        };
        let request = |memory| GenerationRequest {
            memory: Some(memory),
            ..Default::default()
        };
        assert!(validate_generation_memory(&deferred, &request(valid)).is_ok());
        let eager = deferred
            .clone()
            .with_load_shape(gen_core::LoadShape::EagerMaterialization);
        assert!(validate_generation_memory(&eager, &request(valid)).is_err());
        let mut adapted = deferred.clone();
        adapted.adapters.push(gen_core::AdapterSpec::new(
            "adapter.safetensors".into(),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        assert!(validate_generation_memory(&adapted, &request(valid)).is_err());
        for invalid in [
            gen_core::GenerationMemory {
                transformer_window_size: Some(2),
                ..valid
            },
            gen_core::GenerationMemory {
                transformer_window_component: Some(gen_core::TransformerComponent::TextEncoder),
                ..valid
            },
            gen_core::GenerationMemory {
                stream_transformer_blocks: false,
                ..valid
            },
            gen_core::GenerationMemory {
                tile_vae_decode: true,
                ..valid
            },
            gen_core::GenerationMemory {
                attention_chunk_size: None,
                ..valid
            },
        ] {
            assert!(validate_generation_memory(&deferred, &request(invalid)).is_err());
        }
    }

    struct RuntimeReportFixture(ModelDescriptor);

    impl Generator for RuntimeReportFixture {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            observe_text_encode(&Device::Cpu, DType::F32, || Ok(())).unwrap();
            candle_gen::execution::runtime(&Device::Cpu, DType::BF16);
            candle_gen::execution::rng_scheme("iris-runtime-fixture");
            candle_gen::execution::draw("pixel_noise", 7, 0);
            candle_gen::execution::without_schedule("fixture", "single-step", "flow");
            candle_gen::execution::policy("fixture", "observed".into());
            Ok(GenerationOutput::Images(vec![Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            }]))
        }
    }

    #[test]
    fn registered_report_keeps_text_tower_and_dit_runtime_facts() {
        let fixture = RuntimeReportFixture(descriptor());
        let report = candle_gen::execution::capture_with(
            &fixture,
            &GenerationRequest::default(),
            &mut |_| {},
            || {},
        )
        .unwrap();
        let ExecutionIdentity::Resolved { identity } = report.execution else {
            panic!("complete weights-free Iris report should resolve")
        };
        let candle_gen::gen_core::generator::ExecutionFact::Resolved { value } =
            identity.quality_policy
        else {
            panic!("runtime quality policy should be resolved")
        };
        let compute = value["compute"].as_array().unwrap();
        assert_eq!(compute.len(), 2);
        assert_eq!(compute[0]["dtype"], "F32");
        assert_eq!(compute[1]["dtype"], "BF16");
    }

    /// NAG (SW-7519) is declared on the text-to-image route only; validation derives from it. The
    /// depth and restoration routes take no text prompt, declare none, and refuse NAG by type.
    #[test]
    fn nag_capability_requires_cfg_off_and_drives_validation() {
        let nag_request = |guidance| GenerationRequest {
            prompt: "a fox".into(),
            guidance,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blur".into(),
                    phi: 4.0,
                    tau: 2.5,
                    alpha: 0.25,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let caps = descriptor().capabilities;
        let nag = caps.nag.expect("Iris advertises NAG");
        assert_eq!(nag, gen_core_iris::nag_capability());
        assert_eq!(nag.workspace, Some(gen_core_iris::NAG_WORKSPACE));
        assert!(caps
            .validate_request(MODEL_ID, &nag_request(Some(1.0)))
            .is_ok());
        assert!(caps.validate_request(MODEL_ID, &nag_request(None)).is_err());
        assert!(caps
            .validate_request(MODEL_ID, &nag_request(Some(3.0)))
            .is_err());
        for route in [
            crate::route_depth_composed(),
            crate::route_restore_composed(),
        ] {
            let d = route.compute_descriptor();
            assert!(d.capabilities.nag.is_none(), "{}", d.id);
            assert!(
                d.capabilities
                    .validate_request(route.route_id, &nag_request(Some(1.0)))
                    .is_err(),
                "{}",
                d.id
            );
        }
    }

    #[test]
    fn descriptor_is_pixel_space_and_honest() {
        let d = descriptor();
        assert_eq!(d.id, "iris_3b");
        assert_eq!(d.family, "iris");
        assert_eq!(d.backend, "candle");
        assert!(!d.capabilities.mac_only);
        assert!(d.denoiser_output_latent_space.is_none());
        assert_eq!(d.capabilities.samplers, ["dpmpp_2m", "euler"]);
        assert!(d.capabilities.schedulers.is_empty());
        assert!(!d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_lora && d.capabilities.supports_lokr);
        assert!(d.capabilities.supports_preview);
        assert_eq!(d.required_components, ["text_encoder"]);
    }

    /// The tiers the route cannot load are refused by name before any resource is read: NVFP4
    /// (no GGML block form on this route) and a quantized tier under FP32 compute (the dense
    /// reference path only). Q4/Q8 at bf16 get past the spec gate and fail only on the missing
    /// resource.
    ///
    /// *Mutation that reds this:* dropping `refuse_unloadable_quant` from
    /// `refuse_unsupported_spec`, or either arm of it.
    #[test]
    fn unsupported_spec_fields_are_typed_refusals() {
        let sentinel = || LoadSpec::new(WeightsSource::Dir("/iris-not-on-disk".into()));
        let refused = |spec: &LoadSpec, field: &str| match load(spec) {
            Err(gen_core::Error::Unsupported(m)) => assert!(m.contains(field), "{m}"),
            other => panic!("expected a typed refusal, got {:?}", other.err()),
        };
        refused(&sentinel().with_quant(Quant::Nvfp4), "quantize");
        let mut fp32 = sentinel().with_quant(Quant::Q4);
        fp32.precision = Precision::Fp32;
        refused(&fp32, "precision");
        for quant in [Quant::Q4, Quant::Q8] {
            let err = load(&sentinel().with_quant(quant))
                .err()
                .expect("nothing is on disk");
            let message = err.to_string();
            assert!(
                !message.contains("quantize") && !message.contains("precision"),
                "{quant:?} must pass the spec gate, got {message}"
            );
        }
        let mut te = sentinel();
        te.text_encoder = Some(WeightsSource::Dir("/te".into()));
        refused(&te, "text_encoder");
    }

    /// The descriptor advertises exactly the tiers the loader accepts — the MLX twin's.
    #[test]
    fn the_descriptor_advertises_the_q8_and_q4_tiers() {
        assert_eq!(
            descriptor().capabilities.supported_quants,
            [Quant::Q8, Quant::Q4]
        );
    }

    #[test]
    fn a_missing_text_encoder_is_a_load_error() {
        let dir = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
        let err = load(&spec).err().expect("missing text encoder must fail");
        assert!(err.to_string().contains("text_encoder"), "{err}");
    }
}
