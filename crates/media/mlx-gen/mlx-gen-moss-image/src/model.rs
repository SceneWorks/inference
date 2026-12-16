//! Generator lifecycle, explicit immutable renderer policy and actual completed receipts.
use crate::{
    loader::{fp32_map, read_weights, Sources},
    memory_strategy,
    pipeline::{check, digest_f32, normal, Sampling},
    text_encoder::{supplied, Encoder},
    transformer::Transformer,
};
use gen_core_moss_image::moss_image::*;
use gen_core_moss_image::moss_image_edit::*;
use mlx_gen::gen_core::{
    self, LoadShape, MemoryProviderContract, MemoryRunContext, MemorySafetyDecision, Modality,
    PerComponentBytes, SizeFloor,
};
use mlx_gen::{
    CancelFlag, Error, GenerationOutput, GenerationRequest, Generator, LoadSpec, ModelDescriptor,
    OffloadPolicy, Precision, Progress, Result,
};
use mlx_gen_flux2::vae::Flux2Vae;
use mlx_rs::Array;
use std::{collections::BTreeMap, sync::Mutex};

fn needs_prompt_encoding(
    inputs: MossImageAdvancedInputs<'_>,
    acceleration: MossImageAcceleration,
    guidance: f32,
    nag: bool,
) -> bool {
    inputs.positive.is_none()
        || nag
        || (acceleration == MossImageAcceleration::Off
            && guidance != 1.0
            && inputs.negative.is_none())
}

/// PAG and NAG execution reports of one request.
type GuidanceReports = (
    Option<gen_core::PagExecutionReport>,
    Option<gen_core::NagExecutionReport>,
);

fn selected_stream_device() -> Option<MossImageSelectedStreamDevice> {
    match mlx_rs::Stream::task_local_or_default()
        .get_device()
        .and_then(|device| device.get_type())
        .ok()?
    {
        mlx_rs::DeviceType::Cpu => Some(MossImageSelectedStreamDevice::Cpu),
        mlx_rs::DeviceType::Gpu => Some(MossImageSelectedStreamDevice::Metal),
    }
}

fn incremental_peak(peak: u64, owned: u64, committed: u64) -> u64 {
    peak.saturating_sub(owned.min(committed))
}

struct AttemptState<R, P> {
    renderer: Option<(MossImageAcceleration, R)>,
    report: Option<P>,
    apply_reports: Vec<gen_core::AdapterApplyReport>,
}
impl<R, P> AttemptState<R, P> {
    fn begin_request<E>(
        &mut self,
        pins: &[gen_core::PinnedWeightsFile],
        edit_report: &mut Option<E>,
    ) -> Result<()> {
        // Pin authentication can fail before execution enters its cleanup scope.
        *edit_report = None;
        self.begin(pins)
    }
    fn begin(&mut self, pins: &[gen_core::PinnedWeightsFile]) -> Result<()> {
        self.report = None;
        self.apply_reports.clear();
        for pin in pins {
            if let Err(error) = pin.verify_unchanged() {
                self.renderer = None;
                return Err(error.into());
            }
        }
        Ok(())
    }
    fn failed(&mut self) {
        self.report = None;
        self.apply_reports.clear();
        self.renderer = None;
    }
    fn release_for_request(&mut self, mode: MossImageAcceleration, edit: bool) -> bool {
        let release = self
            .renderer
            .as_ref()
            .is_some_and(|(current, _)| edit || *current != mode);
        if release {
            self.renderer = None;
        }
        release
    }
    fn select(
        &mut self,
        mode: MossImageAcceleration,
        build: impl FnOnce() -> Result<R>,
    ) -> Result<&R> {
        if self
            .renderer
            .as_ref()
            .is_none_or(|(current, _)| *current != mode)
        {
            self.renderer = None;
            self.renderer = Some((mode, build()?));
        }
        self.renderer
            .as_ref()
            .map(|(_, renderer)| renderer)
            .ok_or_else(|| Error::Msg("MOSS renderer missing".into()))
    }
}
type State = AttemptState<Transformer, MossImageExecutionReport>;
#[derive(Default)]
struct ResidentComponents {
    encoder: Option<Encoder>,
    vae: Option<Flux2Vae>,
}

/// Native MOSS generator. Use this concrete type with the advanced tensor/latent entry point.
/// One lifecycle lock owns validation, mode selection, execution and completed-report publication.
pub struct MossImage {
    variant: MossImageVariant,
    custom_adapter_bytes: u64,
    custom_pins: Vec<gen_core::PinnedWeightsFile>,
    descriptor: ModelDescriptor,
    spec: LoadSpec,
    sources: Sources,
    components: Mutex<ResidentComponents>,
    memory: MemoryProviderContract,
    state: Mutex<State>,
    edit_report: Mutex<Option<MossImageEditExecutionReport>>,
}
pub(crate) fn route_for(variant: MossImageVariant) -> gen_core::RouteRecord {
    let is_base = variant == MossImageVariant::Base;
    let bindings = if is_base {
        gen_core::RouteBindings::generator(descriptor_base, load_base)
            .with_footprint(footprint_base)
            .with_memory_registration(BASE_MEMORY)
            .with_memory_execution_registration(memory_strategy::memory_execution(
                MossImageVariant::Base,
            ))
            .with_memory_runtime_facts(|_, spec| {
                memory_strategy::runtime_facts(MossImageVariant::Base, spec)
            })
    } else {
        gen_core::RouteBindings::generator(descriptor_sft, load_sft)
            .with_footprint(footprint_sft)
            .with_memory_registration(SFT_MEMORY)
            .with_memory_execution_registration(memory_strategy::memory_execution(
                MossImageVariant::Sft,
            ))
            .with_memory_runtime_facts(|_, spec| {
                memory_strategy::runtime_facts(MossImageVariant::Sft, spec)
            })
    };
    gen_core::RouteRecord {
        route_id: variant.provider_id(),
        family: "moss_image",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3", None)],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: Vec::new(),
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: Vec::new(),
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: if variant == MossImageVariant::Sft {
                    MOSS_SFT_SAMPLERS.to_vec()
                } else {
                    vec!["euler"]
                },
                schedulers: if variant == MossImageVariant::Sft {
                    MOSS_SFT_SCHEDULERS.to_vec()
                } else {
                    vec!["moss_training_grid"]
                },
                guidance_methods: vec!["cfg"],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("moss_image_dit")
                    .with_pag(moss_image_pag_capability())
                    .with_nag(gen_core_moss_image::moss_image::moss_image_nag_capability())
                    .with_nag_selected_default(
                        gen_core_moss_image::moss_image::MOSS_IMAGE_NAG_SELECTED_DEFAULT,
                    ),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("flux2_vae"),
                output_latent_space: Some(&gen_core::FLUX2_PACKED_LATENT_SPACE),
                pixel_stride: Some(crate::SIZE_MULTIPLE),
                token_width: None,
                tiling_law: Some(&gen_core::KL2D_FLUX2_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "moss-image-mlx",
                "transformer",
                gen_core::adapter_routing::families::moss_image_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["moss_image_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["flux2_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::moss_memory_contract_spec(variant)),
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[],
                component_precision_floors: &[],
                required_components: if is_base {
                    &[MOSS_SHARED_SNAPSHOT_COMPONENT]
                } else {
                    &[]
                },
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::moss_image_weight_plan(
                    variant.provider_id(),
                )),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            supported_family_extensions: vec![gen_core::FamilyExtensionKind::MossImage],
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: crate::SIZE_MULTIPLE,
            max_size: u32::MAX,
            size_floor: SizeFloor::RangeCheckedOnGrid {
                multiple: crate::SIZE_MULTIPLE,
            },
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 64,
            supports_prompt_batch: true,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(50),
            guidance: Some(3.0),
            sampler: Some("euler"),
            schedule: Some("moss_training_grid"),
            shift: Some(5.0),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}
/// Primary typed route declaration for MOSS-Image Base (`REG-1`, `AP5`).
pub(crate) fn route_base() -> gen_core::RouteRecord {
    route_for(MossImageVariant::Base)
}
/// Primary typed route declaration for MOSS-Image SFT (`REG-1`, `AP5`).
pub(crate) fn route_sft() -> gen_core::RouteRecord {
    route_for(MossImageVariant::Sft)
}
fn descriptor(variant: MossImageVariant) -> ModelDescriptor {
    route_for(variant).compute_descriptor()
}
/// Frozen Base registry descriptor.
pub fn descriptor_base() -> ModelDescriptor {
    descriptor(MossImageVariant::Base)
}
/// Frozen SFT registry descriptor, acceleration OFF by default.
pub fn descriptor_sft() -> ModelDescriptor {
    descriptor(MossImageVariant::Sft)
}
/// Load the ordinary Base provider. Base requires explicitly provisioned shared SFT components.
pub fn load_base(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(MossImage::load(MossImageVariant::Base, spec)?))
}
/// Load SFT with optional prepared DMD availability. Assets never opt a request into acceleration.
pub fn load_sft(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Ok(Box::new(MossImage::load(MossImageVariant::Sft, spec)?))
}
impl MossImage {
    pub(crate) fn validate_load_spec(spec: &LoadSpec) -> Result<()> {
        if spec.precision != Precision::Bf16 {
            return Err(Error::Unsupported("MOSS supports BF16 official loading; select full-FP32 DMD through explicit MOSS controls".into()));
        }
        if spec.load_shape == LoadShape::DeferredMaterialization && !spec.adapters.is_empty() {
            return Err(Error::Unsupported(
                "MOSS DeferredMaterialization does not support runtime adapters".into(),
            ));
        }
        Ok(())
    }
    /// Load exact frozen components. Optional DMD policies remain explicit per request.
    pub fn load(variant: MossImageVariant, spec: &LoadSpec) -> Result<Self> {
        Self::validate_load_spec(spec)?;
        let sources = Sources::prepare(variant, spec)?;
        Self::from_sources(variant, spec, sources)
    }
    pub(crate) fn from_sources(
        variant: MossImageVariant,
        spec: &LoadSpec,
        sources: Sources,
    ) -> Result<Self> {
        let facts = memory_strategy::facts(&sources)?;
        let custom_adapter_bytes =
            crate::adapters::estimated_bytes(&spec.adapters, &sources.config)?;
        let (memory, load_peak) = memory_strategy::loaded_admission(
            variant,
            spec,
            facts,
            custom_adapter_bytes,
            sources.load_staging_bytes()?,
        )?;
        let custom_pins = spec
            .adapters
            .iter()
            .map(|adapter| spec.file_pin_for(&adapter.path))
            .collect::<gen_core::Result<Vec<_>>>()?;
        let eager_resident = spec.offload_policy == OffloadPolicy::Resident
            && spec.load_shape == LoadShape::EagerMaterialization;
        if eager_resident
            && sources
                .working_set_budget()?
                .is_some_and(|cap| load_peak > cap)
        {
            return Err(Error::Unsupported(format!("MOSS resident load requires approximately {load_peak} bytes including source staging, beyond the admitted MLX working set")));
        }
        let components = if eager_resident {
            let cancel = CancelFlag::new();
            let encoder = Encoder::load(&sources, &cancel)?;
            let vae = sources.load_vae(&cancel)?;
            ResidentComponents {
                encoder: Some(encoder),
                vae: Some(vae),
            }
        } else {
            ResidentComponents::default()
        };
        sources.ensure_unchanged()?;
        Ok(Self {
            variant,
            custom_adapter_bytes,
            custom_pins,
            descriptor: descriptor(variant),
            spec: spec.clone(),
            sources,
            components: Mutex::new(components),
            memory,
            edit_report: Mutex::new(None),
            state: Mutex::new(State {
                renderer: None,
                report: None,
                apply_reports: vec![],
            }),
        })
    }
    fn selected_sources(&self, mode: MossImageAcceleration) -> Result<Sources> {
        if self.sources.is_fixture() {
            if mode != MossImageAcceleration::Off {
                return Err(Error::Unsupported(
                    "synthetic test profile has no published DMD assets".into(),
                ));
            }
            self.sources.ensure_unchanged()?;
            return Ok(self.sources.clone());
        }
        Sources::selected(self.variant, &self.spec, mode)
    }
    fn prepare_generator_request<'a>(
        request: &'a GenerationRequest,
    ) -> gen_core::Result<(
        std::borrow::Cow<'a, GenerationRequest>,
        MossImageAdvancedInputs<'a>,
        Option<MossImageEditInputs<'a>>,
    )> {
        let edit_req = request
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.edit.as_ref());
        if let Some(edit) = edit_req {
            let inputs = edit.as_inputs();
            inputs.validate()?;
            let normalized = edit_request(request)?;
            Ok((
                std::borrow::Cow::Owned(normalized),
                inputs.advanced,
                Some(inputs),
            ))
        } else {
            Ok((
                std::borrow::Cow::Borrowed(request),
                MossImageAdvancedInputs::default(),
                None,
            ))
        }
    }
    #[cfg(test)]
    fn validate_generator_request_policy(
        variant: MossImageVariant,
        spec: &LoadSpec,
        request: &GenerationRequest,
    ) -> gen_core::Result<()> {
        let (request, advanced, _) = Self::prepare_generator_request(request)?;
        Self::resolve_request_inputs(variant, spec, &request, advanced)
            .map(|_| ())
            .map_err(Into::into)
    }
    fn validate_inputs(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
    ) -> Result<(MossImageResolved, usize)> {
        let (resolved, count) =
            Self::resolve_request_inputs(self.variant, &self.spec, request, inputs)?;
        // Fixture loads keep their already-prepared sources (a synthetic profile has no published
        // DMD selection); real loads re-select the requested acceleration closure.
        let selected = self.selected_sources(resolved.acceleration)?;
        selected.mode_assets(resolved.acceleration)?;
        let _ = selected.request_workspace_bytes(
            request.width,
            request.height,
            count,
            resolved.max_sequence_length,
            request_branches(&resolved),
        )?;
        Ok((resolved, count))
    }
    pub(crate) fn validate_request_inputs(
        variant: MossImageVariant,
        spec: &LoadSpec,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
    ) -> Result<(MossImageResolved, usize)> {
        let (resolved, count) = Self::resolve_request_inputs(variant, spec, request, inputs)?;
        let selected = Sources::selected(variant, spec, resolved.acceleration)?;
        selected.mode_assets(resolved.acceleration)?;
        let _ = selected.request_workspace_bytes(
            request.width,
            request.height,
            count,
            resolved.max_sequence_length,
            request_branches(&resolved),
        )?;
        Ok((resolved, count))
    }
    fn resolve_request_inputs(
        variant: MossImageVariant,
        spec: &LoadSpec,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
    ) -> Result<(MossImageResolved, usize)> {
        let descriptor = descriptor(variant);
        descriptor
            .capabilities
            .validate_request(descriptor.id, request)?;
        let resolved = MossImageResolved::resolve(variant, request)?;
        let nag = descriptor.capabilities.resolve_nag(request)?;
        if nag.is_some()
            && (resolved.slg.is_some()
                || inputs.negative.is_some()
                || inputs.negative_prompts.is_some())
        {
            return Err(Error::Unsupported(
                "MOSS NAG runs without skip-layer guidance and takes its negative caption from \
                 the NAG settings, not supplied negative embeddings or prompts"
                    .into(),
            ));
        }
        let count = inputs.validate(request, &resolved)?;
        if count > 64 {
            return Err(Error::Unsupported("MOSS expanded prompt-batch × image-count exceeds the native 64-output resource limit".into()));
        }
        let _ = memory_strategy::resolve_request_memory_options(spec, request)?;
        Ok((resolved, count))
    }
    /// Structural request peak for admission, including expanded batches, context, precision assets
    /// and CFG/SLG branch outputs. This is deliberately not a calibration measurement.
    pub fn estimated_request_peak(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
    ) -> Result<u64> {
        let (r, count) = self.validate_inputs(request, inputs)?;
        let branches = if r.acceleration == MossImageAcceleration::Off {
            1 + u32::from(r.guidance != 1.0)
                + u32::from(
                    r.slg
                        .as_ref()
                        .is_some_and(|s| s.scale > 0.0 && !s.layers.is_empty()),
                )
        } else {
            1
        };
        let assets = memory_strategy::selected_facts(
            &self.selected_sources(r.acceleration)?,
            r.acceleration,
        )?;
        self.sources
            .request_workspace_bytes(
                request.width,
                request.height,
                count,
                r.max_sequence_length,
                branches,
            )?
            .checked_add(assets.base_bytes)
            .and_then(|n| n.checked_add(assets.overlay_bytes))
            .and_then(|n| n.checked_add(self.custom_adapter_bytes))
            .ok_or_else(|| Error::Unsupported("MOSS peak overflow".into()))
    }
    /// Incremental live demand above a caller's committed snapshot. Credit is bounded by this
    /// provider's retained materialized buffers and by that snapshot; foreign models earn no credit.
    /// A mode switch releases the previous renderer before encoding, so its owned bytes may be
    /// credited as released capacity. Callers must serialize admission with this generator's use.
    pub fn estimated_incremental_peak_bytes(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        budget: gen_core::MemoryBudget,
    ) -> Result<u64> {
        let peak = self.estimated_request_peak(request, inputs)?;
        let state = self
            .state
            .lock()
            .map_err(|_| Error::Msg("MOSS lifecycle lock poisoned".into()))?;
        Ok(incremental_peak(
            peak,
            self.cached_owned_weight_bytes(&state),
            budget.committed_bytes,
        ))
    }
    fn cached_owned_weight_bytes(&self, state: &State) -> u64 {
        let components = self.components.lock().ok();
        let encoder_bytes = components
            .as_ref()
            .and_then(|c| c.encoder.as_ref())
            .map_or(0, Encoder::resident_bytes);
        let vae_bytes = components
            .as_ref()
            .and_then(|c| c.vae.as_ref())
            .map_or(0, |_| self.memory.asset_facts.decoder_bytes);
        encoder_bytes.saturating_add(vae_bytes).saturating_add(
            state
                .renderer
                .as_ref()
                .map_or(0, |(_, renderer)| renderer.resident_bytes()),
        )
    }
    fn execute(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        progress: &mut dyn FnMut(Progress),
        edit: Option<MossImageEditInputs<'_>>,
    ) -> Result<MossImageAdvancedOutput> {
        self.execute_with_execution(request, inputs, progress, edit)
            .map(|(output, _, _, _, _)| output)
    }
    #[allow(clippy::type_complexity)]
    fn execute_with_execution(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        progress: &mut dyn FnMut(Progress),
        edit: Option<MossImageEditInputs<'_>>,
    ) -> Result<(
        MossImageAdvancedOutput,
        GuidanceReports,
        gen_core::generator::ExecutionIdentity,
        Option<gen_core::FamilyExecutionReport>,
        Vec<gen_core::AdapterApplyReport>,
    )> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Msg("MOSS lifecycle lock poisoned".into()))?;
        let mut edit_report = self
            .edit_report
            .lock()
            .map_err(|_| Error::Msg("MOSS edit receipt lock poisoned".into()))?;
        state.begin_request(&self.custom_pins, &mut edit_report)?;
        let result = self.execute_attempt(
            &mut state,
            &mut edit_report,
            request,
            inputs,
            progress,
            edit,
        );
        let result = result.and_then(|(output, pag)| {
            check(&request.cancel)?;
            let mut execution = gen_core_moss_image::execution::completed_identity(
                state.report.as_ref(),
                edit_report.as_ref(),
                &self.descriptor,
            )?;
            gen_core_moss_image::execution::record_custom_adapter_policy(
                &mut execution,
                &self.spec.adapters,
                &state.apply_reports,
            )?;
            let family_report = if edit.is_some() {
                edit_report
                    .clone()
                    .map(|r| gen_core::FamilyExecutionReport::MossImageEdit(Box::new(r)))
            } else {
                state
                    .report
                    .clone()
                    .map(|r| gen_core::FamilyExecutionReport::MossImage(Box::new(r)))
            };
            let apply_reports = state.apply_reports.clone();
            Ok((output, pag, execution, family_report, apply_reports))
        });
        if result.is_err() {
            *edit_report = None;
            state.failed();
        }
        if result.is_err() || edit.is_some() {
            if let Err(error) = self.sources.drain_cache() {
                *edit_report = None;
                state.failed();
                return Err(error);
            }
        }
        if result.is_ok() && request.cancel.is_cancelled() {
            *edit_report = None;
            state.failed();
            return Err(Error::Canceled);
        }
        result
    }

    /// One attempt under the lifecycle lock: admit, encode, select the renderer, sample, render
    /// the output and publish the completed receipt. Every value the attempt builds lives until it
    /// returns, as the inline attempt body held them.
    fn execute_attempt(
        &self,
        state: &mut State,
        edit_report: &mut Option<MossImageEditExecutionReport>,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        progress: &mut dyn FnMut(Progress),
        edit: Option<MossImageEditInputs<'_>>,
    ) -> Result<(MossImageAdvancedOutput, GuidanceReports)> {
        check(&request.cancel)?;
        let device_before = selected_stream_device();
        self.sources.ensure_unchanged()?;
        let mem_opts = memory_strategy::resolve_request_memory_options(&self.spec, request)?;
        if mem_opts.stream_window_size.is_some() && edit.is_some() {
            return Err(Error::Unsupported(
                "MOSS edit requests do not support block-streamed transformer execution".into(),
            ));
        }
        let (resolved, count, sources, edit_assets) = self.admit(request, inputs, edit)?;
        if mem_opts.stage_residency {
            // Warm-cache eviction + Metal cache clear BEFORE loading Phase 1 weights.
            let evicted_renderer = state.renderer.take();
            let evicted_components = {
                let mut components = self
                    .components
                    .lock()
                    .map_err(|_| Error::Msg("MOSS components lock poisoned".into()))?;
                (components.encoder.take(), components.vae.take())
            };
            drop(evicted_renderer);
            drop(evicted_components);
            mlx_rs::memory::clear_cache();
        } else if state.release_for_request(resolved.acceleration, edit.is_some()) {
            self.sources.drain_cache()?;
        }

        // Phase 1: Conditioning.
        let need_text = needs_prompt_encoding(
            inputs,
            resolved.acceleration,
            resolved.guidance,
            request.active_nag().is_some(),
        );
        let (positive, negative, conditioning) = if mem_opts.stage_residency {
            if need_text {
                progress(Progress::Loading(gen_core::LoadPhase::TextEncoder));
            }
            let encode = || -> Result<_> {
                let staged_encoder = if need_text {
                    Some(Encoder::load(&self.sources, &request.cancel)?)
                } else {
                    None
                };
                let out = self.encode_conditioning_with(
                    staged_encoder.as_ref(),
                    request,
                    inputs,
                    &resolved,
                )?;
                drop(staged_encoder);
                mlx_rs::memory::clear_cache();
                Ok(out)
            };
            if need_text {
                mlx_gen::gen_core::with_prompt_encoding(progress, encode)?
            } else {
                encode()?
            }
        } else {
            let mut components = self
                .components
                .lock()
                .map_err(|_| Error::Msg("MOSS components lock poisoned".into()))?;
            if need_text && components.encoder.is_none() {
                components.encoder = Some(Encoder::load(&self.sources, &request.cancel)?);
            }
            let encoder_ref = components.encoder.as_ref();
            let encode = || self.encode_conditioning_with(encoder_ref, request, inputs, &resolved);
            if need_text {
                mlx_gen::gen_core::with_prompt_encoding(progress, encode)?
            } else {
                encode()?
            }
        };
        check(&request.cancel)?;

        // Phase 2: Denoise (resident or MlxBlockStack streamed, optional attention budget).
        let (streamed_or_edit_renderer, edit_references) =
            if let Some(window) = mem_opts.stream_window_size {
                if mem_opts.stage_residency {
                    progress(Progress::Loading(gen_core::LoadPhase::Renderer));
                }
                let renderer =
                    sources.transformer_streamed(resolved.acceleration, window, &request.cancel)?;
                progress(Progress::ConditioningComplete);
                (Some(renderer), None)
            } else if mem_opts.stage_residency && edit.is_none() {
                progress(Progress::Loading(gen_core::LoadPhase::Renderer));
                let mut renderer = sources.transformer(resolved.acceleration, &request.cancel)?;
                let custom_reports = crate::adapters::apply_pinned(
                    &mut renderer,
                    self.variant,
                    &self.spec.adapters,
                    &self.custom_pins,
                )?;
                renderer.custom_reports = custom_reports;
                progress(Progress::ConditioningComplete);
                (Some(renderer), None)
            } else {
                self.prepare_renderer(
                    state,
                    &sources,
                    &resolved,
                    edit.zip(edit_assets.as_ref()),
                    &request.cancel,
                    progress,
                )?
            };
        let (noise, samples) = draw_noise(request, inputs, count)?;
        let assets = sources.mode_assets(resolved.acceleration)?;
        let dataspace = load_dataspace(&assets, &resolved, &request.cancel)?;
        let renderer = match streamed_or_edit_renderer.as_ref() {
            Some(renderer) => renderer,
            None => {
                &state
                    .renderer
                    .as_ref()
                    .ok_or_else(|| Error::Msg("MOSS renderer missing".into()))?
                    .1
            }
        };
        let latents = crate::transformer::with_attention_budget(mem_opts.attn_budget, || {
            if let (Some(edit), Some((references, _))) = (edit, edit_references.as_ref()) {
                crate::edit::EditSampling {
                    transformer: renderer,
                    resolved: &resolved,
                    positive: &positive,
                    negative: &negative,
                    references,
                    use_cache: edit.use_kv_cache,
                    nag: request.active_nag(),
                }
                .run(&noise, &request.cancel, progress)
            } else {
                Sampling {
                    transformer: renderer,
                    resolved: &resolved,
                    positive: &positive,
                    negative: &negative,
                    dataspace: dataspace
                        .as_ref()
                        .map(|(q, codes, _)| (q, codes.as_slice())),
                    nag: request.active_nag(),
                }
                .run_with_seed(
                    &noise,
                    samples.first().and_then(|s| s.seed).unwrap_or(0),
                    &request.cancel,
                    progress,
                )
            }
        })?;
        check(&request.cancel)?;
        mlx_gen::exec_policy::materialize(&latents)?;
        let receipts = execution_receipts(&assets, &resolved, dataspace.as_ref(), renderer)?;
        if mem_opts.stage_residency {
            drop(streamed_or_edit_renderer);
            drop(state.renderer.take());
            mlx_rs::memory::clear_cache();
        }

        // Phase 3: Decode (optional tiled VAE decode).
        let output = if mem_opts.stage_residency && inputs.output == MossImageOutputKind::Images {
            let vae = self.sources.load_vae(&request.cancel)?;
            let out = self.render_output_with(
                Some(&vae),
                &latents,
                inputs.output,
                count,
                request,
                mem_opts.decode_tiling.as_ref(),
                progress,
            )?;
            drop(vae);
            mlx_rs::memory::clear_cache();
            out
        } else {
            let mut components = self
                .components
                .lock()
                .map_err(|_| Error::Msg("MOSS components lock poisoned".into()))?;
            if inputs.output == MossImageOutputKind::Images && components.vae.is_none() {
                components.vae = Some(self.sources.load_vae(&request.cancel)?);
            }
            self.render_output_with(
                components.vae.as_ref(),
                &latents,
                inputs.output,
                count,
                request,
                mem_opts.decode_tiling.as_ref(),
                progress,
            )?
        };
        sources.ensure_unchanged()?;
        check(&request.cancel)?;
        let ExecutionReceipts {
            asset_receipts,
            sampling,
            dtypes,
            mut apply_reports,
            adapter_reports,
        } = receipts;
        let actual_steps = match &sampling {
            MossImageSamplingReceipt::Euler { sigmas }
            | MossImageSamplingReceipt::Curated { sigmas, .. } => {
                sigmas.len().saturating_sub(1) as u32
            }
            MossImageSamplingReceipt::Dmd { step_codes, .. } => step_codes.len() as u32,
        };
        let pag_report = resolved
            .pag
            .as_ref()
            .map(|pag| pag.execution_report(actual_steps));
        let nag_report = request
            .active_nag()
            .map(|nag| nag.execution_report(actual_steps));
        apply_reports.extend(adapter_reports.iter().cloned());
        #[cfg(feature = "test-support")]
        if self.sources.is_fixture() {
            check(&request.cancel)?;
            // No sealed author receipt is manufactured for generated synthetic source bytes.
            state.report = None;
            state.apply_reports = apply_reports;
            return Ok((output, (pag_report, nag_report)));
        }
        let report = MossImageExecutionReport::new(MossImageExecutionData {
            execution_device: MossImageExecutionDevice::Mlx,
            selected_stream_device: device_before
                .filter(|device| Some(*device) == selected_stream_device()),
            resolved,
            assets: asset_receipts,
            sampling,
            samples,
            conditioning,
            images_per_prompt: request.count,
            latent_shape: [
                count,
                128,
                request.height as usize / 16,
                request.width as usize / 16,
            ],
            output_kind: inputs.output,
            component_dtypes: dtypes,
            adapter_reports,
            pag: pag_report.clone(),
        })?;
        check(&request.cancel)?;
        if let (Some(edit), Some(assets), Some((_, references))) =
            (edit, edit_assets.as_ref(), edit_references)
        {
            publish_edit_report(
                edit_report,
                &mut apply_reports,
                report,
                edit,
                assets,
                references,
                &request.cancel,
            )?;
        } else {
            state.report = Some(report);
        }
        state.apply_reports = apply_reports;
        Ok((output, (pag_report, nag_report)))
    }

    /// Validate the request, select its immutable sources and check the structural peak (plus
    /// any edit's extra peak) against the admitted working set.
    #[allow(clippy::type_complexity)]
    fn admit(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        edit: Option<MossImageEditInputs<'_>>,
    ) -> Result<(
        MossImageResolved,
        usize,
        Sources,
        Option<crate::edit::EditAssets>,
    )> {
        let (resolved, count) = self.validate_inputs(request, inputs)?;
        let sources = self.selected_sources(resolved.acceleration)?;
        sources.ensure_unchanged()?;
        let peak = self
            .estimated_request_peak(request, inputs)?
            .checked_add(
                edit.map(|edit| crate::edit::extra_peak(edit, request))
                    .transpose()?
                    .unwrap_or(0),
            )
            .ok_or_else(|| Error::Unsupported("MOSS edit peak overflow".into()))?;
        let edit_assets = edit
            .map(|_| crate::edit::EditAssets::prepare(&self.spec))
            .transpose()?;
        if let Some(cap) = self.sources.working_set_budget()? {
            if peak > cap {
                return Err(Error::Unsupported(format!("MOSS structural resident peak {peak} exceeds admitted MLX working set {cap}; choose a supported geometry/batch or a larger admitted device")));
            }
        }
        Ok((resolved, count, sources, edit_assets))
    }

    /// Encode (or take the supplied) positive and CFG-negative conditioning per prompt row,
    /// repeated `count` times per row, with each row's receipt.
    #[allow(clippy::type_complexity)]
    fn encode_conditioning_with(
        &self,
        encoder: Option<&Encoder>,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        resolved: &MossImageResolved,
    ) -> Result<(Vec<Array>, Vec<Array>, Vec<MossImageConditioningReceipt>)> {
        let batch = inputs
            .positive
            .map_or(request.prompt_batch.len().max(1), |e| e.batch);
        let mut positive = Vec::new();
        let mut negative = Vec::new();
        let mut conditioning = Vec::new();
        // One NAG negative encode per render; every prompt row reads the same caption.
        let nag_negative = request
            .active_nag()
            .map(|nag| {
                encoder
                    .ok_or_else(|| Error::Msg("MOSS text encoder not loaded".into()))?
                    .encode(
                        &nag.negative_prompt,
                        resolved.max_sequence_length,
                        &request.cancel,
                    )
                    .map(|(array, _)| array)
            })
            .transpose()?;
        for row in 0..batch {
            check(&request.cancel)?;
            let (pos, pos_receipt) = if let Some(e) = inputs.positive {
                supplied(e, row)?
            } else {
                let text = if request.prompt_batch.is_empty() {
                    request.prompt.as_str()
                } else {
                    &request.prompt_batch[row]
                };
                encoder
                    .ok_or_else(|| Error::Msg("MOSS text encoder not loaded".into()))?
                    .encode(text, resolved.max_sequence_length, &request.cancel)?
            };
            let neg = if let Some(array) = &nag_negative {
                // A NAG negative: the receipt records CFG conditioning only; `nag` reports it.
                for _ in 0..request.count {
                    positive.push(pos.clone());
                    negative.push(array.clone());
                }
                conditioning.push(MossImageConditioningReceipt {
                    positive: pos_receipt,
                    negative: None,
                });
                continue;
            } else if resolved.acceleration == MossImageAcceleration::Off
                && resolved.guidance != 1.0
            {
                Some(if let Some(e) = inputs.negative {
                    supplied(e, row)?
                } else {
                    let text = inputs
                        .negative_prompts
                        .map(|p| p[row].as_str())
                        .unwrap_or(request.negative_prompt.as_deref().unwrap_or(""));
                    encoder
                        .ok_or_else(|| Error::Msg("MOSS text encoder not loaded".into()))?
                        .encode(text, resolved.max_sequence_length, &request.cancel)?
                })
            } else {
                None
            };
            for _ in 0..request.count {
                positive.push(pos.clone());
                if let Some((array, _)) = &neg {
                    negative.push(array.clone());
                }
            }
            conditioning.push(MossImageConditioningReceipt {
                positive: pos_receipt,
                negative: neg.map(|(_, receipt)| receipt),
            });
        }
        Ok((positive, negative, conditioning))
    }

    /// An edit builds its own adapted renderer and encodes its references; an ordinary request
    /// selects (building on a mode change) the cached renderer for its acceleration mode.
    #[allow(clippy::type_complexity)]
    fn prepare_renderer(
        &self,
        state: &mut State,
        sources: &Sources,
        resolved: &MossImageResolved,
        edit: Option<(MossImageEditInputs<'_>, &crate::edit::EditAssets)>,
        cancel: &CancelFlag,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<(
        Option<Transformer>,
        Option<(Vec<Array>, Vec<MossImageEditReferenceReceipt>)>,
    )> {
        if let Some((edit, assets)) = edit {
            let mut renderer = sources.transformer(resolved.acceleration, cancel)?;
            let custom_reports = crate::adapters::apply_pinned(
                &mut renderer,
                self.variant,
                &self.spec.adapters,
                &self.custom_pins,
            )?;
            renderer.custom_reports = custom_reports;
            assets.install(&mut renderer, cancel)?;
            let references = crate::edit::encode_references(sources, edit, cancel)?;
            // Steps report on completion, so without this boundary a caller shows the whole first
            // step as preparation.
            progress(Progress::ConditioningComplete);
            check(cancel)?;
            return Ok((Some(renderer), Some(references)));
        }
        state.select(resolved.acceleration, || {
            self.sources.drain_cache()?;
            let mut transformer = sources.transformer(resolved.acceleration, cancel)?;
            let custom_reports = crate::adapters::apply_pinned(
                &mut transformer,
                self.variant,
                &self.spec.adapters,
                &self.custom_pins,
            )?;
            transformer.custom_reports = custom_reports;
            Ok(transformer)
        })?;
        progress(Progress::ConditioningComplete);
        Ok((None, None))
    }

    /// The requested output: the finite latents read back, or each image decoded through the VAE.
    #[allow(clippy::too_many_arguments)]
    fn render_output_with(
        &self,
        vae: Option<&Flux2Vae>,
        latents: &Array,
        kind: MossImageOutputKind,
        count: usize,
        request: &GenerationRequest,
        decode_tiling: Option<&mlx_gen::tiling::TilingConfig>,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<MossImageAdvancedOutput> {
        Ok(match kind {
            MossImageOutputKind::Latents => {
                let values = crate::pipeline::logical_f32_readback(latents)?;
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(Error::Msg("nonfinite MOSS latent output".into()));
                }
                MossImageAdvancedOutput::Latents {
                    values,
                    shape: [
                        count,
                        128,
                        request.height as usize / 16,
                        request.width as usize / 16,
                    ],
                }
            }
            MossImageOutputKind::Images => {
                let vae = vae.ok_or_else(|| Error::Msg("MOSS VAE not loaded".into()))?;
                progress(Progress::Decoding);
                let mut images = Vec::new();
                for i in 0..count {
                    check(&request.cancel)?;
                    let packed = mlx_gen::attention::slice_axis(latents, 0, i as i32, 1)?
                        .transpose_axes(&[0, 2, 3, 1])?;
                    let decoded = if let Some(cfg) = decode_tiling {
                        vae.decode_packed_latents_tiled(&packed, cfg, Some(&request.cancel))?
                    } else {
                        vae.decode_packed_latents(&packed)?
                    };
                    mlx_gen::exec_policy::materialize(&decoded)?;
                    check(&request.cancel)?;
                    let values = decoded
                        .try_as_slice::<f32>()
                        .map_err(|e| Error::Msg(e.to_string()))?;
                    if values.iter().any(|v| !v.is_finite()) {
                        return Err(Error::Msg("nonfinite MOSS VAE pixels".into()));
                    }
                    images.push(mlx_gen::image::decoded_to_image(
                        &decoded.transpose_axes(&[0, 3, 1, 2])?,
                    )?);
                    check(&request.cancel)?;
                }
                MossImageAdvancedOutput::Images(images)
            }
        })
    }
}

/// The request's initial noise — the supplied values, or one seeded draw per output — with each
/// output's seed + noise digest receipt.
fn draw_noise(
    request: &GenerationRequest,
    inputs: MossImageAdvancedInputs<'_>,
    count: usize,
) -> Result<(Array, Vec<MossImageSampleReceipt>)> {
    let shape = [
        count as i32,
        128,
        (request.height / 16) as i32,
        (request.width / 16) as i32,
    ];
    let per_image = 128usize
        .checked_mul(request.height as usize / 16)
        .and_then(|n| n.checked_mul(request.width as usize / 16))
        .ok_or_else(|| Error::Unsupported("MOSS noise shape overflow".into()))?;
    let total = per_image
        .checked_mul(count)
        .ok_or_else(|| Error::Unsupported("MOSS noise allocation overflow".into()))?;
    let mut noise_values = Vec::with_capacity(total);
    let mut samples = Vec::new();
    let first_seed = request.seed.unwrap_or_else(mlx_gen::default_seed);
    for index in 0..count {
        check(&request.cancel)?;
        let (values, seed) = if let Some(noise) = inputs.noise {
            (
                noise[index * per_image..(index + 1) * per_image].to_vec(),
                None,
            )
        } else {
            let seed = first_seed.wrapping_add(index as u64);
            (normal(seed, per_image), Some(seed))
        };
        samples.push(MossImageSampleReceipt {
            seed,
            noise_sha256: digest_f32(&values),
        });
        noise_values.extend(values);
    }
    let noise = Array::from_slice(&noise_values, &shape);
    drop(noise_values);
    Ok((noise, samples))
}

/// The DMD dataspace `(latent_mix.Q, step_codes, mix-matrix digest)` an accelerated request
/// samples through; `None` with acceleration off.
fn load_dataspace(
    assets: &[&crate::loader::Asset],
    resolved: &MossImageResolved,
    cancel: &CancelFlag,
) -> Result<Option<(Array, Vec<f32>, String)>> {
    if !matches!(resolved.acceleration, MossImageAcceleration::Dmd(_)) {
        return Ok(None);
    }
    let weights = read_weights(
        assets
            .iter()
            .copied()
            .filter(|a| a.role == MossImageAssetRole::DmdDataspace),
        |_| true,
        cancel,
    )?;
    let values = fp32_map(&weights)?;
    let q = weights.require("latent_mix.Q")?.clone();
    let codes = values
        .get("step_codes")
        .ok_or_else(|| Error::MissingTensor("step_codes".into()))?
        .clone();
    let matrix = values
        .get("latent_mix.Q")
        .ok_or_else(|| Error::MissingTensor("latent_mix.Q".into()))?;
    Ok(Some((q, codes, digest_f32(matrix))))
}

/// The receipt parts of a completed attempt, before publication.
struct ExecutionReceipts {
    asset_receipts: Vec<MossImageAssetReceipt>,
    sampling: MossImageSamplingReceipt,
    dtypes: BTreeMap<String, MossImageDtype>,
    apply_reports: Vec<gen_core::AdapterApplyReport>,
    adapter_reports: Vec<gen_core::AdapterApplyReport>,
}

/// The assets', sampler's, component dtypes' and adapters' receipts for a completed attempt.
fn execution_receipts(
    assets: &[&crate::loader::Asset],
    resolved: &MossImageResolved,
    dataspace: Option<&(Array, Vec<f32>, String)>,
    renderer: &Transformer,
) -> Result<ExecutionReceipts> {
    let asset_receipts = assets
        .iter()
        .map(|a| a.receipt())
        .collect::<Result<Vec<_>>>()?;
    let sampling = if let Some((_, codes, digest)) = dataspace {
        MossImageSamplingReceipt::Dmd {
            step_codes: codes[..resolved.steps as usize].to_vec(),
            mix_matrix_sha256: digest.clone(),
        }
    } else {
        resolved.ordinary_sampling_receipt()?
    };
    let mut dtypes: BTreeMap<String, MossImageDtype> = [
        ("transformer", MossImageDtype::Bf16),
        ("text_encoder", MossImageDtype::Bf16),
        ("vae", MossImageDtype::F32),
        ("latents", MossImageDtype::F32),
        ("time_embedding", MossImageDtype::Bf16),
        ("shared_block_modulation", MossImageDtype::Bf16),
        ("video_head_modulation", MossImageDtype::Bf16),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v))
    .collect();
    let apply_reports = renderer.custom_reports.clone();
    // This sealed source receipt records the published DMD installation only.
    let mut adapter_reports = Vec::new();
    if matches!(
        resolved.acceleration,
        MossImageAcceleration::Dmd(_)
            | MossImageAcceleration::Turbo4Fp32
            | MossImageAcceleration::Turbo8Fp32
    ) {
        for key in [
            "time_embedding",
            "shared_block_modulation",
            "video_head_modulation",
        ] {
            dtypes.insert(key.into(), MossImageDtype::F32);
        }
    }
    if resolved.acceleration.is_full_fp32() {
        dtypes.insert("transformer".into(), MossImageDtype::F32);
    }
    if resolved.acceleration.unmerged_lora().is_some() {
        dtypes.insert("lora_residual".into(), MossImageDtype::F32);
        adapter_reports.push(gen_core::AdapterApplyReport {
            adapter_path: assets
                .iter()
                .find(|a| a.role == MossImageAssetRole::DmdLora)
                .ok_or_else(|| Error::Msg("distillation LoRA receipt source missing".into()))?
                .pin
                .loader_path()
                .to_path_buf(),
            applied: 252,
            skipped: vec![],
        });
    }
    Ok(ExecutionReceipts {
        asset_receipts,
        sampling,
        dtypes,
        apply_reports,
        adapter_reports,
    })
}

/// Publish (and validate) a completed edit's receipt, crediting its adapter in `apply_reports`.
fn publish_edit_report(
    edit_report: &mut Option<MossImageEditExecutionReport>,
    apply_reports: &mut Vec<gen_core::AdapterApplyReport>,
    report: MossImageExecutionReport,
    edit: MossImageEditInputs<'_>,
    assets: &crate::edit::EditAssets,
    references: Vec<MossImageEditReferenceReceipt>,
    cancel: &CancelFlag,
) -> Result<()> {
    assets.ensure_unchanged()?;
    check(cancel)?;
    let pag = report.pag().cloned();
    let receipt = edit_report.insert(MossImageEditExecutionReport {
        base: report,
        adapter_path: assets.path().to_path_buf(),
        edit_contract: EDIT_CONTRACT.into(),
        adapter_repository: EDIT_REPOSITORY.into(),
        adapter_revision: EDIT_REVISION.into(),
        adapter_sha256: EDIT_WEIGHTS_SHA256.into(),
        config_sha256: EDIT_CONFIG_SHA256.into(),
        applied_projections: 252,
        references,
        reference_max_edge: edit.reference_max_edge,
        use_kv_cache: edit.use_kv_cache,
        pag,
    });
    receipt.validate()?;
    apply_reports.push(gen_core::AdapterApplyReport {
        adapter_path: receipt.adapter_path.clone(),
        applied: receipt.applied_projections,
        skipped: vec![],
    });
    Ok(())
}
impl MossImageAdvancedGenerator for MossImage {
    fn generate_moss_advanced(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<MossImageAdvancedOutput> {
        self.execute(request, inputs, on_progress, None)
            .map_err(Into::into)
    }

    fn generate_moss_advanced_with_execution_report(
        &self,
        request: &GenerationRequest,
        inputs: MossImageAdvancedInputs<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedMossImageAdvanced> {
        let (output, _, execution, _, _) =
            self.execute_with_execution(request, inputs, on_progress, None)?;
        gen_core::generator::CompletedMossImageAdvanced::new(output, execution, &self.descriptor)
    }
}
impl MossImage {
    /// Last-run MOSS-Image execution report for concrete `MossImageAdvancedGenerator` callers.
    /// Generic `Generator` callers receive this directly on `GenerationReport::moss_image_report()`.
    pub fn last_execution_report(&self) -> Option<MossImageExecutionReport> {
        self.state.lock().ok().and_then(|s| s.report.clone())
    }

    /// Last-run adapter apply reports for concrete advanced-generator test harnesses.
    #[cfg(feature = "test-support")]
    pub(crate) fn last_adapter_apply_reports(&self) -> Vec<gen_core::AdapterApplyReport> {
        self.state
            .lock()
            .map_or_else(|_| Vec::new(), |state| state.apply_reports.clone())
    }
}
impl Generator for MossImage {
    fn generate_with_report(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.generate_with_execution_report(request, on_progress)
            .map(|completed| completed.generation)
    }
    fn generate_with_execution_report(
        &self,
        request: &GenerationRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        let is_edit_req = request
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.edit.as_ref())
            .is_some();
        if is_edit_req {
            // Clear both receipts even if edit validation rejects before execution starts.
            let mut state = self
                .state
                .lock()
                .map_err(|_| gen_core::Error::Unsupported("MOSS lifecycle lock poisoned".into()))?;
            let mut edit_report = self.edit_report.lock().map_err(|_| {
                gen_core::Error::Unsupported("MOSS edit receipt lock poisoned".into())
            })?;
            state
                .begin_request(&self.custom_pins, &mut edit_report)
                .map_err(gen_core::Error::from)?;
        }
        let (request, advanced, edit_inputs) = Self::prepare_generator_request(request)?;
        let (output, pag, execution, family_report, apply_reports) =
            self.execute_with_execution(&request, advanced, progress, edit_inputs)?;
        let mut report = gen_core::GenerationReport::from_output(GenerationOutput::from(output));
        (report.pag, report.nag) = pag;
        report.adapter_apply_reports = apply_reports;
        report.family_report = family_report;
        gen_core::generator::CompletedGeneration::new(report, execution, &self.descriptor)
    }
    fn request_memory_peak(&self, request: &GenerationRequest) -> gen_core::Result<Option<u64>> {
        let Some(edit_req) = request
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.edit.as_ref())
        else {
            return Ok(None);
        };
        memory_strategy::edit_request_peak(self.variant, &self.spec, request, edit_req.as_inputs())
            .map(Some)
    }
    /// An edit's references ride in `extensions.moss_image.edit`, which the shared default never
    /// reads; the guided attention reads them all as a shared span (SW-7522).
    fn request_nag_workspace_bytes(
        &self,
        request: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        gen_core_moss_image::moss_image_edit::request_nag_workspace_bytes(
            self.variant,
            &self.descriptor.capabilities,
            request,
        )
    }
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
    fn validate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        let (request, advanced, _) = Self::prepare_generator_request(request)?;
        self.validate_inputs(&request, advanced)
            .map(|_| ())
            .map_err(Into::into)
    }
    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(request, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("MOSS generation produced no output".into()))
    }
    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        Some(&self.memory)
    }
    fn memory_strategy_safety_check(&self, context: &MemoryRunContext) -> MemorySafetyDecision {
        memory_strategy::safety(&self.spec, &self.memory, context)
    }
    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        memory_strategy::prepare_execution_with_cleanup(
            &self.spec,
            &self.memory,
            context,
            mlx_gen::request_scope::MlxScopeCleanup::Device,
        )
    }
    fn supports_adapter_reconfiguration(&self) -> bool {
        self.spec.prepared_file_pins().is_finalized()
    }

    fn try_reconfigure_adapters(
        &mut self,
        spec: &LoadSpec,
        budget: gen_core::MemoryBudget,
    ) -> gen_core::Result<bool> {
        if !self.supports_adapter_reconfiguration() || !spec.prepared_file_pins().is_finalized() {
            return Ok(false);
        }
        (|| -> Result<bool> {
            let next_spec = self.spec.reconfigured_adapters_from(spec)?;
            let pins = next_spec
                .adapters
                .iter()
                .map(|a| {
                    next_spec
                        .prepared_file_pin_for(&a.path)?
                        .cloned()
                        .ok_or_else(|| {
                            Error::Unsupported("MOSS missing prepared adapter seal".into())
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            self.sources.ensure_unchanged()?;
            let bytes =
                crate::adapters::estimated_bytes(&next_spec.adapters, &self.sources.config)?;
            let staging = pins
                .iter()
                .map(|p| p.target_fingerprint().size)
                .max()
                .unwrap_or(0);
            if bytes.saturating_mul(2).saturating_add(staging) > budget.effective_bytes() {
                return Ok(false);
            }
            let facts = memory_strategy::facts(&self.sources)?;
            let (memory, _) = memory_strategy::loaded_admission(
                self.variant,
                &next_spec,
                facts,
                bytes,
                self.sources.load_staging_bytes()?,
            )?;
            let state = self
                .state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let replacement = state
                .renderer
                .as_ref()
                .map(|(mode, current)| {
                    let mut next = current.clone();
                    next.clear_custom_adapters();
                    next.custom_reports = crate::adapters::apply_pinned(
                        &mut next,
                        self.variant,
                        &next_spec.adapters,
                        &pins,
                    )?;
                    self.sources.ensure_unchanged()?;
                    Ok::<_, Error>((*mode, next))
                })
                .transpose()?;
            self.sources.drain_cache()?;
            state.renderer = replacement;
            state.report = None;
            state.apply_reports.clear();
            *self
                .edit_report
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            self.spec = next_spec;
            self.custom_pins = pins;
            self.custom_adapter_bytes = bytes;
            self.memory = memory;
            Ok(true)
        })()
        .map_err(gen_core::Error::from)
    }

    fn retained_weight_bytes(&self) -> Option<u64> {
        self.state
            .lock()
            .ok()
            .map(|state| self.cached_owned_weight_bytes(&state))
    }
}
fn request_branches(resolved: &MossImageResolved) -> u32 {
    if matches!(resolved.acceleration, MossImageAcceleration::Off) {
        1 + u32::from(resolved.guidance != 1.0)
            + u32::from(
                resolved
                    .slg
                    .as_ref()
                    .is_some_and(|s| s.scale > 0.0 && !s.layers.is_empty()),
            )
    } else {
        1
    }
}
fn footprint(variant: MossImageVariant, spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    let s = Sources::prepare(variant, spec)?;
    let f = memory_strategy::facts(&s)?;
    Ok(PerComponentBytes {
        text_encoder: f.conditioning_bytes,
        dit: f.transformer_bytes
            + f.overlay_bytes
            + crate::adapters::estimated_bytes(&spec.adapters, &s.config)?,
        vae: f.decoder_bytes,
    })
}
fn footprint_base(s: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    footprint(MossImageVariant::Base, s)
}
fn footprint_sft(s: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    footprint(MossImageVariant::Sft, s)
}
pub(crate) const BASE_MEMORY: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: "moss_image_base",
    contract: |s| memory_strategy::contract(MossImageVariant::Base, s),
    safety_check: memory_strategy::safety,
};
pub(crate) const SFT_MEMORY: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: "moss_image_sft",
    contract: |s| memory_strategy::contract(MossImageVariant::Sft, s),
    safety_check: memory_strategy::safety,
};

#[cfg(test)]
pub(crate) fn verify_numerical_renderer_transitions(
    mut build: impl FnMut(MossImageAcceleration) -> Transformer,
    mut predict: impl FnMut(&Transformer) -> Vec<f32>,
    mut edit: impl FnMut() -> Vec<f32>,
) {
    let mut state: AttemptState<Transformer, ()> = AttemptState {
        renderer: None,
        report: None,
        apply_reports: vec![],
    };
    let expected_edit = edit();
    // The same release/select boundary used by generate_inner: ordinary -> edit ->
    // full-F32 DMD -> edit -> ordinary, using real numerical tiny transformers.
    let mut ordinary = None;
    for mode in [
        MossImageAcceleration::Off,
        MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32),
        MossImageAcceleration::Off,
    ] {
        state.begin(&[]).unwrap();
        state.release_for_request(mode, false);
        let actual = predict(state.select(mode, || Ok(build(mode))).unwrap());
        assert_eq!(actual, predict(&build(mode)));
        if mode == MossImageAcceleration::Off {
            if let Some(baseline) = &ordinary {
                assert_eq!(&actual, baseline);
            } else {
                ordinary = Some(actual);
            }
        } else {
            assert_ne!(&actual, ordinary.as_ref().unwrap());
        }
        assert!(state.release_for_request(MossImageAcceleration::Off, true));
        assert!(state.renderer.is_none());
        assert_eq!(edit(), expected_edit);
        assert!(
            state.renderer.is_none(),
            "request-local edit must not become ordinary residency"
        );
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::*;
    #[test]
    fn prompt_encoding_is_required_only_for_missing_active_embeddings() {
        let values = vec![0.0; 4096];
        let supplied = MossImageEmbeddings {
            values: &values,
            batch: 1,
            sequence: 1,
            mask: None,
        };
        for positive in [None, Some(supplied)] {
            for negative in [None, Some(supplied)] {
                let inputs = MossImageAdvancedInputs {
                    positive,
                    negative,
                    ..Default::default()
                };
                assert_eq!(
                    needs_prompt_encoding(inputs, MossImageAcceleration::Off, 1.0, false),
                    positive.is_none()
                );
                assert_eq!(
                    needs_prompt_encoding(inputs, MossImageAcceleration::Off, 2.0, false),
                    positive.is_none() || negative.is_none()
                );
                assert_eq!(
                    needs_prompt_encoding(
                        inputs,
                        MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
                        2.0,
                        false
                    ),
                    positive.is_none()
                );
            }
        }
    }

    #[test]
    fn pin_failure_clears_ordinary_and_edit_receipts_before_execution() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("custom-adapter");
        std::fs::write(&path, b"original").unwrap();
        let pin = gen_core::PinnedWeightsFile::pin(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut state = AttemptState {
            renderer: Some((MossImageAcceleration::Off, ())),
            report: Some("completed ordinary"),
            apply_reports: vec![gen_core::AdapterApplyReport {
                adapter_path: "custom".into(),
                applied: 1,
                skipped: vec![],
            }],
        };
        let mut edit_report = Some("completed edit");
        assert!(state.begin_request(&[pin], &mut edit_report).is_err());
        assert!(state.report.is_none());
        assert!(state.renderer.is_none());
        assert!(state.apply_reports.is_empty());
        assert!(edit_report.is_none());
    }
    #[test]
    fn warm_admission_only_credits_owned_committed_buffers() {
        assert_eq!(incremental_peak(1000, 400, 0), 1000);
        assert_eq!(incremental_peak(1000, 400, 300), 700);
        assert_eq!(incremental_peak(1000, 400, 900), 600);
        assert_eq!(incremental_peak(1000, 0, 900), 1000);
    }
    #[test]
    fn immutable_off_on_off_cache_and_failed_attempt_clear_actual_report() {
        let mut state: AttemptState<(u32, u32), &str> = AttemptState {
            renderer: None,
            report: None,
            apply_reports: vec![],
        };
        let off = MossImageAcceleration::Off;
        let on = MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16);
        let mut loads = 0;
        assert_eq!(
            *state
                .select(off, || {
                    loads += 1;
                    Ok((0, 0))
                })
                .unwrap(),
            (0, 0)
        );
        state.report = Some("completed");
        state.begin(&[]).unwrap();
        assert!(state.report.is_none());
        assert_eq!(
            *state
                .select(on, || {
                    loads += 1;
                    Ok((128, 6))
                })
                .unwrap(),
            (128, 6)
        );
        assert_eq!(
            *state
                .select(off, || {
                    loads += 1;
                    Ok((0, 0))
                })
                .unwrap(),
            (0, 0)
        );
        assert_eq!(loads, 3);
        state.report = Some("prior completion");
        state.begin(&[]).unwrap();
        assert!(matches!(
            state.select(on, || Err(Error::Canceled)),
            Err(Error::Canceled)
        ));
        state.failed();
        assert!(state.report.is_none());
        assert!(state.renderer.is_none());
        assert_eq!(*state.select(off, || Ok((0, 0))).unwrap(), (0, 0));
    }
    #[test]
    fn descriptors_keep_native_batch_cfg_and_transformer_adapters_without_references() {
        for descriptor in [descriptor_base(), descriptor_sft()] {
            assert!(descriptor.capabilities.supports_prompt_batch);
            assert!(descriptor.capabilities.supports_guidance);
            assert!(descriptor.capabilities.supports_negative_prompt);
            assert!(descriptor.capabilities.conditioning.is_empty());
            assert!(descriptor.capabilities.supports_lora);
            assert!(descriptor.capabilities.supports_lokr);
            let pag_cap = descriptor
                .capabilities
                .pag
                .as_ref()
                .expect("MOSS PAG capability");
            assert_eq!(pag_cap, &moss_image_pag_capability());
            assert_eq!(pag_cap.num_blocks, 42);
            assert_eq!(pag_cap.default_layers, vec![20]);
            assert!(gen_core::registry::model_descriptor_errors(&descriptor).is_empty());
            assert!(descriptor
                .capabilities
                .validate_request(
                    descriptor.id,
                    &GenerationRequest {
                        width: 16,
                        height: 32,
                        guidance: Some(0.0),
                        ..Default::default()
                    }
                )
                .is_ok());
            let noop = GenerationRequest {
                width: 16,
                height: 32,
                features: gen_core::FeatureParams {
                    pag: Some(gen_core::PagConfig {
                        scale: 0.0,
                        layers: Some(vec![0, 20, 41]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            assert_eq!(
                descriptor
                    .capabilities
                    .resolve_pag(descriptor.id, &noop)
                    .unwrap(),
                None
            );
            let bad_layer = GenerationRequest {
                width: 16,
                height: 32,
                features: gen_core::FeatureParams {
                    pag: Some(gen_core::PagConfig {
                        scale: 2.0,
                        layers: Some(vec![42]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            assert!(descriptor
                .capabilities
                .validate_request(descriptor.id, &bad_layer)
                .is_err());
        }
        let request = GenerationRequest {
            steps: Some(8),
            ..Default::default()
        };
        assert_eq!(
            MossImageResolved::resolve(MossImageVariant::Sft, &request)
                .unwrap()
                .acceleration,
            MossImageAcceleration::Off
        );
    }

    #[test]
    fn validate_agrees_with_generate_on_edit_requests() {
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir(std::path::PathBuf::from(
            "synthetic-moss",
        )));
        let reference = gen_core::Image {
            width: 16,
            height: 16,
            pixels: vec![128; 16 * 16 * 3],
        };
        let make_edit_req = || {
            let mut req = GenerationRequest::default();
            req.extensions.moss_image_mut().edit =
                Some(gen_core::moss_image_edit::MossImageEditRequest {
                    references: vec![reference.clone()],
                    ..Default::default()
                });
            req
        };

        // Valid edit request passes generator validation policy.
        assert!(MossImage::validate_generator_request_policy(
            MossImageVariant::Sft,
            &spec,
            &make_edit_req()
        )
        .is_ok());

        // Latents output is accepted by validate (matches typed GenerationOutput::Latents).
        let mut latent_edit = make_edit_req();
        latent_edit
            .extensions
            .moss_image_mut()
            .edit
            .as_mut()
            .unwrap()
            .advanced
            .output = MossImageOutputKind::Latents;
        assert!(MossImage::validate_generator_request_policy(
            MossImageVariant::Sft,
            &spec,
            &latent_edit,
        )
        .is_ok());

        // Edit + DMD is rejected by validate (matches generate).
        let mut dmd_edit = make_edit_req();
        dmd_edit.extensions.moss_image_mut().options = Some(MossImageOptions {
            acceleration: MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            ..Default::default()
        });
        let err =
            MossImage::validate_generator_request_policy(MossImageVariant::Sft, &spec, &dmd_edit)
                .unwrap_err();
        assert!(
            matches!(err, gen_core::Error::Unsupported(_)) && err.to_string().contains("edit+DMD"),
            "expected Unsupported edit+DMD refusal, got {err}"
        );

        // Edit + SLG is rejected by validate.
        let mut slg_edit = make_edit_req();
        slg_edit.extensions.moss_image_mut().options = Some(MossImageOptions {
            slg: Some(MossSkipLayerGuidance {
                scale: 1.5,
                layers: vec![10],
                start: 0.0,
                stop: 1.0,
            }),
            ..Default::default()
        });
        let err =
            MossImage::validate_generator_request_policy(MossImageVariant::Sft, &spec, &slg_edit)
                .unwrap_err();
        assert!(
            matches!(err, gen_core::Error::Unsupported(_)) && err.to_string().contains("SLG"),
            "expected Unsupported edit+SLG refusal, got {err}"
        );

        // Edit + uncond_skip_layers is rejected by validate.
        let mut skip_edit = make_edit_req();
        skip_edit.extensions.moss_image_mut().options = Some(MossImageOptions {
            uncond_skip_layers: Some(vec![20]),
            ..Default::default()
        });
        let err =
            MossImage::validate_generator_request_policy(MossImageVariant::Sft, &spec, &skip_edit)
                .unwrap_err();
        assert!(
            matches!(err, gen_core::Error::Unsupported(_))
                && err.to_string().contains("full-layer CFG"),
            "expected Unsupported edit+skip-layers refusal, got {err}"
        );

        // Edit + conditioning is rejected by validate.
        let mut cond_edit = make_edit_req();
        cond_edit
            .conditioning
            .push(gen_core::Conditioning::Reference {
                image: reference,
                strength: None,
            });
        let err =
            MossImage::validate_generator_request_policy(MossImageVariant::Sft, &spec, &cond_edit)
                .unwrap_err();
        assert!(
            matches!(err, gen_core::Error::Unsupported(_))
                && err.to_string().contains("typed edit inputs"),
            "expected Unsupported edit+conditioning refusal, got {err}"
        );
    }

    #[test]
    fn pag_attention_perturbs_video_and_preserves_text_and_edit_reference_kv_cpu() {
        const CHILD: &str = "MOSS_PAG_ATTENTION_CPU_CHILD";
        if std::env::var(CHILD).as_deref() != Ok("1") {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "model::cpu_tests::pag_attention_perturbs_video_and_preserves_text_and_edit_reference_kv_cpu",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "CPU PAG attention child failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            use crate::pipeline::logical_f32_readback;
            use crate::transformer::{attention, edit_body_attention, rope, Geometry};
            use mlx_gen::attention::slice_axis;
            use mlx_rs::Dtype;

            let g = Geometry {
                dim: 16,
                ffn: 24,
                heads: 2,
                layers: 2,
                text: 12,
                freq: 8,
                channels: 4,
            };
            let cancel = CancelFlag::new();
            let make = |n: usize, offset: usize, shape: &[i32], dtype: Dtype| {
                let vals: Vec<f32> = (0..n)
                    .map(|i| (((i * 11 + offset) % 37) as f32 - 18.0) / 16.0)
                    .collect();
                Array::from_slice(&vals, shape).as_dtype(dtype).unwrap()
            };

            // 1. T2I sequence [video (2), text (3)], total seq = 5.
            let (video_len, text_len, seq_len) = (2_i32, 3_i32, 5_i32);
            let r = rope(1, 2, text_len, g.dim / g.heads).unwrap();
            for (qk_dtype, v_dtype) in [
                (Dtype::Bfloat16, Dtype::Bfloat16),
                (Dtype::Float32, Dtype::Bfloat16),
                (Dtype::Float32, Dtype::Float32),
            ] {
                let q = make(
                    (seq_len * g.dim) as usize,
                    1,
                    &[1, seq_len, g.dim],
                    qk_dtype,
                );
                let k = make(
                    (seq_len * g.dim) as usize,
                    5,
                    &[1, seq_len, g.dim],
                    qk_dtype,
                );
                let v = make(
                    (seq_len * g.dim) as usize,
                    13,
                    &[1, seq_len, g.dim],
                    v_dtype,
                );
                let r_cast = r.as_dtype(v_dtype).unwrap();
                let unperturbed =
                    attention(&q, &k, &v, &r_cast, &g, &cancel, false, false, None).unwrap();
                let perturbed = attention(
                    &q,
                    &k,
                    &v,
                    &r_cast,
                    &g,
                    &cancel,
                    false,
                    false,
                    Some(video_len),
                )
                .unwrap();
                assert_eq!(perturbed.shape(), &[1, seq_len, g.dim]);
                assert_eq!(perturbed.dtype(), v_dtype);
                // Video slice 0..video_len receives v_video directly (distinct from full SDPA).
                let got_video =
                    logical_f32_readback(&slice_axis(&perturbed, 1, 0, video_len).unwrap())
                        .unwrap();
                let expected_video =
                    logical_f32_readback(&slice_axis(&v, 1, 0, video_len).unwrap()).unwrap();
                let unperturbed_video =
                    logical_f32_readback(&slice_axis(&unperturbed, 1, 0, video_len).unwrap())
                        .unwrap();
                assert_eq!(got_video, expected_video);
                assert_ne!(got_video, unperturbed_video);
                // Text slice video_len..seq_len matches normal SDPA bit-for-bit.
                let got_text =
                    logical_f32_readback(&slice_axis(&perturbed, 1, video_len, text_len).unwrap())
                        .unwrap();
                let expected_text = logical_f32_readback(
                    &slice_axis(&unperturbed, 1, video_len, text_len).unwrap(),
                )
                .unwrap();
                assert_eq!(
                    got_text.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected_text
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                );
                assert!(
                    attention(&q, &k, &v, &r_cast, &g, &cancel, false, false, Some(6)).is_err()
                );
            }

            // 2. Edit body sequence [text (3), video (4)] (q_len = 7) with reference_kv (5)
            // spliced in the middle: K_all/V_all = [text_kv (3), ref_kv (5), video_kv (4)] (12).
            let head_dim = g.dim / g.heads;
            let (edit_text, edit_video, ref_len) = (3_i32, 4_i32, 5_i32);
            let q_len = edit_text + edit_video;
            for dtype in [Dtype::Bfloat16, Dtype::Float32] {
                let q = make(
                    (g.heads * q_len * head_dim) as usize,
                    3,
                    &[1, g.heads, q_len, head_dim],
                    dtype,
                );
                let k = make(
                    (g.heads * q_len * head_dim) as usize,
                    7,
                    &[1, g.heads, q_len, head_dim],
                    dtype,
                );
                let v = make(
                    (g.heads * q_len * head_dim) as usize,
                    19,
                    &[1, g.heads, q_len, head_dim],
                    dtype,
                );
                let ref_a = (
                    make(
                        (g.heads * ref_len * head_dim) as usize,
                        23,
                        &[1, g.heads, ref_len, head_dim],
                        dtype,
                    ),
                    make(
                        (g.heads * ref_len * head_dim) as usize,
                        29,
                        &[1, g.heads, ref_len, head_dim],
                        dtype,
                    ),
                );
                let ref_b = (
                    make(
                        (g.heads * ref_len * head_dim) as usize,
                        31,
                        &[1, g.heads, ref_len, head_dim],
                        dtype,
                    ),
                    make(
                        (g.heads * ref_len * head_dim) as usize,
                        41,
                        &[1, g.heads, ref_len, head_dim],
                        dtype,
                    ),
                );
                let normal_a =
                    edit_body_attention(&q, &k, &v, &ref_a, edit_text, false, None, &g, &cancel)
                        .unwrap();
                let normal_b =
                    edit_body_attention(&q, &k, &v, &ref_b, edit_text, false, None, &g, &cancel)
                        .unwrap();
                let pert_a =
                    edit_body_attention(&q, &k, &v, &ref_a, edit_text, true, None, &g, &cancel)
                        .unwrap();
                let pert_b =
                    edit_body_attention(&q, &k, &v, &ref_b, edit_text, true, None, &g, &cancel)
                        .unwrap();
                assert_eq!(pert_a.shape(), &[1, g.heads, q_len, head_dim]);
                assert_eq!(pert_a.dtype(), dtype);

                // Unperturbed block retains full reference KV attention on both text and video.
                assert_ne!(
                    logical_f32_readback(&slice_axis(&normal_a, 2, edit_text, edit_video).unwrap())
                        .unwrap(),
                    logical_f32_readback(&slice_axis(&normal_b, 2, edit_text, edit_video).unwrap())
                        .unwrap()
                );

                // Perturbed block preserves Q_text over [text_kv, reference_kv, video_kv]...
                let pert_text_a =
                    logical_f32_readback(&slice_axis(&pert_a, 2, 0, edit_text).unwrap()).unwrap();
                let norm_text_a =
                    logical_f32_readback(&slice_axis(&normal_a, 2, 0, edit_text).unwrap()).unwrap();
                let pert_text_b =
                    logical_f32_readback(&slice_axis(&pert_b, 2, 0, edit_text).unwrap()).unwrap();
                assert_eq!(
                    pert_text_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    norm_text_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert_ne!(pert_text_a, pert_text_b);

                // ...and replaces Q_video with exact target-length V_video (independent of ref_kv).
                let pert_vid_a =
                    logical_f32_readback(&slice_axis(&pert_a, 2, edit_text, edit_video).unwrap())
                        .unwrap();
                let pert_vid_b =
                    logical_f32_readback(&slice_axis(&pert_b, 2, edit_text, edit_video).unwrap())
                        .unwrap();
                let expected_vid =
                    logical_f32_readback(&slice_axis(&v, 2, edit_text, edit_video).unwrap())
                        .unwrap();
                assert_eq!(pert_vid_a, expected_vid);
                assert_eq!(pert_vid_b, expected_vid);
            }
        });
    }
}

#[cfg(test)]
mod review_lifecycle_tests {
    use super::*;
    #[test]
    fn cached_renderer_request_boundary_rejects_replaced_or_removed_adapter() {
        for remove in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("adapter.safetensors");
            std::fs::write(&path, b"original adapter source").unwrap();
            let pins = [gen_core::PinnedWeightsFile::pin(&path).unwrap()];
            let mut state: AttemptState<u8, ()> = AttemptState {
                renderer: Some((MossImageAcceleration::Off, 7)),
                report: Some(()),
                apply_reports: vec![],
            };
            state.begin(&pins).unwrap();
            assert_eq!(
                *state
                    .select(MossImageAcceleration::Off, || panic!(
                        "warm mode must reuse its renderer"
                    ))
                    .unwrap(),
                7
            );
            state.report = Some(());
            if remove {
                std::fs::remove_file(&path).unwrap();
            } else {
                std::fs::write(&path, b"replaced adapter source").unwrap();
            }
            assert!(
                state.begin(&pins).is_err(),
                "cached renderer accepted changed adapter, remove={remove}"
            );
            assert!(state.report.is_none());
            assert!(state.renderer.is_none());
        }
    }
}

#[cfg(test)]
mod nag_capability_tests {
    use super::*;

    #[test]
    fn routes_advertise_nag_with_cfg_off_and_refuse_it_with_cfg_or_pag() {
        let request = |guidance: Option<f32>, phi: f32| GenerationRequest {
            prompt: "a fox".into(),
            guidance,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    phi,
                    tau: 2.5,
                    alpha: 0.25,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let nag = gen_core_moss_image::moss_image::moss_image_nag_capability();
        for desc in [descriptor_base(), descriptor_sft()] {
            let caps = &desc.capabilities;
            assert_eq!(caps.nag.as_ref(), Some(&nag), "{}", desc.id);
            assert!(caps
                .resolve_nag(&request(Some(1.0), 4.0))
                .unwrap()
                .is_some());
            assert!(caps
                .resolve_nag(&request(Some(1.0), 0.0))
                .unwrap()
                .is_none());
            assert!(matches!(
                caps.resolve_nag(&request(None, 4.0)),
                Err(gen_core::Error::Msg(_))
            ));
            let mut with_pag = request(Some(1.0), 4.0);
            with_pag.features.pag = Some(gen_core::PagConfig {
                scale: 2.0,
                ..Default::default()
            });
            assert!(caps.resolve_nag(&with_pag).is_err());
        }
    }

    #[test]
    fn turbo_nag_defaults_to_the_turbo_cfg_off_and_still_refuses_explicit_cfg() {
        let request = |acceleration, guidance: Option<f32>| GenerationRequest {
            prompt: "a fox".into(),
            guidance,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            extensions: gen_core::FamilyExtensions {
                moss_image: Some(gen_core::MossImageExtension::from_options(
                    MossImageOptions {
                        acceleration,
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
            ..Default::default()
        };
        for desc in [descriptor_base(), descriptor_sft()] {
            assert_eq!(
                desc.capabilities.nag_selected_default,
                Some(MOSS_IMAGE_NAG_SELECTED_DEFAULT),
                "{}",
                desc.id
            );
        }
        let sft = descriptor_sft();
        let caps = &sft.capabilities;
        for turbo in [
            MossImageAcceleration::Turbo4Fp32,
            MossImageAcceleration::Turbo4Bf16,
            MossImageAcceleration::Turbo8Bf16,
            MossImageAcceleration::Turbo8Fp32,
        ] {
            // The turbo flow's own default is CFG off, so NAG needs no `guidance`.
            let omitted = request(turbo, None);
            assert_eq!(
                MossImageResolved::resolve(MossImageVariant::Sft, &omitted)
                    .unwrap()
                    .guidance,
                1.0
            );
            assert!(caps.resolve_nag(&omitted).unwrap().is_some(), "{turbo:?}");
            caps.validate_request(sft.id, &omitted).unwrap();
            assert!(caps
                .resolve_nag(&request(turbo, Some(1.0)))
                .unwrap()
                .is_some());
            // An explicit CFG scale is still refused.
            assert!(
                matches!(
                    caps.resolve_nag(&request(turbo, Some(3.0))),
                    Err(gen_core::Error::Msg(_))
                ),
                "{turbo:?}"
            );
        }
        // Ordinary sampling defaults to the published scale 3 and DMD to no guidance: both refuse.
        for other in [
            MossImageAcceleration::Off,
            MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
        ] {
            assert!(matches!(
                caps.resolve_nag(&request(other, None)),
                Err(gen_core::Error::Msg(_))
            ));
        }
    }

    /// `MossImage` loads weights at construction, so the override's shared law is checked against
    /// both MLX descriptors' declared capabilities: an edit prices its typed references.
    #[test]
    fn nag_edit_prices_typed_references_with_the_mlx_descriptors() {
        let side = 2048u32;
        let mut req = GenerationRequest {
            prompt: "make it night".into(),
            width: 1024,
            height: 1024,
            count: 1,
            guidance: Some(1.0),
            ..Default::default()
        };
        req.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        });
        req.extensions.moss_image = Some(gen_core::MossImageExtension::from_edit(
            gen_core::moss_image_edit::MossImageEditRequest {
                references: vec![
                    gen_core::Image {
                        width: side,
                        height: side,
                        pixels: vec![0; (side * side * 3) as usize],
                    };
                    4
                ],
                reference_max_edge: 2048,
                ..Default::default()
            },
        ));
        let workspace = gen_core_moss_image::moss_image::MOSS_IMAGE_NAG_WORKSPACE;
        for (variant, desc) in [
            (MossImageVariant::Base, descriptor_base()),
            (MossImageVariant::Sft, descriptor_sft()),
        ] {
            assert_eq!(
                request_nag_workspace_bytes(variant, &desc.capabilities, &req).unwrap(),
                Some(workspace.incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 65_536)),
                "{}",
                desc.id
            );
        }
    }
}
