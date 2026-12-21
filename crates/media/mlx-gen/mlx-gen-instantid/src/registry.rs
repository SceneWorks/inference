//! Registered `RouteRecord` and `Generator` wrapper for MLX InstantID (`instantid`)
//! (`SW-6982`, `REG-6`, `PIPE-18`).

use std::cell::RefCell;

use mlx_gen::{
    curated_sampler_names, curated_scheduler_names, gen_core, Conditioning, ConditioningKind,
    GenerationOutput, GenerationRequest, Generator, LoadSpec, Modality, ModelDescriptor, Progress,
    WeightsSource,
};

use crate::model::{
    InstantId, InstantIdPaths, InstantIdRequest, DEFAULT_CONTROLNET_SCALE, DEFAULT_IP_SCALE,
    SIZE_MULTIPLE,
};

pub(crate) fn route_instantid() -> gen_core::RouteRecord {
    let mut samplers = curated_sampler_names();
    if !samplers.contains(&"euler_ancestral") {
        samplers.push("euler_ancestral");
    }
    let schedulers = curated_scheduler_names();

    gen_core::RouteRecord {
        route_id: "instantid",
        family: "instantid",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![
                    gen_core::TextEncoderDeclaration::new("clip_l", Some(77)),
                    gen_core::TextEncoderDeclaration::new("clip_bigg", Some(77)),
                ],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::RequiresReference,
                supports_negative_prompt: true,
                modules: vec!["instantid_resampler", "instantid_identitynet", "arcface"],
                module_specs: vec![crate::model::instantid_module_spec()],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers,
                schedulers,
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            // NAG guides the U-Net text cross-attention; the face IP tokens and the IdentityNet /
            // OpenPose ControlNets stay unguided.
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("sdxl_unet_instantid").with_nag(
                    gen_core::NagCapability::new(5.0, 1.0)
                        .with_workspace(mlx_gen_sdxl::SDXL_NAG_WORKSPACE),
                ),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("sdxl_vae"),
                output_latent_space: Some(&gen_core::SDXL_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                tiling_law: Some(&gen_core::KL2D_SDXL_TILING_LAW),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::BaseDenoiserOnly,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "instantid-mlx",
                "unet",
                gen_core::adapter_routing::families::sdxl_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::ConditioningEncode,
                        ["clip_l", "clip_bigg", "arcface", "instantid_resampler"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["sdxl_unet", "instantid_identitynet"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["sdxl_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[gen_core::Quant::Q4, gen_core::Quant::Q8],
                requires_identity_overlay: true,
                requires_control_overlay: true,
                plan: Some(crate::weight_plan::instantid_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 256,
            max_size: 2048,
            size_floor: gen_core::SizeFloor::RangeCheckedOnGridArea {
                multiple: SIZE_MULTIPLE,
                max_cells: u32::MAX,
            },
            ..Default::default()
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 4,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(30),
            guidance: Some(5.0),
            strength: Some(DEFAULT_IP_SCALE),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load_instantid),
    }
}

pub fn descriptor() -> ModelDescriptor {
    route_instantid().compute_descriptor()
}

struct InstantIdGenerator {
    descriptor: ModelDescriptor,
    adapter_count: usize,
    model: RefCell<InstantId>,
    memory: Option<(
        gen_core::MemoryProviderContract,
        gen_core::MemoryNumericTier,
        crate::memory_strategy::InstantIdMemoryIdentity,
    )>,
}

impl Generator for InstantIdGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory.as_ref().map(|(contract, _, _)| contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        match &self.memory {
            Some((contract, tier, identity)) => {
                crate::memory_strategy::safety_check(contract, *tier, identity, context)
            }
            None if context.selection.strategy == gen_core::MemoryStrategy::Resident
                && !self.model.borrow().is_staged_residency() =>
            {
                gen_core::MemorySafetyDecision::Accept
            }
            None => gen_core::MemorySafetyDecision::Reject {
                reason: "InstantID requires a load admitted with a memory context".into(),
            },
        }
    }

    fn prepare_memory_execution(
        &self,
        request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some((_, _, identity)) = &self.memory else {
            if self.model.borrow().is_staged_residency() {
                return Err(gen_core::Error::Unsupported(
                    "InstantID staged execution requires request-scoped memory admission".into(),
                ));
            }
            return Ok(None);
        };
        let req = InstantIdRequest {
            width: request.width,
            height: request.height,
            use_pid: request.use_pid(),
            ..Default::default()
        };
        self.model
            .borrow_mut()
            .prepare_memory_execution(
                context,
                identity,
                &req,
                crate::memory_strategy::InstantIdRoute::Identity,
            )
            .map(Some)
            .map_err(gen_core::Error::from)
    }

    /// The shared SDXL long-prompt chunker reads up to `77 x windows` caption rows on both NAG
    /// captions: the exact window count while the tokenizer is resident, else the same chunk law
    /// over a byte bound on each caption's ids.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        instantid_nag_workspace_bytes(&self.descriptor, req, |prompt, negative| {
            self.model.borrow().common_window_count(prompt, negative)
        })
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        let mut progress = |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
        mlx_gen::image_execution::complete_image_report_attempt(
            &self.descriptor,
            &req.cancel,
            || {
                mlx_gen::image_execution::choice(
                    "instantid.route",
                    gen_core::generator::ExecutionFact::resolved(self.descriptor.id),
                );
                if self.adapter_count != 0 {
                    mlx_gen::image_execution::unavailable(
                        "instantid_adapter_application_unobserved",
                        "loaded SDXL adapters have no per-target application report on this route",
                        "loaded_adapter_application",
                    );
                }
                self.generate_with_report(req, &mut progress)
            },
        )
    }

    fn generate_with_report(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let output = self.generate(request, on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = nag_execution_report(&self.descriptor, request)?;
        Ok(report)
    }

    fn validate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        self.descriptor
            .capabilities
            .validate_request(self.descriptor.id, request)?;
        if request.prompt.trim().is_empty() {
            return Err(gen_core::Error::Msg(
                "instantid: prompt must not be empty".into(),
            ));
        }
        if !request.width.is_multiple_of(SIZE_MULTIPLE)
            || !request.height.is_multiple_of(SIZE_MULTIPLE)
        {
            return Err(gen_core::Error::Msg(format!(
                "instantid: width/height must be multiples of {SIZE_MULTIPLE}"
            )));
        }
        match request.conditioning.as_slice() {
            [Conditioning::Reference { .. }] => Ok(()),
            _ => Err(gen_core::Error::Unsupported(
                "instantid requires exactly one Reference face conditioning image".into(),
            )),
        }
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(request)?;
        let (reference, strength) = match request.conditioning.as_slice() {
            [Conditioning::Reference { image, strength }] => (image, *strength),
            _ => unreachable!("validated above"),
        };
        let defaults = InstantIdRequest::default();
        let steps = request.steps.map(|s| s as usize).unwrap_or(defaults.steps);
        let guidance = request.guidance.unwrap_or(defaults.guidance);
        let ip_adapter_scale = strength.unwrap_or(DEFAULT_IP_SCALE);
        let controlnet_scale = request.control_scale.unwrap_or(DEFAULT_CONTROLNET_SCALE);
        let base_seed = request.seed.unwrap_or(0);
        let nag = self.descriptor.capabilities.resolve_nag(request)?.cloned();
        let mut model = self.model.borrow_mut();
        let mut images = Vec::with_capacity(request.count as usize);
        for idx in 0..request.count {
            let id_req = InstantIdRequest {
                prompt: request.prompt.clone(),
                negative: request.negative_prompt.clone().unwrap_or_default(),
                width: request.width,
                height: request.height,
                steps,
                guidance,
                ip_adapter_scale,
                controlnet_scale,
                openpose_scale: defaults.openpose_scale,
                sampler: request.sampler.as_deref().map(str::to_owned),
                scheduler: request.scheduler.as_deref().map(str::to_owned),
                seed: base_seed.wrapping_add(idx as u64),
                use_pid: request.use_pid(),
                cancel: request.cancel.clone(),
                nag: nag.clone(),
            };
            images.push(
                model
                    .generate(&id_req, reference, on_progress)
                    .map_err(gen_core::Error::from)?,
            );
        }
        Ok(GenerationOutput::Images(images))
    }
}

/// Extra live bytes an active NAG InstantID request adds: both captions at `77 x` the common CLIP
/// window count, from `exact` (the resident tokenizer's chunk law) or, when that returns `None`,
/// from [`gen_core_family::sdxl_nag::clip_text_window_bound`].
fn instantid_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    exact: impl FnOnce(&str, &str) -> Option<mlx_gen::Result<usize>>,
) -> gen_core::Result<Option<u64>> {
    gen_core_family::sdxl_nag::clip_windowed_nag_workspace_bytes(
        &descriptor.capabilities,
        req,
        &req.prompt,
        |prompt, negative| {
            exact(prompt, negative).map(|windows| {
                windows
                    .map(|windows| windows as u64)
                    .map_err(gen_core::Error::from)
            })
        },
    )
}

/// The NAG receipt of one InstantID render: the resolved settings over the executed steps.
fn nag_execution_report(
    descriptor: &ModelDescriptor,
    request: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    let steps = request
        .steps
        .map(|steps| steps as usize)
        .unwrap_or(InstantIdRequest::default().steps);
    Ok(descriptor
        .capabilities
        .resolve_nag(request)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps as u32)))
}

fn resolve_instantid_paths(
    spec: &LoadSpec,
) -> gen_core::Result<(InstantIdPaths, std::path::PathBuf)> {
    spec.validate_prepared_file_pins()?;
    gen_core::reject_unknown_components(spec, &[], "instantid")?;
    if !spec.extra_controls.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "instantid generator route does not support extra_controls (OpenPose pose conditioning is not wired on this route)"
                .into(),
        ));
    }
    let sdxl_base = match &spec.weights {
        WeightsSource::Dir(root) => root.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "instantid requires an SDXL snapshot directory".into(),
            ));
        }
    };
    let identitynet = spec.control.clone().ok_or_else(|| {
        gen_core::Error::Unsupported(
            "instantid requires spec.control (IdentityNet ControlNet)".into(),
        )
    })?;
    let ip_adapter = match spec
        .ip_adapter
        .as_ref()
        .or_else(|| spec.identity.as_ref().and_then(|id| id.encoder.as_ref()))
    {
        Some(WeightsSource::File(p) | WeightsSource::Dir(p)) => p.clone(),
        None => {
            return Err(gen_core::Error::Unsupported(
                "instantid requires spec.ip_adapter or spec.identity.encoder".into(),
            ));
        }
    };
    let face_dir = match spec.identity.as_ref().and_then(|id| id.face_dir.as_ref()) {
        Some(WeightsSource::Dir(p) | WeightsSource::File(p)) => p.clone(),
        None => {
            return Err(gen_core::Error::Msg(
                "instantid requires spec.identity.face_dir (face analysis weights directory)"
                    .into(),
            ));
        }
    };
    let paths = InstantIdPaths {
        sdxl_base,
        identitynet,
        ip_adapter,
        adapters: spec.adapters.clone(),
    };
    Ok((paths, face_dir))
}

fn apply_registered_quant(
    model: InstantId,
    quant: Option<gen_core::Quant>,
) -> gen_core::Result<InstantId> {
    match quant {
        None => Ok(model),
        Some(gen_core::Quant::Q4) => model.quantize(4).map_err(gen_core::Error::from),
        Some(gen_core::Quant::Q8) => model.quantize(8).map_err(gen_core::Error::from),
        Some(other) => Err(gen_core::Error::Unsupported(format!(
            "InstantID does not support {other:?}"
        ))),
    }
}

pub fn load_instantid(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let (paths, face_dir) = resolve_instantid_paths(spec)?;
    let adapter_count = paths.adapters.len();
    let mut model = if spec.offload_policy.is_sequential() {
        InstantId::load_staged(&paths)
    } else if spec.load_shape == gen_core::LoadShape::DeferredMaterialization {
        return Err(gen_core::Error::Unsupported(
            "InstantID deferred materialization requires sequential offload".into(),
        ));
    } else {
        InstantId::load(&paths)
    }
    .map_err(gen_core::Error::from)?;
    model = apply_registered_quant(model, spec.quantize)?;
    model = model
        .with_face_paths(
            &face_dir.join("scrfd_10g.safetensors"),
            &face_dir.join("arcface_iresnet100.safetensors"),
        )
        .map_err(gen_core::Error::from)?;
    if let Some(pid) = &spec.pid {
        model = model.with_pid(pid).map_err(gen_core::Error::from)?;
    }
    Ok(Box::new(InstantIdGenerator {
        descriptor: descriptor(),
        adapter_count,
        model: RefCell::new(model),
        memory: None,
    }))
}

fn validate_registered_memory_identity(
    spec: &LoadSpec,
    identity: &crate::memory_strategy::InstantIdMemoryIdentity,
) -> gen_core::Result<()> {
    if identity.route != crate::memory_strategy::InstantIdRoute::Identity || identity.face_restore {
        return Err(gen_core::Error::Unsupported(
            "registered InstantID executes only the identity route without face restoration".into(),
        ));
    }
    if identity.adapter_count != spec.adapters.len() || identity.use_pid != spec.pid.is_some() {
        return Err(gen_core::Error::Unsupported(
            "InstantID memory identity must match the registered adapter and decoder composition"
                .into(),
        ));
    }
    Ok(())
}

/// Load the registered wrapper through the same request-scoped admission and
/// phase execution used by the product's InstantID path.
pub fn load_instantid_with_memory_context(
    spec: &LoadSpec,
    identity: crate::memory_strategy::InstantIdMemoryIdentity,
    context: gen_core::MemoryRunContext,
) -> gen_core::Result<Box<dyn Generator>> {
    validate_registered_memory_identity(spec, &identity)?;
    let (paths, face_dir) = resolve_instantid_paths(spec)?;
    let tier = context.selection.tier;
    if spec.quantize.is_some() && spec.quantize != tier.quant {
        return Err(gen_core::Error::Unsupported(
            "InstantID load quant does not match the admitted tier".into(),
        ));
    }
    let offload = if context.load_shape == gen_core::LoadShape::DeferredMaterialization
        || matches!(
            context.selection.strategy,
            gen_core::MemoryStrategy::StagedResidency
                | gen_core::MemoryStrategy::BoundedTransformerResidency
        ) {
        gen_core::OffloadPolicy::Sequential
    } else {
        gen_core::OffloadPolicy::Resident
    };
    let contract = crate::memory_strategy::provider_contract_for_paths_with_load_shape(
        &paths,
        tier,
        offload,
        context.load_shape,
    );
    let adapter_count = paths.adapters.len();
    let mut model = InstantId::load_with_memory_context(&paths, tier, identity.clone(), context)
        .map_err(gen_core::Error::from)?;
    model = apply_registered_quant(model, tier.quant)?;
    model = model
        .with_face_paths(
            &face_dir.join("scrfd_10g.safetensors"),
            &face_dir.join("arcface_iresnet100.safetensors"),
        )
        .map_err(gen_core::Error::from)?;
    if let Some(pid) = &spec.pid {
        model = model.with_pid(pid).map_err(gen_core::Error::from)?;
    }
    Ok(Box::new(InstantIdGenerator {
        descriptor: descriptor(),
        adapter_count,
        model: RefCell::new(model),
        memory: Some((contract, tier, identity)),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::IdentityWeights;

    fn base_spec() -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/tmp/sdxl".into()))
            .with_control(WeightsSource::Dir("/tmp/identitynet".into()))
            .with_ip_adapter(WeightsSource::File("/tmp/ip-adapter.safetensors".into()));
        spec.identity = Some(IdentityWeights {
            encoder: None,
            eva: None,
            face_dir: Some(WeightsSource::Dir("/tmp/face".into())),
        });
        spec
    }

    #[test]
    fn admitted_loader_rejects_unimplemented_identity_compositions_before_loading() {
        use crate::memory_strategy::{
            InstantIdMemoryIdentity, InstantIdRoute, REQUEST_EVIDENCE_REVISION,
        };
        use gen_core::{MemoryBehaviorRoute, MemoryMode, MemoryStrategy};
        let spec = base_spec();
        let tier = crate::memory_strategy::dense_numeric_tier();
        let contract = crate::memory_strategy::provider_contract(tier);
        for (route, face_restore) in [
            (InstantIdRoute::Angle, false),
            (InstantIdRoute::Pose, false),
            (InstantIdRoute::Identity, true),
        ] {
            let identity = InstantIdMemoryIdentity {
                route,
                face_restore,
                adapter_count: 0,
                use_pid: false,
                artifact_fingerprint: "test-artifact".into(),
            };
            let mut context = gen_core::standard_memory_behavior_context(
                &contract,
                MemoryStrategy::Resident,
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
            context.evidence_revision = REQUEST_EVIDENCE_REVISION.into();
            let error = load_instantid_with_memory_context(&spec, identity, context)
                .err()
                .expect("unsupported composition");
            assert!(
                error.to_string().contains("only the identity route"),
                "{error}"
            );
        }
    }

    #[test]
    fn admitted_staged_load_checks_the_actual_requested_quant() {
        use crate::memory_strategy::{
            InstantIdMemoryIdentity, InstantIdRoute, REQUEST_EVIDENCE_REVISION,
        };
        use gen_core::{MemoryBehaviorRoute, MemoryMode, MemoryStrategy};
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("unet")).unwrap();
        std::fs::write(
            root.path().join("unet/config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let mut spec = base_spec().with_offload_policy(gen_core::OffloadPolicy::Sequential);
        spec.weights = WeightsSource::Dir(root.path().to_path_buf());
        let tier = gen_core::MemoryNumericTier {
            quant: Some(gen_core::Quant::Q4),
            ..crate::memory_strategy::dense_numeric_tier()
        };
        let (paths, _) = resolve_instantid_paths(&spec).unwrap();
        let contract = crate::memory_strategy::provider_contract_for_paths_with_load_shape(
            &paths,
            tier,
            spec.offload_policy,
            spec.load_shape,
        );
        let identity = InstantIdMemoryIdentity {
            route: InstantIdRoute::Identity,
            adapter_count: 0,
            use_pid: false,
            face_restore: false,
            artifact_fingerprint: "test-artifact".into(),
        };
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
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
        context.evidence_revision = REQUEST_EVIDENCE_REVISION.into();
        let error = load_instantid_with_memory_context(&spec, identity, context)
            .err()
            .expect("crossed packed quant must refuse");
        assert!(error.to_string().contains("pre-quantized Q8"), "{error}");
    }

    #[test]
    fn registered_sequential_loader_defers_all_weight_reads() {
        let registry = crate::provider_registry().unwrap();
        // Missing fixture files distinguish an actual phase-staged load from an eager one.
        let spec = base_spec().with_offload_policy(gen_core::OffloadPolicy::Sequential);
        assert!(registry.load("instantid", &spec).is_ok());
        assert!(registry.load("instantid", &base_spec()).is_err());
    }

    #[test]
    fn declared_calibration_contract_covers_the_native_optimized_load_shape() {
        let registry = crate::provider_registry().unwrap();
        let spec = base_spec()
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization)
            .with_offload_policy(gen_core::OffloadPolicy::Sequential);
        let contract = registry
            .weights_free_memory_contract("instantid", &spec)
            .unwrap()
            .unwrap();
        assert_eq!(
            contract.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        );
        assert!(matches!(
            contract
                .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                .map(|capability| &capability.support),
            Some(gen_core::MemoryStrategySupport::Implemented)
        ));
        assert!(contract.calibration.is_some());
    }

    #[test]
    fn load_instantid_rejects_missing_face_dir_before_loading_weights() {
        let mut no_identity = base_spec();
        no_identity.identity = None;
        let err = load_instantid(&no_identity)
            .err()
            .expect("must fail closed");
        assert!(
            err.to_string().contains("face_dir"),
            "expected face_dir diagnostic, got: {err}"
        );

        let mut no_face_dir = base_spec();
        no_face_dir.identity = Some(IdentityWeights {
            encoder: Some(WeightsSource::File("/tmp/ip-adapter.safetensors".into())),
            eva: None,
            face_dir: None,
        });
        let err = load_instantid(&no_face_dir)
            .err()
            .expect("must fail closed");
        assert!(
            err.to_string().contains("face_dir"),
            "expected face_dir diagnostic, got: {err}"
        );
    }

    #[test]
    fn load_instantid_rejects_non_empty_extra_controls() {
        let mut spec = base_spec();
        spec.extra_controls
            .push(WeightsSource::Dir("/tmp/openpose".into()));
        let err = load_instantid(&spec)
            .err()
            .expect("must reject extra_controls");
        assert!(
            matches!(err, gen_core::Error::Unsupported(_))
                && err.to_string().contains("extra_controls"),
            "expected Unsupported extra_controls error, got: {err:?}"
        );
    }

    /// InstantID guides its text cross-attention with NAG (CFG off); the face IP tokens and the
    /// IdentityNet stay unguided. An inactive setting is the ordinary path; CFG and PAG refuse it.
    /// Mirrors `candle-gen-instantid`.
    #[test]
    fn instantid_declares_nag_and_reports_it_only_when_active() {
        use gen_core::{FeatureParams, NagConfig, PagConfig};
        let d = descriptor();
        let capability = d.capabilities.nag.expect("instantid declares NAG");
        assert_eq!(
            (capability.default_guidance, capability.cfg_off_guidance),
            (5.0, 1.0)
        );
        assert_eq!(capability.workspace, Some(mlx_gen_sdxl::SDXL_NAG_WORKSPACE));
        let guided = |guidance: Option<f32>| GenerationRequest {
            prompt: "a portrait".into(),
            guidance,
            steps: Some(6),
            features: FeatureParams {
                nag: Some(NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let request = guided(Some(1.0));
        let report = nag_execution_report(&d, &request).unwrap().unwrap();
        assert_eq!(report.active_steps, 6);
        assert!(d.capabilities.resolve_nag(&guided(None)).is_err());
        let mut pag = guided(Some(1.0));
        pag.features.pag = Some(PagConfig {
            scale: 1.5,
            ..Default::default()
        });
        assert!(d.capabilities.resolve_nag(&pag).is_err());
        let mut off = guided(Some(1.0));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        assert!(nag_execution_report(&d, &off).unwrap().is_none());
    }

    /// SW-7522: the shared SDXL long-prompt chunker windows the prompt and the NAG negative to one
    /// count, so both captions price `77 x windows` rows: the resident tokenizer's exact count, else
    /// the byte bound, and exactly the one-window default for a prompt that fits. Mirrors
    /// `candle-gen-instantid`.
    #[test]
    fn instantid_nag_price_follows_the_long_prompt_window_count() {
        use gen_core::{FeatureParams, Image, NagConfig, NagRequestShape};
        let d = descriptor();
        let request = |prompt: &str, nag: Option<NagConfig>| GenerationRequest {
            prompt: prompt.into(),
            width: 1024,
            height: 1024,
            count: 1,
            guidance: Some(1.0),
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![0; 64 * 64 * 3],
                },
                strength: None,
            }],
            features: FeatureParams {
                nag,
                ..Default::default()
            },
            ..Default::default()
        };
        let active = |negative: &str| NagConfig {
            negative_prompt: negative.into(),
            ..Default::default()
        };
        let at = |req: &GenerationRequest, rows: u64| {
            gen_core::nag_request_workspace_bytes(
                &d.capabilities,
                req,
                NagRequestShape::of(req)
                    .with_positive_tokens(rows)
                    .with_negative_tokens(rows),
            )
            .unwrap()
        };
        let long = vec!["a"; 300].join(" ");

        // A 300-token prompt: four windows, 308 rows on both captions.
        let req = request(&long, Some(active("blurry")));
        let mut seen = None;
        let exact = instantid_nag_workspace_bytes(&d, &req, |prompt, negative| {
            seen = Some((prompt.to_owned(), negative.to_owned()));
            Some(Ok(4))
        })
        .unwrap();
        assert_eq!(seen, Some((long.clone(), "blurry".to_owned())));
        assert_eq!(exact, at(&req, 308));
        assert!(exact > at(&req, 77));
        // Released tokenizer: the byte bound, never below the exact count.
        let bound = instantid_nag_workspace_bytes(&d, &req, |_, _| None).unwrap();
        let windows = gen_core_family::sdxl_nag::clip_text_window_bound(&[&long, "blurry"], 77);
        assert_eq!(bound, at(&req, 77 * windows));
        assert!(bound >= exact);

        // A negative longer than the prompt drives the count.
        let req = request("a portrait", Some(active(&long)));
        assert_eq!(
            instantid_nag_workspace_bytes(&d, &req, |_, _| Some(Ok(4))).unwrap(),
            at(&req, 308)
        );

        // A prompt that fits prices exactly the old one-window default.
        let req = request("a portrait", Some(active("blurry")));
        let default =
            gen_core::nag_request_workspace_bytes(&d.capabilities, &req, NagRequestShape::of(&req))
                .unwrap();
        assert_eq!(
            instantid_nag_workspace_bytes(&d, &req, |_, _| Some(Ok(1))).unwrap(),
            default
        );
        assert_eq!(
            instantid_nag_workspace_bytes(&d, &req, |_, _| None).unwrap(),
            default
        );

        // Inactive NAG prices nothing and counts no window; a count error is returned.
        let mut off = request(&long, Some(active("blurry")));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        for req in [request(&long, None), off] {
            assert_eq!(
                instantid_nag_workspace_bytes(&d, &req, |_, _| panic!("no window counted"))
                    .unwrap(),
                None
            );
        }
        let req = request("a portrait", Some(active("blurry")));
        assert!(instantid_nag_workspace_bytes(&d, &req, |_, _| {
            Some(Err(mlx_gen::Error::Msg("tokenizer".into())))
        })
        .is_err());
    }
}
