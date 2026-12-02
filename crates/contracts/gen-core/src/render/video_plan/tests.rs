use super::*;
use crate::generator::CompletedGeneration;
use crate::{
    Capabilities, GenerationOutput, Generator, Image, Modality, ModelRegistration, OffloadPolicy,
    Progress, ProviderRegistryBuilder, WeightsSource,
};
use std::cell::Cell;

fn descriptor() -> ModelDescriptor {
    ModelDescriptor {
        id: "video_layout_test",
        backend: "mock",
        family: "test",
        modality: Modality::Video,
        capabilities: Capabilities::default(),
        encoder_contract: None,
        denoiser_output_latent_space: None,
        control_kinds: None,
        required_components: &[],
    }
}
fn request() -> GenerationRequest {
    GenerationRequest {
        width: 16,
        height: 8,
        frames: Some(5),
        fps: Some(8),
        conditioning: vec![Conditioning::Reference {
            image: Image {
                width: 2,
                height: 1,
                pixels: vec![43; 6],
            },
            strength: Some(1.0),
        }],
        ..Default::default()
    }
}
fn compile(_: &LoadSpec, req: &GenerationRequest) -> Result<Option<VideoPlanLayout>> {
    let geometry = MemoryGeometry {
        width: req.width,
        height: req.height,
        frames: 5,
        batch: 1,
        reference_count: 1,
    };
    Ok(Some(VideoPlanLayout {
        retained_allocations: vec![],
        packed_components: vec![],
        output_conversion: VideoOutputConversion {
            device_bytes: 700,
            host_bytes: 500,
        },
        output: geometry,
        admission: geometry,
        domain: MemoryBudgetDomain::DeviceVram,
        references: vec![VideoReferenceLayout {
            role: "start",
            width: req.width,
            height: req.height,
            frames: 1,
        }],
        phases: vec![VideoPhaseLayout {
            identity: RenderPhaseIdentity {
                pass: 0,
                phase: 0,
                geometry,
            },
            latent_frames: 2,
            latent_bytes: 256,
            retained_bytes: 64,
            decoded_host_bytes: 0,
            decoded_tensor_bytes: 350,
            decoded_frames: 5,
            decode_chunk_frames: 5,
            source: 0..5,
            history_frames: 0,
        }],
    }))
}
fn registry() -> crate::ProviderRegistry {
    ProviderRegistryBuilder::new()
        .register_generator(ModelRegistration {
            descriptor,
            load: |s| Ok(Box::new(Mock::new(s))),
            footprint: None,
        })
        .register_video_plan(VideoPlanRegistration {
            provider_id: descriptor().id,
            compile,
        })
        .build()
        .unwrap()
}
struct Mock {
    desc: ModelDescriptor,
    load: RenderLoadBinding,
    forward_calls: Cell<u32>,
    latent_frames: u32,
    output_case: usize,
    contract: Option<crate::MemoryProviderContract>,
}
impl Mock {
    fn new(spec: &LoadSpec) -> Self {
        Self {
            desc: descriptor(),
            load: RenderLoadBinding::from_video_spec(spec),
            forward_calls: Cell::new(0),
            latent_frames: 2,
            output_case: 0,
            contract: None,
        }
    }
}
impl Generator for Mock {
    fn memory_strategy_contract(&self) -> Option<&crate::MemoryProviderContract> {
        self.contract.as_ref()
    }
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }
    fn video_load_binding(&self) -> Option<&RenderLoadBinding> {
        Some(&self.load)
    }
    fn video_plan_resident_weight_bytes(&self, _: &VideoRenderPlan) -> Option<u64> {
        Some(64)
    }
    fn video_memory_evidence_tier(
        &self,
        _: &VideoRenderPlan,
        _: &GenerationRequest,
    ) -> Result<Option<crate::MemoryNumericTier>> {
        Ok(Some(crate::MemoryNumericTier {
            precision: crate::Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        }))
    }
    fn project_video_memory_context(
        &self,
        _: &VideoRenderPlan,
        _: &GenerationRequest,
        context: &mut MemoryRunContext,
    ) -> Result<bool> {
        context.evidence_revision = "mock provider".into();
        Ok(true)
    }
    fn validate(&self, _: &GenerationRequest) -> Result<()> {
        Ok(())
    }
    fn generate(
        &self,
        _: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        self.forward_calls.set(self.forward_calls.get() + 1);
        on_progress(Progress::Decoding);
        let mut frame = Image {
            width: 16,
            height: 8,
            pixels: vec![0; 16 * 8 * 3],
        };
        let mut fps = 8;
        let mut count = 5;
        match self.output_case {
            1 => return Ok(GenerationOutput::Images(vec![frame])),
            2 => frame.width = 8,
            3 => {
                frame.pixels.pop();
            }
            4 => count = 4,
            5 => fps = 12,
            _ => {}
        }
        Ok(GenerationOutput::Video {
            frames: vec![frame; count],
            fps,
            audio: None,
        })
    }
    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        _execution: Option<&crate::PreparedMemoryExecution>,
        observer: Option<&mut dyn crate::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedGeneration> {
        let observer = observer.expect("normal planned runner supplies a phase observer");
        let identity = RenderPhaseIdentity {
            pass: 0,
            phase: 0,
            geometry: MemoryGeometry {
                width: req.width,
                height: req.height,
                frames: 5,
                batch: 1,
                reference_count: 1,
            },
        };
        observer.on_enter_video_phase(&identity, self.latent_frames)?;
        let report = self.generate_with_execution_report(req, on_progress)?;
        observer.on_leave_phase(MemoryPhase::Denoise)?;
        Ok(report)
    }
}

#[test]
fn registry_video_provider_keeps_phase_scope_and_prepared_file_guard() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture");
    std::fs::write(&path, b"original").unwrap();
    let mut spec = LoadSpec::new(WeightsSource::File(path.clone()));
    spec.prepare_file_sources().unwrap();
    let req = request();
    let registry = registry();
    let id = descriptor().id;
    let plan = registry
        .compile_video_plan(id, &spec, &req)
        .unwrap()
        .unwrap();
    let plan = plan.bind_admission(&spec, None, &req).unwrap();
    let provider = registry.load(id, &spec).unwrap();
    assert_eq!(
        provider.video_load_binding(),
        Some(&RenderLoadBinding::from_video_spec(&spec))
    );
    assert_eq!(provider.video_plan_resident_weight_bytes(&plan), Some(64));
    provider.validate_video_plan(&plan, &req).unwrap();

    let mut scope = BorrowedScope::default();
    let mut progress = 0;
    provider
        .generate_video_planned_with_execution(&req, &plan, None, Some(&mut scope), &mut |_| {
            assert!(crate::CheckpointReceiptScope::current().is_some());
            progress += 1;
        })
        .unwrap();
    assert_eq!(progress, 1);
    assert_eq!(scope.events, [true, false]);
    assert!(crate::CheckpointReceiptScope::current().is_none());

    let result = provider.generate_with_memory_execution(&req, None, Some(&mut scope), &mut |_| {
        assert!(crate::CheckpointReceiptScope::current().is_some());
        std::fs::write(&path, b"replaced during callback").unwrap();
    });
    assert!(result.is_err());
    assert_eq!(scope.events, [true, false, true, false]);
    assert!(provider.validate_video_plan(&plan, &req).is_err());
    assert!(provider.video_memory_evidence_tier(&plan, &req).is_err());
    assert!(provider
        .generate_video_planned_with_execution(
            &req,
            &plan,
            None,
            Some(&mut scope),
            &mut |_| panic!("changed source reached provider"),
        )
        .is_err());
    assert_eq!(scope.events.len(), 4);
}

#[test]
fn cached_placement_and_real_pixels_are_bound_before_provider_work() {
    let req = request();
    let mut spec = LoadSpec::new(WeightsSource::Dir("cache-A".into()));
    let plan = registry()
        .compile_video_plan(descriptor().id, &spec, &req)
        .unwrap()
        .unwrap();
    let previous = Mock::new(&spec);
    spec.offload_policy = OffloadPolicy::Sequential;
    let mut actual = Mock::new(&spec);
    plan.check_provider(actual.descriptor(), actual.video_load_binding())
        .unwrap();
    let admitted = plan.bind_admission(&spec, None, &req).unwrap();
    let execute = |model: &Mock, req: &GenerationRequest| {
        model.generate_video_planned_with_execution(req, &admitted, None, None, &mut |_| {})
    };
    assert!(execute(&previous, &req).is_err());
    actual.desc.backend = "other";
    assert!(execute(&actual, &req).is_err());
    actual.desc = descriptor();
    let mut changed = request();
    let Conditioning::Reference { image, .. } = &mut changed.conditioning[0] else {
        unreachable!()
    };
    image.pixels[0] ^= 1;
    assert!(execute(&actual, &changed).is_err());
    changed = request();
    changed.features.low_res_start = Some(crate::LowResStartSpec::new(1, None));
    assert!(registry()
        .compile_video_plan(descriptor().id, &spec, &changed)
        .is_err());
    assert!(execute(&actual, &changed).is_err());
    changed.features.low_res_start = None;
    changed.extensions.svd = Some(crate::SvdExtension {
        conditioning_fps: Some(6),
        ..Default::default()
    });
    assert!(execute(&actual, &changed).is_err());
    actual.latent_frames = 1;
    assert!(execute(&actual, &req).is_err());
    assert_eq!(actual.forward_calls.get(), 0);
    actual.latent_frames = 2;
    assert!(execute(&actual, &req).is_ok());
    assert_eq!(actual.forward_calls.get(), 1);
    for case in 1..=5 {
        actual.output_case = case;
        assert!(execute(&actual, &req).is_err());
    }
    assert!(admitted.bind_admission(&spec, None, &req).is_err());
    spec.weights = WeightsSource::Dir("cache-B".into());
    assert!(plan.bind_admission(&spec, None, &req).is_err());
    spec.weights = WeightsSource::Dir("cache-A".into());
    changed = request();
    changed.memory = Some(GenerationMemory {
        stage_residency: true,
        ..Default::default()
    });
    assert!(plan.bind_admission(&spec, None, &changed).is_err());
}

#[test]
fn denoise_retained_tensor_and_terminal_rgb_use_distinct_budgets() {
    let req = request();
    let spec = LoadSpec::new(WeightsSource::Dir("cache".into()));
    let mut plan = registry()
        .compile_video_plan(descriptor().id, &spec, &req)
        .unwrap()
        .unwrap();
    assert_eq!(
        plan.minimum_denoise_live_bytes(MemoryBudgetDomain::DeviceVram)
            .unwrap(),
        320
    );
    assert_eq!(
        plan.minimum_live_bytes(MemoryBudgetDomain::HostRam)
            .unwrap(),
        6 + 500 + 16 * 8 * 3 * 5
    );
    assert_eq!(
        plan.minimum_live_bytes(MemoryBudgetDomain::UnifiedMemory)
            .unwrap(),
        0
    );
    assert_eq!(
        plan.minimum_decode_live_bytes(MemoryBudgetDomain::DeviceVram)
            .unwrap(),
        700
    );
    plan.layout.domain = MemoryBudgetDomain::UnifiedMemory;
    assert_eq!(
        plan.minimum_denoise_live_bytes(MemoryBudgetDomain::UnifiedMemory)
            .unwrap(),
        326
    );
    assert_eq!(
        plan.minimum_live_bytes(MemoryBudgetDomain::HostRam)
            .unwrap(),
        0
    );
    let output_bytes = 16 * 8 * 3 * 5;
    let budget = output_bytes + 700;
    assert!(output_bytes + 6 < budget && 700 + 500 < budget);
    assert_eq!(
        plan.minimum_decode_live_bytes(MemoryBudgetDomain::UnifiedMemory)
            .unwrap(),
        output_bytes + 6 + 700 + 500
    );
    assert!(
        plan.minimum_live_bytes(MemoryBudgetDomain::UnifiedMemory)
            .unwrap()
            > budget
    );
}

#[test]
fn resident_defaults_preserve_optional_scope_and_optimized_requires_one() {
    use crate::{
        LoadShape, MemoryBudget, MemoryCacheState, MemoryMode, MemoryNumericTier, MemorySelection,
        MemoryStrategy, Precision,
    };
    let req = request();
    let spec = LoadSpec::new(WeightsSource::Dir("fixtures".into()));
    let plan = registry()
        .compile_video_plan(descriptor().id, &spec, &req)
        .unwrap()
        .unwrap();
    let mut context = MemoryRunContext {
        selection: MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
        },
        optimization_authority: Default::default(),
        calibration_abi: crate::MEMORY_CALIBRATION_ABI,
        calibration_fingerprint: String::new(),
        load_shape: LoadShape::EagerMaterialization,
        mode: MemoryMode::Other("image_to_video".into()),
        has_reference: true,
        use_pid: false,
        has_phases: false,
        geometry: plan.geometry(),
        reference_resources: None,
        overlay: None,
        budget: MemoryBudget {
            total_bytes: 10000,
            committed_bytes: 100,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 2000,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: "test".into(),
        low_res_start: None,
    };
    let registered = registry().load(descriptor().id, &spec).unwrap();
    assert_eq!(
        registered.video_memory_evidence_tier(&plan, &req).unwrap(),
        Some(context.selection.tier)
    );
    assert!(registered
        .project_video_memory_context(&plan, &req, &mut context)
        .unwrap());
    assert_eq!(context.evidence_revision, "mock provider");
    let mock = Mock::new(&spec);
    let bound = plan.bind_admission(&spec, Some(&context), &req).unwrap();
    assert!(mock
        .prepare_memory_execution(&req, &context, None)
        .unwrap()
        .is_none());
    assert!(mock
        .generate_video_planned_with_execution(&req, &bound, None, None, &mut |_| {})
        .is_ok());
    context.selection.strategy = MemoryStrategy::StagedResidency;
    let forged = plan.bind_admission(&spec, Some(&context), &req).unwrap();
    assert!(mock
        .generate_video_planned_with_execution(&req, &forged, None, None, &mut |_| {})
        .is_err());
    assert_eq!(mock.forward_calls.get(), 1);
    let mut mock = mock;
    let mut contract = crate::MemoryProviderContract::compatibility_default(
        mock.desc.id,
        crate::MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    );
    contract
        .strategies
        .iter_mut()
        .find(|r| r.strategy == MemoryStrategy::StagedResidency)
        .unwrap()
        .support = crate::MemoryStrategySupport::Implemented;
    let mut req = req;
    let selected = contract.generation_memory(&context.selection);
    req.memory = selected;
    mock.contract = Some(contract.clone());
    let bound = plan.bind_admission(&spec, Some(&context), &req).unwrap();
    assert!(mock
        .generate_video_planned_with_execution(&req, &bound, None, None, &mut |_| {})
        .is_err());
    let execution = crate::PreparedMemoryExecution::from_contract(&contract, &context)
        .unwrap()
        .with_default_frames(5);
    let mut borrowed = BorrowedScope::default();
    assert!(mock
        .generate_video_planned_with_execution(
            &req,
            &bound,
            Some(&execution),
            Some(&mut borrowed),
            &mut |_| {}
        )
        .is_ok());
    assert_eq!(borrowed.events, vec![true, false]);
    req.memory = None;
    let incorrectly_configured = plan.bind_admission(&spec, Some(&context), &req).unwrap();
    assert!(mock
        .generate_video_planned_with_execution(
            &req,
            &incorrectly_configured,
            Some(&execution),
            Some(&mut borrowed),
            &mut |_| {}
        )
        .is_err());
    assert_eq!(borrowed.events, vec![true, false]);
}

#[derive(Default)]
struct BorrowedScope {
    events: Vec<bool>,
}
impl crate::PhaseObserver for BorrowedScope {
    fn on_enter_phase(
        &mut self,
        phase: MemoryPhase,
        _identity: &RenderPhaseIdentity,
    ) -> Result<()> {
        assert_eq!(phase, MemoryPhase::Denoise);
        self.events.push(true);
        Ok(())
    }
    fn on_leave_phase(&mut self, phase: MemoryPhase) -> Result<()> {
        assert_eq!(phase, MemoryPhase::Denoise);
        self.events.push(false);
        Ok(())
    }
}

#[test]
fn persistent_sources_and_emitted_chunks_charge_their_actual_phase_and_domain() {
    use MemoryBudgetDomain::{DeviceVram, HostRam, UnifiedMemory};
    let spec = LoadSpec::new(WeightsSource::Dir("fixtures".into()));
    let mut plan = registry()
        .compile_video_plan(descriptor().id, &spec, &request())
        .unwrap()
        .unwrap();
    // Model two chunk materializations. Large device and host stages occur separately.
    let mut phase = plan.layout.phases[0].clone();
    plan.layout.phases[0].decoded_tensor_bytes = 6000;
    plan.layout.phases[0].decoded_host_bytes = 90;
    phase.decoded_tensor_bytes = 2000;
    phase.decoded_host_bytes = 5000;
    plan.layout.phases.push(phase);
    plan.layout.retained_allocations = vec![crate::PricedAllocation::new(
        "prepared_stacks",
        HostRam,
        900,
    )];
    assert_eq!(plan.minimum_decode_live_bytes(DeviceVram).unwrap(), 6000);
    assert_eq!(
        plan.minimum_decode_live_bytes(HostRam).unwrap(),
        5000 + 900 + 6
    );
    assert_eq!(plan.minimum_denoise_live_bytes(HostRam).unwrap(), 900 + 6);
    assert_eq!(plan.source_bytes(HostRam), 6);
    assert_eq!(plan.source_bytes(DeviceVram), 0);
    assert_eq!(plan.source_bytes(UnifiedMemory), 0);
    plan.layout.domain = UnifiedMemory;
    plan.layout.retained_allocations[0].domain = UnifiedMemory;
    assert_eq!(plan.source_bytes(UnifiedMemory), 6);
    assert_eq!(plan.source_bytes(HostRam), 0);
    assert_eq!(
        plan.minimum_decode_live_bytes(UnifiedMemory).unwrap(),
        2000 + 5000 + 900 + 6
    );
    assert_eq!(
        plan.minimum_denoise_live_bytes(UnifiedMemory).unwrap(),
        320 + 900 + 6
    );
}

#[test]
fn sw_7014_video_plan_run_with_execution_chains_multi_phase_identities_and_outer_observer() {
    #[derive(Default)]
    struct TraceObserver {
        events: Vec<(bool, MemoryPhase, RenderPhaseIdentity, Option<u32>)>,
    }

    impl crate::PhaseObserver for TraceObserver {
        fn on_enter_video_phase(
            &mut self,
            identity: &RenderPhaseIdentity,
            latent_frames: u32,
        ) -> Result<()> {
            self.events
                .push((true, MemoryPhase::Denoise, *identity, Some(latent_frames)));
            Ok(())
        }

        fn on_enter_phase(
            &mut self,
            phase: MemoryPhase,
            identity: &RenderPhaseIdentity,
        ) -> Result<()> {
            self.events.push((true, phase, *identity, None));
            Ok(())
        }

        fn on_leave_phase(&mut self, phase: MemoryPhase) -> Result<()> {
            let last_identity = self.events.last().unwrap().2;
            self.events.push((false, phase, last_identity, None));
            Ok(())
        }
    }

    let mut req = request();
    let spec = LoadSpec::new(WeightsSource::Dir("fixtures".into()));
    let two_phase_registry = ProviderRegistryBuilder::new()
        .register_generator(ModelRegistration {
            descriptor,
            load: |s| Ok(Box::new(Mock::new(s))),
            footprint: None,
        })
        .register_video_plan(VideoPlanRegistration {
            provider_id: descriptor().id,
            compile: |spec, req| {
                let Some(mut layout) = compile(spec, req)? else {
                    return Ok(None);
                };
                let mut phase1 = layout.phases[0].clone();
                phase1.identity.phase = 1;
                phase1.latent_frames = 3;
                layout.phases.push(phase1);
                Ok(Some(layout))
            },
        })
        .build()
        .unwrap();
    let plan = two_phase_registry
        .compile_video_plan(descriptor().id, &spec, &req)
        .unwrap()
        .unwrap();

    let mut contract = crate::MemoryProviderContract::compatibility_default(
        descriptor().id,
        crate::MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    );
    contract
        .strategies
        .iter_mut()
        .find(|r| r.strategy == crate::MemoryStrategy::StagedResidency)
        .unwrap()
        .support = crate::MemoryStrategySupport::Implemented;
    let context = crate::MemoryRunContext {
        selection: crate::MemorySelection {
            strategy: crate::MemoryStrategy::StagedResidency,
            parameters: Default::default(),
            tier: crate::MemoryNumericTier {
                precision: crate::Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
        },
        optimization_authority: crate::MemoryOptimizationAuthority::Calibrated,
        calibration_abi: 1,
        calibration_fingerprint: "video-exec-test".into(),
        load_shape: crate::LoadShape::EagerMaterialization,
        mode: crate::MemoryMode::Other("image_to_video".into()),
        has_reference: true,
        use_pid: false,
        has_phases: false,
        geometry: plan.geometry(),
        reference_resources: None,
        overlay: None,
        budget: crate::MemoryBudget {
            total_bytes: 10000,
            committed_bytes: 100,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 2000,
        cache_state: crate::MemoryCacheState::Cold,
        evidence_revision: "test".into(),
        low_res_start: None,
    };

    let execution = crate::PreparedMemoryExecution::from_contract(&contract, &context)
        .unwrap()
        .with_default_frames(5);
    let cadence = crate::GraphEvalCadence::new(2).unwrap();
    req.memory = Some(crate::GenerationMemory {
        graph_eval_cadence: Some(cadence),
        ..Default::default()
    });
    execution.apply_to_request(&mut req);
    assert!(req.memory.unwrap().stage_residency);
    assert_eq!(req.memory.unwrap().graph_eval_cadence, Some(cadence));

    let bound = plan.bind_admission(&spec, Some(&context), &req).unwrap();
    let mock = Mock::new(&spec);

    // 1. Execution + outer observer receives distinct per-phase identities (phase 0 then phase 1).
    let mut outer = TraceObserver::default();
    let out = bound
        .run_with_execution(
            &req,
            Some(&contract),
            Some(&execution),
            Some(&mut outer),
            |obs| {
                obs.on_enter_video_phase(&plan.layout.phases[0].identity, 2)?;
                obs.on_leave_phase(MemoryPhase::Denoise)?;
                obs.on_enter_video_phase(&plan.layout.phases[1].identity, 3)?;
                obs.on_leave_phase(MemoryPhase::Denoise)?;
                mock.generate_with_execution_report(&req, &mut |_| {})
            },
        )
        .unwrap();
    assert!(matches!(
        out.generation.output,
        Some(GenerationOutput::Video { .. })
    ));
    assert_eq!(outer.events.len(), 4);
    assert_eq!(
        outer.events[0],
        (
            true,
            MemoryPhase::Denoise,
            plan.layout.phases[0].identity,
            Some(2)
        )
    );
    assert_eq!(
        outer.events[1],
        (
            false,
            MemoryPhase::Denoise,
            plan.layout.phases[0].identity,
            None
        )
    );
    assert_eq!(
        outer.events[2],
        (
            true,
            MemoryPhase::Denoise,
            plan.layout.phases[1].identity,
            Some(3)
        )
    );
    assert_eq!(
        outer.events[3],
        (
            false,
            MemoryPhase::Denoise,
            plan.layout.phases[1].identity,
            None
        )
    );

    // 2. Fallback `(None, Some(outer))` retains outer observer rather than dropping it.
    let plain_req = request();
    let plain_bound = plan.bind_admission(&spec, None, &plain_req).unwrap();
    let mut fallback_outer = TraceObserver::default();
    plain_bound
        .run_with_execution(&plain_req, None, None, Some(&mut fallback_outer), |obs| {
            obs.on_enter_video_phase(&plan.layout.phases[0].identity, 2)?;
            obs.on_leave_phase(MemoryPhase::Denoise)?;
            obs.on_enter_video_phase(&plan.layout.phases[1].identity, 3)?;
            obs.on_leave_phase(MemoryPhase::Denoise)?;
            mock.generate_with_execution_report(&plain_req, &mut |_| {})
        })
        .unwrap();
    assert_eq!(fallback_outer.events.len(), 4);
    assert_ne!(fallback_outer.events[0].2, fallback_outer.events[2].2);

    // Ensure `plain_req` stays unchanged (no ladder controls leaked).
    assert!(plain_req.memory.is_none());
}

#[test]
fn video_plan_run_with_execution_admits_calibration_fault_controls_under_resident_and_staged() {
    let spec = LoadSpec::new(WeightsSource::Dir("fixtures".into()));
    let mut req = request();
    let mut memory = GenerationMemory::default();
    memory.authorize_calibration_fault(MemoryPhase::Denoise);
    req.memory = Some(memory);

    let plan = registry()
        .compile_video_plan(descriptor().id, &spec, &req)
        .unwrap()
        .unwrap();
    let mock = Mock::new(&spec);

    // 1. PreserveLoadDefaults Resident contract (`execution.memory == None`) with calibration fault
    //    controls must be admitted without triggering `"video execution differs from its admitted request"`.
    let mut contract = crate::MemoryProviderContract::compatibility_default(
        descriptor().id,
        crate::MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    );
    contract
        .strategies
        .iter_mut()
        .find(|r| r.strategy == crate::MemoryStrategy::StagedResidency)
        .unwrap()
        .support = crate::MemoryStrategySupport::Implemented;

    let mut context = crate::MemoryRunContext {
        selection: crate::MemorySelection {
            strategy: crate::MemoryStrategy::Resident,
            parameters: Default::default(),
            tier: crate::MemoryNumericTier {
                precision: crate::Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
        },
        optimization_authority: crate::MemoryOptimizationAuthority::Calibrated,
        calibration_abi: 1,
        calibration_fingerprint: "video-calibration-test".into(),
        load_shape: crate::LoadShape::EagerMaterialization,
        mode: crate::MemoryMode::Other("image_to_video".into()),
        has_reference: true,
        use_pid: false,
        has_phases: false,
        geometry: plan.geometry(),
        reference_resources: None,
        overlay: None,
        budget: crate::MemoryBudget {
            total_bytes: 10000,
            committed_bytes: 100,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 2000,
        cache_state: crate::MemoryCacheState::Cold,
        evidence_revision: "test".into(),
        low_res_start: None,
    };

    let resident_exec = crate::PreparedMemoryExecution::from_contract(&contract, &context)
        .unwrap()
        .with_default_frames(5);
    assert!(resident_exec.memory.is_none());
    let mut resident_req = request();
    resident_req.memory = Some(memory);
    resident_exec.apply_to_request(&mut resident_req);
    let resident_bound = plan
        .bind_admission(&spec, Some(&context), &resident_req)
        .unwrap();
    resident_bound
        .run_with_execution(
            &resident_req,
            Some(&contract),
            Some(&resident_exec),
            None,
            |obs| {
                obs.on_enter_video_phase(&plan.layout.phases[0].identity, 2)?;
                obs.on_leave_phase(MemoryPhase::Denoise)?;
                mock.generate_with_execution_report(&resident_req, &mut |_| {})
            },
        )
        .expect("PreserveLoadDefaults Resident video request with calibration controls must pass");

    // 2. StagedResidency (`execution.memory == Some(...)`) carrying calibration fault controls must
    //    likewise pass both `bind_admission` and `run_with_execution`.
    context.selection.strategy = crate::MemoryStrategy::StagedResidency;
    let staged_exec = crate::PreparedMemoryExecution::from_contract(&contract, &context)
        .unwrap()
        .with_default_frames(5);
    let mut staged_req = request();
    staged_req.memory = Some(memory);
    staged_exec.apply_to_request(&mut staged_req);
    assert!(staged_req.memory.unwrap().stage_residency);
    assert!(
        staged_req
            .memory
            .unwrap()
            .calibration_fault_harness_authorized
    );
    let staged_bound = plan
        .bind_admission(&spec, Some(&context), &staged_req)
        .unwrap();
    staged_bound
        .run_with_execution(
            &staged_req,
            Some(&contract),
            Some(&staged_exec),
            None,
            |obs| {
                obs.on_enter_video_phase(&plan.layout.phases[0].identity, 2)?;
                obs.on_leave_phase(MemoryPhase::Denoise)?;
                mock.generate_with_execution_report(&staged_req, &mut |_| {})
            },
        )
        .expect("StagedResidency video request with calibration controls must pass");
}
