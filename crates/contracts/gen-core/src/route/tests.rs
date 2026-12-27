//! Tier 0 weights-free unit & conformance tests for `RouteRecord`, one-call `register_route`,
//! `HOOK-4` precondition derivation, negative conformance fixtures, and `AP18` descriptor indexing.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::control::AcceptedControlKinds;
use crate::driver::{DriverRefusalReasons, DriverSupport};
use crate::feature::{FeatureInapplicabilityCode, FeatureRegistry, Pass0ConditioningRequirement};
use crate::generator::{
    ActivationMemoryAnchor, ConditioningKind, ControlKind, GenerationRequest, Generator, Modality,
    ModelDescriptor, SizeFloor, StepSupport,
};
use crate::latent::FLUX1_LATENT_SPACE;
use crate::memory_strategy::{
    MemoryProviderContract, MemoryReferenceResourceFacts, MemoryRunContext, MemorySafetyDecision,
    MemoryStrategy,
};
use crate::pag::{PagCapability, DEFAULT_PAG_MAX_SCALE};
use crate::registry::{
    MemoryBehaviorFixture, MemoryRegistration, PerComponentBytes, ProviderRegistryBuilder,
};
use crate::render::{PackedImagePass, RenderPlan};
use crate::runtime::{LoadSpec, Quant, WeightsSource};
use crate::{Error, Result};

use super::*;

fn sample_pag() -> PagCapability {
    PagCapability {
        num_blocks: 57,
        block_domain: Cow::Borrowed("flux_blocks"),
        default_layers: vec![28],
        default_start: 0.0,
        default_stop: 1.0,
        recommended_scale: 1.5,
        max_scale: DEFAULT_PAG_MAX_SCALE,
    }
}

fn stub_compile_plan(_spec: &LoadSpec, req: &GenerationRequest) -> Result<Option<RenderPlan>> {
    let steps = req.steps.unwrap_or(25) as usize;
    let sigmas: Vec<f32> = (0..=steps)
        .map(|i| 1.0 - (i as f32 / steps.max(1) as f32))
        .collect();
    RenderPlan::base_image(
        &sample_flux_descriptor(),
        req,
        PackedImagePass {
            pixel_stride: 16,
            token_width: 64,
            sampler: "euler",
            guidance: 3.5,
            sigmas,
            executed_steps: steps,
            capture_sigma: 0.0,
        },
    )
    .map(Some)
}

fn stub_load(_spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Err(Error::Msg("stub loader not invoked in Tier 0 tests".into()))
}

fn stub_footprint(_spec: &LoadSpec) -> Result<PerComponentBytes> {
    Ok(PerComponentBytes {
        text_encoder: 100,
        dit: 200,
        vae: 50,
    })
}

fn stub_memory_contract(_spec: &LoadSpec) -> Result<MemoryProviderContract> {
    Ok(MemoryProviderContract::compatibility_default(
        "pilot_flux_dev",
        crate::MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    ))
}

fn stub_safety_check(
    _spec: &LoadSpec,
    _contract: &MemoryProviderContract,
    _ctx: &MemoryRunContext,
) -> MemorySafetyDecision {
    MemorySafetyDecision::Accept
}

fn stub_valid_fixtures(
    _spec: &LoadSpec,
    _contract: &MemoryProviderContract,
    _strategy: MemoryStrategy,
) -> Result<Vec<MemoryBehaviorFixture>> {
    Ok(Vec::new())
}

fn stub_prepare_execution(
    _spec: &LoadSpec,
    _contract: &MemoryProviderContract,
    _ctx: &MemoryRunContext,
) -> Result<Option<crate::MemoryRunHandle<'static>>> {
    Ok(None)
}

fn stub_ref_workspace(_spec: &LoadSpec, _facts: &MemoryReferenceResourceFacts) -> Result<u64> {
    Ok(4096)
}

fn sample_flux_route() -> RouteRecord {
    RouteRecord {
        route_id: "pilot_flux_dev",
        family: "flux",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![
                    TextEncoderDeclaration::new("clip_l", Some(77)),
                    TextEncoderDeclaration::new("t5_xxl", Some(512)),
                ],
                ..Default::default()
            },
            conditioning: ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                modules: vec!["xlabs_ip_adapter"],
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: vec!["euler", "heun", "flow_match"],
                schedulers: vec!["simple", "linear"],
                supports_guidance: true,
                requires_sigma_shift: true,
                ..Default::default()
            },
            denoiser: ModelBinding::family_model(
                FamilyModelSpec::new("flux1_mmdit")
                    .with_low_res_start()
                    .with_pag(sample_pag()),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("flux1_ae"),
                output_latent_space: Some(&FLUX1_LATENT_SPACE),
                pixel_stride: Some(16),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                tiling_law: Some(&crate::latent_codec::KL2D_16CH_TILING_LAW),
                normalization: None,
            },
            upsamplers: UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual),
            residency: ResidencySurface {
                lifetime_graph: vec![
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::PromptEncode,
                        ["clip_l", "t5_xxl"],
                        true,
                    ),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["flux1_mmdit"], false),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["flux1_ae"], false),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: WeightPlanDeclaration {
                source_kind: WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                ..Default::default()
            },
            output: OutputSurface {
                preview: PreviewSupport::LatentProjection,
                ..Default::default()
            },
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: 256,
            max_size: 2048,
            size_floor: SizeFloor::RangeCheckedOnGrid { multiple: 16 },
            supported_steps: StepSupport::Range { min: 1, max: 100 },
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(25),
            guidance: Some(3.5),
            sampler: Some("flow_match"),
            schedule: Some("linear"),
            shift: Some(1.15),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(sample_flux_descriptor, stub_load)
            .with_footprint(stub_footprint)
            .with_render_plan(stub_compile_plan)
            .with_memory(stub_memory_contract, stub_safety_check)
            .with_memory_execution(stub_valid_fixtures, stub_prepare_execution)
            .with_activation_memory(ActivationMemoryAnchor {
                bytes_1024: 15_096_810_046,
            })
            .with_reference_workspace(stub_ref_workspace),
    }
}

fn sample_flux_descriptor() -> ModelDescriptor {
    sample_flux_route().compute_descriptor()
}

fn sample_audio_route() -> RouteRecord {
    RouteRecord {
        route_id: "pilot_kokoro_82m",
        family: "kokoro",
        backend: "candle",
        modality: Modality::Audio,
        mac_only: false,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![TextEncoderDeclaration::new("albert", Some(512))],
                ..Default::default()
            },
            denoiser: ModelBinding::non_diffusion("styletts2_istftnet"),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("istftnet_vocoder"),
                ..Default::default()
            }
            .with_tiling_law(&crate::latent_codec::AUDIO_CODEC_TILING_LAW),
            adapters: AdapterSurface::unsupported(),
            residency: ResidencySurface {
                lifetime_graph: vec![ResidencyPhaseNode::new(
                    ResidencyPhaseKind::AudioSynthesize,
                    ["albert", "predictor", "istftnet_vocoder"],
                    false,
                )],
                ..Default::default()
            },
            weight_plan: WeightPlanDeclaration {
                source_kind: WeightSourceKind::SnapshotDirectory,
                ..Default::default()
            },
            audio: AudioSurface {
                sample_rates: vec![24_000],
                voices: vec!["af_heart", "bm_george"],
                languages: vec!["en", "en-us", "en-gb"],
                ..Default::default()
            },
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: 0,
            max_size: 0,
            max_audio_duration_secs: Some(30.0),
            ..Default::default()
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::DeterministicSynthesis,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            audio_voice: Some("af_heart"),
            audio_sample_rate: Some(24_000),
            audio_language: Some("en"),
            ..Default::default()
        },
        bindings: RouteBindings::generator(sample_audio_descriptor, stub_load),
    }
}

fn sample_audio_descriptor() -> ModelDescriptor {
    sample_audio_route().compute_descriptor()
}

#[test]
fn register_route_one_call_registers_all_tables_and_computes_capabilities() {
    let route = sample_flux_route();
    verify_route_conformance(&route).expect("sample flux route must conform");

    let desc = route.compute_descriptor();
    assert_eq!(desc.id, "pilot_flux_dev");
    assert_eq!(desc.family, "flux");
    assert_eq!(desc.backend, "mlx");
    assert_eq!(desc.modality, Modality::Image);
    assert!(desc.capabilities.supports_guidance);
    assert!(desc.capabilities.supports_lora);
    assert!(desc.capabilities.supports_lokr);
    assert!(desc.capabilities.supports_preview);
    assert!(desc.capabilities.supports_low_res_start);
    assert!(!desc.capabilities.supports_phases);
    assert!(desc.capabilities.mac_only);
    assert_eq!(desc.capabilities.min_size, 256);
    assert_eq!(desc.capabilities.max_size, 2048);
    assert_eq!(desc.capabilities.max_count, 8);
    assert_eq!(desc.capabilities.pag, Some(sample_pag()));

    let registry = ProviderRegistryBuilder::new()
        .register_route(route)
        .register_route(sample_audio_route())
        .build()
        .expect("one-call register_route builds cleanly");

    assert_eq!(registry.route_records().len(), 2);
    assert_eq!(registry.generators().len(), 2);
    assert_eq!(registry.generator_descriptors().len(), 2);
    assert!(registry.route_record("pilot_flux_dev").is_some());
    assert!(registry.route_record("pilot_kokoro_82m").is_some());
    assert!(registry
        .render_plan_registration("pilot_flux_dev")
        .is_some());
    assert_eq!(registry.memory_strategy_registrations().len(), 1);
    assert_eq!(registry.memory_execution_registrations().len(), 1);
    assert_eq!(
        registry
            .activation_memory_bytes_1024("pilot_flux_dev")
            .unwrap(),
        Some(15_096_810_046)
    );
    let dummy_spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
    assert_eq!(
        registry.footprint("pilot_flux_dev", &dummy_spec).unwrap(),
        Some(PerComponentBytes {
            text_encoder: 100,
            dit: 200,
            vae: 50,
        })
    );
    assert_eq!(
        registry
            .reference_workspace_bytes("pilot_flux_dev", &dummy_spec, None)
            .unwrap(),
        Some(0)
    );
    assert!(registry.route_conformance_errors().is_empty());
    assert!(registry.descriptor_conformance_errors().is_empty());

    // Audio route defaults & limits serialize cleanly.
    let audio_json = registry.route_record("pilot_kokoro_82m").unwrap().to_json();
    assert_eq!(audio_json["defaults"]["audio_voice"], "af_heart");
    assert_eq!(audio_json["defaults"]["audio_sample_rate"], 24_000);
    fn has_expected_audio_limit(json: &serde_json::Value) -> bool {
        json["limits"]["max_audio_duration_secs"] == 30.0
    }
    assert!(has_expected_audio_limit(&audio_json));
}

#[test]
fn hook4_removing_structural_precondition_flips_applicability_with_zero_table_edits() {
    let features = FeatureRegistry::standard();
    let base = sample_flux_route();

    // Baseline: low_res_start, hires_fix, and pag are applicable; krea_multiphase and wan_expert_switch are not.
    let base_apps = features.evaluate_route_record(&base);
    assert!(base_apps["low_res_start"].applicable);
    assert!(base_apps["hires_fix"].applicable);
    assert!(base_apps["pag"].applicable);
    assert!(!base_apps["krea_multiphase"].applicable);
    assert!(!base_apps["wan_expert_switch"].applicable);

    // 1. Removing output_latent_space flips low_res_start off with MissingSpatialUnpackRepack.
    let mut no_latent = base.clone();
    no_latent.structure.latent_codec.output_latent_space = None;
    assert!(!no_latent.compute_capabilities().supports_low_res_start);
    let no_latent_apps = features.evaluate_route_record(&no_latent);
    assert!(!no_latent_apps["low_res_start"].applicable);
    assert!(no_latent_apps["low_res_start"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingSpatialUnpackRepack));

    // 2. Removing denoiser geometry_change flips low_res_start off with MissingCleanEstimateRenoiseTransition.
    let mut no_geom = base.clone();
    if let ModelBinding::FamilyModel(ref mut spec) = no_geom.structure.denoiser {
        spec.supports_geometry_change = false;
    }
    assert!(!no_geom.compute_capabilities().supports_low_res_start);
    let no_geom_apps = features.evaluate_route_record(&no_geom);
    assert!(!no_geom_apps["low_res_start"].applicable);
    assert!(no_geom_apps["low_res_start"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingCleanEstimateRenoiseTransition));

    // 3. Removing render_plan flips low_res_start off with MissingRenderPlan.
    let mut no_plan = base.clone();
    no_plan.bindings.render_plan = None;
    let no_plan_apps = features.evaluate_route_record(&no_plan);
    assert!(!no_plan_apps["low_res_start"].applicable);
    assert!(no_plan_apps["low_res_start"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingRenderPlan));

    // 4. Changing pass0_requirement to RequiresControl flips low_res_start off with ConflictsWithPass0ControlConditioning
    //    (ZERO route_id string matching!).
    let mut requires_ctrl = base.clone();
    requires_ctrl.structure.conditioning.pass0_requirement =
        Pass0ConditioningRequirement::RequiresControl;
    assert!(!requires_ctrl.compute_capabilities().supports_low_res_start);
    let ctrl_apps = features.evaluate_route_record(&requires_ctrl);
    assert!(!ctrl_apps["low_res_start"].applicable);
    assert!(ctrl_apps["low_res_start"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::ConflictsWithPass0ControlConditioning));

    // 5. Setting defaults.steps to 1 flips low_res_start off with InsufficientExecutedSteps.
    let mut one_step = base.clone();
    one_step.defaults.steps = Some(1);
    let one_step_apps = features.evaluate_route_record(&one_step);
    assert!(!one_step_apps["low_res_start"].applicable);
    assert!(one_step_apps["low_res_start"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::InsufficientExecutedSteps));

    // 6. Removing PAG from denoiser flips pag off with MissingPagCapability.
    let mut no_pag = base.clone();
    if let ModelBinding::FamilyModel(ref mut spec) = no_pag.structure.denoiser {
        spec.pag = None;
    }
    let no_pag_apps = features.evaluate_route_record(&no_pag);
    assert!(!no_pag_apps["pag"].applicable);
    assert!(no_pag_apps["pag"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingPagCapability));

    // 7. Declaring a NAG capability on the denoiser flips nag on.
    assert!(!base_apps["nag"].applicable);
    assert_eq!(
        base_apps["nag"]
            .reasons
            .iter()
            .map(|r| r.code)
            .collect::<Vec<_>>(),
        [FeatureInapplicabilityCode::MissingNagCapability]
    );
    let mut with_nag = base.clone();
    if let ModelBinding::FamilyModel(ref mut spec) = with_nag.structure.denoiser {
        spec.nag = Some(crate::NagCapability::new(0.0, 0.0));
    }
    assert!(features.evaluate_route_record(&with_nag)["nag"].applicable);

    // 8. Removing Reference conditioning flips hires_fix off with MissingProducedReferenceSupport.
    let mut no_ref = base.clone();
    no_ref.structure.conditioning.kinds.clear();
    let no_ref_apps = features.evaluate_route_record(&no_ref);
    assert!(!no_ref_apps["hires_fix"].applicable);
    assert!(no_ref_apps["hires_fix"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingProducedReferenceSupport));

    // 9. Enabling multiphase_denoise or expert_switching flips those features on automatically.
    let mut with_phases = base.clone();
    if let ModelBinding::FamilyModel(ref mut spec) = with_phases.structure.denoiser {
        spec.supports_multiphase_denoise = true;
        spec.supports_expert_switching = true;
    }
    assert!(with_phases.compute_capabilities().supports_phases);
    let phase_apps = features.evaluate_route_record(&with_phases);
    assert!(phase_apps["krea_multiphase"].applicable);
    assert!(phase_apps["wan_expert_switch"].applicable);
}

#[test]
fn tier0_conformance_rejects_negative_fixtures_for_all_behavioural_declarations() {
    let base = sample_flux_route();

    // Helper: drop static descriptor fn parity check when mutating structural fields in isolation.
    let mut det = base.clone();
    det.bindings.generator = None;

    // 1. Defaults outside limits: steps out of range.
    let mut bad_steps = det.clone();
    bad_steps.defaults.steps = Some(999);
    assert!(verify_route_conformance(&bad_steps).is_err());

    // 2. Defaults.guidance set when sampling.supports_guidance == false.
    let mut bad_guidance = det.clone();
    bad_guidance.structure.sampling.supports_guidance = false;
    bad_guidance.defaults.guidance = Some(3.5);
    assert!(verify_route_conformance(&bad_guidance).is_err());

    // 3. Defaults.dimensions off grid or out of bounds.
    let mut bad_dims = det.clone();
    bad_dims.defaults.dimensions = Some((1000, 1000)); // not multiple of 16
    assert!(verify_route_conformance(&bad_dims).is_err());

    // 4. Defaults.strength out of [0, 1].
    let mut bad_strength = det.clone();
    bad_strength.defaults.strength = Some(1.5);
    assert!(verify_route_conformance(&bad_strength).is_err());

    // 5. Defaults.sampler not in sampling.samplers.
    let mut bad_sampler = det.clone();
    bad_sampler.defaults.sampler = Some("nonexistent_sampler");
    assert!(verify_route_conformance(&bad_sampler).is_err());

    // 6. FamilyModel geometry_change without renoise_from_clean.
    let mut bad_model = det.clone();
    bad_model.structure.denoiser = ModelBinding::FamilyModel(FamilyModelSpec {
        model_id: "broken_model",
        supports_geometry_change: true,
        supports_renoise_from_clean: false,
        supports_read_only_boundary_estimate: true,
        supports_multiphase_denoise: false,
        supports_edit_region: false,
        supports_expert_switching: false,
        pag: None,
        nag: None,
        nag_selected_default: None,
    });
    assert!(verify_route_conformance(&bad_model).is_err());

    // 7. FamilyDriver DriverSupport carry_history without arbitrary_slice.
    let mut bad_driver = det.clone();
    bad_driver.structure.denoiser =
        ModelBinding::FamilyDriver(FamilyDriverSpec::new(DriverSupport {
            driver_id: "broken_driver",
            arbitrary_slice: false,
            carry_history: true,
            reset_history: false,
            renoise_from_clean: false,
            geometry_change: false,
            read_only_boundary_estimate: false,
            previous_estimate_capture: false,
            uses_global_rng: false,
            refusal_reasons: DriverRefusalReasons::default(),
        }));
    assert!(verify_route_conformance(&bad_driver).is_err());

    // 8. Adapter surface vs install_policy mismatch.
    let mut bad_adapters = det.clone();
    bad_adapters.structure.adapters = AdapterSurface::lora_only(AdapterInstallPolicy::Unsupported);
    assert!(verify_route_conformance(&bad_adapters).is_err());

    // 9. Pass0 RequiresControl without ConditioningKind::Control.
    let mut bad_ctrl = det.clone();
    bad_ctrl.structure.conditioning.pass0_requirement =
        Pass0ConditioningRequirement::RequiresControl;
    assert!(verify_route_conformance(&bad_ctrl).is_err());

    // 10. control_kinds without ConditioningKind::Control.
    let mut bad_ctrl_kinds = det.clone();
    bad_ctrl_kinds.structure.conditioning.control_kinds =
        Some(AcceptedControlKinds::Only(vec![ControlKind::Pose]));
    assert!(verify_route_conformance(&bad_ctrl_kinds).is_err());

    // 11. Preview on Modality::Audio rejected.
    let mut bad_audio_preview = sample_audio_route();
    bad_audio_preview.bindings.generator = None;
    bad_audio_preview.structure.output.preview = PreviewSupport::LatentProjection;
    assert!(verify_route_conformance(&bad_audio_preview).is_err());

    // 12. Audio default voice not in declared voices.
    let mut bad_voice = sample_audio_route();
    bad_voice.bindings.generator = None;
    bad_voice.defaults.audio_voice = Some("unknown_voice");
    assert!(verify_route_conformance(&bad_voice).is_err());

    // 13. Audio max_speakers without supports_multi_speaker.
    let mut bad_speakers = sample_audio_route();
    bad_speakers.bindings.generator = None;
    bad_speakers.structure.audio.max_speakers = Some(4);
    assert!(verify_route_conformance(&bad_speakers).is_err());

    // 14. Static descriptor drift caught by both conformance and ProviderRegistryBuilder::build().
    let mut drifted = base.clone();
    drifted.limits.max_size = 4096; // diverges from sample_flux_descriptor() which has 2048
    assert!(verify_route_conformance(&drifted).is_err());
    assert!(ProviderRegistryBuilder::new()
        .register_route(drifted)
        .build()
        .is_err());

    // 15. Mismatched provider_id in memory registration.
    let mut bad_mem = det.clone();
    bad_mem.bindings = bad_mem
        .bindings
        .with_memory_registration(MemoryRegistration {
            provider_id: "other_route_id",
            contract: stub_memory_contract,
            safety_check: stub_safety_check,
        });
    assert!(verify_route_conformance(&bad_mem).is_err());

    // 16. MultiphaseOnly scope without a render_plan compiler or without supports_multiphase_denoise.
    let mut bad_scope_no_plan = det.clone();
    bad_scope_no_plan.bindings.render_plan = None;
    bad_scope_no_plan.bindings.render_plan_scope = RenderPlanScope::MultiphaseOnly;
    bad_scope_no_plan.structure.denoiser =
        ModelBinding::family_model(FamilyModelSpec::new("flux1_mmdit").with_multiphase_denoise());
    assert!(verify_route_conformance(&bad_scope_no_plan).is_err());

    let mut bad_scope_no_phases = det.clone();
    bad_scope_no_phases.bindings = bad_scope_no_phases
        .bindings
        .with_multiphase_render_plan(stub_compile_plan);
    assert!(verify_route_conformance(&bad_scope_no_phases).is_err());

    // 17. codec_id declared without tiling_law is refused.
    let mut bad_codec = det;
    bad_codec.structure.latent_codec.tiling_law = None;
    assert!(verify_route_conformance(&bad_codec).is_err());
}

#[test]
fn multiphase_only_render_plan_scope_permits_krea_multiphase_and_refuses_single_and_multipass_features(
) {
    let features = FeatureRegistry::standard();
    let mut route = sample_flux_route();
    route.bindings.generator = None;
    route.structure.denoiser = ModelBinding::family_model(
        FamilyModelSpec::new("krea2_dit")
            .with_multiphase_denoise()
            .with_pag(sample_pag()),
    );
    route.bindings = route
        .bindings
        .with_multiphase_render_plan(stub_compile_plan);

    assert!(
        verify_route_conformance(&route).is_ok(),
        "conformance errors: {:?}",
        route_record_conformance_errors(&route)
    );

    let structure = route.to_feature_route_structure();
    assert!(structure.has_render_plan);
    assert!(structure.supports_multiphase_denoise);
    assert!(!structure.has_packed_image_trajectory);
    assert!(!structure.supports_spatial_unpack_repack);
    assert!(!structure.supports_produced_reference_multipass);
    assert!(!structure.supports_clean_estimate_renoise_transition);
    assert_eq!(route.to_json()["render_plan_scope"], "multiphase_only");

    let apps = features.evaluate_route(&structure);
    assert!(
        apps["krea_multiphase"].applicable,
        "multiphase-only render plan must keep krea_multiphase applicable"
    );
    assert!(
        !apps["hires_fix"].applicable,
        "multiphase-only render plan must refuse hires_fix"
    );
    assert!(
        apps["hires_fix"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingProducedReferenceSupport),
        "expected MissingProducedReferenceSupport on hires_fix, got {:?}",
        apps["hires_fix"].reasons
    );
    assert!(
        !apps["inert_phase_split"].applicable,
        "multiphase-only render plan must refuse inert_phase_split"
    );
    assert!(
        apps["inert_phase_split"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingPackedImageTrajectory),
        "expected MissingPackedImageTrajectory on inert_phase_split, got {:?}",
        apps["inert_phase_split"].reasons
    );
    assert!(
        !apps["low_res_start"].applicable,
        "multiphase-only render plan must refuse low_res_start"
    );
    assert!(
        apps["low_res_start"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingPackedImageTrajectory),
        "expected MissingPackedImageTrajectory on low_res_start, got {:?}",
        apps["low_res_start"].reasons
    );
}

#[test]
fn ap18_registry_indexes_descriptors_without_reinvoking_descriptor_fn_on_lookups() {
    static CALL_COUNT: AtomicUsize = AtomicUsize::new(0);

    fn counted_route() -> RouteRecord {
        let mut r = sample_audio_route();
        r.route_id = "counted_route";
        r.bindings = RouteBindings::generator(counted_descriptor, stub_load);
        r
    }

    fn counted_descriptor() -> ModelDescriptor {
        CALL_COUNT.fetch_add(1, Ordering::SeqCst);
        counted_route().compute_descriptor()
    }

    CALL_COUNT.store(0, Ordering::SeqCst);
    let registry = ProviderRegistryBuilder::new()
        .register_route(counted_route())
        .build()
        .expect("counted route builds");

    let count_after_build = CALL_COUNT.load(Ordering::SeqCst);
    assert!(count_after_build > 0);

    // Every indexed lookup below must read the cached descriptor/index without calling descriptor().
    let _ = registry.generator_descriptor("counted_route").unwrap();
    let _ = registry.route_record("counted_route").unwrap();
    let _ = registry.provider_encoder_contract("counted_route");
    let _ = registry
        .activation_memory_bytes_1024("counted_route")
        .unwrap();
    let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
    let _ = registry.footprint("counted_route", &spec).unwrap();
    let _ = registry
        .memory_strategy_contract("counted_route", &spec)
        .unwrap();
    let _ = registry
        .reference_workspace_bytes("counted_route", &spec, None)
        .unwrap();
    let _ = registry
        .route_feature_applicability("counted_route")
        .unwrap();
    let _ = registry.load("counted_route", &spec);

    assert_eq!(
        CALL_COUNT.load(Ordering::SeqCst),
        count_after_build,
        "indexed ProviderRegistry lookups must not re-invoke descriptor() after build()"
    );
}

#[test]
fn conformance_rejects_alias_table_not_idempotent_on_weight_plan_canonical_stems() {
    use crate::adapter_routing::{families, CanonicalAdapterRouting};
    use crate::weight_plan::{
        BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyExpectation, KeyRules,
        QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    };

    let mut route = sample_flux_route();
    let comp = ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![SourceDialect::Diffusers],
        key_rules: KeyRules::identity("scail2-native-test"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("blocks.0.self_attn.q.weight")],
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    };
    route.structure.weight_plan.plan = Some(WeightPlan::new("scail2_test_plan", vec![comp]));

    // Mismatched Wan-diffusers table rewrites `blocks.0.self_attn.q` -> `blocks.0.attn1.to_q` => must fail conformance!
    route.structure.adapters.routing = Some(CanonicalAdapterRouting::new(
        "scail2-broken",
        "transformer",
        families::wan_diffusers_alias_table(),
        true,
    ));
    let errs = route_record_conformance_errors(&route);
    assert!(
        errs.iter()
            .any(|e| e.contains("not idempotent") && e.contains("blocks.0.self_attn.q")),
        "expected non-idempotent alias_table conformance error, got: {errs:?}"
    );

    // Correct SCAIL-2 table preserves `blocks.0.self_attn.q` => passes!
    route.structure.adapters.routing = Some(CanonicalAdapterRouting::new(
        "scail2-ok",
        "transformer",
        families::scail2_alias_table(),
        true,
    ));
    let ok_errs = route_record_conformance_errors(&route);
    assert!(
        ok_errs.iter().all(|e| !e.contains("not idempotent")),
        "expected idempotent alias_table to pass, got: {ok_errs:?}"
    );
}

#[test]
fn hook4_r3_and_r4_applicability_derived_from_route_record_without_hardcoded_tables() {
    use crate::export::ExportedRouteV2;
    use crate::weight_plan::{
        BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyRules, QuantPredicate,
        SourceDialect, WeightExpectation, WeightPlan,
    };

    let features = FeatureRegistry::standard();
    let mut route = sample_flux_route();
    let comp = ComponentPlan {
        component_id: "transformer".into(),
        subdir: Some("transformer".into()),
        required: true,
        accepted_dialects: vec![SourceDialect::Diffusers],
        key_rules: KeyRules::identity("h3-r4-test"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy::default(),
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "transformer_blocks.".into(),
            count: 50,
            streamable: true,
        },
        expectations: WeightExpectation::default(),
    };
    route.structure.weight_plan.plan = Some(WeightPlan::new("h3_r4_test_plan", vec![comp]));

    // Both R3 (`bounded_attention`) and R4 (`block_residency`) are structurally applicable and
    // exported into `sga.capabilities/2`.
    let apps = features.evaluate_route_record(&route);
    assert!(apps["bounded_attention"].applicable);
    assert_eq!(
        apps["bounded_attention"].class,
        crate::FeatureClass::Equivalent
    );
    assert!(apps["block_residency"].applicable);
    assert_eq!(
        apps["block_residency"].class,
        crate::FeatureClass::Equivalent
    );
    let exported = ExportedRouteV2::from_route_record(&route, None, false);
    assert!(exported
        .features
        .iter()
        .any(|f| f.feature_id == "bounded_attention" && f.applicable && f.class == "equivalent"));
    assert!(exported
        .features
        .iter()
        .any(|f| f.feature_id == "block_residency" && f.applicable && f.class == "equivalent"));

    // Flipping `streamable: false` on WeightPlan.blocks flips `block_residency` off structurally.
    let mut non_streamable = route.clone();
    non_streamable
        .structure
        .weight_plan
        .plan
        .as_mut()
        .unwrap()
        .components[0]
        .block_layout = BlockLayout::IndexedBlocks {
        prefix: "transformer_blocks.".into(),
        count: 50,
        streamable: false,
    };
    let non_stream_apps = features.evaluate_route_record(&non_streamable);
    assert!(non_stream_apps["bounded_attention"].applicable);
    assert!(!non_stream_apps["block_residency"].applicable);
    assert!(non_stream_apps["block_residency"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingStreamableBlockLayout));

    // Replacing denoiser with NonDiffusion flips `bounded_attention` off structurally.
    let mut non_diff = route.clone();
    non_diff.structure.denoiser = ModelBinding::non_diffusion("tts");
    let non_diff_apps = features.evaluate_route_record(&non_diff);
    assert!(!non_diff_apps["bounded_attention"].applicable);
    assert!(non_diff_apps["bounded_attention"]
        .reasons
        .iter()
        .any(|r| r.code == FeatureInapplicabilityCode::MissingBoundedAttentionSupport));
}

#[test]
fn route_memory_derivation_flips_all_rungs_from_primary_route_declarations() {
    use crate::memory_strategy::{
        MemoryFormulaVariable, MemoryPrerequisiteScope, MemoryStrategySupport, TransformerComponent,
    };
    use crate::weight_plan::{
        BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyRules, QuantPredicate,
        SourceDialect, WeightExpectation, WeightPlan,
    };
    use crate::OffloadPolicy;

    const EDGES: &[u32] = &[768, 512];
    const OVERLAPS: &[u32] = &[64];
    const CHUNKS: &[u32] = &[67_108_864];
    const WINDOWS: &[u32] = &[1];
    const WINDOW_COMPS: &[TransformerComponent] = &[TransformerComponent::Dit];
    const VARS: &[MemoryFormulaVariable] = &[
        MemoryFormulaVariable::AssetBytes,
        MemoryFormulaVariable::PixelCount,
        MemoryFormulaVariable::BatchCount,
        MemoryFormulaVariable::ConditioningTokenCount,
        MemoryFormulaVariable::OverlayBytes,
        MemoryFormulaVariable::DecodeTileArea,
        MemoryFormulaVariable::TransformerWindowSize,
    ];
    const PREREQS: &[RoutePrerequisiteEdge] = &[RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedTransformerResidency,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: RoutePrerequisiteEmission::Always,
    }];

    let mut route = sample_flux_route();
    route.structure.weight_plan.plan = Some(WeightPlan::new(
        "derive_test_plan",
        vec![ComponentPlan {
            component_id: "transformer".into(),
            subdir: Some("transformer".into()),
            required: true,
            accepted_dialects: vec![SourceDialect::Diffusers],
            key_rules: KeyRules::identity("derive-test"),
            layout_rules: Vec::new(),
            dtype_policy: DtypePolicy::default(),
            quant_predicate: QuantPredicate::disabled(),
            tier: ComponentTier::follow_selected(),
            block_layout: BlockLayout::IndexedBlocks {
                prefix: "transformer_blocks.".into(),
                count: 57,
                streamable: true,
            },
            expectations: WeightExpectation::default(),
        }],
    ));
    route.structure.memory_contract = Some(RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MLX_STANDARD,
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenStagedImplemented,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: EDGES,
            overlaps: OVERLAPS,
            clean_base_only: true,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: CHUNKS,
            clean_base_only: true,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: WINDOWS,
            components: WINDOW_COMPS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::DisallowAllOverlays,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: PREREQS,
        resident_request_memory: crate::ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: VARS,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "derive-test-{route}",
                route_label: "flux",
                pins: &[],
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(RouteStaticArchitectureFacts {
            attention_heads: Some(24),
            head_dim: Some(128),
            transformer_blocks: Some(57),
            patch_size: Some(2),
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            vae_temporal_scale: None,
            activation_dtype_width: Some(4),
        }),
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: crate::StagedWeightSchedule::TwoStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
            required_precision: Some(crate::Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::FromWeightPlan,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::DirOnlyWhenCleanBase,
            allow_pid_when_clean_base: true,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    });

    let seq_def = LoadSpec::new(WeightsSource::Dir("/__sentinel__".into()))
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(crate::LoadShape::DeferredMaterialization);
    let contract = route.weights_free_memory_contract(&seq_def).unwrap();
    for s in MemoryStrategy::ALL {
        assert_eq!(
            contract.capability(s).unwrap().support,
            MemoryStrategySupport::Implemented,
            "{s:?}"
        );
    }

    let features = FeatureRegistry::standard();
    assert!(features.evaluate_route_record(&route)["block_residency"].applicable);

    // A real route-owned named-group stack need not pretend that its UNet weights are a single
    // indexed transformer. The feature export must reflect the same executable windows.
    let mut named = route.clone();
    named
        .structure
        .weight_plan
        .plan
        .as_mut()
        .unwrap()
        .components[0]
        .block_layout = BlockLayout::NamedGroups {
        groups: vec!["down_blocks".into(), "up_blocks".into()],
    };
    let memory = named.structure.memory_contract.as_mut().unwrap();
    memory.staged_residency = RouteStagedResidencyMode::Unconditional;
    if let RouteBlockStackMemorySpec::Streamable {
        require_streamable_weight_plan,
        window_sizes,
        ..
    } = &mut memory.block_stack
    {
        *require_streamable_weight_plan = false;
        *window_sizes = &[1, 4];
    }
    let named_contract = named.weights_free_memory_contract(&seq_def).unwrap();
    assert_eq!(
        named_contract
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    // Attaching an executable contract in the catalog must not change the underlying
    // generator descriptor, which may have been computed before the attachment.
    let mut descriptor_route = named.clone();
    descriptor_route.structure.memory_contract = None;
    assert_eq!(
        named.compute_descriptor(),
        descriptor_route.compute_descriptor()
    );
    let exported = crate::export::ExportedRouteV2::from_route_record(&named, None, false);
    let r4 = exported
        .features
        .iter()
        .find(|feature| feature.feature_id == "block_residency")
        .unwrap();
    assert!(r4.applicable);
    assert_eq!(
        r4.parameter_schema["window_size"]["allowed_values"],
        serde_json::json!([1, 4])
    );
    assert!(r4
        .conditions
        .iter()
        .any(|condition| condition == "deferred materialization"));
    assert_eq!(
        exported.memory.staged_residency_availability,
        "unconditionally_engaged"
    );

    // Marker-bearing artifacts remain conditional. The feature is potential support and does
    // not change the actual memory contract verdict for a snapshot without the marker.
    let mut marker = named.clone();
    marker
        .structure
        .memory_contract
        .as_mut()
        .unwrap()
        .block_stack = RouteBlockStackMemorySpec::StreamableWhenMarkerFile {
        marker: "merged.sentinel",
        window_sizes: &[1, 4],
        components: WINDOW_COMPS,
        requires_deferred_materialization: true,
        requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
        require_streamable_weight_plan: false,
        overlay_policy: RouteWindowOverlayPolicy::DisallowAllOverlays,
        dense_only: false,
    };
    let marker_apps = features.evaluate_route_record(&marker);
    assert!(marker_apps["block_residency"].applicable);
    assert!(marker_apps["block_residency"]
        .conditions
        .iter()
        .any(|condition| condition.contains("merged.sentinel")));
    assert_eq!(
        marker
            .weights_free_memory_contract(&seq_def)
            .unwrap()
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );

    // 1. Removing sequential offload support flips Rung 1 & Rung 4 off.
    let mut no_seq = route.clone();
    no_seq.structure.residency.supports_sequential_offload = false;
    let c_no_seq = no_seq.weights_free_memory_contract(&seq_def).unwrap();
    assert_eq!(
        c_no_seq
            .capability(MemoryStrategy::StagedResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );
    assert!(!features.evaluate_route_record(&no_seq)["block_residency"].applicable);
    assert_eq!(
        c_no_seq
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );

    // 2. Removing tiling_law flips Rung 2 off.
    let mut no_tile = route.clone();
    no_tile.structure.latent_codec.tiling_law = None;
    let c_no_tile = no_tile.weights_free_memory_contract(&seq_def).unwrap();
    assert_eq!(
        c_no_tile
            .capability(MemoryStrategy::BoundedDecode)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );
    assert!(!c_no_tile.lifecycle.decode_tiling);

    // 3. Making block layout non-streamable flips Rung 4 off.
    let mut non_stream = route.clone();
    non_stream
        .structure
        .weight_plan
        .plan
        .as_mut()
        .unwrap()
        .components[0]
        .block_layout = BlockLayout::Monolithic;
    let c_non_stream = non_stream.weights_free_memory_contract(&seq_def).unwrap();
    assert_eq!(
        c_non_stream
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );
    assert!(!features.evaluate_route_record(&non_stream)["block_residency"].applicable);

    // 4. Setting requires_control_overlay flips clean-base rungs 2/3/4 off structurally.
    let mut control_route = route.clone();
    control_route.structure.weight_plan.requires_control_overlay = true;
    assert!(!features.evaluate_route_record(&control_route)["block_residency"].applicable);
    let c_control = control_route
        .weights_free_memory_contract(&seq_def)
        .unwrap();
    assert_eq!(
        c_control
            .capability(MemoryStrategy::StagedResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    for rung in [
        MemoryStrategy::BoundedDecode,
        MemoryStrategy::BoundedAttention,
        MemoryStrategy::BoundedTransformerResidency,
    ] {
        assert_eq!(
            c_control.capability(rung).unwrap().support,
            MemoryStrategySupport::Missing,
            "{rung:?}"
        );
    }

    // 5. Declaring a withheld reason flips Rung 4 off structurally.
    let mut withheld = route.clone();
    if let Some(ref mut mem) = withheld.structure.memory_contract {
        if let RouteBlockStackMemorySpec::Streamable {
            ref mut withheld_reason,
            ..
        } = mem.block_stack
        {
            *withheld_reason = Some("held by measurement");
        }
    }
    let c_withheld = withheld.weights_free_memory_contract(&seq_def).unwrap();
    assert_eq!(
        c_withheld
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );

    // 6. Registry surface derivation works purely from RouteStructure::memory_contract.
    route.bindings.memory.contract = Some((None, stub_memory_contract, stub_safety_check));
    let reg = ProviderRegistryBuilder::new()
        .register_route(route)
        .build()
        .unwrap();
    let surfaces = reg.memory_contract_surfaces().unwrap();
    assert_eq!(surfaces.len(), 12);
}

#[test]
fn route_memory_derivation_covers_slice_d_extensions() {
    use crate::memory_strategy::{
        MemoryArchitectureFacts, MemoryBackend, MemoryBackendRealization,
        MemoryCalibrationIdentity, MemoryDecodeArtifactIdentity, MemoryDecodeGeometryPolicy,
        MemoryDecodeQualityDisposition, MemoryDecodeQualityFixture,
        MemoryDecodeQualityRuntimeIdentity, MemoryFormulaKind, MemoryFormulaVariable,
        MemoryGeometry, MemoryMode, MemoryNumericTier, MemoryPhase, MemoryStrategySupport,
        TransformerComponent, MEMORY_DECODE_QUALITY_ABI,
    };
    use crate::runtime::{IdentityWeights, LoadShape, OffloadPolicy, Precision};

    const VARS: &[MemoryFormulaVariable] = &[
        MemoryFormulaVariable::PixelCount,
        MemoryFormulaVariable::BatchCount,
    ];
    const FORMULA_PHASES: &[MemoryPhase] = &[MemoryPhase::Conditioning, MemoryPhase::Denoise];
    const EMPTY_PHASES: &[MemoryPhase] = &[];
    const PINS: &[(&str, &str)] = &[
        ("q4:sequential", "pinned-{route}-q4-seq-v1"),
        ("q4", "pinned-{route}-q4-v1"),
        ("fp32", "pinned-{route}-fp32-{policy}-v1"),
    ];
    const ALIASES: &[(&str, &str)] = &[("pilot_alias", "aliased")];
    const EXCLUSIONS: &[RouteDefaultEngagementExclusionSpec] =
        &[RouteDefaultEngagementExclusionSpec {
            selection: MemoryStrategy::BoundedAttention,
            excluded_rung: MemoryStrategy::BoundedDecode,
            evidence: "skip decode below q4",
            condition: RouteDefaultEngagementExclusionCondition::WhenEffectiveQuantIsNot(Quant::Q4),
        }];
    const TILES: &[u32] = &[512];
    const OVERLAPS: &[u32] = &[64];
    const WINDOWS: &[u32] = &[1];
    const COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

    let mut route = sample_flux_route();
    route.route_id = "pilot_slice_d";

    // 1. Affine formula + decoupled lifecycle_phases vs formula_phases_override + MlxMetalDeferredMmap
    // + StaticDynamicWidth + template calibration {route}/{tier}/{policy} + exclusions + pinned_load_shape.
    route.structure.memory_contract = Some(RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MlxMetalDeferredMmap {
            bounded_wired_residency: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::WhenSpecLoadShape(
            LoadShape::DeferredMaterialization,
        ),
        synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenSequentialOffload,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: TILES,
            overlaps: OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: true,
            decode_geometry_policy_family: Some("pilot_slice_d"),
            absent_when_component: Some("diffusion_video_vae"),
        },
        pid_decode: Some(RoutePidDecodeSpec {
            native_tile_edges: TILES,
            native_overlap: 64,
            pid_tile_edges: &[1024],
            pid_overlap: 128,
        }),
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: WINDOWS,
            components: COMPONENTS,
            requires_deferred_materialization: false,
            requires_sequential_offload: RouteWindowSequentialOffload::PolicyOnly,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::ControlOnly,
            withheld_reason: None,
            dense_only: true,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: EXCLUSIONS,
        resident_request_memory:
            crate::memory_strategy::ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::Affine,
            base_variables: VARS,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: Some(FORMULA_PHASES),
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "{route}-{tier}-{policy}-v1",
                route_label: "base",
                pins: PINS,
            },
            production_default: RouteCalibrationSource::Template {
                template: "prod-{route}-{tier}-{policy}-v1",
                route_label: "base",
                pins: PINS,
            },
            route_aliases: ALIASES,
        },
        architecture: RouteMemoryArchitectureSpec::StaticDynamicWidth {
            facts: RouteStaticArchitectureFacts {
                transformer_blocks: Some(24),
                vae_spatial_scale: Some(8),
                activation_dtype_width: Some(2),
                ..Default::default()
            },
            width: RouteStaticActivationWidth::FromSpecPrecision { bf16: 2, fp32: 4 },
        },
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_named_components: true,
            ..Default::default()
        },
        pinned_load_shape: Some(LoadShape::EagerMaterialization),
        lifecycle_phases_override: Some(EMPTY_PHASES),
    });

    // Check pinned_load_shape overrides spec.load_shape while WhenSpecLoadShape reads incoming spec.load_shape.
    let mut seq_def = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization);
    seq_def.resolved_route = Some("pilot_alias".to_owned());
    seq_def.control = Some(WeightsSource::Dir("/nonexistent/control".into()));

    let c1 = route.weights_free_memory_contract(&seq_def).unwrap();
    assert_eq!(c1.load_shape, LoadShape::EagerMaterialization);
    assert_eq!(
        c1.backend,
        MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: false,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        }
    );
    assert_eq!(
        c1.capability(MemoryStrategy::StagedResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    assert_eq!(
        c1.capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    assert_eq!(c1.lifecycle.phases, Vec::<MemoryPhase>::new());
    assert!(c1.lifecycle.synchronized_phase_release);
    assert_eq!(
        c1.formula,
        MemoryFormulaKind::Affine {
            variables: VARS.to_vec()
        }
    );
    assert_eq!(
        c1.calibration,
        Some(MemoryCalibrationIdentity::new(
            "aliased-bf16-sequential-v1",
            LoadShape::EagerMaterialization
        ))
    );
    assert_eq!(c1.default_engagement_exclusions.len(), 1);
    assert_eq!(c1.architecture_facts.activation_dtype_width, Some(2));

    // Check composite `{tier}:{policy}` pin vs `{tier}` pin and dense_only gating Rung 4 off on Q4.
    let mut q4_seq = seq_def.clone();
    q4_seq.quantize = Some(Quant::Q4);
    let c_q4_seq = route.weights_free_memory_contract(&q4_seq).unwrap();
    assert_eq!(
        c_q4_seq.calibration.as_ref().unwrap().fingerprint,
        "pinned-aliased-q4-seq-v1"
    );
    assert!(c_q4_seq.default_engagement_exclusions.is_empty());
    assert_eq!(
        c_q4_seq
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );

    let mut q4_res = q4_seq.clone();
    q4_res.offload_policy = OffloadPolicy::Resident;
    let c_q4_res = route.weights_free_memory_contract(&q4_res).unwrap();
    assert_eq!(
        c_q4_res.calibration.as_ref().unwrap().fingerprint,
        "pinned-aliased-q4-v1"
    );

    // Check fp32 pin + Fp32 activation width.
    let mut fp32_res = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
    fp32_res.precision = Precision::Fp32;
    let c_fp32 = route.weights_free_memory_contract(&fp32_res).unwrap();
    assert_eq!(
        c_fp32.calibration.as_ref().unwrap().fingerprint,
        "pinned-base-fp32-resident-v1"
    );
    assert_eq!(c_fp32.architecture_facts.activation_dtype_width, Some(4));

    // Check absent_when_component disables BoundedDecode.
    let mut with_diff_vae = seq_def.clone();
    with_diff_vae.components.insert(
        "diffusion_video_vae".to_owned(),
        WeightsSource::File("/nonexistent/vae.safetensors".into()),
    );
    let c_diff_vae = route.weights_free_memory_contract(&with_diff_vae).unwrap();
    assert_eq!(
        c_diff_vae
            .capability(MemoryStrategy::BoundedDecode)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );
    assert!(c_diff_vae.pid_decode_routes.is_none());

    // Check decode_geometry_policies suppresses pid_decode_routes and sets decode_geometry_policy_authoritative.
    let mut with_policy = seq_def
        .clone()
        .with_load_shape(LoadShape::EagerMaterialization);
    let policy_row = MemoryDecodeGeometryPolicy {
        quality_abi: MEMORY_DECODE_QUALITY_ABI,
        family: "pilot_slice_d".to_owned(),
        resolved_route: "pilot_alias".to_owned(),
        backend: MemoryBackend::Mlx,
        tier: MemoryNumericTier {
            precision: Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        },
        load_shape: LoadShape::EagerMaterialization,
        artifact: MemoryDecodeArtifactIdentity {
            repository: "SceneWorks/pilot-slice-d".to_owned(),
            revision: "a".repeat(40),
            variant: "bf16".to_owned(),
            fingerprint: format!("SceneWorks/pilot-slice-d@{}:bf16", "a".repeat(40)),
        },
        implementation_fingerprint: "b".repeat(64),
        mode: MemoryMode::TextToImage,
        overlay: Some("control".to_owned()),
        geometry: MemoryGeometry {
            width: 512,
            height: 512,
            batch: 1,
            frames: 1,
            reference_count: 0,
        },
        use_pid: false,
        tile_edge: 512,
        overlap: 64,
        metric: "max_abs_rgb_u8".to_owned(),
        maximum_error: 48,
        fixtures: [(7, 'a', 'b', 'c', 31), (99, 'd', 'e', 'f', 42)]
            .into_iter()
            .map(
                |(seed, latent, dense, tiled, observed_error)| MemoryDecodeQualityFixture {
                    seed,
                    production_latent_provenance: format!("pilot-slice-d@rev seed={seed}"),
                    production_latent_sha256: latent.to_string().repeat(64),
                    dense_output_sha256: dense.to_string().repeat(64),
                    tiled_output_sha256: tiled.to_string().repeat(64),
                    observed_error,
                },
            )
            .collect(),
        production_evidence_sha256: String::new(),
        disposition: MemoryDecodeQualityDisposition::Admitted,
    }
    .seal();
    let policy_identity = MemoryDecodeQualityRuntimeIdentity {
        artifact: policy_row.artifact.clone(),
    };
    with_policy = with_policy
        .with_decode_quality_runtime_identity(policy_identity)
        .with_decode_geometry_policies(vec![policy_row]);
    let c_policy = route.weights_free_memory_contract(&with_policy).unwrap();
    assert!(c_policy.decode_geometry_policy_authoritative);
    assert!(c_policy.pid_decode_routes.is_none());

    // Check decoupled PhaseWhenEmptyComponentWhenNonEmpty using formula_phases_override.
    if let Some(ref mut mem) = route.structure.memory_contract {
        mem.formula.mode = RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty;
        mem.pinned_load_shape = None;
        mem.backend = RouteMemoryBackendSpec::MLX_STANDARD;
        mem.staged_residency =
            RouteStagedResidencyMode::UnconditionalUnlessAdapters("no staged adapters");
        mem.codec = RouteCodecMemorySpec::DecodeGeometryPolicyOnly {
            family: "pilot_slice_d",
            clean_base_only: true,
        };
    }
    let c_decoupled = route.weights_free_memory_contract(&fp32_res).unwrap();
    assert_eq!(c_decoupled.lifecycle.phases, Vec::<MemoryPhase>::new());
    assert!(matches!(
        c_decoupled.formula,
        MemoryFormulaKind::PhaseEnvelope { ref phases, .. } if phases == FORMULA_PHASES
    ));
    let mut with_adapter = fp32_res.clone();
    with_adapter.adapters.push(crate::AdapterSpec::new(
        "/nonexistent/lora.safetensors".into(),
        1.0,
        crate::AdapterKind::Lora,
    ));
    let c_adapted = route.weights_free_memory_contract(&with_adapter).unwrap();
    assert!(matches!(
        c_adapted
            .capability(MemoryStrategy::StagedResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::StructurallyNotApplicable { .. }
    ));

    // Check Production architecture_facts_override works on Static and StreamableWhenMarkerFile / EagerOnly.
    let marker_dir = tempfile::tempdir().unwrap();
    std::fs::write(marker_dir.path().join("marker.json"), b"{}").unwrap();
    if let Some(ref mut mem) = route.structure.memory_contract {
        mem.architecture = RouteMemoryArchitectureSpec::Static(RouteStaticArchitectureFacts {
            transformer_blocks: Some(10),
            ..Default::default()
        });
        mem.block_stack = RouteBlockStackMemorySpec::StreamableWhenMarkerFile {
            marker: "marker.json",
            window_sizes: WINDOWS,
            components: COMPONENTS,
            requires_deferred_materialization: false,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            dense_only: true,
        };
        mem.staged_residency = RouteStagedResidencyMode::WhenSequentialAndEagerWithControl;
        mem.codec = RouteCodecMemorySpec::Missing;
    }
    let marker_spec = LoadSpec::new(WeightsSource::Dir(marker_dir.path().to_path_buf()))
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::EagerMaterialization);
    let mut marker_ctrl = marker_spec.clone();
    marker_ctrl.control = Some(WeightsSource::Dir("/nonexistent/control".into()));
    let c_prod = route
        .derive_memory_contract_with_overrides(
            &marker_ctrl,
            RouteMemoryDerivationMode::Production,
            RouteMemoryRuntimeFacts {
                architecture_facts_override: Some(MemoryArchitectureFacts {
                    transformer_blocks: Some(42),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(c_prod.architecture_facts.transformer_blocks, Some(42));
    assert_eq!(
        c_prod
            .capability(MemoryStrategy::StagedResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    assert_eq!(
        c_prod
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );

    // Without the marker file, R4 drops to Missing.
    let no_marker_dir = tempfile::tempdir().unwrap();
    let no_marker_spec = LoadSpec::new(WeightsSource::Dir(no_marker_dir.path().to_path_buf()));
    let c_no_marker = route.weights_free_memory_contract(&no_marker_spec).unwrap();
    assert_eq!(
        c_no_marker
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );

    // EagerOnly rejects DeferredMaterialization at load validation.
    if let Some(ref mut mem) = route.structure.memory_contract {
        mem.block_stack = RouteBlockStackMemorySpec::EagerOnly;
    }
    assert!(route.weights_free_memory_contract(&seq_def).is_err());

    // Overlay surface universes attach sentinel control/identity LoadSpec overlays cleanly.
    let ctrl_specs = RouteMemorySurfaceUniverse::StandardCandleWithControlDir("/c").surface_specs();
    assert_eq!(ctrl_specs.len(), 12);
    assert!(ctrl_specs
        .iter()
        .all(|s| s.spec.control == Some(WeightsSource::Dir("/c".into()))));
    let id_specs = RouteMemorySurfaceUniverse::StandardCandleWithIdentity {
        encoder_file: "/e",
        eva_file: "/v",
        face_dir: "/f",
    }
    .surface_specs();
    assert_eq!(id_specs.len(), 12);
    assert!(id_specs.iter().all(|s| {
        s.spec.identity
            == Some(IdentityWeights {
                encoder: Some(WeightsSource::File("/e".into())),
                eva: Some(WeightsSource::File("/v".into())),
                face_dir: Some(WeightsSource::Dir("/f".into())),
            })
    }));
}
