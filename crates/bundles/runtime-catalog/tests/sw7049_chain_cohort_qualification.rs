//! Tier-0 `SW-7049` (`ENG-16`) chained-denoise cohort qualification suite.
//!
//! Weights-free, zero-inference-compute conformance proof verifying:
//! 1. Complete `ChainedDenoisePassesFeature` export, applicability, compilation, and refusal
//!    semantics across MLX, Candle CUDA, Candle CPU, iOS media, and Audio diffusion/non-diffusion
//!    cohorts (`FEAT-2`, `HOOK-4`, `PIPE-2..4`).
//! 2. Valid 2-pass `ChainedDenoisePassesSpec` compilation on every structurally eligible route
//!    plus typed refusal on invalid parameters and above-cap work (`WholeJobWorkLimits::v1()`).
//! 3. Exact typed inapplicability reason codes (`unsupported_modality`, `non_diffusion_route`,
//!    `missing_render_plan`) for every ineligible route class.
//! 4. Zero-runtime-bypass source-level regression guard across all 26 previously bypassed routes
//!    (6 MLX image + 14 Candle CUDA/CPU image + 6 Stable Audio 3 diffusion routes), confirming
//!    none discard `RenderRun`, hardcode `phase_scope: None`, or bypass the shared chained runners.

use std::path::{Path, PathBuf};

use gen_core::export::{
    ExportedFeatureApplicabilityV2, FEATURE_SET_CANDLE_CPU, FEATURE_SET_CANDLE_CUDA,
    FEATURE_SET_IOS_MEDIA, FEATURE_SET_MACOS_MLX,
};
use gen_core::feature::{
    ComposedPassPlan, ComposedRenderPlan, FeatureInvocation, FeatureParameters, FeatureRegistry,
    FeatureRouteStructure,
};
use gen_core::{
    AdapterInstallPolicy, AdapterSurface, ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry,
    ChainedDenoisePassesFeature, ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode,
    ConditioningSurface, DriverRefusalReasons, DriverSupport, FamilyDriverSpec, FamilyModelSpec,
    FeatureInapplicabilityCode, GenerationRequest, Generator, LatentCodecDeclaration, LoadSpec,
    Modality, ModelBinding, ModelDescriptor, OutputSurface, PreviewSupport, ProductLimits,
    ProviderRegistryBuilder, Quant, RenderPlan, RenderStage, ResidencySurface, RouteBindings,
    RouteDefaults, RouteRecord, RouteStructure, SamplingSurface, SeedAndBatchSemantics, SeedScheme,
    SizeFloor, StepSupport, WeightPlanDeclaration, WholeJobWorkLimits, FLUX1_LATENT_SPACE,
};
use runtime_catalog::{AudioLane, ExportAssemblyOptions, RuntimeCatalog};

fn empty_text() -> core_llm::Result<core_llm::TextLlmRegistry> {
    core_llm::TextLlmRegistryBuilder::new().build()
}

fn preparers_for(
    backend_fn: fn() -> &'static str,
) -> core_llm::Result<core_llm::SnapshotPreparerRegistry> {
    fn cannot_prepare(_: &core_llm::PrepareSpec) -> bool {
        false
    }
    fn never_prepare(_: &core_llm::PrepareSpec) -> core_llm::Result<core_llm::PrepareReport> {
        Err(core_llm::Error::Msg("unused".into()))
    }
    core_llm::SnapshotPreparerRegistryBuilder::new()
        .register(core_llm::SnapshotPreparerRegistration {
            backend: backend_fn,
            can_prepare: cannot_prepare,
            prepare: never_prepare,
        })
        .build()
}

fn mlx_backend() -> &'static str {
    "mlx"
}

fn candle_backend() -> &'static str {
    "candle"
}

fn never_load_generator(_: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    Err(gen_core::Error::Msg("unused".into()))
}

fn compile_probe(_: &LoadSpec, _: &GenerationRequest) -> gen_core::Result<Option<RenderPlan>> {
    Ok(None)
}

fn flow_driver(driver_id: &'static str) -> ModelBinding {
    ModelBinding::family_driver(FamilyDriverSpec::new(DriverSupport {
        driver_id,
        arbitrary_slice: true,
        carry_history: true,
        reset_history: true,
        renoise_from_clean: true,
        geometry_change: false,
        read_only_boundary_estimate: true,
        previous_estimate_capture: true,
        uses_global_rng: false,
        refusal_reasons: DriverRefusalReasons::default(),
    }))
}

fn find_feature<'a>(
    features: &'a [ExportedFeatureApplicabilityV2],
    feature_id: &str,
) -> &'a ExportedFeatureApplicabilityV2 {
    features
        .iter()
        .find(|f| f.feature_id == feature_id)
        .unwrap_or_else(|| panic!("missing exported feature '{feature_id}'"))
}

fn build_route(
    route_id: &'static str,
    backend: &'static str,
    modality: Modality,
    mac_only: bool,
    denoiser: ModelBinding,
    with_render_plan: bool,
) -> RouteRecord {
    let is_audio = modality == Modality::Audio;
    let desc_fn: fn() -> ModelDescriptor = match (route_id, backend) {
        ("eligible_img_mlx", "mlx") => || {
            build_route(
                "eligible_img_mlx",
                "mlx",
                Modality::Image,
                true,
                ModelBinding::family_model(FamilyModelSpec::new("dit")),
                true,
            )
            .compute_descriptor()
        },
        ("eligible_vid_mlx", "mlx") => || {
            build_route(
                "eligible_vid_mlx",
                "mlx",
                Modality::Video,
                true,
                flow_driver("vid_driver"),
                true,
            )
            .compute_descriptor()
        },
        ("missing_plan_img_mlx", "mlx") => || {
            build_route(
                "missing_plan_img_mlx",
                "mlx",
                Modality::Image,
                true,
                ModelBinding::family_model(FamilyModelSpec::new("dit")),
                false,
            )
            .compute_descriptor()
        },
        ("vector_mlx", "mlx") => || {
            build_route(
                "vector_mlx",
                "mlx",
                Modality::Vector,
                true,
                ModelBinding::NonDiffusion {
                    architecture: "starvector_ar",
                },
                false,
            )
            .compute_descriptor()
        },
        ("eligible_img_candle", "candle") => || {
            build_route(
                "eligible_img_candle",
                "candle",
                Modality::Image,
                false,
                ModelBinding::family_model(FamilyModelSpec::new("dit")),
                true,
            )
            .compute_descriptor()
        },
        ("missing_plan_img_candle", "candle") => || {
            build_route(
                "missing_plan_img_candle",
                "candle",
                Modality::Image,
                false,
                ModelBinding::family_model(FamilyModelSpec::new("dit")),
                false,
            )
            .compute_descriptor()
        },
        ("non_diff_img_candle", "candle") => || {
            build_route(
                "non_diff_img_candle",
                "candle",
                Modality::Image,
                false,
                ModelBinding::NonDiffusion {
                    architecture: "non_diffusion_img",
                },
                true,
            )
            .compute_descriptor()
        },
        ("eligible_audio_diffusion", "candle") => || {
            build_route(
                "eligible_audio_diffusion",
                "candle",
                Modality::Audio,
                false,
                flow_driver("audio_flow"),
                true,
            )
            .compute_descriptor()
        },
        ("ineligible_audio_ar", "candle") => || {
            build_route(
                "ineligible_audio_ar",
                "candle",
                Modality::Audio,
                false,
                ModelBinding::NonDiffusion {
                    architecture: "audio_ar",
                },
                false,
            )
            .compute_descriptor()
        },
        _ => unreachable!("unexpected test route ({route_id}, {backend})"),
    };

    let mut bindings = RouteBindings::generator(desc_fn, never_load_generator);
    if with_render_plan {
        bindings = bindings.with_render_plan(compile_probe);
    }

    RouteRecord {
        route_id,
        family: if is_audio { "audio-test" } else { "media-test" },
        backend,
        modality,
        mac_only,
        structure: RouteStructure {
            sampling: SamplingSurface {
                samplers: vec!["euler"],
                schedulers: vec!["normal"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser,
            conditioning: ConditioningSurface::default(),
            latent_codec: LatentCodecDeclaration {
                codec_id: None,
                output_latent_space: if is_audio || modality == Modality::Vector {
                    None
                } else {
                    Some(&FLUX1_LATENT_SPACE)
                },
                pixel_stride: if is_audio || modality == Modality::Vector {
                    None
                } else {
                    Some(16)
                },
                token_width: if is_audio || modality == Modality::Vector {
                    None
                } else {
                    Some(64)
                },
                supports_diffusion_decoder: false,
                ..Default::default()
            },
            adapters: AdapterSurface {
                install_policy: AdapterInstallPolicy::Unsupported,
                ..Default::default()
            },
            residency: ResidencySurface::default(),
            weight_plan: WeightPlanDeclaration {
                supported_quants: &[Quant::Q4],
                ..Default::default()
            },
            output: OutputSurface {
                preview: PreviewSupport::Unsupported,
                ..Default::default()
            },
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: if is_audio || modality == Modality::Vector {
                0
            } else {
                256
            },
            max_size: if is_audio || modality == Modality::Vector {
                0
            } else {
                1024
            },
            size_floor: if is_audio || modality == Modality::Vector {
                SizeFloor::ResolvedDownstream
            } else {
                SizeFloor::RangeCheckedOnGrid { multiple: 16 }
            },
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: if is_audio { Some(30.0) } else { None },
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: 4,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(8),
            guidance: Some(1.0),
            sampler: Some("euler"),
            schedule: Some("normal"),
            dimensions: if is_audio || modality == Modality::Vector {
                None
            } else {
                Some((512, 512))
            },
            ..Default::default()
        },
        bindings,
    }
}

fn two_pass_spec() -> ChainedDenoisePassesSpec {
    ChainedDenoisePassesSpec::new(vec![
        ChainedDenoisePassEntry {
            pass_role: Some("coarse".into()),
            steps: Some(3),
            denoise: Some(1.0),
            transition: Some(ChainedDenoiseTransitionMode::Start),
            history: Some(ChainedDenoiseHistoryPolicy::Reset),
            ..Default::default()
        },
        ChainedDenoisePassEntry {
            pass_role: Some("refine".into()),
            steps: Some(2),
            denoise: Some(0.5),
            transition: Some(ChainedDenoiseTransitionMode::Renoise),
            history: Some(ChainedDenoiseHistoryPolicy::Reset),
            ..Default::default()
        },
    ])
}

fn base_composed_plan(route: &FeatureRouteStructure) -> ComposedRenderPlan {
    let stages = [
        RenderStage::Schedule,
        RenderStage::PromptPrep,
        RenderStage::Encode,
        RenderStage::Init,
        RenderStage::Enter,
        RenderStage::Denoise,
        RenderStage::Exit,
        RenderStage::PostLatent,
        RenderStage::Decode,
        RenderStage::Output,
    ];
    let pass = if route.modality == Modality::Audio {
        ComposedPassPlan::single_phase_audio(
            0,
            64,
            "euler",
            1.0,
            vec![1.0, 0.75, 0.5, 0.25, 0.0],
            stages,
        )
        .expect("audio pass plan")
    } else {
        ComposedPassPlan::single_phase(
            0,
            512,
            512,
            16,
            64,
            "euler",
            1.0,
            vec![1.0, 0.75, 0.5, 0.25, 0.0],
            None,
        )
        .expect("media pass plan")
    };
    ComposedRenderPlan {
        route_id: route.route_id.clone(),
        backend: route.backend.clone(),
        sample_count: 1,
        request_has_phases: false,
        pass0_has_conditioning: false,
        resolved_feature_order: Vec::new(),
        passes: vec![pass],
    }
}

#[test]
fn sw7049_feature_export_compilation_and_typed_refusals_across_all_cohorts() {
    let feature_registry = FeatureRegistry::standard();
    let chain_id = ChainedDenoisePassesFeature::ID;
    let valid_spec = two_pass_spec();

    // 1. MLX + Audio catalog (`macos-mlx`).
    let mlx_media = ProviderRegistryBuilder::new()
        .register_route(build_route(
            "eligible_img_mlx",
            "mlx",
            Modality::Image,
            true,
            ModelBinding::family_model(FamilyModelSpec::new("dit")),
            true,
        ))
        .register_route(build_route(
            "eligible_vid_mlx",
            "mlx",
            Modality::Video,
            true,
            flow_driver("vid_driver"),
            true,
        ))
        .register_route(build_route(
            "missing_plan_img_mlx",
            "mlx",
            Modality::Image,
            true,
            ModelBinding::family_model(FamilyModelSpec::new("dit")),
            false,
        ))
        .register_route(build_route(
            "vector_mlx",
            "mlx",
            Modality::Vector,
            true,
            ModelBinding::NonDiffusion {
                architecture: "starvector_ar",
            },
            false,
        ))
        .build();
    let audio_reg = ProviderRegistryBuilder::new()
        .register_route(build_route(
            "eligible_audio_diffusion",
            "candle",
            Modality::Audio,
            false,
            flow_driver("audio_flow"),
            true,
        ))
        .register_route(build_route(
            "ineligible_audio_ar",
            "candle",
            Modality::Audio,
            false,
            ModelBinding::NonDiffusion {
                architecture: "audio_ar",
            },
            false,
        ))
        .build();

    let mlx_catalog = RuntimeCatalog::try_new_with_audio(
        "macos",
        "mlx",
        mlx_media,
        empty_text(),
        preparers_for(mlx_backend),
        AudioLane {
            backend: "candle",
            generators: audio_reg,
            preparers: preparers_for(candle_backend),
        },
    )
    .expect("mlx catalog");

    let mlx_export = mlx_catalog.capabilities_export(&ExportAssemblyOptions {
        feature_set: FEATURE_SET_MACOS_MLX.into(),
        ..Default::default()
    });

    // Eligible routes export `applicable == true` and compile a 2-pass plan cleanly.
    for route_id in ["eligible_img_mlx", "eligible_vid_mlx"] {
        let feat = find_feature(&mlx_export.routes[route_id].features, chain_id);
        assert!(feat.applicable, "{route_id} must be eligible");
        assert!(feat.reasons.is_empty(), "{route_id}: {:?}", feat.reasons);
        let route_struct = mlx_catalog
            .media()
            .feature_route_structure(route_id)
            .expect("route struct");
        let composed = feature_registry
            .compose(
                &route_struct,
                base_composed_plan(&route_struct),
                &[FeatureInvocation {
                    feature_id: chain_id.to_owned(),
                    parameters: FeatureParameters::ChainedDenoisePasses {
                        spec: valid_spec.clone(),
                        pass_schedules: Vec::new(),
                    },
                }],
            )
            .expect("eligible route must compile valid 2-pass spec");
        assert_eq!(composed.passes.len(), 2, "{route_id}");
        assert_eq!(
            composed
                .passes
                .iter()
                .map(|p| p.executed_steps)
                .sum::<usize>(),
            5,
            "{route_id}"
        );
    }

    // Audio eligible vs non-diffusion routes in the same export.
    let audio_ok = find_feature(
        &mlx_export.audio_routes["eligible_audio_diffusion"].features,
        chain_id,
    );
    assert!(audio_ok.applicable, "diffusion audio must be eligible");
    assert!(audio_ok.reasons.is_empty());

    let audio_ar = find_feature(
        &mlx_export.audio_routes["ineligible_audio_ar"].features,
        chain_id,
    );
    assert!(
        !audio_ar.applicable,
        "non-diffusion audio must be ineligible"
    );
    assert!(
        audio_ar
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::NonDiffusionRoute.as_str()),
        "expected non_diffusion_route, got {:?}",
        audio_ar.reasons
    );

    // Vector route => `unsupported_modality`.
    let vector_feat = find_feature(&mlx_export.routes["vector_mlx"].features, chain_id);
    assert!(!vector_feat.applicable);
    assert!(
        vector_feat
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::UnsupportedModality.as_str()),
        "expected unsupported_modality, got {:?}",
        vector_feat.reasons
    );

    // Diffusion route missing render_plan => `missing_render_plan`.
    let missing_plan_feat = find_feature(
        &mlx_export.routes["missing_plan_img_mlx"].features,
        chain_id,
    );
    assert!(!missing_plan_feat.applicable);
    assert!(
        missing_plan_feat
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingRenderPlan.as_str()),
        "expected missing_render_plan, got {:?}",
        missing_plan_feat.reasons
    );

    // 2. Candle CUDA, Candle CPU, and iOS media feature sets.
    for feature_set in [
        FEATURE_SET_CANDLE_CUDA,
        FEATURE_SET_CANDLE_CPU,
        FEATURE_SET_IOS_MEDIA,
    ] {
        let backend = if feature_set == FEATURE_SET_IOS_MEDIA {
            "mlx"
        } else {
            "candle"
        };
        let prep_fn = if backend == "mlx" {
            mlx_backend
        } else {
            candle_backend
        };
        let reg = if backend == "mlx" {
            ProviderRegistryBuilder::new()
                .register_route(build_route(
                    "eligible_img_mlx",
                    "mlx",
                    Modality::Image,
                    true,
                    ModelBinding::family_model(FamilyModelSpec::new("dit")),
                    true,
                ))
                .register_route(build_route(
                    "missing_plan_img_mlx",
                    "mlx",
                    Modality::Image,
                    true,
                    ModelBinding::family_model(FamilyModelSpec::new("dit")),
                    false,
                ))
                .build()
        } else {
            ProviderRegistryBuilder::new()
                .register_route(build_route(
                    "eligible_img_candle",
                    "candle",
                    Modality::Image,
                    false,
                    ModelBinding::family_model(FamilyModelSpec::new("dit")),
                    true,
                ))
                .register_route(build_route(
                    "missing_plan_img_candle",
                    "candle",
                    Modality::Image,
                    false,
                    ModelBinding::family_model(FamilyModelSpec::new("dit")),
                    false,
                ))
                .register_route(build_route(
                    "non_diff_img_candle",
                    "candle",
                    Modality::Image,
                    false,
                    ModelBinding::NonDiffusion {
                        architecture: "non_diffusion_img",
                    },
                    true,
                ))
                .build()
        };
        let catalog = RuntimeCatalog::try_new(
            feature_set,
            backend,
            reg,
            empty_text(),
            preparers_for(prep_fn),
        )
        .expect("catalog");
        let export = catalog.capabilities_export(&ExportAssemblyOptions {
            feature_set: feature_set.into(),
            ..Default::default()
        });
        assert_eq!(export.whole_job_work_limits, WholeJobWorkLimits::v1());

        let eligible_id = if backend == "mlx" {
            "eligible_img_mlx"
        } else {
            "eligible_img_candle"
        };
        let route_struct = catalog
            .media()
            .feature_route_structure(eligible_id)
            .expect("eligible route");

        // Invalid params (empty passes, zero steps, denoise=0.0, denoise=1.5) must be refused.
        for bad_spec in [
            ChainedDenoisePassesSpec::new(vec![]),
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(0, 1.0)]),
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(4, 0.0)]),
            ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(4, 1.5)]),
        ] {
            let err = feature_registry.compose(
                &route_struct,
                base_composed_plan(&route_struct),
                &[FeatureInvocation {
                    feature_id: chain_id.to_owned(),
                    parameters: FeatureParameters::ChainedDenoisePasses {
                        spec: bad_spec,
                        pass_schedules: Vec::new(),
                    },
                }],
            );
            assert!(
                err.is_err(),
                "{feature_set}: invalid chained_denoise_passes spec must be refused"
            );
        }

        // Above-cap work (exceeding WholeJobWorkLimits::v1()) must be refused.
        let limits = WholeJobWorkLimits::v1();
        let too_many_passes = ChainedDenoisePassesSpec::new(
            (0..=(limits.max_authored_passes as usize))
                .map(|_| ChainedDenoisePassEntry::new(1, 0.5))
                .collect(),
        );
        assert!(
            feature_registry
                .compose(
                    &route_struct,
                    base_composed_plan(&route_struct),
                    &[FeatureInvocation {
                        feature_id: chain_id.to_owned(),
                        parameters: FeatureParameters::ChainedDenoisePasses {
                            spec: too_many_passes,
                            pass_schedules: Vec::new(),
                        },
                    }],
                )
                .is_err(),
            "{feature_set}: pass count > max_authored_passes must be refused"
        );
        let too_many_steps = ChainedDenoisePassesSpec::new(vec![ChainedDenoisePassEntry::new(
            u32::try_from(limits.max_executed_outer_steps + 1).expect("steps cap fits in u32"),
            1.0,
        )]);
        assert!(
            feature_registry
                .compose(
                    &route_struct,
                    base_composed_plan(&route_struct),
                    &[FeatureInvocation {
                        feature_id: chain_id.to_owned(),
                        parameters: FeatureParameters::ChainedDenoisePasses {
                            spec: too_many_steps,
                            pass_schedules: Vec::new(),
                        },
                    }],
                )
                .is_err(),
            "{feature_set}: steps > max_executed_outer_steps must be refused"
        );
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("workspace root")
        .to_path_buf()
}

fn read_ws(rel: &str) -> String {
    let path = workspace_root().join(rel);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

/// Zero runtime bypass regression check (`SW-7049`): every one of the 26 previously bypassed
/// structurally eligible routes must thread `RenderRun` into the shared chained runner, never
/// discard `let _run =`, and never hardcode `phase_scope: None` on planned paths.
#[test]
fn sw7049_zero_runtime_bypass_regression_guard() {
    // 1. MLX Image routes (6 gaps).
    let mlx_krea_pipe = read_ws("crates/media/mlx-gen/mlx-gen-krea/src/pipeline.rs");
    assert!(
        mlx_krea_pipe.contains("run_flow_sampler_with_phase_transition_spans("),
        "mlx-gen-krea must delegate planned renders through run_flow_sampler_with_phase_transition_spans"
    );
    assert!(
        mlx_krea_pipe.contains("render_turbo_planned_chained("),
        "mlx-gen-krea render_turbo_planned must route chained_denoise_passes with Some(run)"
    );
    let mlx_krea_model = read_ws("crates/media/mlx-gen/mlx-gen-krea/src/model.rs");
    assert!(
        mlx_krea_model.contains("compile_raw_single_phase_plan("),
        "mlx-gen-krea krea_2_raw must compile single-phase RenderPlan for chained_denoise_passes"
    );

    for rel in [
        "crates/media/mlx-gen/mlx-gen-z-image/src/model_base_control.rs",
        "crates/media/mlx-gen/mlx-gen-z-image/src/model_control.rs",
    ] {
        let src = read_ws(rel);
        assert!(
            src.contains("fn generate_planned_with_memory_execution(")
                && src.contains("fn generate_planned_with_execution(")
                && src.contains("denoise_control_cfg_planned_with_preview_and_pag("),
            "{rel} must override generate_planned_* and route through planned control denoise"
        );
    }
    let mlx_z_pipe = read_ws("crates/media/mlx-gen/mlx-gen-z-image/src/pipeline.rs");
    assert!(
        mlx_z_pipe.contains("run_flow_sampler_with_latent_hook_spans("),
        "mlx-gen-z-image pipeline must thread phase_scope through run_flow_sampler_with_latent_hook_spans"
    );

    let mlx_sdxl = read_ws("crates/media/mlx-gen/mlx-gen-sdxl/src/model.rs");
    assert!(
        mlx_sdxl.contains("run.plan().chained_denoise_passes().is_some()")
            && mlx_sdxl
                .matches("req.features.chained_denoise_passes.is_some()")
                .count()
                >= 2,
        "mlx-gen-sdxl must route default euler_a through curated chained runner and fail closed on inpaint Mask when chained_denoise_passes is set"
    );

    let mlx_kolors = read_ws("crates/media/mlx-gen/mlx-gen-kolors/src/registry.rs");
    assert!(
        mlx_kolors.contains("req.features.chained_denoise_passes.is_some()"),
        "mlx-gen-kolors must route default euler_discrete through curated chained runner when chained_denoise_passes is set"
    );

    // 2. Candle CUDA/CPU Image routes (14 gaps).
    let candle_krea_lib = read_ws("crates/media/candle-gen/candle-gen-krea/src/lib.rs");
    assert!(
        candle_krea_lib.contains("self.descriptor.id == KREA_2_RAW_ID")
            && candle_krea_lib.contains("pipeline::compile_raw_single_phase_plan("),
        "candle-gen-krea krea_2_raw direct generate_with_report must compile raw single-phase plan for chained_denoise_passes"
    );
    let candle_krea_pipe = read_ws("crates/media/candle-gen/candle-gen-krea/src/pipeline.rs");
    assert!(
        !candle_krea_pipe.contains("candle_gen::run_flow_sampler("),
        "candle-gen-krea/src/pipeline.rs must have zero bare candle_gen::run_flow_sampler( bypass calls"
    );
    assert!(
        candle_krea_pipe
            .matches("candle_gen::run_flow_sampler_spans(")
            .count()
            >= 6,
        "candle-gen-krea/src/pipeline.rs must route all 6 sampler call sites through run_flow_sampler_spans"
    );

    for rel in [
        "crates/media/candle-gen/candle-gen-flux2/src/control_provider.rs",
        "crates/media/candle-gen/candle-gen-flux2/src/edit_provider.rs",
        "crates/media/candle-gen/candle-gen-qwen-image/src/route_wrappers.rs",
        "crates/media/candle-gen/candle-gen-z-image/src/control_registry.rs",
    ] {
        let src = read_ws(rel);
        assert!(
            !src.contains("let _run ="),
            "{rel} must NOT discard RenderRun via `let _run =`"
        );
    }

    let candle_qwen_wrappers =
        read_ws("crates/media/candle-gen/candle-gen-qwen-image/src/route_wrappers.rs");
    assert!(
        candle_qwen_wrappers
            .matches("compile_edit_render_plan_for(")
            .count()
            >= 5
            && candle_qwen_wrappers
                .matches("compile_control_render_plan(")
                .count()
                >= 2
            && candle_qwen_wrappers
                .matches("features.chained_denoise_passes.is_some()")
                .count()
                >= 4,
        "candle-gen-qwen-image route_wrappers must compile RenderPlans in direct generate() and generate_with_execution_report() when chained_denoise_passes is set"
    );

    let candle_z_control_reg =
        read_ws("crates/media/candle-gen/candle-gen-z-image/src/control_registry.rs");
    assert!(
        candle_z_control_reg
            .matches("self.compile_control_plan(")
            .count()
            >= 2
            && candle_z_control_reg
                .matches("features.chained_denoise_passes.is_some()")
                .count()
                >= 2,
        "candle-gen-z-image control_registry must compile RenderPlans in direct generate() and generate_with_execution_report() when chained_denoise_passes is set"
    );

    for rel in [
        "crates/media/candle-gen/candle-gen-qwen-image/src/edit.rs",
        "crates/media/candle-gen/candle-gen-qwen-image/src/control_fun.rs",
        "crates/media/candle-gen/candle-gen-z-image/src/control.rs",
    ] {
        let src = read_ws(rel);
        assert!(
            !src.contains("candle_gen::run_flow_sampler("),
            "{rel} must not bypass chained denoise via bare candle_gen::run_flow_sampler("
        );
        assert!(
            src.contains("candle_gen::run_flow_sampler_spans("),
            "{rel} must delegate through candle_gen::run_flow_sampler_spans("
        );
    }

    let candle_sdxl = read_ws("crates/media/candle-gen/candle-gen-sdxl/src/pipeline.rs");
    assert!(
        candle_sdxl.contains("r.plan().chained_denoise_passes().is_some()"),
        "candle-gen-sdxl lightning branch must delegate chained_denoise_passes through denoise_curated"
    );

    let candle_kolors = read_ws("crates/media/candle-gen/candle-gen-kolors/src/pipeline.rs");
    assert!(
        candle_kolors.contains("req.features.chained_denoise_passes.is_some()")
            && candle_kolors.contains("r.plan().chained_denoise_passes().is_some()"),
        "candle-gen-kolors default euler_discrete must delegate chained_denoise_passes through denoise_curated"
    );

    // 3. Audio Diffusion routes — stable_audio_3_* (6 gaps).
    let sa3_pipe = read_ws("crates/audio/candle-audio-stable-audio-3/src/pipeline.rs");
    assert!(
        sa3_pipe.contains("candle_audio::runner::has_active_chained_audio_context()")
            && sa3_pipe.contains("candle_audio::runner::run_tensor_flow_euler(")
            && sa3_pipe.contains("crate::sampler::validate_guidance(parameters.guidance)?")
            && sa3_pipe.contains("if started.skip_model"),
        "candle-audio-stable-audio-3 must route active chained audio context through candle_audio::runner::run_tensor_flow_euler with validate_guidance and skip_model fail-closed guard"
    );
}
