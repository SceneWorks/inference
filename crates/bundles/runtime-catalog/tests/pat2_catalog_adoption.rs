//! Tier 0 `PAT-2` catalog adoption conformance suite (`SW-7011` / `ENG-12`).
//!
//! Proves across `RuntimeCatalog` and `sga.capabilities/2` exports (`macos-mlx`, `candle-cuda`,
//! `candle-cpu`, `ios-media`) that:
//! - Every `AttentionOp`-backed media transformer route (`FamilyModel` and `FamilyDriver`, across
//!   image/video/conditioned sub-routes) automatically exports `"head_chunked_attention"` with
//!   `class == "equivalent"`, `applicable == true`, populated `memory_effect`, and
//!   `requires_capabilities == ["attention_op"]` with ZERO edits to family crates or export code.
//! - Non-diffusion routes lacking `AttentionOp` export `"head_chunked_attention"` with
//!   `applicable == false` and `missing_bounded_attention_support`, and removing the shared-layer
//!   precondition flips applicability immediately (`HOOK-4`).
//! - `HeadChunkedAttentionFeature` composes conflict-free with `bounded_attention`,
//!   `block_residency`, `bounded_decode`, `low_res_start`, `pag`, `hires_fix`, and
//!   `trajectory_observer`.
//! - `discover_equivalent_feature_measures` and `select_equivalent_feature_admission` dynamically
//!   discover, price, and select `"head_chunked_attention"` across every `AttentionOp`-backed
//!   route in the catalog while bridging into `MemoryStrategy::BoundedAttention` with zero edits
//!   to SceneWorks admission.

use std::borrow::Cow;

use gen_core::attention::{
    price_head_chunked_r3_attention, AttnChunkAxis, AttnPolicy, R3AttentionShape,
    CONSTRAINED_ATTN_SCORES_BUDGET,
};
use gen_core::export::{
    canonical_bytes_equal, semantic_equal, CapabilitiesExportV2, FEATURE_SET_CANDLE_CPU,
    FEATURE_SET_CANDLE_CUDA, FEATURE_SET_IOS_MEDIA, FEATURE_SET_MACOS_MLX,
};
use gen_core::feature::{
    ComposedPassPlan, ComposedRenderPlan, FeatureInvocation, FeatureParameters, FeatureRegistry,
    FeatureRouteStructure, HeadChunkedAttentionFeature,
};
use gen_core::memory_strategy::{
    discover_equivalent_feature_measures, price_head_chunked_r3_candidate,
    select_equivalent_feature_admission, select_equivalent_r3_admission, MemoryBackendRealization,
    MemoryBudget, MemoryParameterRanges, MemoryProviderContract, MemoryStrategy,
    MemoryStrategySupport, MemoryWindowMaterialization,
};
use gen_core::{
    AdapterInstallPolicy, AdapterSurface, BlockResidencyFeature, BoundedAttentionFeature,
    BoundedDecodeFeature, ConditioningKind, ConditioningSurface, DriverRefusalReasons,
    DriverSupport, FamilyDriverSpec, FamilyModelSpec, GenerationRequest, Generator,
    HiresFixFeature, LatentCodecDeclaration, LoadSpec, LowResStartFeature, Modality, ModelBinding,
    ModelDescriptor, OutputSurface, PagCapability, PagFeature, Pass0ConditioningRequirement,
    PreviewSupport, ProductLimits, ProviderRegistryBuilder, Quant, RenderPlan, ResidencySurface,
    RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SamplingSurface,
    SeedAndBatchSemantics, SeedScheme, SizeFloor, StepSupport, TrajectoryObserverFeature,
    WeightPlanDeclaration, FLUX1_LATENT_SPACE, KL2D_16CH_TILING_LAW,
};
use runtime_catalog::{ExportAssemblyOptions, RuntimeCatalog};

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

fn build_transformer_image_route(
    route_id: &'static str,
    backend: &'static str,
    mac_only: bool,
) -> RouteRecord {
    let desc_fn: fn() -> ModelDescriptor = match (route_id, backend) {
        ("flux1_dev_route", "mlx") => {
            || build_transformer_image_route("flux1_dev_route", "mlx", true).compute_descriptor()
        }
        ("flux1_dev_route", "candle") => || {
            build_transformer_image_route("flux1_dev_route", "candle", false).compute_descriptor()
        },
        ("ios_dit_route", "mlx") => {
            || build_transformer_image_route("ios_dit_route", "mlx", true).compute_descriptor()
        }
        _ => unreachable!(),
    };
    RouteRecord {
        route_id,
        family: "flux",
        backend,
        modality: Modality::Image,
        mac_only,
        structure: RouteStructure {
            sampling: SamplingSurface {
                samplers: vec!["euler"],
                schedulers: vec!["simple"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: ModelBinding::family_model(
                FamilyModelSpec::new("flux1_mmdit")
                    .with_low_res_start()
                    .with_pag(PagCapability {
                        num_blocks: 57,
                        block_domain: Cow::Borrowed("layers"),
                        default_layers: vec![28],
                        default_start: 0.0,
                        default_stop: 1.0,
                        recommended_scale: 1.5,
                        max_scale: 5.0,
                    }),
            ),
            conditioning: ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                ..Default::default()
            },
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("flux1_ae"),
                output_latent_space: Some(&FLUX1_LATENT_SPACE),
                pixel_stride: Some(16),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                ..Default::default()
            }
            .with_tiling_law(&KL2D_16CH_TILING_LAW),
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual),
            residency: ResidencySurface {
                request_memory_strategies: &[
                    MemoryStrategy::BoundedDecode,
                    MemoryStrategy::BoundedAttention,
                    MemoryStrategy::BoundedTransformerResidency,
                ],
                ..Default::default()
            },
            weight_plan: WeightPlanDeclaration {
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
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(20),
            guidance: Some(3.5),
            sampler: Some("euler"),
            schedule: Some("simple"),
            shift: Some(1.15),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(desc_fn, never_load_generator)
            .with_render_plan(compile_probe),
    }
}

fn build_video_driver_route(backend: &'static str, mac_only: bool) -> RouteRecord {
    let desc_fn: fn() -> ModelDescriptor = match backend {
        "mlx" => || build_video_driver_route("mlx", true).compute_descriptor(),
        "candle" => || build_video_driver_route("candle", false).compute_descriptor(),
        _ => unreachable!(),
    };
    RouteRecord {
        route_id: "video_dit_driver_route",
        family: "wan",
        backend,
        modality: Modality::Video,
        mac_only,
        structure: RouteStructure {
            sampling: SamplingSurface {
                samplers: vec!["euler"],
                schedulers: vec!["simple"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: ModelBinding::family_driver(
                FamilyDriverSpec::new(DriverSupport {
                    driver_id: "wan_video_driver",
                    arbitrary_slice: false,
                    carry_history: false,
                    reset_history: false,
                    renoise_from_clean: false,
                    geometry_change: false,
                    read_only_boundary_estimate: false,
                    previous_estimate_capture: false,
                    uses_global_rng: false,
                    refusal_reasons: DriverRefusalReasons::default(),
                })
                .with_expert_switching(),
            ),
            weight_plan: WeightPlanDeclaration {
                supported_quants: &[Quant::Q4, Quant::Q8],
                ..Default::default()
            },
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: 256,
            max_size: 1280,
            size_floor: SizeFloor::RangeCheckedOnGrid { multiple: 16 },
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(24),
            guidance: Some(5.0),
            sampler: Some("euler"),
            schedule: Some("simple"),
            dimensions: Some((832, 480)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(desc_fn, never_load_generator),
    }
}

fn build_non_diffusion_route(backend: &'static str, mac_only: bool) -> RouteRecord {
    let desc_fn: fn() -> ModelDescriptor = match backend {
        "mlx" => || build_non_diffusion_route("mlx", true).compute_descriptor(),
        "candle" => || build_non_diffusion_route("candle", false).compute_descriptor(),
        _ => unreachable!(),
    };
    RouteRecord {
        route_id: "non_diffusion_vector_route",
        family: "starvector",
        backend,
        modality: Modality::Vector,
        mac_only,
        structure: RouteStructure {
            denoiser: ModelBinding::non_diffusion("starvector_non_diffusion_lm"),
            weight_plan: WeightPlanDeclaration {
                supported_quants: &[Quant::Q8],
                ..Default::default()
            },
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: 0,
            max_size: 0,
            size_floor: SizeFloor::ResolvedDownstream,
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults::default(),
        bindings: RouteBindings::generator(desc_fn, never_load_generator),
    }
}

#[test]
fn all_shipping_catalog_profiles_automatically_adopt_head_chunked_attention_and_flip_hook4() {
    struct CatalogProfile {
        platform: &'static str,
        backend: &'static str,
        feature_set: &'static str,
        backend_fn: fn() -> &'static str,
        mac_only: bool,
        img_route_id: &'static str,
    }
    let profiles = [
        CatalogProfile {
            platform: "macos",
            backend: "mlx",
            feature_set: FEATURE_SET_MACOS_MLX,
            backend_fn: mlx_backend,
            mac_only: true,
            img_route_id: "flux1_dev_route",
        },
        CatalogProfile {
            platform: "cuda",
            backend: "candle",
            feature_set: FEATURE_SET_CANDLE_CUDA,
            backend_fn: candle_backend,
            mac_only: false,
            img_route_id: "flux1_dev_route",
        },
        CatalogProfile {
            platform: "cpu",
            backend: "candle",
            feature_set: FEATURE_SET_CANDLE_CPU,
            backend_fn: candle_backend,
            mac_only: false,
            img_route_id: "flux1_dev_route",
        },
        CatalogProfile {
            platform: "ios",
            backend: "mlx",
            feature_set: FEATURE_SET_IOS_MEDIA,
            backend_fn: mlx_backend,
            mac_only: true,
            img_route_id: "ios_dit_route",
        },
    ];

    let shape = R3AttentionShape {
        batch: 1,
        heads: 32,
        q_len: 4096,
        k_len: 4096,
        head_dim: 128,
        element_bytes: 2,
    };
    let dense_attn = price_head_chunked_r3_attention(shape, None, AttnPolicy::dense(), None, 0)
        .expect("dense attention price");
    let head_chunked_attn =
        price_head_chunked_r3_attention(shape, Some(4), AttnPolicy::dense(), None, 0)
            .expect("head-chunked attention price");
    assert!(head_chunked_attn.retained_score_bytes < dense_attn.retained_score_bytes);

    let standard = FeatureRegistry::standard();

    for CatalogProfile {
        platform,
        backend,
        feature_set,
        backend_fn,
        mac_only,
        img_route_id,
    } in profiles
    {
        let media = ProviderRegistryBuilder::new()
            .register_route(build_transformer_image_route(
                img_route_id,
                backend,
                mac_only,
            ))
            .register_route(build_video_driver_route(backend, mac_only))
            .register_route(build_non_diffusion_route(backend, mac_only))
            .build();
        let catalog = RuntimeCatalog::try_new(
            platform,
            backend,
            media,
            empty_text(),
            preparers_for(backend_fn),
        )
        .expect("profile catalog validates");

        let opts = ExportAssemblyOptions::new(feature_set);
        let export = catalog.capabilities_export(&opts);

        // Byte-for-byte determinism and JSON round-trip for every profile.
        let bytes_a = export.to_canonical_json_bytes().expect("canonical bytes");
        let bytes_b = catalog
            .capabilities_export(&opts)
            .to_canonical_json_bytes()
            .expect("repeat canonical bytes");
        assert_eq!(
            bytes_a, bytes_b,
            "{feature_set}: export must be deterministic"
        );
        assert!(canonical_bytes_equal(&bytes_a, &bytes_b).unwrap());
        let parsed = CapabilitiesExportV2::from_json_bytes(&bytes_a).expect("roundtrip parse");
        assert!(semantic_equal(&export, &parsed));
        catalog
            .verify_against_export(&parsed, &opts)
            .expect("runtime matches export");

        // Every AttentionOp-backed route (FamilyModel + FamilyDriver) automatically exports
        // `head_chunked_attention` as `class == "equivalent"`, `applicable == true`.
        for route_id in [img_route_id, "video_dit_driver_route"] {
            let exported_route = &export.routes[route_id];
            let hca = exported_route
                .features
                .iter()
                .find(|f| f.feature_id == HeadChunkedAttentionFeature::ID)
                .unwrap_or_else(|| {
                    panic!("{feature_set}/{route_id} must export head_chunked_attention")
                });
            assert_eq!(hca.class, "equivalent");
            assert!(
                hca.applicable,
                "{feature_set}/{route_id} must automatically adopt head_chunked_attention"
            );
            assert!(hca.reasons.is_empty());
            assert_eq!(hca.hook_points, vec!["attention_block"]);
            assert_eq!(hca.relations.requires_capabilities, vec!["attention_op"]);
            assert!(hca.memory_effect.retains_single_pass_schedule);
            assert_eq!(hca.memory_effect.extra_resident_weight_bytes, 0);
            assert_eq!(hca.memory_effect.transition_residency, "none");
            assert_eq!(hca.parameter_schema["head_chunk_size"]["min"], 1);
            assert_eq!(hca.parameter_schema["head_chunk_size"]["default"], 8);

            // Dynamic registry-driven admission discovers and selects `head_chunked_attention`
            // on every AttentionOp-backed route with zero family/admission edits.
            let record = catalog.route_record(route_id).expect("route record");
            let route_struct = FeatureRouteStructure::from_route_record(record);
            let discovered = discover_equivalent_feature_measures(&standard, &route_struct);
            assert!(
                discovered
                    .iter()
                    .any(|m| m.feature_id == HeadChunkedAttentionFeature::ID),
                "{feature_set}/{route_id} must discover head_chunked_attention"
            );

            let realization = if backend == "mlx" {
                MemoryBackendRealization::MlxMetal {
                    bounded_wired_residency: true,
                    lazy_or_mmap_materialization: true,
                    explicit_evaluation_and_synchronization: true,
                    cache_eviction: true,
                }
            } else {
                MemoryBackendRealization::CandleCuda {
                    device_residency: true,
                    host_backed_weights: true,
                    host_to_device_block_materialization: true,
                    block_materialization: MemoryWindowMaterialization::DeviceFormatTransfer,
                }
            };
            let mut contract = MemoryProviderContract::compatibility_default(route_id, realization);
            contract.lifecycle.attention_chunking = true;
            let cap = contract
                .strategies
                .iter_mut()
                .find(|c| c.strategy == MemoryStrategy::BoundedAttention)
                .expect("compatibility_default declares BoundedAttention");
            cap.support = MemoryStrategySupport::Implemented;
            cap.parameters = MemoryParameterRanges {
                attention_chunk_sizes: vec![128 * 1024 * 1024, 64 * 1024 * 1024],
                ..Default::default()
            };
            assert_eq!(
                contract.conformance_errors(),
                Vec::<String>::new(),
                "{feature_set}/{route_id} contract must pass static conformance"
            );

            let non_attn = 4_000_000_000u64;
            let baseline = non_attn + dense_attn.retained_workspace_bytes;
            let tight_budget = MemoryBudget {
                total_bytes: non_attn + head_chunked_attn.retained_workspace_bytes,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            };
            let decision = select_equivalent_feature_admission(
                &standard,
                &route_struct,
                tight_budget,
                baseline,
                Some(&contract),
                |entry, _base| {
                    if entry.feature_id == HeadChunkedAttentionFeature::ID {
                        Some((
                            non_attn + head_chunked_attn.retained_workspace_bytes,
                            "head_chunk_size=4".into(),
                        ))
                    } else {
                        None
                    }
                },
            )
            .expect("admission must adopt head_chunked_attention");
            let selected = decision.selected.expect("measure selected");
            assert_eq!(selected.feature_id, HeadChunkedAttentionFeature::ID);
            assert_eq!(decision.bridged_strategy, MemoryStrategy::BoundedAttention);

            // Also verify direct R3 candidate qualification & selection against the validated
            // contract with non-empty `attention_chunk_sizes`.
            let r3_cand = price_head_chunked_r3_candidate(
                "head_chunk_4",
                non_attn,
                shape,
                4,
                AttnPolicy::dense(),
                None,
                0,
            )
            .expect("head-chunked R3 candidate prices");
            let r3_candidates = [r3_cand];
            let r3_admitted =
                select_equivalent_r3_admission(tight_budget, Some(&contract), &r3_candidates)
                    .expect("validated R3 contract must admit head-chunked candidate");
            assert_eq!(r3_admitted.id, "head_chunk_4");
            assert_eq!(r3_admitted.chunk_axis, AttnChunkAxis::Heads);
        }

        // HOOK-4: NonDiffusion route lacking AttentionOp flips `head_chunked_attention` to false.
        let non_diff = &export.routes["non_diffusion_vector_route"];
        let hca_non_diff = non_diff
            .features
            .iter()
            .find(|f| f.feature_id == HeadChunkedAttentionFeature::ID)
            .expect("non-diffusion route must still export head_chunked_attention applicability");
        assert_eq!(hca_non_diff.class, "equivalent");
        assert!(!hca_non_diff.applicable);
        assert!(hca_non_diff
            .reasons
            .iter()
            .any(|r| r.code == "missing_bounded_attention_support"));
    }
}

#[test]
fn head_chunked_attention_composes_conflict_free_with_all_compatible_features() {
    let standard = FeatureRegistry::standard();
    let record = build_transformer_image_route("flux1_dev_route", "mlx", true);
    let mut route = FeatureRouteStructure::from_route_record(&record);
    route.streamable_block_count = Some(38);
    assert!(route.supports_attention_op());

    let base_plan = || {
        let pass = ComposedPassPlan::single_phase(
            0,
            1024,
            1024,
            16,
            64,
            "euler",
            3.5,
            (0..=20).map(|i| 1.0 - (i as f32) / 20.0).collect(),
            None,
        )
        .expect("base pass");
        ComposedRenderPlan {
            route_id: route.route_id.clone(),
            backend: route.backend.clone(),
            sample_count: 1,
            request_has_phases: false,
            pass0_has_conditioning: false,
            resolved_feature_order: Vec::new(),
            passes: vec![pass],
        }
    };

    let invocations = vec![
        FeatureInvocation {
            feature_id: HeadChunkedAttentionFeature::ID.to_string(),
            parameters: FeatureParameters::HeadChunkedAttention { head_chunk_size: 4 },
        },
        FeatureInvocation {
            feature_id: BoundedAttentionFeature::ID.to_string(),
            parameters: FeatureParameters::BoundedAttention {
                max_score_elements: CONSTRAINED_ATTN_SCORES_BUDGET,
                chunk_axis: AttnChunkAxis::Heads,
            },
        },
        FeatureInvocation {
            feature_id: BlockResidencyFeature::ID.to_string(),
            parameters: FeatureParameters::BlockResidency { window_size: 2 },
        },
        FeatureInvocation {
            feature_id: BoundedDecodeFeature::ID.to_string(),
            parameters: FeatureParameters::BoundedDecode {
                tile_edge: 512,
                overlap: 64,
            },
        },
        FeatureInvocation {
            feature_id: LowResStartFeature::ID.to_string(),
            parameters: FeatureParameters::LowResStart {
                k: 6,
                scale: Some(0.5),
            },
        },
        FeatureInvocation {
            feature_id: PagFeature::ID.to_string(),
            parameters: FeatureParameters::Pag {
                scale: 1.5,
                layers: vec![28],
            },
        },
        FeatureInvocation {
            feature_id: HiresFixFeature::ID.to_string(),
            parameters: FeatureParameters::HiresFix {
                width: 2048,
                height: 2048,
                steps: 10,
                strength: Some(0.3),
                sigmas: (0..=10).map(|i| 1.0 - (i as f32) / 10.0).collect(),
            },
        },
        FeatureInvocation {
            feature_id: TrajectoryObserverFeature::ID.to_string(),
            parameters: FeatureParameters::TrajectoryObserver {
                label: "pat2_trace".into(),
            },
        },
    ];

    let mut reversed = invocations.clone();
    reversed.reverse();

    let plan_fwd = standard
        .compose(&route, base_plan(), &invocations)
        .expect("forward composition must succeed conflict-free");
    let plan_rev = standard
        .compose(&route, base_plan(), &reversed)
        .expect("reverse composition must succeed conflict-free");
    assert_eq!(plan_fwd, plan_rev);
    assert_eq!(plan_fwd.passes.len(), 2);
    assert!(plan_fwd.passes[0].pag_active);
    for pass in &plan_fwd.passes {
        assert_eq!(
            pass.head_chunked_attention.map(|c| c.head_chunk_size),
            Some(4)
        );
        assert!(pass.bounded_attention.is_some());
        assert!(pass.block_residency.is_some());
        assert!(pass.bounded_decode.is_some());
        assert_eq!(pass.diagnostic_observers, vec!["pat2_trace"]);
    }
}
