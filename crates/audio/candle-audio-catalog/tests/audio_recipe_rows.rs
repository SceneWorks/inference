//! Weights-free audio recipe & feature closure conformance tests for `SW-7021`
//! (`ENG-14`: Close new audio recipe rows).
//!
//! Verified sequencing state: `SW-F351` (`ENG-16` / `FEAT-2` chained denoise passes) is still OPEN
//! with no chained-pass audio feature implementation in `inference` or `SceneWorks`. Under the
//! `IMPLEMENTATION_PLAN.md` sequencing rule (`E4` / `FEAT-2`), `ENG-14` closes all 21 audio routes
//! cleanly across `FeatureRegistry::standard()`, `FeatureRouteStructure`, and `sga.capabilities/2`
//! exports, eliminates stale `missing_render_plan` / unexported/false feature applicability gaps, and
//! structurally retains the 10 newly adopted diffusion/flow audio rows for `ENG-16` (`FEAT-2`)
//! acceptance while keeping the 11 non-diffusion/AR rows explicitly non-diffusion.
//!
//! Zero inference compute is executed in this file.

use std::collections::BTreeSet;

use candle_audio_catalog::gen_core::export::{
    CapabilitiesExportV2, ExportedBespokeSurfaceV2, ExportedEmbeddersV2, ExportedRouteV2,
    ExportedTransformsV2, CAPABILITIES_EXPORT_SCHEMA_VERSION, FEATURE_SET_CANDLE_CPU,
};
use candle_audio_catalog::gen_core::feature::AudioRecipeRowClassification;
use candle_audio_catalog::gen_core::{
    self, BlockResidencyFeature, BoundedAttentionFeature, BoundedDecodeFeature,
    FeatureInapplicabilityCode, FeatureRegistry, FeatureRouteStructure,
    HeadChunkedAttentionFeature, HiresFixFeature, InertPhaseSplitFeature, KreaMultiphaseFeature,
    LowResStartFeature, MemoryStrategy, ModelBinding, PagFeature, TrajectoryObserverFeature,
    WanExpertSwitchFeature,
};

const EXPECTED_RETAINED_ENG16_DIFFUSION_FLOW_ROUTES: &[&str] = &[
    "moss_sfx_v2",
    "acestep_v15_turbo",
    "stable_audio_3_small_music",
    "stable_audio_3_small_sfx",
    "stable_audio_3_medium",
    "stable_audio_3_small_music_base",
    "stable_audio_3_small_sfx_base",
    "stable_audio_3_medium_base",
    "mmaudio_small_16k",
    "mmaudio_large_44k",
];

const EXPECTED_NON_DIFFUSION_AUDIO_ROUTES: &[&str] = &[
    "kokoro_82m",
    "moss_tts_realtime",
    "chatterbox_tts",
    "moss_ttsd_v05",
    "yue_en_cot",
    "yue_en_icl",
    "yue_zh_cot",
    "yue_zh_icl",
    "yue_jp_kr_cot",
    "yue_jp_kr_icl",
    "yue2",
];

const VISUAL_RECIPE_AND_PACKED_FEATURES: &[&str] = &[
    LowResStartFeature::ID,
    HiresFixFeature::ID,
    KreaMultiphaseFeature::ID,
    WanExpertSwitchFeature::ID,
    PagFeature::ID,
    InertPhaseSplitFeature::ID,
];

fn build_synthetic_export_with_audio(
    registry: &gen_core::ProviderRegistry,
) -> CapabilitiesExportV2 {
    let mut audio_routes = std::collections::BTreeMap::new();
    for record in registry.route_records() {
        audio_routes.insert(
            record.route_id.to_string(),
            ExportedRouteV2::from_route_record(record, Some(registry), false),
        );
    }
    CapabilitiesExportV2 {
        schema_version: CAPABILITIES_EXPORT_SCHEMA_VERSION.to_string(),
        backend: "candle".into(),
        platform: "cpu".into(),
        feature_set: FEATURE_SET_CANDLE_CPU.into(),
        audio_backend: Some("candle".into()),
        advanced_quant_tiers: Vec::new(),
        rejected_quants: Default::default(),
        snapshot_preparer_backends: Vec::new(),
        audio_snapshot_preparer_backends: Vec::new(),
        routes: Default::default(),
        audio_routes,
        feature_routes: Default::default(),
        llm_models: Default::default(),
        trainers: Default::default(),
        captioners: Default::default(),
        transcribers: Default::default(),
        embedders: ExportedEmbeddersV2::default(),
        refmod_extractors: Default::default(),
        transforms: ExportedTransformsV2::default(),
        imported_models: Vec::new(),
        checkpoint_adapters: Default::default(),
        bespoke_waivers: ExportedBespokeSurfaceV2::default(),
        whole_job_work_limits: gen_core::WholeJobWorkLimits::v1(),
    }
}

#[test]
fn audio_routes_close_cleanly_without_stale_missing_render_plan_or_false_image_recipes() {
    let provider_registry = candle_audio_catalog::provider_registry().expect("audio registry");
    let feature_registry = FeatureRegistry::standard();
    let records = provider_registry.route_records();
    assert_eq!(records.len(), 21, "expected all 21 audio routes");

    let expected_diffusion: BTreeSet<&str> = EXPECTED_RETAINED_ENG16_DIFFUSION_FLOW_ROUTES
        .iter()
        .copied()
        .collect();
    let expected_non_diffusion: BTreeSet<&str> = EXPECTED_NON_DIFFUSION_AUDIO_ROUTES
        .iter()
        .copied()
        .collect();

    let mut retained_ids = BTreeSet::new();
    let mut non_diffusion_ids = BTreeSet::new();

    for record in records {
        let route_id = record.route_id;
        let structure_from_to_feature = record.to_feature_route_structure();
        let structure_from_record = FeatureRouteStructure::from_route_record(record);
        let desc = record.compute_descriptor();
        let planner = provider_registry.render_plan_registration(route_id);
        let structure_from_desc = FeatureRouteStructure::from_descriptor_and_plan(&desc, planner);

        assert_eq!(
            structure_from_to_feature, structure_from_record,
            "{route_id}: RouteRecord::to_feature_route_structure() must equal FeatureRouteStructure::from_route_record()"
        );

        // Descriptor-and-plan path and RouteRecord path must agree on audio trajectory flags,
        // R3 bounded-attention support, and pre-load step count.
        assert_eq!(
            structure_from_record.has_render_plan, structure_from_desc.has_render_plan,
            "{route_id}: has_render_plan mismatch between RouteRecord and descriptor probe"
        );
        assert!(
            !structure_from_record.has_packed_image_trajectory
                && !structure_from_desc.has_packed_image_trajectory,
            "{route_id}: audio route must never claim has_packed_image_trajectory"
        );
        assert_eq!(
            structure_from_record.pixel_stride, None,
            "{route_id}: audio route must not report spatial pixel_stride"
        );
        assert_eq!(
            structure_from_desc.pixel_stride, None,
            "{route_id}: descriptor probe must not report spatial pixel_stride on audio"
        );
        assert_eq!(
            structure_from_record.token_width, None,
            "{route_id}: audio route must not report packed image token_width"
        );
        assert_eq!(
            structure_from_desc.token_width, None,
            "{route_id}: descriptor probe must not report packed image token_width on audio"
        );
        assert_eq!(
            structure_from_record.supports_bounded_attention,
            structure_from_desc.supports_bounded_attention,
            "{route_id}: R3 bounded_attention support mismatch across evaluation paths"
        );
        assert_eq!(
            structure_from_record.default_executed_steps,
            structure_from_desc.default_executed_steps,
            "{route_id}: default_executed_steps mismatch across evaluation paths"
        );

        let apps_from_record = feature_registry.evaluate_route(&structure_from_record);
        let apps_from_desc = feature_registry.evaluate_route(&structure_from_desc);
        let exported = ExportedRouteV2::from_route_record(record, Some(&provider_registry), false);

        // Visual-only features refuse all 21 audio routes cleanly with UnsupportedModality only,
        // and NEVER emit stale `missing_render_plan` or image-trajectory codes.
        for &visual_id in VISUAL_RECIPE_AND_PACKED_FEATURES {
            for (path_label, app) in [
                ("from_route_record", &apps_from_record[visual_id]),
                ("from_descriptor_and_plan", &apps_from_desc[visual_id]),
            ] {
                assert!(
                    !app.applicable,
                    "{route_id} ({path_label}): visual feature {visual_id} must refuse audio"
                );
                let codes: Vec<FeatureInapplicabilityCode> =
                    app.reasons.iter().map(|r| r.code).collect();
                assert_eq!(
                    codes,
                    vec![FeatureInapplicabilityCode::UnsupportedModality],
                    "{route_id} ({path_label}): {visual_id} must report only UnsupportedModality"
                );
            }
            let exp_feat = exported
                .features
                .iter()
                .find(|f| f.feature_id == visual_id)
                .unwrap_or_else(|| panic!("{route_id}: missing {visual_id} in export"));
            assert!(!exp_feat.applicable);
            let exp_codes: Vec<&str> = exp_feat.reasons.iter().map(|r| r.code.as_str()).collect();
            assert_eq!(exp_codes, vec!["unsupported_modality"]);
        }

        // Spatial R2 `bounded_decode` refuses cleanly with SinglePassDecodeOnly (not MissingTilingLaw)
        // in RouteRecord / export paths, since every audio route declares a 1D TilingLaw.
        assert!(!apps_from_record[BoundedDecodeFeature::ID].applicable);
        assert_eq!(
            apps_from_record[BoundedDecodeFeature::ID]
                .reasons
                .iter()
                .map(|r| r.code)
                .collect::<Vec<_>>(),
            vec![FeatureInapplicabilityCode::SinglePassDecodeOnly],
            "{route_id}: 1D audio codec tiling law must report SinglePassDecodeOnly"
        );

        // R4 `block_residency` requires streamable indexed blocks in WeightPlan.blocks
        // (`OPT-20` / SW-7447: implemented on `yue2` and all six `yue_*` routes).
        let expects_r4 = route_id == "yue2" || route_id.starts_with("yue_");
        assert_eq!(
            apps_from_record[BlockResidencyFeature::ID].applicable,
            expects_r4,
            "{route_id}: block_residency applicability mismatch"
        );
        if !expects_r4 {
            assert_eq!(
                apps_from_record[BlockResidencyFeature::ID]
                    .reasons
                    .iter()
                    .map(|r| r.code)
                    .collect::<Vec<_>>(),
                vec![FeatureInapplicabilityCode::MissingStreamableBlockLayout]
            );
        }

        // R3 `bounded_attention` and `head_chunked_attention` apply on audio ONLY where
        // `MemoryStrategy::BoundedAttention` is explicitly implemented (`yue2`).
        let expects_r3 = route_id == "yue2";
        assert_eq!(
            structure_from_to_feature.supports_bounded_attention, expects_r3,
            "{route_id}: to_feature_route_structure().supports_bounded_attention must be true only on yue2"
        );
        assert_eq!(
            structure_from_record.supports_bounded_attention, expects_r3,
            "{route_id}: from_route_record().supports_bounded_attention must be true only on yue2"
        );
        assert_eq!(
            structure_from_desc.supports_bounded_attention, expects_r3,
            "{route_id}: from_descriptor_and_plan().supports_bounded_attention must be true only on yue2"
        );
        for r3_id in [BoundedAttentionFeature::ID, HeadChunkedAttentionFeature::ID] {
            assert_eq!(
                apps_from_record[r3_id].applicable, expects_r3,
                "{route_id}: {r3_id} applicability mismatch"
            );
            assert_eq!(
                apps_from_desc[r3_id].applicable, expects_r3,
                "{route_id}: {r3_id} descriptor-probe applicability mismatch"
            );
            if !expects_r3 {
                assert_eq!(
                    apps_from_record[r3_id]
                        .reasons
                        .iter()
                        .map(|r| r.code)
                        .collect::<Vec<_>>(),
                    vec![FeatureInapplicabilityCode::MissingBoundedAttentionSupport]
                );
            }
        }

        if expected_diffusion.contains(route_id) {
            retained_ids.insert(route_id);
            assert!(
                !structure_from_to_feature.supports_bounded_attention
                    && !structure_from_record.supports_bounded_attention,
                "{route_id}: diffusion/flow audio route must have supports_bounded_attention == false"
            );
            assert!(structure_from_record.supports_audio_denoise_runner());
            assert!(structure_from_record.is_retained_for_eng16_audio_chain_acceptance());
            assert_eq!(
                structure_from_record.audio_recipe_row_classification(),
                Some(AudioRecipeRowClassification::DiffusionFlowRunnerRetainedForEng16)
            );
            assert!(apps_from_record[TrajectoryObserverFeature::ID].applicable);
            assert!(apps_from_desc[TrajectoryObserverFeature::ID].applicable);
            assert!(
                apps_from_record[gen_core::ChainedDenoisePassesFeature::ID].applicable,
                "{route_id}: diffusion/flow audio route must support chained_denoise_passes"
            );
            assert!(
                apps_from_desc[gen_core::ChainedDenoisePassesFeature::ID].applicable,
                "{route_id}: descriptor probe must agree on chained_denoise_passes applicability"
            );
            // Zero stale `missing_render_plan` anywhere on the 10 newly adopted rows.
            for (feat_id, app) in &apps_from_record {
                assert!(
                    !app.reasons
                        .iter()
                        .any(|r| r.code == FeatureInapplicabilityCode::MissingRenderPlan),
                    "{route_id}: feature {feat_id} still emits stale MissingRenderPlan"
                );
            }
            assert!(exported.supports_audio_denoise_runner());
            assert!(exported.is_retained_for_eng16_audio_chain_acceptance());
            assert!(!exported.is_non_diffusion_audio());
        } else {
            non_diffusion_ids.insert(route_id);
            assert!(
                matches!(record.structure.denoiser, ModelBinding::NonDiffusion { .. }),
                "{route_id}: expected ModelBinding::NonDiffusion"
            );
            assert!(!structure_from_record.supports_audio_denoise_runner());
            assert!(!structure_from_record.is_retained_for_eng16_audio_chain_acceptance());
            assert_eq!(
                structure_from_record.audio_recipe_row_classification(),
                Some(AudioRecipeRowClassification::NonDiffusionTokenDriver)
            );
            assert!(!apps_from_record[TrajectoryObserverFeature::ID].applicable);
            assert_eq!(
                apps_from_record[TrajectoryObserverFeature::ID]
                    .reasons
                    .iter()
                    .map(|r| r.code)
                    .collect::<Vec<_>>(),
                vec![FeatureInapplicabilityCode::MissingRenderPlan]
            );
            assert!(!apps_from_record[gen_core::ChainedDenoisePassesFeature::ID].applicable);
            assert_eq!(
                apps_from_record[gen_core::ChainedDenoisePassesFeature::ID]
                    .reasons
                    .iter()
                    .map(|r| r.code)
                    .collect::<Vec<_>>(),
                vec![
                    FeatureInapplicabilityCode::NonDiffusionRoute,
                    FeatureInapplicabilityCode::MissingRenderPlan,
                ]
            );
            assert!(!exported.supports_audio_denoise_runner());
            assert!(exported.is_non_diffusion_audio());
            assert!(!exported.is_retained_for_eng16_audio_chain_acceptance());
        }
    }

    assert_eq!(retained_ids, expected_diffusion);
    assert_eq!(non_diffusion_ids, expected_non_diffusion);
}

#[test]
fn retained_eng16_diffusion_rows_export_clean_inventory_memory_rungs_and_adapter_policy() {
    let registry = candle_audio_catalog::provider_registry().expect("audio registry");
    let export = build_synthetic_export_with_audio(&registry);
    let round_tripped = CapabilitiesExportV2::from_json_bytes(
        &export
            .to_canonical_json_bytes()
            .expect("canonical json bytes"),
    )
    .expect("sga.capabilities/2 roundtrip");

    let mut expected_retained: Vec<&str> = EXPECTED_RETAINED_ENG16_DIFFUSION_FLOW_ROUTES.to_vec();
    expected_retained.sort_unstable();
    let mut expected_non_diffusion: Vec<&str> = EXPECTED_NON_DIFFUSION_AUDIO_ROUTES.to_vec();
    expected_non_diffusion.sort_unstable();

    assert_eq!(
        round_tripped.audio_chain_candidate_route_ids(),
        expected_retained,
        "exactly the 10 newly adopted diffusion/flow audio rows must be retained for ENG-16"
    );
    assert_eq!(
        round_tripped.non_diffusion_audio_route_ids(),
        expected_non_diffusion,
        "exactly the 11 non-diffusion/AR rows must remain marked non-diffusion"
    );

    // WGT-3 per-phase adapter policy:
    // - All 6 stable_audio_3_* rows are merge-only LoRA (`fused_merge`), non-residual-switch,
    //   and must report `supports_per_phase: false`.
    // - The other 15 audio rows report `install_policy: "unsupported"`, `supports_lora: false`,
    //   `supports_lokr: false`, `supports_per_phase: false`.
    for (route_id, exported) in &round_tripped.audio_routes {
        if route_id.starts_with("stable_audio_3_") {
            assert!(exported.adapters.supports_lora, "{route_id}");
            assert!(!exported.adapters.supports_lokr, "{route_id}");
            assert_eq!(
                exported.adapters.install_policy, "fused_merge",
                "{route_id}"
            );
            assert!(!exported.adapters.supports_per_phase, "{route_id}");
        } else {
            assert!(!exported.adapters.supports_lora, "{route_id}");
            assert!(!exported.adapters.supports_lokr, "{route_id}");
            assert_eq!(
                exported.adapters.install_policy, "unsupported",
                "{route_id}"
            );
            assert!(!exported.adapters.supports_per_phase, "{route_id}");
        }

        // Memory rung surface parity (`OPT-20` / SW-7447): `yue2` is non-resident with
        // R1/R2/R3/R4, the 6 `yue_*` routes are non-resident with R4 stage-1 layer streaming, and
        // the remaining 14 audio routes are resident-only (`has_memory_fixture == false`).
        if route_id == "yue2" {
            assert!(exported.memory.has_memory_contract);
            assert!(exported.memory.has_memory_fixture);
            assert!(exported.memory.supports_sequential_offload);
            assert_eq!(
                exported.memory.request_memory_strategies,
                vec![
                    "staged_residency",
                    "bounded_decode",
                    "bounded_attention",
                    "bounded_transformer_residency",
                ]
            );
            assert!(exported
                .decoders
                .tiling_law
                .as_ref()
                .is_some_and(|law| law.temporal_supported && !law.spatial_supported));
        } else if route_id.starts_with("yue_") {
            assert!(exported.memory.has_memory_contract, "{route_id}");
            assert!(exported.memory.has_memory_fixture, "{route_id}");
            assert_eq!(
                exported.memory.request_memory_strategies,
                vec!["bounded_transformer_residency"],
                "{route_id}"
            );
        } else {
            assert!(exported.memory.has_memory_contract, "{route_id}");
            assert!(!exported.memory.has_memory_fixture, "{route_id}");
            assert!(
                exported.memory.request_memory_strategies.is_empty(),
                "{route_id}"
            );
        }
    }

    // Confirm `yue2` declares R1/R2/R3/R4 in `RouteStructure` as well.
    let yue2 = registry.route_record("yue2").expect("yue2 route");
    assert_eq!(
        yue2.structure.residency.request_memory_strategies,
        &[
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ]
    );
}

#[test]
fn sw7049_audio_chained_denoise_cohort_qualification() {
    use candle_audio_catalog::gen_core::feature::{
        ComposedPassPlan, ComposedRenderPlan, FeatureInvocation, FeatureParameters,
    };
    use candle_audio_catalog::gen_core::{
        ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry, ChainedDenoisePassesFeature,
        ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode, Modality, RenderStage,
    };

    let registry = candle_audio_catalog::provider_registry().expect("audio registry");
    let feature_registry = FeatureRegistry::standard();
    let export = build_synthetic_export_with_audio(&registry);
    let chain_id = ChainedDenoisePassesFeature::ID;

    let mut eligible = Vec::new();
    let mut ineligible = Vec::new();
    let valid_spec = ChainedDenoisePassesSpec::new(vec![
        ChainedDenoisePassEntry {
            pass_role: Some("coarse".into()),
            steps: Some(6),
            denoise: Some(1.0),
            transition: Some(ChainedDenoiseTransitionMode::Start),
            history: Some(ChainedDenoiseHistoryPolicy::Reset),
            ..Default::default()
        },
        ChainedDenoisePassEntry {
            pass_role: Some("refine".into()),
            steps: Some(4),
            denoise: Some(0.5),
            transition: Some(ChainedDenoiseTransitionMode::Renoise),
            history: Some(ChainedDenoiseHistoryPolicy::Reset),
            ..Default::default()
        },
    ]);

    for (route_id, exported) in &export.audio_routes {
        let feat = exported
            .features
            .iter()
            .find(|f| f.feature_id == chain_id)
            .unwrap_or_else(|| panic!("{route_id} missing {chain_id} export entry"));
        if feat.applicable {
            assert!(
                feat.reasons.is_empty(),
                "{route_id}: eligible route must carry empty reasons"
            );
            eligible.push(route_id.as_str());
            let structure = registry
                .feature_route_structure(route_id)
                .unwrap_or_else(|| panic!("{route_id} missing FeatureRouteStructure"));
            assert_eq!(structure.modality, Modality::Audio);
            let base = ComposedRenderPlan {
                route_id: route_id.clone(),
                backend: structure.backend.clone(),
                sample_count: 1,
                request_has_phases: false,
                pass0_has_conditioning: false,
                resolved_feature_order: Vec::new(),
                passes: vec![ComposedPassPlan::single_phase_audio(
                    0,
                    64,
                    "euler",
                    1.0,
                    vec![1.0, 0.75, 0.5, 0.25, 0.0],
                    [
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
                    ],
                )
                .expect("audio pass plan")],
            };
            let composed = feature_registry
                .compose(
                    &structure,
                    base,
                    &[FeatureInvocation {
                        feature_id: chain_id.to_owned(),
                        parameters: FeatureParameters::ChainedDenoisePasses {
                            spec: valid_spec.clone(),
                            pass_schedules: Vec::new(),
                        },
                    }],
                )
                .unwrap_or_else(|e| panic!("{route_id} failed 2-pass chain compile: {e}"));
            assert_eq!(composed.passes.len(), 2, "{route_id}");
            assert_eq!(
                composed
                    .passes
                    .iter()
                    .map(|p| p.executed_steps)
                    .sum::<usize>(),
                10,
                "{route_id}"
            );
        } else {
            ineligible.push(route_id.as_str());
            assert!(
                feat.reasons
                    .iter()
                    .any(|r| r.code == FeatureInapplicabilityCode::NonDiffusionRoute.as_str()),
                "{route_id}: ineligible audio route must carry non_diffusion_route, got {:?}",
                feat.reasons
            );
        }
    }

    assert_eq!(
        eligible.len(),
        10,
        "expected 10 eligible audio routes: {eligible:?}"
    );
    assert_eq!(
        ineligible.len(),
        11,
        "expected 11 ineligible audio routes: {ineligible:?}"
    );
}
