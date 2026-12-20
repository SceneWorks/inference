//! Tier 0 `PAT-1` conformance suite: one-change per-step guidance operator adoption
//! (`SW-7050` / `ENG-16`: `PAT-1`, `HOOK-1..5`, `PIPE-2..4`, `PIPE-8`, `DEC-8`, `MEM-4`).
//!
//! Verifies:
//! - [`GuidanceOperator::CfgZeroStar`] / [`CombineVariant::CfgZeroStar`] (`cfg_zero_star`) executes
//!   purely over existing [`GuidanceOps`] primitives (`dot_over`, `clamp_min`, `div`,
//!   `select_positive`, `mul`, `sub`, `axpy`) through [`apply_guidance_operator`] and
//!   [`combine_pass_guidance`] with exact mathematical parity against the Fan et al. (2025)
//!   optimal-projection formula, including collinear, orthogonal, zero-uncond, unguided, and
//!   non-finite edge cases.
//! - [`CfgZeroStarFeature`] registers in [`FeatureRegistry::standard()`] as `FeatureClass::Recipe`
//!   on [`HookPoint::GuidancePredictor`], applies structurally across every guidance-supporting
//!   diffusion route (image, video, audio, joint) with zero family-crate edits (`HOOK-4`), and
//!   refuses non-guidance, non-diffusion, planless, and vector routes with typed reasons.
//! - Removing `supports_guidance` from a [`RouteRecord`] immediately flips [`ExportedRouteV2`] /
//!   [`CapabilitiesExportV2`] availability (`applicable: true -> false`, `missing_guidance_support`)
//!   with zero table edits (`HOOK-4`).
//! - `FeatureClass::Recipe` (`cfg_zero_star`) is never discovered or auto-selected by
//!   [`discover_equivalent_feature_measures`] / [`select_equivalent_feature_admission`] (`DEC-8`).
//! - Composes deterministically and order-invariantly with `chained_denoise_passes`,
//!   `low_res_start`, `hires_fix`, and `pag`, refuses conflicting explicit per-pass
//!   `guidance_operator`, and preserves `HOOK-5` zero overhead when absent.

use std::collections::BTreeMap;

use gen_core::chained_passes::{ChainedDenoisePassEntry, ChainedDenoisePassesSpec};
use gen_core::export::{
    CapabilitiesExportV2, ExportedBespokeSurfaceV2, ExportedEmbeddersV2,
    ExportedFeatureApplicabilityV2, ExportedRouteV2, ExportedTransformsV2,
    CAPABILITIES_EXPORT_SCHEMA_VERSION, FEATURE_SET_MACOS_MLX,
};
use gen_core::feature::{
    CfgZeroStarFeature, ChainedDenoisePassesFeature, ComposedPassPlan, ComposedRenderPlan,
    FeatureClass, FeatureInapplicabilityCode, FeatureInvocation, FeatureParameters,
    FeatureRegistry, FeatureRouteStructure, FeatureSpec, HiresFixFeature, HookPoint, HookTiming,
    LowResStartFeature, PagFeature, Pass0ConditioningRequirement,
};
use gen_core::guidance::{
    apply_guidance_operator, cfg_zero_star, combine_pass_guidance, CombineVariant,
    GuidanceCombineParams, GuidanceOperator, CFG_ZERO_STAR_EPS,
};
use gen_core::memory_strategy::{
    discover_equivalent_feature_measures, select_equivalent_feature_admission,
    MemoryBackendRealization, MemoryBudget, MemoryParameterRanges, MemoryProviderContract,
    MemoryStrategy, MemoryStrategySupport,
};
use gen_core::render::PackedImagePass;
use gen_core::route::{
    AdapterInstallPolicy, AdapterSurface, ConditioningSurface, FamilyModelSpec,
    LatentCodecDeclaration, ModelBinding, OutputSurface, PreviewSupport, ProductLimits,
    ResidencySurface, RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SamplingSurface,
    SeedAndBatchSemantics, SeedScheme, TextEncoderSurface, UpsamplerSurface, WeightPlanDeclaration,
    WeightSourceKind,
};
use gen_core::sampling::CpuLatentOps;
use gen_core::work_limits::{
    guidance_eval_multiplier, guidance_method_eval_multiplier, guidance_operator_eval_multiplier,
    WholeJobWorkLimits,
};
use gen_core::{
    Capabilities, ConditioningKind, Error, GenerationRequest, Generator, LoadSpec, Modality,
    ModelDescriptor, Quant, RenderPlan, RenderStage, Result, SizeFloor, StepSupport,
    FLUX1_LATENT_SPACE, KL2D_16CH_TILING_LAW,
};

const OPS: CpuLatentOps = CpuLatentOps;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Independent scalar reference for Fan et al. (2025) CFG-Zero* over the last axis (`[-1]`).
fn reference_cfg_zero_star_last_axis(
    cond: &[f32],
    uncond: &[f32],
    scale: f32,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(cond.len(), rows * cols);
    assert_eq!(uncond.len(), rows * cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let mut dot_cu = 0.0f64;
        let mut norm_u_sq = 0.0f64;
        for c in 0..cols {
            let vc = f64::from(cond[base + c]);
            let vu = f64::from(uncond[base + c]);
            dot_cu += vc * vu;
            norm_u_sq += vu * vu;
        }
        let norm_u_sq_f32 = norm_u_sq as f32;
        let alpha = if norm_u_sq_f32 > 0.0 {
            (dot_cu as f32) / norm_u_sq_f32.max(CFG_ZERO_STAR_EPS)
        } else {
            0.0
        };
        for c in 0..cols {
            let vc = cond[base + c];
            let u_opt = alpha * uncond[base + c];
            out[base + c] = u_opt + scale * (vc - u_opt);
        }
    }
    out
}

fn guided_route(route_id: &str, modality: Modality) -> FeatureRouteStructure {
    FeatureRouteStructure {
        route_id: route_id.to_string(),
        family: "pat1_test_family".to_string(),
        backend: "mlx".to_string(),
        modality,
        is_diffusion_route: modality != Modality::Vector,
        has_render_plan: true,
        has_packed_image_trajectory: modality == Modality::Image,
        supports_spatial_unpack_repack: modality == Modality::Image,
        supports_clean_estimate_renoise_transition: modality == Modality::Image,
        pass0_conditioning: Pass0ConditioningRequirement::NoiseStartSupported,
        conditioning_modules: Vec::new(),
        supports_multiphase_denoise: false,
        supports_produced_reference_multipass: modality == Modality::Image,
        supports_expert_switching: false,
        supports_pag: modality == Modality::Image,
        supports_nag: false,
        supports_guidance: true,
        default_executed_steps: Some(20),
        pixel_stride: (modality == Modality::Image).then_some(16),
        token_width: (modality == Modality::Image).then_some(64),
        min_size: (modality == Modality::Image).then_some(256),
        tiling_law: (modality == Modality::Image).then_some(KL2D_16CH_TILING_LAW),
        supports_bounded_attention: modality != Modality::Audio && modality != Modality::Vector,
        streamable_block_count: Some(16),
        block_residency_windows: None,
        block_residency_unavailable_reason: None,
        block_residency_conditions: Vec::new(),
    }
}

fn base_plan(route: &FeatureRouteStructure, steps: usize) -> ComposedRenderPlan {
    let sigmas: Vec<f32> = (0..=steps)
        .map(|i| 1.0 - (i as f32 / steps.max(1) as f32))
        .collect();
    let pass = if route.modality == Modality::Audio {
        ComposedPassPlan::single_phase_audio(
            0,
            128,
            "euler",
            3.5,
            sigmas,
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
        .expect("audio pass")
    } else {
        ComposedPassPlan::single_phase(
            0,
            1024,
            1024,
            route.pixel_stride.unwrap_or(16),
            route.token_width.unwrap_or(64),
            "euler",
            3.5,
            sigmas,
            None,
        )
        .expect("image pass")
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

fn stub_load(_spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Err(Error::Msg("stub loader not invoked in Tier 0 tests".into()))
}

fn stub_compile_plan(_spec: &LoadSpec, req: &GenerationRequest) -> Result<Option<RenderPlan>> {
    let steps = req.steps.unwrap_or(20) as usize;
    let sigmas: Vec<f32> = (0..=steps)
        .map(|i| 1.0 - (i as f32 / steps.max(1) as f32))
        .collect();
    let desc = pat1_route_record(true).compute_descriptor();
    RenderPlan::base_image(
        &desc,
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

fn pat1_route_record(supports_guidance: bool) -> RouteRecord {
    RouteRecord {
        route_id: "pat1_guided_diffusion_route",
        family: "pat1_demo",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: false,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface::default(),
            conditioning: ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: vec!["euler", "heun"],
                schedulers: vec!["simple", "linear"],
                supports_guidance,
                ..Default::default()
            },
            denoiser: ModelBinding::family_model(
                FamilyModelSpec::new("pat1_mmdit").with_low_res_start(),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("pat1_vae"),
                output_latent_space: Some(&FLUX1_LATENT_SPACE),
                pixel_stride: Some(16),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                tiling_law: Some(&KL2D_16CH_TILING_LAW),
                normalization: None,
            },
            upsamplers: UpsamplerSurface::default(),
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual),
            residency: ResidencySurface::default(),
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
            steps: Some(20),
            guidance: Some(3.5),
            sampler: Some("euler"),
            schedule: Some("linear"),
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(pat1_route_descriptor_guided, stub_load)
            .with_render_plan(stub_compile_plan),
    }
}

fn pat1_route_descriptor_guided() -> ModelDescriptor {
    pat1_route_record(true).compute_descriptor()
}

#[test]
fn cfg_zero_star_operator_matches_reference_formula_and_edge_cases() {
    assert_eq!(GuidanceOperator::CfgZeroStar.name(), "cfg_zero_star");
    assert_eq!(CombineVariant::CfgZeroStar.name(), "cfg_zero_star");
    assert_eq!(
        CombineVariant::CfgZeroStar.operator(),
        GuidanceOperator::CfgZeroStar
    );

    // Serde round-trip for GuidanceOperator::CfgZeroStar.
    let wire = serde_json::to_string(&GuidanceOperator::CfgZeroStar).expect("serialize");
    assert_eq!(wire, "\"cfg_zero_star\"");
    let parsed: GuidanceOperator = serde_json::from_str(&wire).expect("deserialize");
    assert_eq!(parsed, GuidanceOperator::CfgZeroStar);

    // Work-limit evaluation multipliers match standard 2-branch CFG.
    assert_eq!(
        guidance_operator_eval_multiplier(GuidanceOperator::CfgZeroStar),
        2
    );
    assert_eq!(
        guidance_eval_multiplier(true, Some(5.0), Some(GuidanceOperator::CfgZeroStar), false),
        2
    );
    assert_eq!(
        guidance_eval_multiplier(true, Some(1.0), Some(GuidanceOperator::CfgZeroStar), false),
        1
    );
    assert_eq!(
        guidance_eval_multiplier(false, Some(5.0), Some(GuidanceOperator::CfgZeroStar), false),
        1
    );
    assert_eq!(
        guidance_method_eval_multiplier(true, Some(4.0), Some("cfg_zero_star"), false, None),
        2
    );

    // Multi-token [B=1, T=4, C=3] tensor exercising general, collinear, orthogonal, and zero-uncond rows.
    let shape = [1usize, 4, 3];
    let cond = vec![
        // Row 0: general non-collinear
        1.5, -2.0,
        0.5, // Row 1: collinear with uncond (uncond = 2 * cond => s* = 0.5 => result == cond)
        2.0, -1.0,
        3.0, // Row 2: orthogonal to uncond (dot = 0 => s* = 0 => result == scale * cond)
        1.0, 0.0,
        -1.0, // Row 3: zero uncond (norm^2 == 0 => guarded alpha=0 => result == scale * cond)
        -0.5, 2.5, 1.25,
    ];
    let uncond = vec![
        0.75, 1.0, -0.5, // Row 0
        4.0, -2.0, 6.0, // Row 1 (2 * cond)
        0.0, 5.0, 0.0, // Row 2 (orthogonal to [1, 0, -1])
        0.0, 0.0, 0.0, // Row 3 (exact zero)
    ];
    let scale = 4.5f32;
    let expected = reference_cfg_zero_star_last_axis(&cond, &uncond, scale, 4, 3);

    // Direct cfg_zero_star call.
    let direct = cfg_zero_star(&OPS, &cond, &uncond, scale, &shape, &[-1]).expect("cfg_zero_star");
    assert!(
        max_abs_diff(&direct, &expected) < 1e-5,
        "direct mismatch: got {direct:?} vs {expected:?}"
    );
    assert!(direct.iter().all(|v| v.is_finite()));

    // Row 1 collinearity invariant: s* * uncond == cond => guided == cond regardless of scale.
    assert!(max_abs_diff(&direct[3..6], &cond[3..6]) < 1e-5);
    // Row 2 orthogonality invariant: s* == 0 => guided == scale * cond.
    let row2_expected: Vec<f32> = cond[6..9].iter().map(|v| v * scale).collect();
    assert!(max_abs_diff(&direct[6..9], &row2_expected) < 1e-5);
    // Row 3 zero-uncond invariant: guided == scale * cond with zero NaNs.
    let row3_expected: Vec<f32> = cond[9..12].iter().map(|v| v * scale).collect();
    assert!(max_abs_diff(&direct[9..12], &row3_expected) < 1e-5);

    // Dispatch through shared apply_guidance_operator & combine_pass_guidance.
    let via_apply = apply_guidance_operator(
        &OPS,
        GuidanceOperator::CfgZeroStar,
        &cond,
        Some(&uncond),
        GuidanceCombineParams::new(scale, &shape),
    )
    .expect("apply_guidance_operator(CfgZeroStar)");
    assert_eq!(via_apply, direct);

    let via_pass = combine_pass_guidance(
        &OPS,
        Some(GuidanceOperator::CfgZeroStar),
        GuidanceOperator::PlainCfg,
        &cond,
        Some(&uncond),
        GuidanceCombineParams::new(scale, &shape),
    )
    .expect("combine_pass_guidance(Some(CfgZeroStar))");
    assert_eq!(via_pass, direct);

    // Scale == 1.0 identity: u_opt + 1.0 * (cond - u_opt) == cond.
    let identity = apply_guidance_operator(
        &OPS,
        GuidanceOperator::CfgZeroStar,
        &cond,
        Some(&uncond),
        GuidanceCombineParams::new(1.0, &shape),
    )
    .expect("scale 1.0 identity");
    assert!(max_abs_diff(&identity, &cond) < 1e-5);

    // Unguided (`uncond: None`) returns `cond` verbatim.
    let unguided = apply_guidance_operator(
        &OPS,
        GuidanceOperator::CfgZeroStar,
        &cond,
        None,
        GuidanceCombineParams::new(scale, &shape),
    )
    .expect("unguided identity");
    assert_eq!(unguided, cond);

    // Non-finite scale fails closed.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(cfg_zero_star(&OPS, &cond, &uncond, bad, &shape, &[-1]).is_err());
        assert!(apply_guidance_operator(
            &OPS,
            GuidanceOperator::CfgZeroStar,
            &cond,
            Some(&uncond),
            GuidanceCombineParams::new(bad, &shape),
        )
        .is_err());
    }

    // Empty reduction axes fail closed with Error::Unsupported.
    let empty_err = cfg_zero_star(&OPS, &cond, &uncond, scale, &shape, &[])
        .expect_err("empty axes must fail closed");
    assert!(
        matches!(empty_err, Error::Unsupported(ref msg) if msg == "cfg_zero_star: reduction axes must not be empty"),
        "unexpected empty-axes error: {empty_err:?}"
    );
    let empty_apply_err = apply_guidance_operator(
        &OPS,
        GuidanceOperator::CfgZeroStar,
        &cond,
        Some(&uncond),
        GuidanceCombineParams::new(scale, &shape).with_axes(&[]),
    )
    .expect_err("apply_guidance_operator with empty axes must fail closed");
    assert!(
        matches!(empty_apply_err, Error::Unsupported(ref msg) if msg == "cfg_zero_star: reduction axes must not be empty"),
        "unexpected apply empty-axes error: {empty_apply_err:?}"
    );

    // Out-of-range axes fail closed rather than panicking or silently producing wrong results.
    for bad_axes in [&[99i32][..], &[-99i32][..]] {
        assert!(
            cfg_zero_star(&OPS, &cond, &uncond, scale, &shape, bad_axes).is_err(),
            "out-of-range axes {bad_axes:?} must fail closed"
        );
        assert!(
            apply_guidance_operator(
                &OPS,
                GuidanceOperator::CfgZeroStar,
                &cond,
                Some(&uncond),
                GuidanceCombineParams::new(scale, &shape).with_axes(bad_axes),
            )
            .is_err(),
            "apply_guidance_operator with out-of-range axes {bad_axes:?} must fail closed"
        );
    }
}

#[test]
fn capabilities_validate_request_accepts_cfg_zero_star_on_any_guided_route_and_refuses_unguided() {
    let mut pass = ChainedDenoisePassEntry::new(4, 1.0);
    pass.guidance_operator = Some(GuidanceOperator::CfgZeroStar);
    let mut req = GenerationRequest {
        prompt: "pat1 guidance operator validation".into(),
        width: 512,
        height: 512,
        steps: Some(4),
        guidance: Some(4.0),
        ..Default::default()
    };
    req.features.chained_denoise_passes = Some(ChainedDenoisePassesSpec::new(vec![pass]));

    // Any guidance-supporting route accepts CfgZeroStar even without listing it in
    // `supported_guidance_methods` (zero per-family table edits).
    let guided_caps = Capabilities {
        supports_guidance: true,
        supported_guidance_methods: Vec::new(),
        samplers: vec!["euler"],
        schedulers: vec!["simple"],
        min_size: 256,
        max_size: 2048,
        max_count: 8,
        supported_steps: StepSupport::Range { min: 1, max: 100 },
        ..Default::default()
    };
    guided_caps
        .validate_request("guided_zero_table_route", &req)
        .expect("any supports_guidance=true route must accept GuidanceOperator::CfgZeroStar");

    // Non-guidance routes fail closed on `pass.guidance_operator` even when top-level `guidance` is omitted.
    let mut unguided_req = req.clone();
    unguided_req.guidance = None;
    let unguided_caps = Capabilities {
        supports_guidance: false,
        samplers: vec!["euler"],
        schedulers: vec!["simple"],
        min_size: 256,
        max_size: 2048,
        max_count: 8,
        supported_steps: StepSupport::Range { min: 1, max: 100 },
        ..Default::default()
    };
    let err = unguided_caps
        .validate_request("unguided_route", &unguided_req)
        .expect_err("supports_guidance=false route must refuse GuidanceOperator::CfgZeroStar");
    assert!(
        err.to_string().contains("without a guidance axis"),
        "unexpected error: {err}"
    );
}

#[test]
fn cfg_zero_star_feature_registers_as_recipe_and_flips_structurally_in_capabilities_export_v2() {
    let registry = FeatureRegistry::standard();
    let spec = registry
        .get(CfgZeroStarFeature::ID)
        .expect("cfg_zero_star must be registered in FeatureRegistry::standard()");
    assert_eq!(spec.id(), "cfg_zero_star");
    assert_eq!(spec.version(), 1);
    assert_eq!(spec.class(), FeatureClass::Recipe);
    assert!(spec.equivalent_memory_measure().is_none());

    let bindings = spec.hook_bindings();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].hook_point, HookPoint::GuidancePredictor);
    assert_eq!(bindings[0].stage, RenderStage::Denoise);
    assert_eq!(bindings[0].timing, HookTiming::Replace);
    assert_eq!(bindings[0].pass_scope, None);
    assert!(bindings[0].result_changing);

    // HOOK-4: automatically applies to every guidance-supporting diffusion route across modalities.
    for (route_id, modality) in [
        ("flux_image_route", Modality::Image),
        ("wan_video_route", Modality::Video),
        ("moss_audio_flow_route", Modality::Audio),
        ("h3_joint_route", Modality::Both),
    ] {
        let route = guided_route(route_id, modality);
        let app = spec.applicability(&route);
        assert!(
            app.applicable,
            "{route_id} ({modality:?}) must structurally adopt cfg_zero_star"
        );
        assert!(app.reasons.is_empty());
        assert_eq!(app.class, FeatureClass::Recipe);

        let exported = ExportedFeatureApplicabilityV2::from_feature_applicability(&app);
        assert_eq!(exported.feature_id, "cfg_zero_star");
        assert_eq!(exported.class, "recipe");
        assert!(exported.applicable);
        assert_eq!(exported.hook_points, vec!["guidance_predictor"]);
    }

    // HOOK-4 refusals: non-guidance, non-diffusion, planless, and vector routes fail closed.
    let mut unguided = guided_route("distilled_no_cfg", Modality::Image);
    unguided.supports_guidance = false;
    let app_unguided = spec.applicability(&unguided);
    assert!(!app_unguided.applicable);
    assert_eq!(
        app_unguided
            .reasons
            .iter()
            .map(|r| r.code)
            .collect::<Vec<_>>(),
        vec![FeatureInapplicabilityCode::MissingGuidanceSupport]
    );

    let mut non_diff = guided_route("ar_audio_tts", Modality::Audio);
    non_diff.is_diffusion_route = false;
    non_diff.has_render_plan = false;
    let app_ar = spec.applicability(&non_diff);
    assert!(!app_ar.applicable);
    let ar_codes: Vec<FeatureInapplicabilityCode> = app_ar.reasons.iter().map(|r| r.code).collect();
    assert!(ar_codes.contains(&FeatureInapplicabilityCode::NonDiffusionRoute));
    assert!(ar_codes.contains(&FeatureInapplicabilityCode::MissingRenderPlan));

    let vector = guided_route("starvector", Modality::Vector);
    let app_vec = spec.applicability(&vector);
    assert!(!app_vec.applicable);
    assert_eq!(
        app_vec.reasons.iter().map(|r| r.code).collect::<Vec<_>>(),
        vec![FeatureInapplicabilityCode::UnsupportedModality]
    );

    // CapabilitiesExportV2 end-to-end flip: toggling `supports_guidance` on RouteRecord flips
    // exported availability immediately with zero hardcoded tables.
    let build_export = |supports_guidance: bool| {
        let record = pat1_route_record(supports_guidance);
        let mut routes = BTreeMap::new();
        routes.insert(
            record.route_id.to_string(),
            ExportedRouteV2::from_route_record(&record, None, false),
        );
        CapabilitiesExportV2 {
            schema_version: CAPABILITIES_EXPORT_SCHEMA_VERSION.to_string(),
            backend: "mlx".into(),
            platform: "macos".into(),
            feature_set: FEATURE_SET_MACOS_MLX.into(),
            audio_backend: None,
            advanced_quant_tiers: Vec::new(),
            rejected_quants: Default::default(),
            snapshot_preparer_backends: Vec::new(),
            audio_snapshot_preparer_backends: Vec::new(),
            routes,
            audio_routes: Default::default(),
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
            whole_job_work_limits: WholeJobWorkLimits::v1(),
        }
    };

    let guided_export = build_export(true);
    let guided_feat = guided_export.routes["pat1_guided_diffusion_route"]
        .features
        .iter()
        .find(|f| f.feature_id == CfgZeroStarFeature::ID)
        .expect("cfg_zero_star exported on guided route");
    assert!(guided_feat.applicable);
    assert_eq!(guided_feat.class, "recipe");

    let unguided_export = build_export(false);
    let unguided_feat = unguided_export.routes["pat1_guided_diffusion_route"]
        .features
        .iter()
        .find(|f| f.feature_id == CfgZeroStarFeature::ID)
        .expect("cfg_zero_star exported on unguided route");
    assert!(!unguided_feat.applicable);
    assert_eq!(
        unguided_feat
            .reasons
            .iter()
            .map(|r| r.code.as_str())
            .collect::<Vec<_>>(),
        vec!["missing_guidance_support"]
    );
}

#[test]
fn recipe_class_cfg_zero_star_is_never_auto_selected_by_equivalent_admission_dec8() {
    let registry = FeatureRegistry::standard();
    let route = guided_route("dec8_route", Modality::Image);

    // Must never appear in equivalent memory measure discovery.
    let discovered = discover_equivalent_feature_measures(&registry, &route);
    assert!(
        !discovered
            .iter()
            .any(|d| d.feature_id == CfgZeroStarFeature::ID),
        "Recipe feature cfg_zero_star must never be discovered as an Equivalent measure"
    );

    // Must never be selected by `select_equivalent_feature_admission` even under tight budget.
    let mut contract = MemoryProviderContract::compatibility_default(
        "dec8_route",
        MemoryBackendRealization::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
    );
    contract.lifecycle.attention_chunking = true;
    if let Some(cap) = contract
        .strategies
        .iter_mut()
        .find(|c| c.strategy == MemoryStrategy::BoundedAttention)
    {
        cap.support = MemoryStrategySupport::Implemented;
        cap.parameters = MemoryParameterRanges {
            attention_chunk_sizes: vec![64 * 1024 * 1024],
            ..Default::default()
        };
    }

    let decision = select_equivalent_feature_admission(
        &registry,
        &route,
        MemoryBudget {
            total_bytes: 10_000_000_000,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        12_000_000_000,
        Some(&contract),
        |entry, base| {
            assert_ne!(
                entry.feature_id,
                CfgZeroStarFeature::ID,
                "Recipe feature cfg_zero_star must never reach equivalent admission pricer"
            );
            assert_eq!(entry.feature_class, FeatureClass::Equivalent);
            if entry.feature_id == "head_chunked_attention" {
                Some((base - 3_000_000_000, "head_chunk_size=4".into()))
            } else {
                None
            }
        },
    )
    .expect("equivalent admission selects head_chunked_attention");

    assert_eq!(
        decision.selected.as_ref().map(|s| s.feature_id),
        Some("head_chunked_attention")
    );
}

#[test]
fn cfg_zero_star_composes_with_chained_passes_low_res_hires_pag_and_preserves_hook5_inertness() {
    let registry = FeatureRegistry::standard();
    let route = guided_route("compose_image_route", Modality::Image);

    // HOOK-5 zero overhead when absent: `guidance_operator` remains `None`.
    let inert = registry
        .compose(&route, base_plan(&route, 12), &[])
        .expect("empty feature set composes");
    assert_eq!(inert.passes.len(), 1);
    assert_eq!(inert.passes[0].guidance_operator, None);

    // Composes deterministically and order-invariantly with chained_denoise_passes + low_res_start + hires_fix + pag.
    let inv_chain = FeatureInvocation {
        feature_id: ChainedDenoisePassesFeature::ID.to_string(),
        parameters: FeatureParameters::ChainedDenoisePasses {
            spec: ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(10, 1.0),
                ChainedDenoisePassEntry::new(6, 0.4),
            ]),
            pass_schedules: Vec::new(),
        },
    };
    let inv_low_res = FeatureInvocation {
        feature_id: LowResStartFeature::ID.to_string(),
        parameters: FeatureParameters::LowResStart {
            k: 4,
            scale: Some(0.5),
        },
    };
    let inv_hires = FeatureInvocation {
        feature_id: HiresFixFeature::ID.to_string(),
        parameters: FeatureParameters::HiresFix {
            width: 2048,
            height: 2048,
            steps: 4,
            strength: Some(0.3),
            sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
        },
    };
    let inv_pag = FeatureInvocation {
        feature_id: PagFeature::ID.to_string(),
        parameters: FeatureParameters::Pag {
            scale: 1.5,
            layers: vec![28],
        },
    };
    let inv_zero_star = FeatureInvocation {
        feature_id: CfgZeroStarFeature::ID.to_string(),
        parameters: FeatureParameters::CfgZeroStar,
    };

    let order_a = registry
        .compose(
            &route,
            base_plan(&route, 10),
            &[
                inv_zero_star.clone(),
                inv_pag.clone(),
                inv_hires.clone(),
                inv_low_res.clone(),
                inv_chain.clone(),
            ],
        )
        .expect("order A composes");
    let order_b = registry
        .compose(
            &route,
            base_plan(&route, 10),
            &[
                inv_chain.clone(),
                inv_low_res.clone(),
                inv_hires.clone(),
                inv_pag.clone(),
                inv_zero_star.clone(),
            ],
        )
        .expect("order B composes");
    assert_eq!(order_a, order_b);
    assert_eq!(order_a.passes.len(), 3); // 2 chained passes + 1 hires_fix pass
    for pass in &order_a.passes {
        assert_eq!(
            pass.guidance_operator,
            Some(GuidanceOperator::CfgZeroStar),
            "pass {} must receive GuidanceOperator::CfgZeroStar",
            pass.pass_index
        );
    }
    // `low_res_start` still applies to pass 0 only.
    assert_eq!(order_a.passes[0].phases.len(), 2);
    assert_eq!(order_a.passes[1].phases.len(), 1);
    assert!(order_a.passes[0].pag_active);

    // Explicit conflicting per-pass guidance_operator is refused cleanly rather than overwritten.
    let mut conflicting_pass = ChainedDenoisePassEntry::new(6, 0.4);
    conflicting_pass.guidance_operator = Some(GuidanceOperator::CfgRescale);
    let conflicting_chain = FeatureInvocation {
        feature_id: ChainedDenoisePassesFeature::ID.to_string(),
        parameters: FeatureParameters::ChainedDenoisePasses {
            spec: ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(10, 1.0),
                conflicting_pass,
            ]),
            pass_schedules: Vec::new(),
        },
    };
    let conflict_err = registry
        .compose(
            &route,
            base_plan(&route, 10),
            &[conflicting_chain.clone(), inv_zero_star.clone()],
        )
        .expect_err("explicit conflicting per-pass guidance_operator must be refused");
    assert!(
        conflict_err
            .to_string()
            .contains("conflicts with explicit pass 1 guidance_operator 'cfg_rescale'"),
        "unexpected conflict error: {conflict_err}"
    );

    // Atomic rewrite_plan: pass 0 remains unmutated when pass 1 conflicts.
    let mut pre_rewrite_plan = registry
        .compose(&route, base_plan(&route, 10), &[conflicting_chain])
        .expect("conflicting_chain alone composes");
    assert_eq!(pre_rewrite_plan.passes[0].guidance_operator, None);
    assert_eq!(
        pre_rewrite_plan.passes[1].guidance_operator,
        Some(GuidanceOperator::CfgRescale)
    );
    let atomic_err = CfgZeroStarFeature
        .rewrite_plan(
            &route,
            &mut pre_rewrite_plan,
            &FeatureParameters::CfgZeroStar,
        )
        .expect_err("direct rewrite_plan must refuse conflicting pass 1");
    assert!(
        atomic_err
            .to_string()
            .contains("conflicts with explicit pass 1 guidance_operator 'cfg_rescale'"),
        "unexpected direct rewrite_plan error: {atomic_err}"
    );
    assert_eq!(
        pre_rewrite_plan.passes[0].guidance_operator, None,
        "pass 0 must remain unmutated when pass 1 conflicts"
    );
    assert_eq!(
        pre_rewrite_plan.passes[1].guidance_operator,
        Some(GuidanceOperator::CfgRescale),
        "pass 1 must remain unmutated when it conflicts"
    );

    // Reversed registration order proves registration-order invariance for CfgZeroStarFeature
    // (mirroring PAT-2's FeatureRegistry::with_specs check).
    let registry_forward = FeatureRegistry::with_specs(vec![
        Box::new(ChainedDenoisePassesFeature),
        Box::new(LowResStartFeature),
        Box::new(HiresFixFeature),
        Box::new(PagFeature),
        Box::new(CfgZeroStarFeature),
    ])
    .expect("forward PAT-1 registry builds");
    let registry_reversed = FeatureRegistry::with_specs(vec![
        Box::new(CfgZeroStarFeature),
        Box::new(PagFeature),
        Box::new(HiresFixFeature),
        Box::new(LowResStartFeature),
        Box::new(ChainedDenoisePassesFeature),
    ])
    .expect("reversed PAT-1 registry builds");
    assert_eq!(
        registry_forward.evaluate_route(&route),
        registry_reversed.evaluate_route(&route),
        "route applicability must be invariant to spec registration order"
    );
    let reg_invocations = [
        inv_zero_star.clone(),
        inv_pag,
        inv_hires,
        inv_low_res,
        inv_chain,
    ];
    let composed_forward = registry_forward
        .compose(&route, base_plan(&route, 10), &reg_invocations)
        .expect("forward registry composes");
    let composed_reversed = registry_reversed
        .compose(&route, base_plan(&route, 10), &reg_invocations)
        .expect("reversed registry composes");
    assert_eq!(
        composed_forward, composed_reversed,
        "composed plan and resolved feature order must be invariant to spec registration order"
    );
    assert_eq!(
        composed_forward, order_a,
        "custom registration order must match FeatureRegistry::standard() composition"
    );

    // Idempotent explicit `Some(GuidanceOperator::CfgZeroStar)` on a chained pass succeeds.
    let mut matching_pass = ChainedDenoisePassEntry::new(6, 0.4);
    matching_pass.guidance_operator = Some(GuidanceOperator::CfgZeroStar);
    let matching_chain = FeatureInvocation {
        feature_id: ChainedDenoisePassesFeature::ID.to_string(),
        parameters: FeatureParameters::ChainedDenoisePasses {
            spec: ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(10, 1.0),
                matching_pass,
            ]),
            pass_schedules: Vec::new(),
        },
    };
    let matched = registry
        .compose(
            &route,
            base_plan(&route, 10),
            &[matching_chain, inv_zero_star],
        )
        .expect("idempotent explicit CfgZeroStar composes");
    assert_eq!(
        matched.passes[1].guidance_operator,
        Some(GuidanceOperator::CfgZeroStar)
    );

    // Audio diffusion route composes cleanly too (zero audio family-crate edits).
    let audio_route = guided_route("moss_sfx_v2_pat1", Modality::Audio);
    let audio_composed = registry
        .compose(
            &audio_route,
            base_plan(&audio_route, 8),
            &[FeatureInvocation {
                feature_id: CfgZeroStarFeature::ID.to_string(),
                parameters: FeatureParameters::CfgZeroStar,
            }],
        )
        .expect("audio diffusion route composes cfg_zero_star");
    assert_eq!(
        audio_composed.passes[0].guidance_operator,
        Some(GuidanceOperator::CfgZeroStar)
    );
}
