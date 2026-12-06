//! Tier 0 `PAT-3` ("New model is data plus graph") end-to-end demonstration suite
//! (`SW-7066` / `APP-6-5` / `E5`).
//!
//! Strictly weights-free, zero-inference-compute conformance proof demonstrating that adding a
//! previously unseen model route (`pat3_demo_z_image`) inside an existing `FamilyModel` image
//! class (`z-image` / `z_image_dit`) requires ONLY declarative `PAT-3` inputs:
//! - model/graph structure from existing kit parts (`FamilyModelSpec`, `RouteStructure`,
//!   `LatentCodecDeclaration` + `KL2D_16CH_TILING_LAW`, `ResidencySurface`,
//!   `WeightPlanDeclaration` + declarative `WeightPlan`, `RouteMemoryContractSpec`),
//! - primary `RouteRecord` registration via `ProviderRegistryBuilder::register_route`,
//! - `assemble_capabilities_export` -> canonical `sga.capabilities/2` JSON,
//! - Tier 0 conformance (`descriptor_conformance_errors`, `verify_route_conformance`,
//!   `verify_runtime_against_export`, route-derived `MemoryProviderContract` planning).
//!
//! Zero new runner code, zero hand-authored `MemoryProviderContract` structs, zero new family
//! traits or boilerplate, and zero pollution of shipping production catalogs.

use std::borrow::Cow;

use gen_core::attention::{
    price_head_chunked_r3_attention, AttnChunkAxis, AttnPolicy, R3AttentionShape,
    CONSTRAINED_ATTN_SCORES_BUDGET,
};
use gen_core::export::{
    canonical_bytes_equal, semantic_equal, verify_runtime_against_export, CapabilitiesExportV2,
    ExportDisagreementKind, ExportedRouteV2, ExportedSizeFloorV2, ExportedStepSupportV2,
    CAPABILITIES_EXPORT_SCHEMA_VERSION, FEATURE_SET_CANDLE_CPU, FEATURE_SET_CANDLE_CUDA,
    FEATURE_SET_IOS_MEDIA, FEATURE_SET_MACOS_MLX,
};
use gen_core::feature::{
    FeatureClass, FeatureRegistry, FeatureRouteStructure, HeadChunkedAttentionFeature,
};
use gen_core::memory_strategy::{
    default_registered_memory_strategy_safety_check, discover_equivalent_feature_measures,
    price_head_chunked_r3_candidate, select_equivalent_feature_admission,
    select_equivalent_r3_admission, MemoryBudget, MemoryFormulaVariable, MemoryStrategy,
    MemoryStrategySupport, ResidentRequestMemory, TransformerComponent,
};
use gen_core::route::{route_record_conformance_errors, verify_route_conformance};
use gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DialectKeyRules, DtypeIsland,
    DtypePolicy, KeyExpectation, KeyMatcher, KeyRule, KeyRules, PlannedDtype, QuantPredicate,
    SourceDialect, WeightExpectation, WeightPlan,
};
use gen_core::{
    AdapterInstallPolicy, AdapterSurface, BlockResidencyFeature, BoundedAttentionFeature,
    BoundedDecodeFeature, ChainedDenoisePassesFeature, ConditioningKind, ConditioningSurface,
    FamilyModelSpec, GenerationRequest, Generator, HiresFixFeature, ImagePipelineArchitecture,
    LatentCodecDeclaration, LoadShape, LoadSpec, LowResStartFeature, MemoryRegistration, Modality,
    ModelBinding, ModelDescriptor, OffloadPolicy, OutputSurface, PagCapability, PagFeature,
    Pass0ConditioningRequirement, PreviewSupport, ProductLimits, ProviderRegistryBuilder, Quant,
    RenderPlan, ResidencyPhaseKind, ResidencyPhaseNode, ResidencySurface, RouteAttentionMemorySpec,
    RouteBindings, RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec,
    RouteCodecMemorySpec, RouteControlOverlayRule, RouteDefaults, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteOverlayDirRule, RoutePhaseFactsSpec,
    RouteRecord, RouteStagedResidencyMode, RouteStaticArchitectureFacts, RouteStructure,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    SamplingSurface, SeedAndBatchSemantics, SeedScheme, SizeFloor, StagedWeightSchedule,
    StepSupport, TextEncoderDeclaration, TextEncoderSurface, TrajectoryObserverFeature,
    WeightPlanDeclaration, WeightSourceKind, WeightsSource, DEFAULT_PAG_MAX_SCALE,
    FLUX1_LATENT_SPACE, KL2D_16CH_TILING_LAW,
};
use runtime_catalog::{assemble_capabilities_export, ExportAssemblyOptions, RuntimeCatalog};

/// Test-only unseen model route added into the existing `z-image` `FamilyModel` image class.
/// Kept strictly inside this integration test so shipping production catalogs stay clean.
const PAT3_DEMO_ROUTE_ID: &str = "pat3_demo_z_image";
const BASELINE_Z_IMAGE_ROUTE_ID: &str = "z_image_turbo";

const PAT3_DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 384, 256];
const PAT3_DECODE_OVERLAPS: &[u32] = &[64];
const PAT3_ATTENTION_CHUNK_SIZES: &[u32] = &[CONSTRAINED_ATTN_SCORES_BUDGET as u32];
const PAT3_WINDOW_SIZES: &[u32] = &[1];
const PAT3_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const PAT3_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::AttentionChunkSize,
    MemoryFormulaVariable::TransformerWindowSize,
];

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
        Err(core_llm::Error::Msg("tier-0 weights-free stub".into()))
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
    Err(gen_core::Error::Msg(
        "tier-0 PAT-3 test never loads weights or runs inference".into(),
    ))
}

fn compile_probe(_: &LoadSpec, _: &GenerationRequest) -> gen_core::Result<Option<RenderPlan>> {
    Ok(None)
}

/// Declarative `WeightPlan` assembled purely from `gen_core::weight_plan` kit parts.
///
/// Reuses the `z-image` component graph (`transformer` with streamable 30-block `layers.` layout,
/// `vae`, and `text_encoder`) with zero hand-written loader/runner logic.
fn pat3_demo_weight_plan(streamable_blocks: bool) -> WeightPlan {
    let transformer = ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SplitTier],
        key_rules: KeyRules {
            mapping_id: "pat3-demo-z-image-dit-v1".into(),
            dialect_rules: vec![DialectKeyRules {
                dialect: Some(SourceDialect::Diffusers),
                rules: vec![KeyRule::AliasBase {
                    from: "t_embedder.mlp.0".into(),
                    to: "t_embedder.linear1".into(),
                    suffixes: vec![".weight".into(), ".bias".into()],
                    overwrite: true,
                }],
                fused_component_prefixes: Vec::new(),
                ignore_other_fused_components: false,
            }],
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: vec![DtypeIsland {
                island_id: "norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::suffix(".bias"),
                KeyMatcher::prefix("t_embedder."),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "layers.".into(),
            count: 30,
            streamable: streamable_blocks,
        },
        expectations: WeightExpectation {
            required_keys: vec![
                KeyExpectation::required("all_x_embedder.2-1.weight"),
                KeyExpectation::required("t_embedder.linear1.weight"),
                KeyExpectation::required("all_final_layer.2-1.adaLN_modulation.0.weight"),
            ],
            required_prefixes: vec!["layers.0.".into()],
            min_tensor_count: 4,
            allow_extra_keys: true,
            require_all_indexed_blocks: true,
        },
    };

    let vae = ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![SourceDialect::Diffusers],
        key_rules: KeyRules {
            mapping_id: "pat3-demo-flux1-ae-v1".into(),
            dialect_rules: Vec::new(),
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::F32,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::dense_only(
            "vae-f32-codec",
            "VAE decoder stays dense for visual fidelity",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("decoder.conv_out.weight")],
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    };

    let text_encoder = ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SplitTier],
        key_rules: KeyRules {
            mapping_id: "pat3-demo-qwen3-te-v1".into(),
            dialect_rules: Vec::new(),
        },
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::PreserveSource,
            islands: vec![DtypeIsland {
                island_id: "norm-f32".into(),
                matcher: KeyMatcher::contains("norm"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![KeyMatcher::contains("norm"), KeyMatcher::suffix(".bias")],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: vec![KeyExpectation::required("model.embed_tokens.weight")],
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    };

    WeightPlan::new(
        "pat3-demo-z-image-weight-plan-v1",
        vec![transformer, vae, text_encoder],
    )
}

/// Purely declarative `RouteMemoryContractSpec` derived from `RouteStructure` +
/// `WeightPlanDeclaration`. Contains ZERO hand-authored `MemoryProviderContract` structs.
fn pat3_demo_memory_contract_spec(backend: &'static str) -> RouteMemoryContractSpec {
    let is_mlx = backend == "mlx";
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: if is_mlx {
            gen_core::RouteMemorySurfaceUniverse::StandardMlx
        } else {
            gen_core::RouteMemorySurfaceUniverse::StandardCandle
        },
        backend: if is_mlx {
            RouteMemoryBackendSpec::MLX_STANDARD
        } else {
            RouteMemoryBackendSpec::CANDLE_STREAMABLE
        },
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenStagedImplemented,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: PAT3_DECODE_TILE_EDGES,
            overlaps: PAT3_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: PAT3_ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: PAT3_WINDOW_SIZES,
            components: PAT3_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: PAT3_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed("pat3-demo-z-image-calibration-v1"),
            production_default: RouteCalibrationSource::Fixed("pat3-demo-z-image-calibration-v1"),
            route_aliases: &[],
        },
        architecture: if is_mlx {
            RouteMemoryArchitectureSpec::Static(RouteStaticArchitectureFacts {
                attention_heads: Some(30),
                head_dim: Some(128),
                transformer_blocks: Some(30),
                patch_size: Some(2),
                latent_channels: Some(16),
                vae_spatial_scale: Some(8),
                vae_temporal_scale: None,
                activation_dtype_width: Some(2),
            })
        } else {
            RouteMemoryArchitectureSpec::SnapshotGated
        },
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::ThreeStage,
            architecture: Some(ImagePipelineArchitecture::ZImageDit),
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        pinned_load_shape: None,
    }
}

/// Existing baseline route in the `z-image` class so tests prove adding a second, unseen model
/// into the same family requires zero changes to existing routes or runners.
fn build_baseline_z_image_route(backend: &'static str, mac_only: bool) -> RouteRecord {
    let desc_fn: fn() -> ModelDescriptor = match backend {
        "mlx" => || build_baseline_z_image_route("mlx", true).compute_descriptor(),
        "candle" => || build_baseline_z_image_route("candle", false).compute_descriptor(),
        _ => unreachable!(),
    };
    RouteRecord {
        route_id: BASELINE_Z_IMAGE_ROUTE_ID,
        family: "z-image",
        backend,
        modality: Modality::Image,
        mac_only,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![TextEncoderDeclaration::new("qwen3", Some(512))],
                ..Default::default()
            },
            conditioning: ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: vec!["euler"],
                schedulers: vec!["normal"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: ModelBinding::family_model(
                FamilyModelSpec::new("z_image_dit").with_low_res_start(),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("flux1_ae"),
                output_latent_space: Some(&FLUX1_LATENT_SPACE),
                pixel_stride: Some(16),
                token_width: Some(16),
                ..Default::default()
            }
            .with_tiling_law(&KL2D_16CH_TILING_LAW),
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual),
            residency: ResidencySurface {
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
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(4),
            guidance: Some(0.0),
            sampler: Some("euler"),
            schedule: Some("normal"),
            shift: Some(3.0),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(desc_fn, never_load_generator)
            .with_render_plan(compile_probe),
    }
}

/// Construct the new unseen `PAT-3` model route (`pat3_demo_z_image`) purely from existing kit
/// parts, configuration, and declarative graph metadata.
///
/// Notice `bindings.memory.contract` is `None`: ZERO hand-authored `MemoryProviderContract`
/// callbacks, ZERO new runners, and ZERO new family traits/boilerplate.
fn build_pat3_demo_z_image_route(
    backend: &'static str,
    mac_only: bool,
    streamable_blocks: bool,
) -> RouteRecord {
    let desc_fn: fn() -> ModelDescriptor = match (backend, streamable_blocks) {
        ("mlx", true) => || build_pat3_demo_z_image_route("mlx", true, true).compute_descriptor(),
        ("mlx", false) => || build_pat3_demo_z_image_route("mlx", true, false).compute_descriptor(),
        ("candle", true) => {
            || build_pat3_demo_z_image_route("candle", false, true).compute_descriptor()
        }
        ("candle", false) => {
            || build_pat3_demo_z_image_route("candle", false, false).compute_descriptor()
        }
        _ => unreachable!(),
    };

    RouteRecord {
        route_id: PAT3_DEMO_ROUTE_ID,
        family: "z-image",
        backend,
        modality: Modality::Image,
        mac_only,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![TextEncoderDeclaration::new("qwen3", Some(512))],
                ..Default::default()
            },
            conditioning: ConditioningSurface {
                kinds: vec![ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: Vec::new(),
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: vec!["euler", "dpmpp_2m"],
                schedulers: vec!["normal", "simple", "beta"],
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: ModelBinding::family_model(
                FamilyModelSpec::new("z_image_dit")
                    .with_low_res_start()
                    .with_pag(PagCapability {
                        num_blocks: 30,
                        block_domain: Cow::Borrowed("layers"),
                        default_layers: vec![15],
                        default_start: 0.0,
                        default_stop: 0.75,
                        recommended_scale: 1.2,
                        max_scale: DEFAULT_PAG_MAX_SCALE,
                    }),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("flux1_ae"),
                output_latent_space: Some(&FLUX1_LATENT_SPACE),
                pixel_stride: Some(16),
                token_width: Some(16),
                supports_diffusion_decoder: false,
                ..Default::default()
            }
            .with_tiling_law(&KL2D_16CH_TILING_LAW),
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual),
            residency: ResidencySurface {
                lifetime_graph: vec![
                    ResidencyPhaseNode::new(ResidencyPhaseKind::PromptEncode, ["qwen3"], true),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["z_image_dit"], true),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["flux1_ae"], false),
                ],
                supports_sequential_offload: true,
                request_memory_strategies: &[
                    MemoryStrategy::BoundedDecode,
                    MemoryStrategy::BoundedAttention,
                    MemoryStrategy::BoundedTransformerResidency,
                ],
                ..Default::default()
            },
            weight_plan: WeightPlanDeclaration {
                source_kind: WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(pat3_demo_weight_plan(streamable_blocks)),
                ..Default::default()
            },
            memory_contract: Some(pat3_demo_memory_contract_spec(backend)),
            output: OutputSurface {
                preview: PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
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
            steps: Some(8),
            guidance: Some(1.0),
            sampler: Some("euler"),
            schedule: Some("normal"),
            shift: Some(3.0),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(desc_fn, never_load_generator)
            .with_render_plan(compile_probe),
    }
}

fn pat3_route_derived_memory_contract_mlx(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    build_pat3_demo_z_image_route("mlx", true, true).memory_contract_for_route(spec)
}

#[test]
fn pat3_new_model_in_existing_class_conforms_exports_and_discriminates_across_profiles() {
    struct Profile {
        platform: &'static str,
        backend: &'static str,
        feature_set: &'static str,
        backend_fn: fn() -> &'static str,
        mac_only: bool,
    }

    let profiles = [
        Profile {
            platform: "macos",
            backend: "mlx",
            feature_set: FEATURE_SET_MACOS_MLX,
            backend_fn: mlx_backend,
            mac_only: true,
        },
        Profile {
            platform: "cuda",
            backend: "candle",
            feature_set: FEATURE_SET_CANDLE_CUDA,
            backend_fn: candle_backend,
            mac_only: false,
        },
        Profile {
            platform: "cpu",
            backend: "candle",
            feature_set: FEATURE_SET_CANDLE_CPU,
            backend_fn: candle_backend,
            mac_only: false,
        },
        Profile {
            platform: "ios",
            backend: "mlx",
            feature_set: FEATURE_SET_IOS_MEDIA,
            backend_fn: mlx_backend,
            mac_only: true,
        },
    ];

    let standard = FeatureRegistry::standard();
    let expected_equivalent_ids: Vec<&'static str> = standard
        .specs()
        .iter()
        .filter(|f| f.class() == FeatureClass::Equivalent)
        .map(|f| f.id())
        .collect();
    assert!(
        expected_equivalent_ids.contains(&HeadChunkedAttentionFeature::ID)
            && expected_equivalent_ids.contains(&BoundedAttentionFeature::ID)
            && expected_equivalent_ids.contains(&BoundedDecodeFeature::ID)
            && expected_equivalent_ids.contains(&BlockResidencyFeature::ID),
        "standard registry must expose all four Equivalent features"
    );

    for Profile {
        platform,
        backend,
        feature_set,
        backend_fn,
        mac_only,
    } in profiles
    {
        // 1. Register the new unseen model alongside an existing baseline route in the same
        //    `z-image` FamilyModel class, using ONLY RouteRecord + register_route.
        let pat3_route = build_pat3_demo_z_image_route(backend, mac_only, true);
        assert!(
            pat3_route.bindings.memory.contract.is_none(),
            "{feature_set}: PAT-3 route requires zero hand-authored MemoryProviderContract callbacks"
        );
        pat3_route
            .structure
            .weight_plan
            .plan
            .as_ref()
            .expect("declarative WeightPlan present")
            .validate_definition()
            .expect("declarative WeightPlan must pass Tier 0 definition validation");

        // 2. Tier 0 conformance passes on both the standalone RouteRecord and full catalog.
        assert_eq!(
            route_record_conformance_errors(&pat3_route),
            Vec::<String>::new(),
            "{feature_set}: pat3_demo_z_image RouteRecord must have zero conformance violations"
        );
        verify_route_conformance(&pat3_route).expect("RouteRecord passes fail-closed conformance");

        let media = ProviderRegistryBuilder::new()
            .register_route(build_baseline_z_image_route(backend, mac_only))
            .register_route(pat3_route)
            .build();
        let catalog = RuntimeCatalog::try_new(
            platform,
            backend,
            media,
            empty_text(),
            preparers_for(backend_fn),
        )
        .expect("RuntimeCatalog with added PAT-3 route must validate cleanly");
        assert_eq!(
            catalog.media().descriptor_conformance_errors(),
            Vec::<String>::new(),
            "{feature_set}: descriptor_conformance_errors() must return empty"
        );

        // 3. `assemble_capabilities_export` emits valid, byte-deterministic `sga.capabilities/2`
        //    JSON with zero pins/timestamps/host metadata and exact route fields.
        let opts = ExportAssemblyOptions::new(feature_set);
        let export_a = assemble_capabilities_export(&catalog, &opts);
        let export_b = assemble_capabilities_export(&catalog, &opts);
        assert_eq!(export_a.schema_version, CAPABILITIES_EXPORT_SCHEMA_VERSION);
        assert_eq!(export_a.backend, backend);
        assert_eq!(export_a.platform, platform);
        assert_eq!(export_a.feature_set, feature_set);

        let bytes_a = export_a
            .to_canonical_json_bytes()
            .expect("canonical export bytes");
        let bytes_b = export_b
            .to_canonical_json_bytes()
            .expect("repeat canonical export bytes");
        assert_eq!(
            bytes_a, bytes_b,
            "{feature_set}: sga.capabilities/2 export must be byte-deterministic"
        );
        assert!(canonical_bytes_equal(&bytes_a, &bytes_b).unwrap());

        let parsed =
            CapabilitiesExportV2::from_json_bytes(&bytes_a).expect("export JSON must round-trip");
        assert!(semantic_equal(&export_a, &parsed));
        assert_eq!(
            export_a.semantic_digest_hex().unwrap(),
            parsed.semantic_digest_hex().unwrap()
        );

        let json_text = String::from_utf8(bytes_a).expect("canonical JSON is UTF-8");
        for forbidden in [
            "git_sha",
            "commit_sha",
            "timestamp",
            "generated_at",
            "pin_hash",
            "/Users/",
            "/Volumes/",
        ] {
            assert!(
                !json_text.contains(forbidden),
                "{feature_set}: sga.capabilities/2 must contain zero pin/timestamp/host metadata ({forbidden})"
            );
        }

        assert!(parsed.routes.contains_key(BASELINE_Z_IMAGE_ROUTE_ID));
        let route = parsed
            .routes
            .get(PAT3_DEMO_ROUTE_ID)
            .expect("new PAT-3 route must appear in sga.capabilities/2 export");
        assert_eq!(route.route_id, PAT3_DEMO_ROUTE_ID);
        assert_eq!(route.family, "z-image");
        assert_eq!(route.backend, backend);
        assert_eq!(route.modality, "image");
        assert_eq!(route.mac_only, mac_only);
        assert_eq!(route.modes, vec!["text_to_image", "image_to_image"]);

        // Denoiser binding (`FamilyModel` in existing `z_image_dit` class).
        assert_eq!(route.denoiser.kind, "family_model");
        assert_eq!(route.denoiser.name, "z_image_dit");
        assert!(route.denoiser.supports_geometry_change);
        assert!(route.denoiser.supports_renoise_from_clean);
        assert!(route.denoiser.supports_read_only_boundary_estimate);
        assert!(route.denoiser.pag.is_some());

        // Exact defaults & limits.
        assert_eq!(route.defaults.steps, Some(8));
        assert_eq!(route.defaults.guidance, Some(1.0));
        assert_eq!(route.defaults.sampler.as_deref(), Some("euler"));
        assert_eq!(route.defaults.schedule.as_deref(), Some("normal"));
        assert_eq!(route.defaults.shift, Some(3.0));
        assert_eq!(route.defaults.dimensions, Some((1024, 1024)));
        assert_eq!(route.limits.min_size, 256);
        assert_eq!(route.limits.max_size, 2048);
        assert_eq!(
            route.limits.size_floor,
            ExportedSizeFloorV2::RangeCheckedOnGrid { multiple: 16 }
        );
        assert_eq!(
            route.limits.supported_steps,
            ExportedStepSupportV2::Unconstrained
        );

        // Conditioning, quant tiers, adapters, codecs, weight plan, residency.
        assert_eq!(route.solvers, vec!["euler", "dpmpp_2m"]);
        assert_eq!(route.schedules, vec!["normal", "simple", "beta"]);
        assert_eq!(route.conditioning.kinds, vec!["reference"]);
        assert_eq!(
            route.conditioning.pass0_requirement,
            "noise_start_supported"
        );
        assert!(route.conditioning.supports_negative_prompt);
        assert_eq!(route.quant.supported_tiers, vec!["q4", "q8"]);
        assert!(route.adapters.supports_lora);
        assert!(route.adapters.supports_lokr);
        assert_eq!(route.adapters.install_policy, "forward_residual");
        assert_eq!(route.decoders.codec_id.as_deref(), Some("flux1_ae"));
        assert_eq!(route.decoders.pixel_stride, Some(16));
        assert!(route.decoders.tiling_law.is_some());
        assert_eq!(route.weight_plan.source_kind, "snapshot_directory");
        assert_eq!(route.weight_plan.text_encoders.len(), 1);
        assert_eq!(route.weight_plan.text_encoders[0].name, "qwen3");
        assert_eq!(
            route.weight_plan.text_encoders[0].max_sequence_length,
            Some(512)
        );
        assert!(route.memory.has_render_plan);
        assert!(route.memory.supports_sequential_offload);
        assert_eq!(route.memory.residency_phases.len(), 3);

        // Computed `HOOK-4` feature applicability: every `FeatureClass::Equivalent` feature
        // plus eligible transform/diagnostic features is automatically applicable.
        for eq_id in &expected_equivalent_ids {
            let feat = route
                .features
                .iter()
                .find(|f| f.feature_id == *eq_id)
                .unwrap_or_else(|| panic!("{feature_set}: missing Equivalent feature '{eq_id}'"));
            assert_eq!(feat.class, "equivalent");
            assert!(
                feat.applicable,
                "{feature_set}: Equivalent feature '{eq_id}' must be applicable automatically (reasons: {:?})",
                feat.reasons
            );
            assert!(feat.reasons.is_empty());
        }
        for auto_feature_id in [
            LowResStartFeature::ID,
            PagFeature::ID,
            HiresFixFeature::ID,
            ChainedDenoisePassesFeature::ID,
            TrajectoryObserverFeature::ID,
        ] {
            let feat = route
                .features
                .iter()
                .find(|f| f.feature_id == auto_feature_id)
                .unwrap_or_else(|| panic!("{feature_set}: missing feature '{auto_feature_id}'"));
            assert!(
                feat.applicable,
                "{feature_set}: '{auto_feature_id}' must be applicable from RouteStructure alone (reasons: {:?})",
                feat.reasons
            );
        }

        // 4. `verify_runtime_against_export` passes on match and fails closed on every drift vector.
        verify_runtime_against_export(&export_a, &parsed)
            .expect("matching runtime must pass verify_runtime_against_export");
        catalog
            .verify_against_export(&parsed, &opts)
            .expect("matching RuntimeCatalog must pass verify_against_export");

        // 4a. Negative check: mutated defaults / limits / quant on the exported route.
        let mut drifted_definition = parsed.clone();
        let drifted_route = drifted_definition
            .routes
            .get_mut(PAT3_DEMO_ROUTE_ID)
            .expect("pat3 route");
        drifted_route.defaults.steps = Some(12);
        drifted_route.limits.max_size = 4096;
        drifted_route.quant.supported_tiers = vec!["q4".to_string()];
        let err = verify_runtime_against_export(&export_a, &drifted_definition)
            .expect_err("drifted route definition must fail closed");
        assert!(
            err.disagreements.iter().any(|d| {
                d.kind == ExportDisagreementKind::RouteDefinitionMismatch
                    && d.subject == PAT3_DEMO_ROUTE_ID
            }),
            "{feature_set}: expected RouteDefinitionMismatch for {PAT3_DEMO_ROUTE_ID}, got {err}"
        );

        // 4b. Negative check: mutated computed HOOK-4 feature applicability.
        let mut drifted_feature = parsed.clone();
        let hca = drifted_feature
            .routes
            .get_mut(PAT3_DEMO_ROUTE_ID)
            .expect("pat3 route")
            .features
            .iter_mut()
            .find(|f| f.feature_id == HeadChunkedAttentionFeature::ID)
            .expect("head_chunked_attention");
        hca.applicable = false;
        let err = catalog
            .verify_against_export(&drifted_feature, &opts)
            .expect_err("drifted feature applicability must fail closed");
        assert!(
            err.disagreements.iter().any(|d| {
                d.kind == ExportDisagreementKind::RouteFeatureApplicabilityMismatch
                    && d.subject == PAT3_DEMO_ROUTE_ID
            }),
            "{feature_set}: expected RouteFeatureApplicabilityMismatch for {PAT3_DEMO_ROUTE_ID}, got {err}"
        );

        // 4c. Negative check: runtime lacking `pat3_demo_z_image` vs export containing it, and vice versa.
        let baseline_only_media = ProviderRegistryBuilder::new()
            .register_route(build_baseline_z_image_route(backend, mac_only))
            .build();
        let baseline_catalog = RuntimeCatalog::try_new(
            platform,
            backend,
            baseline_only_media,
            empty_text(),
            preparers_for(backend_fn),
        )
        .expect("baseline-only catalog validates");
        let baseline_export = assemble_capabilities_export(&baseline_catalog, &opts);

        let missing_err = baseline_catalog
            .verify_against_export(&parsed, &opts)
            .expect_err("runtime missing PAT-3 route must fail closed");
        assert!(
            missing_err.disagreements.iter().any(|d| {
                d.kind == ExportDisagreementKind::MissingRouteInRuntime
                    && d.subject == PAT3_DEMO_ROUTE_ID
            }),
            "{feature_set}: expected MissingRouteInRuntime for {PAT3_DEMO_ROUTE_ID}, got {missing_err}"
        );

        let extra_err = catalog
            .verify_against_export(&baseline_export, &opts)
            .expect_err("export missing PAT-3 route present in runtime must fail closed");
        assert!(
            extra_err.disagreements.iter().any(|d| {
                d.kind == ExportDisagreementKind::ExtraRouteInRuntime
                    && d.subject == PAT3_DEMO_ROUTE_ID
            }),
            "{feature_set}: expected ExtraRouteInRuntime for {PAT3_DEMO_ROUTE_ID}, got {extra_err}"
        );
    }
}

#[test]
fn pat3_route_derived_memory_planning_works_from_structure_and_weight_plan_alone() {
    // Build the route with ZERO hand-authored MemoryProviderContract callbacks.
    let route = build_pat3_demo_z_image_route("mlx", true, true);
    assert!(route.bindings.memory.contract.is_none());

    // 1. All 12 MLX surface witnesses ({Bf16, Q4, Q8} x {Resident, Sequential} x {Eager, Deferred})
    //    derive automatically from RouteStructure + WeightPlanDeclaration and pass conformance.
    let surfaces = route
        .derive_memory_contract_surfaces()
        .expect("route-derived memory contract surfaces must build without weights");
    assert_eq!(surfaces.len(), 12);
    for surface in &surfaces {
        assert_eq!(surface.contract.provider_id, PAT3_DEMO_ROUTE_ID);
        assert_eq!(
            surface.contract.conformance_errors(),
            Vec::<String>::new(),
            "derived surface {} must pass static MemoryProviderContract conformance",
            surface.selector.id()
        );
    }

    let media = ProviderRegistryBuilder::new()
        .register_route(build_pat3_demo_z_image_route("mlx", true, true))
        .build();
    let catalog = RuntimeCatalog::try_new(
        "macos",
        "mlx",
        media,
        empty_text(),
        preparers_for(mlx_backend),
    )
    .expect("catalog validates");

    // 2. Registry-level weights-free and route-derived contract resolution respond dynamically
    //    to LoadSpec (Resident+Eager vs Sequential+Deferred) with zero provider contract code.
    let mut eager_resident = LoadSpec::new(WeightsSource::Dir("/pat3-weights-free".into()));
    eager_resident.quantize = Some(Quant::Q4);
    eager_resident.offload_policy = OffloadPolicy::Resident;
    eager_resident.load_shape = LoadShape::EagerMaterialization;

    let eager_contract = catalog
        .media()
        .weights_free_memory_contract(PAT3_DEMO_ROUTE_ID, &eager_resident)
        .expect("weights-free eager contract resolves")
        .expect("route declares structure.memory_contract");
    assert_eq!(eager_contract.conformance_errors(), Vec::<String>::new());
    assert_eq!(
        eager_contract
            .capability(MemoryStrategy::Resident)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    assert_eq!(
        eager_contract
            .capability(MemoryStrategy::StagedResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );
    assert_eq!(
        eager_contract
            .capability(MemoryStrategy::BoundedDecode)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    assert_eq!(
        eager_contract
            .capability(MemoryStrategy::BoundedAttention)
            .unwrap()
            .support,
        MemoryStrategySupport::Implemented
    );
    assert_eq!(
        eager_contract
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );

    let mut deferred_sequential = LoadSpec::new(WeightsSource::Dir("/pat3-weights-free".into()));
    deferred_sequential.quantize = Some(Quant::Q4);
    deferred_sequential.offload_policy = OffloadPolicy::Sequential;
    deferred_sequential.load_shape = LoadShape::DeferredMaterialization;

    let full_contract = catalog
        .media()
        .memory_contract_for_route(PAT3_DEMO_ROUTE_ID, &deferred_sequential)
        .expect("route-derived sequential+deferred contract resolves")
        .expect("route declares structure.memory_contract");
    assert_eq!(full_contract.conformance_errors(), Vec::<String>::new());
    for rung in [
        MemoryStrategy::Resident,
        MemoryStrategy::StagedResidency,
        MemoryStrategy::BoundedDecode,
        MemoryStrategy::BoundedAttention,
        MemoryStrategy::BoundedTransformerResidency,
    ] {
        assert_eq!(
            full_contract.capability(rung).unwrap().support,
            MemoryStrategySupport::Implemented,
            "Sequential + DeferredMaterialization must engage {rung:?} automatically"
        );
    }
    assert_eq!(
        full_contract
            .capability(MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters
            .decode_tile_edges,
        PAT3_DECODE_TILE_EDGES
    );
    assert_eq!(
        full_contract
            .capability(MemoryStrategy::BoundedAttention)
            .unwrap()
            .parameters
            .attention_chunk_sizes,
        PAT3_ATTENTION_CHUNK_SIZES
    );
    assert_eq!(
        full_contract
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .parameters
            .transformer_window_sizes,
        PAT3_WINDOW_SIZES
    );

    // 3. Direct coupling to WeightPlanDeclaration:
    //    - Setting `streamable: false` on the WeightPlan flips Rung 4 off structurally.
    //    - Requesting a quant not in `weight_plan.supported_quants` fails closed.
    let non_streamable_route = build_pat3_demo_z_image_route("mlx", true, false);
    let non_streamable_contract = non_streamable_route
        .weights_free_memory_contract(&deferred_sequential)
        .expect("non-streamable contract derives");
    assert_eq!(
        non_streamable_contract
            .capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing,
        "WeightPlanDeclaration streamable=false must disable Rung 4 automatically"
    );

    let mut unsupported_quant = deferred_sequential.clone();
    unsupported_quant.quantize = Some(Quant::Nvfp4);
    let quant_err = route
        .weights_free_memory_contract(&unsupported_quant)
        .expect_err("quant outside weight_plan.supported_quants must fail closed")
        .to_string();
    assert!(
        quant_err.contains("supported_quants"),
        "expected weight_plan supported_quants refusal, got: {quant_err}"
    );

    // 4. Dynamic equivalent-feature admission works automatically against the route-derived
    //    `MemoryProviderContract` with zero edits to admission or family code.
    let standard = FeatureRegistry::standard();
    let record = catalog
        .route_record(PAT3_DEMO_ROUTE_ID)
        .expect("registered PAT-3 route record");
    let route_struct = FeatureRouteStructure::from_route_record(record);
    let discovered = discover_equivalent_feature_measures(&standard, &route_struct);
    assert!(discovered
        .iter()
        .any(|m| m.feature_id == HeadChunkedAttentionFeature::ID));

    let shape = R3AttentionShape {
        batch: 1,
        heads: 30,
        q_len: 4096,
        k_len: 4096,
        head_dim: 128,
        element_bytes: 2,
    };
    let dense_attn = price_head_chunked_r3_attention(shape, None, AttnPolicy::dense(), None, 0)
        .expect("dense attention price");
    let chunked_attn =
        price_head_chunked_r3_attention(shape, Some(3), AttnPolicy::dense(), None, 0)
            .expect("head-chunked attention price");
    assert!(chunked_attn.retained_score_bytes < dense_attn.retained_score_bytes);

    let non_attn = 3_500_000_000u64;
    let baseline = non_attn + dense_attn.retained_workspace_bytes;
    let tight_budget = MemoryBudget {
        total_bytes: non_attn + chunked_attn.retained_workspace_bytes,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    let decision = select_equivalent_feature_admission(
        &standard,
        &route_struct,
        tight_budget,
        baseline,
        Some(&full_contract),
        |entry, _| {
            if entry.feature_id == HeadChunkedAttentionFeature::ID {
                Some((
                    non_attn + chunked_attn.retained_workspace_bytes,
                    "head_chunk_size=3".into(),
                ))
            } else {
                None
            }
        },
    )
    .expect("route-derived contract must admit head_chunked_attention");
    assert_eq!(
        decision.selected.expect("measure selected").feature_id,
        HeadChunkedAttentionFeature::ID
    );
    assert_eq!(decision.bridged_strategy, MemoryStrategy::BoundedAttention);

    // An oversized chunk (5 * 4096^2 > 64 Mi) is refused by the route-derived contract's
    // `attention_chunk_sizes`, while chunk size 3 (3 * 4096^2 <= 64 Mi) is admitted.
    let oversized_cand = price_head_chunked_r3_candidate(
        "pat3_head_chunk_5_oversized",
        non_attn,
        shape,
        5,
        AttnPolicy::dense(),
        None,
        0,
    )
    .expect("oversized R3 candidate prices");
    let fitting_budget = MemoryBudget {
        total_bytes: oversized_cand.incremental_peak_bytes,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    let oversized_candidates = [oversized_cand];
    assert!(
        select_equivalent_r3_admission(fitting_budget, None, &oversized_candidates).is_ok(),
        "oversized R3 candidate must fit fitting_budget when no route contract restricts chunk size"
    );
    let oversized_err =
        select_equivalent_r3_admission(fitting_budget, Some(&full_contract), &oversized_candidates)
            .expect_err(
                "route-derived R3 contract must refuse head chunk exceeding attention_chunk_sizes",
            );
    assert!(
        matches!(
            oversized_err,
            gen_core::memory_strategy::R3AdmissionRefusal::InvalidAttentionBudget { .. }
        ),
        "expected InvalidAttentionBudget from route-derived attention_chunk_sizes, got {oversized_err:?}"
    );

    let r3_cand = price_head_chunked_r3_candidate(
        "pat3_head_chunk_3",
        non_attn,
        shape,
        3,
        AttnPolicy::dense(),
        None,
        0,
    )
    .expect("R3 candidate prices");
    let r3_candidates = [r3_cand];
    let r3_admitted =
        select_equivalent_r3_admission(tight_budget, Some(&full_contract), &r3_candidates)
            .expect("route-derived R3 contract admits head-chunked candidate");
    assert_eq!(r3_admitted.id, "pat3_head_chunk_3");
    assert_eq!(r3_admitted.chunk_axis, AttnChunkAxis::Heads);

    // 5. Optional 1-line delegating MemoryRegistration (still zero hand-authored contract code)
    //    automatically populates `ProviderRegistry::memory_contract_surfaces()` and export flags.
    let mut wired_route = build_pat3_demo_z_image_route("mlx", true, true);
    wired_route.bindings = wired_route
        .bindings
        .with_memory_registration(MemoryRegistration {
            provider_id: PAT3_DEMO_ROUTE_ID,
            contract: pat3_route_derived_memory_contract_mlx,
            safety_check: default_registered_memory_strategy_safety_check,
        });
    let wired_catalog = RuntimeCatalog::try_new(
        "macos",
        "mlx",
        ProviderRegistryBuilder::new()
            .register_route(wired_route)
            .build(),
        empty_text(),
        preparers_for(mlx_backend),
    )
    .expect("wired catalog validates");
    assert_eq!(
        wired_catalog
            .media()
            .memory_contract_surfaces()
            .expect("registry surfaces")
            .len(),
        12
    );
    let wired_export = assemble_capabilities_export(
        &wired_catalog,
        &ExportAssemblyOptions::new(FEATURE_SET_MACOS_MLX),
    );
    let exported_mem = &wired_export.routes[PAT3_DEMO_ROUTE_ID].memory;
    assert!(exported_mem.has_memory_contract);
    assert!(exported_mem.has_memory_fixture);
}

#[test]
fn pat3_canonical_sga_capabilities_v2_route_json_contract() {
    let mut route = build_pat3_demo_z_image_route("mlx", true, true);
    route.bindings = route.bindings.with_memory_registration(MemoryRegistration {
        provider_id: PAT3_DEMO_ROUTE_ID,
        contract: pat3_route_derived_memory_contract_mlx,
        safety_check: default_registered_memory_strategy_safety_check,
    });
    let catalog = RuntimeCatalog::try_new(
        "macos",
        "mlx",
        ProviderRegistryBuilder::new().register_route(route).build(),
        empty_text(),
        preparers_for(mlx_backend),
    )
    .expect("catalog validates");

    let opts = ExportAssemblyOptions::new(FEATURE_SET_MACOS_MLX);
    let export = assemble_capabilities_export(&catalog, &opts);
    let canonical_doc = export
        .to_canonical_json_value()
        .expect("canonical sga.capabilities/2 JSON value");
    assert_eq!(
        canonical_doc["schema_version"],
        serde_json::json!(CAPABILITIES_EXPORT_SCHEMA_VERSION)
    );
    assert_eq!(canonical_doc["feature_set"], serde_json::json!("macos-mlx"));
    assert_eq!(canonical_doc["backend"], serde_json::json!("mlx"));
    assert_eq!(canonical_doc["platform"], serde_json::json!("macos"));

    let route_json = &canonical_doc["routes"][PAT3_DEMO_ROUTE_ID];
    assert_eq!(
        route_json["route_id"],
        serde_json::json!(PAT3_DEMO_ROUTE_ID)
    );
    assert_eq!(route_json["family"], serde_json::json!("z-image"));
    assert_eq!(route_json["backend"], serde_json::json!("mlx"));
    assert_eq!(route_json["modality"], serde_json::json!("image"));
    assert_eq!(route_json["mac_only"], serde_json::json!(true));
    assert_eq!(
        route_json["modes"],
        serde_json::json!(["text_to_image", "image_to_image"])
    );
    assert_eq!(
        route_json["denoiser"]["kind"],
        serde_json::json!("family_model")
    );
    assert_eq!(
        route_json["denoiser"]["name"],
        serde_json::json!("z_image_dit")
    );
    assert_eq!(route_json["defaults"]["steps"], serde_json::json!(8));
    assert_eq!(route_json["defaults"]["guidance"], serde_json::json!(1.0));
    assert_eq!(
        route_json["defaults"]["sampler"],
        serde_json::json!("euler")
    );
    assert_eq!(
        route_json["defaults"]["schedule"],
        serde_json::json!("normal")
    );
    assert_eq!(route_json["defaults"]["shift"], serde_json::json!(3.0));
    assert_eq!(
        route_json["defaults"]["dimensions"],
        serde_json::json!([1024, 1024])
    );
    assert_eq!(route_json["limits"]["min_size"], serde_json::json!(256));
    assert_eq!(route_json["limits"]["max_size"], serde_json::json!(2048));
    assert_eq!(
        route_json["limits"]["size_floor"],
        serde_json::json!({"kind": "range_checked_on_grid", "multiple": 16})
    );
    assert_eq!(
        route_json["limits"]["supported_steps"],
        serde_json::json!({"kind": "unconstrained"})
    );
    assert_eq!(
        route_json["conditioning"]["kinds"],
        serde_json::json!(["reference"])
    );
    assert_eq!(
        route_json["quant"]["supported_tiers"],
        serde_json::json!(["q4", "q8"])
    );
    assert_eq!(
        route_json["memory"]["has_memory_contract"],
        serde_json::json!(true)
    );
    assert_eq!(
        route_json["memory"]["has_render_plan"],
        serde_json::json!(true)
    );
    assert_eq!(
        route_json["weight_plan"]["source_kind"],
        serde_json::json!("snapshot_directory")
    );

    // Confirm the extracted canonical route JSON round-trips cleanly back into `ExportedRouteV2`
    // for downstream SceneWorks PAT-3 consumption.
    let pretty_route_json =
        serde_json::to_string_pretty(route_json).expect("pretty canonical route JSON");
    let reparsed_route: ExportedRouteV2 = serde_json::from_str(&pretty_route_json)
        .expect("canonical route JSON must deserialize into ExportedRouteV2");
    assert_eq!(reparsed_route, export.routes[PAT3_DEMO_ROUTE_ID]);
    println!("PAT-3 canonical sga.capabilities/2 route JSON ({PAT3_DEMO_ROUTE_ID}):\n{pretty_route_json}");
}
