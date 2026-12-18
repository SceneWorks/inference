//! The `minimax_h3` model route and descriptor.

use mlx_gen::gen_core::{
    AdapterInstallPolicy, AdapterSurface, ConditioningSurface, FamilyDriverSpec,
    LatentCodecDeclaration, ModelBinding, OutputSurface, Pass0ConditioningRequirement,
    PreviewSupport, ProductLimits, ResidencyPhaseKind, ResidencyPhaseNode, ResidencySurface,
    RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SamplingSurface,
    SeedAndBatchSemantics, SeedScheme, SizeFloor, TextEncoderDeclaration, TextEncoderSurface,
    WeightPlanDeclaration, WeightSourceKind,
};

use super::*;

/// Primary typed route declaration for MiniMax-H3 AudioVideo (`REG-1`, `AP5`).
pub fn route() -> RouteRecord {
    RouteRecord {
        route_id: MODEL_ID,
        family: "minimax_h3",
        backend: "mlx",
        modality: Modality::Video,
        mac_only: true,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![TextEncoderDeclaration::new("qwen3_vl_32b", None)],
                encoder_contract: None,
                max_prompt_tokens: None,
                supports_caption_overflow_policy: false,
                supports_prompt_enhancement: false,
                ..Default::default()
            },
            conditioning: ConditioningSurface {
                kinds: vec![
                    ConditioningKind::Keyframe,
                    ConditioningKind::Reference,
                    ConditioningKind::ReferenceVideo,
                    ConditioningKind::ReferenceAudio,
                    // SW-6056: stored RefMod latents, latent-only reference rows.
                    ConditioningKind::RefModLatent,
                    // SW-6060: guide clips anchored in the generated timeline (clip continuation).
                    ConditioningKind::GuideClip,
                ],
                control_kinds: None,
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec![],
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: vec![],
                schedulers: vec![],
                guidance_methods: vec![],
                supports_guidance: false,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            // SW-7522: Normalized Attention Guidance over the generated video rows, the one H3
            // layout path ([`gen_core_h3::h3_image_nag::video_negative_rows`]).
            denoiser: ModelBinding::family_driver(
                FamilyDriverSpec::new(crate::drivers::h3_driver_support(MODEL_ID))
                    .with_nag(gen_core_h3::h3_image_nag::minimax_h3_video_nag_capability()),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("minimax_h3_video_vae"),
                output_latent_space: None,
                pixel_stride: Some(SPATIAL_STRIDE),
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&mlx_gen::codecs::H3_VIDEO_TILING_LAW),
                normalization: Some(mlx_gen::codecs::H3_LEARNED_NORMALIZATION),
            },
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
                .with_routing(mlx_gen::gen_core::CanonicalAdapterRouting::new(
                    "minimax-h3-mlx",
                    // The adapter target is the DiT component; the partition literal stays a
                    // named constant (`ref2va_checkpoint::every_dit_load_site_is_driven_by_the_task`).
                    super::DIT_COMPONENT,
                    mlx_gen::gen_core::adapter_routing::families::minimax_h3_alias_table(),
                    true,
                )),
            residency: ResidencySurface {
                lifetime_graph: vec![
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl_32b"],
                        true,
                    ),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, ["minimax_h3_dit"], true),
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::Decode,
                        ["minimax_h3_video_vae", "minimax_h3_audio_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: false,
                unconditionally_engages_staged_residency: true,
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
                plan: Some(crate::weight_plan::minimax_h3_weight_plan()),
                ..Default::default()
            },
            output: OutputSurface {
                preview: PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            supported_family_extensions: vec![
                mlx_gen::gen_core::FamilyExtensionKind::H3Veda,
                mlx_gen::gen_core::FamilyExtensionKind::H3Reference,
                mlx_gen::gen_core::FamilyExtensionKind::H3RefMods,
                mlx_gen::gen_core::FamilyExtensionKind::H3Continuity,
            ],
            memory_contract: Some(crate::memory_strategy::video_memory_contract_spec()),
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: SPATIAL_STRIDE,
            max_size: MAX_CANVAS_EDGE,
            size_floor: SizeFloor::RangeChecked,
            supported_steps: StepSupport::Range {
                min: 1,
                max: MAX_STEPS,
            },
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(DEFAULT_STEPS),
            guidance: None,
            sampler: None,
            schedule: None,
            shift: Some(VIDEO_SIGMA_SHIFT),
            strength: None,
            dimensions: Some((1280, 704)),
            ..Default::default()
        },
        bindings: RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_memory_registration(crate::memory_strategy::MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
            .with_memory_execution_registration(crate::memory_strategy::MEMORY_EXECUTION),
    }
}

/// The identity, modality and capability surface, computed from `route`.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}
