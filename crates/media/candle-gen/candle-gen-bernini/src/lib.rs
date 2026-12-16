//! # candle-gen-bernini
//!
//! ByteDance **Bernini** renderer — the candle (Windows/CUDA + Linux/NVIDIA) sibling of the
//! `mlx-gen-bernini` renderer (sc-4706), part 1 of epic 6562 (the epic splits the Bernini provider into
//! renderer-first then planner; the code seam is that the crate registers the renderer engine now and
//! the full pipeline later).
//!
//! The Bernini renderer **is** Wan2.2-T2V-A14B, finetuned: a **dual-expert MoE** (two complete
//! `WanTransformer3DModel` checkpoints — a high-noise `transformer/` and a low-noise `transformer_2/`)
//! driven by a single flow-match scheduler that picks the high expert while the integer timestep is
//! `≥ switch_dit_boundary·1000` and the low expert below it. It reuses the [`candle_gen_wan`] foundation
//! wholesale — the z16 VAE ([`candle_gen_wan::vae16::WanVae16`]), the UMT5 text encoder
//! ([`candle_gen_wan::text_encoder::Umt5Encoder`]), the dual-expert
//! [`WanTransformer`](candle_gen_wan::transformer::WanTransformer) with its sc-10025 packed-detect Q4/Q8
//! load, the flow/UniPC scheduler ([`candle_gen_wan::scheduler`]), the 3-axis RoPE
//! ([`candle_gen_wan::rope::WanRope`]), and the noise/frames glue — with two Bernini deltas layered on:
//!
//!   1. **The Bernini knobs** ([`config::BerniniKnobs`], from the `bernini_renderer.json` sidecar): the
//!      expert-switch boundary (0.875) and the UniPC flow shift (3.0).
//!   2. **APG guidance** ([`guidance`]): the caption-only render defaults to `t2v_apg` — Adaptive
//!      Projected Guidance in x-space (the reference's `resolve_mode(None,false,false)`), with plain CFG
//!      (`t2v`) selectable via `video_mode="t2v"`. On the first low-noise step all omegas are scaled once
//!      by `OMEGA_SCALE`.
//!
//! ## Status / scope
//! **sc-10994 (renderer):** the **caption→pixel renderer** (t2v / t2v_apg), Q4/Q8 packed streaming load
//! of the two experts, and the candle turnkey tier [`convert`]er are implemented; `bernini_renderer`
//! is included in the explicit family catalog.
//!
//! **sc-10995 (planner slice):** the framework-independent planner seams are ported + CPU-golden
//! parity-tested against the same fixtures the MLX lane asserts (`tests/*_parity.rs`): the Qwen2.5-VL
//! text backbone ([`qwen2_5_vl::Qwen25VlText`] — MRoPE table + penultimate hidden state), the MRoPE
//! host-side input shaping ([`process`] — `generate_unified_inputs` / position ids / flex mask), the
//! [`connector::MlpConnector`] (`for_gen`/`for_vit`), the planner→renderer [`mar`] handoff
//! (`four_streams` / `post_process_input_embeds` / `mar_schedule`), and the ViT-conditioned
//! [`vit_guidance`] combine modes. Part 2 adds the remaining planner modules: the Qwen2.5-VL
//! [`candle_llm::Qwen25VisionModel`] tower (windowed/full attention + patch merger) + its [`vit_preprocess`] (smart_resize /
//! patch pack / nframes), the [`clip_diff`] flow-matching ViT diffusion head (AdaLN-zero + triple-CFG
//! `sample`), the MAR reveal loop ([`mar::sample_vit_embed`]), and the [`assembly`] + [`template`]
//! input glue. These are **library modules** — the remaining follow-up beyond this slice is the
//! packed-conditioning renderer forward (candle-gen-wan, sc-11004) and the full `bernini` generator
//! registration that assembles them end-to-end; nothing here fakes an end-to-end pipeline.
//!
//! `backend = "candle"`, `mac_only = false`.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod assembly;
pub mod bernini;
pub mod clip_diff;
mod components;
pub mod config;
pub mod connector;
pub mod convert;
pub mod forward;
pub mod guidance;
pub mod mar;
pub mod memory_strategy;
mod nn;
pub mod pipeline;
pub mod preprocess;
pub mod process;
pub mod qwen2_5_vl;
pub mod rng;
pub mod template;
#[cfg(test)]
mod testfix;
pub mod vit_guidance;
pub mod vit_preprocess;
pub mod weight_plan;

/// The single VAE implementation used by both Bernini generator ids.
pub type ProviderVae = candle_gen_wan::vae16::WanVae16;
/// Bernini's provider-facing geometry, derived from its concrete VAE assignment.
pub const VAE_TILING: candle_gen::gen_core::tiling::VaeTiling = ProviderVae::VAE_TILING;

/// Runtime latent geometry for either Bernini route, derived from the assigned VAE.
pub(crate) fn latent_dims(frames: u32, width: u32, height: u32) -> (usize, usize, usize) {
    let temporal_scale = VAE_TILING.temporal_scale as u32;
    let spatial_scale = VAE_TILING.spatial_scale as u32;
    let t_lat = if VAE_TILING.causal_temporal {
        (frames - 1) / temporal_scale + 1
    } else {
        frames.div_ceil(temporal_scale)
    };
    (
        t_lat as usize,
        (height / spatial_scale) as usize,
        (width / spatial_scale) as usize,
    )
}

/// Resolve Bernini VAE geometry by registered generator id.
pub fn vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    matches!(provider_id, pipeline::MODEL_ID | bernini::MODEL_ID).then_some(VAE_TILING)
}

/// Resolve Bernini's provider-owned conservative VAE decode working-set peak.
pub fn conservative_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<candle_gen::VideoDecodeMemoryProfile> {
    vae_tiling(provider_id)?;
    candle_gen::VideoDecodeMemoryProfile::new(
        candle_gen_wan::conservative_video_decode_peak_bytes_for_vae(
            VAE_TILING, width, height, frames,
        )?,
        0,
    )
}

pub use assembly::{concat_with_zero_init, format_mllm_inputs_embeds, pad_and_truncate};
pub use bernini::{denoise_bernini_wvitcfg, BVitExpert, Bernini};
pub use candle_llm::models::qwen25_vision::{
    split_vit_features, Qwen25VisionConfig as VisionConfig, Qwen25VisionModel as VisionTower,
};
pub use clip_diff::{DiffLossFm, FlowMatchScheduler};
pub use config::{
    check_mode_conditioning, resolve_mode, validate_bernini_geometry, BerniniKnobs, Defaults, Mode,
};
pub use connector::MlpConnector;
pub use convert::{build_bernini_candle_tier, route_bernini_expert_key, route_bernini_planner_key};
pub use forward::{
    guided_velocity, num_momentum_buffers, num_vit_momentum_buffers, vit_one_step, Combos,
    GuidanceParams, PackedForward, VitGuidanceParams, VitMode, VitStreams,
};
pub use guidance::{apg_delta, normalized_guidance, normalized_guidance_chain, MomentumBuffer};
pub use mar::{
    feat_to_renderer, four_streams, mar_schedule, post_process_input_embeds, sample_vit_embed,
    FourStreams, RendererFeat, SampledStreams, StreamState, VitCfg,
};
pub use pipeline::{descriptor, load, MODEL_ID};
pub use preprocess::{encode_image, encode_videoclip};
pub use process::{
    build_attention_mask_4d, generate_unified_inputs, mrope_position_ids, MRopeConfig,
};
pub use qwen2_5_vl::{Qwen25VlText, QwenVlTextConfig};
pub use template::{BerniniTemplate, TemplateOutput};
pub use vit_guidance::{rv2v_chain, vae_txt_vit};
pub use vit_preprocess::{
    pack_patches, preprocess_image, smart_resize, smart_video_nframes, IMAGE_MEAN, IMAGE_STD,
};

/// Add all Candle Bernini providers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    // Exactly one of this (memory bindings gated on `cfg(any(feature = "cuda", test))`) and
    // `register_memory_contract_surfaces` runs in the catalog build (LTX has the same shape): the
    // catalog calls this one always and the surfaces one only on `cfg(not(cuda))`.
    registry
        .register_route(pipeline::route_renderer())
        .register_route(bernini::route_full())
}

/// Resolve the primary typed `RouteRecord` for a Candle Bernini provider id.
pub(crate) fn route_for_id(
    provider_id: &str,
) -> candle_gen::gen_core::Result<candle_gen::gen_core::RouteRecord> {
    if provider_id == pipeline::MODEL_ID {
        Ok(pipeline::route_renderer())
    } else if provider_id == bernini::MODEL_ID {
        Ok(bernini::route_full())
    } else {
        Err(candle_gen::gen_core::Error::Unsupported(format!(
            "unknown Bernini provider {provider_id}"
        )))
    }
}

/// Register Bernini's memory-strategy and lifecycle-behavior callbacks on an explicit catalog.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    // The non-CUDA catalog still needs the provider-owned registration and lifecycle-behavior
    // callbacks; the callbacks fail closed until terminal CUDA evidence exists.
    memory_strategy::register_memory_strategy(registry)
}

/// Build the complete explicit Candle Bernini provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 2);
        assert!(
            registry.route_conformance_errors().is_empty(),
            "route conformance errors: {:?}",
            registry.route_conformance_errors()
        );
        assert!(
            registry.descriptor_conformance_errors().is_empty(),
            "descriptor conformance errors: {:?}",
            registry.descriptor_conformance_errors()
        );
    }
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(explicit, ["bernini_renderer", "bernini"]);
    }

    /// The lifecycle behaviors must reach the *catalog-only* (non-CUDA) registry, as SenseNova and
    /// LTX already do. Gated behind `cfg(cuda)` they left non-CUDA catalog conformance walking the
    /// Bernini surface with no lifecycle fixtures at all.
    #[test]
    fn catalog_only_surface_registers_both_lifecycle_executions() {
        let mut renderer = super::pipeline::route_renderer();
        renderer.bindings.memory = Default::default();
        let mut full = super::bernini::route_full();
        full.bindings.memory = Default::default();
        let catalog_only = super::register_memory_contract_surfaces(
            candle_gen::gen_core::ProviderRegistryBuilder::new()
                .register_route(renderer)
                .register_route(full),
        )
        .build()
        .unwrap();
        for registry in [catalog_only, super::provider_registry().unwrap()] {
            let mut executions: Vec<&str> = registry
                .memory_execution_registrations()
                .map(|registration| registration.provider_id)
                .collect();
            executions.sort_unstable();
            assert_eq!(executions, ["bernini", "bernini_renderer"]);
        }
    }

    #[test]
    fn provider_ids_are_bound_to_the_causal_wan_z16_geometry() {
        assert_eq!(super::VAE_TILING, super::ProviderVae::VAE_TILING);
        assert_eq!(super::VAE_TILING.full_res_channels, 96);
        assert_eq!(super::latent_dims(9, 80, 64), (3, 8, 10));
        for id in [super::pipeline::MODEL_ID, super::bernini::MODEL_ID] {
            let mapped = super::vae_tiling(id).unwrap();
            assert!(mapped.causal_temporal);
            assert_eq!(mapped, super::VAE_TILING);
            assert_eq!(
                super::conservative_video_decode_memory_profile(id, 64, 64, 9).map(|profile| (
                    profile.working_set_bytes(),
                    profile.resident_decoder_bytes_included(),
                )),
                Some((265_830_400, 0))
            );
        }
        assert_eq!(super::vae_tiling("not_bernini"), None);
    }
}

/// SW-7522 / SW-7521: both Bernini routes (the `bernini_renderer` videos and stills, and the full
/// `bernini` pipeline, which also serves Bernini Image as `frames == 1`) declare Normalized Attention
/// Guidance (NAG) through the one shared declaration
/// [`gen_core_family::wan_nag::bernini_nag_capability`]. The caption reaches the Wan2.2-A14B DiT only
/// through each block's text cross-attention, where NAG guides the packed target rows
/// ([`forward::PackedForward::velocity_nag`] over `WanTransformer::forward_packed_nag`); the packed
/// reference images, video clips and edit sources stay unguided and visible to both branches.
///
/// While NAG is active (request `guidance == 1.0`, the shared cfg-off law) every renderer mode and
/// every full-Bernini ViT mode collapses to its fully conditioned pass, with no unconditional pass
/// and no APG momentum. The negative context of each route:
///
/// * renderer: the UMT5 encoding of the NAG negative caption (the CFG negative caption is not
///   encoded);
/// * full `bernini`: the collapsed pass reads only the `wtxt_wvit` stream, whose negative is
///   `concat_with_zero_init(UMT5(nag negative), planner_context(nag stream))`: one more planner stream
///   with the NAG negative caption, the same source images and clips and the same finished MAR plan,
///   through the same backbone/connector derivation as `wtxt_wvit`. Its planner ViT context rows are
///   therefore the input-ViT and planned gen-ViT rows read under the negative caption. The
///   `wtxt_wovit`, `wotxt_wvit` and `wotxt_wovit` streams and the uncond handoff forward are not
///   computed. The planner itself is outside the NAG/CFG law (see
///   [`gen_core_family::wan_nag::bernini_nag_capability`]): its own MAR ViT guidance (its fixed
///   text/image CFG over the request negative prompt) is unchanged.
///
/// `phi` 0 or `alpha` 0 is the exact bypass: no extra planner stream, no NAG encode, the unchanged
/// multi-pass guidance. NAG with CFG on (any other `guidance`, including the route default) or with
/// PAG is refused typed by the shared policy before any weight access.
#[cfg(test)]
mod nag_tests {
    use candle_gen::gen_core::{
        self, FeatureParams, FeatureSpec, GenerationRequest, LoadSpec, NagConfig, NagFeature,
        PagConfig, WeightsSource,
    };
    use gen_core_family::bernini_plan::{
        build_bernini_render_plan, BerniniBackendKind, BerniniEntrypoint,
    };
    use gen_core_family::wan_nag;

    fn with_nag(request: &GenerationRequest, phi: f32, alpha: f32) -> GenerationRequest {
        GenerationRequest {
            features: FeatureParams {
                nag: Some(NagConfig {
                    negative_prompt: "blurry, distorted, watermark".into(),
                    phi,
                    tau: 2.5,
                    alpha,
                }),
                ..Default::default()
            },
            ..request.clone()
        }
    }

    /// The exported capability decides for every consumer (API, worker, feature planner): both routes
    /// advertise the shared Bernini declaration, its default is the route default guidance, and the
    /// `nag` feature is applicable.
    #[test]
    fn routes_declare_the_shared_bernini_nag_capability() {
        let registry = super::provider_registry().unwrap();
        let mut ids = Vec::new();
        for route in registry.route_records() {
            let id = route.route_id;
            let descriptor = route.compute_descriptor();
            assert_eq!(
                descriptor.capabilities.nag,
                Some(wan_nag::bernini_nag_capability()),
                "{id}"
            );
            assert_eq!(
                route.defaults.guidance,
                Some(wan_nag::BERNINI_DEFAULT_GUIDANCE),
                "{id}: the declared default is the route default"
            );
            let structure = registry.feature_route_structure(id).unwrap();
            assert!(structure.supports_nag, "{id}");
            let applicability = NagFeature.applicability(&structure);
            assert!(
                applicability.applicable,
                "{id}: {:?}",
                applicability.reasons
            );
            ids.push(id);
        }
        assert_eq!(ids, [super::pipeline::MODEL_ID, super::bernini::MODEL_ID]);
    }

    /// Pinned through the registered `Generator::validate`, the first thing `generate` runs, on both
    /// ids and on a still (Bernini Image on the full id) and a video request each: NAG with CFG off
    /// validates and plans, NAG with CFG on or PAG is refused typed, `phi`/`alpha` 0 plans exactly
    /// like no NAG, and the receipt reports the planned denoise steps. Both ids load lazily, so no
    /// weights are read.
    #[test]
    fn generator_validate_accepts_nag_with_cfg_off_and_refuses_cfg_and_pag() {
        let registry = super::provider_registry().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let still = GenerationRequest {
            prompt: "a red panda in dappled sunlight".into(),
            width: 512,
            height: 512,
            frames: Some(1),
            steps: Some(10),
            sampler: Some("uni_pc".into()),
            ..Default::default()
        };
        let video = GenerationRequest {
            prompt: "ripples on a pond".into(),
            frames: Some(9),
            fps: Some(16),
            ..still.clone()
        };
        let image = GenerationRequest {
            video_mode: Some("t2i".into()),
            ..still.clone()
        };
        let cases = [
            (
                super::pipeline::MODEL_ID,
                BerniniEntrypoint::Renderer,
                still,
            ),
            (
                super::pipeline::MODEL_ID,
                BerniniEntrypoint::Renderer,
                video.clone(),
            ),
            (super::bernini::MODEL_ID, BerniniEntrypoint::Full, image),
            (super::bernini::MODEL_ID, BerniniEntrypoint::Full, video),
        ];
        for (id, entrypoint, request) in cases {
            let g = registry.load(id, &spec).expect("lazy load");
            g.validate(&request)
                .unwrap_or_else(|error| panic!("{id}: the base request must validate: {error}"));
            let plan = |request: &GenerationRequest| {
                build_bernini_render_plan(
                    g.descriptor(),
                    entrypoint,
                    BerniniBackendKind::Candle,
                    crate::config::BerniniKnobs::default().to_plan_knobs(),
                    request,
                )
            };
            // NAG with CFG off: validated and planned; the receipt counts the denoise steps.
            let active = GenerationRequest {
                guidance: Some(1.0),
                ..with_nag(&request, 4.0, 0.25)
            };
            g.validate(&active)
                .unwrap_or_else(|error| panic!("{id}: NAG with CFG off: {error}"));
            let active_plan = plan(&active).unwrap();
            let report = wan_nag::bernini_nag_report(g.descriptor(), &active, active_plan.steps)
                .unwrap()
                .expect("an active NAG request reports NAG");
            assert_eq!(report.active_steps, 10, "{id}");
            // NAG with CFG on (explicit or the route default) or PAG: refused typed.
            let pag = GenerationRequest {
                features: FeatureParams {
                    pag: Some(PagConfig {
                        scale: 1.5,
                        ..Default::default()
                    }),
                    ..active.features.clone()
                },
                ..active.clone()
            };
            for (label, refused) in [
                (
                    "route default",
                    GenerationRequest {
                        guidance: None,
                        ..active.clone()
                    },
                ),
                (
                    "cfg on",
                    GenerationRequest {
                        guidance: Some(4.0),
                        ..active.clone()
                    },
                ),
                ("pag", pag),
            ] {
                let error = g
                    .validate(&refused)
                    .expect_err("NAG with multi-pass guidance must be refused");
                // The shared policy's own refusal, verbatim (an invalid-request error naming NAG).
                let policy = g
                    .descriptor()
                    .capabilities
                    .resolve_nag(&refused)
                    .expect_err("the shared policy refuses it");
                assert_eq!(error.to_string(), policy.to_string(), "{id}/{label}");
                assert!(error.to_string().contains("NAG"), "{id}/{label}: {error}");
                assert!(plan(&refused).is_err(), "{id}/{label}");
            }
            // `phi` 0 or `alpha` 0 is the exact bypass: the request plans exactly like one without
            // NAG and reports none.
            for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
                let bypass = with_nag(&request, phi, alpha);
                g.validate(&bypass)
                    .unwrap_or_else(|error| panic!("{id}: phi {phi} alpha {alpha}: {error}"));
                assert_eq!(plan(&bypass).unwrap(), plan(&request).unwrap(), "{id}");
                assert!(
                    wan_nag::bernini_nag_report(g.descriptor(), &bypass, 10)
                        .unwrap()
                        .is_none(),
                    "{id}"
                );
            }
        }
    }

    /// The full route refuses a planner whose context would outgrow the priced NAG workspace.
    #[test]
    fn full_route_refuses_nag_beyond_the_priced_text_context() {
        crate::bernini::refuse_nag_beyond_priced_context(512).unwrap();
        let error = crate::bernini::refuse_nag_beyond_priced_context(513).unwrap_err();
        assert!(
            matches!(
                gen_core::Error::from(error),
                gen_core::Error::Unsupported(_)
            ),
            "typed Unsupported"
        );
    }

    /// The full route reads the planner's `max_sequence_length` from its sidecar at validation, so
    /// NAG on a planner context longer than the priced one is refused typed before any weight is
    /// read; without NAG the same snapshot validates.
    #[test]
    fn full_route_validate_refuses_nag_beyond_the_priced_text_context() {
        let registry = super::provider_registry().unwrap();
        let request = with_nag(
            &GenerationRequest {
                prompt: "a red panda".into(),
                width: 512,
                height: 512,
                frames: Some(1),
                steps: Some(10),
                sampler: Some("uni_pc".into()),
                video_mode: Some("t2i".into()),
                guidance: Some(1.0),
                ..Default::default()
            },
            4.0,
            0.25,
        );
        for (max_sequence_length, refused) in [(512, false), (513, true)] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join(crate::convert::PLANNER_SIDECAR_FILE),
                format!(r#"{{"max_sequence_length": {max_sequence_length}}}"#),
            )
            .unwrap();
            let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
            let g = registry.load(super::bernini::MODEL_ID, &spec).unwrap();
            let without_nag = GenerationRequest {
                features: FeatureParams::default(),
                ..request.clone()
            };
            g.validate(&without_nag).unwrap();
            match g.validate(&request) {
                Ok(()) => assert!(!refused, "{max_sequence_length}"),
                Err(error) => {
                    assert!(refused, "{max_sequence_length}: {error}");
                    assert!(
                        matches!(error, gen_core::Error::Unsupported(_)),
                        "typed Unsupported: {error}"
                    );
                }
            }
        }
    }
}
