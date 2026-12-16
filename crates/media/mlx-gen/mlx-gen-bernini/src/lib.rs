//! ByteDance **Bernini renderer** — native MLX provider (epic 4699, sc-4706).
//!
//! The Bernini renderer is **Wan2.2-T2V-A14B verbatim** (dual-expert MoE, z16 `AutoencoderKLWan`,
//! UMT5-XXL, UniPC flow scheduler) with three Bernini-specific deltas layered on top:
//!
//!   1. **source-id rotary** ([`rope`]) — each conditioning source (and the noisy target) is
//!      patch-embedded with a per-source constant rotary phase composed onto the standard 3-axis Wan
//!      RoPE, so the model can tell sources apart.
//!   2. **token-axis packed conditioning** — VAE-encoded source media are patch-embedded and
//!      concatenated with the noisy target on the token axis; at inference (batch 1) the reference's
//!      varlen attention is a single `cu_seqlens` segment, i.e. plain full self-attention over the
//!      packed sequence (so [`mlx_gen_wan::WanTransformer::forward_packed`] suffices). Only the target
//!      tokens are kept from the prediction.
//!   3. **APG guidance** — the 7 renderer guidance modes (`t2v`, `t2v_apg`, `v2v`, `v2v_chain`,
//!      `v2v_apg`, `r2v_apg`, `rv2v`) with the adaptive-projected-guidance families and the
//!      one-time omega rescale on the low-noise expert switch.
//!
//! The renderer reuses the [`mlx_gen_wan`] foundation directly; the converter
//! ([`mlx_gen_wan::convert::assemble_bernini_renderer_snapshot`], sc-4705) emits a `wan2_2_t2v_14b`
//! snapshot plus a `bernini_renderer.json` knob sidecar that this crate consumes.

pub mod assembly;
pub mod bernini;
pub mod clip_diff;
pub mod config;
pub mod connector;
pub mod convert;
pub mod forward;
pub mod guidance;
pub mod mar;
pub mod memory_strategy;
pub mod pipeline;
pub mod preprocess;
pub mod process;
pub mod qwen2_5_vl;
pub mod rope;
pub mod template;
pub mod vae_features;
pub mod vae_preprocess;
pub mod vit_guidance;
pub mod vit_preprocess;
pub mod weight_plan;

/// The single VAE implementation used by both Bernini generator ids.
pub type ProviderVae = mlx_gen_wan::WanVae;
/// Bernini's provider-facing geometry, derived from its concrete VAE assignment.
pub const VAE_TILING: mlx_gen::tiling::VaeTiling = ProviderVae::VAE_TILING;

/// `(temporal, spatial, spatial)` stride used by Bernini's runtime latent construction.
pub(crate) const PROVIDER_VAE_STRIDE: (usize, usize, usize) = (
    VAE_TILING.temporal_scale as usize,
    VAE_TILING.spatial_scale as usize,
    VAE_TILING.spatial_scale as usize,
);

/// Resolve the runtime decode dimensions from a Bernini latent through its assigned VAE geometry.
pub(crate) fn decoded_output_geometry(
    latent_frames: i32,
    latent_height: i32,
    latent_width: i32,
) -> mlx_gen::Result<(i32, i32, i32)> {
    if latent_frames <= 0 || latent_height <= 0 || latent_width <= 0 {
        return Err(mlx_gen::Error::Msg(format!(
            "bernini: invalid latent decode geometry {latent_width}x{latent_height}x{latent_frames}"
        )));
    }
    let out_frames = if VAE_TILING.causal_temporal {
        latent_frames
            .checked_sub(1)
            .and_then(|frames| frames.checked_mul(VAE_TILING.temporal_scale))
            .and_then(|frames| frames.checked_add(1))
    } else {
        latent_frames.checked_mul(VAE_TILING.temporal_scale)
    };
    let out_height = latent_height.checked_mul(VAE_TILING.spatial_scale);
    let out_width = latent_width.checked_mul(VAE_TILING.spatial_scale);
    match (out_frames, out_height, out_width) {
        (Some(frames), Some(height), Some(width)) => Ok((frames, height, width)),
        _ => Err(mlx_gen::Error::Msg(
            "bernini: VAE output geometry overflows i32".into(),
        )),
    }
}

/// Resolve Bernini VAE geometry by registered generator id.
pub fn vae_tiling(provider_id: &str) -> Option<mlx_gen::tiling::VaeTiling> {
    matches!(provider_id, pipeline::MODEL_ID | bernini::MODEL_ID).then_some(VAE_TILING)
}

/// Resolve Bernini's provider-owned conservative VAE decode working-set peak.
///
/// Bernini deliberately retains its established `TilingConfig::auto` / explicit rung-2 selection;
/// this value is therefore not its selected-plan estimate. It is the calibrated Wan-z16
/// **single-pass upper bound**: every valid Bernini tile is capped at the full output on each axis and
/// the shared accumulator-plus-tile cost is monotone. See the typed upper-bound regression below.
pub fn conservative_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<mlx_gen::VideoDecodeMemoryProfile> {
    vae_tiling(provider_id)?;
    mlx_gen_wan::conservative_video_decode_memory_profile_for_vae(VAE_TILING, width, height, frames)
}

/// The provider-owned conservative VAE **encode** working set (sc-20686, epic E8), or `None` when
/// the request encodes nothing. Bernini: each reference still, and each source clip (at most the output length), encoded one at a time. The encode and decode phases never overlap.
pub fn conservative_video_encode_memory_profile(
    provider_id: &str,
    mode: &str,
    width: u32,
    height: u32,
    frames: u32,
    reference_count: u32,
) -> Option<mlx_gen::VideoDecodeMemoryProfile> {
    vae_tiling(provider_id)?;
    let encode_frames = mlx_gen_wan::conditioning_encode_frames(mode, frames, reference_count)?;
    mlx_gen_wan::conservative_video_encode_memory_profile_for_vae(
        VAE_TILING,
        width,
        height,
        encode_frames,
    )
}

/// Add all MLX Bernini providers to an explicit media registry builder.
pub fn register_providers(
    registry: mlx_gen::gen_core::ProviderRegistryBuilder,
) -> mlx_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(pipeline::route_renderer())
        .register_route(bernini::route_full())
}

/// Build the complete explicit MLX Bernini provider catalog.
pub fn provider_registry() -> mlx_gen::gen_core::Result<mlx_gen::gen_core::ProviderRegistry> {
    register_providers(mlx_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

/// Resolve the full Bernini video's load-exact packed tier. The renderer-only sibling is not a
/// public video route and returns `None` rather than lending its partial artifact surface.
pub fn resolved_video_memory_numeric_tier(
    provider_id: &str,
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryNumericTier>> {
    if provider_id != bernini::MODEL_ID {
        return Ok(None);
    }
    memory_strategy::resolved_numeric_tier(spec).map(Some)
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
        assert_eq!(registry.route_conformance_errors(), Vec::<String>::new());
    }

    #[test]
    fn provider_ids_are_bound_to_the_wan_z16_geometry() {
        assert_eq!(super::VAE_TILING, super::ProviderVae::VAE_TILING);
        let geometry = super::decoded_output_geometry(3, 8, 10).unwrap();
        let (frames, height, width) = geometry;
        let reported_profile = super::conservative_video_decode_memory_profile(
            super::pipeline::MODEL_ID,
            width as u32,
            height as u32,
            frames as u32,
        );
        assert_eq!(
            (
                super::VAE_TILING.full_res_channels,
                super::PROVIDER_VAE_STRIDE,
                geometry,
                reported_profile.map(|profile| profile.working_set_bytes())
            ),
            (96, (4, 8, 8), (12, 64, 80), Some(403_292_160))
        );
        for id in [super::pipeline::MODEL_ID, super::bernini::MODEL_ID] {
            let mapped = super::vae_tiling(id).unwrap();
            assert!(!mapped.causal_temporal);
            assert_eq!(mapped, super::VAE_TILING);
            assert_eq!(
                super::conservative_video_decode_memory_profile(
                    id,
                    width as u32,
                    height as u32,
                    frames as u32,
                ),
                mlx_gen::VideoDecodeMemoryProfile::new(403_292_160, 0)
            );
        }
        assert_eq!(super::vae_tiling("not_bernini"), None);
    }

    #[test]
    fn single_pass_peak_bounds_every_bernini_auto_and_explicit_decode_plan() {
        use mlx_gen::tiling::TilingConfig;

        for (width, height, frames) in [
            (512, 512, 12),
            (768, 512, 84),
            (1280, 720, 124),
            (1536, 1024, 204),
        ] {
            let upper = super::conservative_video_decode_memory_profile(
                super::pipeline::MODEL_ID,
                width,
                height,
                frames,
            )
            .unwrap()
            .working_set_bytes();
            let auto = TilingConfig::auto(height as i32, width as i32, frames as i32);
            let auto_peak = mlx_gen_wan::pipeline::video_decode_peak_bytes_for_vae_and_tiling(
                super::VAE_TILING,
                width,
                height,
                frames,
                auto.as_ref(),
            )
            .unwrap();
            assert!(auto_peak <= upper, "auto {width}x{height}x{frames}");

            for &edge in crate::memory_strategy::DECODE_TILE_EDGES {
                let explicit = TilingConfig::spatial_only(
                    edge as i32,
                    crate::memory_strategy::DECODE_OVERLAP as i32,
                );
                let explicit_peak =
                    mlx_gen_wan::pipeline::video_decode_peak_bytes_for_vae_and_tiling(
                        super::VAE_TILING,
                        width,
                        height,
                        frames,
                        Some(&explicit),
                    )
                    .unwrap();
                assert!(
                    explicit_peak <= upper,
                    "explicit {edge} for {width}x{height}x{frames}"
                );
            }
        }
    }

    fn write_dense_tier_header(path: &std::path::Path) {
        let tensors = serde_json::json!({
            "block.weight": {
                "dtype": "BF16",
                "shape": [2, 64],
                "data_offsets": [0, 256]
            }
        });
        let mut header = serde_json::to_vec(&tensors).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.resize(file.len() + 256, 0);
        std::fs::write(path, file).unwrap();
    }

    /// A weights-free snapshot dir carrying the dense tier manifests/headers the full provider
    /// safety boundary resolves. `num_layers` is an explicit override so a test can load a trunk
    /// shape the ladder does NOT declare, which is what the depth guard exists for.
    fn snapshot_dir(num_layers: Option<usize>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let mut config = serde_json::json!({
            "model_type": "t2v",
            "dim": 5120,
            "dual_model": true,
            "quantization": null,
        });
        if let Some(num_layers) = num_layers {
            config["num_layers"] = serde_json::json!(num_layers);
        }
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        std::fs::write(
            dir.path().join("qwen2_5_vl_config.json"),
            serde_json::json!({ "quantization": null }).to_string(),
        )
        .unwrap();
        for name in [
            "high_noise_model.safetensors",
            "low_noise_model.safetensors",
            "qwen2_5_vl.safetensors",
        ] {
            write_dense_tier_header(&dir.path().join(name));
        }
        dir
    }

    fn deferred_spec(root: &std::path::Path) -> mlx_gen::LoadSpec {
        mlx_gen::LoadSpec::new(mlx_gen::WeightsSource::Dir(root.to_path_buf()))
            .with_quant(mlx_gen::Quant::Q4)
            .with_offload_policy(mlx_gen::OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
    }

    type LoadFn = fn(&mlx_gen::LoadSpec) -> mlx_gen::Result<Box<dyn mlx_gen::Generator>>;

    /// Both registered Bernini loaders, audited independently rather than one inheriting the other.
    fn loaders() -> [(&'static str, LoadFn); 2] {
        [
            (
                crate::memory_strategy::RENDERER_ID,
                crate::pipeline::load as LoadFn,
            ),
            (
                crate::memory_strategy::FULL_ID,
                crate::bernini::load as LoadFn,
            ),
        ]
    }

    /// **SC-18609 — declaration is not reachability.**
    ///
    /// `memory_strategy.rs` has declared the full five-rung ladder since sc-15528, but both loaders
    /// used `mlx_gen::impl_generator!`, which emits only `descriptor`/`validate`/`generate`. The
    /// loaded generators therefore inherited the `Generator` memory defaults — contract `None`, a
    /// safety check rejecting every optimized strategy, and `prepare_memory_execution` returning
    /// `Ok(None)` — so the production route reached NONE of the declared rungs while registry
    /// conformance walked a contract nothing loaded could serve.
    ///
    /// This walks the whole chain a real request takes and stops only where weights would be needed:
    /// loaded contract → provider safety → request scope → `configure_request` → the very resolver
    /// `generate_impl` calls to build its `BlockPlan`. A test that asserted only "the contract is
    /// `Some`" would pass on a generator that still refused every window.
    #[test]
    fn loaded_generators_reach_every_declared_optimized_rung() {
        use mlx_gen::gen_core::{
            MemoryOptimizationAuthority, MemoryRunOutcome, MemorySafetyDecision, MemoryStrategy,
        };

        let snapshot = snapshot_dir(None);
        let spec = deferred_spec(snapshot.path());
        let fixture_contract = |provider_id: &str| {
            crate::memory_strategy::weights_free_memory_strategy_contract(provider_id, &spec)
        };

        for (provider_id, load) in loaders() {
            let model = load(&spec).unwrap_or_else(|error| panic!("{provider_id}: {error}"));
            let contract = model.memory_strategy_contract().unwrap_or_else(|| {
                panic!("{provider_id}: a loaded generator must publish its declared contract")
            });
            assert_eq!(contract.provider_id, provider_id);

            let declaration = fixture_contract(provider_id).unwrap();
            for strategy in [
                MemoryStrategy::BoundedDecode,
                MemoryStrategy::BoundedAttention,
                MemoryStrategy::BoundedTransformerResidency,
            ] {
                let fixture =
                    crate::memory_strategy::registered_valid_fixture(&spec, &declaration, strategy)
                        .unwrap()
                        .remove(0);
                let mut context = fixture.context;
                // An optimized selection rides explicit estimate authority: publishing a key is
                // not the same as having a record behind it, and no Bernini cell is measured yet.
                context.optimization_authority = MemoryOptimizationAuthority::Estimated;
                // sc-22737: the fixture context is seeded from the weights-free DECLARATION, whose
                // identity is the registry-behaviour key. The contract under test is the loaded
                // PRODUCTION one, which now publishes a per-(provider, tier) key rather than
                // nothing, so the handshake needs the production identity to get past.
                context.calibration_fingerprint =
                    crate::memory_strategy::production_calibration_fingerprint(provider_id, &spec)
                        .expect("a loaded Bernini generator publishes a production identity");
                assert_eq!(
                    model.memory_strategy_safety_check(&context),
                    MemorySafetyDecision::Accept,
                    "{provider_id}: {strategy:?} is declared Implemented and must be admitted"
                );

                let mut request = fixture.request.clone();
                let mut handle = model
                    .prepare_memory_execution(&request, &context, None)
                    .unwrap_or_else(|error| panic!("{provider_id} {strategy:?}: {error}"))
                    .unwrap_or_else(|| {
                        panic!("{provider_id}: {strategy:?} must open an execution handle")
                    });
                handle.apply_to_request(&mut request).unwrap();
                let memory = request
                    .memory
                    .expect("the execution handle must configure request memory");

                // The declared lever reached the request-side resolver `generate_impl` consumes,
                // carrying the SELECTED parameter rather than the provider's default — a resolver
                // that ignored the selection and fell back to its own default would still return
                // `Some`, so the value is what makes this a reach proof.
                let selected = context.selection.parameters;
                match strategy {
                    MemoryStrategy::StagedResidency => assert!(memory.stage_residency),
                    MemoryStrategy::BoundedDecode => {
                        assert_eq!(memory.decode_tile_edge, selected.decode_tile_edge);
                        assert!(crate::memory_strategy::decode_tiling(&request)
                            .unwrap()
                            .is_some());
                    }
                    MemoryStrategy::BoundedAttention => {
                        assert!(!crate::memory_strategy::attention_budget(&request).is_unbounded());
                    }
                    MemoryStrategy::BoundedTransformerResidency => {
                        let cadence = selected
                            .transformer_window_size
                            .expect("the admitted selection names a cadence");
                        assert!(
                            crate::memory_strategy::TRANSFORMER_WINDOW_SIZES.contains(&cadence),
                            "{provider_id}: {cadence} is outside the published domain"
                        );
                        assert_eq!(
                            crate::memory_strategy::transformer_window_size(&request).unwrap(),
                            Some(cadence as usize),
                            "{provider_id}: the admitted window must reach the block-plan resolver"
                        );
                    }
                    MemoryStrategy::Resident => unreachable!(),
                }
                // The configured request is still one this provider would run.
                model.validate(&request).unwrap_or_else(|error| {
                    panic!("{provider_id} {strategy:?}: configured request must validate: {error}")
                });
                handle.finish(MemoryRunOutcome::Complete).unwrap();
            }
        }
    }

    /// The declared rung-4 window domain and the 80-block index space are both derived from the
    /// pinned 40-block Wan A14B expert, but a snapshot's `config.json` may set `num_layers` alongside
    /// `dual_model`. Only a LOADED generator knows the real depth, so only it can refuse the
    /// mismatch — and it must refuse rung 4 ONLY, leaving the rungs that never index the trunk alone.
    #[test]
    fn a_loaded_trunk_of_an_undeclared_depth_refuses_only_rung_four() {
        use mlx_gen::gen_core::{
            MemoryOptimizationAuthority, MemorySafetyDecision, MemoryStrategy,
        };

        let snapshot = snapshot_dir(Some(30));
        let spec = deferred_spec(snapshot.path());
        for (provider_id, load) in loaders() {
            let model = load(&spec).expect("an undeclared trunk depth still loads and renders");
            let declaration =
                crate::memory_strategy::weights_free_memory_strategy_contract(provider_id, &spec)
                    .unwrap();
            let context = |strategy| {
                let mut context =
                    crate::memory_strategy::registered_valid_fixture(&spec, &declaration, strategy)
                        .unwrap()
                        .remove(0)
                        .context;
                context.optimization_authority = MemoryOptimizationAuthority::Estimated;
                // sc-22737, as above: check the loaded production contract under the identity the
                // production contract publishes, not the declaration's.
                context.calibration_fingerprint =
                    crate::memory_strategy::production_calibration_fingerprint(provider_id, &spec)
                        .expect("a loaded Bernini generator publishes a production identity");
                context
            };

            let windowed = context(MemoryStrategy::BoundedTransformerResidency);
            let reason = match model.memory_strategy_safety_check(&windowed) {
                MemorySafetyDecision::Reject { reason } => reason,
                MemorySafetyDecision::Accept => panic!(
                    "{provider_id}: a 30-block expert has no aligned window in the published domain"
                ),
            };
            assert!(reason.contains("30"), "{reason}");
            assert!(model
                .prepare_memory_execution(&Default::default(), &windowed, None)
                .is_err());

            for unaffected in [
                MemoryStrategy::BoundedDecode,
                MemoryStrategy::BoundedAttention,
            ] {
                assert_eq!(
                    model.memory_strategy_safety_check(&context(unaffected)),
                    MemorySafetyDecision::Accept,
                    "{provider_id}: {unaffected:?} does not index the trunk"
                );
            }
        }
    }

    /// The registered fixture has to be a request each variant would actually accept. Its geometry is
    /// the shared 1024x1024 anchor, which is over the 14B **video** area cap — so the declared route
    /// only survives its own geometry guard as the one-frame still-image lane, matching the
    /// `MemoryMode::TextToImage` the fixture declares. Checked per variant: the renderer is
    /// `Modality::Video` and the full pipeline is `Modality::Both`, so this is not one variant's
    /// result assumed to hold for the other.
    #[test]
    fn every_registered_fixture_is_an_executable_request_on_its_own_variant() {
        let snapshot = snapshot_dir(None);
        let spec = deferred_spec(snapshot.path());
        for (provider_id, descriptor) in [
            (
                crate::memory_strategy::RENDERER_ID,
                crate::pipeline::descriptor as fn() -> mlx_gen::ModelDescriptor,
            ),
            (
                crate::memory_strategy::FULL_ID,
                crate::bernini::descriptor as fn() -> mlx_gen::ModelDescriptor,
            ),
        ] {
            let descriptor = descriptor();
            let declaration =
                crate::memory_strategy::weights_free_memory_strategy_contract(provider_id, &spec)
                    .unwrap();
            for strategy in mlx_gen::gen_core::MemoryStrategy::ALL {
                for fixture in
                    crate::memory_strategy::registered_valid_fixture(&spec, &declaration, strategy)
                        .unwrap()
                {
                    assert!(
                        !fixture.context.has_phases,
                        "{provider_id}: bernini reads no GenerationPhase"
                    );
                    assert!(fixture.request.features.phases.is_none(), "{provider_id}");
                    assert_eq!(fixture.request.frames, Some(45), "{provider_id}");
                    descriptor
                        .capabilities
                        .validate_request(descriptor.id, &fixture.request)
                        .unwrap_or_else(|error| panic!("{provider_id} {strategy:?}: {error}"));
                    crate::config::validate_bernini_geometry(descriptor.id, &fixture.request)
                        .unwrap_or_else(|error| panic!("{provider_id} {strategy:?}: {error}"));
                }
            }
        }
    }

    /// The shared weights-free behavior oracle: every registered contract, safety check, fixture and
    /// request scope has to agree with the ladder each provider declares — including that a rung the
    /// contract calls `Missing` cannot be begun, and that an admitted scope's lifecycle hooks accept
    /// exactly the parameters it advertised.
    ///
    /// Both load shapes are walked because rung 4 is declared **per load**: the eager pass is what
    /// proves the `Missing` declaration is enforced rather than merely written.
    #[test]
    fn shared_ladder_registrations_pass_the_weights_free_behavior_oracle() {
        let registry = super::provider_registry().unwrap();
        for load_shape in [
            mlx_gen::LoadShape::DeferredMaterialization,
            mlx_gen::LoadShape::EagerMaterialization,
        ] {
            let spec = mlx_gen::LoadSpec::new(mlx_gen::WeightsSource::Dir("/nonexistent".into()))
                .with_offload_policy(mlx_gen::OffloadPolicy::Sequential)
                .with_load_shape(load_shape);
            gen_core_testkit::memory_strategy::memory_strategy_registry_conformance(
                &registry, &spec,
            );
        }
    }
}

/// SW-7522 / SW-7521: both Bernini routes (the `bernini_renderer` videos and stills, and the full
/// `bernini` pipeline, which also serves Bernini Image as `frames == 1`) declare Normalized Attention
/// Guidance (NAG) through the one shared declaration
/// [`gen_core_family::wan_nag::bernini_nag_capability`], as their Candle siblings do. The caption
/// reaches the Wan2.2-A14B DiT only through each block's text cross-attention, where NAG guides the
/// packed target rows ([`forward::PackedForward::velocity_nag`] over
/// `WanTransformer::forward_packed_nag` / `forward_packed_windowed_nag`); the packed reference
/// images, video clips and edit sources stay unguided and visible to both branches.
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
/// PAG is refused by the shared policy before any weight access.
#[cfg(test)]
mod nag_tests {
    use gen_core_family::bernini_plan::{
        build_bernini_render_plan, BerniniBackendKind, BerniniEntrypoint,
    };
    use gen_core_family::wan_nag;
    use mlx_gen::gen_core::{
        self, FeatureParams, FeatureSpec, GenerationRequest, LoadSpec, NagConfig, NagFeature,
        PagConfig, WeightsSource,
    };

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
            assert_eq!(
                route.compute_descriptor().capabilities.nag,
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
    /// validates and plans, NAG with CFG on or PAG is refused by the shared policy, `phi`/`alpha` 0
    /// plans exactly like no NAG, and the receipt reports the planned denoise steps. A dir holding
    /// only the dual-expert `config.json` loads both ids without weights.
    #[test]
    fn generator_validate_accepts_nag_with_cfg_off_and_refuses_cfg_and_pag() {
        let root = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            root.path().join("config.json"),
            br#"{"model_type": "t2v", "dim": 5120, "dual_model": true}"#,
        )
        .expect("write config.json");
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
        let registry = super::provider_registry().unwrap();
        let still = GenerationRequest {
            prompt: "a lantern in the mist".into(),
            width: 512,
            height: 512,
            frames: Some(1),
            steps: Some(10),
            ..Default::default()
        };
        let video = GenerationRequest {
            prompt: "a lantern drifting on water".into(),
            frames: Some(9),
            fps: Some(16),
            ..still.clone()
        };
        let cases = [
            (
                super::pipeline::MODEL_ID,
                BerniniEntrypoint::Renderer,
                still.clone(),
            ),
            (
                super::pipeline::MODEL_ID,
                BerniniEntrypoint::Renderer,
                video.clone(),
            ),
            (super::bernini::MODEL_ID, BerniniEntrypoint::Full, still),
            (super::bernini::MODEL_ID, BerniniEntrypoint::Full, video),
        ];
        for (id, entrypoint, request) in cases {
            let g = registry
                .load(id, &spec)
                .unwrap_or_else(|error| panic!("{id}: weights-free load: {error}"));
            g.validate(&request)
                .unwrap_or_else(|error| panic!("{id}: the base request must validate: {error}"));
            let plan = |request: &GenerationRequest| {
                build_bernini_render_plan(
                    g.descriptor(),
                    entrypoint,
                    BerniniBackendKind::Mlx,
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
            // NAG with CFG on (explicit or the route default) or PAG: refused by the shared policy.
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
        let request = GenerationRequest {
            prompt: "a lantern in the mist".into(),
            width: 512,
            height: 512,
            frames: Some(1),
            steps: Some(10),
            guidance: Some(1.0),
            ..Default::default()
        };
        let active = with_nag(&request, 4.0, 0.25);
        for (max_sequence_length, refused) in [(512, false), (513, true)] {
            let root = tempfile::tempdir().expect("tempdir");
            std::fs::write(
                root.path().join("config.json"),
                br#"{"model_type": "t2v", "dim": 5120, "dual_model": true}"#,
            )
            .expect("write config.json");
            std::fs::write(
                root.path().join(crate::convert::BERNINI_PLANNER_SIDECAR),
                format!(r#"{{"max_sequence_length": {max_sequence_length}}}"#),
            )
            .expect("write the planner sidecar");
            let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
            let g = registry.load(super::bernini::MODEL_ID, &spec).unwrap();
            g.validate(&request).unwrap();
            match g.validate(&active) {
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

#[cfg(test)]
pub(crate) mod model_inference_device;
