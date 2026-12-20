//! Supported Apple-silicon runtime: explicit MLX media, LLM, and snapshot-preparer catalogs.

/// AGPL-3.0-or-later native CV engines, enabled explicitly through `cv`.
#[cfg(feature = "cv")]
pub use sceneworks_gen_cv as cv;

#[cfg(feature = "audio")]
pub use candle_audio_catalog::audio;
/// The Candle audio provider crates this bundle ships, for their public APIs beyond the registry
/// (sc-22988): e.g. `candle_audio_yue2`'s run verification, saved-plan restore, cover preparation
/// and decode-budget helpers, and `candle_audio_sheetsage2`'s recording → score transcription,
/// review artifact and cover sequencing (sc-23002; noncommercial, CC BY-NC 4.0 on the owner basis
/// recorded 2026-09-27; transcription runs on the CPU or CUDA, never Metal). Exactly the audio
/// catalog's provider set.
#[cfg(feature = "audio")]
pub mod audio_providers {
    pub use candle_audio_catalog::providers::*;
}
#[cfg(feature = "perf-bench")]
pub use mlx_gen_catalog::benchmark_toggle_capabilities;
#[cfg(feature = "media")]
pub use mlx_gen_catalog::media;
#[cfg(feature = "media")]
pub use mlx_gen_catalog::vae_tiling;
pub use mlx_llm as llm;
pub use mlx_llm::mlx_layers as layers;
pub use runtime_catalog::{
    core_llm, gen_core, memory_strategy, RuntimeCatalog, RuntimeCatalogSnapshot,
    VideoDecodeMemoryProfile,
};

/// Stable P6 workload/result schemas and fail-closed validation for the real-weight MLX harness.
#[cfg(feature = "perf-bench")]
pub mod perf_bench;

#[cfg(feature = "media")]
/// Resolve a provider-owned conservative VAE decode profile for contract-safe memory composition.
pub fn conservative_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<VideoDecodeMemoryProfile> {
    mlx_gen_catalog::conservative_video_decode_memory_profile(provider_id, width, height, frames)
}

#[cfg(feature = "media")]
/// Resolve the decode working set a provider's automatic planner selects with `free_bytes` free at
/// decode time, and the decision (sc-20686, epic E8); `None` for a provider without a
/// budget-planned decode (use [`conservative_video_decode_memory_profile`]).
pub fn budgeted_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
    free_bytes: u64,
) -> Option<(VideoDecodeMemoryProfile, &'static str)> {
    mlx_gen_catalog::budgeted_video_decode_memory_profile(
        provider_id,
        width,
        height,
        frames,
        free_bytes,
    )
}

#[cfg(feature = "media")]
/// Resolve a provider-owned conservative VAE encode profile (sc-20686, epic E8): the conditioning
/// encode working set, composed like the decode profile (the phases never overlap).
pub fn conservative_video_encode_memory_profile(
    provider_id: &str,
    mode: &str,
    width: u32,
    height: u32,
    frames: u32,
    reference_count: u32,
) -> Option<VideoDecodeMemoryProfile> {
    mlx_gen_catalog::conservative_video_encode_memory_profile(
        provider_id,
        mode,
        width,
        height,
        frames,
        reference_count,
    )
}

#[cfg(feature = "media")]
/// Resolve the load-exact provider numeric tier used by calibrated video memory admission.
pub fn resolved_video_memory_numeric_tier(
    provider_id: &str,
    spec: &gen_core::LoadSpec,
) -> gen_core::Result<Option<gen_core::MemoryNumericTier>> {
    mlx_gen_catalog::resolved_video_memory_numeric_tier(provider_id, spec)
}

#[cfg(feature = "media")]
/// Resolve the provider-owned profile for the exact selected bounded-decode carrier.
pub fn selected_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
    tile_edge: u32,
    overlap: u32,
) -> gen_core::Result<Option<VideoDecodeMemoryProfile>> {
    mlx_gen_catalog::selected_video_decode_memory_profile(
        provider_id,
        width,
        height,
        frames,
        tile_edge,
        overlap,
    )
}

/// The MLX backend crates this platform owns, re-exported from the media catalog
/// (available under the default `media` feature).
#[cfg(feature = "media")]
pub mod providers {
    pub use mlx_gen_catalog::providers::*;
}

#[cfg(feature = "media")]
mod facades;
#[cfg(all(feature = "media", feature = "test-support"))]
pub use facades::test_support;
#[cfg(feature = "media")]
pub use facades::{calibration, converters, memory_helpers, utilities};

/// Platform label for this bundle; matches `RuntimeCatalog::platform`.
pub const PLATFORM: &str = "macos";
/// The single tensor backend every media, LLM, and snapshot-preparer provider in this bundle uses.
pub const BACKEND: &str = "mlx";
/// The single tensor backend of this bundle's **audio lane** (sc-12901,
/// `docs/architecture/audio-backend-strategy.md`): audio generation is Candle-native on every
/// platform, so the mlx macOS bundle carries its audio generators on `candle` through the
/// catalog's dedicated audio section. This is the one sanctioned cross-backend seam — it does
/// not relax the mlx-only invariant on the media, LLM, or snapshot-preparer registries, and the
/// audio composition root (`candle-audio-catalog`, sc-12835) is owned by the audio lane, never
/// by `mlx-gen-catalog`. Shipped under the additive `audio` feature.
pub const AUDIO_BACKEND: &str = "candle";
/// Target triples this bundle is supported on.
pub const SUPPORTED_TARGET_TRIPLES: &[&str] = &["aarch64-apple-darwin"];
/// Native (non-Cargo) prerequisites required to build and run this bundle.
pub const NATIVE_PREREQUISITES: &[&str] = &["macOS 26.2+", "Xcode Metal toolchain"];

#[cfg(feature = "media")]
fn load_starvector_1b(spec: &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
    let text_registry = mlx_llm::catalog_text_registry()
        .map_err(|err| gen_core::Error::Msg(format!("mlx text registry: {err}")))?;
    runtime_catalog::starvector::load_from_text_registry(
        runtime_catalog::starvector::descriptor_mlx_1b(),
        &text_registry,
        runtime_catalog::starvector::MLX_STARVECTOR_1B_LLM_ID,
        spec,
    )
}

#[cfg(feature = "media")]
fn load_starvector_8b(spec: &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
    let text_registry = mlx_llm::catalog_text_registry()
        .map_err(|err| gen_core::Error::Msg(format!("mlx text registry: {err}")))?;
    runtime_catalog::starvector::load_from_text_registry(
        runtime_catalog::starvector::descriptor_mlx_8b(),
        &text_registry,
        runtime_catalog::starvector::MLX_STARVECTOR_8B_LLM_ID,
        spec,
    )
}

#[cfg(feature = "media")]
fn build_macos_media_registry() -> gen_core::Result<gen_core::ProviderRegistry> {
    mlx_gen_catalog::register_providers(gen_core::ProviderRegistryBuilder::new())
        .register_route(runtime_catalog::starvector::route_mlx_1b(
            load_starvector_1b,
        ))
        .register_route(runtime_catalog::starvector::route_mlx_8b(
            load_starvector_8b,
        ))
        .reject_quant(
            mlx_gen_catalog::media::Quant::Nvfp4,
            mlx_gen_catalog::NVFP4_UNSUPPORTED_REASON,
        )
        .build()
}

fn media_registry() -> gen_core::Result<gen_core::ProviderRegistry> {
    #[cfg(feature = "media")]
    {
        build_macos_media_registry()
    }

    #[cfg(not(feature = "media"))]
    {
        gen_core::ProviderRegistryBuilder::new().build()
    }
}

/// Complete weights-free memory-contract surface for capability generation and reconciliation.
pub fn memory_contract_surface_registry() -> gen_core::Result<gen_core::ProviderRegistry> {
    #[cfg(feature = "media")]
    {
        build_macos_media_registry()
    }

    #[cfg(not(feature = "media"))]
    {
        gen_core::ProviderRegistryBuilder::new().build()
    }
}

/// The bundle's explicit audio lane (sc-12835): the complete Candle audio catalog from the audio
/// composition root — never `mlx-gen-catalog` — plus the lane's **candle** snapshot preparer
/// carried in the lane. The main preparer registry stays mlx-only (the single-backend invariant
/// is unchanged); without the lane's preparer, candle audio model snapshots could not be
/// prepared on macOS at all (audio-backend-strategy.md, "Consequences"). Since sc-12836 the lane
/// preparer is the catalog's composed `candle` registration — audio-shaped snapshots (Kokoro's
/// pickle layout) take the audio path; everything else delegates to `candle-llm`'s preparer
/// unchanged (candle-llm now arrives via the audio catalog, which owns the composition).
#[cfg(feature = "audio")]
fn audio_lane() -> runtime_catalog::AudioLane {
    runtime_catalog::AudioLane {
        backend: AUDIO_BACKEND,
        generators: candle_audio_catalog::provider_registry(),
        preparers: candle_audio_catalog::snapshot_preparer_registry(),
    }
}

/// What this bundle's LLM backend can serve on this host before any model is loaded (sc-24139).
/// MLX has no CUDA device features: `Quantize::Nvfp4` and `LoadSpec::cuda_graphs` are unavailable,
/// each with a reason naming this backend, so a product disables those controls with it.
pub fn text_backend_capabilities() -> core_llm::BackendCapabilities {
    core_llm::BackendCapabilities::without_cuda("mlx", "metal")
}

/// Whether an NVFP4 load of the snapshot at `spec.source` can succeed (sc-24139): never on MLX —
/// the same refusal, naming this backend, as [`text_backend_capabilities`] gives for the host.
pub fn text_nvfp4_support(_spec: &core_llm::LoadSpec) -> core_llm::FeatureSupport {
    text_backend_capabilities().nvfp4
}

/// Build the complete validated macOS runtime composition.
pub fn catalog() -> runtime_catalog::Result<RuntimeCatalog> {
    #[cfg(feature = "audio")]
    {
        RuntimeCatalog::try_new_with_audio(
            PLATFORM,
            BACKEND,
            media_registry(),
            mlx_llm::catalog_text_registry(),
            mlx_llm::snapshot_preparer_registry(),
            audio_lane(),
        )
    }

    // Without the `audio` feature no audio lane is declared (media-only or LLM-only profiles).
    #[cfg(not(feature = "audio"))]
    {
        RuntimeCatalog::try_new(
            PLATFORM,
            BACKEND,
            media_registry(),
            mlx_llm::catalog_text_registry(),
            mlx_llm::snapshot_preparer_registry(),
        )
    }
}

/// Platform export options for the macOS MLX bundle (`SW-6980`, `REG-3`).
pub fn export_assembly_options() -> runtime_catalog::ExportAssemblyOptions {
    #[cfg_attr(not(any(feature = "media", feature = "audio")), allow(unused_mut))]
    let mut options =
        runtime_catalog::ExportAssemblyOptions::new(gen_core::export::FEATURE_SET_MACOS_MLX);
    #[cfg(feature = "media")]
    {
        options.bespoke_utility_crates = mlx_gen_catalog::BESPOKE_UTILITY_CRATES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
    }
    #[cfg(feature = "audio")]
    {
        options.crate_api_providers = candle_audio_catalog::CRATE_API_PROVIDERS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
    }
    options
}

/// Export the canonical `sga.capabilities/2` build product for the shipping `macos-mlx` feature
/// set without loading weights or executing Metal GPU kernels (`SW-6980`, `REG-3`).
pub fn capabilities_export() -> runtime_catalog::Result<gen_core::export::CapabilitiesExportV2> {
    let catalog = catalog()?;
    Ok(catalog.capabilities_export(&export_assembly_options()))
}

#[cfg(test)]
mod tests {
    /// SceneWorks reaches SheetSage2 transcription only through this bundle (sc-23002): the crate is
    /// re-exported beside `candle_audio_yue2`, the whole recording → transcription → review → cover
    /// path is public with the signatures a consumer calls, the cover closure is authorized for
    /// noncommercial use only, and the audio catalog publishes the closure's licence rows under the
    /// crate-API provider id `sheetsage2`.
    #[cfg(feature = "audio")]
    #[test]
    fn the_bundle_reaches_sheetsage2_transcription_and_publishes_its_licence_rows() {
        use super::audio_providers::candle_audio_sheetsage2 as ss2;
        use super::audio_providers::candle_audio_yue2 as yue2;
        use ss2::candle_core::Device;
        use yue2::license::{authorize_closure, IntendedUse};

        // The public path, as typed function items: a signature change fails to compile here.
        let _resolve: fn(
            yue2::Closure,
            &yue2::SnapshotDirs,
        ) -> Result<yue2::VerifiedClosure, yue2::AssetError> = yue2::snapshot::resolve_closure;
        let _load: fn(
            &yue2::VerifiedClosure,
            &Device,
        ) -> Result<ss2::provider::Transcriber, ss2::Error> = ss2::provider::Transcriber::load;
        let _unload: fn(ss2::provider::Transcriber) -> ss2::provider::UnloadReceipt =
            ss2::provider::Transcriber::unload;
        let _save: fn(
            &ss2::review::Transcription,
            &std::path::Path,
            &ss2::tokenizer::Tokenizer,
        ) -> Result<String, ss2::Error> = ss2::review::Transcription::save;
        let _open: fn(&std::path::Path) -> Result<ss2::review::ReviewArtifact, ss2::Error> =
            ss2::review::ReviewArtifact::open;
        let _replay: fn(
            &ss2::review::ReviewArtifact,
        ) -> Result<ss2::review::ReplayReport, ss2::Error> = ss2::review::ReviewArtifact::replay;
        let _plan: fn(
            &ss2::review::ReviewArtifact,
            &ss2::cover::CoverOptions,
        ) -> Result<ss2::cover::CoverPlan, ss2::Error> = ss2::cover::plan_cover;
        type LoadEngine = fn() -> Result<ss2::cover::EngineCover, ss2::Error>;
        type RunCover = fn(
            Option<ss2::provider::Transcriber>,
            &ss2::cover::CoverPlan,
            LoadEngine,
            &std::path::Path,
            &dyn Fn() -> bool,
        ) -> Result<ss2::cover::CoverOutcome, ss2::Error>;
        let _run: RunCover = ss2::cover::run_cover;
        ss2::provider::check_device(&Device::Cpu).expect("the CPU is a transcription device");

        // Noncommercial only: the owner basis covers the port, never commercial use or
        // redistribution of the weights.
        authorize_closure(
            yue2::Closure::Cover,
            IntendedUse::NoncommercialExperimentation,
        )
        .expect("recording -> transcription -> cover is a supported noncommercial path");
        for refused in [IntendedUse::CommercialUse, IntendedUse::Redistribution] {
            assert!(authorize_closure(yue2::Closure::Cover, refused).is_err());
        }

        // The catalog publishes the cover closure's rows and the `sheetsage2` mapping.
        let rows = candle_audio_catalog::component_licenses();
        for row in ss2::provider::COMPONENT_LICENSES {
            assert!(rows.contains(row), "{} is not published", row.component);
        }
        let mapping = candle_audio_catalog::provider_components();
        let published = mapping
            .iter()
            .find(|p| p.provider_id == ss2::provider::TRANSCRIBER_ID)
            .expect("the sheetsage2 mapping is published");
        assert_eq!(
            published.components,
            ["yue2_sheetsage2", "yue2_mert_v2_fullsong"]
        );
        assert!(candle_audio_catalog::CRATE_API_PROVIDERS.contains(&ss2::provider::TRANSCRIBER_ID));
    }

    /// Epic SC-22657 (E1 + E2), story SC-22662: the registry-wide acceptance skeleton for the MLX
    /// bundle. Every memory-contract surface this platform registers — every provider, at every
    /// tier and materialization selector — must publish an honest byte decomposition *and* declare
    /// at least one architecture axis.
    ///
    /// The walk is the shared, backend-keyed
    /// `gen_core_testkit::check_memory_contract_surface_registry_facts` rather than a per-surface
    /// `check_memory_contract_facts` loop (the SC-22661 reconciliation). The rule for a
    /// weights-free surface differs by backend, and this bundle is the MLX arm: an MLX provider
    /// mirrors its family's reference component `config.json` as Rust constants (see
    /// `mlx_gen::architecture_facts`), so its geometry exists before any snapshot does and a
    /// surface declaring *nothing* is withholding facts it already holds. Deferring to the gate
    /// rather than restating a rule here is what keeps this bundle and that single source of truth
    /// from drifting apart.
    ///
    /// No materialized-root lookup is supplied: that arm exists for a backend whose axes appear
    /// only once a snapshot is on disk, and this registry composes no such provider.
    ///
    /// The coverage floors keep the walk from passing vacuously. `mlx_gen_catalog` pins the exact
    /// shape — 59 memory-strategy registrations and
    /// `49 * 12 + 12 + 4 + 12 + 12 + 2 + 4 + 8 + 4 + 4` (650) surfaces — so those
    /// numbers are asserted here as floors: a provider or a selector silently dropping out of the
    /// macOS composition reds here instead of quietly shrinking what this gate covers.
    #[cfg(feature = "media")]
    #[test]
    fn every_registered_memory_contract_surface_publishes_honest_facts() {
        const EXPECTED_SURFACES: usize = 49 * 12 + 12 + 4 + 12 + 12 + 2 + 4 + 8 + 4 + 4;
        let registry = super::memory_contract_surface_registry().unwrap();
        let coverage =
            gen_core_testkit::memory_contract_surface_registry_facts_conformance(&registry, None);
        assert!(
            coverage.surfaces_checked >= EXPECTED_SURFACES,
            "the macOS registry walked only {} contract surfaces; mlx-gen-catalog pins {}",
            coverage.surfaces_checked,
            EXPECTED_SURFACES
        );

        let providers: std::collections::BTreeSet<&str> = registry
            .memory_strategy_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        assert!(
            providers.len() >= 59,
            "the macOS registry composes only {} memory-strategy providers; mlx-gen-catalog pins 59",
            providers.len()
        );
    }

    #[cfg(feature = "media")]
    #[test]
    fn bundle_exposes_narrow_selected_video_memory_apis() {
        let spec = super::gen_core::LoadSpec::new(super::gen_core::WeightsSource::Dir(
            "/nonexistent".into(),
        ));
        assert_eq!(
            super::resolved_video_memory_numeric_tier("unknown", &spec).unwrap(),
            None
        );
        assert_eq!(
            super::selected_video_decode_memory_profile("unknown", 480, 480, 1, 448, 64).unwrap(),
            None
        );
    }

    #[cfg(feature = "media")]
    #[test]
    fn bundle_exposes_engine_id_vae_geometry() {
        let tiling: super::gen_core::tiling::VaeTiling =
            super::vae_tiling("scail2_14b").expect("modelled video id");
        assert_eq!(tiling.full_res_channels, 96);
        assert!(!tiling.causal_temporal);
        assert_eq!(
            super::conservative_video_decode_memory_profile("scail2_14b", 64, 64, 9).map(
                |profile| (
                    profile.working_set_bytes(),
                    profile.resident_decoder_bytes_included(),
                )
            ),
            Some((322_633_728, 0))
        );
    }

    #[test]
    fn smoke_catalog_is_explicit_and_machine_readable() {
        let snapshot = super::catalog().unwrap().snapshot();
        assert_eq!(snapshot.platform, "macos");
        assert_eq!(snapshot.backend, "mlx");
        #[cfg(feature = "media")]
        assert!(snapshot.generator_ids.len() > 50);
        #[cfg(not(feature = "media"))]
        assert!(snapshot.generator_ids.is_empty());
        assert_eq!(
            snapshot.text_llm_ids,
            [
                "mlx-llama",
                "mlx-joycaption",
                "mlx-starvector-1b",
                "mlx-starvector-8b",
            ]
        );
        assert_eq!(snapshot.snapshot_preparer_backends, ["mlx"]);
        // The audio lane is declared Candle-native on this mlx bundle (sc-12901) — the
        // sanctioned cross-backend seam. Its ordered id surface is the audio catalog's —
        // shipped generators kokoro_82m (sc-12836), moss_sfx_v2 (sc-12841), acestep_v15_turbo
        // (sc-12842), moss_tts_realtime (sc-13392), chatterbox_tts (sc-13239),
        // mmaudio_small_16k (video->audio Foley, sc-12843) + mmaudio_large_44k (44.1 kHz,
        // sc-13441), stable_audio_3_small_music (text-to-music, sc-14543) +
        // stable_audio_3_small_sfx (text-to-SFX/Foley, sc-14544 — 44.1 kHz stereo, distinct from
        // the 48 kHz mono moss_sfx_v2) + stable_audio_3_medium (sc-14545 — 1.45B differential DiT
        // over SAME-L, both domains, 380 s) + the three pre-trained -base siblings
        // stable_audio_3_{small_music,small_sfx,medium}_base (sc-14546 — rectified_flow,
        // Euler/50/7.0 defaults), and moss_ttsd_v05
        // (multi-speaker dialogue TTS, sc-13518), the six yue_* lyrics2song variants (sc-19382), the noncommercial yue2 song generator
        // (sc-22994), plus the
        // voice-cloning identity embedder
        // chatterbox_ve (sc-12844); later stories extend in catalog order. The lane carries the
        // composed candle preparer (sc-12835/sc-12836) while the main preparer registry stays
        // mlx-only.
        #[cfg(feature = "audio")]
        {
            assert_eq!(
                snapshot.audio_backend.as_deref(),
                Some(super::AUDIO_BACKEND)
            );
            assert_eq!(
                snapshot.audio_generator_ids,
                [
                    "kokoro_82m",
                    "moss_sfx_v2",
                    "acestep_v15_turbo",
                    "stable_audio_3_small_music",
                    "stable_audio_3_small_sfx",
                    "stable_audio_3_medium",
                    "stable_audio_3_small_music_base",
                    "stable_audio_3_small_sfx_base",
                    "stable_audio_3_medium_base",
                    "moss_tts_realtime",
                    "chatterbox_tts",
                    "mmaudio_small_16k",
                    "mmaudio_large_44k",
                    "moss_ttsd_v05",
                    "yue_en_cot",
                    "yue_en_icl",
                    "yue_zh_cot",
                    "yue_zh_icl",
                    "yue_jp_kr_cot",
                    "yue_jp_kr_icl",
                    "yue2"
                ]
            );
            assert_eq!(snapshot.audio_voice_embedder_ids, ["chatterbox_ve"]);
            assert_eq!(snapshot.audio_transform_ids, ["openvoice_v2"]);
            assert_eq!(snapshot.audio_transcriber_ids, ["whisper_base"]);
            assert_eq!(snapshot.audio_embedder_ids, ["clap_htsat_unfused"]);
            assert_eq!(snapshot.audio_snapshot_preparer_backends, ["candle"]);
        }
        #[cfg(not(feature = "audio"))]
        {
            assert_eq!(snapshot.audio_backend, None);
            assert!(snapshot.audio_generator_ids.is_empty());
            assert!(snapshot.audio_voice_embedder_ids.is_empty());
            assert!(snapshot.audio_transform_ids.is_empty());
            assert!(snapshot.audio_transcriber_ids.is_empty());
            assert!(snapshot.audio_embedder_ids.is_empty());
        }
        #[cfg(feature = "media")]
        assert_eq!(mlx_gen_catalog::BESPOKE_UTILITY_CRATES.len(), 5);
        assert_eq!(snapshot.to_json()["platform"], "macos");
    }

    /// The sc-12835 acceptance smoke on the sanctioned cross-backend seam: the complete mlx
    /// media catalog validates alongside a (test-only) dummy `candle` audio Generator registered
    /// through the audio composition root's builder — the exact seam a real provider crate's
    /// registration uses (sc-12836+) — and the dummy resolves in the bundle catalog with
    /// backend=candle and `Modality::Audio` while the lane carries the candle preparer.
    #[cfg(all(feature = "media", feature = "audio"))]
    #[test]
    fn dummy_audio_generator_resolves_through_the_bundle_audio_lane() {
        use super::gen_core;

        fn dummy_audio_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
                id: "dummy-audio",
                family: "test-audio",
                backend: super::AUDIO_BACKEND,
                modality: gen_core::Modality::Audio,
                capabilities: gen_core::Capabilities {
                    // Audio has no width/height — the sweep exempts Modality::Audio (sc-13314), so
                    // the bounds stay at the unused 0 like the real audio generators.
                    min_size: 0,
                    max_size: 0,
                    max_count: 1,
                    ..Default::default()
                },
            }
        }
        fn dummy_audio_load(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::Generator>> {
            Err(gen_core::Error::Msg("dummy audio provider".to_string()))
        }

        let audio =
            candle_audio_catalog::register_providers(gen_core::ProviderRegistryBuilder::new())
                .register_generator(gen_core::ModelRegistration {
                    descriptor: dummy_audio_descriptor,
                    load: dummy_audio_load,
                    footprint: None,
                })
                .build();

        let catalog = super::RuntimeCatalog::try_new_with_audio(
            super::PLATFORM,
            super::BACKEND,
            mlx_gen_catalog::provider_registry(),
            super::llm::text_registry(),
            super::llm::snapshot_preparer_registry(),
            runtime_catalog::AudioLane {
                backend: super::AUDIO_BACKEND,
                generators: audio,
                preparers: candle_audio_catalog::snapshot_preparer_registry(),
            },
        )
        .unwrap();

        assert_eq!(catalog.backend(), "mlx");
        assert_eq!(catalog.audio_backend(), Some("candle"));
        let descriptor = catalog
            .audio()
            .unwrap()
            .generators()
            .map(|r| (r.descriptor)())
            .find(|d| d.id == "dummy-audio")
            .expect("dummy audio generator resolves in the bundle catalog");
        assert_eq!(descriptor.backend, "candle");
        assert!(matches!(descriptor.modality, gen_core::Modality::Audio));
        let snapshot = catalog.snapshot();
        assert!(snapshot.generator_ids.len() > 50);
        assert_eq!(
            snapshot.audio_generator_ids,
            [
                "kokoro_82m",
                "moss_sfx_v2",
                "acestep_v15_turbo",
                "stable_audio_3_small_music",
                "stable_audio_3_small_sfx",
                "stable_audio_3_medium",
                "stable_audio_3_small_music_base",
                "stable_audio_3_small_sfx_base",
                "stable_audio_3_medium_base",
                "moss_tts_realtime",
                "chatterbox_tts",
                "mmaudio_small_16k",
                "mmaudio_large_44k",
                "moss_ttsd_v05",
                "yue_en_cot",
                "yue_en_icl",
                "yue_zh_cot",
                "yue_zh_icl",
                "yue_jp_kr_cot",
                "yue_jp_kr_icl",
                "yue2",
                "dummy-audio"
            ]
        );
        assert_eq!(snapshot.audio_snapshot_preparer_backends, ["candle"]);
        assert_eq!(snapshot.snapshot_preparer_backends, ["mlx"]);
    }

    #[test]
    fn bundle_reexports_shared_mlx_layers_spine_in_both_partitions() {
        assert_eq!(
            std::any::TypeId::of::<super::layers::Linear>(),
            std::any::TypeId::of::<super::llm::mlx_layers::Linear>()
        );
        #[cfg(feature = "media")]
        assert_eq!(
            std::any::TypeId::of::<super::layers::Linear>(),
            std::any::TypeId::of::<super::media::Linear>()
        );
    }

    /// SW-6980 (`REG-3`, `HOOK-4`, `M8`, `AC1`): the shipping `macos-mlx` descriptor-only export
    /// matches the linked macOS catalog 1-to-1 across all independent entrypoints, emits
    /// deterministic canonical JSON without pin/host metadata, and refuses runtime disagreements.
    #[cfg(all(feature = "media", feature = "audio"))]
    #[test]
    fn descriptor_only_export_matches_macos_mlx_shipping_registry() {
        use super::gen_core::export::{
            canonical_bytes_equal, semantic_equal, CapabilitiesExportV2, ExportDisagreementKind,
            CAPABILITIES_EXPORT_SCHEMA_VERSION, FEATURE_SET_MACOS_MLX,
        };

        let catalog = super::catalog().expect("macos catalog");
        let export = super::capabilities_export().expect("macos-mlx export");

        assert_eq!(export.schema_version, CAPABILITIES_EXPORT_SCHEMA_VERSION);
        assert_eq!(export.platform, "macos");
        assert_eq!(export.backend, "mlx");
        assert_eq!(export.feature_set, FEATURE_SET_MACOS_MLX);
        assert_eq!(export.audio_backend.as_deref(), Some("candle"));
        assert!(export.advanced_quant_tiers.is_empty());
        assert!(
            export.rejected_quants.contains_key("nvfp4"),
            "macOS MLX export must advertise nvfp4 refusal"
        );

        for id in ["sdxl", "kolors"] {
            let route = &export.routes[id];
            let r4 = route
                .features
                .iter()
                .find(|feature| feature.feature_id == "block_residency")
                .unwrap();
            assert!(r4.applicable, "{id}: {:?}", r4.reasons);
            assert_eq!(
                r4.parameter_schema["window_size"]["allowed_values"],
                serde_json::json!([1, 2, 5, 10]),
                "{id}"
            );
            assert_eq!(
                route.memory.staged_residency_availability, "unconditionally_engaged",
                "{id}"
            );
        }

        let bytes_a = export.to_canonical_json_bytes().unwrap();
        let bytes_b = super::capabilities_export()
            .unwrap()
            .to_canonical_json_bytes()
            .unwrap();
        assert_eq!(bytes_a, bytes_b);
        assert!(canonical_bytes_equal(&bytes_a, &bytes_b).unwrap());
        let parsed = CapabilitiesExportV2::from_json_bytes(&bytes_a).unwrap();
        assert!(semantic_equal(&export, &parsed));

        let snapshot = catalog.snapshot();
        assert_eq!(
            export
                .routes
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            snapshot
                .generator_ids
                .iter()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
        );
        assert_eq!(
            export
                .audio_routes
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            snapshot
                .audio_generator_ids
                .iter()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
        );
        assert_eq!(
            export.llm_models.keys().cloned().collect::<Vec<_>>(),
            vec![
                "mlx-joycaption",
                "mlx-llama",
                "mlx-starvector-1b",
                "mlx-starvector-8b",
            ]
        );
        assert_eq!(export.llm_models["mlx-llama"].entrypoint_kind, "text_llm");
        assert_eq!(
            export.llm_models["mlx-starvector-1b"].entrypoint_kind,
            "vector"
        );
        assert_eq!(export.trainers.len(), snapshot.trainer_ids.len());
        assert_eq!(export.captioners.len(), snapshot.captioner_ids.len());
        assert_eq!(
            export.transcribers.len(),
            snapshot.audio_transcriber_ids.len()
        );
        assert_eq!(
            export.embedders.image.len(),
            snapshot.image_embedder_ids.len()
        );
        assert_eq!(
            export.embedders.text.len(),
            snapshot.text_embedder_ids.len()
        );
        assert_eq!(
            export.embedders.voice.len(),
            snapshot.audio_voice_embedder_ids.len()
        );
        assert_eq!(
            export.embedders.audio.len(),
            snapshot.audio_embedder_ids.len()
        );
        assert_eq!(export.transforms.image.len(), snapshot.transform_ids.len());
        assert_eq!(
            export.transforms.audio.len(),
            snapshot.audio_transform_ids.len()
        );
        assert_eq!(export.bespoke_waivers.utility_crates.len(), 5);
        assert_eq!(
            export.bespoke_waivers.crate_api_providers,
            vec!["sheetsage2"]
        );

        // PIPE-18 / B1 / E4: macOS MLX export reconciles StarVector 1B/8B (`image_to_svg`) +
        // InstantID + PuLID independently of registration, and keeps XL-4 LLM IDs intact.
        runtime_catalog::reconcile::reconcile_callable_routes(&[&export], false)
            .expect("macos-mlx export must pass callable-route reconciliation");
        assert_eq!(export.routes["starvector_1b"].modality, "vector");
        assert_eq!(
            export.routes["starvector_1b"].modes,
            vec!["image_to_svg".to_string()]
        );
        assert_eq!(export.routes["starvector_8b"].modality, "vector");
        assert_eq!(
            export.routes["starvector_8b"].modes,
            vec!["image_to_svg".to_string()]
        );
        let mut without_starvector = export.clone();
        without_starvector.routes.remove("starvector_1b");
        without_starvector.routes.remove("starvector_8b");
        let sv_err =
            runtime_catalog::reconcile::reconcile_callable_routes(&[&without_starvector], false)
                .expect_err("deleting StarVector bindings must fail reconciliation");
        assert_eq!(
            sv_err.missing_cells(),
            vec![
                "macos/mlx/starvector_1b/operation/image_to_svg",
                "macos/mlx/starvector_8b/operation/image_to_svg",
            ]
        );

        // Every route exports computed HOOK-4 features.
        assert!(export.routes.values().all(|r| !r.features.is_empty()));

        catalog
            .verify_against_export(&export, &super::export_assembly_options())
            .expect("macos catalog verifies against its own export");

        let mut tampered = export.clone();
        tampered.routes.remove("flux1_dev");
        let err = catalog
            .verify_against_export(&tampered, &super::export_assembly_options())
            .expect_err("linked runtime must refuse export missing a shipped route");
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::ExtraRouteInRuntime));
    }

    #[test]
    fn llm_only_catalog_and_export_advertise_mlx_llama_lora_support_only() {
        let registry = super::llm::text_registry().expect("mlx text registry");
        let find_desc = |id: &str| {
            registry
                .registrations()
                .map(|r| (r.descriptor)())
                .find(|d| d.id == id)
                .unwrap_or_else(|| panic!("missing registration `{id}`"))
        };
        assert!(find_desc("mlx-llama").capabilities.supports_lora_adapter);
        for unsupported in ["mlx-joycaption", "mlx-starvector-1b", "mlx-starvector-8b"] {
            assert!(
                !find_desc(unsupported).capabilities.supports_lora_adapter,
                "{unsupported} must not advertise LoRA adapter support"
            );
        }

        let export = super::capabilities_export().expect("capabilities export");
        assert!(
            export.llm_models["mlx-llama"]
                .capabilities
                .supports_lora_adapter
        );
        for unsupported in ["mlx-joycaption", "mlx-starvector-1b", "mlx-starvector-8b"] {
            assert!(
                !export.llm_models[unsupported]
                    .capabilities
                    .supports_lora_adapter,
                "export `{unsupported}` must report supports_lora_adapter=false"
            );
        }
    }

    #[cfg(all(feature = "media", feature = "audio"))]
    #[test]
    fn sw7049_macos_mlx_chained_denoise_cohort_qualification() {
        use crate::gen_core::feature::{
            ComposedPassPlan, ComposedRenderPlan, FeatureInvocation, FeatureParameters,
            FeatureRegistry,
        };
        use crate::gen_core::{
            ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry, ChainedDenoisePassesFeature,
            ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode, FeatureInapplicabilityCode,
            Modality, RenderStage,
        };

        let catalog = super::catalog().expect("macos catalog");
        let export = super::capabilities_export().expect("macos-mlx export");
        let feature_registry = FeatureRegistry::standard();
        let chain_id = ChainedDenoisePassesFeature::ID;
        let allowed_codes = [
            FeatureInapplicabilityCode::UnsupportedModality.as_str(),
            FeatureInapplicabilityCode::NonDiffusionRoute.as_str(),
            FeatureInapplicabilityCode::MissingRenderPlan.as_str(),
        ];
        let valid_spec = ChainedDenoisePassesSpec::new(vec![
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
        ]);

        let mut media_eligible = 0usize;
        let mut media_ineligible = 0usize;
        for (route_id, route) in &export.routes {
            let feat = route
                .features
                .iter()
                .find(|f| f.feature_id == chain_id)
                .unwrap_or_else(|| panic!("macos-mlx route {route_id} missing {chain_id}"));
            if feat.applicable {
                media_eligible += 1;
                assert!(feat.reasons.is_empty(), "{route_id}: {:?}", feat.reasons);
                let structure = catalog
                    .media()
                    .feature_route_structure(route_id)
                    .unwrap_or_else(|| panic!("{route_id} missing FeatureRouteStructure"));
                let pass = if structure.modality == Modality::Audio {
                    ComposedPassPlan::single_phase_audio(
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
                let base = ComposedRenderPlan {
                    route_id: route_id.clone(),
                    backend: structure.backend.clone(),
                    sample_count: 1,
                    request_has_phases: false,
                    pass0_has_conditioning: false,
                    resolved_feature_order: Vec::new(),
                    passes: vec![pass],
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
                    .unwrap_or_else(|e| panic!("macos-mlx {route_id} failed 2-pass compile: {e}"));
                assert_eq!(composed.passes.len(), 2, "{route_id}");
            } else {
                media_ineligible += 1;
                assert!(
                    !feat.reasons.is_empty()
                        && feat
                            .reasons
                            .iter()
                            .all(|r| allowed_codes.contains(&r.code.as_str())),
                    "macos-mlx {route_id}: unexpected refusal reasons {:?}",
                    feat.reasons
                );
            }
        }
        assert_eq!(media_eligible, 33, "macos-mlx eligible media route count");
        // 2e4347cc71 registered the MLX `ideogram_4_6_dev` route after these counts were fixed.
        // Like `ideogram_4` and `ideogram_4_turbo` it registers no pre-load RenderPlan, so the
        // chain refuses it with `missing_render_plan`: 35 -> 36 ineligible. `kandinsky_imagesr_2`
        // (SW-7278) is a `Transform` exported under `export.transforms.image`.
        assert_eq!(
            media_ineligible, 36,
            "macos-mlx ineligible media route count"
        );

        let audio_eligible = export
            .audio_routes
            .values()
            .filter(|r| {
                r.features
                    .iter()
                    .any(|f| f.feature_id == chain_id && f.applicable)
            })
            .count();
        let audio_ineligible = export.audio_routes.len() - audio_eligible;
        assert_eq!(audio_eligible, 10, "macos-mlx eligible audio route count");
        assert_eq!(
            audio_ineligible, 11,
            "macos-mlx ineligible audio route count"
        );
    }
}
