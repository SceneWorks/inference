//! Supported CPU runtime: explicit Candle media, LLM, and snapshot-preparer catalogs.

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
#[cfg(feature = "media")]
pub use candle_gen_catalog::media;
#[cfg(feature = "media")]
pub use candle_gen_catalog::vae_tiling;
pub use candle_llm as llm;
pub use candle_llm::candle_layers as layers;
pub use runtime_catalog::{
    core_llm, gen_core, memory_strategy, RuntimeCatalog, RuntimeCatalogSnapshot,
    VideoDecodeMemoryProfile,
};

#[cfg(feature = "media")]
/// Resolve a provider-owned conservative VAE decode profile for contract-safe memory composition.
pub fn conservative_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<VideoDecodeMemoryProfile> {
    candle_gen_catalog::conservative_video_decode_memory_profile(provider_id, width, height, frames)
}

/// The Candle backend crates this platform owns, re-exported from the media catalog
/// (available under the default `media` feature).
#[cfg(feature = "media")]
pub mod providers {
    pub use candle_gen_catalog::providers::*;
}

#[cfg(feature = "media")]
mod facades;
#[cfg(all(
    feature = "media",
    any(
        feature = "test-support",
        feature = "testkit",
        feature = "model-inference-proof"
    )
))]
pub use facades::test_support;
#[cfg(feature = "media")]
pub use facades::{calibration, converters, memory_helpers, utilities};

/// Descriptor-less provider memory routes that the CPU bundle intentionally reconciles outside the
/// ordinary generator registry.
#[cfg(feature = "media")]
pub use candle_gen_catalog::{BespokeMemoryRouteWaiver, BESPOKE_MEMORY_ROUTE_WAIVERS};

/// Platform label for this bundle; matches `RuntimeCatalog::platform`.
pub const PLATFORM: &str = "cpu";
/// The single tensor backend every media, LLM, and snapshot-preparer provider in this bundle uses.
pub const BACKEND: &str = "candle";
/// The single tensor backend of this bundle's audio lane (sc-12901,
/// `docs/architecture/audio-backend-strategy.md`). Audio is Candle-native on every platform, so
/// here it matches `BACKEND`; the lane is still composed through the catalog's dedicated audio
/// section, owned by the audio composition root (`candle-audio-catalog`, sc-12835) rather than
/// `candle-gen-catalog`, and shipped under the additive `audio` feature.
pub const AUDIO_BACKEND: &str = "candle";
/// Target triples this bundle is supported on.
pub const SUPPORTED_TARGET_TRIPLES: &[&str] = &[
    "x86_64-unknown-linux-gnu",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
];
/// Native (non-Cargo) prerequisites required to build and run this bundle (none for CPU).
pub const NATIVE_PREREQUISITES: &[&str] = &[];

#[cfg(feature = "media")]
fn load_starvector_1b(spec: &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
    let text_registry = candle_llm::text_registry()
        .map_err(|err| gen_core::Error::Msg(format!("candle cpu text registry: {err}")))?;
    runtime_catalog::starvector::load_from_text_registry(
        runtime_catalog::starvector::descriptor_candle_1b(),
        &text_registry,
        runtime_catalog::starvector::CANDLE_STARVECTOR_1B_LLM_ID,
        spec,
    )
}

fn media_registry() -> gen_core::Result<gen_core::ProviderRegistry> {
    #[cfg(feature = "media")]
    {
        candle_gen_catalog::register_providers(gen_core::ProviderRegistryBuilder::new())
            .register_route(runtime_catalog::starvector::route_candle_1b(
                load_starvector_1b,
            ))
            .build()
    }

    #[cfg(not(feature = "media"))]
    {
        gen_core::ProviderRegistryBuilder::new().build()
    }
}

/// Complete weights-free memory-contract surface for capability generation and reconciliation.
/// On CPU the Candle catalog appends the same contract-only registrations the CUDA catalog owns,
/// so this bundle exposes the surface exactly as `runtime-cuda` does (sc-27274).
pub fn memory_contract_surface_registry() -> gen_core::Result<gen_core::ProviderRegistry> {
    #[cfg(feature = "media")]
    {
        candle_gen_catalog::memory_contract_surface_registry()
    }

    #[cfg(not(feature = "media"))]
    {
        gen_core::ProviderRegistryBuilder::new().build()
    }
}

/// The bundle's explicit audio lane (sc-12835): the complete Candle audio catalog from the audio
/// composition root, plus the lane's snapshot preparer carried **in the lane** so audio model
/// snapshots are prepared through the same registry shape on every platform. Since sc-12836 the
/// lane preparer is the catalog's composed `candle` registration — audio-shaped snapshots
/// (Kokoro's pickle layout) take the audio path; everything else delegates to `candle-llm`'s
/// preparer unchanged.
#[cfg(feature = "audio")]
fn audio_lane() -> runtime_catalog::AudioLane {
    runtime_catalog::AudioLane {
        backend: AUDIO_BACKEND,
        generators: candle_audio_catalog::provider_registry(),
        preparers: candle_audio_catalog::snapshot_preparer_registry(),
    }
}

/// What this bundle's LLM backend can serve on this host before any model is loaded (sc-24139):
/// the load device, its CUDA compute capability, and whether `Quantize::Nvfp4` and
/// `LoadSpec::cuda_graphs` are available — each unavailable feature with the refusal a load would
/// return. A product reads this to offer, or disable with the reason, those controls.
pub fn text_backend_capabilities() -> core_llm::BackendCapabilities {
    candle_llm::backend_capabilities()
}

/// Whether an NVFP4 load of the snapshot at `spec.source` can pass every gate this bundle's load
/// runs before reading a weight (sc-24139): the provider this bundle's text registry would load it
/// with, that provider's own NVFP4 gate, then the device gate (a refusal on every CPU host). Reads
/// only `config.json` (or a GGUF header).
pub fn text_nvfp4_support(spec: &core_llm::LoadSpec) -> core_llm::FeatureSupport {
    match candle_llm::text_registry() {
        Ok(registry) => candle_llm::nvfp4_support(&registry, spec),
        Err(error) => core_llm::FeatureSupport::unavailable(format!(
            "nvfp4: the CPU text registry did not compose: {error}"
        )),
    }
}

/// Build the complete validated CPU runtime composition.
pub fn catalog() -> runtime_catalog::Result<RuntimeCatalog> {
    #[cfg(feature = "audio")]
    {
        RuntimeCatalog::try_new_with_audio(
            PLATFORM,
            BACKEND,
            media_registry(),
            candle_llm::text_registry(),
            candle_llm::snapshot_preparer_registry(),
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
            candle_llm::text_registry(),
            candle_llm::snapshot_preparer_registry(),
        )
    }
}

/// Platform export options for the CPU Candle bundle (`SW-6980`, `REG-3`).
pub fn export_assembly_options() -> runtime_catalog::ExportAssemblyOptions {
    #[cfg_attr(not(any(feature = "media", feature = "audio")), allow(unused_mut))]
    let mut options =
        runtime_catalog::ExportAssemblyOptions::new(gen_core::export::FEATURE_SET_CANDLE_CPU);
    #[cfg(feature = "media")]
    {
        options.advanced_quant_tiers = candle_gen_catalog::nvfp4_quant_tiers().to_vec();
        options.bespoke_utility_crates = candle_gen_catalog::BESPOKE_UTILITY_CRATES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        options.memory_route_waivers = BESPOKE_MEMORY_ROUTE_WAIVERS
            .iter()
            .map(|w| gen_core::export::ExportedBespokeMemoryWaiverV2 {
                provider_id: w.provider_id.to_string(),
                crate_name: w.crate_name.to_string(),
                owner: w.owner.to_string(),
                reason: w.reason.to_string(),
            })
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

/// Export the canonical `sga.capabilities/2` build product for the shipping `candle-cpu` feature
/// set without loading weights or touching GPU hardware (`SW-6980`, `REG-3`).
pub fn capabilities_export() -> runtime_catalog::Result<gen_core::export::CapabilitiesExportV2> {
    let catalog = catalog()?;
    Ok(catalog.capabilities_export(&export_assembly_options()))
}

/// Build the hardware-free descriptor-only catalog representing the shipping `candle-cuda`
/// feature set without requiring the NVIDIA CUDA toolkit (`SW-6980`, `REG-3`).
#[cfg(all(feature = "media", feature = "audio"))]
pub fn cuda_descriptor_catalog() -> runtime_catalog::Result<RuntimeCatalog> {
    let media = candle_gen_catalog::register_cuda_descriptor_providers(
        gen_core::ProviderRegistryBuilder::new(),
    )
    .register_route(runtime_catalog::starvector::route_candle_1b(
        runtime_catalog::starvector::unavailable_loader,
    ))
    .register_route(runtime_catalog::starvector::route_candle_8b(
        runtime_catalog::starvector::unavailable_loader,
    ))
    .build();
    RuntimeCatalog::try_new_with_audio(
        "cuda",
        BACKEND,
        media,
        candle_llm::cuda_descriptor_text_registry(),
        candle_llm::snapshot_preparer_registry(),
        audio_lane(),
    )
}

/// Platform export options for the shipping `candle-cuda` feature set (`SW-6980`, `REG-3`).
#[cfg(all(feature = "media", feature = "audio"))]
pub fn cuda_descriptor_export_assembly_options() -> runtime_catalog::ExportAssemblyOptions {
    let mut options =
        runtime_catalog::ExportAssemblyOptions::new(gen_core::export::FEATURE_SET_CANDLE_CUDA);
    options.advanced_quant_tiers = candle_gen_catalog::cuda_descriptor_nvfp4_quant_tiers().to_vec();
    options.bespoke_utility_crates = candle_gen_catalog::BESPOKE_UTILITY_CRATES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    options.crate_api_providers = candle_audio_catalog::CRATE_API_PROVIDERS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    options.memory_route_waivers = BESPOKE_MEMORY_ROUTE_WAIVERS
        .iter()
        .map(|w| gen_core::export::ExportedBespokeMemoryWaiverV2 {
            provider_id: w.provider_id.to_string(),
            crate_name: w.crate_name.to_string(),
            owner: w.owner.to_string(),
            reason: w.reason.to_string(),
        })
        .collect();
    options
}

/// Export the canonical `sga.capabilities/2` build product for the shipping `candle-cuda` feature
/// set purely from hosted descriptor-only registration without the CUDA toolkit (`SW-6980`,
/// `REG-3`).
#[cfg(all(feature = "media", feature = "audio"))]
pub fn cuda_descriptor_capabilities_export(
) -> runtime_catalog::Result<gen_core::export::CapabilitiesExportV2> {
    let catalog = cuda_descriptor_catalog()?;
    Ok(catalog.capabilities_export(&cuda_descriptor_export_assembly_options()))
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "media")]
    #[test]
    fn every_registered_contract_surface_publishes_honest_facts() {
        let registry = super::memory_contract_surface_registry()
            .expect("the CPU bundle composes a contract-surface registry");
        let coverage =
            gen_core_testkit::memory_contract_surface_registry_facts_conformance(&registry, None);
        assert!(
            coverage.surfaces_checked > 0,
            "the CPU bundle must publish contract surfaces for the facts walk to check"
        );
    }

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

    /// SceneWorks reaches YuE2 only through this bundle (sc-22988): its registered provider, the
    /// memory controls it advertises, and the crate's own API (a decode budget in GiB → the
    /// request's `decode_tile_edge`) through the re-exported provider crates.
    #[cfg(feature = "audio")]
    #[test]
    fn the_bundle_reaches_yue2_and_its_crate_api() {
        use super::audio_providers::candle_audio_yue2 as yue2;
        let registry = candle_audio_catalog::provider_registry().unwrap();
        let d = registry
            .generators()
            .map(|r| (r.descriptor)())
            .find(|d| d.id == yue2::PROVIDER_ID)
            .expect("yue2 is registered in the bundle's audio lane");
        assert!(d.capabilities.supports_song_plan_only && d.capabilities.supports_song_cover);
        assert_eq!(
            d.capabilities.request_memory_strategies,
            yue2::provider::REQUEST_MEMORY_STRATEGIES
        );
        let core = yue2::decode::DecodeOptions::for_memory_budget_gib(8.0)
            .unwrap()
            .core_frames()
            .unwrap();
        assert_eq!(
            yue2::decode::DecodeOptions::tiled(core)
                .unwrap()
                .core_frames(),
            Some(core)
        );
    }

    #[cfg(feature = "media")]
    #[test]
    fn bundle_exposes_engine_id_vae_geometry() {
        let tiling: super::gen_core::tiling::VaeTiling =
            super::vae_tiling("scail2_14b").expect("modelled video id");
        assert_eq!(tiling.full_res_channels, 96);
        assert!(tiling.causal_temporal);
        assert_eq!(
            super::conservative_video_decode_memory_profile("scail2_14b", 64, 64, 9).map(
                |profile| (
                    profile.working_set_bytes(),
                    profile.resident_decoder_bytes_included(),
                )
            ),
            Some((265_830_400, 0))
        );
    }

    /// sc-24139: the bundle answers the per-snapshot NVFP4 question from the gates of the
    /// provider its registry would load: a StarVector-1B snapshot is refused by that provider's
    /// own NVFP4 gate (which runs before any device gate), a qwen3_5 snapshot — and, since
    /// sc-24140, a llama-family one (Qwen3-8B's `qwen3`) — passes the model gate and gets the
    /// device's refusal — on CPU, the host capability's own reason.
    #[test]
    fn text_nvfp4_support_answers_per_snapshot() {
        let root = tempfile::tempdir().unwrap();
        let snapshot = |name: &str, config: &str| {
            let dir = root.path().join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), config).unwrap();
            super::core_llm::LoadSpec::dense(dir.to_string_lossy())
        };
        let starvector = snapshot(
            "starvector-1b",
            r#"{"model_type":"starvector","starcoder_model_name":"bigcode/starcoderbase-1b",
                "image_encoder_type":"clip","image_size":224,"hidden_size":2048,
                "vocab_size":49156,"max_position_embeddings":8192,"num_hidden_layers":24,
                "num_attention_heads":16,"multi_query":true}"#,
        );
        let qwen = snapshot(
            "qwen35",
            r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5"}"#,
        );
        let qwen3 = snapshot(
            "qwen3",
            r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}"#,
        );
        let refused = super::text_nvfp4_support(&starvector);
        let host = super::text_backend_capabilities().nvfp4;
        let device = super::text_nvfp4_support(&qwen);
        let llama_family = super::text_nvfp4_support(&qwen3);

        assert!(!refused.supported);
        let reason = refused.reason.unwrap();
        assert!(
            reason.starts_with("nvfp4: ") && reason.contains("StarVector-1B"),
            "{reason}"
        );
        assert!(!host.supported);
        assert_eq!(device, host);
        assert_eq!(
            llama_family, host,
            "the llama family reaches the device gate"
        );
    }

    /// sc-24139: the CPU bundle answers the host-capability query without a model, and every CUDA
    /// device feature is unavailable with the load gate's reason — the source a product disables
    /// its NVFP4 and CUDA-graph controls with.
    #[test]
    fn text_backend_capabilities_refuse_cuda_features_with_reasons() {
        let caps = super::text_backend_capabilities();
        assert_eq!(caps.backend, "candle-cpu");
        assert_eq!(caps.device, "cpu");
        assert_eq!(caps.compute_capability, None);
        assert!(!caps.nvfp4.supported);
        assert!(caps.nvfp4.reason.as_deref().unwrap().starts_with("nvfp4: "));
        assert!(!caps.cuda_graphs.supported);
        assert!(caps
            .cuda_graphs
            .reason
            .as_deref()
            .unwrap()
            .starts_with("cuda_graphs: "));
    }

    #[test]
    fn smoke_catalog_is_explicit_and_machine_readable() {
        let snapshot = super::catalog().unwrap().snapshot();
        assert_eq!(snapshot.platform, "cpu");
        assert_eq!(snapshot.backend, "candle");
        #[cfg(feature = "media")]
        assert!(snapshot.generator_ids.len() > 40);
        #[cfg(not(feature = "media"))]
        assert!(snapshot.generator_ids.is_empty());
        assert_eq!(
            snapshot.text_llm_ids,
            ["candle-llama", "candle-llava", "candle-starvector-1b"]
        );
        assert_eq!(snapshot.snapshot_preparer_backends, ["candle"]);
        // The audio lane is Candle-native (sc-12901) and matches this bundle's own backend. Its
        // ordered id surface is the audio catalog's — shipped generators kokoro_82m (sc-12836),
        // moss_sfx_v2 (sc-12841), acestep_v15_turbo (sc-12842), moss_tts_realtime (sc-13392),
        // chatterbox_tts (sc-13239), mmaudio_small_16k (video->audio Foley, sc-12843) +
        // mmaudio_large_44k (44.1 kHz, sc-13441), stable_audio_3_small_music (text-to-music,
        // sc-14543) + stable_audio_3_small_sfx (text-to-SFX/Foley, sc-14544 — 44.1 kHz stereo,
        // distinct from the 48 kHz mono moss_sfx_v2) + stable_audio_3_medium (sc-14545 — 1.45B
        // differential DiT over SAME-L, both domains, 380 s) + the three pre-trained -base
        // siblings stable_audio_3_{small_music,small_sfx,medium}_base (sc-14546 —
        // rectified_flow, Euler/50/7.0 defaults), and moss_ttsd_v05
        // (multi-speaker dialogue TTS, sc-13518), the six yue_* lyrics2song variants (sc-19382), the noncommercial yue2 song generator
        // (sc-22994), plus the
        // voice-cloning identity embedder chatterbox_ve (sc-12844); later stories extend these exact
        // assertions in catalog order. The lane carries its own composed candle preparer
        // (sc-12835/sc-12836).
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
        assert_eq!(candle_gen_catalog::BESPOKE_UTILITY_CRATES.len(), 4);
        assert_eq!(snapshot.to_json()["platform"], "cpu");
    }

    /// The sc-12835 acceptance smoke: a (test-only) dummy audio Generator registered through the
    /// audio composition root's builder — the exact seam a real provider crate's registration
    /// uses (sc-12836+) — resolves in the complete bundle catalog with backend=candle and
    /// `Modality::Audio`.
    #[cfg(feature = "audio")]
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
            super::media_registry(),
            super::llm::text_registry(),
            super::llm::snapshot_preparer_registry(),
            runtime_catalog::AudioLane {
                backend: super::AUDIO_BACKEND,
                generators: audio,
                preparers: super::llm::snapshot_preparer_registry(),
            },
        )
        .unwrap();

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
        assert_eq!(
            catalog.snapshot().audio_generator_ids,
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
    }

    /// The CPU candle bundle does **not** surface the NVFP4 FP4 tier (no FP4 compute win off Blackwell)
    /// — the pinned platform difference vs. the CUDA bundle (epic 11037, sc-11042 Option A).
    ///
    /// Asserted against the catalog's own compile-time answer rather than unconditionally, mirroring
    /// `nvfp4_tier_surface_is_cuda_only`: the tier is surfaced **iff** the catalog resolved with `cuda`.
    /// A bare `is_empty()` is the right claim for a supported CPU build but is not resolution-proof —
    /// Cargo feature unification enables `candle-gen-catalog/cuda` for *every* consumer in any graph
    /// that also resolves `runtime-cuda`, which would fail this test through no fault of the bundle.
    /// That combination is not a supported lane (CLAUDE.md: CPU/CUDA/MLX are mutually exclusive
    /// platform targets, not additive features), so the point is only to keep the assertion honest
    /// under either resolution instead of latently fragile. `cfg!(feature = "cuda")` cannot express
    /// this here — this bundle has no `cuda` feature, so the cfg would read as `false` and still fail.
    #[cfg(feature = "media")]
    #[test]
    fn cpu_bundle_does_not_surface_nvfp4_tier() {
        use super::gen_core::Quant;

        if candle_gen_catalog::SURFACES_NVFP4_TIER {
            // Unified CPU+CUDA resolution: the catalog compiled with FP4 support, so the tier is
            // surfaced through every consumer of it, this bundle included.
            assert_eq!(
                candle_gen_catalog::nvfp4_quant_tiers(),
                &[Quant::Nvfp4],
                "a cuda-resolved catalog must surface exactly the NVFP4 tier"
            );
        } else {
            assert!(
                candle_gen_catalog::nvfp4_quant_tiers().is_empty(),
                "the supported CPU-only resolution must NOT surface the NVFP4 tier"
            );
        }
    }

    #[cfg(feature = "media")]
    #[test]
    fn cpu_bundle_reexports_the_exact_bespoke_memory_route_waiver() {
        // Shape, not population. This used to destructure `[waiver]` and pin `pulid_flux`/`pulid`,
        // so a second legitimate bespoke route went RED with nothing actually broken — and, because
        // the table reaches this bundle through a plain `pub use`, re-checking those ids proved only
        // what the compiler already had. The load-bearing claim is that each waived route really is
        // absent from *this* bundle's composed registry: that absence is what the waiver documents,
        // and it is what a bundle that quietly grew a registration would break.
        let waivers: &[super::BespokeMemoryRouteWaiver] = super::BESPOKE_MEMORY_ROUTE_WAIVERS;
        assert!(
            waivers.is_empty(),
            "all bespoke memory routes are registered in SW-6982"
        );
        let registry = super::media_registry().expect("CPU media registry");
        assert!(
            registry.generators().next().is_some(),
            "an empty registry would make every absence check below vacuously true"
        );
        for waiver in waivers {
            assert_eq!(
                waiver.owner,
                format!("candle-gen-{}", waiver.crate_name),
                "a waiver's owner must be the crate that owns the route"
            );
            assert!(
                registry.generators().all(|registration| {
                    let id = (registration.descriptor)().id;
                    id != waiver.provider_id && id != waiver.crate_name
                }),
                "waived route {:?} has a generator registration in the CPU bundle after all",
                waiver.provider_id
            );
            assert!(
                registry
                    .memory_strategy_registrations()
                    .all(|registration| registration.provider_id != waiver.provider_id),
                "waived route {:?} has a memory-strategy registration in the CPU bundle after all",
                waiver.provider_id
            );
        }
    }

    #[test]
    fn bundle_reexports_shared_candle_layers_spine_in_both_partitions() {
        assert_eq!(
            std::any::TypeId::of::<super::layers::Linear>(),
            std::any::TypeId::of::<super::llm::candle_layers::Linear>()
        );
        #[cfg(feature = "media")]
        assert_eq!(
            std::any::TypeId::of::<super::layers::Linear>(),
            std::any::TypeId::of::<super::media::Linear>()
        );
    }

    /// SW-6980 (`REG-3`, `HOOK-4`, `M8`, `AC1`): hosted Candle descriptor-only exports represent
    /// both shipping feature sets (`candle-cpu` and `candle-cuda`) without CUDA toolkit, preserve
    /// 1-to-1 registry parity, emit byte-deterministic canonical JSON with zero pin/timestamp
    /// metadata, and refuse runtime-vs-export disagreements with typed reasons.
    /// SW-7523: both shipped Candle exports declare LTX-2.5's transformer checkpoints with each
    /// one's NAG capability, so a consumer refuses NAG on `dev` before enqueue without a model-id
    /// rule.
    #[cfg(all(feature = "media", feature = "audio"))]
    #[test]
    fn exports_declare_ltx25_nag_per_transformer_variant() {
        for export in [
            super::capabilities_export().expect("candle-cpu export"),
            super::cuda_descriptor_capabilities_export().expect("candle-cuda export"),
        ] {
            let ctx = &export.feature_set;
            let variants = export.routes["ltx_2_5_distilled"]
                .checkpoint_variants
                .as_ref()
                .unwrap_or_else(|| panic!("{ctx}: ltx_2_5_distilled exports its variants"));
            assert_eq!(variants.axis, "transformer_variant", "{ctx}");
            assert_eq!(variants.default, "distilled", "{ctx}");
            assert!(
                variants.variants["distilled"].capabilities.nag.is_some(),
                "{ctx}: distilled declares NAG"
            );
            assert_eq!(
                variants.variants["dev"].capabilities.nag, None,
                "{ctx}: dev declares no NAG"
            );
        }
    }

    #[cfg(all(feature = "media", feature = "audio"))]
    #[test]
    fn descriptor_only_exports_cover_candle_cpu_and_candle_cuda_with_parity() {
        use super::gen_core::export::{
            canonical_bytes_equal, semantic_equal, verify_runtime_against_export,
            CapabilitiesExportV2, ExportDisagreementKind, CAPABILITIES_EXPORT_SCHEMA_VERSION,
            FEATURE_SET_CANDLE_CPU, FEATURE_SET_CANDLE_CUDA,
        };

        let cpu_catalog = super::catalog().expect("cpu catalog");
        let cpu_export = super::capabilities_export().expect("candle-cpu export");
        let cuda_catalog = super::cuda_descriptor_catalog().expect("cuda descriptor catalog");
        let cuda_export = super::cuda_descriptor_capabilities_export().expect("candle-cuda export");

        assert_eq!(
            cpu_export.schema_version,
            CAPABILITIES_EXPORT_SCHEMA_VERSION
        );
        assert_eq!(cpu_export.platform, "cpu");
        assert_eq!(cpu_export.backend, "candle");
        assert_eq!(cpu_export.feature_set, FEATURE_SET_CANDLE_CPU);
        assert_eq!(cpu_export.audio_backend.as_deref(), Some("candle"));

        assert_eq!(
            cuda_export.schema_version,
            CAPABILITIES_EXPORT_SCHEMA_VERSION
        );
        assert_eq!(cuda_export.platform, "cuda");
        assert_eq!(cuda_export.backend, "candle");
        assert_eq!(cuda_export.feature_set, FEATURE_SET_CANDLE_CUDA);
        assert_eq!(cuda_export.audio_backend.as_deref(), Some("candle"));

        // Native R4 owners include indexed DiTs and named-group UNets. The exported capability
        // uses the route-owned execution contract, including actual overlay exclusions.
        for id in [
            "sd3_5_medium",
            "sd3_5_large",
            "sd3_5_large_turbo",
            "sana_1600m",
            "sana_sprint_1600m",
            "ideogram_4",
            "kolors",
            "sdxl",
        ] {
            let route = &cuda_export.routes[id];
            let r4 = route
                .features
                .iter()
                .find(|feature| feature.feature_id == "block_residency")
                .unwrap();
            assert!(r4.applicable, "{id}: {:?}", r4.reasons);
            assert!(
                r4.parameter_schema["window_size"]["allowed_values"]
                    .as_array()
                    .is_some_and(|values| !values.is_empty()),
                "{id}: missing exact window domain"
            );
            assert_eq!(
                route.memory.staged_residency_availability, "unconditionally_engaged",
                "{id}"
            );
        }
        for id in [
            "kolors_control",
            "kolors_ip_adapter",
            "sdxl_control",
            "sdxl_ip_adapter",
        ] {
            let r4 = cuda_export.routes[id]
                .features
                .iter()
                .find(|feature| feature.feature_id == "block_residency")
                .unwrap();
            assert!(
                !r4.applicable,
                "{id}: required overlays exclude block residency"
            );
            assert!(!r4.reasons.is_empty());
        }
        let fast = cuda_export.routes["sensenova_u1_8b_fast"]
            .features
            .iter()
            .find(|feature| feature.feature_id == "block_residency")
            .unwrap();
        assert!(fast.applicable);
        assert!(fast
            .conditions
            .iter()
            .any(|condition| condition.contains("checkpoint directory contains")));

        // Byte-for-byte determinism across repeated exports (and simulated pin-only change).
        let cpu_bytes_1 = cpu_export.to_canonical_json_bytes().unwrap();
        let cpu_bytes_2 = super::capabilities_export()
            .unwrap()
            .to_canonical_json_bytes()
            .unwrap();
        assert_eq!(cpu_bytes_1, cpu_bytes_2);
        assert!(canonical_bytes_equal(&cpu_bytes_1, &cpu_bytes_2).unwrap());

        let cuda_bytes_1 = cuda_export.to_canonical_json_bytes().unwrap();
        let cuda_bytes_2 = super::cuda_descriptor_capabilities_export()
            .unwrap()
            .to_canonical_json_bytes()
            .unwrap();
        assert_eq!(cuda_bytes_1, cuda_bytes_2);
        assert!(canonical_bytes_equal(&cuda_bytes_1, &cuda_bytes_2).unwrap());

        let parsed_cuda = CapabilitiesExportV2::from_json_bytes(&cuda_bytes_1).unwrap();
        assert!(semantic_equal(&cuda_export, &parsed_cuda));

        // M8: zero git SHA / pin hash / timestamp / host path in canonical bytes.
        let cuda_text = String::from_utf8(cuda_bytes_1).unwrap();
        for forbidden in [
            "\"git_sha\":",
            "\"commit_sha\":",
            "\"pin_hash\":",
            "\"generated_at\":",
            "\"built_at\":",
            "\"timestamp\":",
            "/Users/",
            "/home/",
        ] {
            assert!(
                !cuda_text.contains(forbidden),
                "canonical export must not contain {forbidden}"
            );
        }

        // 1-to-1 registry parity for media routes, audio routes, LLMs, trainers, captioners,
        // transcribers, embedders, transforms, bespoke boundaries.
        let cpu_snapshot = cpu_catalog.snapshot();
        let cuda_snapshot = cuda_catalog.snapshot();
        let expected_cpu_media_ids: std::collections::BTreeSet<String> =
            cpu_snapshot.generator_ids.iter().cloned().collect();
        let expected_cuda_media_ids: std::collections::BTreeSet<String> =
            cuda_snapshot.generator_ids.iter().cloned().collect();
        let exported_cpu_ids: std::collections::BTreeSet<String> =
            cpu_export.routes.keys().cloned().collect();
        let exported_cuda_ids: std::collections::BTreeSet<String> =
            cuda_export.routes.keys().cloned().collect();
        assert_eq!(exported_cpu_ids, expected_cpu_media_ids);
        assert_eq!(exported_cuda_ids, expected_cuda_media_ids);
        let cuda_only_media: std::collections::BTreeSet<String> = exported_cuda_ids
            .difference(&exported_cpu_ids)
            .cloned()
            .collect();
        assert_eq!(
            cuda_only_media,
            std::collections::BTreeSet::from(["starvector_8b".to_string()]),
            "candle-starvector-8b is CUDA-only by design; no other media routes should diverge"
        );

        let expected_audio_ids: std::collections::BTreeSet<String> =
            cpu_snapshot.audio_generator_ids.iter().cloned().collect();
        assert_eq!(
            cpu_export
                .audio_routes
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            expected_audio_ids
        );
        assert_eq!(
            cuda_export
                .audio_routes
                .keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            expected_audio_ids
        );

        // Distinguish text-LLM vs vector entrypoints, and CUDA vs CPU LLM sets.
        assert_eq!(
            cpu_export.llm_models.keys().cloned().collect::<Vec<_>>(),
            vec!["candle-llama", "candle-llava", "candle-starvector-1b"]
        );
        assert_eq!(
            cuda_export.llm_models.keys().cloned().collect::<Vec<_>>(),
            vec![
                "candle-llama",
                "candle-llava",
                "candle-starvector-1b",
                "candle-starvector-8b",
            ]
        );
        assert_eq!(
            cpu_export.llm_models["candle-llama"].entrypoint_kind,
            "text_llm"
        );
        assert_eq!(
            cuda_export.llm_models["candle-starvector-8b"].entrypoint_kind,
            "vector"
        );

        // CUDA-specific descriptor differences represented hardware-free:
        assert_eq!(cuda_export.advanced_quant_tiers, vec!["nvfp4"]);
        assert!(cuda_export.routes["flux3_klein"]
            .quant
            .supported_tiers
            .contains(&"nvfp4".to_string()));
        assert!(cuda_export.routes["flux3_klein"]
            .quant
            .supported_tiers
            .contains(&"fp8r".to_string()));
        assert!(cuda_export.routes["flux3_klein_base"]
            .quant
            .supported_tiers
            .contains(&"nvfp4".to_string()));
        assert!(
            cuda_export.routes["krea_2_turbo"]
                .memory
                .has_memory_contract
        );
        assert!(
            cuda_export.routes["wan2_2_ti2v_5b"]
                .memory
                .has_memory_contract
        );
        // Every CUDA-gated behavior-bearing route (across flux, flux2, krea, qwen-image, z-image
        // plus ltx, minimax-h3, wan) must report
        // `has_memory_behavior == true` in hosted `candle-cuda` export so it matches live
        // `runtime-cuda`.
        for route_id in [
            "flux1_schnell",
            "flux1_dev",
            "flux2_dev",
            "flux2_klein_9b",
            "krea_2_turbo",
            "krea_2_raw",
            "krea_2_edit",
            "krea_2_turbo_edit",
            "krea_2_turbo_control",
            "qwen_image",
            "z_image",
            "z_image_turbo",
            "ltx_2_3_distilled",
            "ltx_2_5_distilled",
            "minimax_h3",
            "minimax_h3_image",
            "wan2_2_ti2v_5b",
            "wan2_2_t2v_14b",
            "wan2_2_i2v_14b",
            "wan2_2_vace_fun_14b",
        ] {
            assert!(
                cuda_export.routes[route_id].memory.has_memory_behavior,
                "hosted candle-cuda export must report has_memory_behavior=true for `{route_id}`"
            );
        }
        // Conditioned-only routes must not advertise false text_to_image / text_to_video modes.
        for route_id in ["krea_2_turbo_control", "krea_2_edit", "seedvr2"] {
            assert!(
                !cuda_export.routes[route_id]
                    .modes
                    .contains(&"text_to_image".to_string()),
                "conditioned-only route `{route_id}` must not advertise text_to_image"
            );
            assert!(
                !cuda_export.routes[route_id].modes.is_empty(),
                "conditioned-only route `{route_id}` must still advertise its real modes"
            );
        }
        for route_id in ["wan2_2_i2v_14b", "scail2_14b", "seedvr2"] {
            assert!(
                !cuda_export.routes[route_id]
                    .modes
                    .contains(&"text_to_video".to_string()),
                "conditioned-only route `{route_id}` must not advertise text_to_video"
            );
            assert!(
                !cuda_export.routes[route_id].modes.is_empty(),
                "conditioned-only route `{route_id}` must still advertise its real modes"
            );
        }
        if !candle_gen_catalog::SURFACES_NVFP4_TIER {
            assert!(cpu_export.advanced_quant_tiers.is_empty());
            assert!(!cpu_export.routes["flux3_klein"]
                .quant
                .supported_tiers
                .contains(&"nvfp4".to_string()));
            assert!(!cpu_export.routes["krea_2_turbo"].memory.has_memory_contract);
            assert!(!cpu_export.routes["krea_2_turbo"].memory.has_memory_behavior);
        }

        // Independent non-generator entrypoints populated cleanly.
        assert_eq!(cpu_export.trainers.len(), cpu_snapshot.trainer_ids.len());
        assert_eq!(
            cpu_export.captioners.len(),
            cpu_snapshot.captioner_ids.len()
        );
        assert_eq!(
            cpu_export.transcribers.len(),
            cpu_snapshot.audio_transcriber_ids.len()
        );
        assert_eq!(
            cpu_export.embedders.image.len(),
            cpu_snapshot.image_embedder_ids.len()
        );
        assert_eq!(
            cpu_export.embedders.text.len(),
            cpu_snapshot.text_embedder_ids.len()
        );
        assert_eq!(
            cpu_export.embedders.voice.len(),
            cpu_snapshot.audio_voice_embedder_ids.len()
        );
        assert_eq!(
            cpu_export.embedders.audio.len(),
            cpu_snapshot.audio_embedder_ids.len()
        );
        assert_eq!(
            cpu_export.transforms.image.len(),
            cpu_snapshot.transform_ids.len()
        );
        assert_eq!(
            cpu_export.transforms.audio.len(),
            cpu_snapshot.audio_transform_ids.len()
        );
        assert_eq!(cpu_export.bespoke_waivers.utility_crates.len(), 4);
        assert!(cpu_export.bespoke_waivers.memory_route_waivers.is_empty());
        assert_eq!(
            cpu_export.bespoke_waivers.crate_api_providers,
            vec!["sheetsage2"]
        );

        // PIPE-18 / B1 / E4: hosted candle-cuda export reconciles StarVector 1B/8B (`image_to_svg`),
        // all 4 Candle Qwen edit aliases + control, and every shipping bespoke provider independently
        // of registration, while preserving XL-4 TextLlmRegistry StarVector IDs.
        runtime_catalog::reconcile::reconcile_callable_routes(&[&cuda_export], false)
            .expect("candle-cuda export must pass callable-route reconciliation");
        assert!(
            cpu_export.routes.contains_key("starvector_1b")
                && !cpu_export.routes.contains_key("starvector_8b"),
            "candle-cpu registers starvector_1b only (8B stays CUDA-only)"
        );
        assert_eq!(cuda_export.routes["starvector_1b"].modality, "vector");
        assert_eq!(
            cuda_export.routes["starvector_1b"].modes,
            vec!["image_to_svg".to_string()]
        );
        assert_eq!(cuda_export.routes["starvector_8b"].modality, "vector");
        assert_eq!(
            cuda_export.routes["starvector_8b"].modes,
            vec!["image_to_svg".to_string()]
        );
        let mut without_starvector = cuda_export.clone();
        without_starvector.routes.remove("starvector_1b");
        without_starvector.routes.remove("starvector_8b");
        let sv_err =
            runtime_catalog::reconcile::reconcile_callable_routes(&[&without_starvector], false)
                .expect_err("deleting StarVector bindings must fail reconciliation");
        assert_eq!(
            sv_err.missing_cells(),
            vec![
                "cuda/candle/starvector_1b/operation/image_to_svg",
                "cuda/candle/starvector_8b/operation/image_to_svg",
            ]
        );
        let mut without_kolors_ip = cuda_export.clone();
        without_kolors_ip.routes.remove("kolors_ip_adapter");
        let bespoke_err =
            runtime_catalog::reconcile::reconcile_callable_routes(&[&without_kolors_ip], false)
                .expect_err("removing shipping bespoke route must fail reconciliation");
        assert_eq!(
            bespoke_err.missing_cells(),
            vec!["cuda/candle/kolors_ip_adapter/operation/image_to_image"]
        );

        // REG-3: linked engine verification passes on match and refuses with typed reasons on mismatch.
        cpu_catalog
            .verify_against_export(&cpu_export, &super::export_assembly_options())
            .expect("cpu catalog verifies against candle-cpu export");
        cuda_catalog
            .verify_against_export(
                &cuda_export,
                &super::cuda_descriptor_export_assembly_options(),
            )
            .expect("cuda descriptor catalog verifies against candle-cuda export");
        let err = verify_runtime_against_export(&cpu_export, &cuda_export)
            .expect_err("candle-cpu runtime must refuse candle-cuda export with typed reasons");
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::PlatformMismatch));
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::LlmModelsMismatch));
    }

    #[cfg(all(feature = "media", feature = "audio"))]
    #[test]
    fn sw7049_candle_cpu_and_cuda_chained_denoise_cohort_qualification() {
        use crate::gen_core::feature::{
            ComposedPassPlan, ComposedRenderPlan, FeatureInvocation, FeatureParameters,
            FeatureRegistry,
        };
        use crate::gen_core::{
            ChainedDenoiseHistoryPolicy, ChainedDenoisePassEntry, ChainedDenoisePassesFeature,
            ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode, FeatureInapplicabilityCode,
            Modality, RenderStage,
        };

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

        for (label, catalog, export, exp_elig, exp_inelig) in [
            (
                "candle-cpu",
                super::catalog().expect("cpu catalog"),
                super::capabilities_export().expect("candle-cpu export"),
                37usize,
                37usize,
            ),
            (
                "candle-cuda",
                super::cuda_descriptor_catalog().expect("cuda descriptor catalog"),
                super::cuda_descriptor_capabilities_export().expect("candle-cuda export"),
                37usize,
                38usize,
            ),
        ] {
            let mut eligible = 0usize;
            let mut ineligible = 0usize;
            for (route_id, route) in &export.routes {
                let feat = route
                    .features
                    .iter()
                    .find(|f| f.feature_id == chain_id)
                    .unwrap_or_else(|| panic!("{label} route {route_id} missing {chain_id}"));
                if feat.applicable {
                    eligible += 1;
                    assert!(
                        feat.reasons.is_empty(),
                        "{label} {route_id}: {:?}",
                        feat.reasons
                    );
                    let structure = catalog
                        .media()
                        .feature_route_structure(route_id)
                        .unwrap_or_else(|| panic!("{label} {route_id} missing structure"));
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
                        .unwrap_or_else(|e| {
                            panic!("{label} {route_id} failed 2-pass compile: {e}")
                        });
                    assert_eq!(composed.passes.len(), 2, "{label} {route_id}");
                } else {
                    ineligible += 1;
                    assert!(
                        !feat.reasons.is_empty()
                            && feat
                                .reasons
                                .iter()
                                .all(|r| allowed_codes.contains(&r.code.as_str())),
                        "{label} {route_id}: unexpected refusal reasons {:?}",
                        feat.reasons
                    );
                }
            }
            assert_eq!(eligible, exp_elig, "{label} eligible media route count");
            assert_eq!(
                ineligible, exp_inelig,
                "{label} ineligible media route count"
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
            assert_eq!(audio_eligible, 10, "{label} eligible audio route count");
            assert_eq!(audio_ineligible, 11, "{label} ineligible audio route count");
        }
    }
}
