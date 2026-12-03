//! Supported NVIDIA runtime: explicit Candle CUDA media, LLM, and snapshot-preparer catalogs.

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

// A `candle-llm` flash build never captures CUDA graphs, for any model (SenseNova-Loop-9B decodes ~6x
// slower). Cargo unifies features, so one media crate forwarding `candle-llm/flash-attn` does that to
// the whole bundle. Checked at compile time because pull requests compile this lane but do not run it.
// `model-inference-proof` is exempt: CI lints every proof recipe in one graph, and one of them selects
// `candle-llm/flash-attn` itself to prove the refusal.
#[cfg(not(any(feature = "flash-attn", feature = "model-inference-proof")))]
const _: () = assert!(
    !candle_llm::FLASH_ATTN_COMPILED,
    "a dependency enables `candle-llm/flash-attn`, which turns CUDA graphs off for every language model"
);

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

/// The one process-wide fused-attention switch and the per-path attention call counters shared by
/// every Candle media provider (SW-6130), re-exported from `candle_gen::fused_attention` for the
/// product worker: [`attention::set_flash_attention_enabled`] (default on; read per attention call)
/// and [`attention::take_attention_path_counts`] / [`attention::attention_path_counts`]
/// ([`attention::AttentionPathCounts`]: fused calls, and materialized calls by refusal reason).
/// [`attention::FLASH_ATTN_COMPILED`] says whether this build carries the kernel at all (the
/// default `media-flash-attn` feature).
///
/// The job-level **lossy-attention opt-ins** (SW-6132), off by default, for every Candle media
/// provider whose attention routes through the shared helpers: the INT8 QK kernel and the Sol-Attn
/// sparse kernel ([`attention::LossyAttentionOptIns`]). Per job, a product worker calls
/// [`attention::admit_lossy_attention`]`(provider_id, &opt_ins)`, which returns a typed
/// `Unsupported` for a provider with its own attention ([`attention::shared_attention_routing`] is
/// [`attention::SharedAttentionRouting::Bespoke`]), a requested kernel the provider's attention can
/// never take ([`attention::LossyServe::Never`]: a mask on every call, a head dim above 128, no
/// self-attention for Sol-Attn; f32 attention and narrower heads are adapted, never refused), an
/// unknown id, an invalid Sol-Attn configuration or a kernel this build lacks. It then calls
/// [`attention::set_lossy_attention`] at job start and
/// `set_lossy_attention(LossyAttentionOptIns::OFF)` at job end. Calls the kernel cannot serve keep
/// FlashAttention / the budgeted path, counted in [`attention::AttentionPathCounts`]'s `int8` /
/// `sol`, `int8_refusals` / `sol_refusals` and `lossy_adapted`.
#[cfg(feature = "media")]
pub mod attention {
    pub use candle_gen_catalog::media::fused_attention::{
        attention_path_counts, flash_attention_enabled, lossy_attention,
        set_flash_attention_enabled, set_lossy_attention, take_attention_path_counts,
        AttentionPathCounts, Int8AttentionConfig, Int8RefusalCounts, KCentering, LossyAdaptCounts,
        LossyAttentionOptIns, LossyAttentionRefusal, LossyOperandAdapt, PvPrecision, SolConfig,
        SolRefusalCounts, SolSelection, FLASH_ATTN_COMPILED, INT8_ATTN_COMPILED, SOL_ATTN_COMPILED,
    };
    pub use candle_gen_catalog::{
        admit_lossy_attention, shared_attention_routing, LossyServe, SharedAttentionRouting,
        SHARED_ATTENTION_ROUTING,
    };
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

/// Descriptor-less provider memory routes that the CUDA bundle intentionally reconciles outside
/// the ordinary generator registry.
#[cfg(feature = "media")]
pub use candle_gen_catalog::{BespokeMemoryRouteWaiver, BESPOKE_MEMORY_ROUTE_WAIVERS};

/// The advanced quant tiers this CUDA runtime surfaces beyond affine `Q4`/`Q8` — the NVFP4 FP4
/// tensor-core tier (epic 11037, sc-11042 Option A) on consumer Blackwell `sm_120`. Re-exported from
/// the media catalog so a product/worker reads the served tier off the runtime bundle; empty when the
/// bundle is built without the media graph. See [`candle_gen_catalog::nvfp4_quant_tiers`].
#[cfg(feature = "media")]
pub use candle_gen_catalog::nvfp4_quant_tiers;

/// Platform label for this bundle; matches `RuntimeCatalog::platform`.
pub const PLATFORM: &str = "cuda";
/// The single tensor backend every media, LLM, and snapshot-preparer provider in this bundle uses.
pub const BACKEND: &str = "candle";
/// The single tensor backend of this bundle's audio lane (sc-12901,
/// `docs/architecture/audio-backend-strategy.md`). Audio is Candle-native on every platform, so
/// here it matches `BACKEND`; the lane is still composed through the catalog's dedicated audio
/// section, owned by the audio composition root (`candle-audio-catalog`, sc-12835) rather than
/// `candle-gen-catalog`, and shipped under the additive `audio` feature.
pub const AUDIO_BACKEND: &str = "candle";
/// Target triples this bundle is supported on.
pub const SUPPORTED_TARGET_TRIPLES: &[&str] =
    &["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"];
/// Native (non-Cargo) prerequisites required to build and run this bundle.
pub const NATIVE_PREREQUISITES: &[&str] = &["NVIDIA CUDA toolkit", "supported NVIDIA driver"];

#[cfg(feature = "media")]
fn load_starvector_1b(spec: &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
    let text_registry = candle_llm::cuda_text_registry()
        .map_err(|err| gen_core::Error::Msg(format!("candle cuda text registry: {err}")))?;
    runtime_catalog::starvector::load_from_text_registry(
        runtime_catalog::starvector::descriptor_candle_1b(),
        &text_registry,
        runtime_catalog::starvector::CANDLE_STARVECTOR_1B_LLM_ID,
        spec,
    )
}

#[cfg(feature = "media")]
fn load_starvector_8b(spec: &gen_core::LoadSpec) -> gen_core::Result<Box<dyn gen_core::Generator>> {
    let text_registry = candle_llm::cuda_text_registry()
        .map_err(|err| gen_core::Error::Msg(format!("candle cuda text registry: {err}")))?;
    runtime_catalog::starvector::load_from_text_registry(
        runtime_catalog::starvector::descriptor_candle_8b(),
        &text_registry,
        runtime_catalog::starvector::CANDLE_STARVECTOR_8B_LLM_ID,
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
            .register_route(runtime_catalog::starvector::route_candle_8b(
                load_starvector_8b,
            ))
            .build()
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
/// with, that provider's own NVFP4 gate, then the device gate. A product asks before it downloads
/// weight shards or registers a snapshot as NVFP4. Reads only `config.json` (or a GGUF header).
pub fn text_nvfp4_support(spec: &core_llm::LoadSpec) -> core_llm::FeatureSupport {
    match candle_llm::cuda_text_registry() {
        Ok(registry) => candle_llm::nvfp4_support(&registry, spec),
        Err(error) => core_llm::FeatureSupport::unavailable(format!(
            "nvfp4: the CUDA text registry did not compose: {error}"
        )),
    }
}

/// Build the complete validated CUDA runtime composition.
pub fn catalog() -> runtime_catalog::Result<RuntimeCatalog> {
    #[cfg(feature = "audio")]
    {
        RuntimeCatalog::try_new_with_audio(
            PLATFORM,
            BACKEND,
            media_registry(),
            candle_llm::cuda_text_registry(),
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
            candle_llm::cuda_text_registry(),
            candle_llm::snapshot_preparer_registry(),
        )
    }
}

/// Platform export options for the CUDA Candle bundle (`SW-6980`, `REG-3`).
pub fn export_assembly_options() -> runtime_catalog::ExportAssemblyOptions {
    #[cfg_attr(not(any(feature = "media", feature = "audio")), allow(unused_mut))]
    let mut options =
        runtime_catalog::ExportAssemblyOptions::new(gen_core::export::FEATURE_SET_CANDLE_CUDA);
    #[cfg(feature = "media")]
    {
        options.advanced_quant_tiers = nvfp4_quant_tiers().to_vec();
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

/// Export the canonical `sga.capabilities/2` build product from this linked CUDA runtime catalog
/// (`SW-6980`, `REG-3`).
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

    /// AC (sc-22661 / epic SC-22657 E1+E2): every generator registered in the CUDA bundle publishes
    /// a contract surface whose byte decomposition is honest and whose architecture axes are not
    /// fabricated.
    ///
    /// This is the epic's registry-wide acceptance skeleton on the shipped CUDA registry. Surfaces
    /// are built weights-free — the registry names the sentinel snapshot
    /// `/__sceneworks_memory_contract_surface__`, which is not on disk — so every provider here
    /// lands on the walk's Candle arm, where `MemoryArchitectureFacts::default()` is the required
    /// state and an axis declared with no component config to read was inferred from the provider
    /// id.
    ///
    /// The walk's **materialized** arm is deliberately not driven here: it needs a per-provider
    /// snapshot fixture, `candle-gen-catalog` owns those and runs that half over the same
    /// composition on a lane that needs no accelerator. This bundle's job is to prove the *shipped
    /// CUDA* set is composed and honest, not to rebuild fixtures.
    #[cfg(feature = "media")]
    #[test]
    fn every_registered_contract_surface_publishes_honest_facts() {
        let registry = super::memory_contract_surface_registry()
            .expect("the CUDA bundle composes a contract-surface registry");
        let coverage =
            gen_core_testkit::memory_contract_surface_registry_facts_conformance(&registry, None);
        assert!(
            coverage.surfaces_checked > 0,
            "the CUDA bundle must publish contract surfaces for the facts walk to check"
        );
    }

    #[cfg(feature = "media")]
    #[test]
    fn bundle_exposes_host_only_moss_edit_admission() {
        use super::gen_core::{
            moss_image::MossImageVariant, moss_image_edit::MossImageEditInputs, GenerationRequest,
            LoadSpec, WeightsSource,
        };
        let peak: fn(
            MossImageVariant,
            &LoadSpec,
            &GenerationRequest,
            MossImageEditInputs<'_>,
        ) -> super::gen_core::Result<u64> =
            super::providers::moss_image::memory_strategy::edit_request_peak;
        // Empty references fail before any asset or device dispatch through the consumer path.
        assert!(peak(
            MossImageVariant::Base,
            &LoadSpec::new(WeightsSource::Dir("unused-cold-moss-edit".into())),
            &GenerationRequest::default(),
            MossImageEditInputs::default(),
        )
        .is_err());
    }

    #[cfg(feature = "media")]
    #[test]
    fn bundle_exposes_engine_id_vae_geometry() {
        let tiling: super::gen_core::tiling::VaeTiling =
            super::vae_tiling("bernini").expect("modelled video id");
        assert_eq!(tiling.full_res_channels, 96);
        assert!(tiling.causal_temporal);
        assert_eq!(
            super::conservative_video_decode_memory_profile("bernini", 64, 64, 9).map(|profile| (
                profile.working_set_bytes(),
                profile.resident_decoder_bytes_included(),
            )),
            Some((265_830_400, 0))
        );

        let svd = super::vae_tiling("svd_xt").expect("SVD decode geometry");
        assert_eq!(svd, super::providers::svd::ProviderVae::VAE_TILING);
        assert_eq!(svd.full_res_channels, 256);
        assert_eq!(svd.writable_frame_cap(576, 1024), 14);
        assert_eq!(svd.writable_frame_cap(1024, 576), 14);
        assert_eq!(
            super::conservative_video_decode_memory_profile("svd_xt", 1024, 576, 25),
            None,
            "the exact tiling geometry must not imply a budget-independent SVD peak profile"
        );
    }

    #[test]
    fn smoke_catalog_is_explicit_and_machine_readable() {
        let snapshot = super::catalog().unwrap().snapshot();
        assert_eq!(snapshot.platform, "cuda");
        assert_eq!(snapshot.backend, "candle");
        #[cfg(feature = "media")]
        assert!(snapshot.generator_ids.len() > 40);
        #[cfg(not(feature = "media"))]
        assert!(snapshot.generator_ids.is_empty());
        assert_eq!(
            snapshot.text_llm_ids,
            [
                "candle-llama",
                "candle-llava",
                "candle-starvector-1b",
                "candle-starvector-8b",
            ]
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
        assert_eq!(snapshot.to_json()["platform"], "cuda");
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
            super::llm::cuda_text_registry(),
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

    /// The CUDA bundle surfaces the NVFP4 FP4 tier (epic 11037, sc-11042 Option A). Pins the
    /// platform difference vs. the CPU/MLX runtimes, which do not (no FP4 hardware / no compute win).
    #[cfg(feature = "media")]
    #[test]
    fn cuda_bundle_surfaces_nvfp4_tier() {
        use super::gen_core::Quant;
        assert_eq!(super::nvfp4_quant_tiers(), &[Quant::Nvfp4]);
    }

    #[cfg(feature = "media")]
    #[test]
    fn cuda_bundle_reexports_the_exact_bespoke_memory_route_waiver() {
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
        let registry = super::media_registry().expect("CUDA media registry");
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
                "waived route {:?} has a generator registration in the CUDA bundle after all",
                waiver.provider_id
            );
            assert!(
                registry
                    .memory_strategy_registrations()
                    .all(|registration| registration.provider_id != waiver.provider_id),
                "waived route {:?} has a memory-strategy registration in the CUDA bundle after all",
                waiver.provider_id
            );
        }
    }

    #[test]
    fn llm_descriptors_and_capabilities_export_expose_lora_adapter_support() {
        let catalog = super::catalog().expect("CUDA bundle catalog");
        let by_id: std::collections::BTreeMap<String, bool> = catalog
            .text()
            .registrations()
            .map(|registration| {
                let descriptor = (registration.descriptor)();
                (descriptor.id, descriptor.capabilities.supports_lora_adapter)
            })
            .collect();
        assert_eq!(by_id.get("candle-llama").copied(), Some(true));
        assert_eq!(by_id.get("candle-llava").copied(), Some(false));
        assert_eq!(by_id.get("candle-starvector-1b").copied(), Some(false));
        assert_eq!(by_id.get("candle-starvector-8b").copied(), Some(false));

        let export = super::capabilities_export().expect("CUDA bundle capabilities export");
        assert!(
            export.llm_models["candle-llama"]
                .capabilities
                .supports_lora_adapter
        );
        assert!(
            !export.llm_models["candle-llava"]
                .capabilities
                .supports_lora_adapter
        );
        assert!(
            !export.llm_models["candle-starvector-1b"]
                .capabilities
                .supports_lora_adapter
        );
        assert!(
            !export.llm_models["candle-starvector-8b"]
                .capabilities
                .supports_lora_adapter
        );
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

    /// SW-6980 (`REG-3`, `AC1`): the live CUDA runtime's `sga.capabilities/2` export matches the
    /// hardware-free hosted CUDA descriptor-only registry byte-for-byte, and reports
    /// `has_memory_behavior == true` on every CUDA-gated behavior-bearing route (non-CUDA branch
    /// parity is additionally pinned by `candle-gen-catalog`'s source+runtime test and
    /// `runtime-cpu`'s hosted `candle-cuda` export test).
    #[cfg(all(feature = "media", feature = "audio"))]
    #[test]
    fn live_cuda_export_matches_hosted_descriptor_only_cuda_export() {
        let live = super::capabilities_export().expect("live runtime-cuda export");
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
            "bernini",
            "bernini_renderer",
            "ltx_2_3_distilled",
            "ltx_2_5_distilled",
            "minimax_h3",
            "minimax_h3_image",
            "wan2_2_ti2v_5b",
            "wan2_2_t2v_14b",
            "wan2_2_i2v_14b",
        ] {
            assert!(
                live.routes[route_id].memory.has_memory_behavior,
                "live runtime-cuda export must report has_memory_behavior=true for `{route_id}`"
            );
        }
        let descriptor_media = candle_gen_catalog::register_cuda_descriptor_providers(
            super::gen_core::ProviderRegistryBuilder::new(),
        )
        .register_route(runtime_catalog::starvector::route_candle_1b(
            runtime_catalog::starvector::unavailable_loader,
        ))
        .register_route(runtime_catalog::starvector::route_candle_8b(
            runtime_catalog::starvector::unavailable_loader,
        ))
        .build();
        let descriptor_catalog = super::RuntimeCatalog::try_new_with_audio(
            super::PLATFORM,
            super::BACKEND,
            descriptor_media,
            super::llm::cuda_descriptor_text_registry(),
            super::llm::snapshot_preparer_registry(),
            super::audio_lane(),
        )
        .expect("hosted cuda descriptor catalog");
        let hosted = descriptor_catalog.capabilities_export(&super::export_assembly_options());
        assert_eq!(
            live.to_canonical_json_bytes().unwrap(),
            hosted.to_canonical_json_bytes().unwrap(),
            "live CUDA runtime export must match hosted descriptor-only CUDA export byte-for-byte"
        );
    }
}
