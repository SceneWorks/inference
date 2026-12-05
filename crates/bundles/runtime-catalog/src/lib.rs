//! Validated, machine-readable composition shared by the named inference runtime bundles.
//!
//! This crate is tensor-neutral. Platform bundles supply their explicit media, LLM, and snapshot
//! preparation registries; [`RuntimeCatalog::try_new`] validates that the composition belongs to
//! the declared backend before a product can use it.

pub use core_llm;
pub use gen_core;
pub use gen_core::memory_strategy;
pub use gen_core::tiling::VideoDecodeMemoryProfile;

pub mod export;
pub mod reconcile;
pub mod starvector;
pub use export::{
    assemble_capabilities_export, run_export_cli, run_export_cli_with_args,
    verify_catalog_against_export, ExportAssemblyOptions, ExportCliTarget,
};

use core_llm::{SnapshotPreparerRegistry, TextLlmRegistry};
use gen_core::{
    ConditioningKind, Modality, ModelDescriptor, ProviderRegistry, Quant, TrainerDescriptor,
};

/// Failure to construct a supported runtime composition.
#[derive(Debug)]
pub struct RuntimeCatalogError {
    message: String,
}

impl RuntimeCatalogError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl std::fmt::Display for RuntimeCatalogError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for RuntimeCatalogError {}

pub type Result<T> = std::result::Result<T, RuntimeCatalogError>;

/// The bundle's audio-lane declaration, as supplied by a platform bundle to
/// [`RuntimeCatalog::try_new_with_audio`] (sc-12835): the lane's single tensor backend, its
/// audio provider registry — generators plus voice embedders and audio transforms (built by the
/// audio composition root, `candle-audio-catalog`), and the snapshot-preparer registry that
/// prepares audio model
/// weights on that backend.
///
/// The preparers ride **in the lane**, not in the bundle's main preparer registry, because the
/// main registry stays strictly single-backend on the bundle's own backend: on `runtime-macos`
/// (mlx) the candle audio preparer would otherwise be unplaceable, and audio snapshots could not
/// be prepared on macOS at all (audio-backend-strategy.md, "Consequences"). On the candle bundles
/// the lane carries the same candle preparer as the main registry — redundant but uniform, so a
/// consumer prepares audio snapshots through `catalog.audio_preparers()` identically everywhere.
pub struct AudioLane {
    /// The single tensor backend every provider in the lane must use — `"candle"` on all three
    /// bundles under the sc-12901 strategy.
    pub backend: &'static str,
    /// The lane's provider registry (generators + voice embedders + audio transforms; validated).
    pub generators: gen_core::Result<ProviderRegistry>,
    /// The lane's snapshot-preparer registry (non-empty; every preparer on `backend`).
    pub preparers: core_llm::Result<SnapshotPreparerRegistry>,
}

/// The bundle's validated audio lane: an explicit provider registry + snapshot-preparer registry
/// validated against the lane's **own** declared backend, which may differ from the bundle's
/// media backend.
///
/// Audio is the one sanctioned exception to "one tensor backend per bundle" (sc-12901,
/// `docs/architecture/audio-backend-strategy.md`): audio generation is Candle-native on every
/// platform, so the `mlx` macOS bundle carries its audio providers on `candle`. The exception is
/// scoped — the audio section carries **audio-shaped providers only** (generators, voice embedders,
/// and audio transforms — the merged audio contracts, no new trait) plus the lane's own preparers,
/// and every other provider kind plus the media registry remain strictly single-backend.
struct AudioSection {
    backend: &'static str,
    registry: ProviderRegistry,
    preparers: SnapshotPreparerRegistry,
}

/// The complete, validated provider composition for one named runtime bundle.
pub struct RuntimeCatalog {
    platform: &'static str,
    backend: &'static str,
    media: ProviderRegistry,
    text: TextLlmRegistry,
    preparers: SnapshotPreparerRegistry,
    audio: Option<AudioSection>,
}

impl RuntimeCatalog {
    /// Construct and validate a platform catalog from explicit backend registries, with no audio
    /// lane declared.
    pub fn try_new(
        platform: &'static str,
        backend: &'static str,
        media: gen_core::Result<ProviderRegistry>,
        text: core_llm::Result<TextLlmRegistry>,
        preparers: core_llm::Result<SnapshotPreparerRegistry>,
    ) -> Result<Self> {
        Self::build(platform, backend, media, text, preparers, None)
    }

    /// Construct and validate a platform catalog that also declares an audio lane.
    ///
    /// `audio.backend` is the single tensor backend every provider in the audio registry must
    /// use. It may equal the bundle's media `backend` (the Candle bundles) or differ from it (the
    /// `mlx` macOS bundle carrying `candle` audio) — the sanctioned cross-backend seam described
    /// by [`Self::audio_backend`] and `docs/architecture/audio-backend-strategy.md`. The audio
    /// registry admits only audio-shaped kinds (generators, voice embedders, audio transforms);
    /// registering an image/text/trainer/captioner provider in it fails validation, and the lane
    /// must carry at least one snapshot preparer on the audio backend so audio model weights are
    /// preparable on every platform (sc-12835).
    pub fn try_new_with_audio(
        platform: &'static str,
        backend: &'static str,
        media: gen_core::Result<ProviderRegistry>,
        text: core_llm::Result<TextLlmRegistry>,
        preparers: core_llm::Result<SnapshotPreparerRegistry>,
        audio: AudioLane,
    ) -> Result<Self> {
        let audio_registry = audio.generators.map_err(|error| {
            RuntimeCatalogError::new(format!("{platform} audio catalog: {error}"))
        })?;
        let audio_preparers = audio.preparers.map_err(|error| {
            RuntimeCatalogError::new(format!("{platform} audio snapshot catalog: {error}"))
        })?;
        Self::build(
            platform,
            backend,
            media,
            text,
            preparers,
            Some(AudioSection {
                backend: audio.backend,
                registry: audio_registry,
                preparers: audio_preparers,
            }),
        )
    }

    fn build(
        platform: &'static str,
        backend: &'static str,
        media: gen_core::Result<ProviderRegistry>,
        text: core_llm::Result<TextLlmRegistry>,
        preparers: core_llm::Result<SnapshotPreparerRegistry>,
        audio: Option<AudioSection>,
    ) -> Result<Self> {
        let catalog = Self {
            platform,
            backend,
            media: media.map_err(|error| {
                RuntimeCatalogError::new(format!("{platform} media catalog: {error}"))
            })?,
            text: text.map_err(|error| {
                RuntimeCatalogError::new(format!("{platform} LLM catalog: {error}"))
            })?,
            preparers: preparers.map_err(|error| {
                RuntimeCatalogError::new(format!("{platform} snapshot catalog: {error}"))
            })?,
            audio,
        };
        catalog.validate()?;
        Ok(catalog)
    }

    /// The bundle's platform label, e.g. `"macos"`, `"ios"`, `"cuda"`, `"cpu"`.
    pub fn platform(&self) -> &'static str {
        self.platform
    }

    /// The single tensor backend every media, LLM, and snapshot-preparer provider in this
    /// catalog belongs to, e.g. `"mlx"` or `"candle"`. Enforced by `try_new`. The audio lane
    /// (when declared) carries its own single backend — see [`Self::audio_backend`].
    pub fn backend(&self) -> &'static str {
        self.backend
    }

    /// The validated media provider registry — generators, trainers, captioners, and
    /// image/text embedders. Load by id through the registry's `load_*` methods.
    pub fn media(&self) -> &ProviderRegistry {
        &self.media
    }

    /// The validated text-LLM provider registry (streaming, cancellable, multimodal).
    pub fn text(&self) -> &TextLlmRegistry {
        &self.text
    }

    /// The validated snapshot-preparer registry for this backend.
    pub fn preparers(&self) -> &SnapshotPreparerRegistry {
        &self.preparers
    }

    /// The single tensor backend of the audio lane, when this bundle declares one — e.g.
    /// `"candle"` on every platform under the sc-12901 audio backend strategy. `None` means the
    /// bundle ships no audio lane (e.g. an LLM-only composition profile).
    pub fn audio_backend(&self) -> Option<&'static str> {
        self.audio.as_ref().map(|audio| audio.backend)
    }

    /// The validated audio provider registry (generators + voice embedders + audio transforms +
    /// transcribers), when this bundle declares an audio lane. Audio generators use the ordinary
    /// generator contract; load by id through this registry's `load` / `load_voice_embedder` /
    /// `load_audio_transform` / `load_transcriber` methods.
    pub fn audio(&self) -> Option<&ProviderRegistry> {
        self.audio.as_ref().map(|audio| &audio.registry)
    }

    /// The audio lane's validated snapshot-preparer registry, when this bundle declares an audio
    /// lane — every preparer on the **audio** backend ([`Self::audio_backend`]). Prepare audio
    /// model snapshots through this registry: on `runtime-macos` the main [`Self::preparers`]
    /// registry is mlx-only and cannot prepare candle audio weights (sc-12835).
    pub fn audio_preparers(&self) -> Option<&SnapshotPreparerRegistry> {
        self.audio.as_ref().map(|audio| &audio.preparers)
    }

    /// Every media [`gen_core::RouteRecord`] registered via `register_route`.
    pub fn route_records(&self) -> &[gen_core::RouteRecord] {
        self.media.route_records()
    }

    /// Every audio-lane [`gen_core::RouteRecord`] registered via `register_route`.
    pub fn audio_route_records(&self) -> &[gen_core::RouteRecord] {
        self.audio
            .as_ref()
            .map_or(&[], |audio| audio.registry.route_records())
    }

    /// Look up a registered [`gen_core::RouteRecord`] across media and audio lanes in `O(log N)`.
    pub fn route_record(&self, id: &str) -> Option<&gen_core::RouteRecord> {
        self.media.route_record(id).or_else(|| {
            self.audio
                .as_ref()
                .and_then(|a| a.registry.route_record(id))
        })
    }

    /// Price a compiled [`gen_core::RenderPlan`] for registered route `id` across media and audio
    /// lanes, automatically invoking whole-chain pricing ([`gen_core::price_composed_chained_plan`])
    /// when `chained_denoise_passes` is active (`SW-7047`, `ADM-3`).
    pub fn price_render_plan(
        &self,
        id: &str,
        plan: &gen_core::RenderPlan,
        request: &gen_core::GenerationRequest,
        profile: &gen_core::ChainedPlanPricingProfile,
    ) -> gen_core::Result<gen_core::ChainedPlanLiveSetPricing> {
        if self.media.feature_route_structure(id).is_some() {
            return self.media.price_render_plan(id, plan, request, profile);
        }
        if let Some(audio) = &self.audio {
            if audio.registry.feature_route_structure(id).is_some() {
                return audio.registry.price_render_plan(id, plan, request, profile);
            }
        }
        Err(gen_core::Error::Unsupported(format!(
            "runtime catalog route '{id}' is not registered for render-plan pricing"
        )))
    }

    /// Admit a compiled [`gen_core::RenderPlan`] for registered route `id` against `budget` using
    /// whole-chain pricing and equivalent-only rung selection ([`gen_core::admit_composed_chained_plan`],
    /// `SW-7047`, `ADM-3`, `DEC-8`).
    #[allow(clippy::too_many_arguments)]
    pub fn admit_render_plan<F>(
        &self,
        id: &str,
        spec: Option<&gen_core::LoadSpec>,
        plan: &gen_core::RenderPlan,
        request: &gen_core::GenerationRequest,
        profile: &gen_core::ChainedPlanPricingProfile,
        budget: gen_core::MemoryBudget,
        limits: &gen_core::WholeJobWorkLimits,
        build_equivalent_invocation: F,
    ) -> gen_core::Result<gen_core::ChainedPlanAdmissionReceipt>
    where
        F: FnMut(
            &gen_core::DiscoveredEquivalentMeasure,
        ) -> Option<(gen_core::FeatureInvocation, String)>,
    {
        if self.media.feature_route_structure(id).is_some() {
            return self.media.admit_render_plan(
                id,
                spec,
                plan,
                request,
                profile,
                budget,
                limits,
                build_equivalent_invocation,
            );
        }
        if let Some(audio) = &self.audio {
            if audio.registry.feature_route_structure(id).is_some() {
                return audio.registry.admit_render_plan(
                    id,
                    spec,
                    plan,
                    request,
                    profile,
                    budget,
                    limits,
                    build_equivalent_invocation,
                );
            }
        }
        Err(gen_core::Error::Unsupported(format!(
            "runtime catalog route '{id}' is not registered for render-plan admission"
        )))
    }

    /// Assemble a versioned, hardware-free `sga.capabilities/2` capability export from this
    /// validated catalog (`SW-6980`, `REG-3`).
    pub fn capabilities_export(
        &self,
        options: &ExportAssemblyOptions,
    ) -> gen_core::export::CapabilitiesExportV2 {
        assemble_capabilities_export(self, options)
    }

    /// Verify that this authoritative linked catalog agrees with a `sga.capabilities/2` export,
    /// returning a typed [`gen_core::export::ExportDisagreementError`] on any mismatch (`REG-3`).
    pub fn verify_against_export(
        &self,
        expected: &gen_core::export::CapabilitiesExportV2,
        options: &ExportAssemblyOptions,
    ) -> std::result::Result<(), gen_core::export::ExportDisagreementError> {
        verify_catalog_against_export(self, expected, options)
    }

    /// Return a stable, serializable inventory without loading model weights.
    pub fn snapshot(&self) -> RuntimeCatalogSnapshot {
        let mut routes = std::collections::BTreeMap::new();
        for record in self.media.route_records() {
            routes.insert(
                record.route_id.to_string(),
                RouteCapabilitySnapshot::from_route_record(record),
            );
        }
        if let Some(audio) = &self.audio {
            for record in audio.registry.route_records() {
                routes.insert(
                    record.route_id.to_string(),
                    RouteCapabilitySnapshot::from_route_record(record),
                );
            }
        }
        RuntimeCatalogSnapshot {
            platform: self.platform.to_string(),
            backend: self.backend.to_string(),
            generator_ids: self
                .media
                .generator_descriptors()
                .iter()
                .map(|descriptor| descriptor.id.to_string())
                .collect(),
            generator_capabilities: self
                .media
                .generator_descriptors()
                .iter()
                .map(|descriptor| {
                    GeneratorCapabilitySnapshot::from_registry_descriptor(&self.media, descriptor)
                })
                .collect(),
            features: self.media.all_route_feature_applicability(),
            routes,
            transform_ids: self
                .media
                .transforms()
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            trainer_ids: self
                .media
                .trainers()
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            trainer_capabilities: self
                .media
                .trainers()
                .map(|registration| {
                    TrainerCapabilitySnapshot::from_descriptor(&(registration.descriptor)())
                })
                .collect(),
            captioner_ids: self
                .media
                .captioners()
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            image_embedder_ids: self
                .media
                .image_embedders()
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            text_embedder_ids: self
                .media
                .text_embedders()
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            text_llm_ids: self
                .text
                .registrations()
                .map(|registration| (registration.descriptor)().id)
                .collect(),
            snapshot_preparer_backends: self
                .preparers
                .registrations()
                .map(|registration| (registration.backend)().to_string())
                .collect(),
            audio_backend: self.audio_backend().map(str::to_string),
            audio_generator_ids: self
                .audio
                .iter()
                .flat_map(|audio| audio.registry.generators())
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            audio_generator_capabilities: self
                .audio
                .iter()
                .flat_map(|audio| {
                    audio.registry.generators().map(move |registration| {
                        GeneratorCapabilitySnapshot::from_registry_descriptor(
                            &audio.registry,
                            &(registration.descriptor)(),
                        )
                    })
                })
                .collect(),
            audio_voice_embedder_ids: self
                .audio
                .iter()
                .flat_map(|audio| audio.registry.voice_embedders())
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            audio_transform_ids: self
                .audio
                .iter()
                .flat_map(|audio| audio.registry.audio_transforms())
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            audio_transcriber_ids: self
                .audio
                .iter()
                .flat_map(|audio| audio.registry.transcribers())
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            audio_embedder_ids: self
                .audio
                .iter()
                .flat_map(|audio| audio.registry.audio_embedders())
                .map(|registration| (registration.descriptor)().id.to_string())
                .collect(),
            audio_snapshot_preparer_backends: self
                .audio
                .iter()
                .flat_map(|audio| audio.preparers.registrations())
                .map(|registration| (registration.backend)().to_string())
                .collect(),
        }
    }

    fn validate(&self) -> Result<()> {
        let mut errors = Vec::new();
        if self.platform.is_empty() {
            errors.push("runtime platform is empty".to_string());
        }
        if self.backend.is_empty() {
            errors.push("runtime backend is empty".to_string());
        }
        errors.extend(self.media.descriptor_conformance_errors());

        macro_rules! validate_media_backend {
            ($registrations:expr, $kind:literal) => {
                for registration in $registrations {
                    let descriptor = (registration.descriptor)();
                    if descriptor.backend != self.backend {
                        errors.push(format!(
                            "{} '{}' uses backend '{}' in the '{}' runtime",
                            $kind, descriptor.id, descriptor.backend, self.backend
                        ));
                    }
                }
            };
        }
        validate_media_backend!(self.media.generators(), "generator");
        // Audio generators never ride the media registry (sc-12835): the audio modality belongs
        // exclusively to the catalog's dedicated audio lane, whether or not this bundle declares
        // one — a media-registered audio model would dodge the lane's backend/preparer rules.
        for registration in self.media.generators() {
            let descriptor = (registration.descriptor)();
            if matches!(descriptor.modality, gen_core::Modality::Audio) {
                errors.push(format!(
                    "media generator '{}' declares Modality::Audio — audio generators belong to \
                     the audio lane, not the media registry",
                    descriptor.id
                ));
            }
        }
        validate_media_backend!(self.media.transforms(), "transform");
        validate_media_backend!(self.media.trainers(), "trainer");
        validate_media_backend!(self.media.captioners(), "captioner");
        validate_media_backend!(self.media.image_embedders(), "image embedder");
        validate_media_backend!(self.media.text_embedders(), "text embedder");
        validate_media_backend!(self.media.refmod_extractors(), "refmod extractor");

        for registration in self.text.registrations() {
            let descriptor = (registration.descriptor)();
            if descriptor.id.is_empty()
                || descriptor.family.is_empty()
                || descriptor.backend.is_empty()
            {
                errors.push("LLM descriptor contains an empty identity field".to_string());
            }
            if descriptor.backend != self.backend {
                errors.push(format!(
                    "LLM '{}' uses backend '{}' in the '{}' runtime",
                    descriptor.id, descriptor.backend, self.backend
                ));
            }
        }

        if self.preparers.registrations().len() == 0 {
            errors.push("runtime has no snapshot preparer".to_string());
        }
        for registration in self.preparers.registrations() {
            let backend = (registration.backend)();
            if backend != self.backend {
                errors.push(format!(
                    "snapshot preparer '{backend}' is in the '{}' runtime",
                    self.backend
                ));
            }
        }

        if let Some(audio) = &self.audio {
            self.validate_audio(audio, &mut errors);
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(RuntimeCatalogError::new(errors.join("; ")))
        }
    }

    /// Validate the declared audio lane (sc-12901, tightened by sc-12835). The audio section is
    /// the one sanctioned cross-backend seam, so its rules are deliberately tighter than "any
    /// backend goes":
    ///
    /// - the audio backend is declared and non-empty;
    /// - every audio generator's descriptor belongs to the **audio** backend (single backend per
    ///   lane, exactly like the media invariant — just against the audio lane's own declaration);
    /// - every audio generator advertises [`gen_core::Modality::Audio`] (sc-12834/sc-12835) — the
    ///   lane exists for the audio modality, not as a side door for cross-backend image/video
    ///   providers (the media registry symmetrically forbids `Modality::Audio`, see `validate`);
    /// - the audio registry admits only audio-shaped kinds — generators, voice embedders,
    ///   audio transforms, and transcribers (audio→text ASR, sc-12850), each on the audio backend;
    ///   the image/text/trainer/captioner kinds may not ride in through the audio seam;
    /// - audio generator ids and feature-route ids do not collide with media generator or
    ///   feature-route ids (consumers key loads by id across both registries, and
    ///   `sga.capabilities/2` merges media and audio `feature_routes` into one map);
    /// - the audio registry passes the same weights-free descriptor conformance sweep as media,
    ///   with every message prefixed `audio:` so a sweep failure names its registry;
    /// - the lane carries at least one snapshot preparer, and every one is on the **audio**
    ///   backend — audio model weights must be preparable on every platform, including the mlx
    ///   macOS bundle whose main preparer registry cannot carry the candle preparer (sc-12835).
    fn validate_audio(&self, audio: &AudioSection, errors: &mut Vec<String>) {
        if audio.backend.is_empty() {
            errors.push("runtime audio backend is empty".to_string());
        }
        errors.extend(
            audio
                .registry
                .descriptor_conformance_errors()
                .into_iter()
                .map(|error| format!("audio: {error}")),
        );

        for registration in audio.registry.generators() {
            let descriptor = (registration.descriptor)();
            if descriptor.backend != audio.backend {
                errors.push(format!(
                    "audio generator '{}' uses backend '{}' in the '{}' audio lane",
                    descriptor.id, descriptor.backend, audio.backend
                ));
            }
            if !matches!(descriptor.modality, gen_core::Modality::Audio) {
                errors.push(format!(
                    "audio generator '{}' declares modality {:?} — audio-lane providers must \
                     declare Modality::Audio",
                    descriptor.id, descriptor.modality
                ));
            }
            if self
                .media
                .generators()
                .any(|media| (media.descriptor)().id == descriptor.id)
            {
                errors.push(format!(
                    "audio generator '{}' collides with a media generator id",
                    descriptor.id
                ));
            }
        }

        let media_feature_route_ids: std::collections::BTreeSet<&str> = self
            .media
            .feature_route_registrations()
            .map(|registration| registration.route_id)
            .collect();
        for registration in audio.registry.feature_route_registrations() {
            if media_feature_route_ids.contains(registration.route_id) {
                errors.push(format!(
                    "audio feature route '{}' collides with a media feature route id",
                    registration.route_id
                ));
            }
        }

        // The audio lane admits generators plus the two audio-shaped provider kinds the epic's
        // later slices need — voice embedders (voice-cloning identity, sc-12838) and audio
        // transforms (non-prompt audio→audio, sc-12839) — each on the audio backend. The
        // image/text/trainer/captioner kinds remain forbidden (they belong in a media family).
        for registration in audio.registry.voice_embedders() {
            let descriptor = (registration.descriptor)();
            if descriptor.backend != audio.backend {
                errors.push(format!(
                    "audio voice embedder '{}' uses backend '{}' in the '{}' audio lane",
                    descriptor.id, descriptor.backend, audio.backend
                ));
            }
        }
        for registration in audio.registry.audio_transforms() {
            let descriptor = (registration.descriptor)();
            if descriptor.backend != audio.backend {
                errors.push(format!(
                    "audio transform '{}' uses backend '{}' in the '{}' audio lane",
                    descriptor.id, descriptor.backend, audio.backend
                ));
            }
        }
        // Transcribers (audio→text, the Captioner-analog kind, sc-12850) are the fourth admitted
        // audio-shaped kind: a Transcriber consumes an AudioTrack on the candle audio backend, so it
        // rides the lane exactly like the generators, voice embedders, and audio transforms — NOT
        // the media registry where captioners (image→text on the media backend) surface.
        for registration in audio.registry.transcribers() {
            let descriptor = (registration.descriptor)();
            if descriptor.backend != audio.backend {
                errors.push(format!(
                    "audio transcriber '{}' uses backend '{}' in the '{}' audio lane",
                    descriptor.id, descriptor.backend, audio.backend
                ));
            }
        }
        // Audio embedders (semantic audio-text joint-space retrieval, sc-12851) are the fifth
        // admitted audio-shaped kind: an AudioEmbedder consumes an AudioTrack on the candle audio
        // backend, so it rides the lane like the other audio kinds. It is the audio parallel of the
        // media image embedder — distinct from a voice embedder (speaker identity) — and lives on
        // the audio lane rather than the media registry because it consumes audio.
        for registration in audio.registry.audio_embedders() {
            let descriptor = (registration.descriptor)();
            if descriptor.backend != audio.backend {
                errors.push(format!(
                    "audio embedder '{}' uses backend '{}' in the '{}' audio lane",
                    descriptor.id, descriptor.backend, audio.backend
                ));
            }
        }

        let forbidden_kinds = [
            ("transform", audio.registry.transforms().count()),
            ("trainer", audio.registry.trainers().count()),
            ("captioner", audio.registry.captioners().count()),
            ("image embedder", audio.registry.image_embedders().count()),
            ("text embedder", audio.registry.text_embedders().count()),
            (
                "refmod extractor",
                audio.registry.refmod_extractors().count(),
            ),
        ];
        for (kind, count) in forbidden_kinds {
            if count != 0 {
                errors.push(format!(
                    "audio registry carries {count} {kind} registration(s) — the audio lane admits \
                     only generators, voice embedders, audio transforms, transcribers, and audio \
                     embedders"
                ));
            }
        }

        if audio.preparers.registrations().len() == 0 {
            errors.push("audio lane has no snapshot preparer".to_string());
        }
        for registration in audio.preparers.registrations() {
            let backend = (registration.backend)();
            if backend != audio.backend {
                errors.push(format!(
                    "audio snapshot preparer '{backend}' is in the '{}' audio lane",
                    audio.backend
                ));
            }
        }
    }
}

/// The parity-relevant, weights-free capability surface of one registered generator.
///
/// This is deliberately derived from [`ModelDescriptor`] every time the runtime snapshot is built.
/// Release tooling can therefore compare MLX and Candle catalogs without maintaining a second
/// hand-written capability table, and any descriptor change is visible in the serialized snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratorCapabilitySnapshot {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub modality: String,
    pub conditioning: Vec<String>,
    pub supports_lora: bool,
    pub supports_lokr: bool,
    pub supported_quants: Vec<String>,
    pub supports_preview: bool,
    pub supports_prompt_enhancement: bool,
    pub samplers: Vec<String>,
    pub schedulers: Vec<String>,
    pub supported_guidance_methods: Vec<String>,
    pub pag: Option<gen_core::PagCapability>,
    pub nag: Option<gen_core::NagCapability>,
    pub features: std::collections::BTreeMap<String, gen_core::FeatureApplicability>,
    /// Primary model defaults when registered via [`gen_core::RouteRecord`].
    pub defaults: Option<gen_core::RouteDefaults>,
    /// Primary product limits when registered via [`gen_core::RouteRecord`].
    pub limits: Option<gen_core::ProductLimits>,
}

/// Primary route defaults, product limits, and structural summary exported from a
/// [`gen_core::RouteRecord`] (`SW-6979`).
#[derive(Clone, Debug, PartialEq)]
pub struct RouteCapabilitySnapshot {
    pub route_id: String,
    pub family: String,
    pub backend: String,
    pub modality: String,
    pub defaults: gen_core::RouteDefaults,
    pub limits: gen_core::ProductLimits,
    pub seed_and_batch: gen_core::SeedAndBatchSemantics,
    pub json: serde_json::Value,
}

impl RouteCapabilitySnapshot {
    pub fn from_route_record(record: &gen_core::RouteRecord) -> Self {
        Self {
            route_id: record.route_id.to_string(),
            family: record.family.to_string(),
            backend: record.backend.to_string(),
            modality: modality_name(record.modality).to_string(),
            defaults: record.defaults.clone(),
            limits: record.limits.clone(),
            seed_and_batch: record.seed_and_batch.clone(),
            json: record.to_json(),
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        self.json.clone()
    }
}

impl GeneratorCapabilitySnapshot {
    pub fn from_descriptor(descriptor: &ModelDescriptor) -> Self {
        Self::from_descriptor_with_plan(descriptor, None)
    }

    pub fn from_descriptor_with_plan(
        descriptor: &ModelDescriptor,
        render_plan: Option<&gen_core::RenderPlanRegistration>,
    ) -> Self {
        let route =
            gen_core::FeatureRouteStructure::from_descriptor_and_plan(descriptor, render_plan);
        let features = gen_core::FeatureRegistry::standard().evaluate_route(&route);
        Self::from_descriptor_and_features(descriptor, features, None, None)
    }

    pub fn from_registry_descriptor(
        registry: &ProviderRegistry,
        descriptor: &ModelDescriptor,
    ) -> Self {
        let features = registry.generator_feature_applicability(descriptor);
        let route = registry.route_record(descriptor.id);
        Self::from_descriptor_and_features(
            descriptor,
            features,
            route.map(|r| r.defaults.clone()),
            route.map(|r| r.limits.clone()),
        )
    }

    fn from_descriptor_and_features(
        descriptor: &ModelDescriptor,
        features: std::collections::BTreeMap<String, gen_core::FeatureApplicability>,
        defaults: Option<gen_core::RouteDefaults>,
        limits: Option<gen_core::ProductLimits>,
    ) -> Self {
        Self {
            id: descriptor.id.to_string(),
            family: descriptor.family.to_string(),
            backend: descriptor.backend.to_string(),
            modality: modality_name(descriptor.modality).to_string(),
            conditioning: descriptor
                .capabilities
                .conditioning
                .iter()
                .copied()
                .map(conditioning_name)
                .map(str::to_string)
                .collect(),
            supports_lora: descriptor.capabilities.supports_lora,
            supports_lokr: descriptor.capabilities.supports_lokr,
            supported_quants: descriptor
                .capabilities
                .supported_quants
                .iter()
                .copied()
                .map(quant_name)
                .map(str::to_string)
                .collect(),
            supports_preview: descriptor.capabilities.supports_preview,
            supports_prompt_enhancement: descriptor.capabilities.supports_prompt_enhancement,
            samplers: descriptor
                .capabilities
                .samplers
                .iter()
                .map(|value| (*value).to_string())
                .collect(),
            schedulers: descriptor
                .capabilities
                .schedulers
                .iter()
                .map(|value| (*value).to_string())
                .collect(),
            supported_guidance_methods: descriptor
                .capabilities
                .supported_guidance_methods
                .iter()
                .map(|value| (*value).to_string())
                .collect(),
            pag: descriptor.capabilities.pag.clone(),
            nag: descriptor.capabilities.nag,
            features,
            defaults,
            limits,
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        let features_json: serde_json::Map<String, serde_json::Value> = self
            .features
            .iter()
            .map(|(id, app)| (id.clone(), app.to_json()))
            .collect();
        let mut object = serde_json::json!({
            "id": self.id,
            "family": self.family,
            "backend": self.backend,
            "modality": self.modality,
            "conditioning": self.conditioning,
            "supports_lora": self.supports_lora,
            "supports_lokr": self.supports_lokr,
            "supported_quants": self.supported_quants,
            "supports_preview": self.supports_preview,
            "supports_prompt_enhancement": self.supports_prompt_enhancement,
            "samplers": self.samplers,
            "schedulers": self.schedulers,
            "supported_guidance_methods": self.supported_guidance_methods,
            "features": serde_json::Value::Object(features_json),
        });
        if let Some(nag) = &self.nag {
            object["nag"] = serde_json::to_value(nag).expect("NagCapability serializes");
        }
        if let Some(pag) = &self.pag {
            object["pag"] = serde_json::to_value(pag).expect("PagCapability serializes");
        }
        if let Some(defaults) = &self.defaults {
            object["defaults"] = serde_json::to_value(defaults).expect("RouteDefaults serializes");
        }
        if let Some(limits) = &self.limits {
            object["limits"] = serde_json::to_value(limits).expect("ProductLimits serializes");
        }
        object
    }
}

fn modality_name(modality: Modality) -> &'static str {
    match modality {
        Modality::Image => "image",
        Modality::Video => "video",
        Modality::Both => "both",
        Modality::Audio => "audio",
        Modality::Vector => "vector",
    }
}

fn conditioning_name(conditioning: ConditioningKind) -> &'static str {
    match conditioning {
        ConditioningKind::Reference => "reference",
        ConditioningKind::ReferenceRgba => "referenceRgba",
        ConditioningKind::ReferenceAudio => "referenceAudio",
        ConditioningKind::ReferenceVideo => "referenceVideo",
        ConditioningKind::AudioEdit => "audioEdit",
        ConditioningKind::AudioEditRegions => "audioEditRegions",
        ConditioningKind::VoiceEmbedding => "voiceEmbedding",
        ConditioningKind::MultiReference => "multiReference",
        ConditioningKind::ReduxRefs => "reduxRefs",
        ConditioningKind::Control => "control",
        ConditioningKind::Depth => "depth",
        ConditioningKind::Mask => "mask",
        ConditioningKind::Keyframe => "keyframe",
        ConditioningKind::VideoClip => "videoClip",
        ConditioningKind::ControlClip => "controlClip",
        ConditioningKind::VideoSync => "videoSync",
        ConditioningKind::ConversationHistory => "conversationHistory",
        ConditioningKind::RefModLatent => "refModLatent",
        ConditioningKind::GuideClip => "guideClip",
    }
}

fn quant_name(quant: Quant) -> &'static str {
    match quant {
        Quant::Q4 => "q4",
        Quant::Q8 => "q8",
        Quant::Nvfp4 => "nvfp4",
        Quant::Fp8Rowwise => "fp8r",
    }
}

/// The complete weights-free capability surface of one registered trainer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrainerCapabilitySnapshot {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub modality: String,
    pub supports_lora: bool,
    pub supports_lokr: bool,
    pub supports_control: bool,
    pub supports_full_finetune: bool,
    /// Most ordered reference images one instruction-edit training item may carry (sc-24161);
    /// `0` = the trainer refuses edit-pair datasets.
    pub max_reference_images: u32,
    /// Honors `TrainingConfig::weight_noise_sigma` (epic 2123 weight noising, sc-24826).
    pub supports_weight_noise: bool,
    /// Honors `TrainingConfig::depth_anchoring` (epic 2123 depth anchoring, sc-2125).
    pub supports_depth_anchoring: bool,
    /// Honors `TrainingConfig::gradient_noise_eta` / `gradient_noise_gamma` (epic 2123 annealed
    /// gradient noise, sc-24827).
    pub supports_gradient_noise: bool,
    /// Honors `TrainingConfig::resolution_buckets` (epic 2123 multi-resolution buckets, sc-2127).
    pub supports_resolution_buckets: bool,
    /// Honors `TrainingConfig::subject_mask_loss` (epic 2123 subject-masked loss, sc-24828).
    pub supports_subject_mask_loss: bool,
    /// Honors `TrainingConfig::identity_loss` (epic 2123 ArcFace identity loss, sc-24831).
    pub supports_identity_loss: bool,
    /// Honors `TrainingConfig::face_landmark_loss` (epic 2123 FaceMesh landmark loss, sc-24831).
    pub supports_face_landmark_loss: bool,
    /// Honors `BodyLossesConfig::proportion` (epic 2123 ViTPose body-proportion loss, sc-24832).
    pub supports_body_proportion_loss: bool,
    /// Honors `BodyLossesConfig::shape` (epic 2123 HybrIK body-shape loss, sc-24832).
    pub supports_body_shape_loss: bool,
    /// Honors `BodyLossesConfig::normal` (epic 2123 Sapiens normal loss, sc-24832).
    pub supports_normal_loss: bool,
    /// Honors `TrainingConfig::vae_anchor` (epic 2123 VAE perceptual anchor, sc-24833).
    pub supports_vae_anchor_loss: bool,
    /// Honors `TrainingConfig::latent_lpips` (epic 2123 E-LatentLPIPS, sc-24833).
    pub supports_latent_lpips_loss: bool,
    /// Honors `TrainingConfig::training_adapter` (the frozen de-distill training adapter, sc-25213).
    pub supports_training_adapter: bool,
}

impl TrainerCapabilitySnapshot {
    fn from_descriptor(descriptor: &TrainerDescriptor) -> Self {
        Self {
            id: descriptor.id.to_string(),
            family: descriptor.family.to_string(),
            backend: descriptor.backend.to_string(),
            modality: modality_name(descriptor.modality).to_string(),
            supports_lora: descriptor.supports_lora,
            supports_lokr: descriptor.supports_lokr,
            supports_control: descriptor.supports_control,
            supports_full_finetune: descriptor.supports_full_finetune,
            max_reference_images: descriptor.max_reference_images,
            supports_weight_noise: descriptor.techniques.weight_noise,
            supports_depth_anchoring: descriptor.techniques.depth_anchoring,
            supports_gradient_noise: descriptor.techniques.gradient_noise,
            supports_resolution_buckets: descriptor.techniques.resolution_buckets,
            supports_subject_mask_loss: descriptor.techniques.subject_mask_loss,
            supports_identity_loss: descriptor.techniques.identity_loss,
            supports_face_landmark_loss: descriptor.techniques.face_landmark_loss,
            supports_body_proportion_loss: descriptor.techniques.body_proportion_loss,
            supports_body_shape_loss: descriptor.techniques.body_shape_loss,
            supports_normal_loss: descriptor.techniques.normal_loss,
            supports_vae_anchor_loss: descriptor.techniques.vae_anchor_loss,
            supports_latent_lpips_loss: descriptor.techniques.latent_lpips_loss,
            supports_training_adapter: descriptor.techniques.training_adapter,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "id": self.id,
            "family": self.family,
            "backend": self.backend,
            "modality": self.modality,
            "supports_lora": self.supports_lora,
            "supports_lokr": self.supports_lokr,
            "supports_control": self.supports_control,
            "supports_full_finetune": self.supports_full_finetune,
            "max_reference_images": self.max_reference_images,
            "supports_weight_noise": self.supports_weight_noise,
            "supports_depth_anchoring": self.supports_depth_anchoring,
            "supports_gradient_noise": self.supports_gradient_noise,
            "supports_resolution_buckets": self.supports_resolution_buckets,
            "supports_subject_mask_loss": self.supports_subject_mask_loss,
            "supports_identity_loss": self.supports_identity_loss,
            "supports_face_landmark_loss": self.supports_face_landmark_loss,
            "supports_body_proportion_loss": self.supports_body_proportion_loss,
            "supports_body_shape_loss": self.supports_body_shape_loss,
            "supports_normal_loss": self.supports_normal_loss,
            "supports_vae_anchor_loss": self.supports_vae_anchor_loss,
            "supports_latent_lpips_loss": self.supports_latent_lpips_loss,
            "supports_training_adapter": self.supports_training_adapter,
        })
    }
}

/// Stable, machine-readable provider inventory for release and product compatibility checks.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeCatalogSnapshot {
    /// The bundle's platform label (`"macos"` / `"ios"` / `"cuda"` / `"cpu"`).
    pub platform: String,
    /// The single backend every provider belongs to (`"mlx"` / `"candle"`).
    pub backend: String,
    /// Generator ids, in stable catalog order — each a `load` key.
    pub generator_ids: Vec<String>,
    /// Generator descriptor capabilities, in the same stable order as `generator_ids`.
    pub generator_capabilities: Vec<GeneratorCapabilitySnapshot>,
    /// Computed structural Feature applicability across all registered generators and conditioned
    /// routes in this catalog (`route_id -> feature_id -> FeatureApplicability`, SW-6938).
    pub features: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, gen_core::FeatureApplicability>,
    >,
    /// Primary route declarations, defaults, and product limits keyed by `route_id` (`SW-6979`).
    pub routes: std::collections::BTreeMap<String, RouteCapabilitySnapshot>,
    /// Standalone transform ids (empty at this release).
    pub transform_ids: Vec<String>,
    /// Trainer ids — each a `load_trainer` key.
    pub trainer_ids: Vec<String>,
    /// Trainer descriptor capabilities, in the same stable order as `trainer_ids`.
    pub trainer_capabilities: Vec<TrainerCapabilitySnapshot>,
    /// Captioner ids — each a `load_captioner` key.
    pub captioner_ids: Vec<String>,
    /// Image-embedder ids — each a `load_image_embedder` key.
    pub image_embedder_ids: Vec<String>,
    /// Text-embedder ids — each a `load_text_embedder` key.
    pub text_embedder_ids: Vec<String>,
    /// Text-LLM ids — each a `load_textllm` key on the text registry.
    pub text_llm_ids: Vec<String>,
    /// The backend of each registered snapshot preparer (all equal to `backend`).
    pub snapshot_preparer_backends: Vec<String>,
    /// The audio lane's single backend (`"candle"` under the sc-12901 strategy), or `None` when
    /// the bundle declares no audio lane. Additive field — absent lanes serialize as `null`.
    pub audio_backend: Option<String>,
    /// Audio generator ids, in stable catalog order — each a `load` key on the audio registry.
    /// Additive field — empty when the bundle declares no audio lane.
    pub audio_generator_ids: Vec<String>,
    /// Audio generator descriptor capabilities, in the same stable order as
    /// `audio_generator_ids`. Empty when the bundle declares no audio lane.
    pub audio_generator_capabilities: Vec<GeneratorCapabilitySnapshot>,
    /// Audio voice-embedder ids (voice-cloning identity, sc-12844), in stable catalog order —
    /// each a `load_voice_embedder` key on the audio registry. Additive field (sc-12844) — empty
    /// when the bundle declares no audio lane or ships no voice embedder.
    pub audio_voice_embedder_ids: Vec<String>,
    /// Audio transform ids (non-prompt audio→audio: voice conversion / stem separation /
    /// super-resolution, sc-12839), in stable catalog order — each a `load_audio_transform` key on
    /// the audio registry. Additive field (sc-12844) — empty when the bundle declares no audio lane
    /// or ships no audio transform.
    pub audio_transform_ids: Vec<String>,
    /// Audio transcriber ids (audio→text ASR, the Captioner-analog kind, sc-12850), in stable
    /// catalog order — each a `load_transcriber` key on the audio registry. A Transcriber rides the
    /// audio lane (candle backend) rather than the media registry where captioners surface, so it
    /// surfaces here beside the other audio-shaped kinds. Additive field (sc-12850) — empty when the
    /// bundle declares no audio lane or ships no transcriber.
    pub audio_transcriber_ids: Vec<String>,
    /// Audio embedder ids (semantic audio-text joint-space retrieval, CLAP-class, sc-12851), in
    /// stable catalog order — each a `load_audio_embedder` key on the audio registry. An
    /// AudioEmbedder is the audio parallel of the media image embedder (distinct from a voice
    /// embedder's speaker identity); it rides the audio lane because it consumes an AudioTrack.
    /// Additive field (sc-12851) — empty when the bundle declares no audio lane or ships no audio
    /// embedder.
    pub audio_embedder_ids: Vec<String>,
    /// The backend of each snapshot preparer carried **in the audio lane** (all equal to
    /// `audio_backend` — `"candle"` on every platform under the sc-12901 strategy). Additive
    /// field (sc-12835) — empty when the bundle declares no audio lane.
    pub audio_snapshot_preparer_backends: Vec<String>,
}

impl RuntimeCatalogSnapshot {
    /// JSON representation consumed by release tooling and external smoke projects.
    pub fn to_json(&self) -> serde_json::Value {
        let route_features: serde_json::Map<String, serde_json::Value> = self
            .features
            .iter()
            .map(|(route_id, feature_map)| {
                let per_feature: serde_json::Map<String, serde_json::Value> = feature_map
                    .iter()
                    .map(|(feature_id, app)| (feature_id.clone(), app.to_json()))
                    .collect();
                (route_id.clone(), serde_json::Value::Object(per_feature))
            })
            .collect();
        let routes_json: serde_json::Map<String, serde_json::Value> = self
            .routes
            .iter()
            .map(|(route_id, route)| (route_id.clone(), route.to_json()))
            .collect();
        serde_json::json!({
            "platform": self.platform,
            "backend": self.backend,
            "generator_ids": self.generator_ids,
            "generator_capabilities": self.generator_capabilities.iter().map(GeneratorCapabilitySnapshot::to_json).collect::<Vec<_>>(),
            "features": serde_json::Value::Object(route_features),
            "routes": serde_json::Value::Object(routes_json),
            "transform_ids": self.transform_ids,
            "trainer_ids": self.trainer_ids,
            "trainer_capabilities": self.trainer_capabilities.iter().map(TrainerCapabilitySnapshot::to_json).collect::<Vec<_>>(),
            "captioner_ids": self.captioner_ids,
            "image_embedder_ids": self.image_embedder_ids,
            "text_embedder_ids": self.text_embedder_ids,
            "text_llm_ids": self.text_llm_ids,
            "snapshot_preparer_backends": self.snapshot_preparer_backends,
            "audio_backend": self.audio_backend,
            "audio_generator_ids": self.audio_generator_ids,
            "audio_generator_capabilities": self.audio_generator_capabilities.iter().map(GeneratorCapabilitySnapshot::to_json).collect::<Vec<_>>(),
            "audio_voice_embedder_ids": self.audio_voice_embedder_ids,
            "audio_transform_ids": self.audio_transform_ids,
            "audio_transcriber_ids": self.audio_transcriber_ids,
            "audio_embedder_ids": self.audio_embedder_ids,
            "audio_snapshot_preparer_backends": self.audio_snapshot_preparer_backends,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_profile_composes_decoder_residency_exactly_once() {
        let profile = VideoDecodeMemoryProfile::new(1_000, 400).unwrap();
        assert_eq!(VideoDecodeMemoryProfile::new(399, 400), None);
        // Contract decoder below the calibrated resident floor preserves the uncovered excess.
        assert_eq!(
            profile.incremental_above_contract_decoder_bytes(250),
            Some(750)
        );
        assert_eq!(profile.checked_composed_peak(1_250, 250), Some(2_000));
        // Contract decoder above the floor is retained once; only non-resident decode work is added.
        assert_eq!(
            profile.incremental_above_contract_decoder_bytes(600),
            Some(600)
        );
        assert_eq!(profile.checked_composed_peak(1_600, 600), Some(2_200));
        assert_eq!(profile.checked_composed_peak(399, 400), None);
        assert_eq!(profile.checked_composed_peak(u64::MAX, 600), None);
    }

    fn candle_descriptor() -> core_llm::TextLlmDescriptor {
        core_llm::TextLlmDescriptor {
            id: "test-llm".to_string(),
            family: "test".to_string(),
            backend: "candle".to_string(),
            capabilities: core_llm::TextLlmCapabilities::default(),
        }
    }

    fn never_load(_spec: &core_llm::LoadSpec) -> core_llm::Result<Box<dyn core_llm::TextLlm>> {
        Err(core_llm::Error::Msg(
            "not used by catalog tests".to_string(),
        ))
    }

    fn cannot_load(_spec: &core_llm::LoadSpec) -> bool {
        false
    }

    fn mlx_backend() -> &'static str {
        "mlx"
    }

    fn candle_backend() -> &'static str {
        "candle"
    }

    fn cannot_prepare(_spec: &core_llm::PrepareSpec) -> bool {
        false
    }

    fn never_prepare(_spec: &core_llm::PrepareSpec) -> core_llm::Result<core_llm::PrepareReport> {
        Err(core_llm::Error::Msg(
            "not used by catalog tests".to_string(),
        ))
    }

    // ---------------------------------------------------------------------------------------
    // Audio-lane stubs (sc-12901/sc-12835). Real audio providers land in sc-12836+; these
    // exist only to prove the catalog-validation mechanics. The stubs declare
    // Modality::Audio (sc-12834) — validation now requires it inside the audio lane.
    // ---------------------------------------------------------------------------------------

    fn stub_audio_caps() -> gen_core::Capabilities {
        gen_core::Capabilities {
            // Audio has no width/height — the descriptor sweep exempts Modality::Audio from the size
            // floor (sc-13314), so the stub leaves the bounds at the unused 0 like the real audio
            // generators, exercising the exemption through catalog validation.
            min_size: 0,
            max_size: 0,
            max_count: 1,
            ..Default::default()
        }
    }

    #[test]
    fn generator_capability_snapshot_tracks_descriptor_mutations() {
        let descriptor = gen_core::ModelDescriptor {
            // Synthetic image parity probe: it advertises no substitutable text encoder and no
            // decoder boundary, which is the fail-closed default both fields document.
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
            id: "parity-probe",
            family: "test-image",
            backend: "mlx",
            modality: gen_core::Modality::Image,
            capabilities: gen_core::Capabilities {
                min_size: 64,
                max_size: 2048,
                max_count: 1,
                conditioning: vec![
                    gen_core::ConditioningKind::Reference,
                    gen_core::ConditioningKind::Mask,
                ],
                supports_lora: true,
                supports_lokr: true,
                supported_quants: &[gen_core::Quant::Q4, gen_core::Quant::Q8],
                supports_preview: true,
                supports_prompt_enhancement: true,
                samplers: vec!["euler"],
                schedulers: vec!["simple"],
                supported_guidance_methods: vec!["cfg"],
                ..Default::default()
            },
        };

        let snapshot = GeneratorCapabilitySnapshot::from_descriptor(&descriptor);
        let json = snapshot.to_json();
        assert_eq!(json["modality"], "image");
        assert_eq!(
            json["conditioning"],
            serde_json::json!(["reference", "mask"])
        );
        assert_eq!(json["supported_quants"], serde_json::json!(["q4", "q8"]));
        assert_eq!(json["supports_lora"], true);
        assert_eq!(json["supports_lokr"], true);
        assert_eq!(json["supports_preview"], true);
        assert_eq!(json["supports_prompt_enhancement"], true);
        assert!(
            json.get("pag").is_none(),
            "non-PAG descriptors omit `pag` from the JSON snapshot"
        );

        let mut mutated = descriptor.clone();
        mutated.capabilities.supports_preview = false;
        assert_ne!(
            GeneratorCapabilitySnapshot::from_descriptor(&descriptor).to_json(),
            GeneratorCapabilitySnapshot::from_descriptor(&mutated).to_json(),
            "a descriptor capability mutation must change the machine-readable snapshot"
        );
        mutated = descriptor.clone();
        mutated.capabilities.supports_prompt_enhancement = false;
        assert_ne!(
            GeneratorCapabilitySnapshot::from_descriptor(&descriptor).to_json(),
            GeneratorCapabilitySnapshot::from_descriptor(&mutated).to_json(),
            "prompt-enhancement support must be anti-restamp protected"
        );
        let pag_cap = gen_core::PagCapability {
            num_blocks: 57,
            block_domain: std::borrow::Cow::Borrowed("flux_blocks"),
            default_layers: vec![28],
            default_start: 0.0,
            default_stop: 1.0,
            recommended_scale: 1.5,
            max_scale: gen_core::DEFAULT_PAG_MAX_SCALE,
        };
        mutated = descriptor.clone();
        mutated.capabilities.pag = Some(pag_cap.clone());
        let pag_json = GeneratorCapabilitySnapshot::from_descriptor(&mutated).to_json();
        assert_ne!(
            json, pag_json,
            "mutating `capabilities.pag` must change the machine-readable snapshot"
        );
        assert_eq!(
            pag_json["pag"],
            serde_json::to_value(&pag_cap).expect("PagCapability serializes")
        );
    }

    #[test]
    fn trainer_capability_snapshot_tracks_every_training_mode() {
        let descriptor = gen_core::TrainerDescriptor {
            id: "fixture_trainer",
            family: "fixture",
            backend: "mlx",
            modality: gen_core::Modality::Image,
            supports_lora: true,
            supports_lokr: false,
            supports_control: false,
            supports_full_finetune: true,
            max_reference_images: 0,
            techniques: gen_core::TrainingTechniques::NONE,
        };
        let snapshot = TrainerCapabilitySnapshot::from_descriptor(&descriptor);
        let json = snapshot.to_json();
        assert_eq!(json["supports_lora"], true);
        assert_eq!(json["supports_lokr"], false);
        assert_eq!(json["supports_control"], false);
        assert_eq!(json["supports_full_finetune"], true);
        assert_eq!(json["max_reference_images"], 0);

        let mut mutated = descriptor;
        mutated.supports_full_finetune = false;
        assert_ne!(
            TrainerCapabilitySnapshot::from_descriptor(&descriptor).to_json(),
            TrainerCapabilitySnapshot::from_descriptor(&mutated).to_json(),
            "a trainer descriptor mutation must change the machine-readable snapshot"
        );

        // sc-24161: the edit-pair reference cap is part of the advertised training surface.
        let mut edit = descriptor;
        edit.max_reference_images = 10;
        let edit_json = TrainerCapabilitySnapshot::from_descriptor(&edit).to_json();
        assert_eq!(edit_json["max_reference_images"], 10);
        assert_ne!(
            TrainerCapabilitySnapshot::from_descriptor(&descriptor).to_json(),
            edit_json,
            "the reference cap must be anti-restamp protected"
        );

        // sc-24826: per-technique support is part of the advertised training surface.
        assert_eq!(json["supports_weight_noise"], false);
        let mut noisy = descriptor;
        noisy.techniques.weight_noise = true;
        let noisy_json = TrainerCapabilitySnapshot::from_descriptor(&noisy).to_json();
        assert_eq!(noisy_json["supports_weight_noise"], true);
        assert_eq!(noisy_json["supports_depth_anchoring"], false);

        // sc-24832: each body loss is advertised from its own flag.
        for (key, set) in [
            (
                "supports_body_proportion_loss",
                (|t: &mut gen_core::train::TrainingTechniques| t.body_proportion_loss = true)
                    as fn(&mut _),
            ),
            ("supports_body_shape_loss", |t| t.body_shape_loss = true),
            ("supports_normal_loss", |t| t.normal_loss = true),
        ] {
            assert_eq!(json[key], false);
            let mut body = descriptor;
            set(&mut body.techniques);
            let body_json = TrainerCapabilitySnapshot::from_descriptor(&body).to_json();
            assert_eq!(body_json[key], true, "{key}");
            assert_eq!(body_json["supports_depth_anchoring"], false);
        }

        // sc-2125: depth anchoring is advertised from its own flag.
        assert_eq!(json["supports_depth_anchoring"], false);
        let mut depth = descriptor;
        depth.techniques.depth_anchoring = true;
        let depth_json = TrainerCapabilitySnapshot::from_descriptor(&depth).to_json();
        assert_eq!(depth_json["supports_depth_anchoring"], true);
        assert_eq!(depth_json["supports_weight_noise"], false);
        // sc-24827: gradient noise is advertised independently of weight noise.
        assert_eq!(json["supports_gradient_noise"], false);
        assert_eq!(noisy_json["supports_gradient_noise"], false);
        let mut grad = noisy;
        grad.techniques.gradient_noise = true;
        let grad_json = TrainerCapabilitySnapshot::from_descriptor(&grad).to_json();
        assert_eq!(grad_json["supports_gradient_noise"], true);
        assert_eq!(json["supports_resolution_buckets"], false);
        let mut bucketed = descriptor;
        bucketed.techniques.resolution_buckets = true;
        let bucketed_json = TrainerCapabilitySnapshot::from_descriptor(&bucketed).to_json();
        assert_eq!(bucketed_json["supports_resolution_buckets"], true);
        // sc-24828: subject-masked loss support is advertised the same way.
        assert_eq!(json["supports_subject_mask_loss"], false);
        let mut masked = descriptor;
        masked.techniques.subject_mask_loss = true;
        let masked_json = TrainerCapabilitySnapshot::from_descriptor(&masked).to_json();
        assert_eq!(masked_json["supports_subject_mask_loss"], true);
        // sc-24831: the identity / face-landmark losses are advertised per flag.
        assert_eq!(json["supports_identity_loss"], false);
        assert_eq!(json["supports_face_landmark_loss"], false);
        let mut face = descriptor;
        face.techniques.identity_loss = true;
        let face_json = TrainerCapabilitySnapshot::from_descriptor(&face).to_json();
        assert_eq!(face_json["supports_identity_loss"], true);
        assert_eq!(face_json["supports_face_landmark_loss"], false);
        face.techniques.face_landmark_loss = true;
        let face_json = TrainerCapabilitySnapshot::from_descriptor(&face).to_json();
        assert_eq!(face_json["supports_face_landmark_loss"], true);
        // sc-24833: the two latent-space perceptual losses are advertised from their own flags.
        assert_eq!(json["supports_vae_anchor_loss"], false);
        assert_eq!(json["supports_latent_lpips_loss"], false);
        let mut anchored = descriptor;
        anchored.techniques.vae_anchor_loss = true;
        let anchored_json = TrainerCapabilitySnapshot::from_descriptor(&anchored).to_json();
        assert_eq!(anchored_json["supports_vae_anchor_loss"], true);
        assert_eq!(anchored_json["supports_latent_lpips_loss"], false);
        let mut lpips = descriptor;
        lpips.techniques.latent_lpips_loss = true;
        let lpips_json = TrainerCapabilitySnapshot::from_descriptor(&lpips).to_json();
        assert_eq!(lpips_json["supports_latent_lpips_loss"], true);
        assert_eq!(lpips_json["supports_vae_anchor_loss"], false);
        // sc-25213: the training adapter is advertised from its own flag.
        assert_eq!(json["supports_training_adapter"], false);
        let mut adapted = descriptor;
        adapted.techniques.training_adapter = true;
        let adapted_json = TrainerCapabilitySnapshot::from_descriptor(&adapted).to_json();
        assert_eq!(adapted_json["supports_training_adapter"], true);
        assert_eq!(adapted_json["supports_latent_lpips_loss"], false);
    }

    fn candle_audio_descriptor() -> gen_core::ModelDescriptor {
        gen_core::ModelDescriptor {
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
            id: "stub-audio",
            family: "test-audio",
            backend: "candle",
            modality: gen_core::Modality::Audio,
            capabilities: stub_audio_caps(),
        }
    }

    fn mlx_audio_descriptor() -> gen_core::ModelDescriptor {
        gen_core::ModelDescriptor {
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
            id: "stub-audio",
            family: "test-audio",
            backend: "mlx",
            modality: gen_core::Modality::Audio,
            capabilities: stub_audio_caps(),
        }
    }

    fn never_load_generator(
        _spec: &gen_core::LoadSpec,
    ) -> gen_core::Result<Box<dyn gen_core::Generator>> {
        Err(gen_core::Error::Msg(
            "not used by catalog tests".to_string(),
        ))
    }

    fn candle_audio_registration() -> gen_core::ModelRegistration {
        gen_core::ModelRegistration {
            descriptor: candle_audio_descriptor,
            load: never_load_generator,
            footprint: None,
        }
    }

    fn mlx_preparers() -> core_llm::Result<core_llm::SnapshotPreparerRegistry> {
        core_llm::SnapshotPreparerRegistryBuilder::new()
            .register(core_llm::SnapshotPreparerRegistration {
                backend: mlx_backend,
                can_prepare: cannot_prepare,
                prepare: never_prepare,
            })
            .build()
    }

    /// The audio lane's preparer stub — a candle preparer carried in the lane (sc-12835), the
    /// shape `candle_llm::snapshot_preparer_registry()` supplies on the real bundles.
    fn candle_audio_preparers() -> core_llm::Result<core_llm::SnapshotPreparerRegistry> {
        core_llm::SnapshotPreparerRegistryBuilder::new()
            .register(core_llm::SnapshotPreparerRegistration {
                backend: candle_backend,
                can_prepare: cannot_prepare,
                prepare: never_prepare,
            })
            .build()
    }

    /// A well-formed `candle` audio lane around the given generator registry.
    fn candle_audio_lane(generators: gen_core::Result<gen_core::ProviderRegistry>) -> AudioLane {
        AudioLane {
            backend: "candle",
            generators,
            preparers: candle_audio_preparers(),
        }
    }

    fn empty_text() -> core_llm::Result<core_llm::TextLlmRegistry> {
        core_llm::TextLlmRegistryBuilder::new().build()
    }

    /// The sanctioned cross-backend seam: an `mlx` runtime validates with a `candle` audio lane
    /// alongside its (here empty) mlx media registry, and the snapshot carries the lane — its
    /// backend, generator ids, and the lane's own candle preparer (sc-12835).
    #[test]
    fn mlx_runtime_accepts_candle_audio_lane() {
        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_generator(candle_audio_registration())
            .build();

        let catalog = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .unwrap();

        assert_eq!(catalog.backend(), "mlx");
        assert_eq!(catalog.audio_backend(), Some("candle"));
        assert!(catalog.audio_preparers().is_some());
        let snapshot = catalog.snapshot();
        assert_eq!(snapshot.audio_backend.as_deref(), Some("candle"));
        assert_eq!(snapshot.audio_generator_ids, ["stub-audio"]);
        assert_eq!(snapshot.audio_generator_capabilities.len(), 1);
        assert_eq!(snapshot.audio_generator_capabilities[0].id, "stub-audio");
        assert_eq!(snapshot.audio_generator_capabilities[0].modality, "audio");
        assert_eq!(snapshot.audio_snapshot_preparer_backends, ["candle"]);
        assert_eq!(snapshot.snapshot_preparer_backends, ["mlx"]);
        assert_eq!(snapshot.to_json()["audio_backend"], "candle");
        assert_eq!(snapshot.to_json()["audio_generator_ids"][0], "stub-audio");
        assert_eq!(
            snapshot.to_json()["audio_snapshot_preparer_backends"][0],
            "candle"
        );
    }

    /// A catalog built without an audio lane keeps the pre-audio surface: `None` backend, empty
    /// ids, and a `null` additive JSON field (serialized-compat with pre-sc-12901 consumers).
    #[test]
    fn audioless_catalog_serializes_null_audio_lane() {
        let media = gen_core::ProviderRegistryBuilder::new().build();
        let catalog =
            RuntimeCatalog::try_new("test", "mlx", media, empty_text(), mlx_preparers()).unwrap();
        assert_eq!(catalog.audio_backend(), None);
        assert!(catalog.audio().is_none());
        assert!(catalog.audio_preparers().is_none());
        let snapshot = catalog.snapshot();
        assert_eq!(snapshot.audio_backend, None);
        assert!(snapshot.audio_generator_ids.is_empty());
        assert!(snapshot.audio_generator_capabilities.is_empty());
        assert!(snapshot.audio_voice_embedder_ids.is_empty());
        assert!(snapshot.audio_transform_ids.is_empty());
        assert!(snapshot.audio_transcriber_ids.is_empty());
        assert!(snapshot.audio_embedder_ids.is_empty());
        assert!(snapshot.audio_snapshot_preparer_backends.is_empty());
        assert!(snapshot.to_json()["audio_backend"].is_null());
    }

    /// The audio lane is itself single-backend: a generator off the declared audio backend is
    /// rejected even when it matches the bundle's media backend.
    #[test]
    fn rejects_audio_generator_off_the_audio_backend() {
        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: mlx_audio_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .build();

        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains(
            "audio generator 'stub-audio' uses backend 'mlx' in the 'candle' audio lane"
        ));
    }

    /// The audio seam must not become a general cross-backend hole: only the audio-shaped kinds
    /// (generators, voice embedders, audio transforms) may ride it — a text embedder is rejected.
    #[test]
    fn rejects_non_audio_providers_in_audio_lane() {
        fn candle_text_embedder_descriptor() -> gen_core::TextEmbedderDescriptor {
            gen_core::TextEmbedderDescriptor {
                id: "stub-audio-text-embed",
                family: "test-audio",
                backend: "candle",
                embedding_dim: 8,
                space: "test-space",
                mac_only: false,
            }
        }
        fn never_load_text_embedder(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::TextEmbedder>> {
            Err(gen_core::Error::Msg(
                "not used by catalog tests".to_string(),
            ))
        }

        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_generator(candle_audio_registration())
            .register_text_embedder(gen_core::TextEmbedderRegistration {
                descriptor: candle_text_embedder_descriptor,
                load: never_load_text_embedder,
            })
            .build();

        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains(
            "audio registry carries 1 text embedder registration(s) — the audio lane admits only \
             generators, voice embedders, audio transforms, transcribers, and audio embedders"
        ));
    }

    fn candle_transcriber_descriptor() -> gen_core::TranscriberDescriptor {
        gen_core::TranscriberDescriptor {
            id: "stub-asr",
            family: "asr",
            backend: "candle",
            capabilities: gen_core::TranscribeCapabilities {
                supports_segment_timestamps: true,
                max_audio_seconds: 30.0,
                max_new_tokens: 448,
                ..Default::default()
            },
        }
    }
    fn never_load_transcriber(
        _spec: &gen_core::LoadSpec,
    ) -> gen_core::Result<Box<dyn gen_core::Transcriber>> {
        Err(gen_core::Error::Msg(
            "not used by catalog tests".to_string(),
        ))
    }

    /// A voice embedder (sc-12844), an audio transform (sc-12839), and a transcriber (sc-12850) are
    /// admitted to the audio lane and surfaced in the snapshot beside the generators — the audio
    /// Captioner-analog lane-surfacing decision.
    #[test]
    fn admits_and_surfaces_voice_embedder_and_audio_transform() {
        fn candle_voice_embedder_descriptor() -> gen_core::VoiceEmbedderDescriptor {
            gen_core::VoiceEmbedderDescriptor {
                id: "stub-voice-embed",
                family: "voice",
                backend: "candle",
                embedding_dim: 8,
                mac_only: false,
            }
        }
        fn never_load_voice_embedder(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::VoiceEmbedder>> {
            Err(gen_core::Error::Msg(
                "not used by catalog tests".to_string(),
            ))
        }
        fn candle_audio_transform_descriptor() -> gen_core::AudioTransformDescriptor {
            gen_core::AudioTransformDescriptor {
                id: "stub-voice-convert",
                family: "audio",
                backend: "candle",
                capabilities: gen_core::AudioTransformCapabilities {
                    kind: gen_core::AudioTransformKind::VoiceConversion,
                    ..Default::default()
                },
            }
        }
        fn never_load_audio_transform(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::AudioTransform>> {
            Err(gen_core::Error::Msg(
                "not used by catalog tests".to_string(),
            ))
        }
        fn candle_audio_embedder_descriptor() -> gen_core::AudioEmbedderDescriptor {
            gen_core::AudioEmbedderDescriptor {
                id: "stub-audio-embed",
                family: "audio-embed",
                backend: "candle",
                embedding_dim: 16,
                space: "stub-space",
                mac_only: false,
            }
        }
        fn never_load_audio_embedder(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::AudioEmbedder>> {
            Err(gen_core::Error::Msg(
                "not used by catalog tests".to_string(),
            ))
        }

        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_generator(candle_audio_registration())
            .register_voice_embedder(gen_core::VoiceEmbedderRegistration {
                descriptor: candle_voice_embedder_descriptor,
                load: never_load_voice_embedder,
            })
            .register_audio_transform(gen_core::AudioTransformRegistration {
                descriptor: candle_audio_transform_descriptor,
                load: never_load_audio_transform,
            })
            .register_transcriber(gen_core::TranscriberRegistration {
                descriptor: candle_transcriber_descriptor,
                load: never_load_transcriber,
            })
            .register_audio_embedder(gen_core::AudioEmbedderRegistration {
                descriptor: candle_audio_embedder_descriptor,
                load: never_load_audio_embedder,
            })
            .build();

        let catalog = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .unwrap();
        let snapshot = catalog.snapshot();
        assert_eq!(snapshot.audio_generator_ids, ["stub-audio"]);
        assert_eq!(snapshot.audio_voice_embedder_ids, ["stub-voice-embed"]);
        assert_eq!(snapshot.audio_transform_ids, ["stub-voice-convert"]);
        assert_eq!(snapshot.audio_transcriber_ids, ["stub-asr"]);
        assert_eq!(snapshot.audio_embedder_ids, ["stub-audio-embed"]);
        assert_eq!(
            snapshot.to_json()["audio_voice_embedder_ids"][0],
            "stub-voice-embed"
        );
        assert_eq!(
            snapshot.to_json()["audio_transform_ids"][0],
            "stub-voice-convert"
        );
        assert_eq!(snapshot.to_json()["audio_transcriber_ids"][0], "stub-asr");
        assert_eq!(
            snapshot.to_json()["audio_embedder_ids"][0],
            "stub-audio-embed"
        );
    }

    /// A transcriber off the declared audio backend is rejected (single-backend lane), exactly like
    /// the voice-embedder and audio-transform kinds.
    #[test]
    fn rejects_transcriber_off_the_audio_backend() {
        fn mlx_transcriber_descriptor() -> gen_core::TranscriberDescriptor {
            gen_core::TranscriberDescriptor {
                id: "stub-asr",
                family: "asr",
                backend: "mlx",
                capabilities: gen_core::TranscribeCapabilities {
                    supports_segment_timestamps: true,
                    max_audio_seconds: 30.0,
                    max_new_tokens: 448,
                    ..Default::default()
                },
            }
        }
        fn never_load_transcriber(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::Transcriber>> {
            Err(gen_core::Error::Msg(
                "not used by catalog tests".to_string(),
            ))
        }

        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_transcriber(gen_core::TranscriberRegistration {
                descriptor: mlx_transcriber_descriptor,
                load: never_load_transcriber,
            })
            .build();

        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains(
            "audio transcriber 'stub-asr' uses backend 'mlx' in the 'candle' audio lane"
        ));
    }

    /// A voice embedder off the declared audio backend is rejected (single-backend lane).
    #[test]
    fn rejects_voice_embedder_off_the_audio_backend() {
        fn mlx_voice_embedder_descriptor() -> gen_core::VoiceEmbedderDescriptor {
            gen_core::VoiceEmbedderDescriptor {
                id: "stub-voice-embed",
                family: "voice",
                backend: "mlx",
                embedding_dim: 8,
                mac_only: false,
            }
        }
        fn never_load_voice_embedder(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::VoiceEmbedder>> {
            Err(gen_core::Error::Msg(
                "not used by catalog tests".to_string(),
            ))
        }

        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_voice_embedder(gen_core::VoiceEmbedderRegistration {
                descriptor: mlx_voice_embedder_descriptor,
                load: never_load_voice_embedder,
            })
            .build();

        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains(
            "audio voice embedder 'stub-voice-embed' uses backend 'mlx' in the 'candle' audio lane"
        ));
    }

    /// Consumers key loads by id across both registries, so an id shared between the media and
    /// audio registries is a composition error.
    #[test]
    fn rejects_audio_generator_id_colliding_with_media() {
        fn mlx_media_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
                id: "stub-audio", // deliberately the same id as the audio stub
                family: "test-media",
                backend: "mlx",
                modality: gen_core::Modality::Image,
                capabilities: stub_audio_caps(),
            }
        }

        let media = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: mlx_media_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_generator(candle_audio_registration())
            .build();

        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(error
            .to_string()
            .contains("audio generator 'stub-audio' collides with a media generator id"));
    }

    /// `sga.capabilities/2` merges media and audio `feature_route_registrations()` into one
    /// `feature_routes` map keyed by `route_id`, so cross-lane collisions are rejected.
    #[test]
    fn rejects_audio_feature_route_id_colliding_with_media() {
        fn mlx_media_feature_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
                id: "shared_feature_route",
                family: "test-media",
                backend: "mlx",
                modality: gen_core::Modality::Image,
                capabilities: stub_audio_caps(),
            }
        }
        fn candle_audio_feature_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
                id: "shared_feature_route",
                family: "test-audio",
                backend: "candle",
                modality: gen_core::Modality::Audio,
                capabilities: stub_audio_caps(),
            }
        }

        let media = gen_core::ProviderRegistryBuilder::new()
            .register_feature_route(gen_core::FeatureRouteRegistration {
                route_id: "shared_feature_route",
                parent_provider_id: None,
                descriptor: mlx_media_feature_descriptor,
                render_plan: None,
            })
            .build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_feature_route(gen_core::FeatureRouteRegistration {
                route_id: "shared_feature_route",
                parent_provider_id: None,
                descriptor: candle_audio_feature_descriptor,
                render_plan: None,
            })
            .build();

        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(
            error.to_string().contains(
                "audio feature route 'shared_feature_route' collides with a media feature route id"
            ),
            "unexpected error message: {error}"
        );
    }

    /// An empty declared audio backend is a composition error, not a silent no-audio lane.
    #[test]
    fn rejects_empty_audio_backend() {
        let media = gen_core::ProviderRegistryBuilder::new().build();
        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            AudioLane {
                backend: "",
                generators: gen_core::ProviderRegistryBuilder::new().build(),
                preparers: candle_audio_preparers(),
            },
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("runtime audio backend is empty"));
    }

    /// The audio lane requires `Modality::Audio` (sc-12834/sc-12835): a cross-backend image
    /// provider cannot ride the sanctioned audio seam.
    #[test]
    fn rejects_non_audio_modality_in_audio_lane() {
        fn candle_image_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
                id: "stub-audio",
                family: "test-audio",
                backend: "candle",
                modality: gen_core::Modality::Image,
                capabilities: stub_audio_caps(),
            }
        }

        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: candle_image_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .build();
        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(error
            .to_string()
            .contains("audio-lane providers must declare Modality::Audio"));
    }

    /// The symmetric rule: `Modality::Audio` is forbidden in the media registry — audio
    /// providers must ride the audio lane, never the media section (sc-12835). Enforced with or
    /// without a declared audio lane.
    #[test]
    fn rejects_audio_modality_in_media_registry() {
        fn mlx_media_audio_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
                id: "smuggled-audio",
                family: "test-audio",
                backend: "mlx",
                modality: gen_core::Modality::Audio,
                capabilities: stub_audio_caps(),
            }
        }

        let media = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: mlx_media_audio_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .build();
        let error = RuntimeCatalog::try_new("test", "mlx", media, empty_text(), mlx_preparers())
            .err()
            .unwrap();
        assert!(error
            .to_string()
            .contains("media generator 'smuggled-audio' declares Modality::Audio"));
    }

    /// The audio conformance sweep names its registry: a malformed audio descriptor's message
    /// carries the `audio:` prefix so it cannot be mistaken for a media-registry failure.
    #[test]
    fn audio_conformance_errors_carry_the_audio_prefix() {
        fn malformed_audio_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: None,
                control_kinds: None,
                required_components: &[],
                id: "stub-audio",
                family: "test-audio",
                backend: "candle",
                modality: gen_core::Modality::Audio,
                // max_count 0 is a conformance violation; the Default-0 size bounds are NOT (the
                // sweep exempts Modality::Audio from the size floor — sc-13314), so this is a single
                // violation (max_count), which is enough for the audio-prefix message under test.
                capabilities: gen_core::Capabilities::default(),
            }
        }

        let media = gen_core::ProviderRegistryBuilder::new().build();
        let audio = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: malformed_audio_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .build();
        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            candle_audio_lane(audio),
        )
        .err()
        .unwrap();
        assert!(
            error.to_string().contains("audio: generator 'stub-audio'"),
            "sweep message must carry the audio: prefix, got: {error}"
        );
    }

    /// The audio lane must be able to prepare its own snapshots: a lane with no preparer is a
    /// composition error (on macOS the main preparer registry is mlx-only and cannot cover it).
    #[test]
    fn rejects_audio_lane_without_preparer() {
        let media = gen_core::ProviderRegistryBuilder::new().build();
        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            AudioLane {
                backend: "candle",
                generators: gen_core::ProviderRegistryBuilder::new().build(),
                preparers: core_llm::SnapshotPreparerRegistryBuilder::new().build(),
            },
        )
        .err()
        .unwrap();
        assert!(error
            .to_string()
            .contains("audio lane has no snapshot preparer"));
    }

    /// The lane's preparers are single-backend against the **audio** backend — an mlx preparer
    /// cannot ride the candle audio lane even inside an mlx bundle.
    #[test]
    fn rejects_audio_preparer_off_the_audio_backend() {
        let media = gen_core::ProviderRegistryBuilder::new().build();
        let error = RuntimeCatalog::try_new_with_audio(
            "test",
            "mlx",
            media,
            empty_text(),
            mlx_preparers(),
            AudioLane {
                backend: "candle",
                generators: gen_core::ProviderRegistryBuilder::new().build(),
                preparers: mlx_preparers(),
            },
        )
        .err()
        .unwrap();
        assert!(error
            .to_string()
            .contains("audio snapshot preparer 'mlx' is in the 'candle' audio lane"));
    }

    #[test]
    fn rejects_cross_backend_llm_composition() {
        let media = gen_core::ProviderRegistryBuilder::new().build();
        let text = core_llm::TextLlmRegistryBuilder::new()
            .register(core_llm::TextLlmRegistration {
                descriptor: candle_descriptor,
                load: never_load,
                can_load: cannot_load,
                weightless_vision: None,
                weightless_audio: None,
            })
            .build();
        let preparers = core_llm::SnapshotPreparerRegistryBuilder::new()
            .register(core_llm::SnapshotPreparerRegistration {
                backend: mlx_backend,
                can_prepare: cannot_prepare,
                prepare: never_prepare,
            })
            .build();

        let error = RuntimeCatalog::try_new("test", "mlx", media, text, preparers)
            .err()
            .unwrap();
        assert!(error
            .to_string()
            .contains("LLM 'test-llm' uses backend 'candle' in the 'mlx' runtime"));
    }

    #[test]
    fn runtime_catalog_exports_computed_feature_applicability_and_flips_when_precondition_removed()
    {
        fn base_descriptor() -> gen_core::ModelDescriptor {
            gen_core::ModelDescriptor {
                encoder_contract: None,
                denoiser_output_latent_space: Some(&gen_core::FLUX1_LATENT_SPACE),
                control_kinds: None,
                required_components: &[],
                id: "flux1_dev",
                family: "flux",
                backend: "mlx",
                modality: gen_core::Modality::Image,
                capabilities: gen_core::Capabilities {
                    min_size: 256,
                    max_size: 2048,
                    max_count: 8,
                    supports_guidance: true,
                    supports_low_res_start: true,
                    conditioning: vec![gen_core::ConditioningKind::Reference],
                    samplers: vec!["euler"],
                    schedulers: vec!["linear"],
                    ..Default::default()
                },
            }
        }

        fn compile_base_probe(
            _spec: &gen_core::LoadSpec,
            req: &gen_core::GenerationRequest,
        ) -> gen_core::Result<Option<gen_core::RenderPlan>> {
            let sigmas: Vec<f32> = (0..=25).map(|i| 1.0 - (i as f32 / 25.0)).collect();
            gen_core::RenderPlan::base_image(
                &base_descriptor(),
                req,
                gen_core::render::PackedImagePass {
                    pixel_stride: 16,
                    token_width: 64,
                    sampler: "euler",
                    guidance: 3.5,
                    sigmas,
                    executed_steps: 25,
                    capture_sigma: 0.0,
                },
            )
            .map(Some)
        }

        let media_with_plan = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: base_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .register_render_plan(gen_core::RenderPlanRegistration {
                provider_id: "flux1_dev",
                compile: compile_base_probe,
            })
            .build();
        let catalog = RuntimeCatalog::try_new(
            "macos",
            "mlx",
            media_with_plan,
            empty_text(),
            mlx_preparers(),
        )
        .unwrap();
        let json = catalog.snapshot().to_json();
        let entry = &json["generator_capabilities"][0];
        let low_res = entry
            .get("features")
            .and_then(|f| f.get("low_res_start"))
            .expect("GeneratorCapabilitySnapshot exports features.low_res_start");
        assert_eq!(low_res["applicable"], true);
        assert_eq!(low_res["supported"], true);
        assert_eq!(low_res["available"], true);
        assert_eq!(low_res["class"], "recipe");
        assert_eq!(low_res["version"], 1);
        assert_eq!(low_res["parameter_schema"]["version"], 1);
        assert_eq!(low_res["parameter_schema"]["k"]["min"], 1);
        assert_eq!(
            low_res["parameter_schema"]["k"]["max_exclusive"],
            "executed_steps"
        );
        assert_eq!(low_res["parameter_schema"]["k"]["max"], 24);
        assert_eq!(low_res["parameter_schema"]["scale"]["min"], 0.25);
        assert_eq!(low_res["parameter_schema"]["scale"]["max"], 0.9);
        assert_eq!(low_res["parameter_schema"]["scale"]["default"], 0.5);
        assert!(low_res["conflicts"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("phases")));
        assert_eq!(
            json["features"]["flux1_dev"]["low_res_start"]["applicable"],
            true
        );

        // Removing a structural precondition (no RenderPlanRegistration, or removing the packed latent
        // space from the descriptor) flips availability in the export with zero table edits.
        let media_without_plan = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: base_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .build();
        let catalog_no_plan = RuntimeCatalog::try_new(
            "macos",
            "mlx",
            media_without_plan,
            empty_text(),
            mlx_preparers(),
        )
        .unwrap();
        let json_no_plan = catalog_no_plan.snapshot().to_json();
        let low_res_no_plan =
            &json_no_plan["generator_capabilities"][0]["features"]["low_res_start"];
        assert_eq!(low_res_no_plan["applicable"], false);
        assert!(low_res_no_plan["inapplicability_reasons"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("missing_render_plan")));

        fn unpackable_descriptor() -> gen_core::ModelDescriptor {
            let mut d = base_descriptor();
            d.denoiser_output_latent_space = None;
            d
        }
        let media_without_latent = gen_core::ProviderRegistryBuilder::new()
            .register_generator(gen_core::ModelRegistration {
                descriptor: unpackable_descriptor,
                load: never_load_generator,
                footprint: None,
            })
            .register_render_plan(gen_core::RenderPlanRegistration {
                provider_id: "flux1_dev",
                compile: compile_base_probe,
            })
            .build();
        let catalog_no_latent = RuntimeCatalog::try_new(
            "macos",
            "mlx",
            media_without_latent,
            empty_text(),
            mlx_preparers(),
        )
        .unwrap();
        let json_no_latent = catalog_no_latent.snapshot().to_json();
        let low_res_no_latent =
            &json_no_latent["generator_capabilities"][0]["features"]["low_res_start"];
        assert_eq!(low_res_no_latent["applicable"], false);
        assert!(low_res_no_latent["inapplicability_reasons"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("missing_spatial_unpack_repack")));
    }

    #[test]
    fn route_record_defaults_limits_and_hook4_surface_in_runtime_catalog_snapshot() {
        fn build_route(with_latent: bool) -> gen_core::RouteRecord {
            gen_core::RouteRecord {
                route_id: "route_pilot_dev",
                family: "flux",
                backend: "mlx",
                modality: gen_core::Modality::Image,
                mac_only: true,
                structure: gen_core::RouteStructure {
                    sampling: gen_core::SamplingSurface {
                        samplers: vec!["euler"],
                        schedulers: vec!["simple"],
                        supports_guidance: true,
                        ..Default::default()
                    },
                    denoiser: gen_core::ModelBinding::family_model(
                        gen_core::FamilyModelSpec::new("flux1_mmdit").with_low_res_start(),
                    ),
                    latent_codec: gen_core::LatentCodecDeclaration {
                        codec_id: Some("flux1_ae"),
                        output_latent_space: with_latent.then_some(&gen_core::FLUX1_LATENT_SPACE),
                        pixel_stride: Some(16),
                        token_width: Some(64),
                        supports_diffusion_decoder: false,
                        ..Default::default()
                    }
                    .with_tiling_law(&gen_core::KL2D_16CH_TILING_LAW),
                    adapters: gen_core::AdapterSurface::lora_and_lokr(
                        gen_core::AdapterInstallPolicy::ForwardResidual,
                    ),
                    output: gen_core::OutputSurface {
                        preview: gen_core::PreviewSupport::LatentProjection,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                limits: gen_core::ProductLimits {
                    min_size: 256,
                    max_size: 2048,
                    size_floor: gen_core::SizeFloor::RangeCheckedOnGrid { multiple: 16 },
                    supported_steps: gen_core::StepSupport::Unconstrained,
                    max_audio_duration_secs: None,
                },
                seed_and_batch: gen_core::SeedAndBatchSemantics {
                    seed_scheme: gen_core::SeedScheme::BackendGlobalSeeded,
                    max_count: 8,
                    supports_prompt_batch: false,
                },
                defaults: gen_core::RouteDefaults {
                    steps: Some(25),
                    guidance: Some(3.5),
                    sampler: Some("euler"),
                    schedule: Some("simple"),
                    shift: Some(1.15),
                    strength: None,
                    dimensions: Some((1024, 1024)),
                    ..Default::default()
                },
                bindings: gen_core::RouteBindings::generator(
                    if with_latent {
                        route_desc_with_latent
                    } else {
                        route_desc_without_latent
                    },
                    never_load_generator,
                )
                .with_render_plan(compile_probe),
            }
        }
        fn route_desc_with_latent() -> gen_core::ModelDescriptor {
            build_route(true).compute_descriptor()
        }
        fn route_desc_without_latent() -> gen_core::ModelDescriptor {
            build_route(false).compute_descriptor()
        }
        fn never_load_generator(
            _spec: &gen_core::LoadSpec,
        ) -> gen_core::Result<Box<dyn gen_core::Generator>> {
            Err(gen_core::Error::Msg("unused".into()))
        }
        fn compile_probe(
            _spec: &gen_core::LoadSpec,
            _req: &gen_core::GenerationRequest,
        ) -> gen_core::Result<Option<gen_core::RenderPlan>> {
            Ok(None)
        }

        let catalog = RuntimeCatalog::try_new(
            "macos",
            "mlx",
            gen_core::ProviderRegistryBuilder::new()
                .register_route(build_route(true))
                .build(),
            empty_text(),
            mlx_preparers(),
        )
        .expect("route-record catalog validates");

        assert_eq!(catalog.route_records().len(), 1);
        assert!(catalog.route_record("route_pilot_dev").is_some());
        let snapshot = catalog.snapshot();
        let json = snapshot.to_json();
        assert_eq!(json["routes"]["route_pilot_dev"]["defaults"]["steps"], 25);
        assert_eq!(
            json["routes"]["route_pilot_dev"]["defaults"]["guidance"],
            3.5
        );
        assert_eq!(
            json["routes"]["route_pilot_dev"]["limits"]["max_size"],
            2048
        );
        assert_eq!(json["generator_capabilities"][0]["defaults"]["steps"], 25);
        assert_eq!(json["generator_capabilities"][0]["limits"]["min_size"], 256);
        assert_eq!(
            json["features"]["route_pilot_dev"]["low_res_start"]["applicable"],
            true
        );

        // Removing the latent codec structural precondition flips applicability with zero table edits.
        let catalog_no_latent = RuntimeCatalog::try_new(
            "macos",
            "mlx",
            gen_core::ProviderRegistryBuilder::new()
                .register_route(build_route(false))
                .build(),
            empty_text(),
            mlx_preparers(),
        )
        .expect("route without latent space still conforms");
        let json_no_latent = catalog_no_latent.snapshot().to_json();
        assert_eq!(
            json_no_latent["features"]["route_pilot_dev"]["low_res_start"]["applicable"],
            false
        );
        assert!(
            json_no_latent["features"]["route_pilot_dev"]["low_res_start"]
                ["inapplicability_reasons"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("missing_spatial_unpack_repack"))
        );

        // Verify CapabilitiesExportV2 (`sga.capabilities/2`, SW-6980) reflects the exact HOOK-4
        // flip, byte-for-byte determinism, and typed runtime-vs-export disagreement refusal.
        let opts = ExportAssemblyOptions::new("macos-mlx");
        let export_with = catalog.capabilities_export(&opts);
        let export_without = catalog_no_latent.capabilities_export(&opts);
        assert_eq!(
            export_with.schema_version,
            gen_core::export::CAPABILITIES_EXPORT_SCHEMA_VERSION
        );
        let lrs_with = export_with.routes["route_pilot_dev"]
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .unwrap();
        assert!(lrs_with.applicable);
        assert!(lrs_with.reasons.is_empty());

        let lrs_without = export_without.routes["route_pilot_dev"]
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .unwrap();
        assert!(!lrs_without.applicable);
        assert!(lrs_without
            .reasons
            .iter()
            .any(|r| r.code == "missing_spatial_unpack_repack"));

        let bytes_a = export_with.to_canonical_json_bytes().unwrap();
        let bytes_b = catalog
            .capabilities_export(&opts)
            .to_canonical_json_bytes()
            .unwrap();
        assert_eq!(bytes_a, bytes_b);
        assert!(gen_core::export::canonical_bytes_equal(&bytes_a, &bytes_b).unwrap());

        catalog
            .verify_against_export(&export_with, &opts)
            .expect("matching catalog must verify against its own export");
        let disagreement = catalog_no_latent
            .verify_against_export(&export_with, &opts)
            .expect_err("catalog with removed structural precondition must refuse disagreement");
        assert!(disagreement.disagreements.iter().any(|d| {
            d.kind == gen_core::export::ExportDisagreementKind::RouteFeatureApplicabilityMismatch
        }));
    }

    #[test]
    fn llm_only_capabilities_export_preserves_lora_adapter_support_and_refuses_drift() {
        fn lora_supported_descriptor() -> core_llm::TextLlmDescriptor {
            core_llm::TextLlmDescriptor {
                id: "test-lora-llm".to_string(),
                family: "qwen3_5".to_string(),
                backend: "mlx".to_string(),
                capabilities: core_llm::TextLlmCapabilities {
                    supports_lora_adapter: true,
                    ..Default::default()
                },
            }
        }
        fn lora_unsupported_descriptor() -> core_llm::TextLlmDescriptor {
            core_llm::TextLlmDescriptor {
                id: "test-plain-llm".to_string(),
                family: "test".to_string(),
                backend: "mlx".to_string(),
                capabilities: core_llm::TextLlmCapabilities::default(),
            }
        }

        let text = core_llm::TextLlmRegistryBuilder::new()
            .register(core_llm::TextLlmRegistration {
                descriptor: lora_supported_descriptor,
                can_load: cannot_load,
                load: never_load,
                weightless_vision: None,
                weightless_audio: None,
            })
            .register(core_llm::TextLlmRegistration {
                descriptor: lora_unsupported_descriptor,
                can_load: cannot_load,
                load: never_load,
                weightless_vision: None,
                weightless_audio: None,
            })
            .build();
        let preparers = core_llm::SnapshotPreparerRegistryBuilder::new()
            .register(core_llm::SnapshotPreparerRegistration {
                backend: mlx_backend,
                can_prepare: cannot_prepare,
                prepare: never_prepare,
            })
            .build();

        let catalog = RuntimeCatalog::try_new(
            "macos",
            "mlx",
            gen_core::ProviderRegistryBuilder::new().build(),
            text,
            preparers,
        )
        .expect("LLM-only catalog must validate");

        let opts = ExportAssemblyOptions::new("macos-mlx");
        let export = catalog.capabilities_export(&opts);
        assert!(export.routes.is_empty());
        assert!(export.audio_routes.is_empty());
        assert!(
            export.llm_models["test-lora-llm"]
                .capabilities
                .supports_lora_adapter
        );
        assert!(
            !export.llm_models["test-plain-llm"]
                .capabilities
                .supports_lora_adapter
        );

        catalog
            .verify_against_export(&export, &opts)
            .expect("matching LLM-only export must verify");

        let mut drifted = export.clone();
        drifted
            .llm_models
            .get_mut("test-lora-llm")
            .unwrap()
            .capabilities
            .supports_lora_adapter = false;
        let err = catalog
            .verify_against_export(&drifted, &opts)
            .expect_err("drifted supports_lora_adapter export must be rejected");
        assert!(!err.disagreements.is_empty());
    }
}
