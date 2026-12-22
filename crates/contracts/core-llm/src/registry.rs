//! Explicit provider registry, id-based routing, and **model-first** resolution.
//!
//! Backends expose registrations that platform bundles compose into a [`TextLlmRegistry`]. A
//! registration stores the descriptor constructor separately from `load`, so the registry can be
//! introspected cheaply without loading any weights.
//!
//! On top of id-based routing [`TextLlmRegistry::load_for_model`] lets a caller hand over a
//! [`LoadSpec`] (a snapshot path) and get a working [`TextLlm`] back, naming no provider id, family,
//! or backend. The resolver does NOT match on [`TextLlmDescriptor::family`] — a generic backend
//! provider serves many architectures behind one registration whose *static* family is just
//! `"llama"` (the true family is only known post-load). Instead each registration carries a cheap,
//! **weightless** [`can_load`](TextLlmRegistration::can_load) probe that reads only the snapshot's
//! `config.json`; the resolver picks the first registered provider whose probe accepts the model and
//! whose declared capabilities meet the caller's [`ModelRequirements`].

use crate::capabilities::TextLlmDescriptor;
use crate::constraint::Constraint;
use crate::error::{Error, Result};
use crate::request::{LoadSpec, TextLlmRequest};
use crate::text_llm::TextLlm;

/// A registered provider: how to describe it (cheap), whether it can serve a given model (cheap,
/// weightless), and how to load it (loads weights).
#[derive(Clone, Copy)]
pub struct TextLlmRegistration {
    /// Build the provider's descriptor without loading weights.
    pub descriptor: fn() -> TextLlmDescriptor,
    /// Load an instance from a [`LoadSpec`].
    pub load: fn(&LoadSpec) -> Result<Box<dyn TextLlm>>,
    /// **Weightless** probe: can this provider serve the model at `spec.source`? Implemented by the
    /// backend by running its own architecture dispatch (`Architecture::from_config` or equivalent)
    /// over the snapshot's `config.json` — it MUST NOT read safetensors / weight shards. Drives
    /// [`TextLlmRegistry::load_for_model`]; the architecture knowledge stays in the backend, never
    /// in `core-llm`.
    pub can_load: fn(&LoadSpec) -> bool,
    /// **Weightless** per-snapshot vision probe: does this provider serve the model at `spec.source`
    /// *with* vision (image) support? Like [`can_load`](Self::can_load), it reads only `config.json`
    /// and MUST NOT touch weight shards; the architecture knowledge stays in the backend.
    ///
    /// This exists because a single registration's **static** [`descriptor`](Self::descriptor)
    /// reports one `supports_vision` for the whole provider, but vision capability is often
    /// *per-snapshot*: one generic provider serves both text-only checkpoints and VLM wrappers
    /// (e.g. mlx-llm's `mlx-llama` serves a plain Qwen3 *and* a Qwen3-VL `qwen3_vl` wrapper). Its
    /// static descriptor must stay `supports_vision=false` (most snapshots are text-only), so a
    /// model-first vision-required load (`load_for_model_with(spec, with_vision())`) would otherwise
    /// be rejected at the pre-load gate for a genuinely vision-capable VLM snapshot. A backend sets
    /// this to sniff the snapshot's `config.json` (a `vision_config` plus a VLM `model_type`) so the
    /// gate recognizes that snapshot as vision-capable without loading weights.
    ///
    /// `None` ⇒ the provider has no per-snapshot vision distinction; the gate falls back to the
    /// static descriptor's
    /// [`supports_vision`](crate::capabilities::TextLlmCapabilities::supports_vision) (the prior
    /// behavior, so a registration that does not set this field is unchanged). A `Some(_)` that
    /// returns `false` for a snapshot likewise defers to the static descriptor — the probe only ever
    /// *adds* vision capability for a snapshot, never revokes the statically-declared one.
    pub weightless_vision: Option<fn(&LoadSpec) -> bool>,
    /// **Weightless** per-snapshot audio probe: does this provider serve the model at `spec.source`
    /// *with* audio (raw-PCM conditioning) support? The audio analogue of
    /// [`weightless_vision`](Self::weightless_vision), and it exists for the same reason: one generic
    /// registration serves text-only checkpoints and audio-capable ones (mlx-llm / candle-llm's
    /// `*-llama` serves a plain Qwen3 *and* a Gemma 4 unified snapshot whose `audio_config` +
    /// audio projector make it audio-capable), so the static descriptor must stay
    /// `supports_audio=false` and a model-first audio-required load would otherwise be rejected at
    /// the pre-load gate.
    ///
    /// Reads only `config.json`; MUST NOT touch weight shards. `None` ⇒ no per-snapshot distinction,
    /// falling back to the static descriptor's
    /// [`supports_audio`](crate::capabilities::TextLlmCapabilities::supports_audio). Like the vision
    /// probe it only ever *adds* capability for a snapshot, never revokes a statically-declared one.
    pub weightless_audio: Option<fn(&LoadSpec) -> bool>,
}

/// Builder for an ordinary, explicit LLM provider registry.
///
/// This value contains exactly the providers a caller adds, in deterministic order. Platform bundle
/// crates use it to make provider ownership visible and testable.
#[derive(Default)]
pub struct TextLlmRegistryBuilder {
    registrations: Vec<TextLlmRegistration>,
}

impl TextLlmRegistryBuilder {
    /// Start an empty explicit registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a provider registration, preserving insertion order for model-first tie-breaking.
    pub fn register(mut self, registration: TextLlmRegistration) -> Self {
        self.registrations.push(registration);
        self
    }

    /// Add several provider registrations in iterator order.
    pub fn extend(mut self, registrations: impl IntoIterator<Item = TextLlmRegistration>) -> Self {
        self.registrations.extend(registrations);
        self
    }

    /// Validate uniqueness and produce the immutable registry.
    ///
    /// Duplicate ids fail here in every build profile.
    pub fn build(self) -> Result<TextLlmRegistry> {
        let mut ids = std::collections::BTreeSet::new();
        for registration in &self.registrations {
            let id = (registration.descriptor)().id;
            if !ids.insert(id.clone()) {
                return Err(Error::Msg(format!(
                    "duplicate textllm id '{id}' in explicit registry"
                )));
            }
        }
        Ok(TextLlmRegistry {
            registrations: self.registrations.into_boxed_slice(),
        })
    }
}

/// An immutable, explicit collection of LLM providers.
pub struct TextLlmRegistry {
    registrations: Box<[TextLlmRegistration]>,
}

impl TextLlmRegistry {
    /// Iterate the registry in deterministic insertion order.
    pub fn registrations(&self) -> impl ExactSizeIterator<Item = &TextLlmRegistration> {
        self.registrations.iter()
    }

    /// Look up a provider by descriptor id.
    pub fn find(&self, id: &str) -> Option<&TextLlmRegistration> {
        self.registrations()
            .find(|registration| (registration.descriptor)().id == id)
    }

    /// Load a provider by id.
    pub fn load_textllm(&self, id: &str, spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
        let registration = self
            .find(id)
            .ok_or_else(|| Error::Msg(format!("no textllm registered for id '{id}'")))?;
        if spec.adapter.is_some() {
            crate::adapter::reject_quantized_adapter_load(spec.quantize)?;
            let desc = (registration.descriptor)();
            if !desc.capabilities.supports_lora_adapter {
                return Err(Error::Unsupported(format!(
                    "provider '{}' ({}) does not support LoRA adapters (`supports_lora_adapter=false`)",
                    desc.id, desc.backend
                )));
            }
        }
        (registration.load)(spec)
    }

    /// Select and load a provider from the model snapshot with no additional capability needs.
    pub fn load_for_model(&self, spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
        (self.select_for_model(spec)?.load)(spec)
    }

    /// The registration [`load_for_model`](Self::load_for_model) would load `spec` with, chosen by
    /// the same weightless selection and without loading anything (sc-24139). A backend answers
    /// per-snapshot questions — for example whether an NVFP4 load of this snapshot can pass its
    /// gates — for exactly the provider a load would reach.
    pub fn select_for_model(&self, spec: &LoadSpec) -> Result<&TextLlmRegistration> {
        select(self.registrations(), spec, &ModelRequirements::default())
    }

    /// Select and load a provider from the model snapshot with explicit capability requirements.
    pub fn load_for_model_with(
        &self,
        spec: &LoadSpec,
        requirements: &ModelRequirements,
    ) -> Result<Box<dyn TextLlm>> {
        let registration = select(self.registrations(), spec, requirements)?;
        (registration.load)(spec)
    }
}

/// What a caller needs a provider to support, used to disambiguate when more than one registered
/// provider accepts a model (e.g. a text and a vision provider both serve a multimodal snapshot).
/// The [`Default`] is "no special needs": any architecture-matching provider qualifies.
#[derive(Clone, Debug, Default)]
pub struct ModelRequirements {
    /// The provider must accept image (vision) input. Video input implies this too (Qwen3-VL serves
    /// image and video through the same vision-capable provider), so [`from_request`](Self::from_request)
    /// sets it when the request carries either.
    pub vision: bool,
    /// The provider must accept video input. Routed through the same per-snapshot vision probe as
    /// [`vision`](Self::vision) (the vision tower handles both modalities), so this currently adds no
    /// routing constraint beyond `vision`; it records the request's intent for future video-only
    /// provider disambiguation.
    pub video: bool,
    /// The provider must accept audio (raw-PCM) input. Routed through its own per-snapshot probe
    /// ([`TextLlmRegistration::weightless_audio`]) rather than the vision one: Gemma 4's audio
    /// projector is independent of its vision embedder, so an audio-required load must not be
    /// satisfied by a merely vision-capable provider.
    pub audio: bool,
    /// The provider must support external PEFT LoRA adapter loading alongside a dense base
    /// checkpoint (`LoadSpec::adapter`, SW-F382). Also automatically required whenever
    /// `spec.adapter.is_some()`.
    pub lora_adapter: bool,
    /// The provider must be able to enforce each of these output constraints.
    pub constraints: Vec<Constraint>,
}

impl ModelRequirements {
    /// Derive the requirements implied by a concrete request: vision if any message carries an image
    /// **or video** (both route to the vision-capable provider), the `video` flag when any message
    /// carries video, the `audio` flag when any message carries audio, plus the request's output
    /// constraint (if any). This is the bridge the worker uses —
    /// `load_for_model_with(spec, &ModelRequirements::from_request(req))`.
    pub fn from_request(req: &TextLlmRequest) -> Self {
        let video = req.has_video();
        Self {
            vision: req.has_image() || video,
            video,
            audio: req.has_audio(),
            lora_adapter: false,
            constraints: req.constraint.iter().cloned().collect(),
        }
    }

    /// Require image (vision) input support.
    pub fn with_vision(mut self) -> Self {
        self.vision = true;
        self
    }

    /// Require video input support (implies [`with_vision`](Self::with_vision) — video routes through
    /// the vision-capable provider).
    pub fn with_video(mut self) -> Self {
        self.video = true;
        self.vision = true;
        self
    }

    /// Require audio (raw-PCM) input support. Deliberately does **not** imply
    /// [`with_vision`](Self::with_vision): Gemma 4's audio projector is independent of its vision
    /// embedder, so an audio-only need must not be widened into a vision requirement.
    pub fn with_audio(mut self) -> Self {
        self.audio = true;
        self
    }

    /// Require external PEFT LoRA adapter loading support ([`crate::TextLlmCapabilities::supports_lora_adapter`]).
    pub fn with_lora_adapter(mut self) -> Self {
        self.lora_adapter = true;
        self
    }

    /// Require support for an output constraint (e.g. [`Constraint::Json`]).
    pub fn with_constraint(mut self, constraint: Constraint) -> Self {
        if !self.constraints.contains(&constraint) {
            self.constraints.push(constraint);
        }
        self
    }
}

/// Resolve the registration to load: architecture match (`can_load`) first, then a capability
/// filter, then a deterministic tie-break (prefer a non-vision provider when vision is not
/// requested; otherwise first-registered). Pure over the supplied registrations so it is unit
/// testable without loading a backend.
fn select<'a>(
    regs: impl Iterator<Item = &'a TextLlmRegistration>,
    spec: &LoadSpec,
    reqs: &ModelRequirements,
) -> Result<&'a TextLlmRegistration> {
    if spec.adapter.is_some() {
        crate::adapter::reject_quantized_adapter_load(spec.quantize)?;
    }

    let all: Vec<&TextLlmRegistration> = regs.collect();

    // 1. Architecture match: the weightless probe accepts the snapshot.
    let accepting: Vec<&TextLlmRegistration> =
        all.iter().copied().filter(|r| (r.can_load)(spec)).collect();
    if accepting.is_empty() {
        return Err(Error::Unsupported(no_provider_msg(spec, &all)));
    }

    // 2. Capability filter: keep only providers whose declared capabilities meet the request surface.
    //    Vision is judged per-snapshot (the registration's weightless probe ∨ the static
    //    descriptor), so a generic provider whose static descriptor is text-only still qualifies for
    //    a vision-required load when its probe recognizes *this* snapshot as a VLM wrapper.
    let viable: Vec<&TextLlmRegistration> = accepting
        .iter()
        .copied()
        .filter(|r| meets(r, spec, reqs))
        .collect();
    if viable.is_empty() {
        return Err(Error::Unsupported(unmet_caps_msg(spec, reqs, &accepting)));
    }

    // 3. Tie-break. When vision was not requested and several providers match, prefer a text
    //    (non-vision *for this snapshot*) provider so a plain load never hands back a model that
    //    expects an image; otherwise take the first-registered viable provider.
    if viable.len() > 1 && !reqs.vision {
        if let Some(text) = viable.iter().copied().find(|r| !serves_vision(r, spec)) {
            return Ok(text);
        }
    }
    Ok(viable[0])
}

/// Whether a registration serves `spec` **with vision** — judged per-snapshot: the registration's
/// weightless vision probe (when set) recognizes this snapshot as a VLM, OR the static descriptor
/// already declares `supports_vision`. The probe only ever *adds* capability (it cannot revoke a
/// statically-declared one), so a provider with no probe behaves exactly as before.
fn serves_vision(reg: &TextLlmRegistration, spec: &LoadSpec) -> bool {
    reg.weightless_vision.map(|p| p(spec)).unwrap_or(false)
        || (reg.descriptor)().capabilities.supports_vision
}

/// Whether a registration serves `spec` **with audio** — the audio analogue of [`serves_vision`],
/// judged per-snapshot by the registration's weightless audio probe, falling back to the static
/// descriptor's `supports_audio`. Deliberately independent of [`serves_vision`]: a vision-capable
/// provider is not thereby audio-capable.
fn serves_audio(reg: &TextLlmRegistration, spec: &LoadSpec) -> bool {
    reg.weightless_audio.map(|p| p(spec)).unwrap_or(false)
        || (reg.descriptor)().capabilities.supports_audio
}

/// Whether a registration satisfies the caller's requirements for `spec`. Vision and audio are each
/// judged per-snapshot via [`serves_vision`] / [`serves_audio`]; constraints come from the static
/// descriptor (they are not snapshot-dependent).
fn meets(reg: &TextLlmRegistration, spec: &LoadSpec, reqs: &ModelRequirements) -> bool {
    if reqs.vision && !serves_vision(reg, spec) {
        return false;
    }
    if reqs.audio && !serves_audio(reg, spec) {
        return false;
    }
    let caps = (reg.descriptor)().capabilities;
    if (reqs.lora_adapter || spec.adapter.is_some()) && !caps.supports_lora_adapter {
        return false;
    }
    reqs.constraints.iter().all(|c| caps.supports_constraint(c))
}

/// `id (backend)` summary of a set of registrations, for diagnostics.
fn summary(regs: &[&TextLlmRegistration]) -> String {
    if regs.is_empty() {
        return "(none)".to_string();
    }
    let mut v: Vec<String> = regs
        .iter()
        .map(|r| {
            let d = (r.descriptor)();
            format!("{} ({})", d.id, d.backend)
        })
        .collect();
    v.sort();
    v.dedup();
    v.join(", ")
}

/// Best-effort raw architecture echo from `config.json` (the literal `architectures` / `model_type`
/// fields, NOT a mapped family) for error messages. Reads only `config.json`; `None` when the source
/// is not a readable snapshot config (e.g. a `*.gguf` path). This stays generic — `core-llm` never
/// interprets the architecture, it only surfaces what the file says.
///
/// For a **VLM-wrapped** config the top-level `model_type` is the wrapper (e.g. Qwen3.6's
/// `qwen3_5` / `Qwen3_5ForConditionalGeneration`), while the actual decoder type is nested under
/// `text_config.model_type` (`qwen3_5_text`). Surfacing the nested type means an unknown-architecture
/// error names the real decoder a provider would dispatch on, not just the multimodal wrapper.
fn raw_arch_hint(spec: &LoadSpec) -> Option<String> {
    let p = spec.source_path();
    let cfg = if p.is_dir() {
        p.join("config.json")
    } else {
        p.to_path_buf()
    };
    let text = std::fs::read_to_string(&cfg).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let str_at = |val: &serde_json::Value, key: &str| -> Option<String> {
        val.get(key).and_then(|s| s.as_str()).map(String::from)
    };
    let mut parts: Vec<String> = Vec::new();
    if let Some(a) = v
        .get("architectures")
        .and_then(|a| a.as_array())
        .and_then(|a| a.first())
        .and_then(|s| s.as_str())
    {
        parts.push(format!("architectures={a}"));
    }
    if let Some(m) = str_at(&v, "model_type") {
        parts.push(format!("model_type={m}"));
    }
    if let Some(tm) = v.get("text_config").and_then(|tc| str_at(tc, "model_type")) {
        parts.push(format!("text_config.model_type={tm}"));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

fn no_provider_msg(spec: &LoadSpec, all: &[&TextLlmRegistration]) -> String {
    let arch = raw_arch_hint(spec)
        .map(|a| format!(" ({a})"))
        .unwrap_or_default();
    format!(
        "no registered provider can serve model '{}'{arch}; available providers: {}",
        spec.source_path().display(),
        summary(all),
    )
}

fn unmet_caps_msg(
    spec: &LoadSpec,
    reqs: &ModelRequirements,
    accepting: &[&TextLlmRegistration],
) -> String {
    let needs_lora = reqs.lora_adapter || spec.adapter.is_some();
    format!(
        "model '{}' is loadable, but no available provider meets the requested capabilities \
         (vision={}, audio={}, lora_adapter={needs_lora}, constraints={:?}); providers that match the architecture: {}",
        spec.source_path().display(),
        reqs.vision,
        reqs.audio,
        reqs.constraints,
        summary(accepting),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::TextLlmCapabilities;
    use crate::output::{StreamEvent, TextLlmOutput};
    use crate::{
        DecoderArchitecture, ImagePreprocessing, ProjectionMetadata, StarVectorDescriptor,
        StarVectorFinishReason, StarVectorOutput, StarVectorProvider, StarVectorRequest,
        StarVectorStreamEvent, StarVectorTier, VisionEncoderArchitecture,
    };

    // --- A throwaway provider whose `load` is never invoked by `select` (resolution only). ---
    struct Dummy;
    impl TextLlm for Dummy {
        fn descriptor(&self) -> &TextLlmDescriptor {
            unreachable!("select never constructs a provider")
        }
        fn validate(&self, _req: &TextLlmRequest) -> Result<()> {
            unreachable!()
        }
        fn generate(
            &self,
            _req: &TextLlmRequest,
            _on_event: &mut dyn FnMut(StreamEvent),
        ) -> Result<TextLlmOutput> {
            unreachable!()
        }
    }
    fn never_loads(_spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
        Ok(Box::new(Dummy))
    }

    fn caps(vision: bool, constraints: &[Constraint]) -> TextLlmCapabilities {
        TextLlmCapabilities {
            max_context_tokens: 0,
            max_new_tokens: 0,
            supports_system_prompt: true,
            supports_vision: vision,
            supports_video: false,
            supports_audio: false,
            supports_thinking: false,
            supports_reasoning_effort: false,
            reasoning_efforts: Vec::new(),
            model_sampling_defaults: None,
            supports_preserve_thinking: false,
            supports_tools: false,
            mtp: None,
            speculative: Vec::new(),
            supported_constraints: constraints.iter().map(Constraint::kind).collect(),
            tree_verify: None,
            prefix_checkpoints: None,
            supports_lora_adapter: false,
            supports_developer: false,
            supports_commentary: false,
            always_on_reasoning: false,
            image_soft_token_budgets: Vec::new(),
        }
    }

    // Distinct descriptor constructors (the field is `fn() -> _`, so one fn per provider shape).
    fn text_desc() -> TextLlmDescriptor {
        TextLlmDescriptor {
            id: "text".into(),
            family: "llama".into(),
            backend: "test".into(),
            capabilities: caps(false, &[Constraint::Json]),
        }
    }
    fn vision_desc() -> TextLlmDescriptor {
        TextLlmDescriptor {
            id: "vision".into(),
            family: "llava".into(),
            backend: "test".into(),
            capabilities: caps(true, &[]),
        }
    }

    struct LoadedNonStar {
        descriptor: TextLlmDescriptor,
    }

    impl TextLlm for LoadedNonStar {
        fn descriptor(&self) -> &TextLlmDescriptor {
            &self.descriptor
        }

        fn validate(&self, _req: &TextLlmRequest) -> Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &TextLlmRequest,
            _on_event: &mut dyn FnMut(StreamEvent),
        ) -> Result<TextLlmOutput> {
            unreachable!("the typed-view test does not generate text")
        }
    }

    struct LoadedStarVector {
        descriptor: TextLlmDescriptor,
        starvector: StarVectorDescriptor,
    }

    impl TextLlm for LoadedStarVector {
        fn descriptor(&self) -> &TextLlmDescriptor {
            &self.descriptor
        }

        fn as_starvector_provider(&self) -> Option<&dyn StarVectorProvider> {
            Some(self)
        }

        fn validate(&self, _req: &TextLlmRequest) -> Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &TextLlmRequest,
            _on_event: &mut dyn FnMut(StreamEvent),
        ) -> Result<TextLlmOutput> {
            unreachable!("the typed-view test calls generate_svg directly")
        }
    }

    impl StarVectorProvider for LoadedStarVector {
        fn starvector_descriptor(&self) -> &StarVectorDescriptor {
            &self.starvector
        }

        fn generate_svg(
            &self,
            _request: &StarVectorRequest,
            on_event: &mut dyn FnMut(StarVectorStreamEvent),
        ) -> Result<StarVectorOutput> {
            let output = StarVectorOutput {
                svg: Some("<svg/>".to_owned()),
                generated_tokens: 1,
                generated_bytes: "<svg/>".len(),
                finish_reason: StarVectorFinishReason::CompleteRoot,
                kv_cache: None,
            };
            on_event(StarVectorStreamEvent::Done {
                finish_reason: output.finish_reason,
                generated_tokens: output.generated_tokens,
                generated_bytes: output.generated_bytes,
            });
            Ok(output)
        }
    }

    fn starvector_desc() -> TextLlmDescriptor {
        TextLlmDescriptor {
            id: "starvector-test".into(),
            family: "starvector".into(),
            backend: "test".into(),
            capabilities: caps(true, &[]),
        }
    }

    fn loaded_non_star(_spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
        Ok(Box::new(LoadedNonStar {
            descriptor: text_desc(),
        }))
    }

    fn loaded_starvector(_spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
        Ok(Box::new(LoadedStarVector {
            descriptor: starvector_desc(),
            starvector: StarVectorDescriptor {
                tier: StarVectorTier::OneB,
                preprocessing: ImagePreprocessing {
                    image_size: 224,
                    channels: 3,
                    preserve_aspect_ratio: true,
                },
                projection: ProjectionMetadata {
                    vision_encoder: VisionEncoderArchitecture::Clip,
                    decoder: DecoderArchitecture::GptBigCode,
                    vision_hidden_size: 1024,
                    decoder_hidden_size: 2048,
                    image_token_count: 257,
                },
                max_svg_bytes: 1024,
                max_wall_time: None,
            },
        }))
    }

    #[test]
    fn registry_loaded_textllm_exposes_only_the_typed_starvector_view() {
        let registry = TextLlmRegistryBuilder::new()
            .register(TextLlmRegistration {
                descriptor: text_desc,
                load: loaded_non_star,
                can_load: |_| false,
                weightless_vision: None,
                weightless_audio: None,
            })
            .register(TextLlmRegistration {
                descriptor: starvector_desc,
                load: loaded_starvector,
                can_load: |_| false,
                weightless_vision: None,
                weightless_audio: None,
            })
            .build()
            .expect("distinct explicit registrations build");
        let spec = LoadSpec::dense("synthetic-starvector-snapshot");

        let ordinary = registry
            .load_textllm("text", &spec)
            .expect("non-StarVector provider loads through the same registry");
        assert!(ordinary.as_starvector_provider().is_none());

        let loaded = registry
            .load_textllm("starvector-test", &spec)
            .expect("StarVector provider loads through the ordinary registry");
        assert_eq!(loaded.descriptor().id, "starvector-test");
        let typed = loaded
            .as_starvector_provider()
            .expect("loaded StarVector exposes its typed view");
        assert_eq!(typed.starvector_descriptor().tier, StarVectorTier::OneB);

        let request = StarVectorRequest::new(
            TextLlmRequest::new(Vec::new(), 1),
            16,
            std::time::Duration::from_secs(1),
        );
        let mut done = None;
        let output = typed
            .generate_svg(&request, &mut |event| {
                if let StarVectorStreamEvent::Done { finish_reason, .. } = event {
                    done = Some(finish_reason);
                }
            })
            .expect("typed view exposes StarVector output");
        assert_eq!(output.svg.as_deref(), Some("<svg/>"));
        assert_eq!(output.finish_reason, StarVectorFinishReason::CompleteRoot);
        assert_eq!(done, Some(StarVectorFinishReason::CompleteRoot));
    }

    // --- Qwen3-VL model-first routing fixtures (sc-8077) ---------------------------------------
    // A *generic* backend provider (the mlx-llm `mlx-llama` shape): one registration serves both
    // plain text checkpoints and VLM wrappers, so its STATIC descriptor must report
    // `supports_vision=false` (most snapshots are text-only). It supplies a weightless per-snapshot
    // vision probe to advertise vision for an actual VLM wrapper without loading weights.
    fn generic_text_desc() -> TextLlmDescriptor {
        TextLlmDescriptor {
            id: "mlx-llama".into(),
            family: "qwen3_vl".into(),
            backend: "mlx".into(),
            capabilities: caps(false, &[Constraint::Json]),
        }
    }
    // A *dedicated* vision provider (the JoyCaption/LLaVA shape): static `supports_vision=true`, but
    // its `can_load` only claims the LLaVA signature — it must NOT claim a Qwen3-VL snapshot.
    fn joycaption_desc() -> TextLlmDescriptor {
        TextLlmDescriptor {
            id: "mlx-joycaption".into(),
            family: "llava".into(),
            backend: "mlx".into(),
            capabilities: caps(true, &[]),
        }
    }

    /// Write a faithful Qwen3-VL `config.json` (model_type `qwen3_vl`, nested `qwen3_vl_text`
    /// decoder, `vision_config` present) into a fresh temp dir and return a [`LoadSpec`] for it. This
    /// mirrors the cached `Qwen/Qwen3-VL-8B-Instruct` (rev 0c351dd0) wrapper shape.
    /// Returns the `TempDir` guard alongside the spec (sc-17755): the spec holds only a path string,
    /// so the guard has to stay bound for as long as the test reads the snapshot. The trailing
    /// `remove_dir_all` lines this replaced were skipped by any test that panicked first.
    fn qwen3vl_snapshot(tag: &str) -> (tempfile::TempDir, LoadSpec) {
        let guard = tempfile::Builder::new()
            .prefix(&format!("core-llm-qwen3vl-{tag}-"))
            .tempdir()
            .expect("fixture temp dir");
        let dir = guard.path();
        std::fs::write(
            dir.join("config.json"),
            br#"{"architectures":["Qwen3VLForConditionalGeneration"],
                "model_type":"qwen3_vl",
                "image_token_id":151655,
                "text_config":{"model_type":"qwen3_vl_text","max_position_embeddings":262144},
                "vision_config":{"model_type":"qwen3_vl","depth":27}}"#,
        )
        .unwrap();
        let spec = LoadSpec::dense(dir.to_str().unwrap().to_string());
        (guard, spec)
    }

    /// A weightless vision probe of the `mlx-llama` shape: reads only `config.json` and advertises
    /// vision for a Qwen-VL wrapper (a `vision_config` plus a `qwen3_vl` / `qwen3_5` `model_type`).
    /// This is the contract-side stand-in for the mlx-llm provider's own probe.
    fn qwen_vl_vision_probe(spec: &LoadSpec) -> bool {
        let p = std::path::Path::new(&spec.source);
        let cfg = if p.is_dir() {
            p.join("config.json")
        } else {
            p.to_path_buf()
        };
        let Ok(text) = std::fs::read_to_string(&cfg) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return false;
        };
        if v.get("vision_config").is_none() {
            return false;
        }
        let mt = |val: &serde_json::Value, key: &str| {
            val.get(key)
                .and_then(|s| s.as_str())
                .map(|s| s.to_lowercase())
                .unwrap_or_default()
        };
        let top = mt(&v, "model_type");
        let nested = v
            .get("text_config")
            .map(|tc| mt(tc, "model_type"))
            .unwrap_or_default();
        let hay = format!("{top} {nested}");
        hay.contains("qwen3_vl") || hay.contains("qwen3vl") || hay.contains("qwen3_5")
    }

    fn yes(_spec: &LoadSpec) -> bool {
        true
    }
    fn no(_spec: &LoadSpec) -> bool {
        false
    }

    fn reg(
        descriptor: fn() -> TextLlmDescriptor,
        can_load: fn(&LoadSpec) -> bool,
    ) -> TextLlmRegistration {
        TextLlmRegistration {
            descriptor,
            load: never_loads,
            can_load,
            weightless_vision: None,
            weightless_audio: None,
        }
    }

    /// A registration that adds a per-snapshot weightless vision probe (the model-first VLM gate).
    fn reg_with_vision_probe(
        descriptor: fn() -> TextLlmDescriptor,
        can_load: fn(&LoadSpec) -> bool,
        weightless_vision: fn(&LoadSpec) -> bool,
    ) -> TextLlmRegistration {
        TextLlmRegistration {
            descriptor,
            load: never_loads,
            can_load,
            weightless_vision: Some(weightless_vision),
            weightless_audio: None,
        }
    }

    /// A registration that adds a per-snapshot weightless **audio** probe (the model-first audio
    /// gate) and no vision probe — the shape that proves audio routing is independent of vision.
    fn reg_with_audio_probe(
        descriptor: fn() -> TextLlmDescriptor,
        can_load: fn(&LoadSpec) -> bool,
        weightless_audio: fn(&LoadSpec) -> bool,
    ) -> TextLlmRegistration {
        TextLlmRegistration {
            descriptor,
            load: never_loads,
            can_load,
            weightless_vision: None,
            weightless_audio: Some(weightless_audio),
        }
    }

    fn picked<'a>(regs: &'a [&'a TextLlmRegistration], reqs: &ModelRequirements) -> Result<String> {
        let spec = LoadSpec::dense("/no/such/snapshot");
        select(regs.iter().copied(), &spec, reqs).map(|r| (r.descriptor)().id)
    }

    #[test]
    fn explicit_registry_routes_without_global_state() {
        let registry = TextLlmRegistryBuilder::new()
            .register(reg(text_desc, yes))
            .register(reg(vision_desc, no))
            .build()
            .unwrap();
        assert_eq!(registry.registrations().len(), 2);
        assert_eq!(
            (registry.find("text").unwrap().descriptor)().backend,
            "test"
        );
        assert!(registry.find("missing").is_none());
        registry
            .load_for_model(&LoadSpec::dense("/no/such/snapshot"))
            .unwrap();
    }

    /// sc-24139: `select_for_model` names the registration `load_for_model` would load — the same
    /// selection, tie-break included — without loading, and fails as the load would.
    #[test]
    fn select_for_model_is_the_load_for_model_selection() {
        let spec = LoadSpec::dense("/no/such/snapshot");
        // Both accept the snapshot and no vision is required: the tie-break prefers the text
        // provider although the vision one registered first.
        let both = TextLlmRegistryBuilder::new()
            .register(reg(vision_desc, yes))
            .register(reg(text_desc, yes))
            .build()
            .unwrap();
        assert_eq!(
            (both.select_for_model(&spec).unwrap().descriptor)().id,
            "text"
        );
        let only_vision = TextLlmRegistryBuilder::new()
            .register(reg(vision_desc, yes))
            .register(reg(text_desc, no))
            .build()
            .unwrap();
        assert_eq!(
            (only_vision.select_for_model(&spec).unwrap().descriptor)().id,
            "vision"
        );
        let none = TextLlmRegistryBuilder::new()
            .register(reg(text_desc, no))
            .build()
            .unwrap();
        assert!(matches!(
            none.select_for_model(&spec),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            none.load_for_model(&spec).err(),
            Some(Error::Unsupported(_))
        ));
    }

    #[test]
    fn explicit_registry_rejects_duplicate_ids_deterministically() {
        let error = TextLlmRegistryBuilder::new()
            .register(reg(text_desc, yes))
            .register(reg(text_desc, yes))
            .build()
            .err()
            .expect("duplicate registry must fail");
        assert_eq!(
            error.to_string(),
            "duplicate textllm id 'text' in explicit registry"
        );
    }

    #[test]
    fn can_load_filters_non_matching_providers() {
        let text = reg(text_desc, yes);
        let declines = reg(vision_desc, no);
        let id = picked(&[&text, &declines], &ModelRequirements::default()).unwrap();
        assert_eq!(id, "text");
    }

    #[test]
    fn unknown_architecture_is_a_typed_error() {
        let text = reg(text_desc, no);
        let vision = reg(vision_desc, no);
        let err = picked(&[&text, &vision], &ModelRequirements::default()).unwrap_err();
        match err {
            Error::Unsupported(m) => {
                assert!(m.contains("no registered provider can serve"), "{m}");
                // The available providers are surfaced so the caller sees what IS present.
                assert!(
                    m.contains("text (test)") && m.contains("vision (test)"),
                    "{m}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn raw_arch_hint_surfaces_nested_text_config_model_type() {
        // A VLM-wrapped config (Qwen3.6 shape): the top-level `model_type` is the multimodal wrapper,
        // while the real decoder type a provider dispatches on is nested under `text_config`. The hint
        // must surface BOTH so an unknown-architecture error names the actual decoder, not just the
        // wrapper — otherwise the message points the reader at `qwen3_5` when the gap is `qwen3_5_text`.
        let guard = tempfile::Builder::new()
            .prefix("core-llm-archhint-")
            .tempdir()
            .expect("fixture temp dir");
        let dir = guard.path();
        std::fs::write(
            dir.join("config.json"),
            br#"{"architectures":["Qwen3_5ForConditionalGeneration"],
                "model_type":"qwen3_5",
                "text_config":{"model_type":"qwen3_5_text"},
                "vision_config":{"model_type":"qwen3_5"}}"#,
        )
        .unwrap();
        let hint = raw_arch_hint(&LoadSpec::dense(dir.to_str().unwrap().to_string()))
            .expect("a readable config yields a hint");
        assert_eq!(
            hint,
            "architectures=Qwen3_5ForConditionalGeneration, model_type=qwen3_5, \
             text_config.model_type=qwen3_5_text"
        );

        // A flat (non-wrapped) config still works and omits the nested part.
        let flat_guard = tempfile::Builder::new()
            .prefix("core-llm-archhint-flat-")
            .tempdir()
            .expect("fixture temp dir");
        let flat = flat_guard.path();
        std::fs::write(
            flat.join("config.json"),
            br#"{"architectures":["LlamaForCausalLM"],"model_type":"llama"}"#,
        )
        .unwrap();
        let hint = raw_arch_hint(&LoadSpec::dense(flat.to_str().unwrap().to_string())).unwrap();
        assert_eq!(hint, "architectures=LlamaForCausalLM, model_type=llama");
    }

    #[test]
    fn vision_request_prefers_the_vision_provider() {
        // Both accept the model; the request needs vision.
        let text = reg(text_desc, yes);
        let vision = reg(vision_desc, yes);
        let reqs = ModelRequirements::default().with_vision();
        let id = picked(&[&text, &vision], &reqs).unwrap();
        assert_eq!(id, "vision");
    }

    #[test]
    fn json_request_prefers_a_json_capable_provider() {
        // Both accept; the request needs the Json constraint, which only the text provider enforces.
        let text = reg(text_desc, yes);
        let vision = reg(vision_desc, yes);
        let reqs = ModelRequirements::default().with_constraint(Constraint::Json);
        let id = picked(&[&text, &vision], &reqs).unwrap();
        assert_eq!(id, "text");
    }

    #[test]
    fn default_request_prefers_text_over_vision_on_a_tie() {
        // Vision registered first, but with no special needs a plain load should not hand back a
        // model that expects an image.
        let vision = reg(vision_desc, yes);
        let text = reg(text_desc, yes);
        let id = picked(&[&vision, &text], &ModelRequirements::default()).unwrap();
        assert_eq!(id, "text");
    }

    #[test]
    fn only_vision_accepts_default_request_still_loads_it() {
        // A multimodal-only snapshot: just the vision provider matches; default reqs must take it.
        let text = reg(text_desc, no);
        let vision = reg(vision_desc, yes);
        let id = picked(&[&text, &vision], &ModelRequirements::default()).unwrap();
        assert_eq!(id, "vision");
    }

    #[test]
    fn requested_capability_unmet_is_a_typed_error() {
        // Only the vision provider matches the architecture, but the caller needs the Json
        // constraint it cannot enforce.
        let text = reg(text_desc, no);
        let vision = reg(vision_desc, yes);
        let reqs = ModelRequirements::default().with_constraint(Constraint::Json);
        let err = picked(&[&text, &vision], &reqs).unwrap_err();
        match err {
            Error::Unsupported(m) => {
                assert!(
                    m.contains("is loadable, but no available provider meets"),
                    "{m}"
                );
                assert!(m.contains("vision (test)"), "{m}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    // --- Qwen3-VL model-first vision routing (sc-8077) ----------------------------------------
    // Resolve the chosen provider id for a *real on-disk* snapshot (the weightless probes read its
    // `config.json`).
    fn picked_for<'a>(
        regs: &'a [&'a TextLlmRegistration],
        spec: &LoadSpec,
        reqs: &ModelRequirements,
    ) -> Result<String> {
        select(regs.iter().copied(), spec, reqs).map(|r| (r.descriptor)().id)
    }

    #[test]
    fn weightless_vision_probe_routes_qwen3vl_for_a_vision_required_load() {
        // The story-D gap, closed: the generic `mlx-llama` provider's STATIC descriptor reports
        // `supports_vision=false` (it also serves text-only models), so a model-first
        // vision-required load used to be rejected at the pre-load capability gate for a genuine
        // Qwen3-VL snapshot — only the id-based / default-requirements path worked. With the
        // weightless per-snapshot vision probe, the gate now recognizes the `qwen3_vl` wrapper as
        // vision-capable from `config.json` alone and resolves it.
        let (_dir, spec) = qwen3vl_snapshot("vision-required");
        // Sanity: the static descriptor really is text-only — without the probe this would fail.
        assert!(!generic_text_desc().capabilities.supports_vision);

        let generic = reg_with_vision_probe(generic_text_desc, yes, qwen_vl_vision_probe);
        let reqs = ModelRequirements::default().with_vision();
        let id = picked_for(&[&generic], &spec, &reqs)
            .expect("vision-required model-first load must resolve the qwen3_vl provider");
        assert_eq!(id, "mlx-llama");
    }

    #[test]
    fn without_a_probe_a_text_only_descriptor_still_rejects_a_vision_load() {
        // Guard the gate's other side: a text-only provider with NO weightless vision probe must
        // still be rejected for a vision-required load (the probe only ever *adds* capability — it
        // is not a blanket bypass of the vision gate).
        let (_dir, spec) = qwen3vl_snapshot("no-probe");
        let generic = reg(generic_text_desc, yes); // no vision probe
        let reqs = ModelRequirements::default().with_vision();
        let err = picked_for(&[&generic], &spec, &reqs).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(_)),
            "a text-only provider with no vision probe must not satisfy a vision-required load: {err:?}"
        );
    }

    #[test]
    fn qwen3vl_snapshot_is_not_misrouted_to_the_joycaption_vision_path() {
        // No misrouting (AC #2): a dedicated JoyCaption/LLaVA vision provider declines a Qwen3-VL
        // snapshot via its `can_load` (LLaVA-signature only), so even though its STATIC descriptor
        // advertises vision, it never claims the architecture. A vision-required Qwen3-VL load must
        // resolve to the generic `mlx-llama` provider (whose weightless probe advertises vision for
        // this snapshot), NOT the JoyCaption path — mirroring the qwen3.6→JoyCaption fix.
        let (_dir, spec) = qwen3vl_snapshot("no-misroute");
        let joycaption = reg(joycaption_desc, no); // LLaVA-only can_load declines qwen3_vl
        let generic = reg_with_vision_probe(generic_text_desc, yes, qwen_vl_vision_probe);

        // Registered in either order, vision-required routing lands on mlx-llama, never joycaption.
        let reqs = ModelRequirements::default().with_vision();
        assert_eq!(
            picked_for(&[&joycaption, &generic], &spec, &reqs).unwrap(),
            "mlx-llama"
        );
        assert_eq!(
            picked_for(&[&generic, &joycaption], &spec, &reqs).unwrap(),
            "mlx-llama"
        );
    }

    #[test]
    fn qwen3vl_default_load_also_resolves_the_generic_provider() {
        // A plain (default-requirements) load of the same snapshot — the id-based path that already
        // worked — still resolves to the generic provider and is unaffected by the new probe (a
        // JoyCaption provider that declines the architecture never competes).
        let (_dir, spec) = qwen3vl_snapshot("default");
        let joycaption = reg(joycaption_desc, no);
        let generic = reg_with_vision_probe(generic_text_desc, yes, qwen_vl_vision_probe);
        let id = picked_for(
            &[&joycaption, &generic],
            &spec,
            &ModelRequirements::default(),
        )
        .unwrap();
        assert_eq!(id, "mlx-llama");
    }

    // --- audio routing (sc-18772) ---------------------------------------------------------------

    #[test]
    fn audio_required_load_needs_an_audio_probe_not_a_vision_one() {
        // The defect this guards: routing audio through the vision gate. A provider that advertises
        // vision for the snapshot (and nothing else) must NOT satisfy an audio-required load, and a
        // provider with only an audio probe must.
        let spec = LoadSpec::dense("/no/such/snapshot");
        let vision_only = reg_with_vision_probe(generic_text_desc, yes, yes);
        let audio_only = reg_with_audio_probe(text_desc, yes, yes);

        // Vision-only cannot serve audio: with it alone the gate must refuse outright.
        let reqs = ModelRequirements::default().with_audio();
        assert!(
            picked_for(&[&vision_only], &spec, &reqs).is_err(),
            "a vision-capable provider must not satisfy an audio-required load"
        );
        // The audio-probed provider is chosen even when the vision-capable one is registered first.
        assert_eq!(
            picked_for(&[&vision_only, &audio_only], &spec, &reqs).unwrap(),
            "text"
        );
    }

    #[test]
    fn audio_probe_only_adds_capability_for_the_probed_snapshot() {
        // `no` probe ⇒ defer to the static descriptor (which is audio-free here) ⇒ unmet.
        let spec = LoadSpec::dense("/no/such/snapshot");
        let declines = reg_with_audio_probe(text_desc, yes, no);
        let err = picked_for(
            &[&declines],
            &spec,
            &ModelRequirements::default().with_audio(),
        )
        .expect_err("an audio probe that declines must not be routed audio work");
        // The diagnostic names the unmet audio requirement, not just vision.
        assert!(
            format!("{err}").contains("audio=true"),
            "unmet-capability message must report the audio requirement: {err}"
        );
        // Without the audio requirement the same registration still serves ordinary text.
        assert_eq!(
            picked_for(&[&declines], &spec, &ModelRequirements::default()).unwrap(),
            "text"
        );
    }

    #[test]
    fn with_audio_does_not_imply_vision() {
        // Audio and vision are independent surfaces; widening audio into vision would silently
        // re-route an audio-only request to a VLM.
        let reqs = ModelRequirements::default().with_audio();
        assert!(reqs.audio);
        assert!(
            !reqs.vision,
            "with_audio must not set the vision requirement"
        );
        // ...while `with_video` still implies vision, as before.
        assert!(ModelRequirements::default().with_video().vision);
    }

    #[test]
    fn from_request_carries_audio_content_into_the_requirements() {
        use crate::message::{AudioRef, Content, Message};
        let audio = AudioRef::new(16_000, vec![0.0; 640]).unwrap();
        let req = TextLlmRequest {
            messages: vec![Message {
                role: crate::message::Role::User,
                content: vec![Content::Audio(audio), Content::text("what do you hear?")],
                thinking: None,
                tool_calls: Vec::new(),
            }],
            ..Default::default()
        };
        let reqs = ModelRequirements::from_request(&req);
        assert!(reqs.audio, "an audio-carrying request must require audio");
        assert!(
            !reqs.vision,
            "an audio-only request must not require vision"
        );
    }

    fn lora_desc() -> TextLlmDescriptor {
        let mut c = caps(false, &[Constraint::Json]);
        c.supports_lora_adapter = true;
        TextLlmDescriptor {
            id: "lora-capable".into(),
            family: "qwen3_5".into(),
            backend: "test".into(),
            capabilities: c,
        }
    }

    #[test]
    fn lora_adapter_routing_requires_capability_and_refuses_quantized_load() {
        let base_only = reg(text_desc, yes);
        let lora = reg(lora_desc, yes);
        let adapted_spec = LoadSpec::dense("/tmp/base").with_adapter("/tmp/pi-adapter");

        // Adapter spec automatically requires `supports_lora_adapter`.
        let err =
            picked_for(&[&base_only], &adapted_spec, &ModelRequirements::default()).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref m) if m.contains("lora_adapter=true")),
            "{err}"
        );

        // Explicit ModelRequirements::with_lora_adapter() also selects only capable providers.
        assert_eq!(
            picked_for(
                &[&base_only, &lora],
                &adapted_spec,
                &ModelRequirements::default()
            )
            .unwrap(),
            "lora-capable"
        );
        assert_eq!(
            picked_for(
                &[&base_only, &lora],
                &LoadSpec::dense("/tmp/base"),
                &ModelRequirements::default().with_lora_adapter()
            )
            .unwrap(),
            "lora-capable"
        );

        // Quantized load + adapter refuses fail-closed before provider execution.
        let mut quantized_adapted = adapted_spec;
        quantized_adapted.quantize = Some(crate::Quantize::Q4);
        assert!(matches!(
            picked_for(&[&lora], &quantized_adapted, &ModelRequirements::default()),
            Err(Error::Unsupported(ref m)) if m.contains("dense unquantized")
        ));
    }

    #[test]
    fn load_textllm_enforces_lora_capability_and_refuses_quantized_adapter_load() {
        fn panic_if_loaded(_spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
            panic!(
                "load_textllm must reject unsupported adapter loads before invoking provider load"
            );
        }
        fn loaded_dense_lora(spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
            assert!(
                spec.quantize.is_none(),
                "load_textllm must reject quantized adapter load before invoking provider load"
            );
            Ok(Box::new(LoadedNonStar {
                descriptor: lora_desc(),
            }))
        }

        let registry = TextLlmRegistryBuilder::new()
            .register(TextLlmRegistration {
                descriptor: text_desc,
                load: panic_if_loaded,
                can_load: yes,
                weightless_vision: None,
                weightless_audio: None,
            })
            .register(TextLlmRegistration {
                descriptor: lora_desc,
                load: loaded_dense_lora,
                can_load: yes,
                weightless_vision: None,
                weightless_audio: None,
            })
            .build()
            .unwrap();

        let adapted_spec = LoadSpec::dense("/tmp/base").with_adapter("/tmp/pi-adapter");

        // Rejects adapter load on a provider with `supports_lora_adapter = false`.
        let err = registry
            .load_textllm("text", &adapted_spec)
            .err()
            .expect("non-LoRA provider must reject adapter load");
        assert!(
            matches!(err, Error::Unsupported(ref m) if m.contains("supports_lora_adapter=false")),
            "{err}"
        );

        // Rejects quantized + adapter load even on a LoRA-capable provider.
        let mut quantized_adapted = adapted_spec.clone();
        quantized_adapted.quantize = Some(crate::Quantize::Q4);
        let err = registry
            .load_textllm("lora-capable", &quantized_adapted)
            .err()
            .expect("quantized+adapter load must be rejected");
        assert!(
            matches!(err, Error::Unsupported(ref m) if m.contains("dense unquantized")),
            "{err}"
        );

        // Unquantized adapter load on a LoRA-capable provider proceeds to provider load.
        let loaded = registry
            .load_textllm("lora-capable", &adapted_spec)
            .expect("LoRA-capable provider should load unquantized adapter");
        assert_eq!(loaded.descriptor().id, "lora-capable");
    }

    #[test]
    fn weights_source_only_load_spec_routes_through_registry_and_error_diagnostics() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama"}"#,
        )
        .unwrap();

        let spec = LoadSpec {
            weights_source: Some(crate::WeightsSource::Dir(dir.path().to_path_buf())),
            ..LoadSpec::default()
        };
        assert!(spec.source.is_empty());
        assert!(spec.verify_source_pins().is_ok());

        fn panic_if_loaded(_spec: &LoadSpec) -> Result<Box<dyn TextLlm>> {
            panic!("test should not invoke provider load");
        }
        fn probe_dir(spec: &LoadSpec) -> bool {
            spec.source_path().join("config.json").is_file()
        }

        // No accepting provider -> error names the weights_source path and raw arch hint from config.json.
        let declining = TextLlmRegistryBuilder::new()
            .register(TextLlmRegistration {
                descriptor: text_desc,
                load: panic_if_loaded,
                can_load: no,
                weightless_vision: None,
                weightless_audio: None,
            })
            .build()
            .unwrap();
        let err = declining
            .select_for_model(&spec)
            .err()
            .expect("declining provider must fail selection")
            .to_string();
        assert!(
            err.contains(&dir.path().display().to_string()),
            "error should cite weights_source path, not empty source: {err}"
        );
        assert!(
            err.contains("model_type=llama"),
            "raw_arch_hint should read config.json via spec.source_path(): {err}"
        );

        // Accepting provider -> resolves cleanly and reports weights_source path on unmet caps.
        let accepting = TextLlmRegistryBuilder::new()
            .register(TextLlmRegistration {
                descriptor: text_desc,
                load: panic_if_loaded,
                can_load: probe_dir,
                weightless_vision: None,
                weightless_audio: None,
            })
            .build()
            .unwrap();
        assert_eq!(
            (accepting.select_for_model(&spec).unwrap().descriptor)().id,
            "text"
        );
        let caps_err = accepting
            .load_for_model_with(&spec, &ModelRequirements::default().with_vision())
            .err()
            .expect("text-only provider must decline vision requirement")
            .to_string();
        assert!(
            caps_err.contains(&dir.path().display().to_string()),
            "unmet_caps_msg should cite weights_source path: {caps_err}"
        );
    }
}
