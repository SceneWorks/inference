//! The `Generator` and `ConversationSession` traits.

use super::*;
use crate::{MemoryRunHandle, PhaseObserver, PreparedMemoryExecution};

/// Device components the generator's cache actually owns between requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeneratorComponentResidency {
    pub base_components: bool,
    pub reference_encoder: bool,
}

/// Typed problem-bounded workspace residency returned by [`Generator::request_workspace_bound`]
/// (`PIPE-12`), replacing family-named workspace getters on [`Generator`].
#[derive(Clone, Debug)]
pub enum RequestWorkspaceBound {
    /// Learned sparse-attention workspace bound (e.g. Veda).
    SparseAttention(crate::veda::workspace::WorkspaceBound),
}

impl RequestWorkspaceBound {
    /// Borrow the inner sparse-attention workspace bound, if this is [`Self::SparseAttention`].
    pub fn as_sparse_attention(&self) -> Option<&crate::veda::workspace::WorkspaceBound> {
        match self {
            Self::SparseAttention(bound) => Some(bound),
        }
    }

    /// Extract the inner sparse-attention workspace bound, if this is [`Self::SparseAttention`].
    pub fn into_sparse_attention(self) -> Option<crate::veda::workspace::WorkspaceBound> {
        match self {
            Self::SparseAttention(bound) => Some(bound),
        }
    }
}

/// A prompt-conditioned media generator. `generate` is **synchronous** (long/blocking; the
/// worker runs each job on its own thread); the request carries a cancel flag and
/// `on_progress` streams step/decode progress.
pub trait Generator {
    /// Identity + capabilities + modality (drives `validate` and consumer UI introspection).
    fn descriptor(&self) -> &ModelDescriptor;

    /// Whether this loaded video provider supports bounded synchronized windows.
    fn supports_video_windows(&self) -> bool {
        false
    }

    /// Generate a continuous timeline into a bounded caller-owned output stream.
    fn generate_video_windows(
        &self,
        _req: &GenerationRequest,
        _job: &crate::video_windows::VideoWindowRequest,
        _sink: &mut dyn crate::video_windows::VideoWindowSink,
        _on_progress: &mut dyn FnMut(Progress),
    ) -> Result<crate::video_windows::VideoWindowRun> {
        Err(crate::Error::Unsupported(format!(
            "{}: continuous video windows are unsupported",
            self.descriptor().id,
        )))
    }

    /// Device bytes of weights this provider keeps loaded **between** requests and releases before
    /// any request that does not reuse them — a warm set it holds only after checking that it fits.
    /// Metadata only; call within the serialized cache transaction. Admission may credit at most
    /// this value, bounded by the current committed snapshot, as reclaimable. `None` (the default)
    /// grants no credit.
    fn retained_weight_bytes(&self) -> Option<u64> {
        None
    }

    /// Whether this provider implements atomic adapter replacement without loading its base again.
    fn supports_adapter_reconfiguration(&self) -> bool {
        false
    }

    /// Replace only the request's adapter stack while retaining immutable base components.
    /// The cache owner calls this exclusively, after proving the base load identity is unchanged.
    /// A provider must validate incoming seals, bound temporary allocations by `budget`, and commit
    /// atomically. `false` leaves the instance unchanged and requests the ordinary cold-load path.
    /// Unsupported providers inherit that fallback; they never silently ignore an adapter change.
    fn try_reconfigure_adapters(
        &mut self,
        _spec: &crate::LoadSpec,
        _budget: crate::MemoryBudget,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Whether this provider can move to another load of the same provider in place, keeping the
    /// components both loads share. See [`Self::try_reconfigure_sources`].
    fn supports_source_reconfiguration(&self) -> bool {
        false
    }

    /// Become the generator a cold load of `spec` would build, keeping only the already loaded
    /// components whose authenticated sources and load dtype are identical in both loads.
    /// The cache owner calls this exclusively, for a load with the same provider id and execution
    /// policy; every other load field may differ.
    ///
    /// A provider must run the checks of its cold construction, release (and drain) everything it
    /// does not keep, allocate no new weights, and report what it kept through
    /// [`Self::retained_weight_bytes`], because the next request is admitted against that credit.
    /// `false` and an error both leave the instance unchanged; `false` requests the ordinary cold
    /// load.
    fn try_reconfigure_sources(&mut self, _spec: &crate::LoadSpec) -> Result<bool> {
        Ok(false)
    }

    /// Materialized weights owned by this exact loaded, planned video generator.
    /// They remain live throughout the request. A caller can deduct them once from a
    /// gross cold price when its committed snapshot already contains those same bytes.
    fn video_plan_resident_weight_bytes(&self, _plan: &crate::VideoRenderPlan) -> Option<u64> {
        None
    }

    /// Snapshot retained base and optional reference components without opening weights. Call
    /// within the serialized cache transaction. Missing information grants no retained credit.
    fn retained_component_state(&self) -> Result<Option<GeneratorComponentResidency>> {
        Ok(None)
    }

    /// The **three correlated facts** about the checkpoint this generator loaded (sc-21484): what
    /// the source stores per codec, what this host can execute natively, and what actually
    /// materialized — split per [`crate::ExecutionRepresentation`], so a source stored `nvfp4-v1`
    /// that ran the packed W4A4 operand is distinguishable from the same source decoded to dense
    /// BF16.
    ///
    /// **This is the surface a consumer across the worker boundary holds.** The producing accessors
    /// (`candle_gen_krea::loader::Weights::checkpoint_weight_facts`, the shared
    /// `LogicalWeightReader`) live on loader types a worker never sees; it hands the runtime
    /// registry a [`crate::LoadSpec`] and receives a `Box<dyn Generator>`. Providers riding the
    /// shared logical-weight reader propagate their facts here through a
    /// [`crate::CheckpointFactsSink`].
    ///
    /// `None` — the default every provider inherits — means **this load produced no compiled
    /// plan**: a directory-sourced import, a packed-tier variant resolved to a folder, or a
    /// provider that has not adopted the seam. It never means "the source stores nothing
    /// quantized", and it is *not* a claim that the run was dense. A provider whose components load
    /// lazily also reports `None` until its first materialization, because until then there is no
    /// measured receipt to report.
    fn checkpoint_weight_facts(&self) -> Option<crate::CheckpointWeightFacts> {
        None
    }

    /// Receipts for each measured source of a multi-component provider.
    fn checkpoint_weight_facts_by_source(&self) -> Vec<crate::CheckpointWeightFacts> {
        self.checkpoint_weight_facts().into_iter().collect()
    }

    /// The loaded provider's memory-strategy contract, when adopted. Existing providers inherit
    /// `None`, which is the compatibility-safe resident-only/unverified state.
    fn memory_strategy_contract(&self) -> Option<&MemoryProviderContract> {
        None
    }

    /// Load-exact structural evidence for a deliberately narrow estimate-backed Resident route.
    /// This never substitutes for measured calibration and is absent by default.
    fn structural_resident_evidence(&self) -> Option<&MemoryStructuralResidentEvidence> {
        None
    }

    /// Canonical construction of a full provider peak from a caller's base-model estimate.
    /// Non-adopting providers and contracts without typed auxiliary components preserve the input
    /// scalar byte-for-byte.
    fn predicted_memory_peak_from_base(
        &self,
        base_predicted_peak_bytes: u64,
    ) -> MemoryPeakBreakdown {
        self.memory_strategy_contract().map_or(
            MemoryPeakBreakdown::from_unattributed(base_predicted_peak_bytes),
            |contract| contract.predicted_peak_from_base(base_predicted_peak_bytes),
        )
    }

    /// Optional complete structural memory peak for a specific request (including reference
    /// encoding and request-local KV caches). Returns `Ok(None)` when not applicable.
    fn request_memory_peak(&self, _req: &GenerationRequest) -> Result<Option<u64>> {
        Ok(None)
    }

    /// Optional problem-bounded request workspace residency (e.g. sparse-attention predictor
    /// workspace). Disabled/absent settings return `Ok(None)` without loading predictors or
    /// allocating device state. Worker admission calls this per queued job.
    fn request_workspace_bound(
        &self,
        _req: &GenerationRequest,
    ) -> Result<Option<RequestWorkspaceBound>> {
        Ok(None)
    }

    /// Extra live bytes an active NAG request adds above this route's NAG-off peak (SW-7522).
    ///
    /// Memory evidence and every registered memory profile are NAG-off, and a context-checked
    /// admission compares the caller's `predicted_peak_bytes` with the budget, so the caller adds
    /// this to the peak it admits and reserves, as it adds [`Self::request_workspace_bound`].
    /// `Ok(None)` when NAG is absent, `phi` 0 or `alpha` 0, or the route declares no workspace; a
    /// request the route's NAG policy refuses returns that typed error.
    ///
    /// The default prices the route's declared [`crate::NagWorkspace`] at the request's canvas and
    /// `frames`, with the request's references bounded from its conditioning; a video route's
    /// request without `frames` is refused, since only the provider knows its default clip. A route
    /// whose packed rows or default clip differ overrides it.
    fn request_nag_workspace_bytes(&self, req: &GenerationRequest) -> Result<Option<u64>> {
        crate::nag_request_workspace_bytes(
            &self.descriptor().capabilities,
            req,
            crate::NagRequestShape::of(req),
        )
    }

    /// Provider safety defense in depth. This can reject a shared worker selection but cannot
    /// replace its strategy, parameters, or numeric tier. Non-adopting providers accept only the
    /// resident baseline.
    fn memory_strategy_safety_check(&self, context: &MemoryRunContext) -> MemorySafetyDecision {
        match self.memory_strategy_contract() {
            Some(contract) => default_memory_strategy_safety_check(contract, context),
            None if context.selection.strategy == MemoryStrategy::Resident => {
                MemorySafetyDecision::Accept
            }
            None => MemorySafetyDecision::Reject {
                reason: format!(
                    "{} has not adopted the shared memory-strategy contract",
                    self.descriptor().id
                ),
            },
        }
    }

    /// Prepare an admitted execution plan paired with its RAII teardown guard (`SW-7014` / `ENG-13`).
    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &MemoryRunContext,
        _plan: Option<&crate::RenderPlan>,
    ) -> Result<Option<MemoryRunHandle<'_>>> {
        if self
            .memory_strategy_contract()
            .is_some_and(requires_memory_execution)
        {
            return Err(Error::Unsupported(format!(
                "{} advertises an implemented optimized memory strategy but does not implement prepare_memory_execution",
                self.descriptor().id
            )));
        }
        let _ = context;
        Ok(None)
    }

    /// Reject a request this model cannot serve (unsupported conditioning, guidance on a
    /// distilled model, out-of-range size/count, …) before doing expensive work.
    fn validate(&self, req: &GenerationRequest) -> Result<()>;

    /// Provider-resolved facts for strict pre-execution replay admission. A provider override
    /// reuses the very resolver that generation uses. The default never guesses from the request;
    /// a consumer refuses exact replay when this returns `Unavailable`.
    fn plan_execution(&self, _req: &GenerationRequest) -> Result<ExecutionIdentity> {
        Ok(ExecutionIdentity::provider_default())
    }

    /// Run generation to completion (or until `req.cancel` trips).
    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput>;

    /// Execute `plan` using an immutable [`PreparedMemoryExecution`] and [`PhaseObserver`]
    /// (`SW-7014` / `ENG-13`).
    fn generate_planned_with_memory_execution(
        &self,
        _request: &GenerationRequest,
        _plan: &crate::RenderPlan,
        _execution: Option<&PreparedMemoryExecution>,
        _observer: Option<&mut dyn PhaseObserver>,
        _on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationReport> {
        Err(Error::Unsupported(format!(
            "{} has no render-plan executor for PreparedMemoryExecution",
            self.descriptor().id
        )))
    }

    /// [`generate_planned_with_memory_execution`](Self::generate_planned_with_memory_execution) with
    /// an attempt-local execution report (`SW-7014` / `ENG-13`).
    fn generate_planned_with_execution(
        &self,
        request: &GenerationRequest,
        plan: &crate::RenderPlan,
        execution: Option<&PreparedMemoryExecution>,
        observer: Option<&mut dyn PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedGeneration> {
        let generation = self.generate_planned_with_memory_execution(
            request,
            plan,
            execution,
            observer,
            on_progress,
        )?;
        if request.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        CompletedGeneration::new(
            generation,
            ExecutionIdentity::provider_default(),
            self.descriptor(),
        )
    }

    /// **Incremental / low-latency audio synthesis** (sc-12846) — the streaming counterpart of
    /// [`generate`](Self::generate), the audio analog of `core_llm`'s token-streaming
    /// [`TextLlm::generate`](crate::core_llm::TextLlm::generate). A realtime/streaming provider
    /// (`Modality::Audio` with [`Capabilities::supports_streaming`]) emits an [`AudioChunk`] through
    /// `on_chunk` as each block of PCM becomes available — so a consumer can start playback well
    /// before the full track finishes — and returns the **same** [`GenerationOutput`] as
    /// [`generate`](Self::generate) for the identical request. `on_progress` carries the usual
    /// step/decode [`Progress`] alongside the audio chunks, and cancellation rides
    /// [`GenerationRequest::cancel`] exactly as in [`generate`](Self::generate) (a mid-stream cancel
    /// must stop promptly, returning the typed [`Error::Canceled`]).
    ///
    /// ## Why a separate entry point (and not a `Progress` payload)
    ///
    /// [`Progress`] is `Copy + Eq` and is matched exhaustively across the workspace; widening it to
    /// carry a `Vec<f32>` of PCM would strip those derives and ripple a breaking change through every
    /// consumer. A dedicated method with a **default implementation** keeps the streaming surface
    /// strictly *additive* and *tensor-free*: every existing [`Generator`] — image, video, and the
    /// one-shot audio families — inherits the default unchanged and is byte-for-byte unaffected.
    ///
    /// ## The default implementation (one-shot as "collect all chunks", inverted)
    ///
    /// The default runs the one-shot [`generate`](Self::generate) and, when it produced audio, emits
    /// the whole track as a single terminal [`AudioChunk`] (`index 0`). This satisfies the
    /// [`AudioChunk`] reassembly law trivially (one chunk == the whole track) and means **every**
    /// provider — streaming or not — can be driven through this entry point. A model whose
    /// [`Capabilities::supports_streaming`] is `false` (the default) is not expected to be incremental
    /// here; the flag is the opt-in signal a consumer reads to know whether it will get genuine
    /// low-latency chunks or one terminal chunk.
    ///
    /// A streaming provider **overrides** this to emit chunks incrementally, and drives its own
    /// one-shot [`generate`](Self::generate) by collecting all chunks into the returned
    /// [`GenerationOutput::Audio`] — the streaming path is the primary implementation, `generate` its
    /// aggregate, so the two never diverge.
    fn generate_streaming(
        &self,
        req: &GenerationRequest,
        on_chunk: &mut dyn FnMut(AudioChunk),
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        let out = self.generate(req, on_progress)?;
        if let GenerationOutput::Audio(track) = &out {
            on_chunk(AudioChunk {
                samples: track.samples.clone(),
                sample_rate: track.sample_rate,
                channels: track.channels,
                index: 0,
            });
        }
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        Ok(out)
    }

    /// Streaming synthesis with the same completed execution identity as one-shot generation.
    /// The default emits one terminal chunk; a genuinely incremental provider must override this
    /// alongside `generate_streaming` to keep its low-latency behavior and capture its own facts.
    fn generate_streaming_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_chunk: &mut dyn FnMut(AudioChunk),
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedGeneration> {
        let completed = self.generate_with_execution_report(req, on_progress)?;
        if let Some(GenerationOutput::Audio(track)) = &completed.generation.output {
            on_chunk(AudioChunk {
                samples: track.samples.clone(),
                sample_rate: track.sample_rate,
                channels: track.channels,
                index: 0,
            });
        }
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        Ok(completed)
    }

    /// **Generate and report** (sc-22988): the render's [`GenerationReport`] — its output, the
    /// reproducibility record it published ([`AudioParams::artifacts`]) and its non-fatal
    /// warnings (e.g. a truncated autoregressive phase).
    ///
    /// Additive for the reason [`generate_streaming`](Self::generate_streaming) is: a dedicated
    /// default-implemented method instead of new fields on [`GenerationOutput`] / [`AudioTrack`],
    /// whose literals and exhaustive matches span the workspace and its consumers. The default
    /// wraps [`generate`](Self::generate) in [`GenerationReport::from_output`] (no record, no
    /// warnings), so every provider can be driven through it and is byte-for-byte unaffected.
    ///
    /// A provider that publishes records or reports warnings overrides this as its primary
    /// implementation and derives [`generate`](Self::generate) from it. That is the only way to
    /// receive an artifacts-only render ([`SongParams::plan_only`], `output: None`), which
    /// [`generate`](Self::generate) refuses.
    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationReport> {
        self.generate(req, on_progress)
            .map(GenerationReport::from_output)
    }

    /// Generation with an attempt-local execution report. Default implementation is additive for
    /// external implementers and never converts submitted options into claimed resolved facts.
    /// Repository providers override this to capture their actual sampler, RNG and policy choices
    /// and return them only after successful completion and final cancellation checks.
    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedGeneration> {
        let generation = self.generate_with_report(req, on_progress)?;
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        CompletedGeneration::new(
            generation,
            ExecutionIdentity::provider_default(),
            self.descriptor(),
        )
    }

    /// Execute with [`PreparedMemoryExecution`] and [`PhaseObserver`] (`SW-7014` / `ENG-13`).
    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        _execution: Option<&PreparedMemoryExecution>,
        _observer: Option<&mut dyn PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedGeneration> {
        self.generate_with_execution_report(req, on_progress)
    }

    /// Identity of the actual factory arguments for a migrated video provider.
    fn video_load_binding(&self) -> Option<&crate::RenderLoadBinding> {
        None
    }

    /// An existing provider-owned priceable structural evidence tier, if one covers this request.
    fn video_memory_evidence_tier(
        &self,
        _plan: &crate::VideoRenderPlan,
        _req: &GenerationRequest,
    ) -> Result<Option<crate::MemoryNumericTier>> {
        Ok(None)
    }

    /// Map a separately selected catalog evidence row onto its provider's structural request
    /// identity, where applicable. A provider may withhold an unsupported evidence domain.
    fn project_video_memory_context(
        &self,
        plan: &crate::VideoRenderPlan,
        _req: &GenerationRequest,
        context: &mut MemoryRunContext,
    ) -> Result<bool> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        Ok(plan.geometry() == context.geometry)
    }

    /// Compare facts retained at load with the compiled physical layout before allocating.
    fn validate_video_plan(
        &self,
        plan: &crate::VideoRenderPlan,
        _req: &GenerationRequest,
    ) -> Result<()> {
        plan.check_provider(self.descriptor(), self.video_load_binding())
    }

    /// Execute an admitted physical video plan using [`PreparedMemoryExecution`] and [`PhaseObserver`]
    /// (`SW-7014` / `ENG-13`).
    fn generate_video_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &crate::VideoRenderPlan,
        execution: Option<&PreparedMemoryExecution>,
        observer: Option<&mut dyn PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedGeneration> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        plan.run_with_execution(
            req,
            self.memory_strategy_contract(),
            execution,
            observer,
            |observer| {
                self.validate_video_plan(plan, req)?;
                self.generate_with_memory_execution(req, execution, Some(observer), on_progress)
            },
        )
    }

    /// **Open a stateful multi-turn conversational session** (sc-14150) — the stateful counterpart
    /// (path **B**) of the stateless [`Conditioning::ConversationHistory`] carrier (path **A**). A
    /// context-aware conversational TTS model (e.g. MOSS-TTS-Realtime, a voice-agent foundation model)
    /// synthesizes turn *N* conditioned on turns *1..N-1*. The stateless path rebuilds the whole
    /// conversation prefix on every [`generate`](Self::generate) call; a session instead keeps the
    /// model's live cross-turn state (the warm KV cache) **hot across `step`s**, so a turn does not
    /// recompute the prefix — the low-latency real-time voice-agent path, where an upstream LLM feeds
    /// assistant turns incrementally.
    ///
    /// ## Why a session opens from the loaded generator (and not a weight-reloading registration kind)
    ///
    /// The session shares this **already-loaded** model's weights through `&self` — it is *not* a
    /// second registry kind whose `load` would re-read the checkpoint (doubling residency and fighting
    /// the single-backend-per-bundle invariant). Discovery is the additive
    /// [`Capabilities::supports_conversation_session`] flag on the already-registered descriptor,
    /// exactly as [`Capabilities::supports_streaming`] advertises the streaming path. This mirrors how
    /// [`generate_streaming`](Self::generate_streaming) is an **additive, default-implemented** method
    /// on this same trait: every existing [`Generator`] inherits the default below and is byte-for-byte
    /// unaffected.
    ///
    /// `req` carries the conversation-level constants read once at open — the seed base, the audio
    /// sub-block (target sample rate / language), and any [`Conditioning::ReferenceAudio`] voice-clone
    /// clip that is held constant across the whole conversation. Per-turn text + audio arrive through
    /// [`ConversationSession::step`]. The default returns the typed [`Error::Unsupported`]; a provider
    /// advertising [`Capabilities::supports_conversation_session`] overrides it.
    fn open_conversation(
        &self,
        req: &GenerationRequest,
    ) -> Result<Box<dyn ConversationSession + '_>> {
        let _ = req;
        Err(Error::Unsupported(format!(
            "{}: stateful conversational sessions are not supported",
            self.descriptor().id
        )))
    }
}

pub(crate) fn requires_memory_execution(contract: &MemoryProviderContract) -> bool {
    contract.strategies.iter().any(|capability| {
        capability.strategy.is_optimized()
            && matches!(
                capability.support,
                crate::MemoryStrategySupport::Implemented
            )
    })
}

/// A **stateful multi-turn conversational TTS session** (sc-14150, path **B**) — opened from a loaded
/// [`Generator`] via [`Generator::open_conversation`], it holds the model's live cross-turn state (the
/// warm KV cache) so each [`step`](Self::step) synthesizes the next turn conditioned on every prior
/// turn **without** recomputing the conversation prefix. This is the low-latency real-time voice-agent
/// path; the stateless [`Conditioning::ConversationHistory`] carrier (path **A**) is the equivalent
/// batch render.
///
/// **The A≡B equivalence law:** for the same conversation + seed, driving the turns one-per-`step`
/// through a session must emit **byte-identical** audio to rendering the same conversation in one
/// stateless [`generate`](Generator::generate) call carrying the whole
/// [`Conditioning::ConversationHistory`] — the session is a warm-cache *optimization* of the batch
/// path, not a different computation (the multi-turn analogue of the
/// `generate`≡`generate_streaming` law the streaming testkit enforces). The `gen-core-testkit`
/// `check_multi_turn` conformance check enforces this, so a session that drifts from the batch path
/// is a CI failure rather than a field report.
///
/// The trait is object-safe and tensor-free: turns cross the boundary as [`ConversationTurn`] (PCM
/// [`AudioTrack`], never model tokens). A session borrows the loaded model (`+ '_` on the boxed
/// handle) and is dropped to release its state; [`finish`](Self::finish) is an explicit,
/// idempotent close for symmetry with the reference `open → step → finish` handshake.
pub trait ConversationSession {
    /// Advance the conversation by one `turn`, returning that turn's audio.
    ///
    /// - A **synthesis** turn ([`ConversationRole::Assistant`] with `audio: None`) is generated
    ///   conditioned on every prior turn folded into this session, and its generated audio is
    ///   retained as context for later turns; the returned [`AudioTrack`] is the synthesized speech,
    ///   streamed incrementally through `on_chunk` (the [`AudioChunk`] reassembly law holds, as in
    ///   [`generate_streaming`](Generator::generate_streaming)).
    /// - A **context** turn (any turn carrying `audio: Some`) is folded into the session as prior
    ///   context (the user's speech, or a previously-generated assistant turn resumed from another
    ///   session); no synthesis happens and the provided track is returned unchanged (echoed).
    ///
    /// `on_progress` carries the usual step/decode [`Progress`]; cancellation rides
    /// [`GenerationRequest::cancel`] on the request passed to [`Generator::open_conversation`],
    /// returning the typed [`Error::Canceled`] on a mid-turn cancel.
    fn step(
        &mut self,
        turn: &ConversationTurn,
        on_chunk: &mut dyn FnMut(AudioChunk),
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<AudioTrack>;

    /// One completed session turn with its own execution identity. Stateful providers override
    /// this where a synthesized turn is replayable; the compatibility default reports that the
    /// session state and draw scheme were not observed, while preserving the existing audio.
    fn step_with_execution_report(
        &mut self,
        turn: &ConversationTurn,
        on_chunk: &mut dyn FnMut(AudioChunk),
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<CompletedAudioTurn> {
        let audio = self.step(turn, on_chunk, on_progress)?;
        Ok(CompletedAudioTurn::without_identity(audio))
    }

    /// Explicitly close the session, releasing any held state. Idempotent; the default is a no-op
    /// (state is also released on drop). A provider overrides this only if closing can surface an
    /// error worth propagating.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}
