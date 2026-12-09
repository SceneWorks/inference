//! Cooperative cancellation, preview/HDR/prompt-enhancement sinks, and progress events.

use super::*;

/// Cooperative cancellation handle threaded into a request; models, weight loaders, and
/// model-slot swap drivers poll it cooperatively at lifecycle stages, component/slot swap
/// boundaries, batch/tensor decode boundaries, and denoise step boundaries (`WGT-5`, `PIPE-15`).
///
/// Unified directly onto [`core_llm::CancelFlag`] (XL-2 axis 1 / AP9) so media, audio, and LLM
/// requests and load specs share a single canonical cancellation token with zero bridging hops.
pub use core_llm::CancelFlag;

/// One frame of the developing image, handed to a [`PreviewSink`] during denoise.
///
/// The image is a **linear latent→RGB approximation at latent resolution** — for a VAE with an 8×
/// spatial scale that is `width/8 × height/8` (128×128 for a 1024² render), RGB8, three bytes per
/// pixel. It is explicitly **not** a VAE decode: producing it costs one small matmul instead of a
/// full decoder forward, which is what makes a per-step preview affordable. Consumers should
/// upscale it for display and must not treat it as the render's output.
///
/// `current` / `total` are 1-based and mirror [`Progress::Step`], so a consumer can drive one
/// progress indicator from either. `current` advances monotonically and never exceeds `total`; a
/// solver that evaluates the model more than once per step (Heun-family) emits at most one frame
/// per schedule position rather than overrunning the count.
#[derive(Clone, Debug)]
pub struct PreviewFrame {
    /// 1-based schedule position this frame was projected from.
    pub current: u32,
    /// Total denoise steps in this trajectory.
    pub total: u32,
    /// Latent-resolution RGB8 approximation of the developing image.
    pub image: crate::media::Image,
}

/// Per-step preview sink threaded onto a request ([`GenerationRequest::preview`]).
///
/// The [`CancelFlag`] pattern: a cheap cloneable handle carried as a request **field**, not a
/// [`Progress`] variant — `Progress` stays `Copy` and no exhaustive match downstream changes. The
/// inert [`default`](Default::default) is free: a supporting engine gates the projection on
/// [`is_active`](Self::is_active) and does no work at all when nobody is listening.
///
/// **Emission is synchronous and on the denoise thread**, so the closure must return promptly —
/// forward the frame to a channel rather than encoding or rendering inside it. Support is
/// per-engine and opt-in; an engine that never emits is indistinguishable from an inert sink.
///
/// [`GenerationRequest::preview`]: crate::GenerationRequest::preview
#[derive(Clone, Default)]
pub struct PreviewSink(Option<Arc<dyn Fn(PreviewFrame) + Send + Sync>>);

impl PreviewSink {
    /// Build an active sink from a callback. The callback runs on the denoise thread, once per
    /// emitted frame.
    pub fn new(sink: impl Fn(PreviewFrame) + Send + Sync + 'static) -> Self {
        Self(Some(Arc::new(sink)))
    }

    /// Whether anyone is listening. Engines gate the projection work on this so an inert sink
    /// costs one branch per denoise evaluation.
    pub fn is_active(&self) -> bool {
        self.0.is_some()
    }

    /// Deliver one frame. A no-op on an inert sink.
    pub fn emit(&self, frame: PreviewFrame) {
        if let Some(sink) = &self.0 {
            sink(frame);
        }
    }
}

impl std::fmt::Debug for PreviewSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PreviewSink")
            .field(&self.is_active())
            .finish()
    }
}

/// One decoded HDR frame, handed to an [`HdrFrameSink`] as the render produces it (sc-18790).
///
/// [`working`](Self::working) carries the VAE's decode output already mapped out of the `[-1, 1]`
/// convention (`gen_core_image::hdr::from_vae_range`) but **before** any transfer — the
/// compressed `[0, 1]` working-space signal. That is deliberately the earliest common ancestor of
/// the two output sinks: a consumer derives the EXR payload with
/// `gen_core_image::hdr::working_frame_to_exr_payload` and the HLG master's
/// scene-linear input with
/// `gen_core_image::hdr::working_frame_to_hlg_linear`. Emitting the working
/// signal once, rather than both derivations, keeps one frame in flight instead of two — and for
/// [`HdrColorSpace::SrgbLinear`](crate::hdr::HdrColorSpace::SrgbLinear) the two derivations are
/// the same pixels anyway.
///
/// `index` is 0-based and increments by one per frame with no gaps; `total` is the clip's frame
/// count.
#[derive(Clone, Debug)]
pub struct HdrOutputFrame {
    /// 0-based position of this frame in the clip.
    pub index: u32,
    /// Total frames in the clip.
    pub total: u32,
    /// The colour space the request opted into — the key to interpreting `working` and to
    /// choosing the EXR header tags.
    pub color_space: crate::hdr::HdrColorSpace,
    /// The VAE working-space signal for this frame, `[0, 1]`.
    pub working: crate::media::HdrFrame,
}

/// HDR output sink threaded onto a request
/// ([`HdrRequest::sink`](crate::generator::HdrRequest::sink)).
///
/// The [`PreviewSink`] pattern, for the same reason: a cheap cloneable handle carried as a
/// request **field** so no downstream `match` on [`GenerationOutput`](crate::GenerationOutput)
/// changes, and so the frames stream out as they decode instead of the whole scene-linear clip
/// being materialized in the output struct. A 121-frame 1080p `f32` clip is ~3 GB — streaming is
/// not an optimization here, it is what makes the feature fit in memory at all.
///
/// **Emission is synchronous and on the decode thread**, so the closure must return promptly —
/// hand the frame to a writer thread rather than encoding EXR or running libx265 inside it.
#[derive(Clone, Default)]
pub struct HdrFrameSink(Option<Arc<dyn Fn(HdrOutputFrame) + Send + Sync>>);

impl HdrFrameSink {
    /// Build an active sink from a callback. The callback runs on the decode thread, once per
    /// decoded frame.
    pub fn new(sink: impl Fn(HdrOutputFrame) + Send + Sync + 'static) -> Self {
        Self(Some(Arc::new(sink)))
    }

    /// Whether anyone is listening. Engines gate the (comparatively expensive) HDR frame
    /// materialization on this.
    pub fn is_active(&self) -> bool {
        self.0.is_some()
    }

    /// Deliver one frame. A no-op on an inert sink.
    pub fn emit(&self, frame: HdrOutputFrame) {
        if let Some(sink) = &self.0 {
            sink(frame);
        }
    }
}

impl std::fmt::Debug for HdrFrameSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("HdrFrameSink")
            .field(&self.is_active())
            .finish()
    }
}

/// The request-local outcome of optional prompt enhancement.
///
/// This is deliberately a small, tensor-free fact rather than a log convention. Consumers use it
/// to distinguish an enhancer that ran and produced an accepted caption from a safe fallback
/// and from the identity path where enhancement was not requested. A valid accepted answer can
/// match an already-rich original prompt; `Enhanced` is not a claim that its bytes must differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptEnhancementOutcome {
    /// The enhancer ran and the provider consumed its non-empty accepted answer (possibly unchanged).
    Enhanced,
    /// Enhancement was requested, but the provider safely consumed the original prompt instead.
    Fallback,
    /// Enhancement was not requested; the effective prompt is the original prompt byte-for-byte.
    Absent,
}

/// Engine-owned prompt provenance emitted for one generation request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptEnhancementReport {
    pub outcome: PromptEnhancementOutcome,
    /// The user-authored prompt passed into the request. Consumers retain this for replay/editing.
    pub original_prompt: String,
    /// The exact prompt encoded by the diffusion/video model.
    pub effective_prompt: String,
    /// Stable, non-sensitive reason code for a fallback. `None` for enhanced/absent outcomes.
    pub fallback_reason: Option<String>,
    /// The enhancer's mode, for an enhancer that has several (sc-26238: the FLUX 3 upsampler's
    /// system-prompt key — `t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`). `None` for single-mode
    /// enhancers and for the bypass/absent paths.
    pub mode: Option<String>,
    /// The locked box annotations the effective prompt was required to preserve, as the exact
    /// canvas-row JSON text the enhancer was given (sc-26238: `bbox.to_canvas` rows). `None`
    /// when the request locked nothing. Present on the bypass path too, where the rows are
    /// appended to the prompt as typed.
    pub locked_annotations: Option<String>,
}

impl PromptEnhancementReport {
    pub fn absent(prompt: impl Into<String>) -> Self {
        let prompt = prompt.into();
        Self {
            outcome: PromptEnhancementOutcome::Absent,
            original_prompt: prompt.clone(),
            effective_prompt: prompt,
            fallback_reason: None,
            mode: None,
            locked_annotations: None,
        }
    }

    pub fn enhanced(
        original_prompt: impl Into<String>,
        effective_prompt: impl Into<String>,
    ) -> Self {
        Self {
            outcome: PromptEnhancementOutcome::Enhanced,
            original_prompt: original_prompt.into(),
            effective_prompt: effective_prompt.into(),
            fallback_reason: None,
            mode: None,
            locked_annotations: None,
        }
    }

    pub fn fallback(prompt: impl Into<String>, reason: impl Into<String>) -> Self {
        let prompt = prompt.into();
        Self {
            outcome: PromptEnhancementOutcome::Fallback,
            original_prompt: prompt.clone(),
            effective_prompt: prompt,
            fallback_reason: Some(reason.into()),
            mode: None,
            locked_annotations: None,
        }
    }

    /// Record the enhancer's mode (see [`mode`](Self::mode)).
    pub fn with_mode(mut self, mode: impl Into<String>) -> Self {
        self.mode = Some(mode.into());
        self
    }

    /// Record the locked annotations (see [`locked_annotations`](Self::locked_annotations)).
    pub fn with_locked_annotations(mut self, rows: impl Into<String>) -> Self {
        self.locked_annotations = Some(rows.into());
        self
    }
}

/// Synchronous request-local sink for [`PromptEnhancementReport`].
///
/// Supporting providers emit one report before encoding the effective prompt. A fallible consumer
/// can reject the effective prompt at this boundary and stop generation.
#[derive(Clone, Default)]
pub struct PromptEnhancementSink(Option<Arc<PromptEnhancementConsumer>>);

type PromptEnhancementConsumer = dyn Fn(PromptEnhancementReport) -> crate::Result<()> + Send + Sync;

impl PromptEnhancementSink {
    pub fn new(sink: impl Fn(PromptEnhancementReport) + Send + Sync + 'static) -> Self {
        Self::new_fallible(move |report| {
            sink(report);
            Ok(())
        })
    }

    pub fn new_fallible(
        sink: impl Fn(PromptEnhancementReport) -> crate::Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self(Some(Arc::new(sink)))
    }

    pub fn is_active(&self) -> bool {
        self.0.is_some()
    }

    pub fn emit(&self, report: PromptEnhancementReport) -> crate::Result<()> {
        self.0.as_ref().map_or(Ok(()), |sink| sink(report))
    }
}

impl std::fmt::Debug for PromptEnhancementSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PromptEnhancementSink")
            .field(&self.is_active())
            .finish()
    }
}

/// A progress event streamed to the caller during a long `generate` / `apply`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    /// Optional exact prompt-upsampling decision boundary, before text/reference encoding.
    /// Emitted once only when enhancement was requested: the final caption is materialized,
    /// PUP device work synchronized, and any staged owner released/allocator drain completed.
    /// A completed fallback also emits this event; inspect the prompt-enhancement report for
    /// its outcome/cause rather than interpreting this as positive inference evidence.
    /// Resident owners may remain cached. This Rust callback event is not a wire message,
    /// denoising step, or terminal generation result; consumers not pricing phases may ignore it.
    PromptUpsamplingComplete,
    /// The preceding `Loading(EncodingPrompt)` stage yielded control back to its caller.
    /// This logical boundary does not force lazy device work or imply synchronization, successful
    /// full conditioning, or a denoising step. Further reference conditioning may follow.
    /// Supplied/reused conditioning that skips the encoding stage emits neither boundary.
    PromptEncodingComplete,
    /// Optional exact phase boundary: all text and reference conditioning has been materialized
    /// and its device work successfully synchronized, before the first denoiser forward. Emitted
    /// once per request by adopting providers, on resident and staged paths. This is not a step,
    /// loading event or terminal result; consumers that do not price phases may ignore it.
    ConditioningComplete,
    /// Denoising step `current` of `total` (1-based).
    Step { current: u32, total: u32 },
    /// Output decoding is underway (for example, VAE decoding or audio vocoding).
    Decoding,
    /// A component load or prompt-encoding phase is starting. Component phases describe actual
    /// construction; `EncodingPrompt` is computation and is paired with `PromptEncodingComplete`
    /// even when a request reuses resident model components.
    Loading(LoadPhase),
    /// The optional prompt-upsampling stage is decoding (sc-26238): `tokens` content tokens of
    /// at most `max_tokens` generated so far, emitted once at `0` when the stage starts and once
    /// per streamed token. Fires before any `Step` (it rewrites the prompt the encoder will
    /// read) and never on a request that did not ask for enhancement, so a consumer that does
    /// not know it can ignore it without losing the step contract.
    Upsampling { tokens: u32, max_tokens: u32 },
    /// Separate output post-processing has begun after decoded media was produced (for example,
    /// an audio provenance watermark). This is computation, not component I/O, export, success,
    /// or a device synchronization guarantee. Emit only when that work is actually performed.
    PostProcessing,
}

/// Which component the residency seam is loading when it emits [`Progress::Loading`] (sc-11126).
/// Unified canonically with [`core_llm::LoadPhase`] (XL-2 axis 2).
pub use core_llm::LoadPhase;

/// Bridge a `gen_core::Progress` sink into a [`core_llm::GenerationProgressObserver`] (XL-2 axis 2).
///
/// Maps `EncodingPrompt` onto paired `Progress::Loading(LoadPhase::EncodingPrompt)` /
/// `Progress::PromptEncodingComplete` boundaries (matching [`with_prompt_encoding`]) and maps
/// `Generating` onto `Progress::Decoding` without breaking existing `GenerationProgressObserver`
/// or `StreamEvent` callbacks.
pub fn generation_progress_observer_for(
    on_progress: impl Fn(Progress) + Send + Sync + 'static,
) -> core_llm::GenerationProgressObserver {
    let encoding_active = AtomicBool::new(false);
    core_llm::GenerationProgressObserver::new(move |phase| {
        if phase != Some(core_llm::GenerationPhase::EncodingPrompt)
            && encoding_active.swap(false, Ordering::SeqCst)
        {
            on_progress(Progress::PromptEncodingComplete);
        }
        match phase {
            Some(core_llm::GenerationPhase::EncodingPrompt) => {
                if !encoding_active.swap(true, Ordering::SeqCst) {
                    on_progress(Progress::Loading(LoadPhase::EncodingPrompt));
                }
            }
            Some(core_llm::GenerationPhase::Prefilling) => {}
            Some(core_llm::GenerationPhase::Generating) => {
                on_progress(Progress::Decoding);
            }
            None => {}
        }
    })
}

/// Unified runtime progress event across media/audio execution, LLM generation phases, and shared
/// file load activity (XL-2 axes 2 & 3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeProgress {
    /// Media or audio generator/transform progress event.
    Media(Progress),
    /// LLM generation phase transition (`None` clears compute activity on completion/unwind).
    LlmPhase(Option<core_llm::GenerationPhase>),
    /// Shared file-reader load/verify/check activity (`None` clears I/O activity when idle).
    LoadActivity(Option<crate::load_activity::LoadActivity>),
}

/// Single cloneable progress sink that fans out media/audio [`Progress`], LLM
/// [`core_llm::GenerationProgressObserver`], and [`crate::load_activity::LoadActivityObserver`]
/// observations into one callback (XL-2 axes 2 & 3).
#[derive(Clone)]
pub struct UnifiedProgressSink(Arc<dyn Fn(RuntimeProgress) + Send + Sync>);

impl std::fmt::Debug for UnifiedProgressSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedProgressSink")
            .finish_non_exhaustive()
    }
}

impl UnifiedProgressSink {
    /// Build a unified sink over one non-blocking callback.
    pub fn new(callback: impl Fn(RuntimeProgress) + Send + Sync + 'static) -> Self {
        Self(Arc::new(callback))
    }

    /// Emit one media/audio [`Progress`] event.
    pub fn emit_media(&self, progress: Progress) {
        (self.0)(RuntimeProgress::Media(progress));
    }

    /// Return a `FnMut(Progress)` closure suitable for `Generator::generate` / `AudioTransform::apply`.
    pub fn media_callback(&self) -> impl FnMut(Progress) + '_ {
        move |progress| self.emit_media(progress)
    }

    /// Build a [`core_llm::GenerationProgressObserver`] forwarding LLM phase updates into this sink.
    pub fn llm_observer(&self) -> core_llm::GenerationProgressObserver {
        let sink = Arc::clone(&self.0);
        core_llm::GenerationProgressObserver::new(move |phase| {
            sink(RuntimeProgress::LlmPhase(phase));
        })
    }

    /// Install a thread-bound [`crate::load_activity::LoadActivityObserver`] forwarding file I/O
    /// progress into this sink.
    pub fn install_load_activity(&self) -> crate::load_activity::LoadActivityObserver {
        let sink = Arc::clone(&self.0);
        crate::load_activity::LoadActivityObserver::new(move |activity| {
            sink(RuntimeProgress::LoadActivity(activity));
        })
    }
}

/// Bracket a logical prompt-encoding call without evaluating, synchronizing, or altering its result.
/// The closing event also clears the stage when the encoder returns an error or cancellation.
pub fn with_prompt_encoding<T, E>(
    on_progress: &mut dyn FnMut(Progress),
    encode: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    on_progress(Progress::Loading(LoadPhase::EncodingPrompt));
    let result = encode();
    on_progress(Progress::PromptEncodingComplete);
    result
}

#[cfg(test)]
mod prompt_progress_tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn logical_encoding_closes_on_success_error_and_cancellation_without_extra_work() {
        for outcome in [
            Ok(7),
            Err(crate::Error::Canceled),
            Err(crate::Error::Msg("encode".into())),
        ] {
            let active = Cell::new(false);
            let calls = Cell::new(0);
            let ends = Cell::new(0);
            let result = with_prompt_encoding(
                &mut |event| match event {
                    Progress::Loading(LoadPhase::EncodingPrompt) => assert!(!active.replace(true)),
                    Progress::PromptEncodingComplete => {
                        assert!(active.replace(false));
                        ends.set(ends.get() + 1);
                    }
                    _ => panic!("unexpected encoding event: {event:?}"),
                },
                || {
                    assert!(
                        active.get(),
                        "the callback executes within the encoding stage"
                    );
                    calls.set(calls.get() + 1);
                    outcome
                },
            );
            assert!(!active.get());
            assert_eq!(calls.get(), 1);
            assert_eq!(ends.get(), 1);
            match result {
                Ok(value) => assert_eq!(value, 7),
                Err(crate::Error::Canceled) => {}
                Err(crate::Error::Msg(message)) => assert_eq!(message, "encode"),
                other => panic!("result changed: {other:?}"),
            }
        }
    }

    #[test]
    fn xl2_runtime_types_are_identical_and_progress_bridge_preserves_phase_boundaries() {
        // Type-identity checks across XL-2 axes 1, 2, and 4.
        assert_eq!(
            std::any::TypeId::of::<CancelFlag>(),
            std::any::TypeId::of::<core_llm::CancelFlag>()
        );
        assert_eq!(
            std::any::TypeId::of::<LoadPhase>(),
            std::any::TypeId::of::<core_llm::LoadPhase>()
        );
        assert_eq!(
            std::any::TypeId::of::<WeightsSource>(),
            std::any::TypeId::of::<core_llm::WeightsSource>()
        );
        assert_eq!(
            std::any::TypeId::of::<OffloadPolicy>(),
            std::any::TypeId::of::<core_llm::OffloadPolicy>()
        );

        let bridged = Arc::new(Mutex::new(Vec::new()));
        let out = Arc::clone(&bridged);
        let observer = generation_progress_observer_for(move |ev| out.lock().unwrap().push(ev));
        let req = core_llm::TextLlmRequest {
            progress: Some(observer),
            ..Default::default()
        };
        {
            let _guard = req.install_progress();
            {
                let _enc = core_llm::GenerationProgressScope::enter(
                    core_llm::GenerationPhase::EncodingPrompt,
                );
            }
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
        }
        assert_eq!(
            *bridged.lock().unwrap(),
            vec![
                Progress::Loading(LoadPhase::EncodingPrompt),
                Progress::PromptEncodingComplete,
                Progress::Decoding,
            ]
        );

        // UnifiedProgressSink receives media, LLM phase, and LoadActivity through one sink.
        let unified_events = Arc::new(Mutex::new(Vec::new()));
        let u_out = Arc::clone(&unified_events);
        let sink = UnifiedProgressSink::new(move |ev| u_out.lock().unwrap().push(ev));
        sink.emit_media(Progress::Step {
            current: 1,
            total: 4,
        });
        {
            let _io = sink.install_load_activity();
            let scope = crate::load_activity::LoadActivityScope::file(
                crate::load_activity::LoadActivityPhase::Loading,
                "model.safetensors",
                Some(64),
            );
            scope.update(64);
            scope.finish();
        }
        let llm_req = core_llm::TextLlmRequest {
            progress: Some(sink.llm_observer()),
            ..Default::default()
        };
        {
            let _guard = llm_req.install_progress();
            core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);
        }
        let captured = unified_events.lock().unwrap();
        assert!(captured.iter().any(|e| matches!(
            e,
            RuntimeProgress::Media(Progress::Step {
                current: 1,
                total: 4
            })
        )));
        assert!(captured
            .iter()
            .any(|e| matches!(e, RuntimeProgress::LoadActivity(Some(a)) if a.bytes_read == 64)));
        assert!(captured.iter().any(|e| matches!(
            e,
            RuntimeProgress::LlmPhase(Some(core_llm::GenerationPhase::Generating))
        )));
    }

    #[test]
    fn artifact_seal_and_prepared_file_pins_convert_to_core_llm_without_rehashing() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("weights.safetensors");
        std::fs::write(&file, b"sealed-llm-weights").unwrap();

        let seal = ArtifactSeal::pin(&file).unwrap();
        let llm_seal: core_llm::SourceSeal = (&seal).into();
        assert_eq!(llm_seal.loader_path(), seal.loader_path());
        assert_eq!(llm_seal.content_sha256(), seal.content_sha256());
        assert!(llm_seal.verify_unchanged().is_ok());

        let mut gen_spec = LoadSpec::new(WeightsSource::File(file.clone()));
        gen_spec.prepare_file_sources().unwrap();
        let llm_pins: core_llm::PreparedSourcePins = gen_spec.prepared_file_pins().into();
        let llm_spec = core_llm::LoadSpec::from_weights_source(WeightsSource::File(file.clone()))
            .with_prepared_pins(llm_pins);
        assert!(llm_spec.verify_source_pins().is_ok());

        std::fs::write(&file, b"tampered-weights-bytes").unwrap();
        assert!(matches!(
            llm_spec.verify_source_pins(),
            Err(core_llm::Error::Unsupported(_))
        ));
    }
}
