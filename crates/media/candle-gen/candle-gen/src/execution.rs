//! Observations from the execution that produced an output, never from submitted options.
//!
//! Candle providers execute synchronously. A stack scoped to that calling thread lets the shared
//! sampler and decoder report their resolved decisions without changing the public request ABI.
//! Each invocation owns a fresh frame; nested generation, errors and unwinding cannot reuse it.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    marker::PhantomData,
    rc::Rc,
};

use candle_core::{DType, Device};
use gen_core::generator::{
    CompletedGeneration, ExecutionDraw, ExecutionFact, ExecutionIdentity, ExecutionRandomness,
    ExecutionReplaySupport, ExecutionUnavailable, GenerationOutput, GenerationRequest, Generator,
    NumericScheduleDigest, ResolvedExecutionIdentity, EXECUTION_IDENTITY_VERSION,
};
use gen_core::Progress;
use gen_core::{PromptEnhancementReport, PromptEnhancementSink};
use serde_json::{json, Value};

#[derive(Default)]
struct Observations {
    non_deterministic: Option<String>,
    rng_schemes: Vec<String>,
    current_output: usize,
    draws: Vec<ExecutionDraw>,
    schedules: Vec<Value>,
    policies: BTreeMap<String, Value>,
    runtimes: Vec<Value>,
    missing: Vec<String>,
    chained_denoise: Option<gen_core::ChainedDenoiseExecutionReport>,
    step_cache: Option<gen_core::StepCacheTelemetry>,
}

struct Frame {
    id: u64,
    observations: Observations,
}

thread_local! {
    static NEXT_ATTEMPT: Cell<u64> = const { Cell::new(0) };
    static ATTEMPTS: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    static SUSPENDED_DEPTH: Cell<usize> = const { Cell::new(0) };
}

pub struct Attempt {
    id: u64,
    _thread: PhantomData<Rc<()>>,
    active: bool,
}
impl Attempt {
    pub fn begin() -> Self {
        let id = NEXT_ATTEMPT.get();
        NEXT_ATTEMPT.set(id.wrapping_add(1));
        ATTEMPTS.with_borrow_mut(|stack| {
            stack.push(Frame {
                id,
                observations: Observations::default(),
            })
        });
        Self {
            id,
            active: true,
            _thread: PhantomData,
        }
    }
    fn finish(mut self) -> Observations {
        let result = ATTEMPTS.with_borrow_mut(|stack| {
            let index = stack
                .iter()
                .position(|frame| frame.id == self.id)
                .expect("live attempt");
            stack.remove(index).observations
        });
        // Drop must not pop the enclosing attempt.
        self.disarm();
        result
    }
    /// A focused model proof can inspect actual operation observations even when the full
    /// replay identity is unavailable (for example, a model with an installed LoRA).
    #[cfg(any(test, feature = "testkit"))]
    pub fn finish_probe_policies(self) -> BTreeMap<String, Value> {
        self.finish().policies
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}
impl Drop for Attempt {
    fn drop(&mut self) {
        if self.active {
            ATTEMPTS.with_borrow_mut(|stack| {
                stack.retain(|frame| frame.id != self.id);
            });
        }
    }
}

fn observe(f: impl FnOnce(&mut Observations)) {
    ATTEMPTS.with_borrow_mut(|stack| {
        if stack.len() <= SUSPENDED_DEPTH.get() {
            return;
        }
        if let Some(attempt) = stack.last_mut() {
            f(&mut attempt.observations);
        }
    });
}

/// Select the output currently being decoded after a staged batch denoise.
pub fn output_index(index: usize) {
    observe(|attempt| attempt.current_output = index);
}

/// Report a source-backed limitation of exact replay despite complete observed execution facts.
pub fn non_deterministic(reason: &str) {
    observe(|attempt| attempt.non_deterministic = Some(reason.into()));
}

/// Record an actual RNG implementation used by a stream.
pub fn rng_scheme(scheme: &str) {
    observe(|attempt| {
        if !attempt.rng_schemes.iter().any(|known| known == scheme) {
            attempt.rng_schemes.push(scheme.into());
        }
    });
}

/// Observe an actual seed constructor without changing its value or RNG implementation.
pub fn seed(purpose: &str, seed: u64) -> u64 {
    stream(purpose, seed);
    seed
}

/// Record the seed actually handed to a random stream, in completed output order.
pub fn draw(purpose: &str, seed: u64, output_index: usize) {
    observe(|attempt| {
        attempt.current_output = output_index;
        attempt.draws.push(ExecutionDraw {
            output_index,
            purpose: purpose.into(),
            seed: Some(seed),
            noise_sha256: None,
        });
    });
}

/// Bind explicitly supplied noise to its output without inventing a seed.
pub fn noise(purpose: &str, values: &[f32], output_index: usize) {
    observe(|attempt| match NumericScheduleDigest::f32_values(values) {
        Ok(digest) => {
            attempt.current_output = output_index;
            attempt.draws.push(ExecutionDraw {
                output_index,
                purpose: purpose.into(),
                seed: None,
                noise_sha256: Some(digest.sha256),
            });
        }
        Err(error) => attempt.missing.push(error.to_string()),
    });
}

/// Record an additional stream for the currently executing output.
pub fn stream(purpose: &str, seed: u64) {
    observe(|attempt| {
        attempt.draws.push(ExecutionDraw {
            output_index: attempt.current_output,
            purpose: purpose.into(),
            seed: Some(seed),
            noise_sha256: None,
        })
    });
}

/// Record the exact schedule consumed by a selected sampler, after default/fallback resolution.
pub fn schedule(sampler: &str, values: &[f32], estimator: &str) {
    record_schedule(
        sampler,
        NumericScheduleDigest::f32_values(values),
        estimator,
    );
}

/// Record an executed operation which has no diffusion schedule, for example a source roundtrip.
pub fn without_schedule(operation: &str, reason: &str, estimator: &str) {
    observe(|attempt| {
        attempt.schedules.push(json!({
        "sampler": operation, "schedule": {"state":"not_applicable","reason":reason}, "estimator": estimator,
    }))
    });
}

/// The f64 form preserves native schedules without an f32 round trip.
pub fn schedule_f64(sampler: &str, values: &[f64], estimator: &str) {
    record_schedule(
        sampler,
        NumericScheduleDigest::f64_values(values),
        estimator,
    );
}

fn record_schedule(
    sampler: &str,
    digest: gen_core::core_llm::Result<NumericScheduleDigest>,
    estimator: &str,
) {
    observe(|attempt| match digest {
        Ok(digest) => attempt.schedules.push(json!({
            "sampler": sampler, "schedule": digest, "estimator": estimator,
        })),
        Err(error) => attempt.missing.push(error.to_string()),
    });
}

/// Record a resolved quality/memory/decoder decision at the operation consuming it.
/// Repeated stages retain their order rather than overwriting an earlier decision.
pub fn policy(key: &str, value: Value) {
    observe(|attempt| {
        let values = attempt
            .policies
            .entry(key.into())
            .or_insert_with(|| json!([]));
        let values = values.as_array_mut().expect("policy list");
        if let Some(last) = values.last_mut().filter(|last| last["value"] == value) {
            last["repetitions"] = json!(last["repetitions"].as_u64().unwrap_or(1) + 1);
        } else {
            values.push(json!({"value": value, "repetitions": 1}));
        }
    });
}

/// Observe a consumed f32 control without changing its value; preserve its exact bits.
pub fn f32_policy(key: &str, value: f32) -> f32 {
    match ExecutionFact::f32_bits(value) {
        Ok(ExecutionFact::Resolved { value }) => policy(key, value),
        Err(error) => unavailable(&error.to_string()),
        _ => unreachable!(),
    }
    value
}

/// Observe a consumed f64 control without narrowing it to f32.
pub fn f64_policy(key: &str, value: f64) -> f64 {
    match ExecutionFact::f64_bits(value) {
        Ok(ExecutionFact::Resolved { value }) => policy(key, value),
        Err(error) => unavailable(&error.to_string()),
        _ => unreachable!(),
    }
    value
}

/// A retained selected stack is not evidence of the bytes/targets actually installed at load.
/// Adapter-bearing routes without a retained installation receipt must fail closed.
pub fn unobserved_adapters(selected_count: usize, owner: &str) {
    if selected_count != 0 {
        unavailable(&format!("{owner}: loaded adapters have no retained byte-bound installation receipt; selected adapter count {selected_count} cannot attest the applied stack"));
    }
}

/// Bind persisted native checkpoints to the actual device and numeric policy.
/// CUDA ordinals can be reassigned by visibility settings, so CUDA uses the current
/// context's physical UUID and SM along with the precision policy of its GEMMs.
pub fn checkpoint_device_binding(device: &Device) -> gen_core::Result<String> {
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        use candle_core::cuda_backend::{
            gemm_reduced_precision_bf16, gemm_reduced_precision_f16, gemm_reduced_precision_f32,
        };

        let cuda = device.as_cuda_device().map_err(crate::CandleError::from)?;
        let stream = cuda.cuda_stream();
        let context = stream.context();
        let uuid = context
            .uuid()
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        let (major, minor) = context
            .compute_capability()
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        return Ok(format!(
            "cuda:{uuid:?}:sm_{major}{minor}:reduced_gemm={:?}",
            [
                gemm_reduced_precision_f32(),
                gemm_reduced_precision_f16(),
                gemm_reduced_precision_bf16(),
            ],
        ));
    }
    Ok(format!(
        "{:?}:{}",
        device.location(),
        std::env::consts::ARCH
    ))
}

/// Verify that native work still runs under the device and numeric policy used at admission.
pub fn verify_checkpoint_device_binding(device: &Device, admitted: &str) -> gen_core::Result<()> {
    if checkpoint_device_binding(device)? != admitted {
        return Err(gen_core::Error::Unsupported(
            "native device or CUDA GEMM precision changed during window execution".into(),
        ));
    }
    Ok(())
}

/// Record actual compute storage, not the requested or default device/precision.
pub fn runtime(device: &Device, dtype: DType) {
    observe(|attempt| {
        let value =
            json!({"device": format!("{:?}", device.location()), "dtype": format!("{dtype:?}")});
        if attempt.runtimes.last() != Some(&value) {
            attempt.runtimes.push(value);
        }
    });
}

/// Bind a component's observed compute tensor to the attempt, distinct from sampler latents.
pub fn component_runtime(component: &str, device: &Device, dtype: DType) {
    runtime(device, dtype);
    policy(
        &format!("compute_component/{component}"),
        json!({"device": format!("{:?}", device.location()), "dtype": format!("{dtype:?}")}),
    );
}

/// A route with an unobservable decision must explicitly refuse exact replay.
pub fn unavailable(detail: &str) {
    observe(|attempt| attempt.missing.push(detail.into()));
}

/// Invoke a consumer callback without treating its work as this provider's execution.
/// Nested completed-report calls start a separate active frame and remain observable.
pub fn outside_attempt<T>(body: impl FnOnce() -> T) -> T {
    let depth = ATTEMPTS.with_borrow(|stack| stack.len());
    struct Resume(usize);
    impl Drop for Resume {
        fn drop(&mut self) {
            SUSPENDED_DEPTH.set(self.0);
        }
    }
    let _resume = Resume(SUSPENDED_DEPTH.replace(depth));
    body()
}

/// Deliver a prompt fact to the consumer without recording work it runs as provider execution.
pub fn emit_prompt_enhancement(sink: &PromptEnhancementSink, report: PromptEnhancementReport) {
    outside_attempt(|| sink.emit(report));
}

/// Run a standalone image provider entry point with the same attempt-local contract.
pub fn capture_direct(
    descriptor: &gen_core::ModelDescriptor,
    cancel: &gen_core::CancelFlag,
    body: impl FnOnce() -> gen_core::Result<GenerationOutput>,
) -> gen_core::Result<CompletedGeneration> {
    capture_direct_report(descriptor, cancel, || {
        body().map(gen_core::GenerationReport::from_output)
    })
}

/// Record the structured chained-denoise execution receipt emitted by the shared chained runner
/// (`SW-7047` / `OPT-6`). Attached automatically to [`gen_core::GenerationReport::chained_denoise`]
/// when the provider runs inside a capture scope.
pub fn chained_denoise(report: gen_core::ChainedDenoiseExecutionReport) {
    observe(|attempt| attempt.chained_denoise = Some(report));
}

/// Record optional diffusion step-cache execution telemetry (`SW-7444` / `OPT-17`).
/// Attached automatically to [`gen_core::GenerationReport::step_cache`] when running inside a
/// capture scope; multiple stages in one request merge their counts.
pub fn step_cache(telemetry: gen_core::StepCacheTelemetry) {
    observe(|attempt| {
        let merged = match &mut attempt.step_cache {
            Some(existing) => {
                existing.merge(telemetry);
                *existing
            }
            None => {
                attempt.step_cache = Some(telemetry);
                telemetry
            }
        };
        attempt.policies.insert(
            "step_cache".into(),
            json!({
                "strategy": merged.strategy.as_str(),
                "threshold": merged.threshold,
                "skipped_steps": merged.skipped_steps,
                "evaluated_steps": merged.evaluated_steps,
            }),
        );
    });
}

/// Run a standalone image provider entry point returning a full [`gen_core::GenerationReport`]
/// (preserving `pag`, `warnings`, `prefix_kv_cache`, `artifacts`, etc.) under the same attempt-local contract.
pub fn capture_direct_report(
    descriptor: &gen_core::ModelDescriptor,
    cancel: &gen_core::CancelFlag,
    body: impl FnOnce() -> gen_core::Result<gen_core::GenerationReport>,
) -> gen_core::Result<CompletedGeneration> {
    let attempt = Attempt::begin();
    let mut generation = body()?;
    if cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    let output = generation.output.as_ref().ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "{}: standalone image route produced no output",
            descriptor.id
        ))
    })?;
    let mut observations = attempt.finish();
    if generation.chained_denoise.is_none() {
        generation.chained_denoise = observations.chained_denoise.take();
    }
    if generation.step_cache.is_none() {
        generation.step_cache = observations.step_cache.take();
    }
    let execution = observations.identity(descriptor, &output_facts(Some(output)));
    CompletedGeneration::new(generation, execution, descriptor)
}

/// Run one provider attempt and bind only observations from that invocation to its output.
/// The provider overrides `generate_with_execution_report` with this helper. Its normal/direct
/// implementation remains the execution owner. The trait's streaming report forwards here too.
pub fn capture<G: Generator + ?Sized>(
    generator: &G,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
) -> gen_core::Result<CompletedGeneration> {
    capture_with(generator, req, on_progress, || {})
}

/// Capture provider state selected when the model was loaded, before executing the attempt.
pub fn capture_with<G: Generator + ?Sized>(
    generator: &G,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
    loaded_policy: impl FnOnce(),
) -> gen_core::Result<CompletedGeneration> {
    capture_generation(generator.descriptor(), req, on_progress, |on_progress| {
        loaded_policy();
        generator.generate_with_report(req, on_progress)
    })
}

/// The admitted-runner counterpart of [`capture_with`] backed by
/// [`PreparedMemoryExecution`](gen_core::PreparedMemoryExecution) and
/// [`PhaseObserver`](gen_core::PhaseObserver) (`SW-7014`).
pub fn capture_planned_with_execution<G: Generator + ?Sized>(
    generator: &G,
    req: &GenerationRequest,
    plan: &gen_core::RenderPlan,
    execution: Option<&gen_core::PreparedMemoryExecution>,
    observer: Option<&mut dyn gen_core::PhaseObserver>,
    on_progress: &mut dyn FnMut(Progress),
    loaded_policy: impl FnOnce(),
) -> gen_core::Result<CompletedGeneration> {
    capture_generation(generator.descriptor(), req, on_progress, |on_progress| {
        loaded_policy();
        generator.generate_planned_with_memory_execution(
            req,
            plan,
            execution,
            observer,
            on_progress,
        )
    })
}

/// Active [`PhaseObserver`](gen_core::PhaseObserver) guard for `VideoDenoisePhase` trajectories
/// (`SW-7014`).
pub struct ActiveVideoDenoiseObserver<'o>(Option<&'o mut dyn gen_core::PhaseObserver>);

impl ActiveVideoDenoiseObserver<'_> {
    pub fn finish(self) -> gen_core::Result<()> {
        if let Some(observer) = self.0 {
            observer.on_leave_phase(gen_core::MemoryPhase::Denoise)?;
        }
        Ok(())
    }
}

/// Validate `phase` and enter `MemoryPhase::Denoise` on `observer` for a native video trajectory
/// (`SW-7014`).
pub fn enter_video_phase<'o, S, P>(
    phase: &gen_core::render::video::VideoDenoisePhase<S, P>,
    cancel: &gen_core::CancelFlag,
    mut observer: Option<&'o mut dyn gen_core::PhaseObserver>,
) -> gen_core::Result<ActiveVideoDenoiseObserver<'o>> {
    if cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    phase.validate()?;
    if let Some(observer) = observer.as_deref_mut() {
        observer.on_enter_video_phase(&phase.identity, phase.latent_frames)?;
    }
    Ok(ActiveVideoDenoiseObserver(observer))
}

/// Scope one [`VideoDenoisePhase`](gen_core::render::video::VideoDenoisePhase) under `observer`
/// (`SW-7014`).
pub fn run_video_phase<S, P, T, E: From<gen_core::Error>>(
    phase: &gen_core::render::video::VideoDenoisePhase<S, P>,
    cancel: &gen_core::CancelFlag,
    observer: Option<&mut dyn gen_core::PhaseObserver>,
    body: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let active = enter_video_phase(phase, cancel, observer)?;
    let output = body()?;
    active.finish()?;
    Ok(output)
}

/// Phase observer that synchronizes a Candle [`Device`] whenever a render phase completes,
/// forwarding every hook to an optional outer [`PhaseObserver`](gen_core::PhaseObserver)
/// (`SW-7014`).
pub struct SyncPhaseObserver<'o> {
    device: Device,
    inner: Option<&'o mut dyn gen_core::PhaseObserver>,
}

impl<'o> SyncPhaseObserver<'o> {
    pub fn new(device: Device, inner: Option<&'o mut dyn gen_core::PhaseObserver>) -> Self {
        Self { device, inner }
    }
}

impl gen_core::PhaseObserver for SyncPhaseObserver<'_> {
    fn on_enter_phase(
        &mut self,
        phase: gen_core::MemoryPhase,
        identity: &gen_core::render::RenderPhaseIdentity,
    ) -> gen_core::Result<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_enter_phase(phase, identity)?;
        }
        Ok(())
    }

    fn on_enter_video_phase(
        &mut self,
        identity: &gen_core::render::RenderPhaseIdentity,
        latent_frames: u32,
    ) -> gen_core::Result<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_enter_video_phase(identity, latent_frames)?;
        }
        Ok(())
    }

    fn on_leave_phase(&mut self, phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_leave_phase(phase)?;
        }
        gen_core::exec_policy::ExecPolicy::synchronize(&crate::exec_policy::CandleExecPolicy::new(
            self.device.clone(),
        ))
        .map_err(gen_core::Error::from)
    }

    fn on_configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        geometry: gen_core::MemoryGeometry,
    ) -> gen_core::Result<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_configure_decode(tile_edge, overlap, geometry)?;
        }
        Ok(())
    }

    fn on_configure_attention(&mut self, chunk_size: u32) -> gen_core::Result<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_configure_attention(chunk_size)?;
        }
        Ok(())
    }

    fn on_materialize_transformer_window(
        &mut self,
        first_block: u32,
        block_count: u32,
    ) -> gen_core::Result<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_materialize_transformer_window(first_block, block_count)?;
        }
        Ok(())
    }
}

/// Capture one provider-owned execution body, including its already configured request
/// scope. Progress callbacks run outside capture and cancellation precedes publication.
pub fn capture_generation(
    descriptor: &gen_core::ModelDescriptor,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
    run: impl FnOnce(&mut dyn FnMut(Progress)) -> gen_core::Result<gen_core::GenerationReport>,
) -> gen_core::Result<CompletedGeneration> {
    let attempt = Attempt::begin();
    let mut generation = run(&mut |progress| outside_attempt(|| on_progress(progress)))?;
    if req.cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    let mut observations = attempt.finish();
    if generation.chained_denoise.is_none() {
        generation.chained_denoise = observations.chained_denoise.take();
    }
    if generation.step_cache.is_none() {
        generation.step_cache = observations.step_cache.take();
    }
    let images = output_facts(generation.output.as_ref());
    let execution = observations.identity(descriptor, &images);
    CompletedGeneration::new(generation, execution, descriptor)
}

fn output_facts(output: Option<&GenerationOutput>) -> Vec<Value> {
    match output {
        Some(GenerationOutput::Images(images)) => images
            .iter()
            .map(|image| {
                json!({
                    "width":image.width, "height":image.height, "channels":3, "format":"rgb8"
                })
            })
            .collect(),
        Some(GenerationOutput::ImagesRgba(images)) => images
            .iter()
            .map(|image| {
                json!({
                    "width":image.width, "height":image.height, "channels":4, "format":"rgba8"
                })
            })
            .collect(),
        Some(GenerationOutput::Video { frames, fps, audio }) => vec![json!({
            "format":"rgb8-video", "fps":fps,
            "frames":frames.iter().map(|frame| json!({"width":frame.width,"height":frame.height})).collect::<Vec<_>>(),
            "audio":audio.as_ref().map(|track| json!({"sample_rate":track.sample_rate,"channels":track.channels,"samples":track.samples.len()})),
        })],
        Some(GenerationOutput::Audio(track)) => vec![
            json!({"format":"f32-audio","sample_rate":track.sample_rate,"channels":track.channels,"samples":track.samples.len()}),
        ],
        Some(GenerationOutput::Interleaved { text, images }) => vec![json!({
            "format": "interleaved-document",
            "text_bytes": text.len(),
            "images": images
                .iter()
                .map(|image| json!({"width":image.width,"height":image.height,"channels":3,"format":"rgb8"}))
                .collect::<Vec<_>>(),
        })],
        Some(GenerationOutput::Vector(vector)) => vec![json!({
            "format": "svg-vector",
            "svg_bytes": vector.svg.len(),
            "generated_tokens": vector.generated_tokens,
            "truncated": vector.truncated,
            "has_preview": vector.preview.is_some(),
        })],
        Some(GenerationOutput::Latents { shape, .. }) => vec![json!({
            "format": "f32-latents",
            "shape": shape,
        })],
        None => Vec::new(),
    }
}

impl Attempt {
    /// Bind direct image/video execution to its actual output, using the same completed schema.
    pub fn finish_image(
        self,
        descriptor: &gen_core::ModelDescriptor,
        output: &GenerationOutput,
    ) -> ExecutionIdentity {
        self.finish()
            .identity(descriptor, &output_facts(Some(output)))
    }
}

impl Observations {
    fn identity(
        mut self,
        descriptor: &gen_core::ModelDescriptor,
        images: &[Value],
    ) -> ExecutionIdentity {
        if self.schedules.is_empty() {
            self.missing.push("executed sampler/schedule".into());
        }
        if self.draws.is_empty() {
            self.missing.push("actual output random streams".into());
        }
        if self.rng_schemes.is_empty() {
            self.missing.push("actual RNG algorithm".into());
        }
        if self.policies.is_empty() {
            self.missing.push("resolved quality policy".into());
        }
        if self.runtimes.is_empty() {
            self.missing.push("actual runtime device/precision".into());
        }
        if images.is_empty() {
            self.missing.push("image output geometry/format".into());
        }
        if !self.missing.is_empty() {
            return ExecutionIdentity::Unavailable {
                reason: ExecutionUnavailable {
                    code: "candle_execution_observation_incomplete".into(),
                    detail: format!(
                        "{} completed an execution with unobserved facts: {}",
                        descriptor.id,
                        self.missing.join(", ")
                    ),
                    missing_facts: self.missing,
                },
            };
        }
        let identity = ResolvedExecutionIdentity {
            version: EXECUTION_IDENTITY_VERSION,
            provider_id: descriptor.id.into(),
            backend: descriptor.backend.into(),
            runtime_id: "candle-execution-v1".into(),
            sampling: ExecutionFact::resolved(json!(self.schedules.iter().map(|s| &s["sampler"]).collect::<Vec<_>>())),
            schedule: ExecutionFact::resolved(json!(self.schedules)),
            estimator: ExecutionFact::resolved(json!(self.schedules.iter().map(|s| &s["estimator"]).collect::<Vec<_>>())),
            randomness: ExecutionRandomness::Draws {
                scheme: format!("candle-ordered-provider-streams-v1:{}", self.rng_schemes.join(";")), draws: self.draws,
            },
            deterministic_replay: match self.non_deterministic {
                Some(reason) => ExecutionReplaySupport::NonDeterministic { reason },
                None => ExecutionReplaySupport::NonDeterministic {
                    reason: "candle-execution-v1 observes execution choices but has no provider/runtime deterministic-kernel attestation; exact replay is not supported".into(),
                },
            },
            geometry: ExecutionFact::resolved(json!(images)),
            quality_policy: ExecutionFact::resolved(json!({"operations":self.policies,"compute":self.runtimes})),
            output_policy: ExecutionFact::resolved(json!(images)),
            provider_choices: BTreeMap::new(),
            output_units: images.len(),
            adapter_digest: None,
        };
        match identity.validate(descriptor.id, descriptor.backend, images.len()) {
            Ok(()) => ExecutionIdentity::Resolved {
                identity: Box::new(identity),
            },
            Err(error) => ExecutionIdentity::Unavailable {
                reason: ExecutionUnavailable {
                    code: "candle_execution_observation_incomplete".into(),
                    detail: error.to_string(),
                    missing_facts: vec!["complete ordered output binding".into()],
                },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{Capabilities, Image, Modality, ModelDescriptor};
    use std::sync::LazyLock;

    static DESCRIPTOR: LazyLock<ModelDescriptor> = LazyLock::new(|| ModelDescriptor {
        id: "execution-fixture",
        family: "fixture",
        backend: "candle",
        modality: Modality::Image,
        encoder_contract: None,
        denoiser_output_latent_space: None,
        control_kinds: None,
        required_components: &[],
        capabilities: Capabilities::default(),
    });

    struct Fixture;
    impl Generator for Fixture {
        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }
        fn descriptor(&self) -> &ModelDescriptor {
            &DESCRIPTOR
        }
        fn generate(
            &self,
            req: &GenerationRequest,
            progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            // Metadata only: no Tensor, model forward, or production denoising loop.
            if req.prompt_enhancement.is_active() {
                emit_prompt_enhancement(
                    &req.prompt_enhancement,
                    PromptEnhancementReport::absent(&req.prompt),
                );
            }
            rng_scheme("fixture-observed-seeds-v1");
            let images = crate::for_each_image_seed(req.seed.unwrap_or(91), req.count, |_seed| {
                policy(
                    "actual_decoder",
                    json!({"mode":"single_pass","precision":"f32"}),
                );
                let solver = crate::sampler::resolved_solver(req.sampler.as_deref());
                schedule(solver.name(), &[1.0, 0.25, 0.0], "Flow");
                runtime(&Device::Cpu, DType::F32);
                progress(Progress::Step {
                    current: 1,
                    total: 1,
                });
                Ok::<_, crate::CandleError>(Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                })
            })?;
            Ok(GenerationOutput::Images(images))
        }
        fn generate_with_execution_report(
            &self,
            req: &GenerationRequest,
            progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<CompletedGeneration> {
            capture(self, req, progress)
        }
        fn generate_planned_with_memory_execution(
            &self,
            req: &GenerationRequest,
            plan: &gen_core::RenderPlan,
            _execution: Option<&gen_core::PreparedMemoryExecution>,
            observer: Option<&mut dyn gen_core::PhaseObserver>,
            progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<gen_core::GenerationReport> {
            // Metadata only: the admitted phases wrap the same fixture body.
            let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, observer);
            run.encode(|| {
                policy("fixture/conditioning", json!("inside"));
                Ok::<_, gen_core::Error>(())
            })?;
            let mut outputs = run.images(
                progress,
                |_seed| Ok::<_, gen_core::Error>(()),
                |_seed, (), progress| self.generate(req, progress),
                |_seed, output, _progress| {
                    policy("fixture/decode", json!("inside"));
                    Ok(output)
                },
            )?;
            Ok(gen_core::GenerationReport::from_output(outputs.remove(0)))
        }
        fn generate_planned_with_execution(
            &self,
            req: &GenerationRequest,
            plan: &gen_core::RenderPlan,
            execution: Option<&gen_core::PreparedMemoryExecution>,
            observer: Option<&mut dyn gen_core::PhaseObserver>,
            progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<CompletedGeneration> {
            capture_planned_with_execution(self, req, plan, execution, observer, progress, || {
                policy("fixture/loaded", json!("at_load"));
            })
        }
    }

    #[derive(Default)]
    struct PhaseLog(Vec<(bool, gen_core::MemoryPhase)>);
    impl gen_core::PhaseObserver for PhaseLog {
        fn on_enter_phase(
            &mut self,
            phase: gen_core::MemoryPhase,
            _identity: &gen_core::render::RenderPhaseIdentity,
        ) -> gen_core::Result<()> {
            self.0.push((true, phase));
            Ok(())
        }
        fn on_leave_phase(&mut self, phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
            self.0.push((false, phase));
            Ok(())
        }
    }

    fn fixture_plan(req: &GenerationRequest) -> gen_core::RenderPlan {
        gen_core::RenderPlan::base_image(
            &DESCRIPTOR,
            req,
            gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 0.0,
                sigmas: vec![1.0, 0.25, 0.0],
                executed_steps: 2,
                capture_sigma: 0.0,
            },
        )
        .unwrap()
    }

    fn resolved(completed: CompletedGeneration) -> Box<ResolvedExecutionIdentity> {
        match completed.execution {
            ExecutionIdentity::Resolved { identity } => identity,
            other => panic!("expected resolved execution: {other:?}"),
        }
    }

    #[test]
    fn observes_actual_fallback_schedule_and_wrapping_output_seeds() {
        let req = GenerationRequest {
            count: 2,
            seed: Some(u64::MAX),
            sampler: Some("native-unknown-alias".into()),
            ..Default::default()
        };
        let identity = resolved(
            Fixture
                .generate_with_execution_report(&req, &mut |_| {})
                .unwrap(),
        );
        assert!(!identity.deterministic_replay.is_deterministic());
        assert_eq!(
            identity.sampling,
            ExecutionFact::resolved(json!(["euler", "euler"]))
        );
        let ExecutionRandomness::Draws { draws, .. } = identity.randomness else {
            panic!("draws")
        };
        assert_eq!(
            draws
                .iter()
                .map(|draw| draw.seed.unwrap())
                .collect::<Vec<_>>(),
            [u64::MAX, 0]
        );
        assert_eq!(
            draws
                .iter()
                .map(|draw| draw.output_index)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        let ExecutionFact::Resolved { value } = identity.schedule else {
            panic!("schedule")
        };
        assert_eq!(
            value[0]["schedule"],
            json!(NumericScheduleDigest::f32_values(&[1.0, 0.25, 0.0]).unwrap())
        );
    }

    #[test]
    fn omitted_seed_reports_provider_draw_and_streaming_uses_same_attempt() {
        let req = GenerationRequest {
            sampler: Some("heun".into()),
            ..Default::default()
        };
        let identity = resolved(
            Fixture
                .generate_streaming_with_execution_report(
                    &req,
                    &mut |_| panic!("image has no audio chunks"),
                    &mut |_| {},
                )
                .unwrap(),
        );
        assert_eq!(identity.sampling, ExecutionFact::resolved(json!(["heun"])));
        let ExecutionRandomness::Draws { draws, .. } = identity.randomness else {
            panic!("draws")
        };
        assert_eq!(draws[0].seed, Some(91));
    }

    #[test]
    fn component_runtime_keeps_model_precision_distinct_from_sampler_and_decoder() {
        let completed = capture_direct(&DESCRIPTOR, &gen_core::CancelFlag::default(), || {
            rng_scheme("fixture");
            draw("noise", 7, 0);
            schedule("euler", &[1.0, 0.0], "flow");
            component_runtime("lens/transformer", &Device::Cpu, DType::BF16);
            component_runtime("lens/experts", &Device::Cpu, DType::F32);
            component_runtime("lens/vae", &Device::Cpu, DType::F32);
            component_runtime("krea/text_encoder", &Device::Cpu, DType::F32);
            component_runtime("krea/transformer", &Device::Cpu, DType::BF16);
            component_runtime("chroma/t5", &Device::Cpu, DType::BF16);
            component_runtime("chroma/transformer", &Device::Cpu, DType::F32);
            component_runtime("chroma/vae", &Device::Cpu, DType::BF16);
            Ok(GenerationOutput::Images(vec![Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            }]))
        })
        .unwrap();
        let identity = resolved(completed);
        let ExecutionFact::Resolved { value } = identity.quality_policy else {
            panic!("quality policy")
        };
        let operations = &value["operations"];
        for (component, dtype) in [
            ("lens/transformer", "BF16"),
            ("lens/experts", "F32"),
            ("lens/vae", "F32"),
            ("krea/text_encoder", "F32"),
            ("krea/transformer", "BF16"),
            ("chroma/t5", "BF16"),
            ("chroma/transformer", "F32"),
            ("chroma/vae", "BF16"),
        ] {
            assert_eq!(
                operations[format!("compute_component/{component}")][0]["value"]["dtype"],
                dtype
            );
        }
        let compute = value["compute"].as_array().unwrap();
        assert!(compute.iter().any(|runtime| runtime["dtype"] == "BF16"));
        assert!(compute.iter().any(|runtime| runtime["dtype"] == "F32"));
    }

    #[test]
    fn callbacks_cannot_contaminate_outer_execution_and_nested_attempts_are_isolated() {
        let outer = resolved(
            Fixture
                .generate_with_execution_report(&GenerationRequest::default(), &mut |_| {
                    draw("foreign_callback", 100, 99);
                    let inner = resolved(
                        Fixture
                            .generate_with_execution_report(
                                &GenerationRequest {
                                    seed: Some(7),
                                    ..Default::default()
                                },
                                &mut |_| {},
                            )
                            .unwrap(),
                    );
                    let ExecutionRandomness::Draws { draws, .. } = inner.randomness else {
                        panic!("draws")
                    };
                    assert_eq!(draws[0].seed, Some(7));
                })
                .unwrap(),
        );
        let ExecutionRandomness::Draws { draws, .. } = outer.randomness else {
            panic!("draws")
        };
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].seed, Some(91));
    }

    #[test]
    fn prompt_enhancement_callback_cannot_capture_ordinary_generation_or_nested_report() {
        let sink = PromptEnhancementSink::new(|report| {
            assert_eq!(report, PromptEnhancementReport::absent("outer"));
            Fixture
                .generate(
                    &GenerationRequest {
                        seed: Some(123),
                        ..Default::default()
                    },
                    &mut |_| {},
                )
                .unwrap();
            draw("foreign_callback", 456, 99);
            let inner = resolved(
                Fixture
                    .generate_with_execution_report(
                        &GenerationRequest {
                            seed: Some(7),
                            ..Default::default()
                        },
                        &mut |_| {},
                    )
                    .unwrap(),
            );
            let ExecutionRandomness::Draws { draws, .. } = inner.randomness else {
                panic!("draws")
            };
            assert_eq!(draws.len(), 1);
            assert_eq!(draws[0].seed, Some(7));
        });
        let outer = resolved(
            Fixture
                .generate_with_execution_report(
                    &GenerationRequest {
                        prompt: "outer".into(),
                        prompt_enhancement: sink,
                        ..Default::default()
                    },
                    &mut |_| {},
                )
                .unwrap(),
        );
        let ExecutionRandomness::Draws { draws, .. } = outer.randomness else {
            panic!("draws")
        };
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].seed, Some(91));
        assert_eq!(outer.sampling, ExecutionFact::resolved(json!(["euler"])));
    }

    #[test]
    fn cancellation_failure_and_panic_never_publish_stale_facts() {
        let req = GenerationRequest::default();
        let result = Fixture.generate_with_execution_report(&req, &mut |_| {
            req.cancel.cancel();
        });
        assert!(result.is_err());
        let _ = std::panic::catch_unwind(|| {
            let _attempt = Attempt::begin();
            draw("abandoned", 42, 0);
            panic!("failed attempt");
        });
        let identity = resolved(
            Fixture
                .generate_with_execution_report(
                    &GenerationRequest {
                        seed: Some(2),
                        ..Default::default()
                    },
                    &mut |_| {},
                )
                .unwrap(),
        );
        let ExecutionRandomness::Draws { draws, .. } = identity.randomness else {
            panic!("draws")
        };
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].seed, Some(2));
    }

    #[test]
    fn cancellation_at_the_terminal_callback_and_direct_return_discards_the_report() {
        let req = GenerationRequest::default();
        assert!(Fixture
            .generate_with_execution_report(&req, &mut |progress| {
                if matches!(progress, Progress::Step { current, total } if current == total) {
                    req.cancel.cancel();
                }
            })
            .is_err());
        let cancel = gen_core::CancelFlag::default();
        assert!(capture_direct(&DESCRIPTOR, &cancel, || {
            cancel.cancel();
            Ok(GenerationOutput::Images(vec![Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            }]))
        })
        .is_err());
        assert!(ATTEMPTS.with_borrow(|stack| stack.is_empty()));
    }

    #[test]
    fn staged_decoder_draws_bind_to_their_outputs_and_explicit_noise_keeps_its_digest() {
        let attempt = Attempt::begin();
        draw("image_initial", 7, 0);
        draw("image_initial", 8, 1);
        output_index(0);
        stream("pid_initial_then_epsilon", 9);
        output_index(1);
        stream("pid_initial_then_epsilon", 9);
        noise("supplied", &[0.0, -0.0], 1);
        non_deterministic("independent decoder seed cannot be supplied for replay");
        runtime(&Device::Cpu, DType::F32);
        runtime(&Device::Cpu, DType::F32);
        runtime(&Device::Cpu, DType::F16);
        runtime(&Device::Cpu, DType::F32);
        let facts = attempt.finish();
        assert_eq!(facts.runtimes.len(), 3);
        assert_eq!(facts.runtimes[0], facts.runtimes[2]);
        assert_eq!(
            facts
                .draws
                .iter()
                .map(|draw| draw.output_index)
                .collect::<Vec<_>>(),
            [0, 1, 0, 1, 1]
        );
        assert_eq!(facts.draws[4].seed, None);
        assert_eq!(
            facts.draws[4].noise_sha256.as_deref(),
            Some(
                NumericScheduleDigest::f32_values(&[0.0, -0.0])
                    .unwrap()
                    .sha256
                    .as_str()
            )
        );
        assert!(facts.non_deterministic.is_some());
    }

    #[test]
    fn dropping_an_outer_direct_scope_does_not_remove_the_inner_scope() {
        let outer = Attempt::begin();
        draw("outer", 1, 0);
        let inner = Attempt::begin();
        draw("inner", 2, 0);
        drop(outer);
        let facts = inner.finish();
        assert_eq!(facts.draws.len(), 1);
        assert_eq!(facts.draws[0].seed, Some(2));
        assert!(ATTEMPTS.with_borrow(|stack| stack.is_empty()));
    }

    #[test]
    fn incomplete_direct_observations_return_typed_unavailable() {
        let output = GenerationOutput::Images(vec![Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        }]);
        let attempt = Attempt::begin();
        let identity = attempt.finish_image(&DESCRIPTOR, &output);
        let ExecutionIdentity::Unavailable { reason } = identity else {
            panic!("must refuse")
        };
        assert_eq!(reason.code, "candle_execution_observation_incomplete");
        assert!(reason
            .missing_facts
            .iter()
            .any(|fact| fact.contains("sampler")));
    }

    #[test]
    fn attempts_on_concurrent_threads_do_not_share_seeds() {
        let threads: Vec<_> = [3, 9]
            .into_iter()
            .map(|seed| {
                std::thread::spawn(move || {
                    let identity = resolved(
                        Fixture
                            .generate_with_execution_report(
                                &GenerationRequest {
                                    seed: Some(seed),
                                    ..Default::default()
                                },
                                &mut |_| {},
                            )
                            .unwrap(),
                    );
                    let ExecutionRandomness::Draws { draws, .. } = identity.randomness else {
                        panic!("draws")
                    };
                    assert_eq!(draws[0].seed, Some(seed));
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
    }
    #[test]
    fn preview_projection_and_listener_cannot_contaminate_execution() {
        let attempt = Attempt::begin();
        draw("outer", 7, 0);
        let sink = gen_core::PreviewSink::new(|_| {
            draw("foreign_preview_listener", 900, 99);
            let nested = resolved(
                Fixture
                    .generate_with_execution_report(&GenerationRequest::default(), &mut |_| {})
                    .unwrap(),
            );
            assert_eq!(nested.output_units, 1);
        });
        crate::preview::emit_preview_at(
            &sink,
            &crate::preview::PreviewCounter::with_steps(1),
            0,
            || {
                draw("decorative_projector", 901, 99);
                Ok(Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                })
            },
        );
        let facts = attempt.finish();
        assert_eq!(facts.draws.len(), 1);
        assert_eq!(facts.draws[0].purpose, "outer");
        assert!(facts.schedules.is_empty());
    }

    #[test]
    fn applied_adapter_absence_and_unknown_loaded_stack_are_distinct() {
        let make = |count| {
            let scope = Attempt::begin();
            unobserved_adapters(count, "loaded-fixture");
            scope.finish()
        };
        assert!(make(0).missing.is_empty());
        let missing = make(2).missing;
        assert_eq!(missing.len(), 1);
        assert!(missing[0].contains("byte-bound installation receipt"));
    }

    #[test]
    fn admitted_planned_entry_reports_the_whole_scoped_attempt() {
        let req = GenerationRequest {
            width: 512,
            height: 512,
            seed: Some(5),
            ..Default::default()
        };
        let plan = fixture_plan(&req);
        let mut observer = PhaseLog::default();
        let identity = resolved(
            Fixture
                .generate_planned_with_execution(
                    &req,
                    &plan,
                    None,
                    Some(&mut observer),
                    &mut |_| {
                        // The consumer's callback is not this provider's execution.
                        policy("consumer/callback", json!("outside"));
                        draw("consumer_callback", 100, 99);
                    },
                )
                .unwrap(),
        );
        use gen_core::MemoryPhase::{Conditioning, Decode, Denoise};
        assert_eq!(
            observer.0,
            [
                (true, Conditioning),
                (false, Conditioning),
                (true, Denoise),
                (false, Denoise),
                (true, Decode),
                (false, Decode),
            ]
        );
        let ExecutionFact::Resolved { value } = identity.quality_policy else {
            panic!("quality policy")
        };
        let operations = &value["operations"];
        for inside in ["fixture/loaded", "fixture/conditioning", "fixture/decode"] {
            assert!(operations.get(inside).is_some(), "{inside}: {operations}");
        }
        assert!(operations.get("consumer/callback").is_none());
        let ExecutionRandomness::Draws { draws, .. } = identity.randomness else {
            panic!("draws")
        };
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].seed, Some(5));

        let canceled = GenerationRequest {
            width: 512,
            height: 512,
            ..Default::default()
        };
        let signal = canceled.cancel.clone();
        let result = Fixture.generate_planned_with_execution(
            &canceled,
            &fixture_plan(&canceled),
            None,
            None,
            &mut |_| signal.cancel(),
        );
        assert!(matches!(result, Err(gen_core::Error::Canceled)));
    }

    #[test]
    fn consumed_scalar_policies_preserve_numeric_bits_and_order() {
        let scope = Attempt::begin();
        assert_eq!(f32_policy("control", 0.0).to_bits(), 0.0f32.to_bits());
        f32_policy("control", -0.0);
        f64_policy("control", 0.7);
        let facts = scope.finish();
        let values = facts.policies["control"].as_array().unwrap();
        assert_eq!(values.len(), 3);
        assert_ne!(values[0]["value"], values[1]["value"]);
        assert_ne!(values[1]["value"], values[2]["value"]);
    }

    #[test]
    fn capture_direct_report_preserves_pag_and_warnings_and_fails_closed_without_output() {
        let pag_report = gen_core::PagExecutionReport {
            layers: vec![15],
            active_steps: 3,
            total_steps: 4,
            scale: 1.2,
            adaptive_scale: 0.0,
            start: 0.0,
            stop: 0.75,
        };
        let warning = gen_core::GenerationWarning {
            code: "fixture_warning".into(),
            message: "warning preserved".into(),
        };
        let completed =
            capture_direct_report(&DESCRIPTOR, &gen_core::CancelFlag::default(), || {
                rng_scheme("fixture");
                draw("noise", 7, 0);
                schedule("euler", &[1.0, 0.0], "flow");
                runtime(&Device::Cpu, DType::BF16);
                let mut report =
                    gen_core::GenerationReport::from_output(GenerationOutput::Images(vec![
                        Image {
                            width: 1,
                            height: 1,
                            pixels: vec![0; 3],
                        },
                    ]));
                report.pag = Some(pag_report.clone());
                report.warnings.push(warning.clone());
                Ok(report)
            })
            .unwrap();
        assert_eq!(completed.generation.pag.as_ref(), Some(&pag_report));
        assert_eq!(completed.generation.warnings, vec![warning]);

        let missing_output =
            capture_direct_report(&DESCRIPTOR, &gen_core::CancelFlag::default(), || {
                Ok(gen_core::GenerationReport {
                    output: None,
                    artifacts: None,
                    warnings: vec![],
                    prefix_kv_cache: None,
                    pag: Some(pag_report.clone()),
                    nag: None,
                    low_res_start: None,
                    edit_regions: Vec::new(),
                    chained_denoise: None,
                    step_cache: None,
                    adapter_apply_reports: Vec::new(),
                    family_report: None,
                })
            });
        assert!(matches!(
            missing_output,
            Err(gen_core::Error::Msg(ref msg)) if msg.contains("produced no output")
        ));
        assert!(ATTEMPTS.with_borrow(|stack| stack.is_empty()));
    }
}
