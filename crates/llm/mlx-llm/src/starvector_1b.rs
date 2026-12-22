//! Native MLX provider for the exact `starvector/starvector-1b-im2svg` checkpoint.
//!
//! Loading is wholly native Rust: config/tokenizer/safetensors are consumed locally and no
//! Transformers, Python, remote-code hook, or model sidecar participates at runtime.

use std::cell::{Cell, RefCell};
use std::path::Path;
use std::time::{Duration, Instant};

use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;
use serde_json::Value;

use core_llm::{
    DecodeReport, DecoderArchitecture, Error as CoreError, ImagePreprocessing, LoadSpec,
    ProjectionMetadata, Result as CoreResult, StarVectorBoundedStream, StarVectorDescriptor,
    StarVectorFinishReason, StarVectorOutput, StarVectorProvider, StarVectorRequest,
    StarVectorStreamEvent, StarVectorStreamStatus, StarVectorTier, StreamEvent, TextLlm,
    TextLlmCapabilities, TextLlmDescriptor, TextLlmOutput, TextLlmRequest, Tokenizer,
    VisionEncoderArchitecture,
};

use crate::decode::{
    generate_speculative, EngineOptions, FinishReason as DecodeFinish, GenerationConfig,
    NoProposer, SpeculativePrompt, StepTarget, StreamEvent as DecodeEvent,
};
use crate::error::{Error, Result};
use crate::image::resize_bicubic_u8;
use crate::models::starvector_vision::StagedStarVectorClip;
use crate::models::{
    GptBigCode, GptBigCodeConfig, StarVectorAdapter, StarVectorClipVision, IMAGE_SIZE, IMAGE_TOKENS,
};
use crate::primitives::sampler::SamplingParams;
use crate::primitives::{input_ids, Weights};

/// Explicit provider id used by the ordinary MLX text registry.
pub const PROVIDER_ID: &str = "mlx-starvector-1b";
const SNAPSHOT_REPOSITORY: &str = "starvector/starvector-1b-im2svg";
const SVG_PROMPT: &str = "<svg";
const EOS_TOKEN_ID: i32 = 0;
const MAX_CONTEXT_TOKENS: usize = 8_192;
// `IMAGE_TOKENS` is the CLIP class+patch sequence. The exact snapshot tokenizer encodes the
// fixed decoder prompt as two IDs; load validates that fact against the real tokenizer.
const SVG_PROMPT_TOKEN_COUNT: usize = 2;
/// Hard wall-time cap for one SVG decode. Sized so a decode that uses the whole context window
/// can finish; hosts may request less.
const MAX_WALL_TIME: Duration = Duration::from_secs(600);
const MAX_NEW_TOKENS: u32 =
    (MAX_CONTEXT_TOKENS - (IMAGE_TOKENS as usize + SVG_PROMPT_TOKEN_COUNT)) as u32;

/// Snapshot of the MLX allocator while this provider is loaded.
///
/// MLX arrays share one process-wide allocator, so these are allocator observations rather than an
/// invented per-model estimate. Callers that need a before/after lifecycle receipt can sample this
/// before loading, after loading, and after [`StarVector1bProvider::unload`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StarVectorMlxMemory {
    /// Bytes currently retained by the MLX allocator.
    pub active_bytes: usize,
    /// High-water bytes observed by the MLX allocator since process start/reset.
    pub peak_bytes: usize,
}

/// A fully loaded StarVector-1B MLX model. Dropping it releases all MLX array handles; reload is
/// an ordinary new registry load, so lifecycle ownership never escapes the provider instance.
pub struct StarVector1bModel {
    load_report: core_llm::LoadReport,
    vision: StagedStarVectorClip,
    adapter: StarVectorAdapter,
    decoder: GptBigCode,
    offload_policy: core_llm::OffloadPolicy,
}

impl StarVector1bModel {
    fn from_dir_with_residency(
        dir: &Path,
        offload_policy: core_llm::OffloadPolicy,
        layer_residency: core_llm::LayerResidency,
    ) -> Result<Self> {
        let stage_vision = offload_policy.is_sequential();
        let stream_layers = layer_residency.is_sequential();
        let staged = if stage_vision {
            Some(StagedStarVectorClip::on_demand(dir, "model.image_encoder")?)
        } else {
            None
        };
        let source = crate::residency::StreamedWeightsSource::Dir(dir.to_path_buf());
        let weights = if stream_layers {
            source.open_non_layer_excluding(|name| {
                stage_vision && StarVectorClipVision::is_vision_tensor(name)
            })?
        } else if stage_vision {
            Weights::from_dir_without(dir, StarVectorClipVision::is_vision_tensor)?
        } else {
            Weights::from_dir(dir)?
        };
        let vision = match staged {
            Some(vision) => vision,
            None => StagedStarVectorClip::resident(StarVectorClipVision::from_weights(
                &weights,
                "model.image_encoder",
            )?),
        };
        let decoder = if stream_layers {
            GptBigCode::from_source_sequential(
                &weights,
                source,
                "model.svg_transformer.transformer",
                GptBigCodeConfig::STARVECTOR_1B,
                1,
            )?
        } else {
            GptBigCode::from_weights(
                &weights,
                "model.svg_transformer.transformer",
                GptBigCodeConfig::STARVECTOR_1B,
            )?
        };
        Ok(Self {
            vision,
            adapter: StarVectorAdapter::from_weights(&weights, "model.image_projection")?,
            decoder,
            load_report: weights.native_load_report(),
            offload_policy,
        })
    }

    /// Whether the CLIP vision tower weights are currently resident in memory.
    pub fn vision_encoder_loaded(&self) -> bool {
        self.vision.is_loaded()
    }

    /// The decoder layer streaming observation record, or `None` when layers are resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.decoder.stream_observation()
    }

    fn prefill(
        &self,
        image: &core_llm::ImageRef,
        prompt: &[i32],
    ) -> Result<(Array, Box<dyn crate::primitives::kv_cache::KvCache>)> {
        let _small_pieces = self
            .offload_policy
            .is_sequential()
            .then(crate::models::qwen35::qwen4::SmallPieces::begin);
        let release_guard = self
            .offload_policy
            .is_sequential()
            .then(|| self.vision.release_guard());
        let pixels = preprocess_image(image)?;
        let vision = self
            .adapter
            .forward(&self.vision.get()?.forward(&pixels)?)?;
        if self.offload_policy.is_sequential() {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new()
                .materialize(&vision)
                .map_err(|e| Error::Msg(format!("starvector-1b vision materialize: {e}")))?;
        }
        drop(release_guard);
        let text = self.decoder.raw_embed(&input_ids(prompt))?;
        let embeds = concatenate_axis(&[&vision, &text], 1)?;
        let embeds = self.decoder.position_embeds(&embeds, 0)?;
        let mut cache: Box<dyn crate::primitives::kv_cache::KvCache> =
            Box::new(self.decoder.cache());
        let logits = self.decoder.logits_from_embeds(&embeds, cache.as_mut())?;
        Ok((logits, cache))
    }
}

/// MLX-loaded StarVector provider. It remains a `TextLlm`; SVG is the narrow typed extension.
pub struct StarVector1bProvider {
    /// The speculative option a request that leaves it unset runs with — the MLX row of the
    /// defaults table ([`core_llm::defaults::MLX`], E5). The captioner runs no proposer, so a
    /// non-`off` default is reported as the named no-proposer fallback, as an explicit one is.
    speculative_default: core_llm::Speculative,
    descriptor: TextLlmDescriptor,
    starvector: StarVectorDescriptor,
    model: StarVector1bModel,
    tokenizer: Tokenizer,
}

impl StarVector1bProvider {
    /// Load one local, exact StarVector-1B snapshot. This never downloads or executes snapshot code.
    pub fn load(spec: &LoadSpec) -> CoreResult<Self> {
        let _load_cancel = core_llm::install_load_cancel(spec.cancel.clone());
        spec.verify_source_pins()?;
        spec.reject_tensor_parallel("mlx-starvector-1b")?;
        if spec.quantize.is_some() {
            return Err(CoreError::Unsupported(
                "StarVector-1B MLX does not support load-time quantization".into(),
            ));
        }
        let dir = spec.source_path();
        validate_snapshot(dir).map_err(to_core)?;
        let descriptor = descriptor();
        let starvector = starvector_descriptor();
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        core_llm::validate_loaded_svg_context_cap(
            "StarVector-1B",
            &descriptor,
            &starvector,
            tokenizer.encode(SVG_PROMPT, false)?.len(),
        )?;
        let model = StarVector1bModel::from_dir_with_residency(
            dir,
            spec.offload_policy,
            spec.layer_residency,
        )
        .map_err(to_core)?;
        spec.verify_source_pins()?;
        spec.reject_tensor_parallel("mlx-starvector-1b")?;
        Ok(Self {
            speculative_default: core_llm::defaults::MLX.speculative,
            descriptor,
            starvector,
            model,
            tokenizer,
        })
    }

    /// Whether the CLIP vision tower weights are currently resident in memory.
    pub fn vision_encoder_loaded(&self) -> bool {
        self.model.vision_encoder_loaded()
    }

    /// The decoder layer streaming observation record, or `None` when layers are resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.model.stream_observation()
    }

    /// Observe MLX allocator state without mutating global allocator/cache policy.
    pub fn memory_report(&self) -> StarVectorMlxMemory {
        StarVectorMlxMemory {
            active_bytes: mlx_rs::memory::get_active_memory(),
            peak_bytes: mlx_rs::memory::get_peak_memory(),
        }
    }

    /// Consume this provider and release its model/tokenizer ownership.
    ///
    /// This intentionally does not clear MLX's process-global cache, because unrelated explicit
    /// providers may share it. Re-loading is a new call to [`Self::load`] through the same registry.
    pub fn unload(self) {}

    fn image<'a>(&self, request: &'a TextLlmRequest) -> CoreResult<&'a core_llm::ImageRef> {
        image_from_request(request)
    }

    /// The SVG run and, when the decoder ran, the engine's measured decode report (`None` only
    /// when the stream stopped at the static `<svg` prefix, before any decode).
    fn generate_svg_inner(
        &self,
        request: &StarVectorRequest,
        on_event: &mut dyn FnMut(StarVectorStreamEvent),
    ) -> CoreResult<(StarVectorOutput, Option<DecodeReport>)> {
        let _progress = request.text_request.install_progress();
        self.validate_svg(request)?;
        if request.text_request.cancel.is_cancelled() {
            return Err(CoreError::Canceled);
        }
        let image = self.image(&request.text_request)?;
        let prompt: Vec<i32> = self
            .tokenizer
            .encode(SVG_PROMPT, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect();
        let began = Instant::now();
        let mut guard = StarVectorBoundedStream::new(request);
        match guard.push_static_prefix(SVG_PROMPT)? {
            StarVectorStreamStatus::Continue => on_event(StarVectorStreamEvent::Source {
                text: SVG_PROMPT.into(),
                index: 0,
            }),
            StarVectorStreamStatus::Stop(_) => {
                let output = core_llm::emit_svg_done(guard.output()?, on_event);
                return Ok((output, None));
            }
        }
        core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
        let (first_logits, mut cache) = self.model.prefill(image, &prompt).map_err(to_core)?;
        let params = SamplingParams::from(&request.text_request.sampling);
        let config = GenerationConfig {
            max_new_tokens: request.text_request.max_new_tokens as usize,
            sampling: params,
            seed: request.text_request.seed,
            stop_tokens: vec![EOS_TOKEN_ID],
        };
        let mut detok = self.tokenizer.decode_stream(true);
        let stopped = Cell::new(false);
        // Decode callbacks cannot return an error, so retain a malformed-source failure and return
        // it after the generic loop exits. Never turn a guard rejection into a successful stop.
        let stream_error = RefCell::new(None);
        let mut decode_event = |event: DecodeEvent| {
            if let DecodeEvent::Token { id, step } = event {
                let delta = match detok.step(id as u32) {
                    Ok(delta) => delta,
                    Err(error) => {
                        *stream_error.borrow_mut() = Some(error);
                        stopped.set(true);
                        return;
                    }
                };
                let delta = delta.as_deref().unwrap_or("");
                let status = match guard.push(delta, began.elapsed()) {
                    Ok(status) => status,
                    Err(error) => {
                        *stream_error.borrow_mut() = Some(error);
                        stopped.set(true);
                        return;
                    }
                };
                on_event(StarVectorStreamEvent::Progress {
                    generated_tokens: guard.generated_tokens(),
                });
                match status {
                    StarVectorStreamStatus::Continue
                    | StarVectorStreamStatus::Stop(StarVectorFinishReason::CompleteRoot) => {
                        if !delta.is_empty() {
                            on_event(StarVectorStreamEvent::Source {
                                text: delta.to_owned(),
                                // The fixed `<svg` prefill is emitted at index zero; sampled
                                // continuation token indices start immediately after it.
                                index: step as u32 + 1,
                            });
                        }
                    }
                    StarVectorStreamStatus::Stop(_) => {}
                }
                stopped.set(!matches!(status, StarVectorStreamStatus::Continue));
            }
        };
        // The decode is the speculative engine's token-at-a-time loop over the step-only decoder,
        // so the SVG run carries a measured `DecodeReport` (epic sc-24432).
        let run = generate_speculative(
            &StepTarget(&self.model.decoder),
            &mut NoProposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits: first_logits,
                hidden: None,
                history: &prompt,
                position_delta: 0,
            },
            &config,
            0,
            &request.text_request.cancel,
            &mut decode_event,
            EngineOptions {
                should_stop: Some(&|| stopped.get()),
                ..EngineOptions::default()
            },
        )
        .map_err(to_core)?;
        let generated = run.output;
        if let Some(error) = stream_error.into_inner() {
            return Err(error);
        }
        if !stopped.get() {
            if let Some(delta) = detok.finish()? {
                let status = guard.push_decoded_suffix(&delta, began.elapsed())?;
                match status {
                    StarVectorStreamStatus::Continue
                    | StarVectorStreamStatus::Stop(StarVectorFinishReason::CompleteRoot) => {
                        on_event(StarVectorStreamEvent::Source {
                            text: delta,
                            index: generated.tokens.len() as u32,
                        });
                    }
                    StarVectorStreamStatus::Stop(_) => {}
                }
                stopped.set(!matches!(status, StarVectorStreamStatus::Continue));
            }
        }
        if !stopped.get() {
            match generated.finish_reason {
                DecodeFinish::StopToken => {
                    guard.finish_eos()?;
                }
                DecodeFinish::MaxTokens => {
                    guard.push("", began.elapsed())?;
                }
                DecodeFinish::Cancelled => {
                    guard.push("", began.elapsed())?;
                }
                DecodeFinish::Stopped => {}
            }
        }
        let output = core_llm::emit_svg_done(guard.output()?, on_event);
        Ok((output, Some(run.report)))
    }
}

fn image_from_request(request: &TextLlmRequest) -> CoreResult<&core_llm::ImageRef> {
    core_llm::starvector_conditioning_image("StarVector-1B", request)
}

impl TextLlm for StarVector1bProvider {
    fn load_report(&self) -> Option<core_llm::LoadReport> {
        Some(self.model.load_report.clone())
    }

    fn descriptor(&self) -> &TextLlmDescriptor {
        &self.descriptor
    }

    fn as_starvector_provider(&self) -> Option<&dyn StarVectorProvider> {
        Some(self)
    }

    fn validate(&self, request: &TextLlmRequest) -> CoreResult<()> {
        self.descriptor
            .capabilities
            .validate_request(&self.descriptor.id, request)?;
        self.image(request)?;
        Ok(())
    }

    fn plan_execution(
        &self,
        _request: &core_llm::TextLlmRequest,
    ) -> core_llm::Result<core_llm::ExecutionIdentity> {
        Ok(core_llm::token_execution::unavailable(
            "token_runtime_plan_unavailable",
            "Sampler fallback, prefix reuse and adaptive decode are observed only during execution",
            "completed_decode_path",
        ))
    }

    fn generate_with_execution_report(
        &self,
        request: &core_llm::TextLlmRequest,
        events: &mut dyn FnMut(core_llm::StreamEvent),
    ) -> core_llm::Result<core_llm::CompletedTextLlm> {
        let scope = core_llm::token_execution::TokenExecutionScope::new();
        scope.observe_numeric_policy(crate::provider::numeric_policy(
            &self.model.load_report,
            false,
        ));
        let output = self.generate(request, &mut |event| {
            core_llm::token_execution::without_observations(|| events(event))
        })?;
        if request.cancel.is_cancelled() {
            return Err(core_llm::Error::Canceled);
        }
        scope.finish_text(output, self.descriptor())
    }

    fn generate(
        &self,
        request: &TextLlmRequest,
        on_event: &mut dyn FnMut(StreamEvent),
    ) -> CoreResult<TextLlmOutput> {
        // StarVector advertises no proposer and has no prefix cache: the shared scaffolding joins
        // the request's speculative fallback and the prefix-cache reason to the measured report in
        // the words Candle's StarVector uses too — never a silent downgrade (E2, E8; sc-27301).
        core_llm::svg_text_output(
            request,
            IMAGE_TOKENS as u32 + 1,
            2 * 1024 * 1024,
            MAX_WALL_TIME,
            self.speculative_default,
            on_event,
            |svg_request, events| self.generate_svg_inner(svg_request, events),
        )
    }
}

impl StarVectorProvider for StarVector1bProvider {
    fn starvector_descriptor(&self) -> &StarVectorDescriptor {
        &self.starvector
    }
    fn plan_svg_execution(
        &self,
        _request: &core_llm::StarVectorRequest,
    ) -> core_llm::Result<core_llm::ExecutionIdentity> {
        Ok(core_llm::token_execution::unavailable(
            "svg_runtime_plan_unavailable",
            "The bounded SVG decoder must execute before its sampler and terminal policy are known",
            "completed_svg_decode",
        ))
    }

    fn generate_svg_with_execution_report(
        &self,
        request: &core_llm::StarVectorRequest,
        events: &mut dyn FnMut(core_llm::StarVectorStreamEvent),
    ) -> core_llm::Result<core_llm::CompletedStarVector> {
        let scope = core_llm::token_execution::TokenExecutionScope::new();
        scope.observe_numeric_policy(crate::provider::numeric_policy(
            &self.model.load_report,
            false,
        ));
        let (output, record) = self.generate_svg_inner(request, &mut |event| {
            core_llm::token_execution::without_observations(|| events(event))
        })?;
        if request.text_request.cancel.is_cancelled() {
            return Err(core_llm::Error::Canceled);
        }
        let decode = record;
        scope.finish_svg(output, decode.as_ref(), core_llm::TextLlm::descriptor(self))
    }

    fn generate_svg(
        &self,
        request: &StarVectorRequest,
        on_event: &mut dyn FnMut(StarVectorStreamEvent),
    ) -> CoreResult<StarVectorOutput> {
        Ok(self.generate_svg_inner(request, on_event)?.0)
    }
}

/// Descriptor used before weight loading by the existing explicit registry.
pub fn descriptor() -> TextLlmDescriptor {
    TextLlmDescriptor {
        id: PROVIDER_ID.into(),
        family: "starvector".into(),
        backend: "mlx".into(),
        capabilities: TextLlmCapabilities {
            max_context_tokens: MAX_CONTEXT_TOKENS,
            max_new_tokens: MAX_NEW_TOKENS,
            supports_system_prompt: false,
            supports_vision: true,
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
            supported_constraints: Vec::new(),
            tree_verify: None,
            prefix_checkpoints: None,
            supports_lora_adapter: false,
            supports_developer: false,
            supports_commentary: false,
            always_on_reasoning: false,
            image_soft_token_budgets: Vec::new(),
        },
    }
}

/// Tensor-neutral model facts visible through the shared StarVector contract.
pub fn starvector_descriptor() -> StarVectorDescriptor {
    StarVectorDescriptor {
        tier: StarVectorTier::OneB,
        preprocessing: ImagePreprocessing {
            image_size: IMAGE_SIZE as u32,
            channels: 3,
            preserve_aspect_ratio: true,
        },
        projection: ProjectionMetadata {
            vision_encoder: VisionEncoderArchitecture::Clip,
            decoder: DecoderArchitecture::GptBigCode,
            vision_hidden_size: 1024,
            decoder_hidden_size: 2048,
            image_token_count: IMAGE_TOKENS as u32,
        },
        max_svg_bytes: 2 * 1024 * 1024,
        max_wall_time: Some(MAX_WALL_TIME),
    }
}

/// Explicit runtime registration; no global constructors or side effects.
pub const REGISTRATION: core_llm::TextLlmRegistration = core_llm::TextLlmRegistration {
    descriptor,
    load: load_registered,
    can_load,
    weightless_vision: None,
    weightless_audio: None,
};
fn load_registered(spec: &LoadSpec) -> CoreResult<Box<dyn TextLlm>> {
    Ok(Box::new(StarVector1bProvider::load(spec)?))
}

/// Weightless structural probe used by the existing model-first registry selection.
pub fn can_load(spec: &LoadSpec) -> bool {
    let path = spec.source_path().join("config.json");
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .is_some_and(|config| exact_config(&config))
}

fn validate_snapshot(dir: &Path) -> Result<()> {
    let text = crate::__model_input_reader!(
        std::fs::read_to_string(dir.join("config.json")),
        "crates/llm/mlx-llm/src/starvector_1b.rs::validate_snapshot::std::fs::read_to_string@20980",
        ArtifactInput,
        dir.join("config.json"),
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )?;
    let config: Value = serde_json::from_str(&text)
        .map_err(|error| Error::Config(format!("StarVector-1B config.json: {error}")))?;
    if !exact_config(&config) {
        return Err(Error::Config(format!(
            "expected exact {SNAPSHOT_REPOSITORY} config"
        )));
    }
    if !dir.join("tokenizer.json").is_file() {
        return Err(Error::Config(
            "StarVector-1B snapshot lacks tokenizer.json".into(),
        ));
    }
    Ok(())
}

fn exact_config(config: &Value) -> bool {
    config.get("model_type").and_then(Value::as_str) == Some("starvector")
        && config.get("starcoder_model_name").and_then(Value::as_str)
            == Some("bigcode/starcoderbase-1b")
        && config.get("image_encoder_type").and_then(Value::as_str) == Some("clip")
        && config.get("image_size").and_then(Value::as_i64) == Some(224)
        && config.get("hidden_size").and_then(Value::as_i64) == Some(2048)
        && config.get("num_hidden_layers").and_then(Value::as_i64) == Some(24)
}

#[allow(clippy::excessive_precision)] // Published OpenAI CLIP preprocessing constants.
fn preprocess_image(image: &core_llm::ImageRef) -> Result<Array> {
    let (width, height) = (image.width as usize, image.height as usize);
    let side = width.max(height);
    let mut padded = vec![255u8; side * side * 3];
    let x = (side - width) / 2;
    let y = (side - height) / 2;
    for row in 0..height {
        padded[((y + row) * side + x) * 3..((y + row) * side + x + width) * 3]
            .copy_from_slice(&image.pixels[row * width * 3..(row + 1) * width * 3]);
    }
    let resized = resize_bicubic_u8(&padded, side, side, IMAGE_SIZE, IMAGE_SIZE)?;
    let mean = [0.48145466, 0.4578275, 0.40821073];
    let std = [0.26862954, 0.26130258, 0.27577711];
    let values: Vec<f32> = resized
        .chunks_exact(3)
        .flat_map(|pixel| {
            (0..3).map(move |channel| (pixel[channel] / 255.0 - mean[channel]) / std[channel])
        })
        .collect();
    Ok(Array::from_slice(
        &values,
        &[1, IMAGE_SIZE as i32, IMAGE_SIZE as i32, 3],
    ))
}

/// The crate-wide bridge (sc-27300), naming the model in a missing-tensor load failure.
fn to_core(error: Error) -> CoreError {
    match error {
        Error::MissingTensor(key) => {
            CoreError::Load(format!("missing StarVector-1B tensor: {key}"))
        }
        other => crate::error::to_core(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::env;

    use core_llm_testkit::{
        check_starvector_bounded_fixture, starvector_conformance, StarVectorProfile,
    };

    fn exact_snapshot_config() -> Value {
        json!({
            "model_type": "starvector",
            "starcoder_model_name": "bigcode/starcoderbase-1b",
            "image_encoder_type": "clip",
            "image_size": 224,
            "hidden_size": 2048,
            "num_hidden_layers": 24,
        })
    }

    #[test]
    fn descriptor_binds_the_published_1b_geometry() {
        let text = descriptor();
        let star = starvector_descriptor();
        assert_eq!(text.id, PROVIDER_ID);
        assert!(text.capabilities.supports_vision);
        assert_eq!(text.capabilities.max_context_tokens, MAX_CONTEXT_TOKENS);
        assert_eq!(text.capabilities.max_new_tokens, 7_933);
        core_llm::validate_advertised_generated_token_cap(
            text.capabilities.max_new_tokens,
            text.capabilities.max_context_tokens,
            IMAGE_TOKENS as usize + SVG_PROMPT_TOKEN_COUNT,
        )
        .unwrap();
        assert_eq!(star.tier, StarVectorTier::OneB);
        assert_eq!(star.preprocessing.image_size, 224);
        assert_eq!(star.projection.vision_hidden_size, 1024);
        assert_eq!(star.projection.decoder_hidden_size, 2048);
        assert_eq!(star.projection.image_token_count, 257);
        assert_eq!(star.projection.decoder, DecoderArchitecture::GptBigCode);
    }

    #[test]
    fn exact_snapshot_probe_rejects_nearby_starvector_variants() {
        assert!(exact_config(&exact_snapshot_config()));
        for (field, replacement) in [
            ("image_size", json!(384)),
            ("hidden_size", json!(4096)),
            ("starcoder_model_name", json!("bigcode/starcoderbase-3b")),
        ] {
            let mut wrong = exact_snapshot_config();
            wrong[field] = replacement;
            assert!(
                !exact_config(&wrong),
                "mutated {field} must not route to the 1B provider"
            );
        }
    }

    #[test]
    fn clip_preprocess_centers_short_side_on_white_padding() {
        let image = core_llm::ImageRef::new(2, 1, vec![0; 6]).unwrap();
        let pixels = preprocess_image(&image).unwrap();
        assert_eq!(pixels.shape(), &[1, 224, 224, 3]);
        // The centred black source and white padding cannot normalize to the same value.
        let values = pixels.as_slice::<f32>();
        assert_ne!(values[0], values[(112 * 224 + 112) * 3]);
    }

    #[test]
    fn image_only_1b_rejects_free_form_text_guidance() {
        let image = core_llm::ImageRef::new(1, 1, vec![0; 3]).unwrap();
        let request = TextLlmRequest::new(
            vec![core_llm::Message {
                role: core_llm::Role::User,
                content: vec![
                    core_llm::Content::Text("turn this into an SVG".into()),
                    core_llm::Content::Image(image),
                ],
                thinking: None,
                tool_calls: Vec::new(),
            }],
            16,
        );
        assert!(matches!(
            image_from_request(&request),
            Err(CoreError::Unsupported(_))
        ));
    }

    #[test]
    fn mlx_uses_the_shared_deterministic_greedy_svg_fixture() {
        let profile = StarVectorProfile {
            text: None,
            ..StarVectorProfile::cheap()
        };
        check_starvector_bounded_fixture(&profile, &core_llm_testkit::deterministic_svg_fixture())
            .unwrap();
    }

    /// Terminal real-weight hook. It is deliberately ignored in ordinary and story-local CPU
    /// checks: sc-22261 owns the one permitted measurement/capability campaign. The hook neither
    /// downloads nor invokes Python; it only opens the explicit local snapshot when that terminal
    /// story provides `STARVECTOR_1B_SNAPSHOT`.
    #[test]
    #[ignore = "sc-22261 terminal real-weight StarVector-1B campaign only"]
    fn real_weight_provider_satisfies_shared_starvector_conformance() {
        let snapshot = env::var("STARVECTOR_1B_SNAPSHOT")
            .expect("sc-22261 must set STARVECTOR_1B_SNAPSHOT to the local exact snapshot");
        let spec = LoadSpec::dense(snapshot);
        let profile = StarVectorProfile {
            image: Some(core_llm::ImageRef::new(2, 2, vec![0x80; 12]).unwrap()),
            text: None,
            max_new_tokens: 4_000,
            max_svg_bytes: 2 * 1024 * 1024,
            max_wall_time: Duration::from_secs(120),
            seed: 7,
        };
        starvector_conformance(
            || Box::new(StarVector1bProvider::load(&spec).unwrap()),
            &profile,
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED starvector_1b::tests::real_weight_provider_satisfies_shared_starvector_conformance");
    }

    // ---- The engine decode (epic sc-24432, story sc-24434) on a shape-valid synthetic model. ----

    use crate::decode::{
        generate_speculative, EngineOptions, NoProposer, SpeculativePrompt, StepTarget,
    };
    use crate::synthetic::{word_tokenizer, Synth};

    const VOCAB: i32 = 40;

    /// A shape-valid StarVector-1B: a one-block CLIP tower at the published width and 224 px /
    /// 257-row geometry, the BatchNorm adapter, and a tiny random GPTBigCode whose tied head
    /// scores EOS exactly zero (so greedy decoding runs to the budget).
    fn tiny_provider() -> StarVector1bProvider {
        let (width, inner, hidden) = (1024, 16, 16);
        let mut w = Synth::new(0x57A2_001B);
        let v = "model.image_encoder.visual_encoder";
        let b = format!("{v}.transformer.resblocks.0");
        w.randn(format!("{v}.conv1.weight"), &[width, 3, 14, 14])
            .randn(format!("{v}.class_embedding"), &[width])
            .randn(format!("{v}.positional_embedding"), &[IMAGE_TOKENS, width])
            .layer_norm(&format!("{v}.ln_pre"), width)
            .layer_norm(&format!("{b}.ln_1"), width)
            .randn(format!("{b}.attn.in_proj_weight"), &[3 * width, width])
            .randn(format!("{b}.attn.in_proj_bias"), &[3 * width])
            .linear(&format!("{b}.attn.out_proj"), width, width)
            .layer_norm(&format!("{b}.ln_2"), width)
            .linear(&format!("{b}.mlp.c_fc"), inner, width)
            .linear(&format!("{b}.mlp.c_proj"), width, inner)
            .layer_norm("model.image_encoder.ln_vision", width);
        let a = "model.image_projection";
        w.linear(&format!("{a}.c_fc"), inner, width)
            .linear(&format!("{a}.c_proj"), hidden, inner)
            .fill(format!("{a}.norm.weight"), &[IMAGE_TOKENS], 1.0)
            .fill(format!("{a}.norm.bias"), &[IMAGE_TOKENS], 0.0)
            .fill(format!("{a}.norm.running_mean"), &[IMAGE_TOKENS], 0.0)
            .fill(format!("{a}.norm.running_var"), &[IMAGE_TOKENS], 1.0);
        let d = "model.svg_transformer.transformer";
        let l = format!("{d}.transformer.h.0");
        let wte = format!("{d}.transformer.wte.weight");
        w.randn(wte.clone(), &[VOCAB, hidden])
            .zero_row(&wte, EOS_TOKEN_ID)
            .randn(format!("{d}.transformer.wpe.weight"), &[512, hidden])
            .layer_norm(&format!("{d}.transformer.ln_f"), hidden)
            .layer_norm(&format!("{l}.ln_1"), hidden)
            .linear(
                &format!("{l}.attn.c_attn"),
                hidden + 2 * (hidden / 2),
                hidden,
            )
            .linear(&format!("{l}.attn.c_proj"), hidden, hidden)
            .layer_norm(&format!("{l}.ln_2"), hidden)
            .linear(&format!("{l}.mlp.c_fc"), 32, hidden)
            .linear(&format!("{l}.mlp.c_proj"), hidden, 32);
        let weights = w.weights();
        StarVector1bProvider {
            speculative_default: core_llm::defaults::MLX.speculative,
            descriptor: descriptor(),
            starvector: starvector_descriptor(),
            model: StarVector1bModel {
                load_report: weights.native_load_report(),
                vision: StagedStarVectorClip::resident(
                    StarVectorClipVision::from_weights_with_layers(
                        &weights,
                        "model.image_encoder",
                        1,
                    )
                    .unwrap(),
                ),
                adapter: StarVectorAdapter::from_weights(&weights, a).unwrap(),
                decoder: GptBigCode::from_weights(
                    &weights,
                    d,
                    GptBigCodeConfig {
                        vocab_size: VOCAB,
                        hidden_size: hidden,
                        layers: 1,
                        heads: 2,
                        positions: 512,
                    },
                )
                .unwrap(),
                offload_policy: core_llm::OffloadPolicy::Resident,
            },
            tokenizer: word_tokenizer(VOCAB as usize, &[]),
        }
    }

    fn image_request(speculative: Option<core_llm::Speculative>) -> TextLlmRequest {
        TextLlmRequest {
            messages: vec![core_llm::Message {
                role: core_llm::Role::User,
                content: vec![core_llm::Content::Image(
                    core_llm::ImageRef::new(
                        8,
                        8,
                        (0..8 * 8 * 3).map(|i| (i * 37 % 256) as u8).collect(),
                    )
                    .unwrap(),
                )],
                thinking: None,
                tool_calls: Vec::new(),
            }],
            sampling: core_llm::Sampling::greedy(),
            max_new_tokens: 8,
            seed: Some(3),
            speculative,
            ..Default::default()
        }
    }

    /// The engine port emits exactly the pre-engine `generate_from_prefill` loop's tokens on the
    /// synthetic model's image-conditioned prefill — greedy, and seeded stochastic (whose draws
    /// are sensitive to small logit differences a greedy argmax can absorb).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_engine_decode_is_the_pre_engine_loop() {
        let provider = tiny_provider();
        let request = image_request(None);
        let image = image_from_request(&request).unwrap();
        let prompt: Vec<i32> = provider
            .tokenizer
            .encode(SVG_PROMPT, false)
            .unwrap()
            .into_iter()
            .map(|id| id as i32)
            .collect();
        let stochastic = SamplingParams {
            temperature: 1.5,
            ..SamplingParams::default()
        };
        for (name, params) in [
            ("greedy", SamplingParams::from(&request.sampling)),
            ("stochastic", stochastic),
        ] {
            let config = GenerationConfig {
                max_new_tokens: 8,
                sampling: params,
                seed: request.seed,
                stop_tokens: vec![EOS_TOKEN_ID],
            };
            let (logits, mut cache) = provider.model.prefill(image, &prompt).unwrap();
            let expected = crate::decode::generate_from_prefill(
                &provider.model.decoder,
                cache.as_mut(),
                logits,
                prompt.clone(),
                &config,
                &core_llm::CancelFlag::new(),
                &mut |_| {},
                None,
                None,
            )
            .unwrap();
            assert!(
                expected.tokens.len() > 1,
                "{name}: the fixture steps the decoder"
            );
            let (logits, mut cache) = provider.model.prefill(image, &prompt).unwrap();
            let run = generate_speculative(
                &StepTarget(&provider.model.decoder),
                &mut NoProposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits,
                    hidden: None,
                    history: &prompt,
                    position_delta: 0,
                },
                &config,
                0,
                &core_llm::CancelFlag::new(),
                &mut |_| {},
                EngineOptions::default(),
            )
            .unwrap();
            assert_eq!(run.output.tokens, expected.tokens, "{name}");
            assert_eq!(run.output.finish_reason, expected.finish_reason, "{name}");
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED starvector_1b::tests::the_engine_decode_is_the_pre_engine_loop");
    }

    /// AC2 end to end: an SVG generation carries `decode`, naming the token-at-a-time path, no
    /// proposer, the measured sampler, and the fallback an `auto` request resolves to on a
    /// provider that advertises no proposer.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_provider_reports_its_decode_and_the_auto_fallback() {
        let mut provider = tiny_provider();
        let out = provider
            .generate(
                &image_request(Some(core_llm::Speculative::Auto)),
                &mut |_| {},
            )
            .unwrap();
        let report = out.decode.expect("an SVG run reports its decode path");
        assert_eq!(report.path, "step_model");
        assert_eq!(report.proposer, core_llm::ProposerKind::None);
        assert_eq!(report.draft_tokens, None);
        assert_eq!(report.sampler, "device");
        assert_eq!(out.usage.generated_tokens, 8);
        assert_eq!(
            report.verify_steps + 1,
            u64::from(out.usage.generated_tokens)
        );
        // The captioner's own reason, in the words Candle's twin reports (E2, E8) — never the
        // generic "no MTP head, no prompt lookup on this backend" (MLX runs prompt lookup).
        assert_eq!(
            report.fallbacks,
            core_llm::no_proposer_fallback(
                core_llm::Speculative::Auto,
                core_llm::CAPTIONER_NO_PROPOSER
            )
            .into_iter()
            .collect::<Vec<_>>()
        );
        assert!(report.fallbacks[0].contains("advertises no proposer"));
        assert_eq!(report.prefix_cache.path, "none");
        assert_eq!(
            report.prefix_cache.reason.as_deref(),
            Some(core_llm::CAPTIONER_NO_PREFIX_CACHE)
        );
        let off = provider
            .generate(&image_request(None), &mut |_| {})
            .unwrap();
        assert_eq!(off.text, out.text, "the fallback decodes plainly");
        assert!(off.decode.unwrap().fallbacks.is_empty());
        // E5: an unset option takes the provider's per-backend default, so a table `auto` decodes
        // plainly with the same named no-proposer fallback as an explicit `auto`.
        provider.speculative_default = core_llm::Speculative::Auto;
        let defaulted = provider
            .generate(&image_request(None), &mut |_| {})
            .unwrap();
        assert_eq!(
            defaulted.text, out.text,
            "the defaulted fallback decodes plainly"
        );
        assert_eq!(defaulted.decode.unwrap().fallbacks, report.fallbacks);
        provider.speculative_default = core_llm::Speculative::Off;
        // An explicit proposer it does not advertise is not refused: it decodes plainly, named.
        let lookup =
            core_llm::Speculative::proposer(core_llm::SpeculativeProposer::PromptLookup, 2);
        let explicit = provider
            .generate(&image_request(Some(lookup)), &mut |_| {})
            .unwrap();
        assert_eq!(
            explicit.text, out.text,
            "the explicit fallback decodes plainly"
        );
        assert_eq!(
            explicit.decode.unwrap().fallbacks,
            core_llm::no_proposer_fallback(lookup, core_llm::CAPTIONER_NO_PROPOSER)
                .into_iter()
                .collect::<Vec<_>>()
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED starvector_1b::tests::the_provider_reports_its_decode_and_the_auto_fallback");
    }
}
