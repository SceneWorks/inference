//! Native MLX provider for the exact `starvector/starvector-8b-im2svg` checkpoint.
//!
//! Loading consumes only local config/tokenizer/safetensors assets. It neither downloads assets nor
//! executes snapshot code, Python, Transformers, or a sidecar.

use std::cell::{Cell, RefCell};
use std::path::Path;
use std::time::Instant;

use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;
use serde_json::Value;

use core_llm::{
    DecodeReport, Error as CoreError, LoadSpec, Result as CoreResult, StarVectorBoundedStream,
    StarVectorDescriptor, StarVectorFinishReason, StarVectorOutput, StarVectorProvider,
    StarVectorRequest, StarVectorStreamEvent, StarVectorStreamStatus, StreamEvent, TextLlm,
    TextLlmDescriptor, TextLlmOutput, TextLlmRequest, Tokenizer,
};

use crate::decode::{
    generate_speculative, EngineOptions, FinishReason as DecodeFinish, GenerationConfig,
    NoProposer, SpeculativePrompt, StepTarget, StreamEvent as DecodeEvent,
};
use crate::error::{Error, Result};
use crate::image::{SiglipImageProcessor, SiglipPreprocess};
use crate::models::siglip::StagedSiglipVision;
use crate::models::{SiglipVisionConfig, SiglipVisionTower, StarCoder2, StarCoder2Config};
use crate::primitives::nn::{layer_norm, silu};
use crate::primitives::sampler::SamplingParams;
use crate::primitives::{input_ids, Projection, Weights};

/// Explicit provider id used by the ordinary MLX text registry.
pub const PROVIDER_ID: &str = "mlx-starvector-8b";
// The snapshot's geometry and probe are shared with Candle (sc-27255); the MLX shape math reads
// the token and width facts as `i32`.
use core_llm::starvector::starvector_8b::{
    exact_config, EOS_TOKEN_ID, IMAGE_SIZE, MAX_SVG_BYTES, MAX_WALL_TIME, SNAPSHOT_REPOSITORY,
    SNAPSHOT_REVISION, SVG_PROMPT,
};
const IMAGE_TOKENS: i32 = core_llm::starvector::starvector_8b::IMAGE_TOKENS as i32;
const VISION_HIDDEN: i32 = core_llm::starvector::starvector_8b::VISION_HIDDEN as i32;
const DECODER_HIDDEN: i32 = core_llm::starvector::starvector_8b::DECODER_HIDDEN as i32;

/// A fully loaded StarVector-8B MLX model. Dropping it releases all MLX array handles; reload is
/// an ordinary new explicit-registry load.
pub struct StarVector8bModel {
    load_report: core_llm::LoadReport,
    vision: StagedSiglipVision,
    adapter: StarVector8bAdapter,
    decoder: StarCoder2,
    offload_policy: core_llm::OffloadPolicy,
}

impl StarVector8bModel {
    fn from_dir_with_residency(
        dir: &Path,
        offload_policy: core_llm::OffloadPolicy,
        layer_residency: core_llm::LayerResidency,
    ) -> Result<Self> {
        let stage_vision = offload_policy.is_sequential();
        let stream_layers = layer_residency.is_sequential();
        let staged = if stage_vision {
            Some(StagedSiglipVision::on_demand(
                dir,
                "model.image_encoder.visual_encoder",
                siglip_config(),
            )?)
        } else {
            None
        };
        let source = crate::residency::StreamedWeightsSource::Dir(dir.to_path_buf());
        let weights = if stream_layers {
            source.open_non_layer_excluding(|name| {
                stage_vision && name.starts_with("model.image_encoder.")
            })?
        } else if stage_vision {
            Weights::from_dir_without(dir, |name| name.starts_with("model.image_encoder."))?
        } else {
            Weights::from_dir(dir)?
        };
        let vision = match staged {
            Some(vision) => vision,
            None => StagedSiglipVision::resident(SiglipVisionTower::from_weights(
                &weights,
                "model.image_encoder.visual_encoder",
                siglip_config(),
            )?),
        };
        let decoder = if stream_layers {
            StarCoder2::from_source_sequential(
                &weights,
                source,
                "model.svg_transformer.transformer",
                StarCoder2Config::STARVECTOR_8B,
                1,
            )?
        } else {
            StarCoder2::from_weights(
                &weights,
                "model.svg_transformer.transformer",
                StarCoder2Config::STARVECTOR_8B,
            )?
        };
        Ok(Self {
            vision,
            adapter: StarVector8bAdapter::from_weights(&weights, "model.image_projection")?,
            decoder,
            load_report: weights.native_load_report(),
            offload_policy,
        })
    }

    /// Whether the SigLIP vision tower weights are currently resident in memory.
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
        let vision = self.vision.get()?.forward(&pixels)?.last_hidden_state;
        let vision = self.adapter.forward(&vision)?;
        if self.offload_policy.is_sequential() {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new()
                .materialize(&vision)
                .map_err(|e| Error::Msg(format!("starvector-8b vision materialize: {e}")))?;
        }
        drop(release_guard);
        let text = self.decoder.embed(&input_ids(prompt))?;
        let embeds = concatenate_axis(&[&vision, &text], 1)?;
        let mut cache: Box<dyn crate::primitives::kv_cache::KvCache> =
            Box::new(self.decoder.cache());
        let logits = self
            .decoder
            .logits_from_embeds(&embeds, cache.as_mut(), 0)?;
        Ok((logits, cache))
    }
}

/// The exact 8B adapter: `Linear(1024, 2048)` → SiLU → `Linear(2048, 4608)` →
/// `LayerNorm([576, 4608])`.
///
/// The final LayerNorm spans both sequence and hidden dimensions in the upstream module. The MLX
/// layer-norm primitive normalizes its final axis, so the rows are flattened per batch before the
/// call and restored afterward.
struct StarVector8bAdapter {
    /// SigLIP row width ([`VISION_HIDDEN`] for the published snapshot).
    vision_hidden: i32,
    /// Decoder row width ([`DECODER_HIDDEN`] for the published snapshot).
    decoder_hidden: i32,
    fc: Projection,
    proj: Projection,
    norm_weight: Array,
    norm_bias: Array,
}

impl StarVector8bAdapter {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        let model = Self {
            vision_hidden: VISION_HIDDEN,
            decoder_hidden: DECODER_HIDDEN,
            fc: Projection::from_named(
                w,
                &key("c_fc.weight"),
                Some(w.require(&key("c_fc.bias"))?.clone()),
                None,
            )?,
            proj: Projection::from_named(
                w,
                &key("c_proj.weight"),
                Some(w.require(&key("c_proj.bias"))?.clone()),
                None,
            )?,
            norm_weight: w.require(&key("norm.weight"))?.clone(),
            norm_bias: w.require(&key("norm.bias"))?.clone(),
        };
        w.verify_accessed_gpu_view()?;
        Ok(model)
    }

    fn forward(&self, image_features: &Array) -> Result<Array> {
        let shape = image_features.shape();
        let (vision_hidden, decoder_hidden) = (self.vision_hidden, self.decoder_hidden);
        if shape.len() != 3 || shape[1] != IMAGE_TOKENS || shape[2] != vision_hidden {
            return Err(Error::Msg(format!(
                "StarVector-8B SigLIP features must be [batch,{IMAGE_TOKENS},{vision_hidden}], got {shape:?}"
            )));
        }
        let hidden = silu(&self.fc.forward(image_features)?)?;
        let hidden = self.proj.forward(&hidden)?;
        let flat_width = IMAGE_TOKENS * decoder_hidden;
        let flat = hidden.reshape(&[shape[0], flat_width])?;
        let weight = self.norm_weight.reshape(&[flat_width])?;
        let bias = self.norm_bias.reshape(&[flat_width])?;
        let normalized = layer_norm(&flat, Some(&weight), Some(&bias), 1e-5)?;
        Ok(normalized.reshape(&[shape[0], IMAGE_TOKENS, decoder_hidden])?)
    }
}

/// MLX-loaded StarVector-8B provider. It remains a `TextLlm`; SVG is the narrow typed extension.
pub struct StarVector8bProvider {
    /// The speculative option a request that leaves it unset runs with — the MLX row of the
    /// defaults table ([`core_llm::defaults::MLX`], E5). The captioner runs no proposer, so a
    /// non-`off` default is reported as the named no-proposer fallback, as an explicit one is.
    speculative_default: core_llm::Speculative,
    descriptor: TextLlmDescriptor,
    starvector: StarVectorDescriptor,
    model: StarVector8bModel,
    tokenizer: Tokenizer,
}

impl StarVector8bProvider {
    /// Load one local, exact StarVector-8B snapshot. This never downloads or executes snapshot code.
    pub fn load(spec: &LoadSpec) -> CoreResult<Self> {
        let _load_cancel = core_llm::install_load_cancel(spec.cancel.clone());
        spec.verify_source_pins()?;
        spec.reject_tensor_parallel("mlx-starvector-8b")?;
        if spec.quantize.is_some() {
            return Err(CoreError::Unsupported(
                "StarVector-8B MLX does not support load-time quantization".into(),
            ));
        }
        let dir = spec.source_path();
        validate_snapshot(dir).map_err(to_core)?;
        let descriptor = descriptor();
        let starvector = starvector_descriptor();
        let tokenizer = Tokenizer::from_hf_byte_level_bpe(
            dir.join("vocab.json"),
            dir.join("merges.txt"),
            dir.join("tokenizer_config.json"),
        )?;
        core_llm::validate_loaded_svg_context_cap(
            "StarVector-8B",
            &descriptor,
            &starvector,
            tokenizer.encode(SVG_PROMPT, false)?.len(),
        )?;
        let model = StarVector8bModel::from_dir_with_residency(
            dir,
            spec.offload_policy,
            spec.layer_residency,
        )
        .map_err(to_core)?;
        spec.verify_source_pins()?;
        spec.reject_tensor_parallel("mlx-starvector-8b")?;
        Ok(Self {
            speculative_default: core_llm::defaults::MLX.speculative,
            descriptor,
            starvector,
            model,
            tokenizer,
        })
    }

    /// Whether the SigLIP vision tower weights are currently resident in memory.
    pub fn vision_encoder_loaded(&self) -> bool {
        self.model.vision_encoder_loaded()
    }

    /// The decoder layer streaming observation record, or `None` when layers are resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.model.stream_observation()
    }

    /// Observe MLX allocator state without changing process-global cache policy.
    pub fn memory_report(&self) -> crate::starvector_1b::StarVectorMlxMemory {
        crate::starvector_1b::StarVectorMlxMemory {
            active_bytes: mlx_rs::memory::get_active_memory(),
            peak_bytes: mlx_rs::memory::get_peak_memory(),
        }
    }

    /// Consume this provider and release its model/tokenizer ownership.
    ///
    /// It deliberately does not clear MLX's process-global allocator cache, which may be shared by
    /// another explicit provider. Re-loading is a new call through the same registry.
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
        let config = GenerationConfig {
            max_new_tokens: request.text_request.max_new_tokens as usize,
            sampling: SamplingParams::from(&request.text_request.sampling),
            seed: request.text_request.seed,
            stop_tokens: vec![EOS_TOKEN_ID],
        };
        let mut detok = self.tokenizer.decode_stream(true);
        let stopped = Cell::new(false);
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
                DecodeFinish::MaxTokens | DecodeFinish::Cancelled => {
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
    core_llm::starvector_conditioning_image("StarVector-8B", request)
}

impl TextLlm for StarVector8bProvider {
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
        let _progress = request.install_progress();
        let prompt_tokens = self.tokenizer.encode(SVG_PROMPT, false)?.len() as u32;
        // StarVector advertises no proposer and has no prefix cache: the shared scaffolding joins
        // the request's speculative fallback and the prefix-cache reason to the measured report in
        // the words Candle's StarVector uses too — never a silent downgrade (E2, E8; sc-27301).
        core_llm::svg_text_output(
            request,
            IMAGE_TOKENS as u32 + prompt_tokens,
            MAX_SVG_BYTES,
            MAX_WALL_TIME,
            self.speculative_default,
            on_event,
            |svg_request, events| self.generate_svg_inner(svg_request, events),
        )
    }
}

impl StarVectorProvider for StarVector8bProvider {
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

/// Descriptor used before weight loading by the explicit registry.
pub fn descriptor() -> TextLlmDescriptor {
    core_llm::starvector::starvector_8b::text_descriptor(PROVIDER_ID, "mlx")
}

/// Tensor-neutral model facts visible through the shared StarVector contract.
pub fn starvector_descriptor() -> StarVectorDescriptor {
    core_llm::starvector::starvector_8b::starvector_descriptor()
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
    Ok(Box::new(StarVector8bProvider::load(spec)?))
}

/// Weightless structural probe used by the existing model-first registry selection.
pub fn can_load(spec: &LoadSpec) -> bool {
    core_llm::starvector::starvector_8b::snapshot_matches_path(spec.source_path())
}

fn validate_snapshot(dir: &Path) -> Result<()> {
    let text = crate::__model_input_reader!(
        std::fs::read_to_string(dir.join("config.json")),
        "crates/llm/mlx-llm/src/starvector_8b.rs::validate_snapshot::std::fs::read_to_string@22964",
        ArtifactInput,
        dir.join("config.json"),
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )?;
    let config: Value = serde_json::from_str(&text)
        .map_err(|error| Error::Config(format!("StarVector-8B config.json: {error}")))?;
    if !exact_config(&config) {
        return Err(Error::Config(format!(
            "expected exact {SNAPSHOT_REPOSITORY}@{SNAPSHOT_REVISION} config"
        )));
    }
    for asset in ["vocab.json", "merges.txt", "tokenizer_config.json"] {
        if !dir.join(asset).is_file() {
            return Err(Error::Config(format!(
                "StarVector-8B snapshot lacks {asset}"
            )));
        }
    }
    Ok(())
}

fn siglip_config() -> SiglipVisionConfig {
    SiglipVisionConfig {
        image_size: IMAGE_SIZE as i32,
        patch_size: 16,
        num_channels: 3,
        hidden_size: VISION_HIDDEN,
        intermediate_size: 4096,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        layer_norm_eps: 1e-6,
    }
}

fn preprocess_image(image: &core_llm::ImageRef) -> Result<Array> {
    SiglipImageProcessor {
        size: IMAGE_SIZE,
        ..SiglipImageProcessor::default()
    }
    .preprocess(&image.pixels, image.width as usize, image.height as usize)
}

/// The crate-wide bridge (sc-27300), naming the model in a missing-tensor load failure.
fn to_core(error: Error) -> CoreError {
    match error {
        Error::MissingTensor(key) => {
            CoreError::Load(format!("missing StarVector-8B tensor: {key}"))
        }
        other => crate::error::to_core(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::starvector::starvector_8b::{MAX_CONTEXT_TOKENS, SVG_PROMPT_TOKEN_COUNT};
    use core_llm::{DecoderArchitecture, StarVectorTier};
    use serde_json::json;
    use std::env;
    use std::time::Duration;

    use core_llm_testkit::{
        check_starvector_bounded_fixture, starvector_conformance, StarVectorProfile,
    };

    fn exact_snapshot_config() -> Value {
        json!({
            "model_type": "starvector",
            "starcoder_model_name": "bigcode/starcoder2-7b",
            "image_encoder_type": "siglip_384",
            "adapter_norm": "layer_norm",
            "image_size": 384,
            "hidden_size": 4608,
            "num_attention_heads": 36,
            "num_hidden_layers": 32,
            "num_kv_heads": 4,
            "vocab_size": 49152,
        })
    }

    #[test]
    fn descriptor_binds_the_published_8b_geometry() {
        let text = descriptor();
        let star = starvector_descriptor();
        assert_eq!(text.id, PROVIDER_ID);
        assert!(text.capabilities.supports_vision);
        assert_eq!(text.capabilities.max_context_tokens, MAX_CONTEXT_TOKENS);
        assert_eq!(text.capabilities.max_new_tokens, 15_422);
        core_llm::validate_advertised_generated_token_cap(
            text.capabilities.max_new_tokens,
            text.capabilities.max_context_tokens,
            IMAGE_TOKENS as usize + SVG_PROMPT_TOKEN_COUNT,
        )
        .unwrap();
        assert_eq!(star.tier, StarVectorTier::EightB);
        assert_eq!(star.preprocessing.image_size, 384);
        assert!(!star.preprocessing.preserve_aspect_ratio);
        assert_eq!(star.projection.vision_hidden_size, 1024);
        assert_eq!(star.projection.decoder_hidden_size, 4608);
        assert_eq!(star.projection.image_token_count, 576);
        assert_eq!(star.projection.decoder, DecoderArchitecture::StarCoder2);
    }

    #[test]
    fn exact_snapshot_probe_rejects_nearby_starvector_variants() {
        assert!(exact_config(&exact_snapshot_config()));
        for (field, replacement) in [
            ("image_size", json!(224)),
            ("hidden_size", json!(2048)),
            ("starcoder_model_name", json!("bigcode/starcoderbase-1b")),
            ("adapter_norm", json!("batch_norm")),
        ] {
            let mut wrong = exact_snapshot_config();
            wrong[field] = replacement;
            assert!(
                !exact_config(&wrong),
                "mutated {field} must not route to the 8B provider"
            );
        }
    }

    #[test]
    fn siglip_preprocess_resizes_without_preserving_aspect_ratio() {
        let image = core_llm::ImageRef::new(2, 1, vec![0; 6]).unwrap();
        let pixels = preprocess_image(&image).unwrap();
        assert_eq!(pixels.shape(), &[1, 384, 384, 3]);
        // A direct resize keeps the black source everywhere, unlike the 1B white-padding path.
        assert_eq!(pixels.as_slice::<f32>()[0], -1.0);
        assert_eq!(pixels.as_slice::<f32>()[(192 * 384 + 192) * 3], -1.0);
    }

    #[test]
    fn image_only_8b_rejects_free_form_text_guidance() {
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

    /// Terminal real-weight parity hook. It is deliberately ignored in ordinary story-local checks:
    /// sc-22261 owns the single permitted quality/admission campaign. The hook neither downloads
    /// nor invokes Python; it only opens the explicit local snapshot supplied by that terminal story.
    #[test]
    #[ignore = "sc-22261 terminal real-weight StarVector-8B campaign only"]
    fn real_weight_provider_satisfies_shared_starvector_conformance() {
        let snapshot = env::var("STARVECTOR_8B_SNAPSHOT")
            .expect("sc-22261 must set STARVECTOR_8B_SNAPSHOT to the local exact snapshot");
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
            || Box::new(StarVector8bProvider::load(&spec).unwrap()),
            &profile,
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED starvector_8b::tests::real_weight_provider_satisfies_shared_starvector_conformance");
    }

    // ---- The engine decode (epic sc-24432, story sc-24434) on a shape-valid synthetic model. ----

    use crate::decode::{
        generate_speculative, EngineOptions, NoProposer, SpeculativePrompt, StepTarget,
    };
    use crate::synthetic::{word_tokenizer, Synth};

    const VOCAB: i32 = 40;

    /// A shape-valid StarVector-8B: a one-layer, 8-wide SigLIP tower at the published 384 px /
    /// 576-row geometry, the LayerNorm adapter at those widths, and a tiny random StarCoder2 whose
    /// tied head scores EOS exactly zero (so greedy decoding runs to the budget).
    fn tiny_provider() -> StarVector8bProvider {
        let vision_cfg = SiglipVisionConfig {
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            ..siglip_config()
        };
        let (width, inner, hidden) = (vision_cfg.hidden_size, 16, 16);
        let patch = vision_cfg.patch_size;
        let mut w = Synth::new(0x57A2_008B);
        let v = "model.image_encoder.visual_encoder";
        let e = format!("{v}.encoder.layers.0");
        w.randn(
            format!("{v}.embeddings.patch_embedding.weight"),
            &[width, 3, patch, patch],
        )
        .randn(format!("{v}.embeddings.patch_embedding.bias"), &[width])
        .randn(
            format!("{v}.embeddings.position_embedding.weight"),
            &[IMAGE_TOKENS, width],
        )
        .layer_norm(&format!("{e}.layer_norm1"), width)
        .layer_norm(&format!("{e}.layer_norm2"), width)
        .linear(&format!("{e}.mlp.fc1"), inner, width)
        .linear(&format!("{e}.mlp.fc2"), width, inner)
        .layer_norm(&format!("{v}.post_layernorm"), width);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            w.linear(&format!("{e}.self_attn.{proj}"), width, width);
        }
        let a = "model.image_projection";
        w.linear(&format!("{a}.c_fc"), inner, width)
            .linear(&format!("{a}.c_proj"), hidden, inner)
            .fill(format!("{a}.norm.weight"), &[IMAGE_TOKENS, hidden], 1.0)
            .fill(format!("{a}.norm.bias"), &[IMAGE_TOKENS, hidden], 0.0);
        let d = "model.svg_transformer.transformer";
        let l = format!("{d}.model.layers.0");
        let embed = format!("{d}.model.embed_tokens.weight");
        w.randn(embed.clone(), &[VOCAB, hidden])
            .zero_row(&embed, EOS_TOKEN_ID)
            .layer_norm(&format!("{d}.model.norm"), hidden)
            .layer_norm(&format!("{l}.input_layernorm"), hidden)
            .layer_norm(&format!("{l}.post_attention_layernorm"), hidden)
            .linear(&format!("{l}.self_attn.q_proj"), hidden, hidden)
            .linear(&format!("{l}.self_attn.k_proj"), hidden / 2, hidden)
            .linear(&format!("{l}.self_attn.v_proj"), hidden / 2, hidden)
            .linear(&format!("{l}.self_attn.o_proj"), hidden, hidden)
            .linear(&format!("{l}.mlp.c_fc"), 32, hidden)
            .linear(&format!("{l}.mlp.c_proj"), hidden, 32)
            // Sharp attention, so the decode depends on RoPE positions.
            .scale(&format!("{l}.self_attn.q_proj.weight"), 8.0)
            .scale(&format!("{l}.self_attn.k_proj.weight"), 8.0);
        let weights = w.weights();
        let mut adapter = StarVector8bAdapter::from_weights(&weights, a).unwrap();
        adapter.vision_hidden = width;
        adapter.decoder_hidden = hidden;
        StarVector8bProvider {
            speculative_default: core_llm::defaults::MLX.speculative,
            descriptor: descriptor(),
            starvector: starvector_descriptor(),
            model: StarVector8bModel {
                load_report: weights.native_load_report(),
                vision: StagedSiglipVision::resident(
                    SiglipVisionTower::from_weights(&weights, v, vision_cfg).unwrap(),
                ),
                adapter,
                decoder: StarCoder2::from_weights(
                    &weights,
                    d,
                    StarCoder2Config {
                        vocab_size: VOCAB,
                        hidden_size: hidden,
                        intermediate_size: 32,
                        layers: 1,
                        heads: 2,
                        kv_heads: 1,
                        rope_theta: 10_000.0,
                        layer_norm_eps: 1e-5,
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
        println!("MODEL_INFERENCE_BODY_COMPLETED starvector_8b::tests::the_engine_decode_is_the_pre_engine_loop");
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
        println!("MODEL_INFERENCE_BODY_COMPLETED starvector_8b::tests::the_provider_reports_its_decode_and_the_auto_fallback");
    }
}
