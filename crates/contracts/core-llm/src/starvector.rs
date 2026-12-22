//! Tensor-free contract and host policy for native StarVector SVG providers.
//!
//! A StarVector provider extends [`crate::TextLlm`]: it is loaded through the existing text-provider
//! registry and keeps the same descriptor, multimodal request, cancellation, and error lifecycle.
//! This module adds only SVG-specific metadata and the byte/token/time boundary that MLX and Candle
//! apply before any source is published.

use crate::{Error, ExecutionIdentity, Result, TextLlm, TextLlmRequest};
use std::time::Duration;

/// The checkpoint quality tier a StarVector descriptor represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StarVectorTier {
    /// The StarVector-1B family.
    OneB,
    /// The StarVector-8B family.
    EightB,
}

/// Vision encoder architecture declared by a StarVector checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionEncoderArchitecture {
    /// CLIP image tower used by the 1B checkpoint.
    Clip,
    /// SigLIP image tower used by the 8B checkpoint.
    Siglip,
}

/// Autoregressive decoder architecture declared by a StarVector checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderArchitecture {
    /// GPTBigCode / StarCoderBase-compatible decoder used by the 1B checkpoint.
    GptBigCode,
    /// StarCoder2-compatible decoder used by the 8B checkpoint.
    StarCoder2,
}

/// Image preprocessing facts that a backend must reproduce before vision projection.
///
/// The RGB8 [`crate::ImageRef`] stays tensor-free. A backend turns these declared facts into its native
/// image/tensor operations at its own boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePreprocessing {
    /// Square image size expected by the vision encoder.
    pub image_size: u32,
    /// Channel count expected after decode; StarVector currently consumes RGB.
    pub channels: u8,
    /// Whether resize preserves aspect ratio before the final center crop.
    pub preserve_aspect_ratio: bool,
}

impl ImagePreprocessing {
    /// Validate metadata before a provider publishes it in a descriptor.
    pub fn validate(&self) -> Result<()> {
        if self.image_size == 0 {
            return Err(Error::InvalidRequest(
                "StarVector preprocessing image_size must be non-zero".into(),
            ));
        }
        if self.channels != 3 {
            return Err(Error::InvalidRequest(format!(
                "StarVector preprocessing requires RGB (3 channels), got {}",
                self.channels
            )));
        }
        Ok(())
    }
}

/// The tensor-neutral shape and architecture facts for the vision-to-decoder projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionMetadata {
    /// The checkpoint's image tower.
    pub vision_encoder: VisionEncoderArchitecture,
    /// The checkpoint's text decoder.
    pub decoder: DecoderArchitecture,
    /// Vision tower hidden width before projection.
    pub vision_hidden_size: u32,
    /// Decoder hidden width after projection.
    pub decoder_hidden_size: u32,
    /// Number of image embeddings inserted into the decoder prompt.
    pub image_token_count: u32,
}

impl ProjectionMetadata {
    /// Validate shape facts without naming a backend tensor type.
    pub fn validate(&self) -> Result<()> {
        if self.vision_hidden_size == 0
            || self.decoder_hidden_size == 0
            || self.image_token_count == 0
        {
            return Err(Error::InvalidRequest(
                "StarVector projection dimensions and image_token_count must be non-zero".into(),
            ));
        }
        Ok(())
    }
}

/// SVG-specific model facts. The provider identity and capabilities stay exclusively on its
/// [`TextLlm::descriptor`] result, preventing a StarVector extension from drifting into a second
/// provider identity.
#[derive(Clone, Debug)]
pub struct StarVectorDescriptor {
    /// Model tier.
    pub tier: StarVectorTier,
    /// Host-visible image preprocessing contract.
    pub preprocessing: ImagePreprocessing,
    /// Host-visible image projection contract.
    pub projection: ProjectionMetadata,
    /// Hard maximum emitted SVG UTF-8 bytes (`0` means no descriptor-specific tighter cap).
    pub max_svg_bytes: usize,
    /// Hard maximum wall time (`None` means no descriptor-specific tighter cap).
    pub max_wall_time: Option<Duration>,
}

impl StarVectorDescriptor {
    /// Validate descriptor facts before using this provider.
    pub fn validate(&self) -> Result<()> {
        self.preprocessing.validate()?;
        self.projection.validate()
    }
}

/// Return the largest generated-token budget that fits after a model's exact prefill.
///
/// StarVector inserts image embeddings and a fixed decoder prefix before the first sampled token.
/// Those positions consume the same decoder context as generated tokens, so a provider must derive
/// its advertised generation bound from the loaded prefill rather than treating context and output
/// limits as independent numbers.
pub fn generated_token_budget(max_context_tokens: usize, prefill_tokens: usize) -> Result<u32> {
    let available = max_context_tokens
        .checked_sub(prefill_tokens)
        .ok_or_else(|| {
            Error::InvalidRequest(format!(
            "StarVector prefill of {prefill_tokens} tokens exhausts context of {max_context_tokens}"
        ))
        })?;
    u32::try_from(available).map_err(|_| {
        Error::InvalidRequest(format!(
            "StarVector available generation budget {available} does not fit u32"
        ))
    })
}

/// Require a request to fit after the exact prefill that the loaded provider will materialize.
pub fn validate_generated_token_budget(
    requested_tokens: u32,
    max_context_tokens: usize,
    prefill_tokens: usize,
) -> Result<u32> {
    let available = generated_token_budget(max_context_tokens, prefill_tokens)?;
    if requested_tokens > available {
        return Err(Error::InvalidRequest(format!(
            "StarVector max_new_tokens {requested_tokens} exceeds context-derived cap {available} \
             after {prefill_tokens} prefill tokens in context {max_context_tokens}"
        )));
    }
    Ok(available)
}

/// Verify that a provider's public cap is exactly the capacity left by its loaded prefill.
///
/// This is intentionally equality, rather than an upper-bound check: advertising less would
/// recreate an artificial generation ceiling, while advertising more would let the cache cross
/// its model context.
pub fn validate_advertised_generated_token_cap(
    advertised_tokens: u32,
    max_context_tokens: usize,
    prefill_tokens: usize,
) -> Result<()> {
    let available = generated_token_budget(max_context_tokens, prefill_tokens)?;
    if advertised_tokens != available {
        return Err(Error::InvalidRequest(format!(
            "StarVector advertised max_new_tokens {advertised_tokens} disagrees with context-derived cap \
             {available} after {prefill_tokens} prefill tokens in context {max_context_tokens}"
        )));
    }
    Ok(())
}

/// A request to generate one SVG document. Image and text are independently optional, but a request
/// needs at least one non-empty conditioning input. This allows image-to-SVG, disclosed
/// image-plus-text guidance, and future text-to-SVG providers without overloading raster contracts.
#[derive(Clone, Debug)]
pub struct StarVectorRequest {
    /// The existing cancellable multimodal text request. Its messages own optional image/text
    /// conditioning, and its sampling, token budget, seed, and cancellation handle are reused.
    pub text_request: TextLlmRequest,
    /// Maximum UTF-8 source bytes allowed to reach the SVG boundary.
    pub max_svg_bytes: usize,
    /// Maximum elapsed generation time. Providers pass their measured elapsed duration into the
    /// bounded stream guard; the contract never sleeps or relies on scheduler timing in tests.
    pub max_wall_time: Duration,
}

impl StarVectorRequest {
    /// Build a request with explicit limits and optional conditioning.
    pub fn new(
        text_request: TextLlmRequest,
        max_svg_bytes: usize,
        max_wall_time: Duration,
    ) -> Self {
        Self {
            text_request,
            max_svg_bytes,
            max_wall_time,
        }
    }

    /// Whether this request has non-empty textual conditioning.
    pub fn has_text(&self) -> bool {
        self.text_request
            .messages
            .iter()
            .any(|message| !message.text_content().trim().is_empty())
    }

    /// Validate StarVector-only resource bounds. A provider's [`TextLlm::validate`] remains the
    /// sole authority for message/image/text capability validation.
    pub fn validate_bounds(&self, descriptor: &StarVectorDescriptor) -> Result<()> {
        descriptor.validate()?;
        if self.max_svg_bytes == 0 || self.max_wall_time.is_zero() {
            return Err(Error::InvalidRequest(
                "StarVector token, byte, and wall-time limits must be non-zero".into(),
            ));
        }
        if descriptor.max_svg_bytes > 0 && self.max_svg_bytes > descriptor.max_svg_bytes {
            return Err(Error::InvalidRequest(format!(
                "StarVector max_svg_bytes {} exceeds provider cap {}",
                self.max_svg_bytes, descriptor.max_svg_bytes
            )));
        }
        if let Some(cap) = descriptor.max_wall_time {
            if self.max_wall_time > cap {
                return Err(Error::InvalidRequest(format!(
                    "StarVector max_wall_time {:?} exceeds provider cap {:?}",
                    self.max_wall_time, cap
                )));
            }
        }
        Ok(())
    }
}

/// Typed terminal result for a bounded StarVector stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StarVectorFinishReason {
    /// Exactly one `<svg>…</svg>` root was completed with no active prefix or suffix content.
    CompleteRoot,
    /// The backend saw EOS after an already complete root.
    Eos,
    /// The token budget ended before a document could complete.
    TokenLimit,
    /// The UTF-8 byte budget ended before a document could complete.
    ByteLimit,
    /// The supplied elapsed duration reached the request wall-time budget.
    WallTimeLimit,
    /// Cooperative cancellation was observed.
    Cancelled,
}

/// A streamed UTF-8 source fragment, token progress, or a terminal event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StarVectorStreamEvent {
    /// A complete UTF-8 source fragment for one generated token.
    Source {
        /// Source delta. It is a Rust [`String`], and is therefore always valid UTF-8.
        text: String,
        /// Source index. Hidden tokens may leave gaps; a static prefix can occupy index zero.
        index: u32,
    },
    /// Accepted decoder-token progress, including tokens without a visible UTF-8 delta.
    Progress {
        /// Count excludes the static SVG prefix and EOS, matching the final output counter.
        generated_tokens: u32,
    },
    /// The deterministic terminal result and counters.
    Done {
        /// Terminal classification.
        finish_reason: StarVectorFinishReason,
        /// Number of accepted decoder tokens.
        generated_tokens: u32,
        /// Number of accepted UTF-8 source bytes.
        generated_bytes: usize,
    },
}

/// Status returned by [`StarVectorBoundedStream::push`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StarVectorStreamStatus {
    /// The decoder may continue.
    Continue,
    /// The decoder must stop with this typed reason.
    Stop(StarVectorFinishReason),
}

/// Final provider result. `svg` is present only for a complete-root/EOS success; budget and
/// cancellation outcomes intentionally expose no partial SVG for publication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StarVectorOutput {
    /// One complete SVG root, if a publishable source document completed.
    pub svg: Option<String>,
    /// Number of accepted decoder tokens.
    pub generated_tokens: u32,
    /// Number of accepted UTF-8 source bytes.
    pub generated_bytes: usize,
    /// Typed terminal classification.
    pub finish_reason: StarVectorFinishReason,
    /// The KV cache the decode ran on (sc-20682): a StarVector decoder has no qualification-table
    /// family, so always dense with the request's reason
    /// ([`KvCacheReport::without_table_family`](crate::KvCacheReport::without_table_family)).
    pub kv_cache: Option<crate::KvCacheReport>,
}

/// One completed SVG result and the resolved execution identity from the same provider attempt.
/// An incomplete or cancelled SVG cannot carry a replayable identity.
#[derive(Clone, Debug)]
pub struct CompletedStarVector {
    pub output: StarVectorOutput,
    pub execution: ExecutionIdentity,
}

impl CompletedStarVector {
    pub fn new(
        output: StarVectorOutput,
        execution: ExecutionIdentity,
        descriptor: &crate::TextLlmDescriptor,
    ) -> Result<Self> {
        execution.validate(&descriptor.id, &descriptor.backend, 1)?;
        if execution.resolved().is_some()
            && (output.svg.is_none()
                || !matches!(
                    output.finish_reason,
                    StarVectorFinishReason::CompleteRoot | StarVectorFinishReason::Eos
                ))
        {
            return Err(Error::InvalidRequest(
                "incomplete SVG cannot publish a resolved execution identity".into(),
            ));
        }
        Ok(Self { output, execution })
    }
}

/// Reusable host-side stop guard for provider decoding loops.
///
/// Backends call [`push`](Self::push) once per decoded token with a monotonic elapsed duration. The
/// guard checks cancellation, time, token count, byte count, UTF-8 source (by construction), and
/// exactly-one-root policy in a stable order. It makes timeout tests deterministic because callers
/// supply elapsed time rather than relying on a busy host clock.
pub struct StarVectorBoundedStream<'a> {
    request: &'a StarVectorRequest,
    source: String,
    generated_tokens: u32,
    finish_reason: Option<StarVectorFinishReason>,
}

impl<'a> StarVectorBoundedStream<'a> {
    /// Start an empty bounded stream for an already-validated request.
    pub fn new(request: &'a StarVectorRequest) -> Self {
        crate::token_execution::observe_svg_policy(request);
        Self {
            request,
            source: String::new(),
            generated_tokens: 0,
            finish_reason: None,
        }
    }

    /// Seed a fixed decoder prompt into the source without charging a generated token.
    ///
    /// Some checkpoints prefill a literal root opener (StarVector-1B uses `<svg`) before the
    /// first sampled continuation. The prompt is still part of the published UTF-8 byte budget,
    /// but is not a sampled token and therefore must not consume `max_new_tokens`. Only an
    /// incomplete, root-valid prefix is accepted; a provider cannot use this to publish a complete
    /// document or to smuggle active markup before the root.
    pub fn push_static_prefix(&mut self, fragment: &str) -> Result<StarVectorStreamStatus> {
        if self.finish_reason.is_some() || self.generated_tokens != 0 || !self.source.is_empty() {
            return Err(Error::InvalidRequest(
                "StarVector static source prefix must be the first stream input".into(),
            ));
        }
        if self.request.text_request.cancel.is_cancelled() {
            return Ok(self.stop(StarVectorFinishReason::Cancelled));
        }
        let next_bytes = fragment.len();
        if next_bytes > self.request.max_svg_bytes {
            return Ok(self.stop(StarVectorFinishReason::ByteLimit));
        }
        self.source.push_str(fragment);
        match scan_svg_root(&self.source)? {
            SvgRootState::Incomplete => Ok(StarVectorStreamStatus::Continue),
            SvgRootState::Complete => Err(Error::InvalidRequest(
                "StarVector static source prefix may not complete an SVG root".into(),
            )),
        }
    }

    /// Accept one decoded token's valid UTF-8 source fragment.
    pub fn push(&mut self, fragment: &str, elapsed: Duration) -> Result<StarVectorStreamStatus> {
        if self.finish_reason.is_some() {
            return Err(Error::InvalidRequest(
                "StarVector stream received source after it had already stopped".into(),
            ));
        }
        if self.request.text_request.cancel.is_cancelled() {
            return Ok(self.stop(StarVectorFinishReason::Cancelled));
        }
        if elapsed >= self.request.max_wall_time {
            return Ok(self.stop(StarVectorFinishReason::WallTimeLimit));
        }
        if self.generated_tokens >= self.request.text_request.max_new_tokens {
            return Ok(self.stop(StarVectorFinishReason::TokenLimit));
        }
        let next_bytes = self
            .source
            .len()
            .checked_add(fragment.len())
            .ok_or_else(|| Error::InvalidRequest("StarVector source byte count overflow".into()))?;
        if next_bytes > self.request.max_svg_bytes {
            return Ok(self.stop(StarVectorFinishReason::ByteLimit));
        }

        self.source.push_str(fragment);
        self.generated_tokens += 1;
        match scan_svg_root(&self.source)? {
            SvgRootState::Incomplete => Ok(StarVectorStreamStatus::Continue),
            SvgRootState::Complete => Ok(self.stop(StarVectorFinishReason::CompleteRoot)),
        }
    }

    /// Accept stable text released at final detokenizer flush for an already-counted token.
    ///
    /// Stateful tokenizers can retain a split UTF-8 suffix until generation ends. The token that
    /// produced this text already passed [`push`](Self::push), often with an empty fragment, so the
    /// suffix must recheck time, cancellation, byte, and root bounds without charging a second
    /// generated token.
    pub fn push_decoded_suffix(
        &mut self,
        fragment: &str,
        elapsed: Duration,
    ) -> Result<StarVectorStreamStatus> {
        if self.finish_reason.is_some() || self.generated_tokens == 0 {
            return Err(Error::InvalidRequest(
                "StarVector final decoded suffix has no pending generated token".into(),
            ));
        }
        if self.request.text_request.cancel.is_cancelled() {
            return Ok(self.stop(StarVectorFinishReason::Cancelled));
        }
        if elapsed >= self.request.max_wall_time {
            return Ok(self.stop(StarVectorFinishReason::WallTimeLimit));
        }
        let next_bytes = self
            .source
            .len()
            .checked_add(fragment.len())
            .ok_or_else(|| Error::InvalidRequest("StarVector source byte count overflow".into()))?;
        if next_bytes > self.request.max_svg_bytes {
            return Ok(self.stop(StarVectorFinishReason::ByteLimit));
        }
        self.source.push_str(fragment);
        match scan_svg_root(&self.source)? {
            SvgRootState::Incomplete => Ok(StarVectorStreamStatus::Continue),
            SvgRootState::Complete => Ok(self.stop(StarVectorFinishReason::CompleteRoot)),
        }
    }

    /// Accepted decoder tokens so far, including hidden tokens passed as empty fragments.
    pub fn generated_tokens(&self) -> u32 {
        self.generated_tokens
    }

    /// Record EOS. EOS is publishable only after the source already forms exactly one complete root.
    pub fn finish_eos(&mut self) -> Result<StarVectorStreamStatus> {
        if self.finish_reason == Some(StarVectorFinishReason::CompleteRoot) {
            self.finish_reason = Some(StarVectorFinishReason::Eos);
            return Ok(StarVectorStreamStatus::Stop(StarVectorFinishReason::Eos));
        }
        if self.finish_reason.is_some() {
            return Err(Error::InvalidRequest(
                "StarVector stream received EOS after it had already stopped".into(),
            ));
        }
        if self.request.text_request.cancel.is_cancelled() {
            return Ok(self.stop(StarVectorFinishReason::Cancelled));
        }
        match scan_svg_root(&self.source)? {
            SvgRootState::Complete => Ok(self.stop(StarVectorFinishReason::Eos)),
            SvgRootState::Incomplete => Err(Error::InvalidRequest(
                "StarVector reached EOS before one complete SVG root".into(),
            )),
        }
    }

    /// Return the final result after a terminal status was observed.
    pub fn output(&self) -> Result<StarVectorOutput> {
        let finish_reason = self.finish_reason.ok_or_else(|| {
            Error::InvalidRequest("StarVector stream has not reached a terminal state".into())
        })?;
        let svg = match finish_reason {
            StarVectorFinishReason::CompleteRoot | StarVectorFinishReason::Eos => {
                Some(self.source.clone())
            }
            StarVectorFinishReason::TokenLimit
            | StarVectorFinishReason::ByteLimit
            | StarVectorFinishReason::WallTimeLimit
            | StarVectorFinishReason::Cancelled => None,
        };
        Ok(StarVectorOutput {
            svg,
            generated_tokens: self.generated_tokens,
            generated_bytes: self.source.len(),
            finish_reason,
            kv_cache: Some(crate::KvCacheReport::without_table_family(
                self.request.text_request.kv_compression,
            )),
        })
    }

    fn stop(&mut self, reason: StarVectorFinishReason) -> StarVectorStreamStatus {
        self.finish_reason = Some(reason);
        StarVectorStreamStatus::Stop(reason)
    }
}

/// The text contract's finish reason for a bounded SVG stream's terminal reason. A stream cut by
/// any budget (tokens, bytes or wall time) is a truncated answer, so it is `Length`.
pub fn svg_finish_reason(reason: StarVectorFinishReason) -> crate::FinishReason {
    match reason {
        StarVectorFinishReason::CompleteRoot | StarVectorFinishReason::Eos => {
            crate::FinishReason::Stop
        }
        StarVectorFinishReason::TokenLimit
        | StarVectorFinishReason::ByteLimit
        | StarVectorFinishReason::WallTimeLimit => crate::FinishReason::Length,
        StarVectorFinishReason::Cancelled => crate::FinishReason::Cancelled,
    }
}

/// Emit the bounded stream's terminal `Done` event for `output` and hand the output back — the
/// one place every StarVector decode ends its stream.
pub fn emit_svg_done(
    output: StarVectorOutput,
    events: &mut dyn FnMut(StarVectorStreamEvent),
) -> StarVectorOutput {
    events(StarVectorStreamEvent::Done {
        finish_reason: output.finish_reason,
        generated_tokens: output.generated_tokens,
        generated_bytes: output.generated_bytes,
    });
    output
}

/// The one conditioning image of an image-only StarVector request: free-form text guidance, a
/// second image or no image is refused, naming `model` (e.g. `StarVector-8B`) in the error.
pub fn starvector_conditioning_image<'a>(
    model: &str,
    request: &'a TextLlmRequest,
) -> Result<&'a crate::ImageRef> {
    if request
        .messages
        .iter()
        .any(|message| !message.text_content().trim().is_empty())
    {
        return Err(Error::Unsupported(format!(
            "{model} im2svg is image-conditioned and does not accept free-form text guidance"
        )));
    }
    let mut image = None;
    for message in &request.messages {
        for content in &message.content {
            if let crate::Content::Image(value) = content {
                if image.replace(value).is_some() {
                    return Err(Error::Unsupported(format!(
                        "{model} accepts exactly one conditioning image"
                    )));
                }
            }
        }
    }
    image.ok_or_else(|| Error::InvalidRequest(format!("{model} requires one conditioning image")))
}

/// Refuse a loaded snapshot whose advertised generation cap does not fit its context once the
/// image prefix and the tokenized SVG prompt are prefilled. `model` names the tier in the error.
pub fn validate_loaded_svg_context_cap(
    model: &str,
    descriptor: &crate::TextLlmDescriptor,
    starvector: &StarVectorDescriptor,
    prompt_tokens: usize,
) -> Result<()> {
    let prefill_tokens = usize::try_from(starvector.projection.image_token_count)
        .map_err(|_| Error::InvalidRequest(format!("{model} image prefix does not fit usize")))?
        .checked_add(prompt_tokens)
        .ok_or_else(|| Error::InvalidRequest(format!("{model} prefill token count overflow")))?;
    validate_advertised_generated_token_cap(
        descriptor.capabilities.max_new_tokens,
        descriptor.capabilities.max_context_tokens,
        prefill_tokens,
    )
}

/// The text contract's answer for one SVG generation, shared by every StarVector provider on both
/// backends (sc-27301). `decode` runs the bounded SVG request built from `request` (capped at
/// `max_svg_bytes` and `max_wall_time`); its stream events are re-emitted on `on_event` as content
/// tokens and `Done`, its output becomes the text, usage and finish reason, and its measured decode
/// report (`None` only when the stream stopped on the static prefix, before a decode) carries the
/// captioner reasons — StarVector advertises no proposer and has no prefix cache — with the
/// request's option resolved against the provider's `speculative_default`. `decode` must end every
/// successful stream with [`emit_svg_done`], the only source of the text `Done`.
#[allow(clippy::too_many_arguments)]
pub fn svg_text_output(
    request: &TextLlmRequest,
    prompt_tokens: u32,
    max_svg_bytes: usize,
    max_wall_time: Duration,
    speculative_default: crate::Speculative,
    on_event: &mut dyn FnMut(crate::StreamEvent),
    decode: impl FnOnce(
        &StarVectorRequest,
        &mut dyn FnMut(StarVectorStreamEvent),
    ) -> Result<(StarVectorOutput, Option<crate::DecodeReport>)>,
) -> Result<crate::TextLlmOutput> {
    let svg_request = StarVectorRequest::new(request.clone(), max_svg_bytes, max_wall_time);
    let (output, report) = decode(&svg_request, &mut |event| match event {
        StarVectorStreamEvent::Source { text, index } => on_event(crate::StreamEvent::Token {
            id: index,
            text,
            index: index as usize,
            channel: crate::Channel::Content,
        }),
        StarVectorStreamEvent::Progress { .. } => {}
        StarVectorStreamEvent::Done {
            finish_reason,
            generated_tokens,
            ..
        } => on_event(crate::StreamEvent::Done {
            finish_reason: svg_finish_reason(finish_reason),
            usage: crate::Usage {
                prompt_tokens,
                generated_tokens,
            },
        }),
    })?;
    Ok(crate::TextLlmOutput {
        timings: None,
        text: output.svg.unwrap_or_default(),
        thinking: None,
        tool_calls: Vec::new(),
        usage: crate::Usage {
            prompt_tokens,
            generated_tokens: output.generated_tokens,
        },
        mtp: None,
        decode: report.map(|report| {
            report
                .with_captioner_reasons(request.speculative_or(speculative_default))
                .with_captioner_tree_reason(request.speculative_verify)
        }),
        finish_reason: Some(svg_finish_reason(output.finish_reason)),
        // A StarVector decoder has no compressed-KV table family: the dense KV-cache report for
        // the request's policy (sc-20683).
        kv_cache: Some(crate::KvCacheReport::without_table_family(
            request.kv_compression,
        )),
        commentary: None,
        assistant_messages: Vec::new(),
        policy_trace: None,
    })
}

/// The exact `starvector/starvector-8b-im2svg` snapshot both backends serve (sc-27255): its
/// geometry, the probe that recognizes it, and its contract descriptors. Model loading and
/// decoding stay per backend.
pub mod starvector_8b {
    use std::path::Path;
    use std::time::Duration;

    use serde_json::Value;

    use super::{
        DecoderArchitecture, ImagePreprocessing, ProjectionMetadata, StarVectorDescriptor,
        StarVectorTier, VisionEncoderArchitecture,
    };
    use crate::{TextLlmCapabilities, TextLlmDescriptor};

    /// The published snapshot's repository.
    pub const SNAPSHOT_REPOSITORY: &str = "starvector/starvector-8b-im2svg";
    /// The exact published revision the probe and the providers are bound to.
    pub const SNAPSHOT_REVISION: &str = "518beea8dcb5f7a37c5911e92d1d62a76beee7f9";
    /// The static SVG prefix every decode starts from.
    pub const SVG_PROMPT: &str = "<svg";
    /// The decoder's end-of-sequence token id.
    pub const EOS_TOKEN_ID: i32 = 0;
    /// The SigLIP input edge.
    pub const IMAGE_SIZE: usize = 384;
    /// Image-prefix tokens the adapter projects.
    pub const IMAGE_TOKENS: usize = 576;
    /// SigLIP row width.
    pub const VISION_HIDDEN: usize = 1024;
    /// StarCoder2 decoder row width.
    pub const DECODER_HIDDEN: usize = 4608;
    /// The decoder's context window.
    pub const MAX_CONTEXT_TOKENS: usize = 16_000;
    /// Tokens the static SVG prefix encodes to.
    pub const SVG_PROMPT_TOKEN_COUNT: usize = 2;
    /// Hard wall-time cap for one SVG decode. Sized so a decode that uses the whole context
    /// window can finish; hosts may request less.
    pub const MAX_WALL_TIME: Duration = Duration::from_secs(600);
    /// The UTF-8 byte cap of one SVG source.
    pub const MAX_SVG_BYTES: usize = 2 * 1024 * 1024;
    /// The generation cap the context leaves after the image prefix and the SVG prefix.
    pub const MAX_NEW_TOKENS: u32 =
        (MAX_CONTEXT_TOKENS - (IMAGE_TOKENS + SVG_PROMPT_TOKEN_COUNT)) as u32;

    /// Whether `config` is the exact published snapshot's `config.json`.
    pub fn exact_config(config: &Value) -> bool {
        config.get("model_type").and_then(Value::as_str) == Some("starvector")
            && config.get("starcoder_model_name").and_then(Value::as_str)
                == Some("bigcode/starcoder2-7b")
            && config.get("image_encoder_type").and_then(Value::as_str) == Some("siglip_384")
            && config.get("adapter_norm").and_then(Value::as_str) == Some("layer_norm")
            && config.get("image_size").and_then(Value::as_i64) == Some(384)
            && config.get("hidden_size").and_then(Value::as_i64) == Some(4608)
            && config.get("num_attention_heads").and_then(Value::as_i64) == Some(36)
            && config.get("num_hidden_layers").and_then(Value::as_i64) == Some(32)
            && config.get("num_kv_heads").and_then(Value::as_i64) == Some(4)
            && config.get("vocab_size").and_then(Value::as_i64) == Some(49_152)
    }

    /// The weightless structural probe: `source`'s `config.json` is the exact snapshot's.
    pub fn snapshot_matches(source: &str) -> bool {
        snapshot_matches_path(Path::new(source))
    }

    /// Path-based weightless structural probe (supports [`crate::LoadSpec::source_path`]).
    pub fn snapshot_matches_path(source: &Path) -> bool {
        std::fs::read_to_string(source.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .is_some_and(|config| exact_config(&config))
    }

    /// The text-contract descriptor of provider `id` on `backend`.
    pub fn text_descriptor(id: &str, backend: &str) -> TextLlmDescriptor {
        TextLlmDescriptor {
            id: id.into(),
            family: "starvector".into(),
            backend: backend.into(),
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

    /// The tensor-neutral model facts visible through the shared StarVector contract.
    pub fn starvector_descriptor() -> StarVectorDescriptor {
        StarVectorDescriptor {
            tier: StarVectorTier::EightB,
            preprocessing: ImagePreprocessing {
                image_size: IMAGE_SIZE as u32,
                channels: 3,
                preserve_aspect_ratio: false,
            },
            projection: ProjectionMetadata {
                vision_encoder: VisionEncoderArchitecture::Siglip,
                decoder: DecoderArchitecture::StarCoder2,
                vision_hidden_size: VISION_HIDDEN as u32,
                decoder_hidden_size: DECODER_HIDDEN as u32,
                image_token_count: IMAGE_TOKENS as u32,
            },
            max_svg_bytes: MAX_SVG_BYTES,
            max_wall_time: Some(MAX_WALL_TIME),
        }
    }
}

/// A loaded native StarVector provider.
pub trait StarVectorProvider: TextLlm {
    /// SVG-specific architecture, preprocessing, and declared limits. Identity and capabilities
    /// remain available only through [`TextLlm::descriptor`].
    fn starvector_descriptor(&self) -> &StarVectorDescriptor;

    /// Validate a request before materializing tensors or starting decode. The default deliberately
    /// delegates to this exact provider's [`TextLlm::validate`] rather than a copied descriptor.
    fn validate_svg(&self, request: &StarVectorRequest) -> Result<()> {
        self.validate(&request.text_request)?;
        request.validate_bounds(self.starvector_descriptor())
    }

    /// Provider-resolved SVG choices for strict pre-execution replay admission. The default
    /// reports missing evidence rather than interpreting client request fields as facts.
    fn plan_svg_execution(&self, _request: &StarVectorRequest) -> Result<ExecutionIdentity> {
        Ok(ExecutionIdentity::provider_default())
    }

    /// Generate one bounded SVG source document while reporting source stream events.
    fn generate_svg(
        &self,
        request: &StarVectorRequest,
        on_event: &mut dyn FnMut(StarVectorStreamEvent),
    ) -> Result<StarVectorOutput>;

    /// SVG generation with an attempt-local execution report. Existing providers retain their
    /// output behavior and explicitly lack replay facts until they adopt this method.
    fn generate_svg_with_execution_report(
        &self,
        request: &StarVectorRequest,
        on_event: &mut dyn FnMut(StarVectorStreamEvent),
    ) -> Result<CompletedStarVector> {
        CompletedStarVector::new(
            self.generate_svg(request, on_event)?,
            ExecutionIdentity::provider_default(),
            self.descriptor(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SvgRootState {
    Incomplete,
    Complete,
}

/// Recognize exactly one SVG root without treating it as safe-to-render XML. Sanitization remains a
/// later boundary; this policy merely prevents a decoder from publishing partial source or hiding
/// active prefix/suffix markup around a root.
fn scan_svg_root(source: &str) -> Result<SvgRootState> {
    let bytes = source.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    if index == bytes.len() {
        return Ok(SvgRootState::Incomplete);
    }
    let prefix = &source[index..];
    if !prefix.starts_with("<svg") {
        if "<svg".starts_with(prefix) {
            return Ok(SvgRootState::Incomplete);
        }
        return Err(Error::InvalidRequest(
            "StarVector SVG source must have no content before its <svg> root".into(),
        ));
    }

    let mut stack = Vec::<String>::new();
    let mut complete_at = None;
    while index < bytes.len() {
        if bytes[index] != b'<' {
            index += 1;
            continue;
        }
        if source[index..].starts_with("<!--") {
            let Some(end) = source[index + 4..].find("-->") else {
                return Ok(SvgRootState::Incomplete);
            };
            index += 4 + end + 3;
            continue;
        }
        if source[index..].starts_with("<?") {
            let Some(end) = source[index + 2..].find("?>") else {
                return Ok(SvgRootState::Incomplete);
            };
            index += 2 + end + 2;
            continue;
        }
        if source[index..].starts_with("<![CDATA[") {
            let Some(end) = source[index + 9..].find("]]>") else {
                return Ok(SvgRootState::Incomplete);
            };
            index += 9 + end + 3;
            continue;
        }
        if source[index..].starts_with("<!") {
            return Err(Error::InvalidRequest(
                "StarVector SVG source may not contain declarations before sanitization".into(),
            ));
        }

        let Some(end) = tag_end(source, index + 1) else {
            return Ok(SvgRootState::Incomplete);
        };
        let tag = &source[index + 1..end];
        let closing = tag.starts_with('/');
        let tag_body = if closing { &tag[1..] } else { tag };
        let name = tag_name(tag_body).ok_or_else(|| {
            Error::InvalidRequest("StarVector SVG source has an invalid XML tag".into())
        })?;
        let self_closing = !closing && tag.trim_end().ends_with('/');

        if stack.is_empty() {
            if closing || name != "svg" {
                return Err(Error::InvalidRequest(
                    "StarVector source must begin with an <svg> root".into(),
                ));
            }
            if self_closing {
                complete_at = Some(end + 1);
                break;
            }
            stack.push(name.to_string());
        } else if closing {
            let opened = stack.pop().expect("non-empty stack checked above");
            if opened != name {
                return Err(Error::InvalidRequest(format!(
                    "StarVector SVG source closes </{name}> while <{opened}> is open"
                )));
            }
            if stack.is_empty() {
                complete_at = Some(end + 1);
                break;
            }
        } else if !self_closing {
            stack.push(name.to_string());
        }
        index = end + 1;
    }

    let Some(root_end) = complete_at else {
        return Ok(SvgRootState::Incomplete);
    };
    if source[root_end..].trim().is_empty() {
        Ok(SvgRootState::Complete)
    } else {
        Err(Error::InvalidRequest(
            "StarVector SVG source has content after its complete root".into(),
        ))
    }
}

fn tag_end(source: &str, mut index: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    let mut quote = None;
    while index < bytes.len() {
        match (quote, bytes[index]) {
            (Some(q), byte) if byte == q => quote = None,
            (None, b'\'' | b'\"') => quote = Some(bytes[index]),
            (None, b'>') => return Some(index),
            _ => {}
        }
        index += 1;
    }
    None
}

fn tag_name(tag: &str) -> Option<&str> {
    let trimmed = tag.trim_start();
    let end = trimmed
        .bytes()
        .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b':' | b'_' | b'-'))
        .count();
    (end > 0).then_some(&trimmed[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Message;

    const STEP: Duration = Duration::ZERO;
    const TEST_LIMIT: Duration = Duration::from_secs(1);
    const TEST_TIMEOUT: Duration = Duration::from_millis(5);

    fn request(max_tokens: u32, max_bytes: usize, max_time: Duration) -> StarVectorRequest {
        StarVectorRequest::new(
            TextLlmRequest::new(vec![Message::user("vectorize a logo")], max_tokens),
            max_bytes,
            max_time,
        )
    }

    fn push(
        stream: &mut StarVectorBoundedStream<'_>,
        fragment: &str,
        tick: Duration,
    ) -> Result<StarVectorStreamStatus> {
        stream.push(fragment, tick)
    }

    fn assert_status(actual: StarVectorStreamStatus, expected: StarVectorStreamStatus) {
        assert_eq!(actual, expected);
    }

    /// sc-27301: the shared SVG text answer re-emits the stream as content tokens and one `Done`,
    /// publishes the SVG, and reports the dense KV cache for the request's policy.
    #[test]
    fn svg_text_output_streams_the_svg_and_reports_the_dense_kv_cache() {
        use crate::{
            KvCacheFallbackReason as Reason, KvCacheReport, KvCompressionPolicy as Policy,
        };
        for (policy, reason) in [
            (Policy::Off, Reason::PolicyDisabled),
            (Policy::Qualified, Reason::UnqualifiedModel),
        ] {
            let mut text = TextLlmRequest::new(vec![Message::user("x")], 64);
            text.kv_compression = policy;
            let mut events = Vec::new();
            let output = svg_text_output(
                &text,
                7,
                128,
                TEST_LIMIT,
                crate::Speculative::Off,
                &mut |event| events.push(event),
                |svg, on_event| {
                    let mut stream = StarVectorBoundedStream::new(svg);
                    stream.push("<svg></svg>", STEP)?;
                    on_event(StarVectorStreamEvent::Source {
                        text: "<svg></svg>".into(),
                        index: 0,
                    });
                    Ok((emit_svg_done(stream.output()?, on_event), None))
                },
            )
            .unwrap();
            assert_eq!(output.text, "<svg></svg>");
            assert_eq!(output.finish_reason, Some(crate::FinishReason::Stop));
            assert_eq!(output.usage.prompt_tokens, 7);
            assert_eq!(output.kv_cache, Some(KvCacheReport::dense(reason, None)));
            assert!(matches!(events[0], crate::StreamEvent::Token { .. }));
            assert!(matches!(
                events[1],
                crate::StreamEvent::Done {
                    finish_reason: crate::FinishReason::Stop,
                    ..
                }
            ));
            assert_eq!(events.len(), 2);
        }
    }

    /// sc-27301: an image-only StarVector request takes exactly one image and no text guidance.
    #[test]
    fn conditioning_image_refuses_text_and_extra_or_missing_images() {
        let image = crate::ImageRef::new(1, 1, vec![0; 3]).unwrap();
        let with = |content: Vec<crate::Content>| {
            TextLlmRequest::new(
                vec![Message {
                    role: crate::Role::User,
                    content,
                    thinking: None,
                    tool_calls: Vec::new(),
                }],
                16,
            )
        };
        let one = with(vec![crate::Content::Image(image.clone())]);
        assert!(starvector_conditioning_image("StarVector-8B", &one).is_ok());
        let guided = with(vec![
            crate::Content::Text("make it blue".into()),
            crate::Content::Image(image.clone()),
        ]);
        assert!(matches!(
            starvector_conditioning_image("StarVector-8B", &guided),
            Err(Error::Unsupported(_))
        ));
        let two = with(vec![
            crate::Content::Image(image.clone()),
            crate::Content::Image(image),
        ]);
        assert!(matches!(
            starvector_conditioning_image("StarVector-8B", &two),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            starvector_conditioning_image("StarVector-8B", &with(Vec::new())),
            Err(Error::InvalidRequest(_))
        ));
    }

    #[test]
    fn generated_budget_reserves_the_entire_loaded_prefill() {
        assert_eq!(generated_token_budget(8_192, 259).unwrap(), 7_933);
        assert_eq!(generated_token_budget(16_000, 578).unwrap(), 15_422);
        assert!(validate_generated_token_budget(7_934, 8_192, 259).is_err());
        assert!(validate_advertised_generated_token_cap(4_000, 8_192, 259).is_err());
        assert!(validate_advertised_generated_token_cap(7_933, 8_192, 259).is_ok());
        assert!(generated_token_budget(259, 260).is_err());
    }

    #[test]
    fn bounded_stream_stops_at_exact_complete_root_and_preserves_utf8() {
        let req = request(4, 128, TEST_LIMIT);
        let mut stream = StarVectorBoundedStream::new(&req);
        let first = push(&mut stream, "<svg data-name=\"caf", STEP).unwrap();
        assert_eq!(first, StarVectorStreamStatus::Continue);
        let second = push(&mut stream, "é\"><path d=\"M0 0\"/></svg>", STEP).unwrap();
        assert_eq!(
            second,
            StarVectorStreamStatus::Stop(StarVectorFinishReason::CompleteRoot)
        );
        let out = stream.output().unwrap();
        assert_eq!(out.finish_reason, StarVectorFinishReason::CompleteRoot);
        assert_eq!(
            out.svg.as_deref(),
            Some("<svg data-name=\"café\"><path d=\"M0 0\"/></svg>")
        );
        assert_eq!(out.generated_bytes, out.svg.as_ref().unwrap().len());
    }

    /// sc-20682: the output names the dense KV cache the decode ran on, with the request's reason.
    #[test]
    fn bounded_stream_output_reports_the_dense_kv_cache() {
        use crate::{KvCacheFallbackReason as Reason, KvCompressionPolicy as Policy};
        for (policy, reason) in [
            (Policy::Off, Reason::PolicyDisabled),
            (Policy::Qualified, Reason::UnqualifiedModel),
        ] {
            let mut req = request(4, 128, TEST_LIMIT);
            req.text_request.kv_compression = policy;
            let mut stream = StarVectorBoundedStream::new(&req);
            push(&mut stream, "<svg><path d=\"M0 0\"/></svg>", STEP).unwrap();
            let report = stream.output().unwrap().kv_cache.unwrap();
            assert_eq!(report.fallback, Some(reason));
            assert!(!report.ran_compressed());
        }
    }

    #[test]
    fn static_root_prefix_counts_bytes_but_not_generated_tokens() {
        let req = request(1, 32, TEST_LIMIT);
        let mut stream = StarVectorBoundedStream::new(&req);
        assert_eq!(
            stream.push_static_prefix("<svg").unwrap(),
            StarVectorStreamStatus::Continue
        );
        assert_eq!(
            push(&mut stream, "></svg>", STEP).unwrap(),
            StarVectorStreamStatus::Stop(StarVectorFinishReason::CompleteRoot)
        );
        let output = stream.output().unwrap();
        assert_eq!(output.svg.as_deref(), Some("<svg></svg>"));
        assert_eq!(output.generated_tokens, 1);
        assert_eq!(output.generated_bytes, "<svg></svg>".len());

        let too_small = request(1, 3, TEST_LIMIT);
        let mut limited = StarVectorBoundedStream::new(&too_small);
        assert_eq!(
            limited.push_static_prefix("<svg").unwrap(),
            StarVectorStreamStatus::Stop(StarVectorFinishReason::ByteLimit)
        );
        assert_eq!(limited.output().unwrap().svg, None);
    }

    #[test]
    fn final_decoded_suffix_reuses_the_pending_token_and_keeps_bounds() {
        let req = request(1, 32, TEST_LIMIT);
        let mut stream = StarVectorBoundedStream::new(&req);
        assert_eq!(
            stream.push_static_prefix("<svg").unwrap(),
            StarVectorStreamStatus::Continue
        );
        assert_eq!(
            push(&mut stream, "", STEP).unwrap(),
            StarVectorStreamStatus::Continue
        );
        assert_eq!(
            stream.push_decoded_suffix("></svg>", STEP).unwrap(),
            StarVectorStreamStatus::Stop(StarVectorFinishReason::CompleteRoot)
        );
        let output = stream.output().unwrap();
        assert_eq!(output.svg.as_deref(), Some("<svg></svg>"));
        assert_eq!(output.generated_tokens, 1);

        let limited_req = request(1, 8, TEST_LIMIT);
        let mut limited = StarVectorBoundedStream::new(&limited_req);
        limited.push_static_prefix("<svg").unwrap();
        push(&mut limited, "", STEP).unwrap();
        assert_eq!(
            limited.push_decoded_suffix("></svg>", STEP).unwrap(),
            StarVectorStreamStatus::Stop(StarVectorFinishReason::ByteLimit)
        );
        assert_eq!(limited.generated_tokens(), 1);
        assert_eq!(limited.output().unwrap().svg, None);
    }

    #[test]
    fn source_rejects_any_non_whitespace_prefix_and_suffix() {
        let req = request(4, 128, TEST_LIMIT);
        for prefix in [
            "<script/> <svg></svg>",
            "<!-- prefix --><svg></svg>",
            "<?xml-stylesheet href=\"https://bad.example/a.css\"?><svg></svg>",
            "<![CDATA[prefix]]><svg></svg>",
        ] {
            let mut stream = StarVectorBoundedStream::new(&req);
            let result = push(&mut stream, prefix, STEP);
            assert!(result.is_err(), "{prefix}");
        }

        let mut suffix = StarVectorBoundedStream::new(&req);
        let result = push(&mut suffix, "<svg></svg><script/>", STEP);
        assert!(result.is_err());
    }

    #[test]
    fn limits_and_cancellation_are_typed_without_partial_publication() {
        let token_request = request(1, 128, TEST_LIMIT);
        let mut token = StarVectorBoundedStream::new(&token_request);
        let first = push(&mut token, "<svg>", STEP).unwrap();
        assert_eq!(first, StarVectorStreamStatus::Continue);
        let second = push(&mut token, "</svg>", STEP).unwrap();
        assert_eq!(
            second,
            StarVectorStreamStatus::Stop(StarVectorFinishReason::TokenLimit)
        );
        assert_eq!(token.output().unwrap().svg, None);

        let byte_request = request(4, 5, TEST_LIMIT);
        let mut bytes = StarVectorBoundedStream::new(&byte_request);
        let first = push(&mut bytes, "<svg>", STEP).unwrap();
        assert_eq!(first, StarVectorStreamStatus::Continue);
        let second = push(&mut bytes, "</svg>", STEP).unwrap();
        assert_eq!(
            second,
            StarVectorStreamStatus::Stop(StarVectorFinishReason::ByteLimit)
        );
        assert_eq!(bytes.output().unwrap().svg, None);

        let time_request = request(4, 128, TEST_TIMEOUT);
        let mut time = StarVectorBoundedStream::new(&time_request);
        let result = push(&mut time, "<svg>", TEST_TIMEOUT).unwrap();
        assert_status(
            result,
            StarVectorStreamStatus::Stop(StarVectorFinishReason::WallTimeLimit),
        );
        assert_eq!(time.output().unwrap().svg, None);

        let cancelled = request(4, 128, TEST_LIMIT);
        cancelled.text_request.cancel.cancel();
        let mut stream = StarVectorBoundedStream::new(&cancelled);
        let result = push(&mut stream, "<svg></svg>", STEP).unwrap();
        assert_eq!(
            result,
            StarVectorStreamStatus::Stop(StarVectorFinishReason::Cancelled)
        );
        assert_eq!(stream.output().unwrap().svg, None);
    }

    #[test]
    fn eos_requires_a_complete_root() {
        let incomplete_request = request(4, 128, TEST_LIMIT);
        let mut incomplete = StarVectorBoundedStream::new(&incomplete_request);
        push(&mut incomplete, "<svg>", STEP).unwrap();
        assert!(incomplete.finish_eos().is_err());

        let complete_request = request(4, 128, TEST_LIMIT);
        let mut complete = StarVectorBoundedStream::new(&complete_request);
        push(&mut complete, "<svg></svg>", STEP).unwrap();
        assert_eq!(
            complete.finish_eos().unwrap(),
            StarVectorStreamStatus::Stop(StarVectorFinishReason::Eos)
        );
        assert_eq!(
            complete.output().unwrap().finish_reason,
            StarVectorFinishReason::Eos
        );
    }
}
