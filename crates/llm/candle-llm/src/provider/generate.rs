//! [`LlamaProvider`](super::LlamaProvider)'s text-generation contract (sc-27302): the
//! `TextLlm` implementation — request validation and admission, prompt rendering, the decode
//! routes, streaming, tool-call and reasoning channels — and the request report it returns.

use super::*;
use core_llm::StrictTextLlmOutput;

/// How many tokens `auto` decodes plain before it tries a Qwen4 model's MTP head, where steps run as
/// CUDA graphs. At 26,000 tokens of context on an RTX PRO 6000 a plain step takes 12 ms, a sampled
/// one with three drafts 31 ms for about two tokens, and the first steps of a new width 150 ms more:
/// a try that fails costs about 200 ms, an eighth of these tokens' time. A greedy reply, which the
/// head speeds up by a quarter, takes about 400 ms longer than with drafts from its start.
const QWEN4_GRAPHS_PLAIN_START: u32 = 128;

/// How many tokens an `auto` request that runs `proposer` decodes plain first
/// ([`QWEN4_GRAPHS_PLAIN_START`]). `graphs` says whether its steps run as CUDA graphs. Only the MTP
/// head waits: a block draft gains enough to win back its first steps much sooner.
pub(super) fn plain_start(qwen4: bool, graphs: bool, proposer: ProposerKind) -> u32 {
    if qwen4 && graphs && proposer == ProposerKind::Mtp {
        QWEN4_GRAPHS_PLAIN_START
    } else {
        0
    }
}

/// Run a piece of answer-channel text through the tool-call segmenter when active, returning the
/// plain-content runs to stream (tool-call blocks lifted out + parsed into [`ToolCallSegmenter`]).
/// With no segmenter the text passes straight through, so the non-tools path is byte-identical to
/// before. `structural` says whether the token behind the text can be a marker
/// ([`Tokenizer::is_structural`]).
pub(super) fn tool_pieces(
    seg: &mut Option<ToolCallSegmenter>,
    text: &str,
    structural: bool,
) -> Vec<String> {
    match seg {
        Some(ts) => ts.push_token(text, structural),
        None => vec![text.to_string()],
    }
}

/// Emit one answer-channel content `piece` as a [`Channel::Content`] token event with the gap-free
/// `emit_index`, accumulating it into `streamed`. Shared by the streaming loop and the
/// end-of-generation tails; `*emit_index` / `*last_id` advance only when text is actually emitted, so
/// the contract's token index stays gap-free across stripped reasoning markers and lifted-out
/// tool-call blocks.
pub(super) fn emit_content(
    piece: &str,
    id: u32,
    stop: (&mut StopMatcher, &std::cell::Cell<bool>),
    streamed: &mut String,
    emit_index: &mut usize,
    last_id: &mut u32,
    on_event: &mut dyn FnMut(CoreEvent),
) {
    let (stop_matcher, halt) = stop;
    if halt.get() {
        return;
    }
    let chunk = stop_matcher.push(piece);
    if !chunk.emit.is_empty() {
        streamed.push_str(&chunk.emit);
        *last_id = id;
        on_event(CoreEvent::Token {
            id,
            text: chunk.emit,
            index: *emit_index,
            channel: Channel::Content,
        });
        *emit_index += 1;
    }
    if chunk.stop {
        halt.set(true);
    }
}

/// Shared incremental detokenization, reasoning/tool segmentation, and stop-string matcher used by
/// both single-request (`LlamaProvider::generate`) and batched (`LlamaProvider::generate_batch`)
/// generation paths.
pub(super) struct TextPipeline<'a> {
    tokenizer: &'a Tokenizer,
    glimmer: Option<core_llm::glimmer::ReplyStream<'a>>,
    segmenter: Option<ThinkingSegmenter>,
    tool_seg: Option<ToolCallSegmenter>,
    stop_matcher: StopMatcher,
    stop_active: bool,
    acc: Vec<u32>,
    detok: IncrementalDetok,
    thinking_buf: String,
    streamed: String,
    emit_index: usize,
    last_id: u32,
}

impl<'a> TextPipeline<'a> {
    pub(super) fn new(
        tokenizer: &'a Tokenizer,
        segmenter: Option<ThinkingSegmenter>,
        tool_seg: Option<ToolCallSegmenter>,
        stop_matcher: StopMatcher,
    ) -> Self {
        let stop_active = !stop_matcher.is_empty();
        Self {
            tokenizer,
            glimmer: None,
            segmenter,
            tool_seg,
            stop_matcher,
            stop_active,
            acc: Vec::new(),
            detok: IncrementalDetok::new(),
            thinking_buf: String::new(),
            streamed: String::new(),
            emit_index: 0,
            last_id: 0,
        }
    }

    pub(super) fn push(
        &mut self,
        id: u32,
        step: usize,
        halt: &std::cell::Cell<bool>,
        on_event: &mut dyn FnMut(CoreEvent),
    ) {
        if let Some(stream) = &mut self.glimmer {
            halt.set(stream.push(id, on_event));
            return;
        }
        self.acc.push(id);
        let Ok(text) = self.tokenizer.decode(&self.acc, true) else {
            return;
        };
        let Some(delta) = self.detok.push(&text) else {
            return;
        };
        let delta = delta.to_string();
        let structural = self.tokenizer.is_structural(id);
        match self.segmenter.as_mut() {
            Some(seg) => {
                for span in seg.push_token(&delta, structural) {
                    match span.channel {
                        Channel::Commentary => {
                            unreachable!("ThinkingSegmenter only emits reasoning and answer text")
                        }
                        Channel::Thinking => {
                            self.thinking_buf.push_str(&span.text);
                            self.last_id = id;
                            on_event(CoreEvent::Token {
                                id,
                                text: span.text,
                                index: self.emit_index,
                                channel: Channel::Thinking,
                            });
                            self.emit_index += 1;
                        }
                        Channel::Content => {
                            for piece in tool_pieces(&mut self.tool_seg, &span.text, structural) {
                                emit_content(
                                    &piece,
                                    id,
                                    (&mut self.stop_matcher, halt),
                                    &mut self.streamed,
                                    &mut self.emit_index,
                                    &mut self.last_id,
                                    on_event,
                                );
                            }
                        }
                    }
                }
            }
            None if self.tool_seg.is_some() || self.stop_active => {
                for piece in tool_pieces(&mut self.tool_seg, &delta, structural) {
                    emit_content(
                        &piece,
                        id,
                        (&mut self.stop_matcher, halt),
                        &mut self.streamed,
                        &mut self.emit_index,
                        &mut self.last_id,
                        on_event,
                    );
                }
            }
            None => {
                on_event(CoreEvent::Token {
                    id,
                    text: delta,
                    index: step,
                    channel: Channel::Content,
                });
            }
        }
    }

    pub(super) fn finish(
        mut self,
        halt: &std::cell::Cell<bool>,
        emit_stop_tail: bool,
        on_event: &mut dyn FnMut(CoreEvent),
    ) -> (String, String, Option<ToolCallSegmenter>) {
        if let Some(seg) = self.segmenter.as_mut() {
            for span in seg.flush() {
                match span.channel {
                    Channel::Commentary => {
                        unreachable!("ThinkingSegmenter only emits reasoning and answer text")
                    }
                    Channel::Thinking => {
                        self.thinking_buf.push_str(&span.text);
                        on_event(CoreEvent::Token {
                            id: self.last_id,
                            text: span.text,
                            index: self.emit_index,
                            channel: Channel::Thinking,
                        });
                        self.emit_index += 1;
                    }
                    Channel::Content => {
                        for piece in tool_pieces(&mut self.tool_seg, &span.text, true) {
                            emit_content(
                                &piece,
                                self.last_id,
                                (&mut self.stop_matcher, halt),
                                &mut self.streamed,
                                &mut self.emit_index,
                                &mut self.last_id,
                                on_event,
                            );
                        }
                    }
                }
            }
        }
        if let Some(ts) = self.tool_seg.as_mut() {
            for piece in ts.flush() {
                emit_content(
                    &piece,
                    self.last_id,
                    (&mut self.stop_matcher, halt),
                    &mut self.streamed,
                    &mut self.emit_index,
                    &mut self.last_id,
                    on_event,
                );
            }
        }
        if emit_stop_tail && !halt.get() {
            let tail = self.stop_matcher.flush();
            if !tail.is_empty() {
                self.streamed.push_str(&tail);
                on_event(CoreEvent::Token {
                    id: self.last_id,
                    text: tail,
                    index: self.emit_index,
                    channel: Channel::Content,
                });
            }
        }
        (self.streamed, self.thinking_buf, self.tool_seg)
    }
}

/// Whether a request must run through legacy `substitute_gemma4_placeholders`.
/// Canonical `Architecture::Gemma4` uses [`Gemma4ChatTemplate`] (which emits `PromptSegment::control`
/// directly), so only `Gemma4Unified` / Jinja checkpoints replace media blocks on `Message`s.
pub(super) fn uses_gemma4_placeholder_substitution(
    gemma4_loaded: bool,
    arch: Architecture,
    messages: &[Message],
) -> bool {
    gemma4_loaded
        && arch != Architecture::Gemma4
        && (!collect_images(messages).is_empty() || !collect_audio(messages).is_empty())
}

impl LlamaProvider {
    /// What the chat template renders for a request: a Qwen-VL request's image and video blocks
    /// replaced by their placeholder text ([`substitute_vision_placeholders`]), which the
    /// (vision-free) template renders verbatim and the visuals are spliced into after tokenizing.
    /// Qwen4's and canonical Gemma 4's own templates render image and video blocks themselves as
    /// `PromptSegment::control`, because they encode message text apart. Text-only requests are
    /// unchanged.
    pub(super) fn vision_messages<'m>(
        &self,
        messages: &'m [Message],
        videos: &[&VideoRef],
        multimodal: bool,
    ) -> CoreResult<std::borrow::Cow<'m, [Message]>> {
        if self.model.qwen4().is_some() || self.architecture == Architecture::Gemma4 {
            for video in videos {
                video.validate().map_err(CoreError::InvalidRequest)?;
            }
        } else if multimodal {
            let temporal_patch = self
                .vision
                .as_ref()
                .map_or(2, |v| v.processor.temporal_patch_size);
            return Ok(substitute_vision_placeholders(messages, temporal_patch)?.into());
        }
        Ok(messages.into())
    }

    pub(super) fn render_request_with_segments(
        &self,
        req: &TextLlmRequest,
        messages: &[Message],
    ) -> CoreResult<(String, Vec<i32>, bool)> {
        let segments = self.template.render_segments(
            messages,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: req.enable_thinking_kwarg(),
                reasoning_effort: req.reasoning_effort,
                preserve_thinking: req.preserve_thinking,
                tools: &req.tools,
                date_string: None,
            },
        )?;
        let opens_thinking = self.descriptor.capabilities.supports_thinking
            && prompt_opens_thinking_segments(
                &segments,
                self.thinking_markers.0,
                self.thinking_markers.1,
            );
        let prompt_ids: Vec<i32> = self
            .tokenizer
            .encode_segments(&segments)?
            .into_iter()
            .map(|id| id as i32)
            .collect();

        let prompt = segments.into_iter().map(|s| s.text).collect();
        Ok((prompt, prompt_ids, opens_thinking))
    }

    pub(super) fn render_request(
        &self,
        req: &TextLlmRequest,
        messages: &[Message],
    ) -> CoreResult<(String, Vec<i32>)> {
        let (prompt, prompt_ids, _) = self.render_request_with_segments(req, messages)?;
        Ok((prompt, prompt_ids))
    }
}

impl TextLlm for LlamaProvider {
    fn descriptor(&self) -> &TextLlmDescriptor {
        &self.descriptor
    }

    fn clear_prefix_cache(&self) {
        self.clear_prefix_cache();
    }

    fn synchronize_before_release(&self) -> CoreResult<()> {
        // This is the decoder/VLM's OWN device, including an explicitly selected
        // non-blocking CUDA stream; an image generator's stream is not a fence for it.
        sync_device(self.model.device()).map_err(|error| to_core(error.into()))
    }

    fn validate(&self, req: &TextLlmRequest) -> CoreResult<()> {
        if self.stream_observation().is_some() {
            if let Some(tower) = &self.glimmer_vision {
                tower.ensure_unchanged()?;
            }
        }
        if self.descriptor.family == "sensenova_loop" {
            core_llm::sensenova_loop::validate_messages(&req.messages)
                .map_err(CoreError::InvalidRequest)?;
        }
        self.descriptor
            .capabilities
            .validate_request(&self.descriptor.id, req)
    }

    fn load_report(&self) -> Option<core_llm::LoadReport> {
        Some(core_llm::LoadReport {
            draft: self.draft_report.clone(),
            block_draft: self.block_draft_report.clone(),
            adapter: self.adapter_identity.clone(),
            ..self.load_record.report()
        })
    }

    fn glimmer_load(
        &self,
    ) -> Option<(
        &core_llm::adapter::glimmer::Base,
        core_llm::glimmer::source::Mode,
    )> {
        Some((self.glimmer_base()?, self.glimmer_mode()?))
    }

    fn adapter_identity(&self) -> Option<&core_llm::AdapterIdentity> {
        self.adapter_identity.as_ref()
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
        if let Some(policy) = self
            .load_record
            .numeric_policy(format!("{:?}", self.model.device()))
        {
            scope.observe_numeric_policy(policy);
        }
        if let Some(adapter) = &self.adapter_identity {
            scope.observe_adapter_digest(&adapter.adapter_digest);
        }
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
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
    ) -> CoreResult<TextLlmOutput> {
        self.generate_resolving(req, on_event, AutoResolveFlags::default())
            .map(|completed| completed.output)
    }

    fn generate_with_strict_tool_completion(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
    ) -> CoreResult<StrictTextLlmOutput> {
        self.generate_resolving(
            req,
            on_event,
            AutoResolveFlags {
                strict_tool_completion: true,
                ..AutoResolveFlags::default()
            },
        )
    }

    /// Continuous batching across eligible [`CausalLm`] and hybrid [`Qwen35Model`] requests:
    /// - On [`CausalLm`] (`is_continuous_capable()`), plain non-speculative text requests batch
    ///   through [`crate::decode::generate_continuous`].
    /// - On [`Qwen35Model`] (`is_continuous_capable()`), text and multimodal image/video requests
    ///   (with JSON constraints, stop strings, tools, thinking, and `Speculative::Off | Auto`)
    ///   batch through `crate::decode::continuous::generate_continuous_qwen35_slots` up to the
    ///   exact hybrid memory admission ceiling (clamping cleanly down to `B = 1` under tight
    ///   memory without OOM or job refusal).
    ///
    /// Non-batchable requests, explicit proposer requests, and requests clamped to `B = 1` fall
    /// back cleanly to [`TextLlm::generate`].
    fn generate_batch(
        &self,
        reqs: &[TextLlmRequest],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<CoreResult<TextLlmOutput>> {
        let mut results: Vec<Option<CoreResult<TextLlmOutput>>> =
            (0..reqs.len()).map(|_| None).collect();
        let batchable = (0..reqs.len())
            .filter(|&i| self.batchable(&reqs[i]))
            .collect::<Vec<_>>();
        if batchable.len() >= 2 {
            for (i, result) in self.generate_batch_with_meta(reqs, &batchable, on_event) {
                results[i] = Some(result.map(|(out, _)| out));
            }
        }
        results
            .into_iter()
            .enumerate()
            .map(|(i, result)| {
                result.unwrap_or_else(|| self.generate(&reqs[i], &mut |event| on_event(i, event)))
            })
            .collect()
    }

    fn generate_batch_with_execution_report(
        &self,
        reqs: &[TextLlmRequest],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<CoreResult<core_llm::CompletedTextLlm>> {
        let mut results: Vec<Option<CoreResult<core_llm::CompletedTextLlm>>> =
            (0..reqs.len()).map(|_| None).collect();
        let batchable = (0..reqs.len())
            .filter(|&i| self.batchable(&reqs[i]))
            .collect::<Vec<_>>();
        if batchable.len() >= 2 {
            let batch_outcomes = core_llm::token_execution::without_observations(|| {
                self.generate_batch_with_meta(reqs, &batchable, on_event)
            });
            for (i, res) in batch_outcomes {
                let completed = res.and_then(|(output, meta)| {
                    if reqs[i].cancel.is_cancelled()
                        || output.finish_reason == Some(CoreFinish::Cancelled)
                    {
                        return Err(CoreError::Canceled);
                    }
                    let scope = core_llm::token_execution::TokenExecutionScope::new();
                    if let Some(policy) = self
                        .load_record
                        .numeric_policy(format!("{:?}", self.model.device()))
                    {
                        scope.observe_numeric_policy(policy);
                    }
                    if let Some(adapter) = &self.adapter_identity {
                        scope.observe_adapter_digest(&adapter.adapter_digest);
                    }
                    core_llm::token_execution::observe_token_seed(
                        reqs[i].sampling,
                        meta.resolved_seed,
                        reqs[i].max_new_tokens as usize,
                        &self.stop_tokens,
                    );
                    core_llm::token_execution::observe_token_prompt_boundary(meta.prompt_len);
                    scope.finish_text(output, self.descriptor())
                });
                results[i] = Some(completed);
            }
        }
        results
            .into_iter()
            .enumerate()
            .map(|(i, result)| {
                result.unwrap_or_else(|| {
                    self.generate_with_execution_report(&reqs[i], &mut |event| on_event(i, event))
                })
            })
            .collect()
    }
}

/// Retry flags for `auto` request admission (SW-7200 / SW-7237): clamp adaptive depth growth
/// headroom before withdrawing a resident block draft or draft model on tight-memory requests.
///
/// On Qwen4 a few more drafts can cost more than the MTP head does: each keeps a recurrent state per
/// linear layer, and beside a short prompt on CUDA copies its experts. So there `auto` tries its
/// proposer at shallower depths before it withdraws it, MTP before prompt lookup, and then runs
/// plain. `mtp_withheld` withdraws the head for an explicit `mtp` request too. Before any of that,
/// and whatever the request asked for, it runs in `small_pieces`, which cost it least.
#[derive(Clone, Copy, Debug, Default)]
struct AutoResolveFlags {
    strict_tool_completion: bool,
    block_draft_withheld: bool,
    draft_model_withheld: bool,
    mtp_withheld: bool,
    prompt_lookup_withheld: bool,
    small_pieces: bool,
    /// The deepest `auto` may draft, its adaptive growth included.
    depth_limit: Option<u32>,
}

/// The request's [`core_llm::DecodeReport`]: the decode record's report under the load's graph
/// switch, carrying the speculative resolution's and the route's fallback reasons verbatim (epic
/// sc-24432 E2), then the engine's own (a tree request it verified linearly, SW-F328).
pub(super) fn request_report(
    record: &DecodeRecord,
    cuda_graphs_on: bool,
    mut fallbacks: Vec<String>,
) -> core_llm::DecodeReport {
    let mut report = record.report(cuda_graphs_on);
    // The engine's own (a tree its model or cache could not run, SW-F328) follow the request's.
    fallbacks.append(&mut report.fallbacks);
    core_llm::DecodeReport {
        fallbacks,
        ..report
    }
}

pub(super) fn validate_context_window(
    cap: usize,
    prompt_tokens: usize,
    max_new_tokens: u32,
) -> CoreResult<()> {
    if cap == 0 {
        return Ok(());
    }
    let total = prompt_tokens
        .checked_add(max_new_tokens as usize)
        .ok_or_else(|| CoreError::InvalidRequest("prompt + generation length overflow".into()))?;
    if total > cap {
        return Err(CoreError::InvalidRequest(format!(
            "expanded prompt ({prompt_tokens} tokens) + requested generation ({max_new_tokens}) exceeds context window {cap}"
        )));
    }
    Ok(())
}

pub(super) fn map_finish(f: FinishReason) -> CoreFinish {
    match f {
        FinishReason::StopToken | FinishReason::Stopped => CoreFinish::Stop,
        FinishReason::MaxTokens => CoreFinish::Length,
        FinishReason::Cancelled => CoreFinish::Cancelled,
    }
}

impl LlamaProvider {
    /// Filter an [`core_llm::AutoSpeculativePlan`] to candidates runnable on this loaded provider.
    fn filter_auto_plan(
        &self,
        mut plan: core_llm::AutoSpeculativePlan,
        flags: AutoResolveFlags,
    ) -> core_llm::AutoSpeculativePlan {
        if flags.mtp_withheld {
            plan.fallbacks.push(core_llm::MTP_NOT_ADMITTED.to_string());
        }
        if flags.prompt_lookup_withheld {
            plan.fallbacks
                .push(core_llm::PROMPT_LOOKUP_NOT_ADMITTED.to_string());
        }
        let plain_only = self.auto_prefers_plain_gemma4_moe_cuda();
        let has_mtp =
            !plain_only && matches!(&self.model, Decoder::Qwen35(_)) && self.mtp.is_some();
        let has_block = !plain_only
            && matches!(&self.model, Decoder::Qwen35(_) | Decoder::Causal(_))
            && self.block_draft.is_some();
        let has_draft = !plain_only
            && (self.draft.is_some()
                || (self.gemma4_assistant.is_some() && self.auto_prefers_gemma4_assistant()));
        let allow_prompt_lookup = !plain_only && !flags.prompt_lookup_withheld;
        plan.candidates.retain(|c| match c.proposer {
            ProposerKind::Mtp => has_mtp && !flags.mtp_withheld,
            ProposerKind::BlockDraft => has_block,
            ProposerKind::DraftModel => has_draft,
            ProposerKind::PromptLookup => allow_prompt_lookup,
            ProposerKind::None => true,
        });
        if !plan
            .candidates
            .iter()
            .any(|c| c.proposer == ProposerKind::None)
        {
            plan.candidates.push(core_llm::AutoCandidate::plain());
        }
        let Some(limit) = flags.depth_limit else {
            return plan;
        };
        let recommended = plan.primary();
        let mut plan = plan.clamped_to(limit);
        let admitted = plan.primary().recommended_depth;
        if admitted < recommended.recommended_depth {
            plan.fallbacks.push(core_llm::auto_depth_not_admitted(
                recommended.proposer,
                recommended.recommended_depth,
                admitted,
            ));
        }
        plan
    }

    /// [`TextLlm::generate`]; `flags` retries `auto` with clamped adaptive depth or without a
    /// resident draft when request memory admission refuses it.
    fn generate_resolving(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
        flags: AutoResolveFlags,
    ) -> CoreResult<StrictTextLlmOutput> {
        let _progress = req.install_progress();
        // Request start: a request that fails or is cancelled (anywhere below, before the record
        // is written on success) must not leave the previous request's record readable.
        *self
            .last_decode
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        self.validate(req)?;
        if req.cancel.is_cancelled() {
            return Err(CoreError::Canceled); // typed pre-inference cancel
        }
        let glimmer_chat = (self.architecture == Architecture::Glimmer)
            .then(|| core_llm::glimmer::Chat::for_request(req))
            .transpose()?;
        let glimmer = glimmer_chat
            .as_ref()
            .map(|chat| chat.encode(req, &self.tokenizer))
            .transpose()?;
        let tool_seg = self.tool_segmenter(req);
        let tool_seg = if glimmer.is_some() {
            // The shared ATEM parser validates the complete turn before releasing calls.
            None
        } else if !flags.strict_tool_completion {
            tool_seg
        } else if req.tools.is_empty() {
            None
        } else {
            let segmenter = tool_seg
                .filter(|_| self.template.supports_strict_tool_completion())
                .ok_or_else(|| {
                    CoreError::Unsupported(
                        "strict tool-call completion requires a tagged tool format".into(),
                    )
                })?;
            Some(segmenter.require_close(self.tokenizer.has_dedicated_markers()))
        };
        #[cfg(test)]
        if let Some(ids) = super::tests::take_scripted_tool_reply() {
            return Ok(super::tests::finish_scripted_tool_reply(
                self, tool_seg, ids, on_event,
            ));
        }
        let _cancel = crate::decode::cancel::cancel_scope(&req.cancel);
        // The load's CUDA-graph policy (sc-24139) governs everything this request does on this
        // thread — admission's workspace pricing, wrapping the step model, the runner's switch —
        // and the report says which switch it ran under.
        let policy = self.request_cuda_graphs();
        let _cuda_graphs_scope = crate::decode::cuda_graphs_scope(Some(policy));
        let cuda_graphs_on = cuda_graphs_enabled();
        let _small_pieces =
            (flags.small_pieces || self.offload_policy.is_sequential()).then(SmallPieces::begin);

        // Multimodal (Qwen-VL + image/video content): replace image/video blocks with the Qwen-VL
        // placeholder text so the (vision-free) chat template renders the vision framing
        // (`<|vision_start|><|image_pad|><|vision_end|>` per image; the per-frame Text–Timestamp-
        // Alignment string per video). The visuals are encoded + spliced after tokenizing. Text-only
        // requests are unchanged.
        let (images, videos): (Vec<&ImageRef>, Vec<&VideoRef>) =
            if self.vision.is_some() || self.gemma4_vision.is_some() {
                (collect_images(&req.messages), collect_videos(&req.messages))
            } else {
                (Vec::new(), Vec::new())
            };
        let qwen_mm = self.vision.is_some() && (!images.is_empty() || !videos.is_empty());
        let gemma4_31b_mm =
            self.gemma4_vision.is_some() && (!images.is_empty() || !videos.is_empty());
        let glimmer_media = glimmer.as_ref().is_some_and(|p| !p.media.is_empty());
        let multimodal = qwen_mm || glimmer_media;
        // Gemma 4 multimodal:
        // - `Gemma4Unified` (12B) uses legacy placeholder substitution (`uses_gemma4_placeholder_substitution`).
        // - `Architecture::Gemma4` (31B / 26B-A4B) keeps `Gemma4ChatTemplate` control tokens and
        //   runs `gemma4_vision` (`prepare_gemma4_31b`).
        let gemma4_unified_mm = uses_gemma4_placeholder_substitution(
            self.gemma4.is_some(),
            self.architecture,
            &req.messages,
        );
        let gemma4_mm_request = gemma4_unified_mm || gemma4_31b_mm;
        let qwen4 = self.model.qwen4().is_some();
        let (substituted, vision_messages);
        let messages: &[Message] = if gemma4_unified_mm {
            substituted = substitute_gemma4_placeholders(&req.messages)?;
            &substituted
        } else {
            vision_messages = self.vision_messages(&req.messages, &videos, qwen_mm)?;
            &vision_messages
        };

        // Render the conversation and tokenize. The template already includes BOS, so encode without
        // auto special tokens. `enable_thinking` flows into the template kwarg so a no-think
        // (Disabled) request injects the model's closed `<think></think>` generation prompt; Auto
        // omits the kwarg (template default).
        let (prompt_ids, opens_thinking) = if let Some(p) = &glimmer {
            (p.ids.iter().map(|&i| i as i32).collect(), false)
        } else {
            let (_, ids, opens) = self.render_request_with_segments(req, messages)?;
            (ids, opens)
        };

        // Price the request before image/video preprocessing or any model forward allocates native
        // tensors. The visual geometry path is pure integer math over request dimensions.
        let mut visual_tokens = 0usize;
        let (admitted_prompt, vision_workspace) = if let Some(p) = &glimmer {
            (prompt_ids.len(), self.glimmer_workspace(p, req)?)
        } else if let Some(vision) = self.vision.as_ref().filter(|_| qwen_mm) {
            let (tokens, encoding) = vision.estimate_workspace(&images, &videos)?;
            visual_tokens = tokens;
            let vision_ws = encoding
                .saturating_add(vision.tower.load_bytes())
                .checked_add(request_media_workspace_bytes(&req.messages)?)
                .ok_or_else(|| CoreError::InvalidRequest("media workspace overflow".into()))?;
            let replaced = prompt_ids
                .iter()
                .filter(|&&id| id == vision.image_token_id || id == vision.video_token_id)
                .count();
            let expanded = prompt_ids
                .len()
                .checked_sub(replaced)
                .and_then(|n| n.checked_add(visual_tokens))
                .ok_or_else(|| {
                    CoreError::InvalidRequest("expanded prompt geometry overflow".into())
                })?;
            (expanded, vision_ws)
        } else if gemma4_31b_mm {
            let (expanded, g4_ws) = self.estimate_gemma4_31b_media_geometry(
                &prompt_ids,
                &req.messages,
                req.image_soft_token_budget,
            )?;
            let vision_ws = g4_ws
                .checked_add(request_media_workspace_bytes(&req.messages)?)
                .ok_or_else(|| CoreError::InvalidRequest("media workspace overflow".into()))?;
            (expanded, vision_ws)
        } else {
            let vision_ws = request_media_workspace_bytes(&req.messages)?;
            (prompt_ids.len(), vision_ws)
        };
        // Pure prompt/visual geometry is known before native preprocessing. Architectural context
        // overflow must win over a transient capacity failure on the current host or CUDA device.
        validate_context_window(
            self.descriptor.capabilities.max_context_tokens,
            admitted_prompt,
            req.max_new_tokens,
        )?;
        // sc-20683: the request's KV cache under the shared compressed-KV policy — always dense
        // here, with the reason MLX's decision for the same request gives (or `ReaderUnavailable`
        // where MLX would compress).
        let kv_cache = self.kv_cache_plan(
            req.kv_compression,
            u64::try_from(admitted_prompt).unwrap_or(u64::MAX),
            req.max_new_tokens,
            1,
            multimodal || gemma4_mm_request,
        );
        // Every portable eager-attention mask variant is query-tiled; CUDA flash attention is
        // bounded more tightly. Use the runtime's exact maximum tile so admission prices the same
        // peak score/mask/weight lifetime the implementation enforces.
        // The backend-neutral speculative resolution (core-llm, sc-24433): `auto` runs MTP where
        // the checkpoint has a head, else prompt lookup; anything the plan cannot deliver is
        // named in the report's `fallbacks` (epic sc-24432 E2), never a silent downgrade.
        // A `draft_model` request reaching past the draft's own context window runs `auto`
        // instead, by name (sc-24436, E2). A request that leaves the option unset runs this
        // device's defaults-table default (E5, sc-24446).
        // Native RL policy trace capture (`SW-7298`) runs target-only token-at-a-time decode so
        // every sampled token and its `processed_logprob` come directly from the exact target
        // post-filter distribution without speculative drafting.
        let requested_spec = req.speculative_or(self.speculative_default);
        let speculative = if req.capture_policy_trace {
            core_llm::Speculative::Off
        } else {
            requested_spec
        };
        // The engine gets the option itself: under `auto` it runs the shared adaptive speculative
        // controller (SW-F357 / SW-7237); an explicit `{proposer, depth}` runs as asked.
        let requested_speculative = speculative;
        let (plan, fallbacks, mut adaptive_plan) = if req.capture_policy_trace {
            let mut fb = Vec::new();
            if requested_spec != core_llm::Speculative::Off {
                fb.push(
                    "policy_trace: speculative decoding disabled to capture exact target \
                     processed log-probabilities"
                        .to_string(),
                );
            }
            (SpeculativePlan::Off, fb, None)
        } else if speculative == core_llm::Speculative::Auto {
            if self.auto_prefers_plain_gemma4_moe_cuda() {
                (SpeculativePlan::Off, Vec::new(), None)
            } else {
                let raw_plan = core_llm::resolve_auto_candidates(
                    &self.descriptor.capabilities,
                    core_llm::AutoCandidateContext {
                        auto_prefers_block_draft: !flags.block_draft_withheld
                            && self.auto_prefers_block_draft(),
                        auto_prefers_draft_model: !flags.draft_model_withheld
                            && self.auto_prefers_draft_model(),
                        block_draft_withheld: flags.block_draft_withheld,
                        draft_model_withheld: flags.draft_model_withheld,
                        draft_context: self.draft_context(),
                        prompt_tokens: admitted_prompt,
                        max_new_tokens: req.max_new_tokens,
                    },
                );
                let filtered = self.filter_auto_plan(raw_plan, flags);
                let primary = filtered.primary();
                let plan = match primary.proposer {
                    ProposerKind::None => SpeculativePlan::Off,
                    ProposerKind::Mtp => SpeculativePlan::Run {
                        proposer: SpeculativeProposer::Mtp,
                        depth: primary.recommended_depth,
                    },
                    ProposerKind::PromptLookup => SpeculativePlan::Run {
                        proposer: SpeculativeProposer::PromptLookup,
                        depth: primary.recommended_depth,
                    },
                    ProposerKind::DraftModel => SpeculativePlan::Run {
                        proposer: SpeculativeProposer::DraftModel,
                        depth: primary.recommended_depth,
                    },
                    ProposerKind::BlockDraft => SpeculativePlan::Run {
                        proposer: SpeculativeProposer::BlockDraft,
                        depth: primary.recommended_depth,
                    },
                };
                let fb = filtered.fallbacks.clone();
                (plan, fb, Some(filtered))
            }
        } else {
            let resolution = core_llm::fit_draft_context(
                core_llm::resolve_speculative_with(
                    speculative,
                    &self.descriptor.capabilities,
                    !flags.block_draft_withheld && self.auto_prefers_block_draft(),
                ),
                &self.descriptor.capabilities,
                self.draft_context(),
                admitted_prompt,
                req.max_new_tokens,
            );
            let left_out = core_llm::native_mtp_left_out(
                speculative,
                &self.descriptor.capabilities,
                &self.load_record.fallbacks,
            );
            let fb: Vec<String> = flags
                .block_draft_withheld
                .then(|| core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED.to_string())
                .into_iter()
                .chain(left_out.or(resolution.fallback))
                .collect();
            (resolution.plan, fb, None)
        };
        let (plan, mut fallbacks) = match plan {
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::Mtp,
                ..
            } if flags.mtp_withheld => (
                SpeculativePlan::Off,
                [core_llm::MTP_NOT_ADMITTED.to_string()]
                    .into_iter()
                    .chain(fallbacks)
                    .collect(),
            ),
            plan => (plan, fallbacks),
        };
        // Which loop decodes this request (sc-24140): decided once, so admission prices the
        // cache and graphs that loop will actually hold. Policy trace capture always runs on the
        // unified engine's token-at-a-time path so `PolicyTraceSampler` captures exact logprobs
        // even when `DecodePath::Reference` is selected.
        let (mut route, route_fallback) = if req.capture_policy_trace {
            (
                DecodeRoute::Engine {
                    proposer: ProposerKind::None,
                    drafts: 0,
                },
                None,
            )
        } else {
            self.decode_route(plan)
        };
        fallbacks.extend(route_fallback);
        // Bound adaptive depth growth by CUDA graph runner capture ceiling (when enabled) and
        // by admission headroom.
        let graph_depth_cap = if cuda_graphs_on {
            (GraphRunner::<Qwen35Model>::MAX_CAPTURED_TOKENS.saturating_sub(1)) as u32
        } else {
            u32::MAX
        };
        let adaptive_ceiling = if let Some(ref ap) = adaptive_plan {
            if route.drafts() == 0 {
                0
            } else {
                ap.max_depth().min(graph_depth_cap).max(route.drafts())
            }
        } else {
            route.drafts()
        };
        let adaptive_ceiling = if glimmer.is_some() {
            let (fitted, limit) = glimmer::fit_decode_route(
                route,
                adaptive_ceiling,
                admitted_prompt,
                req.max_new_tokens,
            );
            if limit < adaptive_ceiling {
                fallbacks.push(format!(
                    "Glimmer context limits speculative decoding to {limit} drafts"
                ));
                if limit == 0 {
                    adaptive_plan = None;
                }
            }
            route = fitted;
            limit
        } else {
            adaptive_ceiling
        };
        let admission_route = match route {
            DecodeRoute::Engine { proposer, drafts } if drafts > 0 => DecodeRoute::Engine {
                proposer,
                drafts: adaptive_ceiling,
            },
            other => other,
        };
        // Tree verification (feature SW-F328): the request's explicit opt-in, on the route that
        // will actually run (a proposer on the engine), at the advertised row bound — else
        // linear, by name. An image or video request verifies its tree too (SW-7209): the
        // candidates are text tokens after the prompt, at the anchor's M-RoPE text position (the
        // cache's `rope_delta`, all three axes equal) plus their depth, so the ancestor mask and
        // the per-row recurrence are the text path's. A decoder that cannot keep a tree branch
        // (Gemma 4's sliding-window layers) advertises no tree, which the resolution names.
        // Admission prices the tree's rows, mask and per-row states.
        let tree = core_llm::resolve_tree_verify(
            req.speculative_verify,
            match route {
                DecodeRoute::Engine { proposer, drafts }
                    if proposer != ProposerKind::None && drafts > 0 =>
                {
                    plan
                }
                _ => SpeculativePlan::Off,
            },
            &self.descriptor.capabilities,
        );
        fallbacks.extend(tree.fallback);
        let tree_rows = tree.max_rows as usize;
        let required = self
            .request_bytes(
                admission_route,
                admitted_prompt,
                req.max_new_tokens,
                vision_workspace,
            )
            .and_then(|bytes| {
                let mut total = bytes.checked_add(tree_request_bytes(
                    &self.model,
                    admission_route.proposer(),
                    admission_route.drafts(),
                    tree_rows,
                    admitted_prompt,
                    req.max_new_tokens,
                    self.tree_tap_width(admission_route.proposer()),
                )?)?;
                if cuda_graphs_on && tree_rows > 0 && admission_route.proposer().builds_trees() {
                    if let Decoder::Qwen35(qwen35) = &self.model {
                        let reach = u64::try_from(admitted_prompt)
                            .ok()?
                            .checked_add(u64::from(req.max_new_tokens))?
                            .checked_add(u64::from(admission_route.drafts()))?;
                        let geometry = self
                            .model
                            .step_memory_geometry(admission_route.drafts() as usize);
                        let tap_w = self.tree_tap_width(admission_route.proposer());
                        let hidden_row = if tap_w > 0 {
                            tap_w
                        } else {
                            geometry.hidden_size
                        };
                        let tree_graphs = crate::decode::graph_workspace_tree_admission_bytes(
                            &geometry, reach, hidden_row, tree_rows,
                        )?;
                        let replay_already = u64::try_from(
                            qwen35.tree_replay_bytes(1 + tree_rows) / qwen35.tp_size(),
                        )
                        .ok()?;
                        let workspace_full =
                            u64::try_from(qwen35.per_rank_tree_graph_workspace_estimate_bytes(
                                usize::try_from(reach).ok()?,
                            ))
                            .ok()?;
                        let workspace_delta = workspace_full.saturating_sub(replay_already);
                        total = total
                            .checked_add(tree_graphs)?
                            .checked_add(workspace_delta)?;
                    }
                }
                Some(total)
            })
            .ok_or_else(|| CoreError::InvalidRequest("request memory estimate overflow".into()))?;
        // The cross-turn prefix cache (sc-24437 / SW-F356 / SW-7357) serves text routes and the
        // pure-text pre-vision prefix strictly before the first `<|vision_start|>` / visual token
        // on Qwen-VL multimodal prompts. Image-at-index-0, Gemma 4 multimodal, and the Reference
        // loop bypass it and say so.
        let raw_pre_vision_len = if glimmer_media {
            glimmer::pre_vision_len(&prompt_ids)
        } else if multimodal && !gemma4_mm_request && route != DecodeRoute::Reference {
            self.vision.as_ref().map_or(0, |v| {
                let split = core_llm::pre_vision_split_point(
                    &prompt_ids,
                    v.vision_start_token_id,
                    v.image_token_id,
                    v.video_token_id,
                );
                if split > 0 && split < prompt_ids.len() {
                    split
                } else {
                    0
                }
            })
        } else {
            0
        };
        let mm_prefix_candidate = multimodal && !gemma4_mm_request && raw_pre_vision_len > 0;
        let checkpoint_policy = req.prefix_checkpoints_or(self.prefix_checkpoints_default);
        let mut checkpoint_fallbacks: Vec<String> = Vec::new();
        let prefix_on = self.prefix_cache().budget_bytes() > 0;
        let prefix_route = (!multimodal || mm_prefix_candidate)
            && !gemma4_mm_request
            && route != DecodeRoute::Reference;
        let (mut prefix_path, mut prefix_reason) = match prefix_path_for(
            prefix_on,
            multimodal && raw_pre_vision_len == 0,
            gemma4_mm_request,
        ) {
            ("miss", _) if !prefix_route => (
                "bypassed",
                Some("the reference decode loop is the parity oracle and always prefills cold"),
            ),
            shared => shared,
        };
        if let Some(reason) = prefix_reason {
            checkpoint_fallbacks.push(reason.to_string());
        }
        let prefix_mtp = matches!(
            route,
            DecodeRoute::Engine {
                proposer: ProposerKind::Mtp,
                ..
            }
        );
        let use_block_draft = matches!(
            route,
            DecodeRoute::Engine {
                proposer: ProposerKind::BlockDraft,
                ..
            }
        ) && self.block_draft.is_some();
        let glimmer_draft = self
            .block_draft
            .as_ref()
            .filter(|_| use_block_draft && glimmer.is_some())
            .map(|b| b.model.identity());
        let prefix_store = prefix_on && prefix_route;
        let lookup_prompt: &[i32] = if mm_prefix_candidate {
            core_llm::pre_vision_lookup_key(&prompt_ids, raw_pre_vision_len).unwrap_or(&prompt_ids)
        } else {
            &prompt_ids
        };
        let prefix_key: &[i32] = if mm_prefix_candidate {
            &prompt_ids[..raw_pre_vision_len]
        } else {
            &prompt_ids
        };
        let effective_prompt_len = if mm_prefix_candidate {
            raw_pre_vision_len + 1
        } else {
            prompt_ids.len()
        };
        let fixed_order =
            matches!(&self.model, Decoder::Causal(m) if m.decodes_waves_in_fixed_order());
        let boundary_candidates = if prefix_store {
            let (mut cands, mut doc_unaligned) =
                self.resolve_boundary_candidates(messages, req, &prompt_ids, checkpoint_policy);
            if mm_prefix_candidate {
                cands.document = cands.document.filter(|&p| p <= raw_pre_vision_len);
                if checkpoint_policy.document.is_some() && cands.document.is_none() {
                    doc_unaligned = true;
                }
                cands.shared_root = cands.shared_root.filter(|&p| p < raw_pre_vision_len);
                cands.prev_message = cands.prev_message.filter(|&p| p <= raw_pre_vision_len);
                cands.conversation_end = Some(raw_pre_vision_len);
            }
            if doc_unaligned {
                checkpoint_fallbacks.push(PREFIX_DOCUMENT_UNALIGNED.to_string());
            }
            if fixed_order {
                glimmer::tile_boundaries(cands)
            } else {
                cands
            }
        } else {
            BoundaryCandidates::default()
        };
        let adapter_key_owned =
            core_llm::prefix::prefix_adapter_key(self.adapter_identity.as_ref());
        let adapter_key = adapter_key_owned.as_deref();
        #[cfg(test)]
        if glimmer.is_some() {
            crate::glimmer_witness::update(|c| {
                c.prompt.clone_from(&prompt_ids);
                c.prefix_key = lookup_prompt.to_vec();
                c.adapter_key.clone_from(&adapter_key_owned);
            });
        }
        let reuse_mode = match &self.model {
            Decoder::Causal(_) if glimmer.is_some() => PrefixReuse::WholeEntry,
            Decoder::Causal(_) => PrefixReuse::AnyPrefix,
            Decoder::Qwen35(_) => PrefixReuse::WholeEntry,
        };
        let near_tail = if fixed_order {
            glimmer::TILE_NEAR_TAIL
        } else {
            NearTailConfig::default()
        };
        let build_plan = |prefix: &PrefixCache, reused: usize, include_draft: bool| {
            let plan = core_llm::plan_prefix_boundaries_with_exact(
                effective_prompt_len,
                reused,
                reuse_mode,
                checkpoint_policy,
                boundary_candidates,
                near_tail,
                |pos| {
                    pos <= prefix_key.len()
                        && prefix.contains_exact_for_adapter(adapter_key, &prefix_key[..pos])
                },
            );
            let mut items = Vec::with_capacity(plan.captures.len() + 1);
            for &b in &plan.captures {
                let bytes = self
                    .boundary_snapshot_bytes_for(b, prefix_mtp, include_draft)
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("prefix snapshot estimate overflow".into())
                    })?;
                items.push((b, bytes));
            }
            let conv_pos = if mm_prefix_candidate {
                raw_pre_vision_len
            } else {
                prompt_ids.len()
            };
            if reuse_mode == PrefixReuse::AnyPrefix
                && !items
                    .iter()
                    .any(|(b, _)| b.kind == PrefixKind::Conversation || b.position == conv_pos)
                && if mm_prefix_candidate {
                    raw_pre_vision_len > reused
                } else {
                    !prompt_ids.is_empty()
                }
            {
                let conv_bytes = self
                    .prefix_snapshot_bytes(
                        if mm_prefix_candidate {
                            raw_pre_vision_len
                        } else {
                            prompt_ids.len().saturating_add(req.max_new_tokens as usize)
                        },
                        None,
                        false,
                    )
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("prefix snapshot estimate overflow".into())
                    })?;
                items.push((
                    PlannedBoundary {
                        position: conv_pos,
                        kind: PrefixKind::Conversation,
                        protected: false,
                    },
                    conv_bytes,
                ));
            }
            Ok::<_, CoreError>((plan, items))
        };
        let available = request_available_memory_for_devices(&self.model.all_devices())?;
        // An on-demand vision encoder is freed right after visual encoding whenever sequential
        // residency is active (`SW-7429`) or a short request cannot keep it beside the decode.
        let sequential_release = self.offload_policy.is_sequential();
        let without_tower = self
            .vision
            .as_ref()
            .filter(|_| sequential_release || required > available)
            .and_then(|vision| {
                let freed =
                    vision.required_freeing_tower(required, vision_workspace, visual_tokens)?;
                (sequential_release || freed < required).then_some((vision, freed))
            });
        let required = without_tower.map_or(required, |(_, freed)| freed);
        let admit = |available: u64| -> CoreResult<glimmer::Admitted> {
            Ok(if prefix_store {
                let mut prefix = self.prefix_cache();
                let hit =
                    prefix.peek_for_draft(adapter_key, lookup_prompt, prefix_mtp, glimmer_draft);
                let match_idx = hit.map(|(idx, _)| idx);
                let peeked_reused = hit.map_or(0, |(_, len)| len);
                let budget = prefix.budget_bytes();
                let include_draft_initial = if glimmer_draft.is_some() {
                    // Never allocate or offer a partial Glimmer checkpoint.
                    true
                } else if use_block_draft {
                    let (_, probe_items) = build_plan(&prefix, peeked_reused, true)?;
                    !probe_items.iter().any(|&(b, full_bytes)| {
                        full_bytes > budget
                            && self
                                .boundary_snapshot_bytes_for(b, prefix_mtp, false)
                                .is_some_and(|target_only| target_only <= budget)
                    })
                } else {
                    false
                };
                let (mut plan, mut items) =
                    build_plan(&prefix, peeked_reused, include_draft_initial)?;
                // Held prefix-cache entries are reclaimable memory (E7): a request that would not fit
                // evicts them least-recently-used first while pinning the matched hit entry against
                // optional snapshot eviction.
                let adm = prefix.admit_planned_for(
                    required,
                    &items,
                    available,
                    PrefixPlannedContext {
                        prompt: Some(lookup_prompt),
                        adapter_key,
                        keep_match: match_idx,
                        promote_reused: plan.promote_reused,
                        conversation_reuse: Some(reuse_mode),
                        conversation_lasts: boundary_candidates.conversation_lasts,
                    },
                );
                let after_hit =
                    prefix.peek_for_draft(adapter_key, lookup_prompt, prefix_mtp, glimmer_draft);
                let reused_after = after_hit.map_or(0, |(_, len)| len);
                let mut final_adm = if reused_after < peeked_reused {
                    let (new_plan, new_items) =
                        build_plan(&prefix, reused_after, include_draft_initial)?;
                    plan = new_plan;
                    items = new_items;
                    if !adm.admission.snapshot {
                        PlannedAdmission {
                            admission: core_llm::PrefixAdmission {
                                available: adm.admission.available,
                                snapshot: false,
                            },
                            kept: Vec::new(),
                            evicted_entries: adm.evicted_entries,
                            fallback: adm.fallback,
                        }
                    } else {
                        let second = prefix.admit_planned_for(
                            required,
                            &items,
                            adm.admission.available,
                            PrefixPlannedContext {
                                prompt: Some(lookup_prompt),
                                adapter_key,
                                keep_match: after_hit.map(|(idx, _)| idx),
                                promote_reused: plan.promote_reused,
                                conversation_reuse: Some(reuse_mode),
                                conversation_lasts: boundary_candidates.conversation_lasts,
                            },
                        );
                        PlannedAdmission {
                            evicted_entries: adm
                                .evicted_entries
                                .saturating_add(second.evicted_entries),
                            ..second
                        }
                    }
                } else {
                    adm
                };
                if glimmer_draft.is_none()
                    && include_draft_initial
                    && (!final_adm.admission.snapshot || final_adm.kept.len() < items.len())
                {
                    let (to_plan, to_items) = build_plan(&prefix, reused_after, false)?;
                    let target_adm = prefix.admit_planned_for(
                        required,
                        &to_items,
                        final_adm.admission.available,
                        PrefixPlannedContext {
                            prompt: Some(lookup_prompt),
                            adapter_key,
                            keep_match: after_hit.map(|(idx, _)| idx),
                            promote_reused: to_plan.promote_reused,
                            conversation_reuse: Some(reuse_mode),
                            conversation_lasts: boundary_candidates.conversation_lasts,
                        },
                    );
                    if target_adm.admission.snapshot
                        && target_adm.kept.len() >= final_adm.kept.len()
                    {
                        plan = to_plan;
                        items = to_items;
                        final_adm = PlannedAdmission {
                            evicted_entries: final_adm
                                .evicted_entries
                                .saturating_add(target_adm.evicted_entries),
                            ..target_adm
                        };
                    }
                }
                (plan, items, final_adm)
            } else {
                (
                    core_llm::BoundaryPlan::default(),
                    Vec::new(),
                    PlannedAdmission {
                        admission: core_llm::PrefixAdmission {
                            available: self.prefix_cache().reclaim_for(required, available),
                            snapshot: false,
                        },
                        kept: Vec::new(),
                        evicted_entries: 0,
                        fallback: None,
                    },
                )
            })
        };
        let (boundary_plan, planned_with_costs, planned_admission) = if glimmer.is_some() {
            let evicted = || self.prefix_cache().stats().evicted;
            let before = evicted();
            let mut admitted = glimmer::admit_measured(required, available, admit, |short| {
                if !self.model.device().is_cuda() {
                    return Ok(None);
                }
                let mut prefix = self.prefix_cache();
                let held = prefix.release_evicted();
                if let Some(short) = short {
                    let all = prefix.resident_bytes();
                    if all == 0 || held < short {
                        return Ok(None);
                    }
                    prefix.reclaim_for(all, 0);
                    prefix.release_evicted();
                }
                request_available_memory_for_devices(&self.model.all_devices()).map(Some)
            })?;
            admitted.2.evicted_entries = (evicted() - before) as u32;
            admitted
        } else {
            admit(available)?
        };
        let keep_prefix = planned_admission.admission.snapshot;
        let kept_boundaries = planned_admission.kept;
        let checkpoint_evictions = planned_admission.evicted_entries;
        if let Some(fb) = planned_admission.fallback {
            if !planned_with_costs.is_empty() && !keep_prefix {
                prefix_reason = Some(fb);
            }
            if !planned_with_costs.is_empty() {
                checkpoint_fallbacks.push(fb.to_string());
            }
        }
        let snapshot_bytes: u64 = if keep_prefix {
            planned_with_costs
                .iter()
                .filter(|(b, _)| kept_boundaries.contains(b))
                .fold(0u64, |acc, &(_, bytes)| acc.saturating_add(bytes))
        } else {
            0
        };
        let admitted = required.saturating_add(snapshot_bytes);
        if let Err(error) = core_llm::admit_request_memory_with_geometry(
            admitted_prompt,
            req.max_new_tokens,
            self.descriptor.capabilities.max_context_tokens,
            admitted,
            planned_admission.admission.available,
        ) {
            if !flags.small_pieces
                && !self.offload_policy.is_sequential()
                && self.model.supports_small_prefill_chunk()
                && matches!(error, CoreError::RequestResourceExhausted(_))
            {
                drop(_cuda_graphs_scope);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    AutoResolveFlags {
                        small_pieces: true,
                        ..flags
                    },
                );
            }
            // Under `auto`, first clamp adaptive depth growth headroom back to `recommended_depth`
            // so a tight request that previously fit is never refused for adaptive ceiling sizing,
            // and on Qwen4 further down to one draft; then withdraw an un-admitted proposer and
            // re-resolve cleanly.
            let auto_exhausted = requested_speculative == core_llm::Speculative::Auto
                && matches!(error, CoreError::RequestResourceExhausted(_));
            let depth_limit = if adaptive_ceiling > route.drafts() {
                route.drafts()
            } else if qwen4 {
                route.drafts() / 2
            } else {
                0
            };
            if auto_exhausted && depth_limit > 0 {
                drop(_cuda_graphs_scope);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    AutoResolveFlags {
                        depth_limit: Some(depth_limit),
                        ..flags
                    },
                );
            }
            if core_llm::withdraws_auto_block_draft(requested_speculative, route.proposer(), &error)
            {
                drop(_cuda_graphs_scope);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    AutoResolveFlags {
                        block_draft_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            if core_llm::withdraws_auto_draft_model(requested_speculative, route.proposer(), &error)
            {
                drop(_cuda_graphs_scope);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    AutoResolveFlags {
                        draft_model_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            if qwen4 && core_llm::withdraws_mtp(route.proposer(), &error) {
                drop(_cuda_graphs_scope);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    AutoResolveFlags {
                        mtp_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            if (qwen4 || matches!(&self.model, Decoder::Causal(m) if m.config().is_gemma4()))
                && auto_exhausted
                && route.proposer() == ProposerKind::PromptLookup
            {
                drop(_cuda_graphs_scope);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    AutoResolveFlags {
                        prompt_lookup_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            return Err(error);
        }
        #[cfg(test)]
        crate::glimmer_witness::update(|c| {
            c.admitted = Some(admitted);
            let prefix = self.prefix_cache();
            c.earlier = (prefix.resident_bytes(), prefix.release_evicted());
        });
        let mut prefix_hit = 0usize;
        let mut checkpoint_telemetry = CheckpointTelemetry {
            evicted_entries: checkpoint_evictions,
            fallbacks: checkpoint_fallbacks,
            ..CheckpointTelemetry::default()
        };

        sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
        let _pool = glimmer
            .is_some()
            .then(|| glimmer::keep_pool(self.model.device()));
        let generation_started = std::time::Instant::now();
        let request_span = RequestSpan::begin();
        // The reference loop's forwards are measured, not inferred (sc-24129).
        let counted = CountingDecode::new(&self.model);
        let mut extra_forwards = 0u64;

        // Encode + splice the visuals and compute M-RoPE positions (the placeholder-expanded prompt
        // becomes the effective sequence). `None` on the text-only path.
        let mm = if qwen_mm && !gemma4_mm_request {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            Some(self.prepare_multimodal_with(
                &prompt_ids,
                &req.messages,
                without_tower.is_some(),
            )?)
        } else {
            if let Some((vision, _)) = without_tower {
                sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                vision.tower.release();
            }
            None
        };
        let g4 = if gemma4_31b_mm {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            Some(self.prepare_gemma4_31b(
                &prompt_ids,
                &req.messages,
                req.image_soft_token_budget,
            )?)
        } else if gemma4_unified_mm {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            Some(self.prepare_gemma4(&prompt_ids, &req.messages)?)
        } else {
            None
        };
        let prompt_len = mm
            .as_ref()
            .map(|m| m.expanded_ids.len())
            .or_else(|| g4.as_ref().map(|m| m.expanded_ids.len()))
            .unwrap_or(prompt_ids.len());
        validate_context_window(
            self.descriptor.capabilities.max_context_tokens,
            prompt_len,
            req.max_new_tokens,
        )?;
        // A Gemma 4 prompt's soft-token expansion is known only now: a `draft_model` route checks
        // the draft's context window again against the effective prompt (E2). Nothing has been
        // allocated for the route yet; the priced draft is only an over-estimate.
        if let DecodeRoute::Engine {
            proposer: ProposerKind::DraftModel,
            drafts,
        } = route
        {
            let fit = core_llm::fit_draft_context(
                core_llm::SpeculativeResolution {
                    plan: SpeculativePlan::Run {
                        proposer: SpeculativeProposer::DraftModel,
                        depth: drafts,
                    },
                    fallback: None,
                },
                &self.descriptor.capabilities,
                self.draft_context(),
                prompt_len,
                req.max_new_tokens,
            );
            if let Some(why) = fit.fallback {
                let (refit, route_fallback) = self.decode_route(fit.plan);
                route = refit;
                fallbacks.push(why);
                fallbacks.extend(route_fallback);
                if let Some(ap) = adaptive_plan.as_mut() {
                    ap.candidates
                        .retain(|c| c.proposer != ProposerKind::DraftModel);
                }
            }
        }
        let provisioned_drafts = if route.drafts() == 0 {
            0
        } else {
            (adaptive_ceiling as usize).max(route.drafts() as usize)
        };
        if let Some(ap) = adaptive_plan.as_mut() {
            *ap = ap.clone().clamped_to(provisioned_drafts as u32);
        }
        let plain_reason = (route.proposer() == ProposerKind::None)
            .then(|| fallbacks.first().cloned())
            .flatten();
        let adaptive_cfg = AdaptiveEngineConfig {
            adaptive_plan: adaptive_plan.clone(),
            provisioned_max_depth: Some(provisioned_drafts),
            plain_reason: plain_reason.clone(),
            plain_start: plain_start(
                self.model.qwen4().is_some(),
                crate::decode::graph::stream_capture_refusal(self.model.device()).is_none(),
                route.proposer(),
            ),
        };

        let config = GenerationConfig {
            max_new_tokens: req.max_new_tokens as usize,
            sampling: SamplingParams::from(&req.sampling),
            seed: req.seed,
            stop_tokens: self.stop_tokens.clone(),
        };
        // Structured-output constraint: build a JSON mask over the cached decode table.
        let table = req
            .constraint
            .as_ref()
            .filter(|_| glimmer.is_some())
            .map(|_| self.constraint_table());
        let mut glimmer_stream = glimmer
            .as_ref()
            .map(|_| core_llm::glimmer::ReplyStream::new(&self.tokenizer, req, table))
            .transpose()?;
        let mut glimmer_mask = table.map(|t| core_llm::glimmer::Mask::new(&self.tokenizer, req, t));
        let mut json_mask = req
            .constraint
            .as_ref()
            .filter(|_| glimmer.is_none())
            .map(|constraint| self.json_mask_for_request(constraint, req, opens_thinking));

        let stop_matcher = StopMatcher::new(req.stop.iter().cloned());
        let stop_active = !stop_matcher.is_empty();
        let halt = std::cell::Cell::new(false);

        // A reasoning segmenter when the model advertises a thinking mode: it splits the decoded
        // stream into reasoning vs answer (markers stripped) across the Thinking / Content channels.
        // `None` otherwise, so a non-thinking provider stays on the original single-channel path
        // (byte-identical streaming).
        let thinking_active = self.descriptor.capabilities.supports_thinking;
        let mut segmenter = self.thinking_segmenter(opens_thinking);
        let _ = &mut segmenter;
        // A tool-call segmenter when the request offers tools and the model's template renders them:
        // it lifts `<tool_call>` blocks out of the answer channel (markup excluded from the streamed
        // text) and parses them into structured calls (story 7636). `None` otherwise, so a no-tools
        // request flows straight through `tool_pieces` unchanged.
        let tools_active = tool_seg.is_some();

        // Drive the internal loop; translate token-id events to contract text-delta events via
        // incremental detokenization (re-decode the running sequence, emit the new suffix). The
        // `IncrementalDetok` guard holds back lossy U+FFFD placeholders so a multi-byte character
        // split across BPE tokens streams intact (and never panics a mid-char slice) — sc-12452.
        // The segmenter (when active) splits each delta into reasoning vs answer.
        let tokenizer = &self.tokenizer;
        let mut pipeline = TextPipeline::new(tokenizer, segmenter, tool_seg, stop_matcher);
        let mut policy_sampler = req
            .capture_policy_trace
            .then(|| crate::decode::PolicyTraceSampler::from_config(&config));
        let mut mtp_stats = None;
        let mut engine_record: Option<DecodeRecord> = None;
        // The block draft a `block_draft` run proposed with (SW-F360 E8), named in the report.
        let mut decode_draft: Option<core_llm::DecodeDraft> = None;
        let phase_prefill;
        let phase_decode_started;
        let out = {
            let mut sink = |ev: StreamEvent| {
                if let StreamEvent::Token { id, step } = ev {
                    if let Some(stream) = glimmer_stream.as_mut() {
                        halt.set(stream.push(id as u32, on_event));
                    } else {
                        pipeline.push(id as u32, step, &halt, on_event);
                    }
                }
            };
            let should_stop = || halt.get();
            let should_stop_opt =
                (stop_active || glimmer.is_some()).then_some(&should_stop as &dyn Fn() -> bool);
            if let (
                DecodeRoute::Engine {
                    proposer: route_proposer,
                    drafts,
                },
                Decoder::Qwen35(target),
            ) = (route, &self.model)
            {
                // The Qwen3.5 family through the unified engine over the step seam (sc-24130,
                // sc-24140, sc-24433): the plan's proposer — the MTP head or prompt lookup — or no
                // proposer, the token-at-a-time loop on the same static KV cache, checkpoint ring
                // and CUDA-graph runner, for a request whose speculation is off. The reference
                // `Decode` loop stays selectable (`set_decode_path`) as the oracle.
                let drafts = drafts as usize;
                // The tree rows the cache holds past the linear overshoot: only a tree-building
                // proposer's (SW-F328, E6), as admission priced them.
                let tree_workspace = core_llm::tree_workspace_rows(route_proposer, tree_rows);
                let mut mtp_proposer = match route_proposer {
                    ProposerKind::Mtp => {
                        Some(MtpProposer::new(self.mtp.as_ref().ok_or_else(|| {
                            CoreError::Load("MTP was advertised without a loaded predictor".into())
                        })?))
                    }
                    _ => None,
                };
                // The MTP head pairs the target's hidden rows with its drafts; prompt lookup, a
                // draft model and the plain loop do not need them.
                let speculative = mtp_proposer.is_some();
                let mut ngram_proposer = NgramProposer::default();
                let mut no_proposer = NoProposer;
                // A resident draft model (sc-24436) over the effective prompt: its cache spans the
                // expanded prompt plus the budget.
                let mut draft_proposer = match route_proposer {
                    ProposerKind::DraftModel => Some(self.draft_proposer(
                        prompt_len.saturating_add(config.max_new_tokens),
                        provisioned_drafts,
                    )?),
                    _ => None,
                };
                // The resident block draft (SW-F360) over the target tapped at its layers: the
                // engine's steps, prefill and rollback are the tapped target's.
                let block = match route_proposer {
                    ProposerKind::BlockDraft => {
                        Some(self.block_draft.as_ref().ok_or_else(|| {
                            CoreError::Load(
                                "`block_draft` was routed without a resident draft".into(),
                            )
                        })?)
                    }
                    _ => None,
                };
                let tapped = block.map(|b| TappedQwen35::for_draft(target, &b.model));
                let mut block_proposer = block.map(|b| {
                    BlockDraftProposer::new(&b.model, target)
                        .with_shadow_head(b.shadow_head.as_ref())
                });
                // A block draft over an image or video prompt (SW-7198) reads the target's own
                // tapped rows at the visual positions, prefilled below.
                let constraint = json_mask
                    .as_mut()
                    .map(|m| m as &mut dyn RewindableConstraintMask);
                // The CUDA-graph runner (sc-24134) wraps the target when the switch is on: it
                // replays captured decode / verify steps where it can and falls back eager with
                // a named reason otherwise (`decode_record.cuda_graphs`); the engine is the
                // same either way. A block draft's verify steps are ordinary linear verify steps
                // of the tapped target, captured and replayed alike.
                let graphs = GraphRunner::new(target);
                let tapped_graphs = tapped.as_ref().map(GraphRunner::new);
                let stepper: &dyn StepModel<Cache = Qwen35Cache> =
                    match (&tapped, &tapped_graphs, cuda_graphs_enabled()) {
                        (Some(_), Some(runner), true) => runner,
                        (Some(tapped), _, false) => tapped,
                        (_, _, true) => &graphs,
                        _ => target,
                    };
                let run = match &mm {
                    Some(m) => {
                        // Multimodal (Qwen-VL): reuse or prefill+capture any pure-text prefix
                        // strictly before the first `<|vision_start|>` / visual token (when
                        // M-RoPE positions and `visual_pos_mask` confirm standard 1-D text on
                        // `0..pre_vision_len`), then prefill the visual+suffix slice
                        // `[cursor..expanded_ids.len()]`.
                        let capacity = m.expanded_ids.len().saturating_add(config.max_new_tokens);
                        let mut cache = target
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let (t, h, w, delta) = &m.positions;
                        let mrope_ok = mm_prefix_candidate
                            && core_llm::valid_pre_vision_mrope_prefix(
                                raw_pre_vision_len,
                                &m.expanded_ids,
                                t,
                                h,
                                w,
                                &m.visual_pos_mask,
                            );
                        if multimodal && mm_prefix_candidate && !mrope_ok && prefix_route {
                            prefix_path = "bypassed";
                            prefix_reason = Some(PREFIX_MULTIMODAL_BYPASS);
                            checkpoint_telemetry.push_fallback(PREFIX_MULTIMODAL_BYPASS);
                        }
                        let mm_prefix_route = prefix_route && mrope_ok;
                        let mm_keep_prefix = keep_prefix && mrope_ok;
                        let mm_prefix_key: &[i32] = if mrope_ok {
                            &m.expanded_ids[..raw_pre_vision_len]
                        } else {
                            &[]
                        };
                        let mm_lookup_prompt: &[i32] = if mrope_ok {
                            core_llm::pre_vision_lookup_key(&m.expanded_ids, raw_pre_vision_len)
                                .unwrap_or(&m.expanded_ids)
                        } else {
                            &m.expanded_ids
                        };
                        let Qwen35PreVisionStage {
                            cursor,
                            hidden: stage1_hidden,
                            mtp: stage1_mtp,
                            block_draft: stage1_draft,
                            boundaries: mm_boundaries,
                        } = self
                            .prepare_qwen35_pre_vision_stage(
                                stepper,
                                &mut cache,
                                adapter_key,
                                mm_prefix_key,
                                mm_lookup_prompt,
                                speculative || block.is_some(),
                                speculative,
                                block.map(|b| b.model.identity()),
                                mm_prefix_route,
                                mm_keep_prefix,
                                &kept_boundaries,
                                &req.cancel,
                                &mut prefix_hit,
                                &mut prefix_path,
                                &mut checkpoint_telemetry,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let mut mm_captured_mtp: Vec<crate::decode::MtpBoundary> = Vec::new();
                        if let Some(head) = mtp_proposer.take() {
                            if let Some(h1) = stage1_hidden.as_ref() {
                                let cap_lens: Vec<usize> =
                                    mm_boundaries.iter().map(Boundary::len).collect();
                                let mut head =
                                    head.resume_from(stage1_mtp).capture_at_many(&cap_lens);
                                let (end_mtp, cap_mtp) = head
                                    .warm_text_and_capture_end(mm_prefix_key, h1)
                                    .map_err(to_core)?;
                                mm_captured_mtp = cap_mtp;
                                mtp_proposer = Some(head.resume_from(Some(end_mtp)));
                            } else {
                                mtp_proposer = Some(head.resume_from(stage1_mtp));
                            }
                        }
                        let mut mm_captured_draft: Vec<BlockDraftPrefixSnapshot> = Vec::new();
                        if let Some(bp) = block_proposer.take() {
                            let resumed_draft = stage1_draft.as_ref().and_then(|snap| {
                                block.and_then(|bd| bd.model.restore_context(snap).ok())
                            });
                            if let Some(h1) = stage1_hidden.as_ref() {
                                let cap_lens: Vec<usize> =
                                    mm_boundaries.iter().map(Boundary::len).collect();
                                let mut bp =
                                    bp.resume_from(resumed_draft).capture_at_many(&cap_lens);
                                let (end_ctx, cap_draft) = bp
                                    .warm_prefix_and_capture_end(mm_prefix_key, h1)
                                    .map_err(to_core)?;
                                mm_captured_draft = cap_draft;
                                block_proposer = Some(bp.resume_from(Some(end_ctx)));
                            } else {
                                block_proposer = Some(bp.resume_from(resumed_draft));
                            }
                        }
                        let (sfx_e, sfx_p, sfx_m) =
                            slice_multimodal_suffix(m, cursor).map_err(to_core)?;
                        cache.set_prompt_ids(&m.expanded_ids[cursor..]);
                        let (logits, hidden) = match &tapped {
                            // The block draft's context reads the tapped rows of the fused
                            // suffix, under M-RoPE positions and DeepStack fusion; its own
                            // positions count the sequence (`rope_delta`).
                            Some(tapped) => target
                                .prefill_tapped_from_embeds_deepstack(
                                    &sfx_e,
                                    sfx_p,
                                    &mut cache,
                                    sfx_m,
                                    &m.deepstack,
                                    &tapped.layers,
                                    tapped.keep,
                                )
                                .map(|(logits, taps)| (logits, Some(taps))),
                            None if speculative => target
                                .prefill_from_embeds_deepstack_with_hidden(
                                    &sfx_e,
                                    sfx_p,
                                    &mut cache,
                                    sfx_m,
                                    &m.deepstack,
                                )
                                .map(|(logits, hidden)| (logits, Some(hidden))),
                            None => target
                                .decode_logits_from_embeds_deepstack(
                                    &sfx_e,
                                    sfx_p,
                                    &mut cache,
                                    sfx_m,
                                    &m.deepstack,
                                )
                                .map(|logits| (logits, None)),
                        }
                        .map_err(to_core)?;
                        cache.set_rope_delta(*delta);
                        if let Some(proposer) = block_proposer.as_mut() {
                            proposer.set_rope_delta(*delta);
                        }
                        if let (Some(proposer), Some(hidden)) = (mtp_proposer.as_mut(), &hidden) {
                            proposer
                                .warm_multimodal(&sfx_e, hidden, sfx_p)
                                .map_err(to_core)?;
                        }
                        sync_device(target.device()).map_err(|e| to_core(e.into()))?;
                        let prefill = generation_started.elapsed();
                        let decode_started = std::time::Instant::now();
                        let proposer: &mut dyn Proposer = match (
                            mtp_proposer.as_mut(),
                            draft_proposer.as_deref_mut(),
                            block_proposer.as_mut(),
                        ) {
                            (Some(mtp), _, _) => mtp,
                            (None, Some(draft), _) => draft,
                            (None, None, Some(block)) => block,
                            (None, None, None) if route_proposer == ProposerKind::PromptLookup => {
                                &mut ngram_proposer
                            }
                            (None, None, None) => &mut no_proposer,
                        };
                        let run = generate_speculative_adaptive_with_sampler(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden,
                                history: &m.expanded_ids,
                                position_delta: *delta,
                                // The MTP head was warmed from the fused rows above; any other
                                // proposer warms here — a draft model over the expanded prompt
                                // ids, a block draft from the tapped rows.
                                warm_proposer: !speculative,
                            },
                            &config,
                            drafts,
                            &req.cancel,
                            &mut sink,
                            constraint,
                            should_stop_opt,
                            None,
                            policy_sampler
                                .as_mut()
                                .map(|s| s as &mut dyn crate::decode::TokenSampler),
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        sync_device(target.device()).map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill;
                        phase_decode_started = decode_started;
                        self.finalize_pre_vision_store(
                            adapter_key,
                            mm_prefix_key,
                            run.output.finish_reason,
                            mm_prefix_route,
                            mm_keep_prefix,
                            mm_boundaries,
                            &mm_captured_mtp,
                            &mm_captured_draft,
                            boundary_plan.promote_reused,
                            &mut checkpoint_telemetry,
                        );
                        run
                    }
                    None => {
                        // Text: prefill on top of the longest prefix the cross-turn cache
                        // restores (sc-24437) — its snapshot at the conversation boundary taken
                        // on the way — then the engine warms the proposer (an MTP head or
                        // block draft resumes from state stored at the restored boundary) and
                        // decodes.
                        sync_device(target.device()).map_err(|e| to_core(e.into()))?;
                        let prefill_started = generation_started;
                        let capacity = prompt_ids.len().saturating_add(config.max_new_tokens);
                        let mut cache = target
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let restore_outcome = if prefix_on && prefix_route {
                            self.prefix_cache()
                                .restore_with_diagnostic_for_adapter_with_draft(
                                    adapter_key,
                                    &mut cache,
                                    &prompt_ids,
                                    speculative,
                                    block.map(|b| b.model.identity()),
                                )
                                .map_err(to_core)?
                        } else {
                            PrefixRestoreOutcome {
                                restored: None,
                                proposer_skipped_longer: false,
                                restore_time: Duration::ZERO,
                            }
                        };
                        let prefilled = prefill_restored_with_plan(
                            stepper,
                            &mut cache,
                            restore_outcome,
                            &prompt_ids,
                            &kept_boundaries,
                            speculative || block.is_some(),
                            &req.cancel,
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        checkpoint_telemetry.restore_time = prefilled.restore_time;
                        checkpoint_telemetry.capture_time = prefilled.capture_time;
                        checkpoint_telemetry.matched_kind =
                            prefilled.matched_kind.map(|k| k.label().to_string());
                        if prefilled.proposer_skipped_longer {
                            checkpoint_telemetry.push_fallback(PREFIX_PROPOSER_INCOMPATIBLE);
                        }
                        // Measured, not looked up: the positions the prefill did not feed.
                        prefix_hit = prompt_ids.len() - prefilled.fed_tokens;
                        if prefix_hit > 0 {
                            prefix_path = "hit";
                        }
                        let capture_lens: Vec<usize> =
                            prefilled.boundaries.iter().map(Boundary::len).collect();
                        let snapshots = prefilled.boundaries;
                        if let Some(head) = mtp_proposer.take() {
                            mtp_proposer = Some(
                                head.resume_from(prefilled.mtp)
                                    .capture_at_many(&capture_lens),
                            );
                        }
                        if let (Some(bd), Some(proposer)) = (block, block_proposer.take()) {
                            let resumed_ctx = prefilled
                                .block_draft
                                .as_ref()
                                .and_then(|snap| bd.model.restore_context(snap).ok());
                            block_proposer = Some(
                                proposer
                                    .resume_from(resumed_ctx)
                                    .capture_at_many(&capture_lens),
                            );
                        }
                        let mut prefill = None;
                        let mut decode_started = None;
                        let mut boundary = || -> crate::error::Result<()> {
                            sync_device(target.device())?;
                            prefill = Some(prefill_started.elapsed());
                            decode_started = Some(std::time::Instant::now());
                            Ok(())
                        };
                        let proposer: &mut dyn Proposer = match (
                            mtp_proposer.as_mut(),
                            draft_proposer.as_deref_mut(),
                            block_proposer.as_mut(),
                        ) {
                            (Some(mtp), _, _) => mtp,
                            (None, Some(draft), _) => draft,
                            (None, None, Some(block)) => block,
                            (None, None, None) if route_proposer == ProposerKind::PromptLookup => {
                                &mut ngram_proposer
                            }
                            (None, None, None) => &mut no_proposer,
                        };
                        let run = generate_speculative_adaptive_with_sampler(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits: prefilled.logits,
                                hidden: prefilled.hidden,
                                history: &prompt_ids,
                                position_delta: 0,
                                warm_proposer: true,
                            },
                            &config,
                            drafts,
                            &req.cancel,
                            &mut sink,
                            constraint,
                            should_stop_opt,
                            Some(&mut boundary),
                            policy_sampler
                                .as_mut()
                                .map(|s| s as &mut dyn crate::decode::TokenSampler),
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        sync_device(target.device()).map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill.unwrap_or_else(|| generation_started.elapsed());
                        phase_decode_started =
                            decode_started.unwrap_or_else(std::time::Instant::now);
                        let captured = mtp_proposer
                            .as_mut()
                            .map_or_else(Vec::new, MtpProposer::take_captured_all);
                        let captured_draft = block_proposer
                            .as_mut()
                            .map_or_else(Vec::new, BlockDraftProposer::take_captured_all);
                        if keep_prefix {
                            if let Err(e) = self.prefix_cache().record_checkpoint_store(
                                &mut checkpoint_telemetry,
                                |prefix| {
                                    prefix.store_checkpoints_for_adapter_with_draft(
                                        adapter_key,
                                        &prompt_ids,
                                        &[],
                                        run.output.finish_reason,
                                        &cache,
                                        &kept_boundaries,
                                        snapshots,
                                        &captured,
                                        &captured_draft,
                                        boundary_plan.promote_reused,
                                    )
                                },
                            ) {
                                let reason = prefix_store_reason(&e);
                                prefix_reason = Some(reason);
                                checkpoint_telemetry.push_fallback(reason);
                            }
                        } else if let Some(pb) = boundary_plan.promote_reused {
                            if prefix_store
                                && run.output.finish_reason != FinishReason::Cancelled
                                && pb.position <= prompt_ids.len()
                            {
                                let _ = self
                                    .prefix_cache()
                                    .promote_protected_counting_evictions_for_adapter(
                                        adapter_key,
                                        &prompt_ids[..pb.position],
                                        pb.kind,
                                        &mut checkpoint_telemetry.evicted_entries,
                                    );
                            }
                        }
                        run
                    }
                };
                if run.record.proposer == ProposerKind::BlockDraft {
                    decode_draft = block.map(|b| b.report.clone());
                }
                if speculative {
                    mtp_stats = Some(MtpStats {
                        proposed_tokens: u32::try_from(run.stats.proposed).unwrap_or(u32::MAX),
                        accepted_tokens: u32::try_from(run.stats.accepted).unwrap_or(u32::MAX),
                        target_forwards: u32::try_from(run.stats.forwards).unwrap_or(u32::MAX),
                    });
                }
                engine_record = Some(run.record);
                run.output
            } else if let (
                DecodeRoute::Engine {
                    proposer: route_proposer,
                    drafts,
                },
                Decoder::Causal(model),
            ) = (route, &self.model)
            {
                // The llama family (text, the Qwen3-VL DeepStack / M-RoPE prefill and the Gemma 4
                // soft-token splice) through the unified engine over the step seam, on the static
                // KV cache (sc-24138, sc-24446): the plan's proposer — prompt lookup (sc-24433) or
                // a draft model (sc-24436) — else no proposer. The family has no MTP head;
                // admission above priced the static preallocation (the widest layer's geometry
                // plus the verify overshoot, E6) and, with the runner on, its graph workspace
                // (sc-24140). The reference `Decode` loop stays selectable (`set_decode_path`) as
                // the oracle.
                if route_proposer == ProposerKind::Mtp {
                    return Err(CoreError::Load(
                        "MTP was advertised for a non-Qwen target decoder".into(),
                    ));
                }
                let drafts = drafts as usize;
                // The tree rows the cache holds past the linear overshoot: only a tree-building
                // proposer's (SW-F328, E6), as admission priced them.
                let tree_workspace = core_llm::tree_workspace_rows(route_proposer, tree_rows);
                let mut ngram_proposer = NgramProposer::default();
                let mut no_proposer = NoProposer;
                // A resident draft model (sc-24436): its cache spans the effective prompt (the
                // Gemma 4 soft-token expansion included) plus the budget.
                let mut draft_proposer = match route_proposer {
                    ProposerKind::DraftModel => Some(self.draft_proposer(
                        prompt_len.saturating_add(config.max_new_tokens),
                        provisioned_drafts,
                    )?),
                    _ => None,
                };
                let block = match route_proposer {
                    ProposerKind::BlockDraft => {
                        Some(self.block_draft.as_ref().ok_or_else(|| {
                            CoreError::Load(
                                "`block_draft` was routed without a resident draft".into(),
                            )
                        })?)
                    }
                    _ => None,
                };
                let tapped = block.map(|b| TappedCausalLm::for_draft(model, &b.model));
                let mut block_proposer = block.map(|b| {
                    BlockDraftProposer::for_causal(&b.model, model)
                        .with_shadow_head(b.shadow_head.as_ref())
                });
                let constraint = glimmer_mask
                    .as_mut()
                    .map(|m| m as &mut dyn RewindableConstraintMask)
                    .or_else(|| {
                        json_mask
                            .as_mut()
                            .map(|m| m as &mut dyn RewindableConstraintMask)
                    });
                // The CUDA-graph runner (sc-24134) wraps the model when the switch is on, as on
                // the MTP path. With device positions staged (sc-24441, the CUDA default) a dense
                // llama-family step is capturable and the runner replays it; a decoder on host
                // positions (`positions_host_scalar`), a MoE bank that cannot capture, or a device
                // or build the runner refuses runs every step eager, and the record names why.
                let graphs = GraphRunner::new(model);
                let tapped_graphs = tapped.as_ref().map(GraphRunner::new);
                let stepper: &dyn StepModel<Cache = StepKvCache> =
                    match (&tapped, &tapped_graphs, cuda_graphs_enabled()) {
                        (Some(_), Some(runner), true) => runner,
                        (Some(tapped), _, false) => tapped,
                        (_, _, true) => &graphs,
                        _ => model,
                    };
                let run = match (&mm, &g4) {
                    (Some(m), _) => {
                        // Qwen3-VL multimodal (sc-24446 / SW-7357): reuse or store the pure-text
                        // pre-vision prefix strictly before the first `<|vision_start|>` / visual
                        // token (verified M-RoPE sequential invariance and `!visual_pos_mask`),
                        // run the DeepStack / interleaved-M-RoPE prefill over `[reused..]` into the
                        // engine's step cache, shift continuation positions by `mrope_delta`, and
                        // snapshot the pure-text boundaries post-decode (`AnyPrefix`).
                        let capacity = m.expanded_ids.len().saturating_add(config.max_new_tokens);
                        let mut cache = model
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let (t, h, w, delta) = &m.positions;
                        let mrope_ok = mm_prefix_candidate
                            && core_llm::valid_pre_vision_mrope_prefix(
                                raw_pre_vision_len,
                                &m.expanded_ids,
                                t,
                                h,
                                w,
                                &m.visual_pos_mask,
                            );
                        if multimodal && mm_prefix_candidate && !mrope_ok && prefix_route {
                            prefix_path = "bypassed";
                            prefix_reason = Some(PREFIX_MULTIMODAL_BYPASS);
                            checkpoint_telemetry.push_fallback(PREFIX_MULTIMODAL_BYPASS);
                        }
                        let mm_prefix_route = prefix_route && mrope_ok;
                        let mm_keep_prefix = keep_prefix && mrope_ok;
                        let mm_prefix_key: &[i32] = if mrope_ok {
                            &m.expanded_ids[..raw_pre_vision_len]
                        } else {
                            &[]
                        };
                        let mm_lookup_prompt: &[i32] = if mrope_ok {
                            core_llm::pre_vision_lookup_key(&m.expanded_ids, raw_pre_vision_len)
                                .unwrap_or(&m.expanded_ids)
                        } else {
                            &m.expanded_ids
                        };
                        if mm_prefix_route {
                            let restore_outcome = self
                                .prefix_cache()
                                .restore_with_diagnostic_for_adapter(
                                    adapter_key,
                                    &mut cache,
                                    mm_lookup_prompt,
                                    false,
                                )
                                .map_err(to_core)?;
                            checkpoint_telemetry.restore_time = restore_outcome.restore_time;
                            if restore_outcome.proposer_skipped_longer {
                                checkpoint_telemetry.push_fallback(PREFIX_PROPOSER_INCOMPATIBLE);
                            }
                            checkpoint_telemetry.matched_kind = restore_outcome
                                .restored
                                .as_ref()
                                .map(|r| r.kind.label().to_string());
                            prefix_hit = restore_outcome.restored.as_ref().map_or(0, |r| r.reused);
                            if prefix_hit > 0 {
                                prefix_path = "hit";
                            }
                        }
                        let (sfx_e, sfx_p, sfx_m) =
                            slice_multimodal_suffix(m, prefix_hit).map_err(to_core)?;
                        let logits = model
                            .step_prefill_mrope_deepstack(
                                &sfx_e,
                                sfx_p,
                                &mut cache,
                                sfx_m,
                                &m.deepstack,
                            )
                            .map_err(to_core)?;
                        cache.set_rope_delta(*delta);
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        let prefill = generation_started.elapsed();
                        let decode_started = std::time::Instant::now();
                        let proposer: &mut dyn Proposer = match draft_proposer.as_deref_mut() {
                            Some(draft) => draft,
                            None if route_proposer == ProposerKind::PromptLookup => {
                                &mut ngram_proposer
                            }
                            None => &mut no_proposer,
                        };
                        let run = generate_speculative_adaptive_with_sampler(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden: None,
                                history: &m.expanded_ids,
                                position_delta: *delta,
                                warm_proposer: true,
                            },
                            &config,
                            drafts,
                            &req.cancel,
                            &mut sink,
                            constraint,
                            should_stop_opt,
                            None,
                            policy_sampler
                                .as_mut()
                                .map(|s| s as &mut dyn crate::decode::TokenSampler),
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill;
                        phase_decode_started = decode_started;
                        if mm_keep_prefix && run.output.finish_reason != FinishReason::Cancelled {
                            let cap_started = std::time::Instant::now();
                            let cache_positions = crate::decode::PrefixSnapshot::positions(&cache);
                            let mut boundaries = Vec::new();
                            let mut store_err: Option<crate::Error> = None;
                            for &pb in &kept_boundaries {
                                if pb.position > 0
                                    && pb.position <= raw_pre_vision_len
                                    && pb.position <= cache_positions
                                {
                                    match crate::decode::PrefixSnapshot::snapshot(
                                        &cache,
                                        pb.position,
                                    ) {
                                        Ok(entry) => boundaries.push(Boundary::new(
                                            pb.position,
                                            entry,
                                            pb.kind,
                                            pb.protected,
                                        )),
                                        Err(e) => {
                                            store_err = Some(e);
                                            break;
                                        }
                                    }
                                }
                            }
                            if let Some(e) = store_err {
                                let reason = prefix_store_reason(&e);
                                prefix_reason = Some(reason);
                                checkpoint_telemetry.push_fallback(reason);
                            } else {
                                if !boundaries.is_empty() {
                                    checkpoint_telemetry.capture_time = cap_started.elapsed();
                                }
                                self.finalize_pre_vision_store(
                                    adapter_key,
                                    mm_prefix_key,
                                    run.output.finish_reason,
                                    mm_prefix_route,
                                    mm_keep_prefix,
                                    boundaries,
                                    &[],
                                    &[],
                                    boundary_plan.promote_reused,
                                    &mut checkpoint_telemetry,
                                );
                            }
                        } else {
                            self.finalize_pre_vision_store(
                                adapter_key,
                                mm_prefix_key,
                                run.output.finish_reason,
                                mm_prefix_route,
                                mm_keep_prefix,
                                Vec::new(),
                                &[],
                                &[],
                                boundary_plan.promote_reused,
                                &mut checkpoint_telemetry,
                            );
                        }
                        run
                    }
                    (None, Some(m)) => {
                        // Gemma 4 multimodal: the spliced embeddings prefill the step cache on
                        // ordinary causal 1-D positions (no M-RoPE, so no position shift), then the
                        // continuation decodes through the engine. The expanded prompt (soft-token
                        // spans included) is only known here, so its static preallocation is
                        // admitted here, before anything is allocated.
                        let capacity = m.expanded_ids.len().saturating_add(config.max_new_tokens);
                        let spliced_route = match route {
                            DecodeRoute::Engine { proposer, drafts } if drafts > 0 => {
                                DecodeRoute::Engine {
                                    proposer,
                                    drafts: u32::try_from(provisioned_drafts).unwrap_or(u32::MAX),
                                }
                            }
                            other => other,
                        };
                        let required = self
                            .spliced_request_bytes(
                                spliced_route,
                                m.expanded_ids.len(),
                                req.max_new_tokens,
                            )
                            .ok_or_else(|| {
                                CoreError::InvalidRequest("request memory estimate overflow".into())
                            })?;
                        let available =
                            request_available_memory_for_devices(&self.model.all_devices())?;
                        core_llm::admit_request_memory_with_geometry(
                            m.expanded_ids.len(),
                            req.max_new_tokens,
                            self.descriptor.capabilities.max_context_tokens,
                            required,
                            self.prefix_cache().reclaim_for(required, available),
                        )?;
                        let mut cache = model
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let sliding_mask = model
                            .gemma4_sliding_mask(
                                &[m.block_ids.as_slice()],
                                &[0],
                                m.expanded_ids.len(),
                            )
                            .map_err(to_core)?;
                        let (logits, prefill_hidden) = if let Some(tapped) = &tapped {
                            let (logits, taps) = model
                                .step_prefill_from_embeds_vision_tapped(
                                    &m.embeds,
                                    &mut cache,
                                    sliding_mask.as_ref(),
                                    &tapped.layers,
                                    tapped.keep,
                                )
                                .map_err(to_core)?;
                            (logits, Some(taps))
                        } else {
                            let wants_hidden = draft_proposer
                                .as_deref()
                                .is_some_and(Proposer::wants_hidden);
                            model
                                .step_prefill_from_embeds_vision_with_hidden(
                                    &m.embeds,
                                    &mut cache,
                                    sliding_mask.as_ref(),
                                    wants_hidden,
                                )
                                .map_err(to_core)?
                        };
                        let proposer: &mut dyn Proposer =
                            match (draft_proposer.as_deref_mut(), block_proposer.as_mut()) {
                                (Some(draft), _) => draft,
                                (None, Some(bd)) => bd,
                                (None, None) if route_proposer == ProposerKind::PromptLookup => {
                                    &mut ngram_proposer
                                }
                                (None, None) => &mut no_proposer,
                            };
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        let prefill = generation_started.elapsed();
                        let decode_started = std::time::Instant::now();
                        let run = generate_speculative_adaptive_with_sampler(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden: prefill_hidden,
                                history: &m.expanded_ids,
                                position_delta: 0,
                                warm_proposer: true,
                            },
                            &config,
                            drafts,
                            &req.cancel,
                            &mut sink,
                            constraint,
                            should_stop_opt,
                            None,
                            policy_sampler
                                .as_mut()
                                .map(|s| s as &mut dyn crate::decode::TokenSampler),
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill;
                        phase_decode_started = decode_started;
                        run
                    }
                    (None, None) => {
                        // Text: prefill on top of the longest prefix the cross-turn cache
                        // restores (sc-24437), decode, then keep a copy of the request's KV.
                        let request_error =
                            |e| self.shortage_error(e, prompt_len, req.max_new_tokens, admitted);
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        let capacity = prompt_ids.len().saturating_add(config.max_new_tokens);
                        let mut cache = model
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| {
                                request_error(self.request_error(e, prompt_len, req.max_new_tokens))
                            })?;
                        let restore_outcome = if prefix_on && prefix_route {
                            let block_draft_id = block.map(|b| b.model.identity());
                            if let Some(draft_id) = block_draft_id {
                                self.prefix_cache()
                                    .restore_with_diagnostic_for_adapter_with_draft(
                                        adapter_key,
                                        &mut cache,
                                        lookup_prompt,
                                        false,
                                        Some(draft_id),
                                    )
                                    .map_err(|e| request_error(to_core(e)))?
                            } else {
                                self.prefix_cache()
                                    .restore_with_diagnostic_for_adapter(
                                        adapter_key,
                                        &mut cache,
                                        lookup_prompt,
                                        false,
                                    )
                                    .map_err(|e| request_error(to_core(e)))?
                            }
                        } else {
                            PrefixRestoreOutcome {
                                restored: None,
                                proposer_skipped_longer: false,
                                restore_time: Duration::ZERO,
                            }
                        };
                        let want_prefill_hidden = block_proposer.is_some()
                            || draft_proposer
                                .as_deref()
                                .is_some_and(Proposer::wants_hidden);
                        let prefilled = if let Some(p) = &glimmer {
                            self.glimmer_prefill(
                                model,
                                &mut cache,
                                restore_outcome,
                                &prompt_ids,
                                p,
                                &kept_boundaries,
                                want_prefill_hidden,
                                block_proposer.as_mut(),
                            )
                            .map_err(request_error)?
                        } else {
                            prefill_restored_with_plan(
                                stepper,
                                &mut cache,
                                restore_outcome,
                                &prompt_ids,
                                &kept_boundaries,
                                want_prefill_hidden,
                                &req.cancel,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?
                        };
                        if let Some(bd) = block_proposer.as_mut().filter(|_| glimmer.is_none()) {
                            let b = block.expect("block_proposer implies block");
                            let resumed = prefilled
                                .block_draft
                                .as_ref()
                                .map(|snap| b.model.restore_context(snap))
                                .transpose()
                                .map_err(to_core)?;
                            let capture_lens: Vec<usize> =
                                kept_boundaries.iter().map(|b| b.position).collect();
                            *bd = BlockDraftProposer::for_causal(&b.model, model)
                                .with_shadow_head(b.shadow_head.as_ref())
                                .resume_from(resumed)
                                .capture_at_many(&capture_lens);
                        }
                        let proposer: &mut dyn Proposer =
                            match (draft_proposer.as_deref_mut(), block_proposer.as_mut()) {
                                (Some(draft), _) => draft,
                                (None, Some(bd)) => bd,
                                (None, None) if route_proposer == ProposerKind::PromptLookup => {
                                    &mut ngram_proposer
                                }
                                (None, None) => &mut no_proposer,
                            };
                        checkpoint_telemetry.restore_time = prefilled.restore_time;
                        checkpoint_telemetry.capture_time = prefilled.capture_time;
                        checkpoint_telemetry.matched_kind =
                            prefilled.matched_kind.map(|k| k.label().to_string());
                        if prefilled.proposer_skipped_longer {
                            checkpoint_telemetry.push_fallback(PREFIX_PROPOSER_INCOMPATIBLE);
                        }
                        // Measured, not looked up: the positions the prefill did not feed.
                        prefix_hit = prompt_ids.len() - prefilled.fed_tokens;
                        if prefix_hit > 0 {
                            prefix_path = "hit";
                        }
                        let mut prefill = None;
                        let mut decode_started = None;
                        let mut boundary = || -> crate::error::Result<()> {
                            sync_device(model.device())?;
                            prefill = Some(generation_started.elapsed());
                            decode_started = Some(std::time::Instant::now());
                            Ok(())
                        };
                        let run = generate_speculative_adaptive_with_sampler(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits: prefilled.logits,
                                hidden: prefilled.hidden,
                                history: &prompt_ids,
                                position_delta: 0,
                                warm_proposer: glimmer_draft.is_none(),
                            },
                            &config,
                            drafts,
                            &req.cancel,
                            &mut sink,
                            constraint,
                            should_stop_opt,
                            Some(&mut boundary),
                            policy_sampler
                                .as_mut()
                                .map(|s| s as &mut dyn crate::decode::TokenSampler),
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| {
                            request_error(self.request_error(e, prompt_len, req.max_new_tokens))
                        })?;
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill.unwrap_or_else(|| generation_started.elapsed());
                        phase_decode_started =
                            decode_started.unwrap_or_else(std::time::Instant::now);
                        if glimmer.is_some() {
                            #[cfg(test)]
                            if let Some(bd) = block_proposer.as_ref() {
                                crate::glimmer_witness::update(|c| {
                                    c.draft_forwards = bd.draft_forwards;
                                    c.settled = bd.context().map(|ctx| {
                                        (cache.offset(), ctx.next_position(), ctx.rows())
                                    });
                                });
                            }
                            let captured = block_proposer
                                .as_mut()
                                .map_or_else(Vec::new, BlockDraftProposer::take_captured_all);
                            self.finalize_pre_vision_store(
                                adapter_key,
                                prefix_key,
                                run.output.finish_reason,
                                prefix_store,
                                keep_prefix,
                                prefilled.boundaries,
                                &[],
                                &captured,
                                boundary_plan.promote_reused,
                                &mut checkpoint_telemetry,
                            );
                        } else if keep_prefix {
                            let mut captured_draft = block_proposer
                                .as_mut()
                                .map_or_else(Vec::new, BlockDraftProposer::take_captured_all);
                            if let Some(bd) = block_proposer.as_ref() {
                                if let Ok(Some(cur)) = bd.snapshot_current() {
                                    if !captured_draft
                                        .iter()
                                        .any(|s| s.next_position() == cur.next_position())
                                    {
                                        captured_draft.push(cur);
                                    }
                                }
                            }
                            if let Err(e) = self.prefix_cache().record_checkpoint_store(
                                &mut checkpoint_telemetry,
                                |prefix| {
                                    prefix.store_checkpoints_for_adapter_with_draft(
                                        adapter_key,
                                        &prompt_ids,
                                        &run.output.tokens,
                                        run.output.finish_reason,
                                        &cache,
                                        &kept_boundaries,
                                        Vec::new(),
                                        &[],
                                        &captured_draft,
                                        boundary_plan.promote_reused,
                                    )
                                },
                            ) {
                                let reason = prefix_store_reason(&e);
                                prefix_reason = Some(reason);
                                checkpoint_telemetry.push_fallback(reason);
                            }
                        } else if let Some(pb) = boundary_plan.promote_reused {
                            if prefix_store
                                && run.output.finish_reason != FinishReason::Cancelled
                                && pb.position <= prompt_ids.len()
                            {
                                let _ = self
                                    .prefix_cache()
                                    .promote_protected_counting_evictions_for_adapter(
                                        adapter_key,
                                        &prompt_ids[..pb.position],
                                        pb.kind,
                                        &mut checkpoint_telemetry.evicted_entries,
                                    );
                            }
                        }
                        run
                    }
                };
                if run.record.proposer == ProposerKind::BlockDraft {
                    decode_draft = block.map(|b| b.report.clone());
                }
                engine_record = Some(run.record);
                run.output
            } else {
                let constraint = json_mask.as_mut().map(|m| m as &mut dyn ConstraintMask);
                match &mm {
                    // Multimodal on the reference loop (the parity oracle, `set_decode_path`):
                    // prefill the spliced embeds with interleaved M-RoPE, then decode the
                    // continuation (text positions shifted by `mrope_delta`) through the shared loop.
                    Some(m) => {
                        let model = self.model.as_vlm();
                        let mut cache = model.make_cache();
                        let (t, h, w, delta) = &m.positions;
                        if let Some(cache) = cache.as_any_mut().downcast_mut::<Qwen35Cache>() {
                            cache.set_prompt_ids(&m.expanded_ids);
                        }
                        let first = model
                            .prefill_with_deepstack(
                                &m.embeds,
                                [t.as_slice(), h.as_slice(), w.as_slice()],
                                &mut *cache,
                                &m.visual_pos_mask,
                                &m.deepstack,
                            )
                            .map_err(to_core)?;
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        let prefill = generation_started.elapsed();
                        let decode_started = std::time::Instant::now();
                        let shifted = Shifted {
                            model,
                            delta: *delta,
                        };
                        let shifted = CountingDecode::new(&shifted);
                        shifted.note_external_forward(); // the DeepStack prefill above
                        let result = generate_from_prefill_with_stop(
                            &shifted,
                            &mut *cache,
                            first,
                            m.expanded_ids.clone(),
                            &config,
                            &req.cancel,
                            &mut sink,
                            constraint,
                            should_stop_opt,
                        )
                        .map_err(to_core)?;
                        extra_forwards = shifted.forwards();
                        sync_device(model.device()).map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill;
                        phase_decode_started = decode_started;
                        result
                    }
                    // Gemma 4 multimodal: prefill the spliced embeds on ordinary causal 1-D positions
                    // (no M-RoPE, so no position shift for the continuation), then decode through the
                    // shared loop against the unwrapped decoder.
                    None => match &g4 {
                        Some(m) => {
                            let model =
                                match &self.model {
                                    Decoder::Causal(c) => c,
                                    Decoder::Qwen35(_) => return Err(CoreError::Load(
                                        "gemma 4: the multimodal path requires the generic causal \
                                 decoder"
                                            .into(),
                                    )),
                                };
                            let mut cache = model.make_cache();
                            let sliding_mask = model
                                .gemma4_sliding_mask(
                                    &[m.block_ids.as_slice()],
                                    &[0],
                                    m.expanded_ids.len(),
                                )
                                .map_err(to_core)?;
                            let first = model
                                .decode_logits_from_embeds_vision_seq(
                                    &m.embeds,
                                    &mut *cache,
                                    0,
                                    sliding_mask.as_ref(),
                                )
                                .map_err(to_core)?;
                            counted.note_external_forward();
                            sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                            let prefill = generation_started.elapsed();
                            let decode_started = std::time::Instant::now();
                            let result = generate_from_prefill_with_stop(
                                &counted,
                                &mut *cache,
                                first,
                                m.expanded_ids.clone(),
                                &config,
                                &req.cancel,
                                &mut sink,
                                constraint,
                                should_stop_opt,
                            )
                            .map_err(to_core)?;
                            sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                            phase_prefill = prefill;
                            phase_decode_started = decode_started;
                            result
                        }
                        None => match &self.model {
                            Decoder::Qwen35(_) => {
                                sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                                let mut cache = self.model.make_cache();
                                let ids =
                                    input_ids(&prompt_ids, self.model.device()).map_err(to_core)?;
                                let first = counted.step(&ids, &mut *cache, 0).map_err(to_core)?;
                                sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                                let prefill = generation_started.elapsed();
                                let decode_started = std::time::Instant::now();
                                let result = generate_from_prefill_with_stop(
                                    &counted,
                                    &mut *cache,
                                    first,
                                    prompt_ids.clone(),
                                    &config,
                                    &req.cancel,
                                    &mut sink,
                                    constraint,
                                    should_stop_opt,
                                )
                                .map_err(to_core)?;
                                sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                                phase_prefill = prefill;
                                phase_decode_started = decode_started;
                                result
                            }
                            Decoder::Causal(_) => {
                                let mut cache = self.model.make_cache();
                                let ids =
                                    input_ids(&prompt_ids, self.model.device()).map_err(to_core)?;
                                let first = counted.step(&ids, &mut *cache, 0).map_err(to_core)?;
                                sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                                let prefill = generation_started.elapsed();
                                let decode_started = std::time::Instant::now();
                                let result = generate_from_prefill_with_stop(
                                    &counted,
                                    &mut *cache,
                                    first,
                                    prompt_ids.clone(),
                                    &config,
                                    &req.cancel,
                                    &mut sink,
                                    constraint,
                                    should_stop_opt,
                                )
                                .map_err(to_core)?;
                                sync_device(self.model.device()).map_err(|e| to_core(e.into()))?;
                                phase_prefill = prefill;
                                phase_decode_started = decode_started;
                                result
                            }
                        },
                    },
                }
            }
        };

        let span_counters = request_span.counters();
        // The engine's record is measured by the engine itself (the cache it ran on, the
        // proposer, the per-verify-step syncs); the request span — which also covers a caller
        // prefill — supplies the host-side counters and every tally. Both records name the
        // proposer that ran: `none` for a request whose speculation is off, including one whose
        // option resolved to no proposer (AC3, sc-24130) — the reference loop never runs one.
        // The engine counts a caller's prefill as its one prefill forward: the prefix cache's
        // boundary snapshot is taken inside it (sc-24446).
        let mut decode_record = match engine_record {
            Some(record) => record.with_request_span(&request_span),
            None => DecodeRecord::plain(
                DecodePath::Reference,
                counted.forwards() + extra_forwards,
                out.tokens.len(),
                span_counters,
            )
            .with_attn_formulation(self.model.attn_formulation())
            .with_proposer(ProposerKind::None)
            .with_adaptive_speculative(if requested_speculative == core_llm::Speculative::Auto {
                core_llm::AdaptiveSpeculativeReport::auto_stayed_plain(
                    plain_reason.unwrap_or_else(|| {
                        "reference decode path does not run speculative proposers".into()
                    }),
                    adaptive_plan.as_ref().map_or_else(
                        || vec![ProposerKind::None],
                        core_llm::AutoSpeculativePlan::kinds,
                    ),
                )
            } else {
                core_llm::AdaptiveSpeculativeReport::explicit(
                    ProposerKind::None,
                    0,
                    plain_reason,
                    None,
                )
            })
            .with_span_tallies(&request_span)
            .with_cuda_graphs(reference_path_graphs(
                request_span.cuda_graphs(),
                cuda_graphs_enabled(),
            )),
        };
        decode_record.prefix_hit_tokens = prefix_hit as u64;
        decode_record.prefix_cache = prefix_path;
        decode_record.prefix_cache_reason = prefix_reason;
        {
            let prefix_store_ref = self.prefix_cache();
            decode_record.prefix_checkpoints = Some(checkpoint_telemetry.into_report(
                checkpoint_policy.label(),
                prefix_hit as u64,
                prompt_len.saturating_sub(prefix_hit) as u64,
                prefix_store_ref.resident_bytes(),
                prefix_store_ref.protected_bytes(),
            ));
        }
        *self
            .last_decode
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(decode_record.clone());

        // End-of-generation tails, in pipeline order.
        let (streamed, thinking_buf, tool_seg) = pipeline.finish(&halt, stop_active, on_event);

        // Result text: the streamed answer when thinking or tools are active (either means the
        // streamed channel is the authoritative answer, with reasoning / tool-call markup removed);
        // otherwise the original decode-all-tokens path (byte-identical to the no-feature case).
        // `streamed` accumulates only `IncrementalDetok`-released deltas, so it carries no
        // transient U+FFFD placeholders; a character truncated by end-of-generation is dropped
        // rather than surfaced as U+FFFD (sc-12452).
        // Reasoning and tool calls, if the model produced any, are reported separately (their markup
        // excluded from `text`).
        let text = if glimmer.is_some() || stop_active || thinking_active || tools_active {
            streamed
        } else {
            let gen_u32: Vec<u32> = out.tokens.iter().map(|&i| i as u32).collect();
            tokenizer.decode(&gen_u32, true)?
        };
        let thinking = (!thinking_buf.is_empty()).then_some(thinking_buf);
        let tool_completion = tool_seg
            .as_ref()
            .map(ToolCallSegmenter::completion)
            .unwrap_or_default();
        let tool_calls = tool_seg.map(|mut ts| ts.take_calls()).unwrap_or_default();
        let finish = if halt.get() {
            core_llm::FinishReason::Stop
        } else {
            map_finish(out.finish_reason)
        };
        let usage = Usage {
            prompt_tokens: prompt_len as u32,
            generated_tokens: out.tokens.len() as u32,
        };
        #[cfg(test)]
        if glimmer.is_some() {
            crate::glimmer_witness::update(|c| c.tokens.clone_from(&out.tokens));
        }
        let parsed = glimmer_stream
            .map(|stream| stream.finish(finish, on_event))
            .transpose()?;
        on_event(CoreEvent::Done {
            finish_reason: finish,
            usage,
        });
        let policy_trace = policy_sampler.map(|sampler| {
            let prompt_token_ids: Vec<u32> = mm
                .as_ref()
                .map(|m| m.expanded_ids.as_slice())
                .or_else(|| g4.as_ref().map(|m| m.expanded_ids.as_slice()))
                .unwrap_or(&prompt_ids)
                .iter()
                .map(|&id| id as u32)
                .collect();
            let (sampled_token_ids, processed_logprobs) = sampler.into_samples();
            let action_mask =
                core_llm::build_action_mask(prompt_token_ids.len(), sampled_token_ids.len());
            let sampling_support = core_llm::SamplingSupport::from_sampling(
                &req.sampling,
                req.constraint
                    .as_ref()
                    .map(core_llm::Constraint::digest_sha256),
            );
            let ctx = req.policy_trace_context.as_ref();
            let policy_identity = self.policy_identity_for_chat(
                glimmer_chat.as_ref(),
                ctx.and_then(|c| c.policy_version.as_deref()),
                ctx.and_then(|c| c.template.as_ref()),
            );
            core_llm::PolicySampleTrace {
                prompt_token_ids,
                sampled_token_ids,
                processed_logprobs,
                sampling_support,
                action_mask,
                policy_identity,
                trace_context: req.policy_trace_context.clone(),
                finish_reason: finish,
            }
        });
        let output = TextLlmOutput {
            timings: Some(GenerationTimings {
                prefill: phase_prefill,
                decode: phase_decode_started.elapsed(),
            }),
            usage,
            mtp: mtp_stats,
            decode: Some(core_llm::DecodeReport {
                draft: decode_draft,
                ..request_report(&decode_record, cuda_graphs_on, fallbacks)
            }),
            finish_reason: Some(finish),
            kv_cache: Some(kv_cache),
            policy_trace,
            ..parsed.unwrap_or_else(|| TextLlmOutput {
                text,
                thinking,
                tool_calls,
                ..TextLlmOutput::default()
            })
        };
        Ok(StrictTextLlmOutput {
            output,
            tool_completion,
        })
    }
}

impl LlamaProvider {
    /// Whether `speculative: auto` resolves directly to plain decoding (`ProposerKind::None`),
    /// skipping both `DraftModel` and `PromptLookup`.
    ///
    /// SW-7416 AT3 CUDA calibration (RTX PRO 6000 Blackwell, `describe` at budget 560): plain
    /// decode beats both `draft_model` and `prompt_lookup` on every Gemma 4 26B-A4B MoE tier:
    /// - `q4` (run `47723324902`): plain `131.0 tok/s`, assistant `81.7` (`0.62x`), auto w/ prompt_lookup `65.7` (`0.50x`)
    /// - `q8` (run `47724515295`): plain `113.5 tok/s`, assistant `92.4` (`0.81x`), auto w/ prompt_lookup `96.0` (`0.85x`)
    /// - `bf16` (run `47725836263`): plain `46.1 tok/s`, auto w/ prompt_lookup `32.7` (`0.71x`)
    ///
    /// Explicit `Speculative::Proposer { .. }` requests still run the requested proposer.
    pub(crate) fn auto_prefers_plain_gemma4_moe_cuda(&self) -> bool {
        if !self.model.device().is_cuda() {
            return false;
        }
        matches!(
            &self.model,
            Decoder::Causal(model)
                if model.config().is_gemma4() && model.config().gemma4_moe().is_some()
        )
    }

    /// Whether `auto` runs this provider's resident Gemma 4 assistant draft ahead of prompt
    /// lookup (`SW-7412`).
    pub(crate) fn auto_prefers_gemma4_assistant(&self) -> bool {
        if self.gemma4_assistant.is_none() {
            return false;
        }
        let Decoder::Causal(model) = &self.model else {
            return false;
        };
        let tier = match self.load_record.target_quantization() {
            core_llm::ResidentQuantization::Dense => {
                if self.model.device().is_cuda() {
                    Some("bf16")
                } else {
                    Some("f32")
                }
            }
            core_llm::ResidentQuantization::Bits(8) => Some("q8"),
            core_llm::ResidentQuantization::Bits(4) => Some("q4"),
            core_llm::ResidentQuantization::Nvfp4 => Some("nvfp4"),
            _ => None,
        };
        crate::models::auto_prefers_gemma4_assistant(
            crate::device::decode_backend(self.model.device()),
            model.config(),
            tier,
        )
    }

    /// Whether `auto` prefers this provider's resident Gemma 4 assistant (`DraftModel`) over a
    /// co-resident block draft on this device at the target's resident tier (SW-7413 AC2).
    pub(crate) fn auto_prefers_draft_model(&self) -> bool {
        if self.gemma4_assistant.is_none()
            || self.model.block_draft_family() != core_llm::BlockDraftFamily::Gemma4
            || !self.auto_prefers_gemma4_assistant()
        {
            return false;
        }
        core_llm::gemma4_31b_preferred_proposer(
            crate::device::decode_backend(self.model.device()),
            self.load_record.target_quantization(),
        ) == SpeculativeProposer::DraftModel
    }

    /// Whether `auto` runs this provider's resident block draft ahead of MTP (SW-7200): the
    /// decision recorded for this device's backend, the target's family and resident tier and the
    /// draft's format.
    pub(crate) fn auto_prefers_block_draft(&self) -> bool {
        self.auto_block_draft_key()
            .is_some_and(|(backend, format, resident)| {
                let family = self.model.block_draft_family();
                core_llm::auto_prefers_block_draft(backend, family, Some(format), resident)
            })
    }

    /// What `auto`'s block-draft decision is looked up by: this device's backend, the resident
    /// draft's format and the target decoder's own resident quantization; `None` with no block
    /// draft.
    pub(crate) fn auto_block_draft_key(
        &self,
    ) -> Option<(
        core_llm::DecodeBackend,
        core_llm::BlockDraftFormat,
        core_llm::ResidentQuantization,
    )> {
        let draft = self.block_draft.as_ref()?;
        Some((
            crate::device::decode_backend(self.model.device()),
            draft.model.config().format,
            self.load_record.target_quantization(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_qwen35_pre_vision_stage<M>(
        &self,
        stepper: &M,
        cache: &mut Qwen35Cache,
        adapter_key: Option<&str>,
        prefix_key: &[i32],
        lookup_prompt: &[i32],
        want_hidden: bool,
        mtp: bool,
        block_draft_id: Option<&BlockDraftIdentity>,
        prefix_route: bool,
        keep_prefix: bool,
        kept_boundaries: &[PlannedBoundary],
        cancel: &crate::decode::CancelFlag,
        prefix_hit: &mut usize,
        prefix_path: &mut &'static str,
        checkpoint_telemetry: &mut CheckpointTelemetry,
    ) -> crate::error::Result<Qwen35PreVisionStage>
    where
        M: StepModel<Cache = Qwen35Cache> + ?Sized,
    {
        let restore_outcome = if prefix_route {
            self.prefix_cache()
                .restore_with_diagnostic_for_adapter_with_draft(
                    adapter_key,
                    cache,
                    lookup_prompt,
                    mtp,
                    block_draft_id,
                )?
        } else {
            PrefixRestoreOutcome {
                restored: None,
                proposer_skipped_longer: false,
                restore_time: Duration::ZERO,
            }
        };
        checkpoint_telemetry.restore_time = restore_outcome.restore_time;
        if restore_outcome.proposer_skipped_longer {
            checkpoint_telemetry.push_fallback(PREFIX_PROPOSER_INCOMPATIBLE);
        }
        checkpoint_telemetry.matched_kind = restore_outcome
            .restored
            .as_ref()
            .map(|r| r.kind.label().to_string());
        let reused = restore_outcome.restored.as_ref().map_or(0, |r| r.reused);
        *prefix_hit = reused;
        if reused > 0 {
            *prefix_path = "hit";
        }
        let pre_vision_len = prefix_key.len();
        if keep_prefix && reused < pre_vision_len && !kept_boundaries.is_empty() {
            let out = prefill_restored_with_plan(
                stepper,
                cache,
                restore_outcome,
                prefix_key,
                kept_boundaries,
                want_hidden,
                cancel,
            )?;
            checkpoint_telemetry.capture_time = out.capture_time;
            let mut boundaries = out.boundaries;
            if let Some(end_b) = kept_boundaries
                .iter()
                .find(|b| b.position == pre_vision_len)
            {
                if let Ok(entry) = crate::decode::PrefixSnapshot::snapshot(cache, end_b.position) {
                    boundaries.push(Boundary::new(
                        end_b.position,
                        entry,
                        end_b.kind,
                        end_b.protected,
                    ));
                }
            }
            Ok(Qwen35PreVisionStage {
                cursor: pre_vision_len,
                hidden: out.hidden,
                mtp: out.mtp,
                block_draft: out.block_draft,
                boundaries,
            })
        } else {
            let (mtp_b, draft_b) = match restore_outcome.restored {
                Some(r) => (r.mtp, r.block_draft),
                None => (None, None),
            };
            Ok(Qwen35PreVisionStage {
                cursor: reused,
                hidden: None,
                mtp: mtp_b,
                block_draft: draft_b,
                boundaries: Vec::new(),
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_pre_vision_store(
        &self,
        adapter_key: Option<&str>,
        prefix_key: &[i32],
        finish_reason: FinishReason,
        prefix_route: bool,
        keep_prefix: bool,
        boundaries: Vec<Boundary>,
        mtp_captured: &[crate::decode::MtpBoundary],
        draft_captured: &[BlockDraftPrefixSnapshot],
        promote_reused: Option<PlannedBoundary>,
        checkpoint_telemetry: &mut CheckpointTelemetry,
    ) {
        if keep_prefix && (!boundaries.is_empty() || finish_reason == FinishReason::Cancelled) {
            let store_out = self
                .prefix_cache()
                .store_boundary_snapshots_for_adapter_with_draft(
                    adapter_key,
                    prefix_key,
                    finish_reason,
                    boundaries,
                    mtp_captured,
                    draft_captured,
                    promote_reused,
                );
            checkpoint_telemetry.record_store(store_out);
        } else if let Some(pb) = promote_reused {
            if prefix_route
                && finish_reason != FinishReason::Cancelled
                && pb.position <= prefix_key.len()
            {
                let _ = self
                    .prefix_cache()
                    .promote_protected_counting_evictions_for_adapter(
                        adapter_key,
                        &prefix_key[..pb.position],
                        pb.kind,
                        &mut checkpoint_telemetry.evicted_entries,
                    );
            }
        }
    }
}

const BATCH_BLOCK_SIZE: usize = 16;

struct Qwen35PreVisionStage {
    cursor: usize,
    hidden: Option<Tensor>,
    mtp: Option<crate::decode::MtpBoundary>,
    block_draft: Option<BlockDraftPrefixSnapshot>,
    boundaries: Vec<Boundary>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BatchExecutionMeta {
    resolved_seed: u64,
    prompt_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Qwen35BatchGeometry {
    pub recurrent_bytes_per_slot: u64,
    pub gdn_scratch_per_slot: u64,
    pub moe: crate::primitives::moe::MoeWorkspace,
    /// What a Qwen4 slot keeps beside its KV and recurrent states: a fixed part, and its index
    /// keys per token of context.
    pub index_bytes_per_slot: u64,
    pub index_bytes_per_token: u64,
    pub full_attn_layers: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub kv_element_bytes: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub vocab_size: u64,
    pub block_size: u64,
    /// The vision encoder, where a slot loads it. It stays loaded beside every slot.
    pub encoder_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Qwen35BatchSlotGeom {
    pub admitted_prompt: usize,
    pub max_new_tokens: u32,
    pub single_prefill_workspace: u64,
}

fn qwen35_slot_total_tokens(slot: Qwen35BatchSlotGeom) -> Option<u64> {
    u64::try_from(slot.admitted_prompt)
        .ok()?
        .checked_add(u64::from(slot.max_new_tokens))
}

fn qwen35_block_bytes(geom: Qwen35BatchGeometry) -> Option<u64> {
    geom.block_size
        .max(1)
        .checked_mul(geom.full_attn_layers)?
        .checked_mul(2)?
        .checked_mul(geom.kv_heads)?
        .checked_mul(geom.head_dim)?
        .checked_mul(geom.kv_element_bytes)
}

pub(crate) fn qwen35_batch_pool_bytes(
    geom: Qwen35BatchGeometry,
    slots: &[Qwen35BatchSlotGeom],
    k: usize,
) -> Option<u64> {
    if k == 0 || k > slots.len() {
        return None;
    }
    let bs = geom.block_size.max(1);
    let mut blocks = slots
        .iter()
        .map(|&s| qwen35_slot_total_tokens(s).map(|t| t.div_ceil(bs)))
        .collect::<Option<Vec<_>>>()?;
    blocks.sort_unstable_by(|a, b| b.cmp(a));
    let live_blocks = blocks
        .into_iter()
        .take(k)
        .try_fold(0u64, |acc, n| acc.checked_add(n))?;
    if live_blocks == 0 || geom.full_attn_layers == 0 {
        return Some(0);
    }
    let min_blocks = crate::primitives::paged_kv_cache::MIN_POOL_BLOCKS as u64;
    let cap_blocks = live_blocks.max(min_blocks).checked_next_power_of_two()?;
    let base = cap_blocks.checked_mul(qwen35_block_bytes(geom)?)?;
    // BlockPool::ensure_capacity allocates a fresh 2x buffer before dropping the 1x buffer.
    if cap_blocks > min_blocks {
        base.checked_add(base / 2)
    } else {
        Some(base)
    }
}

pub(crate) fn qwen35_batch_step_workspace_bytes(
    geom: Qwen35BatchGeometry,
    k: usize,
    top_k_tokens: u64,
) -> Option<u64> {
    let k_u64 = u64::try_from(k.max(1)).ok()?;
    let mlp = k_u64
        .checked_mul(geom.intermediate_size)?
        .checked_mul(3)?
        .checked_mul(geom.kv_element_bytes)?
        .max(geom.moe.for_rows(k));
    let per_token_act = geom
        .hidden_size
        .checked_mul(8)?
        .checked_add(geom.kv_heads.checked_mul(geom.head_dim)?.checked_mul(2)?)?
        .checked_mul(geom.kv_element_bytes)?;
    let logits = k_u64.checked_mul(geom.vocab_size)?.checked_mul(4)?;
    let gdn_scratch = k_u64.checked_mul(geom.gdn_scratch_per_slot)?;
    let gathered_kv = top_k_tokens
        .checked_mul(2)?
        .checked_mul(geom.kv_heads)?
        .checked_mul(geom.head_dim)?
        .checked_mul(geom.kv_element_bytes)?;
    k_u64
        .checked_mul(per_token_act)?
        .checked_add(mlp)?
        .checked_add(logits)?
        .checked_add(gdn_scratch)?
        .checked_add(gathered_kv)
}

pub(crate) fn qwen35_batch_peak_bytes(
    geom: Qwen35BatchGeometry,
    slots: &[Qwen35BatchSlotGeom],
    k: usize,
) -> Option<u64> {
    if k == 0 || k > slots.len() {
        return None;
    }
    let k_u64 = u64::try_from(k).ok()?;
    let recurrent = geom
        .recurrent_bytes_per_slot
        .checked_add(geom.index_bytes_per_slot)?
        .checked_mul(k_u64)?;
    let pool = qwen35_batch_pool_bytes(geom, slots, k)?;
    let mut totals = slots
        .iter()
        .map(|&s| qwen35_slot_total_tokens(s))
        .collect::<Option<Vec<_>>>()?;
    totals.sort_unstable_by(|a, b| b.cmp(a));
    let top_k_tokens = totals
        .into_iter()
        .take(k)
        .try_fold(0u64, |acc, t| acc.checked_add(t))?;
    let max_prefill_ws = slots
        .iter()
        .map(|s| s.single_prefill_workspace)
        .max()
        .unwrap_or(0);
    let step_ws = qwen35_batch_step_workspace_bytes(geom, k, top_k_tokens)?;
    recurrent
        .checked_add(geom.index_bytes_per_token.checked_mul(top_k_tokens)?)?
        .checked_add(pool)?
        .checked_add(geom.encoder_bytes)?
        .checked_add(max_prefill_ws.max(step_ws))
}

/// Choose the highest concurrency `k` in `2..=slots.len()` whose peak memory fits `available`,
/// clamping cleanly down to `1` when only single-request execution fits (zero refusal/OOM).
pub(crate) fn select_qwen35_batch_concurrency(
    geom: Qwen35BatchGeometry,
    slots: &[Qwen35BatchSlotGeom],
    available: u64,
) -> usize {
    for k in (2..=slots.len()).rev() {
        if let Some(peak) = qwen35_batch_peak_bytes(geom, slots, k) {
            if peak <= available {
                return k;
            }
        }
    }
    1
}

/// Speculative-verification memory parameters for continuous `Qwen35` batch admission (SW-7432).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Qwen35BatchSpeculativeConfig {
    /// Tokens verified per slot per batched forward (`1 + max_draft_depth`; `1` = plain).
    pub verify_width: usize,
    /// Per-slot MTP KV cache bytes per sequence token (`0` when MTP is inactive).
    pub mtp_kv_per_token_bytes: u64,
    /// Per-slot block-draft context + step bytes (`0` when block-draft is inactive).
    pub block_draft_bytes_per_slot: u64,
}

impl Qwen35BatchSpeculativeConfig {
    fn is_plain(self) -> bool {
        self.verify_width <= 1
            && self.mtp_kv_per_token_bytes == 0
            && self.block_draft_bytes_per_slot == 0
    }
}

/// Peak memory bound for `k` concurrent `Qwen35` slots running batched speculative verification
/// with `spec.verify_width = 1 + draft_depth` (SW-7432).
///
/// Strictly monotonic in both `k` and `spec.verify_width` (so `B >= 2` + speculative always
/// prices strictly above plain `B >= 2` and above `B = 1`).
pub(crate) fn qwen35_batch_speculative_peak_bytes(
    geom: Qwen35BatchGeometry,
    slots: &[Qwen35BatchSlotGeom],
    k: usize,
    spec: Qwen35BatchSpeculativeConfig,
) -> Option<u64> {
    if spec.is_plain() {
        return qwen35_batch_peak_bytes(geom, slots, k);
    }
    if k == 0 || k > slots.len() {
        return None;
    }
    let k_u64 = u64::try_from(k).ok()?;
    let width = spec.verify_width.max(1);
    let width_u64 = u64::try_from(width).ok()?;
    let draft_tokens = width_u64.saturating_sub(1);

    // Each slot keeps 1 live DeltaNet state + `width` ring checkpoint slots.
    let recurrent_per_slot = geom
        .recurrent_bytes_per_slot
        .checked_mul(width_u64.checked_add(1)?)?
        .checked_add(geom.index_bytes_per_slot)?;
    let recurrent = recurrent_per_slot.checked_mul(k_u64)?;

    let slots_with_overshoot: Vec<Qwen35BatchSlotGeom> = slots
        .iter()
        .map(|&s| {
            let max_new = s
                .max_new_tokens
                .checked_add(u32::try_from(draft_tokens).ok()?)?;
            Some(Qwen35BatchSlotGeom {
                max_new_tokens: max_new,
                ..s
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let pool = qwen35_batch_pool_bytes(geom, &slots_with_overshoot, k)?;

    let mut totals = slots_with_overshoot
        .iter()
        .map(|&s| qwen35_slot_total_tokens(s))
        .collect::<Option<Vec<_>>>()?;
    totals.sort_unstable_by(|a, b| b.cmp(a));
    let top_k_tokens = totals
        .into_iter()
        .take(k)
        .try_fold(0u64, |acc, t| acc.checked_add(t))?;

    // Per-slot proposer state: MTP keeps live KV + `after_cur` snapshot (2x); block-draft keeps
    // its context and step buffers.
    let mtp_total = spec
        .mtp_kv_per_token_bytes
        .checked_mul(top_k_tokens)?
        .checked_mul(2)?;
    let block_draft_total = spec.block_draft_bytes_per_slot.checked_mul(k_u64)?;

    let max_prefill_ws = slots
        .iter()
        .map(|s| s.single_prefill_workspace)
        .max()
        .unwrap_or(0);
    let verify_tokens = k.checked_mul(width)?;
    let step_ws = qwen35_batch_step_workspace_bytes(geom, verify_tokens, top_k_tokens)?;
    recurrent
        .checked_add(geom.index_bytes_per_token.checked_mul(top_k_tokens)?)?
        .checked_add(pool)?
        .checked_add(mtp_total)?
        .checked_add(block_draft_total)?
        .checked_add(geom.encoder_bytes)?
        .checked_add(max_prefill_ws.max(step_ws))
}

/// Select `(max_batch, speculative_enabled)` for a continuous `Qwen35` batch under `available`
/// bytes (`equiv-speed-droppable`, SW-7432):
/// - First tries the highest `k` in `2..=slots.len()` with batched speculation enabled.
/// - If that does not fit and `allow_drop_speculation` is true (`Speculative::Auto`), drops
///   speculation cleanly to plain continuous batching (`select_qwen35_batch_concurrency`).
/// - Otherwise clamps cleanly down to `B = 1` (`(1, false)`).
pub(crate) fn select_qwen35_batch_speculative_plan(
    geom: Qwen35BatchGeometry,
    slots: &[Qwen35BatchSlotGeom],
    available: u64,
    spec: Qwen35BatchSpeculativeConfig,
    allow_drop_speculation: bool,
) -> (usize, bool) {
    if !spec.is_plain() {
        for k in (2..=slots.len()).rev() {
            if let Some(peak) = qwen35_batch_speculative_peak_bytes(geom, slots, k, spec) {
                if peak <= available {
                    return (k, true);
                }
            }
        }
        if !allow_drop_speculation {
            return (1, false);
        }
    }
    let plain_k = select_qwen35_batch_concurrency(geom, slots, available);
    (plain_k, false)
}

fn clone_core_error(error: &CoreError) -> CoreError {
    match error {
        CoreError::Backend(e) => CoreError::Msg(format!("backend error: {e}")),
        CoreError::Load(s) => CoreError::Load(s.clone()),
        CoreError::InvalidRequest(s) => CoreError::InvalidRequest(s.clone()),
        CoreError::RequestResourceExhausted(r) => CoreError::RequestResourceExhausted(*r),
        CoreError::Unsupported(s) => CoreError::Unsupported(s.clone()),
        CoreError::Canceled => CoreError::Canceled,
        CoreError::Io(e) => CoreError::Io(std::io::Error::new(e.kind(), e.to_string())),
        CoreError::FileUnreadable(e) => CoreError::FileUnreadable(e.clone()),
        CoreError::Msg(s) => CoreError::Msg(s.clone()),
    }
}

// Left padding combines maxima from different requests. An incompatible
// lane stays eligible for the provider's single-request fallback.
fn padded_dimensions(trial: &[(usize, u32, bool)], cap: usize) -> Option<(usize, u32)> {
    let prompt = trial.iter().map(|&(p, _, _)| p).max()?;
    let generation = trial.iter().map(|&(_, g, _)| g).max()?;
    validate_context_window(cap, prompt, generation).ok()?;
    Some((prompt, generation))
}

#[cfg(test)]
#[test]
fn glimmer_padded_wave_must_fit_even_if_individual_requests_fit() {
    let max = core_llm::glimmer::MAX_POSITION_EMBEDDINGS;
    let long = (max - 128) as u32;
    let a = (128, long, false);
    let b = (256, 8, true);
    assert_eq!(padded_dimensions(&[a], max), Some((128, long)));
    assert_eq!(padded_dimensions(&[b], max), Some((256, 8)));
    assert_eq!(padded_dimensions(&[a, b], max), None);
    assert_eq!(padded_dimensions(&[b, a], max), None);
    assert_eq!(
        padded_dimensions(&[b, (128, 16, false)], max),
        Some((256, 16))
    );
}

// Preserve the originating backend error for the first uncanceled
// request. Clone any typed refusal for the other active lanes.
fn embedded_lane_errors(
    error: CoreError,
    flags: &[crate::decode::CancelFlag],
) -> impl Iterator<Item = CoreError> + '_ {
    let copy = clone_core_error(&error);
    let mut original = Some(error);
    flags.iter().map(move |flag| {
        if flag.is_cancelled() {
            CoreError::Canceled
        } else {
            original.take().unwrap_or_else(|| clone_core_error(&copy))
        }
    })
}

#[cfg(test)]
#[test]
fn glimmer_batch_preserves_all_and_mixed_lane_cancellation() {
    let flags = [
        crate::decode::CancelFlag::new(),
        crate::decode::CancelFlag::new(),
        crate::decode::CancelFlag::new(),
    ];
    flags[0].cancel();
    let failure = CoreError::Unsupported("source changed".into());
    let mixed = embedded_lane_errors(failure, &flags).collect::<Vec<_>>();
    assert!(matches!(
        mixed.as_slice(),
        [
            CoreError::Canceled,
            CoreError::Unsupported(_),
            CoreError::Unsupported(_)
        ]
    ));
    flags[1].cancel();
    flags[2].cancel();
    assert!(
        embedded_lane_errors(to_core(crate::Error::Canceled), &flags)
            .all(|e| matches!(e, CoreError::Canceled))
    );
}

pub(super) struct PreparedQwen35Slot {
    orig_index: usize,
    opens_thinking: bool,
    prompt_ids: Vec<i32>,
    multimodal: bool,
    pub(super) geom: Qwen35BatchSlotGeom,
    requested_speculative: core_llm::Speculative,
    resolved_plan: SpeculativePlan,
    resolution_fallback: Option<String>,
}

type Qwen35BatchResults = Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)>;

struct BatchOutputSlot {
    orig_index: usize,
    prompt_len: usize,
    multimodal: bool,
    prefill_forwards: u64,
    decode_steps: u64,
    speculative: Option<(crate::SpeculativeStats, u32)>,
    fallbacks: Vec<String>,
}

struct ContinuousReportSpec {
    path: &'static str,
    kv_cache: &'static str,
    constrained: bool,
    prompt_len: usize,
    generated_tokens: usize,
    target_forwards: u64,
    prefill_forwards: u64,
    verify_steps: u64,
    multimodal: bool,
    fused_path: core_llm::PathReport,
    nvfp4_path: core_llm::PathReport,
    proposer: ProposerKind,
    draft_tokens: Option<u32>,
    proposed_tokens: u64,
    accepted_tokens: u64,
    draft_time: Option<core_llm::DraftTime>,
    lookup_cascade_steps: u64,
    lookup_cascade_accepted: u64,
    extra_fallbacks: Vec<String>,
    dropped_for_memory: bool,
}

impl LlamaProvider {
    fn gemma4_batch_assistant_plan(
        &self,
        req: &TextLlmRequest,
        prompt_len: usize,
    ) -> Option<(u32, bool)> {
        self.gemma4_assistant.as_ref()?;
        let spec = req.speculative_or(self.speculative_default);
        match spec {
            core_llm::Speculative::Off => None,
            core_llm::Speculative::Auto => {
                if !self.auto_prefers_gemma4_assistant() {
                    return None;
                }
                let raw = core_llm::resolve_auto_candidates(
                    &self.descriptor.capabilities,
                    core_llm::AutoCandidateContext {
                        auto_prefers_block_draft: false,
                        auto_prefers_draft_model: self.auto_prefers_draft_model(),
                        // Batched continuous decode supports `DraftModel` (assistant), not
                        // `BlockDraft`; withhold `BlockDraft` so dual-draft tiers that prefer
                        // DFlash2 on single requests still use the resident assistant in batches.
                        block_draft_withheld: true,
                        draft_model_withheld: false,
                        draft_context: self.draft_context(),
                        prompt_tokens: prompt_len,
                        max_new_tokens: req.max_new_tokens,
                    },
                );
                let filtered = self.filter_auto_plan(
                    raw,
                    AutoResolveFlags {
                        block_draft_withheld: true,
                        ..AutoResolveFlags::default()
                    },
                );
                let primary = filtered.primary();
                (primary.proposer == ProposerKind::DraftModel)
                    .then_some((primary.recommended_depth, true))
            }
            core_llm::Speculative::Proposer {
                proposer: core_llm::SpeculativeProposer::DraftModel,
                ..
            } => {
                let res = core_llm::fit_draft_context(
                    core_llm::resolve_speculative_with(spec, &self.descriptor.capabilities, false),
                    &self.descriptor.capabilities,
                    self.draft_context(),
                    prompt_len,
                    req.max_new_tokens,
                );
                match res.plan {
                    core_llm::SpeculativePlan::Run {
                        proposer: core_llm::SpeculativeProposer::DraftModel,
                        depth,
                    } => Some((depth, false)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `req` is eligible for continuous batched execution on the active decoder.
    pub(super) fn batchable(&self, req: &TextLlmRequest) -> bool {
        if req.capture_policy_trace
            || !collect_audio(&req.messages).is_empty()
            || self.gemma4.is_some()
        {
            return false;
        }
        match &self.model {
            Decoder::Causal(model) => {
                let has_images = !collect_images(&req.messages).is_empty();
                let has_videos = !collect_videos(&req.messages).is_empty();
                let multimodal_req = has_images || has_videos;
                let gemma4_batchable = model.config().is_gemma4()
                    && !model.uses_kv_sharing()
                    && (!multimodal_req || self.gemma4_vision.is_some());
                let spec = req.speculative_or(self.speculative_default);
                if self.architecture == Architecture::Glimmer {
                    // Auto can select a resident block even without an explicit
                    // preference. The continuous wave does not run a proposer.
                    return (spec == core_llm::Speculative::Off
                        || (spec == core_llm::Speculative::Auto && self.block_draft.is_none()))
                        && req.speculative_verify == core_llm::SpeculativeVerify::Linear;
                }
                let gemma4_auto_plain = gemma4_batchable
                    && spec == core_llm::Speculative::Auto
                    && self.auto_prefers_plain_gemma4_moe_cuda();
                let gemma4_spec_ok = gemma4_batchable
                    && self.gemma4_assistant.is_some()
                    && match spec {
                        core_llm::Speculative::Auto => self.auto_prefers_gemma4_assistant(),
                        core_llm::Speculative::Proposer {
                            proposer: core_llm::SpeculativeProposer::DraftModel,
                            ..
                        } => true,
                        _ => false,
                    };
                ((model.is_continuous_capable() && !multimodal_req) || gemma4_batchable)
                    && req.constraint.is_none()
                    && req.tools.is_empty()
                    && req.stop.is_empty()
                    // The continuous non-Gemma4 batch has no proposer; Gemma 4 batches also admit
                    // Google's KV-sharing assistant draft when installed (and plain `auto` on
                    // CUDA 26B-A4B MoE where plain decode beats speculative).
                    && (spec == core_llm::Speculative::Off
                        || gemma4_auto_plain
                        || gemma4_spec_ok)
            }
            Decoder::Qwen35(model) => {
                model.is_continuous_capable()
                    && (self.vision.is_some()
                        || (collect_images(&req.messages).is_empty()
                            && collect_videos(&req.messages).is_empty()))
                    && req.speculative_verify == core_llm::SpeculativeVerify::Linear
                    && !matches!(
                        req.speculative_or(self.speculative_default),
                        core_llm::Speculative::Proposer {
                            proposer: core_llm::SpeculativeProposer::DraftModel,
                            ..
                        }
                    )
            }
        }
    }

    fn continuous_decode_report(
        &self,
        req: &TextLlmRequest,
        spec: ContinuousReportSpec,
    ) -> core_llm::DecodeReport {
        let requested_speculative = req.speculative_or(self.speculative_default);
        let sampler_path = if spec.generated_tokens == 0 {
            "none".to_string()
        } else {
            let params = SamplingParams::from(&req.sampling).for_prompt(spec.prompt_len);
            let vocab = self.model.memory_geometry().vocab_size as usize;
            crate::primitives::sampler::sampler_path(
                self.model.device(),
                vocab,
                &params,
                spec.constrained,
            )
            .to_string()
        };
        let prefix_on = self.prefix_cache().budget_bytes() > 0;
        let (prefix_path, prefix_reason) =
            core_llm::prefix_path_before_lookup(prefix_on, spec.multimodal);
        let mut fallbacks = spec.extra_fallbacks;
        let adaptive_speculative = if requested_speculative == core_llm::Speculative::Auto {
            if spec.proposer != ProposerKind::None {
                let depth = spec.draft_tokens.unwrap_or(0);
                Some(core_llm::AdaptiveSpeculativeReport {
                    adaptive: true,
                    candidates: vec![spec.proposer],
                    initial_proposer: spec.proposer,
                    initial_depth: depth,
                    final_proposer: spec.proposer,
                    final_depth: depth,
                    depth_changes: 0,
                    proposer_switches: 0,
                    events: vec![core_llm::AdaptiveSpeculativeEvent {
                        token_offset: 0,
                        verify_step: 0,
                        kind: core_llm::AdaptiveEventKind::Selected,
                        from_proposer: spec.proposer,
                        from_depth: depth,
                        to_proposer: spec.proposer,
                        to_depth: depth,
                        reason: format!(
                            "batched continuous decode selected `{}` at depth {depth}",
                            spec.proposer.label()
                        ),
                    }],
                    plain_reason: None,
                    cost: None,
                    lookup_cascade_steps: spec.lookup_cascade_steps,
                    lookup_cascade_accepted: spec.lookup_cascade_accepted,
                })
            } else {
                let reason = if spec.dropped_for_memory {
                    core_llm::BATCH_SPECULATIVE_NOT_ADMITTED.to_string()
                } else if let Some(first) = fallbacks.first() {
                    first.clone()
                } else {
                    let msg =
                        "batched continuous decode executes without per-step speculative proposers"
                            .to_string();
                    fallbacks.push(msg.clone());
                    msg
                };
                if spec.dropped_for_memory && !fallbacks.iter().any(|f| f == &reason) {
                    fallbacks.push(reason.clone());
                }
                Some(core_llm::AdaptiveSpeculativeReport::auto_stayed_plain(
                    reason,
                    vec![ProposerKind::None],
                ))
            }
        } else {
            let depth = spec.draft_tokens.unwrap_or(0);
            Some(core_llm::AdaptiveSpeculativeReport::explicit(
                spec.proposer,
                depth,
                fallbacks.first().cloned(),
                None,
            ))
        };
        let draft = (spec.proposer == ProposerKind::BlockDraft)
            .then(|| self.block_draft.as_ref().map(|d| d.report.clone()))
            .flatten();
        core_llm::DecodeReport {
            path: spec.path.into(),
            proposer: spec.proposer,
            draft_tokens: spec.draft_tokens,
            draft,
            sampler: sampler_path,
            kv_cache: spec.kv_cache.into(),
            attention: "gqa".into(),
            cuda_graphs: core_llm::CudaGraphsReport {
                enabled: false,
                path: "none".into(),
                ..core_llm::CudaGraphsReport::default()
            },
            graph_path: "none".into(),
            nvfp4_projections: spec.nvfp4_path,
            fused_primitives: spec.fused_path,
            target_forwards: spec.target_forwards,
            prefill_forwards: spec.prefill_forwards,
            proposed_tokens: spec.proposed_tokens,
            accepted_tokens: spec.accepted_tokens,
            verify_steps: spec.verify_steps,
            replay_forwards: 0,
            discarded_forwards: 0,
            speculative_demoted_at: None,
            speculative_monitor: None,
            prefix_hit_tokens: 0,
            prefix_cache: core_llm::PathReport {
                path: prefix_path.to_string(),
                reason: prefix_reason.map(str::to_string),
            },
            prefix_checkpoints: None,
            adaptive_speculative,
            fallbacks,
            tree_verify: None,
            draft_time: spec.draft_time,
            phase_timings: None,
        }
    }

    fn generate_batch_with_meta(
        &self,
        reqs: &[TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        match &self.model {
            Decoder::Causal(model) => self.generate_causal_batch(model, reqs, indices, on_event),
            Decoder::Qwen35(model) => {
                // Qwen4 promises the same token stream alone and under continuous admission.
                // CUDA throughput mode changes the reduction order with the active row count.
                let exactness = if model.config().qwen4.is_some() && model.device().is_cuda() {
                    crate::decode::BatchExactness::Exact
                } else {
                    crate::decode::BatchExactness::Throughput
                };
                self.generate_qwen35_batch(model, reqs, indices, on_event, exactness)
            }
        }
    }

    fn generate_causal_batch(
        &self,
        model: &CausalLm,
        reqs: &[TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        if (model.config().is_gemma4() || self.architecture == Architecture::Glimmer)
            && !model.uses_kv_sharing()
        {
            return self.generate_embedded_batch(model, reqs, indices, on_event);
        }
        let mut results = Vec::new();
        let mut admitted: Vec<(usize, bool, Vec<i32>)> = Vec::new();
        let available = match request_available_memory_for_devices(&self.model.all_devices()) {
            Ok(bytes) => bytes,
            Err(error) => {
                for &i in indices {
                    results.push((i, Err(CoreError::InvalidRequest(error.to_string()))));
                }
                return results;
            }
        };
        let mut required_total = 0u64;
        for &i in indices {
            let req = &reqs[i];
            let prepared = (|| -> CoreResult<Option<(bool, Vec<i32>)>> {
                self.validate(req)?;
                if req.cancel.is_cancelled() {
                    return Err(CoreError::Canceled);
                }
                let _progress = req.install_progress();
                let (_prompt, prompt_ids, opens_thinking) =
                    self.render_request_with_segments(req, &req.messages)?;
                let max_context = self.descriptor.capabilities.max_context_tokens;
                validate_context_window(max_context, prompt_ids.len(), req.max_new_tokens)?;
                let required = self
                    .request_bytes(
                        DecodeRoute::Reference,
                        prompt_ids.len(),
                        req.max_new_tokens,
                        0,
                    )
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("request memory estimate overflow".into())
                    })?;
                let total = required_total.saturating_add(required);
                if core_llm::admit_request_memory_with_geometry(
                    prompt_ids.len(),
                    req.max_new_tokens,
                    max_context,
                    total,
                    available,
                )
                .is_err()
                {
                    return Ok(None);
                }
                required_total = total;
                Ok(Some((opens_thinking, prompt_ids)))
            })();
            match prepared {
                Ok(Some((opens_thinking, prompt_ids))) => {
                    admitted.push((i, opens_thinking, prompt_ids))
                }
                Ok(None) => {}
                Err(error) => results.push((i, Err(error))),
            }
        }
        if admitted.len() < 2 {
            return results;
        }
        let halts: Vec<std::cell::Cell<bool>> = (0..admitted.len())
            .map(|_| std::cell::Cell::new(false))
            .collect();
        let mut pipelines: Vec<TextPipeline<'_>> = admitted
            .iter()
            .map(|(_, opens_thinking, _)| {
                TextPipeline::new(
                    &self.tokenizer,
                    self.thinking_segmenter(*opens_thinking),
                    None,
                    StopMatcher::new(Vec::new()),
                )
            })
            .collect();
        let resolved_seeds: Vec<u64> = admitted
            .iter()
            .map(|(i, _, _)| {
                reqs[*i]
                    .seed
                    .unwrap_or_else(crate::decode::stream::default_seed)
            })
            .collect();
        let max_batch = admitted.len();
        let batch: Vec<crate::decode::BatchRequest> = admitted
            .iter()
            .zip(&resolved_seeds)
            .map(|((i, _, prompt_ids), &seed)| {
                let req = &reqs[*i];
                crate::decode::BatchRequest {
                    prompt_ids: prompt_ids.clone(),
                    sampling: SamplingParams::from(&req.sampling),
                    seed: Some(seed),
                    max_new_tokens: req.max_new_tokens as usize,
                    stop_tokens: self.stop_tokens.clone(),
                }
            })
            .collect();
        let cancels: Vec<crate::decode::CancelFlag> = admitted
            .iter()
            .map(|(i, _, _)| reqs[*i].cancel.clone())
            .collect();
        let config = crate::decode::ContinuousConfig {
            max_batch,
            block_size: BATCH_BLOCK_SIZE,
            exactness: crate::decode::BatchExactness::Throughput,
        };
        let request_span = RequestSpan::begin();
        let _progress = core_llm::install_generation_batch_progress(
            admitted.iter().map(|(i, _, _)| reqs[*i].progress.clone()),
        );
        let outputs = crate::decode::continuous::generate_continuous_with_cancels(
            model,
            &batch,
            &cancels,
            &config,
            &crate::decode::CancelFlag::new(),
            &mut |b, event| {
                if let StreamEvent::Token { id, step } = event {
                    let index = admitted[b].0;
                    pipelines[b].push(id as u32, step, &halts[b], &mut |e| on_event(index, e));
                }
            },
        );
        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(error) => {
                let message = error.to_string();
                let mut error = Some(to_core(error));
                for (i, _, _) in &admitted {
                    let err = error
                        .take()
                        .unwrap_or_else(|| CoreError::Msg(message.clone()));
                    results.push((*i, Err(err)));
                }
                return results;
            }
        };
        let _ = sync_device(self.model.device());
        let fused_path = request_span.fused_primitives().path_report();
        let nvfp4 = request_span.nvfp4_projections();
        let nvfp4_path = core_llm::PathReport {
            path: nvfp4.label().to_string(),
            reason: nvfp4.cublaslt_reason.map(str::to_string),
        };
        let slots: Vec<BatchOutputSlot> = admitted
            .iter()
            .map(|(index, _opens_thinking, prompt_ids)| BatchOutputSlot {
                orig_index: *index,
                prompt_len: prompt_ids.len(),
                multimodal: false,
                prefill_forwards: 0,
                decode_steps: 0,
                speculative: None,
                fallbacks: Vec::new(),
            })
            .collect();
        results.extend(self.finish_causal_batch_outputs(
            reqs,
            &slots,
            "continuous",
            "paged",
            pipelines,
            &halts,
            outputs,
            &resolved_seeds,
            fused_path,
            nvfp4_path,
            on_event,
        ));
        results
    }

    /// Peak memory required for a left-padded Gemma 4 batch (`slots = (prompt_len, max_new_tokens,
    /// has_media)`), pricing all `N` sequences at the shared padded width `mp = max(prompt_len)`
    /// (`ContiguousKvCache` at `[N, Hkv, mp + max_gen, D]`), dense `[N, 1, mp, mp]` additive
    /// prefill masks (`full_mask`, and `sliding_mask` when any slot has media: host `f32` plus
    /// device `dtype`), padded `[N, mp, hidden]` embeddings, and `max_single_vision_ws`.
    pub(super) fn gemma4_batch_required_bytes(
        &self,
        model: &CausalLm,
        slots: &[(usize, u32, bool)],
        max_single_vision_ws: u64,
    ) -> Option<u64> {
        let n = u64::try_from(slots.len()).ok()?;
        if n == 0 {
            return Some(0);
        }
        let mp = slots.iter().map(|&(p, _, _)| p).max().unwrap_or(0);
        let max_gen = slots.iter().map(|&(_, g, _)| g).max().unwrap_or(0);
        let any_media = slots.iter().any(|&(_, _, m)| m);
        let per_padded_row = self.request_bytes(DecodeRoute::Reference, mp, max_gen, 0)?;
        let kv_and_step = n.checked_mul(per_padded_row)?;

        let mp_u64 = u64::try_from(mp).ok()?;
        let mask_elems = n.checked_mul(mp_u64)?.checked_mul(mp_u64)?;
        let dtype_bytes = model.compute_dtype().size_in_bytes() as u64;
        // Host `Vec<f32>` (4 bytes/elem) + device tensor (`dtype_bytes`/elem).
        let per_mask_bytes = mask_elems.checked_mul(4u64.checked_add(dtype_bytes)?)?;
        let mask_count = if any_media { 2u64 } else { 1u64 };
        let masks_bytes = per_mask_bytes.checked_mul(mask_count)?;

        let hidden = u64::try_from(model.config().hidden_size).ok()?;
        let padded_embeds_bytes = n
            .checked_mul(mp_u64)?
            .checked_mul(hidden)?
            .checked_mul(dtype_bytes)?;

        kv_and_step
            .checked_add(masks_bytes)?
            .checked_add(padded_embeds_bytes)?
            .checked_add(max_single_vision_ws)
    }

    /// Peak memory required for a left-padded Gemma 4 **assistant speculative** batch
    /// ([`crate::decode::generate_gemma4_speculative_batch`]): adds the assistant step workspace,
    /// the conservative physical KV width covering accumulated per-round verification gaps
    /// (`physical_gen_cap = min(sum_i g_i, max_gen * (1 + draft_depth))`) plus one verify
    /// overshoot (`draft_depth`), and the explicit full+sliding verify masks at peak width.
    pub(super) fn gemma4_assistant_batch_required_bytes(
        &self,
        model: &CausalLm,
        slots: &[(usize, u32, bool)],
        max_single_vision_ws: u64,
        draft_depth: u32,
    ) -> Option<u64> {
        let base = self.gemma4_batch_required_bytes(model, slots, max_single_vision_ws)?;
        let n = u64::try_from(slots.len()).ok()?;
        if n == 0 {
            return Some(0);
        }
        let asst = self.gemma4_assistant.as_ref()?;
        let mp = u64::try_from(slots.iter().map(|&(p, _, _)| p).max().unwrap_or(0)).ok()?;
        let gens: Vec<u32> = slots.iter().map(|&(_, g, _)| g).collect();
        let max_gen = u64::from(gens.iter().copied().max().unwrap_or(0));
        let physical_gen_cap =
            crate::decode::gemma4_batch::gemma4_speculative_batch_physical_gen_cap(
                &gens,
                draft_depth,
            );
        // `base` already prices `max_gen` generation KV positions per lane; charge the extra gap
        // columns up to `physical_gen_cap` plus one verify overshoot (`draft_depth`).
        let extra_kv_cols = physical_gen_cap
            .saturating_sub(max_gen)
            .checked_add(u64::from(draft_depth))?;
        let per_pos = u64::try_from(model.kv_layout().bytes_per_position()).ok()?;
        let extra_kv = n.checked_mul(extra_kv_cols)?.checked_mul(per_pos)?;

        // Step B verify masks (`full_mask` + `sliding_mask` at `[N, 1, 1 + k, peak_width]`).
        let dtype_bytes = model.compute_dtype().size_in_bytes() as u64;
        let q_len = 1u64.checked_add(u64::from(draft_depth))?;
        let peak_width = mp
            .checked_add(physical_gen_cap)?
            .checked_add(u64::from(draft_depth))?;
        let verify_masks = n
            .checked_mul(q_len)?
            .checked_mul(peak_width)?
            .checked_mul(4u64.checked_add(dtype_bytes)?)?
            .checked_mul(2)?;

        let asst_step =
            n.checked_mul(crate::models::gemma4_assistant_request_bytes(&asst.model)?)?;
        base.checked_add(asst_step)?
            .checked_add(extra_kv)?
            .checked_add(verify_masks)
    }

    /// Left-padded batched generation for dense Gemma 4 (`Architecture::Gemma4`) handling mixed
    /// image/video+text and text-only prompts in one batch through
    /// [`crate::decode::generate_embeds_batch_with_cancels`].
    fn generate_embedded_batch<'req>(
        &self,
        model: &CausalLm,
        reqs: &'req [TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        let mut results = Vec::new();
        #[derive(Clone)]
        struct Candidate<'a> {
            glimmer: Option<std::sync::Arc<core_llm::glimmer::Prompt<'a>>>,
            orig_index: usize,
            opens_thinking: bool,
            has_media: bool,
            prompt_ids: Vec<i32>,
            admitted_prompt: usize,
            max_new_tokens: u32,
            vision_ws: u64,
            assistant_plan: Option<(u32, bool)>,
        }
        struct PreparedSlot<'a> {
            orig_index: usize,
            opens_thinking: bool,
            multimodal: bool,
            expanded_ids: Vec<i32>,
            input: SlotInput<'a>,
        }
        enum SlotInput<'a> {
            /// A Glimmer prompt that prefills through its single-request path.
            Alone(std::sync::Arc<core_llm::glimmer::Prompt<'a>>),
            Padded {
                embeds: Tensor,
                block_ids: Vec<i32>,
            },
        }
        let available = match request_available_memory_for_devices(&self.model.all_devices()) {
            Ok(bytes) => bytes,
            Err(error) => {
                for &i in indices {
                    results.push((i, Err(CoreError::InvalidRequest(error.to_string()))));
                }
                return results;
            }
        };
        let max_context = self.descriptor.capabilities.max_context_tokens;

        // Stage 1: cheap pre-flight validation + pure integer geometry ONLY.
        // Never invoke the 27-block ViT encoder before batch admission guarantees `>= 2` rows.
        let mut candidates: Vec<Candidate> = Vec::new();
        for &i in indices {
            let req = &reqs[i];
            let res = (|| -> CoreResult<Candidate> {
                self.validate(req)?;
                if req.cancel.is_cancelled() {
                    return Err(CoreError::Canceled);
                }
                let _progress = req.install_progress();
                for video in collect_videos(&req.messages) {
                    video.validate().map_err(CoreError::InvalidRequest)?;
                }
                if self.architecture == Architecture::Glimmer {
                    let p =
                        core_llm::glimmer::Chat::for_request(req)?.encode(req, &self.tokenizer)?;
                    validate_context_window(max_context, p.ids.len(), req.max_new_tokens)?;
                    return Ok(Candidate {
                        orig_index: i,
                        opens_thinking: false,
                        has_media: !p.media.is_empty(),
                        prompt_ids: p.ids.iter().map(|&i| i as i32).collect(),
                        admitted_prompt: p.ids.len(),
                        max_new_tokens: req.max_new_tokens,
                        vision_ws: self.glimmer_workspace(&p, req)?,
                        assistant_plan: None,
                        glimmer: Some(std::sync::Arc::new(p)),
                    });
                }
                let (_prompt, prompt_ids, opens_thinking) =
                    self.render_request_with_segments(req, &req.messages)?;
                let has_media = !collect_images(&req.messages).is_empty()
                    || !collect_videos(&req.messages).is_empty();
                let media_ws = request_media_workspace_bytes(&req.messages)?;
                let (admitted_prompt, vision_ws) = if has_media {
                    let (expanded, vis_ws) = self.estimate_gemma4_31b_media_geometry(
                        &prompt_ids,
                        &req.messages,
                        req.image_soft_token_budget,
                    )?;
                    let total_ws = vis_ws.checked_add(media_ws).ok_or_else(|| {
                        CoreError::InvalidRequest("media workspace overflow".into())
                    })?;
                    (expanded, total_ws)
                } else {
                    (prompt_ids.len(), media_ws)
                };
                validate_context_window(max_context, admitted_prompt, req.max_new_tokens)?;
                let assistant_plan = self.gemma4_batch_assistant_plan(req, admitted_prompt);
                Ok(Candidate {
                    glimmer: None,
                    orig_index: i,
                    opens_thinking,
                    has_media,
                    prompt_ids,
                    admitted_prompt,
                    max_new_tokens: req.max_new_tokens,
                    vision_ws,
                    assistant_plan,
                })
            })();
            match res {
                Ok(cand) => candidates.push(cand),
                Err(error) => results.push((i, Err(error))),
            }
        }
        if candidates.len() < 2 {
            return results;
        }

        let (spec_cands, plain_cands): (Vec<Candidate>, Vec<Candidate>) = candidates
            .into_iter()
            .partition(|c| c.assistant_plan.is_some());

        for (wave_wants_asst, wave) in [(true, spec_cands), (false, plain_cands)] {
            if wave.len() < 2 {
                continue;
            }

            let admit_wave = |cands: &[Candidate<'req>], with_asst: bool| -> Vec<Candidate<'req>> {
                let mut out: Vec<Candidate> = Vec::new();
                for cand in cands {
                    let mut trial: Vec<(usize, u32, bool)> = out
                        .iter()
                        .map(|c| (c.admitted_prompt, c.max_new_tokens, c.has_media))
                        .collect();
                    trial.push((cand.admitted_prompt, cand.max_new_tokens, cand.has_media));
                    let padded_cap = if cand.glimmer.is_some() {
                        max_context
                    } else {
                        0
                    };
                    let Some((trial_mp, trial_gen)) = padded_dimensions(&trial, padded_cap) else {
                        continue;
                    };
                    let trial_vis_ws = out
                        .iter()
                        .map(|c| c.vision_ws)
                        .fold(cand.vision_ws, u64::max);
                    let required = if cand.glimmer.is_some() {
                        let Some(bytes) = glimmer::batch_bytes(
                            model,
                            trial_mp,
                            trial_gen,
                            trial.len(),
                            trial_vis_ws,
                        ) else {
                            continue;
                        };
                        bytes
                    } else if with_asst {
                        let k = out
                            .iter()
                            .chain(std::iter::once(cand))
                            .filter_map(|c| c.assistant_plan.map(|(d, _)| d))
                            .min()
                            .unwrap_or(1);
                        let Some(req_bytes) = self.gemma4_assistant_batch_required_bytes(
                            model,
                            &trial,
                            trial_vis_ws,
                            k,
                        ) else {
                            continue;
                        };
                        req_bytes
                    } else {
                        let Some(req_bytes) =
                            self.gemma4_batch_required_bytes(model, &trial, trial_vis_ws)
                        else {
                            continue;
                        };
                        req_bytes
                    };
                    if core_llm::admit_request_memory_with_geometry(
                        trial_mp,
                        trial_gen,
                        max_context,
                        required,
                        available,
                    )
                    .is_ok()
                    {
                        #[cfg(test)]
                        crate::glimmer_witness::update(|c| c.admitted = Some(required));
                        out.push(cand.clone());
                    }
                }
                out
            };

            let all_auto = wave
                .iter()
                .all(|c| c.assistant_plan.is_some_and(|(_, a)| a));
            let (admitted_cands, run_with_assistant, fallback_msg) = if wave_wants_asst {
                let with_asst = admit_wave(&wave, true);
                if with_asst.len() >= 2 {
                    (with_asst, true, None)
                } else if all_auto {
                    let plain_fallback = admit_wave(&wave, false);
                    (
                        plain_fallback,
                        false,
                        Some(core_llm::AUTO_DRAFT_MODEL_NOT_ADMITTED.to_string()),
                    )
                } else {
                    (with_asst, true, None)
                }
            } else {
                (admit_wave(&wave, false), false, None)
            };

            if admitted_cands.len() < 2 {
                continue;
            }

            // Stage 3: encode visuals and build token embeddings only once `>= 2` slots are admitted.
            let mut uncancelled_cands = Vec::with_capacity(admitted_cands.len());
            for cand in admitted_cands {
                if reqs[cand.orig_index].cancel.is_cancelled() {
                    results.push((cand.orig_index, Err(CoreError::Canceled)));
                } else {
                    uncancelled_cands.push(cand);
                }
            }
            if uncancelled_cands.len() < 2 {
                continue;
            }
            let vision_ws = uncancelled_cands.iter().map(|c| c.vision_ws).max();
            let wave_drafts = uncancelled_cands
                .iter()
                .filter_map(|c| c.assistant_plan.map(|(d, _)| d))
                .min()
                .unwrap_or(1) as usize;
            let mut admitted: Vec<PreparedSlot<'req>> = Vec::with_capacity(uncancelled_cands.len());
            for cand in uncancelled_cands {
                let req = &reqs[cand.orig_index];
                let prepared = (|| -> CoreResult<PreparedSlot<'req>> {
                    if req.cancel.is_cancelled() {
                        return Err(CoreError::Canceled);
                    }
                    let _progress = req.install_progress();
                    let (expanded_ids, embeds, block_ids) = if let Some(p) = &cand.glimmer {
                        return Ok(PreparedSlot {
                            orig_index: cand.orig_index,
                            opens_thinking: cand.opens_thinking,
                            multimodal: cand.has_media,
                            expanded_ids: cand.prompt_ids,
                            input: SlotInput::Alone(p.clone()),
                        });
                    } else if cand.has_media {
                        let prefill = self.prepare_gemma4_31b(
                            &cand.prompt_ids,
                            &req.messages,
                            req.image_soft_token_budget,
                        )?;
                        (
                            prefill.expanded_ids,
                            prefill.embeds.squeeze(0).map_err(|e| to_core(e.into()))?,
                            prefill.block_ids,
                        )
                    } else {
                        let ids_t = input_ids(&cand.prompt_ids, model.device()).map_err(to_core)?;
                        let emb = model
                            .embed_input_ids(&ids_t)
                            .and_then(|t| Ok(t.squeeze(0)?))
                            .map_err(to_core)?;
                        let n = cand.prompt_ids.len();
                        (cand.prompt_ids, emb, vec![-1i32; n])
                    };
                    Ok(PreparedSlot {
                        orig_index: cand.orig_index,
                        opens_thinking: cand.opens_thinking,
                        multimodal: cand.has_media,
                        expanded_ids,
                        input: SlotInput::Padded { embeds, block_ids },
                    })
                })();
                match prepared {
                    Ok(slot) => admitted.push(slot),
                    Err(error) => results.push((cand.orig_index, Err(error))),
                }
            }
            if admitted.len() < 2 {
                continue;
            }

            let halts: Vec<std::cell::Cell<bool>> = (0..admitted.len())
                .map(|_| std::cell::Cell::new(false))
                .collect();
            let mut pipelines: Vec<TextPipeline<'_>> = admitted
                .iter()
                .map(|slot| {
                    TextPipeline::new(
                        &self.tokenizer,
                        self.thinking_segmenter(slot.opens_thinking),
                        None,
                        StopMatcher::new(Vec::new()),
                    )
                })
                .collect();
            let is_glimmer = self.architecture == Architecture::Glimmer;
            let _pool = is_glimmer.then(|| glimmer::keep_pool(self.model.device()));
            // The typed error of one request of a Glimmer wave whose memory was short.
            let wave_error = |slot: &PreparedSlot<'_>, error| {
                if !is_glimmer {
                    return error;
                }
                let budget = |slot: &PreparedSlot<'_>| reqs[slot.orig_index].max_new_tokens;
                let price = glimmer::batch_bytes(
                    model,
                    admitted
                        .iter()
                        .map(|s| s.expanded_ids.len())
                        .max()
                        .unwrap_or(0),
                    admitted.iter().map(budget).max().unwrap_or(0),
                    admitted.len(),
                    vision_ws.unwrap_or(0),
                );
                let prompt = slot.expanded_ids.len();
                self.shortage_error(error, prompt, budget(slot), price.unwrap_or(u64::MAX))
            };
            let mut masks = Vec::new();
            if is_glimmer {
                let initialized = admitted.iter().zip(&mut pipelines).try_for_each(
                    |(slot, pipeline)| -> CoreResult<()> {
                        let req = &reqs[slot.orig_index];
                        let table = req.constraint.as_ref().map(|_| self.constraint_table());
                        pipeline.glimmer = Some(core_llm::glimmer::ReplyStream::new(
                            &self.tokenizer,
                            req,
                            table,
                        )?);
                        masks.push(
                            table.map(|t| core_llm::glimmer::Mask::new(&self.tokenizer, req, t)),
                        );
                        Ok(())
                    },
                );
                if let Err(e) = initialized {
                    results.extend(
                        admitted
                            .iter()
                            .map(|s| (s.orig_index, Err(CoreError::Msg(e.to_string())))),
                    );
                    continue;
                }
            }
            let mut controls: Vec<_> = masks
                .iter_mut()
                .zip(&halts)
                .map(|(mask, halt)| crate::decode::batch::LaneControl {
                    halt,
                    mask: mask.as_mut().map(|m| m as &mut dyn ConstraintMask),
                })
                .collect();
            let resolved_seeds: Vec<u64> = admitted
                .iter()
                .map(|slot| {
                    reqs[slot.orig_index]
                        .seed
                        .unwrap_or_else(crate::decode::stream::default_seed)
                })
                .collect();
            let cancels: Vec<crate::decode::CancelFlag> = admitted
                .iter()
                .map(|slot| reqs[slot.orig_index].cancel.clone())
                .collect();
            let lanes: Vec<crate::decode::BatchRequest> = admitted
                .iter()
                .zip(&resolved_seeds)
                .map(|(slot, &seed)| {
                    let req = &reqs[slot.orig_index];
                    crate::decode::BatchRequest {
                        prompt_ids: slot.expanded_ids.clone(),
                        sampling: SamplingParams::from(&req.sampling),
                        seed: Some(seed),
                        max_new_tokens: req.max_new_tokens as usize,
                        stop_tokens: self.stop_tokens.clone(),
                    }
                })
                .collect();
            let batch: Vec<crate::decode::EmbedsBatchRequest> = admitted
                .iter()
                .zip(&lanes)
                .filter_map(|(slot, request)| match &slot.input {
                    SlotInput::Alone(_) => None,
                    SlotInput::Padded { embeds, block_ids } => {
                        Some(crate::decode::EmbedsBatchRequest {
                            request: request.clone(),
                            embeds: embeds.clone(),
                            block_ids: block_ids.clone(),
                        })
                    }
                })
                .collect();
            // A sequence whose own prefill fails leaves the others alone.
            let mut failed: Vec<Option<CoreError>> = admitted.iter().map(|_| None).collect();
            let request_span = RequestSpan::begin();
            let _progress = core_llm::install_generation_batch_progress(
                admitted
                    .iter()
                    .map(|slot| reqs[slot.orig_index].progress.clone()),
            );
            let decoded = if run_with_assistant {
                let asst = &self
                    .gemma4_assistant
                    .as_ref()
                    .expect("admitted assistant")
                    .model;
                crate::decode::generate_gemma4_speculative_batch(
                    model,
                    asst,
                    &batch,
                    &cancels,
                    wave_drafts,
                    &mut |b, event| {
                        if let StreamEvent::Token { id, step } = event {
                            let index = admitted[b].orig_index;
                            pipelines[b]
                                .push(id as u32, step, &halts[b], &mut |e| on_event(index, e));
                        }
                    },
                )
                .map(|spec_out| {
                    (
                        spec_out.batched,
                        Some((spec_out.speculative, spec_out.draft_depth)),
                    )
                })
            } else {
                let cancel = crate::decode::CancelFlag::new();
                let mut events = |b: usize, event| {
                    if let StreamEvent::Token { id, step } = event {
                        let index = admitted[b].orig_index;
                        pipelines[b].push(id as u32, step, &halts[b], &mut |e| on_event(index, e));
                    }
                };
                if is_glimmer {
                    let prompts: Vec<_> = admitted
                        .iter()
                        .map(|slot| match &slot.input {
                            SlotInput::Alone(prompt) => &**prompt,
                            SlotInput::Padded { .. } => {
                                unreachable!("a Glimmer wave holds prompts")
                            }
                        })
                        .collect();
                    self.glimmer_wave_prefill(
                        model,
                        &lanes,
                        &prompts,
                        &mut failed,
                        (&cancels, &cancel),
                    )
                    .and_then(|wave| {
                        wave.decode(model, &cancels, &cancel, &mut events, &mut controls)
                    })
                } else {
                    crate::decode::batch::generate_controlled_batch(
                        model,
                        &batch,
                        &cancels,
                        &cancel,
                        &mut events,
                        &mut controls,
                    )
                }
                .map(|outcome| (outcome, None))
            };
            let (outcome, spec_stats) = match decoded {
                Ok(outcome) => outcome,
                Err(error) => {
                    let errors = embedded_lane_errors(to_core(error), &cancels);
                    for (slot, err) in admitted.iter().zip(errors) {
                        results.push((slot.orig_index, Err(wave_error(slot, err))));
                    }
                    continue;
                }
            };
            #[cfg(test)]
            if is_glimmer {
                crate::glimmer_witness::update(|c| {
                    assert!(c.batch.is_empty());
                    c.batch = lanes
                        .iter()
                        .zip(&outcome.outputs)
                        .map(|(lane, out)| (lane.prompt_ids.clone(), out.tokens.clone()))
                        .collect();
                });
            }
            let _ = sync_device(self.model.device());
            let fused_path = request_span.fused_primitives().path_report();
            let nvfp4 = request_span.nvfp4_projections();
            let nvfp4_path = core_llm::PathReport {
                path: nvfp4.label().to_string(),
                reason: nvfp4.cublaslt_reason.map(str::to_string),
            };
            let slots: Vec<BatchOutputSlot> = admitted
                .iter()
                .enumerate()
                .map(|(idx, s)| BatchOutputSlot {
                    orig_index: s.orig_index,
                    prompt_len: s.expanded_ids.len(),
                    multimodal: s.multimodal,
                    prefill_forwards: outcome.prefill_forwards[idx],
                    decode_steps: outcome.decode_steps[idx],
                    speculative: spec_stats.as_ref().map(|(v, d)| (v[idx], *d)),
                    fallbacks: fallback_msg.clone().into_iter().collect(),
                })
                .collect();
            let finished = self.finish_causal_batch_outputs(
                reqs,
                &slots,
                if run_with_assistant {
                    "batched_speculative"
                } else {
                    "batched"
                },
                if is_glimmer {
                    crate::primitives::kv_cache::KvCacheKind::Static.label()
                } else {
                    crate::primitives::kv_cache::KvCacheKind::Growing.label()
                },
                pipelines,
                &halts,
                outcome.outputs,
                &resolved_seeds,
                fused_path,
                nvfp4_path,
                on_event,
            );
            results.extend(finished.into_iter().zip(admitted.iter().zip(failed)).map(
                |((index, result), (slot, failed))| {
                    (index, failed.map_or(result, |e| Err(wave_error(slot, e))))
                },
            ));
        }
        results
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_causal_batch_outputs(
        &self,
        reqs: &[TextLlmRequest],
        slots: &[BatchOutputSlot],
        report_path: &'static str,
        kv_cache_label: &'static str,
        pipelines: Vec<TextPipeline<'_>>,
        halts: &[std::cell::Cell<bool>],
        outputs: Vec<crate::decode::stream::GenerationOutput>,
        resolved_seeds: &[u64],
        fused_path: core_llm::PathReport,
        nvfp4_path: core_llm::PathReport,
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        let max_batch = slots.len();
        let thinking_active = self.descriptor.capabilities.supports_thinking;
        let mut results = Vec::with_capacity(max_batch);
        for (((slot, (mut pipeline, halt)), out), &seed) in slots
            .iter()
            .zip(pipelines.into_iter().zip(halts))
            .zip(outputs)
            .zip(resolved_seeds)
        {
            let index = slot.orig_index;
            let req = &reqs[index];
            let glimmer = pipeline.glimmer.take();
            if glimmer.is_some()
                && (req.cancel.is_cancelled()
                    || matches!(
                        out.finish_reason,
                        crate::decode::stream::FinishReason::Cancelled
                    ))
            {
                results.push((index, Err(CoreError::Canceled)));
                continue;
            }
            let (streamed, thinking_buf, _) =
                pipeline.finish(halt, false, &mut |e| on_event(index, e));
            let text_res = if glimmer.is_some() || thinking_active {
                Ok(streamed)
            } else {
                let ids: Vec<u32> = out.tokens.iter().map(|&t| t as u32).collect();
                self.tokenizer.decode(&ids, true)
            };
            let text = match text_res {
                Ok(text) => text,
                Err(error) => {
                    results.push((index, Err(error)));
                    continue;
                }
            };
            let finish = if halt.get() {
                CoreFinish::Stop
            } else {
                map_finish(out.finish_reason)
            };
            let usage = Usage {
                prompt_tokens: slot.prompt_len as u32,
                generated_tokens: out.tokens.len() as u32,
            };
            let kv_report = self.kv_cache_plan(
                req.kv_compression,
                u64::try_from(slot.prompt_len).unwrap_or(u64::MAX),
                req.max_new_tokens,
                max_batch as u64,
                slot.multimodal,
            );
            let (proposer, draft_tokens, proposed_tokens, accepted_tokens) = match slot.speculative
            {
                Some((st, depth)) => (
                    ProposerKind::DraftModel,
                    Some(depth),
                    st.proposed as u64,
                    st.accepted as u64,
                ),
                None => (ProposerKind::None, None, 0, 0),
            };
            let decode_report = self.continuous_decode_report(
                req,
                ContinuousReportSpec {
                    path: report_path,
                    kv_cache: kv_cache_label,
                    constrained: req.constraint.is_some(),
                    prompt_len: slot.prompt_len,
                    generated_tokens: out.tokens.len(),
                    target_forwards: slot.prefill_forwards.saturating_add(slot.decode_steps),
                    prefill_forwards: slot.prefill_forwards,
                    verify_steps: slot.decode_steps,
                    multimodal: slot.multimodal,
                    fused_path: fused_path.clone(),
                    nvfp4_path: nvfp4_path.clone(),
                    proposer,
                    draft_tokens,
                    proposed_tokens,
                    accepted_tokens,
                    draft_time: None,
                    lookup_cascade_steps: 0,
                    lookup_cascade_accepted: 0,
                    extra_fallbacks: slot.fallbacks.clone(),
                    dropped_for_memory: false,
                },
            );
            let parsed = match glimmer
                .map(|stream| stream.finish(finish, &mut |e| on_event(index, e)))
                .transpose()
            {
                Ok(parsed) => parsed,
                Err(e) => {
                    results.push((index, Err(e)));
                    continue;
                }
            };
            on_event(
                index,
                CoreEvent::Done {
                    finish_reason: finish,
                    usage,
                },
            );
            results.push((
                index,
                Ok((
                    TextLlmOutput {
                        usage,
                        mtp: None,
                        timings: None,
                        decode: Some(decode_report),
                        kv_cache: Some(kv_report),
                        finish_reason: Some(finish),
                        ..parsed.unwrap_or_else(|| TextLlmOutput {
                            text,
                            thinking: (!thinking_buf.is_empty()).then_some(thinking_buf),
                            ..TextLlmOutput::default()
                        })
                    },
                    BatchExecutionMeta {
                        resolved_seed: seed,
                        prompt_len: slot.prompt_len,
                    },
                )),
            ));
        }
        results
    }

    pub(super) fn qwen35_batch_geometry(&self, model: &Qwen35Model) -> Option<Qwen35BatchGeometry> {
        let cfg = model.config();
        let geom = self.model.memory_geometry();
        let gdn_scratch_per_slot = u64::try_from(cfg.linear_num_value_heads.max(0))
            .ok()?
            .checked_mul(u64::try_from(cfg.linear_key_head_dim.max(0)).ok()?)?
            .checked_mul(u64::try_from(cfg.linear_value_head_dim.max(0)).ok()?)?
            .checked_mul(4)?;
        let streams = cfg
            .qwen4
            .as_ref()
            .map_or(1, |q| q.residual_streams.count as u64);
        let index_bytes_per_slot = model.qwen4_state_bytes(0, 0);
        // Over a million tokens, so that a key shared by a group's tokens is not rounded away.
        let index_bytes_per_token = model
            .qwen4_state_bytes(1 << 20, 0)
            .checked_sub(index_bytes_per_slot)?
            .div_ceil(1 << 20);
        // Qwen4 prices the actual routed and bounded gathered workspace for the chosen
        // batch size. Its intermediate width covers only the dense/shared FFN.
        let (moe, intermediate_size) = if cfg.qwen4.is_some() {
            (model.moe_workspace(), cfg.intermediate_size.max(0) as u64)
        } else {
            (Default::default(), geom.intermediate_size)
        };
        Some(Qwen35BatchGeometry {
            recurrent_bytes_per_slot: u64::try_from(model.recurrent_state_bytes(1)).ok()?,
            index_bytes_per_slot,
            index_bytes_per_token,
            gdn_scratch_per_slot,
            moe,
            full_attn_layers: u64::try_from(model.full_attention_layers()).ok()?,
            kv_heads: u64::try_from(cfg.num_kv_heads.max(0)).ok()?,
            head_dim: u64::try_from(cfg.head_dim.max(0)).ok()?,
            kv_element_bytes: model.compute_dtype().size_in_bytes() as u64,
            hidden_size: geom.hidden_size.checked_mul(streams)?,
            intermediate_size,
            vocab_size: geom.vocab_size,
            block_size: BATCH_BLOCK_SIZE as u64,
            encoder_bytes: 0,
        })
    }

    /// The part of a single request's price that its prefill holds beside what
    /// [`qwen35_batch_peak_bytes`] counts for every slot. `None` on overflow.
    pub(super) fn qwen35_prefill_workspace(
        &self,
        model: &Qwen35Model,
        geom: Qwen35BatchGeometry,
        admitted_prompt: usize,
        max_new_tokens: u32,
        vision_workspace: u64,
    ) -> Option<u64> {
        if model.config().qwen4.is_some() {
            // Its price is told apart into what is kept, which the slots and the pool hold, and the
            // rest. The shared estimate has KV to spare for the pool's rounding; this one has none.
            let positions = admitted_prompt.checked_add(max_new_tokens as usize)?;
            let keep = crate::models::qwen35::REFERENCE_MAX_CHECKPOINTS;
            let [_, working] =
                model.qwen4_request_bytes(admitted_prompt, positions, keep, false)?;
            return working.checked_add(vision_workspace);
        }
        let single_total = self.request_bytes(
            DecodeRoute::Reference,
            admitted_prompt,
            max_new_tokens,
            vision_workspace,
        )?;
        let slot = Qwen35BatchSlotGeom {
            admitted_prompt,
            max_new_tokens,
            single_prefill_workspace: 0,
        };
        let single_pool = qwen35_batch_pool_bytes(geom, &[slot], 1)?;
        Some(
            single_total
                .saturating_sub(geom.recurrent_bytes_per_slot)
                .saturating_sub(single_pool),
        )
    }

    /// The requests `indices` of `reqs` as slots of one batch, what the batch is priced by, and the
    /// requests that failed. `None` on overflow.
    pub(super) fn prepare_qwen35_batch(
        &self,
        model: &Qwen35Model,
        reqs: &[TextLlmRequest],
        indices: &[usize],
    ) -> Option<(
        Qwen35BatchGeometry,
        Vec<PreparedQwen35Slot>,
        Qwen35BatchResults,
    )> {
        let mut results = Vec::new();
        let mut prepared = Vec::new();
        let mut batch_geom = self.qwen35_batch_geometry(model)?;
        let max_context = self.descriptor.capabilities.max_context_tokens;

        for &i in indices {
            let req = &reqs[i];
            let res = (|| -> CoreResult<PreparedQwen35Slot> {
                self.validate(req)?;
                if req.cancel.is_cancelled() {
                    return Err(CoreError::Canceled);
                }
                let _progress = req.install_progress();
                let (images, videos): (Vec<&ImageRef>, Vec<&VideoRef>) = match &self.vision {
                    Some(_) => (collect_images(&req.messages), collect_videos(&req.messages)),
                    None => (Vec::new(), Vec::new()),
                };
                let multimodal = !images.is_empty() || !videos.is_empty();
                let msgs = self.vision_messages(&req.messages, &videos, multimodal)?;
                let (_prompt, prompt_ids, opens_thinking) =
                    self.render_request_with_segments(req, &msgs)?;
                let (visual_tokens, vision_ws) = match &self.vision {
                    Some(vision) if multimodal => vision.estimate_workspace(&images, &videos)?,
                    _ => (0, 0),
                };
                let vision_workspace = vision_ws
                    .checked_add(request_media_workspace_bytes(&req.messages)?)
                    .ok_or_else(|| CoreError::InvalidRequest("media workspace overflow".into()))?;
                let replaced = self
                    .vision
                    .as_ref()
                    .filter(|_| multimodal)
                    .map_or(0, |vision| {
                        prompt_ids
                            .iter()
                            .filter(|&&id| {
                                id == vision.image_token_id || id == vision.video_token_id
                            })
                            .count()
                    });
                let admitted_prompt = prompt_ids
                    .len()
                    .checked_sub(replaced)
                    .and_then(|n| n.checked_add(visual_tokens))
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("expanded prompt geometry overflow".into())
                    })?;
                validate_context_window(max_context, admitted_prompt, req.max_new_tokens)?;
                let single_prefill_workspace = self
                    .qwen35_prefill_workspace(
                        model,
                        batch_geom,
                        admitted_prompt,
                        req.max_new_tokens,
                        vision_workspace,
                    )
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("request memory estimate overflow".into())
                    })?;
                let requested_speculative = req.speculative_or(self.speculative_default);
                let resolution = core_llm::resolve_speculative_with(
                    requested_speculative,
                    &self.descriptor.capabilities,
                    self.auto_prefers_block_draft(),
                );
                let (resolved_plan, resolution_fallback) = match resolution.plan {
                    SpeculativePlan::Run {
                        proposer: SpeculativeProposer::Mtp,
                        ..
                    } if self.mtp.is_none() => (
                        SpeculativePlan::Off,
                        Some(
                            core_llm::native_mtp_left_out(
                                requested_speculative,
                                &self.descriptor.capabilities,
                                &self.load_record.fallbacks,
                            )
                            .unwrap_or_else(|| {
                                "speculative: MTP head is not loaded on this model".to_string()
                            }),
                        ),
                    ),
                    SpeculativePlan::Run {
                        proposer: SpeculativeProposer::BlockDraft,
                        ..
                    } if self.block_draft.is_none() => {
                        (SpeculativePlan::Off, Some(BLOCK_DRAFT_NOT_LOADED.into()))
                    }
                    SpeculativePlan::Run {
                        proposer: SpeculativeProposer::DraftModel,
                        ..
                    } => (
                        SpeculativePlan::Off,
                        Some(core_llm::BATCH_DRAFT_MODEL_UNSUPPORTED.into()),
                    ),
                    other => (other, resolution.fallback),
                };
                Ok(PreparedQwen35Slot {
                    orig_index: i,
                    opens_thinking,
                    prompt_ids,
                    multimodal,
                    geom: Qwen35BatchSlotGeom {
                        admitted_prompt,
                        max_new_tokens: req.max_new_tokens,
                        single_prefill_workspace,
                    },
                    requested_speculative,
                    resolved_plan,
                    resolution_fallback,
                })
            })();
            match res {
                Ok(slot) => prepared.push(slot),
                Err(error) => results.push((i, Err(error))),
            }
        }
        if let Some(vision) = &self.vision {
            if prepared.iter().any(|slot| slot.multimodal) {
                batch_geom.encoder_bytes = vision.tower.load_bytes();
            }
        }
        Some((batch_geom, prepared, results))
    }

    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(crate) fn proof_qwen4_throughput(&self, reqs: &[TextLlmRequest]) {
        let idx: Vec<_> = (0..reqs.len()).collect();
        let results = self.generate_qwen35_batch(
            self.qwen35_model().unwrap(),
            reqs,
            &idx,
            &mut |_, _| {},
            crate::decode::BatchExactness::Throughput,
        );
        assert_eq!(results.len(), reqs.len());
        for (_, result) in results {
            assert_eq!(result.unwrap().0.decode.unwrap().path, "continuous");
        }
    }

    fn generate_qwen35_batch(
        &self,
        model: &Qwen35Model,
        reqs: &[TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
        exactness: crate::decode::BatchExactness,
    ) -> Qwen35BatchResults {
        let _small_pieces = self.offload_policy.is_sequential().then(SmallPieces::begin);
        let Some((batch_geom, prepared, mut results)) =
            self.prepare_qwen35_batch(model, reqs, indices)
        else {
            return Vec::new();
        };
        let max_context = self.descriptor.capabilities.max_context_tokens;
        if prepared.len() < 2 {
            return results;
        }
        let available = match request_available_memory_for_devices(&self.model.all_devices()) {
            Ok(bytes) => bytes,
            Err(error) => {
                for p in &prepared {
                    results.push((p.orig_index, Err(clone_core_error(&error))));
                }
                return results;
            }
        };
        let slot_geoms: Vec<Qwen35BatchSlotGeom> = prepared.iter().map(|p| p.geom).collect();
        let max_depth = prepared
            .iter()
            .filter_map(|p| p.resolved_plan.depth())
            .max()
            .unwrap_or(0) as usize;
        let any_mtp = prepared.iter().any(|p| {
            matches!(
                p.resolved_plan,
                SpeculativePlan::Run {
                    proposer: SpeculativeProposer::Mtp,
                    ..
                }
            )
        });
        let block_draft_bytes_per_slot = self
            .block_draft
            .as_ref()
            .map(|bd| {
                prepared
                    .iter()
                    .filter_map(|p| match p.resolved_plan {
                        SpeculativePlan::Run {
                            proposer: SpeculativeProposer::BlockDraft,
                            depth,
                        } => bd.model.config().request_bytes(
                            p.geom.admitted_prompt,
                            p.geom.max_new_tokens,
                            depth as usize,
                            batch_geom.kv_element_bytes,
                        ),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        let spec_cfg = Qwen35BatchSpeculativeConfig {
            verify_width: 1 + max_depth,
            mtp_kv_per_token_bytes: if any_mtp {
                self.mtp
                    .as_ref()
                    .and_then(|mtp| mtp.kv_per_token_bytes(model.config()))
                    .unwrap_or(0)
            } else {
                0
            },
            block_draft_bytes_per_slot,
        };
        let allow_drop_speculation = prepared
            .iter()
            .filter(|p| p.resolved_plan != SpeculativePlan::Off)
            .all(|p| p.requested_speculative == core_llm::Speculative::Auto);

        let potential_available = {
            let prefix = self.prefix_cache();
            available.saturating_add(prefix.resident_bytes())
        };
        let (mut max_batch, mut spec_enabled) = select_qwen35_batch_speculative_plan(
            batch_geom,
            &slot_geoms,
            potential_available,
            spec_cfg,
            allow_drop_speculation,
        );
        if max_batch >= 2 {
            let target_peak = if spec_enabled {
                qwen35_batch_speculative_peak_bytes(batch_geom, &slot_geoms, max_batch, spec_cfg)
            } else {
                qwen35_batch_peak_bytes(batch_geom, &slot_geoms, max_batch)
            };
            if let Some(peak) = target_peak {
                let reclaimed_avail = self.prefix_cache().reclaim_for(peak, available);
                (max_batch, spec_enabled) = select_qwen35_batch_speculative_plan(
                    batch_geom,
                    &slot_geoms,
                    reclaimed_avail,
                    spec_cfg,
                    allow_drop_speculation,
                );
            }
        }
        // Tight memory: clamp cleanly down to B=1 and let `TextLlm::generate` run each slot individually.
        if max_batch < 2 {
            return results;
        }
        let dropped_for_memory = max_depth > 0 && !spec_enabled;
        let max_verify_width = if spec_enabled && max_depth > 0 {
            1 + max_depth
        } else {
            0
        };

        let request_span = RequestSpan::begin();
        let thinking_active = self.descriptor.capabilities.supports_thinking;
        let halts: Vec<std::cell::Cell<bool>> = (0..prepared.len())
            .map(|_| std::cell::Cell::new(false))
            .collect();
        let should_stop_closures: Vec<_> = halts.iter().map(|h| move || h.get()).collect();

        let mut json_masks: Vec<Option<JsonMask<'_>>> = prepared
            .iter()
            .map(|p| {
                let req = &reqs[p.orig_index];
                req.constraint
                    .as_ref()
                    .map(|c| self.json_mask_for_request(c, req, p.opens_thinking))
            })
            .collect();

        let mut pipelines: Vec<TextPipeline<'_>> = prepared
            .iter()
            .map(|p| {
                let req = &reqs[p.orig_index];
                let segmenter = self.thinking_segmenter(p.opens_thinking);
                let tool_seg = self.tool_segmenter(req);
                let stop_matcher = StopMatcher::new(req.stop.iter().cloned());
                TextPipeline::new(&self.tokenizer, segmenter, tool_seg, stop_matcher)
            })
            .collect();

        let resident_mtp = self.mtp.as_ref();
        let resident_block_draft = self.block_draft.as_ref();
        let slots: Vec<crate::decode::continuous::HybridContinuousSlot<'_>> = prepared
            .iter()
            .zip(json_masks.iter_mut())
            .enumerate()
            .map(|(slot_idx, (p, mask_opt))| {
                let req = &reqs[p.orig_index];
                let stop_active = !req.stop.is_empty();
                let prompt_ids = p.prompt_ids.clone();
                let multimodal = p.multimodal;
                let max_new_tokens = req.max_new_tokens;
                let orig_messages = &req.messages;
                let active_plan = if spec_enabled {
                    p.resolved_plan
                } else {
                    SpeculativePlan::Off
                };
                let enable_lookup_cascade = req.speculative_or(self.speculative_default)
                    == core_llm::Speculative::Auto
                    && self
                        .descriptor
                        .capabilities
                        .proposer(SpeculativeProposer::PromptLookup)
                        .is_some();
                let prefill: crate::decode::continuous::HybridPrefillFn<'_> = if multimodal {
                    Box::new(move |m, pool| {
                        let mm = self
                            .prepare_multimodal(&prompt_ids, orig_messages)
                            .map_err(crate::decode::continuous::HybridPrefillError::Core)?;
                        validate_context_window(max_context, mm.expanded_ids.len(), max_new_tokens)
                            .map_err(crate::decode::continuous::HybridPrefillError::Core)?;
                        let mut cache = if max_verify_width > 1 {
                            m.new_paged_cache_with_checkpoints(pool.clone(), max_verify_width)
                        } else {
                            m.new_paged_cache(pool.clone())
                        };
                        cache.set_prompt_ids(&mm.expanded_ids);
                        let (t, h, w, delta) = &mm.positions;
                        let pos = [t.as_slice(), h.as_slice(), w.as_slice()];
                        match active_plan {
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::Mtp,
                                depth,
                            } => {
                                let mtp = resident_mtp.ok_or_else(|| {
                                    crate::decode::continuous::HybridPrefillError::Backend(
                                        crate::error::Error::Msg(
                                            "MTP head not loaded for batched speculation".into(),
                                        ),
                                    )
                                })?;
                                let (logits, prompt_hidden) = m
                                    .prefill_from_embeds_deepstack_with_hidden(
                                        &mm.embeds,
                                        pos,
                                        &mut cache,
                                        &mm.visual_pos_mask,
                                        &mm.deepstack,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut proposer = MtpProposer::new(mtp);
                                proposer
                                    .warm_multimodal(&mm.embeds, &prompt_hidden, pos)
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let rows = prompt_hidden.dim(1).map_err(|e| {
                                    crate::decode::continuous::HybridPrefillError::Backend(e.into())
                                })?;
                                let last_hidden = prompt_hidden
                                    .narrow(1, rows - 1, 1)
                                    .and_then(|t| t.force_contiguous())
                                    .map_err(|e| {
                                        crate::decode::continuous::HybridPrefillError::Backend(
                                            e.into(),
                                        )
                                    })?;
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: mm.expanded_ids,
                                    position_delta: *delta,
                                    last_hidden: Some(last_hidden),
                                    proposer: crate::decode::continuous::HybridSlotProposer::Mtp {
                                        proposer,
                                        depth: depth as usize,
                                    },
                                })
                            }
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::BlockDraft,
                                depth,
                            } => {
                                let bd = resident_block_draft.ok_or_else(|| {
                                    crate::decode::continuous::HybridPrefillError::Backend(
                                        crate::error::Error::Msg(BLOCK_DRAFT_NOT_LOADED.into()),
                                    )
                                })?;
                                let tap_layers = bd.model.config().target_layer_ids.clone();
                                let keep = bd.model.config().context_rows();
                                let (logits, tapped) = m
                                    .prefill_tapped_from_embeds_deepstack(
                                        &mm.embeds,
                                        pos,
                                        &mut cache,
                                        &mm.visual_pos_mask,
                                        &mm.deepstack,
                                        &tap_layers,
                                        keep,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut proposer =
                                    crate::decode::BlockDraftProposer::new(&bd.model, m)
                                        .with_shadow_head(bd.shadow_head.as_ref());
                                proposer.set_rope_delta(*delta);
                                crate::decode::Proposer::warm(
                                    &mut proposer,
                                    &mm.expanded_ids,
                                    Some(&tapped),
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let lookup_cascade = enable_lookup_cascade
                                    .then(|| core_llm::SuffixAutomaton::from_tokens(&mm.expanded_ids));
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: mm.expanded_ids,
                                    position_delta: *delta,
                                    last_hidden: None,
                                    proposer:
                                        crate::decode::continuous::HybridSlotProposer::BlockDraft {
                                            proposer: Box::new(proposer),
                                            tap_layers,
                                            depth: depth as usize,
                                            lookup_cascade,
                                        },
                                })
                            }
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::PromptLookup,
                                depth,
                            } => {
                                let logits = m
                                    .decode_logits_from_embeds_deepstack(
                                        &mm.embeds,
                                        pos,
                                        &mut cache,
                                        &mm.visual_pos_mask,
                                        &mm.deepstack,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: mm.expanded_ids,
                                    position_delta: *delta,
                                    last_hidden: None,
                                    proposer:
                                        crate::decode::continuous::HybridSlotProposer::PromptLookup {
                                            proposer: NgramProposer::default(),
                                            depth: depth as usize,
                                        },
                                })
                            }
                            _ => {
                                let logits = m
                                    .decode_logits_from_embeds_deepstack(
                                        &mm.embeds,
                                        pos,
                                        &mut cache,
                                        &mm.visual_pos_mask,
                                        &mm.deepstack,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: mm.expanded_ids,
                                    position_delta: *delta,
                                    last_hidden: None,
                                    proposer: crate::decode::continuous::HybridSlotProposer::None,
                                })
                            }
                        }
                    })
                } else {
                    Box::new(move |m, pool| {
                        let mut cache = if max_verify_width > 1 {
                            m.new_paged_cache_with_checkpoints(pool.clone(), max_verify_width)
                        } else {
                            m.new_paged_cache(pool.clone())
                        };
                        cache.set_prompt_ids(&prompt_ids);
                        let ids = input_ids(&prompt_ids, m.device())
                            .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                        match active_plan {
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::Mtp,
                                depth,
                            } => {
                                let mtp = resident_mtp.ok_or_else(|| {
                                    crate::decode::continuous::HybridPrefillError::Backend(
                                        crate::error::Error::Msg(
                                            "MTP head not loaded for batched speculation".into(),
                                        ),
                                    )
                                })?;
                                let (logits, prompt_hidden) = m
                                    .prefill_with_hidden(&ids, &mut cache, 0)
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut proposer = MtpProposer::new(mtp);
                                crate::decode::Proposer::warm(
                                    &mut proposer,
                                    &prompt_ids,
                                    Some(&prompt_hidden),
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let rows = prompt_hidden.dim(1).map_err(|e| {
                                    crate::decode::continuous::HybridPrefillError::Backend(e.into())
                                })?;
                                let last_hidden = prompt_hidden
                                    .narrow(1, rows - 1, 1)
                                    .and_then(|t| t.force_contiguous())
                                    .map_err(|e| {
                                        crate::decode::continuous::HybridPrefillError::Backend(
                                            e.into(),
                                        )
                                    })?;
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: prompt_ids,
                                    position_delta: 0,
                                    last_hidden: Some(last_hidden),
                                    proposer: crate::decode::continuous::HybridSlotProposer::Mtp {
                                        proposer,
                                        depth: depth as usize,
                                    },
                                })
                            }
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::BlockDraft,
                                depth,
                            } => {
                                let bd = resident_block_draft.ok_or_else(|| {
                                    crate::decode::continuous::HybridPrefillError::Backend(
                                        crate::error::Error::Msg(BLOCK_DRAFT_NOT_LOADED.into()),
                                    )
                                })?;
                                let tap_layers = bd.model.config().target_layer_ids.clone();
                                let keep = bd.model.config().context_rows();
                                let (logits, tapped) = m
                                    .forward_tapped(
                                        &ids,
                                        &mut cache,
                                        0,
                                        &tap_layers,
                                        keep,
                                        crate::decode::step::LogitsScope::Last,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut proposer =
                                    crate::decode::BlockDraftProposer::new(&bd.model, m)
                                        .with_shadow_head(bd.shadow_head.as_ref());
                                crate::decode::Proposer::warm(
                                    &mut proposer,
                                    &prompt_ids,
                                    Some(&tapped),
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let lookup_cascade = enable_lookup_cascade
                                    .then(|| core_llm::SuffixAutomaton::from_tokens(&prompt_ids));
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: prompt_ids,
                                    position_delta: 0,
                                    last_hidden: None,
                                    proposer:
                                        crate::decode::continuous::HybridSlotProposer::BlockDraft {
                                            proposer: Box::new(proposer),
                                            tap_layers,
                                            depth: depth as usize,
                                            lookup_cascade,
                                        },
                                })
                            }
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::PromptLookup,
                                depth,
                            } => {
                                let logits = m
                                    .decode_logits(&ids, &mut cache, 0)
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: prompt_ids,
                                    position_delta: 0,
                                    last_hidden: None,
                                    proposer:
                                        crate::decode::continuous::HybridSlotProposer::PromptLookup {
                                            proposer: NgramProposer::default(),
                                            depth: depth as usize,
                                        },
                                })
                            }
                            _ => {
                                let logits = m
                                    .decode_logits(&ids, &mut cache, 0)
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                Ok(crate::decode::continuous::PrefilledHybridSlot {
                                    cache,
                                    logits,
                                    history: prompt_ids,
                                    position_delta: 0,
                                    last_hidden: None,
                                    proposer: crate::decode::continuous::HybridSlotProposer::None,
                                })
                            }
                        }
                    })
                };
                crate::decode::continuous::HybridContinuousSlot {
                    request: crate::decode::BatchRequest {
                        prompt_ids: p.prompt_ids.clone(),
                        sampling: SamplingParams::from(&req.sampling),
                        seed: req.seed,
                        max_new_tokens: req.max_new_tokens as usize,
                        stop_tokens: self.stop_tokens.clone(),
                    },
                    prompt_len: p.geom.admitted_prompt,
                    cancel: req.cancel.clone(),
                    constraint: mask_opt
                        .as_mut()
                        .map(|m| m as &mut dyn RewindableConstraintMask),
                    should_stop: stop_active
                        .then_some(&should_stop_closures[slot_idx] as &dyn Fn() -> bool),
                    prefill,
                }
            })
            .collect();

        let config = crate::decode::ContinuousConfig {
            max_batch,
            block_size: BATCH_BLOCK_SIZE,
            exactness,
        };
        let _progress = core_llm::install_generation_batch_progress(
            prepared.iter().map(|p| reqs[p.orig_index].progress.clone()),
        );
        let outputs = crate::decode::continuous::generate_continuous_qwen35_slots(
            model,
            slots,
            &config,
            &crate::decode::CancelFlag::new(),
            &mut |b, event| {
                if let StreamEvent::Token { id, step } = event {
                    let orig = prepared[b].orig_index;
                    pipelines[b].push(id as u32, step, &halts[b], &mut |e| on_event(orig, e));
                }
            },
        );
        let outputs = match outputs {
            Ok(outputs) => outputs,
            Err(error) => {
                let core = to_core(error);
                for p in &prepared {
                    results.push((p.orig_index, Err(clone_core_error(&core))));
                }
                return results;
            }
        };
        let _ = sync_device(self.model.device());
        let fused_path = request_span.fused_primitives().path_report();
        let nvfp4 = request_span.nvfp4_projections();
        let nvfp4_path = core_llm::PathReport {
            path: nvfp4.label().to_string(),
            reason: nvfp4.cublaslt_reason.map(str::to_string),
        };

        for ((p, (pipeline, halt)), slot_res) in prepared
            .iter()
            .zip(pipelines.into_iter().zip(&halts))
            .zip(outputs)
        {
            let out = match slot_res {
                Ok(out) => out,
                Err(crate::decode::continuous::HybridPrefillError::Core(error)) => {
                    results.push((p.orig_index, Err(error)));
                    continue;
                }
                Err(crate::decode::continuous::HybridPrefillError::Backend(error)) => {
                    results.push((p.orig_index, Err(to_core(error))));
                    continue;
                }
            };
            let req = &reqs[p.orig_index];
            let stop_active = !req.stop.is_empty();
            let tools_active = self.descriptor.capabilities.supports_tools && !req.tools.is_empty();
            let (streamed, thinking_buf, tool_seg) =
                pipeline.finish(halt, stop_active, &mut |e| on_event(p.orig_index, e));
            let text_res = if stop_active || thinking_active || tools_active {
                Ok(streamed)
            } else {
                let ids: Vec<u32> = out.output.tokens.iter().map(|&t| t as u32).collect();
                self.tokenizer.decode(&ids, true)
            };
            let text = match text_res {
                Ok(text) => text,
                Err(error) => {
                    results.push((p.orig_index, Err(error)));
                    continue;
                }
            };
            let tool_calls = tool_seg.map(|mut ts| ts.take_calls()).unwrap_or_default();
            let finish = if halt.get() {
                CoreFinish::Stop
            } else {
                map_finish(out.output.finish_reason)
            };
            let usage = Usage {
                prompt_tokens: out.prompt_len as u32,
                generated_tokens: out.output.tokens.len() as u32,
            };
            let kv_report = self.kv_cache_plan(
                req.kv_compression,
                out.prompt_len as u64,
                req.max_new_tokens,
                max_batch as u64,
                p.multimodal,
            );
            let extra_fallbacks: Vec<String> = p.resolution_fallback.iter().cloned().collect();
            let decode_report = self.continuous_decode_report(
                req,
                ContinuousReportSpec {
                    path: "continuous",
                    kv_cache: "paged",
                    constrained: req.constraint.is_some(),
                    prompt_len: out.prompt_len,
                    generated_tokens: out.output.tokens.len(),
                    target_forwards: out.target_forwards,
                    prefill_forwards: out.prefill_forwards,
                    verify_steps: out.verify_steps,
                    multimodal: p.multimodal,
                    fused_path: fused_path.clone(),
                    nvfp4_path: nvfp4_path.clone(),
                    proposer: out.proposer,
                    draft_tokens: out.draft_depth,
                    proposed_tokens: out.proposed_tokens,
                    accepted_tokens: out.accepted_tokens,
                    draft_time: out.draft_time,
                    lookup_cascade_steps: out.lookup_cascade_steps,
                    lookup_cascade_accepted: out.lookup_cascade_accepted,
                    extra_fallbacks,
                    dropped_for_memory: dropped_for_memory
                        && p.resolved_plan != SpeculativePlan::Off,
                },
            );
            let mtp = (decode_report.proposer == ProposerKind::Mtp).then_some(core_llm::MtpStats {
                proposed_tokens: decode_report.proposed_tokens as u32,
                accepted_tokens: decode_report.accepted_tokens as u32,
                target_forwards: decode_report.target_forwards as u32,
            });
            let resolved_seed = out
                .resolved_seed
                .unwrap_or_else(|| req.seed.unwrap_or_else(crate::decode::stream::default_seed));
            on_event(
                p.orig_index,
                CoreEvent::Done {
                    finish_reason: finish,
                    usage,
                },
            );
            results.push((
                p.orig_index,
                Ok((
                    TextLlmOutput {
                        text,
                        thinking: (!thinking_buf.is_empty()).then_some(thinking_buf),
                        tool_calls,
                        usage,
                        mtp,
                        timings: None,
                        decode: Some(decode_report),
                        kv_cache: Some(kv_report),
                        finish_reason: Some(finish),
                        commentary: None,
                        assistant_messages: Vec::new(),
                        policy_trace: None,
                    },
                    BatchExecutionMeta {
                        resolved_seed,
                        prompt_len: out.prompt_len,
                    },
                )),
            ));
        }
        results
    }
}
