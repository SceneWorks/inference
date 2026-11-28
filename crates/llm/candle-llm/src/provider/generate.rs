//! [`LlamaProvider`](super::LlamaProvider)'s text-generation contract (sc-27302): the
//! `TextLlm` implementation — request validation and admission, prompt rendering, the decode
//! routes, streaming, tool-call and reasoning channels — and the request report it returns.

use super::*;

/// Run a piece of answer-channel text through the tool-call segmenter when active, returning the
/// plain-content runs to stream (tool-call blocks lifted out + parsed into [`ToolCallSegmenter`]).
/// With no segmenter the text passes straight through, so the non-tools path is byte-identical to
/// before.
pub(super) fn tool_pieces(seg: &mut Option<ToolCallSegmenter>, text: &str) -> Vec<String> {
    match seg {
        Some(ts) => ts.push(text),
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

impl LlamaProvider {
    pub(super) fn render_request(
        &self,
        req: &TextLlmRequest,
        messages: &[Message],
    ) -> CoreResult<(String, Vec<i32>)> {
        let prompt = self.template.render_with(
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
        let prompt_ids: Vec<i32> = self
            .tokenizer
            .encode(&prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect();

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
        self.model
            .device()
            .synchronize()
            .map_err(|error| to_core(error.into()))
    }

    fn validate(&self, req: &TextLlmRequest) -> CoreResult<()> {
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
            adapter: self.adapter_identity.clone(),
            ..self.load_record.report()
        })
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
    }
}

/// Retry flags for `auto` request admission (SW-7200 / SW-7237): clamp adaptive depth growth
/// headroom before withdrawing a resident block draft or draft model on tight-memory requests.
#[derive(Clone, Copy, Debug, Default)]
struct AutoResolveFlags {
    block_draft_withheld: bool,
    draft_model_withheld: bool,
    clamp_adaptive_depth: bool,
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
    ) -> core_llm::AutoSpeculativePlan {
        let has_mtp = matches!(&self.model, Decoder::Qwen35(_)) && self.mtp.is_some();
        let has_block = matches!(&self.model, Decoder::Qwen35(_)) && self.block_draft.is_some();
        let has_draft = self.draft.is_some();
        plan.candidates.retain(|c| match c.proposer {
            ProposerKind::Mtp => has_mtp,
            ProposerKind::BlockDraft => has_block,
            ProposerKind::DraftModel => has_draft,
            ProposerKind::PromptLookup | ProposerKind::None => true,
        });
        if !plan
            .candidates
            .iter()
            .any(|c| c.proposer == ProposerKind::None)
        {
            plan.candidates.push(core_llm::AutoCandidate::plain());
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
    ) -> CoreResult<TextLlmOutput> {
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
        // The load's CUDA-graph policy (sc-24139) governs everything this request does on this
        // thread — admission's workspace pricing, wrapping the step model, the runner's switch —
        // and the report says which switch it ran under.
        // A provider built from parts (no load settled a policy) takes its model's device's
        // default — never the default of the device this process would select (sc-24446: a CPU
        // model in a CUDA build would otherwise price graph memory it can never capture).
        let policy = self.load_record.cuda_graphs.unwrap_or_else(|| {
            crate::decode::graph::cuda_graphs_default_for(self.model.device().is_cuda())
        });
        let _cuda_graphs_scope = crate::decode::cuda_graphs_scope(Some(policy));
        let cuda_graphs_on = cuda_graphs_enabled();

        // Multimodal (Qwen-VL + image/video content): replace image/video blocks with the Qwen-VL
        // placeholder text so the (vision-free) chat template renders the vision framing
        // (`<|vision_start|><|image_pad|><|vision_end|>` per image; the per-frame Text–Timestamp-
        // Alignment string per video). The visuals are encoded + spliced after tokenizing. Text-only
        // requests are unchanged.
        let temporal_patch = self
            .vision
            .as_ref()
            .map(|v| v.processor.temporal_patch_size)
            .unwrap_or(2);
        let (images, videos): (Vec<&ImageRef>, Vec<&VideoRef>) = match &self.vision {
            Some(_) => (collect_images(&req.messages), collect_videos(&req.messages)),
            None => (Vec::new(), Vec::new()),
        };
        let multimodal = !images.is_empty() || !videos.is_empty();
        // Gemma 4 multimodal (sc-18772): its own marker substitution and prefill, taken whenever
        // this is a Gemma 4 checkpoint with front-ends AND the request actually carries a visual or
        // a clip. `validate` has already rejected a modality this checkpoint does not ship.
        let gemma4_mm_request = self.gemma4.is_some()
            && (!collect_images(&req.messages).is_empty()
                || !collect_audio(&req.messages).is_empty());
        let substituted;
        let messages: &[Message] = if gemma4_mm_request {
            substituted = substitute_gemma4_placeholders(&req.messages)?;
            &substituted
        } else if multimodal {
            substituted = substitute_vision_placeholders(&req.messages, temporal_patch)?;
            &substituted
        } else {
            &req.messages
        };

        // Render the conversation and tokenize. The template already includes BOS, so encode without
        // auto special tokens. `enable_thinking` flows into the template kwarg so a no-think
        // (Disabled) request injects the model's closed `<think></think>` generation prompt; Auto
        // omits the kwarg (template default).
        let (prompt, prompt_ids) = self.render_request(req, messages)?;

        // Price the request before image/video preprocessing or any model forward allocates native
        // tensors. The visual geometry path is pure integer math over request dimensions.
        let (visual_tokens, vision_workspace) = match &self.vision {
            Some(vision) if multimodal => vision.estimate_workspace(&images, &videos)?,
            _ => (0, 0),
        };
        let vision_workspace = vision_workspace
            .checked_add(request_media_workspace_bytes(&req.messages)?)
            .ok_or_else(|| CoreError::InvalidRequest("media workspace overflow".into()))?;
        let replaced_visual_placeholders =
            self.vision
                .as_ref()
                .filter(|_| multimodal)
                .map_or(0, |vision| {
                    prompt_ids
                        .iter()
                        .filter(|&&id| id == vision.image_token_id || id == vision.video_token_id)
                        .count()
                });
        let admitted_prompt = prompt_ids
            .len()
            .checked_sub(replaced_visual_placeholders)
            .and_then(|n| n.checked_add(visual_tokens))
            .ok_or_else(|| CoreError::InvalidRequest("expanded prompt geometry overflow".into()))?;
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
        let speculative = req.speculative_or(self.speculative_default);
        // The engine gets the option itself: under `auto` it runs the shared adaptive speculative
        // controller (SW-F357 / SW-7237); an explicit `{proposer, depth}` runs as asked.
        let requested_speculative = speculative;
        let (plan, mut fallbacks, mut adaptive_plan) = if speculative == core_llm::Speculative::Auto
        {
            let raw_plan = core_llm::resolve_auto_candidates(
                &self.descriptor.capabilities,
                core_llm::AutoCandidateContext {
                    auto_prefers_block_draft: !flags.block_draft_withheld
                        && self.auto_prefers_block_draft(),
                    block_draft_withheld: flags.block_draft_withheld,
                    draft_model_withheld: flags.draft_model_withheld,
                    draft_context: self.draft_context(),
                    prompt_tokens: admitted_prompt,
                    max_new_tokens: req.max_new_tokens,
                },
            );
            let filtered = self.filter_auto_plan(raw_plan);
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
            let fb: Vec<String> = flags
                .block_draft_withheld
                .then(|| core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED.to_string())
                .into_iter()
                .chain(resolution.fallback)
                .collect();
            (resolution.plan, fb, None)
        };
        // Which loop decodes this request (sc-24140): decided once, so admission prices the
        // cache and graphs that loop will actually hold.
        let (mut route, route_fallback) = self.decode_route(plan);
        fallbacks.extend(route_fallback);
        // Bound adaptive depth growth by CUDA graph runner capture ceiling (when enabled) and
        // by admission headroom.
        let graph_depth_cap = if cuda_graphs_on {
            (GraphRunner::<Qwen35Model>::MAX_CAPTURED_TOKENS.saturating_sub(1)) as u32
        } else {
            u32::MAX
        };
        let adaptive_ceiling = if let Some(ref ap) = adaptive_plan {
            if flags.clamp_adaptive_depth || route.drafts() == 0 {
                route.drafts()
            } else {
                ap.max_depth().min(graph_depth_cap).max(route.drafts())
            }
        } else {
            route.drafts()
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
                bytes.checked_add(tree_request_bytes(
                    &self.model,
                    admission_route.proposer(),
                    admission_route.drafts(),
                    tree_rows,
                    admitted_prompt,
                    req.max_new_tokens,
                    self.tree_tap_width(admission_route.proposer()),
                )?)
            })
            .ok_or_else(|| CoreError::InvalidRequest("request memory estimate overflow".into()))?;
        // The cross-turn prefix cache (sc-24437 / SW-F356) serves the engine's text routes. It
        // keys on token ids, which cannot tell two images (or clips) behind the same placeholder
        // ids apart — a multimodal prompt neither reads nor feeds it — and the reference loop is
        // the parity oracle, which always prefills cold; the report names either.
        let checkpoint_policy = req.prefix_checkpoints_or(self.prefix_checkpoints_default);
        let mut checkpoint_fallbacks: Vec<String> = Vec::new();
        let prefix_on = self.prefix_cache().budget_bytes() > 0;
        let prefix_route = !multimodal && !gemma4_mm_request && route != DecodeRoute::Reference;
        let (mut prefix_path, mut prefix_reason) =
            match core_llm::prefix_path_before_lookup(prefix_on, multimodal || gemma4_mm_request) {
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
        let prefix_store = prefix_on && prefix_route;
        let boundary_candidates = if prefix_store {
            let (cands, doc_unaligned) =
                self.resolve_boundary_candidates(messages, req, &prompt_ids, checkpoint_policy);
            if doc_unaligned {
                checkpoint_fallbacks.push(PREFIX_DOCUMENT_UNALIGNED.to_string());
            }
            cands
        } else {
            BoundaryCandidates::default()
        };
        let adapter_key_owned =
            core_llm::prefix::prefix_adapter_key(self.adapter_identity.as_ref());
        let adapter_key = adapter_key_owned.as_deref();
        let reuse_mode = match &self.model {
            Decoder::Causal(_) => PrefixReuse::AnyPrefix,
            Decoder::Qwen35(_) => PrefixReuse::WholeEntry,
        };
        let build_plan = |prefix: &PrefixCache, reused: usize| {
            let plan = core_llm::plan_prefix_boundaries_with_exact(
                prompt_ids.len(),
                reused,
                reuse_mode,
                checkpoint_policy,
                boundary_candidates,
                NearTailConfig::default(),
                |pos| {
                    pos <= prompt_ids.len()
                        && prefix.contains_exact_for_adapter(adapter_key, &prompt_ids[..pos])
                },
            );
            let mut items = Vec::with_capacity(plan.captures.len() + 1);
            for &b in &plan.captures {
                let bytes = self.boundary_snapshot_bytes(b, prefix_mtp).ok_or_else(|| {
                    CoreError::InvalidRequest("prefix snapshot estimate overflow".into())
                })?;
                items.push((b, bytes));
            }
            if reuse_mode == PrefixReuse::AnyPrefix && !prompt_ids.is_empty() {
                let conv_bytes = self
                    .prefix_snapshot_bytes(
                        prompt_ids.len().saturating_add(req.max_new_tokens as usize),
                        None,
                        false,
                    )
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("prefix snapshot estimate overflow".into())
                    })?;
                items.push((
                    PlannedBoundary {
                        position: prompt_ids.len(),
                        kind: PrefixKind::Conversation,
                        protected: false,
                    },
                    conv_bytes,
                ));
            }
            Ok::<_, CoreError>((plan, items))
        };
        let available = request_available_memory(self.model.device())?;
        let (boundary_plan, planned_with_costs, planned_admission) = if prefix_store {
            let mut prefix = self.prefix_cache();
            let hit = prefix.peek_match_for_adapter(adapter_key, &prompt_ids, prefix_mtp);
            let match_idx = hit.map(|(idx, _)| idx);
            let peeked_reused = hit.map_or(0, |(_, len)| len);
            let (mut plan, mut items) = build_plan(&prefix, peeked_reused)?;
            // Held prefix-cache entries are reclaimable memory (E7): a request that would not fit
            // evicts them least-recently-used first while pinning the matched hit entry against
            // optional snapshot eviction.
            let adm = prefix.admit_planned_for(
                required,
                &items,
                available,
                PrefixPlannedContext {
                    prompt: Some(&prompt_ids),
                    adapter_key,
                    keep_match: match_idx,
                    promote_reused: plan.promote_reused,
                    conversation_reuse: Some(reuse_mode),
                },
            );
            let after_hit = prefix.peek_match_for_adapter(adapter_key, &prompt_ids, prefix_mtp);
            let reused_after = after_hit.map_or(0, |(_, len)| len);
            let final_adm = if reused_after < peeked_reused {
                let (new_plan, new_items) = build_plan(&prefix, reused_after)?;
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
                            prompt: Some(&prompt_ids),
                            adapter_key,
                            keep_match: after_hit.map(|(idx, _)| idx),
                            promote_reused: plan.promote_reused,
                            conversation_reuse: Some(reuse_mode),
                        },
                    );
                    PlannedAdmission {
                        evicted_entries: adm.evicted_entries.saturating_add(second.evicted_entries),
                        ..second
                    }
                }
            } else {
                adm
            };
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
        if let Err(error) = core_llm::admit_request_memory_with_geometry(
            admitted_prompt,
            req.max_new_tokens,
            self.descriptor.capabilities.max_context_tokens,
            required.saturating_add(snapshot_bytes),
            planned_admission.admission.available,
        ) {
            // Under `auto`, first clamp adaptive depth growth headroom back to `recommended_depth`
            // so a tight request that previously fit is never refused for adaptive ceiling sizing;
            // then withdraw an un-admitted block draft or draft model and re-resolve cleanly.
            if requested_speculative == core_llm::Speculative::Auto
                && matches!(error, CoreError::RequestResourceExhausted(_))
                && adaptive_ceiling > route.drafts()
                && !flags.clamp_adaptive_depth
            {
                drop(_cuda_graphs_scope);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    AutoResolveFlags {
                        clamp_adaptive_depth: true,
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
                        clamp_adaptive_depth: false,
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
                        clamp_adaptive_depth: false,
                        ..flags
                    },
                );
            }
            return Err(error);
        }
        let mut prefix_hit = 0usize;
        let mut checkpoint_telemetry = CheckpointTelemetry {
            evicted_entries: checkpoint_evictions,
            fallbacks: checkpoint_fallbacks,
            ..CheckpointTelemetry::default()
        };

        self.model
            .device()
            .synchronize()
            .map_err(|e| to_core(e.into()))?;
        let generation_started = std::time::Instant::now();
        let request_span = RequestSpan::begin();
        // The reference loop's forwards are measured, not inferred (sc-24129).
        let counted = CountingDecode::new(&self.model);
        let mut extra_forwards = 0u64;

        // Encode + splice the visuals and compute M-RoPE positions (the placeholder-expanded prompt
        // becomes the effective sequence). `None` on the text-only path.
        let mm = if multimodal && !gemma4_mm_request {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            Some(self.prepare_multimodal(&prompt_ids, &req.messages)?)
        } else {
            None
        };
        let g4 = if gemma4_mm_request {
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
        };

        let config = GenerationConfig {
            max_new_tokens: req.max_new_tokens as usize,
            sampling: SamplingParams::from(&req.sampling),
            seed: req.seed,
            stop_tokens: self.stop_tokens.clone(),
        };
        // Structured-output constraint: build a JSON mask over the cached decode table.
        let constraint_starts_in_reasoning =
            self.descriptor.capabilities.supports_thinking && prompt_opens_thinking(&prompt);
        let mut json_mask = match &req.constraint {
            Some(constraint) => {
                let table = self
                    .constraint_table
                    .get_or_init(|| self.tokenizer.constraint_decode_table());
                Some(JsonMask::for_constraint(
                    constraint,
                    table,
                    self.stop_tokens.iter().map(|&i| i as u32),
                    constraint_starts_in_reasoning,
                ))
            }
            None => None,
        };

        let mut stop_matcher = StopMatcher::new(req.stop.iter().cloned());
        let stop_active = !stop_matcher.is_empty();
        let halt = std::cell::Cell::new(false);

        // A reasoning segmenter when the model advertises a thinking mode: it splits the decoded
        // stream into `<think>…</think>` reasoning vs answer (markers stripped) across the Thinking /
        // Content channels. `None` otherwise, so a non-thinking provider stays on the original
        // single-channel path (byte-identical streaming).
        let thinking_active = self.descriptor.capabilities.supports_thinking;
        let mut segmenter = thinking_active.then(ThinkingSegmenter::default);
        // Some chat templates open the reasoning block *in the prompt* (e.g. a Qwen3 generation
        // prompt ending `…<|im_start|>assistant\n<think>\n`), so the model generates inside the block
        // and only emits the closing `</think>`. Prime the segmenter into the Thinking channel by
        // feeding it that already-rendered opening marker (stripped, emits nothing); a Disabled
        // request renders a *closed* `<think></think>`, so this correctly does not prime.
        if let Some(seg) = segmenter.as_mut() {
            if constraint_starts_in_reasoning {
                let _ = seg.push("<think>");
            }
        }
        // A tool-call segmenter when the request offers tools and the model's template renders them:
        // it lifts `<tool_call>` blocks out of the answer channel (markup excluded from the streamed
        // text) and parses them into structured calls (story 7636). `None` otherwise, so a no-tools
        // request flows straight through `tool_pieces` unchanged.
        let tools_active = self.descriptor.capabilities.supports_tools && !req.tools.is_empty();
        let mut tool_seg = tools_active.then(|| ToolCallSegmenter::new(&req.tools));
        // Reasoning text (Thinking channel) and the answer (Content channel), accumulated as the
        // segmenter releases each span; the answer becomes the result text when thinking is active.
        let mut thinking_buf = String::new();
        let mut streamed = String::new();
        // Contract token index over *emitted* events, not the raw decode step — stripped
        // `<think>`/`</think>` marker tokens produce no event, so this stays gap-free (and equals the
        // step in the common one-delta-per-token, non-thinking case).
        let mut emit_index = 0usize;
        let mut last_id = 0u32; // id of the last emitted token, for the flushed-tail events

        // Drive the internal loop; translate token-id events to contract text-delta events via
        // incremental detokenization (re-decode the running sequence, emit the new suffix). The
        // `IncrementalDetok` guard holds back lossy U+FFFD placeholders so a multi-byte character
        // split across BPE tokens streams intact (and never panics a mid-char slice) — sc-12452.
        // The segmenter (when active) splits each delta into reasoning vs answer.
        let tokenizer = &self.tokenizer;
        let mut mtp_stats = None;
        let mut engine_record: Option<DecodeRecord> = None;
        // The block draft a `block_draft` run proposed with (SW-F360 E8), named in the report.
        let mut decode_draft: Option<core_llm::DecodeDraft> = None;
        let phase_prefill;
        let phase_decode_started;
        let out = {
            let mut acc: Vec<u32> = Vec::new();
            let mut detok = IncrementalDetok::new();
            let mut sink = |ev: StreamEvent| {
                if let StreamEvent::Token { id, step } = ev {
                    let id = id as u32;
                    acc.push(id);
                    if let Ok(text) = tokenizer.decode(&acc, true) {
                        if let Some(delta) = detok.push(&text) {
                            let delta = delta.to_string();
                            match segmenter.as_mut() {
                                Some(seg) => {
                                    for span in seg.push(&delta) {
                                        match span.channel {
                                            // Reasoning streams straight out (markers already stripped).
                                            Channel::Thinking => {
                                                thinking_buf.push_str(&span.text);
                                                last_id = id;
                                                on_event(CoreEvent::Token {
                                                    id,
                                                    text: span.text,
                                                    index: emit_index,
                                                    channel: Channel::Thinking,
                                                });
                                                emit_index += 1;
                                            }
                                            // Answer text → tool segmenter (lifts out tool-call
                                            // blocks) → emit.
                                            Channel::Content => {
                                                for piece in tool_pieces(&mut tool_seg, &span.text)
                                                {
                                                    emit_content(
                                                        &piece,
                                                        id,
                                                        (&mut stop_matcher, &halt),
                                                        &mut streamed,
                                                        &mut emit_index,
                                                        &mut last_id,
                                                        &mut *on_event,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                None if tool_seg.is_some() || stop_active => {
                                    // No reasoning split, but tools are active: route the whole delta
                                    // through the tool segmenter (the answer is the only channel).
                                    for piece in tool_pieces(&mut tool_seg, &delta) {
                                        emit_content(
                                            &piece,
                                            id,
                                            (&mut stop_matcher, &halt),
                                            &mut streamed,
                                            &mut emit_index,
                                            &mut last_id,
                                            &mut *on_event,
                                        );
                                    }
                                }
                                None => {
                                    // Neither reasoning nor tools: the original single-channel path,
                                    // byte-identical to before either feature existed (raw `step`
                                    // index, no streamed accumulation).
                                    on_event(CoreEvent::Token {
                                        id,
                                        text: delta,
                                        index: step,
                                        channel: Channel::Content,
                                    });
                                }
                            }
                        }
                    }
                }
            };
            let should_stop = || halt.get();
            let should_stop_opt = stop_active.then_some(&should_stop as &dyn Fn() -> bool);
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
                let mut block_proposer = block.map(|b| BlockDraftProposer::new(&b.model, target));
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
                        // Multimodal: the fused-embedding / M-RoPE prefill is the caller's, into
                        // the engine's own step cache; an MTP predictor is warmed from the same
                        // fused rows; the continuation positions are shifted by `mrope_delta`
                        // inside the cache.
                        let capacity = m.expanded_ids.len().saturating_add(config.max_new_tokens);
                        let mut cache = target
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let (t, h, w, delta) = &m.positions;
                        let positions = [t.as_slice(), h.as_slice(), w.as_slice()];
                        let (logits, hidden) = match &tapped {
                            // The block draft's context reads the tapped rows of the fused
                            // prompt, under the MTP prefill's M-RoPE positions and DeepStack
                            // fusion; its own positions count the sequence (`rope_delta`).
                            Some(tapped) => target.prefill_tapped_from_embeds_deepstack(
                                &m.embeds,
                                positions,
                                &mut cache,
                                &m.visual_pos_mask,
                                &m.deepstack,
                                &tapped.layers,
                                tapped.keep,
                            ),
                            None => target.prefill_from_embeds_deepstack_with_hidden(
                                &m.embeds,
                                positions,
                                &mut cache,
                                &m.visual_pos_mask,
                                &m.deepstack,
                            ),
                        }
                        .map_err(to_core)?;
                        cache.set_rope_delta(*delta);
                        if let Some(proposer) = block_proposer.as_mut() {
                            proposer.set_rope_delta(*delta);
                        }
                        if let Some(proposer) = mtp_proposer.as_mut() {
                            proposer
                                .warm_multimodal(&m.embeds, &hidden, positions)
                                .map_err(to_core)?;
                        }
                        target
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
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
                        let run = generate_speculative_adaptive(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden: (speculative || block.is_some()).then_some(hidden),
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
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        target
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill;
                        phase_decode_started = decode_started;
                        run
                    }
                    None => {
                        // Text: prefill on top of the longest prefix the cross-turn cache
                        // restores (sc-24437) — its snapshot at the conversation boundary taken
                        // on the way — then the engine warms the proposer (an MTP head resumes
                        // from the head state stored at the restored boundary) and decodes.
                        target
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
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
                                .restore_with_diagnostic_for_adapter(
                                    adapter_key,
                                    &mut cache,
                                    &prompt_ids,
                                    speculative,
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
                        let mut prefill = None;
                        let mut decode_started = None;
                        let mut boundary = || -> crate::error::Result<()> {
                            target.device().synchronize()?;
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
                        let run = generate_speculative_adaptive(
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
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        target
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill.unwrap_or_else(|| generation_started.elapsed());
                        phase_decode_started =
                            decode_started.unwrap_or_else(std::time::Instant::now);
                        let captured = mtp_proposer
                            .as_mut()
                            .map_or_else(Vec::new, MtpProposer::take_captured_all);
                        if keep_prefix {
                            if let Err(e) = self.prefix_cache().record_checkpoint_store(
                                &mut checkpoint_telemetry,
                                |prefix| {
                                    prefix.store_checkpoints_for_adapter(
                                        adapter_key,
                                        &prompt_ids,
                                        &[],
                                        run.output.finish_reason,
                                        &cache,
                                        &kept_boundaries,
                                        snapshots,
                                        &captured,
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
                let proposer: &mut dyn Proposer = match draft_proposer.as_deref_mut() {
                    Some(draft) => draft,
                    None if route_proposer == ProposerKind::PromptLookup => &mut ngram_proposer,
                    None => &mut no_proposer,
                };
                let constraint = json_mask
                    .as_mut()
                    .map(|m| m as &mut dyn RewindableConstraintMask);
                // The CUDA-graph runner (sc-24134) wraps the model when the switch is on, as on
                // the MTP path. With device positions staged (sc-24441, the CUDA default) a dense
                // llama-family step is capturable and the runner replays it; a decoder on host
                // positions (`positions_host_scalar`), a MoE bank that cannot capture, or a device
                // or build the runner refuses runs every step eager, and the record names why.
                let graphs = GraphRunner::new(model);
                let stepper: &dyn StepModel<Cache = StepKvCache> = if cuda_graphs_enabled() {
                    &graphs
                } else {
                    model
                };
                let run = match (&mm, &g4) {
                    (Some(m), _) => {
                        // Qwen3-VL multimodal (sc-24446): the DeepStack / interleaved-M-RoPE
                        // prefill fills the engine's own step cache (the reference prefill's
                        // stack, `CausalLm::step_prefill_mrope_deepstack`), then the cache shifts
                        // the continuation's text positions by `mrope_delta` — on the host and the
                        // device-positions step alike — and the engine decodes with the plan's
                        // proposer over the image-expanded history, as on the hybrid. Admission
                        // above priced the expanded prompt from the visual geometry.
                        let capacity = m.expanded_ids.len().saturating_add(config.max_new_tokens);
                        let mut cache = model
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let (t, h, w, delta) = &m.positions;
                        let logits = model
                            .step_prefill_mrope_deepstack(
                                &m.embeds,
                                [t.as_slice(), h.as_slice(), w.as_slice()],
                                &mut cache,
                                &m.visual_pos_mask,
                                &m.deepstack,
                            )
                            .map_err(to_core)?;
                        cache.set_rope_delta(*delta);
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        let prefill = generation_started.elapsed();
                        let decode_started = std::time::Instant::now();
                        let run = generate_speculative_adaptive(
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
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill;
                        phase_decode_started = decode_started;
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
                        let available = request_available_memory(model.device())?;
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
                        let logits = model
                            .step_prefill_from_embeds(&m.embeds, &mut cache)
                            .map_err(to_core)?;
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        let prefill = generation_started.elapsed();
                        let decode_started = std::time::Instant::now();
                        let run = generate_speculative_adaptive(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden: None,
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
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill;
                        phase_decode_started = decode_started;
                        run
                    }
                    (None, None) => {
                        // Text: prefill on top of the longest prefix the cross-turn cache
                        // restores (sc-24437), decode, then keep a copy of the request's KV.
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        let capacity = prompt_ids.len().saturating_add(config.max_new_tokens);
                        let mut cache = model
                            .new_cache_for(
                                capacity + tree_extra_positions(provisioned_drafts, tree_workspace),
                                provisioned_drafts,
                            )
                            .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        let restore_outcome = if prefix_on && prefix_route {
                            self.prefix_cache()
                                .restore_with_diagnostic_for_adapter(
                                    adapter_key,
                                    &mut cache,
                                    &prompt_ids,
                                    false,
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
                            false,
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
                        let mut prefill = None;
                        let mut decode_started = None;
                        let mut boundary = || -> crate::error::Result<()> {
                            model.device().synchronize()?;
                            prefill = Some(generation_started.elapsed());
                            decode_started = Some(std::time::Instant::now());
                            Ok(())
                        };
                        let run = generate_speculative_adaptive(
                            stepper,
                            proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits: prefilled.logits,
                                hidden: None,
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
                            requested_speculative,
                            tree_rows,
                            adaptive_cfg.clone(),
                        )
                        .map_err(|e| self.request_error(e, prompt_len, req.max_new_tokens))?;
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
                        phase_prefill = prefill.unwrap_or_else(|| generation_started.elapsed());
                        phase_decode_started =
                            decode_started.unwrap_or_else(std::time::Instant::now);
                        if keep_prefix {
                            if let Err(e) = self.prefix_cache().record_checkpoint_store(
                                &mut checkpoint_telemetry,
                                |prefix| {
                                    prefix.store_checkpoints_for_adapter(
                                        adapter_key,
                                        &prompt_ids,
                                        &run.output.tokens,
                                        run.output.finish_reason,
                                        &cache,
                                        &kept_boundaries,
                                        Vec::new(),
                                        &[],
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
                        let first = model
                            .prefill_with_deepstack(
                                &m.embeds,
                                [t.as_slice(), h.as_slice(), w.as_slice()],
                                &mut *cache,
                                &m.visual_pos_mask,
                                &m.deepstack,
                            )
                            .map_err(to_core)?;
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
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
                        model
                            .device()
                            .synchronize()
                            .map_err(|e| to_core(e.into()))?;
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
                            let first = model
                                .decode_logits_from_embeds(&m.embeds, &mut *cache, 0)
                                .map_err(to_core)?;
                            counted.note_external_forward();
                            self.model
                                .device()
                                .synchronize()
                                .map_err(|e| to_core(e.into()))?;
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
                            self.model
                                .device()
                                .synchronize()
                                .map_err(|e| to_core(e.into()))?;
                            phase_prefill = prefill;
                            phase_decode_started = decode_started;
                            result
                        }
                        None => match &self.model {
                            Decoder::Qwen35(_) => {
                                self.model
                                    .device()
                                    .synchronize()
                                    .map_err(|e| to_core(e.into()))?;
                                let mut cache = self.model.make_cache();
                                let ids =
                                    input_ids(&prompt_ids, self.model.device()).map_err(to_core)?;
                                let first = counted.step(&ids, &mut *cache, 0).map_err(to_core)?;
                                self.model
                                    .device()
                                    .synchronize()
                                    .map_err(|e| to_core(e.into()))?;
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
                                self.model
                                    .device()
                                    .synchronize()
                                    .map_err(|e| to_core(e.into()))?;
                                phase_prefill = prefill;
                                phase_decode_started = decode_started;
                                result
                            }
                            Decoder::Causal(_) => {
                                let mut cache = self.model.make_cache();
                                let ids =
                                    input_ids(&prompt_ids, self.model.device()).map_err(to_core)?;
                                let first = counted.step(&ids, &mut *cache, 0).map_err(to_core)?;
                                self.model
                                    .device()
                                    .synchronize()
                                    .map_err(|e| to_core(e.into()))?;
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
                                self.model
                                    .device()
                                    .synchronize()
                                    .map_err(|e| to_core(e.into()))?;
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

        // End-of-generation tails, in pipeline order. First the reasoning segmenter's held-back
        // partial marker (it turned out not to begin a marker) as current-channel text — reasoning
        // straight out, answer through the tool segmenter; then the tool segmenter's own tail (a held
        // partial `<tool_call>` / an unterminated block surfaced as content).
        if let Some(seg) = segmenter.as_mut() {
            for span in seg.flush() {
                match span.channel {
                    Channel::Thinking => {
                        thinking_buf.push_str(&span.text);
                        on_event(CoreEvent::Token {
                            id: last_id,
                            text: span.text,
                            index: emit_index,
                            channel: Channel::Thinking,
                        });
                        emit_index += 1;
                    }
                    Channel::Content => {
                        for piece in tool_pieces(&mut tool_seg, &span.text) {
                            emit_content(
                                &piece,
                                last_id,
                                (&mut stop_matcher, &halt),
                                &mut streamed,
                                &mut emit_index,
                                &mut last_id,
                                &mut *on_event,
                            );
                        }
                    }
                }
            }
        }
        if let Some(ts) = tool_seg.as_mut() {
            for piece in ts.flush() {
                emit_content(
                    &piece,
                    last_id,
                    (&mut stop_matcher, &halt),
                    &mut streamed,
                    &mut emit_index,
                    &mut last_id,
                    &mut *on_event,
                );
            }
        }

        if stop_active && !halt.get() {
            let tail = stop_matcher.flush();
            if !tail.is_empty() {
                streamed.push_str(&tail);
                on_event(CoreEvent::Token {
                    id: last_id,
                    text: tail,
                    index: emit_index,
                    channel: Channel::Content,
                });
            }
        }

        // Result text: the streamed answer when thinking or tools are active (either means the
        // streamed channel is the authoritative answer, with reasoning / tool-call markup removed);
        // otherwise the original decode-all-tokens path (byte-identical to the no-feature case).
        // `streamed` accumulates only `IncrementalDetok`-released deltas, so it carries no
        // transient U+FFFD placeholders; a character truncated by end-of-generation is dropped
        // rather than surfaced as U+FFFD (sc-12452).
        // Reasoning and tool calls, if the model produced any, are reported separately (their markup
        // excluded from `text`).
        let text = if stop_active || thinking_active || tools_active {
            streamed
        } else {
            let gen_u32: Vec<u32> = out.tokens.iter().map(|&i| i as u32).collect();
            tokenizer.decode(&gen_u32, true)?
        };
        let thinking = (!thinking_buf.is_empty()).then_some(thinking_buf);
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
        on_event(CoreEvent::Done {
            finish_reason: finish,
            usage,
        });
        Ok(TextLlmOutput {
            timings: Some(GenerationTimings {
                prefill: phase_prefill,
                decode: phase_decode_started.elapsed(),
            }),
            text,
            thinking,
            tool_calls,
            usage,
            mtp: mtp_stats,
            decode: Some(core_llm::DecodeReport {
                draft: decode_draft,
                ..request_report(&decode_record, cuda_graphs_on, fallbacks)
            }),
            finish_reason: Some(finish),
            kv_cache: Some(kv_cache),
        })
    }
}

impl LlamaProvider {
    /// Whether `auto` runs this provider's resident block draft ahead of MTP (SW-7200): the
    /// decision recorded for this device's backend, the draft's format and the target's resident
    /// tier.
    pub(crate) fn auto_prefers_block_draft(&self) -> bool {
        self.auto_block_draft_key()
            .is_some_and(|(backend, format, resident)| {
                core_llm::auto_prefers_block_draft(backend, Some(format), resident)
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
}
