//! Streaming events and the generation result.

/// Token accounting for a generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Tokens in the (rendered + tokenized) prompt.
    pub prompt_tokens: u32,
    /// Tokens generated.
    pub generated_tokens: u32,
}

/// Per-request evidence from native MTP speculative decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpStats {
    /// Draft tokens proposed by the MTP head.
    pub proposed_tokens: u32,
    /// Proposed tokens accepted by target-model verification.
    pub accepted_tokens: u32,
    /// Target forward passes, including prompt prefill and verification passes.
    pub target_forwards: u32,
}

/// Synchronized native generation phase durations, distinct from time to first emitted token.
///
/// Prefill includes prompt conditioning (including visual encoding/fusion) and initial target and
/// MTP cache population. Decode includes generated-token sampling, target/draft/verification passes,
/// cache recovery and stream dispatch. Tokenization/template rendering and model loading are outside
/// these phases. Backends must evaluate/synchronize accelerator work at phase boundaries; otherwise
/// these measurements would describe submission time rather than completed work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenerationTimings {
    /// Completed prompt-conditioning and cache-initialization wall time.
    pub prefill: std::time::Duration,
    /// Completed generation-loop wall time after prefill.
    pub decode: std::time::Duration,
}

impl Usage {
    /// Total tokens processed (prompt + generated).
    pub fn total_tokens(&self) -> u32 {
        self.prompt_tokens + self.generated_tokens
    }
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// A stop / EOS token (or a stop string) ended generation.
    Stop,
    /// The `max_new_tokens` budget was reached.
    Length,
    /// Cancellation tripped mid-stream (output may be partial).
    Cancelled,
    /// A content filter halted generation.
    ContentFilter,
}

/// Which channel a streamed token belongs to.
///
/// Only [`Content`](Channel::Content) contributes to the final answer. A
/// [`ThinkingSegmenter`](crate::ThinkingSegmenter) can also report private
/// reasoning. Glimmer distinguishes both from user-visible intermediate updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Channel {
    /// Part of the final answer.
    #[default]
    Content,
    /// Part of the model's reasoning trace (the contents of a `<think>…</think>` block); the
    /// markers themselves are stripped and not emitted.
    Thinking,
    /// A user-visible update before a tool call or the final answer.
    Commentary,
}

/// An event emitted as a generation streams.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    /// A newly generated token and the incremental text it decodes to.
    Token {
        /// The token id.
        id: u32,
        /// The incremental decoded text contributed by this token (may be empty for a token that
        /// only completes a multi-byte character).
        text: String,
        /// 0-based index among generated tokens.
        index: usize,
        /// Whether this token is reasoning, commentary or final-answer text. Always
        /// [`Channel::Content`] for non-thinking providers.
        channel: Channel,
    },
    /// Terminal event: generation finished.
    Done {
        /// Why it stopped.
        finish_reason: FinishReason,
        /// Final usage.
        usage: Usage,
    },
}

/// Native policy sampling trace captured during one model generation turn (`SW-7298`).
///
/// Every token drawn from the policy (including a terminating EOS/stop token when generation stops
/// on a stop token) is recorded with its exact `ln P_processed(sampled_token_id)` computed from
/// the identical post-constraint / post-penalty / post-temperature / post-top-k / post-top-p
/// distribution used to sample that token.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PolicySampleTrace {
    /// Exact rendered (and multimodal-expanded, when applicable) prompt token IDs fed to prefill.
    pub prompt_token_ids: Vec<u32>,
    /// Exact policy-sampled token IDs in draw order (including any sampled terminating stop token).
    pub sampled_token_ids: Vec<u32>,
    /// Exact `ln P_processed(sampled_token_id)` for each sampled token (finite and `<= 0.0`).
    pub processed_logprobs: Vec<f32>,
    /// Exact post-filter sampling support parameters matching `processed_logprobs`.
    pub sampling_support: crate::training::SamplingSupport,
    /// Per-token training action mask: `0` for every prompt / context / tool-output token, `1` for
    /// every policy-sampled token. Exact length `prompt_token_ids.len() + sampled_token_ids.len()`.
    pub action_mask: Vec<u8>,
    /// Policy identity observed by the provider (base repo/revision/config digest, active adapter
    /// digest, tokenizer/template identity, policy version), when available and valid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_identity: Option<crate::training::PolicyIdentity>,
    /// Rollout metadata context copied from [`TextLlmRequest::policy_trace_context`](crate::TextLlmRequest::policy_trace_context).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_context: Option<crate::request::PolicyTraceContext>,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
}

impl PolicySampleTrace {
    /// Convert this captured trace into a validated `devworks.rollout_interchange.v1`
    /// [`RolloutTurn`](crate::training::RolloutTurn).
    ///
    /// Fail-closed validation:
    /// - Refuses if [`policy_identity`](Self::policy_identity) is missing (`None`) or fails
    ///   [`PolicyIdentity::validate`](crate::training::PolicyIdentity::validate).
    /// - When `expected_policy` is `Some`, refuses any mismatch in base family/repo/revision/config,
    ///   adapter digest, tokenizer/chat template identity, or policy version.
    /// - Runs full [`RolloutTurn::validate`](crate::training::RolloutTurn::validate), refusing
    ///   missing required sampling observations, non-finite/positive logprobs, mismatched lengths,
    ///   non-zero prompt action masks, or invalid sampling support / tool receipts.
    pub fn to_rollout_turn(
        &self,
        turn_index: u32,
        context_epoch: u32,
        attempt_id: impl Into<String>,
        tool_receipts: Vec<crate::training::ToolReceiptRef>,
        expected_policy: Option<&crate::training::PolicyIdentity>,
    ) -> std::result::Result<crate::training::RolloutTurn, crate::training::TrainingContractError>
    {
        let policy = self.policy_identity.as_ref().ok_or_else(|| {
            crate::training::TrainingContractError::InvalidField {
                field: "policy_trace.policy_identity".to_string(),
                reason: "missing policy_identity observation; cannot emit trainable RolloutTurn"
                    .to_string(),
            }
        })?;
        policy.validate()?;
        if let Some(expected) = expected_policy {
            expected.validate()?;
            policy.check_compatible(expected)?;
        }
        let turn = crate::training::RolloutTurn {
            turn_index,
            context_epoch,
            attempt_id: attempt_id.into(),
            policy_version: policy.policy_version.clone(),
            prompt_token_ids: self.prompt_token_ids.clone(),
            sampled_token_ids: self.sampled_token_ids.clone(),
            processed_logprobs: self.processed_logprobs.clone(),
            sampling_support: self.sampling_support.clone(),
            action_mask: self.action_mask.clone(),
            tool_receipts,
            finish_reason: self.finish_reason,
        };
        turn.validate(&policy.policy_version)?;
        Ok(turn)
    }

    /// Convenience wrapper over [`Self::to_rollout_turn`] reading `turn_index`, `context_epoch`,
    /// `attempt_id`, and `tool_receipts` from [`Self::trace_context`]. Refuses if `trace_context`
    /// is missing or has an empty `attempt_id`.
    pub fn to_rollout_turn_from_context(
        &self,
        expected_policy: Option<&crate::training::PolicyIdentity>,
    ) -> std::result::Result<crate::training::RolloutTurn, crate::training::TrainingContractError>
    {
        let ctx = self.trace_context.as_ref().ok_or_else(|| {
            crate::training::TrainingContractError::InvalidField {
                field: "policy_trace.trace_context".to_string(),
                reason: "missing policy_trace_context on captured PolicySampleTrace".to_string(),
            }
        })?;
        let attempt_id = ctx.attempt_id.as_deref().unwrap_or("");
        self.to_rollout_turn(
            ctx.turn_index,
            ctx.context_epoch,
            attempt_id,
            ctx.tool_receipts.clone(),
            expected_policy,
        )
    }
}

/// The result of a generation (also recoverable by accumulating [`StreamEvent::Token`] text).
///
/// Not `Eq` (only `PartialEq`): a [`tool_calls`](Self::tool_calls) argument is a `serde_json::Value`,
/// which is `PartialEq` but not `Eq` (it can hold a float).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextLlmOutput {
    /// The final answer — reasoning markers (`<think>…</think>`) and tool-call blocks
    /// (`<tool_call>…</tool_call>`) excluded. Recoverable by accumulating the [`Channel::Content`]
    /// token deltas.
    pub text: String,
    /// The model's reasoning trace, when it produced one: the concatenated
    /// [`Channel::Thinking`] text (markers stripped). `None` for a non-thinking run, a no-think
    /// request, or a model with no reasoning mode. Mirrors OpenAI's `reasoning_content` vs
    /// `content` split.
    pub thinking: Option<String>,
    /// User-visible intermediate updates, separate from reasoning and the final answer.
    pub commentary: Option<String>,
    /// Completed assistant messages in wire order for providers with interleaved
    /// reasoning, commentary and calls. Append these before the ordered tool
    /// results instead of reconstructing a turn from the flattened fields.
    /// Empty for providers without segmented replay.
    pub assistant_messages: Vec<crate::Message>,
    /// Tool / function calls the model emitted, parsed from its `<tool_call>` blocks (empty if none,
    /// or if the request offered no tools). The raw call markup is excluded from [`text`](Self::text)
    /// — it is structure, not answer content. Carry these back on an assistant
    /// [`Message::tool_calls`](crate::Message::tool_calls), paired with the tool result turn(s), to
    /// continue a multi-step tool exchange.
    pub tool_calls: Vec<crate::tool::ToolCall>,
    /// Token usage.
    pub usage: Usage,
    /// MTP speculative-decoding counters when MTP ran; `None` on ordinary autoregressive decode.
    pub mtp: Option<MtpStats>,
    /// Synchronized backend phase measurements, when implemented by this provider.
    /// `None` is unavailable evidence, never zero latency.
    pub timings: Option<GenerationTimings>,
    /// Which decode path served this generation — proposer, sampler, CUDA graphs, NVFP4 projection
    /// path — as the backend measured it (sc-24139). `None` when the provider does not report one;
    /// never a guess.
    pub decode: Option<crate::report::DecodeReport>,
    /// The KV cache this generation ran on — compressed, or dense with the reason — as the backend
    /// measured it (sc-20679). `None` when the provider does not report one; never a guess.
    pub kv_cache: Option<crate::kv_compression::KvCacheReport>,
    /// Why generation stopped (`None` only on a default-constructed value).
    pub finish_reason: Option<FinishReason>,
    /// Native RL policy sample trace when [`TextLlmRequest::capture_policy_trace`](crate::TextLlmRequest::capture_policy_trace)
    /// was enabled; `None` on ordinary serving (`SW-7298`).
    pub policy_trace: Option<PolicySampleTrace>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_total() {
        let u = Usage {
            prompt_tokens: 10,
            generated_tokens: 5,
        };
        assert_eq!(u.total_tokens(), 15);
    }
}
