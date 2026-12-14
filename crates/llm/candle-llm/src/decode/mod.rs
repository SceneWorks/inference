//! Streaming, cancellable decoding.
//!
//! [`generate`] is the model-agnostic decode loop; [`Decode`] is the seam any model implements to be
//! driven by it. [`StreamEvent`]s are emitted per token through a callback. The Candle port of
//! `mlx-llm`'s `decode` module.
//!
//! The Blackwell fast-decode epic (sc-24128) adds a second, narrower seam beside it:
//! [`StepModel`] (one N-token step against a [`DecodeCache`](crate::primitives::DecodeCache)),
//! driven by [`generate_step`], and the measured per-request [`DecodeRecord`] every path reports.
//! The `Decode` loop stays as the parity oracle; the record's [`DecodePath`] says which one ran.
//! Speculation over that seam is the one [`engine`] loop ([`generate_speculative`]) with a
//! [`Proposer`] — MTP, n-gram or a draft model ([`proposers`]) — behind it (story sc-24130).

use core_llm::schedule::{Scheduler, SeqId};
use core_llm::FinishReason as CoreFinish;

use self::stream::{FinishReason as StreamFinishReason, StreamEvent as DecodeEvent};

pub mod batch;
pub mod block_draft;
pub mod cancel;
pub mod continuous;
pub mod engine;
pub mod gemma4_batch;
pub mod graph;
pub mod prefix;
pub mod proposers;
pub mod record;
pub mod speculative;
pub mod step;
#[doc(hidden)]
pub mod step_profile;
pub mod stream;

pub use batch::{
    generate_batch, generate_embeds_batch, generate_embeds_batch_with_cancels, BatchRequest,
    BatchedEmbedsOutcome, EmbedsBatchRequest,
};
pub use block_draft::{BlockDraftProposer, TappedCausalLm, TappedQwen35};
pub use cancel::CancelFlag;
pub use continuous::{
    generate_continuous, generate_continuous_qwen35, generate_continuous_qwen35_speculative,
    BatchExactness, ContinuousConfig, ContinuousSpeculative, ContinuousSpeculativeOutput,
};
pub use engine::{
    generate_speculative, generate_speculative_adaptive,
    generate_speculative_adaptive_with_sampler, generate_speculative_monitored,
    generate_speculative_with, generate_with_sampler, tree_extra_positions, AdaptiveEngineConfig,
    DraftSample, DraftSampler, Drafts, NoProposer, PolicyTraceSampler, Proposal, ProposeContext,
    Proposer, RewindableConstraintMask, SpeculativePrompt, SpeculativeRun, TokenSampler,
};
pub use gemma4_batch::{generate_gemma4_speculative_batch, BatchedGemma4SpeculativeOutcome};
pub use graph::{
    cuda_graphs_default_for, cuda_graphs_enabled, cuda_graphs_scope, graph_param_cache_load_bytes,
    graph_tally, graph_workspace_admission_bytes, graph_workspace_admission_bytes_with_hidden_row,
    graph_workspace_tree_admission_bytes, set_cuda_graphs, CudaGraphsScope, GraphCensus,
    GraphRunner, GraphState, GraphTally, GraphWorkspace, CUDA_GRAPHS_ENV,
    PARAM_CACHE_ADMISSION_BYTES,
};
pub use prefix::{
    generate_cached, prefill_restored, prefill_restored_with_plan, Boundary, PrefixCache,
    PrefixEntry, PrefixPrefill, PrefixRestoreOutcome, PrefixSnapshot, PrefixStats,
    PrefixStoreOutcome, Restored,
};
pub use proposers::{
    DraftModelProposer, Gemma4AssistantProposer, MtpBoundary, MtpProposer, NgramProposer,
};
pub use record::{
    CountingDecode, DecodePath, DecodeRecord, RequestSpan, SamplerTelemetry, SpanCounters,
};
pub use speculative::SpeculativeStats;
pub use step::{
    generate_step, generate_step_from_prefill, generate_step_timed, LogitsScope, StepModel,
    StepOutput, StepRequest, StepTokens, TreeOutput, TreeVerify, TREE_MODEL_UNSUPPORTED,
};
pub use stream::{
    generate, generate_from_prefill, generate_from_prefill_with_stop, generate_with,
    generate_with_cache, ConstraintMask, Decode, FinishReason, GenerationConfig, GenerationOutput,
    StreamEvent,
};

pub(super) enum LaneStep {
    Continue,
    Done,
}

#[allow(dead_code)]
pub(super) fn record_lane_token(
    sched: &mut Scheduler,
    seq: SeqId,
    request_index: usize,
    tok: i32,
    history: &mut Vec<i32>,
    next_token: &mut i32,
    on_event: &mut dyn FnMut(usize, DecodeEvent),
) -> LaneStep {
    record_lane_token_with_stop(
        sched,
        seq,
        request_index,
        tok,
        history,
        next_token,
        None::<&mut dyn ConstraintMask>,
        None,
        on_event,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_lane_token_with_stop<M: ConstraintMask + ?Sized>(
    sched: &mut Scheduler,
    seq: SeqId,
    request_index: usize,
    tok: i32,
    history: &mut Vec<i32>,
    next_token: &mut i32,
    constraint: Option<&mut M>,
    should_stop: Option<&dyn Fn() -> bool>,
    on_event: &mut dyn FnMut(usize, DecodeEvent),
) -> LaneStep {
    match sched.record(seq, tok) {
        Some(CoreFinish::Stop) => {
            on_event(
                request_index,
                DecodeEvent::Done {
                    reason: StreamFinishReason::StopToken,
                    generated: sched.generated(seq).len(),
                },
            );
            LaneStep::Done
        }
        other => {
            if let Some(c) = constraint {
                c.accept(tok);
            }
            let generated_len = sched.generated(seq).len();
            let step = generated_len - 1;
            on_event(request_index, DecodeEvent::Token { id: tok, step });
            history.push(tok);
            if should_stop.is_some_and(|stop| stop()) {
                sched.retire_stopped(seq);
                on_event(
                    request_index,
                    DecodeEvent::Done {
                        reason: StreamFinishReason::Stopped,
                        generated: generated_len,
                    },
                );
                return LaneStep::Done;
            }
            match other {
                Some(CoreFinish::Length) => {
                    on_event(
                        request_index,
                        DecodeEvent::Done {
                            reason: StreamFinishReason::MaxTokens,
                            generated: generated_len,
                        },
                    );
                    LaneStep::Done
                }
                _ => {
                    *next_token = tok;
                    LaneStep::Continue
                }
            }
        }
    }
}
