//! Streaming, cancellable decoding (story 7156).
//!
//! [`generate`] is the model-agnostic decode loop; [`Decode`] is the seam any model implements to
//! be driven by it. [`StreamEvent`]s are emitted per token through a callback. This is the internal
//! streaming API the backend-neutral `core-llm` contract (story 7154) is later extracted from.

use core_llm::schedule::{Scheduler, SeqId};
use core_llm::FinishReason as CoreFinish;

use self::stream::{FinishReason as StreamFinishReason, StreamEvent as DecodeEvent};
use crate::primitives::kv_cache::KV_BLOCK_TOKENS;

pub mod batch;
pub mod block_draft;
pub mod cancel;
pub mod continuous;
pub mod engine;
pub mod gemma4_assistant;
pub mod image_encoding;
pub mod observe;
pub mod prefix;
pub mod proposers;
pub mod speculative;
pub(crate) mod step_memory;
pub mod step_profile;
pub mod stream;

pub use batch::{generate_batch, BatchRequest};
pub use block_draft::{BlockDraftHost, BlockDraftProposer, TappedCausalLm, TappedQwen35};
pub use cancel::CancelFlag;
pub use continuous::{
    generate_continuous, generate_continuous_kv, generate_continuous_qwen35,
    generate_continuous_qwen35_speculative, BatchExactness, ContinuousConfig, ContinuousKv,
    ContinuousOutput, ContinuousSpeculative, ContinuousSpeculativeOutput,
};
pub use engine::{
    generate_speculative, CacheRollback, CheckpointRingRollback, DraftSampler, Drafts,
    DynCacheTarget, EngineOptions, LogitsScope, MlxSampler, NoDraftRollback, NoProposer,
    Pipelining, PolicyTraceSampler, Proposal, ProposeContext, Proposer, RewindableConstraintMask,
    Rollback, SampledToken, SnapshotRollback, SpeculativePrompt, SpeculativeRun, SpeculativeTarget,
    StepTarget, TargetOutput, TokenSampler, TruncateRollback,
};
pub use gemma4_assistant::{
    generate_gemma4_assistant_batch, generate_gemma4_assistant_batch_prefilled,
    prefill_gemma4_assistant_batch, AssistantBatchOutput, AssistantBatchSlot,
    Gemma4AssistantProposer, Gemma4AssistantRollback, Gemma4AssistantTarget,
    PrefilledAssistantBatch,
};
pub use prefix::{
    generate_cached, generate_cached_with, prefill_restored, prefill_restored_with_plan,
    prefill_with_prefix, Boundary, PagedPrefixCache, PagedPrefixLookup, PagedPrefixStats,
    PrefixCache, PrefixEntry, PrefixPrefill, PrefixRestoreOutcome, PrefixSnapshot, PrefixStats,
    PrefixStoreOutcome, Restored,
};
pub use proposers::{
    generate_qwen35_mtp, DraftModelProposer, MtpBoundary, MtpProposer, NgramProposer,
    Qwen35MtpMultimodalPrompt,
};
pub use speculative::{
    generate_draft_speculative, generate_draft_speculative_on, generate_prompt_lookup,
    generate_prompt_lookup_on, SpeculativeConfig, SpeculativeStats,
};
pub use stream::{
    generate, generate_from_prefill, generate_with, generate_with_cache, ConstraintMask, Decode,
    FinishReason, GenerationConfig, GenerationOutput, StreamEvent,
};
// The receipt producer is deliberately crate-private: ordinary callers must not install campaign
// observers on a production decode.
pub(crate) use stream::generate_with_observer;
#[cfg(feature = "campaign")]
pub(crate) use stream::{forced_greedy_decode, forced_greedy_decode_from, ForcedDecode};
#[cfg(feature = "campaign")]
pub(crate) use stream::{generate_from_prefill_observed, generate_with_cache_observed};

/// Generated tokens between releases of MLX's freed-buffer cache during decode. The KV block size
/// ([`KV_BLOCK_TOKENS`]) so each release lands right after a block growth has retired the
/// previous, smaller buffers — the allocator only reuses a freed buffer for a same-sized request,
/// so without a periodic release those retired buffers pile up for the whole generation.
pub(crate) const BUFFER_RELEASE_TOKENS: usize = KV_BLOCK_TOKENS as usize;

/// Releases MLX's freed-buffer cache once the first decode step has retired the prefill's
/// transients, and once every [`BUFFER_RELEASE_TOKENS`] generated tokens after that. One instance
/// per generation, shared by every decode loop; it only ever returns *unused* buffers to the OS
/// and never touches live arrays, so it is safe at any point between forwards.
///
/// The post-prefill release rides [`Self::advance`] instead of sitting in the constructor. Every
/// loop builds its counter where borrows allow, which is immediately after the first sample — and
/// at that instant the prefill `logits` (plus, on the MTP path, the prompt hidden states) are
/// *still live*. A release taken there clears a nearly empty cache: the prefill residue is freed a
/// moment later, when step 0 reassigns or drops those bindings, and then sits in MLX's
/// freed-buffer cache until the first periodic release, [`BUFFER_RELEASE_TOKENS`] tokens later.
/// Measured on a 5.5k-token prefill, that stranded ~5.4 GB for the first 256 generated tokens.
///
/// Deferring to the first `advance` fixes all six loops under one rule — *release only at a
/// completed-token boundary, never between the prefill and step 0* — rather than six separate
/// per-loop orderings, and it costs one line per call site. Construction is now side-effect free,
/// so the loops that must build the counter early can keep doing so. A call site still has to drop
/// any prefill array it owns before that first `advance`; the bindings that outlive the loop body
/// (`batch`, `speculative` ×2, `qwen35_mtp`) do so explicitly.
pub(crate) struct BufferRelease {
    tokens: usize,
    prefill_released: bool,
}

impl BufferRelease {
    /// A counter for a fresh generation. Takes no release of its own — the prefill's transients
    /// are still live at every loop's construction point.
    pub(crate) fn new() -> Self {
        Self {
            tokens: 0,
            prefill_released: false,
        }
    }

    /// Account for `n` more generated tokens, releasing MLX's freed-buffer cache on the first call
    /// (the post-prefill release, now that step 0 has retired the prompt-length transients) and
    /// then whenever the count crosses a [`BUFFER_RELEASE_TOKENS`] boundary.
    pub(crate) fn advance(&mut self, n: usize) {
        if self.count(n) {
            #[cfg(all(test, feature = "model-inference-proof"))]
            footprint::sample(self.tokens);
            mlx_rs::memory::clear_cache();
        }
    }

    /// The release decision for `n` more tokens. Plain counting with no MLX calls, so the cadence
    /// is unit-testable without a device.
    pub(crate) fn count(&mut self, n: usize) -> bool {
        let before = self.tokens / BUFFER_RELEASE_TOKENS;
        self.tokens += n;
        if !self.prefill_released {
            self.prefill_released = true;
            return true;
        }
        self.tokens / BUFFER_RELEASE_TOKENS > before
    }
}

/// What MLX and the process hold just before each release of a run under test.
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod footprint {
    use std::cell::RefCell;

    thread_local! {
        static SAMPLES: RefCell<Option<Vec<[u64; 3]>>> = const { RefCell::new(None) };
    }

    /// The bytes that MLX holds in live arrays and in its cache, and the process footprint.
    pub(crate) fn now() -> [u64; 2] {
        let mlx = mlx_rs::memory::get_active_memory() + mlx_rs::memory::get_cache_memory();
        [
            mlx as u64,
            crate::primitives::weights::process_footprint_bytes(),
        ]
    }

    pub(super) fn sample(tokens: usize) {
        SAMPLES.with_borrow_mut(|s| {
            if let Some(s) = s {
                let [mlx, process] = now();
                s.push([tokens as u64, mlx, process]);
            }
        });
    }

    /// Run `f` and return the tokens and [`now`] of each of its releases.
    pub(crate) fn during<T>(f: impl FnOnce() -> T) -> (T, Vec<[u64; 3]>) {
        assert!(SAMPLES.replace(Some(Vec::new())).is_none());
        let out = f();
        (out, SAMPLES.take().unwrap())
    }
}

pub(super) enum LaneStep {
    Continue,
    Done,
}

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

#[cfg(test)]
mod buffer_release_tests {
    use super::{BufferRelease, BUFFER_RELEASE_TOKENS};

    // `count` is the whole of `BufferRelease`'s logic; `advance` only forwards its verdict to
    // `clear_cache`. Driving `count` keeps these CPU-only — no device, no MLX allocator.

    #[test]
    fn the_post_prefill_release_lands_on_the_first_advance_not_on_construction() {
        let mut release = BufferRelease::new();
        // Construction takes no release: the prefill logits are still live at that point in every
        // loop. The first advance is the earliest moment step 0 has retired them.
        assert!(
            release.count(1),
            "first advance must take the post-prefill release"
        );
        // ...and it is taken exactly once, not again on the next token.
        assert!(
            !release.count(1),
            "post-prefill release must not repeat on the second token"
        );
    }

    #[test]
    fn periodic_releases_continue_on_every_block_boundary() {
        let mut release = BufferRelease::new();
        assert!(release.count(1), "token 1: post-prefill release");
        // Tokens 2..BUFFER_RELEASE_TOKENS sit inside the first block: no release.
        for token in 2..BUFFER_RELEASE_TOKENS {
            assert!(!release.count(1), "token {token} must not release");
        }
        // The first block boundary, and every one after it, still releases.
        assert!(
            release.count(1),
            "token {BUFFER_RELEASE_TOKENS}: first periodic release"
        );
        for token in BUFFER_RELEASE_TOKENS + 1..BUFFER_RELEASE_TOKENS * 2 {
            assert!(!release.count(1), "token {token} must not release");
        }
        assert!(
            release.count(1),
            "token {}: second periodic release",
            BUFFER_RELEASE_TOKENS * 2
        );
    }

    #[test]
    fn a_multi_token_advance_releases_once_for_the_boundary_it_crosses() {
        // The speculative and MTP loops commit several tokens per advance.
        let mut release = BufferRelease::new();
        assert!(
            release.count(4),
            "post-prefill release on the first advance"
        );
        // 4 + (BUFFER_RELEASE_TOKENS - 8) tokens still sits below the first boundary.
        assert!(
            !release.count(BUFFER_RELEASE_TOKENS - 8),
            "a commit that stays inside the block must not release"
        );
        // This commit steps over the boundary: exactly one release, not one per token.
        assert!(
            release.count(8),
            "a commit that crosses the block boundary releases"
        );
        assert!(
            !release.count(1),
            "the token after the crossing must not release again"
        );
    }
}
