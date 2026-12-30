//! The `core-llm` provider: a generic Llama model exposed through the backend-neutral contract.
//!
//! This is the candle-llm half of story 7237 — it implements [`core_llm::TextLlm`] by wrapping the
//! [`CausalLm`] decoder, a [`core_llm::Tokenizer`], and a chat template, driving the internal
//! streaming decode loop and translating its token events into contract [`StreamEvent`]s (with
//! incremental detokenization). It registers into [`core_llm::registry`] under the id `candle-llama`.
//! Passing the `core-llm-testkit` conformance suite as a *second, independent* backend is what
//! de-provisionalizes the contract.

use std::cell::OnceCell;
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use candle_core::{DType, Device, Tensor};
use core_llm::merged_frame_timestamps;
use core_llm::qwen4::Qwen4Moe;
use core_llm::DraftReport;
use core_llm::{
    prompt_opens_thinking_segments, AudioRef, BoundaryCandidates, Channel, ChatTemplate,
    CheckpointTelemetry, Constraint, ConstraintDecodeTable, ConstraintKind, Content,
    Error as CoreError, FinishReason as CoreFinish, GenerationTimings, ImageRef, IncrementalDetok,
    JinjaChatTemplate, Llama3Template, LlmMemoryGeometry, LoadSpec, Message, ModelSamplingDefaults,
    MtpStats, NearTailConfig, PlannedAdmission, PlannedBoundary, PrefixCheckpointMode,
    PrefixCheckpointPolicy, PrefixKind, PrefixPlannedContext, PrefixReuse, ProposerCapabilities,
    ProposerKind, Quantize, ReasoningEffort, RenderOptions, ResolvedChatTemplate,
    Result as CoreResult, Sampling, SpeculativePlan, SpeculativeProposer, StopMatcher,
    StreamEvent as CoreEvent, TextLlm, TextLlmCapabilities, TextLlmDescriptor, TextLlmOutput,
    TextLlmRequest, ThinkingSegmenter, Tokenizer, ToolCallFormat, ToolCallSegmenter, Usage,
    VideoRef, DEFAULT_THINKING_MARKERS, PREFIX_DOCUMENT_UNALIGNED, PREFIX_MULTIMODAL_BYPASS,
    PREFIX_PROPOSER_INCOMPATIBLE,
};
use serde_json::Value;

use crate::config::{Architecture, ModelConfig};
use crate::decode::{
    cuda_graphs_enabled, generate_from_prefill_with_stop,
    generate_speculative_adaptive_with_sampler, graph_workspace_admission_bytes_with_hidden_row,
    prefill_restored_with_plan, tree_extra_positions, AdaptiveEngineConfig, BlockDraftProposer,
    Boundary, ConstraintMask, CountingDecode, Decode, DecodePath, DecodeRecord, DraftModelProposer,
    FinishReason, Gemma4AssistantProposer, GenerationConfig, GraphRunner, GraphTally, MtpProposer,
    NgramProposer, NoProposer, PrefixCache, PrefixRestoreOutcome, PrefixStats, Proposer,
    RequestSpan, RewindableConstraintMask, SpeculativePrompt, StepModel, StreamEvent,
    TappedCausalLm, TappedQwen35,
};
use crate::device::select_device;
use crate::error::to_core;
use crate::gguf::GgufCheckpoint;
use crate::image::{Qwen35ImageProcessor, Qwen35Preprocess};
use crate::models::gemma4_mm;
use crate::models::gemma4_vision;
use crate::models::qwen35::qwen4::SmallPieces;
use crate::models::{
    gemma4_assistant_load_memory_estimate, gemma4_assistant_request_bytes, is_gemma4_assistant_dir,
    BlockDraftIdentity, BlockDraftPrefixSnapshot, CausalLm, Gemma4Assistant, Gemma4AssistantConfig,
    Gemma4Layout, Gemma4Mm, Gemma4MmConfig, Gemma4VisionModel, Qwen35Cache, Qwen35Config,
    Qwen35Model, Qwen35Mtp, Qwen35VisionConfig, Qwen35VisionModel, VlmDecode,
};
use crate::primitives::attention::EAGER_ATTN_QUERY_CHUNK_SIZE;
use crate::primitives::nn::input_ids;
use crate::primitives::projection::{
    ggml_device_bytes, nvfp4_device_bytes, ProjectionFormat, QuantSpec, WeightCensus,
};
use crate::primitives::sampler::SamplingParams;
use crate::primitives::{KvCache, StepKvCache, Weights};

/// The registry id of this provider.
pub const PROVIDER_ID: &str = "candle-llama";

/// Synchronize `device` via [`candle_layers::exec_policy::CandleExecPolicy`], preserving the exact
/// `candle_core::Error` classification.
pub(crate) fn sync_device(device: &Device) -> candle_core::Result<()> {
    use candle_layers::exec_policy::CandleExecPolicy;
    use candle_layers::gen_core::exec_policy::ExecPolicy;
    ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone())).map_err(|err| match err {
        candle_layers::CandleError::Candle(ce) => ce,
        other => candle_core::Error::Msg(other.to_string()),
    })
}

// The prefix-cache reasons are the shared ones (sc-24437, E8): both backends name a bypass or a
// snapshot that was not kept in the same words.
use core_llm::{PREFIX_COPY_FAILED, PREFIX_PAGED_NOT_SNAPSHOTTED};

// The provider split by concern (sc-27302); every item stays reachable from this module, its
// siblings and the tests through the glob imports below.
mod admission;

pub(crate) fn nano_headroom(device: &Device) -> CoreResult<u64> {
    admission::request_available_memory(device)
}
pub(crate) use admission::snapshot_tensor_headers;
mod chat_template;
mod constraint;
mod descriptor;
mod generate;
mod glimmer;
use crate::models::glimmer_source::Source as PackedGlimmer;
use core_llm::glimmer::source::{Mode as GlimmerMode, Package as GlimmerPackage};
#[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
pub(crate) use glimmer::training_workspace;
#[cfg(any(feature = "test-kv-arm", feature = "model-inference-proof"))]
mod sensenova_proof;
mod sequence_logits;
mod snapshot_headers;
mod vision_tower;
pub use admission::LoadMemoryEstimate;
#[cfg(test)]
pub(crate) use admission::MAX_SAFETENSORS_HEADER_BYTES;
use admission::*;
pub(crate) use admission::{is_qwen4, loaded_file_bytes, read_safetensors_header};
use chat_template::*;
use constraint::*;
use descriptor::*;
pub use descriptor::{
    can_load, can_load_audio, can_load_vision, cuda_provider_descriptor, eos_token_ids,
    provider_descriptor, CUDA_DESCRIPTOR_REGISTRATION, MTP_MAX_DEPTH, PROMPT_LOOKUP_MAX_DEPTH,
    REGISTRATION, SPECULATIVE_MAX_DEPTH,
};
#[cfg(test)]
use generate::*;
pub use sequence_logits::SequenceInputs;
#[cfg(test)]
pub(crate) use snapshot_headers::write_test_snapshot_tensors;
use snapshot_headers::*;
use vision_tower::{
    describe_bytes, is_any_vision_tensor, is_vision_tensor, VisionTower, VisionTowerLayout,
};

/// The prefix-cache reason for a failed [`PrefixCache::store`]: the paged backing's typed refusal
/// (`Unsupported` — the only one a snapshot raises) is named as such; anything else is a failed
/// copy.
fn prefix_store_reason(error: &crate::Error) -> &'static str {
    match error {
        crate::Error::Unsupported(_) => PREFIX_PAGED_NOT_SNAPSHOTTED,
        _ => PREFIX_COPY_FAILED,
    }
}

/// The loaded decoder behind the provider: the generic Llama-family [`CausalLm`] or the Qwen3.6
/// hybrid [`Qwen35Model`] (DeltaNet linear attention + gated full attention), both driven through the
/// shared [`Decode`] loop. Dispatched by [`Architecture`] at load.
enum Decoder {
    Causal(CausalLm),
    Qwen35(Qwen35Model),
}

impl Decode for Decoder {
    fn make_cache(&self) -> Box<dyn KvCache> {
        match self {
            Decoder::Causal(m) => m.make_cache(),
            Decoder::Qwen35(m) => m.make_cache(),
        }
    }

    fn device(&self) -> &Device {
        match self {
            Decoder::Causal(m) => m.device(),
            Decoder::Qwen35(m) => m.device(),
        }
    }

    fn step(
        &self,
        input_ids: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> crate::error::Result<Tensor> {
        match self {
            Decoder::Causal(m) => m.step(input_ids, cache, offset),
            Decoder::Qwen35(m) => m.step(input_ids, cache, offset),
        }
    }

    fn check_collective_error(&self) -> crate::error::Result<()> {
        match self {
            Decoder::Causal(m) => Decode::check_collective_error(m),
            Decoder::Qwen35(m) => Decode::check_collective_error(m),
        }
    }
}

/// The CUDA-graph tally of a request decoded on a reference path. The runner wraps the step-seam
/// engine only (sc-24134), so with the switch on such a request's record names why no step went
/// through it — `fallback=reference_path` — instead of a bare `graph: none`.
fn reference_path_graphs(tally: GraphTally, switch_on: bool) -> GraphTally {
    if switch_on && tally.label() == "none" {
        GraphTally {
            fallback_reason: Some(crate::decode::graph::REASON_REFERENCE_PATH),
            ..tally
        }
    } else {
        tally
    }
}

/// Which loop a request decodes on — what admission prices and what [`LlamaProvider::generate`]
/// runs (sc-24140: one decision, so the price and the path cannot disagree).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeRoute {
    /// The reference `Decode` loop over the growing cache: the parity oracle selected with
    /// [`LlamaProvider::set_decode_path`].
    Reference,
    /// The unified engine over the step seam, on the static KV cache, running `proposer` with
    /// `drafts` drafts per verify step: the resolved speculative plan's proposer and depth (MTP,
    /// prompt lookup), or no proposer and `0` — the token-at-a-time loop — for every request whose
    /// speculation is off.
    Engine {
        /// The proposer the engine runs ([`ProposerKind::None`]: none).
        proposer: ProposerKind,
        /// Draft tokens per verify step (`0`: no proposer).
        drafts: u32,
    },
}

impl DecodeRoute {
    /// The engine with no proposer — the default route of a request whose speculation is off.
    const PLAIN_ENGINE: DecodeRoute = DecodeRoute::Engine {
        proposer: ProposerKind::None,
        drafts: 0,
    };

    /// The verify step's draft width (`0` on the reference loop and the no-proposer engine).
    fn drafts(self) -> u32 {
        match self {
            DecodeRoute::Reference => 0,
            DecodeRoute::Engine { drafts, .. } => drafts,
        }
    }

    /// The proposer the route runs ([`ProposerKind::None`] on the reference loop).
    fn proposer(self) -> ProposerKind {
        match self {
            DecodeRoute::Reference => ProposerKind::None,
            DecodeRoute::Engine { proposer, .. } => proposer,
        }
    }
}

/// The pricing tests' untapped form of [`priced_request_bytes_tapped`].
#[cfg(test)]
fn priced_request_bytes(
    model: &Decoder,
    route: DecodeRoute,
    admitted_prompt: usize,
    max_new_tokens: u32,
    vision_workspace: u64,
    cuda_graphs: bool,
) -> Option<u64> {
    priced_request_bytes_tapped(
        model,
        route,
        admitted_prompt,
        max_new_tokens,
        vision_workspace,
        cuda_graphs,
        None,
    )
}

/// The bytes admission prices for a request of `admitted_prompt` + `max_new_tokens` tokens (the
/// engine's device-positions step buffers included, [`Decoder::device_step_bytes`]): on
/// the reference geometry for the reference loop, and on the step seam's geometry whenever the
/// engine runs — its cache keeps a per-token checkpoint ring of `K + 2` recurrent states per
/// linear layer the reference cache does not (sc-24131; `2` with no proposer), and its verify
/// step overshoots the budget by `K` positions (E6, sc-24130).
///
/// The recurrent term is charged **once** on both paths: the geometry's `recurrent_bytes` is
/// already the cache's whole recurrent footprint (the ring included), and the engine rolls back
/// by selecting a ring slot — it never clones the cache — so the `x3` clone/replay multiplier
/// [`core_llm::estimate_chunked_request_bytes`] applies with MTP would charge `2 (K + 2)` states
/// the request never holds.
///
/// Whenever the engine runs through the CUDA-graph runner (`cuda_graphs`, sc-24134) — with a
/// proposer or without one — the graphs it may capture are priced too
/// ([`engine_graph_workspace`] over the `1 ..= K + 1` step token counts), so a request that could
/// not hold them fails closed at admission instead of at instantiation (sc-24140).
///
/// A `block_draft` route's verify steps stage the tapped layers' outputs, `tap_width`
/// (`layers × hidden`) elements per row, not one hidden row (SW-7197); `None` prices them at
/// `hidden_size`.
#[cfg(test)]
fn priced_request_bytes_tapped(
    model: &Decoder,
    route: DecodeRoute,
    admitted_prompt: usize,
    max_new_tokens: u32,
    vision_workspace: u64,
    cuda_graphs: bool,
    tap_width: Option<u64>,
) -> Option<u64> {
    priced_request_bytes_full(
        model,
        route,
        admitted_prompt,
        max_new_tokens,
        vision_workspace,
        cuda_graphs,
        tap_width,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn priced_request_bytes_full(
    model: &Decoder,
    route: DecodeRoute,
    admitted_prompt: usize,
    max_new_tokens: u32,
    vision_workspace: u64,
    cuda_graphs: bool,
    tap_width: Option<u64>,
    assistant_hidden: bool,
) -> Option<u64> {
    let graph_workspace = match route {
        DecodeRoute::Engine { proposer, drafts } => {
            let positions = u64::try_from(admitted_prompt)
                .ok()?
                .checked_add(u64::from(max_new_tokens))?;
            // An MTP head's, a block draft's, and a Gemma 4 assistant's steps ask for hidden
            // rows, a captured shape of their own.
            let hidden = model.step_memory_geometry(drafts as usize).hidden_size;
            let hidden_row = match proposer {
                ProposerKind::Mtp => Some(hidden),
                ProposerKind::BlockDraft => Some(tap_width.unwrap_or(hidden)),
                ProposerKind::DraftModel if assistant_hidden => Some(hidden),
                _ => None,
            };
            engine_graph_workspace(model, drafts, positions, cuda_graphs, hidden_row)?
                .checked_add(model.device_step_bytes(drafts, positions)?)?
        }
        DecodeRoute::Reference => 0,
    };
    // The shared estimate would charge Qwen4 K and V for every layer, the whole prompt at once, and
    // copies of its experts for every token of it.
    if let (Decoder::Qwen35(decoder), Some(_)) = (model, model.qwen4()) {
        let keep = match route {
            DecodeRoute::Engine { drafts, .. } => drafts as usize + 1,
            DecodeRoute::Reference => crate::models::qwen35::REFERENCE_MAX_CHECKPOINTS,
        };
        let positions = admitted_prompt
            .checked_add(max_new_tokens as usize)?
            .checked_add(route.drafts() as usize)?;
        let head = route.proposer() == ProposerKind::Mtp;
        let [kept, working] =
            decoder.qwen4_request_bytes(admitted_prompt, positions, keep, head)?;
        let fixed = match route {
            DecodeRoute::Engine { .. } => decoder.qwen4_fixed_bytes(positions, keep),
            DecodeRoute::Reference => 0,
        };
        return kept
            .checked_add(working)?
            .checked_add(fixed)?
            .checked_add(graph_workspace)?
            .checked_add(vision_workspace);
    }
    let retained = match route {
        DecodeRoute::Engine { drafts, .. } => drafts as usize + 1,
        DecodeRoute::Reference => crate::models::qwen35::REFERENCE_MAX_CHECKPOINTS,
    };
    // Gemma 4 interleaves wide-head full-attention layers, narrow-head sliding layers, and
    // optional KV-shared tail layers, and stores both KV and activations in its compute dtype
    // (BF16 on CUDA). Price its exact per-layer `KvLayout` allocation in `m.kv_layout().dtype`
    // rather than charging `widest_layer()` across every layer in FP32.
    if let Decoder::Causal(m) = model {
        if m.config().architecture == Architecture::Glimmer {
            return glimmer::request_bytes(
                m,
                route,
                admitted_prompt,
                max_new_tokens,
                vision_workspace,
            );
        }
        if m.config().is_gemma4() {
            let layout = m.kv_layout();
            return gemma4_priced_request_bytes(
                m.config(),
                &layout,
                m.moe_forward_bytes(admitted_prompt.max(retained)),
                route,
                admitted_prompt,
                max_new_tokens,
                vision_workspace,
                graph_workspace,
            );
        }
    }
    let geometry = model.prompt_memory_geometry(admitted_prompt, retained);
    if model.supports_small_prefill_chunk() {
        if let Some(chunk) = crate::models::qwen35::qwen4::small_prefill_chunk() {
            let prompt = u64::try_from(admitted_prompt).ok()?;
            let total = prompt.checked_add(u64::from(max_new_tokens))?;
            let kv = geometry.kv_shape().dense_bytes(total)?;
            let active_rows = admitted_prompt.min(chunk);
            let attention_rows =
                u64::try_from(active_rows.min(EAGER_ATTN_QUERY_CHUNK_SIZE)).ok()?;
            let attention = prompt
                .checked_mul(attention_rows)?
                .checked_mul(geometry.query_heads)?
                .checked_mul(geometry.score_element_bytes)?
                .checked_mul(3)?;
            return core_llm::estimate_tiled_request_bytes_with_kv_bytes(
                active_rows,
                geometry,
                vision_workspace.checked_add(graph_workspace)?,
                route.drafts(),
                attention,
                1,
                kv,
            );
        }
    }
    core_llm::estimate_chunked_request_bytes_with_recurrent_copies(
        admitted_prompt,
        max_new_tokens,
        geometry,
        vision_workspace.checked_add(graph_workspace)?,
        route.drafts(),
        EAGER_ATTN_QUERY_CHUNK_SIZE,
        1,
    )
}

/// Request workspace bytes for a Gemma 4 [`CausalLm`] decoder using its exact per-layer
/// [`KvLayout`](crate::primitives::KvLayout) and compute dtype (`layout.dtype`).
///
/// [`StepKvCache::preallocated`] allocates `admitted_prompt + max_new_tokens + route.drafts()`
/// positions for every non-shared layer (it does not cap sliding layers to `sliding_window`) in
/// `layout.dtype`, and rolls back rejected draft tokens in place without cloning the cache.
#[allow(clippy::too_many_arguments)]
fn gemma4_priced_request_bytes(
    cfg: &ModelConfig,
    layout: &crate::primitives::KvLayout,
    moe_forward_bytes: u64,
    route: DecodeRoute,
    admitted_prompt: usize,
    max_new_tokens: u32,
    vision_workspace: u64,
    graph_workspace: u64,
) -> Option<u64> {
    let prompt = u64::try_from(admitted_prompt).ok()?;
    let drafts = u64::from(route.drafts());
    let positions = prompt
        .checked_add(u64::from(max_new_tokens))?
        .checked_add(drafts)?;
    let element_bytes = u64::try_from(layout.dtype.size_in_bytes()).ok()?;
    if element_bytes == 0 {
        return None;
    }
    let mut kv_per_pos = 0u64;
    for layer in layout.layers.iter().flatten() {
        let width = u64::try_from(layer.key_dim)
            .ok()?
            .checked_add(u64::try_from(layer.value_dim).ok()?)?;
        let layer_bytes = u64::try_from(layer.kv_heads)
            .ok()?
            .checked_mul(width)?
            .checked_mul(element_bytes)?;
        kv_per_pos = kv_per_pos.checked_add(layer_bytes)?;
    }
    let kv_cache_bytes = kv_per_pos.checked_mul(positions)?;

    let (widest_kv_heads, widest_head_dim) = layout.widest_layer();
    let dense_inter = cfg.intermediate_size.max(0) as u64;
    let expert_denom = 3u64
        .checked_mul(element_bytes)?
        .checked_mul(prompt.max(1))?;
    let geometry = LlmMemoryGeometry {
        query_heads: cfg.num_heads.max(0) as u64,
        kv_heads: widest_kv_heads as u64,
        head_dim: widest_head_dim as u64,
        layers: cfg.num_layers as u64,
        element_bytes,
        // Attention scores / softmax upcast to FP32 even when compute dtype is BF16.
        score_element_bytes: 4,
        hidden_size: cfg.hidden_size.max(0) as u64,
        intermediate_size: dense_inter.max(moe_forward_bytes.div_ceil(expert_denom)),
        vocab_size: cfg.vocab_size.max(0) as u64,
        recurrent_bytes: 0,
    };

    let attention_rows = prompt.min(EAGER_ATTN_QUERY_CHUNK_SIZE as u64);
    let attention = prompt
        .checked_mul(attention_rows)?
        .checked_mul(geometry.query_heads)?
        .checked_mul(geometry.score_element_bytes)?
        .checked_mul(3)?;

    // Static KV rollback rewinds the offset in place (zero cache clones), so speculative routes
    // pay for the `drafts` overshoot positions already included in `kv_cache_bytes` plus the
    // verify step's extra hidden/logits rows — never the legacy 2x KV-clone multiplier.
    let verify_rows = drafts
        .checked_mul(geometry.hidden_size.checked_add(geometry.vocab_size)?)?
        .checked_mul(element_bytes)?;
    let extra_workspace = vision_workspace
        .checked_add(graph_workspace)?
        .checked_add(verify_rows)?;

    core_llm::estimate_tiled_request_bytes_with_kv_bytes(
        admitted_prompt,
        geometry,
        extra_workspace,
        0,
        attention,
        1,
        kv_cache_bytes,
    )
}

/// The tree bound a decoder that verifies trees advertises (feature SW-F328).
const TREE_VERIFY_CAPABILITIES: core_llm::TreeVerifyCapabilities =
    core_llm::TreeVerifyCapabilities {
        max_rows: core_llm::MAX_TREE_ROWS,
    };

/// The tree advertisement of a decoder whose own refusal is `unsupported`: none when it names one
/// (the request then verifies linearly, by name), else [`TREE_VERIFY_CAPABILITIES`].
fn tree_advertisement(
    unsupported: Option<&'static str>,
) -> Option<core_llm::TreeVerifyCapabilities> {
    unsupported.is_none().then_some(TREE_VERIFY_CAPABILITIES)
}

/// What a tree route adds to a request's admission price beyond its linear route (feature
/// SW-F328, E6) on the engine with `drafts` drafts per verify step and a bound of `tree_rows`
/// candidate rows: the static KV positions past the linear overshoot the tree writes
/// ([`tree_extra_positions`](crate::decode::tree_extra_positions)) and their logit and hidden
/// rows, the ancestor mask over the whole context, and — on the hybrid — compact rank-1 tree
/// replay metadata (`cat`, `k`, `v`, `g`, `beta`) held until the branch is kept.
/// Only a `proposer` that builds branching trees carries that workspace
/// ([`core_llm::tree_workspace_rows`]); any other's one branch is capped at `drafts` candidates
/// and verified on the linear path the linear route already prices. A block draft's eager tree
/// forward also holds the tapped layer outputs of every tree row — the anchor and up to
/// [`core_llm::MAX_TREE_ROWS`] candidates, `tap_width` elements each at the compute dtype — and
/// the engine's gather of the accepted branch copies at most as many again (SW-7198; `tap_width`
/// is `0` for any other proposer). `0` without a tree; `None` on overflow.
#[allow(clippy::too_many_arguments)]
fn tree_request_bytes(
    model: &Decoder,
    proposer: ProposerKind,
    drafts: u32,
    tree_rows: usize,
    prompt: usize,
    max_new_tokens: u32,
    tap_width: u64,
) -> Option<u64> {
    let tree_rows = core_llm::tree_workspace_rows(proposer, tree_rows);
    if drafts == 0 || tree_rows == 0 {
        return Some(0);
    }
    let g = model.step_memory_geometry(drafts as usize);
    let rows = u64::try_from(tree_rows.min(core_llm::MAX_TREE_ROWS as usize) + 1).ok()?;
    let extra = u64::try_from(tree_extra_positions(drafts as usize, tree_rows)).ok()?;
    let kv_position = g
        .layers
        .checked_mul(g.kv_heads)?
        .checked_mul(g.head_dim)?
        .checked_mul(g.element_bytes)?
        .checked_mul(2)?;
    let row = g.hidden_size.checked_add(g.vocab_size)?.checked_mul(4)?;
    // The tree rows' tap buffer and the accepted branch's gathered copy, at the target's compute
    // dtype (the geometry's `element_bytes` is a flat f32 price; a block draft only ever taps the
    // hybrid).
    let tap_element = match model {
        Decoder::Qwen35(m) => m.compute_dtype().size_in_bytes() as u64,
        Decoder::Causal(_) => g.element_bytes,
    };
    let taps = rows
        .checked_mul(tap_width)?
        .checked_mul(tap_element)?
        .checked_mul(2)?;
    let context = u64::try_from(prompt)
        .ok()?
        .checked_add(u64::from(max_new_tokens))?
        .checked_add(extra)?;
    let mask = rows
        .checked_mul(context.checked_add(rows)?)?
        .checked_mul(4)?;
    let states = match model {
        Decoder::Qwen35(m) => {
            u64::try_from(m.tree_replay_bytes(rows as usize) / m.tp_size()).ok()?
        }
        Decoder::Causal(_) => 0,
    };
    extra
        .checked_mul(kv_position.checked_add(row)?)?
        .checked_add(mask)?
        .checked_add(states)?
        .checked_add(taps)
}

/// The CUDA-graph workspace admission charges a request on the engine with `drafts` drafts per
/// verify step whose prompt and budget reach `positions` positions: every graph the runner may
/// capture ([`crate::decode::graph_workspace_admission_bytes`] over the step geometry, the reach
/// plus the verify overshoot, and the `1 ..= K + 1` step token counts — `1` with no proposer), or
/// `0` when the runner is off (`cuda_graphs`). A route whose steps ask for hidden rows
/// (`hidden_row`: the staged row's width — `hidden_size` for MTP, the tapped layers'
/// `layers × hidden` for a block draft, SW-7197) stages that row per token, on the plain steps of a
/// paused request too. Each token row of a Qwen4 step also holds the K and V it copies out of the
/// cache. `None` on overflow (the caller fails closed).
fn engine_graph_workspace(
    model: &Decoder,
    drafts: u32,
    positions: u64,
    cuda_graphs: bool,
    hidden_row: Option<u64>,
) -> Option<u64> {
    if !cuda_graphs || matches!(model, Decoder::Causal(m) if !m.embedding_on_device()) {
        return Some(0);
    }
    let geometry = model.step_memory_geometry(drafts as usize);
    let reach = positions.checked_add(u64::from(drafts))?;
    let graphs = graph_workspace_admission_bytes_with_hidden_row(
        &geometry,
        reach,
        drafts.checked_add(1)?,
        hidden_row.unwrap_or(geometry.hidden_size),
    )?;
    let copied = match model {
        Decoder::Qwen35(m) => m.qwen4_read_bytes(usize::try_from(reach).ok()?),
        Decoder::Causal(_) => 0,
    };
    // The same token rows: every length up to `drafts + 1`, in two logits scopes.
    let rows = (u64::from(drafts) + 1).checked_mul(u64::from(drafts) + 2)?;
    graphs.checked_add(copied.checked_mul(rows)?)
}

/// What the Gemma 4 soft-token splice re-admits once the expanded prompt (`capacity` = expanded
/// prompt + budget) is known: the static KV preallocation for those positions plus the verify
/// overshoot of `drafts` positions (a prompt-lookup plan, sc-24433; `0` with no proposer), plus —
/// when the CUDA-graph runner wraps the engine (`cuda_graphs`) — its graph workspace over the
/// same reach (sc-24140), and the device-positions step buffers (sc-24441). `None` on overflow.
#[cfg(test)]
fn spliced_prompt_bytes(
    model: &Decoder,
    capacity: usize,
    drafts: u32,
    cuda_graphs: bool,
) -> Option<u64> {
    spliced_prompt_bytes_with_hidden_row(model, capacity, drafts, cuda_graphs, None)
}

fn spliced_prompt_bytes_with_hidden_row(
    model: &Decoder,
    capacity: usize,
    drafts: u32,
    cuda_graphs: bool,
    hidden_row: Option<u64>,
) -> Option<u64> {
    let positions = u64::try_from(capacity).ok()?;
    let graphs = engine_graph_workspace(model, drafts, positions, cuda_graphs, hidden_row)?;
    let preallocated = capacity.checked_add(usize::try_from(drafts).ok()?)?;
    u64::try_from(model.static_kv_bytes(preallocated))
        .ok()?
        .checked_add(graphs)?
        .checked_add(model.device_step_bytes(drafts, positions)?)
}

/// The MLP width with which an estimate that charges `3 · width · element_bytes` for each of
/// `charged` rows covers both the `dense` MLP's width and the `experts` bytes a Mixture-of-Experts
/// dispatch allocates for the whole forward (sc-24440): its `slots` expert projections, and the
/// indexed kernels' outputs and Q8_1 activation copies or the gathered dispatch's expert copies.
fn mlp_width(dense: u64, experts: u64, charged: usize) -> u64 {
    dense.max(experts.div_ceil(3 * 4 * charged.max(1) as u64))
}

impl Decoder {
    /// The Qwen4 settings of a Qwen4 decoder.
    fn qwen4(&self) -> Option<&Qwen4Moe> {
        match self {
            Decoder::Qwen35(m) => m.config().qwen4.as_ref(),
            Decoder::Causal(_) => None,
        }
    }

    /// Whether this decoder can split prompt prefill into [`SmallPieces`] chunks. Gemma 4 models
    /// with a KV-sharing tail (`num_kv_shared_layers > 0`) publish donor KV only within a single
    /// forward and must prefill unchunked from an empty cache.
    pub(super) fn supports_small_prefill_chunk(&self) -> bool {
        match self {
            Decoder::Causal(m) => !m.kv_sharing(),
            Decoder::Qwen35(_) => true,
        }
    }

    /// How a block draft reads this decoder.
    fn block_draft_family(&self) -> core_llm::BlockDraftFamily {
        match self {
            Decoder::Qwen35(m) if m.config().qwen4.is_some() => core_llm::BlockDraftFamily::Qwen4,
            Decoder::Qwen35(_) => core_llm::BlockDraftFamily::Qwen35,
            Decoder::Causal(m) if m.config().is_gemma4() => core_llm::BlockDraftFamily::Gemma4,
            Decoder::Causal(m) if m.config().architecture == Architecture::Glimmer => {
                core_llm::BlockDraftFamily::Glimmer
            }
            Decoder::Causal(_) => core_llm::BlockDraftFamily::Qwen35,
        }
    }

    /// Device bytes the engine's device-positions step (sc-24441) holds beyond the static KV, for
    /// a request whose prompt and budget reach `positions` positions with `drafts` drafts per
    /// verify step: the cache's staged position buffers ([`DevicePositions::BYTES`]) and one
    /// step's length-aware attention workspace — a `drafts + 1`-token step over the whole
    /// capacity, the widest head ([`candle_quant_kernels::decode_attention_workspace_bytes`]; it is
    /// freed after each layer, so one is live at a time). `0` when the decoder's caches do not
    /// stage device positions. `None` on overflow.
    ///
    /// [`DevicePositions::BYTES`]: crate::primitives::DevicePositions::BYTES
    fn device_step_bytes(&self, drafts: u32, positions: u64) -> Option<u64> {
        let (active, heads, head_dim) = match self {
            Decoder::Causal(m) => (
                m.device_positions_active(),
                m.config().num_heads,
                m.kv_layout()
                    .layers
                    .iter()
                    .flatten()
                    .map(|l| l.key_dim.max(l.value_dim))
                    .max()
                    .unwrap_or(0),
            ),
            Decoder::Qwen35(m) => (
                m.device_positions_active(),
                m.config().num_heads,
                m.config().head_dim.max(0) as usize,
            ),
        };
        if !active {
            return Some(0);
        }
        let capacity = usize::try_from(positions.checked_add(u64::from(drafts))?).ok()?;
        let queries = usize::try_from(drafts.checked_add(1)?).ok()?;
        let workspace = candle_quant_kernels::decode_attention_workspace_bytes(
            1,
            heads.max(0) as usize,
            queries,
            capacity,
            head_dim,
        );
        u64::try_from(crate::primitives::DevicePositions::BYTES.checked_add(workspace)?).ok()
    }

    /// The tree advertisement a loaded decoder carries (feature SW-F328): the qwen3_5 hybrid but
    /// SenseNova-Loop ([`Qwen35Config::tree_unsupported`]) and every llama-family decoder without
    /// sliding-window or KV-sharing layers ([`CausalLm::tree_unsupported`]) verify up to
    /// [`core_llm::MAX_TREE_ROWS`] candidate rows.
    fn tree_verify_capabilities(&self) -> Option<core_llm::TreeVerifyCapabilities> {
        tree_advertisement(match self {
            Decoder::Causal(m) => m.tree_unsupported(),
            Decoder::Qwen35(m) => m.config().tree_unsupported(),
        })
    }

    /// Whether the decoder's step can be captured as a CUDA graph at all
    /// ([`StepModel::graph_support`](crate::decode::StepModel::graph_support)).
    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        use crate::decode::StepModel;
        match self {
            Decoder::Causal(m) => m.graph_support(),
            Decoder::Qwen35(m) => m.graph_support(),
        }
    }

    /// All devices backing this decoder (`[dev0]` for TP=1, `[dev0, dev1]` for TP=2).
    fn all_devices(&self) -> Vec<Device> {
        match self {
            Decoder::Causal(m) => vec![m.device().clone()],
            Decoder::Qwen35(m) => m.devices(),
        }
    }

    fn tp_size(&self) -> usize {
        match self {
            Decoder::Causal(_) => 1,
            Decoder::Qwen35(m) => m.tp_size(),
        }
    }

    fn tp_transport(&self) -> Option<crate::tp::TpTransport> {
        match self {
            Decoder::Causal(_) => None,
            Decoder::Qwen35(m) => m.tp_transport(),
        }
    }

    /// Per-device bytes a static KV cache of `capacity` positions preallocates for this decoder
    /// (halved per GPU under TP=2) — what a request that ran past that capacity was refused for
    /// (sc-24140).
    fn static_kv_bytes(&self, capacity: usize) -> usize {
        match self {
            Decoder::Causal(m) => m.static_kv_bytes(capacity),
            Decoder::Qwen35(m) => m.per_rank_static_kv_bytes(capacity),
        }
    }

    /// The geometry admission prices for a request on the provider's own growing caches (the
    /// reference paths keep [`REFERENCE_MAX_CHECKPOINTS`](crate::models::qwen35::REFERENCE_MAX_CHECKPOINTS)
    /// — no checkpoint ring — so the recurrent term is one live state per linear layer).
    fn memory_geometry(&self) -> LlmMemoryGeometry {
        self.memory_geometry_with_checkpoints(crate::models::qwen35::REFERENCE_MAX_CHECKPOINTS)
    }

    /// The geometry for a request that runs through the step seam — the speculative engine with
    /// `drafts` drafts per verify step — whose cache ([`StepModel::new_cache_for`] with overshoot
    /// `drafts`) holds a per-token checkpoint ring of `drafts + 2` recurrent states per linear
    /// layer (the step start plus the `K + 1` verify positions; sc-24131), and whose verify step
    /// writes `K + 1` positions past the budget (E6). The recurrent term is exactly the ring —
    /// there is no separate start-of-step checkpoint any more.
    ///
    /// [`StepModel::new_cache_for`]: crate::decode::StepModel::new_cache_for
    fn step_memory_geometry(&self, drafts: usize) -> LlmMemoryGeometry {
        self.memory_geometry_with_checkpoints(drafts.saturating_add(1))
    }

    /// The per-device geometry for a cache whose linear layers can roll back `retained_checkpoints`
    /// positions: `1 + retained_checkpoints` recurrent states per linear layer, priced per rank
    /// ([`Qwen35Model::per_rank_recurrent_state_bytes`]).
    fn memory_geometry_with_checkpoints(&self, retained_checkpoints: usize) -> LlmMemoryGeometry {
        let (query_heads, kv_heads, head_dim, layers, hidden, vocab, recurrent) = match self {
            Decoder::Causal(m) => {
                let c = m.config();
                // The widest layer's KV geometry — the one layer with the largest
                // `kv_heads × head width` — so `layers × kv_heads × head_dim` covers every
                // layer's cache whatever its type, without crossing one layer type's head count
                // with another's width: Gemma 4's full-attention layers can be wider than the
                // scalar `head_dim` / `num_key_value_heads` (its sliding layers'), and
                // DeepSeek-V2's materialized MLA caches full-head `qk_nope + qk_rope` keys
                // (sc-24138, E6 — the step seam's static preallocation is this layout, and the
                // engine path the provider runs for this family allocates it).
                let (kv_heads, head_dim) = m.kv_layout().widest_layer();
                (
                    c.num_heads,
                    kv_heads as i32,
                    head_dim as i32,
                    c.num_layers,
                    c.hidden_size,
                    c.vocab_size,
                    0,
                )
            }
            Decoder::Qwen35(m) => {
                let c = m.config();
                let tp = m.tp_size() as i32;
                (
                    c.num_heads / tp,
                    c.num_kv_heads / tp,
                    c.head_dim,
                    if let Some(plan) = c.sensenova_loop {
                        plan.visits().filter(|&i| !c.is_linear(i)).count()
                    } else {
                        c.num_layers
                    },
                    // The shared estimator charges eight hidden-width FP32
                    // rows per token and uses this term for CUDA graph shapes
                    // too. The Loop carries two residual streams through both
                    // branches (including the FP32 router normalization), and
                    // Qwen4 its own residual streams.
                    c.hidden_size
                        * match (&c.sensenova_loop, &c.qwen4) {
                            (Some(_), _) => 2,
                            (_, Some(qwen4)) => qwen4.residual_streams.count as i32,
                            _ => 1,
                        },
                    c.vocab_size,
                    m.per_rank_recurrent_state_bytes(1 + retained_checkpoints) as u64,
                )
            }
        };
        LlmMemoryGeometry {
            query_heads: query_heads.max(0) as u64,
            kv_heads: kv_heads.max(0) as u64,
            head_dim: head_dim.max(0) as u64,
            layers: layers as u64,
            element_bytes: 4,
            score_element_bytes: 4,
            hidden_size: hidden as u64,
            intermediate_size: self.mlp_width(1, 1),
            vocab_size: vocab as u64,
            recurrent_bytes: recurrent,
        }
    }

    /// [`memory_geometry_with_checkpoints`](Self::memory_geometry_with_checkpoints) for an estimate
    /// that charges every row of a `prompt` at once. That geometry's MLP width holds what a row of
    /// a decode step may allocate, copies of its experts included; a prompt copies them for no more
    /// rows than such a step has.
    fn prompt_memory_geometry(
        &self,
        prompt: usize,
        retained_checkpoints: usize,
    ) -> LlmMemoryGeometry {
        LlmMemoryGeometry {
            intermediate_size: self.mlp_width(prompt.max(retained_checkpoints), prompt),
            ..self.memory_geometry_with_checkpoints(retained_checkpoints)
        }
    }

    /// [`mlp_width`] of this decoder for a forward of `rows` rows.
    fn mlp_width(&self, rows: usize, charged: usize) -> u64 {
        let (dense, experts) = match self {
            Decoder::Causal(m) => (m.config().intermediate_size, m.moe_forward_bytes(rows)),
            Decoder::Qwen35(m) => (
                m.config().intermediate_size / m.tp_size() as i32,
                m.moe_forward_bytes(rows),
            ),
        };
        mlp_width(dense.max(0) as u64, experts, charged)
    }

    fn is_quantized(&self) -> bool {
        match self {
            Decoder::Causal(m) => m.is_quantized(),
            Decoder::Qwen35(m) => m.is_quantized(),
        }
    }

    /// How the decoder computes grouped-query attention (story sc-24132), for the decode record of
    /// the provider's reference loop (the engine stamps its own record from the cache it ran on).
    /// The generic causal family reports what its selector really ran over the growing cache
    /// (sc-24138: `Gqa` by default — the static cache's arithmetic — when every layer can express
    /// it; `Expanded` when that pre-migration arithmetic is selected as a comparison, or when a
    /// layer cannot attend un-expanded: a Gemma 2 soft-cap, a Gemma 4 sliding window, MLA); the
    /// Qwen3.5 hybrid reports its selector. Either reports `DecodeAttention` when its device
    /// positions are active and it attends un-expanded: the reference loop's cached steps then
    /// run the length-aware decode attention (sc-24441).
    fn attn_formulation(&self) -> crate::primitives::AttnFormulation {
        match self {
            Decoder::Causal(m) => m.decode_attention_formulation(m.attn_formulation()),
            Decoder::Qwen35(m) => m.decode_attention_formulation(m.attn_formulation()),
        }
    }

    /// The decoder as the backend-neutral multimodal seam. Both backbones implement [`VlmDecode`]
    /// (the Qwen3.6 hybrid and the generic Qwen3-VL causal decoder), so the provider drives the
    /// image prefill + decode through one trait object rather than forking on the concrete type.
    fn as_vlm(&self) -> &dyn VlmDecode {
        match self {
            Decoder::Causal(m) => m,
            Decoder::Qwen35(m) => m,
        }
    }
}

/// The Qwen-VL vision side of the provider: the ViT tower, the image preprocessor, the multimodal
/// token id + merge size needed to expand placeholders and assign M-RoPE positions, and the device
/// the encoder runs on. Present when the loaded `qwen3_5` (Qwen3.6) or `qwen3_vl` (Qwen3-VL)
/// checkpoint carries `model.visual.*`. The two share the identical Qwen3-VL ViT tower
/// ([`Qwen35VisionModel`]); only the decoder prefill differs (hybrid vs generic-causal).
struct Qwen35Vision {
    tower: VisionTower,
    processor: Qwen35ImageProcessor,
    image_token_id: i32,
    /// The `<|video_pad|>` placeholder token id (151656 for Qwen3-VL) — the per-frame video
    /// placeholder the processor expands to `frame_seqlen` copies. Only reachable when the loaded
    /// config carried a `video_token_id` (which also flips `supports_video` on).
    video_token_id: i32,
    /// Optional `<|vision_start|>` delimiter token id used to anchor pre-vision text prefixes.
    vision_start_token_id: Option<i32>,
    spatial_merge_size: i32,
    device: Device,
}

fn resolve_vision_start_token_id(
    cfg_value: Option<&serde_json::Value>,
    tokenizer: &Tokenizer,
) -> Option<i32> {
    cfg_value
        .and_then(|v| v.get("vision_start_token_id"))
        .and_then(|x| x.as_i64())
        .map(|x| x as i32)
        .or_else(|| {
            tokenizer
                .encode("<|vision_start|>", false)
                .ok()
                .filter(|ids| ids.len() == 1)
                .and_then(|ids| i32::try_from(ids[0]).ok())
        })
}

type SlicedMultimodalSuffix<'a> = (Tensor, [&'a [i32]; 3], &'a [bool]);

fn slice_multimodal_suffix(
    m: &MultimodalPrefill,
    cursor: usize,
) -> crate::error::Result<SlicedMultimodalSuffix<'_>> {
    let total = m.expanded_ids.len();
    let (t, h, w, _) = &m.positions;
    let embeds = if cursor == 0 {
        m.embeds.clone()
    } else {
        m.embeds.narrow(1, cursor, total.saturating_sub(cursor))?
    };
    let pos = [&t[cursor..], &h[cursor..], &w[cursor..]];
    let mask = &m.visual_pos_mask[cursor..];
    Ok((embeds, pos, mask))
}

fn prefix_path_for(
    prefix_on: bool,
    multimodal_without_prefix: bool,
    gemma4_mm: bool,
) -> (&'static str, Option<&'static str>) {
    core_llm::prefix_path_before_lookup(prefix_on, multimodal_without_prefix || gemma4_mm)
}

impl Qwen35Vision {
    /// The visual tokens of `images` and `videos`, and the bytes encoding them needs beside the
    /// encoder ([`VisionTower::load_bytes`]).
    fn estimate_workspace(
        &self,
        images: &[&ImageRef],
        videos: &[&VideoRef],
    ) -> CoreResult<(usize, u64)> {
        let cfg = self.tower.config();
        let patch = cfg.patch_size.max(1) as usize;
        let merge = self.spatial_merge_size.max(1) as usize;
        let temporal = self.processor.temporal_patch_size.max(1);
        let mut tokens = 0usize;
        let mut pixels = 0u64;
        for image in images {
            let (h, w) = self
                .processor
                .smart_resize(image.height as usize, image.width as usize)
                .map_err(|e| to_core(e.into()))?;
            tokens = tokens
                .checked_add((h / patch) * (w / patch) / (merge * merge))
                .ok_or_else(|| {
                    CoreError::InvalidRequest("visual token geometry overflow".into())
                })?;
            pixels = pixels.saturating_add((h as u64).saturating_mul(w as u64).saturating_mul(12));
        }
        for video in videos {
            let frame = video
                .frames
                .first()
                .ok_or_else(|| CoreError::InvalidRequest("video has no frames".into()))?;
            let t = video.frames.len().div_ceil(temporal);
            let (h, w) = self
                .processor
                .smart_resize_with(
                    frame.height as usize,
                    frame.width as usize,
                    t,
                    self.processor.video_min_pixels,
                    self.processor.video_max_pixels,
                )
                .map_err(|e| to_core(e.into()))?;
            tokens = tokens
                .checked_add(t * (h / patch) * (w / patch) / (merge * merge))
                .ok_or_else(|| {
                    CoreError::InvalidRequest("visual token geometry overflow".into())
                })?;
            pixels = pixels.saturating_add(
                (t as u64)
                    .saturating_mul(temporal as u64)
                    .saturating_mul(h as u64)
                    .saturating_mul(w as u64)
                    .saturating_mul(12),
            );
        }
        let required = self
            .tower
            .workspace_bytes(tokens, pixels)
            .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
        Ok((tokens, required))
    }

    /// Encode one image to its merged patch rows `[n_tokens, hidden]` (the merger output is already
    /// the language hidden size — no separate projector), the per-tap **DeepStack** feature sets
    /// (each `[n_tokens, hidden]`, one per `deepstack_visual_indexes` tap — empty for a Qwen3.6
    /// tower), plus the image's `grid_thw` (`[1, h, w]` in patch units). `n_tokens =
    /// (grid_h/merge)·(grid_w/merge)` is the placeholder expansion count.
    fn encode(&self, img: &ImageRef) -> CoreResult<(Tensor, Vec<Tensor>, [i32; 3])> {
        let (pixels, grid) = self
            .processor
            .preprocess(
                &img.pixels,
                img.width as usize,
                img.height as usize,
                &self.device,
            )
            .map_err(to_core)?;
        let out = self
            .tower
            .get()?
            .forward_within(&pixels, &grid, self.tower.attention_scores())
            .map_err(to_core)?;
        Ok((out.pooler_output, out.deepstack_features, grid[0]))
    }

    /// What a request that needs `required` bytes, `encoding` of them to encode its images, needs
    /// when the encoder is freed as soon as it has run (before the request, if it has no images):
    /// the larger of encoding and decoding, where decoding also holds the encoder's output and
    /// gains the bytes of an encoder that is loaded now. `None` for an encoder that stays loaded.
    fn required_freeing_tower(
        &self,
        required: u64,
        encoding: u64,
        visual_tokens: usize,
    ) -> Option<u64> {
        let freed = self.tower.freeable_bytes()?;
        let cfg = self.tower.config();
        let features = (visual_tokens as u64)
            .saturating_mul(cfg.out_hidden_size.max(0) as u64)
            .saturating_mul(1 + cfg.deepstack_visual_indexes.len() as u64)
            .saturating_mul(4);
        let decoding = required
            .saturating_sub(encoding)
            .saturating_add(features)
            .saturating_sub(freed);
        Some(encoding.max(decoding))
    }

    /// Encode one **video** (sampled frames) to its merged patch rows `[grid_t·n_per_frame, hidden]`,
    /// the per-tap DeepStack features, and the `video_grid_thw` (`[grid_t, h, w]`). The ViT tower is
    /// modality-agnostic — it processes the `grid_t` temporal patches as a block-diagonal-masked frame
    /// sequence exactly like multiple images — so this reuses `forward_with_deepstack`. The per-frame
    /// timestamp tokens are rendered separately (Text–Timestamp Alignment); here we only produce the
    /// visual features and the grid.
    fn encode_video(&self, video: &VideoRef) -> CoreResult<(Tensor, Vec<Tensor>, [i32; 3])> {
        let frames: Vec<(&[u8], usize, usize)> = video
            .frames
            .iter()
            .map(|f| (f.pixels.as_slice(), f.width as usize, f.height as usize))
            .collect();
        let (pixels, grid) = self
            .processor
            .preprocess_video(&frames, &self.device)
            .map_err(to_core)?;
        let out = self
            .tower
            .get()?
            .forward_within(&pixels, &[grid], self.tower.attention_scores())
            .map_err(to_core)?;
        Ok((out.pooler_output, out.deepstack_features, grid))
    }
}

/// The prepared multimodal prefill: the image-token-expanded prompt ids, the decoder input embeds
/// with image features spliced in, the interleaved M-RoPE position rows + delta, the per-position
/// visual mask (`true` at image-token positions), and the per-tap DeepStack feature sets fused into
/// the first decoder layers.
struct MultimodalPrefill {
    expanded_ids: Vec<i32>,
    embeds: Tensor,
    positions: (Vec<i32>, Vec<i32>, Vec<i32>, i32),
    visual_pos_mask: Vec<bool>,
    deepstack: Vec<Tensor>,
}

/// Gemma 4's prepared multimodal prefill: the marker-expanded prompt ids and the decoder input
/// embeds with vision / audio feature rows spliced onto the soft-token positions.
///
/// Deliberately *not* [`MultimodalPrefill`]: Gemma 4 has no M-RoPE, no positional compression, and
/// no DeepStack taps, so there is no `mrope_delta` to shift the continuation by and no per-position
/// visual mask to build. Reusing the Qwen-VL struct would mean carrying four fields that must be
/// filled with values that mean nothing here.
struct Gemma4Prefill {
    expanded_ids: Vec<i32>,
    embeds: Tensor,
    /// Per-token bidirectional vision block IDs (`-1` for non-visual/BOI/EOI, `0, 1, ...` per span).
    block_ids: Vec<i32>,
}

/// A [`Decode`] wrapper that shifts the RoPE offset by a constant `delta` for the post-prompt
/// continuation of a multimodal decode. Image tokens compress the position cursor, so the text
/// positions that follow the prompt are `cache_len + mrope_delta`, not `cache_len`; the new tokens
/// are text, so a single shifted 1-D position is the correct (interleaved-)M-RoPE position. Drives
/// either backbone through [`VlmDecode`]'s [`Decode`] supertrait — each decoder downcasts its own
/// cache inside `step`, so no concrete-type fork is needed here.
struct Shifted<'a> {
    model: &'a dyn VlmDecode,
    delta: i32,
}

impl Decode for Shifted<'_> {
    fn make_cache(&self) -> Box<dyn KvCache> {
        self.model.make_cache()
    }

    fn device(&self) -> &Device {
        self.model.device()
    }

    fn step(
        &self,
        ids: &Tensor,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> crate::error::Result<Tensor> {
        self.model.step(ids, cache, offset + self.delta)
    }

    fn check_collective_error(&self) -> crate::error::Result<()> {
        self.model.check_collective_error()
    }
}

/// Collect the image blocks of a conversation, in order.
fn collect_images(messages: &[Message]) -> Vec<&ImageRef> {
    messages
        .iter()
        .flat_map(|m| {
            m.content.iter().filter_map(|c| match c {
                Content::Image(img) => Some(img),
                Content::Text(_) | Content::Video(_) | Content::Audio(_) => None,
            })
        })
        .collect()
}

/// Collect the video blocks of a conversation, in order.
fn collect_videos(messages: &[Message]) -> Vec<&VideoRef> {
    messages
        .iter()
        .flat_map(|m| {
            m.content.iter().filter_map(|c| match c {
                Content::Video(v) => Some(v),
                Content::Text(_) | Content::Image(_) | Content::Audio(_) => None,
            })
        })
        .collect()
}

/// Collect the audio blocks of a conversation, in order.
fn collect_audio(messages: &[Message]) -> Vec<&AudioRef> {
    messages
        .iter()
        .flat_map(|m| {
            m.content.iter().filter_map(|c| match c {
                Content::Audio(a) => Some(a),
                Content::Text(_) | Content::Image(_) | Content::Video(_) => None,
            })
        })
        .collect()
}

fn request_media_workspace_bytes(messages: &[Message]) -> CoreResult<u64> {
    messages.iter().try_fold(0u64, |total, message| {
        message.content.iter().try_fold(total, |total, content| {
            let bytes = match content {
                Content::Image(image) => (image.pixels.len() as u64).saturating_mul(4),
                Content::Video(video) => video.frames.iter().fold(0u64, |sum, frame| {
                    sum.saturating_add((frame.pixels.len() as u64).saturating_mul(4))
                }),
                Content::Audio(audio) => (audio.samples.len() as u64).saturating_mul(16),
                Content::Text(_) => 0,
            };
            total
                .checked_add(bytes)
                .ok_or_else(|| CoreError::InvalidRequest("media workspace overflow".into()))
        })
    })
}

/// Gemma 4's rendered image marker — the single token its chat template emits for an image part,
/// which the processor (here, [`LlamaProvider::prepare_gemma4`]) expands into
/// `boi` + N soft tokens + `eoi`.
const GEMMA4_IMAGE_MARKER: &str = "<|image|>";
/// Gemma 4's rendered audio marker, expanded to `boa` + M soft tokens + `eoa`.
const GEMMA4_AUDIO_MARKER: &str = "<|audio|>";

/// Replace each image/audio block with Gemma 4's marker text so the (content-free) core-llm chat
/// template contract renders exactly what the model's own Jinja template renders for a typed image /
/// audio part. Video is refused rather than silently rendered as an image: Gemma 4 declares a
/// `video_token_id`, but this provider ships no frame-sampling path for it, and quietly dropping the
/// frames would answer a question about a video from its text alone.
fn substitute_gemma4_placeholders(messages: &[Message]) -> CoreResult<Vec<Message>> {
    messages
        .iter()
        .map(|m| {
            let content = m
                .content
                .iter()
                .map(|c| match c {
                    Content::Image(_) => Ok(Content::text(GEMMA4_IMAGE_MARKER)),
                    Content::Audio(_) => Ok(Content::text(GEMMA4_AUDIO_MARKER)),
                    Content::Text(t) => Ok(Content::Text(t.clone())),
                    Content::Video(_) => Err(CoreError::Unsupported(
                        "[candle-llama] Gemma 4: video input is not supported by this provider \
                         (no frame-sampling path); send frames as individual images"
                            .to_string(),
                    )),
                })
                .collect::<CoreResult<Vec<_>>>()?;
            Ok(Message {
                role: m.role,
                content,
                thinking: m.thinking.clone(),
                tool_calls: m.tool_calls.clone(),
            })
        })
        .collect()
}

/// Load a checkpoint's `tokenizer.json`, preserving reply markers for `Qwen4` and canonical
/// `Architecture::Gemma4`.
fn load_provider_tokenizer(
    dir: &Path,
    arch: Architecture,
    qwen4: Option<&Qwen4Moe>,
) -> CoreResult<Tokenizer> {
    if arch == Architecture::Glimmer {
        return core_llm::glimmer::load_tokenizer(dir);
    }
    match (qwen4, arch == Architecture::Gemma4) {
        (Some(_), _) => core_llm::qwen4::load_tokenizer(dir),
        (None, true) => core_llm::gemma4::load_tokenizer(dir),
        (None, false) => Tokenizer::from_file(dir.join("tokenizer.json")),
    }
}

/// The compute dtype of the loaded decoder.
fn model_dtype(model: &Decoder) -> DType {
    match model {
        Decoder::Causal(m) => m.compute_dtype(),
        // Gemma 4 never dispatches to the Qwen3.6 hybrid; this arm exists so the helper is total.
        Decoder::Qwen35(m) => m.compute_dtype(),
    }
}

/// The Text–Timestamp-Alignment placeholder text for one video: per merged frame, a
/// `<{t:.1f} seconds>` timestamp tag followed by `<|vision_start|><|video_pad|><|vision_end|>`
/// (exactly `Qwen3VLProcessor.replace_video_token`). The single `<|video_pad|>` per frame is expanded
/// to `frame_seqlen` copies after tokenizing.
fn video_placeholder_text(video: &VideoRef, temporal_patch_size: usize) -> String {
    let merged = merged_frame_timestamps(&video.timestamps, temporal_patch_size);
    let mut out = String::new();
    for t in merged {
        out.push_str(&format!("<{t:.1} seconds>"));
        out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
    }
    out
}

/// Replace each image/video block with its Qwen-VL placeholder text so the (text-only) chat template
/// renders the vision framing verbatim. Images become `<|vision_start|><|image_pad|><|vision_end|>`
/// (one `image_pad`, expanded to the per-image patch count after tokenizing); videos become the
/// per-frame Text–Timestamp-Alignment string
/// `<{t} seconds><|vision_start|><|video_pad|><|vision_end|>` (one `video_pad` per frame, each
/// expanded to `frame_seqlen` after tokenizing). Keeps the core-llm template contract image/video-free.
fn substitute_vision_placeholders(
    messages: &[Message],
    temporal_patch_size: usize,
) -> CoreResult<Vec<Message>> {
    const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
    messages
        .iter()
        .map(|m| {
            let content = m
                .content
                .iter()
                .map(|c| {
                    match c {
                    Content::Image(_) => Ok(Content::text(IMAGE_PLACEHOLDER)),
                    Content::Video(v) => {
                        v.validate().map_err(CoreError::InvalidRequest)?;
                        Ok(Content::text(video_placeholder_text(v, temporal_patch_size)))
                    }
                    Content::Text(t) => Ok(Content::Text(t.clone())),
                    // The Qwen-VL path has no audio projector, and this provider's `supports_audio`
                    // is false for every Qwen checkpoint, so `validate` rejects an audio-carrying
                    // request before substitution. Erroring here rather than dropping the block
                    // means that if that invariant ever breaks, the request fails loudly instead of
                    // being answered from its text alone.
                    Content::Audio(_) => Err(CoreError::Unsupported(
                        "[candle-llama] the Qwen-VL path carries no audio; an audio block reached \
                         placeholder substitution, which the capability gate should have rejected"
                            .to_string(),
                    )),
                }
                })
                .collect::<CoreResult<Vec<_>>>()?;
            Ok(Message {
                role: m.role,
                content,
                thinking: m.thinking.clone(),
                tool_calls: m.tool_calls.clone(),
            })
        })
        .collect()
}

/// Expand each `token` placeholder in `ids` into `counts[i]` copies (the i-th occurrence's merged
/// patch / per-frame count), in order. Errors if the placeholder count and the supplied count
/// disagree. Called once per visual token id (`image_token_id`, then `video_token_id`); each call
/// only touches its own token, so order across the two is preserved.
fn expand_vision_placeholders(
    ids: &[i32],
    token: i32,
    counts: &[usize],
) -> crate::error::Result<Vec<i32>> {
    use crate::error::Error;
    let mut out = Vec::with_capacity(ids.len());
    let mut ci = 0usize;
    for &id in ids {
        if id == token {
            let n = *counts.get(ci).ok_or_else(|| {
                Error::Msg(format!(
                    "qwen-vl vision: {} placeholders for token {token} but only {} counts supplied",
                    ci + 1,
                    counts.len()
                ))
            })?;
            ci += 1;
            out.extend(std::iter::repeat_n(token, n));
        } else {
            out.push(id);
        }
    }
    if ci != counts.len() {
        return Err(Error::Msg(format!(
            "qwen-vl vision: {ci} placeholders for token {token} rendered but {} counts supplied",
            counts.len()
        )));
    }
    Ok(out)
}

/// A generic Llama provider implementing [`core_llm::TextLlm`].
pub struct LlamaProvider {
    descriptor: TextLlmDescriptor,
    architecture: Architecture,
    model: Decoder,
    /// Complete checkpoint-native Qwen3.8 MTP predictor. Its absence never affects ordinary
    /// autoregressive inference and is reflected by an absent MTP capability.
    mtp: Option<Qwen35Mtp>,
    tokenizer: Tokenizer,
    template: Box<dyn ChatTemplate>,
    tool_call_format: Option<ToolCallFormat>,
    thinking_markers: (&'static str, &'static str),
    stop_tokens: Vec<i32>,
    /// Cached per-vocab decode table for constrained decoding — built once (it decodes the whole
    /// vocabulary) on the first JSON-constrained request, then reused.
    constraint_table: OnceCell<ConstraintDecodeTable>,
    /// The Qwen3.6 vision tower + preprocessor, present iff this is a `qwen3_5` checkpoint carrying
    /// `model.visual.*`. Drives the image path in [`LlamaProvider::generate`].
    vision: Option<Qwen35Vision>,
    /// Gemma 4's encoder-free vision embedder and/or audio projector, present iff this is a Gemma 4
    /// checkpoint that actually ships them (sc-18772). Independent of [`vision`](Self::vision):
    /// Gemma 4 does not use the Qwen-VL ViT/M-RoPE/DeepStack machinery at all.
    gemma4: Option<Gemma4Runtime>,
    /// Gemma 4 ViT vision tower (`model.vision_tower.*` + `model.embed_vision.*`) for canonical
    /// `Architecture::Gemma4` checkpoints (31B / 26B-A4B). Separate from `Gemma4Unified` `gemma4`.
    gemma4_vision: Option<Gemma4VisionModel>,
    glimmer_vision: Option<vision_tower::GlimmerTower>,
    /// The measured [`DecodeRecord`] of the most recent [`TextLlm::generate`] call — which decode
    /// path ran and its counters (sc-24129). The backend-neutral `TextLlmOutput` carries only the
    /// MTP subset (`MtpStats`); the full record is read back through
    /// [`LlamaProvider::last_decode_record`].
    last_decode: Mutex<Option<DecodeRecord>>,
    /// What the load produced (sc-24135): the requested weight format and the resident weight
    /// census by projection kind (the qwen3_5 and — sc-24140 — llama families). Read through
    /// [`LlamaProvider::load_record`].
    load_record: LoadRecord,
    /// Which loop a request whose speculation is off decodes on, for both families (sc-24138,
    /// sc-24140): [`DecodePath::StepModel`] — the unified engine over the step seam on the static
    /// KV cache, the default — or [`DecodePath::Reference`], the `Decode` loop kept as the parity
    /// oracle. Selected with [`LlamaProvider::set_decode_path`].
    decode_path: DecodePath,
    /// The cross-turn prefix cache (sc-24437): one per loaded model, every decoder family, under
    /// the byte budget [`load`](Self::load) admitted.
    prefix: Mutex<PrefixCache>,
    /// The resident draft model for `draft_model` speculation (sc-24436), present iff the load
    /// named a compatible one ([`LoadSpec::draft_source`]); `draft_model` is advertised exactly
    /// then. A second decoder on the target's device, driven by the engine as a
    /// [`DraftModelProposer`] with its own static cache per request.
    draft: Option<ResidentDraft>,
    /// Google's KV-sharing Gemma 4 assistant draft (`Gemma4AssistantForCausalLM`, SW-7412).
    gemma4_assistant: Option<ResidentGemma4Assistant>,
    /// The resident block draft for `block_draft` speculation (SW-F360, SW-7197), present iff the
    /// load's named draft is a block draft (its `architectures`) that fits this Qwen3.5/3.8 or
    /// Qwen4 target; `block_draft` is advertised exactly then.
    block_draft: Option<ResidentBlockDraft>,
    /// What became of the load's named draft (resident, or refused with the reason), reported in
    /// [`TextLlm::load_report`]. `None` when no draft was named.
    draft_report: Option<DraftReport>,
    /// What became of a load's dedicated `block_draft_source` (SW-7413), reported in
    /// [`TextLlm::load_report`]. `None` when no separate `block_draft_source` was named.
    block_draft_report: Option<DraftReport>,
    /// Defaults-table prefix-checkpoint mode (`off` | `auto`) used when a request leaves it unset.
    prefix_checkpoints_default: PrefixCheckpointMode,
    /// The speculative option a request that leaves it unset runs with (E5, sc-24446): the
    /// device's defaults-table row ([`crate::device::decode_defaults`]) unless
    /// [`set_speculative_default`](LlamaProvider::set_speculative_default) overrides it.
    speculative_default: core_llm::Speculative,
    /// The loaded decoder's compressed-KV table family (sc-20683), named by the same
    /// [`core_llm::qualified_kv_model_family`] rule the MLX backend uses, so a request reaches the same
    /// policy decision on both backends. Candle has no fused compressed-domain reader, so every
    /// generation runs dense and reports why ([`LlamaProvider::kv_cache_plan`]).
    kv_family: Option<core_llm::KvModelFamily>,
    /// Validated external PEFT LoRA adapter identity bound to this loaded provider, if any.
    adapter_identity: Option<core_llm::AdapterIdentity>,
    /// Snapshot-observed base checkpoint and template identity used when capturing native RL
    /// policy traces (`SW-7298`). `None` for non-Qwen architectures or `from_parts` loads without
    /// snapshot files.
    observed_policy: Option<core_llm::ObservedBasePolicy>,
    /// Component-residency policy selected at load (`SW-7429` / `OPT-2`).
    offload_policy: core_llm::OffloadPolicy,
}

/// A draft model resident beside its target (sc-24436).
struct ResidentDraft {
    /// The draft decoder.
    model: Decoder,
    /// Leading draft ids it may propose — its tokenizer's tokens
    /// ([`core_llm::draft_compatibility`]); a padding row never becomes a draft.
    proposable: usize,
    /// The target's logits width, which the draft's logits are shaped to.
    width: usize,
    /// The draft's own context window (`0`: unbounded): a request reaching past it runs `auto`
    /// instead ([`core_llm::fit_draft_context`], E2).
    context: usize,
}

/// Google's KV-sharing Gemma 4 assistant draft resident beside its target (`SW-7412`).
struct ResidentGemma4Assistant {
    model: Gemma4Assistant,
    context: usize,
}

/// A block draft resident beside its target. Original Glimmer assistants
/// retain the metadata used to seal, price and restore their exact tier.
struct ResidentBlockDraft {
    glimmer: Option<core_llm::glimmer::draft::VerifiedDraft>,
    model: crate::models::BlockDraft,
    /// Optional draft-only quantized shadow copy of a dense BF16 target's `lm_head` (SW-7353 AC2).
    shadow_head: Option<crate::models::block_draft::DraftShadowHead>,
    /// What the decode report names it by (E8).
    report: core_llm::DecodeDraft,
}

/// The fallback a `block_draft` plan names on a provider with no resident block draft.
const BLOCK_DRAFT_NOT_LOADED: &str = "speculative: `block_draft` has no block draft loaded \
     beside this target; decoded without a proposer";

/// The load estimate of a named block draft (SW-F360 E8), from the shared pricing at its
/// requested precision: on the device its resident arrays plus twice its largest load group's
/// window ([`core_llm::BlockDraftConfig::load_bytes_with_shadow_head`]) and the CUDA row padding
/// of each GGML projection (plus any dense-target quantized shadow `lm_head`); on the host one
/// group's BF16 sources and their f32 quantizer inputs (plus shadow staging). `None` when
/// `spec.source` is not a block draft.
fn block_draft_load_estimate(
    spec: &LoadSpec,
    cuda: bool,
) -> Option<CoreResult<LoadMemoryEstimate>> {
    let dir = spec.source_path();
    core_llm::BlockDraftFormat::of_dir(dir)?;
    let refused = |e: core_llm::BlockDraftRefusal| CoreError::Load(e.to_string());
    Some((|| {
        let cfg = core_llm::BlockDraftConfig::read(dir).map_err(refused)?;
        let precision =
            core_llm::BlockDraftPrecision::from_request(spec.draft_quantize).map_err(refused)?;
        let shadow =
            core_llm::BlockDraftPrecision::from_shadow_head_request(spec.draft_lm_head_quantize)
                .map_err(refused)?;
        let effective_shadow = spec.quantize.is_none().then_some(shadow).flatten();
        let ggml_pad = |p| {
            ggml_device_bytes(
                0,
                match p {
                    core_llm::BlockDraftPrecision::Q8 => candle_core::quantized::GgmlDType::Q8_0,
                    core_llm::BlockDraftPrecision::Q4 => candle_core::quantized::GgmlDType::Q4K,
                },
            )
            .unwrap_or(0)
        };
        let device = cfg
            .load_bytes_with_shadow_head(precision, effective_shadow)
            .saturating_add(
                ggml_pad(precision).saturating_mul(cfg.quantized_matrices().len() as u64),
            )
            .saturating_add(effective_shadow.map_or(0, ggml_pad));
        let window = cfg
            .load_groups()
            .iter()
            .map(|g| g.window)
            .max()
            .unwrap_or(0);
        let shadow_staging = if effective_shadow.is_some() {
            (cfg.vocab_size as u64)
                .min(core_llm::BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS as u64)
                .saturating_mul(cfg.hidden_size as u64)
                .saturating_mul(4)
        } else {
            0
        };
        // DSpine's refinement reads the target or shadow head's candidate rows in place through
        // one 8-byte address per vocabulary row (`HeadRows::Indexed`, SW-7197), uploaded beside the
        // draft.
        let device = match cfg.format {
            core_llm::BlockDraftFormat::DSpine => {
                device.saturating_add((cfg.vocab_size as u64).saturating_mul(8))
            }
            core_llm::BlockDraftFormat::DFlash2 => device,
        };
        // A host load holds the draft (and any shadow head) on the host too; on CUDA,
        // `DraftShadowHead::from_dense_weight` builds one aligned quantized host buffer before
        // uploading to device.
        let shadow_host = if cuda {
            effective_shadow.map_or(0, |p| {
                cfg.shadow_lm_head_resident_bytes(Some(p))
                    .saturating_add(ggml_pad(p))
            })
        } else {
            0
        };
        let host = window
            .saturating_mul(3)
            .saturating_add(shadow_staging)
            .saturating_add(shadow_host)
            + if cuda { 0 } else { device };
        let payload = core_llm::checkpoint_payload_bytes(dir)?;
        Ok(LoadMemoryEstimate {
            payload_bytes: payload,
            host_required_bytes: host,
            device_required_bytes: cuda.then_some(device),
            prefix_cache_bytes: 0,
            source_bytes: 0,
            cast_copy_bytes: 0,
            quantized_copy_bytes: 0,
            graph_param_cache_bytes: 0,
        })
    })())
}

/// The load spec of a named draft (sc-24436): its own source, text-only, at the target's
/// load-time tier and CUDA-graph policy, naming no draft itself.
fn draft_load_spec(spec: &LoadSpec, source: &str) -> LoadSpec {
    LoadSpec {
        source: source.to_string(),
        quantize: spec.quantize,
        cuda_graphs: spec.cuda_graphs,
        // A draft keeps no cross-turn prefix cache of its own (sc-24437), and no companion head.
        prefix_cache_bytes: Some(0),
        draft_quantize: spec.draft_quantize,
        draft_lm_head_quantize: spec.draft_lm_head_quantize,
        cancel: spec.cancel.clone(),
        ..Default::default()
    }
}

/// What a request's `draft_model` proposer holds beside the target (E7, sc-24436): the draft's
/// own prefill of the same prompt and a static cache of the request's reach plus the `K + 1`
/// draft positions a step writes, with — for a hybrid draft — the `K + 2` retained recurrent
/// checkpoints [`DraftModelProposer`] keeps; and, when the draft's caches stage device positions
/// (the CUDA default, sc-24441), their position buffers and one step's decode-attention workspace
/// over that reach ([`Decoder::device_step_bytes`]). `None` on overflow.
fn draft_request_bytes(
    draft: &Decoder,
    admitted_prompt: usize,
    max_new_tokens: u32,
    drafts: u32,
) -> Option<u64> {
    let budget = max_new_tokens.checked_add(drafts.checked_add(1)?)?;
    // The draft's cache holds the request's reach plus the `K + 1` positions a step writes
    // (`new_cache_for(capacity, K + 1)`), and its widest step is a `K + 1`-token replay:
    // `device_step_bytes` spans `positions + K` with `K + 1` queries.
    let positions = u64::try_from(admitted_prompt)
        .ok()?
        .checked_add(u64::from(max_new_tokens))?
        .checked_add(1)?;
    core_llm::estimate_chunked_request_bytes_with_recurrent_copies(
        admitted_prompt,
        budget,
        draft.prompt_memory_geometry(
            admitted_prompt,
            usize::try_from(drafts).ok()?.checked_add(2)?,
        ),
        0,
        0,
        EAGER_ATTN_QUERY_CHUNK_SIZE,
        1,
    )?
    .checked_add(draft.device_step_bytes(drafts, positions)?)
}

/// What a request's `block_draft` proposer holds beside the target (SW-F360 E8): the shared
/// pricing ([`core_llm::BlockDraftConfig::request_bytes`] — the tapped rows it reads, its
/// window-bounded context and a step's transients) plus what Candle's scoring adds: DSpine scores
/// every refined `(row, sender)` pair against the row's `K` candidates through the target head's
/// row access `head` ([`HeadRows::workspace_bytes`](crate::primitives::head_rows::HeadRows::workspace_bytes)
/// — the gathered rows or the indexed GEMV's activation copy, and the `drafts × K × K` scores;
/// the whole head's logits only where the head has no row access). `act` is the target's
/// activation width in bytes. `None` on overflow.
fn block_draft_request_bytes(
    draft: &crate::models::BlockDraft,
    head: Option<&crate::primitives::head_rows::HeadRows>,
    act: u64,
    prompt: usize,
    max_new_tokens: u32,
    drafts: u32,
) -> Option<u64> {
    let cfg = draft.config();
    let width = usize::try_from(drafts).ok()?;
    let refined = match (cfg.format, head) {
        (core_llm::BlockDraftFormat::DSpine, Some(head)) => head.workspace_bytes(
            width as u64,
            cfg.head_topk as u64,
            cfg.head_topk as u64,
            cfg.vocab_size as u64,
            cfg.hidden_size as u64,
            act,
        )?,
        // A DSpine draft is attached only with its head access built.
        (core_llm::BlockDraftFormat::DSpine, None) => return None,
        (core_llm::BlockDraftFormat::DFlash2, _) => 0,
    };
    cfg.request_bytes(prompt, max_new_tokens, width, act)?
        .checked_add(refined)
}

/// The load telemetry of a [`LlamaProvider`] (sc-24135, epic sc-24128 E2): which weight format was
/// requested and which projection kinds the decoder actually holds, with their resident bytes.
///
/// An NVFP4 request never reports a dense projection under an NVFP4 label: the qwen3_5 family
/// loads every requested projection under `census.projections.nvfp4` or fails at load, and the
/// llama family (sc-24140) keeps a projection whose shape the FP4 GEMM cannot serve dense, counted
/// under `census.projections.dense` — this record is how a caller (and the evidence harness)
/// sees which, and reads the resident bits/param.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadRecord {
    /// The load-time weight format the caller requested (`None` = the checkpoint's own dtype, or
    /// its persisted `quantization` block).
    pub requested: Option<Quantize>,
    /// The decoder's resident weights by projection kind (target plus native MTP predictor): the
    /// qwen3_5-family decoders and, since sc-24140, the llama family (`CausalLm`, safetensors or
    /// GGUF); `None` for the Prism/Bonsai GGUF hybrid and a provider assembled from parts.
    pub census: Option<WeightCensus>,
    /// The CUDA-graph switch this provider was loaded under (sc-24139): `LoadSpec::cuda_graphs`,
    /// else the process switch at load time. The CUDA stream is settled at load, so every
    /// generation runs under this switch rather than whatever the process switch says later.
    /// `None` for a provider assembled without a load ([`LlamaProvider::from_parts`]), which
    /// follows the process switch.
    pub cuda_graphs: Option<bool>,
    /// Every feature the load asked for but did not deliver, each named by the feature:
    /// `mtp_head: …`, a companion MTP head ([`LoadSpec::mtp_head_source`]) that was refused by
    /// load admission, did not match the target, or named a non-Qwen3.5 target; and, with the
    /// CUDA-graph switch on, `cuda_graphs: <graph_support reason>` for a decoder whose step the
    /// graph runner can never capture (sc-24441), known at load so a product can disable its
    /// graph toggle before the first generation. The target still loaded (epic sc-24432 E2).
    pub fallbacks: Vec<String>,
    /// The cross-turn prefix cache's byte budget the load settled (sc-24437): the requested
    /// budget clamped to the headroom admission left. `None` for a provider assembled without a
    /// load.
    pub prefix_cache_bytes: Option<u64>,
    /// What the **target** decoder's own projections hold (SW-7200), taken from its census before
    /// a predictor's joins it (`record_predictor`): the tier `auto`'s
    /// block-draft decision is keyed by. A companion MTP head stored MLX-affine Q4 is re-packed to
    /// Q8_0 and would otherwise make a Q4_K target mixed. `None` without a census.
    pub target_quantization: Option<core_llm::ResidentQuantization>,
}

/// Why a load whose CUDA-graph switch is on can never capture (sc-24441, E3): the device-and-build
/// refusal (`device`, already worded `cuda_graphs: …`) first, else the decoder's own
/// [`graph_support`](crate::decode::StepModel::graph_support) refusal as `cuda_graphs: <reason>`;
/// `None` when both can capture.
fn graph_load_refusal(
    device: Option<String>,
    decoder: std::result::Result<(), &'static str>,
) -> Option<String> {
    device.or_else(|| decoder.err().map(|reason| format!("cuda_graphs: {reason}")))
}

/// The load fallback Candle names for a companion MTP head requested on a target outside the
/// Qwen3.5/3.8 family, which has no predictor path to attach it to.
pub const CANDLE_MTP_HEAD_FALLBACK: &str = core_llm::COMPANION_MTP_FAMILY_REFUSAL;

impl LoadRecord {
    /// A record of the target decoder's own `census`, its resident quantization taken now — before
    /// any predictor joins the census.
    fn of_target(census: Option<WeightCensus>) -> Self {
        Self {
            target_quantization: census.map(|c| c.projections.resident_quantization()),
            census,
            ..Self::default()
        }
    }

    /// Add a predictor's weights (a native or companion MTP head) to the census; the target's
    /// resident quantization stays the target's.
    fn record_predictor(&mut self, predictor: &WeightCensus) {
        if let Some(census) = self.census.as_mut() {
            census.merge(predictor);
        }
    }

    /// The target's resident quantization (SW-7200); unknown without a census.
    pub fn target_quantization(&self) -> core_llm::ResidentQuantization {
        self.target_quantization
            .unwrap_or(core_llm::ResidentQuantization::Unknown)
    }

    /// The numeric policy a completed report binds: the resident weight format the census
    /// observed and the device, whenever a census exists — a dense load (`requested = None`)
    /// observes it too. `requested_quantization` is `null` for a load that requested none.
    pub(crate) fn numeric_policy(&self, device: String) -> Option<serde_json::Value> {
        self.census.as_ref()?;
        Some(serde_json::json!({
            "requested_quantization": self.requested.map(|requested| format!("{requested:?}")),
            "resident_projections": format!("{:?}", self.report().projections),
            "device": device,
        }))
    }

    /// The backend-neutral report a product renders (sc-24139): the requested format, the
    /// projection kinds actually resident (only the kinds present) and the CUDA-graph switch the
    /// load settled ([`cuda_graphs`](Self::cuda_graphs)).
    pub fn report(&self) -> core_llm::LoadReport {
        let projections = self
            .census
            .map(|census| census.projections.report())
            .unwrap_or_default();
        core_llm::LoadReport {
            requested: self.requested,
            projections,
            cuda_graphs: self.cuda_graphs,
            fallbacks: self.fallbacks.clone(),
            prefix_cache_bytes: self.prefix_cache_bytes,
            draft: None,
            block_draft: None,
            adapter: None,
        }
    }
}

/// Whether Gemma 4's vision path has been validated end-to-end, and may therefore be advertised.
///
/// **`false`** (sc-18772). The front-end is implemented and its pieces are unit-tested, but its
/// end-to-end behaviour could not be demonstrated on real weights, and two of its steps had to be
/// chosen without a reference implementation to check against (upstream `transformers` with
/// `Gemma4Unified` is not available offline):
///
/// * the patch-grid tiling — how an arbitrary aspect ratio maps onto a patch grid within the
///   280-soft-token budget, and
/// * the resampling of the 1120-entry positional table onto that grid.
///
/// Measured on `google/gemma-4-12B-it` at Q4 on CPU, through this provider:
///
/// * a text-only prompt through the SAME provider instance answers cleanly ("The sun dipped below
///   the horizon, bleeding hues of molten gold ...");
/// * audio conditioning answers cleanly and discriminates content (a 440 Hz tone is described as
///   "a low-frequency, rhythmic thumping or pulsing", silence as "I cannot hear anything");
/// * an image-conditioned prompt degenerates into a `thought` loop and, where it emits anything
///   else, describes the input as **audio**. The span itself is correct — 261 prompt tokens for a
///   17-token question is exactly `boi + 11x22 soft tokens + eoi` — so the framing and expansion
///   are right and the *features* are wrong. Both plausible patch flattening orders (row-major and
///   the channel-major Conv2d equivalent) were tried on real weights and fail the same way.
///
/// Advertising vision on that evidence is exactly the advertised-but-absent failure this story
/// forbids, so an image-carrying request is REJECTED by the capability gate rather than answered
/// from its text. The embedder and its host-side geometry stay in the tree, unadvertised and
/// unreachable, so the next attempt starts from them and from the real-weight leg that must pass
/// before this returns `true` (`gemma4_answers_about_an_image` in the breadth suite).
fn gemma4_vision_is_validated() -> bool {
    false
}

/// Gemma 4's loaded multimodal front-ends plus the tensor context they build in.
struct Gemma4Runtime {
    mm: Gemma4Mm,
    dtype: DType,
    device: Device,
}

/// Qwen3.5/3.8 ships both VLM-wrapped and flat text-only checkpoints. The decoder math is the
/// same; only the root of its HF tensor names differs. Reject mixed roots rather than silently
/// choosing one set of weights from an ambiguous snapshot.
pub(crate) fn qwen35_dense_prefix(has_key: impl Fn(&str) -> bool) -> CoreResult<&'static str> {
    match (
        has_key("model.language_model.embed_tokens.weight"),
        has_key("model.embed_tokens.weight"),
    ) {
        (true, false) => Ok("model.language_model"),
        (false, true) => Ok("model"),
        (false, false) => Err(CoreError::Load(
            "qwen3_5 checkpoint has no wrapped or flat decoder embeddings".into(),
        )),
        (true, true) => Err(CoreError::Load(
            "qwen3_5 checkpoint has both wrapped and flat decoder embeddings".into(),
        )),
    }
}

/// Whether a parsed config is the frozen Qwen3.8 parent served by this release. Keep this
/// deliberately narrower than the generic Qwen3.5 decoder so flat text-only fine-tunes retain
/// their existing CPU support.
fn is_frozen_qwen38_config(config: &Value) -> bool {
    let text = config.get("text_config").and_then(Value::as_object);
    config.get("model_type").and_then(Value::as_str) == Some("qwen3_5")
        && config
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|architectures| {
                architectures.iter().any(|architecture| {
                    architecture.as_str() == Some("Qwen3_5ForConditionalGeneration")
                })
            })
        && text.is_some_and(|text| {
            text.get("model_type").and_then(Value::as_str) == Some("qwen3_5_text")
                && text.get("hidden_size").and_then(Value::as_u64) == Some(5120)
                && text.get("num_hidden_layers").and_then(Value::as_u64) == Some(64)
                && text.get("vocab_size").and_then(Value::as_u64) == Some(248_320)
                && text.get("mtp_num_hidden_layers").and_then(Value::as_u64) == Some(1)
        })
}

fn requires_accelerator(source: &Path) -> CoreResult<bool> {
    if crate::gguf::is_gguf_file_path(source) {
        return crate::prism_checkpoint::PrismGgufCheckpoint::is_prism(source).map_err(to_core);
    }
    Ok(read_json(source, "config.json").is_some_and(|config| {
        config.get("model_type").and_then(Value::as_str) == Some("prism_hadamard_qwen35")
            || is_frozen_qwen38_config(&config)
    }))
}

/// The NVFP4 projection format for a load, or `None` when `spec` does not request NVFP4
/// (sc-24135). The capability floor is settled here — before admission or any weight read — so a
/// CPU or sub-sm_120 device is a typed refusal naming the capability (`CoreError::Unsupported`
/// carrying "nvfp4"), never a fallback to another representation. A source whose family cannot
/// hold NVFP4 projections is refused by name too, also before admission, so a memory refusal can
/// never mask the capability refusal: a GGUF file or a Prism/Bonsai snapshot (both already
/// packed; NVFP4 quantizes from a dense snapshot). The qwen3_5 hybrid (sc-24135) and every
/// llama-family `CausalLm` decoder (sc-24140 — Llama/Mistral, Qwen3 dense, Phi-3, Qwen2-MoE,
/// Gemma 2/4, GLM-4, DeepSeek-V2, the Qwen3-VL decoder) are served; a multimodal tower beside the
/// decoder stays dense, as on the qwen3_5 family, and LLaVA — whose provider owns the tower
/// load — refuses NVFP4 itself.
fn nvfp4_format(spec: &LoadSpec, device: &Device) -> CoreResult<Option<ProjectionFormat>> {
    nvfp4_format_with(spec, device, ProjectionFormat::nvfp4)
}

/// [`nvfp4_format`] with the device gate injected (`gate` is [`ProjectionFormat::nvfp4`] on the
/// real path), so the gate's refusal can be driven through this helper with a mocked compute
/// capability.
fn nvfp4_format_with(
    spec: &LoadSpec,
    device: &Device,
    gate: impl FnOnce(&Device) -> crate::Result<ProjectionFormat>,
) -> CoreResult<Option<ProjectionFormat>> {
    if spec.quantize != Some(Quantize::Nvfp4) {
        return Ok(None);
    }
    nvfp4_model_gate(spec)?;
    gate(device).map(Some).map_err(to_core)
}

/// The model half of [`nvfp4_format`]: whether this provider serves NVFP4 for the checkpoint at
/// `spec.source`, from `config.json` and the snapshot's tensor names (never tensor data). The load
/// runs it before the device gate, and [`crate::backend::nvfp4_support`] answers a product's
/// per-snapshot question with it (sc-24139), so the two can never disagree about which
/// checkpoints NVFP4 serves.
///
/// A GGUF source is refused: it is already block-quantized, and NVFP4 quantizes from a dense
/// snapshot. So is a Prism/Bonsai snapshot (already packed affine-2 — `load_dir` refuses any
/// repacking), by name ([`nvfp4_family_refusal`]), and a packed MLX-affine snapshot of any family
/// ([`packed_affine_refusal`] — the loader refuses its triples too, but only after reading the
/// weights). The qwen3_5 hybrid (sc-24135) and every llama-family `CausalLm` architecture
/// (sc-24140) are served. A missing or unreadable config is left to the loader's own error.
pub(crate) fn nvfp4_model_gate(spec: &LoadSpec) -> CoreResult<()> {
    let dir = spec.source_path();
    if crate::gguf::is_gguf_file_path(dir) {
        return Err(CoreError::Unsupported(
            "nvfp4: NVFP4 projections are quantized from a dense safetensors snapshot; a GGUF \
             checkpoint is already block-quantized"
                .into(),
        ));
    }
    // The family rule (sc-24140): the one place it lives, so every caller — the load path and the
    // capability probe alike — answers the same. A missing or unreadable config, or an
    // architecture the dispatch does not recognize, is left to the loader's own error.
    if let Some(config) = read_json(dir, "config.json") {
        if let Some(reason) =
            nvfp4_family_refusal(&config).or_else(|| packed_affine_refusal(dir, &config))
        {
            return Err(CoreError::Unsupported(format!("nvfp4: {reason}")));
        }
    }
    Ok(())
}

/// The compressed-KV table family of a decoder dispatched as `arch` from `config` (sc-20683): the
/// shared [`core_llm::qualified_kv_model_family`] rule — the (text) decoder config's identity, and
/// only for a measured row's exact architecture (sc-20688 review) — exactly as the MLX backend
/// names it.
fn kv_family_of(arch: Architecture, config: &Value) -> Option<core_llm::KvModelFamily> {
    core_llm::qualified_kv_model_family(arch.family(), config)
}

/// The attention geometry of a causal decoder for the shared compressed-KV plan's geometry stage
/// ([`core_llm::KvAttentionGeometry`]; the MLX backend fills the same fields from its config), so
/// a decoder outside the fused reader's geometry reports `UnsupportedGeometry` on both backends.
fn kv_attention_geometry(cfg: &crate::config::ModelConfig) -> core_llm::KvAttentionGeometry {
    core_llm::KvAttentionGeometry {
        head_dim: u64::try_from(cfg.head_dim).unwrap_or(0),
        attention_softcap: cfg.attn_logit_softcap.is_some(),
        query_pre_attn_scalar: cfg
            .query_pre_attn_scalar
            .map(|scalar| u64::try_from(scalar).unwrap_or(0)),
        latent_or_shared_kv: cfg.mla.is_some() || cfg.gemma4.is_some(),
        mixture_of_experts: cfg.moe.is_some() || cfg.gemma4_moe().is_some(),
    }
}

fn ensure_supported_device(source: &Path, device: &Device) -> CoreResult<()> {
    if device.is_cpu() && requires_accelerator(source)? {
        return Err(CoreError::Load(
            "Qwen3.8 and Prism/Bonsai require an accelerator; Candle CPU inference is unsupported"
                .into(),
        ));
    }
    Ok(())
}

impl LlamaProvider {
    /// Inspect the loaded dense/hybrid Qwen3.5/3.8 decoder when this provider hosts one.
    pub fn qwen35_model(&self) -> Option<&Qwen35Model> {
        match &self.model {
            Decoder::Qwen35(m) => Some(m),
            Decoder::Causal(_) => None,
        }
    }

    /// Render `req`, run a single uncached prefill step on the active decoder, and return
    /// `(prompt_ids, step0_logits_f32)` for the next token.
    pub fn step0_logits(&self, req: &TextLlmRequest) -> CoreResult<(Vec<i32>, Vec<f32>)> {
        fn prefill_logits<M: StepModel>(
            provider: &LlamaProvider,
            model: &M,
            prompt_ids: &[i32],
            max_new_tokens: u32,
        ) -> CoreResult<Tensor> {
            let mut cache = model
                .new_cache_for(prompt_ids.len(), 0)
                .map_err(|e| provider.request_error(e, prompt_ids.len(), max_new_tokens))?;
            Ok(model
                .forward_step(
                    &mut cache,
                    crate::decode::StepRequest::last(prompt_ids).as_prefill(),
                )
                .map_err(to_core)?
                .logits)
        }

        self.validate(req)?;
        if let Decoder::Causal(model) = &self.model {
            if self.architecture == Architecture::Glimmer {
                let _scope = crate::decode::cancel::cancel_scope(&req.cancel);
                let prompt =
                    core_llm::glimmer::Chat::for_request(req)?.encode(req, &self.tokenizer)?;
                let ids = prompt.ids.iter().map(|&i| i as i32).collect::<Vec<_>>();
                let logits = self.glimmer_inspection(model, &prompt, req, || {
                    let mut cache = model.new_static_cache(ids.len()).map_err(to_core)?;
                    let restored = PrefixRestoreOutcome {
                        restored: None,
                        proposer_skipped_longer: false,
                        restore_time: Duration::ZERO,
                    };
                    let result = self.glimmer_prefill(
                        model,
                        &mut cache,
                        restored,
                        &ids,
                        &prompt,
                        &[],
                        false,
                        None,
                    )?;
                    sequence_logits::values(&result.logits)
                })?;
                return Ok((ids, logits));
            }
        }
        let (_, prompt_ids) = self.render_request(req, &req.messages)?;
        let logits = match &self.model {
            Decoder::Qwen35(target) => {
                prefill_logits(self, target, &prompt_ids, req.max_new_tokens)?
            }
            Decoder::Causal(model) => prefill_logits(self, model, &prompt_ids, req.max_new_tokens)?,
        };
        let logits_f32 = logits
            .flatten_all()
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| to_core(e.into()))?;
        Ok((prompt_ids, logits_f32))
    }

    /// The measured decode record of the most recent `generate` call on this provider, or `None`
    /// before the first. Says which path ran (`Reference`, `Mtp { drafts }`, …) and its counters;
    /// the MTP subset also reaches callers as `TextLlmOutput::mtp`.
    pub fn last_decode_record(&self) -> Option<DecodeRecord> {
        self.last_decode
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// The speculative option a request that leaves it unset runs with on this provider: its
    /// device's defaults-table default ([`core_llm::DecodeDefaults::speculative`], epic sc-24432
    /// E5) unless [`set_speculative_default`](Self::set_speculative_default) replaced it.
    pub fn speculative_default(&self) -> core_llm::Speculative {
        self.speculative_default
    }

    /// Replace the speculative option an unset request runs with on this provider (a deployment
    /// choice, e.g. a server flag); a request's own `speculative` / legacy `mtp` still wins.
    pub fn set_speculative_default(&mut self, speculative: core_llm::Speculative) {
        self.speculative_default = speculative;
    }

    /// The prefix-checkpoint mode an unset request runs with on this provider.
    pub fn prefix_checkpoints_default(&self) -> PrefixCheckpointMode {
        self.prefix_checkpoints_default
    }

    /// Override the default prefix-checkpoint mode for requests that leave it unset.
    pub fn set_prefix_checkpoints_default(&mut self, mode: PrefixCheckpointMode) {
        self.prefix_checkpoints_default = mode;
    }

    /// Select the loop a request whose speculation is off decodes on — one selector for both
    /// families (sc-24138, sc-24140): [`DecodePath::StepModel`] (the default) runs the unified
    /// engine over the step seam with no proposer on the static KV cache (through the CUDA-graph
    /// runner when it is on); [`DecodePath::Reference`] runs the `Decode` loop on the growing
    /// cache — the parity oracle. Any other path is [`CoreError::InvalidRequest`]: speculation is
    /// chosen per request (`TextLlmRequest::speculative`), and a request whose speculative option
    /// resolves to a proposer (MTP, prompt lookup) always runs the engine with it, whatever this
    /// says — multimodal requests included (sc-24446).
    pub fn set_decode_path(&mut self, path: DecodePath) -> CoreResult<()> {
        if self.architecture == Architecture::Glimmer && path == DecodePath::Reference {
            return Err(CoreError::Unsupported(
                "Glimmer needs the windowed step cache".into(),
            ));
        }
        match path {
            DecodePath::StepModel | DecodePath::Reference => {
                self.decode_path = path;
                Ok(())
            }
            other => Err(CoreError::InvalidRequest(format!(
                "[candle-llama] the decode path is `step_model` or `reference`, not `{}`",
                other.label()
            ))),
        }
    }

    /// The loop a request whose speculation is off decodes on (see
    /// [`set_decode_path`](Self::set_decode_path)).
    pub fn decode_path(&self) -> DecodePath {
        self.decode_path
    }

    /// The cross-turn prefix cache's byte budget (sc-24437) — what the load admitted for it.
    pub fn prefix_cache_budget(&self) -> u64 {
        self.prefix_cache().budget_bytes()
    }

    /// Bytes the prefix cache holds now (never more than
    /// [`prefix_cache_budget`](Self::prefix_cache_budget)).
    pub fn prefix_cache_resident_bytes(&self) -> u64 {
        self.prefix_cache().resident_bytes()
    }

    /// The prefix cache's cumulative reuse accounting.
    pub fn prefix_cache_stats(&self) -> PrefixStats {
        self.prefix_cache().stats()
    }

    /// Whether the vision encoder is in the device's memory now; `None` for a model without one. A
    /// Qwen4 model reads its encoder for the first image and frees it when a request needs the room.
    pub fn vision_encoder_loaded(&self) -> Option<bool> {
        if let Some(tower) = &self.glimmer_vision {
            return Some(tower.load_bytes() == 0);
        }
        Some(self.vision.as_ref()?.tower.load_bytes() == 0)
    }

    /// Decoder layer-streaming observation handle when loaded with
    /// `LoadSpec::layer_residency == Sequential` (`SW-7428` / `OPT-1`), or `None` for resident
    /// decoders.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match &self.model {
            Decoder::Qwen35(m) => m.stream_observation(),
            Decoder::Causal(m) => m.stream_observation(),
        }
    }

    /// Drop every entry from the cross-turn prefix cache.
    pub fn clear_prefix_cache(&self) {
        self.prefix_cache().clear();
    }

    fn prefix_cache(&self) -> std::sync::MutexGuard<'_, PrefixCache> {
        self.prefix
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Resolve all candidate prefix boundaries (`document`, `shared_root`, `prev_message`,
    /// `conversation_end`), plus whether an explicit document span failed to align.
    fn resolve_boundary_candidates(
        &self,
        messages: &[Message],
        req: &TextLlmRequest,
        prompt_ids: &[i32],
        policy: PrefixCheckpointPolicy,
    ) -> (BoundaryCandidates, bool) {
        core_llm::prefix::resolve_boundary_candidates(
            self.template.as_ref(),
            &self.tokenizer,
            messages,
            req,
            prompt_ids,
            policy,
            None,
        )
    }

    /// Peak request-time snapshot bytes needed to capture `boundary`, including optional co-cached
    /// block-draft KV.
    fn boundary_snapshot_bytes_for(
        &self,
        boundary: PlannedBoundary,
        mtp: bool,
        block_draft: bool,
    ) -> Option<u64> {
        let base = match &self.model {
            Decoder::Qwen35(_) => {
                self.prefix_snapshot_bytes(boundary.position, Some(boundary.position), mtp)?
            }
            Decoder::Causal(_) => self.prefix_snapshot_bytes(boundary.position, None, false)?,
        };
        let draft = if block_draft && matches!(&self.model, Decoder::Qwen35(_) | Decoder::Causal(_))
        {
            self.block_draft
                .as_ref()
                .and_then(|bd| bd.model.snapshot_bytes_for_len(boundary.position))
                .unwrap_or(0)
        } else {
            0
        };
        base.checked_add(draft)
    }

    /// An upper bound on the bytes of the prefix-cache snapshot a text request on the engine
    /// takes (sc-24437), which its admission adds: the softmax KV copy of up to `positions`
    /// positions after the run, or the hybrid's whole cache at the conversation `boundary` — its
    /// attention KV, one recurrent state and, with `mtp`, the head's KV and a hidden row (at 4
    /// bytes an element). `None` on overflow.
    fn prefix_snapshot_bytes(
        &self,
        positions: usize,
        boundary: Option<usize>,
        mtp: bool,
    ) -> Option<u64> {
        match (&self.model, boundary) {
            (Decoder::Causal(_), _) => u64::try_from(self.model.static_kv_bytes(positions)).ok(),
            (Decoder::Qwen35(m), Some(b)) => {
                let c = m.config();
                // The resident head's layers — native, or a companion head the target's config
                // does not declare (sc-24444).
                let head_layers = self.mtp.as_ref().map_or(0, Qwen35Mtp::num_layers);
                let head = if mtp {
                    (head_layers as u64)
                        .checked_mul(c.num_kv_heads.max(0) as u64)?
                        .checked_mul(c.head_dim.max(0) as u64)?
                        .checked_mul(2 * 4)?
                        .checked_mul(b as u64)?
                        .checked_add(m.mtp_row_bytes().max(c.hidden_size.max(0) as u64 * 4))?
                        .checked_add(m.mtp_index_bytes(b))?
                } else {
                    0
                };
                u64::try_from(m.per_rank_static_kv_bytes(b))
                    .ok()?
                    .checked_add(u64::try_from(m.per_rank_recurrent_state_bytes(1)).ok()?)?
                    .checked_add(m.qwen4_state_bytes(b, 0))?
                    .checked_add(m.qwen4_fixed_bytes(b, 0))?
                    .checked_add(head)
            }
            (Decoder::Qwen35(_), None) => Some(0),
        }
    }

    /// Which loop this request decodes on, and why a resolved proposer could not run when it
    /// could not (sc-24433, epic sc-24432 E2): the engine with the plan's proposer (MTP, prompt
    /// lookup, a draft model) and depth; the engine with no proposer for a request whose
    /// speculation is off (the selector's default — both families, text and multimodal alike: the
    /// Qwen-VL DeepStack / M-RoPE prefill fills the engine's step cache, sc-24446); the reference
    /// loop only when the selector asks for it.
    fn decode_route(&self, plan: SpeculativePlan) -> (DecodeRoute, Option<String>) {
        let plain = match self.decode_path {
            DecodePath::Reference => DecodeRoute::Reference,
            _ => DecodeRoute::PLAIN_ENGINE,
        };
        match plan {
            SpeculativePlan::Off => (plain, None),
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::DraftModel,
                ..
            } if self.draft.is_none() && self.gemma4_assistant.is_none() => {
                (plain, Some(core_llm::DRAFT_MODEL_NOT_LOADED.into()))
            }
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::BlockDraft,
                ..
            } if self.block_draft.is_none() => (plain, Some(BLOCK_DRAFT_NOT_LOADED.into())),
            SpeculativePlan::Run { proposer, depth } => (
                DecodeRoute::Engine {
                    proposer: proposer.into(),
                    drafts: depth,
                },
                None,
            ),
        }
    }

    /// Bridge an error from a request's decode into the contract error. A static KV cache asked
    /// for more positions than it holds ([`crate::Error::KvCapacityExceeded`] — at its
    /// construction for the request's bound plus the verify overshoot, or at a step) is the typed
    /// [`CoreError::RequestResourceExhausted`] with the request's geometry and the figures the
    /// refusal is about: the preallocation the requested positions would take against the one the
    /// cache can hold (sc-24140), never an opaque backend error. Everything else is [`to_core`].
    fn request_error(
        &self,
        error: crate::Error,
        prompt_tokens: usize,
        max_new_tokens: u32,
    ) -> CoreError {
        match error {
            crate::Error::KvCapacityExceeded {
                requested,
                capacity,
            } => CoreError::RequestResourceExhausted(core_llm::RequestResourceExhausted {
                mid_request: false,
                prompt_tokens,
                max_new_tokens,
                max_context_tokens: self.descriptor.capabilities.max_context_tokens,
                required_bytes: self.model.static_kv_bytes(requested) as u64,
                available_bytes: self.model.static_kv_bytes(capacity) as u64,
            }),
            other => to_core(other),
        }
    }

    /// Load a provider from `spec.source`: either a `*.gguf` file (loaded directly via Candle's
    /// native GGUF reader, story 7254) or an HF snapshot directory (config.json + tokenizer.json +
    /// shards). Either way the decoder architecture is dispatched (Llama / Mistral / Qwen3) and the
    /// Tensor-parallel world size (`1` for single-device, `2` for TP=2).
    pub fn tp_size(&self) -> usize {
        self.model.tp_size()
    }

    /// Active collective transport when running under TP=2, or `None` for single-device.
    pub fn tp_transport(&self) -> Option<crate::tp::TpTransport> {
        self.model.tp_transport()
    }

    /// All devices backing this provider (`[dev0]` for TP=1, `[dev0, dev1]` for TP=2).
    pub fn devices(&self) -> Vec<Device> {
        self.model.all_devices()
    }

    /// projections are optionally quantized on load per `spec.quantize`.
    pub fn load(spec: &LoadSpec) -> CoreResult<Self> {
        Self::load_with_mode(spec, None)
    }

    /// Require the exact execution and KV recipe for this sealed Glimmer package.
    pub fn load_glimmer(spec: &LoadSpec, mode: GlimmerMode) -> CoreResult<Self> {
        Self::load_with_mode(spec, Some(mode))
    }

    fn load_with_mode(spec: &LoadSpec, requested: Option<GlimmerMode>) -> CoreResult<Self> {
        let _load_cancel = core_llm::install_load_cancel(spec.cancel.clone());
        spec.verify_source_pins()?;
        let source_path = spec.source_path();
        if spec.projector_source.is_some() && !crate::gguf::is_gguf_file_path(source_path) {
            return Err(CoreError::Load("an external projector is only valid with a GGUF language checkpoint; safetensors vision must be embedded".into()));
        }
        let config = read_json(source_path, "config.json");
        if let Some(config) = config.as_ref() {
            // A Qwen4 variant this runtime does not run is refused before any weight is read.
            Qwen4Moe::from_config(config).map_err(CoreError::Unsupported)?;
        }
        let glimmer = config
            .as_ref()
            .filter(|raw| core_llm::glimmer::Config::recognizes(raw));
        let selected = glimmer
            .map(|raw| glimmer::preflight(spec, raw, requested))
            .transpose()?
            .map(|(_, mode, _)| mode);
        if requested.is_some() && selected.is_none() {
            return Err(CoreError::Unsupported("expected a Glimmer package".into()));
        }
        // Pre-allocation sequential layer-residency gate (SW-7428 / OPT-1): refuse unsupported
        // LoRA / GGUF combinations before selecting devices or reading weights.
        validate_sequential_layer_residency(spec)?;
        // Pre-allocation tensor-parallel gate (SW-7362): refuse unsupported world sizes,
        // non-Qwen35/quantized/LoRA/Sequential/GGUF combinations, and odd shard dimensions before
        // opening devices or reading weights.
        let tp_size = validate_tensor_parallel_load(spec, config.as_ref())?;
        // Pre-allocation LoRA contract gate (SW-7292 / SW-F382): validate base family, density,
        // PEFT configuration, layer mapping, and tensor digests before selecting devices or reading weights.
        let validated_adapter = validated_adapter_for_load(spec)?;
        // The load's CUDA-graph policy (sc-24139): settled before the device is opened — the
        // graph runner needs the model on its own CUDA stream, which the device selection picks
        // under this switch — and held for the whole load, then recorded so every generation on
        // this provider runs under the same switch. Sequential layer residency disables CUDA graph
        // capture (`SW-7428`).
        let cuda_graphs = !config
            .as_ref()
            .is_some_and(core_llm::glimmer::Config::recognizes)
            && !spec.layer_residency.is_sequential()
            && spec.cuda_graphs.unwrap_or_else(cuda_graphs_enabled);
        let _cuda_graphs_scope = crate::decode::cuda_graphs_scope(Some(cuda_graphs));
        let devices = if tp_size > 1 {
            crate::device::select_cuda_devices(tp_size).map_err(to_core)?
        } else if selected.is_some() {
            vec![crate::device::select_glimmer_device().map_err(to_core)?]
        } else {
            vec![select_device().map_err(to_core)?]
        };
        let fence_devices = devices.clone();
        core_llm::error::with_load_failure_fence(
            || {
                for dev in &fence_devices {
                    sync_device(dev).map_err(|error| to_core(error.into()))?;
                }
                Ok(())
            },
            || {
                let packed = glimmer
                    .map(|raw| {
                        PackedGlimmer::prepare(
                            spec,
                            raw,
                            selected,
                            devices[0].is_cuda(),
                            Some(&devices[0]),
                        )
                    })
                    .transpose()?
                    .flatten();
                Self::load_on_device(
                    spec,
                    validated_adapter,
                    cuda_graphs,
                    devices,
                    packed.as_ref(),
                    selected,
                )
            },
        )
    }

    fn load_on_device(
        spec: &LoadSpec,
        validated_adapter: Option<ValidatedAdapter>,
        cuda_graphs: bool,
        mut devices: Vec<Device>,
        packed: Option<&std::sync::Arc<PackedGlimmer>>,
        selected: Option<GlimmerMode>,
    ) -> CoreResult<Self> {
        let mut device = devices[0].clone();
        let tp2 = devices.len() == 2;
        let source_path = spec.source_path();
        // NVFP4 (sc-24135): the capability floor is settled first — before the accelerator gate,
        // admission or any weight read — so a CPU or sub-sm_120 device answers an NVFP4 request with
        // the typed refusal naming the capability, never a fallback to another representation.
        let nvfp4 = nvfp4_format(spec, &device)?;
        for dev in &devices {
            ensure_supported_device(source_path, dev)?;
        }
        let budget = load_memory_budget()?;
        // A discrete CUDA launcher's override describes device headroom. Host staging is a separate
        // allocation domain and must be checked against host capacity rather than GPU capacity.
        let host_available = core_llm::effective_memory_budget(
            core_llm::available_host_memory_bytes(),
            host_load_budget(device.is_cuda(), budget),
        )?;
        // What the load requires in each domain, with a Qwen4 snapshot's own MTP head or without
        // it, and whether it fits (checking BOTH GPU 0 and GPU 1 when TP=2).
        let admit = |native_head: bool| -> CoreResult<_> {
            if tp2 {
                let (estimate, rank0_req, rank1_req) = Self::load_memory_estimate_tp2_inner(
                    spec,
                    device.is_cuda(),
                    true,
                    native_head,
                )?;
                let host = estimate.host_required_bytes;
                let avail0 = request_available_memory(&devices[0])?;
                let avail1 = request_available_memory(&devices[1])?;
                let fits = core_llm::admit_load_memory(host, host_available)
                    .and_then(|()| core_llm::admit_load_memory(rank0_req, avail0))
                    .and_then(|()| core_llm::admit_load_memory(rank1_req, avail1));
                return Ok((
                    host,
                    Some(rank0_req),
                    Some(avail0),
                    Some((rank1_req, avail1)),
                    fits,
                ));
            }
            let estimate = if let Some(source) = packed {
                glimmer::packed_estimate(spec, &source.plan, validated_adapter.as_ref())?
            } else {
                Self::load_memory_estimate_for_device_with_adapter(
                    spec,
                    device.is_cuda(),
                    true,
                    Some(&device),
                    validated_adapter.as_ref(),
                    native_head,
                )?
            };
            let (host, required) = (estimate.host_required_bytes, estimate.device_required_bytes);
            let available = required
                .map(|_| request_available_memory(&device))
                .transpose()?;
            let fits = core_llm::admit_load_memory(host, host_available).and_then(|()| {
                required
                    .zip(available)
                    .map_or(Ok(()), |(required, available)| {
                        core_llm::admit_load_memory(required, available)
                    })
            });
            Ok((host, required, available, None, fits))
        };
        let mut fallbacks = Vec::new();
        let mut native_head = true;
        let (mut host_required, mut device_required, mut device_available, mut rank1_mem, fits) =
            admit(true)?;
        // What a Qwen4 load leaves free where its requests allocate, before anything optional.
        let working_room = read_json(source_path, "config.json")
            .filter(is_qwen4)
            .map(|config| describe_bytes(source_path, &device, &config))
            .transpose()?;
        let spare = |host: u64, device: Option<(u64, u64)>, rank1: Option<(u64, u64)>| {
            let primary = match device {
                Some((required, available)) => available.saturating_sub(required),
                None => host_available.saturating_sub(host),
            };
            match rank1 {
                Some((r1_req, r1_avail)) => primary.min(r1_avail.saturating_sub(r1_req)),
                None => primary,
            }
        };
        let refusal = match (fits, working_room) {
            (Err(refusal), None) => return Err(refusal),
            (Err(refusal), Some(_)) => Some(refusal),
            (Ok(()), room) => core_llm::admit_working_room(
                spare(
                    host_required,
                    device_required.zip(device_available),
                    rank1_mem,
                ),
                room.unwrap_or(0),
            )
            .err(),
        };
        if let Some(refusal) = refusal {
            let (host, required, available, r1, fits) = admit(false)?;
            fits?;
            // A snapshot without a head costs the same.
            if (host, required, r1) != (host_required, device_required, rank1_mem) {
                (host_required, device_required, device_available, rank1_mem) =
                    (host, required, available, r1);
                native_head = false;
                fallbacks.push(core_llm::native_mtp_not_admitted(&refusal));
            }
        }
        // A draft and a companion head are optional too.
        let set_aside = working_room.unwrap_or(0).min(spare(
            host_required,
            device_required.zip(device_available),
            rank1_mem,
        ));
        let (host_optional, device_optional) = match device_available {
            Some(available) => (host_available, Some(available - set_aside)),
            None => (host_available - set_aside, None),
        };
        // A named draft (sc-24436, E7) is priced beside the admitted target in both domains.
        let draft = Self::admit_draft(
            spec,
            device.is_cuda(),
            (host_required, host_optional),
            device_required.zip(device_optional),
            Some(&device),
        )?;
        let draft_estimate = draft
            .as_ref()
            .and_then(|(_, admission)| admission.as_ref().ok());
        // What the load has admitted so far in each domain: the target plus any admitted draft.
        let mut host_admitted =
            host_required.saturating_add(draft_estimate.map_or(0, |e| e.host_required_bytes));
        let mut device_admitted = device_required.map(|required| {
            required.saturating_add(
                draft_estimate
                    .and_then(|e| e.device_required_bytes)
                    .unwrap_or(0),
            )
        });
        // An optional dedicated block draft (SW-7413 AC2) is admitted on top of the target and any
        // admitted draft_source so both assistant and DFlash2 can be resident simultaneously.
        let block_draft_plan = Self::admit_draft_source(
            spec,
            spec.block_draft_source.as_deref(),
            device.is_cuda(),
            (host_admitted, host_optional),
            device_admitted.zip(device_optional),
            Some(&device),
        )?;
        let admitted_draft =
            matches!(&draft, Some((_, Ok(_)))) || matches!(&block_draft_plan, Some((_, Ok(_))));
        if let Some(mode) = selected {
            // A capacity refusal can omit the optional assistant only if the
            // resulting combination has independent release evidence.
            core_llm::glimmer::qualification::require(
                core_llm::DecodeBackend::CandleCuda,
                mode,
                admitted_draft,
                validated_adapter.is_some(),
            )?;
        }
        if let Some((_, Ok(est))) = &block_draft_plan {
            host_admitted = host_admitted.saturating_add(est.host_required_bytes);
            device_admitted = device_admitted
                .map(|bytes| bytes.saturating_add(est.device_required_bytes.unwrap_or(0)));
        }
        // E7: a companion head is resident weights; it is admitted on top of the target and any
        // admitted draft, and a head that does not fit is refused by name while the target still
        // loads (E2).
        let mtp_head = spec.mtp_head_source.as_deref().and_then(|source| {
            admit_companion_head(
                Path::new(source),
                (host_admitted, host_optional),
                device_admitted.zip(device_optional),
                &device,
            )
            .map_err(|reason| fallbacks.push(reason))
            .ok()
        });
        if let Some((_, head_bytes)) = mtp_head {
            host_admitted = host_admitted.saturating_add(head_bytes);
            device_admitted = device_admitted.map(|bytes| bytes.saturating_add(head_bytes));
        }
        // The cross-turn prefix cache's budget (sc-24437, E7): what the load asked for, clamped to
        // the headroom this admission leaves beside the target, any admitted draft and any
        // admitted companion head in the domain the cache lives in — the device's on CUDA, the
        // host's otherwise — so the cache can never push the load past it. Under TP=2, clamp to
        // the tighter headroom of GPU 0 and GPU 1.
        let backend = crate::device::decode_backend(&device);
        let prefix_budget = match device_admitted.zip(device_available) {
            Some((admitted, available)) => {
                let primary = core_llm::prefix_cache_budget(
                    backend,
                    spec.prefix_cache_bytes,
                    admitted,
                    available,
                );
                match rank1_mem {
                    Some((r1_req, r1_avail)) => primary.min(core_llm::prefix_cache_budget(
                        backend,
                        spec.prefix_cache_bytes,
                        r1_req,
                        r1_avail,
                    )),
                    None => primary,
                }
            }
            None => core_llm::prefix_cache_budget(
                backend,
                spec.prefix_cache_bytes,
                host_admitted,
                host_available,
            ),
        };

        let requested = match spec.quantize {
            None => None,
            Some(Quantize::Q4) => Some(ProjectionFormat::from(QuantSpec::q4())),
            Some(Quantize::Q8) => Some(ProjectionFormat::from(QuantSpec::q8())),
            Some(Quantize::Nvfp4) => nvfp4,
        };
        // Price the workspace before allocating it. Only the load-failure
        // fence still has the original device on the same stream. Every
        // model tensor (including staged layers) inherits the private handle.
        if selected == Some(GlimmerMode::CandleQ8W8A16) {
            crate::device::install_w8a16_workspace(&mut device).map_err(to_core)?;
            devices[0] = device.clone();
        }
        let mut provider = if crate::gguf::is_gguf_file_path(source_path) {
            Self::load_gguf(
                source_path,
                spec.projector_source.as_deref().map(Path::new),
                &device,
                requested.as_ref().and_then(ProjectionFormat::ggml),
            )?
        } else {
            if spec.projector_source.is_some() {
                return Err(CoreError::Load(
                    "an external projector is only valid with a GGUF language checkpoint; safetensors vision must be embedded".into(),
                ));
            }
            let mut prov = Self::load_dir(
                spec,
                &devices,
                requested.as_ref(),
                native_head,
                spec.offload_policy,
                spec.layer_residency,
                packed,
            )?;
            if let Decoder::Qwen35(m) = &prov.model {
                if prov.architecture == Architecture::Qwen35 {
                    let has_persisted_quant = snapshot_has_persisted_quantization(source_path);
                    prov.observed_policy = eligible_observed_policy_family(
                        m.config(),
                        m.is_prism(),
                        m.config().qwen4.is_some(),
                        spec.quantize,
                        m.is_quantized(),
                        prov.load_record.target_quantization(),
                        has_persisted_quant,
                    )
                    .and_then(|family| {
                        core_llm::observe_snapshot_policy_base(
                            source_path,
                            &spec.source,
                            family,
                            family == core_llm::TrainingBaseFamily::Qwen4Moe,
                        )
                    });
                }
            }
            prov
        };
        provider.load_record.requested = spec.quantize;
        provider.load_record.cuda_graphs = Some(cuda_graphs);
        if let Some(validated) = validated_adapter {
            let (identity, mut census) = match (validated, &mut provider.model) {
                (ValidatedAdapter::Qwen(validated), Decoder::Qwen35(model)) => {
                    let weights =
                        Weights::from_file(&validated.weights_path, &device).map_err(to_core)?;
                    model
                        .apply_qwen_lora_adapter(&validated, &weights)
                        .map_err(to_core)?;
                    (validated.identity, model.weight_census())
                }
                (ValidatedAdapter::Glimmer(validated), Decoder::Causal(model)) => {
                    let tower = provider
                        .glimmer_vision
                        .as_mut()
                        .ok_or_else(|| CoreError::Load("missing sealed Glimmer source".into()))?;
                    tower.bind_adapter_base(validated.geometry.clone())?;
                    model.apply_glimmer_lora_adapter(&validated)?;
                    // Only this instance, with the exact sealed factors installed,
                    // can report adapter support, including when layers are staged.
                    provider.descriptor.capabilities.supports_lora_adapter = true;
                    (validated.identity, model.weight_census())
                }
                _ => {
                    return Err(CoreError::Unsupported(
                        "adapter and decoder family differ".into(),
                    ))
                }
            };
            if let Some(mtp) = &provider.mtp {
                census.merge(&mtp.weight_census());
            }
            if let Some(native) = provider.load_record.census {
                census.projections.replace_native(native.projections);
            }
            // Factors add residency; the target's stored tier and the pricing/routing
            // decisions made for its base still describe every base GEMM.
            provider.load_record.census = Some(census);
            provider.adapter_identity = Some(identity);
        }
        // The load's own fallbacks (a refused companion head) join what the decoder's load named
        // (a configured native MTP head the snapshot does not carry).
        provider.load_record.fallbacks.splice(0..0, fallbacks);
        provider.attach_mtp_head(mtp_head.map(|(head, _)| head));
        provider.load_record.prefix_cache_bytes = Some(prefix_budget);
        provider
            .load_record
            .fallbacks
            .extend(core_llm::prefix_budget_fallback(
                backend,
                spec.prefix_cache_bytes,
                prefix_budget,
            ));
        provider.prefix = Mutex::new(PrefixCache::with_budget_and_adapter(
            prefix_budget,
            core_llm::prefix::prefix_adapter_key(provider.adapter_identity.as_ref()).as_deref(),
        ));
        match draft {
            None => {}
            Some((draft_spec, Err(refusal))) => {
                provider.draft_report = Some(
                    DraftReport::refused(
                        draft_spec.source_path().to_string_lossy().into_owned(),
                        refusal,
                    )
                    .named_in(&mut provider.load_record.fallbacks),
                );
            }
            Some((draft_spec, Ok(_))) if provider.architecture == Architecture::Glimmer => {
                provider.attach_glimmer_draft(spec, draft_spec.source_path(), false)?;
            }
            Some((draft_spec, Ok(_))) => {
                provider.attach_draft(&draft_spec, &device, requested.as_ref())
            }
        }
        match block_draft_plan {
            None => {}
            Some((block_spec, Err(refusal))) => {
                provider.block_draft_report = Some(
                    DraftReport::refused(
                        block_spec.source_path().to_string_lossy().into_owned(),
                        refusal,
                    )
                    .named_in(&mut provider.load_record.fallbacks),
                );
            }
            Some((block_spec, Ok(_))) if provider.architecture == Architecture::Glimmer => {
                provider.attach_glimmer_draft(spec, block_spec.source_path(), true)?;
            }
            Some((block_spec, Ok(_))) => {
                let path = block_spec.source_path();
                match core_llm::BlockDraftFormat::of_dir(path) {
                    Some(format) => provider.attach_block_draft_recorded(&block_spec, format, true),
                    None => {
                        provider.block_draft_report = Some(
                            DraftReport::refused(
                                path.to_string_lossy().into_owned(),
                                core_llm::BlockDraftRefusal::Format(
                                    "block_draft_source does not declare a supported block-draft \
                                     architecture"
                                        .into(),
                                )
                                .to_string(),
                            )
                            .named_in(&mut provider.load_record.fallbacks),
                        );
                    }
                }
            }
        }
        if provider.glimmer_mode() != selected
            || (selected.is_some()
                && (provider.block_draft.is_some() != admitted_draft
                    || provider.adapter_identity.is_some() != spec.adapter.is_some()))
        {
            return Err(CoreError::Load(
                "Glimmer components changed during load".into(),
            ));
        }
        core_llm::check_load_canceled()?;
        provider.note_graph_refusal(cuda_graphs, &device);
        spec.verify_source_pins()?;
        Ok(provider)
    }

    /// Price a named draft beside the target (sc-24436, E7) in both allocation domains — `host`
    /// and, on CUDA, `device`, each `(target required, available)` — before any weight is read.
    /// Returns the exact admitted estimate beside the spec or,
    /// when it cannot be priced or does not fit beside the target, the named refusal (the target
    /// loads alone, E2). `Err` only when the target alone does not fit — the ordinary refusal.
    fn admit_draft(
        spec: &LoadSpec,
        cuda: bool,
        host: (u64, u64),
        device: Option<(u64, u64)>,
        load_device: Option<&Device>,
    ) -> CoreResult<Option<(LoadSpec, std::result::Result<LoadMemoryEstimate, String>)>> {
        Self::admit_draft_source(
            spec,
            spec.draft_source.as_deref(),
            cuda,
            host,
            device,
            load_device,
        )
    }

    fn admit_draft_source(
        spec: &LoadSpec,
        source: Option<&str>,
        cuda: bool,
        host: (u64, u64),
        device: Option<(u64, u64)>,
        load_device: Option<&Device>,
    ) -> CoreResult<Option<(LoadSpec, std::result::Result<LoadMemoryEstimate, String>)>> {
        let Some(source) = source else {
            return Ok(None);
        };
        let draft_spec = draft_load_spec(spec, source);
        let estimate = if let Some(raw) = read_json(spec.source_path(), "config.json")
            .filter(core_llm::glimmer::Config::recognizes)
        {
            // A corrupt or incompatible original assistant cannot become
            // a capacity fallback.
            Ok(glimmer::draft_estimate(
                spec,
                draft_spec.source_path(),
                &raw,
                cuda,
            )?)
        } else {
            Self::draft_memory_estimate(&draft_spec, cuda, load_device)
        };
        let admission = match estimate {
            Err(e) => {
                core_llm::admit_load_memory(host.0, host.1)?;
                if let Some((required, available)) = device {
                    core_llm::admit_load_memory(required, available)?;
                }
                Err(core_llm::draft_unpriced_refusal(e))
            }
            Ok(estimate) => {
                let host =
                    core_llm::admit_draft_load(host.0, estimate.host_required_bytes, host.1)?;
                let device = match (device, estimate.device_required_bytes) {
                    (Some((target, available)), Some(draft)) => {
                        core_llm::admit_draft_load(target, draft, available)?
                    }
                    (Some((target, available)), None) => {
                        core_llm::admit_load_memory(target, available)?;
                        None
                    }
                    (None, _) => None,
                };
                match host.or(device) {
                    Some(reason) => Err(reason),
                    None => Ok(estimate),
                }
            }
        };
        Ok(Some((draft_spec, admission)))
    }

    /// A named draft's load estimate: a block draft's own (its `architectures`, SW-F360,
    /// [`block_draft_load_estimate`]), any other draft's as a model loaded without a graph runner.
    fn draft_memory_estimate(
        spec: &LoadSpec,
        cuda: bool,
        device: Option<&Device>,
    ) -> CoreResult<LoadMemoryEstimate> {
        block_draft_load_estimate(spec, cuda)
            .or_else(|| gemma4_assistant_load_memory_estimate(spec, cuda, device))
            .unwrap_or_else(|| {
                Self::load_memory_estimate_for_device(spec, cuda, false, device, None)
            })
    }

    /// Load the block draft `spec` names (SW-F360, SW-7197) on the target's device in its compute
    /// dtype and keep it only if it fits this target: its config is checked against the target
    /// (hidden size, vocabulary, mask token, target layers, attention geometry — the shared
    /// [`core_llm::BlockDraftConfig::mismatches`], as MLX checks it) and its stored tensors before
    /// any weight is built, then it is loaded at the requested precision (E8). Resident —
    /// `block_draft` advertised — or refused with every typed reason named in the load report,
    /// the target unaffected either way (E1, AC2).
    fn attach_block_draft(&mut self, spec: &LoadSpec, format: core_llm::BlockDraftFormat) {
        self.attach_block_draft_recorded(spec, format, false);
    }

    fn attach_block_draft_recorded(
        &mut self,
        spec: &LoadSpec,
        format: core_llm::BlockDraftFormat,
        dedicated_block_draft: bool,
    ) {
        let source_path = spec.source_path();
        let source = source_path.to_string_lossy().into_owned();
        let outcome = (|| -> std::result::Result<ResidentBlockDraft, String> {
            let refused = |e: core_llm::BlockDraftRefusal| e.to_string();
            let (target_spec, target_device, target_dtype, is_causal_gemma4): (
                core_llm::BlockDraftTarget,
                &Device,
                DType,
                bool,
            ) = match &self.model {
                Decoder::Qwen35(target) => {
                    // The MLX rule (`is_prism`), kept so both backends accept the same drafts:
                    // DSpine's refinement scores candidates against the LM head's dense rows, and
                    // MLX refuses any Prism load — a Prism snapshot with a dense or tied head
                    // included.
                    if target.is_prism() && format == core_llm::BlockDraftFormat::DSpine {
                        return Err(core_llm::BlockDraftRefusal::TargetFamily(
                            "a Prism target's packed LM head has no dense rows for the refinement"
                                .into(),
                        )
                        .to_string());
                    }
                    let tcfg = target.config();
                    (
                        core_llm::BlockDraftTarget {
                            family: self.model.block_draft_family(),
                            hidden_size: tcfg.hidden_size as usize,
                            num_layers: target.num_layers(),
                            vocab_size: tcfg.vocab_size as usize,
                            tokenizer_vocab: self.tokenizer.vocab_size(),
                        },
                        target.device(),
                        target.compute_dtype(),
                        false,
                    )
                }
                Decoder::Causal(target) if target.config().is_gemma4() => {
                    let tcfg = target.config();
                    (
                        core_llm::BlockDraftTarget {
                            family: core_llm::BlockDraftFamily::Gemma4,
                            hidden_size: tcfg.hidden_size as usize,
                            num_layers: tcfg.num_layers,
                            vocab_size: tcfg.vocab_size as usize,
                            tokenizer_vocab: self.tokenizer.vocab_size(),
                        },
                        StepModel::device(target),
                        target.compute_dtype(),
                        true,
                    )
                }
                Decoder::Causal(_) => {
                    return Err(core_llm::BlockDraftRefusal::TargetFamily(
                        "block drafts read Qwen3.5/3.8 hybrid (qwen3_5), Qwen4, and Gemma 4 \
                         targets only"
                            .into(),
                    )
                    .to_string());
                }
            };
            let cfg = core_llm::BlockDraftConfig::read(source_path).map_err(refused)?;
            let precision = core_llm::BlockDraftPrecision::from_request(spec.draft_quantize)
                .map_err(refused)?;
            let shadow_precision = core_llm::BlockDraftPrecision::from_shadow_head_request(
                spec.draft_lm_head_quantize,
            )
            .map_err(refused)?;
            let mismatches = cfg.mismatches(&target_spec);
            if !mismatches.is_empty() {
                return Err(core_llm::block_draft_refusal_reason(&mismatches));
            }
            let label = cfg.format.label();
            let shadow_head = match (shadow_precision, is_causal_gemma4, &self.model) {
                (Some(sp), false, Decoder::Qwen35(target)) => {
                    target.build_draft_shadow_lm_head(sp).map_err(|e| {
                        core_llm::BlockDraftRefusal::TargetFamily(format!("shadow lm_head: {e}"))
                            .to_string()
                    })?
                }
                (Some(sp), true, Decoder::Causal(target)) => {
                    target.build_draft_shadow_lm_head(sp).map_err(|e| {
                        core_llm::BlockDraftRefusal::TargetFamily(format!("shadow lm_head: {e}"))
                            .to_string()
                    })?
                }
                _ => None,
            };
            if format == core_llm::BlockDraftFormat::DSpine && shadow_head.is_none() {
                if let Decoder::Qwen35(target) = &self.model {
                    // The refinement's row access to the target's head (its CUDA address table),
                    // built now so a request never builds it; priced with the draft's load.
                    target.head_rows().map_err(|e| {
                        core_llm::BlockDraftRefusal::TargetFamily(format!(
                            "the target's LM head rows cannot be addressed: {e}"
                        ))
                        .to_string()
                    })?;
                }
            }
            let model = crate::models::BlockDraft::load(
                source_path,
                cfg,
                precision,
                target_device,
                target_dtype,
            )
            .map_err(refused)?;
            Ok(ResidentBlockDraft {
                glimmer: None,
                model,
                shadow_head,
                report: core_llm::DecodeDraft {
                    source: source.clone(),
                    format: label.into(),
                    precision: precision.label().into(),
                },
            })
        })();
        self.record_block_draft(source, dedicated_block_draft, outcome);
    }

    fn record_block_draft(
        &mut self,
        source: String,
        dedicated_block_draft: bool,
        outcome: std::result::Result<ResidentBlockDraft, String>,
    ) {
        let report = match outcome {
            Ok(draft) => {
                if let Some(reason) = draft.model.glimmer_graph_capture_refusal() {
                    self.load_record.fallbacks.push(reason.to_owned());
                }
                let resident = self.load_record.target_quantization();
                let base_bound = core_llm::verify_depth_bound(&self.descriptor.capabilities);
                let verify_bound = if draft.glimmer.is_some() {
                    draft
                        .model
                        .config()
                        .max_depth()
                        .min(crate::models::llama::GLIMMER_BLOCK as u32 - 1)
                } else if resident == core_llm::ResidentQuantization::Dense {
                    base_bound.max(
                        u32::try_from(crate::primitives::MAX_DEVICE_STEP_TOKENS - 1)
                            .unwrap_or(base_bound),
                    )
                } else {
                    base_bound
                };
                self.descriptor
                    .capabilities
                    .speculative
                    .retain(|c| c.proposer != SpeculativeProposer::BlockDraft);
                self.descriptor.capabilities.speculative.push(
                    core_llm::measured_block_draft_capabilities(
                        verify_bound,
                        draft.model.config().max_depth(),
                        recommended_depths(self.model.device()),
                        crate::device::decode_backend(self.model.device()),
                        self.model.block_draft_family(),
                        draft.model.config().format,
                        resident,
                    ),
                );
                self.block_draft = Some(draft);
                DraftReport::resident(source)
            }
            Err(why) => DraftReport::refused(source, why).named_in(&mut self.load_record.fallbacks),
        };
        if dedicated_block_draft {
            self.block_draft_report = Some(report);
        } else {
            self.draft_report = Some(report);
        }
    }

    /// Load the draft `spec` names on the target's `device` and keep it only if it can propose
    /// for this target ([`core_llm::draft_compatibility`]): resident — `draft_model` advertised
    /// — or refused with the reason in the load report, the target unaffected either way
    /// (sc-24436, E2). A draft that ships a `tokenizer.json` is checked before any weight is read.
    fn attach_draft(
        &mut self,
        spec: &LoadSpec,
        device: &Device,
        requested: Option<&ProjectionFormat>,
    ) {
        let path = spec.source_path();
        if let Some(format) = core_llm::BlockDraftFormat::of_dir(path) {
            return self.attach_block_draft(spec, format);
        }
        if is_gemma4_assistant_dir(path) {
            return self.attach_gemma4_assistant(spec, device);
        }
        let source = path.to_string_lossy().into_owned();
        let target_logits = self.model.memory_geometry().vocab_size as usize;
        let early = core_llm::draft_tokenizer_refusal(&self.tokenizer, path).or_else(|| {
            ensure_supported_device(path, device)
                .err()
                .map(core_llm::draft_refusal)
        });
        let outcome = match early {
            Some(why) => Err(why),
            None => {
                let loaded = if crate::gguf::is_gguf_file_path(path) {
                    Self::load_gguf(
                        path,
                        None,
                        device,
                        requested.and_then(ProjectionFormat::ggml),
                    )
                } else {
                    Self::load_dir(
                        &LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(path)),
                        std::slice::from_ref(device),
                        requested,
                        true,
                        core_llm::OffloadPolicy::Resident,
                        core_llm::LayerResidency::Resident,
                        None,
                    )
                };
                match loaded {
                    Err(e) => Err(core_llm::draft_load_refusal(e)),
                    Ok(draft) => core_llm::draft_compatibility(
                        &self.tokenizer,
                        target_logits,
                        &draft.tokenizer,
                        draft.model.memory_geometry().vocab_size as usize,
                    )
                    .map(|proposable| ResidentDraft {
                        proposable,
                        width: target_logits,
                        context: draft.descriptor.capabilities.max_context_tokens,
                        model: draft.model,
                    }),
                }
            }
        };
        let (draft, report) = core_llm::settle_draft(
            source,
            outcome,
            &mut self.descriptor.capabilities,
            &mut self.load_record.fallbacks,
            recommended_depths(self.model.device()),
        );
        self.draft = draft;
        self.draft_report = Some(report);
    }

    /// Attach a `Gemma4AssistantForCausalLM` draft beside a Gemma 4 `CausalLm` target (`SW-7412`).
    fn attach_gemma4_assistant(&mut self, spec: &LoadSpec, device: &Device) {
        let path = spec.source_path();
        let source = path.to_string_lossy().into_owned();
        let mut recommended_depth = None;
        let outcome = match core_llm::draft_tokenizer_refusal(&self.tokenizer, path) {
            Some(why) => Err(why),
            None => (|| -> std::result::Result<ResidentGemma4Assistant, String> {
                let Decoder::Causal(target) = &self.model else {
                    return Err(
                        "gemma4_assistant: requires a Gemma 4 CausalLm target decoder".into(),
                    );
                };
                if !target.config().is_gemma4() || target.gemma4_shared_kv_donors().is_none() {
                    return Err(
                        "gemma4_assistant: target lacks Gemma 4 sliding/full KV-donor layers"
                            .into(),
                    );
                }
                let cfg = Gemma4AssistantConfig::from_dir(path).map_err(|e| e.to_string())?;
                cfg.validate_target_compatibility(target, self.tokenizer.vocab_size())?;
                recommended_depth = cfg.default_num_assistant_tokens;
                let context = cfg.context_window();
                let model = Gemma4Assistant::load_dir(path, device).map_err(|e| e.to_string())?;
                Ok(ResidentGemma4Assistant { model, context })
            })(),
        };
        let mut depths = *recommended_depths(self.model.device());
        if let Some(k) = recommended_depth {
            depths.draft_model = k;
        }
        let (assistant, report) = core_llm::settle_draft(
            source,
            outcome,
            &mut self.descriptor.capabilities,
            &mut self.load_record.fallbacks,
            &depths,
        );
        self.gemma4_assistant = assistant;
        self.draft_report = Some(report);
    }

    /// The tapped row width a `proposer`'s tree rows carry past the logit and hidden rows
    /// ([`tree_request_bytes`]): a resident block draft's `layers × hidden` (SW-7198), else `0`.
    fn tree_tap_width(&self, proposer: ProposerKind) -> u64 {
        match (proposer, self.block_draft.as_ref()) {
            (ProposerKind::BlockDraft, Some(d)) => d.model.config().tap_width() as u64,
            _ => 0,
        }
    }

    /// The CUDA-graph switch this provider's requests run under: the load's (sc-24139). A provider
    /// built from parts (no load settled a policy) takes its model's device's default — never the
    /// default of the device this process would select (sc-24446: a CPU model in a CUDA build
    /// would otherwise price graph memory it can never capture).
    fn request_cuda_graphs(&self) -> bool {
        if self.architecture == Architecture::Glimmer {
            return false;
        }
        self.load_record.cuda_graphs.unwrap_or_else(|| {
            crate::decode::graph::cuda_graphs_default_for(self.model.device().is_cuda())
        })
    }

    /// What a request on `route` is admitted against before any preprocessing: the target's
    /// priced request ([`priced_request_bytes`]) and, on a `draft_model` route, the resident
    /// draft's beside it ([`draft_bytes`](Self::draft_bytes), E7). `None` on overflow.
    fn request_bytes(
        &self,
        route: DecodeRoute,
        prompt: usize,
        max_new_tokens: u32,
        vision_workspace: u64,
    ) -> Option<u64> {
        self.request_bytes_with_graphs(
            route,
            prompt,
            max_new_tokens,
            vision_workspace,
            cuda_graphs_enabled(),
        )
    }

    #[cfg(test)]
    fn request_bytes_eager(
        &self,
        route: DecodeRoute,
        prompt: usize,
        max_new_tokens: u32,
        vision_workspace: u64,
    ) -> Option<u64> {
        self.request_bytes_with_graphs(route, prompt, max_new_tokens, vision_workspace, false)
    }

    fn request_bytes_with_graphs(
        &self,
        route: DecodeRoute,
        prompt: usize,
        max_new_tokens: u32,
        vision_workspace: u64,
        cuda_graphs: bool,
    ) -> Option<u64> {
        priced_request_bytes_full(
            &self.model,
            route,
            prompt,
            max_new_tokens,
            vision_workspace,
            cuda_graphs,
            self.block_draft
                .as_ref()
                .map(|d| d.model.config().tap_width() as u64),
            self.gemma4_assistant.is_some(),
        )?
        .checked_add(self.draft_bytes(route, prompt, max_new_tokens)?)
    }

    /// What a Gemma 4 spliced-prompt request on `route` is admitted against once its expanded
    /// prompt (`prompt` positions) is known: the target's static preallocation of the prompt, the
    /// budget and the verify overshoot ([`spliced_prompt_bytes`]) and, on a `draft_model` route,
    /// the resident draft's request over the same expanded prompt (E7). `None` on overflow.
    fn spliced_request_bytes(
        &self,
        route: DecodeRoute,
        prompt: usize,
        max_new_tokens: u32,
    ) -> Option<u64> {
        let hidden_row = match route.proposer() {
            ProposerKind::DraftModel if self.gemma4_assistant.is_some() => Some(
                self.model
                    .step_memory_geometry(route.drafts() as usize)
                    .hidden_size,
            ),
            ProposerKind::BlockDraft => self
                .block_draft
                .as_ref()
                .map(|d| d.model.config().tap_width() as u64),
            _ => None,
        };
        spliced_prompt_bytes_with_hidden_row(
            &self.model,
            prompt.checked_add(usize::try_from(max_new_tokens).ok()?)?,
            route.drafts(),
            cuda_graphs_enabled(),
            hidden_row,
        )?
        .checked_add(self.draft_bytes(route, prompt, max_new_tokens)?)
    }

    /// What a request on `route` holds for the resident draft beside the target (E7, sc-24436):
    /// [`draft_request_bytes`] on a `draft_model` route, `0` otherwise. `None` on overflow.
    fn draft_bytes(&self, route: DecodeRoute, prompt: usize, max_new_tokens: u32) -> Option<u64> {
        match (route, self.draft.as_ref(), self.gemma4_assistant.as_ref()) {
            (
                DecodeRoute::Engine {
                    proposer: ProposerKind::DraftModel,
                    drafts,
                },
                Some(draft),
                _,
            ) => draft_request_bytes(&draft.model, prompt, max_new_tokens, drafts),
            (
                DecodeRoute::Engine {
                    proposer: ProposerKind::DraftModel,
                    ..
                },
                None,
                Some(assistant),
            ) => gemma4_assistant_request_bytes(&assistant.model),
            (
                DecodeRoute::Engine {
                    proposer: ProposerKind::BlockDraft,
                    drafts,
                },
                _,
                _,
            ) => {
                let block = self.block_draft.as_ref()?;
                let draft = &block.model;
                let bytes = if let Some(verified) = &block.glimmer {
                    verified.plan().request_bytes(max_new_tokens)?
                } else {
                    let (head, act) = match &self.model {
                        Decoder::Qwen35(target) => {
                            // Built at the DSpine attach; a DFlash2 draft never reads it.
                            let head =
                                if draft.config().format == core_llm::BlockDraftFormat::DSpine {
                                    block
                                        .shadow_head
                                        .as_ref()
                                        .map(|s| s.head_rows())
                                        .or_else(|| target.head_rows().ok())
                                } else {
                                    None
                                };
                            (head, target.compute_dtype().size_in_bytes() as u64)
                        }
                        Decoder::Causal(target) if target.config().is_gemma4() => {
                            (None, target.compute_dtype().size_in_bytes() as u64)
                        }
                        Decoder::Causal(_) => return None,
                    };
                    // Qwen4 joins the rows of a long prompt's pieces, which copies them.
                    let joined = match self.model.qwen4() {
                        Some(_) => draft.config().prompt_rows_bytes(prompt, act)?,
                        None => 0,
                    };
                    block_draft_request_bytes(draft, head, act, prompt, max_new_tokens, drafts)?
                        .checked_add(joined)?
                };
                bytes.checked_add(draft.widened_kernel_bytes(max_new_tokens)?)
            }
            _ => Some(0),
        }
    }

    /// The resident draft's context window (`0`: no draft, or an unbounded one).
    fn draft_context(&self) -> usize {
        self.draft
            .as_ref()
            .map(|draft| draft.context)
            .or_else(|| self.gemma4_assistant.as_ref().map(|a| a.context))
            .unwrap_or(0)
    }

    /// The `draft_model` proposer over the resident draft for a request of at most `capacity`
    /// positions proposing `drafts` per step (sc-24436).
    fn draft_proposer(&self, capacity: usize, drafts: usize) -> CoreResult<Box<dyn Proposer + '_>> {
        match self.draft.as_ref() {
            Some(ResidentDraft {
                model: Decoder::Causal(draft),
                proposable,
                width,
                ..
            }) => Ok(Box::new(
                DraftModelProposer::new(draft, capacity, drafts).with_vocab(*proposable, *width),
            )),
            Some(ResidentDraft {
                model: Decoder::Qwen35(draft),
                proposable,
                width,
                ..
            }) => Ok(Box::new(
                DraftModelProposer::new(draft, capacity, drafts).with_vocab(*proposable, *width),
            )),
            None => match (self.gemma4_assistant.as_ref(), &self.model) {
                (Some(assistant), Decoder::Causal(target)) => Ok(Box::new(
                    Gemma4AssistantProposer::new(target, &assistant.model),
                )),
                _ => Err(CoreError::Load(
                    "`draft_model` was routed without a resident draft".into(),
                )),
            },
        }
    }

    /// Attach an admitted companion MTP head (sc-24444, the Candle twin of mlx-llm's). It
    /// attaches only to a Qwen3.5/3.8-family target (dense `qwen3_5` or Prism/Bonsai, safetensors
    /// or GGUF) without a native head, and only when its geometry matches; anything else is a
    /// named load fallback and the target stays exactly as loaded.
    fn attach_mtp_head(&mut self, head: Option<&Path>) {
        let Some(head) = head else { return };
        let outcome = match (&self.model, &self.mtp) {
            (Decoder::Qwen35(model), None) if model.config().qwen4.is_some() => {
                Err("mtp_head: a companion head is a Qwen3.5 predictor, not a Qwen4 one".into())
            }
            (Decoder::Qwen35(_), Some(_)) => Err(format!(
                "mtp_head: {}",
                core_llm::COMPANION_MTP_ALREADY_NATIVE
            )),
            (Decoder::Qwen35(model), None) => {
                Qwen35Mtp::from_companion_dir(head, model).map_err(|e| format!("mtp_head: {e}"))
            }
            (Decoder::Causal(_), _) => Err(format!(
                "{CANDLE_MTP_HEAD_FALLBACK}; this model's family is `{}`",
                self.descriptor.family
            )),
        };
        match outcome {
            Ok(predictor) => {
                self.load_record
                    .record_predictor(&predictor.weight_census());
                self.mtp = Some(predictor);
                // The same backend-true depth a native head advertises (sc-24438): a companion
                // head runs the identical one-layer predictor through the identical verify path.
                let recommended = recommended_depths(self.model.device()).mtp;
                self.descriptor
                    .capabilities
                    .advertise_mtp(MTP_MAX_DEPTH, recommended);
            }
            Err(reason) => self
                .load_record
                .fallbacks
                .push(core_llm::companion_head_fallback(&reason, head)),
        }
    }

    /// The JSON constraint's per-token text, built on first use. Qwen4 and Gemma 4 mark structure
    /// with control tokens only, so none of them may appear inside an answer.
    fn constraint_table(&self) -> &ConstraintDecodeTable {
        self.constraint_table.get_or_init(|| {
            let mut table = self.tokenizer.constraint_decode_table();
            if self.model.qwen4().is_some() || self.architecture == Architecture::Gemma4 {
                for (id, piece) in table.pieces.iter_mut().enumerate() {
                    if self.tokenizer.is_structural(id as u32) {
                        piece.clear();
                        table.special.insert(id as u32);
                    }
                }
            }
            table
        })
    }

    /// Whether a Gemma 4 request with thinking enabled ends at `<|turn>model\n` (not pre-opening
    /// `<|channel>thought\n`), so a JSON constraint must permit opening `<|channel>thought\n` at
    /// token 0 before enforcing JSON after `<channel|>`.
    fn allows_optional_reasoning_open(&self, req: &TextLlmRequest, opens_thinking: bool) -> bool {
        self.architecture == Architecture::Gemma4
            && self.descriptor.capabilities.supports_thinking
            && !opens_thinking
            && req.enable_thinking_kwarg() == Some(true)
    }

    /// The mask that holds a reply to `constraint`, from the end of its reasoning on when the
    /// prompt left a reasoning block open.
    #[cfg(test)]
    fn json_mask(&self, constraint: &Constraint, reasoning: bool) -> JsonMask<'_> {
        self.json_mask_with_optional_open(constraint, reasoning, false)
    }

    /// The mask that holds a reply to `constraint` for `req`, permitting Gemma 4 to open
    /// `<|channel>thought\n` before JSON when thinking is enabled on a turn that did not pre-open
    /// reasoning.
    fn json_mask_for_request(
        &self,
        constraint: &Constraint,
        req: &TextLlmRequest,
        opens_thinking: bool,
    ) -> JsonMask<'_> {
        let allow_open = self.allows_optional_reasoning_open(req, opens_thinking);
        self.json_mask_with_optional_open(constraint, opens_thinking, allow_open)
    }

    fn json_mask_with_optional_open(
        &self,
        constraint: &Constraint,
        reasoning: bool,
        allow_open_reasoning: bool,
    ) -> JsonMask<'_> {
        // The token that ends a Qwen4 or Gemma 4 reasoning block. The same characters written as
        // ordinary tokens are part of the reasoning.
        let close_marker = if self.model.qwen4().is_some() {
            Some("</think>")
        } else if self.architecture == Architecture::Gemma4 {
            Some("<channel|>")
        } else {
            None
        };
        let single_token = |marker: &str| {
            self.tokenizer
                .encode(marker, false)
                .ok()
                .filter(|ids| ids.len() == 1)
                .and_then(|ids| ids.first().copied())
        };
        let close = close_marker.and_then(single_token);
        let mut mask = JsonMask::for_constraint(
            constraint,
            self.constraint_table(),
            self.stop_tokens.iter().map(|&i| i as u32),
            reasoning,
        )
        .closed_by(close);
        if allow_open_reasoning && self.architecture == Architecture::Gemma4 {
            mask = mask.with_optional_open(single_token("<|channel>"), "thought\n");
        }
        mask
    }

    /// Build the reasoning segmenter for this model's markers, priming it if the prompt opened a
    /// thinking block in a control segment.
    fn thinking_segmenter(&self, opens_thinking: bool) -> Option<ThinkingSegmenter> {
        let mut seg =
            self.descriptor.capabilities.supports_thinking.then(|| {
                ThinkingSegmenter::new(self.thinking_markers.0, self.thinking_markers.1)
            })?;
        if opens_thinking {
            let _ = seg.push(self.thinking_markers.0);
            debug_assert!(seg.in_thinking());
        }
        Some(seg)
    }

    /// The splitter that lifts tool calls out of a reply to `req`, when it offers tools.
    fn tool_segmenter(&self, req: &TextLlmRequest) -> Option<ToolCallSegmenter> {
        let active = self.descriptor.capabilities.supports_tools && !req.tools.is_empty();
        if !active {
            return None;
        }
        match self.tool_call_format {
            Some(fmt) => fmt.segmenter(&req.tools),
            None => match self.model.qwen4() {
                Some(_) => Some(ToolCallSegmenter::qwen4(&req.tools)),
                None => Some(ToolCallSegmenter::new(&req.tools)),
            },
        }
    }

    /// The memory a [`load`](Self::load) of `spec` admits against before it reads a single
    /// weight (E6): the host staging bound and, on CUDA (`cuda`), the device bound — the source
    /// the loader holds resident while it builds the decoder, 25 percent headroom over it, and
    /// the copies it builds beside that source: the quantized projection copy of a Q4 / Q8 /
    /// NVFP4 load ([`LoadMemoryEstimate::quantized_copy_bytes`]) and, for a llama-family GGUF,
    /// the compute-dtype cast of every tensor it keeps dense over the dense f32 map it
    /// dequantizes the file into (sc-24140). `load` admits with exactly this function, so a
    /// caller (or the residency evidence) reads the figure the load was admitted against. Reads
    /// only file sizes, `config.json` and tensor headers — never tensor data; an unreadable
    /// source is [`CoreError::Load`].
    ///
    /// A CUDA load whose decoder the CUDA-graph runner wraps (its policy: `spec.cuda_graphs`,
    /// else the process switch, else the CUDA row's default) also prices the parameter cache the runner's captures leave
    /// resident for the process ([`LoadMemoryEstimate::graph_param_cache_bytes`], sc-24441) —
    /// doubled for a load with an MTP head, whose hidden-row steps are captures of their own
    /// (sc-24446).
    ///
    /// Glimmer includes its requested draft. If capacity is insufficient,
    /// the loader can separately decline it and report the effective recipe.
    pub fn load_memory_estimate(spec: &LoadSpec, cuda: bool) -> CoreResult<LoadMemoryEstimate> {
        Self::load_memory_estimate_as(spec, cuda, true)
    }

    /// Price the exact recipe requested by [`Self::load_glimmer`], including
    /// its adapter and optional draft. Recipes can have distinct release evidence.
    pub fn glimmer_load_memory_estimate(
        spec: &LoadSpec,
        mode: GlimmerMode,
        cuda: bool,
    ) -> CoreResult<LoadMemoryEstimate> {
        Self::load_memory_estimate_for_device(spec, cuda, true, None, Some(mode))
    }

    /// [`load_memory_estimate`](Self::load_memory_estimate) of `spec` as a provider's target
    /// (`target`: the graph runner wraps it under its policy) or as a resident draft (never
    /// wrapped: the draft proposer runs its forwards eagerly, so it adds nothing to the
    /// parameter cache).
    fn load_memory_estimate_as(
        spec: &LoadSpec,
        cuda: bool,
        target: bool,
    ) -> CoreResult<LoadMemoryEstimate> {
        Self::load_memory_estimate_for_device(spec, cuda, target, None, None)
    }

    fn load_memory_estimate_for_device(
        spec: &LoadSpec,
        cuda: bool,
        target: bool,
        device: Option<&Device>,
        requested: Option<GlimmerMode>,
    ) -> CoreResult<LoadMemoryEstimate> {
        validate_sequential_layer_residency(spec)?;
        // Qualify the requested relationship before factor validation can
        // open the base. The estimator below binds the final source again.
        if spec.adapter.is_some() {
            if let Some(raw) = read_json(spec.source_path(), "config.json")
                .filter(core_llm::glimmer::Config::recognizes)
            {
                glimmer::preflight(spec, &raw, requested)?;
            } else if requested.is_some() {
                return Err(CoreError::Unsupported("expected a Glimmer package".into()));
            }
        }
        let validated_adapter = validated_adapter_for_load(spec)?;
        let (base, draft) = Self::estimate_selected_mode(
            spec,
            cuda,
            target,
            device,
            validated_adapter.as_ref(),
            true,
            requested,
        )?;
        glimmer::requested_estimate(base, draft)
    }

    /// Per-rank load memory estimate for `tensor_parallel=2` (`SW-7362`): reads safetensors headers
    /// only, splits layer weights 50/50 across rank 0 and rank 1 while keeping trunk (`embed_tokens`,
    /// `norm`, `lm_head`, `mtp.*`) on rank 0, charges `3 × largest per-rank layer + staging`
    /// headroom + graph param cache + MoE tables on each GPU, and bounds host RAM to trunk + 2×
    /// largest single layer (matching `from_source_tp2` CPU layer-by-layer streaming).
    fn load_memory_estimate_tp2_inner(
        spec: &LoadSpec,
        cuda: bool,
        target: bool,
        native_head: bool,
    ) -> CoreResult<(LoadMemoryEstimate, u64, u64)> {
        let source = spec.source_path();
        let config = source
            .is_dir()
            .then(|| read_json(source, "config.json"))
            .flatten();
        let _tp = validate_tensor_parallel_load(spec, config.as_ref())?;
        let cfg_val = config
            .as_ref()
            .ok_or_else(|| CoreError::Load(format!("read config.json in {}", source.display())))?;
        let qcfg = Qwen35Config::from_json(cfg_val).map_err(to_core)?;
        let qwen4 = Qwen4Moe::from_config(cfg_val).map_err(CoreError::Unsupported)?;
        let without_head = match &qwen4 {
            Some(q4) => !native_head || qwen4_native_mtp(source, q4)? != core_llm::NativeMtp::Build,
            None => false,
        };
        let defer_vision = qwen4.is_some() || spec.offload_policy.is_sequential();
        let payload = if qwen4.is_some() {
            qwen4_checkpoint_bytes(source, !without_head)?.0
        } else if spec.offload_policy.is_sequential() {
            checkpoint_bytes_without_vision(source, false)?.0
        } else {
            core_llm::checkpoint_payload_bytes(source)?
        };
        let overflow = || CoreError::Load("TP=2 load memory estimate overflow".into());
        let mut tensors = if qwen4.is_some() {
            let shards = core_llm::qwen4::weight_shards(source)?;
            snapshot_tensor_headers_for_shards(&shards)?
        } else {
            snapshot_tensor_headers(source)?
        };
        tensors.retain(|name, _| {
            !(defer_vision && is_any_vision_tensor(name)
                || without_head && is_mtp_tensor(name)
                || qwen4.is_some() && core_llm::qwen4::is_table_tensor(name))
        });
        let mut decoder = PricedDecoder::from_config(Some(cfg_val));
        if let (PricedDecoder::Qwen35(cfg, _), true) = (&mut decoder, without_head) {
            cfg.mtp_num_hidden_layers = 0;
        }
        let decoder_root = decoder.snapshot_root(&tensors);
        let host_embedding = if cuda {
            host_embedding_bytes(&decoder, decoder_root.as_deref(), None, &tensors)
                .ok_or_else(overflow)?
        } else {
            0
        };
        let (host_required, rank0_base, rank1_base) =
            tp2_per_rank_load_bytes(&tensors, host_embedding, qcfg.hidden_size.max(0) as usize)
                .ok_or_else(overflow)?;
        let on_device = |bytes: u64| if cuda { bytes } else { 0 };
        let hidden_steps = spec.mtp_head_source.is_some()
            || spec.draft_source.as_deref().is_some_and(|d| {
                core_llm::BlockDraftFormat::of_dir(Path::new(d)).is_some()
                    || is_gemma4_assistant_dir(Path::new(d))
            })
            || spec
                .block_draft_source
                .as_deref()
                .is_some_and(|d| core_llm::BlockDraftFormat::of_dir(Path::new(d)).is_some())
            || (!without_head && qcfg.mtp_num_hidden_layers > 0);
        let graphs = target
            && spec
                .cuda_graphs
                .unwrap_or_else(|| crate::decode::graph::cuda_graphs_default_for(cuda));
        let graph_param_cache = if graphs {
            on_device(crate::decode::graph_param_cache_load_bytes(hidden_steps))
        } else {
            0
        };
        let moe_tables = on_device(decoder.moe_indexed_table_bytes_for_residency(false));
        let rank0_required = rank0_base
            .checked_add(graph_param_cache)
            .and_then(|b| b.checked_add(moe_tables))
            .ok_or_else(overflow)?;
        let rank1_required = rank1_base
            .checked_add(graph_param_cache)
            .and_then(|b| b.checked_add(moe_tables))
            .ok_or_else(overflow)?;
        let max_rank = rank0_required.max(rank1_required);
        let estimate = LoadMemoryEstimate {
            payload_bytes: payload,
            host_required_bytes: host_required,
            device_required_bytes: cuda.then_some(max_rank),
            prefix_cache_bytes: core_llm::requested_prefix_cache_bytes(
                crate::device::decode_backend_for(cuda),
                spec.prefix_cache_bytes,
            ),
            source_bytes: on_device(rank0_base.max(rank1_base)),
            cast_copy_bytes: 0,
            quantized_copy_bytes: 0,
            graph_param_cache_bytes: graph_param_cache,
        };
        Ok((estimate, rank0_required, rank1_required))
    }

    /// `native_head`: a Qwen4 snapshot's own MTP head is loaded, if it can run.
    fn load_memory_estimate_for_device_with_adapter(
        spec: &LoadSpec,
        cuda: bool,
        target: bool,
        device: Option<&Device>,
        validated_adapter: Option<&ValidatedAdapter>,
        native_head: bool,
    ) -> CoreResult<LoadMemoryEstimate> {
        Self::estimate_selected_mode(
            spec,
            cuda,
            target,
            device,
            validated_adapter,
            native_head,
            None,
        )
        .map(|(base, _)| base)
    }

    fn estimate_selected_mode(
        spec: &LoadSpec,
        cuda: bool,
        target: bool,
        device: Option<&Device>,
        validated_adapter: Option<&ValidatedAdapter>,
        native_head: bool,
        requested_mode: Option<GlimmerMode>,
    ) -> CoreResult<(LoadMemoryEstimate, Option<LoadMemoryEstimate>)> {
        validate_sequential_layer_residency(spec)?;
        let source = spec.source_path();
        let config = source
            .is_dir()
            .then(|| read_json(source, "config.json"))
            .flatten();
        let glimmer = config
            .as_ref()
            .filter(|v| core_llm::glimmer::Config::recognizes(v));
        if requested_mode.is_some() && glimmer.is_none() {
            return Err(CoreError::Unsupported("expected a Glimmer package".into()));
        }
        if validate_tensor_parallel_load(spec, config.as_ref())? == 2 {
            return Self::load_memory_estimate_tp2_inner(spec, cuda, target, native_head)
                .map(|(est, _, _)| (est, None));
        }
        let draft = if let Some(v) = glimmer {
            let (_, mode, draft) = glimmer::preflight(spec, v, requested_mode)?;
            if let Some(source) = PackedGlimmer::prepare(spec, v, Some(mode), cuda, device)? {
                let base = glimmer::packed_estimate(spec, &source.plan, validated_adapter)?;
                return Ok((base, draft));
            }
            glimmer::validate_snapshot(v, source, cuda, spec.quantize.is_some())?;
            draft
        } else {
            None
        };
        let loop_config = config
            .as_ref()
            .filter(|v| v["model_type"] == "sensenova_loop");
        let requested = CopyFormat::requested(spec.quantize);
        let qwen4 = config
            .as_ref()
            .and_then(|c| Qwen4Moe::from_config(c).ok().flatten());
        let without_head = match &qwen4 {
            Some(qwen4) => {
                !native_head || qwen4_native_mtp(source, qwen4)? != core_llm::NativeMtp::Build
            }
            None => false,
        };
        let glimmer = config
            .as_ref()
            .is_some_and(core_llm::glimmer::Config::recognizes);
        let sequential_layers = spec.layer_residency.is_sequential();
        let defer_vision = qwen4.is_some()
            || spec.offload_policy.is_sequential()
            || (glimmer && sequential_layers);
        let (payload, staging) = if let Some(v) = loop_config {
            core_llm::sensenova_loop::SenseNovaLoop::from_config(v).map_err(CoreError::Load)?;
            let projection = match requested {
                Some(CopyFormat::Ggml(spec)) => Some(ProjectionFormat::from(spec)),
                Some(CopyFormat::Nvfp4) => {
                    return Err(CoreError::Load(
                        "SenseNova-Loop: unsupported NVFP4 tier".into(),
                    ))
                }
                None => None,
            };
            let tier = crate::sensenova_loop::tier(v, projection.as_ref()).map_err(to_core)?;
            if sequential_layers {
                crate::sensenova_loop::validate_snapshot(source, tier).map_err(to_core)?;
                let shards = crate::sensenova_loop::shards(source);
                sequential_window_bytes_for_shards(&shards, defer_vision, without_head, 1)?
            } else if spec.offload_policy.is_sequential() {
                crate::sensenova_loop::indexed_sizes_without_vision(source, tier)
                    .map_err(to_core)?
            } else {
                crate::sensenova_loop::indexed_sizes(source, tier).map_err(to_core)?
            }
        } else if sequential_layers {
            if glimmer {
                window_bytes_filtered(
                    &snapshot_shards(source)?,
                    true,
                    false,
                    1,
                    crate::models::glimmer_vision::is_vision,
                )?
            } else if qwen4.is_some() {
                let shards = core_llm::qwen4::weight_shards(source)?;
                sequential_window_bytes_for_shards(&shards, defer_vision, without_head, 1)?
            } else {
                sequential_window_bytes(source, defer_vision, without_head, 1)?
            }
        } else if qwen4.is_some() {
            qwen4_checkpoint_bytes(source, !without_head)?
        } else if spec.offload_policy.is_sequential() && !crate::gguf::is_gguf_file_path(source) {
            checkpoint_bytes_without_vision(source, glimmer)?
        } else {
            (
                core_llm::checkpoint_payload_bytes(source)?,
                core_llm::checkpoint_staging_bytes(source)?,
            )
        };
        let projector = spec
            .projector_source
            .as_ref()
            .map(|p| core_llm::checkpoint_payload_bytes(Path::new(p)))
            .transpose()?
            .unwrap_or(0);
        let overflow = || CoreError::Load("load memory estimate overflow".into());
        // What the load holds on its device while it builds the decoder.
        let mut moe_tables = 0u64;
        // The token embedding a CUDA load keeps in system memory.
        let mut host_embedding = 0u64;
        let mut causal_host_embedding = false;
        // Whether the load can run steps that ask for hidden rows — an MTP head, native (a
        // Qwen3.5 snapshot configuring one) or a companion — which the graph runner captures as
        // shapes of their own (sc-24446).
        let mut hidden_steps = spec.mtp_head_source.is_some()
            || spec.draft_source.as_deref().is_some_and(|d| {
                core_llm::BlockDraftFormat::of_dir(Path::new(d)).is_some()
                    || is_gemma4_assistant_dir(Path::new(d))
            })
            || spec
                .block_draft_source
                .as_deref()
                .is_some_and(|d| core_llm::BlockDraftFormat::of_dir(Path::new(d)).is_some());
        let mut working = if crate::gguf::is_gguf_file_path(source) {
            if crate::prism_checkpoint::PrismGgufCheckpoint::is_prism(source).map_err(to_core)? {
                // Prism GGUF: packed blocks the loader wraps, never re-quantized.
                LoadWorkingSet::resident_payload(payload, 0, 0, true)
            } else {
                gguf_working_set(source, requested, cuda)?
            }
        } else {
            let mut decoder = PricedDecoder::from_config(config.as_ref());
            if let (PricedDecoder::Qwen35(cfg, _), true) = (&mut decoder, without_head) {
                cfg.mtp_num_hidden_layers = 0;
            }
            moe_tables = decoder.moe_indexed_table_bytes_for_residency(sequential_layers);
            hidden_steps |=
                matches!(&decoder, PricedDecoder::Qwen35(cfg, _) if cfg.mtp_num_hidden_layers > 0);
            // A ModelOpt NVFP4 snapshot's own format is NVFP4 (SW-7099), as `load_dir` loads it.
            let modelopt = config
                .as_ref()
                .is_some_and(|c| matches!(core_llm::modelopt::modelopt_nvfp4(c), Ok(Some(_))));
            let format = if modelopt {
                requested.or(Some(CopyFormat::Nvfp4))
            } else {
                decoder.format(requested)
            };
            let builds = matches!(
                decoder,
                PricedDecoder::Causal(_) | PricedDecoder::Qwen35(..)
            );
            let mut resident_payload = payload;
            let mut headroom_limit = None;
            let (cast, copy, blocks, held) = if builds
                && (cuda || format.is_some() || device.is_some())
            {
                let mut tensors = snapshot_tensor_headers(source)?;
                tensors.retain(|name, _| {
                    !(defer_vision
                        && (is_any_vision_tensor(name)
                            || (glimmer && crate::models::glimmer_vision::is_vision(name)))
                        || without_head && is_mtp_tensor(name)
                        || qwen4.is_some() && core_llm::qwen4::is_table_tensor(name))
                });
                let decoder_root = decoder.snapshot_root(&tensors);
                if sequential_layers {
                    keep_largest_decoder_layer_window(&mut tensors, 1);
                }
                if let Some(device) = device {
                    if let Some((encoded_source, encoded_resident)) = price_checkpoint_rows(
                        source,
                        device,
                        &decoder,
                        decoder_root.as_deref(),
                        &mut tensors,
                    )? {
                        resident_payload = payload
                            .checked_sub(encoded_source)
                            .and_then(|remaining| remaining.checked_add(encoded_resident))
                            .ok_or_else(overflow)?;
                    }
                }
                if cuda {
                    host_embedding =
                        host_embedding_bytes(&decoder, decoder_root.as_deref(), format, &tensors)
                            .ok_or_else(overflow)?;
                    causal_host_embedding =
                        matches!(decoder, PricedDecoder::Causal(_)) && host_embedding > 0;
                }
                let (copy, consumed) = match format {
                    Some(format) => snapshot_quantized_copy_bytes(
                        &decoder,
                        decoder_root.as_deref(),
                        format,
                        &tensors,
                    )
                    .ok_or_else(overflow)?,
                    None => (0, Default::default()),
                };
                // Off CUDA the compute dtype is f32 and the host rule's three payloads cover it.
                let (cast, blocks, held) = if cuda {
                    let horiz_window = dense_consuming_window_bytes(
                        &decoder,
                        decoder_root.as_deref(),
                        format,
                        &tensors,
                    )
                    .ok_or_else(overflow)?;
                    let blocks = stored_block_bytes(&tensors);
                    let held = match decoder {
                        PricedDecoder::Qwen35(..) | PricedDecoder::Causal(..) => {
                            stored_block_window_bytes(&tensors)
                        }
                        _ => blocks,
                    };
                    let modelopt = modelopt_host_bytes(&tensors).ok_or_else(overflow)?;
                    let with_modelopt = |b: Option<u64>| b.and_then(|b| b.checked_add(modelopt));
                    (
                        snapshot_cast_copy_bytes(&tensors, &consumed)
                            .and_then(|b| b.checked_add(horiz_window))
                            .ok_or_else(overflow)?,
                        with_modelopt(blocks).ok_or_else(overflow)?,
                        with_modelopt(held).ok_or_else(overflow)?,
                    )
                } else {
                    (0, 0, 0)
                };
                if qwen4.is_some() && requested.is_none() {
                    headroom_limit = Some(qwen4_headroom_bytes(&tensors).ok_or_else(overflow)?);
                }
                (cast, copy, blocks, held)
            } else {
                (0, 0, 0, 0)
            };
            LoadWorkingSet {
                headroom_limit,
                ..LoadWorkingSet::resident_payload(
                    resident_payload,
                    cast,
                    copy,
                    decoder.is_packed(),
                )
                .holding_on_host(blocks, held)
            }
        };
        let base_working_source = working.source;
        let mut adapter_host_bytes = 0u64;
        if let Some(validated) = validated_adapter {
            let (host_extra, adapter_source, adapter_resident) =
                adapter_load_memory_bytes(validated, cuda)?;
            working.source = working
                .source
                .checked_add(adapter_source)
                .ok_or_else(overflow)?;
            working.cast = working
                .cast
                .checked_add(if cuda { adapter_resident } else { 0 })
                .ok_or_else(overflow)?;
            adapter_host_bytes = host_extra;
        }
        let (mut host_required, device_required) =
            load_memory_requirements(payload, staging, projector, cuda, working)
                .ok_or_else(overflow)?;
        // A one-byte source can expand beyond the historical three-payload host estimate.
        if !cuda && base_working_source > payload {
            host_required = host_required.max(
                working
                    .source
                    .checked_add(working.source / 4)
                    .and_then(|n| n.checked_add(working.copy))
                    .and_then(|n| n.checked_add(projector.checked_mul(4)?))
                    .ok_or_else(overflow)?,
            );
        }
        host_required = host_required
            .checked_add(adapter_host_bytes)
            .and_then(|bytes| bytes.checked_add(host_embedding))
            .ok_or_else(overflow)?;
        let on_device = |bytes: u64| if cuda { bytes } else { 0 };
        let graphs = target
            && !config
                .as_ref()
                .is_some_and(core_llm::glimmer::Config::recognizes)
            && !causal_host_embedding
            && !sequential_layers
            && spec
                .cuda_graphs
                .unwrap_or_else(|| crate::decode::graph::cuda_graphs_default_for(cuda));
        let graph_param_cache = if graphs {
            on_device(crate::decode::graph_param_cache_load_bytes(hidden_steps))
        } else {
            0
        };
        // The indexed MoE dispatch's expert-address tables, built at a CUDA load (sc-24440).
        let moe_tables = on_device(moe_tables);
        let device_required = device_required
            .map(|bytes| {
                bytes
                    .checked_add(graph_param_cache)
                    .and_then(|b| b.checked_add(moe_tables))
                    .ok_or_else(overflow)
            })
            .transpose()?;
        let base = LoadMemoryEstimate {
            payload_bytes: payload,
            host_required_bytes: host_required,
            device_required_bytes: device_required,
            prefix_cache_bytes: core_llm::requested_prefix_cache_bytes(
                crate::device::decode_backend_for(cuda),
                spec.prefix_cache_bytes,
            ),
            source_bytes: on_device(working.source),
            cast_copy_bytes: on_device(working.cast),
            quantized_copy_bytes: on_device(working.copy),
            graph_param_cache_bytes: graph_param_cache,
        };
        Ok((base, draft))
    }

    /// Load from an HF snapshot directory (config.json + tokenizer.json + safetensors shards).
    ///
    /// `requested` is an explicit load-time quantization (`spec.quantize`); when it is `None` a
    /// llama-family snapshot's own persisted `quantization` block (written by the
    /// [`prepare`](crate::prepare) writer) is honored, so a `LoadSpec::dense` of a prepared Q4/Q8
    /// snapshot loads quantized. The qwen3_5 decoder honours only a stored-block (`storage:
    /// "ggml"`, sc-19375) block, so a qwen3_5 tier prepared before then keeps loading dense.
    ///
    /// Without `native_head` a Qwen4 snapshot's own MTP head stays in its files: the caller found
    /// no room for it.
    fn load_dir(
        spec: &LoadSpec,
        devices: &[Device],
        requested: Option<&ProjectionFormat>,
        native_head: bool,
        offload_policy: core_llm::OffloadPolicy,
        layer_residency: core_llm::LayerResidency,
        packed: Option<&std::sync::Arc<PackedGlimmer>>,
    ) -> CoreResult<Self> {
        let dir = spec.source_path();
        let device = devices
            .first()
            .ok_or_else(|| CoreError::Load("load_dir requires at least one device".into()))?;
        let tp2 = devices.len() == 2;
        let cfg_value = read_json(dir, "config.json")
            .ok_or_else(|| CoreError::Load(format!("read config.json in {}", dir.display())))?;
        // A standalone draft can borrow another model's device here.
        // Reject an incompatible handle without changing the owner's mode.
        #[cfg(feature = "cuda")]
        if device.is_cuda() && core_llm::glimmer::Config::recognizes(&cfg_value) {
            crate::device::require_glimmer_math(device).map_err(to_core)?;
            if packed.is_some_and(|p| p.plan.mode() == GlimmerMode::CandleQ8W8A16)
                && device
                    .as_cuda_device()
                    .map_err(CoreError::backend)?
                    .matmul_workspace_bytes()
                    != crate::device::W8A16_WORKSPACE_BYTES
            {
                return Err(CoreError::Unsupported(
                    "missing Glimmer W8A16 workspace".into(),
                ));
            }
        }
        let (glimmer_config, glimmer_base) = if let Some(source) = packed {
            source.plan.base().ensure_unchanged()?;
            crate::models::glimmer_source::qualified_mode(
                spec,
                GlimmerPackage::parse(&cfg_value)?,
                Some(source.plan.mode()),
            )?;
            (Some(source.plan.config()), Some(source.plan.base().clone()))
        } else {
            let glimmer_config = core_llm::glimmer::Config::recognizes(&cfg_value)
                .then(|| {
                    crate::models::glimmer_source::qualified_mode(
                        spec,
                        GlimmerPackage::parse(&cfg_value)?,
                        Some(GlimmerMode::Bf16),
                    )?;
                    glimmer::validate_snapshot(
                        &cfg_value,
                        dir,
                        device.is_cuda(),
                        requested.is_some(),
                    )
                })
                .transpose()?;
            // Only the shared manifest verifier selects Glimmer shards. Verify
            // the seals again after all metadata and tensor reads complete.
            let glimmer_base = glimmer_config
                .map(|_| {
                    core_llm::adapter::glimmer::verify_base(
                        spec,
                        core_llm::adapter::glimmer::Variant::Bf16,
                    )
                })
                .transpose()?;
            (glimmer_config, glimmer_base)
        };
        let is_prism =
            cfg_value.get("model_type").and_then(Value::as_str) == Some("prism_hadamard_qwen35");
        if is_prism && requested.is_some() {
            return Err(CoreError::Load(
                "Prism/Bonsai is already packed affine-2; Q4/Q8/NVFP4 repacking would expand the model"
                    .into(),
            ));
        }
        let arch = if is_prism {
            Architecture::Qwen35
        } else {
            Architecture::from_config(&cfg_value).map_err(|e| to_core(e.into()))?
        };
        // A ModelOpt NVFP4 snapshot (SW-7099) is executed only as published: its own format is
        // NVFP4, so the device must serve NVFP4 — settled here, before any weight is read.
        let modelopt_format = if glimmer_config.is_none()
            && core_llm::modelopt::modelopt_nvfp4(&cfg_value)
                .map_err(CoreError::Unsupported)?
                .is_some()
        {
            if arch != Architecture::Qwen35 {
                return Err(CoreError::Unsupported(format!(
                    "nvfp4: ModelOpt NVFP4 checkpoints are read for the qwen3_5 decoder only, \
                     not `{}`",
                    arch.family()
                )));
            }
            match requested {
                Some(format) if format.is_nvfp4() => Some(format.clone()),
                Some(other) => {
                    return Err(CoreError::Unsupported(format!(
                        "{} (requested {other:?})",
                        core_llm::modelopt::dense_runtime_refusal("a non-NVFP4 Candle load")
                    )))
                }
                None => Some(ProjectionFormat::nvfp4(device).map_err(|why| {
                    CoreError::Unsupported(format!(
                        "{} ({why})",
                        core_llm::modelopt::dense_runtime_refusal("this device")
                    ))
                })?),
            }
        } else {
            None
        };
        if packed.is_none() && requested.is_none() && modelopt_format.is_none() {
            refuse_undeclared_blocks(dir, &cfg_value)?;
        }
        let loop_model = core_llm::sensenova_loop::SenseNovaLoop::from_config(&cfg_value)
            .map_err(CoreError::Load)?;
        if loop_model.is_some() {
            let q = crate::sensenova_loop::tier(&cfg_value, requested).map_err(to_core)?;
            crate::sensenova_loop::validate_snapshot(dir, q).map_err(to_core)?;
        }
        // Settled before any weight is read: a Qwen4 head that will not run is not read either, and
        // the encoder stays in its files until a request needs it.
        let qwen4_head = Qwen4Moe::from_config(&cfg_value)
            .map_err(CoreError::Unsupported)?
            .map(|qwen4| qwen4_native_mtp(dir, &qwen4))
            .transpose()?;
        let is_qwen4 = qwen4_head.is_some();
        let stage_vision = is_qwen4
            || offload_policy.is_sequential()
            || (glimmer_config.is_some() && layer_residency.is_sequential());
        let sequential_layers = layer_residency.is_sequential();
        let stream_source = if sequential_layers || tp2 {
            Some(if let Some(base) = &glimmer_base {
                crate::residency::StreamedWeightsSource::validated_dir(
                    dir,
                    base.shards().map(Path::to_owned).collect(),
                )
            } else if loop_model.is_some() {
                crate::residency::StreamedWeightsSource::validated_dir(
                    dir,
                    crate::sensenova_loop::shards(dir),
                )
            } else if is_qwen4 {
                crate::residency::StreamedWeightsSource::validated_dir(
                    dir,
                    core_llm::qwen4::weight_shards(dir)?,
                )
            } else {
                crate::residency::StreamedWeightsSource::Dir(dir.to_path_buf())
            })
        } else {
            None
        };
        let vision_layout = if is_prism {
            VisionTowerLayout::PrismMlx
        } else if loop_model.is_some() {
            VisionTowerLayout::SenseNovaLoop
        } else {
            VisionTowerLayout::Standard
        };
        let later = match Qwen35VisionConfig::from_json(&cfg_value) {
            Ok(vcfg)
                if stage_vision
                    && (arch == Architecture::Qwen35 || arch == Architecture::Qwen3Vl) =>
            {
                VisionTower::on_demand_with(dir, device, &vcfg, vision_layout)?
            }
            _ => None,
        };
        let (mut weights, prism, prism_layer_loader) = if is_prism {
            if let Some(source) = stream_source.as_ref() {
                let (checkpoint, layer_loader) =
                    crate::prism_checkpoint::PrismMlxCheckpoint::open_sequential_trunk(
                        source,
                        dir,
                        device,
                        &cfg_value,
                        |name| later.is_some() && is_any_vision_tensor(name),
                    )
                    .map_err(to_core)?;
                (
                    checkpoint.weights,
                    Some(checkpoint.registry),
                    Some(layer_loader),
                )
            } else {
                let checkpoint = if later.is_some() {
                    crate::prism_checkpoint::PrismMlxCheckpoint::open_without(
                        dir,
                        device,
                        &cfg_value,
                        is_any_vision_tensor,
                    )
                } else {
                    crate::prism_checkpoint::PrismMlxCheckpoint::open(dir, device, &cfg_value)
                }
                .map_err(to_core)?;
                (checkpoint.weights, Some(checkpoint.registry), None)
            }
        } else if let Some(source) = packed {
            use core_llm::glimmer::source::Component;
            (
                source
                    .load(device, |c| match c {
                        Component::Fixed => true,
                        Component::Layer(_) => !sequential_layers,
                        Component::Vision => !stage_vision,
                    })
                    .map_err(to_core)?,
                None,
                None,
            )
        } else if let Some(source) = stream_source.as_ref() {
            let build = native_head && qwen4_head == Some(core_llm::NativeMtp::Build);
            let weights = source
                .open_non_layer_excluding(device, |name| {
                    (stage_vision
                        && (is_vision_tensor(name)
                            || (glimmer_config.is_some()
                                && crate::models::glimmer_vision::is_vision(name))))
                        || (is_qwen4 && !build && is_mtp_tensor(name))
                        || (is_qwen4 && core_llm::qwen4::is_table_tensor(name))
                })
                .map_err(to_core)?;
            (weights, None, None)
        } else if let Some(base) = &glimmer_base {
            (
                Weights::from_shards_without(
                    base.shards().map(Path::to_owned).collect(),
                    device,
                    &|name| stage_vision && crate::models::glimmer_vision::is_vision(name),
                )
                .map_err(to_core)?,
                None,
                None,
            )
        } else if loop_model.is_some() {
            (
                Weights::from_shards_without(crate::sensenova_loop::shards(dir), device, &|name| {
                    stage_vision && is_vision_tensor(name)
                })
                .map_err(to_core)?,
                None,
                None,
            )
        } else {
            let build = native_head && qwen4_head == Some(core_llm::NativeMtp::Build);
            let weights = Weights::from_dir_without(dir, device, |name| {
                (stage_vision
                    && (is_vision_tensor(name)
                        || (glimmer_config.is_some()
                            && crate::models::glimmer_vision::is_vision(name))))
                    || (is_qwen4 && !build && is_mtp_tensor(name))
            });
            (weights.map_err(to_core)?, None, None)
        };
        // What the decoder's own load could not attach (E2): a configured native MTP head the
        // snapshot does not carry, or a variant this runtime does not run.
        let mut load_fallbacks = Vec::new();
        let (model, mut descriptor, mtp) = if arch == Architecture::Qwen35 {
            // Qwen3.6 hybrid decoder: its own config, the VLM-nested `model.language_model` prefix, and
            // a top-level untied `lm_head`.
            let qcfg = Qwen35Config::from_json(&cfg_value).map_err(to_core)?;
            let mut descriptor = descriptor_for_qwen35(&qcfg, device);
            if loop_model.is_some() {
                descriptor.family = "sensenova_loop".into();
            }
            if is_prism {
                descriptor.family = "prism_hadamard_qwen35".into();
                descriptor.capabilities.model_sampling_defaults = Some(bonsai_sampling_defaults());
            }
            // An explicit request wins; otherwise a prepared tier's stored-block format (sc-19375).
            // A bare persisted block (a tier prepared before sc-19375, dense-rounded weights) is
            // not honoured here, so such a tier keeps loading dense exactly as it did.
            let format = match (prism.is_some(), requested) {
                _ if modelopt_format.is_some() => modelopt_format.clone(),
                (false, None) => {
                    crate::prepare::persisted_ggml_blocks(&cfg_value).map(ProjectionFormat::from)
                }
                (_, requested) => requested.cloned(),
            };
            let m = if tp2 {
                let source = stream_source.clone().ok_or_else(|| {
                    CoreError::Load("TP=2 load requires streamed weight source".into())
                })?;
                let header_keys = source.header_keys().map_err(to_core)?;
                let prefix = qwen35_dense_prefix(|key| header_keys.contains(key))?;
                Qwen35Model::from_source_tp2(
                    &mut weights,
                    source,
                    prefix,
                    qcfg,
                    format.as_ref(),
                    [devices[0].clone(), devices[1].clone()],
                )
                .map_err(to_core)?
            } else if let Some(registry) = prism.as_ref() {
                if let (Some(source), Some(layer_loader)) =
                    (stream_source.clone(), prism_layer_loader)
                {
                    Qwen35Model::from_prism_sequential(
                        &mut weights,
                        source,
                        "language_model.model",
                        qcfg,
                        registry,
                        layer_loader,
                        crate::device::compute_dtype(device),
                        1,
                    )
                    .map_err(to_core)?
                } else {
                    Qwen35Model::from_prism_weights(
                        &weights,
                        "language_model.model",
                        qcfg,
                        registry,
                        crate::device::compute_dtype(device),
                    )
                    .map_err(to_core)?
                }
            } else if let Some(source) = stream_source.clone() {
                let header_keys = source.header_keys().map_err(to_core)?;
                let prefix = qwen35_dense_prefix(|key| header_keys.contains(key))?;
                let is_modelopt =
                    crate::modelopt::is_modelopt_keys(header_keys.iter().map(String::as_str));
                Qwen35Model::from_source_sequential(
                    &mut weights,
                    source,
                    prefix,
                    qcfg,
                    format.as_ref(),
                    is_modelopt,
                    1,
                )
                .map_err(to_core)?
            } else {
                let prefix = qwen35_dense_prefix(|key| weights.contains(key))?;
                Qwen35Model::from_weights_format_consuming(
                    &mut weights,
                    prefix,
                    qcfg,
                    format.as_ref(),
                )
                .map_err(to_core)?
            };
            if is_prism
                || sequential_layers
                || tp2
                || ((format.is_some() || m.is_quantized())
                    && !(m.config().qwen4.is_some()
                        && requested.is_none()
                        && crate::prepare::persisted_ggml_blocks(&cfg_value).is_some()))
            {
                descriptor.capabilities.supports_lora_adapter = false;
            }
            // The configured native head (E2, the rule MLX loads by): built when complete; a
            // declared head the snapshot does not carry, or a variant this runtime does not
            // run, loads the target plain with the reason named; a partial `mtp.*` set still
            // fails the load (integrity).
            let cfg = m.config();
            let mtp = if cfg.sensenova_loop.is_some() {
                None
            } else {
                let plan = match qwen4_head {
                    Some(plan) => plan,
                    None => core_llm::native_mtp_plan(
                        cfg.mtp_num_hidden_layers,
                        cfg.mtp_use_dedicated_embeddings,
                        weights.keys().any(is_mtp_tensor),
                    )?,
                };
                match plan {
                    core_llm::NativeMtp::Absent => None,
                    core_llm::NativeMtp::Build if !native_head => None,
                    core_llm::NativeMtp::Build => Some(
                        Qwen35Mtp::from_weights_format_consuming(&mut weights, &m, format.as_ref())
                            .map_err(to_core)?,
                    ),
                    core_llm::NativeMtp::Fallback(why) => {
                        load_fallbacks.push(why);
                        None
                    }
                }
            };
            (Decoder::Qwen35(m), descriptor, mtp)
        } else {
            let cfg = ModelConfig::from_dir(dir).map_err(to_core)?;
            let mut descriptor = descriptor_for(&cfg, device);
            if sequential_layers {
                descriptor.capabilities.supports_lora_adapter = false;
            }
            // An explicit request (Q4 / Q8 / NVFP4, sc-24140) wins; otherwise the snapshot's own
            // persisted `quantization` block, as before.
            let format = requested
                .cloned()
                .or_else(|| cfg.quantization.map(ProjectionFormat::from));
            let mut m = if let Some(source) = stream_source.clone() {
                let mut model =
                    CausalLm::from_source_sequential(&weights, source, "", cfg, format.as_ref(), 1)
                        .map_err(to_core)?;
                if let Some(base) = &glimmer_base {
                    model.bind_streamed_seals(base.seals()).map_err(to_core)?;
                }
                model
            } else {
                CausalLm::from_weights_format_consuming(&mut weights, "", cfg, format.as_ref())
                    .map_err(to_core)?
            };
            if let Some(source) = packed {
                m.bind_glimmer(source).map_err(to_core)?;
            }
            (Decoder::Causal(m), descriptor, None)
        };
        if mtp.is_some() {
            // The backend-true depth on both the legacy and the per-proposer field (sc-24438).
            descriptor
                .capabilities
                .advertise_mtp(MTP_MAX_DEPTH, recommended_depths(device).mtp);
        }

        // Qwen-VL vision: load the ViT tower when the checkpoint carries `model.visual.*` (a wrapped
        // VLM) and the config exposes a `vision_config`. Covers Qwen3.6 (`qwen3_5`) and Qwen3-VL
        // (`qwen3_vl`), which share the identical Qwen3-VL ViT tower (Qwen3-VL adds DeepStack taps).
        // Absent → a text-only checkpoint.
        let dense_vision =
            later.is_some() || weights.contains("model.visual.patch_embed.proj.weight");
        let prism_vision = is_prism && weights.contains("vision_tower.patch_embed.proj.weight");
        let vision = if (arch == Architecture::Qwen35 || arch == Architecture::Qwen3Vl)
            && cfg_value.get("vision_config").is_some()
            && (dense_vision || prism_vision)
        {
            let vcfg = Qwen35VisionConfig::from_json(&cfg_value).map_err(to_core)?;
            let tower = if let Some(later) = later {
                Ok(later)
            } else if prism_vision {
                Qwen35VisionModel::from_mlx_weights(&weights, "vision_tower", vcfg.clone())
                    .map(VisionTower::resident)
            } else if loop_model.is_some() {
                Qwen35VisionModel::from_weights_dtype(
                    &weights,
                    "model.visual",
                    vcfg.clone(),
                    crate::device::compute_dtype(device),
                )
                .map(VisionTower::resident)
            } else {
                Qwen35VisionModel::from_weights(&weights, "model.visual", vcfg.clone())
                    .map(VisionTower::resident)
            }
            .map_err(to_core)?;
            // Both real configs carry `image_token_id`; the fallback is the family's canonical id
            // (Qwen3.6 248056, Qwen3-VL 151655) so a hand-rolled config still resolves.
            let image_token_id = cfg_value
                .get("image_token_id")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .unwrap_or(if arch == Architecture::Qwen3Vl {
                    151655
                } else {
                    248056
                });
            // Video tokens (Qwen3-VL): `video_token_id` (`<|video_pad|>`, 151656) plus the
            // vision_start/end framing the Text–Timestamp-Alignment substitution emits per frame. A
            // checkpoint without `video_token_id` in its config does not advertise video.
            let video_token_id = cfg_value
                .get("video_token_id")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32);
            let vision_start_token_id = cfg_value
                .get("vision_start_token_id")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32);
            descriptor.capabilities.supports_vision = true;
            descriptor.capabilities.supports_video = video_token_id.is_some();
            Some(Qwen35Vision {
                tower,
                processor: Qwen35ImageProcessor {
                    patch_size: vcfg.patch_size.max(1) as usize,
                    temporal_patch_size: vcfg.temporal_patch_size.max(1) as usize,
                    merge_size: vcfg.spatial_merge_size.max(1) as usize,
                    ..Default::default()
                },
                image_token_id,
                // Fall back to the canonical Qwen3-VL id when absent so the field is always valid;
                // `supports_video` already gates whether the video path is reachable.
                video_token_id: video_token_id.unwrap_or(151656),
                vision_start_token_id,
                spatial_merge_size: vcfg.spatial_merge_size,
                device: device.clone(),
            })
        } else {
            None
        };

        // Gemma 4 multimodal:
        // - `Gemma4Unified` (12B): loads encoder-free embedders (`Gemma4Mm`); audio tracks the
        //   loaded tensors, while vision remains unvalidated and unadvertised.
        // - `Gemma4` (31B / 26B-A4B): loads `model.vision_tower.*` + `model.embed_vision.*` when
        //   present alongside a `vision_config`, advertising vision, video, and supported soft-token
        //   budgets from the loaded front-end.
        let mut gemma4 = None;
        let mut gemma4_vision = None;
        if arch == Architecture::Gemma4Unified {
            let layout = Gemma4Layout::detect(&weights).map_err(to_core)?;
            let processor = read_json(dir, "processor_config.json");
            let mm_cfg =
                Gemma4MmConfig::from_json(&cfg_value, processor.as_ref()).map_err(to_core)?;
            let dtype = model_dtype(&model);
            let mm = Gemma4Mm::from_weights(&weights, layout, mm_cfg, dtype).map_err(to_core)?;
            // Audio tracks the loaded tensors; vision does not — see `gemma4_vision_is_validated`.
            descriptor.capabilities.supports_vision =
                mm.vision.is_some() && gemma4_vision_is_validated();
            descriptor.capabilities.supports_audio = mm.audio.is_some();
            if let Decoder::Causal(m) = &model {
                descriptor::sync_gemma4_vision_budgets(&mut descriptor, m.config());
            }
            gemma4 = mm.audio.is_some().then(|| Gemma4Runtime {
                mm,
                dtype,
                device: device.clone(),
            });
        } else if arch == Architecture::Gemma4 {
            let has_vision_weights = weights
                .contains("model.vision_tower.patch_embedder.input_proj.weight")
                && weights.contains("model.embed_vision.embedding_projection.weight");
            if has_vision_weights {
                if let Decoder::Causal(m) = &model {
                    if let Some(vcfg) = m.config().gemma4_vision().cloned() {
                        let g4_desc = core_llm::gemma4::Gemma4Descriptor::from_json(&cfg_value)
                            .map_err(|e| CoreError::Load(e.to_string()))?;
                        if let Some(desc) = g4_desc.filter(|d| d.tokens.image_token_id.is_some()) {
                            let processor = read_json(dir, "processor_config.json");
                            let default_image_budget = processor
                                .as_ref()
                                .and_then(|p| p.pointer("/image_processor/max_soft_tokens"))
                                .and_then(serde_json::Value::as_u64)
                                .map(|n| n as usize);
                            let default_video_budget = processor
                                .as_ref()
                                .and_then(|p| p.pointer("/video_processor/max_soft_tokens"))
                                .and_then(serde_json::Value::as_u64)
                                .map(|n| n as usize);
                            let dtype = model_dtype(&model);
                            let vis = Gemma4VisionModel::from_weights(
                                &weights,
                                vcfg,
                                desc.tokens,
                                default_image_budget,
                                default_video_budget,
                                dtype,
                            )
                            .map_err(to_core)?;
                            descriptor.capabilities.supports_vision = true;
                            descriptor.capabilities.supports_video =
                                vis.tokens().video_token_id.is_some();
                            descriptor::sync_gemma4_vision_budgets(&mut descriptor, m.config());
                            gemma4_vision = Some(vis);
                        }
                    }
                }
            } else {
                descriptor.capabilities.supports_vision = false;
                descriptor.capabilities.supports_video = false;
                if let Decoder::Causal(m) = &model {
                    descriptor::sync_gemma4_vision_budgets(&mut descriptor, m.config());
                }
            }
        }

        let glimmer_vision = glimmer_config
            .zip(glimmer_base)
            .map(|(cfg, base)| {
                vision_tower::GlimmerTower::glimmer(
                    dir,
                    device,
                    cfg,
                    base,
                    packed,
                    (!stage_vision).then_some(&weights),
                )
            })
            .transpose()?;
        let qwen4 = model.qwen4();
        let tokenizer = load_provider_tokenizer(dir, arch, qwen4)?;
        if let Some(tower) = &glimmer_vision {
            tower.ensure_unchanged()?;
        }
        let mut vision = vision;
        if let Some(ref mut vis) = vision {
            if vis.vision_start_token_id.is_none() {
                vis.vision_start_token_id = resolve_vision_start_token_id(None, &tokenizer);
            }
        }
        let stop_tokens = if arch == Architecture::Glimmer {
            Vec::new()
        } else {
            eos_token_ids(dir)
        };
        let resolved_template = resolve_chat_template(dir, arch, qwen4);
        descriptor.capabilities.supports_thinking = resolved_template.supports_thinking;
        descriptor.capabilities.supports_reasoning_effort =
            resolved_template.supports_reasoning_effort;
        if resolved_template.supports_reasoning_effort && arch == Architecture::Qwen35 {
            descriptor.capabilities.reasoning_efforts = if is_prism {
                vec![ReasoningEffort::XHigh, ReasoningEffort::Medium]
            } else {
                vec![
                    ReasoningEffort::XHigh,
                    match qwen4 {
                        Some(_) => ReasoningEffort::High,
                        None => ReasoningEffort::Medium,
                    },
                    ReasoningEffort::Low,
                ]
            };
        }
        descriptor.capabilities.supports_preserve_thinking =
            resolved_template.supports_preserve_thinking;
        descriptor.capabilities.supports_tools = resolved_template.supports_tools;
        // sc-24140: the llama family reports its census too (bits/param by projection kind). The
        // target's own census is recorded first, so its resident tier is the target's (SW-7200).
        let mut load_record = LoadRecord::of_target(Some(match &model {
            Decoder::Qwen35(m) => m.weight_census(),
            Decoder::Causal(m) => m.weight_census(),
        }));
        match &model {
            Decoder::Qwen35(m) => {
                load_record.target_quantization = Some(m.resident_quantization());
            }
            Decoder::Causal(m) => {
                load_record.target_quantization = Some(m.resident_quantization());
            }
        }
        if let (Decoder::Qwen35(_), Some(mtp)) = (&model, &mtp) {
            load_record.record_predictor(&mtp.weight_census());
        }
        if let Some(census) = &mut load_record.census {
            census.projections.replace_native(weights.native_census());
        }
        load_record.fallbacks = load_fallbacks;
        descriptor.capabilities.tree_verify = model.tree_verify_capabilities();
        Ok(Self {
            descriptor,
            architecture: arch,
            model,
            mtp,
            tokenizer,
            template: resolved_template.template,
            tool_call_format: resolved_template.tool_call_format,
            thinking_markers: resolved_template.thinking_markers,
            stop_tokens,
            constraint_table: OnceCell::new(),
            last_decode: Mutex::new(None),
            decode_path: DecodePath::StepModel,
            prefix: Mutex::new(PrefixCache::with_budget(
                core_llm::requested_prefix_cache_bytes(crate::device::decode_backend(device), None),
            )),
            speculative_default: crate::device::decode_defaults(device).speculative,
            prefix_checkpoints_default: crate::device::decode_defaults(device).prefix_checkpoints,
            draft: None,
            gemma4_assistant: None,
            block_draft: None,
            draft_report: None,
            block_draft_report: None,
            kv_family: kv_family_of(arch, &cfg_value),
            adapter_identity: None,
            observed_policy: None,
            offload_policy,
            vision,
            gemma4,
            gemma4_vision,
            glimmer_vision,
            load_record,
        })
    }

    /// Load a single `*.gguf` checkpoint directly into the decoder. The tokenizer prefers a sibling
    /// `tokenizer.json`, falling back to a reconstruction from the GGUF's embedded tokenizer
    /// metadata; the chat template prefers a sibling `tokenizer_config.json`, then the GGUF's own
    /// `chat_template`, then the typed Llama-3 default.
    fn load_gguf(
        path: &Path,
        projector_path: Option<&Path>,
        device: &Device,
        requested: Option<QuantSpec>,
    ) -> CoreResult<Self> {
        if crate::prism_checkpoint::PrismGgufCheckpoint::is_prism(path).map_err(to_core)? {
            if requested.is_some() {
                return Err(CoreError::Load(
                    "Prism/Bonsai GGUF is already packed; Q4/Q8 repacking would expand the model"
                        .into(),
                ));
            }
            let ck = crate::prism_checkpoint::PrismGgufCheckpoint::open(path, device)
                .map_err(to_core)?;
            let qcfg = Qwen35Config::from_json(&ck.config_json).map_err(to_core)?;
            let language_hidden_size = qcfg.hidden_size as usize;
            let mut descriptor = descriptor_for_qwen35(&qcfg, device);
            descriptor.capabilities.supports_lora_adapter = false;
            descriptor.capabilities.model_sampling_defaults = Some(bonsai_sampling_defaults());
            let model = Qwen35Model::from_prism_weights(
                &ck.weights,
                "language_model.model",
                qcfg,
                &ck.registry,
                crate::device::compute_dtype(device),
            )
            .map_err(to_core)?;
            let dir = path.parent().unwrap_or_else(|| Path::new("."));
            let sibling_tokenizer = dir.join("tokenizer.json");
            let tokenizer = if sibling_tokenizer.is_file() {
                Tokenizer::from_file(sibling_tokenizer)?
            } else {
                ck.tokenizer().map_err(to_core)?
            };
            let resolved_template = if let Ok(t) =
                JinjaChatTemplate::from_tokenizer_config_file(dir.join("tokenizer_config.json"))
            {
                ResolvedChatTemplate::from_jinja(t)
            } else if let Some(src) = ck.chat_template.as_ref() {
                ResolvedChatTemplate::from_jinja(JinjaChatTemplate::with_tokens(
                    src.clone(),
                    ck.bos_token.clone().unwrap_or_default(),
                    ck.eos_token.clone().unwrap_or_default(),
                ))
            } else {
                ResolvedChatTemplate::llama3_default()
            };
            descriptor.capabilities.supports_thinking = resolved_template.supports_thinking;
            descriptor.capabilities.supports_reasoning_effort =
                resolved_template.supports_reasoning_effort;
            if resolved_template.supports_reasoning_effort {
                descriptor.capabilities.reasoning_efforts =
                    vec![ReasoningEffort::XHigh, ReasoningEffort::Medium];
            }
            descriptor.capabilities.supports_preserve_thinking =
                resolved_template.supports_preserve_thinking;
            descriptor.capabilities.supports_tools = resolved_template.supports_tools;
            let vision = if let Some(projector_path) = projector_path {
                let loaded = crate::prism_vision_gguf::PrismVisionGguf::open(
                    projector_path,
                    device,
                    language_hidden_size,
                )
                .map_err(to_core)?;
                let one_token = |text: &str| -> CoreResult<i32> {
                    let ids = tokenizer.encode(text, false)?;
                    if ids.len() != 1 {
                        return Err(CoreError::Load(format!(
                            "Bonsai GGUF tokenizer must encode {text:?} as one special token, got {ids:?}"
                        )));
                    }
                    i32::try_from(ids[0]).map_err(|_| {
                        CoreError::Load(format!("Bonsai GGUF token id for {text:?} overflows i32"))
                    })
                };
                let image_token_id = one_token("<|image_pad|>")?;
                let video_token_id = one_token("<|video_pad|>")?;
                let vision_start_token_id = resolve_vision_start_token_id(None, &tokenizer);
                descriptor.capabilities.supports_vision = true;
                descriptor.capabilities.supports_video = true;
                Some(Qwen35Vision {
                    tower: VisionTower::resident(loaded.model),
                    processor: Qwen35ImageProcessor::default(),
                    image_token_id,
                    video_token_id,
                    vision_start_token_id,
                    spatial_merge_size: loaded.config.spatial_merge_size,
                    device: device.clone(),
                })
            } else {
                None
            };
            descriptor.capabilities.tree_verify = Some(TREE_VERIFY_CAPABILITIES);
            return Ok(Self {
                descriptor,
                architecture: Architecture::Qwen35,
                model: Decoder::Qwen35(model),
                mtp: None,
                tokenizer,
                template: resolved_template.template,
                tool_call_format: resolved_template.tool_call_format,
                thinking_markers: resolved_template.thinking_markers,
                stop_tokens: ck.stop_tokens,
                last_decode: Mutex::new(None),
                decode_path: DecodePath::StepModel,
                prefix: Mutex::new(PrefixCache::with_budget(
                    core_llm::requested_prefix_cache_bytes(
                        crate::device::decode_backend(device),
                        None,
                    ),
                )),
                speculative_default: crate::device::decode_defaults(device).speculative,
                prefix_checkpoints_default: crate::device::decode_defaults(device)
                    .prefix_checkpoints,
                draft: None,
                gemma4_assistant: None,
                block_draft: None,
                draft_report: None,
                block_draft_report: None,
                // The Prism/Bonsai hybrid has no table family.
                kv_family: None,
                adapter_identity: None,
                observed_policy: None,
                offload_policy: core_llm::OffloadPolicy::Resident,
                constraint_table: OnceCell::new(),
                vision,
                gemma4: None,
                gemma4_vision: None,
                glimmer_vision: None,
                load_record: LoadRecord::default(),
            });
        }
        if projector_path.is_some() {
            return Err(CoreError::Load(
                "external qwen3vl_merger projectors are supported only for Prism/Bonsai GGUF language checkpoints".into(),
            ));
        }
        let ck = GgufCheckpoint::open(path, device).map_err(to_core)?;
        let mut descriptor = descriptor_for(&ck.config, device);
        let quant = requested.or(ck.config.quantization);
        // GGUF is the dense Llama-family path only (no hybrid Qwen3.6 GGUF remap).
        let causal = CausalLm::from_weights_with(&ck.weights, "", ck.config.clone(), quant)
            .map_err(to_core)?;
        // sc-24140: the llama family reports its census on every load path.
        let census = Some(causal.weight_census());
        let model = Decoder::Causal(causal);

        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let sibling_tokenizer = dir.join("tokenizer.json");
        let tokenizer = if sibling_tokenizer.is_file() {
            Tokenizer::from_file(sibling_tokenizer)?
        } else {
            ck.tokenizer_from_metadata().map_err(to_core)?
        };

        let stop_tokens = if ck.stop_tokens.is_empty() {
            eos_token_ids(dir)
        } else {
            ck.stop_tokens.clone()
        };

        let gguf_arch = ck.config.architecture;
        let resolved_template = gguf_chat_template(dir, &ck);
        descriptor.capabilities.supports_thinking = resolved_template.supports_thinking;
        descriptor.capabilities.supports_reasoning_effort =
            resolved_template.supports_reasoning_effort;
        descriptor.capabilities.supports_preserve_thinking =
            resolved_template.supports_preserve_thinking;
        descriptor.capabilities.supports_tools = resolved_template.supports_tools;
        descriptor.capabilities.tree_verify = model.tree_verify_capabilities();
        Ok(Self {
            descriptor,
            architecture: gguf_arch,
            model,
            mtp: None,
            tokenizer,
            template: resolved_template.template,
            tool_call_format: resolved_template.tool_call_format,
            thinking_markers: resolved_template.thinking_markers,
            stop_tokens,
            last_decode: Mutex::new(None),
            decode_path: DecodePath::StepModel,
            prefix: Mutex::new(PrefixCache::with_budget(
                core_llm::requested_prefix_cache_bytes(crate::device::decode_backend(device), None),
            )),
            speculative_default: crate::device::decode_defaults(device).speculative,
            prefix_checkpoints_default: crate::device::decode_defaults(device).prefix_checkpoints,
            draft: None,
            gemma4_assistant: None,
            block_draft: None,
            draft_report: None,
            block_draft_report: None,
            // No table family: the HF identity is reconstructed from `general.architecture`, and
            // llama.cpp labels Mistral and other llama-shaped fine-tunes `"llama"` too, so a GGUF
            // cannot be told to be the Llama family the evidence measured (as `from_parts`).
            kv_family: None,
            adapter_identity: None,
            observed_policy: None,
            offload_policy: core_llm::OffloadPolicy::Resident,
            constraint_table: OnceCell::new(),
            vision: None, // GGUF is the dense Llama-family path only — no Qwen3.6 VLM.
            // Likewise no Gemma 4 front-ends: the GGUF path reconstructs a dense text decoder,
            // and llama.cpp GGUFs carry no vision embedder / audio projector tensors.
            gemma4: None,
            gemma4_vision: None,
            glimmer_vision: None,
            load_record: LoadRecord::of_target(census),
        })
    }

    /// Whether the loaded model's projections are quantized.
    pub fn is_quantized(&self) -> bool {
        self.model.is_quantized()
    }

    /// The loaded Llama-family decoder, or `None` for the Qwen3.6 hybrid. An engine that runs its
    /// own decode loop over raw logits (YuE's CFG / allow-range / teacher-forced loops, epic
    /// sc-19373) loads through [`LlamaProvider::load`] — the same `LoadSpec`, admission and
    /// persisted-`quantization` handling as every other caller — and drives this directly.
    pub fn causal_lm(&self) -> Option<&CausalLm> {
        match &self.model {
            Decoder::Causal(m) => Some(m),
            Decoder::Qwen35(_) => None,
        }
    }

    /// [`LlamaProvider::causal_lm`] by value: consume the provider and keep only its Llama-family
    /// decoder (`None` for the Qwen3.6 hybrid). For an engine that must own the decoder in a
    /// `Send` type — the provider itself is not `Send` (its chat template is a non-`Send` trait
    /// object) — after loading through the same [`LlamaProvider::load`] path. The tokenizer, chat
    /// template and decode records are dropped; the decoder's weights are moved, not copied.
    pub fn into_causal_lm(self) -> Option<CausalLm> {
        match self.model {
            Decoder::Causal(m) => Some(m),
            Decoder::Qwen35(_) => None,
        }
    }

    /// With the CUDA-graph switch the load settled on (`cuda_graphs`), name why the graph runner
    /// can never capture on this load in its fallbacks — the load `device`'s or the build's
    /// refusal first (`cuda_graphs: not_cuda: …`, `cuda_feature_off`, `flash_attn_stream`,
    /// `legacy_stream`, `no_async_alloc`), else the decoder's own
    /// [`graph_support`](crate::decode::StepModel::graph_support) refusal (`cuda_graphs:
    /// <reason>`) — so a product knows at load, not after the first generation (sc-24441, E3).
    /// Each request still reports its eager steps and their reason. Nothing is named with the
    /// switch off or for a capturable device and decoder.
    fn note_graph_refusal(&mut self, cuda_graphs: bool, device: &Device) {
        if !cuda_graphs {
            return;
        }
        // The device and build first — a CPU / Metal device, a build without CUDA, a legacy or
        // allocator-less stream refuse every capture whatever the decoder declares — in the
        // words `backend_capabilities` uses; then the decoder's own declaration.
        self.load_record.fallbacks.extend(graph_load_refusal(
            crate::backend::cuda_graphs_device_refusal(device),
            self.model.graph_support(),
        ));
    }

    /// The load telemetry: the requested weight format and the resident weight census by
    /// projection kind (sc-24135).
    pub fn load_record(&self) -> LoadRecord {
        self.load_record.clone()
    }

    /// Provider-observed [`PolicyIdentity`](core_llm::PolicyIdentity) combining snapshot base
    /// identity, currently active adapter digest (if any), and active tokenizer/chat-template
    /// digests (`SW-7298`).
    pub fn observed_policy_identity(
        &self,
        policy_version: Option<&str>,
        template_override: Option<&core_llm::TemplateIdentity>,
    ) -> Option<core_llm::PolicyIdentity> {
        self.policy_identity_for_chat(None, policy_version, template_override)
    }

    fn policy_identity_for_chat(
        &self,
        chat: Option<&core_llm::glimmer::Chat>,
        policy_version: Option<&str>,
        template_override: Option<&core_llm::TemplateIdentity>,
    ) -> Option<core_llm::PolicyIdentity> {
        // Glimmer includes the UTC date in the rendered prompt. Bind the
        // exact chat used to encode this request even across UTC midnight.
        let observed;
        let base = if let Some(tower) = &self.glimmer_vision {
            observed = match (chat, template_override) {
                (Some(chat), _) => {
                    core_llm::observe_glimmer_policy_base_for_chat(tower.base(), chat)
                }
                (None, Some(template)) => {
                    let replay =
                        core_llm::glimmer::Chat::with_date(template.glimmer_date().ok()?).ok()?;
                    core_llm::observe_glimmer_policy_base_for_chat(tower.base(), &replay)
                }
                (None, None) => core_llm::observe_glimmer_policy_base(tower.base()),
            }?;
            &observed
        } else {
            self.observed_policy.as_ref()?
        };
        base.to_policy_identity(
            policy_version,
            self.adapter_identity
                .as_ref()
                .map(|a| a.adapter_digest.as_str()),
            template_override,
        )
    }

    /// The loaded decoder's compressed-KV table family (sc-20683); `None` for a model the
    /// qualification table did not measure.
    pub fn kv_model_family(&self) -> Option<core_llm::KvModelFamily> {
        self.kv_family
    }

    /// Test seam (sc-20688 review): plan this provider's KV cache as `family`, as if its loaded
    /// checkpoint were that family's measured architecture, so the shared policy can be exercised
    /// on synthetic weights. Production loads name a family only for a measured architecture.
    /// Compiled only with the `test-kv-arm` feature, which this crate's own integration tests
    /// enable; a product build cannot arm a family.
    #[cfg(any(test, feature = "test-kv-arm"))]
    #[doc(hidden)]
    pub fn arm_kv_model_family_for_tests(&mut self, family: Option<core_llm::KvModelFamily>) {
        self.kv_family = family;
    }

    /// The KV cache a generation of `context_tokens` prefilled tokens and up to `max_new_tokens`
    /// more, in a `batch`-sequence decode, runs on (sc-20683) — what [`TextLlm::generate`] reports
    /// on [`TextLlmOutput::kv_cache`]. The same shared policy decision as the MLX backend
    /// ([`core_llm::plan_kv_cache`]: policy, batch, family, prompt minimum, final-context maximum,
    /// request shape, the shared geometry stage), always dense: Candle has no fused
    /// compressed-domain reader on any device, so a request MLX would run compressed reports
    /// [`core_llm::KvCacheFallbackReason::ReaderUnavailable`], and a decoder outside the fused
    /// reader's geometry reports [`core_llm::KvCacheFallbackReason::UnsupportedGeometry`] on both
    /// backends.
    pub fn kv_cache_plan(
        &self,
        policy: core_llm::KvCompressionPolicy,
        context_tokens: u64,
        max_new_tokens: u32,
        batch: u64,
        multimodal: bool,
    ) -> core_llm::KvCacheReport {
        let unsupported_request = if multimodal {
            Some("multimodal prefill splices embeddings outside the compressed cache".to_string())
        } else if matches!(self.model, Decoder::Qwen35(_)) {
            Some("the hybrid recurrent decoder has no compressed cache".to_string())
        } else {
            None
        };
        core_llm::plan_kv_cache_without_reader(
            core_llm::KvCacheRequest {
                policy,
                family: self.kv_family,
                context_tokens,
                max_new_tokens: u64::from(max_new_tokens),
                batch,
                unsupported_request,
                // The hybrid decoder is refused by the request-shape stage before geometry.
                geometry: match &self.model {
                    Decoder::Causal(model) => kv_attention_geometry(model.config()),
                    _ => core_llm::KvAttentionGeometry::default(),
                },
            },
            "the Candle backend",
        )
    }

    /// Assemble a provider from already-loaded parts with a default Llama-3 template (used by tests
    /// and converters that don't have a `tokenizer_config.json`).
    pub fn from_parts(model: CausalLm, tokenizer: Tokenizer, stop_tokens: Vec<i32>) -> Self {
        let backend = crate::device::decode_backend(model.device());
        let architecture = model.config().architecture;
        let model = Decoder::Causal(model);
        let mut descriptor = provider_descriptor_on(backend);
        descriptor.capabilities.tree_verify = model.tree_verify_capabilities();
        Self {
            // No config identity, so no table family: a Llama decoder assembled from parts cannot
            // be told from a Mistral or dense Qwen2 one (as MLX's `from_parts`).
            kv_family: None,
            adapter_identity: None,
            observed_policy: None,
            offload_policy: core_llm::OffloadPolicy::Resident,
            descriptor,
            architecture,
            model,
            mtp: None,
            tokenizer,
            template: Box::new(Llama3Template),
            tool_call_format: None,
            thinking_markers: DEFAULT_THINKING_MARKERS,
            stop_tokens,
            last_decode: Mutex::new(None),
            decode_path: DecodePath::StepModel,
            prefix: Mutex::new(PrefixCache::with_budget(
                core_llm::requested_prefix_cache_bytes(backend, None),
            )),
            speculative_default: backend.defaults().speculative,
            prefix_checkpoints_default: backend.defaults().prefix_checkpoints,
            draft: None,
            gemma4_assistant: None,
            block_draft: None,
            draft_report: None,
            block_draft_report: None,
            constraint_table: OnceCell::new(),
            vision: None,
            gemma4: None,
            gemma4_vision: None,
            glimmer_vision: None,
            load_record: LoadRecord::default(),
        }
    }

    /// Build the multimodal prefill: encode each visual (image or video) in **document order**
    /// (preprocess → ViT → merged rows), expand the rendered `image_pad` / `video_pad` placeholders to
    /// the per-visual / per-frame token counts, splice the features into the token embeds, and compute
    /// the interleaved M-RoPE 3-D positions over the image **and** video grids. `prompt_ids` is the
    /// tokenized prompt (one `image_token_id` per image; one `video_token_id` per frame from the
    /// Text–Timestamp-Alignment placeholders). `messages` is the *original* (un-substituted)
    /// conversation, walked to recover the visual order.
    /// Build Gemma 4's multimodal prefill: encode every image and audio clip in **document order**,
    /// expand the rendered `<|image|>` / `<|audio|>` markers into their framed soft-token spans, and
    /// splice the feature rows onto the matching placeholder positions.
    ///
    /// Simpler than the Qwen-VL path in every dimension that matters here: no ViT, no M-RoPE, no
    /// DeepStack. The spans are ordinary positions in a causal 1-D sequence, so the continuation
    /// needs no position shift.
    fn prepare_gemma4(
        &self,
        prompt_ids: &[i32],
        messages: &[Message],
    ) -> CoreResult<Gemma4Prefill> {
        let rt = self.gemma4.as_ref().ok_or_else(|| {
            CoreError::Load("gemma 4: provider has no multimodal front-end".into())
        })?;
        let cfg = &rt.mm.cfg;

        // Images: one feature block and one soft-token count per image, in document order.
        let images = collect_images(messages);
        let mut image_feats: Vec<Tensor> = Vec::with_capacity(images.len());
        let mut image_counts: Vec<usize> = Vec::with_capacity(images.len());
        if !images.is_empty() {
            let tower = rt.mm.vision.as_ref().ok_or_else(|| {
                CoreError::Unsupported(
                    "[candle-llama] Gemma 4: this checkpoint ships no vision embedder, so it \
                     cannot be conditioned on an image"
                        .to_string(),
                )
            })?;
            let vcfg = tower.config().clone();
            for img in &images {
                let (gh, gw) = gemma4_mm::soft_token_grid(
                    img.width as usize,
                    img.height as usize,
                    vcfg.max_soft_tokens,
                );
                let (tw, th) = (gw * vcfg.patch_pixels, gh * vcfg.patch_pixels);
                // Resize to an exact patch multiple through the PIL-matching bicubic path, then
                // patchify. `resample: 3` in the shipped processor config is PIL BICUBIC.
                // NOTE the argument order: `resize_bicubic_u8` takes HEIGHT before WIDTH, and
                // returns f32 samples still on the 0..255 scale (the rescale to 0..1 happens in
                // `patchify`). Passing width first would transpose every non-square image.
                let resized = crate::image::resize_bicubic_u8(
                    &img.pixels,
                    img.height as usize,
                    img.width as usize,
                    th,
                    tw,
                )
                .map_err(|e| to_core(e.into()))?;
                let flat =
                    gemma4_mm::patchify(&resized, tw, th, vcfg.patch_pixels).map_err(to_core)?;
                let patches =
                    gemma4_mm::patch_tensor(&flat, vcfg.patch_elems(), &rt.device, rt.dtype)
                        .map_err(to_core)?;
                let feats = tower.forward(&patches, (gh, gw)).map_err(to_core)?;
                image_counts.push(gh * gw);
                image_feats.push(feats);
            }
        }

        // Audio: one feature block and one soft-token count per clip, in document order.
        let clips = collect_audio(messages);
        let mut audio_feats: Vec<Tensor> = Vec::with_capacity(clips.len());
        let mut audio_counts: Vec<usize> = Vec::with_capacity(clips.len());
        if !clips.is_empty() {
            let proj = rt.mm.audio.as_ref().ok_or_else(|| {
                CoreError::Unsupported(
                    "[candle-llama] Gemma 4: this checkpoint ships no audio projector, so it \
                     cannot be conditioned on audio"
                        .to_string(),
                )
            })?;
            let acfg = proj.config().clone();
            for clip in &clips {
                // The projector's framing is defined in samples at a fixed rate; resampling behind
                // the caller's back would silently change what the model hears.
                if clip.sample_rate != acfg.sample_rate {
                    return Err(CoreError::InvalidRequest(format!(
                        "[candle-llama] Gemma 4 audio expects {} Hz mono PCM, got {} Hz; resample \
                         before sending",
                        acfg.sample_rate, clip.sample_rate
                    )));
                }
                let framed = gemma4_mm::audio_frames(
                    &clip.samples,
                    acfg.samples_per_token,
                    acfg.max_soft_tokens,
                )
                .map_err(to_core)?;
                let frames =
                    gemma4_mm::frame_tensor(&framed, acfg.samples_per_token, &rt.device, rt.dtype)
                        .map_err(to_core)?;
                let feats = proj.forward(&frames).map_err(to_core)?;
                audio_counts.push(framed.len() / acfg.samples_per_token);
                audio_feats.push(feats);
            }
        }

        // Expand each marker into `begin` + count soft tokens + `end`. Images first, then audio;
        // each pass touches only its own marker id, so interleaved order is preserved.
        let expanded = gemma4_mm::expand_framed_placeholders(
            prompt_ids,
            cfg.image_token_id,
            cfg.boi_token_id,
            cfg.eoi_token_id,
            &image_counts,
        )
        .map_err(to_core)?;
        let expanded = gemma4_mm::expand_framed_placeholders(
            &expanded,
            cfg.audio_token_id,
            cfg.boa_token_id,
            cfg.eoa_token_id,
            &audio_counts,
        )
        .map_err(to_core)?;

        // Splice. Each modality is placed on its own token id, so the two calls cannot collide.
        let model = match &self.model {
            Decoder::Causal(m) => m,
            Decoder::Qwen35(_) => {
                return Err(CoreError::Load(
                    "gemma 4: the multimodal path requires the generic causal decoder".into(),
                ))
            }
        };
        let mut embeds = model
            .embed_input_ids(&input_ids(&expanded, &rt.device).map_err(to_core)?)
            .map_err(to_core)?;
        if !image_feats.is_empty() {
            let all = gemma4_mm::concat_features(&image_feats).map_err(to_core)?;
            embeds = model
                .splice_vision_features(&embeds, &expanded, &all, &[cfg.image_token_id])
                .map_err(to_core)?;
        }
        if !audio_feats.is_empty() {
            let all = gemma4_mm::concat_features(&audio_feats).map_err(to_core)?;
            embeds = model
                .splice_vision_features(&embeds, &expanded, &all, &[cfg.audio_token_id])
                .map_err(to_core)?;
        }

        Ok(Gemma4Prefill {
            expanded_ids: expanded,
            embeds,
            block_ids: Vec::new(),
        })
    }

    /// Pure integer geometry pre-flight estimate for `Architecture::Gemma4` vision/video requests
    /// (total expanded visual+framing token delta and transient vision encoder workspace bytes).
    fn estimate_gemma4_31b_media_geometry(
        &self,
        prompt_ids: &[i32],
        messages: &[Message],
        budget: Option<core_llm::gemma4::ImageSoftTokenBudget>,
    ) -> CoreResult<(usize, u64)> {
        let vis = self
            .gemma4_vision
            .as_ref()
            .ok_or_else(|| CoreError::Load("gemma 4: provider has no vision tower".into()))?;
        let vcfg = vis.config();
        let tokens = vis.tokens();
        let img_id = tokens
            .image_token_id
            .ok_or_else(|| CoreError::Load("gemma 4: missing image_token_id in config".into()))?;
        if let Some(b) = budget {
            gemma4_vision::validate_soft_token_budget(b.as_usize() as u32, vcfg)
                .map_err(to_core)?;
        }
        let img_budget = budget
            .map(core_llm::gemma4::ImageSoftTokenBudget::as_usize)
            .unwrap_or_else(|| vis.default_image_budget());
        let vid_budget = vis.default_video_budget();
        let framing_extra =
            usize::from(tokens.boi_token_id.is_some()) + usize::from(tokens.eoi_token_id.is_some());

        let mut expanded_total = prompt_ids.len();
        let mut vision_workspace = 0u64;
        let video_patch_budget = vid_budget * vcfg.pooling_kernel_size * vcfg.pooling_kernel_size;
        for m in messages {
            for c in &m.content {
                match c {
                    Content::Image(img) => {
                        let (th, tw) = gemma4_vision::aspect_preserving_resize_dims(
                            img.height as usize,
                            img.width as usize,
                            vcfg.patch_size,
                            img_budget * vcfg.pooling_kernel_size * vcfg.pooling_kernel_size,
                            vcfg.pooling_kernel_size,
                        )
                        .map_err(to_core)?;
                        let patches = (th / vcfg.patch_size) * (tw / vcfg.patch_size);
                        vision_workspace =
                            vision_workspace.max(vis.workspace_bytes_for_patches(patches));
                        let soft = patches / (vcfg.pooling_kernel_size * vcfg.pooling_kernel_size);
                        // 1 `<|image|>` token -> BOI + `soft` + EOI.
                        expanded_total = expanded_total
                            .saturating_sub(1)
                            .saturating_add(framing_extra + soft);
                    }
                    Content::Video(vid) => {
                        vid.validate().map_err(CoreError::InvalidRequest)?;
                        expanded_total = expanded_total.saturating_sub(1);
                        let mut patch_counts = Vec::with_capacity(vid.frames.len());
                        for (k, fr) in vid.frames.iter().enumerate() {
                            let (th, tw) = gemma4_vision::aspect_preserving_resize_dims(
                                fr.height as usize,
                                fr.width as usize,
                                vcfg.patch_size,
                                video_patch_budget,
                                vcfg.pooling_kernel_size,
                            )
                            .map_err(to_core)?;
                            let patches = (th / vcfg.patch_size) * (tw / vcfg.patch_size);
                            patch_counts.push(patches);
                            let soft =
                                patches / (vcfg.pooling_kernel_size * vcfg.pooling_kernel_size);
                            let secs = vid
                                .timestamps
                                .get(k)
                                .copied()
                                .unwrap_or(k as f32)
                                .max(0.0)
                                .floor() as u64;
                            let ts = format!(
                                "{}{:02}:{:02} ",
                                if k > 0 { " " } else { "" },
                                secs / 60,
                                secs % 60
                            );
                            let ts_len = self.tokenizer.encode(&ts, false)?.len();
                            expanded_total =
                                expanded_total.saturating_add(ts_len + framing_extra + soft);
                        }
                        vision_workspace =
                            vision_workspace.max(gemma4_vision::video_batch_workspace_bytes(
                                vcfg,
                                &patch_counts,
                                video_patch_budget,
                            ));
                    }
                    Content::Text(_) | Content::Audio(_) => {}
                }
            }
        }
        // Keep `img_id` referenced to validate token id presence on every vision-bearing path.
        let _ = img_id;
        Ok((expanded_total, vision_workspace))
    }

    /// Build Gemma 4 31B / 26B-A4B multimodal prefill (`gemma4_vision` + bidirectional vision spans):
    /// encode images/video frames, expand `<|image|>` / `<|video|>` tokens in document order,
    /// splice projected features into decoder embeddings, and compute contiguous `block_ids` per
    /// image and video frame.
    fn prepare_gemma4_31b(
        &self,
        prompt_ids: &[i32],
        messages: &[Message],
        budget: Option<core_llm::gemma4::ImageSoftTokenBudget>,
    ) -> CoreResult<Gemma4Prefill> {
        let vis = self
            .gemma4_vision
            .as_ref()
            .ok_or_else(|| CoreError::Load("gemma 4: provider has no vision tower".into()))?;
        let model = match &self.model {
            Decoder::Causal(m) => m,
            Decoder::Qwen35(_) => {
                return Err(CoreError::Load(
                    "gemma 4: vision prefill requires the generic causal decoder".into(),
                ))
            }
        };
        let tokens = vis.tokens();
        let img_id = tokens
            .image_token_id
            .ok_or_else(|| CoreError::Load("gemma 4: missing image_token_id in config".into()))?;
        let vid_id = tokens.video_token_id;
        if let Some(b) = budget {
            gemma4_vision::validate_soft_token_budget(b.as_usize() as u32, vis.config())
                .map_err(to_core)?;
        }

        let mut image_feats: Vec<Tensor> = Vec::new();
        let mut image_counts: Vec<usize> = Vec::new();
        let mut video_feats: Vec<Tensor> = Vec::new();
        let mut video_frame_tokens: Vec<Vec<(Vec<i32>, usize)>> = Vec::new();

        for m in messages {
            for c in &m.content {
                match c {
                    Content::Image(img) => {
                        let (proj, count) = vis.encode_image(img, budget).map_err(to_core)?;
                        image_counts.push(count);
                        image_feats.push(proj);
                    }
                    Content::Video(vid) => {
                        let vid_tok = vid_id.ok_or_else(|| {
                            CoreError::Unsupported(
                                "gemma 4: checkpoint lacks video_token_id".into(),
                            )
                        })?;
                        let _ = vid_tok;
                        let (proj, frame_counts) =
                            vis.encode_frames(&vid.frames, None).map_err(to_core)?;
                        let mut per_frame = Vec::with_capacity(frame_counts.len());
                        for (k, count) in frame_counts.into_iter().enumerate() {
                            let secs = vid
                                .timestamps
                                .get(k)
                                .copied()
                                .unwrap_or(k as f32)
                                .max(0.0)
                                .floor() as u64;
                            let ts = format!(
                                "{}{:02}:{:02} ",
                                if k > 0 { " " } else { "" },
                                secs / 60,
                                secs % 60
                            );
                            let ts_ids: Vec<i32> = self
                                .tokenizer
                                .encode(&ts, false)?
                                .into_iter()
                                .map(|id| id as i32)
                                .collect();
                            per_frame.push((ts_ids, count));
                        }
                        video_frame_tokens.push(per_frame);
                        video_feats.push(proj);
                    }
                    Content::Text(_) => {}
                    Content::Audio(_) => {
                        return Err(CoreError::Unsupported(
                            "gemma 4 31B vision path does not support audio".into(),
                        ))
                    }
                }
            }
        }

        let mut expanded = Vec::with_capacity(prompt_ids.len() + image_counts.len() * 64);
        let mut img_cursor = 0usize;
        let mut vid_cursor = 0usize;
        for &tok in prompt_ids {
            if tok == img_id {
                let count = *image_counts.get(img_cursor).ok_or_else(|| {
                    CoreError::InvalidRequest(
                        "gemma 4: prompt has more image placeholders than images".into(),
                    )
                })?;
                img_cursor += 1;
                if let Some(boi) = tokens.boi_token_id {
                    expanded.push(boi);
                }
                expanded.extend(std::iter::repeat_n(img_id, count));
                if let Some(eoi) = tokens.eoi_token_id {
                    expanded.push(eoi);
                }
            } else if vid_id.is_some_and(|v| tok == v) {
                let vtok = tok;
                let frames = video_frame_tokens.get(vid_cursor).ok_or_else(|| {
                    CoreError::InvalidRequest(
                        "gemma 4: prompt has more video placeholders than videos".into(),
                    )
                })?;
                vid_cursor += 1;
                for (ts_ids, count) in frames {
                    expanded.extend_from_slice(ts_ids);
                    if let Some(boi) = tokens.boi_token_id {
                        expanded.push(boi);
                    }
                    expanded.extend(std::iter::repeat_n(vtok, *count));
                    if let Some(eoi) = tokens.eoi_token_id {
                        expanded.push(eoi);
                    }
                }
            } else {
                expanded.push(tok);
            }
        }
        if img_cursor != image_counts.len() || vid_cursor != video_frame_tokens.len() {
            return Err(CoreError::InvalidRequest(format!(
                "gemma 4: placeholder mismatch images {img_cursor}/{}, videos {vid_cursor}/{}",
                image_counts.len(),
                video_frame_tokens.len()
            )));
        }

        let mut embeds = model
            .embed_input_ids(&input_ids(&expanded, vis.device()).map_err(to_core)?)
            .map_err(to_core)?;
        if !image_feats.is_empty() {
            let all = gemma4_vision::concat_projected(&image_feats).map_err(to_core)?;
            embeds = model
                .splice_vision_features(&embeds, &expanded, &all, &[img_id])
                .map_err(to_core)?;
        }
        if !video_feats.is_empty() {
            let vtok = vid_id.expect("checked above");
            let all = gemma4_vision::concat_projected(&video_feats).map_err(to_core)?;
            embeds = model
                .splice_vision_features(&embeds, &expanded, &all, &[vtok])
                .map_err(to_core)?;
        }

        let block_ids = crate::models::llama::gemma4_vision_block_ids(&expanded, img_id, vid_id);
        Ok(Gemma4Prefill {
            expanded_ids: expanded,
            embeds,
            block_ids,
        })
    }

    fn prepare_multimodal(
        &self,
        prompt_ids: &[i32],
        messages: &[Message],
    ) -> CoreResult<MultimodalPrefill> {
        self.prepare_multimodal_with(prompt_ids, messages, self.offload_policy.is_sequential())
    }

    fn prepare_multimodal_with(
        &self,
        prompt_ids: &[i32],
        messages: &[Message],
        release_tower: bool,
    ) -> CoreResult<MultimodalPrefill> {
        let vision = self.vision.as_ref().ok_or_else(|| {
            CoreError::Load("qwen-vl vision: provider has no vision tower".into())
        })?;
        let model = self.model.as_vlm();
        let merge = vision.spatial_merge_size;
        let release_now = self.offload_policy.is_sequential() || release_tower;
        let release_guard = release_now.then(|| vision.tower.release_guard(self.model.device()));

        // Walk the conversation in document order; encode each visual once, in order, so the
        // concatenated feature buffer lines up one-to-one with the visual placeholder spans of the
        // (image+video) prompt. An image placeholder expands to one count; a video expands to `grid_t`
        // per-frame counts (`frame_seqlen` each), in frame order. Each tap's DeepStack features are
        // accumulated separately, then concatenated across visuals per tap.
        let mut feats: Vec<Tensor> = Vec::new();
        let mut image_counts: Vec<usize> = Vec::new();
        let mut video_counts: Vec<usize> = Vec::new();
        let mut image_grids: Vec<[i32; 3]> = Vec::new();
        let mut video_grids: Vec<[i32; 3]> = Vec::new();
        let mut deepstack_by_tap: Vec<Vec<Tensor>> = Vec::new();

        let mut push_deepstack = |deepstack: Vec<Tensor>| -> CoreResult<()> {
            if deepstack_by_tap.is_empty() {
                deepstack_by_tap.resize_with(deepstack.len(), Vec::new);
            }
            if deepstack.len() != deepstack_by_tap.len() {
                return Err(CoreError::Load(format!(
                    "qwen-vl vision: inconsistent DeepStack tap count {} != {}",
                    deepstack.len(),
                    deepstack_by_tap.len()
                )));
            }
            for (tap, feature) in deepstack.into_iter().enumerate() {
                deepstack_by_tap[tap].push(feature);
            }
            Ok(())
        };

        for m in messages {
            for c in &m.content {
                match c {
                    Content::Image(img) => {
                        let (f, deepstack, grid) = vision.encode(img)?;
                        image_counts.push(f.dim(0).map_err(|e| to_core(e.into()))?);
                        image_grids.push(grid);
                        feats.push(f);
                        push_deepstack(deepstack)?;
                    }
                    Content::Video(video) => {
                        let (f, deepstack, grid) = vision.encode_video(video)?;
                        // One placeholder count per frame: `frame_seqlen = (h/merge)·(w/merge)`.
                        let [gt, gh, gw] = grid;
                        let frame_seqlen = ((gh / merge) * (gw / merge)) as usize;
                        for _ in 0..gt {
                            video_counts.push(frame_seqlen);
                        }
                        video_grids.push(grid);
                        feats.push(f);
                        push_deepstack(deepstack)?;
                    }
                    Content::Text(_) => {}
                    // Rejected by `validate` long before here: this provider reports
                    // `supports_audio=false` for every Qwen-VL checkpoint. Refuse rather than skip,
                    // so a broken gate cannot answer an audio question from the text alone.
                    Content::Audio(_) => {
                        return Err(CoreError::Unsupported(
                            "[candle-llama] the Qwen-VL prefill carries no audio; an audio block \
                             reached it, which the capability gate should have rejected"
                                .to_string(),
                        ))
                    }
                }
            }
        }
        if let Some(guard) = release_guard {
            guard.finish()?;
        }

        // Expand both placeholder tokens to their per-occurrence counts. Each call only touches its
        // own token, so order across the two is preserved and the result interleaves correctly.
        let img_id = vision.image_token_id;
        let vid_id = vision.video_token_id;
        let expanded =
            expand_vision_placeholders(prompt_ids, img_id, &image_counts).map_err(to_core)?;
        let expanded =
            expand_vision_placeholders(&expanded, vid_id, &video_counts).map_err(to_core)?;
        let visual_pos_mask: Vec<bool> = expanded
            .iter()
            .map(|&id| id == img_id || id == vid_id)
            .collect();

        let refs: Vec<&Tensor> = feats.iter().collect();
        let all_features = match refs.as_slice() {
            [one] => (*one).clone(),
            many => Tensor::cat(many, 0).map_err(|e| to_core(e.into()))?,
        };
        let mut deepstack = Vec::with_capacity(deepstack_by_tap.len());
        for by_visual in deepstack_by_tap {
            let refs: Vec<&Tensor> = by_visual.iter().collect();
            deepstack.push(match refs.as_slice() {
                [one] => (*one).clone(),
                many => Tensor::cat(many, 0).map_err(|e| to_core(e.into()))?,
            });
        }

        // Embed the expanded ids, splice in the vision features (image+video placeholder rows), and
        // compute interleaved-M-RoPE positions over both image and video grids — through the shared
        // `VlmDecode` seam, identical for whichever decoder powers this VLM.
        let placeholders = [img_id, vid_id];
        let ids = input_ids(&expanded, &vision.device).map_err(to_core)?;
        let embeds = model.embed_input_ids(&ids).map_err(to_core)?;
        let spliced = model
            .splice_vision_features(&embeds, &expanded, &all_features, &placeholders)
            .map_err(to_core)?;
        let positions = model
            .mrope_positions_mm(&expanded, &image_grids, img_id, &video_grids, vid_id, merge)
            .map_err(to_core)?;

        Ok(MultimodalPrefill {
            expanded_ids: expanded,
            embeds: spliced,
            positions,
            visual_pos_mask,
            deepstack,
        })
    }
}

/// Strictly gate `observed_policy` to unquantized native training bases (`SW-7298`):
/// - Unquantized dense Qwen3.8 (`cfg.moe.is_none()`, `!is_prism`, `cfg.sensenova_loop.is_none()`,
///   `requested_quantize.is_none()`, unquantized resident weights, no persisted quantization).
/// - Unquantized Qwen4 MoE (`is_qwen4`, `!is_prism`, `requested_quantize.is_none()`, unquantized
///   resident weights, no persisted quantization).
///
/// Any quantized or non-training load returns `None` so trace conversion fails closed on missing
/// policy identity instead of stamping a dense-BF16 `PolicyIdentity`.
fn eligible_observed_policy_family(
    cfg: &Qwen35Config,
    is_prism: bool,
    is_qwen4: bool,
    requested_quantize: Option<Quantize>,
    model_is_quantized: bool,
    resident_quantization: core_llm::ResidentQuantization,
    has_persisted_quant: bool,
) -> Option<core_llm::TrainingBaseFamily> {
    if requested_quantize.is_some()
        || model_is_quantized
        || resident_quantization != core_llm::ResidentQuantization::Dense
        || has_persisted_quant
        || is_prism
    {
        return None;
    }
    if is_qwen4 {
        Some(core_llm::TrainingBaseFamily::Qwen4Moe)
    } else if cfg.moe.is_none() && cfg.sensenova_loop.is_none() {
        Some(core_llm::TrainingBaseFamily::Qwen38Dense)
    } else {
        None
    }
}

/// Whether `source_path` carries persisted quantization metadata (config quantization blocks,
/// GGML persisted blocks, ModelOpt NVFP4, or quantized safetensors scale/packed headers).
/// Fails closed (`true`) if the checkpoint config or safetensors headers cannot be inspected.
fn snapshot_has_persisted_quantization(source_path: &Path) -> bool {
    let Some(cfg) = read_json(source_path, "config.json") else {
        return true;
    };
    if core_llm::config_has_persisted_quantization(&cfg)
        || crate::prepare::persisted_ggml_blocks(&cfg).is_some()
        || !matches!(core_llm::modelopt::modelopt_nvfp4(&cfg), Ok(None))
    {
        return true;
    }
    match admission::snapshot_tensor_headers(source_path) {
        Ok(headers) => headers.iter().any(|(k, t)| {
            core_llm::tensor_key_indicates_quantization(k)
                || t.dtype == "U32"
                || (t.dtype == "U8" && k.ends_with(".weight") && t.shape.len() == 3)
                || (t.dtype.starts_with("F8_") && !core_llm::modelopt::is_companion(k))
        }),
        Err(_) => true,
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod numeric_policy_tests {
    use super::*;

    /// PR #1485 review: a SenseNova-Loop decoder has no tree forward, so it advertises no tree
    /// and a tree request with a proposer resolves to linear verification by name; a plain
    /// qwen3_5 hybrid still advertises the shared bound.
    #[test]
    fn a_sensenova_config_resolves_a_tree_request_to_linear() {
        let release: Value = serde_json::from_str(include_str!(
            "../../../contracts/core-llm/src/sensenova_loop.json"
        ))
        .unwrap();
        let sensenova = Qwen35Config::from_json(&release).unwrap();
        assert_eq!(
            sensenova.tree_unsupported(),
            Some(crate::models::qwen35::SENSENOVA_TREE_UNSUPPORTED)
        );
        let mut caps = core_llm::TextLlmCapabilities {
            tree_verify: tree_advertisement(sensenova.tree_unsupported()),
            ..Default::default()
        };
        assert_eq!(caps.tree_verify, None);
        let request = core_llm::SpeculativeVerify::Tree { max_rows: 8 };
        let plan = core_llm::SpeculativePlan::Run {
            proposer: core_llm::SpeculativeProposer::PromptLookup,
            depth: 4,
        };
        let tree = core_llm::resolve_tree_verify(request, plan, &caps);
        assert_eq!(tree.max_rows, 0);
        assert!(tree.fallback.as_deref().is_some_and(
            |why| why.contains(core_llm::speculative::tree::TREE_VERIFY_NOT_ADVERTISED)
        ));

        let hybrid = Qwen35Config::from_json(&crate::models::qwen35::tests::cfg_json()).unwrap();
        assert_eq!(hybrid.tree_unsupported(), None);
        caps.tree_verify = tree_advertisement(hybrid.tree_unsupported());
        assert_eq!(
            core_llm::resolve_tree_verify(request, plan, &caps).max_rows,
            8
        );
    }

    /// SW-7200: `auto`'s block-draft tier is the target decoder's own — a companion MTP head
    /// re-packed to Q8_0 beside a Q4_K target leaves the target Q4, though the whole census is
    /// mixed.
    #[test]
    fn the_block_draft_tier_is_the_targets_before_a_predictor_joins() {
        use core_llm::ResidentQuantization as R;
        let ggml = |count: u64, q4: u64, q8: u64| {
            let mut census = WeightCensus::default();
            census.projections.ggml.count = count;
            census.projections.ggml_4bit = q4;
            census.projections.ggml_8bit = q8;
            census.projections.dense.count = 1;
            census
        };
        let mut record = LoadRecord::of_target(Some(ggml(4, 4, 0)));
        assert_eq!(record.target_quantization(), R::Bits(4));
        record.record_predictor(&ggml(2, 0, 2));
        assert_eq!(record.target_quantization(), R::Bits(4));
        assert_eq!(
            record.census.unwrap().projections.resident_quantization(),
            R::Unknown,
            "the merged census is mixed"
        );
        assert_eq!(record.census.unwrap().projections.ggml.count, 6);
        assert_eq!(
            LoadRecord::of_target(None).target_quantization(),
            R::Unknown
        );
        assert_eq!(LoadRecord::default().target_quantization(), R::Unknown);
    }

    /// A dense load with a census binds its resident format and device; only a provider without a
    /// census (assembled from parts, or an uncensused architecture) leaves the policy unobserved.
    #[test]
    fn census_alone_gates_the_numeric_policy() {
        let mut census = WeightCensus::default();
        census.projections.dense.count = 2;
        census.projections.dense.params = 8;
        let dense = LoadRecord {
            census: Some(census),
            ..Default::default()
        };
        let policy = dense.numeric_policy("Cpu".into()).unwrap();
        assert_eq!(policy["requested_quantization"], serde_json::Value::Null);
        assert_eq!(policy["device"], "Cpu");
        assert!(policy["resident_projections"]
            .as_str()
            .unwrap()
            .contains("dense"));
        let quantized = LoadRecord {
            requested: Some(Quantize::Q4),
            ..dense.clone()
        };
        assert_eq!(
            quantized.numeric_policy("Cpu".into()).unwrap()["requested_quantization"],
            "Q4"
        );
        assert!(LoadRecord::default().numeric_policy("Cpu".into()).is_none());
    }

    /// SW-7298 review finding 1: `observed_policy` is restricted strictly to unquantized dense
    /// Qwen3.8 and unquantized Qwen4 MoE; quantized or non-training loads yield `None` so rollout
    /// conversion fails closed with `MissingPolicyIdentity`.
    #[test]
    fn observed_policy_eligibility_refuses_quantized_and_non_training_variants() {
        use core_llm::{
            encode_safetensors, FinishReason, PolicySampleTrace, PolicyTraceContext,
            ResidentQuantization, SafetensorsDType, SafetensorsWriteEntry, Sampling,
            SamplingSupport, TrainingBaseFamily, TrainingContractError,
        };

        let dense_cfg = Qwen35Config::from_json(&crate::models::qwen35::tests::cfg_json()).unwrap();
        assert!(dense_cfg.moe.is_none());
        assert!(dense_cfg.sensenova_loop.is_none());
        assert_eq!(
            eligible_observed_policy_family(
                &dense_cfg,
                false,
                false,
                None,
                false,
                ResidentQuantization::Dense,
                false,
            ),
            Some(TrainingBaseFamily::Qwen38Dense)
        );

        let qwen4_cfg_val: Value =
            serde_json::from_str(include_str!("../../testdata/qwen4/tiny/config.json")).unwrap();
        let qwen4_cfg = Qwen35Config::from_json(&qwen4_cfg_val).unwrap();
        assert_eq!(
            eligible_observed_policy_family(
                &qwen4_cfg,
                false,
                true,
                None,
                false,
                ResidentQuantization::Dense,
                false,
            ),
            Some(TrainingBaseFamily::Qwen4Moe)
        );

        for quant in [Quantize::Q4, Quantize::Q8, Quantize::Nvfp4] {
            assert_eq!(
                eligible_observed_policy_family(
                    &dense_cfg,
                    false,
                    false,
                    Some(quant),
                    false,
                    ResidentQuantization::Dense,
                    false,
                ),
                None
            );
            assert_eq!(
                eligible_observed_policy_family(
                    &qwen4_cfg,
                    false,
                    true,
                    Some(quant),
                    false,
                    ResidentQuantization::Dense,
                    false,
                ),
                None
            );
        }
        assert_eq!(
            eligible_observed_policy_family(
                &dense_cfg,
                true,
                false,
                None,
                false,
                ResidentQuantization::Dense,
                false,
            ),
            None
        );
        assert_eq!(
            eligible_observed_policy_family(
                &dense_cfg,
                false,
                false,
                None,
                true,
                ResidentQuantization::Dense,
                false,
            ),
            None
        );
        assert_eq!(
            eligible_observed_policy_family(
                &qwen4_cfg,
                false,
                true,
                None,
                false,
                ResidentQuantization::Bits(4),
                false,
            ),
            None
        );
        assert_eq!(
            eligible_observed_policy_family(
                &qwen4_cfg,
                false,
                false,
                None,
                false,
                ResidentQuantization::Dense,
                false,
            ),
            None
        );

        let sensenova_val: Value = serde_json::from_str(include_str!(
            "../../../contracts/core-llm/src/sensenova_loop.json"
        ))
        .unwrap();
        let sensenova_cfg = Qwen35Config::from_json(&sensenova_val).unwrap();
        assert_eq!(
            eligible_observed_policy_family(
                &sensenova_cfg,
                false,
                false,
                None,
                false,
                ResidentQuantization::Dense,
                false,
            ),
            None
        );

        // Snapshot persisted-quantization detection: clean F32 snapshot passes, persisted
        // quantization block or `.scales` tensor fails closed.
        let clean_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            clean_dir.path().join("config.json"),
            serde_json::json!({"model_type": "qwen3_5"}).to_string(),
        )
        .unwrap();
        let empty_meta = std::collections::BTreeMap::new();
        let clean_st = encode_safetensors(
            &[SafetensorsWriteEntry {
                name: "model.embed_tokens.weight".to_string(),
                dtype: SafetensorsDType::F32,
                shape: vec![2, 2],
                bytes: vec![0u8; 16],
            }],
            &empty_meta,
        )
        .unwrap();
        std::fs::write(clean_dir.path().join("model.safetensors"), &clean_st).unwrap();
        assert!(!snapshot_has_persisted_quantization(clean_dir.path()));

        let qcfg_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            qcfg_dir.path().join("config.json"),
            serde_json::json!({
                "model_type": "qwen3_5",
                "quantization": {"bits": 4, "storage": "ggml"}
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(qcfg_dir.path().join("model.safetensors"), &clean_st).unwrap();
        assert!(snapshot_has_persisted_quantization(qcfg_dir.path()));

        let scales_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            scales_dir.path().join("config.json"),
            serde_json::json!({"model_type": "qwen3_5"}).to_string(),
        )
        .unwrap();
        let scales_st = encode_safetensors(
            &[SafetensorsWriteEntry {
                name: "model.layers.0.self_attn.q_proj.scales".to_string(),
                dtype: SafetensorsDType::F32,
                shape: vec![2],
                bytes: vec![0u8; 8],
            }],
            &empty_meta,
        )
        .unwrap();
        std::fs::write(scales_dir.path().join("model.safetensors"), &scales_st).unwrap();
        assert!(snapshot_has_persisted_quantization(scales_dir.path()));

        let trace = PolicySampleTrace {
            prompt_token_ids: vec![1, 2],
            sampled_token_ids: vec![3],
            processed_logprobs: vec![-0.1],
            sampling_support: SamplingSupport::from_sampling(&Sampling::default(), None),
            action_mask: vec![0, 0, 1],
            policy_identity: None,
            finish_reason: FinishReason::Stop,
            trace_context: Some(PolicyTraceContext {
                attempt_id: Some("att-ineligible".to_string()),
                ..PolicyTraceContext::default()
            }),
        };
        assert!(matches!(
            trace.to_rollout_turn_from_context(None).unwrap_err(),
            TrainingContractError::InvalidField { ref field, .. } if field == "policy_trace.policy_identity"
        ));
    }
}
