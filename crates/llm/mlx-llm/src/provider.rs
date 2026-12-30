//! The `core-llm` provider: a generic Llama model exposed through the backend-neutral contract.
//!
//! This is the mlx-llm half of story 7154 — it implements [`core_llm::TextLlm`] by wrapping the
//! [`CausalLm`] decoder, a [`core_llm::Tokenizer`], and a chat template, driving the internal
//! streaming decode loop and translating its token events into contract [`StreamEvent`]s (with
//! incremental detokenization). It registers into [`core_llm::registry`] under the id `mlx-llama`.
//!
//! The chat template is the model's own `chat_template` from `tokenizer_config.json` (rendered via
//! `core_llm::JinjaChatTemplate`, story 7164), falling back to the typed [`Llama3Template`] when a
//! snapshot ships no `tokenizer_config.json`.

use std::cell::{OnceCell, RefCell};
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(any(test, feature = "campaign"))]
use core_llm::Role;
#[cfg(feature = "campaign")]
use core_llm::ThinkingMode;
use core_llm::{
    prompt_opens_thinking_segments, AudioRef, BoundaryCandidates, Channel, ChatTemplate,
    CheckpointTelemetry, Constraint, ConstraintDecodeTable, ConstraintKind, Content,
    Error as CoreError, FinishReason as CoreFinish, ImageRef, IncrementalDetok, JinjaChatTemplate,
    KvCacheShape, Llama3Template, LlmMemoryGeometry, LoadSpec, Message, ModelSamplingDefaults,
    NearTailConfig, PlannedBoundary, PrefixCheckpointCapabilities, PrefixCheckpointMode,
    PrefixCheckpointPolicy, PrefixKind, PrefixPlannedContext, PrefixReuse, ProposerCapabilities,
    ProposerKind, Quantize, ReasoningEffort, RenderOptions, ResolvedChatTemplate,
    Result as CoreResult, Sampling, SpeculativePlan, SpeculativeProposer, StopMatcher,
    StreamEvent as CoreEvent, StrictTextLlmOutput, TextLlm, TextLlmCapabilities, TextLlmDescriptor,
    TextLlmOutput, TextLlmRequest, ThinkingSegmenter, Tokenizer, ToolCall, ToolCallFormat,
    ToolCallSegmenter, Usage, VideoRef, DEFAULT_THINKING_MARKERS, MAX_CHECKPOINTS_PER_REQUEST,
    PREFIX_DOCUMENT_UNALIGNED, PREFIX_MULTIMODAL_BYPASS, PREFIX_PROPOSER_INCOMPATIBLE,
};

use core_llm::merged_frame_timestamps;
use core_llm::qwen4::Qwen4Moe;
use core_llm::DraftReport;
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;

use crate::config::{Architecture, BidirectionalAttention, ModelConfig};
#[cfg(any(test, feature = "campaign"))]
use crate::decode::CancelFlag;
#[cfg(feature = "campaign")]
use crate::decode::{generate_batch, GenerationOutput};
use crate::decode::{
    generate_gemma4_assistant_batch, generate_speculative, generate_with_observer,
    prefill_restored_with_plan, AssistantBatchSlot, BatchRequest, BlockDraftProposer, Boundary,
    ConstraintMask, Decode, DraftModelProposer, DynCacheTarget, EngineOptions, FinishReason,
    Gemma4AssistantProposer, Gemma4AssistantTarget, GenerationConfig, MtpBoundary, MtpProposer,
    NgramProposer, NoProposer, PrefixCache, PrefixPrefill, PrefixRestoreOutcome, PrefixStats,
    Proposer, Qwen35MtpMultimodalPrompt, RewindableConstraintMask, SpeculativePrompt,
    SpeculativeRun, SpeculativeTarget, StreamEvent, TappedCausalLm, TappedQwen35,
};
use crate::error::to_core;
use crate::image::{Qwen35ImageProcessor, Qwen35Preprocess};
use crate::models::gemma4_mm;
use crate::models::{
    is_gemma4_assistant_dir, read_num_assistant_tokens, BlockDraftPrefixSnapshot, CausalLm,
    Gemma4AssistantConfig, Gemma4AssistantDraft, Gemma4Layout, Gemma4Mm, Gemma4MmConfig,
    Qwen35Cache, Qwen35Config, Qwen35Model, Qwen35VisionConfig, Qwen35VisionModel, VlmDecode,
    DEFAULT_NUM_ASSISTANT_TOKENS,
};
use crate::primitives::attention::{prefill_attention_tile_bytes, SDPA_MAX_FUSED_QLEN};
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache};
use crate::primitives::projection::QuantSpec;
use crate::primitives::sampler::SamplingParams;
use crate::primitives::weights::{footprint, MATERIALIZE_PACE_SLACK_BYTES};
use crate::primitives::{dtype_bytes, input_ids, Weights};
use crate::prism::PrismMlxPack;
use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype};

pub(crate) mod glimmer;
pub use glimmer::GlimmerLoraPlan;
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod glimmer_draft_proof;
#[cfg(test)]
mod glimmer_proof;
#[cfg(feature = "model-inference-proof")]
mod sensenova_proof;
mod sequence_logits;
mod vision_tower;
pub use sequence_logits::SequenceInputs;
use vision_tower::{is_vision_tensor_for, VisionTower, VisionTowerLayout};

/// The registry id of this provider.
pub const PROVIDER_ID: &str = "mlx-llama";

#[cfg(feature = "campaign")]
enum CapturedCacheLifecycle {
    Allocation(&'static str, &'static str, &'static str, u64),
    Snapshot(u64, u64, u64, u64),
    Release(&'static str, &'static str, u64),
    PackedEvidence(Box<crate::primitives::PackedCacheEvidence>),
    DenseFallback(String, String),
    DenseReconstruction(u64),
    CompressedStorage(crate::primitives::CompressedCacheStorage),
}

#[cfg(feature = "campaign")]
#[derive(Default)]
struct CacheLifecycleCapture {
    events: Vec<CapturedCacheLifecycle>,
}

#[cfg(feature = "campaign")]
impl CacheLifecycleCapture {
    fn replay(self, observer: &mut dyn crate::decode::observe::Observer) {
        for event in self.events {
            match event {
                CapturedCacheLifecycle::Allocation(kind, role, lifetime, bytes) => {
                    observer.allocation_event(kind, role, lifetime, bytes);
                }
                CapturedCacheLifecycle::Snapshot(bytes, tokens, capacity, element_bytes) => {
                    observer.cache_snapshot(bytes, tokens, capacity, element_bytes);
                }
                CapturedCacheLifecycle::Release(kind, role, bytes) => {
                    observer.release_event(kind, role, bytes);
                }
                CapturedCacheLifecycle::PackedEvidence(evidence) => {
                    observer.packed_cache_evidence(&evidence);
                }
                CapturedCacheLifecycle::DenseFallback(operation, reason) => {
                    observer.dense_fallback(&operation, &reason);
                }
                CapturedCacheLifecycle::DenseReconstruction(bytes) => {
                    observer.dense_reconstruction(bytes);
                }
                CapturedCacheLifecycle::CompressedStorage(storage) => {
                    observer.compressed_storage(&storage);
                }
            }
        }
    }
}

#[cfg(feature = "campaign")]
impl crate::decode::observe::Observer for CacheLifecycleCapture {
    fn phase(&mut self, _name: &'static str) {}

    fn allocation(&mut self, role: &'static str, lifetime: &'static str, bytes: u64) {
        self.events.push(CapturedCacheLifecycle::Allocation(
            role, role, lifetime, bytes,
        ));
    }

    fn allocation_event(
        &mut self,
        kind: &'static str,
        role: &'static str,
        lifetime: &'static str,
        bytes: u64,
    ) {
        self.events.push(CapturedCacheLifecycle::Allocation(
            kind, role, lifetime, bytes,
        ));
    }

    fn cache_snapshot(&mut self, bytes: u64, tokens: u64, capacity: u64, element_bytes: u64) {
        self.events.push(CapturedCacheLifecycle::Snapshot(
            bytes,
            tokens,
            capacity,
            element_bytes,
        ));
    }

    fn release_event(&mut self, kind: &'static str, role: &'static str, bytes: u64) {
        self.events
            .push(CapturedCacheLifecycle::Release(kind, role, bytes));
    }

    fn packed_cache_evidence(&mut self, evidence: &crate::primitives::PackedCacheEvidence) {
        self.events
            .push(CapturedCacheLifecycle::PackedEvidence(Box::new(
                evidence.clone(),
            )));
    }

    fn dense_fallback(&mut self, operation: &str, reason: &str) {
        self.events.push(CapturedCacheLifecycle::DenseFallback(
            operation.into(),
            reason.into(),
        ));
    }

    fn dense_reconstruction(&mut self, bytes: u64) {
        self.events
            .push(CapturedCacheLifecycle::DenseReconstruction(bytes));
    }

    fn compressed_storage(&mut self, storage: &crate::primitives::CompressedCacheStorage) {
        self.events
            .push(CapturedCacheLifecycle::CompressedStorage(*storage));
    }
}

/// Campaign-only compressed decoder (SC-20676 compressed rows): every cache it makes is the
/// session's compressed representation bound to its retained fused reader. A selection the model
/// refuses before mutation stays dense and is recorded as an explicit, reasoned fallback rather
/// than silently replacing the fused path.
struct PackedCampaignDecoder<'a> {
    model: &'a CausalLm,
    arm: &'a crate::decode::observe::CompressedKvArm,
    selection_fallbacks: RefCell<Vec<String>>,
}

impl Decode for PackedCampaignDecoder<'_> {
    fn make_cache(&self) -> Box<dyn KvCache> {
        let selection = self.arm.select_cache(self.model);
        // Every refused selection keeps its own reason, including a packed cache whose reader
        // binding failed: that cache's later update fallback would otherwise hide why.
        if let crate::primitives::CacheRoute::DenseFallback { reason } = selection.route() {
            self.selection_fallbacks.borrow_mut().push(reason.clone());
        }
        selection.into_cache()
    }

    fn step(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> crate::error::Result<Array> {
        self.model.step(input_ids, cache, offset)
    }
}

/// [`LlamaProvider::campaign_steady_decode`] over an already-tokenized context. A compressed arm's
/// measurement must run wholly on its fused compressed reader (selected cache, no fallback, no
/// dense reconstruction): a timing that silently decoded dense would carry a compressed label.
#[cfg(feature = "campaign")]
fn campaign_steady_decode_on(
    model: &Decoder,
    prompt_ids: &[i32],
    tokens: usize,
    stop_tokens: &[i32],
    compressed: Option<&crate::decode::observe::CompressedKvArm>,
) -> CoreResult<crate::campaign::SteadyDecodeMeasurement> {
    let measured = campaign_forced_decode_on(
        model,
        prompt_ids,
        tokens,
        stop_tokens,
        compressed,
        None,
        false,
    )?;
    Ok(crate::campaign::SteadyDecodeMeasurement {
        prompt_tokens: prompt_ids.len() as u64,
        generated_tokens: measured.tokens.len() as u64,
        timed_tokens: measured.timed_tokens,
        decode_ms: measured.decode_ms,
        forced_stop_tokens: measured.forced_stop_tokens,
    })
}

/// One fixed-length greedy decode through every stop token on a fresh cache of the session's
/// representation, optionally teacher-forced on `teacher_forced` and scored on its stream with
/// `score` (see [`crate::decode::forced_greedy_decode`]). A compressed arm must run wholly on its
/// fused compressed reader or the call fails closed.
#[cfg(feature = "campaign")]
fn campaign_forced_decode_on(
    model: &Decoder,
    prompt_ids: &[i32],
    tokens: usize,
    stop_tokens: &[i32],
    compressed: Option<&crate::decode::observe::CompressedKvArm>,
    teacher_forced: Option<&[i32]>,
    score: bool,
) -> CoreResult<crate::decode::ForcedDecode> {
    let packed = match (compressed, model) {
        (None, _) => None,
        (Some(arm), Decoder::Causal(causal)) => Some(PackedCampaignDecoder {
            model: causal,
            arm,
            selection_fallbacks: RefCell::new(Vec::new()),
        }),
        (Some(_), Decoder::Qwen35(_)) => {
            return Err(CoreError::Unsupported(
                "compressed campaign steady decode requires the causal decoder".into(),
            ))
        }
    };
    let decoder: &dyn Decode = match &packed {
        Some(packed) => packed,
        None => model,
    };
    let mut cache = decoder.make_cache();
    let measured = crate::decode::forced_greedy_decode(
        decoder,
        cache.as_mut(),
        prompt_ids,
        tokens,
        stop_tokens,
        teacher_forced,
        score,
        &mut |_| {},
    );
    let evidence = cache.packed_evidence();
    cache.reset().map_err(to_core)?;
    let measured = measured.map_err(to_core)?;
    if let Some(packed) = &packed {
        let fused = packed.selection_fallbacks.borrow().is_empty()
            && evidence.is_some_and(|evidence| {
                evidence.accepted_direct_calls > 0
                    && evidence.fallback_reasons.is_empty()
                    && !evidence.dense_active
                    && evidence.full_cache_dequantizations == 0
                    && evidence.failed_dispatches == 0
            });
        if !fused {
            return Err(CoreError::Load(
                "compressed forced decode did not run wholly on the fused compressed reader".into(),
            ));
        }
    }
    Ok(measured)
}

/// SC-20669 dense noise-floor control: the dense model teacher-forced on `stream` and scored, as
/// [`campaign_forced_decode_on`] does it, except that all but the last prompt token are prefilled
/// in `prefill_chunk`-token steps. Every value is exact bf16 dense attention over the same K/V; only
/// the computation order differs (projection row tiling, attention over the cached prefix instead
/// of in-step K/V). Its agreement with — and likelihood of — the one-shot dense continuation is the
/// dense arm's own numerical floor for the frozen greedy and perplexity thresholds.
#[cfg(feature = "campaign")]
fn campaign_chunked_prefill_decode_on(
    model: &Decoder,
    prompt_ids: &[i32],
    stream: &[i32],
    stop_tokens: &[i32],
    prefill_chunk: usize,
) -> CoreResult<crate::decode::ForcedDecode> {
    if prefill_chunk == 0 || prompt_ids.len() < 2 {
        return Err(CoreError::InvalidRequest(
            "chunked prefill needs a positive chunk and a prompt of two or more tokens".into(),
        ));
    }
    let mut cache = chunked_prefill_cache(model, prompt_ids.len() + stream.len())?;
    let prefilled = prompt_ids.len() - 1;
    let measured = (|| -> crate::error::Result<crate::decode::ForcedDecode> {
        chunked_prefill(model, &mut cache, &prompt_ids[..prefilled], prefill_chunk)?;
        crate::decode::forced_greedy_decode_from(
            model,
            &mut cache,
            prompt_ids,
            prefilled,
            stream.len(),
            stop_tokens,
            Some(stream),
            true,
            &mut |_| {},
        )
    })();
    cache.reset().map_err(to_core)?;
    measured.map_err(to_core)
}

/// The chunked control's dense cache: ONE allocation covering the prompt and the forced stream.
/// The decoder's default cache grows by concatenation as chunks arrive, so every chunk of a long
/// prompt retired a whole-history buffer into MLX's freed-buffer cache (run 37021783368: the
/// 130k-token llama row's 64 growths reached a 73.8 GB footprint against a 68 GiB cap). Sized
/// once, the chunked control holds what a one-shot dense run holds: one dense K/V history.
#[cfg(feature = "campaign")]
fn chunked_prefill_cache(model: &Decoder, positions: usize) -> CoreResult<ContiguousKvCache> {
    let block = i32::try_from(positions.max(1))
        .map_err(|_| CoreError::InvalidRequest("chunked prefill length overflows i32".into()))?;
    match model {
        Decoder::Causal(model) => Ok(ContiguousKvCache::with_block_tokens(
            model.config().num_layers,
            block,
        )),
        Decoder::Qwen35(_) => Err(CoreError::Unsupported(
            "the chunked-prefill noise-floor control needs the causal decoder".into(),
        )),
    }
}

/// Prefill `prompt_ids` into `cache` in `prefill_chunk`-token steps, evaluating each step and
/// releasing MLX's freed-buffer cache after it, so no chunk's transients outlive it.
#[cfg(feature = "campaign")]
fn chunked_prefill(
    model: &Decoder,
    cache: &mut dyn KvCache,
    prompt_ids: &[i32],
    prefill_chunk: usize,
) -> crate::error::Result<()> {
    for start in (0..prompt_ids.len()).step_by(prefill_chunk.max(1)) {
        let end = (start + prefill_chunk).min(prompt_ids.len());
        let offset = cache.offset();
        let logits = model.step(
            &crate::primitives::nn::input_ids(&prompt_ids[start..end]),
            cache,
            offset,
        )?;
        {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new().materialize(&logits)?;
        }
        drop(logits);
        mlx_rs::memory::clear_cache();
    }
    Ok(())
}

/// The cache record of one prompt-cache turn: whether the lookup since `before` hit, and how many
/// prompt tokens it reused.
#[cfg(feature = "campaign")]
fn prompt_cache_turn(
    before: crate::decode::PrefixStats,
    store: &crate::decode::PrefixCache,
    prompt_ids: &[i32],
) -> CoreResult<crate::campaign::PromptCacheTurn> {
    let after = store.stats();
    if after.lookups != before.lookups + 1 {
        return Err(CoreError::Load(
            "multi-turn prompt cache: a turn must perform exactly one prompt-cache lookup".into(),
        ));
    }
    let cache_hit = after.hits > before.hits;
    let reused = after.reused_prefix_tokens - before.reused_prefix_tokens;
    Ok(crate::campaign::PromptCacheTurn {
        prompt_tokens: prompt_ids.len() as u64,
        prompt_sha256: crate::campaign::token_stream_sha256(prompt_ids),
        cache_hit,
        reused_prefix_tokens: reused as u64,
    })
}

/// The loaded decoder, dispatched by architecture. The generic softmax-attention decoders share
/// [`CausalLm`]; Qwen3.6 (`qwen3_5`) is the hybrid linear-attention/full-attention decoder. Both
/// implement [`Decode`], so the generation loop is identical.
enum Decoder {
    Causal(Box<CausalLm>),
    Qwen35(Box<Qwen35Model>),
}

/// The identity of a snapshot's weight files for [`CausalLm::cache_fingerprint`] (sc-20688
/// review): each `*.safetensors` file's name, size and modification time, in name order, so
/// weights replaced at the same path never share a stored compressed prefix with the old ones.
fn snapshot_weights_identity(dir: &Path) -> String {
    let mut files = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|extension| extension == "safetensors")
        })
        .map(|entry| {
            let metadata = entry.metadata().ok();
            let modified = metadata
                .as_ref()
                .and_then(|metadata| metadata.modified().ok())
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_nanos());
            format!(
                "{}:{}:{modified}",
                entry.file_name().to_string_lossy(),
                metadata.map_or(0, |metadata| metadata.len())
            )
        })
        .collect::<Vec<_>>();
    files.sort();
    files.join(";")
}

/// The KV cache one production generation runs on (sc-20679), decided before any K/V mutation.
enum KvPlan {
    /// The campaign observer and Glimmer's model-specific hybrid cache
    /// have their own formats outside the generic compressed KV report.
    Unreported,
    /// Dense, with the report (and its reason) the output carries.
    Dense(core_llm::KvCacheReport),
    /// The qualified compressed format and the provider's retained fused reader.
    Compressed {
        format: core_llm::KvCompressionFormat,
        reader: crate::primitives::CompiledKernelHandle,
    },
}

impl Decode for Decoder {
    fn make_cache(&self) -> Box<dyn KvCache> {
        match self {
            Decoder::Causal(m) => m.make_cache(),
            Decoder::Qwen35(m) => m.make_cache(),
        }
    }

    fn step(
        &self,
        input_ids: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> crate::error::Result<Array> {
        match self {
            Decoder::Causal(m) => m.step(input_ids, cache, offset),
            Decoder::Qwen35(m) => m.step(input_ids, cache, offset),
        }
    }
}

impl Decoder {
    /// The Qwen4 settings of a Qwen4 decoder.
    fn qwen4(&self) -> Option<&Qwen4Moe> {
        match self {
            Decoder::Qwen35(m) => m.config().qwen4.as_ref(),
            Decoder::Causal(_) => None,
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

    /// [`qwen4_request_bytes`] of this decoder, `0` for another family's.
    fn qwen4_request_bytes(&self, route: SpeculativeRoute, prompt: usize, new: u32) -> Option<u64> {
        match self {
            Decoder::Qwen35(m) if m.config().qwen4.is_some() => {
                let element = crate::primitives::nn::dtype_bytes(m.compute_dtype());
                qwen4_request_bytes(m.config(), element, route, prompt, new)
            }
            _ => Some(0),
        }
    }

    fn memory_geometry(&self) -> LlmMemoryGeometry {
        match self {
            Decoder::Causal(m) => {
                let c = m.config();
                let (kv_heads, head_dim) = causal_widest_kv_layer(c);
                let moe_extra = c.gemma4_moe().map_or(0, |g4| {
                    (g4.top_k_experts as u64).saturating_mul(g4.moe_intermediate_size.max(0) as u64)
                });
                LlmMemoryGeometry {
                    query_heads: c.num_heads.max(0) as u64,
                    kv_heads,
                    head_dim,
                    layers: c.num_layers as u64,
                    element_bytes: priced_compute_element_bytes(m.compute_dtype(), false),
                    score_element_bytes: EAGER_SCORE_ELEMENT_BYTES,
                    hidden_size: c.hidden_size as u64,
                    intermediate_size: (c.intermediate_size.max(0) as u64)
                        .saturating_add(moe_extra),
                    vocab_size: c.vocab_size as u64,
                    recurrent_bytes: 0,
                }
            }
            Decoder::Qwen35(m) => qwen35_memory_geometry(
                m.config(),
                priced_compute_element_bytes(m.compute_dtype(), m.is_prism()),
            ),
        }
    }

    /// Bytes a forward's promoted weight copies hold at once ([`promoted_weight_bytes`]), when
    /// the decoder's activations are wider than its weights ([`CausalLm::activations_promote`]);
    /// `Some(0)` otherwise.
    fn promoted_request_bytes(&self) -> Option<u64> {
        match self {
            Decoder::Causal(m) => match m.promoted_weight_elements() {
                Some((head, largest)) => promoted_weight_bytes(head, largest),
                None => Some(0),
            },
            Decoder::Qwen35(_) => Some(0),
        }
    }

    /// Select the request-memory contract matching the complete decoder implementation.
    fn workspace_contract(&self) -> MlxWorkspaceContract<'_> {
        match self {
            Decoder::Qwen35(m) if m.config().moe.is_none() => MlxWorkspaceContract::Qwen35 {
                config: m.config(),
                prism: m.is_prism(),
            },
            Decoder::Qwen35(m) if m.config().qwen4.is_some() => {
                MlxWorkspaceContract::Qwen4(m.config(), m.adapter_workspace_per_token)
            }
            // The MoE expert gather/scatter lifetime differs from the dense path below and has no
            // complete-model allocator calibration yet. Retain the safe eager estimate rather than
            // applying a dense-Qwen envelope to a different execution graph.
            Decoder::Qwen35(_) => MlxWorkspaceContract::Eager,
            Decoder::Causal(m) => {
                let c = m.config();
                if c.gemma4.is_some() {
                    MlxWorkspaceContract::Gemma4(c)
                } else if c.attn_logit_softcap.is_none() && !c.is_mla() {
                    MlxWorkspaceContract::Chunked
                } else {
                    MlxWorkspaceContract::Eager
                }
            }
        }
    }

    fn is_quantized(&self) -> bool {
        match self {
            Decoder::Causal(m) => m.is_quantized(),
            Decoder::Qwen35(m) => m.is_quantized(),
        }
    }

    fn stream_observation(&self) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match self {
            Decoder::Causal(m) => m.stream_observation(),
            Decoder::Qwen35(m) => m.stream_observation(),
        }
    }

    /// What the resident projections hold (SW-7200): the affine spec's bit width when they are
    /// quantized, dense when they are not, unknown for a quantized decoder with no affine spec
    /// (Prism).
    fn resident_quantization(&self) -> core_llm::ResidentQuantization {
        let (native, spec) = match self {
            Decoder::Causal(m) if m.glimmer_int4() => {
                return core_llm::ResidentQuantization::Bits(4)
            }
            Decoder::Causal(m) => (m.native_projections, m.resident_quant()),
            Decoder::Qwen35(m) => (m.native_projections, m.resident_quant()),
        };
        resident_quantization(
            self.is_quantized(),
            spec.filter(|_| !native).map(|q| q.bits),
        )
    }

    /// The decoder as the backend-neutral multimodal seam. Both backbones implement [`VlmDecode`]
    /// (the Qwen3.6 hybrid and the generic Qwen3-VL causal decoder), so the provider drives the
    /// image/video prefill + decode through this one trait object rather than forking on the concrete
    /// decoder type.
    fn as_vlm(&self) -> &dyn VlmDecode {
        match self {
            Decoder::Causal(m) => m.as_ref(),
            Decoder::Qwen35(m) => m.as_ref(),
        }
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

/// [`Decoder::memory_geometry`] of a Qwen3.5 decoder whose activations are priced at `element_bytes`.
fn qwen35_memory_geometry(c: &Qwen35Config, element_bytes: u64) -> LlmMemoryGeometry {
    let (attention, recurrent) = if c.sensenova_loop.is_some() || c.qwen4.is_some() {
        let full = (0..c.visit_count())
            .filter(|&i| !c.is_linear(c.physical(i)))
            .count();
        let recurrent_state = u64::from(c.linear_num_value_heads as u32)
            * c.linear_value_head_dim as u64
            * c.linear_key_head_dim as u64
            * 4;
        let conv_width = 2 * c.linear_num_key_heads * c.linear_key_head_dim
            + c.linear_num_value_heads * c.linear_value_head_dim;
        let conv_tail = (c.linear_conv_kernel_dim - 1) as u64 * conv_width as u64 * 2;
        (
            full,
            (c.visit_count() - full) as u64 * (conv_tail + recurrent_state),
        )
    } else {
        (
            c.num_layers,
            (c.num_layers as u64)
                .saturating_mul(c.linear_num_value_heads as u64)
                .saturating_mul(c.linear_value_head_dim as u64)
                .saturating_mul((c.linear_key_head_dim + c.linear_conv_kernel_dim) as u64)
                .saturating_mul(4),
        )
    };
    LlmMemoryGeometry {
        query_heads: c.num_heads.max(0) as u64,
        kv_heads: c.num_kv_heads.max(0) as u64,
        head_dim: c.head_dim.max(0) as u64,
        layers: attention as u64,
        element_bytes,
        score_element_bytes: EAGER_SCORE_ELEMENT_BYTES,
        hidden_size: c.hidden_size as u64,
        intermediate_size: c.intermediate_size as u64,
        vocab_size: c.vocab_size as u64,
        recurrent_bytes: recurrent,
    }
}

/// What Qwen4 adds to a request of `prompt` + `new` tokens: the residual streams beyond the first
/// (the shared estimate prices one as the hidden state) over the one piece of the prompt that is in
/// the decoder at a time, and the lookup and index state the cache keeps. On an MTP route also the
/// streams of every prompt token twice, because joining the pieces and shifting them by one token
/// each copy them.
fn qwen4_request_bytes(
    cfg: &Qwen35Config,
    element: u64,
    route: SpeculativeRoute,
    prompt: usize,
    new: u32,
) -> Option<u64> {
    let streams = cfg.qwen4.as_ref()?.residual_streams.count as u64;
    let row = (cfg.stream_width() as u64).checked_mul(element)?;
    let beyond_first = row - row / streams;
    let piece = prompt.min(crate::models::qwen35::qwen4::prefill_tokens() as usize);
    let prompt_rows = if route.is_mtp() { 2 * prompt as u64 } else { 0 };
    let keep = route.width() + 1;
    let tokens = prompt.checked_add(new as usize)?.checked_add(keep)?;
    (piece as u64)
        .checked_mul(beyond_first.checked_mul(8)?)?
        .checked_add(row.checked_mul(prompt_rows)?)?
        .checked_add(cfg.qwen4_state_bytes(element, tokens, keep, route.is_mtp())?)
}

/// What a load of the snapshot in `source` leaves free before it takes anything optional: nothing for
/// another family than Qwen4, and for that what describing a picture needs.
fn working_room(
    source: &Path,
    adapter: Option<&core_llm::adapter::ValidatedLlmAdapter>,
) -> CoreResult<u64> {
    match read_config_value(source) {
        Ok(config) if matches!(Qwen4Moe::from_config(&config), Ok(Some(_))) => {
            let facts = crate::load_memory::SnapshotFacts::read(source)?;
            let has_encoder = config.get("vision_config").is_some_and(|v| v.is_object())
                && facts.stores("model.visual.patch_embed.proj.weight");
            describe_bytes(&config, has_encoder, adapter)
        }
        _ => Ok(0),
    }
}

/// Whether a request's prompt has to wait until macOS has the memory of its vision encoder back.
///
/// Admission prices the larger of the two, but the Metal driver returns a buffer up to 1.25 s after MLX
/// gave it up. A picture of 1,008 tokens had 0.88 GiB outstanding right after the encoder on the published
/// q4 model (run 47467767276). That matters only where there is no room for both.
fn waits_for_the_encoder(required: u64, vision_workspace: u64, available: u64) -> bool {
    vision_workspace > 0 && required.saturating_add(vision_workspace) > available
}

/// Wait until the process holds what it did before the encoder ran, and the `rows` that made, or until
/// the request is cancelled, at most as long as [`footprint::wait_until_at_most`] does.
fn wait_for_encoder_memory(
    read: &mut dyn FnMut() -> u64,
    held_before: u64,
    rows: u64,
) -> Result<(), crate::error::Error> {
    use crate::decode::cancel::check_prefill;
    footprint::wait_until_at_most(
        &mut || check_prefill().map_or(0, |()| read()),
        held_before
            .saturating_add(rows)
            .saturating_add(MATERIALIZE_PACE_SLACK_BYTES),
    );
    check_prefill()
}

/// What the load of a snapshot needs ([`LlamaProvider::load_memory_estimate`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadMemoryEstimate {
    /// With everything the snapshot holds.
    pub required_bytes: u64,
    /// Without its MTP head, for a Qwen4 snapshot that has one.
    pub without_mtp_head_bytes: Option<u64>,
    /// What the load leaves free for a request, or else loads without the head. Zero for another family.
    pub working_room_bytes: u64,
}

/// What describing a picture needs on the Qwen4 model `config` describes, once it is loaded: the
/// price of a request with a photograph of a megapixel and a few thousand prompt tokens
/// ([`LlamaProvider::speculative_request_bytes`]). Without an encoder in the snapshot
/// (`has_encoder`), that of the tokens alone.
fn describe_bytes(
    config: &serde_json::Value,
    has_encoder: bool,
    adapter: Option<&core_llm::adapter::ValidatedLlmAdapter>,
) -> CoreResult<u64> {
    let cfg = Qwen35Config::from_json(config).map_err(to_core)?;
    let workspace = adapter
        .map_or(Some(0), |a| cfg.adapter_workspace_per_token(a))
        .ok_or_else(|| CoreError::Load("adapter workspace geometry overflow".into()))?;
    let vision = has_encoder
        .then(|| Qwen35VisionConfig::from_json(config).map_err(to_core))
        .transpose()?;
    let encoding = vision.map_or(Some(0), |vision| {
        let side = core_llm::DESCRIBED_PICTURE_SIDE;
        let patches = (side / vision.patch_size.max(1) as usize).pow(2);
        let merged = vision.spatial_merge_size.max(1) as usize;
        let pixels = (side * side * 12) as u64;
        vision_workspace_bytes(&vision, patches / (merged * merged), pixels, patches)
    });
    let (prompt, new) = core_llm::DESCRIBE_REQUEST_TOKENS;
    let element = priced_compute_element_bytes(crate::models::qwen35::compute(), false);
    encoding
        .and_then(|encoding| {
            estimate_mlx_request_bytes(
                prompt,
                new,
                qwen35_memory_geometry(&cfg, element),
                encoding,
                0,
                MlxWorkspaceContract::Qwen4(&cfg, workspace),
            )
        })
        .zip(qwen4_request_bytes(
            &cfg,
            element,
            SpeculativeRoute::Plain,
            prompt,
            new,
        ))
        .and_then(|(shared, qwen4)| shared.checked_add(qwen4))
        .ok_or_else(|| CoreError::Load("the model's request price overflows".into()))
}

/// The Qwen-VL vision side of the provider: the ViT tower, the image preprocessor, and the
/// multimodal token ids needed to expand placeholders and assign M-RoPE positions. Present when the
/// loaded `qwen3_5` (Qwen3.6) or `qwen3_vl` (Qwen3-VL) checkpoint carries `model.visual.*`. The two
/// share the identical Qwen3-VL ViT tower (`Qwen3VLVisionModel == Qwen35VisionModel`); only the
/// decoder prefill differs ([`Decoder::Qwen35`] vs [`Decoder::Causal`]).
struct Qwen35Vision {
    tower: VisionTower,
    processor: Qwen35ImageProcessor,
    vision_start_token_id: Option<i32>,
    image_token_id: i32,
    /// The `<|video_pad|>` placeholder token id (151656 for Qwen3-VL) — the per-frame video
    /// placeholder the processor expands to `frame_seqlen` copies.
    video_token_id: i32,
    spatial_merge_size: i32,
}

impl Qwen35Vision {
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
        let mut largest_frame = 0usize;
        for image in images {
            let (h, w) = self
                .processor
                .smart_resize(image.height as usize, image.width as usize)
                .map_err(|e| to_core(e.into()))?;
            largest_frame = largest_frame.max((h / patch) * (w / patch));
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
            largest_frame = largest_frame.max((h / patch) * (w / patch));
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
        let workspace = vision_workspace_bytes(cfg, tokens, pixels, largest_frame)
            .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
        let required = self
            .tower
            .load_bytes()
            .checked_add(workspace)
            .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
        Ok((tokens, required))
    }

    /// Encode one image to its merged patch rows `[n_tokens, hidden]` (the merger output is already
    /// the language hidden size — no separate projector), the per-tap **DeepStack** feature sets
    /// (each `[n_tokens, hidden]`, one per `deepstack_visual_indexes` tap), plus the image's
    /// `grid_thw` (`[1, h, w]` in patch units). `n_tokens = (grid_h/merge)·(grid_w/merge)` is the
    /// placeholder expansion count.
    fn encode(&self, img: &ImageRef) -> CoreResult<(Array, Vec<Array>, [i32; 3])> {
        let (pixels, grid) = self
            .processor
            .preprocess(&img.pixels, img.width as usize, img.height as usize)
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
    /// modality-agnostic — it processes the `grid_t` temporal patches as a block-diagonal-masked
    /// frame sequence exactly like multiple images — so this reuses `forward_within`. The
    /// per-frame timestamp tokens are rendered separately (Text–Timestamp Alignment); here we only
    /// produce the visual features and the grid.
    fn encode_video(&self, video: &VideoRef) -> CoreResult<(Array, Vec<Array>, [i32; 3])> {
        let frames: Vec<(&[u8], usize, usize)> = video
            .frames
            .iter()
            .map(|f| (f.pixels.as_slice(), f.width as usize, f.height as usize))
            .collect();
        let (pixels, grid) = self.processor.preprocess_video(&frames).map_err(to_core)?;
        let out = self
            .tower
            .get()?
            .forward_within(&pixels, &[grid], self.tower.attention_scores())
            .map_err(to_core)?;
        Ok((out.pooler_output, out.deepstack_features, grid))
    }
}

/// What encoding `tokens` visual tokens needs beside the tower, with the `pixels` bytes they are made
/// of, when the largest frame has `largest_frame` patches. `None` on overflow.
fn vision_workspace_bytes(
    cfg: &Qwen35VisionConfig,
    tokens: usize,
    pixels: u64,
    largest_frame: usize,
) -> Option<u64> {
    let dim = |n: i32| n.max(0) as u64;
    let activations = (tokens as u64)
        .checked_mul(dim(cfg.hidden_size))?
        .checked_mul((cfg.depth + cfg.deepstack_visual_indexes.len() + 2) as u64)?
        .checked_mul(4)?;
    // The tower attends over unmerged patches, not the merged language tokens.
    // Pricing all frames together is conservative even when attention is frame-local.
    let merge = cfg.spatial_merge_size.max(1) as u64;
    let patches = (tokens as u64).checked_mul(merge)?.checked_mul(merge)?;
    let mut attention = patches
        .checked_mul(patches)?
        .checked_mul(dim(cfg.num_heads))?
        .checked_mul(12)?
        .min(vision_attention_bytes(cfg, largest_frame)?);
    if let Some(cap) = crate::models::qwen35::qwen4::SmallPieces::vision_attn_scores_cap() {
        let row = (largest_frame as u64).checked_mul(dim(cfg.num_heads))?;
        let capped = row.max(cap as u64).checked_mul(12)?;
        attention = attention.min(capped);
    }
    let mlp = patches
        .checked_mul(dim(cfg.intermediate_size))?
        .checked_mul(12)?;
    pixels
        .checked_add(activations)?
        .checked_add(attention)?
        .checked_add(mlp)
}

/// Shared transient attention tile + command-buffer-window pricing for vision towers attending
/// over `batch` concurrent frames of `largest_frame` patches each.
fn batched_vision_attention_bytes(
    batch: usize,
    largest_frame: usize,
    query_heads: i32,
    kv_heads: i32,
    head_dim: i32,
) -> Option<u64> {
    let heads = u64::try_from(query_heads).ok()?;
    let kv_heads = u64::try_from(kv_heads).ok()?;
    let head_dim = u64::try_from(head_dim).ok()?;
    let batch = u64::try_from(batch.max(1)).ok()?;
    let tile = prefill_attention_tile_bytes(
        u64::try_from(largest_frame).ok()?,
        heads,
        kv_heads,
        head_dim,
        EAGER_SCORE_ELEMENT_BYTES,
    )?
    .checked_mul(batch)?;
    tile.checked_add(
        MLX_EVAL_BUFFER_WINDOW.checked_mul(MLX_MAX_BUFFER_BYTES.checked_add(tile / 3)?)?,
    )
}

/// Scores a Qwen-VL vision tower holds at once. It attends within one frame at a time, in the tiles
/// `sdpa` cuts a frame into: one tile being computed, and what MLX's window of command buffers keeps
/// of the ones before it.
fn vision_attention_bytes(cfg: &Qwen35VisionConfig, largest_frame: usize) -> Option<u64> {
    batched_vision_attention_bytes(
        1,
        largest_frame,
        cfg.num_heads,
        cfg.num_heads,
        cfg.head_dim(),
    )
}

/// Peak workspace required by [`crate::models::Gemma4VisionTower`] alongside `total_pixels` input
/// bytes and `total_soft_tokens` retained projected rows, when the heaviest encoder chunk runs
/// `chunk_batch` concurrent frames of `chunk_frame_patches` unpooled patches each.
fn gemma4_vision_workspace_bytes(
    cfg: &core_llm::gemma4::Gemma4VisionConfig,
    text_hidden_size: i32,
    total_soft_tokens: usize,
    total_pixels: u64,
    chunk_batch: usize,
    chunk_frame_patches: usize,
) -> Option<u64> {
    let dim = |n: i32| u64::try_from(n.max(0)).ok();
    let batch = u64::try_from(chunk_batch.max(1)).ok()?;
    let frame_patches = u64::try_from(chunk_frame_patches).ok()?;
    let chunk_patches = batch.checked_mul(frame_patches)?;
    let checkpoint_depth = (cfg
        .num_hidden_layers
        .min(crate::models::gemma4_vision::ENCODER_CHECKPOINT_STRIDE)
        + 2) as u64;
    // Residual/activation tensors live across one checkpoint window, plus retained projected rows.
    let encoder_activations = chunk_patches
        .checked_mul(dim(cfg.hidden_size)?)?
        .checked_mul(checkpoint_depth)?
        .checked_mul(4)?;
    let retained_projected = (total_soft_tokens as u64)
        .checked_mul(dim(text_hidden_size)?)?
        .checked_mul(4)?;
    let activations = encoder_activations.checked_add(retained_projected)?;

    let raw_scores = batch
        .checked_mul(frame_patches)?
        .checked_mul(frame_patches)?
        .checked_mul(dim(cfg.num_attention_heads)?)?
        .checked_mul(12)?;
    let tiled_attn = batched_vision_attention_bytes(
        chunk_batch.max(1),
        chunk_frame_patches,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    )?;
    let attention = raw_scores.min(tiled_attn);

    let mlp = chunk_patches
        .checked_mul(dim(cfg.intermediate_size)?)?
        .checked_mul(12)?;

    total_pixels
        .checked_add(activations)?
        .checked_add(attention)?
        .checked_add(mlp)
}

#[allow(clippy::too_many_arguments)]
fn gemma4_vision_admission_for_config(
    vcfg: &core_llm::Gemma4VisionConfig,
    tokens: crate::models::Gemma4VisionTokens,
    text_hidden_size: i32,
    tokenizer: &Tokenizer,
    req: &TextLlmRequest,
    prompt_ids: &[i32],
    images: &[&ImageRef],
    videos: &[&VideoRef],
) -> CoreResult<(usize, u64)> {
    if images.is_empty() && videos.is_empty() {
        return Ok((prompt_ids.len(), 0));
    }
    let (img_budget, vid_budget) = LlamaProvider::gemma4_vision_budgets(req, vcfg);
    let space_len = tokenizer.encode(" ", false)?.len();
    let mut visual_tokens = 0usize;
    let mut total_soft_tokens = 0usize;
    let mut total_pixels = 0u64;
    let mut peak_transient = 0u64;

    let pixel_bytes_for = |geom: crate::models::Gemma4VisionGeometry| -> Option<u64> {
        (geom.target_height as u64)
            .checked_mul(geom.target_width as u64)?
            .checked_mul(12)
    };

    for &img in images {
        let geom = crate::models::soft_token_geometry(
            img.width as usize,
            img.height as usize,
            vcfg,
            img_budget,
        )
        .map_err(to_core)?;
        visual_tokens = visual_tokens
            .checked_add(2 + geom.num_soft_tokens())
            .ok_or_else(|| CoreError::InvalidRequest("expanded prompt geometry overflow".into()))?;
        total_soft_tokens = total_soft_tokens
            .checked_add(geom.num_soft_tokens())
            .ok_or_else(|| CoreError::InvalidRequest("expanded prompt geometry overflow".into()))?;
        total_pixels = pixel_bytes_for(geom)
            .and_then(|b| total_pixels.checked_add(b))
            .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
        let chunk_ws =
            gemma4_vision_workspace_bytes(vcfg, text_hidden_size, 0, 0, 1, geom.num_patches())
                .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
        peak_transient = peak_transient.max(chunk_ws);
    }

    for &vid in videos {
        if tokens.video_token_id.is_none() {
            return Err(CoreError::Unsupported(
                "[mlx-llama] Gemma 4: this checkpoint declares no `video_token_id`".into(),
            ));
        }
        let Some(first) = vid.frames.first() else {
            return Err(CoreError::InvalidRequest("video has no frames".into()));
        };
        let same_size = vid
            .frames
            .iter()
            .all(|f| f.width == first.width && f.height == first.height);
        let mut max_frame_patches = 0usize;
        for (frame_idx, (frame, &ts)) in vid.frames.iter().zip(&vid.timestamps).enumerate() {
            let geom = crate::models::soft_token_geometry(
                frame.width as usize,
                frame.height as usize,
                vcfg,
                vid_budget,
            )
            .map_err(to_core)?;
            let ts_len = gemma4_timestamp_tokens_with(tokenizer, ts)?.len();
            let sep = usize::from(frame_idx > 0) * space_len;
            visual_tokens = visual_tokens
                .checked_add(sep + ts_len + 2 + geom.num_soft_tokens())
                .ok_or_else(|| {
                    CoreError::InvalidRequest("expanded prompt geometry overflow".into())
                })?;
            total_soft_tokens = total_soft_tokens
                .checked_add(geom.num_soft_tokens())
                .ok_or_else(|| {
                    CoreError::InvalidRequest("expanded prompt geometry overflow".into())
                })?;
            total_pixels = pixel_bytes_for(geom)
                .and_then(|b| total_pixels.checked_add(b))
                .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
            max_frame_patches = max_frame_patches.max(geom.num_patches());
        }
        let chunk_batch = if same_size {
            vid.frames
                .len()
                .min(crate::models::gemma4_vision::VIDEO_FRAME_CHUNK)
        } else {
            1
        };
        let chunk_ws = gemma4_vision_workspace_bytes(
            vcfg,
            text_hidden_size,
            0,
            0,
            chunk_batch,
            max_frame_patches,
        )
        .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
        peak_transient = peak_transient.max(chunk_ws);
    }

    let retained_projected = (total_soft_tokens as u64)
        .checked_mul(u64::try_from(text_hidden_size.max(0)).unwrap_or(0))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;
    let workspace = total_pixels
        .checked_add(retained_projected)
        .and_then(|n| n.checked_add(peak_transient))
        .ok_or_else(|| CoreError::InvalidRequest("visual workspace overflow".into()))?;

    let replaced = prompt_ids
        .iter()
        .filter(|&&id| id == tokens.image_token_id || Some(id) == tokens.video_token_id)
        .count();
    let admitted_prompt = prompt_ids
        .len()
        .checked_sub(replaced)
        .and_then(|n| n.checked_add(visual_tokens))
        .ok_or_else(|| CoreError::InvalidRequest("expanded prompt geometry overflow".into()))?;
    Ok((admitted_prompt, workspace))
}

fn gemma4_timestamp_tokens_with(
    tokenizer: &Tokenizer,
    timestamp_secs: f32,
) -> CoreResult<Vec<i32>> {
    let secs = timestamp_secs.max(0.0).floor() as u64;
    let label = format!("{:02}:{:02} ", secs / 60, secs % 60);
    tokenizer
        .encode(&label, false)
        .map(|ids| ids.into_iter().map(|id| id as i32).collect())
}

/// The prepared multimodal prefill: the image-token-expanded prompt ids, the decoder input embeds
/// with image features spliced in, the interleaved M-RoPE position rows + delta, the per-position
/// visual mask (`true` at image-token positions), and the per-tap DeepStack feature sets fused into
/// the first decoder layers.
struct MultimodalPrefill {
    expanded_ids: Vec<i32>,
    embeds: Array,
    positions: (Vec<i32>, Vec<i32>, Vec<i32>, i32),
    visual_pos_mask: Vec<bool>,
    deepstack: Vec<Array>,
}

/// Gemma 4's prepared multimodal prefill: the marker-expanded prompt ids and the decoder input
/// embeds with vision / audio feature rows spliced onto the soft-token positions.
///
/// Deliberately *not* [`MultimodalPrefill`]: Gemma 4 has no M-RoPE, no positional compression, and
/// no DeepStack taps, so there is no `mrope_delta` to shift the continuation by and no per-position
/// visual mask to build. Reusing the Qwen-VL struct would mean carrying four fields that mean
/// nothing here.
struct Gemma4Prefill {
    expanded_ids: Vec<i32>,
    embeds: Array,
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

/// Gemma 4's loaded multimodal front-ends.
struct Gemma4Runtime {
    mm: Gemma4Mm,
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
fn uses_gemma4_placeholder_substitution(
    gemma4_loaded: bool,
    arch: Architecture,
    messages: &[Message],
) -> bool {
    gemma4_loaded
        && arch != Architecture::Gemma4
        && (!collect_images(messages).is_empty() || !collect_audio(messages).is_empty())
}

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
                        "[mlx-llama] Gemma 4: video input is not supported by this provider (no \
                         frame-sampling path); send frames as individual images"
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
/// per-frame Text–Timestamp-Alignment string `<{t} seconds><|vision_start|><|video_pad|><|vision_end|>`
/// (one `video_pad` per frame, each expanded to `frame_seqlen` after tokenizing). Keeps the core-llm
/// template contract image/video-free.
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
                .map(|c| -> CoreResult<Content> {
                    match c {
                        Content::Image(_) => Ok(Content::text(IMAGE_PLACEHOLDER)),
                        Content::Video(v) => {
                            v.validate().map_err(CoreError::InvalidRequest)?;
                            Ok(Content::text(video_placeholder_text(v, temporal_patch_size)))
                        }
                        Content::Text(t) => Ok(Content::Text(t.clone())),
                        // The Qwen-VL path has no audio projector, and this provider's
                        // `supports_audio` is false for every Qwen checkpoint, so `validate`
                        // rejects an audio-carrying request before substitution. Erroring here
                        // rather than dropping the block means that if that invariant ever breaks,
                        // the request fails loudly instead of being answered from its text alone.
                        Content::Audio(_) => Err(CoreError::Unsupported(
                            "[mlx-llama] the Qwen-VL path carries no audio; an audio block reached \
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

/// A generic Llama provider implementing [`core_llm::TextLlm`].
pub struct LlamaProvider {
    descriptor: TextLlmDescriptor,
    /// Architecture parsed from the loaded snapshot. Campaign receipts use this product-owned
    /// identity instead of trusting the matrix row's caller-authored family label.
    #[cfg_attr(not(feature = "campaign"), allow(dead_code))]
    architecture: Architecture,
    #[cfg_attr(not(feature = "campaign"), allow(dead_code))]
    campaign_family: Option<&'static str>,
    /// The compressed-KV qualification family (sc-20679). Only a snapshot load names it, and only
    /// for a checkpoint whose config is a measured row's exact architecture
    /// ([`core_llm::qualified_kv_model_family`], sc-20688 review); [`Self::from_parts`] cannot
    /// tell a Llama checkpoint from a Mistral or dense Qwen2 one sharing its decoder, so it has
    /// none.
    kv_family: Option<core_llm::KvModelFamily>,
    model: Decoder,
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
    /// (`Gemma4Unified`) checkpoint that actually ships them (sc-18772). Independent of
    /// [`vision`](Self::vision): Gemma 4 does not use the Qwen-VL ViT/M-RoPE/DeepStack machinery at all.
    gemma4: Option<Gemma4Runtime>,
    /// Canonical Gemma 4 ViT vision tower + projector (`model.vision_tower.*` +
    /// `model.embed_vision.*`), present iff this is a [`Architecture::Gemma4`] checkpoint that
    /// ships them (SW-7406).
    gemma4_vision: Option<crate::models::Gemma4VisionTower>,
    glimmer: Option<Box<glimmer::Runtime>>,
    /// Campaign-only prefix cache; ordinary serving never consults this state.
    #[cfg_attr(not(feature = "campaign"), allow(dead_code))]
    campaign_prefix_cache: RefCell<Option<crate::decode::PrefixCache>>,
    /// At most two OWNED stream handles: load CPU and actual last execution.
    /// Fencing these orders execution; it does not evict model/cache ownership.
    execution_fence: core_llm::text_llm::OwnedExecutionFence<mlx_rs::Stream>,
    /// The chat template's `date_string` kwarg. `None` (every production load) keeps the
    /// template's own dating — `strftime_now`, the current date, on Llama 3.2. Only
    /// [`Self::load_for_campaign`] pins it ([`crate::campaign::CAMPAIGN_CHAT_TEMPLATE_DATE_STRING`])
    /// so a campaign's rendered prompts never depend on the day the row runs.
    campaign_template_date: Option<&'static str>,
    /// The retained fused compressed-KV reader (sc-20679), built on the first request the
    /// qualification table admits and reused by every later one; `Err` is the build failure each
    /// such request then reports as [`core_llm::KvCacheFallbackReason::ReaderUnavailable`].
    kv_reader: OnceCell<Result<crate::primitives::CompiledKernelHandle, String>>,
    /// The loaded checkpoint's name for compressed-cache keying (its load source; empty for a
    /// provider assembled from parts, which then never shares compressed pages).
    kv_model_name: String,
    /// Dense Prism `vision_tower.*` tensors retained verbatim for the native multimodal adapter.
    /// Text loading must not discard them merely because sc-23937 constructs only the decoder.
    _prism_vision_weights: Option<Weights>,
    /// The cross-turn prefix cache (sc-24437): one per loaded model, every decoder family, under
    /// the byte budget [`load`](Self::load) admitted.
    prefix: RefCell<PrefixCache>,
    /// The resident draft model for `draft_model` speculation (sc-24436), present iff the load
    /// named a compatible one ([`LoadSpec::draft_source`]); `draft_model` is advertised exactly
    /// then. A second decoder with its own cache per request, driven as a proposer by the engine.
    draft: Option<ResidentDraft>,
    /// The resident Google Gemma 4 assistant draft (SW-7411), sharing the target's KV cache.
    assistant_draft: Option<ResidentGemma4Assistant>,
    /// The resident block draft for `block_draft` speculation (SW-F360), present iff the load's
    /// [`LoadSpec::draft_source`] names a block-draft checkpoint (its `architectures`) that fits
    /// this target; `block_draft` is advertised exactly then.
    block_draft: Option<ResidentBlockDraft>,
    /// What the load settled: the requested weight format, what became of a named draft
    /// (resident, or refused with the reason), the prefix cache's admitted budget, and every other
    /// optional accelerator — the companion MTP head (sc-24444) — requested but not attached,
    /// named in `fallbacks`. Read through [`TextLlm::load_report`].
    load_report: core_llm::LoadReport,
    /// Defaults-table mode (`off` | `auto`) used when a request leaves `prefix_checkpoints` unset.
    prefix_checkpoints_default: PrefixCheckpointMode,
    /// The speculative option a request that leaves it unset runs with (E5, sc-24446): the MLX
    /// defaults-table row ([`core_llm::defaults::MLX`]) unless
    /// [`set_speculative_default`](LlamaProvider::set_speculative_default) overrides it.
    speculative_default: core_llm::Speculative,
    /// Validated external PEFT LoRA adapter identity bound to this provider, or `None` for
    /// unadapted base execution (SW-F382).
    adapter_identity: Option<core_llm::adapter::AdapterIdentity>,
    /// Snapshot-observed base checkpoint and template identity used when capturing native RL
    /// policy traces (`SW-7298`). `None` for non-Qwen architectures or `from_parts` loads without
    /// snapshot files.
    observed_policy: Option<core_llm::ObservedBasePolicy>,
    /// Component residency policy bound at load time (`SW-7429` / `OPT-2`).
    offload_policy: core_llm::OffloadPolicy,
}

/// A resident Gemma 4 assistant draft (`Gemma4AssistantForCausalLM`, SW-7411).
struct ResidentGemma4Assistant {
    draft: Gemma4AssistantDraft,
    report: core_llm::DecodeDraft,
    context: usize,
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

/// A block draft resident beside its Qwen35 target (SW-F360).
struct ResidentBlockDraft {
    model: crate::models::BlockDraft,
    /// Optional quantized draft-only shadow `lm_head` over a dense BF16 target's head (SW-7353 AC2).
    shadow_head: Option<crate::primitives::projection::Projection>,
    /// What the decode report names it by (E8).
    report: core_llm::DecodeDraft,
}

/// A named draft's load bytes: a Gemma 4 assistant (`gemma4_assistant`, SW-7411), a block draft
/// (its `architectures`, SW-F360) priced by the shared
/// [`core_llm::BlockDraftConfig::load_bytes_with_shadow_head`] at its requested precision (plus
/// any dense-target quantized shadow `lm_head`) — its group-by-group load
/// ([`crate::models::BlockDraft::load`]) plus that load's pacing slack — any other draft by the
/// ordinary load estimate.
fn draft_required_bytes(spec: &LoadSpec) -> CoreResult<u64> {
    let dir = spec.source_path();
    if is_gemma4_assistant_dir(dir) {
        let bytes = Gemma4AssistantConfig::required_bytes_for_dir(dir)
            .map_err(|e| CoreError::Load(e.to_string()))?;
        return Ok(bytes.saturating_add(MATERIALIZE_PACE_SLACK_BYTES));
    }
    if core_llm::BlockDraftFormat::of_dir(dir).is_none() {
        return crate::load_memory::required_bytes(spec);
    }
    let refused = |e: core_llm::BlockDraftRefusal| CoreError::Load(e.to_string());
    let cfg = core_llm::BlockDraftConfig::read(dir).map_err(refused)?;
    let precision =
        core_llm::BlockDraftPrecision::from_request(spec.draft_quantize).map_err(refused)?;
    let shadow =
        core_llm::BlockDraftPrecision::from_shadow_head_request(spec.draft_lm_head_quantize)
            .map_err(refused)?;
    let effective_shadow = spec.quantize.is_none().then_some(shadow).flatten();
    // When `vocab_size > BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS`, `build_draft_shadow_lm_head`
    // materializes per-chunk quantized arrays and concatenates them into the resident shadow head
    // before dropping the chunks, briefly holding a second copy on unified memory.
    let chunk_concat_transient = if cfg.vocab_size > core_llm::BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS {
        cfg.shadow_lm_head_resident_bytes(effective_shadow)
    } else {
        0
    };
    Ok(cfg
        .load_bytes_with_shadow_head(precision, effective_shadow)
        .saturating_add(chunk_concat_transient)
        + MATERIALIZE_PACE_SLACK_BYTES)
}

/// What a load does with its named draft model (sc-24436), decided before any weight is read.
enum DraftPlan {
    /// No draft named.
    None,
    /// Admitted beside the target: load it from this spec.
    Load(Box<LoadSpec>),
    /// Refused before loading (unpriceable, or no room beside the target).
    Refused(DraftReport),
}

impl DraftPlan {
    /// Price a named draft beside the target (E7): its load estimate is admitted together with
    /// the target's. `Err` only when the target alone does not fit — a draft never fails the load
    /// (E2); a draft that cannot be priced or does not fit beside the target is refused by name.
    fn admit(spec: &LoadSpec, target_required: u64, available: u64) -> CoreResult<Self> {
        Self::admit_source(
            spec,
            spec.draft_source.as_deref(),
            target_required,
            available,
        )
    }

    fn admit_source(
        spec: &LoadSpec,
        source: Option<&str>,
        target_required: u64,
        available: u64,
    ) -> CoreResult<Self> {
        let Some(source) = source else {
            core_llm::admit_load_memory(target_required, available)?;
            return Ok(DraftPlan::None);
        };
        let draft_spec = draft_load_spec(spec, source);
        let draft_required = match draft_required_bytes(&draft_spec) {
            Ok(bytes) => bytes,
            Err(e) => {
                core_llm::admit_load_memory(target_required, available)?;
                return Ok(DraftPlan::Refused(DraftReport::refused(
                    source,
                    core_llm::draft_unpriced_refusal(e),
                )));
            }
        };
        Ok(
            match core_llm::admit_draft_load(target_required, draft_required, available)? {
                None => DraftPlan::Load(Box::new(draft_spec)),
                Some(why) => DraftPlan::Refused(DraftReport::refused(source, why)),
            },
        )
    }
}

/// The load spec of a named draft: its own source, text-only, at the target's load-time tier
/// (a quantization tier covers every model the load makes resident) and naming no draft itself.
fn draft_load_spec(spec: &LoadSpec, source: &str) -> LoadSpec {
    LoadSpec {
        source: source.to_string(),
        quantize: spec.quantize,
        cuda_graphs: spec.cuda_graphs,
        // A draft keeps no cross-turn prefix cache of its own (sc-24437), and no companion head.
        prefix_cache_bytes: Some(0),
        // A block draft's own precision (SW-F360 E8) and shadow head tier (SW-7353) travel with its spec.
        draft_quantize: spec.draft_quantize,
        draft_lm_head_quantize: spec.draft_lm_head_quantize,
        cancel: spec.cancel.clone(),
        ..Default::default()
    }
}

/// The same Qwen3.5/3.8 decoder appears under `model.language_model` in VLM snapshots and
/// directly under `model` in text-only finetunes. Reject ambiguous or incomplete layouts.
fn qwen35_dense_prefix(has_key: impl Fn(&str) -> bool) -> CoreResult<&'static str> {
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

/// The MLX projection format of a load-time quantization tier. NVFP4 is a CUDA sm_120
/// capability (sc-24135): refused by name, never substituted.
pub(crate) fn quant_spec(quantize: Quantize) -> CoreResult<QuantSpec> {
    match quantize {
        Quantize::Q4 => Ok(QuantSpec::q4()),
        Quantize::Q8 => Ok(QuantSpec::q8()),
        Quantize::Nvfp4 => Err(CoreError::Unsupported(
            "nvfp4: NVFP4 projections need a CUDA device with compute capability >= sm_120; the \
             MLX backend has no NVFP4 GEMM"
                .into(),
        )),
    }
}

/// Materialize a lazily built decoder group by group ([`Weights::materialize_groups`]) and
/// refuse the load if any source it read went unconsumed (sc-24446): such a source is held
/// resident beside the model, outside what `load_memory::required_bytes` prices — an
/// enumeration gap in the decoder's `param_groups`, never a property of the checkpoint.
fn materialize_decoder(weights: &mut Weights, groups: &[Vec<Array>]) -> CoreResult<()> {
    let report = weights.materialize_groups(groups).map_err(to_core)?;
    if report.leftover > 0 {
        return Err(CoreError::Load(format!(
            "load materialization: {} source tensor(s) the decoder read were consumed by none of \
             its arrays; the load would hold them outside its admitted bound",
            report.leftover
        )));
    }
    Ok(())
}

/// The by-name refusal of a ModelOpt NVFP4 snapshot (SW-7099): MLX does not execute NVFP4, and a
/// ModelOpt checkpoint's projections are packed U8 codes, so it loads only a converted tier. A
/// missing or unreadable config is left to the loader's own error.
fn modelopt_refusal(dir: &Path) -> CoreResult<()> {
    let Some(config) = read_json(dir, "config.json") else {
        return Ok(());
    };
    if core_llm::glimmer::Config::recognizes(&config) {
        // packed::admit already checked this request's exact combination.
        core_llm::glimmer::source::Package::parse(&config)?;
        return Ok(());
    }
    match core_llm::modelopt::modelopt_nvfp4(&config) {
        Ok(None) => Ok(()),
        Ok(Some(_)) => Err(CoreError::Unsupported(
            core_llm::modelopt::dense_runtime_refusal("MLX"),
        )),
        Err(why) => Err(CoreError::Unsupported(why)),
    }
}

impl LlamaProvider {
    fn new_execution_fence() -> core_llm::text_llm::OwnedExecutionFence<mlx_rs::Stream> {
        core_llm::text_llm::OwnedExecutionFence::new(
            mlx_rs::Stream::cpu(),
            mlx_rs::Stream::task_local_or_default(),
        )
    }

    fn note_execution_stream(&self) -> crate::Result<()> {
        self.execution_fence.before_execution(
            mlx_rs::Stream::task_local_or_default(),
            crate::primitives::synchronize_stream,
        )
    }

    /// Frozen SC-20671 family identity for architectures that implement the campaign's contiguous
    /// cache controls. Other architectures fail closed instead of being mislabeled as Llama/Qwen.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_family(&self) -> CoreResult<&'static str> {
        self.campaign_family.ok_or_else(|| {
            CoreError::Unsupported(format!(
                "SC-20671 does not support loaded architecture {:?} as Llama or Qwen",
                self.architecture
            ))
        })
    }

    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_context_window(&self) -> CoreResult<u64> {
        let Decoder::Causal(model) = &self.model else {
            return Err(CoreError::Unsupported(
                "SC-20671 requires a causal decoder context window".into(),
            ));
        };
        u64::try_from(model.config().max_position_embeddings)
            .ok()
            .filter(|tokens| *tokens >= 1_024)
            .ok_or_else(|| {
                CoreError::Load(
                    "SC-20671 requires max_position_embeddings >= 1024 in loaded config".into(),
                )
            })
    }

    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_prompt_tokens(&self, prompt: &str) -> CoreResult<u64> {
        u64::try_from(self.tokenizer.encode(prompt, false)?.len())
            .map_err(|_| CoreError::Load("campaign prompt token count overflows u64".into()))
    }

    /// The `context_band` payload of at most `target` tokens (the coordinate's
    /// [`crate::campaign::family_band_target`]), which must fit the loaded window.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_context_band_measurement(
        &self,
        context_band: &str,
        target: u64,
    ) -> CoreResult<(String, u64, u64)> {
        if target > self.campaign_context_window()? {
            return Err(CoreError::Load(format!(
                "SC-20671 {context_band} target {target} exceeds the loaded window"
            )));
        }
        self.campaign_band_payload(context_band, target)
    }

    /// The multi-turn prompt-cache fixture's payload (contract v4): the band payload capped by
    /// [`crate::campaign::multi_turn_payload_target`], so turn 2 plus the full turn-2 forced
    /// continuation fits the native window. The row's coordinate operations keep the full band.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_multi_turn_payload(
        &self,
        context_band: &str,
        band: u64,
    ) -> CoreResult<(String, u64, u64)> {
        let context_window = self.campaign_context_window()?;
        let target = crate::campaign::multi_turn_payload_target(context_window, band)
            .map_err(CoreError::Load)?;
        self.campaign_band_payload(context_band, target)
    }

    /// The largest `context_band` payload of at most `target` tokens.
    #[cfg(feature = "campaign")]
    fn campaign_band_payload(
        &self,
        context_band: &str,
        target: u64,
    ) -> CoreResult<(String, u64, u64)> {
        let header = format!("SC20671-CONTEXT-BAND-{context_band}");
        let mut lower = 0usize;
        let mut upper = usize::try_from(target)
            .map_err(|_| CoreError::Load("campaign context target overflows usize".into()))?;
        while lower < upper {
            let midpoint = lower + (upper - lower).div_ceil(2);
            let candidate = format!("{header}{}", " context".repeat(midpoint));
            if self.campaign_prompt_tokens(&candidate)? <= target {
                lower = midpoint;
            } else {
                upper = midpoint - 1;
            }
        }
        let payload = format!("{header}{}", " context".repeat(lower));
        let observed_tokens = self.campaign_prompt_tokens(&payload)?;
        if observed_tokens < target / 2 || observed_tokens > target {
            return Err(CoreError::Load(format!(
                "context band {context_band} produced {observed_tokens} tokens for target {target}"
            )));
        }
        Ok((payload, target, observed_tokens))
    }

    /// Loaded decoder geometry for the receipt producer.  This is crate-private so a campaign
    /// cannot substitute JSON-provided head/layer values for the actual provider configuration.
    /// SC-20677 K/V capture: the loaded causal decoder the campaign decodes through, and the
    /// snapshot's own tokenizer. Only campaign families (Llama/Qwen3) are accepted.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_causal_decoder(&self) -> CoreResult<(&CausalLm, &Tokenizer)> {
        self.campaign_family()?;
        match &self.model {
            Decoder::Causal(model) => Ok((model, &self.tokenizer)),
            Decoder::Qwen35(_) => Err(CoreError::Unsupported(
                "SC-20677 K/V capture requires the causal campaign decoder".into(),
            )),
        }
    }

    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_geometry(&self) -> crate::decode::observe::ProductGeometry {
        let (query_heads, kv_heads, head_dimension, layers) = match &self.model {
            Decoder::Causal(model) => {
                let config = model.config();
                (
                    config.num_heads,
                    config.num_kv_heads,
                    config.head_dim,
                    config.num_layers,
                )
            }
            Decoder::Qwen35(model) => {
                let config = model.config();
                (
                    config.num_heads,
                    config.num_kv_heads,
                    config.head_dim,
                    if let Some(plan) = config.sensenova_loop {
                        plan.visits().filter(|&i| !config.is_linear(i)).count()
                    } else {
                        config.num_layers
                    },
                )
            }
        };
        crate::decode::observe::ProductGeometry {
            query_heads: query_heads.max(0) as u64,
            kv_heads: kv_heads.max(0) as u64,
            head_dimension: head_dimension.max(0) as u64,
            layers: layers as u64,
            // The product observer fills this from the first retained MLX key/value arrays.
            element_bytes: 0,
        }
    }

    /// Exercise real contiguous-cache prefix reuse on the loaded causal decoder.  Hybrid Qwen3.6
    /// has a distinct cache contract and is rejected here rather than being mislabeled as a
    /// successful contiguous-cache observation.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_prefix_reuse(&self, prompt: &str) -> CoreResult<u64> {
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        if ids.len() < 2 {
            return Err(CoreError::InvalidRequest(
                "campaign prefix-reuse prompt needs at least two tokens".into(),
            ));
        }
        let Decoder::Causal(model) = &self.model else {
            return Err(CoreError::Unsupported(
                "campaign prefix reuse is not implemented for the hybrid Qwen3.6 cache".into(),
            ));
        };
        let config = GenerationConfig {
            max_new_tokens: 1,
            seed: Some(0),
            ..Default::default()
        };
        let cancel = crate::decode::CancelFlag::new();
        let mut cache_slot = self.campaign_prefix_cache.borrow_mut();
        let cache =
            cache_slot.get_or_insert_with(|| crate::decode::PrefixCache::with_budget(u64::MAX));
        let mut sink = |_| {};
        crate::decode::generate_cached(model, &ids, &config, &cancel, &mut sink, cache)
            .map_err(to_core)?;
        crate::decode::generate_cached(model, &ids, &config, &cancel, &mut sink, cache)
            .map_err(to_core)?;
        if cache.stats().hits == 0 {
            return Err(CoreError::Load(
                "campaign prefix reuse did not produce a cache hit".into(),
            ));
        }
        u64::try_from(cache.stats().hits)
            .map_err(|_| CoreError::Load("campaign prefix hit count overflow".into()))
    }

    /// Seed the provider-owned prefix cache before a campaign opens its phase-local MLX peak
    /// window.  The observed cache-hit dispatch is deliberately separate so seed allocations and
    /// compile work cannot establish the peak used as measured prefill evidence.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_seed_prefix_reuse(&self, prompt: &str) -> CoreResult<f64> {
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        if ids.len() < 2 {
            return Err(CoreError::InvalidRequest(
                "campaign prefix-reuse prompt needs at least two tokens".into(),
            ));
        }
        let Decoder::Causal(model) = &self.model else {
            return Err(CoreError::Unsupported(
                "campaign prefix reuse is not implemented for the hybrid Qwen3.6 cache".into(),
            ));
        };
        let config = GenerationConfig {
            max_new_tokens: 1,
            seed: Some(0),
            ..Default::default()
        };
        let cancel = crate::decode::CancelFlag::new();
        let mut cache_slot = self.campaign_prefix_cache.borrow_mut();
        if cache_slot.is_some() {
            return Err(CoreError::InvalidRequest(
                "campaign prefix cache was already seeded".into(),
            ));
        }
        let mut cache = crate::decode::PrefixCache::with_budget(u64::MAX);
        let mut sink = |_| {};
        let dispatch_started = std::time::Instant::now();
        crate::decode::generate_cached(model, &ids, &config, &cancel, &mut sink, &mut cache)
            .map_err(to_core)?;
        let dispatch_elapsed_ms = dispatch_started.elapsed().as_secs_f64() * 1_000.0;
        if !dispatch_elapsed_ms.is_finite() || dispatch_elapsed_ms <= 0.0 {
            return Err(CoreError::Load(
                "campaign prefix seed produced no positive dispatch duration".into(),
            ));
        }
        *cache_slot = Some(cache);
        Ok(dispatch_elapsed_ms)
    }

    /// Execute only the cache-hit half of the real prefix-reuse path with campaign observation
    /// attached. The caller must seed before resetting the phase-local peak; this method proves a
    /// new hit and emitted token before its output can be used as coordinate evidence. A
    /// `compressed` arm imports the reused prefix into its compressed cache.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_prefix_reuse_observed(
        &self,
        prompt: &str,
        observer: &mut dyn crate::decode::observe::Observer,
        compressed: Option<&crate::decode::observe::CompressedKvArm>,
    ) -> CoreResult<(GenerationOutput, u64, u64)> {
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        if ids.len() < 2 {
            return Err(CoreError::InvalidRequest(
                "campaign prefix-reuse prompt needs at least two tokens".into(),
            ));
        }
        let Decoder::Causal(model) = &self.model else {
            return Err(CoreError::Unsupported(
                "campaign prefix reuse is not implemented for the hybrid Qwen3.6 cache".into(),
            ));
        };
        let config = GenerationConfig {
            max_new_tokens: 1,
            seed: Some(0),
            ..Default::default()
        };
        let cancel = crate::decode::CancelFlag::new();
        let mut cache_slot = self.campaign_prefix_cache.borrow_mut();
        let cache = cache_slot.as_mut().ok_or_else(|| {
            CoreError::InvalidRequest("campaign prefix cache was not seeded".into())
        })?;
        let before_hits = cache.stats().hits;
        let mut emitted = 0usize;
        let output = crate::decode::prefix::generate_cached_with_observer(
            model,
            &ids,
            &config,
            &cancel,
            &mut |event| emitted += usize::from(matches!(event, StreamEvent::Token { .. })),
            cache,
            None,
            None,
            Some(observer),
            compressed,
        )
        .map_err(to_core)?;
        let hits = cache.stats().hits;
        if hits <= before_hits || emitted == 0 {
            return Err(CoreError::Load(
                "campaign prefix reuse did not produce an observed cache hit and token".into(),
            ));
        }
        Ok((
            output,
            u64::try_from(hits)
                .map_err(|_| CoreError::Load("campaign prefix hit count overflow".into()))?,
            u64::try_from(ids.len())
                .map_err(|_| CoreError::Load("campaign prefix token count overflow".into()))?,
        ))
    }

    /// Drop campaign-only shared-prefix ownership before a post-request release sample. Ordinary
    /// serving has no access to this cache; campaign workers must not let it retain MLX arrays and
    /// then claim that request-scoped cache memory was released.
    /// The stop tokens every product generation of this provider ends on.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_stop_tokens(&self) -> &[i32] {
        &self.stop_tokens
    }

    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_release_cache_state(&self) {
        self.campaign_prefix_cache.borrow_mut().take();
    }

    /// Exercise the actual synchronous MLX batch decoder for the baseline's supported-batch arm.
    /// This is not emulated by serial `TextLlm` requests.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_supported_batch(&self, prompt: &str, batch: usize) -> CoreResult<u64> {
        if batch < 2 {
            return Err(CoreError::InvalidRequest(
                "campaign supported batch requires at least two rows".into(),
            ));
        }
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        let Decoder::Causal(model) = &self.model else {
            return Err(CoreError::Unsupported(
                "campaign supported batch is unavailable for the hybrid Qwen3.6 decoder".into(),
            ));
        };
        let requests = (0..batch)
            .map(|lane| BatchRequest {
                prompt_ids: ids.clone(),
                sampling: SamplingParams::default(),
                seed: Some(lane as u64),
                max_new_tokens: 2,
                stop_tokens: self.stop_tokens.clone(),
            })
            .collect::<Vec<_>>();
        let cancel = CancelFlag::new();
        let mut emitted = 0usize;
        let outputs = generate_batch(model, &requests, &cancel, &mut |_, event| {
            emitted += usize::from(matches!(event, StreamEvent::Token { .. }));
        })
        .map_err(to_core)?;
        if outputs.len() != batch || emitted == 0 {
            return Err(CoreError::InvalidRequest(
                "campaign batch produced no product tokens".into(),
            ));
        }
        Ok(outputs.len() as u64)
    }

    /// Run the actual batched decoder while the receipt observer is attached to its prefill and
    /// decode path.  Ordinary scheduling continues to call [`Self::campaign_supported_batch`].
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_supported_batch_observed(
        &self,
        prompt: &str,
        batch: usize,
        observer: &mut dyn crate::decode::observe::Observer,
    ) -> CoreResult<(Vec<GenerationOutput>, u64)> {
        if batch < 2 {
            return Err(CoreError::InvalidRequest(
                "campaign supported batch requires at least two rows".into(),
            ));
        }
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        let Decoder::Causal(model) = &self.model else {
            return Err(CoreError::Unsupported(
                "campaign supported batch is unavailable for the hybrid Qwen3.6 decoder".into(),
            ));
        };
        let requests = (0..batch)
            .map(|lane| BatchRequest {
                prompt_ids: ids.clone(),
                sampling: SamplingParams::default(),
                seed: Some(lane as u64),
                max_new_tokens: 2,
                stop_tokens: self.stop_tokens.clone(),
            })
            .collect::<Vec<_>>();
        let cancel = CancelFlag::new();
        let mut emitted = 0usize;
        let outputs = crate::decode::batch::generate_batch_with_observer(
            model,
            &requests,
            &cancel,
            &mut |_, event| emitted += usize::from(matches!(event, StreamEvent::Token { .. })),
            Some(observer),
        )
        .map_err(to_core)?;
        if outputs.len() != batch || emitted == 0 {
            return Err(CoreError::InvalidRequest(
                "campaign batch produced no observed product tokens".into(),
            ));
        }
        Ok((
            outputs,
            u64::try_from(ids.len())
                .map_err(|_| CoreError::Load("campaign batch token count overflow".into()))?,
        ))
    }

    /// Deliberately cancel after the first emitted product token, proving the decoder's cooperative
    /// cleanup path rather than recording a pre-cancelled no-op request. This uses a dedicated
    /// no-tools prompt: a valid tool-only response is intentionally lifted out of the content
    /// stream, so reusing a structured-output fixture would never trigger a content-token cancel.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_cancel_after_first_token(
        &self,
        observer: &mut dyn crate::decode::observe::Observer,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
    ) -> CoreResult<()> {
        let mut request = campaign_cancellation_probe_request();
        let cancel = crate::decode::CancelFlag::new();
        request.cancel = cancel.clone();
        let mut sink = |event: CoreEvent| {
            if matches!(event, CoreEvent::Token { .. }) {
                cancel.cancel();
            }
        };
        let mut captured = CacheLifecycleCapture::default();
        let output = self.generate_inner(&request, &mut sink, Some(&mut captured), packed, None)?;
        if output.finish_reason != Some(CoreFinish::Cancelled) {
            return Err(CoreError::Load(
                "campaign cancellation did not finish as cancelled".into(),
            ));
        }
        observer.phase("cancellation-cleanup");
        captured.replay(observer);
        Ok(())
    }

    /// SC-20671 steady-decode timing: prefill the raw `prompt` (the row's context) into a fresh
    /// cache of the session's representation and greedily decode exactly `tokens` ids through any
    /// stop token (see [`crate::decode::forced_greedy_decode`]). No observer is attached: this runs
    /// outside every coordinate's memory attribution, and its request-scoped cache is reset and
    /// MLX's buffer cache released before it returns.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_steady_decode(
        &self,
        prompt: &str,
        tokens: usize,
        compressed: Option<&crate::decode::observe::CompressedKvArm>,
    ) -> CoreResult<crate::campaign::SteadyDecodeMeasurement> {
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        let budget = u32::try_from(tokens)
            .map_err(|_| CoreError::InvalidRequest("steady-decode length overflows".into()))?;
        validate_context_window(
            self.descriptor.capabilities.max_context_tokens,
            ids.len(),
            budget,
        )?;
        let measured =
            campaign_steady_decode_on(&self.model, &ids, tokens, &self.stop_tokens, compressed);
        mlx_rs::memory::clear_cache();
        measured
    }

    /// SC-20671 forced continuation (compressed rows): on the session's representation, prefill the
    /// raw `prompt` and greedily decode `min(tokens, context window - prompt)` ids through every
    /// stop token. With `teacher_forced`, the decode is forced on that stream instead and the
    /// session's argmax at each position is returned (its length is the stream's). Either way the
    /// session's probability of every stream token is returned beside its choices, so both arms'
    /// likelihoods are measured on the same tokens. Runs outside every coordinate's memory
    /// attribution on a request-scoped cache.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_forced_continuation(
        &self,
        prompt: &str,
        tokens: usize,
        compressed: Option<&crate::decode::observe::CompressedKvArm>,
        teacher_forced: Option<&[i32]>,
    ) -> CoreResult<crate::campaign::ScoredContinuation> {
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        let window = usize::try_from(self.campaign_context_window()?)
            .map_err(|_| CoreError::Load("context window overflows usize".into()))?;
        let length = match teacher_forced {
            Some(forced) => forced.len(),
            None => tokens.min(window.saturating_sub(ids.len())),
        };
        let budget = u32::try_from(length)
            .map_err(|_| CoreError::InvalidRequest("forced continuation overflows".into()))?;
        validate_context_window(
            self.descriptor.capabilities.max_context_tokens,
            ids.len(),
            budget,
        )?;
        let measured = campaign_forced_decode_on(
            &self.model,
            &ids,
            length,
            &self.stop_tokens,
            compressed,
            teacher_forced,
            true,
        );
        mlx_rs::memory::clear_cache();
        let measured = measured?;
        Ok(crate::campaign::ScoredContinuation {
            choices: measured.tokens,
            stream_probabilities: measured.stream_probabilities,
        })
    }

    /// SC-20669 dense noise-floor control (see [`campaign_chunked_prefill_decode_on`]): the dense
    /// session teacher-forced on `stream` over the raw `prompt` prefilled in `prefill_chunk`-token
    /// steps, scored on that stream. Refused on a compressed session's provider path by
    /// construction: it always decodes the dense cache.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_chunked_prefill_continuation(
        &self,
        prompt: &str,
        stream: &[i32],
        prefill_chunk: usize,
    ) -> CoreResult<crate::campaign::ScoredContinuation> {
        let ids = self
            .tokenizer
            .encode(prompt, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect::<Vec<_>>();
        let budget = u32::try_from(stream.len())
            .map_err(|_| CoreError::InvalidRequest("forced continuation overflows".into()))?;
        validate_context_window(
            self.descriptor.capabilities.max_context_tokens,
            ids.len(),
            budget,
        )?;
        let measured = campaign_chunked_prefill_decode_on(
            &self.model,
            &ids,
            stream,
            &self.stop_tokens,
            prefill_chunk,
        );
        mlx_rs::memory::clear_cache();
        let measured = measured?;
        Ok(crate::campaign::ScoredContinuation {
            choices: measured.tokens,
            stream_probabilities: measured.stream_probabilities,
        })
    }

    /// Load a provider from a snapshot directory (config.json + tokenizer.json + shards). Dispatches
    /// the decoder architecture from `config.json` (Llama / Mistral / Qwen3) and optionally
    /// quantizes the projections on load per `spec.quantize`.
    pub fn load(spec: &LoadSpec) -> CoreResult<Self> {
        Self::load_inner(spec, false, None)
    }

    /// Campaign-only load which evaluates every tensor consumed by the product model constructor.
    /// Ordinary serving keeps MLX's lazy-load behavior; the sealed memory campaign needs an exact
    /// parameter-only materialization boundary before it samples `weights-loaded`.
    #[cfg(feature = "campaign")]
    pub(crate) fn load_for_campaign(spec: &LoadSpec) -> CoreResult<Self> {
        Self::load_inner(spec, true, None).map(Self::pin_campaign_template_date)
    }

    /// Fix the chat template's `date_string` to the campaign constant, so every campaign render
    /// (turn 1, turn 2, fixtures) is the same prompt on any day.
    #[cfg(feature = "campaign")]
    fn pin_campaign_template_date(mut self) -> Self {
        self.campaign_template_date = Some(crate::campaign::CAMPAIGN_CHAT_TEMPLATE_DATE_STRING);
        self
    }

    /// Load a pinned Glimmer package with explicit arithmetic. Going through
    /// ordinary admission keeps the default and override paths identical.
    pub fn load_glimmer(
        spec: &LoadSpec,
        mode: core_llm::glimmer::source::Mode,
    ) -> CoreResult<Self> {
        Self::load_inner(spec, false, Some(mode))
    }

    fn load_inner(
        spec: &LoadSpec,
        materialize_campaign_weights: bool,
        requested: Option<core_llm::glimmer::source::Mode>,
    ) -> CoreResult<Self> {
        let _load_cancel = core_llm::install_load_cancel(spec.cancel.clone());
        spec.verify_source_pins()?;
        if spec.validate_tensor_parallel()? > 1 {
            return Err(CoreError::Unsupported(
                "tensor_parallel > 1 is not supported on MLX (Candle/CUDA only)".into(),
            ));
        }
        let packed = glimmer::packed::admit(spec, requested)?;
        if spec.layer_residency.is_sequential() {
            if spec.adapter.is_some() && packed.is_none() {
                return Err(CoreError::Unsupported(
                    "layer_residency=Sequential does not support external LoRA adapters (`LoadSpec::adapter`)"
                        .into(),
                ));
            }
            if spec.source_path().extension().and_then(|v| v.to_str()) == Some("gguf") {
                return Err(CoreError::Unsupported(
                    "layer_residency=Sequential requires a safetensors snapshot; GGUF files are unsupported"
                        .into(),
                ));
            }
        }
        if spec.projector_source.is_some()
            && spec.source_path().extension().and_then(|v| v.to_str()) != Some("gguf")
        {
            return Err(CoreError::Unsupported(
                "[mlx-llama] projector_source is only valid for a separable Prism GGUF model; \
                 safetensors snapshots carry their vision tower in the snapshot"
                    .into(),
            ));
        }
        // SW-7099: a ModelOpt NVFP4 snapshot is refused by name before admission too — MLX loads
        // the tier converted from it, never its packed U8 codes as dense weights.
        modelopt_refusal(spec.source_path())?;
        // sc-24135: NVFP4 is refused by name before admission, so a memory refusal cannot mask it.
        let quant = spec.quantize.map(quant_spec).transpose()?;
        let validated_adapter = if spec.adapter.is_some() && packed.is_none() {
            core_llm::adapter::reject_quantized_adapter_load(spec.quantize)?;
            let source_path = spec.source_path();
            if source_path.extension().and_then(|v| v.to_str()) == Some("gguf") {
                return Err(CoreError::Unsupported(
                    "LoRA adapter requires a dense safetensors base snapshot directory with `config.json`; single-file GGUF bases are unsupported"
                        .into(),
                ));
            }
            let cfg_value = read_config_value(source_path)?;
            if cfg_value.get("model_type").and_then(|v| v.as_str()) == Some("prism_hadamard_qwen35")
            {
                return Err(CoreError::Unsupported(
                    "LoRA adapter requires an unquantized dense Qwen3.8/Qwen3.5 base; Prism/packed checkpoints are unsupported"
                        .into(),
                ));
            }
            if core_llm::sensenova_loop::SenseNovaLoop::from_config(&cfg_value)
                .map_err(|e| CoreError::Load(e.to_string()))?
                .is_some()
            {
                return Err(CoreError::Unsupported(
                    "[mlx-llama] SenseNova Loop decoders do not support LoRA adapters".into(),
                ));
            }
            let arch = Architecture::from_config(&cfg_value).map_err(|e| to_core(e.into()))?;
            if arch != Architecture::Qwen35 {
                return Err(CoreError::Unsupported(format!(
                    "[mlx-llama] LoRA adapters are supported only on dense Qwen3.5/Qwen3.8 decoders, not `{}`",
                    arch.family()
                )));
            }
            core_llm::adapter::validate_qwen_adapter_load(spec)?
        } else {
            None
        };
        let mut required = match &packed {
            Some(p) => p.estimate.required_bytes,
            None => {
                crate::load_memory::required_bytes_with_adapter(spec, validated_adapter.as_ref())?
            }
        };
        let available = core_llm::effective_memory_budget(
            core_llm::available_host_memory_bytes(),
            load_memory_budget()?,
        )?;
        let mut fallbacks = Vec::new();
        // A Qwen4 snapshot loads without its own MTP head where it fits only then, or where the head
        // would leave too little to work with.
        let mut native_head = true;
        let working_room = match &packed {
            Some(p) => p.estimate.working_room_bytes,
            None => working_room(spec.source_path(), validated_adapter.as_ref())?,
        };
        let fits = core_llm::admit_load_memory(required, available);
        let fits_alone = fits.is_ok();
        if let Err(refusal) =
            fits.and_then(|()| core_llm::admit_working_room(available - required, working_room))
        {
            if packed.is_some() {
                return Err(refusal);
            }
            match crate::load_memory::without_qwen4_head_with_adapter(
                spec,
                validated_adapter.as_ref(),
            )? {
                Some(without) if without <= available => {
                    required = without;
                    native_head = false;
                    fallbacks.push(core_llm::native_mtp_not_admitted(&refusal));
                }
                _ if fits_alone => {}
                _ => return Err(refusal),
            }
        }
        // A draft (and optional dedicated block draft) and a companion head are optional too.
        let for_optional = available - working_room.min(available - required);
        // A Glimmer draft never enters the generic architecture/precision
        // loader, even when the optional source is invalid or too large.
        let paired = packed
            .as_ref()
            .map(|p| glimmer::draft::Pair::admit(spec, p.plan.base(), required, for_optional))
            .transpose()?
            .flatten();
        let draft = if paired.is_some() {
            DraftPlan::None
        } else {
            DraftPlan::admit(spec, required, for_optional)?
        };
        let mut admitted = match &draft {
            DraftPlan::Load(draft_spec) => {
                required.saturating_add(draft_required_bytes(draft_spec)?)
            }
            DraftPlan::None | DraftPlan::Refused(_) => required,
        };
        let block_draft_plan = if let Some(pair) = paired.as_ref() {
            admitted = admitted
                .checked_add(pair.bytes())
                .ok_or_else(|| CoreError::Load("Glimmer draft admission overflow".into()))?;
            DraftPlan::None
        } else {
            DraftPlan::admit_source(
                spec,
                spec.block_draft_source.as_deref(),
                admitted,
                for_optional,
            )?
        };
        if let DraftPlan::Load(block_spec) = &block_draft_plan {
            admitted = admitted.saturating_add(draft_required_bytes(block_spec)?);
        }
        // E7: a companion head is resident weights; it is admitted on top of the target and any
        // admitted draft, and a head that does not fit is refused by name while the target still
        // loads (E2).
        let mtp_head = spec.mtp_head_source.as_deref().and_then(|source| {
            admit_companion_head(Path::new(source), admitted, for_optional)
                .map_err(|reason| fallbacks.push(reason))
                .ok()
        });
        if let Some((_, head_bytes)) = mtp_head {
            admitted = admitted.saturating_add(head_bytes);
        }
        // The cross-turn prefix cache's budget (sc-24437, E7): what the load asked for, clamped to
        // the headroom this admission leaves beside the target, any admitted draft and any
        // admitted companion head, so the cache can never push the load past it.
        let prefix_budget = core_llm::prefix_cache_budget(
            core_llm::DecodeBackend::Mlx,
            spec.prefix_cache_bytes,
            admitted,
            available,
        );

        let load_streams = Self::new_execution_fence();
        core_llm::error::with_load_failure_fence(
            || {
                load_streams
                    .synchronize(crate::primitives::synchronize_stream)
                    .map_err(to_core)
            },
            || {
                let mut provider = Self::load_admitted(
                    spec,
                    quant,
                    materialize_campaign_weights,
                    validated_adapter.as_ref(),
                    native_head,
                    packed.as_ref(),
                )?
                .with_prefix_budget(prefix_budget);
                provider.load_report.requested = spec.quantize;
                // The load's own fallbacks (a refused companion head) join what the decoder's load named
                // (a configured native MTP head the snapshot does not carry).
                provider.load_report.fallbacks.splice(0..0, fallbacks);
                provider.attach_mtp_head(mtp_head.map(|(head, _)| head));
                provider.load_report.record_prefix_budget(
                    core_llm::DecodeBackend::Mlx,
                    spec.prefix_cache_bytes,
                    prefix_budget,
                );
                if let Some(pair) = paired {
                    pair.attach(&mut provider)?;
                }
                match draft {
                    DraftPlan::None => {}
                    DraftPlan::Refused(report) => provider.load_report.record_draft(report),
                    DraftPlan::Load(draft_spec) => provider.attach_draft(&draft_spec),
                }
                match block_draft_plan {
                    DraftPlan::None => {}
                    DraftPlan::Refused(report) => provider.load_report.record_block_draft(report),
                    DraftPlan::Load(block_spec) => {
                        let path = block_spec.source_path();
                        match core_llm::BlockDraftFormat::of_dir(path) {
                            Some(format) => provider.attach_block_draft_recorded(&block_spec, format, true),
                            None => provider.load_report.record_block_draft(DraftReport::refused(
                                path.to_string_lossy().into_owned(),
                                core_llm::BlockDraftRefusal::Format(
                                    "block_draft_source does not declare a supported block-draft architecture"
                                        .into(),
                                )
                                .to_string(),
                            )),
                        }
                    }
                }
                spec.verify_source_pins()?;
                Ok(provider)
            },
        )
    }

    /// Load the draft `spec` names beside this target and keep it only if it can propose for it
    /// ([`core_llm::draft_compatibility`]): resident — `draft_model` advertised — or refused
    /// with the reason in the load report, the target unaffected either way (sc-24436, E2).
    fn attach_draft(&mut self, spec: &LoadSpec) {
        let source_path = spec.source_path();
        if is_gemma4_assistant_dir(source_path) {
            return self.attach_gemma4_assistant(spec);
        }
        if let Some(format) = core_llm::BlockDraftFormat::of_dir(source_path) {
            return self.attach_block_draft(spec, format);
        }
        let source = source_path.to_string_lossy().into_owned();
        let target_logits = self.model.memory_geometry().vocab_size as usize;
        // The tokenizer is checked before any draft weight is touched when the draft ships one.
        let early = if self.descriptor.family == "sensenova_loop" {
            Some(core_llm::draft_refusal(
                "SenseNova Loop has no qualified draft route",
            ))
        } else {
            core_llm::draft_tokenizer_refusal(&self.tokenizer, source_path)
        };
        let outcome = match early {
            Some(why) => Err(why),
            None => match spec.quantize.map(quant_spec).transpose() {
                Err(e) => Err(core_llm::draft_refusal(e)),
                Ok(quant) => match Self::load_admitted(spec, quant, false, None, true, None) {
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
                },
            },
        };
        let depths = self.draft_model_depths();
        let (draft, report) = core_llm::settle_draft(
            source,
            outcome,
            &mut self.descriptor.capabilities,
            &mut self.load_report.fallbacks,
            &depths,
        );
        self.draft = draft;
        self.load_report.draft = Some(report);
    }

    /// The backend's depths, with a draft model at one draft where each row of a block has the bits
    /// of a step: that was the most such a target ran, and no deeper block of it has been timed.
    fn draft_model_depths(&self) -> core_llm::RecommendedDepths {
        let by_row = matches!(&self.model, Decoder::Causal(m) if m.decodes_by_row());
        let depths = *recommended_depths();
        core_llm::RecommendedDepths {
            draft_model: if by_row { 1 } else { depths.draft_model },
            ..depths
        }
    }

    fn has_gemma4_assistant(&self) -> bool {
        self.assistant_draft.is_some()
    }

    fn gemma4_assistant_draft(&self) -> Option<(&Gemma4AssistantDraft, &core_llm::DecodeDraft)> {
        self.assistant_draft.as_ref().map(|a| (&a.draft, &a.report))
    }

    /// Load a `Gemma4AssistantForCausalLM` draft beside a Gemma 4 `CausalLm` target (SW-7411),
    /// validating backbone hidden size, vocabulary, and shared KV head/dim compatibility
    /// independently of vendor/org build (E9).
    fn attach_gemma4_assistant(&mut self, spec: &LoadSpec) {
        let source_path = spec.source_path();
        let source = source_path.to_string_lossy().into_owned();
        let mut assistant_depth =
            read_num_assistant_tokens(source_path).unwrap_or(DEFAULT_NUM_ASSISTANT_TOKENS);
        let outcome = (|| -> std::result::Result<ResidentGemma4Assistant, String> {
            let Decoder::Causal(target) = &self.model else {
                return Err(core_llm::draft_refusal(
                    "gemma4_assistant requires a Gemma 4 causal decoder target",
                ));
            };
            if target.gemma4_shared_kv_layers().is_none() {
                return Err(core_llm::draft_refusal(
                    "gemma4_assistant requires a Gemma 4 target model",
                ));
            }
            let cfg =
                Gemma4AssistantConfig::from_dir(source_path).map_err(core_llm::draft_refusal)?;
            if let Some(mismatch) =
                cfg.target_mismatches(target.config(), Some(self.tokenizer.vocab_size()))
            {
                return Err(core_llm::draft_refusal(mismatch));
            }
            let draft = Gemma4AssistantDraft::from_dir(source_path)
                .map_err(core_llm::draft_load_refusal)?;
            let context = draft.config().text_config.max_position_embeddings;
            Ok(ResidentGemma4Assistant {
                draft,
                report: core_llm::DecodeDraft {
                    source: source.clone(),
                    format: "gemma4_assistant".into(),
                    precision: "bf16".into(),
                },
                context,
            })
        })();
        let max_depth = core_llm::verify_depth_bound(&self.descriptor.capabilities).max(1) as usize;
        assistant_depth = assistant_depth.clamp(1, max_depth);
        let depths = core_llm::RecommendedDepths {
            draft_model: assistant_depth as u32,
            ..*recommended_depths()
        };
        let (assistant, report) = core_llm::settle_draft(
            source,
            outcome,
            &mut self.descriptor.capabilities,
            &mut self.load_report.fallbacks,
            &depths,
        );
        self.assistant_draft = assistant;
        self.load_report.draft = Some(report);
    }

    /// Load the block draft `spec` names (SW-F360, SW-7413) and keep it only if it fits this
    /// target: its config is checked against the target (hidden size, vocabulary, mask token,
    /// target layers, attention geometry — the shared [`core_llm::BlockDraftConfig::mismatches`])
    /// and its stored tensors before any weight is built, then it is loaded at the requested
    /// precision (E8). Resident — `block_draft` advertised — or refused with every typed reason
    /// named in the load report, the target unaffected either way (E1, AC2).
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
            let (target_spec, shadow_builder): (core_llm::BlockDraftTarget, bool) =
                match &self.model {
                    Decoder::Qwen35(target) => {
                        // DSpine's refinement scores candidates against the LM head's dense rows;
                        // DFlash2's selector reads only the head's logits, which a Prism head
                        // computes as any other.
                        if target.is_prism() && format == core_llm::BlockDraftFormat::DSpine {
                            return Err(core_llm::BlockDraftRefusal::TargetFamily(
                                "a Prism target's packed LM head has no dense rows for the \
                                 refinement"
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
            let shadow_head = match (shadow_precision, shadow_builder, &self.model) {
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
            let label = cfg.format.label();
            let model =
                crate::models::BlockDraft::load(source_path, cfg, precision).map_err(refused)?;
            Ok(ResidentBlockDraft {
                model,
                shadow_head,
                report: core_llm::DecodeDraft {
                    source: source.clone(),
                    format: label.into(),
                    precision: precision.label().into(),
                },
            })
        })();
        self.record_block_load(source, dedicated_block_draft, outcome);
    }

    fn record_block_load(
        &mut self,
        source: String,
        dedicated_block_draft: bool,
        outcome: std::result::Result<ResidentBlockDraft, String>,
    ) {
        let report = match outcome {
            Ok(draft) => {
                let config = draft.model.config();
                let capabilities = self.block_draft_capabilities(config.format, config.max_depth());
                self.descriptor
                    .capabilities
                    .speculative
                    .retain(|c| c.proposer != SpeculativeProposer::BlockDraft);
                self.descriptor.capabilities.speculative.push(capabilities);
                self.block_draft = Some(draft);
                DraftReport::resident(source)
            }
            Err(why) => DraftReport::refused(source, why).named_in(&mut self.load_report.fallbacks),
        };
        if dedicated_block_draft {
            self.load_report.block_draft = Some(report);
        } else {
            self.load_report.draft = Some(report);
        }
    }

    /// What [`load`](Self::load) admits the snapshot `spec` names against, read from its headers.
    pub fn load_memory_estimate(spec: &LoadSpec) -> CoreResult<LoadMemoryEstimate> {
        Self::estimate_for_mode(spec, None)
    }

    /// The same load admission as [Self::load_glimmer] for an explicit mode.
    pub fn glimmer_load_memory_estimate(
        spec: &LoadSpec,
        mode: core_llm::glimmer::source::Mode,
    ) -> CoreResult<LoadMemoryEstimate> {
        Self::estimate_for_mode(spec, Some(mode))
    }

    fn estimate_for_mode(
        spec: &LoadSpec,
        mode: Option<core_llm::glimmer::source::Mode>,
    ) -> CoreResult<LoadMemoryEstimate> {
        if let Some(p) = glimmer::packed::admit(spec, mode)? {
            let mut estimate = p.estimate;
            estimate.required_bytes = estimate
                .required_bytes
                .checked_add(p.draft_bytes)
                .ok_or_else(|| CoreError::Load("Glimmer draft admission overflow".into()))?;
            return Ok(estimate);
        }
        let adapter = core_llm::adapter::validate_qwen_adapter_load(spec)?;
        Ok(LoadMemoryEstimate {
            required_bytes: crate::load_memory::required_bytes_with_adapter(
                spec,
                adapter.as_ref(),
            )?,
            without_mtp_head_bytes: crate::load_memory::without_qwen4_head_with_adapter(
                spec,
                adapter.as_ref(),
            )?,
            working_room_bytes: working_room(spec.source_path(), adapter.as_ref())?,
        })
    }

    /// [`load`](Self::load) after admission: the target decoder, its tokenizer, template and
    /// multimodal front-ends, with no draft. `materialize_campaign_weights`: evaluate every tensor
    /// the constructors consumed before returning (the campaign's parameter-only boundary).
    /// Without `native_head`, a Qwen4 snapshot loads as one that has no MTP head.
    fn load_admitted(
        spec: &LoadSpec,
        quant: Option<QuantSpec>,
        materialize_campaign_weights: bool,
        validated_adapter: Option<&core_llm::adapter::ValidatedLlmAdapter>,
        native_head: bool,
        packed: Option<&glimmer::packed::Admission>,
    ) -> CoreResult<Self> {
        let dir = spec.source_path();
        if spec.layer_residency.is_sequential() && validated_adapter.is_some() {
            return Err(CoreError::Unsupported(
                "layer_residency=Sequential does not support external LoRA adapters (`LoadSpec::adapter`)"
                    .into(),
            ));
        }
        if dir.extension().and_then(|v| v.to_str()) == Some("gguf") {
            if spec.layer_residency.is_sequential() {
                return Err(CoreError::Unsupported(
                    "layer_residency=Sequential requires a safetensors snapshot; GGUF files are unsupported"
                        .into(),
                ));
            }
            if validated_adapter.is_some() {
                return Err(CoreError::Unsupported(
                    "LoRA adapter requires a dense safetensors base snapshot directory with `config.json`; single-file GGUF bases are unsupported"
                        .into(),
                ));
            }
            return Self::load_prism_gguf(spec, dir);
        }
        // Read config.json once to dispatch the architecture: the hybrid Qwen3.6 (`qwen3_5`) decoder
        // has its own config/weights path (and `ModelConfig` deliberately rejects it).
        let cfg_value = read_config_value(dir)?;
        let arch = Architecture::from_config(&cfg_value).map_err(|e| to_core(e.into()))?;
        if validated_adapter.is_some() && arch != Architecture::Qwen35 {
            return Err(CoreError::Unsupported(format!(
                "[mlx-llama] LoRA adapters are supported only on dense Qwen3.5/Qwen3.8 decoders, not `{}`",
                arch.family()
            )));
        }
        let text_config = cfg_value.get("text_config").unwrap_or(&cfg_value);
        let architecture_name = text_config
            .get("architectures")
            .and_then(|value| value.as_array())
            .and_then(|values| values.first())
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let model_type = text_config
            .get("model_type")
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        // The shared (sc-20683) family rule, so Candle names the same checkpoint the same family.
        let campaign_family =
            core_llm::kv_model_family(arch.family(), &architecture_name, &model_type)
                .map(crate::kv_policy::campaign_family);
        let is_prism =
            cfg_value.get("model_type").and_then(|v| v.as_str()) == Some("prism_hadamard_qwen35");
        if is_prism && quant.is_some() {
            return Err(CoreError::Load(
                "Prism snapshots are already packed 2-bit and reject load-time Q4/Q8".into(),
            ));
        }
        if is_prism && validated_adapter.is_some() {
            return Err(CoreError::Unsupported(
                "LoRA adapter requires an unquantized dense Qwen3.8/Qwen3.5 base; Prism/packed checkpoints are unsupported"
                    .into(),
            ));
        }

        // In sequential residency (`SW-7429` / `OPT-2`), validate the vision tower from headers
        // only and skip reading vision tensors until a multimodal request actually encodes an image
        // or video.
        let staged_layout = if is_prism {
            VisionTowerLayout::PrismMlx
        } else if crate::sensenova_snapshot::tier(&cfg_value)
            .map_err(to_core)?
            .is_some()
        {
            VisionTowerLayout::SenseNovaLoop
        } else {
            VisionTowerLayout::Standard
        };
        let staged_vision = if spec.offload_policy.is_sequential()
            && (arch == Architecture::Qwen35 || arch == Architecture::Qwen3Vl)
            && cfg_value.get("vision_config").is_some()
        {
            let vcfg = Qwen35VisionConfig::from_json(&cfg_value).map_err(to_core)?;
            VisionTower::on_demand_with(dir, &cfg_value, &vcfg, staged_layout)?
        } else {
            None
        };
        let glimmer_base = if let Some(p) = packed {
            let base = p.plan.base();
            base.ensure_unchanged()?;
            if arch != Architecture::Glimmer
                || glimmer::packed::selection(spec, &cfg_value, Some(p.plan.mode()))?
                    .0
                    .variant()
                    != base.variant()
            {
                return Err(CoreError::Load(
                    "Glimmer source changed after admission".into(),
                ));
            }
            Some(base.clone())
        } else if arch == Architecture::Glimmer {
            crate::config::glimmer_bf16(&cfg_value).map_err(to_core)?;
            Some(glimmer::verify(spec)?)
        } else {
            None
        };
        if glimmer_base.is_some() {
            mlx_layers::simd_width::check_simd_width().map_err(|e| to_core(e.into()))?;
        }
        let glimmer_shards = glimmer_base
            .as_ref()
            .map(|base| base.shards().map(Path::to_owned).collect::<Vec<_>>());
        let stage_glimmer = glimmer_base.is_some() && spec.offload_policy.is_sequential();
        let stream_layers = spec.layer_residency.is_sequential();
        let is_qwen4 = matches!(Qwen4Moe::from_config(&cfg_value), Ok(Some(_)));
        let stream_source = if stream_layers {
            if let Some(shards) = &glimmer_shards {
                Some(glimmer::streamed_source(dir, shards.clone())?)
            } else if let Some(shards) =
                crate::sensenova_snapshot::release_shards(dir, &cfg_value).map_err(to_core)?
            {
                Some(crate::residency::StreamedWeightsSource::validated_dir(
                    dir, shards,
                ))
            } else if is_qwen4 {
                let shards = core_llm::qwen4::weight_shards(dir)?;
                Some(crate::residency::StreamedWeightsSource::validated_dir(
                    dir, shards,
                ))
            } else {
                Some(crate::residency::StreamedWeightsSource::Dir(
                    dir.to_path_buf(),
                ))
            }
        } else {
            None
        };
        let mut weights = if let Some(adapter) = packed.and_then(|p| p.adapter.as_ref()) {
            adapter.open()?.0
        } else if let Some(shards) = glimmer_shards {
            glimmer::open_weights(
                &shards,
                stream_source.as_ref(),
                stage_glimmer,
                packed
                    .filter(|p| p.plan.mode() != core_llm::glimmer::source::Mode::Bf16)
                    .map(|p| &p.plan),
            )?
        } else if let Some(source) = stream_source.as_ref() {
            let vision_prefix = staged_layout.prefix();
            let skip_vision = staged_vision.is_some();
            let mut w = source
                .open_non_layer_excluding(|name| {
                    skip_vision && is_vision_tensor_for(name, vision_prefix)
                })
                .map_err(to_core)?;
            if is_qwen4 {
                w.lookup_dir = Some(dir.to_path_buf());
            }
            w
        } else if staged_vision.is_some() {
            let prefix = staged_layout.prefix();
            Weights::from_configured_dir_without(dir, &cfg_value, |name| {
                is_vision_tensor_for(name, prefix)
            })
            .map_err(to_core)?
        } else {
            Weights::from_configured_dir(dir, &cfg_value).map_err(to_core)?
        };

        let has_persisted_quant_tensors = weights
            .keys()
            .any(core_llm::tensor_key_indicates_quantization)
            || (stream_source.is_some()
                && Weights::dir_shards(dir)
                    .ok()
                    .and_then(|shards| crate::load_memory::snapshot_header_keys(&shards).ok())
                    .is_some_and(|keys| {
                        keys.iter()
                            .any(|k| core_llm::tensor_key_indicates_quantization(k))
                    }));

        let mut prism_vision_weights = None;
        // What the decoder's own load could not attach (E2): a configured native MTP head the
        // snapshot does not carry, or a variant this runtime does not run.
        let mut load_fallbacks = Vec::new();
        let (model, mut descriptor) = if arch == Architecture::Qwen35 {
            let mut qcfg = Qwen35Config::from_json(&cfg_value).map_err(to_core)?;
            if !native_head {
                qcfg.mtp_num_hidden_layers = 0;
                weights.remove_prefix(crate::load_memory::MTP_HEAD);
            }
            let mut descriptor = descriptor_for_qwen35(&qcfg);
            let m = if is_prism {
                let pack = if stream_layers {
                    let shards = Weights::dir_shards(dir).map_err(to_core)?;
                    let header_keys = crate::load_memory::snapshot_header_keys(&shards)?;
                    PrismMlxPack::from_dir_with_keys(dir, &cfg_value, &header_keys)
                        .map_err(to_core)?
                } else {
                    PrismMlxPack::from_dir(dir, &cfg_value, &weights).map_err(to_core)?
                };
                descriptor.family = "prism_hadamard_qwen35".into();
                let model = if let Some(source) = stream_source.clone() {
                    Qwen35Model::build_prism_sequential_lazy(&weights, source, qcfg, &pack, 1)
                        .map_err(to_core)?
                } else {
                    Qwen35Model::build_prism_lazy(&weights, qcfg, &pack).map_err(to_core)?
                };
                materialize_decoder(&mut weights, &model.param_groups())?;
                if pack.has_vision_tower && staged_vision.is_none() {
                    let keys = weights
                        .keys()
                        .filter(|key| key.starts_with("vision_tower."))
                        .map(str::to_owned)
                        .collect::<Vec<_>>();
                    let retained = keys
                        .into_iter()
                        .filter_map(|key| weights.get(&key).cloned().map(|value| (key, value)))
                        .collect();
                    prism_vision_weights = Some(Weights::from_map(retained));
                }
                model
            } else {
                // The text decoder nests under `model.language_model` in the VLM-wrapped checkpoint.
                let prefix = qwen35_dense_prefix(|key| weights.contains(key))?;
                let mut model = if let Some(source) = stream_source.clone() {
                    Qwen35Model::build_sequential_lazy(&weights, source, prefix, qcfg, quant, 1)
                        .map_err(to_core)?
                } else {
                    Qwen35Model::build_lazy(&weights, prefix, qcfg, quant).map_err(to_core)?
                };
                // Group by group: read, verify, convert, release (sc-24446) — the order
                // `load_memory::required_bytes` prices.
                materialize_decoder(&mut weights, &model.param_groups())?;
                if let Some(validated) = validated_adapter {
                    model
                        .apply_validated_qwen_lora(validated)
                        .map_err(to_core)?;
                }
                model
            };
            // A configured head that was not built is named and not advertised: the loaded
            // config (its MTP layers cleared) settles the advertisement.
            if let Some(why) = m.mtp_fallback() {
                load_fallbacks.push(why.to_string());
                descriptor.capabilities = descriptor_for_qwen35(m.config()).capabilities;
            }
            if is_prism || stream_layers || (m.is_quantized() && !m.supports_qwen4_lora()) {
                descriptor.capabilities.supports_lora_adapter = false;
            }
            (Decoder::Qwen35(Box::new(m)), descriptor)
        } else {
            let cfg =
                ModelConfig::from_selected_json(&cfg_value, packed.map(|p| (spec, p.plan.mode())))
                    .map_err(to_core)?;
            let mut descriptor = descriptor_for(&cfg);
            let m = causal_decoder(&weights, stream_source.clone(), cfg, quant)?;
            materialize_decoder(&mut weights, &m.param_groups())?;
            if stream_layers {
                descriptor.capabilities.supports_lora_adapter = false;
            }
            raise_verify_bound(&mut descriptor.capabilities, m.decodes_by_row());
            let m = m.with_weights_identity(snapshot_weights_identity(dir));
            (Decoder::Causal(Box::new(m)), descriptor)
        };

        // Qwen-VL vision: attach the staged on-demand tower (Sequential) or load the resident ViT
        // tower when the checkpoint carries `model.visual.*` / `vision_tower.*` and exposes a
        // `vision_config`. Covers Qwen3.6 (`qwen3_5`), Qwen3-VL (`qwen3_vl`), Qwen4, and
        // SenseNova-Loop. Absent → a text-only checkpoint.
        let vision_tower = if let Some(staged) = staged_vision {
            Some(staged)
        } else {
            let vision_prefix = if weights.contains("model.visual.patch_embed.proj.weight") {
                Some("model.visual")
            } else if is_prism && weights.contains("vision_tower.patch_embed.proj.weight") {
                Some("vision_tower")
            } else {
                None
            };
            if let (true, Some(prefix)) = (
                (arch == Architecture::Qwen35 || arch == Architecture::Qwen3Vl)
                    && cfg_value
                        .get("vision_config")
                        .is_some_and(serde_json::Value::is_object),
                vision_prefix,
            ) {
                let vcfg = Qwen35VisionConfig::from_json(&cfg_value).map_err(to_core)?;
                let tower = if is_prism {
                    Qwen35VisionModel::from_mlx_weights(&weights, prefix, vcfg.clone())
                } else if descriptor.family == "sensenova_loop" {
                    Qwen35VisionModel::from_sensenova_weights(&weights, prefix, vcfg.clone())
                } else {
                    Qwen35VisionModel::from_weights(&weights, prefix, vcfg.clone())
                }
                .map_err(to_core)?;
                Some(VisionTower::resident(tower))
            } else {
                None
            }
        };
        let mut vision = if let Some(tower) = vision_tower {
            let vcfg = tower.config().clone();
            let image_token_id = cfg_value
                .get("image_token_id")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .unwrap_or(248056);
            // Video tokens (Qwen3-VL): `video_token_id` (`<|video_pad|>`, 151656) plus the
            // vision_start/end framing the Text–Timestamp-Alignment substitution emits per frame. A
            // checkpoint without `video_token_id` in its config does not advertise video.
            let video_token_id = cfg_value
                .get("video_token_id")
                .and_then(|x| x.as_i64())
                .map(|x| x as i32);
            descriptor.capabilities.supports_vision = true;
            descriptor.capabilities.supports_video = video_token_id.is_some();
            Some(Qwen35Vision {
                tower,
                processor: Qwen35ImageProcessor {
                    patch_size: vcfg.patch_size as usize,
                    temporal_patch_size: vcfg.temporal_patch_size as usize,
                    merge_size: vcfg.spatial_merge_size as usize,
                    ..Default::default()
                },
                vision_start_token_id: cfg_value
                    .get("vision_start_token_id")
                    .and_then(|x| x.as_i64())
                    .map(|x| x as i32),
                image_token_id,
                // Fall back to the canonical Qwen3-VL id when absent so the field is always valid;
                // `supports_video` already gates whether the video path is reachable.
                video_token_id: video_token_id.unwrap_or(151656),
                spatial_merge_size: vcfg.spatial_merge_size,
            })
        } else {
            None
        };

        // Gemma 4 multimodal:
        // - `Architecture::Gemma4Unified` (`sc-18772`): encoder-free `Gemma4Mm` front-ends (audio
        //   advertised when present; unvalidated encoder-free vision stays unadvertised).
        // - `Architecture::Gemma4` (`SW-7406`): ViT `model.vision_tower.*` + `model.embed_vision.*`
        //   loaded via `Gemma4VisionTower`, advertising both vision & video and supported soft-token
        //   budgets only when those weights are actually resident.
        let (gemma4, gemma4_vision) = if arch == Architecture::Gemma4Unified {
            let layout = Gemma4Layout::detect(&weights).map_err(to_core)?;
            let processor = read_json(dir, "processor_config.json");
            let mm_cfg =
                Gemma4MmConfig::from_json(&cfg_value, processor.as_ref()).map_err(to_core)?;
            let mm = Gemma4Mm::from_weights(&weights, layout, mm_cfg).map_err(to_core)?;
            // Audio tracks the loaded tensors; vision does not — see `gemma4_vision_is_validated`.
            descriptor.capabilities.supports_vision =
                mm.vision.is_some() && gemma4_vision_is_validated();
            descriptor.capabilities.supports_audio = mm.audio.is_some();
            if let Decoder::Causal(m) = &model {
                sync_gemma4_vision_budgets(&mut descriptor, m.config());
            }
            (mm.audio.is_some().then_some(Gemma4Runtime { mm }), None)
        } else if arch == Architecture::Gemma4 {
            let g4_desc = core_llm::Gemma4Descriptor::from_json(&cfg_value)
                .map_err(|e| CoreError::Load(format!("gemma4: invalid config descriptor: {e}")))?;
            let vis = if let Some(ref desc) = g4_desc {
                let compute_dtype = match &model {
                    Decoder::Causal(m) => m.compute_dtype(),
                    Decoder::Qwen35(_) => mlx_rs::Dtype::Bfloat16,
                };
                crate::models::Gemma4VisionTower::try_from_weights(
                    &weights,
                    desc,
                    compute_dtype,
                    compute_dtype,
                )
                .map_err(to_core)?
            } else {
                None
            };
            if let Some(ref tower) = vis {
                descriptor.capabilities.supports_vision = true;
                descriptor.capabilities.supports_video = tower.tokens.video_token_id.is_some();
                if let Decoder::Causal(m) = &model {
                    sync_gemma4_vision_budgets(&mut descriptor, m.config());
                }
            }
            (None, vis)
        } else {
            (None, None)
        };

        let qwen4 = Qwen4Moe::from_config(&cfg_value).map_err(CoreError::Unsupported)?;
        let tokenizer = load_provider_tokenizer(dir, arch, qwen4.as_ref())?;
        if let Some(vis) = vision.as_mut() {
            if vis.vision_start_token_id.is_none() {
                vis.vision_start_token_id = resolve_vision_start_token_id(None, &tokenizer);
            }
        }
        let stop_tokens = eos_token_ids(dir);
        let glimmer = glimmer_base
            .map(|base| glimmer::Runtime::load(base, &cfg_value, &weights, stage_glimmer, packed))
            .transpose()?;
        let resolved_template = if glimmer.is_some() {
            ResolvedChatTemplate {
                template: Box::new(core_llm::glimmer::Chat::new()),
                supports_thinking: false,
                supports_reasoning_effort: true,
                supports_preserve_thinking: false,
                supports_tools: true,
                tool_call_format: None,
                thinking_markers: DEFAULT_THINKING_MARKERS,
            }
        } else {
            resolve_chat_template(dir, arch, qwen4.as_ref())
        };
        descriptor.capabilities.supports_thinking = resolved_template.supports_thinking;
        descriptor.capabilities.supports_reasoning_effort =
            resolved_template.supports_reasoning_effort;
        if resolved_template.supports_reasoning_effort && glimmer.is_none() {
            descriptor.capabilities.reasoning_efforts = if is_prism {
                vec![ReasoningEffort::XHigh, ReasoningEffort::Medium]
            } else {
                vec![
                    ReasoningEffort::XHigh,
                    if qwen4.is_some() {
                        ReasoningEffort::High
                    } else {
                        ReasoningEffort::Medium
                    },
                    ReasoningEffort::Low,
                ]
            };
        }
        if is_prism {
            descriptor.capabilities.model_sampling_defaults = Some(bonsai_sampling_defaults());
        }
        descriptor.capabilities.supports_preserve_thinking =
            resolved_template.supports_preserve_thinking;
        descriptor.capabilities.supports_tools = resolved_template.supports_tools;
        if materialize_campaign_weights {
            weights.materialize_accessed().map_err(to_core)?;
        }
        let adapter_identity = validated_adapter
            .map(|v| v.identity.clone())
            .or_else(|| packed?.adapter.as_ref().map(|a| a.identity().clone()));
        if arch == Architecture::Glimmer {
            descriptor.capabilities.supports_lora_adapter = adapter_identity.is_some();
        }
        let has_persisted_quant =
            core_llm::config_has_persisted_quantization(&cfg_value) || has_persisted_quant_tensors;
        let observed_policy = match &model {
            Decoder::Qwen35(m) if arch == Architecture::Qwen35 => eligible_observed_policy_family(
                m.config(),
                is_prism || m.is_prism(),
                qwen4.is_some(),
                spec.quantize,
                m.is_quantized(),
                model.resident_quantization(),
                has_persisted_quant,
            )
            .and_then(|family| {
                core_llm::observe_snapshot_policy_base(
                    dir,
                    &spec.source,
                    family,
                    family == core_llm::TrainingBaseFamily::Qwen4Moe,
                )
            }),
            _ => None,
        };
        let prefix_adapter = core_llm::prefix::prefix_adapter_key(adapter_identity.as_ref());
        Ok(Self {
            descriptor,
            architecture: arch,
            campaign_family,
            // sc-20688 review: only the measured architectures plan as a table family.
            kv_family: core_llm::qualified_kv_model_family(arch.family(), &cfg_value),
            model,
            tokenizer,
            template: resolved_template.template,
            tool_call_format: resolved_template.tool_call_format,
            thinking_markers: resolved_template.thinking_markers,
            stop_tokens,
            constraint_table: OnceCell::new(),
            vision,
            gemma4,
            gemma4_vision,
            glimmer,
            campaign_prefix_cache: RefCell::new(None),
            execution_fence: LlamaProvider::new_execution_fence(),
            campaign_template_date: None,
            kv_reader: OnceCell::new(),
            kv_model_name: spec.source_path().to_string_lossy().into_owned(),
            _prism_vision_weights: prism_vision_weights,
            prefix: RefCell::new(PrefixCache::with_budget(0).with_active_adapter(prefix_adapter)),
            prefix_checkpoints_default: core_llm::defaults::MLX.prefix_checkpoints,
            speculative_default: core_llm::defaults::MLX.speculative,
            draft: None,
            assistant_draft: None,
            block_draft: None,
            load_report: core_llm::LoadReport {
                fallbacks: load_fallbacks,
                adapter: adapter_identity.clone(),
                ..weights.native_load_report()
            },
            adapter_identity,
            observed_policy,
            offload_policy: spec.offload_policy,
        })
    }

    /// Attach an admitted companion MTP head (sc-24444). It attaches only to a Qwen3.5/3.8-family
    /// target (dense `qwen3_5` or Prism/Bonsai) without a native head, and only when its geometry
    /// matches; anything else is a named load fallback and the target stays exactly as loaded.
    fn attach_mtp_head(&mut self, head: Option<&Path>) {
        let Some(head) = head else { return };
        let outcome = match &mut self.model {
            Decoder::Qwen35(model) => model
                .attach_companion_mtp_report(head)
                .map(|report| {
                    (
                        speculative_max_depth([qwen35_attention_geometry(model.config())]),
                        report,
                    )
                })
                .map_err(|e| format!("mtp_head: {e}")),
            Decoder::Causal(_) => Err(format!(
                "{}; this model's family is `{}`",
                core_llm::COMPANION_MTP_FAMILY_REFUSAL,
                self.descriptor.family
            )),
        };
        match outcome {
            // The same backend-true depth a native head advertises (sc-24438): a companion head
            // runs the identical one-layer predictor through the identical verify path.
            Ok((max_depth, head)) => {
                for row in head.projections {
                    if let Some(existing) = self
                        .load_report
                        .projections
                        .iter_mut()
                        .find(|p| p.kind == row.kind)
                    {
                        existing.count += row.count;
                        existing.params += row.params;
                        existing.resident_bytes += row.resident_bytes;
                    } else {
                        self.load_report.projections.push(row);
                    }
                }
                self.load_report
                    .projections
                    .sort_by(|a, b| a.kind.cmp(&b.kind));
                self.descriptor
                    .capabilities
                    .advertise_mtp(max_depth, recommended_depths().mtp);
            }
            Err(reason) => self
                .load_report
                .fallbacks
                .push(core_llm::companion_head_fallback(&reason, head)),
        }
    }

    fn load_prism_gguf(spec: &LoadSpec, path: &Path) -> CoreResult<Self> {
        if spec.quantize.is_some() {
            return Err(CoreError::Load(
                "Prism GGUF is already packed and rejects load-time Q4/Q8".into(),
            ));
        }
        let file = crate::gguf::GgufFile::open(path).map_err(to_core)?;
        let loaded = crate::prism_gguf::load(&file).map_err(to_core)?;
        let qcfg = Qwen35Config::from_json(&loaded.config).map_err(to_core)?;
        let mut descriptor = descriptor_for_qwen35(&qcfg);
        descriptor.family = "prism_hadamard_qwen35".into();
        descriptor.capabilities.supports_lora_adapter = false;
        let (thinking, reasoning, preserve, tools) = loaded.template_capabilities;
        descriptor.capabilities.supports_thinking = thinking;
        descriptor.capabilities.supports_reasoning_effort = reasoning;
        if reasoning {
            descriptor.capabilities.reasoning_efforts =
                vec![ReasoningEffort::XHigh, ReasoningEffort::Medium];
        }
        descriptor.capabilities.model_sampling_defaults = Some(bonsai_sampling_defaults());
        descriptor.capabilities.supports_preserve_thinking = preserve;
        descriptor.capabilities.supports_tools = tools;
        let model = Qwen35Model::from_prism_weights(&loaded.weights, qcfg, &loaded.pack)
            .map_err(to_core)?;
        let vision = match spec.projector_source.as_deref() {
            Some(source) => {
                let projector = crate::gguf::GgufFile::open(source).map_err(to_core)?;
                let loaded_vision = crate::prism_vision_gguf::load(&projector).map_err(to_core)?;
                let tower = Qwen35VisionModel::from_weights(
                    &loaded_vision.weights,
                    "vision_tower",
                    loaded_vision.config.clone(),
                )
                .map_err(to_core)?;
                descriptor.capabilities.supports_vision = true;
                descriptor.capabilities.supports_video = true;
                Some(Qwen35Vision {
                    tower: VisionTower::resident(tower),
                    processor: Qwen35ImageProcessor::default(),
                    vision_start_token_id: resolve_vision_start_token_id(None, &loaded.tokenizer),
                    image_token_id: 248056,
                    video_token_id: 248057,
                    spatial_merge_size: loaded_vision.config.spatial_merge_size,
                })
            }
            None => None,
        };
        Ok(Self {
            descriptor,
            architecture: Architecture::Qwen35,
            campaign_family: None,
            kv_family: None,
            model: Decoder::Qwen35(Box::new(model)),
            tokenizer: loaded.tokenizer,
            template: loaded.template,
            tool_call_format: tools.then_some(ToolCallFormat::Tagged),
            thinking_markers: DEFAULT_THINKING_MARKERS,
            stop_tokens: loaded.stop_tokens,
            constraint_table: OnceCell::new(),
            vision,
            gemma4: None,
            gemma4_vision: None,
            glimmer: None,
            campaign_prefix_cache: RefCell::new(None),
            execution_fence: LlamaProvider::new_execution_fence(),
            campaign_template_date: None,
            kv_reader: OnceCell::new(),
            kv_model_name: spec.source_path().to_string_lossy().into_owned(),
            _prism_vision_weights: None,
            prefix: RefCell::new(PrefixCache::with_budget(
                core_llm::defaults::MLX.prefix_cache_bytes,
            )),
            prefix_checkpoints_default: core_llm::defaults::MLX.prefix_checkpoints,
            speculative_default: core_llm::defaults::MLX.speculative,
            draft: None,
            assistant_draft: None,
            block_draft: None,
            load_report: core_llm::LoadReport::default(),
            adapter_identity: None,
            observed_policy: None,
            offload_policy: spec.offload_policy,
        })
    }

    /// Whether the loaded model's projections are quantized.
    pub fn is_quantized(&self) -> bool {
        self.model.is_quantized() || !self.load_report.projections.is_empty()
    }

    /// The streaming loader's observation record, or `None` when decoder layers are held resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.model.stream_observation()
    }

    /// The cross-turn prefix cache's byte budget (sc-24437) — what the load admitted for it.
    pub fn prefix_cache_budget(&self) -> u64 {
        self.prefix.borrow().budget_bytes()
    }

    /// Bytes the prefix cache holds now (never more than [`prefix_cache_budget`](Self::prefix_cache_budget)).
    pub fn prefix_cache_resident_bytes(&self) -> u64 {
        self.prefix.borrow().resident_bytes()
    }

    /// The prefix cache's cumulative reuse accounting.
    pub fn prefix_cache_stats(&self) -> PrefixStats {
        self.prefix.borrow().stats()
    }

    /// Drop every entry from the cross-turn prefix cache.
    pub fn clear_prefix_cache(&self) {
        self.prefix.borrow_mut().clear();
    }

    /// Direct access to the loaded dense Qwen3.5/Qwen3.8 decoder for explicit model-proof
    /// inspection of resident LoRA factor dtypes and live projection parity (`SW-7291`).
    #[doc(hidden)]
    pub fn qwen35_model(&self) -> Option<&Qwen35Model> {
        match &self.model {
            Decoder::Qwen35(model) => Some(model),
            Decoder::Causal(_) => None,
        }
    }

    /// Evaluate first-step next-token logits for `req` using this loaded provider's active
    /// decoder and adapter (for explicit model-proof step-0 logit verification without
    /// double-loading large checkpoints).
    #[doc(hidden)]
    pub fn proof_step0_logits(&self, req: &TextLlmRequest) -> CoreResult<(Vec<i32>, Vec<f32>)> {
        if self.glimmer.is_some() {
            let mut last = Vec::new();
            let inputs = self.sequence_logits(req, &[], &mut |row| {
                last.clear();
                last.extend_from_slice(row);
            })?;
            return Ok((inputs.ids, last));
        }
        self.note_execution_stream().map_err(to_core)?;
        let (_, prompt_ids) = self.render_prompt(req, &req.messages)?;
        let ids = input_ids(&prompt_ids);
        let logits = match &self.model {
            Decoder::Qwen35(model) => {
                let mut cache = model.new_cache();
                model.decode_logits(&ids, &mut cache, 0).map_err(to_core)?
            }
            Decoder::Causal(model) => {
                let mut cache = model.new_cache();
                model.decode_logits(&ids, &mut cache, 0).map_err(to_core)?
            }
        };
        let row = crate::primitives::nn::to_f32_host(&logits).map_err(to_core)?;
        Ok((prompt_ids, row))
    }

    /// Settle the prefix cache budget the load admitted: an empty cache of `budget` bytes, and
    /// the load report naming it.
    fn with_prefix_budget(mut self, budget: u64) -> Self {
        let prefix_adapter = core_llm::prefix::prefix_adapter_key(self.adapter_identity.as_ref());
        self.prefix
            .replace(PrefixCache::with_budget(budget).with_active_adapter(prefix_adapter));
        self.load_report.prefix_cache_bytes = Some(budget);
        self
    }

    /// The speculative option a request that leaves it unset runs with on this provider: the MLX
    /// defaults-table default ([`core_llm::DecodeDefaults::speculative`], epic sc-24432 E5)
    /// unless [`set_speculative_default`](Self::set_speculative_default) replaced it.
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

    /// Whether a Prism VLM's dense vision tensors were retained for the multimodal adapter.
    pub fn has_deferred_prism_vision(&self) -> bool {
        self._prism_vision_weights.is_some()
    }

    /// Whether a vision-capable provider's vision encoder weights are currently resident in memory.
    /// `None` when this provider has no Qwen-VL or Glimmer vision tower.
    pub fn vision_encoder_loaded(&self) -> Option<bool> {
        self.glimmer
            .as_ref()
            .map(|r| r.encoder_resident())
            .or_else(|| self.vision.as_ref().map(|v| v.tower.is_loaded()))
    }

    /// Assemble a provider from already-loaded parts with a default Llama-3 template (used by tests
    /// and converters that don't have a `tokenizer_config.json`).
    pub fn from_parts(model: CausalLm, tokenizer: Tokenizer, stop_tokens: Vec<i32>) -> Self {
        let architecture = model.config().architecture;
        let campaign_family = match architecture {
            Architecture::Llama => Some("llama"),
            Architecture::Qwen3 => Some("qwen"),
            _ => None,
        };
        Self {
            descriptor: {
                let mut d = provider_descriptor();
                d.capabilities.supports_lora_adapter = false;
                d.capabilities.speculative = vec![prompt_lookup_capabilities(
                    speculative_max_depth(causal_attention_geometries(model.config())),
                )];
                d.capabilities.tree_verify =
                    tree_verify_capabilities(CausalLm::tree_unsupported(&model).is_none());
                d
            },
            architecture,
            campaign_family,
            kv_family: None,
            model: Decoder::Causal(Box::new(model)),
            tokenizer,
            template: Box::new(Llama3Template),
            tool_call_format: None,
            thinking_markers: DEFAULT_THINKING_MARKERS,
            stop_tokens,
            constraint_table: OnceCell::new(),
            vision: None,
            gemma4: None,
            gemma4_vision: None,
            glimmer: None,
            campaign_prefix_cache: RefCell::new(None),
            execution_fence: LlamaProvider::new_execution_fence(),
            campaign_template_date: None,
            kv_reader: OnceCell::new(),
            kv_model_name: String::new(),
            _prism_vision_weights: None,
            prefix: RefCell::new(PrefixCache::with_budget(
                core_llm::defaults::MLX.prefix_cache_bytes,
            )),
            prefix_checkpoints_default: core_llm::defaults::MLX.prefix_checkpoints,
            speculative_default: core_llm::defaults::MLX.speculative,
            draft: None,
            assistant_draft: None,
            block_draft: None,
            load_report: core_llm::LoadReport::default(),
            adapter_identity: None,
            observed_policy: None,
            offload_policy: core_llm::OffloadPolicy::Resident,
        }
    }

    /// Arithmetic and global KV policy of the loaded Glimmer package.
    pub fn glimmer_mode(&self) -> Option<core_llm::glimmer::source::Mode> {
        self.glimmer.as_ref().map(|runtime| runtime.mode())
    }

    /// Actual placement of the decoder layers and vision tower.
    pub fn glimmer_residency(&self) -> Option<(core_llm::LayerResidency, core_llm::OffloadPolicy)> {
        let runtime = self.glimmer.as_ref()?;
        let layers = if self.stream_observation().is_some() {
            core_llm::LayerResidency::Sequential
        } else {
            core_llm::LayerResidency::Resident
        };
        let vision = if runtime.encoder_resident() {
            core_llm::OffloadPolicy::Resident
        } else {
            core_llm::OffloadPolicy::Sequential
        };
        Some((layers, vision))
    }

    /// Actual sealed Glimmer checkpoint used by this provider, including the
    /// publisher identity and configuration digest for policy provenance.
    pub fn glimmer_base(&self) -> Option<&core_llm::adapter::glimmer::Base> {
        self.glimmer.as_ref()?.source.as_ref()
    }

    /// Provider-observed [`PolicyIdentity`](core_llm::PolicyIdentity) combining snapshot base
    /// identity, currently active adapter digest (if any), and active tokenizer/chat-template
    /// digests (`SW-7298`).
    pub fn observed_policy_identity(
        &self,
        policy_version: Option<&str>,
        template_override: Option<&core_llm::TemplateIdentity>,
    ) -> Option<core_llm::PolicyIdentity> {
        self.observed_policy_identity_for_chat(policy_version, template_override, None)
    }

    /// Generation must use the renderer that encoded this request. A decode
    /// can cross midnight before the trace is assembled.
    fn observed_policy_identity_for_chat(
        &self,
        policy_version: Option<&str>,
        template_override: Option<&core_llm::TemplateIdentity>,
        chat: Option<&core_llm::glimmer::Chat>,
    ) -> Option<core_llm::PolicyIdentity> {
        let observed;
        let base = if self.glimmer.is_some() {
            let sealed = self.glimmer_base()?;
            observed = match chat {
                Some(chat) => core_llm::observe_glimmer_policy_base_for_chat(sealed, chat),
                None => core_llm::observe_glimmer_policy_base(sealed),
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

    /// Build a Qwen3-VL image/text provider from independently bound decoder and vision
    /// weights. The caller supplies the exact packaged chat template, processor and EOS ids.
    pub fn from_qwen3_vl_parts(
        model: CausalLm,
        tower: Qwen35VisionModel,
        processor: Qwen35ImageProcessor,
        tokenizer: Tokenizer,
        template: JinjaChatTemplate,
        stop_tokens: Vec<i32>,
    ) -> CoreResult<Self> {
        if model.config().architecture != Architecture::Qwen3Vl {
            return Err(CoreError::Load(
                "expected an independently bound Qwen3-VL decoder".into(),
            ));
        }
        let token = |text: &str| -> CoreResult<i32> {
            let ids = tokenizer.encode(text, false)?;
            match ids.as_slice() {
                &[id] => {
                    i32::try_from(id).map_err(|_| CoreError::Load(format!("invalid token {text}")))
                }
                _ => Err(CoreError::Load(format!("missing single token {text}"))),
            }
        };
        let image_token_id = token("<|image_pad|>")?;
        let vision_start_token_id = token("<|vision_start|>")?;
        let video_token_id = token("<|video_pad|>")?;
        let spatial_merge_size = tower.config().spatial_merge_size;
        let mut descriptor = descriptor_for(model.config());
        descriptor.capabilities.supports_vision = true;
        descriptor.capabilities.supports_lora_adapter = false;
        let mut provider = Self::from_parts(model, tokenizer, stop_tokens);
        provider.descriptor = descriptor;
        provider.template = Box::new(template);
        provider.prefix = RefCell::new(PrefixCache::with_budget(0));
        provider.vision = Some(Qwen35Vision {
            tower: VisionTower::resident(tower),
            processor,
            vision_start_token_id: Some(vision_start_token_id),
            image_token_id,
            video_token_id,
            spatial_merge_size,
        });
        Ok(provider)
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
        let mut image_feats: Vec<Array> = Vec::with_capacity(images.len());
        let mut image_counts: Vec<usize> = Vec::with_capacity(images.len());
        if !images.is_empty() {
            let tower = rt.mm.vision.as_ref().ok_or_else(|| {
                CoreError::Unsupported(
                    "[mlx-llama] Gemma 4: this checkpoint ships no vision embedder, so it cannot \
                     be conditioned on an image"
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
                let patches = gemma4_mm::patch_array(&flat, vcfg.patch_elems()).map_err(to_core)?;
                let feats = tower.forward(&patches, (gh, gw)).map_err(to_core)?;
                image_counts.push(gh * gw);
                image_feats.push(feats);
            }
        }

        // Audio: one feature block and one soft-token count per clip, in document order.
        let clips = collect_audio(messages);
        let mut audio_feats: Vec<Array> = Vec::with_capacity(clips.len());
        let mut audio_counts: Vec<usize> = Vec::with_capacity(clips.len());
        if !clips.is_empty() {
            let proj = rt.mm.audio.as_ref().ok_or_else(|| {
                CoreError::Unsupported(
                    "[mlx-llama] Gemma 4: this checkpoint ships no audio projector, so it cannot \
                     be conditioned on audio"
                        .to_string(),
                )
            })?;
            let acfg = proj.config().clone();
            for clip in &clips {
                // The projector's framing is defined in samples at a fixed rate; resampling behind
                // the caller's back would silently change what the model hears.
                if clip.sample_rate != acfg.sample_rate {
                    return Err(CoreError::InvalidRequest(format!(
                        "[mlx-llama] Gemma 4 audio expects {} Hz mono PCM, got {} Hz; resample \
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
                    gemma4_mm::frame_array(&framed, acfg.samples_per_token).map_err(to_core)?;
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
            .embed_input_ids(&input_ids(&expanded))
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
        })
    }

    /// Format a frame timestamp as Gemma 4's `mm:ss ` prefix (`processing_gemma4.replace_video_token`).
    fn gemma4_timestamp_tokens(&self, timestamp_secs: f32) -> CoreResult<Vec<i32>> {
        gemma4_timestamp_tokens_with(&self.tokenizer, timestamp_secs)
    }

    /// Resolve `(image_budget, video_frame_budget)` for a canonical Gemma 4 vision request.
    fn gemma4_vision_budgets(
        req: &TextLlmRequest,
        vcfg: &core_llm::Gemma4VisionConfig,
    ) -> (
        core_llm::ImageSoftTokenBudget,
        core_llm::ImageSoftTokenBudget,
    ) {
        let image_budget = req
            .image_soft_token_budget
            .unwrap_or(vcfg.default_output_length);
        let video_budget = core_llm::ImageSoftTokenBudget::DEFAULT_VIDEO_FRAME;
        (image_budget, video_budget)
    }

    /// Pure request-geometry `(admitted_prompt_len, vision_workspace_bytes)` for canonical Gemma 4
    /// vision + video requests before any MLX forward executes.
    fn gemma4_vision_admission(
        &self,
        req: &TextLlmRequest,
        prompt_ids: &[i32],
        images: &[&ImageRef],
        videos: &[&VideoRef],
    ) -> CoreResult<(usize, u64)> {
        let Some(tower) = self.gemma4_vision.as_ref() else {
            return Ok((prompt_ids.len(), 0));
        };
        let text_hidden = match &self.model {
            Decoder::Causal(m) => m.config().hidden_size,
            Decoder::Qwen35(m) => m.config().hidden_size,
        };
        gemma4_vision_admission_for_config(
            tower.vision.config(),
            tower.tokens,
            text_hidden,
            &self.tokenizer,
            req,
            prompt_ids,
            images,
            videos,
        )
    }

    /// Encode images and sampled video frames through `model.vision_tower.*` +
    /// `model.embed_vision.*`, expand `<|image|>` / `<|video|>` placeholders into framed BOI..EOI
    /// spans (with per-frame `mm:ss` timestamps for video), and splice projected rows into decoder
    /// `input_embeds`.
    fn prepare_gemma4_vision(
        &self,
        prompt_ids: &[i32],
        req: &TextLlmRequest,
    ) -> CoreResult<Gemma4Prefill> {
        let tower = self.gemma4_vision.as_ref().ok_or_else(|| {
            CoreError::Load("gemma 4 vision: provider has no ViT vision tower".into())
        })?;
        let model = match &self.model {
            Decoder::Causal(m) => m,
            Decoder::Qwen35(_) => {
                return Err(CoreError::Load(
                    "gemma 4 vision: requires the generic causal decoder".into(),
                ))
            }
        };

        let images = collect_images(&req.messages);
        let videos = collect_videos(&req.messages);
        let (img_budget, vid_budget) = Self::gemma4_vision_budgets(req, tower.vision.config());

        let mut img_encoded = Vec::with_capacity(images.len());
        for img in &images {
            img_encoded.push(tower.encode_image(img, img_budget).map_err(to_core)?);
        }

        let mut vid_encoded = Vec::with_capacity(videos.len());
        for vid in &videos {
            if tower.tokens.video_token_id.is_none() {
                return Err(CoreError::Unsupported(
                    "[mlx-llama] Gemma 4: this checkpoint declares no `video_token_id`".into(),
                ));
            }
            vid.validate().map_err(CoreError::InvalidRequest)?;
            vid_encoded.push(tower.encode_video(vid, vid_budget).map_err(to_core)?);
        }

        let space_tokens: Vec<i32> = if !videos.is_empty() {
            self.tokenizer
                .encode(" ", false)?
                .into_iter()
                .map(|id| id as i32)
                .collect()
        } else {
            Vec::new()
        };

        let mut expanded = Vec::with_capacity(prompt_ids.len() + 256);
        let mut ordered_feats: Vec<&mlx_rs::Array> =
            Vec::with_capacity(img_encoded.len() + vid_encoded.len());
        let mut img_cursor = 0usize;
        let mut vid_cursor = 0usize;

        for &id in prompt_ids {
            if id == tower.tokens.image_token_id {
                let (ref feat, n_soft) = img_encoded.get(img_cursor).ok_or_else(|| {
                    CoreError::InvalidRequest(
                        "gemma4 vision: prompt has more `<|image|>` placeholders than images"
                            .into(),
                    )
                })?;
                img_cursor += 1;
                expanded.push(tower.tokens.boi_token_id);
                expanded.extend(std::iter::repeat_n(tower.tokens.image_token_id, *n_soft));
                expanded.push(tower.tokens.eoi_token_id);
                ordered_feats.push(feat);
            } else if Some(id) == tower.tokens.video_token_id {
                let vid_tok = tower.tokens.video_token_id.expect("checked Some above");
                let vid = videos.get(vid_cursor).ok_or_else(|| {
                    CoreError::InvalidRequest(
                        "gemma4 vision: prompt has more `<|video|>` placeholders than videos"
                            .into(),
                    )
                })?;
                let (ref feat, n_soft_frame) = vid_encoded[vid_cursor];
                vid_cursor += 1;
                for (f_idx, &ts) in vid.timestamps.iter().enumerate() {
                    if f_idx > 0 {
                        expanded.extend_from_slice(&space_tokens);
                    }
                    expanded.extend(self.gemma4_timestamp_tokens(ts)?);
                    expanded.push(tower.tokens.boi_token_id);
                    expanded.extend(std::iter::repeat_n(vid_tok, n_soft_frame));
                    expanded.push(tower.tokens.eoi_token_id);
                }
                ordered_feats.push(feat);
            } else {
                expanded.push(id);
            }
        }

        if img_cursor != img_encoded.len() || vid_cursor != vid_encoded.len() {
            return Err(CoreError::InvalidRequest(format!(
                "gemma4 vision: placeholder count mismatch (consumed {img_cursor}/{} images, \
                 {vid_cursor}/{} videos)",
                img_encoded.len(),
                vid_encoded.len()
            )));
        }

        let mut embeds = model
            .embed_input_ids(&input_ids(&expanded))
            .map_err(to_core)?;
        if !ordered_feats.is_empty() {
            let refs: Vec<mlx_rs::Array> = ordered_feats.into_iter().cloned().collect();
            let all_feats = gemma4_mm::concat_features(&refs).map_err(to_core)?;
            let mut placeholders = vec![tower.tokens.image_token_id];
            if let Some(vid_tok) = tower.tokens.video_token_id {
                placeholders.push(vid_tok);
            }
            embeds = model
                .splice_vision_features(&embeds, &expanded, &all_feats, &placeholders)
                .map_err(to_core)?;
        }

        Ok(Gemma4Prefill {
            expanded_ids: expanded,
            embeds,
        })
    }

    /// The prompt with its pictures encoded. With `footprint`, which reads what the process holds, a
    /// Qwen4 prompt also waits until macOS has the encoder's memory back ([`waits_for_the_encoder`]).
    fn prepare_multimodal(
        &self,
        prompt_ids: &[i32],
        messages: &[Message],
        footprint: Option<&mut dyn FnMut() -> u64>,
    ) -> CoreResult<MultimodalPrefill> {
        self.prepare_multimodal_with(
            prompt_ids,
            messages,
            footprint,
            self.offload_policy.is_sequential(),
        )
    }

    fn prepare_multimodal_with(
        &self,
        prompt_ids: &[i32],
        messages: &[Message],
        mut footprint: Option<&mut dyn FnMut() -> u64>,
        release_tower: bool,
    ) -> CoreResult<MultimodalPrefill> {
        let vision = self.vision.as_ref().ok_or_else(|| {
            CoreError::Load("qwen-vl vision: provider has no vision tower".into())
        })?;

        // Walk the conversation in document order; encode each visual once, in order, so the
        // concatenated feature buffer lines up one-to-one with the visual placeholder spans of the
        // (image+video) prompt. Image placeholders expand to one count; a video expands to `grid_t`
        // per-frame counts (`frame_seqlen` each), in frame order.
        let mut feats: Vec<Array> = Vec::new();
        let mut image_counts: Vec<usize> = Vec::new();
        let mut video_counts: Vec<usize> = Vec::new();
        let mut image_grids: Vec<[i32; 3]> = Vec::new();
        let mut video_grids: Vec<[i32; 3]> = Vec::new();
        let mut deepstack_by_tap: Vec<Vec<Array>> = Vec::new();
        let merge = vision.spatial_merge_size;

        let mut push_deepstack = |deepstack: Vec<Array>| -> CoreResult<()> {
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

        let release_now = self.offload_policy.is_sequential() || release_tower;
        let release_guard = release_now.then(|| vision.tower.release_guard());

        let encoding = crate::decode::image_encoding::begin();
        let held_before = footprint.as_mut().map(|read| read());
        for m in messages {
            for c in &m.content {
                match c {
                    Content::Image(img) => {
                        let (f, deepstack, grid) = vision.encode(img)?;
                        image_counts.push(f.shape()[0] as usize);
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
                            "[mlx-llama] the Qwen-VL prefill carries no audio; an audio block \
                             reached it, which the capability gate should have rejected"
                                .to_string(),
                        ))
                    }
                }
            }
        }

        if self.model.qwen4().is_some() || release_now {
            // Materialize the encoded visual outputs BEFORE releasing the vision tower so MLX's
            // lazy graph no longer retains strong references to vision-tower buffers.
            let rows = || feats.iter().chain(deepstack_by_tap.iter().flatten());
            MlxExecPolicy::new()
                .materialize_all(rows())
                .map_err(|e| to_core(e.into()))?;
            if release_guard.is_some() {
                drop(release_guard);
            } else {
                mlx_rs::memory::clear_cache();
            }
            if let Some((read, held_before)) = footprint.zip(held_before) {
                let rows = rows().map(|a| a.nbytes() as u64).sum();
                wait_for_encoder_memory(read, held_before, rows).map_err(to_core)?;
            }
        } else {
            drop(release_guard);
        }
        drop(encoding);

        // Expand both placeholder tokens to their per-occurrence counts. Each call only touches its
        // own token, so order across the two is preserved and the result interleaves correctly.
        let img_id = vision.image_token_id;
        let vid_id = vision.video_token_id;
        let expanded =
            crate::models::qwen35::expand_vision_placeholders(prompt_ids, img_id, &image_counts)
                .map_err(to_core)?;
        let expanded =
            crate::models::qwen35::expand_vision_placeholders(&expanded, vid_id, &video_counts)
                .map_err(to_core)?;
        let visual_pos_mask: Vec<bool> = expanded
            .iter()
            .map(|&id| id == img_id || id == vid_id)
            .collect();

        let refs: Vec<&Array> = feats.iter().collect();
        let all_features = match refs.as_slice() {
            [one] => (*one).clone(),
            many => concatenate_axis(many, 0).map_err(|e| to_core(e.into()))?,
        };
        let mut deepstack = Vec::with_capacity(deepstack_by_tap.len());
        for by_visual in deepstack_by_tap {
            let refs: Vec<&Array> = by_visual.iter().collect();
            deepstack.push(match refs.as_slice() {
                [one] => (*one).clone(),
                many => concatenate_axis(many, 0).map_err(|e| to_core(e.into()))?,
            });
        }

        // Embed the expanded ids, splice in the vision features (image+video placeholder rows), and
        // compute interleaved-M-RoPE positions over both image and video grids — through the shared
        // `VlmDecode` seam, identical for whichever decoder powers this VLM (Qwen3.6 hybrid or
        // Qwen3-VL generic-causal).
        let placeholders = [img_id, vid_id];
        let model = self.model.as_vlm();
        let embeds = model
            .embed_input_ids(&input_ids(&expanded))
            .map_err(to_core)?;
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

#[cfg(feature = "campaign")]
fn campaign_cancellation_probe_request() -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::text(
            Role::User,
            "Reply with exactly these words: alpha beta gamma delta epsilon zeta eta theta.",
        )],
        sampling: Sampling::greedy(),
        max_new_tokens: 16,
        seed: Some(0),
        thinking: ThinkingMode::Disabled,
        ..Default::default()
    }
}

/// Adapts a `core_llm::ReasoningJsonMask` to the engine's [`ConstraintMask`] decode seam.
struct JsonMask<'a> {
    inner: core_llm::ReasoningJsonMask<'a>,
}

impl<'a> JsonMask<'a> {
    #[cfg(test)]
    fn new(
        table: &'a ConstraintDecodeTable,
        stop_ids: impl IntoIterator<Item = u32>,
        reasoning: bool,
    ) -> Self {
        Self::for_constraint(&Constraint::Json, table, stop_ids, reasoning)
    }

    /// Enforce `constraint` (any [`Constraint`] kind) once the reasoning block, if open, closes.
    fn for_constraint(
        constraint: &Constraint,
        table: &'a ConstraintDecodeTable,
        stop_ids: impl IntoIterator<Item = u32>,
        reasoning: bool,
    ) -> Self {
        Self {
            inner: core_llm::ReasoningJsonMask::for_constraint(
                constraint, table, stop_ids, reasoning,
            ),
        }
    }

    /// End the reasoning at `token` only, when there is one, and not at text that spells
    /// `</think>`.
    fn ending_reasoning_at(self, token: Option<i32>) -> Self {
        Self {
            inner: self
                .inner
                .closed_by(token.and_then(|t| u32::try_from(t).ok())),
        }
    }

    /// Permit opening a reasoning block at token 0 via `open` + `suffix` (e.g. Gemma 4
    /// `<|channel>` + `"thought\n"`) before applying the JSON constraint.
    fn with_optional_open(self, open: Option<u32>, suffix: &'static str) -> Self {
        Self {
            inner: self.inner.with_optional_open(open, suffix),
        }
    }
}

impl ConstraintMask for JsonMask<'_> {
    fn allowed(&mut self) -> &[bool] {
        self.inner.allowed()
    }

    fn allowed_packed(&mut self, vocab: usize) -> std::borrow::Cow<'_, [u32]> {
        self.allowed_packed_cached(vocab).0
    }

    fn allowed_packed_cached(
        &mut self,
        vocab: usize,
    ) -> (std::borrow::Cow<'_, [u32]>, Option<u64>, bool) {
        self.inner.allowed_packed_cached(vocab)
    }

    fn accept(&mut self, token: i32) {
        self.inner.accept(token);
    }
}

impl RewindableConstraintMask for JsonMask<'_> {
    fn checkpoint(&self) -> usize {
        self.inner.checkpoint()
    }

    fn rewind(&mut self, checkpoint: usize) {
        self.inner.rewind(checkpoint);
    }

    fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
        self.inner.forced_tokens(max_len)
    }
}

/// Use the model's own Jinja `chat_template` (from `tokenizer_config.json`, story 7164) when
/// present; otherwise fall back to the typed Llama-3 template. Also reports two template-gated
/// capabilities, detected from the source (not the family, matching the transformers convention):
/// - **thinking** — the template gates an `enable_thinking` kwarg (sc-7585).
/// - **tools** — the template renders either tagged tool-call blocks or the bare JSON format shipped
///   by Llama 3.2.
#[cfg(test)]
fn tool_call_format(source: &str) -> Option<ToolCallFormat> {
    ToolCallFormat::from_template_source(source)
}

fn load_provider_tokenizer(
    dir: &Path,
    arch: Architecture,
    qwen4: Option<&Qwen4Moe>,
) -> CoreResult<Tokenizer> {
    if arch == Architecture::Glimmer {
        core_llm::glimmer::load_tokenizer(dir)
    } else if qwen4.is_some() {
        core_llm::qwen4::load_tokenizer(dir)
    } else if arch == Architecture::Gemma4 {
        core_llm::gemma4::load_tokenizer(dir)
    } else {
        crate::__model_input_reader!(
            Tokenizer::from_file(dir.join("tokenizer.json")),
            "crates/llm/mlx-llm/src/provider.rs::load_admitted::Tokenizer::from_file@87862",
            Tokenizer,
            dir.join("tokenizer.json"),
            |__model_input_path| Tokenizer::from_file(__model_input_path)
        )
    }
}

fn resolve_chat_template(
    dir: &Path,
    arch: Architecture,
    qwen4: Option<&Qwen4Moe>,
) -> ResolvedChatTemplate {
    ResolvedChatTemplate::builtin(arch, qwen4).unwrap_or_else(|| load_chat_template(dir))
}

fn load_chat_template(dir: &Path) -> ResolvedChatTemplate {
    // The sidecar `chat_template.jinja` wins over the embedded key — see `sidecar_chat_template`.
    if let Some(t) = sidecar_chat_template(dir) {
        return ResolvedChatTemplate::from_jinja(t);
    }
    match JinjaChatTemplate::from_tokenizer_config_file(dir.join("tokenizer_config.json")) {
        Ok(t) => ResolvedChatTemplate::from_jinja(t),
        Err(_) => ResolvedChatTemplate::llama3_default(),
    }
}

/// Match the text-only `generate_inner` rendering/tokenization path without loading weights.
/// Campaign preflight uses this before MLX admission; the product still revalidates at dispatch.
#[cfg(feature = "campaign")]
pub(crate) fn campaign_preflight_request_tokens(
    snapshot: &Path,
    request: &TextLlmRequest,
) -> CoreResult<u64> {
    let cfg_value = read_json(snapshot, "config.json");
    let arch = cfg_value
        .as_ref()
        .and_then(|v| Architecture::from_config(v).ok())
        .unwrap_or(Architecture::Llama);
    let qwen4 = cfg_value
        .as_ref()
        .and_then(|v| Qwen4Moe::from_config(v).ok().flatten());
    let tokenizer = load_provider_tokenizer(snapshot, arch, qwen4.as_ref())?;
    let template = resolve_chat_template(snapshot, arch, qwen4.as_ref()).template;
    let segments = template.render_segments(
        &request.messages,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: request.enable_thinking_kwarg(),
            reasoning_effort: request.reasoning_effort,
            preserve_thinking: request.preserve_thinking,
            tools: &request.tools,
            date_string: Some(crate::campaign::CAMPAIGN_CHAT_TEMPLATE_DATE_STRING),
        },
    )?;
    u64::try_from(tokenizer.encode_segments(&segments)?.len())
        .ok()
        .and_then(|tokens| tokens.checked_add(u64::from(request.max_new_tokens)))
        .ok_or_else(|| {
            CoreError::InvalidRequest("campaign rendered request token count overflow".into())
        })
}

#[cfg(feature = "campaign")]
pub(crate) fn campaign_preflight_cancellation_tokens(snapshot: &Path) -> CoreResult<u64> {
    campaign_preflight_request_tokens(snapshot, &campaign_cancellation_probe_request())
}

/// The modern HF layout ships the chat template as a **separate `chat_template.jinja`** beside
/// `tokenizer_config.json` rather than inside it (transformers writes it that way for newer
/// releases — `google/gemma-4-12B-it` is one, and its `tokenizer_config.json` carries no
/// `chat_template` key at all).
///
/// Reading only the embedded key means such a snapshot silently falls back to the typed Llama-3
/// default: the prompt still renders, the model still generates, and every assertion about shapes
/// and lengths still passes — it just answers badly, because it is being addressed in a chat format
/// it was never trained on. Prefer the sidecar file, then the embedded key, then the default.
///
/// BOS/EOS still come from `tokenizer_config.json`; the sidecar carries only the template body.
fn sidecar_chat_template(dir: &Path) -> Option<JinjaChatTemplate> {
    let source = crate::__model_input_reader!(
        std::fs::read_to_string(dir.join("chat_template.jinja")),
        "crates/llm/mlx-llm/src/provider.rs::sidecar_chat_template::std::fs::read_to_string@120781",
        ArtifactInput,
        dir.join("chat_template.jinja"),
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )
    .ok()?;
    if source.trim().is_empty() {
        return None;
    }
    let (bos, eos) = tokenizer_special_tokens(dir);
    Some(JinjaChatTemplate::with_tokens(source, bos, eos))
}

/// `(bos_token, eos_token)` strings from `tokenizer_config.json`, empty when absent. Each may be a
/// bare string or an `AddedToken` object carrying `content`.
fn tokenizer_special_tokens(dir: &Path) -> (String, String) {
    let Some(v) = read_json(dir, "tokenizer_config.json") else {
        return (String::new(), String::new());
    };
    let token = |key: &str| -> String {
        match v.get(key) {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Object(o)) => o
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or_default()
                .to_string(),
            _ => String::new(),
        }
    };
    (token("bos_token"), token("eos_token"))
}

/// Run a piece of answer-channel text through the tool-call segmenter when active, returning the
/// plain-content runs to stream (tool-call blocks lifted out + parsed). With no segmenter the text
/// passes straight through, so the non-tools path is byte-identical to before.
fn tool_pieces(seg: &mut Option<ToolCallSegmenter>, text: &str, structural: bool) -> Vec<String> {
    match seg {
        Some(ts) => ts.push_token(text, structural),
        None => vec![text.to_string()],
    }
}

/// Parse the complete bare JSON tool-call form emitted by Llama 3.2. This is deliberately an
/// end-of-generation operation: unlike tagged formats, raw JSON has no streaming boundary that can
/// distinguish a tool call from ordinary answer text until the document is complete.
fn bare_json_tool_calls(text: &str, tools: &[core_llm::ToolSpec]) -> Vec<ToolCall> {
    let mut parser = ToolCallSegmenter::new(tools);
    let wrapped = format!("<tool_call>{text}</tool_call>");
    let mut remainder = parser.push(&wrapped).concat();
    remainder.push_str(&parser.flush().concat());
    let calls = parser.take_calls();
    if remainder.trim().is_empty() {
        calls
    } else {
        Vec::new()
    }
}

/// Push one content piece through the stop matcher and emit the released text as a Content token
/// event. Shared by the streaming loop and the end-of-generation tails. `*last_id` / `*emit_index`
/// advance only when text is actually emitted, so the contract's token index stays gap-free across
/// stripped markers and lifted-out tool-call blocks.
#[allow(clippy::too_many_arguments)]
fn emit_content(
    piece: &str,
    id: u32,
    stop_matcher: &mut StopMatcher,
    streamed: &mut String,
    emit_index: &mut usize,
    last_id: &mut u32,
    halt: &std::cell::Cell<bool>,
    on_event: &mut dyn FnMut(CoreEvent),
) {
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

/// One generation's token-to-text pipeline (shared by the single-request decode and, sc-20681,
/// the batched one): incremental detokenization (holding back lossy U+FFFD placeholders so a
/// multi-byte character split across BPE tokens streams intact — sc-12452), the thinking
/// segmenter (reasoning vs answer), the tool-call segmenter (lifts `<tool_call>` blocks out of the
/// answer) and the stop matcher (trims a stop string and trips `halt`), emitting contract token
/// events as text is released.
struct TextPipeline<'a> {
    tokenizer: &'a Tokenizer,
    acc: Vec<u32>,
    detok: IncrementalDetok,
    segmenter: Option<ThinkingSegmenter>,
    tool_seg: Option<ToolCallSegmenter>,
    stop_matcher: StopMatcher,
    /// Content emitted as the matchers release it.
    streamed: String,
    /// Reasoning text, accumulated from the Thinking channel (sc-7585).
    thinking_buf: String,
    /// Contract token index: a running counter over *emitted* events, not the raw decode step —
    /// detok hold-backs and stripped `<think>`/`</think>` marker tokens produce no event, so this
    /// stays gap-free (and equals the step in the common one-delta-per-token case).
    emit_index: usize,
    /// Id of the last emitted token, for flushed-tail events.
    last_id: u32,
}

impl<'a> TextPipeline<'a> {
    fn new(
        tokenizer: &'a Tokenizer,
        segmenter: Option<ThinkingSegmenter>,
        tool_seg: Option<ToolCallSegmenter>,
        stop_matcher: StopMatcher,
    ) -> Self {
        Self {
            tokenizer,
            acc: Vec::new(),
            detok: IncrementalDetok::new(),
            segmenter,
            tool_seg,
            stop_matcher,
            streamed: String::new(),
            thinking_buf: String::new(),
            emit_index: 0,
            last_id: 0,
        }
    }

    /// One generated token: re-decode the running sequence, emit the new suffix through the
    /// segmenters and the stop matcher.
    fn push(&mut self, id: u32, halt: &std::cell::Cell<bool>, on_event: &mut dyn FnMut(CoreEvent)) {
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
                            // Answer text → tool segmenter (lifts out tool-call blocks) → stop
                            // matcher → emit.
                            for piece in tool_pieces(&mut self.tool_seg, &span.text, structural) {
                                emit_content(
                                    &piece,
                                    id,
                                    &mut self.stop_matcher,
                                    &mut self.streamed,
                                    &mut self.emit_index,
                                    &mut self.last_id,
                                    halt,
                                    &mut *on_event,
                                );
                            }
                        }
                    }
                }
            }
            None => {
                for piece in tool_pieces(&mut self.tool_seg, &delta, structural) {
                    emit_content(
                        &piece,
                        id,
                        &mut self.stop_matcher,
                        &mut self.streamed,
                        &mut self.emit_index,
                        &mut self.last_id,
                        halt,
                        &mut *on_event,
                    );
                }
            }
        }
    }

    /// End-of-generation tails, in pipeline order. First the thinking segmenter's held-back
    /// partial marker (it turned out not to begin a marker) as current-channel text — reasoning
    /// straight out, answer through the tool segmenter; then the tool segmenter's own tail (held
    /// partial `<tool_call>` / an unterminated block surfaced as content); then the stop matcher's
    /// held-back partial stop. Returns the streamed answer, the reasoning and the tool segmenter.
    fn finish(
        mut self,
        halt: &std::cell::Cell<bool>,
        stop_active: bool,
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
                            let id = self.last_id;
                            emit_content(
                                &piece,
                                id,
                                &mut self.stop_matcher,
                                &mut self.streamed,
                                &mut self.emit_index,
                                &mut self.last_id,
                                halt,
                                &mut *on_event,
                            );
                        }
                    }
                }
            }
        }
        if let Some(ts) = self.tool_seg.as_mut() {
            for piece in ts.flush() {
                let id = self.last_id;
                emit_content(
                    &piece,
                    id,
                    &mut self.stop_matcher,
                    &mut self.streamed,
                    &mut self.emit_index,
                    &mut self.last_id,
                    halt,
                    &mut *on_event,
                );
            }
        }
        // If generation ended for any reason other than a stop string, flush the stop matcher's
        // held-back tail (a partial stop-prefix that never completed) — real output to
        // stream/return.
        if stop_active && !halt.get() {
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

/// The numeric policy a completed report binds: the resident projection format the loaded
/// decoder holds and the device. Recorded for every load — a dense load (`requested = None`)
/// observes its resident format too; `requested_quantization` is then `null`.
pub(crate) fn numeric_policy(report: &core_llm::LoadReport, quantized: bool) -> serde_json::Value {
    let mut policy = serde_json::json!({
        "requested_quantization": report.requested.map(|requested| format!("{requested:?}")),
        "resident_projection_quantized": quantized || !report.projections.is_empty(),
        "device": "metal",
    });
    if !report.projections.is_empty() {
        policy["native_projection_kinds"] = serde_json::json!(report
            .projections
            .iter()
            .map(|p| &p.kind)
            .collect::<Vec<_>>());
    }
    policy
}

impl TextLlm for LlamaProvider {
    fn descriptor(&self) -> &TextLlmDescriptor {
        &self.descriptor
    }

    fn clear_prefix_cache(&self) {
        self.clear_prefix_cache();
    }

    fn synchronize_before_release(&self) -> CoreResult<()> {
        self.execution_fence
            .synchronize(crate::primitives::synchronize_stream)
            .map_err(to_core)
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
        let mut report = self.load_report.clone();
        if let (Some(_), Decoder::Causal(model)) = (&self.glimmer, &self.model) {
            report.projections.extend(model.glimmer_projection_report());
        }
        Some(report)
    }

    fn glimmer_load(
        &self,
    ) -> Option<(
        &core_llm::adapter::glimmer::Base,
        core_llm::glimmer::source::Mode,
    )> {
        Some((self.glimmer_base()?, self.glimmer_mode()?))
    }

    fn adapter_identity(&self) -> Option<&core_llm::adapter::AdapterIdentity> {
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
        scope.observe_numeric_policy(numeric_policy(&self.load_report, self.is_quantized()));
        if let Some(identity) = self.adapter_identity.as_ref() {
            scope.observe_adapter_digest(&identity.adapter_digest);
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
        self.generate_inner(req, on_event, None, None, None)
    }

    fn generate_with_strict_tool_completion(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
    ) -> CoreResult<StrictTextLlmOutput> {
        self.generate_single(
            req,
            on_event,
            None,
            None,
            None,
            AutoResolveFlags {
                strict_tool_completion: true,
                ..AutoResolveFlags::default()
            },
        )
    }

    /// Continuous batching of eligible requests across both [`CausalLm`] and hybrid [`Qwen35Model`]
    /// decoders:
    /// - On [`CausalLm`], plain non-speculative text generations run through
    ///   [`crate::decode::generate_continuous_kv`] with dense paged KV (`BatchedDecode`).
    /// - On [`Qwen35Model`] (`is_continuous_capable()`), text and multimodal image/video requests
    ///   (with JSON constraints, stop strings, tools, thinking, and `Speculative::Off | Auto`)
    ///   run through `crate::decode::continuous::generate_continuous_qwen35_slots` up to the
    ///   per-slot hybrid memory admission ceiling (clamping cleanly down to `B = 1` under tight
    ///   memory without refusal).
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
                    scope.observe_numeric_policy(numeric_policy(
                        &self.load_report,
                        self.is_quantized(),
                    ));
                    if let Some(identity) = self.adapter_identity.as_ref() {
                        scope.observe_adapter_digest(&identity.adapter_digest);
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

/// Tokens per compressed page of the provider's batched decode.
const BATCH_PAGE_TOKENS: usize = 64;

#[derive(Clone, Copy, Debug)]
struct BatchExecutionMeta {
    resolved_seed: u64,
    prompt_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Qwen35BatchGeometry {
    pub adapter_workspace_per_token: u64,
    pub recurrent_bytes_per_slot: u64,
    pub full_attn_layers: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub kv_element_bytes: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub vocab_size: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Qwen35BatchSlotGeom {
    pub admitted_prompt: usize,
    pub max_new_tokens: u32,
    /// Qwen4's index and lookup state ([`Qwen35Config::qwen4_state_bytes`]).
    pub qwen4_state: u64,
    pub single_prefill_workspace: u64,
}

pub(crate) fn qwen35_batch_persistent_slot_bytes(
    geom: Qwen35BatchGeometry,
    slot: Qwen35BatchSlotGeom,
) -> Option<u64> {
    let total = u64::try_from(slot.admitted_prompt)
        .ok()?
        .checked_add(u64::from(slot.max_new_tokens))?;
    let kv_shape = core_llm::KvCacheShape {
        layers: geom.full_attn_layers,
        kv_heads: geom.kv_heads,
        head_dim: geom.head_dim,
        element_bytes: geom.kv_element_bytes,
    };
    let full_kv = crate::kv_policy::dense_final_kv_bytes(kv_shape, total)?;
    geom.recurrent_bytes_per_slot
        .checked_add(full_kv)?
        .checked_add(slot.qwen4_state)
}

pub(crate) fn qwen35_batch_step_workspace_bytes(
    geom: Qwen35BatchGeometry,
    k: usize,
) -> Option<u64> {
    let k = u64::try_from(k.max(1)).ok()?;
    let per_token_act = geom
        .intermediate_size
        .checked_mul(3)?
        .checked_add(geom.hidden_size.checked_mul(8)?)?
        .checked_add(geom.kv_heads.checked_mul(geom.head_dim)?.checked_mul(2)?)?
        .checked_mul(geom.kv_element_bytes)?
        .checked_add(geom.adapter_workspace_per_token)?;
    let logits = k.checked_mul(geom.vocab_size)?.checked_mul(4)?;
    k.checked_mul(per_token_act)?.checked_add(logits)
}

pub(crate) fn qwen35_batch_peak_bytes(
    geom: Qwen35BatchGeometry,
    slots: &[Qwen35BatchSlotGeom],
    k: usize,
) -> Option<u64> {
    if k == 0 || k > slots.len() {
        return None;
    }
    let mut persistent = slots
        .iter()
        .map(|&s| qwen35_batch_persistent_slot_bytes(geom, s))
        .collect::<Option<Vec<_>>>()?;
    persistent.sort_unstable_by(|a, b| b.cmp(a));
    let sum_persistent = checked_sum(persistent.into_iter().take(k))?;
    let max_prefill_ws = slots
        .iter()
        .map(|s| s.single_prefill_workspace)
        .max()
        .unwrap_or(0);
    let step_ws = qwen35_batch_step_workspace_bytes(geom, k)?;
    sum_persistent.checked_add(max_prefill_ws.max(step_ws))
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
    let width = spec.verify_width.max(1);
    let width_u64 = u64::try_from(width).ok()?;
    let draft_tokens = width_u64.saturating_sub(1);
    let kv_shape = core_llm::KvCacheShape {
        layers: geom.full_attn_layers,
        kv_heads: geom.kv_heads,
        head_dim: geom.head_dim,
        element_bytes: geom.kv_element_bytes,
    };
    let checkpoint_per_slot = geom.recurrent_bytes_per_slot.checked_mul(width_u64)?;

    let mut persistent = Vec::with_capacity(slots.len());
    for &s in slots {
        let total = u64::try_from(s.admitted_prompt)
            .ok()?
            .checked_add(u64::from(s.max_new_tokens))?
            .checked_add(draft_tokens)?;
        let full_kv = crate::kv_policy::dense_final_kv_bytes(kv_shape, total)?;
        // MTP keeps live KV plus its `after_cur` rollback snapshot (2x upper bound).
        let mtp_bytes = spec
            .mtp_kv_per_token_bytes
            .checked_mul(total)?
            .checked_mul(2)?;
        let slot_bytes = geom
            .recurrent_bytes_per_slot
            .checked_add(checkpoint_per_slot)?
            .checked_add(full_kv)?
            .checked_add(s.qwen4_state)?
            .checked_add(mtp_bytes)?
            .checked_add(spec.block_draft_bytes_per_slot)?;
        persistent.push(slot_bytes);
    }
    persistent.sort_unstable_by(|a, b| b.cmp(a));
    let sum_persistent = checked_sum(persistent.into_iter().take(k))?;
    let max_prefill_ws = slots
        .iter()
        .map(|s| s.single_prefill_workspace)
        .max()
        .unwrap_or(0);
    let verify_tokens = k.checked_mul(width)?;
    let step_ws = qwen35_batch_step_workspace_bytes(geom, verify_tokens)?;
    sum_persistent.checked_add(max_prefill_ws.max(step_ws))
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

struct PreparedQwen35Slot {
    orig_index: usize,
    opens_thinking: bool,
    prompt_ids: Vec<i32>,
    multimodal: bool,
    vision_workspace: u64,
    geom: Qwen35BatchSlotGeom,
    requested_speculative: core_llm::Speculative,
    resolved_plan: SpeculativePlan,
    resolution_fallback: Option<String>,
}

struct ContinuousReportSpec {
    constrained: bool,
    prompt_len: usize,
    generated_tokens: usize,
    target_forwards: u64,
    prefill_forwards: u64,
    multimodal: bool,
    fused_path: core_llm::PathReport,
    proposer: ProposerKind,
    draft_tokens: Option<u32>,
    proposed_tokens: u64,
    accepted_tokens: u64,
    verify_steps: u64,
    draft_time: Option<core_llm::DraftTime>,
    lookup_cascade_steps: u64,
    lookup_cascade_accepted: u64,
    extra_fallbacks: Vec<String>,
    dropped_for_memory: bool,
}

impl LlamaProvider {
    /// Whether `req` is eligible for continuous batched execution on the active decoder.
    fn batchable(&self, req: &TextLlmRequest) -> bool {
        if req.capture_policy_trace || !collect_audio(&req.messages).is_empty() {
            return false;
        }
        match &self.model {
            Decoder::Causal(_) => {
                let spec = req.speculative_or(self.speculative_default);
                if self.glimmer.is_some() {
                    return spec == core_llm::Speculative::Off;
                }
                let spec_ok = spec == core_llm::Speculative::Off
                    || (self.has_gemma4_assistant()
                        && matches!(
                            spec,
                            core_llm::Speculative::Auto
                                | core_llm::Speculative::Proposer {
                                    proposer: SpeculativeProposer::DraftModel,
                                    ..
                                }
                        ));
                (self.gemma4_vision.is_some()
                    || (collect_images(&req.messages).is_empty()
                        && collect_videos(&req.messages).is_empty()))
                    && req.constraint.is_none()
                    && req.tools.is_empty()
                    && req.stop.is_empty()
                    && spec_ok
            }
            Decoder::Qwen35(model) => {
                model.is_continuous_capable()
                    && self.gemma4.is_none()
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
            crate::primitives::sampler::sampler_path(&params, spec.constrained).to_string()
        };
        let (prefix_path, prefix_reason) = prefix_path_for(
            self.prefix.borrow().budget_bytes() > 0,
            spec.multimodal,
            false,
        );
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
        let kv_label = match &self.model {
            Decoder::Causal(_) if self.glimmer.is_some() => "growing",
            Decoder::Causal(_) => "paged",
            Decoder::Qwen35(_) => "growing",
        };
        let draft = (spec.proposer == ProposerKind::BlockDraft)
            .then(|| self.block_draft.as_ref().map(|d| d.report.clone()))
            .flatten();
        core_llm::DecodeReport {
            path: "continuous".into(),
            proposer: spec.proposer,
            draft_tokens: spec.draft_tokens,
            draft,
            sampler: sampler_path,
            kv_cache: kv_label.into(),
            attention: "gqa".into(),
            cuda_graphs: core_llm::CudaGraphsReport {
                enabled: false,
                path: "none".into(),
                ..core_llm::CudaGraphsReport::default()
            },
            graph_path: "none".into(),
            nvfp4_projections: core_llm::PathReport {
                path: "none".into(),
                reason: None,
            },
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
                path: prefix_path.into(),
                reason: prefix_reason.map(str::to_string),
            },
            prefix_checkpoints: None,
            adaptive_speculative,
            fallbacks,
            tree_verify: None,
            draft_time: spec.draft_time,
            phase_timings: Default::default(),
        }
    }

    /// Decode eligible `indices` of `reqs` together on the active decoder.
    fn generate_batch_with_meta(
        &self,
        reqs: &[TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        match &self.model {
            Decoder::Causal(model) => {
                if !self.has_gemma4_assistant() {
                    return self.generate_causal_batch(model, reqs, indices, on_event);
                }
                let mut plain_indices = Vec::new();
                let mut assistant_indices = Vec::new();
                for &i in indices {
                    if reqs[i].speculative_or(self.speculative_default)
                        == core_llm::Speculative::Off
                    {
                        plain_indices.push(i);
                    } else {
                        assistant_indices.push(i);
                    }
                }
                let mut results = Vec::new();
                if plain_indices.len() >= 2 {
                    results.extend(self.generate_causal_batch(
                        model,
                        reqs,
                        &plain_indices,
                        on_event,
                    ));
                }
                if assistant_indices.len() >= 2 {
                    results.extend(self.generate_gemma4_assistant_batch_for_provider(
                        model,
                        reqs,
                        &assistant_indices,
                        on_event,
                    ));
                }
                results
            }
            Decoder::Qwen35(model) => {
                let results = self.generate_qwen35_batch(model, reqs, indices, on_event);
                self.release_qwen4_request();
                results
            }
        }
    }

    /// Peak native memory required for a left-padded MLX Gemma 4 assistant batch
    /// (`slots = (admitted_prompt, max_new_tokens, max_verify_width, vision_workspace)`).
    ///
    /// Prices:
    /// - each lane's speculative request at the shared left-padded prompt width `max_prompt` and
    ///   the conservative accumulated-gap physical generation cap
    ///   [`core_llm::gemma4_speculative_batch_physical_gen_cap`] (covering left-padded KV columns,
    ///   permanent per-round acceptance gaps across lanes, and the per-step verify overshoot);
    /// - both `[B, 1, max_prompt, max_prompt]` additive prefill masks (`full` and `sliding`) that
    ///   `CausalLm::build_gemma4_batched_prefill_masks` allocates unconditionally (host `Vec<f32>`,
    ///   MLX `f32` staging array, and cast compute-dtype array);
    /// - both `[B, 1, 1 + max_width, peak_k]` verify-step masks at peak physical KV width.
    pub(crate) fn gemma4_assistant_batch_required_bytes(
        &self,
        model: &CausalLm,
        slots: &[(usize, u32, usize, u64)],
    ) -> Option<u64> {
        let n = u64::try_from(slots.len()).ok()?;
        if n == 0 {
            return Some(0);
        }
        let max_prompt = slots.iter().map(|&(p, _, _, _)| p).max()?;
        let max_width = slots.iter().map(|&(_, _, w, _)| w).max()?;
        let gens: Vec<u32> = slots.iter().map(|&(_, g, _, _)| g).collect();
        let max_width_u32 = u32::try_from(max_width).ok()?;
        let physical_gen_cap =
            core_llm::gemma4_speculative_batch_physical_gen_cap(&gens, max_width_u32);
        let physical_gen_u32 = u32::try_from(physical_gen_cap).ok()?;

        let mut slots_bytes = 0u64;
        for &(_, _, width, vision_workspace) in slots {
            let route = SpeculativeRoute::DraftModel { width };
            let lane_bytes = self.speculative_request_bytes(
                route,
                None,
                max_prompt,
                physical_gen_u32,
                vision_workspace,
            )?;
            slots_bytes = slots_bytes.checked_add(lane_bytes)?;
        }

        let mp_u64 = u64::try_from(max_prompt).ok()?;
        let dtype_bytes = crate::primitives::nn::dtype_bytes(model.compute_dtype());
        // `build_gemma4_batched_prefill_masks` allocates both `full_data` and `sliding_data`
        // (`Vec<f32>` + MLX F32 `Array::from_slice` + `.as_dtype(compute_dtype)`).
        let bytes_per_mask_elem = 4u64.checked_add(4)?.checked_add(dtype_bytes)?;
        let prefill_masks_bytes = 2u64
            .checked_mul(n)?
            .checked_mul(mp_u64)?
            .checked_mul(mp_u64)?
            .checked_mul(bytes_per_mask_elem)?;

        // Verify-step explicit full + sliding masks `[B, 1, 1 + max_width, peak_k]`.
        let peak_k = mp_u64
            .checked_add(physical_gen_cap)?
            .checked_add(u64::from(max_width_u32))?;
        let verify_q = 1u64.checked_add(u64::from(max_width_u32))?;
        let verify_masks_bytes = 2u64
            .checked_mul(n)?
            .checked_mul(verify_q)?
            .checked_mul(peak_k)?
            .checked_mul(bytes_per_mask_elem)?;

        slots_bytes
            .checked_add(prefill_masks_bytes)?
            .checked_add(verify_masks_bytes)
    }

    /// Resolve whether `requested` speculative mode is eligible for batched MLX Gemma 4 assistant
    /// decoding, honoring [`Self::auto_prefers_plain_gemma4_moe_mlx`] so batched `Speculative::Auto`
    /// on Gemma 4 26B-A4B MoE routes straight to plain decoding instead of re-enabling assistant
    /// proposals.
    pub(crate) fn resolve_gemma4_assistant_batch_speculative(
        &self,
        requested: core_llm::Speculative,
        default_depth: u32,
        max_bound: u32,
    ) -> Option<(usize, usize, Option<core_llm::AutoSpeculativePlan>)> {
        match requested {
            core_llm::Speculative::Auto => {
                if self.auto_prefers_plain_gemma4_moe_mlx() {
                    return None;
                }
                let cap_max = self
                    .descriptor
                    .capabilities
                    .proposer(SpeculativeProposer::DraftModel)
                    .map_or(max_bound, |c| c.max_depth.clamp(default_depth, max_bound));
                let rec = default_depth.clamp(1, cap_max);
                let plan = core_llm::AutoSpeculativePlan {
                    candidates: vec![
                        core_llm::AutoCandidate {
                            proposer: ProposerKind::DraftModel,
                            recommended_depth: rec,
                            max_depth: cap_max,
                        },
                        core_llm::AutoCandidate::plain(),
                    ],
                    fallbacks: Vec::new(),
                };
                Some((rec as usize, cap_max as usize, Some(plan)))
            }
            core_llm::Speculative::Proposer {
                proposer: SpeculativeProposer::DraftModel,
                depth,
            } => {
                let resolved = if depth == 0 {
                    default_depth
                } else {
                    depth.clamp(1, max_bound)
                } as usize;
                Some((resolved, resolved, None))
            }
            _ => None,
        }
    }

    /// Decode a batch of Gemma 4 text/multimodal requests together through Google's assistant
    /// draft (`generate_gemma4_assistant_batch`, SW-7411 AC1/E6).
    fn generate_gemma4_assistant_batch_for_provider(
        &self,
        model: &CausalLm,
        reqs: &[TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        let Some((assistant, draft_report)) = self.gemma4_assistant_draft() else {
            return Vec::new();
        };
        let mut results = Vec::new();
        struct PreparedAssistantBatchSlot {
            orig_index: usize,
            opens_thinking: bool,
            prompt_ids: Vec<i32>,
            multimodal: Option<(mlx_rs::Array, Vec<i32>, Option<Vec<i32>>)>,
            depth: usize,
            max_depth: usize,
            speculative_mode: core_llm::Speculative,
            adaptive_plan: Option<core_llm::AutoSpeculativePlan>,
            seed: u64,
        }
        let available = core_llm::operational_memory_override().and_then(|operational| {
            core_llm::effective_memory_budget(core_llm::available_host_memory_bytes(), operational)
        });
        let available = match available {
            Ok(avail) => avail,
            Err(error) => {
                for &i in indices {
                    results.push((i, Err(CoreError::InvalidRequest(error.to_string()))));
                }
                return results;
            }
        };
        let draft_context = self.draft_context();
        let default_depth = self
            .descriptor
            .capabilities
            .proposer(SpeculativeProposer::DraftModel)
            .map_or(DEFAULT_NUM_ASSISTANT_TOKENS as u32, |c| c.recommended_depth);
        let max_bound = core_llm::verify_depth_bound(&self.descriptor.capabilities).max(1);
        let uses_bidir = model
            .config()
            .gemma4
            .as_ref()
            .is_some_and(|g| g.bidirectional == Some(BidirectionalAttention::Vision));
        let (vis_img, vis_vid) = self.gemma4_vision.as_ref().map_or((None, None), |v| {
            (Some(v.tokens.image_token_id), v.tokens.video_token_id)
        });

        type AssistantBatchSlotSpec = (usize, u32, usize, u64);
        let mut admitted: Vec<PreparedAssistantBatchSlot> = Vec::new();
        let mut admitted_specs: Vec<AssistantBatchSlotSpec> = Vec::new();

        for &i in indices {
            let req = &reqs[i];
            let prep =
                (|| -> CoreResult<Option<(PreparedAssistantBatchSlot, AssistantBatchSlotSpec)>> {
                    self.validate(req)?;
                    if req.cancel.is_cancelled() {
                        return Err(CoreError::Canceled);
                    }
                    let requested = req.speculative_or(self.speculative_default);
                    let Some((depth, mut max_depth, mut adaptive_plan)) = self
                        .resolve_gemma4_assistant_batch_speculative(
                            requested,
                            default_depth,
                            max_bound,
                        )
                    else {
                        return Ok(None);
                    };

                    let _progress = req.install_progress();
                    let (images, videos): (Vec<&ImageRef>, Vec<&VideoRef>) =
                        if self.gemma4_vision.is_some() {
                            (collect_images(&req.messages), collect_videos(&req.messages))
                        } else {
                            (Vec::new(), Vec::new())
                        };
                    let has_media =
                        self.gemma4_vision.is_some() && (!images.is_empty() || !videos.is_empty());
                    let msgs = self.vision_messages(&req.messages, &videos, false)?;
                    let (_prompt, prompt_ids, opens_thinking) =
                        self.render_prompt_with_segments(req, &msgs)?;
                    let (admitted_prompt, vision_ws) = if has_media {
                        self.gemma4_vision_admission(req, &prompt_ids, &images, &videos)?
                    } else {
                        (prompt_ids.len(), 0)
                    };
                    let vision_workspace = vision_ws
                        .checked_add(request_media_workspace_bytes(&req.messages)?)
                        .ok_or_else(|| {
                            CoreError::InvalidRequest("media workspace overflow".into())
                        })?;
                    let max_context = self.descriptor.capabilities.max_context_tokens;
                    validate_context_window(max_context, admitted_prompt, req.max_new_tokens)?;

                    if draft_context > 0 {
                        let base_len = admitted_prompt
                            .saturating_add(req.max_new_tokens as usize)
                            .saturating_add(1);
                        if base_len.saturating_add(depth) > draft_context {
                            return Ok(None);
                        }
                        let ctx_cap = draft_context.saturating_sub(base_len);
                        if max_depth > ctx_cap {
                            max_depth = ctx_cap.max(depth);
                            if let Some(plan) = adaptive_plan.as_mut() {
                                *plan = plan.clone().clamped_to(max_depth as u32);
                            }
                        }
                    }
                    let check_mem = |width: usize| -> CoreResult<Option<(usize, u32, usize, u64)>> {
                        let spec = (admitted_prompt, req.max_new_tokens, width, vision_workspace);
                        let mut candidate_specs = Vec::with_capacity(admitted_specs.len() + 1);
                        candidate_specs.extend_from_slice(&admitted_specs);
                        candidate_specs.push(spec);
                        let total = self
                            .gemma4_assistant_batch_required_bytes(model, &candidate_specs)
                            .ok_or_else(|| {
                                CoreError::InvalidRequest("request memory estimate overflow".into())
                            })?;
                        if core_llm::admit_request_memory_with_geometry(
                            admitted_prompt,
                            req.max_new_tokens,
                            max_context,
                            total,
                            available,
                        )
                        .is_ok()
                        {
                            Ok(Some(spec))
                        } else {
                            Ok(None)
                        }
                    };
                    let accepted_spec = if let Some(spec) = check_mem(max_depth)? {
                        spec
                    } else if max_depth > depth {
                        max_depth = depth;
                        if let Some(plan) = adaptive_plan.as_mut() {
                            *plan = plan.clone().clamped_to(max_depth as u32);
                        }
                        match check_mem(depth)? {
                            Some(spec) => spec,
                            None => return Ok(None),
                        }
                    } else {
                        return Ok(None);
                    };

                    let multimodal = if has_media {
                        let g4 = self.prepare_gemma4_vision(&prompt_ids, req)?;
                        validate_context_window(
                            max_context,
                            g4.expanded_ids.len(),
                            req.max_new_tokens,
                        )?;
                        let blocks = uses_bidir
                            .then(|| {
                                crate::models::llama::gemma4_vision_block_ids(
                                    &g4.expanded_ids,
                                    vis_img,
                                    vis_vid,
                                )
                            })
                            .flatten();
                        Some((g4.embeds, g4.expanded_ids, blocks))
                    } else {
                        None
                    };

                    let seed = req.seed.unwrap_or_else(crate::decode::stream::default_seed);
                    Ok(Some((
                        PreparedAssistantBatchSlot {
                            orig_index: i,
                            opens_thinking,
                            prompt_ids,
                            multimodal,
                            depth,
                            max_depth,
                            speculative_mode: requested,
                            adaptive_plan,
                            seed,
                        },
                        accepted_spec,
                    )))
                })();
            match prep {
                Ok(Some((slot, spec))) => {
                    admitted.push(slot);
                    admitted_specs.push(spec);
                }
                Ok(None) => {}
                Err(error) => results.push((i, Err(error))),
            }
        }
        if admitted.len() < 2 {
            return results;
        }
        if let Err(error) = self.note_execution_stream() {
            let msg = error.to_string();
            results.extend(
                admitted
                    .into_iter()
                    .map(|s| (s.orig_index, Err(to_core(crate::Error::Msg(msg.clone()))))),
            );
            return results;
        }

        let fused_start = crate::primitives::fused::fused_tally();
        let thinking_active = self.descriptor.capabilities.supports_thinking;
        let halts = admitted
            .iter()
            .map(|_| std::cell::Cell::new(false))
            .collect::<Vec<_>>();
        let mut pipelines = admitted
            .iter()
            .map(|s| {
                TextPipeline::new(
                    &self.tokenizer,
                    self.thinking_segmenter(s.opens_thinking),
                    None,
                    StopMatcher::new(Vec::new()),
                )
            })
            .collect::<Vec<_>>();

        let batch_slots: Vec<AssistantBatchSlot> = admitted
            .iter()
            .map(|s| {
                let req = &reqs[s.orig_index];
                AssistantBatchSlot {
                    request: BatchRequest {
                        prompt_ids: s.prompt_ids.clone(),
                        sampling: SamplingParams::from(&req.sampling),
                        seed: Some(s.seed),
                        max_new_tokens: req.max_new_tokens as usize,
                        stop_tokens: self.stop_tokens.clone(),
                    },
                    draft_depth: s.depth,
                    max_draft_depth: s.max_depth,
                    speculative_mode: s.speculative_mode,
                    adaptive_plan: s.adaptive_plan.clone(),
                    multimodal: s.multimodal.clone(),
                    cancel: req.cancel.clone(),
                }
            })
            .collect();

        let _progress = core_llm::install_generation_batch_progress(
            admitted.iter().map(|s| reqs[s.orig_index].progress.clone()),
        );
        let cancel_flag = crate::decode::CancelFlag::new();
        let outcomes = generate_gemma4_assistant_batch(
            model,
            assistant,
            &batch_slots,
            &cancel_flag,
            &mut |b, event| {
                if let StreamEvent::Token { id, .. } = event {
                    let index = admitted[b].orig_index;
                    pipelines[b].push(id as u32, &halts[b], &mut |e| on_event(index, e));
                }
            },
        )
        .map_err(to_core);

        let outputs = match outcomes {
            Ok(outputs) => outputs,
            Err(error) => {
                let msg = error.to_string();
                let mut err_opt = Some(error);
                for s in &admitted {
                    let err = err_opt
                        .take()
                        .unwrap_or_else(|| CoreError::Msg(msg.clone()));
                    results.push((s.orig_index, Err(err)));
                }
                return results;
            }
        };

        let fused_path = crate::primitives::fused::fused_tally()
            .since(&fused_start)
            .path_report();
        for ((s, (pipeline, halt)), out) in admitted
            .iter()
            .zip(pipelines.into_iter().zip(&halts))
            .zip(outputs)
        {
            let (streamed, thinking_buf, _) =
                pipeline.finish(halt, false, &mut |e| on_event(s.orig_index, e));
            let text = if thinking_active {
                Ok(streamed)
            } else {
                let ids: Vec<u32> = out.output.tokens.iter().map(|&t| t as u32).collect();
                self.tokenizer.decode(&ids, true)
            };
            let text = match text {
                Ok(text) => text,
                Err(error) => {
                    results.push((s.orig_index, Err(error)));
                    continue;
                }
            };
            let finish = if halt.get() {
                CoreFinish::Stop
            } else {
                map_finish(out.output.finish_reason)
            };
            let usage = Usage {
                prompt_tokens: out.prompt_len as u32,
                generated_tokens: out.output.tokens.len() as u32,
            };
            let sampler_label = out
                .sampler_path
                .map_or_else(|| "none".to_string(), |p| p.to_string());
            let (prefix_path, prefix_reason) = prefix_path_for(
                self.prefix.borrow().budget_bytes() > 0,
                out.multimodal,
                false,
            );
            let initial_proposer = out.adaptive_speculative.initial_proposer;
            let decode_report = core_llm::DecodeReport {
                path: "continuous".into(),
                proposer: initial_proposer,
                draft_tokens: (initial_proposer != ProposerKind::None).then_some(s.depth as u32),
                draft: Some(draft_report.clone()),
                sampler: sampler_label,
                kv_cache: "growing".into(),
                attention: "gqa".into(),
                cuda_graphs: core_llm::CudaGraphsReport {
                    enabled: false,
                    path: "none".into(),
                    ..core_llm::CudaGraphsReport::default()
                },
                graph_path: "none".into(),
                nvfp4_projections: core_llm::PathReport {
                    path: "none".into(),
                    reason: None,
                },
                fused_primitives: fused_path.clone(),
                target_forwards: out.target_forwards,
                prefill_forwards: out.prefill_forwards,
                proposed_tokens: out.proposed_tokens,
                accepted_tokens: out.accepted_tokens,
                verify_steps: out.verify_steps,
                replay_forwards: 0,
                discarded_forwards: 0,
                speculative_demoted_at: out.speculative_demoted_at,
                speculative_monitor: out.speculative_monitor,
                prefix_hit_tokens: 0,
                prefix_cache: core_llm::PathReport {
                    path: prefix_path.into(),
                    reason: prefix_reason.map(str::to_string),
                },
                prefix_checkpoints: None,
                adaptive_speculative: Some(out.adaptive_speculative),
                fallbacks: Vec::new(),
                tree_verify: None,
                draft_time: out.draft_time,
                phase_timings: out.phase_timings,
            };
            on_event(
                s.orig_index,
                CoreEvent::Done {
                    finish_reason: finish,
                    usage,
                },
            );
            results.push((
                s.orig_index,
                Ok((
                    TextLlmOutput {
                        text,
                        thinking: (!thinking_buf.is_empty()).then_some(thinking_buf),
                        tool_calls: Vec::new(),
                        usage,
                        mtp: None,
                        timings: None,
                        decode: Some(decode_report),
                        kv_cache: None,
                        finish_reason: Some(finish),
                        commentary: None,
                        assistant_messages: Vec::new(),
                        policy_trace: None,
                    },
                    BatchExecutionMeta {
                        resolved_seed: s.seed,
                        prompt_len: out.prompt_len,
                    },
                )),
            ));
        }
        results
    }

    fn generate_causal_batch(
        &self,
        model: &CausalLm,
        reqs: &[TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        struct AdmittedCausalSlot<'a> {
            media: Vec<core_llm::glimmer::Media<'a>>,
            stream: Option<core_llm::glimmer::ReplyStream<'a>>,
            orig_index: usize,
            opens_thinking: bool,
            prompt_ids: Vec<i32>,
            admitted_prompt: usize,
            multimodal: bool,
        }
        // The price of every Glimmer build's fixed prefill pieces ([`glimmer::prefill_pieces`]).
        let _small_pieces = model
            .decodes_by_row()
            .then(crate::models::qwen35::qwen4::SmallPieces::begin);
        let mut results = Vec::new();
        let mut admitted: Vec<AdmittedCausalSlot<'_>> = Vec::new();
        let available = core_llm::operational_memory_override().and_then(|operational| {
            core_llm::effective_memory_budget(core_llm::available_host_memory_bytes(), operational)
        });
        let mut required_total = self.glimmer.as_ref().map_or(0, |r| r.stack_bytes(model));
        for &i in indices {
            let req = &reqs[i];
            let prepared = (|| -> CoreResult<Option<AdmittedCausalSlot<'_>>> {
                self.validate(req)?;
                if req.cancel.is_cancelled() {
                    return Err(CoreError::Canceled);
                }
                let _progress = req.install_progress();
                let (images, videos): (Vec<&ImageRef>, Vec<&VideoRef>) =
                    if self.gemma4_vision.is_some() {
                        (collect_images(&req.messages), collect_videos(&req.messages))
                    } else {
                        (Vec::new(), Vec::new())
                    };
                let mut media = Vec::new();
                let mut stream = None;
                let (prompt_ids, opens_thinking, admitted_prompt, vision_ws, multimodal) =
                    if let Some(runtime) = &self.glimmer {
                        runtime.check_source()?;
                        let (_, p) = glimmer::render(req, &self.tokenizer)?;
                        let ids: Vec<i32> = p.ids.iter().map(|&id| id as i32).collect();
                        stream = Some(core_llm::glimmer::ReplyStream::new(
                            &self.tokenizer,
                            req,
                            req.constraint.as_ref().map(|_| self.constraint_table()),
                        )?);
                        media = p.media;
                        (
                            ids,
                            false,
                            p.ids.len(),
                            runtime.vision_workspace(&media)?,
                            !media.is_empty(),
                        )
                    } else {
                        let multimodal = self.gemma4_vision.is_some()
                            && (!images.is_empty() || !videos.is_empty());
                        let msgs = self.vision_messages(&req.messages, &videos, false)?;
                        let (_prompt, prompt_ids, opens_thinking) =
                            self.render_prompt_with_segments(req, &msgs)?;
                        let (admitted_prompt, vision_ws) = if multimodal {
                            self.gemma4_vision_admission(req, &prompt_ids, &images, &videos)?
                        } else {
                            (prompt_ids.len(), 0)
                        };
                        (
                            prompt_ids,
                            opens_thinking,
                            admitted_prompt,
                            vision_ws,
                            multimodal,
                        )
                    };
                let vision_workspace = vision_ws
                    .checked_add(request_media_workspace_bytes(&req.messages)?)
                    .ok_or_else(|| CoreError::InvalidRequest("media workspace overflow".into()))?;
                let max_context = self.descriptor.capabilities.max_context_tokens;
                validate_context_window(max_context, admitted_prompt, req.max_new_tokens)?;
                let required = if self.glimmer.is_some() {
                    glimmer::request_bytes(
                        model.config(),
                        admitted_prompt,
                        req.max_new_tokens,
                        self.model.memory_geometry(),
                        vision_workspace,
                        0,
                        self.glimmer.as_deref(),
                    )
                } else {
                    estimate_mlx_request_bytes(
                        admitted_prompt,
                        req.max_new_tokens,
                        self.model.memory_geometry(),
                        vision_workspace,
                        0,
                        self.model.workspace_contract(),
                    )
                }
                .ok_or_else(|| {
                    CoreError::InvalidRequest("request memory estimate overflow".into())
                })?;
                let available = available
                    .as_ref()
                    .map_err(|error| CoreError::InvalidRequest(error.to_string()))?;
                let total = required_total.saturating_add(required);
                if core_llm::admit_request_memory_with_geometry(
                    admitted_prompt,
                    req.max_new_tokens,
                    max_context,
                    total,
                    *available,
                )
                .is_err()
                {
                    return Ok(None);
                }
                required_total = total;
                Ok(Some(AdmittedCausalSlot {
                    orig_index: i,
                    media,
                    stream,
                    opens_thinking,
                    prompt_ids,
                    admitted_prompt,
                    multimodal,
                }))
            })();
            match prepared {
                Ok(Some(slot)) => admitted.push(slot),
                Ok(None) => {}
                Err(error) => results.push((i, Err(error))),
            }
        }
        if admitted.len() < 2 {
            return results;
        }
        if let Err(error) = self.note_execution_stream() {
            let message = error.to_string();
            results.extend(admitted.into_iter().map(|s| {
                (
                    s.orig_index,
                    Err(to_core(crate::Error::Msg(message.clone()))),
                )
            }));
            return results;
        }

        let fused_start = crate::primitives::fused::fused_tally();
        let thinking_active = self.descriptor.capabilities.supports_thinking;
        let halts = admitted
            .iter()
            .map(|_| std::cell::Cell::new(false))
            .collect::<Vec<_>>();
        let mut pipelines = admitted
            .iter()
            .map(|s| {
                TextPipeline::new(
                    &self.tokenizer,
                    self.thinking_segmenter(s.opens_thinking),
                    None,
                    StopMatcher::new(Vec::new()),
                )
            })
            .collect::<Vec<_>>();
        let resolved_seeds = admitted
            .iter()
            .map(|s| {
                reqs[s.orig_index]
                    .seed
                    .unwrap_or_else(crate::decode::stream::default_seed)
            })
            .collect::<Vec<_>>();
        let mut streams = admitted
            .iter_mut()
            .map(|s| s.stream.take())
            .collect::<Vec<_>>();
        let mut masks = admitted
            .iter()
            .map(|s| {
                let req = &reqs[s.orig_index];
                req.constraint.as_ref().map(|_| {
                    core_llm::glimmer::Mask::new(&self.tokenizer, req, self.constraint_table())
                })
            })
            .collect::<Vec<_>>();
        let stops = halts
            .iter()
            .map(|halt| move || halt.get())
            .collect::<Vec<_>>();
        let any_multimodal = self.glimmer.is_some() || admitted.iter().any(|s| s.multimodal);
        let config = crate::decode::ContinuousConfig {
            max_batch: admitted.len(),
            block_size: 16,
            exactness: crate::decode::BatchExactness::Throughput,
        };
        let _progress = core_llm::install_generation_batch_progress(
            admitted.iter().map(|s| reqs[s.orig_index].progress.clone()),
        );

        type BatchSlotOutcomes = Vec<
            CoreResult<(
                crate::decode::GenerationOutput,
                usize,
                Option<core_llm::KvCacheReport>,
            )>,
        >;
        let step_memory = self.step_memory(
            admitted
                .iter()
                .map(|s| (s.admitted_prompt, reqs[s.orig_index].max_new_tokens)),
            SpeculativeRoute::Plain,
        );
        let _step_memory = match step_memory {
            Ok(held) => held,
            Err(error) => {
                let message = error.to_string();
                results.extend(admitted.into_iter().map(|s| {
                    let error = CoreError::InvalidRequest(message.clone());
                    (s.orig_index, Err(error))
                }));
                return results;
            }
        };
        let outcomes: CoreResult<BatchSlotOutcomes> = if any_multimodal {
            let slots = admitted
                .iter()
                .zip(&resolved_seeds)
                .zip(masks.iter_mut().zip(&stops))
                .map(|((s, &seed), (mask, stop))| {
                    let req = &reqs[s.orig_index];
                    let prompt_ids = s.prompt_ids.clone();
                    let multimodal = s.multimodal;
                    let max_context = self.descriptor.capabilities.max_context_tokens;
                    let max_new_tokens = req.max_new_tokens;
                    let prefill: crate::decode::continuous::CausalPrefillFn<'_> =
                        Box::new(move |m, pool| {
                            if let Some(runtime) = &self.glimmer {
                                let mut cache = m.new_cache();
                                let logits = runtime
                                    .prefill(m, &mut cache, &prompt_ids, &s.media, 0)
                                    .map_err(
                                        crate::decode::continuous::CausalPrefillError::Backend,
                                    )?;
                                return Ok(crate::decode::continuous::PrefilledCausalSlot {
                                    cache: Box::new(cache),
                                    logits,
                                    history: prompt_ids,
                                });
                            }
                            let mut cache = crate::primitives::PagedKvCache::with_pool(
                                pool,
                                m.config().num_layers,
                            );
                            if multimodal {
                                let g4 = self
                                    .prepare_gemma4_vision(&prompt_ids, req)
                                    .map_err(crate::decode::continuous::CausalPrefillError::Core)?;
                                validate_context_window(
                                    max_context,
                                    g4.expanded_ids.len(),
                                    max_new_tokens,
                                )
                                .map_err(crate::decode::continuous::CausalPrefillError::Core)?;
                                let (vis_img, vis_vid) =
                                    self.gemma4_vision.as_ref().map_or((None, None), |v| {
                                        (Some(v.tokens.image_token_id), v.tokens.video_token_id)
                                    });
                                let logits = m
                                    .decode_logits_from_embeds_mm(
                                        &g4.embeds,
                                        &g4.expanded_ids,
                                        vis_img,
                                        vis_vid,
                                        &mut cache,
                                        0,
                                    )
                                    .map_err(
                                        crate::decode::continuous::CausalPrefillError::Backend,
                                    )?;
                                Ok(crate::decode::continuous::PrefilledCausalSlot {
                                    cache: Box::new(cache),
                                    logits,
                                    history: g4.expanded_ids,
                                })
                            } else {
                                let logits = m
                                    .decode_logits(&input_ids(&prompt_ids), &mut cache, 0)
                                    .map_err(
                                        crate::decode::continuous::CausalPrefillError::Backend,
                                    )?;
                                Ok(crate::decode::continuous::PrefilledCausalSlot {
                                    cache: Box::new(cache),
                                    logits,
                                    history: prompt_ids,
                                })
                            }
                        });
                    crate::decode::continuous::CausalContinuousSlot {
                        request: crate::decode::BatchRequest {
                            prompt_ids: s.prompt_ids.clone(),
                            sampling: SamplingParams::from(&req.sampling),
                            seed: Some(seed),
                            max_new_tokens: req.max_new_tokens as usize,
                            stop_tokens: if self.glimmer.is_some() {
                                Vec::new()
                            } else {
                                self.stop_tokens.clone()
                            },
                        },
                        prompt_len: s.admitted_prompt,
                        cancel: req.cancel.clone(),
                        prefill,
                        constraint: mask
                            .as_mut()
                            .map(|c| c as &mut dyn RewindableConstraintMask),
                        should_stop: self.glimmer.as_ref().map(|_| stop as &dyn Fn() -> bool),
                    }
                })
                .collect();
            crate::decode::continuous::generate_continuous_causal_slots(
                model,
                slots,
                &config,
                &crate::decode::CancelFlag::new(),
                &mut |b, event| {
                    if let StreamEvent::Token { id, .. } = event {
                        let index = admitted[b].orig_index;
                        if let Some(stream) = streams[b].as_mut() {
                            halts[b].set(stream.push(id as u32, &mut |e| on_event(index, e)));
                        } else {
                            pipelines[b].push(id as u32, &halts[b], &mut |e| on_event(index, e));
                        }
                    }
                },
            )
            .map_err(to_core)
            .map(|vec| {
                vec.into_iter()
                    .map(|res| match res {
                        Ok(o) => Ok((o.output, o.prompt_len, None)),
                        Err(crate::decode::continuous::CausalPrefillError::Core(e)) => Err(e),
                        Err(crate::decode::continuous::CausalPrefillError::Backend(e)) => {
                            Err(to_core(e))
                        }
                    })
                    .collect()
            })
        } else {
            let batch = admitted
                .iter()
                .zip(&resolved_seeds)
                .map(|(s, &seed)| {
                    let req = &reqs[s.orig_index];
                    crate::decode::BatchRequest {
                        prompt_ids: s.prompt_ids.clone(),
                        sampling: SamplingParams::from(&req.sampling),
                        seed: Some(seed),
                        max_new_tokens: req.max_new_tokens as usize,
                        stop_tokens: self.stop_tokens.clone(),
                    }
                })
                .collect::<Vec<_>>();
            let cancels = admitted
                .iter()
                .map(|s| reqs[s.orig_index].cancel.clone())
                .collect::<Vec<_>>();
            let policies = admitted
                .iter()
                .map(|s| reqs[s.orig_index].kv_compression)
                .collect::<Vec<_>>();
            let kv = crate::decode::ContinuousKv {
                policy: core_llm::KvCompressionPolicy::Off,
                family: self.kv_family,
                page_tokens: BATCH_PAGE_TOKENS,
                reader: None,
                prefix: None,
                pool: None,
                model_identity: &self.kv_model_name,
                cancels: &cancels,
                policies: &policies,
                #[cfg(test)]
                experimental_per_sequence_compression: false,
            };
            crate::decode::generate_continuous_kv(
                model,
                &batch,
                &config,
                kv,
                &crate::decode::CancelFlag::new(),
                &mut |b, event| {
                    if let StreamEvent::Token { id, .. } = event {
                        let index = admitted[b].orig_index;
                        pipelines[b].push(id as u32, &halts[b], &mut |e| on_event(index, e));
                    }
                },
            )
            .map_err(to_core)
            .map(|vec| {
                vec.into_iter()
                    .zip(&admitted)
                    .map(|(o, s)| Ok((o.output, s.admitted_prompt, Some(o.kv_cache))))
                    .collect()
            })
        };

        let outputs = match self.settled(outcomes) {
            Ok(outputs) => outputs,
            Err(error) => {
                let message = error.to_string();
                let mut err_opt = Some(error);
                for s in &admitted {
                    let err = err_opt
                        .take()
                        .unwrap_or_else(|| CoreError::Msg(message.clone()));
                    results.push((s.orig_index, Err(err)));
                }
                return results;
            }
        };
        let fused_path = crate::primitives::fused::fused_tally()
            .since(&fused_start)
            .path_report();
        for ((((s, (pipeline, halt)), slot_res), &seed), stream) in admitted
            .iter()
            .zip(pipelines.into_iter().zip(&halts))
            .zip(outputs)
            .zip(&resolved_seeds)
            .zip(streams)
        {
            let (out, prompt_len, kv_cache) = match slot_res {
                Ok(v) => v,
                Err(error) => {
                    results.push((s.orig_index, Err(error)));
                    continue;
                }
            };
            if let Some(runtime) = &self.glimmer {
                if let Err(error) = runtime.check_source() {
                    results.push((s.orig_index, Err(error)));
                    continue;
                }
            }
            let finish = if halt.get() {
                CoreFinish::Stop
            } else {
                map_finish(out.finish_reason)
            };
            let usage = Usage {
                prompt_tokens: prompt_len as u32,
                generated_tokens: out.tokens.len() as u32,
            };
            let mut reply = if let Some(stream) = stream {
                match stream.finish(finish, &mut |e| on_event(s.orig_index, e)) {
                    Ok(reply) => reply,
                    Err(err) => {
                        results.push((s.orig_index, Err(err)));
                        continue;
                    }
                }
            } else {
                let (streamed, thinking_buf, _) =
                    pipeline.finish(halt, false, &mut |e| on_event(s.orig_index, e));
                let text = if thinking_active {
                    Ok(streamed)
                } else {
                    let ids = out.tokens.iter().map(|&t| t as u32).collect::<Vec<_>>();
                    self.tokenizer.decode(&ids, true)
                };
                let text = match text {
                    Ok(text) => text,
                    Err(error) => {
                        results.push((s.orig_index, Err(error)));
                        continue;
                    }
                };
                TextLlmOutput {
                    text,
                    thinking: (!thinking_buf.is_empty()).then_some(thinking_buf),
                    tool_calls: Vec::new(),
                    usage,
                    mtp: None,
                    timings: None,
                    decode: None,
                    kv_cache: None,
                    finish_reason: Some(finish),
                    commentary: None,
                    assistant_messages: Vec::new(),
                    policy_trace: None,
                }
            };
            reply.usage = usage;
            reply.kv_cache = kv_cache;
            reply.finish_reason = Some(finish);
            let prefill_forwards = if self.glimmer.is_some() {
                glimmer::prefill_pieces(model.decodes_by_row(), 0, prompt_len).len() as u64
            } else {
                u64::from(s.multimodal)
            };
            let decode_report = self.continuous_decode_report(
                &reqs[s.orig_index],
                ContinuousReportSpec {
                    constrained: reqs[s.orig_index].constraint.is_some(),
                    prompt_len,
                    generated_tokens: out.tokens.len(),
                    target_forwards: if self.glimmer.is_some() {
                        prefill_forwards + out.tokens.len().saturating_sub(1) as u64
                    } else if s.multimodal {
                        1 + out.tokens.len() as u64
                    } else {
                        0
                    },
                    prefill_forwards,
                    multimodal: s.multimodal,
                    fused_path: fused_path.clone(),
                    proposer: ProposerKind::None,
                    draft_tokens: None,
                    proposed_tokens: 0,
                    accepted_tokens: 0,
                    verify_steps: if self.glimmer.is_none() && s.multimodal {
                        out.tokens.len() as u64
                    } else {
                        0
                    },
                    draft_time: None,
                    lookup_cascade_steps: 0,
                    lookup_cascade_accepted: 0,
                    extra_fallbacks: Vec::new(),
                    dropped_for_memory: false,
                },
            );
            reply.decode = Some(decode_report);
            on_event(
                s.orig_index,
                CoreEvent::Done {
                    finish_reason: finish,
                    usage,
                },
            );
            results.push((
                s.orig_index,
                Ok((
                    reply,
                    BatchExecutionMeta {
                        resolved_seed: seed,
                        prompt_len,
                    },
                )),
            ));
        }
        results
    }

    fn qwen35_batch_geometry(&self, model: &Qwen35Model) -> Option<Qwen35BatchGeometry> {
        let cfg = model.config();
        let geom = self.model.memory_geometry();
        Some(Qwen35BatchGeometry {
            adapter_workspace_per_token: model.adapter_workspace_per_token,
            recurrent_bytes_per_slot: model.recurrent_state_bytes(1)?,
            full_attn_layers: u64::try_from(model.full_attention_layers()).ok()?,
            kv_heads: u64::try_from(cfg.num_kv_heads).ok()?,
            head_dim: u64::try_from(cfg.head_dim).ok()?,
            kv_element_bytes: geom.element_bytes,
            hidden_size: u64::try_from(cfg.stream_width()).ok()?,
            intermediate_size: geom.intermediate_size,
            vocab_size: geom.vocab_size,
        })
    }

    fn generate_qwen35_batch(
        &self,
        model: &Qwen35Model,
        reqs: &[TextLlmRequest],
        indices: &[usize],
        on_event: &mut dyn FnMut(usize, CoreEvent),
    ) -> Vec<(usize, CoreResult<(TextLlmOutput, BatchExecutionMeta)>)> {
        let _small_pieces = self
            .offload_policy
            .is_sequential()
            .then(crate::models::qwen35::qwen4::SmallPieces::begin);
        let mut results = Vec::new();
        let mut prepared = Vec::new();
        let Some(batch_geom) = self.qwen35_batch_geometry(model) else {
            return results;
        };
        let single_geom = self.model.memory_geometry();
        let contract = self.model.workspace_contract();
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
                    self.render_prompt_with_segments(req, &msgs)?;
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
                let single_total = estimate_mlx_request_bytes(
                    admitted_prompt,
                    req.max_new_tokens,
                    single_geom,
                    vision_workspace,
                    0,
                    contract,
                )
                .and_then(|bytes| {
                    bytes.checked_add(self.model.qwen4_request_bytes(
                        SpeculativeRoute::Plain,
                        admitted_prompt,
                        req.max_new_tokens,
                    )?)
                })
                .ok_or_else(|| {
                    CoreError::InvalidRequest("request memory estimate overflow".into())
                })?;
                let overflow =
                    || CoreError::InvalidRequest("request memory estimate overflow".into());
                let tokens = admitted_prompt
                    .checked_add(req.max_new_tokens as usize)
                    .ok_or_else(overflow)?;
                let mut geom = Qwen35BatchSlotGeom {
                    admitted_prompt,
                    max_new_tokens: req.max_new_tokens,
                    qwen4_state: model
                        .config()
                        .qwen4_state_bytes(batch_geom.kv_element_bytes, tokens, 0, false)
                        .ok_or_else(overflow)?,
                    single_prefill_workspace: 0,
                };
                let single_slot =
                    qwen35_batch_persistent_slot_bytes(batch_geom, geom).ok_or_else(overflow)?;
                geom.single_prefill_workspace = single_total.saturating_sub(single_slot);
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
                    } if !model.has_mtp() => (
                        SpeculativePlan::Off,
                        Some(
                            model
                                .mtp_fallback()
                                .unwrap_or("speculative: MTP head is not loaded on this model")
                                .to_string(),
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
                    vision_workspace,
                    geom,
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
        if prepared.len() < 2 {
            return results;
        }
        let available = match core_llm::operational_memory_override().and_then(|op| {
            core_llm::effective_memory_budget(core_llm::available_host_memory_bytes(), op)
        }) {
            Ok(bytes) => bytes,
            Err(error) => {
                for p in &prepared {
                    results.push((
                        p.orig_index,
                        Err(CoreError::InvalidRequest(error.to_string())),
                    ));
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
                model.mtp_kv_per_token_bytes().unwrap_or(0)
            } else {
                0
            },
            block_draft_bytes_per_slot,
        };
        let allow_drop_speculation = prepared
            .iter()
            .filter(|p| p.resolved_plan != SpeculativePlan::Off)
            .all(|p| p.requested_speculative == core_llm::Speculative::Auto);

        let mut available_to_batch = {
            let prefix = self.prefix.borrow();
            available.saturating_add(prefix.resident_bytes())
        };
        let (mut max_batch, mut spec_enabled) = select_qwen35_batch_speculative_plan(
            batch_geom,
            &slot_geoms,
            available_to_batch,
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
                available_to_batch = self.prefix.borrow_mut().reclaim_for(peak, available);
                (max_batch, spec_enabled) = select_qwen35_batch_speculative_plan(
                    batch_geom,
                    &slot_geoms,
                    available_to_batch,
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

        let batch_peak = if spec_enabled {
            qwen35_batch_speculative_peak_bytes(batch_geom, &slot_geoms, max_batch, spec_cfg)
        } else {
            qwen35_batch_peak_bytes(batch_geom, &slot_geoms, max_batch)
        }
        .unwrap_or(u64::MAX);

        if let Err(error) = self.note_execution_stream() {
            let core = to_core(error);
            for p in &prepared {
                results.push((p.orig_index, Err(clone_core_error(&core))));
            }
            return results;
        }

        let fused_start = crate::primitives::fused::fused_tally();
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
                let waits =
                    waits_for_the_encoder(batch_peak, p.vision_workspace, available_to_batch);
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
                    Box::new(move |m| {
                        let mut held = footprint::current;
                        let footprint = waits.then_some(&mut held as &mut dyn FnMut() -> u64);
                        let mm = self
                            .prepare_multimodal(&prompt_ids, orig_messages, footprint)
                            .map_err(crate::decode::continuous::HybridPrefillError::Core)?;
                        validate_context_window(max_context, mm.expanded_ids.len(), max_new_tokens)
                            .map_err(crate::decode::continuous::HybridPrefillError::Core)?;
                        let mut cache = m.new_cache();
                        let (t, h, w, delta) = &mm.positions;
                        let pos = [t.as_slice(), h.as_slice(), w.as_slice()];
                        match active_plan {
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::Mtp,
                                depth,
                            } => {
                                let (prompt_hidden, logits) = m
                                    .prefill_hidden_and_last_logits_from_embeds_with_deepstack(
                                        &mm.expanded_ids,
                                        &mm.embeds,
                                        pos,
                                        &mut cache,
                                        &mm.visual_pos_mask,
                                        &mm.deepstack,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mm_prompt = Qwen35MtpMultimodalPrompt {
                                    input_ids: &mm.expanded_ids,
                                    embeddings: &mm.embeds,
                                    positions: pos,
                                    visual_pos_mask: &mm.visual_pos_mask,
                                    deepstack: &mm.deepstack,
                                    continuation_delta: *delta,
                                };
                                let mut proposer = MtpProposer::new();
                                let seed = proposer
                                    .warm_multimodal_prompt(m, &mm_prompt, &prompt_hidden)
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let rows = prompt_hidden.shape()[1];
                                let last_hidden = crate::decode::engine::seq_rows(
                                    &prompt_hidden,
                                    rows - 1,
                                    1,
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut pending = vec![&last_hidden];
                                if let Some(s) = seed.as_ref() {
                                    pending.push(s);
                                }
                                MlxExecPolicy::new()
                                    .materialize_all(pending)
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
                                let target =
                                    crate::decode::block_draft::TappedQwen35::for_draft(
                                        m, &bd.model,
                                    );
                                let (tapped, logits) = m
                                    .prefill_tapped_from_embeds_with_deepstack(
                                        &mm.expanded_ids,
                                        &mm.embeds,
                                        pos,
                                        &mut cache,
                                        &mm.visual_pos_mask,
                                        &mm.deepstack,
                                        &target.layers,
                                        target.keep,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut proposer =
                                    crate::decode::block_draft::BlockDraftProposer::new(&bd.model)
                                        .with_shadow_head(bd.shadow_head.as_ref());
                                let seed = crate::decode::Proposer::warm(
                                    &mut proposer,
                                    &target,
                                    &mm.expanded_ids,
                                    Some(&tapped),
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                if let Some(s) = seed.as_ref() {
                                    MlxExecPolicy::new().materialize(s).map_err(|e| {
                                        crate::decode::continuous::HybridPrefillError::Backend(
                                            e.into(),
                                        )
                                    })?;
                                }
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
                                            proposer,
                                            target,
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
                                    .prefill_with_deepstack(
                                        &mm.expanded_ids,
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
                                    .prefill_with_deepstack(
                                        &mm.expanded_ids,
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
                    Box::new(move |m| {
                        let mut cache = m.new_cache();
                        match active_plan {
                            SpeculativePlan::Run {
                                proposer: SpeculativeProposer::Mtp,
                                depth,
                            } => {
                                let (prompt_hidden, logits) = m
                                    .prefill_hidden_and_last_logits(
                                        &input_ids(&prompt_ids),
                                        &mut cache,
                                        0,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut proposer = MtpProposer::new();
                                let seed = crate::decode::Proposer::warm(
                                    &mut proposer,
                                    m,
                                    &prompt_ids,
                                    Some(&prompt_hidden),
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let rows = prompt_hidden.shape()[1];
                                let last_hidden = crate::decode::engine::seq_rows(
                                    &prompt_hidden,
                                    rows - 1,
                                    1,
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut pending = vec![&last_hidden];
                                if let Some(s) = seed.as_ref() {
                                    pending.push(s);
                                }
                                MlxExecPolicy::new()
                                    .materialize_all(pending)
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
                                let target =
                                    crate::decode::block_draft::TappedQwen35::for_draft(
                                        m, &bd.model,
                                    );
                                let (tapped, logits) = m
                                    .forward_tapped(
                                        &input_ids(&prompt_ids),
                                        &mut cache,
                                        0,
                                        &target.layers,
                                        target.keep,
                                        false,
                                    )
                                    .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                let mut proposer =
                                    crate::decode::block_draft::BlockDraftProposer::new(&bd.model)
                                        .with_shadow_head(bd.shadow_head.as_ref());
                                let seed = crate::decode::Proposer::warm(
                                    &mut proposer,
                                    &target,
                                    &prompt_ids,
                                    Some(&tapped),
                                )
                                .map_err(crate::decode::continuous::HybridPrefillError::Backend)?;
                                if let Some(s) = seed.as_ref() {
                                    MlxExecPolicy::new().materialize(s).map_err(|e| {
                                        crate::decode::continuous::HybridPrefillError::Backend(
                                            e.into(),
                                        )
                                    })?;
                                }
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
                                            proposer,
                                            target,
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
                                    .decode_logits(&input_ids(&prompt_ids), &mut cache, 0)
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
                                    .decode_logits(&input_ids(&prompt_ids), &mut cache, 0)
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
            block_size: 16,
            exactness: if model.supports_qwen4_lora() {
                crate::decode::BatchExactness::Exact
            } else {
                crate::decode::BatchExactness::Throughput
            },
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
                if let StreamEvent::Token { id, .. } = event {
                    let orig = prepared[b].orig_index;
                    pipelines[b].push(id as u32, &halts[b], &mut |e| on_event(orig, e));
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
        let fused_path = crate::primitives::fused::fused_tally()
            .since(&fused_start)
            .path_report();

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
            let tools_active = self.tool_call_format.is_some() && !req.tools.is_empty();
            let (streamed, thinking_buf, tool_seg) =
                pipeline.finish(halt, stop_active, &mut |e| on_event(p.orig_index, e));
            let text_res = if stop_active || thinking_active || tools_active {
                Ok(streamed)
            } else {
                let ids: Vec<u32> = out.output.tokens.iter().map(|&t| t as u32).collect();
                self.tokenizer.decode(&ids, true)
            };
            let mut text = match text_res {
                Ok(text) => text,
                Err(error) => {
                    results.push((p.orig_index, Err(error)));
                    continue;
                }
            };
            let mut tool_calls = tool_seg.map(|mut ts| ts.take_calls()).unwrap_or_default();
            if matches!(self.tool_call_format, Some(ToolCallFormat::BareJson)) && tools_active {
                let parsed = bare_json_tool_calls(&text, &req.tools);
                if !parsed.is_empty() {
                    tool_calls = parsed;
                    text.clear();
                }
            }
            let finish = if halt.get() {
                CoreFinish::Stop
            } else {
                map_finish(out.output.finish_reason)
            };
            let usage = Usage {
                prompt_tokens: out.prompt_len as u32,
                generated_tokens: out.output.tokens.len() as u32,
            };
            let kv_report = match self.plan_kv_cache(
                req.kv_compression,
                out.prompt_len,
                req.max_new_tokens,
                max_batch as u64,
                p.multimodal,
            ) {
                KvPlan::Dense(r) => Some(r),
                KvPlan::Unreported | KvPlan::Compressed { .. } => None,
            };
            let extra_fallbacks: Vec<String> = p.resolution_fallback.iter().cloned().collect();
            let decode_report = self.continuous_decode_report(
                req,
                ContinuousReportSpec {
                    constrained: req.constraint.is_some(),
                    prompt_len: out.prompt_len,
                    generated_tokens: out.output.tokens.len(),
                    target_forwards: out.target_forwards,
                    prefill_forwards: out.prefill_forwards,
                    multimodal: p.multimodal,
                    fused_path: fused_path.clone(),
                    proposer: out.proposer,
                    draft_tokens: out.draft_depth,
                    proposed_tokens: out.proposed_tokens,
                    accepted_tokens: out.accepted_tokens,
                    verify_steps: out.verify_steps,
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
                        kv_cache: kv_report,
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

    /// Campaign-only entrypoint. The observer is never installed on ordinary production calls.
    /// `packed` selects the compressed arm: the observed decode then runs on the packed
    /// group-affine cache with the retained fused reader (SC-20676 compressed rows).
    #[cfg(feature = "campaign")]
    pub(crate) fn generate_observed(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
        observer: &mut dyn crate::decode::observe::Observer,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
    ) -> CoreResult<TextLlmOutput> {
        self.generate_inner(req, on_event, Some(observer), packed, None)
    }

    /// The decoded text of every token, for a constrained answer. Qwen4 and Gemma 4 mark structure
    /// with control tokens only, so none of them belongs inside an answer.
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

    /// The mask that holds a reply to `constraint`, from the end of its reasoning on when the prompt
    /// left a reasoning block open.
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
        let end = close_marker.and_then(single_token).map(|id| id as i32);
        let mut mask = JsonMask::for_constraint(
            constraint,
            self.constraint_table(),
            self.stop_tokens.iter().map(|&id| id as u32),
            reasoning,
        )
        .ending_reasoning_at(end);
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

    /// Lifts tool calls out of a reply to `req` using the model's wire syntax.
    fn tool_segmenter(&self, req: &TextLlmRequest) -> Option<ToolCallSegmenter> {
        let active = self.descriptor.capabilities.supports_tools && !req.tools.is_empty();
        if !active {
            return None;
        }
        match self.tool_call_format {
            Some(fmt) => fmt.segmenter(&req.tools),
            None => None,
        }
    }

    /// What the chat template renders for a multimodal (Qwen-VL + image/video content) request:
    /// image blocks replaced with the Qwen-VL image placeholder
    /// (`<|vision_start|><|image_pad|><|vision_end|>`) and video blocks with the per-frame
    /// Text–Timestamp-Alignment placeholder string
    /// (`<{t} seconds><|vision_start|><|video_pad|><|vision_end|>` ×frames), so the (vision-free)
    /// template renders the framing verbatim. The visuals are encoded + spliced after tokenizing,
    /// in document order. Text-only requests are unchanged. Qwen4's and canonical Gemma 4's own
    /// templates render image and video blocks themselves, because they encode message text apart.
    fn vision_messages<'m>(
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

    fn render_prompt_with_segments(
        &self,
        req: &TextLlmRequest,
        messages: &[Message],
    ) -> CoreResult<(String, Vec<i32>, bool)> {
        let segments = self.template.render_segments(
            messages,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: req.enable_thinking_kwarg(),
                // Bonsai's official model card does not recommend `low` as an effective distinct
                // level, so it is omitted from the selectable capability list. The frozen template
                // still accepts and renders `low`; preserve that compatibility input verbatim.
                reasoning_effort: req.reasoning_effort,
                preserve_thinking: req.preserve_thinking,
                tools: &req.tools,
                date_string: self.campaign_template_date,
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
        let prompt = segments.into_iter().map(|segment| segment.text).collect();
        Ok((prompt, prompt_ids, opens_thinking))
    }

    /// Render `messages` with `req`'s template options and tokenize. The template already includes
    /// BOS, so encode without auto special tokens. `enable_thinking` (sc-7585) flows into the
    /// template kwarg so a no-think (Disabled) request injects the model's empty `<think></think>`
    /// generation prompt; Auto omits the kwarg (template default).
    fn render_prompt(
        &self,
        req: &TextLlmRequest,
        messages: &[Message],
    ) -> CoreResult<(String, Vec<i32>)> {
        let (prompt, prompt_ids, _) = self.render_prompt_with_segments(req, messages)?;
        Ok((prompt, prompt_ids))
    }

    /// SC-20671 multi-turn prompt-cache fixture, turn 1: the request runs on the product
    /// prompt-cache path into a fresh `store` (always a miss) and its `prompt + answer` K/V is
    /// stored there for turn 2. Turn 1 is dense in every arm: the provider prefix store holds
    /// shared prefixes as dense K/V, and only a compressed cache hit imports one. Returns the
    /// answer, the turn's cache record, and its rendered prompt ids.
    #[cfg(feature = "campaign")]
    fn campaign_turn_one(
        &self,
        turn1: &TextLlmRequest,
        store: &mut crate::decode::PrefixCache,
    ) -> CoreResult<(TextLlmOutput, crate::campaign::PromptCacheTurn, Vec<i32>)> {
        let (_, ids) = self.render_prompt(turn1, &turn1.messages)?;
        let mut unobserved = CacheLifecycleCapture::default();
        let before = store.stats();
        let output = self.generate_inner(
            turn1,
            &mut |_| {},
            Some(&mut unobserved),
            None,
            Some(&mut *store),
        )?;
        let turn = prompt_cache_turn(before, store, &ids)?;
        if turn.cache_hit || store.len() != 1 {
            return Err(CoreError::Load(
                "multi-turn prompt cache: turn 1 must miss a fresh store and store its K/V".into(),
            ));
        }
        Ok((output, turn, ids))
    }

    /// Turn 2 of the multi-turn fixture: turn 1's conversation, its answer, then `follow_up`.
    #[cfg(feature = "campaign")]
    fn campaign_turn_two_request(
        turn1: &TextLlmRequest,
        answer: &TextLlmOutput,
        follow_up: &str,
    ) -> TextLlmRequest {
        let mut turn2 = turn1.clone();
        turn2
            .messages
            .push(Message::text(Role::Assistant, answer.text.clone()));
        turn2.messages.push(Message::text(Role::User, follow_up));
        turn2
    }

    /// Turn 2 must be served by a prompt-cache hit reusing at least the prompt it shares with
    /// turn 1 (fail closed otherwise: the fixture would measure a cold prefill).
    #[cfg(feature = "campaign")]
    fn require_turn_two_hit(
        turn: &crate::campaign::PromptCacheTurn,
        turn1_ids: &[i32],
        turn2_ids: &[i32],
    ) -> CoreResult<()> {
        let shared = turn1_ids
            .iter()
            .zip(turn2_ids)
            .take_while(|(left, right)| left == right)
            .count()
            .min(turn2_ids.len().saturating_sub(1)) as u64;
        if !turn.cache_hit || turn.reused_prefix_tokens == 0 || turn.reused_prefix_tokens < shared {
            return Err(CoreError::Load(format!(
                "multi-turn prompt cache: turn 2 was not served by a prompt-cache hit over its \
                 shared prefix (hit={}, reused={}, shared={shared})",
                turn.cache_hit, turn.reused_prefix_tokens
            )));
        }
        Ok(())
    }

    /// SC-20671 multi-turn prompt-cache fixture on the product prompt-cache path. Turn 1 runs the
    /// request and stores its K/V ([`Self::campaign_turn_one`]); turn 2 appends the answer and
    /// `follow_up` and is served by the cache hit — a dense seed, or, with `packed`, the prefix
    /// imported into the compressed cache — with `observer` attached. Turn 2's output and both
    /// turns' cache records are returned; a turn 2 that missed is refused.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_multi_turn_observed(
        &self,
        turn1: &TextLlmRequest,
        follow_up: &str,
        on_event: &mut dyn FnMut(CoreEvent),
        observer: &mut dyn crate::decode::observe::Observer,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
    ) -> CoreResult<(TextLlmOutput, crate::campaign::MultiTurnPromptCacheTurns)> {
        let mut store = crate::decode::PrefixCache::with_budget(u64::MAX);
        let (answer, turn1_cache, turn1_ids) = self.campaign_turn_one(turn1, &mut store)?;
        let turn2 = Self::campaign_turn_two_request(turn1, &answer, follow_up);
        let (_, turn2_ids) = self.render_prompt(&turn2, &turn2.messages)?;
        let before = store.stats();
        let output =
            self.generate_inner(&turn2, on_event, Some(observer), packed, Some(&mut store))?;
        let turn2_cache = prompt_cache_turn(before, &store, &turn2_ids)?;
        Self::require_turn_two_hit(&turn2_cache, &turn1_ids, &turn2_ids)?;
        drop(store);
        mlx_rs::memory::clear_cache();
        Ok((
            output,
            crate::campaign::MultiTurnPromptCacheTurns {
                turn1: turn1_cache,
                turn2: turn2_cache,
            },
        ))
    }

    /// The multi-turn fixture's turn-2 forced continuation (SC-20671 contract v4): turn 1 exactly
    /// as [`Self::campaign_multi_turn_observed`] runs it, then turn 2's prompt served by the same
    /// prompt-cache hit (dense seed, or with `packed` the compressed import) and greedily decoded
    /// for `min(tokens, context window - turn 2 prompt)` ids through every stop token. With
    /// `teacher_forced`, the decode is forced on that stream and the session's argmax at every
    /// position is returned. A compressed pass must run wholly on the fused reader.
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_multi_turn_forced_continuation(
        &self,
        turn1: &TextLlmRequest,
        follow_up: &str,
        tokens: usize,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
        teacher_forced: Option<&[i32]>,
    ) -> CoreResult<(Vec<i32>, crate::campaign::MultiTurnPromptCacheTurns)> {
        self.campaign_multi_turn_continuation(
            turn1,
            follow_up,
            tokens,
            packed,
            teacher_forced,
            false,
        )
        .map(|(scored, turns)| (scored.choices, turns))
    }

    /// [`Self::campaign_multi_turn_forced_continuation`], also scoring the session's probability
    /// of every turn-2 stream token (the SC-20669 dense multi-turn noise-floor control).
    #[cfg(feature = "campaign")]
    pub(crate) fn campaign_multi_turn_scored_continuation(
        &self,
        turn1: &TextLlmRequest,
        follow_up: &str,
        tokens: usize,
        teacher_forced: Option<&[i32]>,
    ) -> CoreResult<(
        crate::campaign::ScoredContinuation,
        crate::campaign::MultiTurnPromptCacheTurns,
    )> {
        self.campaign_multi_turn_continuation(turn1, follow_up, tokens, None, teacher_forced, true)
    }

    #[cfg(feature = "campaign")]
    fn campaign_multi_turn_continuation(
        &self,
        turn1: &TextLlmRequest,
        follow_up: &str,
        tokens: usize,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
        teacher_forced: Option<&[i32]>,
        score: bool,
    ) -> CoreResult<(
        crate::campaign::ScoredContinuation,
        crate::campaign::MultiTurnPromptCacheTurns,
    )> {
        let Decoder::Causal(model) = &self.model else {
            return Err(CoreError::Unsupported(
                "the multi-turn prompt-cache fixture requires the causal decoder's prefix cache"
                    .into(),
            ));
        };
        let mut store = crate::decode::PrefixCache::with_budget(u64::MAX);
        let (answer, turn1_cache, turn1_ids) = self.campaign_turn_one(turn1, &mut store)?;
        let turn2 = Self::campaign_turn_two_request(turn1, &answer, follow_up);
        let (_, turn2_ids) = self.render_prompt(&turn2, &turn2.messages)?;
        let window = usize::try_from(self.campaign_context_window()?)
            .map_err(|_| CoreError::Load("context window overflows usize".into()))?;
        // The fixture is sized so turn 2 leaves the full continuation; never shorten it.
        if teacher_forced.is_none() && window.saturating_sub(turn2_ids.len()) < tokens {
            return Err(CoreError::InvalidRequest(format!(
                "multi-turn turn 2 ({} tokens) leaves fewer than the {tokens}-token forced \
                 continuation in the {window}-token window",
                turn2_ids.len()
            )));
        }
        let length = teacher_forced.map_or(tokens, <[i32]>::len);
        let budget = u32::try_from(length)
            .map_err(|_| CoreError::InvalidRequest("forced continuation overflows".into()))?;
        validate_context_window(
            self.descriptor.capabilities.max_context_tokens,
            turn2_ids.len(),
            budget,
        )?;
        let before = store.stats();
        let measured = crate::decode::prefix::forced_cached_decode(
            model,
            &turn2_ids,
            &mut store,
            packed,
            length,
            &self.stop_tokens,
            teacher_forced,
            score,
        );
        let turn2_cache = prompt_cache_turn(before, &store, &turn2_ids);
        drop(store);
        mlx_rs::memory::clear_cache();
        let measured = measured.map_err(to_core)?;
        let turn2_cache = turn2_cache?;
        Self::require_turn_two_hit(&turn2_cache, &turn1_ids, &turn2_ids)?;
        if packed.is_some() {
            let fused = measured.fallbacks.is_empty()
                && measured.packed_evidence.as_ref().is_some_and(|evidence| {
                    evidence.accepted_direct_calls > 0
                        && evidence.fallback_reasons.is_empty()
                        && !evidence.dense_active
                        && evidence.full_cache_dequantizations == 0
                        && evidence.failed_dispatches == 0
                });
            if !fused {
                return Err(CoreError::Load(
                    "compressed multi-turn forced continuation did not run wholly on the fused \
                     compressed reader"
                        .into(),
                ));
            }
        }
        Ok((
            crate::campaign::ScoredContinuation {
                choices: measured.decode.tokens,
                stream_probabilities: measured.decode.stream_probabilities,
            },
            crate::campaign::MultiTurnPromptCacheTurns {
                turn1: turn1_cache,
                turn2: turn2_cache,
            },
        ))
    }

    /// Decide the KV cache of one product generation with the shared [`core_llm::plan_kv_cache`]
    /// (sc-20683): the qualification table (the request's opt-in, the `batch`, this model's table
    /// family, the `context_tokens` prefilled before decode and the final context after up to
    /// `max_new_tokens` more), then the request shape, then the shared geometry stage over the
    /// decoder's attention geometry, then this backend's reader stage — the retained fused reader.
    /// Every refusal is a dense plan with its reason.
    fn plan_kv_cache(
        &self,
        policy: core_llm::KvCompressionPolicy,
        context_tokens: usize,
        max_new_tokens: u32,
        batch: u64,
        multimodal: bool,
    ) -> KvPlan {
        use core_llm::KvCacheFallbackReason as Reason;
        let unsupported_request = if multimodal {
            Some("multimodal prefill splices embeddings outside the compressed cache".to_string())
        } else if matches!(self.model, Decoder::Qwen35(_)) {
            Some("the hybrid recurrent decoder has no compressed cache".to_string())
        } else {
            None
        };
        let request = core_llm::KvCacheRequest {
            policy,
            family: self.kv_family,
            context_tokens: u64::try_from(context_tokens).unwrap_or(u64::MAX),
            max_new_tokens: u64::from(max_new_tokens),
            batch,
            unsupported_request,
            // The hybrid decoder is refused by the request-shape stage before geometry is read.
            geometry: match &self.model {
                Decoder::Causal(model) => crate::kv_policy::attention_geometry(model.config()),
                _ => core_llm::KvAttentionGeometry::default(),
            },
        };
        let plan = core_llm::plan_kv_cache(request, |row| {
            let bits = crate::kv_policy::packed_code_bits(row.format);
            match self
                .kv_reader
                .get_or_init(|| crate::kv_policy::group_affine_reader(bits))
            {
                Ok(reader) if reader.code_bits() == bits => Ok(reader.clone()),
                Ok(reader) => Err((
                    Reason::ReaderUnavailable,
                    format!(
                        "the retained reader reads {}-bit codes, not {}",
                        reader.code_bits().bits(),
                        row.format.id()
                    ),
                )),
                Err(error) => Err((Reason::ReaderUnavailable, error.clone())),
            }
        });
        match plan {
            core_llm::KvCachePlan::Compressed {
                qualification,
                reader,
            } => KvPlan::Compressed {
                format: qualification.format,
                reader,
            },
            core_llm::KvCachePlan::Dense(report) => KvPlan::Dense(report),
        }
    }

    /// Native-memory estimate request admission prices (sc-20682): the K/V term at the
    /// compressed `format`'s bytes ([`crate::kv_policy::compressed_request_kv_bytes`]) when the
    /// request's plan runs compressed, dense otherwise.
    #[cfg(test)]
    fn admission_estimate(
        &self,
        format: Option<core_llm::KvCompressionFormat>,
        prompt_tokens: usize,
        max_new_tokens: u32,
        vision_workspace: u64,
        mtp_width: u32,
    ) -> CoreResult<u64> {
        // One pricing for every request (sc-24446 merge): the plain route, or the MTP head's verify
        // width, through the speculative estimate.
        let route = match usize::try_from(mtp_width).unwrap_or(usize::MAX) {
            0 => SpeculativeRoute::Plain,
            width => SpeculativeRoute::Mtp { width },
        };
        let estimate = self.speculative_request_bytes(
            route,
            format,
            prompt_tokens,
            max_new_tokens,
            vision_workspace,
        );
        estimate.ok_or_else(|| CoreError::InvalidRequest("request memory estimate overflow".into()))
    }

    fn generate_inner(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
        observer: Option<&mut dyn crate::decode::observe::Observer>,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
        prefix_cache: Option<&mut crate::decode::PrefixCache>,
    ) -> CoreResult<TextLlmOutput> {
        self.generate_single(
            req,
            on_event,
            observer,
            packed,
            prefix_cache,
            AutoResolveFlags::default(),
        )
        .map(|completed| completed.output)
    }

    fn generate_single(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
        observer: Option<&mut dyn crate::decode::observe::Observer>,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
        prefix_cache: Option<&mut crate::decode::PrefixCache>,
        flags: AutoResolveFlags,
    ) -> CoreResult<StrictTextLlmOutput> {
        let output = self.settled(self.generate_resolving(
            req,
            on_event,
            observer,
            packed,
            prefix_cache,
            flags,
        ));
        self.release_qwen4_request();
        output
    }

    /// What every Glimmer request, group and comparison ends with. A decode step that failed or was
    /// cancelled, of the target or of its draft, can have submitted work that nothing waits for.
    fn settled<T>(&self, end: CoreResult<T>) -> CoreResult<T> {
        if self.glimmer.is_some() {
            glimmer::settled(end)
        } else {
            end
        }
    }

    /// Return what a finished Qwen4 or sequential-residency request left in MLX's buffer cache,
    /// its K/V of the whole context among it: the process would hold that until the next request.
    fn release_qwen4_request(&self) {
        if self.model.qwen4().is_some() || self.offload_policy.is_sequential() {
            mlx_rs::memory::clear_cache();
        }
    }

    /// What a resident `format` block draft trained on blocks of `draft_max` drafts is advertised
    /// at beside this target: up to the target's verify bound, raised for a dense target, at the
    /// depth measured fastest for it ([`core_llm::measured_block_draft_capabilities`]).
    fn block_draft_capabilities(
        &self,
        format: core_llm::BlockDraftFormat,
        draft_max: u32,
    ) -> core_llm::ProposerCapabilities {
        let resident = self.model.resident_quantization();
        let base_bound = core_llm::verify_depth_bound(&self.descriptor.capabilities);
        let verify_bound = if resident == core_llm::ResidentQuantization::Dense {
            base_bound.max(core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH)
        } else {
            base_bound
        };
        core_llm::measured_block_draft_capabilities(
            verify_bound,
            draft_max,
            recommended_depths(),
            core_llm::DecodeBackend::Mlx,
            self.model.block_draft_family(),
            format,
            resident,
        )
    }

    /// Whether `auto` runs this provider's resident block draft ahead of MTP (SW-7200): the
    /// decision recorded for MLX, the target's family and resident tier and the draft's format.
    pub(crate) fn auto_prefers_block_draft(&self) -> bool {
        self.auto_block_draft_key()
            .is_some_and(|(format, resident)| {
                core_llm::auto_prefers_block_draft(
                    core_llm::DecodeBackend::Mlx,
                    self.model.block_draft_family(),
                    Some(format),
                    resident,
                )
            })
    }

    /// What `auto`'s block-draft decision is looked up by beside the backend: the resident
    /// draft's format and the target's resident quantization; `None` with no block draft.
    fn auto_block_draft_key(
        &self,
    ) -> Option<(core_llm::BlockDraftFormat, core_llm::ResidentQuantization)> {
        let draft = self.block_draft.as_ref()?;
        Some((
            draft.model.config().format,
            self.model.resident_quantization(),
        ))
    }

    /// Whether `speculative: auto` resolves directly to plain decoding (`ProposerKind::None`),
    /// skipping both `DraftModel` and `PromptLookup` on MLX Gemma 4 26B-A4B MoE.
    ///
    /// SW-7416 AT3 MLX calibration (Apple M3 Ultra, `describe` at budget 560): plain decode
    /// beats `assistant-26b-a4b` across every tier:
    /// - `q4` (run `47739202653`): plain `92.6 tok/s`, assistant `51.8` (`0.56x`), old auto `70.5` (`0.76x`)
    /// - `q8` (run `47739209335`): plain `71.7 tok/s`, assistant `54.7` (`0.76x`), old auto `62.1` (`0.87x`)
    /// - `bf16` (run `47739215865`): plain `50.6 tok/s`, assistant `38.6` (`0.76x`), old auto `42.8` (`0.85x`)
    ///
    /// Explicit `Speculative::Proposer { .. }` requests still run the requested proposer.
    pub(crate) fn auto_prefers_plain_gemma4_moe_mlx(&self) -> bool {
        matches!(
            &self.model,
            Decoder::Causal(model)
                if model.config().is_gemma4() && model.config().gemma4_moe().is_some()
        )
    }

    /// Whether `auto` prefers this provider's resident Gemma 4 assistant (`DraftModel`) over a
    /// co-resident block draft on MLX at the target's resident tier (SW-7413 AC2).
    pub(crate) fn auto_prefers_draft_model(&self) -> bool {
        if self.assistant_draft.is_none()
            || self.model.block_draft_family() != core_llm::BlockDraftFamily::Gemma4
            || self.auto_prefers_plain_gemma4_moe_mlx()
        {
            return false;
        }
        core_llm::gemma4_31b_preferred_proposer(
            core_llm::DecodeBackend::Mlx,
            self.model.resident_quantization(),
        ) == SpeculativeProposer::DraftModel
    }

    /// Filter an [`core_llm::AutoSpeculativePlan`] to candidates runnable on this loaded provider
    /// and prompt shape (e.g. excluding `mtp`/`block_draft` on legacy `Gemma4Unified` multimodal
    /// prompts or when the corresponding weights are absent).
    fn filter_auto_plan(
        &self,
        mut plan: core_llm::AutoSpeculativePlan,
        gemma4_unified_mm_request: bool,
        flags: AutoResolveFlags,
    ) -> core_llm::AutoSpeculativePlan {
        if flags.mtp_withheld {
            plan.fallbacks.push(core_llm::MTP_NOT_ADMITTED.to_string());
        }
        if flags.prompt_lookup_withheld {
            plan.fallbacks
                .push(core_llm::PROMPT_LOOKUP_NOT_ADMITTED.to_string());
        }
        let plain_only = self.auto_prefers_plain_gemma4_moe_mlx();
        let has_mtp = !plain_only
            && !flags.mtp_withheld
            && matches!(&self.model, Decoder::Qwen35(m) if m.has_mtp());
        let has_block = !plain_only
            && self.block_draft.is_some()
            && matches!(&self.model, Decoder::Qwen35(_) | Decoder::Causal(_));
        let has_draft = !plain_only && (self.draft.is_some() || self.assistant_draft.is_some());
        plan.candidates.retain(|c| match c.proposer {
            ProposerKind::Mtp => has_mtp && !gemma4_unified_mm_request,
            ProposerKind::BlockDraft => has_block && !gemma4_unified_mm_request,
            ProposerKind::DraftModel => has_draft,
            ProposerKind::PromptLookup => !plain_only && !flags.prompt_lookup_withheld,
            ProposerKind::None => true,
        });
        if !plan
            .candidates
            .iter()
            .any(|c| c.proposer == ProposerKind::None)
        {
            plan.candidates.push(core_llm::AutoCandidate::plain());
        }
        if let Decoder::Causal(m) = &self.model {
            if m.decodes_by_row() {
                let measured = speculative_max_depth(causal_attention_geometries(m.config()));
                let dense =
                    self.model.resident_quantization() == core_llm::ResidentQuantization::Dense;
                hold_auto_depth(&mut plan, measured, dense);
            }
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

    /// [`generate_inner`](Self::generate_inner); `flags` retries `auto` with a lower depth
    /// limit or without a proposer when request memory admission refuses it.
    fn generate_resolving(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
        observer: Option<&mut dyn crate::decode::observe::Observer>,
        packed: Option<&crate::decode::observe::CompressedKvArm>,
        prefix_cache: Option<&mut crate::decode::PrefixCache>,
        flags: AutoResolveFlags,
    ) -> CoreResult<StrictTextLlmOutput> {
        let _progress = req.install_progress();
        self.validate(req)?;
        if req.cancel.is_cancelled() {
            return Err(CoreError::Canceled); // typed pre-inference cancel
        }
        let tool_seg = self.tool_segmenter(req);
        let tool_seg = if !flags.strict_tool_completion || self.glimmer.is_some() {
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
        if let Some(ids) = tests::take_scripted_tool_reply() {
            return Ok(tests::finish_scripted_tool_reply(
                self, tool_seg, ids, on_event,
            ));
        }
        let _cancel = crate::decode::cancel::watch_prefill(&req.cancel);
        // Every Glimmer build prefills in the small pieces whatever memory is free.
        let fixed_pieces = matches!(&self.model, Decoder::Causal(m) if m.decodes_by_row());
        let _small_pieces =
            (flags.small_pieces || fixed_pieces || self.offload_policy.is_sequential())
                .then(crate::models::qwen35::qwen4::SmallPieces::begin);
        // The fused-primitive routes the whole request builds — the vision tower and a prefill
        // run outside the engine included — are what its report names (E3).
        let fused_start = crate::primitives::fused::fused_tally();

        let (images, videos): (Vec<&ImageRef>, Vec<&VideoRef>) =
            if self.vision.is_some() || self.gemma4_vision.is_some() {
                (collect_images(&req.messages), collect_videos(&req.messages))
            } else {
                (Vec::new(), Vec::new())
            };
        let multimodal = self.vision.is_some() && (!images.is_empty() || !videos.is_empty());
        let gemma4_vision_request =
            self.gemma4_vision.is_some() && (!images.is_empty() || !videos.is_empty());
        // Gemma 4 multimodal (sc-18772): its own marker substitution and prefill, taken whenever
        // this is a `Gemma4Unified` checkpoint with front-ends AND the request carries a visual
        // or clip. Canonical `Architecture::Gemma4` skips placeholder substitution and uses
        // `gemma4_vision_request` instead.
        let gemma4_mm_request = uses_gemma4_placeholder_substitution(
            self.gemma4.is_some(),
            self.architecture,
            &req.messages,
        );
        let any_gemma4_mm = gemma4_mm_request || gemma4_vision_request;
        // The compressed arm is wired only through the observed text decode; any other route would
        // silently run dense under a compressed label.
        if packed.is_some() && (observer.is_none() || multimodal || any_gemma4_mm) {
            return Err(CoreError::Unsupported(
                "compressed campaign decode supports only observed text generation".into(),
            ));
        }
        if prefix_cache.is_some() && (observer.is_none() || multimodal || any_gemma4_mm) {
            return Err(CoreError::Unsupported(
                "campaign prompt-cache decode supports only observed text generation".into(),
            ));
        }
        let (substituted, vision_messages);
        let messages: &[Message] = if gemma4_mm_request {
            substituted = substitute_gemma4_placeholders(&req.messages)?;
            &substituted
        } else {
            vision_messages = self.vision_messages(&req.messages, &videos, multimodal)?;
            &vision_messages
        };

        let (chat, glimmer_prompt) = self
            .glimmer
            .as_ref()
            .map(|_| glimmer::render(req, &self.tokenizer))
            .transpose()?
            .unzip();
        let glimmer_media = glimmer_prompt
            .as_ref()
            .map_or(&[][..], |p| p.media.as_slice());
        let (_prompt, prompt_ids, opens_thinking) = if let Some(p) = &glimmer_prompt {
            (
                String::new(),
                p.ids.iter().map(|&id| id as i32).collect(),
                false,
            )
        } else {
            self.render_prompt_with_segments(req, messages)?
        };

        // MLX uses unified memory. Admit from a fresh host availability snapshot before visual
        // preprocessing or model execution, using pure request geometry for visual expansion.
        let (admitted_prompt, visual_tokens, vision_workspace) =
            if let Some(runtime) = &self.glimmer {
                runtime.check_source()?;
                (
                    prompt_ids.len(),
                    0,
                    runtime.vision_workspace(glimmer_media)?,
                )
            } else if gemma4_vision_request {
                let (admitted_prompt, vision_workspace) =
                    self.gemma4_vision_admission(req, &prompt_ids, &images, &videos)?;
                (admitted_prompt, 0, vision_workspace)
            } else {
                let (visual_tokens, vision_workspace) = match &self.vision {
                    Some(vision) if multimodal => vision.estimate_workspace(&images, &videos)?,
                    _ => (0, 0),
                };
                let replaced_visual_placeholders = self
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
                    .checked_sub(replaced_visual_placeholders)
                    .and_then(|n| n.checked_add(visual_tokens))
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("expanded prompt geometry overflow".into())
                    })?;
                (admitted_prompt, visual_tokens, vision_workspace)
            };
        let vision_workspace = vision_workspace
            .checked_add(request_media_workspace_bytes(&req.messages)?)
            .ok_or_else(|| CoreError::InvalidRequest("media workspace overflow".into()))?;
        // The tokenized prompt plus pure visual expansion geometry is known before any native
        // preprocessing. Reject architectural overflow before consulting transient capacity so a
        // valid context error cannot be masked by the machine's current memory pressure.
        validate_context_window(
            self.descriptor.capabilities.max_context_tokens,
            admitted_prompt,
            req.max_new_tokens,
        )?;
        // Pure validation/admission geometry above has scheduled no native work.
        // On a stream change, finish the previous execution BEFORE cache mutation
        // or new preprocessing; unchanged-stream generation adds no barrier.
        self.note_execution_stream().map_err(to_core)?;
        // The backend-neutral speculative resolution (core-llm, sc-24433) against what this
        // provider advertises, then the proposer this request's shape can run on the engine
        // (sc-24434). Anything less than the request asked for is named in the report's
        // `fallbacks` (epic sc-24432 E2) — never a silent downgrade, never a failure. A request
        // that leaves the option unset runs the MLX defaults-table default (E5, sc-24446).
        // The engine also gets the option itself: under `auto` it monitors the proposer it runs
        // against the plain loop it would fall back to, and pauses one measurably slower than
        // plain decoding (sc-24446, E5); an explicit `{proposer, depth}` runs as asked.
        // Under `auto`, a resident block draft runs ahead of MTP only where the SW-7200 paths
        // campaign recorded it faster for this backend, draft format and target tier — and not
        // on a request whose memory refused it once already (resolved again without it, by name).
        // Native RL policy trace capture (`SW-7298`) runs target-only token-at-a-time decode so
        // every sampled token and its `processed_logprob` come directly from the exact target
        // post-filter distribution without speculative drafting or lookahead pipelining.
        let requested_spec = req.speculative_or(self.speculative_default);
        let speculative_mode = if req.capture_policy_trace {
            core_llm::Speculative::Off
        } else {
            requested_spec
        };
        let (plan, mut fallbacks, mut adaptive_plan) = if req.capture_policy_trace {
            let mut fb = Vec::new();
            if requested_spec != core_llm::Speculative::Off {
                fb.push(
                    "policy_trace: speculative decoding disabled to capture exact target \
                         processed log-probabilities"
                        .to_string(),
                );
            }
            (core_llm::SpeculativePlan::Off, fb, None)
        } else if speculative_mode == core_llm::Speculative::Auto {
            if self.auto_prefers_plain_gemma4_moe_mlx() {
                (core_llm::SpeculativePlan::Off, Vec::new(), None)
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
                let filtered = self.filter_auto_plan(raw_plan, gemma4_mm_request, flags);
                let primary = filtered.primary();
                let plan = match primary.proposer {
                    ProposerKind::None => core_llm::SpeculativePlan::Off,
                    ProposerKind::Mtp => core_llm::SpeculativePlan::Run {
                        proposer: SpeculativeProposer::Mtp,
                        depth: primary.recommended_depth,
                    },
                    ProposerKind::PromptLookup => core_llm::SpeculativePlan::Run {
                        proposer: SpeculativeProposer::PromptLookup,
                        depth: primary.recommended_depth,
                    },
                    ProposerKind::DraftModel => core_llm::SpeculativePlan::Run {
                        proposer: SpeculativeProposer::DraftModel,
                        depth: primary.recommended_depth,
                    },
                    ProposerKind::BlockDraft => core_llm::SpeculativePlan::Run {
                        proposer: SpeculativeProposer::BlockDraft,
                        depth: primary.recommended_depth,
                    },
                };
                let fb = filtered.fallbacks.clone();
                (plan, fb, Some(filtered))
            }
        } else {
            let resolution = core_llm::resolve_speculative_with(
                speculative_mode,
                &self.descriptor.capabilities,
                !flags.block_draft_withheld && self.auto_prefers_block_draft(),
            );
            let left_out = core_llm::native_mtp_left_out(
                speculative_mode,
                &self.descriptor.capabilities,
                &self.load_report.fallbacks,
            );
            let fb: Vec<String> = flags
                .block_draft_withheld
                .then(|| core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED.to_string())
                .into_iter()
                .chain(left_out.or(resolution.fallback))
                .collect();
            (resolution.plan, fb, None)
        };
        let plan = match plan {
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::Mtp,
                ..
            } if flags.mtp_withheld => {
                fallbacks.push(core_llm::MTP_NOT_ADMITTED.to_string());
                SpeculativePlan::Off
            }
            plan => plan,
        };
        let route = self.speculative_route(plan, gemma4_mm_request, &mut fallbacks);
        // A `draft_model` request reaching past the draft's own context window runs `auto`
        // instead, by name (sc-24436, E2).
        let route = self.fit_draft_route(
            route,
            admitted_prompt,
            req.max_new_tokens,
            gemma4_mm_request,
            &mut fallbacks,
        );
        let adaptive_ceiling = if let Some(ref ap) = adaptive_plan {
            if route.width() == 0 {
                0
            } else {
                (ap.max_depth() as usize).max(route.width())
            }
        } else {
            route.width()
        };
        let admission_route = route.with_width(adaptive_ceiling);
        // Tree verification (feature SW-F328): the request's explicit opt-in, on the route that
        // will actually run, at the advertised row bound — else linear, by name. An image or
        // video request verifies its tree too (SW-7209): the candidates are text tokens after the
        // prompt, at the anchor's M-RoPE text position (`mrope_delta`-shifted, all three axes
        // equal) plus their depth, so the ancestor mask and the per-row recurrence are the text
        // path's. Gemma 4 advertises no tree, which the resolution names.
        let tree = core_llm::resolve_tree_verify(
            req.speculative_verify,
            if route.width() == 0 {
                core_llm::SpeculativePlan::Off
            } else {
                plan
            },
            &self.descriptor.capabilities,
        );
        fallbacks.extend(tree.fallback);
        let tree_rows = tree.max_rows as usize;

        // sc-20679: the request's KV cache, decided against the qualification table before any
        // K/V mutation — and, since sc-20682, before admission, so the estimate prices the cache
        // the request will actually run on. Only the plain text decode below runs a compressed
        // plan; its prompt is the tokenized prompt (no visual expansion on that path). The
        // compressed cache runs every engine route the causal decoder has — the pipelined loop,
        // prompt lookup and a draft model — rolling a verify back exactly (sc-20681).
        // A campaign receipt request (an observer attached) measures the plain loop; its output
        // reports no decode path and no KV plan of its own.
        let observed = observer.is_some();
        // Glimmer Q4 globals coexist with BF16 locals. Neither generic
        // "dense throughout" nor group-affine K8V8 describes that layout.
        let hybrid = self.glimmer_mode().is_some_and(|m| {
            m.kv(core_llm::glimmer::Attention::Global) == core_llm::glimmer::source::Kv::Int4
        });
        let kv_plan = if observed || hybrid {
            KvPlan::Unreported
        } else {
            self.plan_kv_cache(
                req.kv_compression,
                admitted_prompt,
                req.max_new_tokens,
                1,
                multimodal || any_gemma4_mm,
            )
        };
        let compressed_format = match &kv_plan {
            KvPlan::Compressed { format, .. } => Some(*format),
            KvPlan::Unreported | KvPlan::Dense(_) => None,
        };

        // A compressed cache verifies linearly, so admission prices no tree for it and the report
        // names why (SW-F328, E5/E6).
        let (tree_rows, tree_kv_fallback) =
            tree_rows_for_kv_plan(tree_rows, compressed_format.is_some());
        fallbacks.extend(tree_kv_fallback.map(str::to_string));

        // The cross-turn prefix cache (sc-24437 / SW-F356 / SW-7357) keys on pure-text token ids:
        // Gemma 4 multimodal prompts bypass it, and Qwen-VL multimodal prompts participate only up
        // to `raw_pre_vision_len` strictly before the first vision token (zero pre-vision bypasses).
        let glimmer_draft = self
            .glimmer
            .as_ref()
            .filter(|_| matches!(route, SpeculativeRoute::BlockDraft { .. }))
            .and(self.block_draft.as_ref());
        // Keep plain and speculative controls in one sealed multimodal key
        // space. A draft lookup additionally requires the exact tapped state.
        let fused = (self.block_draft.is_some() || self.adapter_identity.is_some())
            && !glimmer_media.is_empty();
        let media_key = if fused && self.prefix.borrow().budget_bytes() > 0 {
            Some(glimmer::draft::media_key(
                &prompt_ids,
                glimmer_media,
                &collect_videos(messages),
            )?)
        } else {
            None
        };
        let cache_prompt = media_key.as_deref().unwrap_or(&prompt_ids);
        #[cfg(all(test, feature = "model-inference-proof"))]
        if self.glimmer.is_some() {
            glimmer_draft_proof::prompt(
                &prompt_ids,
                cache_prompt,
                self.prefix.borrow().active_adapter(),
            );
        }
        let raw_pre_vision_len = if let Some(item) = glimmer_media.first().filter(|_| !fused) {
            item.tokens.start
        } else if multimodal && !any_gemma4_mm {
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
        let mm_prefix_candidate =
            (multimodal || !glimmer_media.is_empty()) && !any_gemma4_mm && raw_pre_vision_len > 0;
        let checkpoint_policy = req.prefix_checkpoints_or(self.prefix_checkpoints_default);
        let mut checkpoint_fallbacks: Vec<String> = Vec::new();
        let (mut prefix_path, mut prefix_reason) = prefix_path_for(
            self.prefix.borrow().budget_bytes() > 0,
            !fused && (multimodal || !glimmer_media.is_empty()) && raw_pre_vision_len == 0,
            any_gemma4_mm,
        );
        if let Some(reason) = prefix_reason {
            checkpoint_fallbacks.push(reason.to_string());
        }
        // Only a request the cache serves reads (restores) or feeds (stores) it — `off` and
        // `bypassed` never touch it. A compressed request reads it — a dense hit is imported into
        // its compressed cache — but never feeds it: the store holds dense K/V, and a compressed
        // cache never re-enters it (sc-20681), so it takes no snapshot.
        let prefix_route = prefix_path == "miss";
        let prefix_store = prefix_route && compressed_format.is_none() && !observed;
        let lookup_prompt: &[i32] = if mm_prefix_candidate {
            core_llm::pre_vision_lookup_key(&prompt_ids, raw_pre_vision_len).unwrap_or(&prompt_ids)
        } else {
            cache_prompt
        };
        let prefix_key: &[i32] = if mm_prefix_candidate {
            &prompt_ids[..raw_pre_vision_len]
        } else {
            cache_prompt
        };
        let effective_prompt_len = if mm_prefix_candidate {
            raw_pre_vision_len + 1
        } else {
            prompt_ids.len()
        };
        let boundary_candidates = if prefix_store {
            let (mut cands, doc_unaligned) = self.boundary_candidates(
                messages,
                req,
                &prompt_ids,
                checkpoint_policy,
                chat.as_ref(),
                fused,
                mm_prefix_candidate.then_some(raw_pre_vision_len),
            );
            if doc_unaligned {
                checkpoint_fallbacks.push(PREFIX_DOCUMENT_UNALIGNED.to_string());
            }
            if fixed_pieces {
                glimmer::align_to_cuts(&mut cands, checkpoint_policy, glimmer_media);
            }
            cands
        } else {
            BoundaryCandidates::default()
        };
        let reuse_mode = match &self.model {
            Decoder::Causal(_) if self.glimmer.is_some() => PrefixReuse::WholeEntry,
            Decoder::Causal(_) => PrefixReuse::AnyPrefix,
            Decoder::Qwen35(_) => PrefixReuse::WholeEntry,
        };
        let use_block_draft =
            matches!(route, SpeculativeRoute::BlockDraft { .. }) && self.block_draft.is_some();
        let check_mtp = route.is_mtp() && !use_block_draft;
        let peek_hit = |prefix: &PrefixCache| match &self.model {
            Decoder::Causal(_) => match glimmer_draft {
                Some(b) => prefix.peek_paired(lookup_prompt, b.model.identity()),
                None => prefix.peek_match::<ContiguousKvCache>(lookup_prompt, false),
            },
            Decoder::Qwen35(_) => prefix.peek_match::<Qwen35Cache>(lookup_prompt, check_mtp),
        };
        let mut near_tail = NearTailConfig::default();
        if fixed_pieces {
            near_tail.align = glimmer::CUT;
        }
        let build_plan = |prefix: &PrefixCache, reused: usize, include_draft: bool| {
            let mut plan = core_llm::plan_prefix_boundaries_with_exact(
                effective_prompt_len,
                reused,
                reuse_mode,
                checkpoint_policy,
                boundary_candidates,
                near_tail,
                |pos| pos <= prefix_key.len() && prefix.contains_exact(&prefix_key[..pos]),
            );
            if fused {
                glimmer::draft::retain_outside_media(&mut plan.captures, glimmer_media);
            }
            let mut items = Vec::with_capacity(plan.captures.len() + 1);
            for &b in &plan.captures {
                let bytes = self
                    .boundary_snapshot_bytes_for(
                        b,
                        route.is_mtp(),
                        include_draft,
                        mm_prefix_candidate,
                    )
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("prefix snapshot estimate overflow".into())
                    })?;
                items.push((b, bytes));
            }
            // Softmax caches store their live Conversation KV after completion with 0 extra
            // request-time peak bytes on text prompts, or slice cleanly up to `raw_pre_vision_len`
            // on multimodal prompts.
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
                let conv_b = PlannedBoundary {
                    position: conv_pos,
                    kind: PrefixKind::Conversation,
                    protected: false,
                };
                let conv_bytes = self
                    .boundary_snapshot_bytes_for(
                        conv_b,
                        route.is_mtp(),
                        include_draft,
                        mm_prefix_candidate,
                    )
                    .ok_or_else(|| {
                        CoreError::InvalidRequest("prefix snapshot estimate overflow".into())
                    })?;
                items.push((conv_b, conv_bytes));
            }
            Ok::<_, CoreError>((plan, items))
        };
        let mut prefix_match_idx = None;
        let peeked_reused = if prefix_store {
            let prefix = self.prefix.borrow();
            let hit = peek_hit(&prefix);
            prefix_match_idx = hit.map(|(idx, _)| idx);
            hit.map_or(0, |(_, len)| len)
        } else {
            0
        };
        let include_draft_initial = if use_block_draft {
            let budget = self.prefix.borrow().budget_bytes();
            let (probe_plan, probe_items) = {
                let prefix = self.prefix.borrow();
                build_plan(&prefix, peeked_reused, true)?
            };
            let _ = probe_plan;
            !probe_items.iter().any(|&(b, full_bytes)| {
                full_bytes > budget
                    && self
                        .boundary_snapshot_bytes_for(b, route.is_mtp(), false, mm_prefix_candidate)
                        .is_some_and(|target_only| target_only <= budget)
            })
        } else {
            false
        };
        let mut include_draft = include_draft_initial;
        let (mut boundary_plan, mut planned_with_costs) = if prefix_store {
            let prefix = self.prefix.borrow();
            build_plan(&prefix, peeked_reused, include_draft_initial)?
        } else {
            (core_llm::BoundaryPlan::default(), Vec::new())
        };
        // The request's native-memory estimate: the K/V term at the compressed format's bytes
        // when the plan runs compressed (sc-20682), dense otherwise — plus what its speculative
        // route holds beside it (verify overshoot, a draft model's own request, sc-24436/E7).
        let tree_bytes = self
            .tree_request_bytes(
                admission_route,
                tree_rows,
                admitted_prompt,
                req.max_new_tokens,
            )
            .ok_or_else(|| CoreError::InvalidRequest("request memory estimate overflow".into()))?;
        let estimate_with_vision = |format, vision_ws| {
            self.speculative_request_bytes(
                admission_route,
                format,
                admitted_prompt,
                req.max_new_tokens,
                vision_ws,
            )
            .and_then(|bytes| bytes.checked_add(tree_bytes))
            .ok_or_else(|| CoreError::InvalidRequest("request memory estimate overflow".into()))
        };
        let estimate = |format| estimate_with_vision(format, vision_workspace);
        let required = estimate(compressed_format)?;
        // What a compressed generation that turns dense part-way grows to (its transition is
        // admitted against this, sc-20682).
        let dense_final_kv = u64::try_from(admitted_prompt)
            .ok()
            .and_then(|prompt| prompt.checked_add(u64::from(req.max_new_tokens)))
            .and_then(|total| {
                crate::kv_policy::dense_final_kv_bytes(
                    self.model.memory_geometry().kv_shape(),
                    total,
                )
            });
        // A compressed request looks its dense prefix up before admission, so the reclaim below
        // never evicts the entry it is about to import (the restored cache shares the entry's
        // buffers: it holds them, no copy).
        let mut compressed_outcome = if prefix_route && compressed_format.is_some() && !observed {
            Some(
                self.prefix
                    .borrow_mut()
                    .restore_with_diagnostic::<ContiguousKvCache>(&prompt_ids, false)
                    .map_err(to_core)?,
            )
        } else {
            None
        };
        let keeps_hit = compressed_outcome
            .as_ref()
            .is_some_and(|o| o.restored.is_some());
        let reclaim = |required: u64, available: u64| {
            let mut prefix = self.prefix.borrow_mut();
            if keeps_hit {
                prefix.reclaim_for_keeping_latest(required, available)
            } else {
                prefix.reclaim_for(required, available)
            }
        };
        let available = core_llm::effective_memory_budget(
            core_llm::available_host_memory_bytes(),
            core_llm::operational_memory_override()?,
        )?;
        // An on-demand vision encoder is freed right after visual encoding whenever sequential
        // residency is active (`SW-7429`) or a short request cannot keep it beside the decode.
        let sequential_release = self.offload_policy.is_sequential();
        let required_for_freeing = if self.model.qwen4().is_some() {
            estimate_with_vision(compressed_format, 0)?.saturating_add(vision_workspace)
        } else {
            required
        };
        let without_tower = self
            .vision
            .as_ref()
            .filter(|_| sequential_release || required > available)
            .and_then(|vision| {
                let freed = vision.required_freeing_tower(
                    required_for_freeing,
                    vision_workspace,
                    visual_tokens,
                )?;
                (sequential_release || freed < required).then_some((vision, freed))
            });
        let required = without_tower.map_or(required, |(_, freed)| freed);
        // Held prefix-cache entries are reclaimable memory (sc-24437, E7): a request that would
        // not fit evicts them least-recently-used first, and the planned snapshots are admitted
        // with it (trimmed lowest-priority first if tight, never forcing request refusal).
        let planned_admission = if prefix_store {
            let mut prefix = self.prefix.borrow_mut();
            let admit_with = |prefix: &mut PrefixCache,
                              items: &[(PlannedBoundary, u64)],
                              plan: &core_llm::BoundaryPlan,
                              keep_match: Option<usize>,
                              avail: u64| {
                prefix.admit_planned_for(
                    required,
                    items,
                    avail,
                    PrefixPlannedContext {
                        prompt: Some(lookup_prompt),
                        adapter_key: self
                            .adapter_identity
                            .as_ref()
                            .map(|a| a.adapter_digest.as_str()),
                        keep_match,
                        promote_reused: plan.promote_reused,
                        conversation_reuse: Some(reuse_mode),
                        conversation_lasts: boundary_candidates.conversation_lasts,
                    },
                )
            };
            let adm = admit_with(
                &mut prefix,
                &planned_with_costs,
                &boundary_plan,
                prefix_match_idx,
                available,
            );
            let after_hit = peek_hit(&prefix);
            let reused_after = after_hit.map_or(0, |(_, len)| len);
            let mut adm = if reused_after < peeked_reused {
                let (new_plan, new_items) =
                    build_plan(&prefix, reused_after, include_draft_initial)?;
                boundary_plan = new_plan;
                planned_with_costs = new_items;
                if !adm.admission.snapshot {
                    core_llm::PlannedAdmission {
                        admission: core_llm::PrefixAdmission {
                            available: adm.admission.available,
                            snapshot: false,
                        },
                        kept: Vec::new(),
                        evicted_entries: adm.evicted_entries,
                        fallback: adm.fallback,
                    }
                } else {
                    let second = admit_with(
                        &mut prefix,
                        &planned_with_costs,
                        &boundary_plan,
                        after_hit.map(|(idx, _)| idx),
                        adm.admission.available,
                    );
                    core_llm::PlannedAdmission {
                        evicted_entries: adm.evicted_entries.saturating_add(second.evicted_entries),
                        ..second
                    }
                }
            } else {
                adm
            };
            if include_draft_initial
                && (!adm.admission.snapshot || adm.kept.len() < planned_with_costs.len())
            {
                let (to_plan, to_items) = build_plan(&prefix, reused_after, false)?;
                let target_adm = admit_with(
                    &mut prefix,
                    &to_items,
                    &to_plan,
                    after_hit.map(|(idx, _)| idx),
                    adm.admission.available,
                );
                if target_adm.admission.snapshot && target_adm.kept.len() >= adm.kept.len() {
                    include_draft = false;
                    boundary_plan = to_plan;
                    planned_with_costs = to_items;
                    adm = core_llm::PlannedAdmission {
                        evicted_entries: adm
                            .evicted_entries
                            .saturating_add(target_adm.evicted_entries),
                        ..target_adm
                    };
                }
            }
            adm
        } else {
            core_llm::PlannedAdmission {
                admission: core_llm::PrefixAdmission {
                    available: reclaim(required, available),
                    snapshot: false,
                },
                kept: Vec::new(),
                evicted_entries: 0,
                fallback: None,
            }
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
        if prefix_route && compressed_format.is_some() && !observed {
            prefix_reason = Some(core_llm::PREFIX_COMPRESSED_NOT_STORED);
            checkpoint_fallbacks.push(core_llm::PREFIX_COMPRESSED_NOT_STORED.to_string());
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
            // Before clamping speculation depth or refusing, retry with `SmallPieces` chunked
            // prefill and tiled vision attention (`SW-7429` / `OPT-2`).
            if matches!(error, CoreError::RequestResourceExhausted(_))
                && !flags.small_pieces
                && !fixed_pieces
                && !self.offload_policy.is_sequential()
            {
                drop(compressed_outcome);
                drop(_progress);
                drop(_small_pieces);
                return self.generate_resolving(
                    req,
                    on_event,
                    observer,
                    packed,
                    prefix_cache,
                    AutoResolveFlags {
                        small_pieces: true,
                        ..flags
                    },
                );
            }
            // Under `auto`, first drop adaptive depth growth headroom back to `recommended_depth`
            // so a tight request that previously fit is never refused for adaptive ceiling sizing,
            // and on Qwen4 further down to one draft; then withdraw an un-admitted proposer and
            // re-resolve cleanly.
            let auto_exhausted = speculative_mode == core_llm::Speculative::Auto
                && matches!(error, CoreError::RequestResourceExhausted(_));
            let qwen4 = self.model.qwen4().is_some();
            let depth_limit = if adaptive_ceiling > route.width() {
                route.width()
            } else if qwen4 {
                route.width() / 2
            } else {
                0
            };
            if auto_exhausted && depth_limit > 0 {
                drop(compressed_outcome);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    observer,
                    packed,
                    prefix_cache,
                    AutoResolveFlags {
                        depth_limit: Some(depth_limit as u32),
                        ..flags
                    },
                );
            }
            if core_llm::withdraws_auto_block_draft(speculative_mode, route.proposer_kind(), &error)
            {
                drop(compressed_outcome);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    observer,
                    packed,
                    prefix_cache,
                    AutoResolveFlags {
                        block_draft_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            if core_llm::withdraws_auto_draft_model(speculative_mode, route.proposer_kind(), &error)
            {
                drop(compressed_outcome);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    observer,
                    packed,
                    prefix_cache,
                    AutoResolveFlags {
                        draft_model_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            if qwen4 && core_llm::withdraws_mtp(route.proposer_kind(), &error) {
                drop(compressed_outcome);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    observer,
                    packed,
                    prefix_cache,
                    AutoResolveFlags {
                        mtp_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            if auto_exhausted && route.proposer_kind() == ProposerKind::PromptLookup {
                drop(compressed_outcome);
                drop(_progress);
                return self.generate_resolving(
                    req,
                    on_event,
                    observer,
                    packed,
                    prefix_cache,
                    AutoResolveFlags {
                        prompt_lookup_withheld: true,
                        depth_limit: None,
                        ..flags
                    },
                );
            }
            return Err(error);
        }
        // A compressed selection the model refuses runs dense from the start: the request was
        // admitted at the compressed price, so it is admitted again at the dense price before any
        // K/V exists (sc-20682), held prefix entries reclaimable as above.
        let admit_dense = || -> CoreResult<()> {
            let dense_required = estimate(None)?;
            let required = if let Some((vision, _)) = without_tower {
                let for_freeing = if self.model.qwen4().is_some() {
                    estimate_with_vision(None, 0)?.saturating_add(vision_workspace)
                } else {
                    dense_required
                };
                vision
                    .required_freeing_tower(for_freeing, vision_workspace, visual_tokens)
                    .unwrap_or(dense_required)
            } else {
                dense_required
            };
            let available = core_llm::effective_memory_budget(
                core_llm::available_host_memory_bytes(),
                core_llm::operational_memory_override()?,
            )?;
            let available = reclaim(required, available);
            core_llm::admit_request_memory_with_geometry(
                admitted_prompt,
                req.max_new_tokens,
                self.descriptor.capabilities.max_context_tokens,
                required,
                available,
            )
        };

        // Encode + splice the visuals and compute M-RoPE positions (the placeholder-expanded prompt
        // becomes the effective sequence). `None` on the text-only path.
        let qwen_prefill_started = (multimodal && !any_gemma4_mm).then(Instant::now);
        let mm = if multimodal && !any_gemma4_mm {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            let waits = waits_for_the_encoder(
                required.saturating_add(snapshot_bytes),
                vision_workspace,
                planned_admission.admission.available,
            );
            let mut held = footprint::current;
            Some(self.prepare_multimodal_with(
                &prompt_ids,
                &req.messages,
                waits.then_some(&mut held as &mut dyn FnMut() -> u64),
                without_tower.is_some(),
            )?)
        } else {
            if let Some((vision, _)) = without_tower {
                vision.tower.release();
            }
            None
        };
        let g4 = if gemma4_mm_request {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            Some(self.prepare_gemma4(&prompt_ids, &req.messages)?)
        } else if gemma4_vision_request {
            core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
            Some(self.prepare_gemma4_vision(&prompt_ids, req)?)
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
        let route = self.fit_draft_route(
            route,
            prompt_len,
            req.max_new_tokens,
            gemma4_mm_request,
            &mut fallbacks,
        );
        let provisioned_width = if route == SpeculativeRoute::Plain {
            0
        } else {
            adaptive_ceiling.max(route.width())
        };
        if let Some(ap) = adaptive_plan.as_mut() {
            if route.proposer_kind() != ap.primary().proposer {
                ap.candidates
                    .retain(|c| c.proposer != ProposerKind::DraftModel);
            }
            *ap = ap.clone().clamped_to(provisioned_width as u32);
        }
        let plain_reason = (route == SpeculativeRoute::Plain)
            .then(|| fallbacks.first().cloned())
            .flatten();
        let engine_adaptive_plan = adaptive_plan.clone();

        let mut kv_report = match &kv_plan {
            KvPlan::Dense(report) => Some(report.clone()),
            KvPlan::Unreported | KvPlan::Compressed { .. } => None,
        };

        let config = GenerationConfig {
            max_new_tokens: req.max_new_tokens as usize,
            sampling: SamplingParams::from(&req.sampling),
            seed: req.seed,
            // Glimmer distinguishes EOT from EOS when committing parallel tools.
            stop_tokens: if self.glimmer.is_some() {
                Vec::new()
            } else {
                self.stop_tokens.clone()
            },
        };

        let mut prefix_hit = 0usize;
        let mut checkpoint_telemetry = CheckpointTelemetry {
            evicted_entries: checkpoint_evictions,
            fallbacks: checkpoint_fallbacks,
            ..CheckpointTelemetry::default()
        };

        // Structured-output constraint (story 7166): build a JSON mask over the cached decode table.
        let mut json_mask =
            req.constraint
                .as_ref()
                .map(|constraint| -> Box<dyn RewindableConstraintMask + '_> {
                    if self.glimmer.is_some() {
                        Box::new(core_llm::glimmer::Mask::new(
                            &self.tokenizer,
                            req,
                            self.constraint_table(),
                        ))
                    } else {
                        Box::new(self.json_mask_for_request(constraint, req, opens_thinking))
                    }
                });

        // Request `stop` strings (story 7349): a backend-neutral matcher over the decoded text.
        // Matching is in the detokenization seam below (not the token-id loop) because a stop string
        // need not align to a token boundary. When no stops are requested the matcher is a
        // transparent pass-through, so streaming output stays byte-identical to before.
        let stop_matcher = StopMatcher::new(req.stop.iter().cloned());
        let stop_active = !stop_matcher.is_empty();
        // A single-threaded latch the detok sink trips on a stop hit; the decode loop reads it after
        // each token via `should_stop` and halts with `FinishReason::Stopped`.
        let halt = std::cell::Cell::new(false);

        // A reasoning segmenter when the model advertises a thinking mode: it splits the decoded
        // stream into reasoning vs answer (markers stripped). `None` otherwise, so a non-thinking
        // provider stays on the original single-channel path.
        let thinking_active = self.descriptor.capabilities.supports_thinking;
        let segmenter = self.thinking_segmenter(opens_thinking);

        // A tool-call segmenter when the request offers tools and the model's template renders them:
        // it lifts `<tool_call>` blocks out of the answer channel (markup excluded from the streamed
        // text) and parses them into structured calls (sc-7636). `None` otherwise, so a no-tools
        // request flows straight through `tool_pieces` unchanged.
        let tools_active = self.tool_call_format.is_some() && !req.tools.is_empty();

        // Whether the stream has delivered a token yet. The segmenter, the tool segmenter and the
        // stop matcher can hold the first engine tokens back (a thinking model's opening marker
        // emits nothing), so the engine keeps its look-ahead out of the way until the first
        // delivered token is out — the time to first token never waits behind one (sc-24446).
        let delivered_any = std::cell::Cell::new(false);
        let mut tracked = |event: CoreEvent| {
            if matches!(event, CoreEvent::Token { .. }) {
                delivered_any.set(true);
            }
            on_event(event);
        };
        let on_event: &mut dyn FnMut(CoreEvent) = &mut tracked;
        let delivered = || delivered_any.get();

        // Drive the engine; translate token-id events to contract text-delta events through the
        // token-to-text pipeline (see `TextPipeline`): the streamed answer is the result text when
        // stop strings, thinking or tools are active.
        let tokenizer = &self.tokenizer;
        let mut pipeline = TextPipeline::new(tokenizer, segmenter, tool_seg, stop_matcher);
        let mut glimmer_stream = self
            .glimmer
            .as_ref()
            .map(|_| {
                core_llm::glimmer::ReplyStream::new(
                    tokenizer,
                    req,
                    req.constraint.as_ref().map(|_| self.constraint_table()),
                )
            })
            .transpose()?;
        let mut policy_sampler = req
            .capture_policy_trace
            .then(|| crate::decode::PolicyTraceSampler::from_config(&config));
        let trace_pipelining = if req.capture_policy_trace {
            crate::decode::Pipelining::Off
        } else {
            crate::decode::Pipelining::Auto
        };
        let _step_memory =
            self.step_memory([(admitted_prompt, req.max_new_tokens)], admission_route)?;
        let mut run = {
            let mut sink = |ev: StreamEvent| {
                if let StreamEvent::Token { id, .. } = ev {
                    if let Some(stream) = glimmer_stream.as_mut() {
                        halt.set(stream.push(id as u32, &mut *on_event));
                    } else {
                        pipeline.push(id as u32, &halt, &mut *on_event);
                    }
                }
            };
            let should_stop = || halt.get();
            let should_stop_opt = (stop_active || self.glimmer.is_some())
                .then_some(&should_stop as &dyn Fn() -> bool);
            let width = route.width();
            match (&mm, &g4) {
                // Qwen-VL multimodal: prefill pure-text pre-vision prefix up to `pre_vision_len`
                // through the cross-turn prefix cache when valid (M-RoPE sequential & no visual
                // positions in `0..pre_vision_len`), then prefill the multimodal suffix with
                // interleaved M-RoPE + DeepStack fusion and decode through the engine.
                (Some(m), _) => {
                    let (t, h, w, delta) = &m.positions;
                    let pos = [t.as_slice(), h.as_slice(), w.as_slice()];
                    let clock = Some(
                        qwen_prefill_started
                            .expect("Qwen multimodal preparation starts the prefill clock"),
                    );
                    let pre_vision_len = if mm_prefix_candidate
                        && raw_pre_vision_len < m.expanded_ids.len()
                        && core_llm::valid_pre_vision_mrope_prefix(
                            raw_pre_vision_len,
                            &m.expanded_ids,
                            t,
                            h,
                            w,
                            &m.visual_pos_mask,
                        ) {
                        raw_pre_vision_len
                    } else {
                        0
                    };
                    let mm_prefix_route = prefix_route && pre_vision_len > 0;
                    let mm_keep_prefix = prefix_store && keep_prefix && pre_vision_len > 0;
                    if mm_prefix_candidate && pre_vision_len == 0 && prefix_route {
                        prefix_path = "bypassed";
                        prefix_reason = Some(PREFIX_MULTIMODAL_BYPASS);
                        checkpoint_telemetry
                            .fallbacks
                            .push(PREFIX_MULTIMODAL_BYPASS.to_string());
                    }
                    let mm_prefix_key = &m.expanded_ids[..pre_vision_len];
                    let mm_lookup_key = if pre_vision_len > 0 {
                        &m.expanded_ids[..=pre_vision_len]
                    } else {
                        &m.expanded_ids[..0]
                    };
                    match &self.model {
                        Decoder::Qwen35(model) => {
                            let model: &Qwen35Model = model;
                            let mtp_prompt = Qwen35MtpMultimodalPrompt {
                                input_ids: &m.expanded_ids,
                                embeddings: &m.embeds,
                                positions: pos,
                                visual_pos_mask: &m.visual_pos_mask,
                                deepstack: &m.deepstack,
                                continuation_delta: *delta,
                            };
                            if let (SpeculativeRoute::BlockDraft { .. }, Some(block)) =
                                (route, self.block_draft.as_ref())
                            {
                                self.run_block_draft_multimodal(
                                    model,
                                    block,
                                    m,
                                    &mtp_prompt,
                                    pre_vision_len,
                                    mm_prefix_route,
                                    &kept_boundaries,
                                    boundary_plan.promote_reused,
                                    mm_keep_prefix,
                                    &config,
                                    width,
                                    &req.cancel,
                                    &mut sink,
                                    EngineOptions {
                                        constraint: json_mask
                                            .as_mut()
                                            .map(|m| &mut **m as &mut dyn RewindableConstraintMask),
                                        should_stop: should_stop_opt,
                                        delivered: Some(&delivered),
                                        prefill_clock: clock,
                                        sampler: policy_sampler
                                            .as_mut()
                                            .map(|s| s as &mut dyn crate::decode::TokenSampler),
                                        pipelining: trace_pipelining,
                                        speculative_mode,
                                        tree_rows,
                                        adaptive_plan: engine_adaptive_plan.clone(),
                                        provisioned_max_depth: Some(provisioned_width),
                                        plain_reason: plain_reason.clone(),
                                    },
                                    &mut prefix_hit,
                                    &mut prefix_path,
                                    &mut checkpoint_telemetry,
                                )
                            } else {
                                let mtp_active = route.is_mtp();
                                let Qwen35PreVisionStage {
                                    mut cache,
                                    cursor,
                                    hidden: stage1_hidden,
                                    mtp: mut resume_mtp,
                                    block_draft: _restored_draft,
                                    boundaries: stage1_boundaries,
                                } = self
                                    .prepare_qwen35_pre_vision_stage(
                                        model,
                                        mm_prefix_key,
                                        mm_lookup_key,
                                        mtp_active,
                                        None,
                                        mm_prefix_route,
                                        mm_keep_prefix,
                                        &kept_boundaries,
                                        &req.cancel,
                                        &mut prefix_hit,
                                        &mut prefix_path,
                                        &mut checkpoint_telemetry,
                                    )
                                    .map_err(to_core)?;
                                let mut stage1_mtp_captured = Vec::new();
                                if let (true, Some(s1_hidden)) =
                                    (mtp_active, stage1_hidden.as_ref())
                                {
                                    let inner_lens: Vec<usize> = stage1_boundaries
                                        .iter()
                                        .map(Boundary::len)
                                        .filter(|&l| l < pre_vision_len)
                                        .collect();
                                    let (end_mtp, captured_mtp) = MtpProposer::new()
                                        .resume_from(resume_mtp.take())
                                        .capture_at_many(&inner_lens)
                                        .warm_text_and_capture_end(model, mm_prefix_key, s1_hidden)
                                        .map_err(to_core)?;
                                    resume_mtp = Some(end_mtp);
                                    stage1_mtp_captured = captured_mtp;
                                }
                                if req.cancel.is_cancelled() {
                                    return Err(CoreError::Canceled);
                                }
                                let (suffix_embeds, suffix_pos, suffix_mask) =
                                    slice_multimodal_suffix(m, cursor).map_err(to_core)?;
                                let (mut proposer, logits, hidden) = if mtp_active {
                                    let (hidden, logits) = model
                                        .prefill_hidden_and_last_logits_from_embeds_with_deepstack(
                                            &m.expanded_ids[cursor..],
                                            &suffix_embeds,
                                            suffix_pos,
                                            &mut cache,
                                            suffix_mask,
                                            &m.deepstack,
                                        )
                                        .map_err(to_core)?;
                                    let proposer: Box<dyn Proposer<Qwen35Model>> = Box::new(
                                        MtpProposer::multimodal(&mtp_prompt)
                                            .resume_from(resume_mtp),
                                    );
                                    (proposer, logits, Some(hidden))
                                } else {
                                    let logits = model
                                        .prefill_with_deepstack(
                                            &m.expanded_ids[cursor..],
                                            &suffix_embeds,
                                            suffix_pos,
                                            &mut cache,
                                            suffix_mask,
                                            &m.deepstack,
                                        )
                                        .map_err(to_core)?;
                                    (
                                        route
                                            .with_width(provisioned_width)
                                            .plain_proposer(self.draft.as_ref()),
                                        logits,
                                        None,
                                    )
                                };
                                let run = generate_speculative(
                                    model,
                                    &mut *proposer,
                                    SpeculativePrompt::Prefilled {
                                        cache: &mut cache,
                                        logits,
                                        hidden,
                                        history: &m.expanded_ids,
                                        position_delta: *delta,
                                    },
                                    &config,
                                    width,
                                    &req.cancel,
                                    &mut sink,
                                    EngineOptions {
                                        constraint: json_mask
                                            .as_mut()
                                            .map(|m| &mut **m as &mut dyn RewindableConstraintMask),
                                        should_stop: should_stop_opt,
                                        delivered: Some(&delivered),
                                        prefill_clock: clock,
                                        sampler: policy_sampler
                                            .as_mut()
                                            .map(|s| s as &mut dyn crate::decode::TokenSampler),
                                        pipelining: trace_pipelining,
                                        speculative_mode,
                                        tree_rows,
                                        adaptive_plan: engine_adaptive_plan.clone(),
                                        provisioned_max_depth: Some(provisioned_width),
                                        plain_reason: plain_reason.clone(),
                                    },
                                );
                                if let Ok(run) = &run {
                                    self.finalize_pre_vision_store(
                                        mm_prefix_key,
                                        run.output.finish_reason,
                                        mm_prefix_route,
                                        mm_keep_prefix,
                                        stage1_boundaries,
                                        &stage1_mtp_captured,
                                        &[],
                                        boundary_plan.promote_reused,
                                        &mut checkpoint_telemetry,
                                    );
                                }
                                run
                            }
                        }
                        Decoder::Causal(model) => {
                            let model: &CausalLm = model;
                            let restore_outcome = if mm_prefix_route {
                                self.prefix
                                    .borrow_mut()
                                    .restore_with_diagnostic::<ContiguousKvCache>(
                                        mm_lookup_key,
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
                            checkpoint_telemetry.restore_time = restore_outcome.restore_time;
                            if restore_outcome.proposer_skipped_longer {
                                checkpoint_telemetry
                                    .fallbacks
                                    .push(PREFIX_PROPOSER_INCOMPATIBLE.to_string());
                            }
                            checkpoint_telemetry.matched_kind = restore_outcome
                                .restored
                                .as_ref()
                                .map(|r| r.kind.label().to_string());
                            let (mut cache, reused) = match restore_outcome.restored {
                                Some(r) => (r.cache, r.reused),
                                None => (model.new_cache(), 0),
                            };
                            prefix_hit = reused;
                            if prefix_hit > 0 {
                                prefix_path = "hit";
                            }
                            let (suffix_embeds, suffix_pos, suffix_mask) =
                                slice_multimodal_suffix(m, reused).map_err(to_core)?;
                            let logits = model
                                .prefill_with_deepstack(
                                    &m.expanded_ids[reused..],
                                    &suffix_embeds,
                                    suffix_pos,
                                    &mut cache,
                                    suffix_mask,
                                    &m.deepstack,
                                )
                                .map_err(to_core)?;
                            let run = generate_speculative(
                                model,
                                &mut *route
                                    .with_width(provisioned_width)
                                    .plain_proposer(self.draft.as_ref()),
                                SpeculativePrompt::Prefilled {
                                    cache: &mut cache,
                                    logits,
                                    hidden: None,
                                    history: &m.expanded_ids,
                                    position_delta: *delta,
                                },
                                &config,
                                width,
                                &req.cancel,
                                &mut sink,
                                EngineOptions {
                                    constraint: json_mask
                                        .as_mut()
                                        .map(|m| &mut **m as &mut dyn RewindableConstraintMask),
                                    should_stop: should_stop_opt,
                                    delivered: Some(&delivered),
                                    prefill_clock: clock,
                                    sampler: policy_sampler
                                        .as_mut()
                                        .map(|s| s as &mut dyn crate::decode::TokenSampler),
                                    pipelining: trace_pipelining,
                                    speculative_mode,
                                    tree_rows,
                                    adaptive_plan: engine_adaptive_plan.clone(),
                                    provisioned_max_depth: Some(provisioned_width),
                                    plain_reason: plain_reason.clone(),
                                },
                            );
                            if let Ok(run) = &run {
                                let boundaries = if mm_keep_prefix
                                    && run.output.finish_reason != FinishReason::Cancelled
                                {
                                    kept_boundaries
                                        .iter()
                                        .filter(|b| b.position > 0 && b.position <= pre_vision_len)
                                        .filter_map(|b| {
                                            cache.prefix(b.position as i32).ok().map(|snap| {
                                                Boundary::new(b.position, snap, b.kind, b.protected)
                                            })
                                        })
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                self.finalize_pre_vision_store(
                                    mm_prefix_key,
                                    run.output.finish_reason,
                                    mm_prefix_route,
                                    mm_keep_prefix && !kept_boundaries.is_empty(),
                                    boundaries,
                                    &[],
                                    &[],
                                    boundary_plan.promote_reused,
                                    &mut checkpoint_telemetry,
                                );
                            }
                            run
                        }
                    }
                }
                // Gemma 4 multimodal: prefill the spliced embeds on ordinary causal 1-D positions
                // (no M-RoPE, so no position shift for the continuation), then decode through the
                // engine against the unwrapped decoder.
                (None, Some(m)) => {
                    let model: &CausalLm =
                        match &self.model {
                            Decoder::Causal(c) => c,
                            Decoder::Qwen35(_) => return Err(CoreError::Load(
                                "gemma 4: the multimodal path requires the generic causal decoder"
                                    .into(),
                            )),
                        };
                    let mut cache = model.new_cache();
                    let (vis_img, vis_vid) =
                        self.gemma4_vision.as_ref().map_or((None, None), |v| {
                            (Some(v.tokens.image_token_id), v.tokens.video_token_id)
                        });
                    let options = EngineOptions {
                        constraint: json_mask
                            .as_mut()
                            .map(|m| &mut **m as &mut dyn RewindableConstraintMask),
                        should_stop: should_stop_opt,
                        delivered: Some(&delivered),
                        prefill_clock: None,
                        sampler: policy_sampler
                            .as_mut()
                            .map(|s| s as &mut dyn crate::decode::TokenSampler),
                        pipelining: trace_pipelining,
                        speculative_mode,
                        tree_rows,
                        adaptive_plan: engine_adaptive_plan.clone(),
                        provisioned_max_depth: Some(provisioned_width),
                        plain_reason: plain_reason.clone(),
                    };
                    if let (ProposerKind::BlockDraft, Some(block)) =
                        (route.proposer_kind(), self.block_draft.as_ref())
                    {
                        let target = TappedCausalLm::for_draft(model, &block.model);
                        let (hidden, logits) = model
                            .prefill_tapped_from_embeds_mm(
                                &m.embeds,
                                &m.expanded_ids,
                                vis_img,
                                vis_vid,
                                &mut cache,
                                0,
                                &target.layers,
                                target.keep,
                            )
                            .map_err(to_core)?;
                        let mut proposer = BlockDraftProposer::new(&block.model)
                            .with_shadow_head(block.shadow_head.as_ref());
                        generate_speculative(
                            &target,
                            &mut proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden: Some(hidden),
                                history: &m.expanded_ids,
                                position_delta: 0,
                            },
                            &config,
                            width,
                            &req.cancel,
                            &mut sink,
                            options,
                        )
                        .map(|mut run| {
                            run.report.draft = Some(block.report.clone());
                            run
                        })
                    } else if let (ProposerKind::DraftModel, Some((assistant, _))) =
                        (route.proposer_kind(), self.gemma4_assistant_draft())
                    {
                        let (hidden, logits) = model
                            .decode_hidden_and_last_logits_from_embeds_mm(
                                &m.embeds,
                                &m.expanded_ids,
                                vis_img,
                                vis_vid,
                                &mut cache,
                                0,
                            )
                            .map_err(to_core)?;
                        let target = Gemma4AssistantTarget::new(model).map_err(to_core)?;
                        target.capture_shared_kv(&cache).map_err(to_core)?;
                        let mut proposer =
                            Gemma4AssistantProposer::new(assistant, provisioned_width);
                        generate_speculative(
                            &target,
                            &mut proposer,
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden: Some(hidden),
                                history: &m.expanded_ids,
                                position_delta: 0,
                            },
                            &config,
                            width,
                            &req.cancel,
                            &mut sink,
                            options,
                        )
                    } else {
                        let logits = model
                            .decode_logits_from_embeds_mm(
                                &m.embeds,
                                &m.expanded_ids,
                                vis_img,
                                vis_vid,
                                &mut cache,
                                0,
                            )
                            .map_err(to_core)?;
                        generate_speculative(
                            model,
                            &mut *route
                                .with_width(provisioned_width)
                                .plain_proposer(self.draft.as_ref()),
                            SpeculativePrompt::Prefilled {
                                cache: &mut cache,
                                logits,
                                hidden: None,
                                history: &m.expanded_ids,
                                position_delta: 0,
                            },
                            &config,
                            width,
                            &req.cancel,
                            &mut sink,
                            options,
                        )
                    }
                }
                // The campaign receipt producer (epic sc-20669): the observed plain decode — the
                // measurement's own loop, on a dense or compressed (`packed`) cache, through the
                // campaign prompt-cache store when it passes one. Never installed on a production
                // request, and never run under a speculative route.
                (None, None) if observed => {
                    let observer = observer.expect("matched Some");
                    if !matches!(route, SpeculativeRoute::Plain) {
                        return Err(CoreError::Unsupported(
                            "campaign observer measures only the plain decode".into(),
                        ));
                    }
                    let packed_decoder = match (packed, &self.model) {
                        (None, _) => None,
                        (Some(arm), Decoder::Causal(model)) => Some(PackedCampaignDecoder {
                            model,
                            arm,
                            selection_fallbacks: RefCell::new(Vec::new()),
                        }),
                        (Some(_), Decoder::Qwen35(_)) => {
                            return Err(CoreError::Unsupported(
                                "compressed campaign decode requires the causal decoder".into(),
                            ))
                        }
                    };
                    let decoder: &dyn Decode = match &packed_decoder {
                        Some(packed) => packed,
                        None => &self.model,
                    };
                    let output = match (prefix_cache, &self.model) {
                        // The product prompt-cache path (SC-20671 multi-turn fixture): a hit
                        // seeds the dense cache or imports into the packed one.
                        (Some(store), Decoder::Causal(model)) => {
                            crate::decode::prefix::generate_cached_with_observer(
                                model,
                                &prompt_ids,
                                &config,
                                &req.cancel,
                                &mut sink,
                                store,
                                json_mask
                                    .as_mut()
                                    .map(|m| &mut **m as &mut dyn ConstraintMask),
                                should_stop_opt,
                                Some(&mut *observer),
                                packed,
                            )
                        }
                        (Some(_), Decoder::Qwen35(_)) => {
                            return Err(CoreError::Unsupported(
                                "the campaign prompt cache requires the causal decoder".into(),
                            ))
                        }
                        (None, _) => generate_with_observer(
                            decoder,
                            &prompt_ids,
                            &config,
                            &req.cancel,
                            &mut sink,
                            json_mask
                                .as_mut()
                                .map(|m| &mut **m as &mut dyn ConstraintMask),
                            should_stop_opt,
                            Some(&mut *observer),
                        ),
                    }
                    .map_err(to_core)?;
                    for reason in packed_decoder
                        .map(|packed| packed.selection_fallbacks.into_inner())
                        .unwrap_or_default()
                    {
                        observer.dense_fallback("cache-selection", &reason);
                    }
                    Ok(SpeculativeRun::unmeasured(output, 0))
                }
                // Text: prefill on top of the longest prefix the cross-turn cache restores
                // (sc-24437), decode through the engine, then keep the request's state for the
                // next turn — a softmax KV cache whole, the hybrid's snapshot at the conversation
                // boundary (with the MTP head's state there when it ran).
                (None, None) => {
                    let options = EngineOptions {
                        constraint: json_mask
                            .as_mut()
                            .map(|m| &mut **m as &mut dyn RewindableConstraintMask),
                        should_stop: should_stop_opt,
                        delivered: Some(&delivered),
                        prefill_clock: Some(Instant::now()),
                        sampler: policy_sampler
                            .as_mut()
                            .map(|s| s as &mut dyn crate::decode::TokenSampler),
                        pipelining: trace_pipelining,
                        speculative_mode,
                        tree_rows,
                        adaptive_plan: engine_adaptive_plan,
                        provisioned_max_depth: Some(provisioned_width),
                        plain_reason,
                    };
                    match &self.model {
                        // A compressed plan (sc-20679): the compressed cache is selected before
                        // any K/V mutation and its evidence read before it is reset, and the
                        // engine runs on it like on any cache — the pipelined loop, or a
                        // speculative route whose verify steps it rolls back exactly (sc-20681).
                        Decoder::Causal(model) if compressed_format.is_some() => {
                            let model: &CausalLm = model;
                            let KvPlan::Compressed { format, reader } = &kv_plan else {
                                unreachable!("a compressed format comes from a compressed plan")
                            };
                            let (cache, refused) = crate::kv_policy::select_compressed_cache(
                                model,
                                reader.clone(),
                                prompt_ids.len(),
                                crate::kv_policy::dense_transition_admission(
                                    dense_final_kv.ok_or_else(|| {
                                        CoreError::InvalidRequest(
                                            "request memory estimate overflow".into(),
                                        )
                                    })?,
                                    core_llm::RequestResourceExhausted {
                                        mid_request: false,
                                        prompt_tokens: admitted_prompt,
                                        max_new_tokens: req.max_new_tokens,
                                        max_context_tokens: self
                                            .descriptor
                                            .capabilities
                                            .max_context_tokens,
                                        required_bytes: 0,
                                        available_bytes: 0,
                                    },
                                ),
                            );
                            if refused.is_some() {
                                admit_dense()?;
                            }
                            let mut cache: Box<dyn KvCache + '_> = cache;
                            // A dense prefix hit (looked up before admission) is imported into the
                            // compressed cache by quantize-on-append — never a reconstruction —
                            // from views of the stored entry's own buffers, no dense copy; a cache
                            // that declines it prefills the whole prompt instead, by name
                            // (sc-20681).
                            let mut reused = 0usize;
                            if let Some(outcome) = compressed_outcome.take() {
                                checkpoint_telemetry.restore_time = outcome.restore_time;
                                if outcome.proposer_skipped_longer {
                                    checkpoint_telemetry
                                        .fallbacks
                                        .push(PREFIX_PROPOSER_INCOMPATIBLE.to_string());
                                }
                                if let Some(restored) = outcome.restored {
                                    let layers = restored.cache.share_live().map_err(to_core)?;
                                    let imported = match layers {
                                        Some(layers) => {
                                            cache.import_prefix(&layers).map_err(to_core)?
                                        }
                                        None => false,
                                    };
                                    if imported {
                                        reused = restored.reused;
                                        checkpoint_telemetry.matched_kind =
                                            Some(restored.kind.label().to_string());
                                    } else {
                                        prefix_reason =
                                            Some(core_llm::PREFIX_COMPRESSED_IMPORT_DECLINED);
                                        checkpoint_telemetry.push_fallback(
                                            core_llm::PREFIX_COMPRESSED_IMPORT_DECLINED,
                                        );
                                    }
                                }
                            }
                            if req.cancel.is_cancelled() {
                                return Err(CoreError::Canceled);
                            }
                            let logits = model
                                .decode_logits(
                                    &crate::primitives::input_ids(&prompt_ids[reused..]),
                                    cache.as_mut(),
                                    reused as i32,
                                )
                                .map_err(to_core)?;
                            // Measured, not looked up: the positions the prefill did not feed.
                            prefix_hit = reused;
                            if prefix_hit > 0 {
                                prefix_path = "hit";
                            }
                            let run = generate_speculative(
                                &DynCacheTarget(model),
                                &mut *route
                                    .with_width(provisioned_width)
                                    .plain_proposer(self.draft.as_ref()),
                                SpeculativePrompt::Prefilled {
                                    cache: &mut cache,
                                    logits,
                                    hidden: None,
                                    history: &prompt_ids,
                                    position_delta: 0,
                                },
                                &config,
                                width,
                                &req.cancel,
                                &mut sink,
                                options,
                            );
                            let report = run.as_ref().ok().map(|_| {
                                crate::kv_policy::compressed_report(
                                    *format,
                                    refused,
                                    cache.as_ref(),
                                )
                            });
                            let reset = cache.reset();
                            let run = run.map_err(to_core)?;
                            reset.map_err(to_core)?;
                            kv_report = report.transpose().map_err(to_core)?;
                            Ok(run)
                        }
                        Decoder::Causal(model) => {
                            let model: &CausalLm = model;
                            if let (SpeculativeRoute::BlockDraft { .. }, Some(block)) =
                                (route, self.block_draft.as_ref())
                            {
                                self.run_causal_block_draft(
                                    model,
                                    block,
                                    &prompt_ids,
                                    cache_prompt,
                                    glimmer_media,
                                    include_draft,
                                    prefix_route,
                                    &kept_boundaries,
                                    boundary_plan.promote_reused,
                                    keep_prefix,
                                    &config,
                                    width,
                                    &req.cancel,
                                    &mut sink,
                                    options,
                                    &mut prefix_hit,
                                    &mut prefix_path,
                                    &mut checkpoint_telemetry,
                                )
                            } else {
                                let use_assistant = route.proposer_kind()
                                    == ProposerKind::DraftModel
                                    && self.gemma4_assistant_draft().is_some();
                                let restore_outcome = if prefix_route {
                                    self.prefix
                                        .borrow_mut()
                                        .restore_with_diagnostic::<ContiguousKvCache>(
                                            lookup_prompt,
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
                                let (
                                    mut cache,
                                    logits,
                                    hidden,
                                    fed_tokens,
                                    matched_kind,
                                    proposer_skipped_longer,
                                    restore_time,
                                    capture_time,
                                    boundaries,
                                ) = if use_assistant {
                                    let target =
                                        Gemma4AssistantTarget::new(model).map_err(to_core)?;
                                    let prefill = prefill_restored_with_plan(
                                        &target,
                                        restore_outcome,
                                        &prompt_ids,
                                        &kept_boundaries,
                                        true,
                                        &req.cancel,
                                    )
                                    .map_err(to_core)?;
                                    (
                                        prefill.cache,
                                        prefill.logits,
                                        prefill.hidden,
                                        prefill.fed_tokens,
                                        prefill.matched_kind,
                                        prefill.proposer_skipped_longer,
                                        prefill.restore_time,
                                        prefill.capture_time,
                                        prefill.boundaries,
                                    )
                                } else {
                                    let prefill = if let Some(runtime) = &self.glimmer {
                                        crate::decode::prefix::prefill_restored_with_suffix(
                                            model,
                                            restore_outcome,
                                            &prompt_ids,
                                            &kept_boundaries,
                                            &req.cancel,
                                            |cache, start, end| {
                                                let logits = runtime.prefill(
                                                    model,
                                                    cache,
                                                    &prompt_ids[..end],
                                                    glimmer_media,
                                                    start,
                                                )?;
                                                Ok(crate::decode::TargetOutput {
                                                    logits,
                                                    hidden: None,
                                                })
                                            },
                                        )
                                    } else {
                                        prefill_restored_with_plan(
                                            model,
                                            restore_outcome,
                                            &prompt_ids,
                                            &kept_boundaries,
                                            false,
                                            &req.cancel,
                                        )
                                    }
                                    .map_err(to_core)?;
                                    (
                                        prefill.cache,
                                        prefill.logits,
                                        prefill.hidden,
                                        prefill.fed_tokens,
                                        prefill.matched_kind,
                                        prefill.proposer_skipped_longer,
                                        prefill.restore_time,
                                        prefill.capture_time,
                                        prefill.boundaries,
                                    )
                                };
                                checkpoint_telemetry.restore_time = restore_time;
                                checkpoint_telemetry.capture_time = capture_time;
                                checkpoint_telemetry.matched_kind =
                                    matched_kind.map(|k| k.label().to_string());
                                if proposer_skipped_longer {
                                    checkpoint_telemetry
                                        .fallbacks
                                        .push(PREFIX_PROPOSER_INCOMPATIBLE.to_string());
                                }
                                // Measured, not looked up: the positions the prefill did not feed.
                                prefix_hit = prompt_ids.len() - fed_tokens;
                                if prefix_hit > 0 {
                                    prefix_path = "hit";
                                }
                                let run = if let (true, Some((assistant, _))) =
                                    (use_assistant, self.gemma4_assistant_draft())
                                {
                                    let target =
                                        Gemma4AssistantTarget::new(model).map_err(to_core)?;
                                    target.capture_shared_kv(&cache).map_err(to_core)?;
                                    let mut proposer =
                                        Gemma4AssistantProposer::new(assistant, provisioned_width);
                                    generate_speculative(
                                        &target,
                                        &mut proposer,
                                        SpeculativePrompt::Prefilled {
                                            cache: &mut cache,
                                            logits,
                                            hidden,
                                            history: &prompt_ids,
                                            position_delta: 0,
                                        },
                                        &config,
                                        width,
                                        &req.cancel,
                                        &mut sink,
                                        options,
                                    )
                                } else {
                                    generate_speculative(
                                        model,
                                        &mut *route
                                            .with_width(provisioned_width)
                                            .plain_proposer(self.draft.as_ref()),
                                        SpeculativePrompt::Prefilled {
                                            cache: &mut cache,
                                            logits,
                                            hidden: None,
                                            history: &prompt_ids,
                                            position_delta: 0,
                                        },
                                        &config,
                                        width,
                                        &req.cancel,
                                        &mut sink,
                                        options,
                                    )
                                };
                                if let (Ok(run), true) = (&run, keep_prefix) {
                                    let store_out = self
                                        .prefix
                                        .borrow_mut()
                                        .store_run_with_checkpoints(
                                            cache_prompt,
                                            run,
                                            cache,
                                            &kept_boundaries,
                                            boundaries,
                                            &[],
                                            boundary_plan.promote_reused,
                                        )
                                        .map_err(to_core)?;
                                    checkpoint_telemetry.record_store(store_out);
                                } else if let (Ok(run), Some(pb)) =
                                    (&run, boundary_plan.promote_reused)
                                {
                                    if prefix_store
                                        && run.output.finish_reason
                                            != crate::decode::FinishReason::Cancelled
                                        && pb.position <= prompt_ids.len()
                                    {
                                        let _ = self
                                            .prefix
                                            .borrow_mut()
                                            .promote_protected_counting_evictions(
                                                &cache_prompt[..pb.position],
                                                pb.kind,
                                                &mut checkpoint_telemetry.evicted_entries,
                                            );
                                    }
                                }
                                run
                            }
                        }
                        Decoder::Qwen35(model) => {
                            let model: &Qwen35Model = model;
                            if let (SpeculativeRoute::BlockDraft { .. }, Some(block)) =
                                (route, self.block_draft.as_ref())
                            {
                                self.run_block_draft(
                                    model,
                                    block,
                                    &prompt_ids,
                                    prefix_route,
                                    &kept_boundaries,
                                    boundary_plan.promote_reused,
                                    keep_prefix,
                                    &config,
                                    width,
                                    &req.cancel,
                                    &mut sink,
                                    options,
                                    &mut prefix_hit,
                                    &mut prefix_path,
                                    &mut checkpoint_telemetry,
                                )
                            } else {
                                let mtp = route.is_mtp();
                                let restore_outcome = if prefix_route {
                                    self.prefix
                                        .borrow_mut()
                                        .restore_with_diagnostic::<Qwen35Cache>(&prompt_ids, mtp)
                                        .map_err(to_core)?
                                } else {
                                    PrefixRestoreOutcome {
                                        restored: None,
                                        proposer_skipped_longer: false,
                                        restore_time: Duration::ZERO,
                                    }
                                };
                                let PrefixPrefill {
                                    mut cache,
                                    logits,
                                    hidden,
                                    fed_tokens,
                                    mtp: resume,
                                    boundaries,
                                    matched_kind,
                                    proposer_skipped_longer,
                                    restore_time,
                                    capture_time,
                                    ..
                                } = prefill_restored_with_plan(
                                    model,
                                    restore_outcome,
                                    &prompt_ids,
                                    &kept_boundaries,
                                    mtp,
                                    &req.cancel,
                                )
                                .map_err(to_core)?;
                                checkpoint_telemetry.restore_time = restore_time;
                                checkpoint_telemetry.capture_time = capture_time;
                                checkpoint_telemetry.matched_kind =
                                    matched_kind.map(|k| k.label().to_string());
                                if proposer_skipped_longer {
                                    checkpoint_telemetry
                                        .fallbacks
                                        .push(PREFIX_PROPOSER_INCOMPATIBLE.to_string());
                                }
                                // Measured, not looked up: the positions the prefill did not feed.
                                prefix_hit = prompt_ids.len() - fed_tokens;
                                if prefix_hit > 0 {
                                    prefix_path = "hit";
                                }
                                let capture_lens: Vec<usize> =
                                    boundaries.iter().map(Boundary::len).collect();
                                let mut head = mtp.then(|| {
                                    MtpProposer::new()
                                        .resume_from(resume)
                                        .capture_at_many(&capture_lens)
                                });
                                let mut plain = route
                                    .with_width(provisioned_width)
                                    .plain_proposer(self.draft.as_ref());
                                let proposer: &mut dyn Proposer<Qwen35Model> = match head.as_mut() {
                                    Some(head) => head,
                                    None => &mut *plain,
                                };
                                let run = generate_speculative(
                                    model,
                                    proposer,
                                    SpeculativePrompt::Prefilled {
                                        cache: &mut cache,
                                        logits,
                                        hidden,
                                        history: &prompt_ids,
                                        position_delta: 0,
                                    },
                                    &config,
                                    width,
                                    &req.cancel,
                                    &mut sink,
                                    options,
                                );
                                if let (Ok(run), true) = (&run, keep_prefix) {
                                    let captured = head
                                        .as_mut()
                                        .map_or_else(Vec::new, MtpProposer::take_captured_all);
                                    let store_out = self
                                        .prefix
                                        .borrow_mut()
                                        .store_run_with_checkpoints(
                                            &prompt_ids,
                                            run,
                                            cache,
                                            &kept_boundaries,
                                            boundaries,
                                            &captured,
                                            boundary_plan.promote_reused,
                                        )
                                        .map_err(to_core)?;
                                    checkpoint_telemetry.record_store(store_out);
                                } else if let (Ok(run), Some(pb)) =
                                    (&run, boundary_plan.promote_reused)
                                {
                                    if prefix_store
                                        && run.output.finish_reason
                                            != crate::decode::FinishReason::Cancelled
                                        && pb.position <= prompt_ids.len()
                                    {
                                        let _ = self
                                            .prefix
                                            .borrow_mut()
                                            .promote_protected_counting_evictions(
                                                &prompt_ids[..pb.position],
                                                pb.kind,
                                                &mut checkpoint_telemetry.evicted_entries,
                                            );
                                    }
                                }
                                run
                            }
                        }
                    }
                }
            }
            .map_err(to_core)?
        };
        let timing = run.take_timer();
        let out = run.output;
        let stats = run.stats;
        let mut report = run.report;
        if report.proposer == ProposerKind::DraftModel {
            if let Some((_, draft_meta)) = self.gemma4_assistant_draft() {
                report.draft = Some(draft_meta.clone());
            }
        }
        // The request's resolution fallbacks join the engine's measured report (E2/E3), and so
        // does what the prefix cache restored. The engine counts a caller's prefill as its one
        // prefill forward: the boundary snapshot is taken inside it (sc-24446).
        // The engine's own fallbacks (a tree it could not run on this cache) follow them.
        fallbacks.append(&mut report.fallbacks);
        report.fallbacks = fallbacks;
        report.prefix_hit_tokens = prefix_hit as u64;
        report.prefix_cache = core_llm::PathReport {
            path: prefix_path.into(),
            reason: prefix_reason.map(str::to_string),
        };
        if !observed {
            let prefix_store_ref = self.prefix.borrow();
            report.prefix_checkpoints = Some(checkpoint_telemetry.into_report(
                checkpoint_policy.label(),
                prefix_hit as u64,
                prompt_len.saturating_sub(prefix_hit) as u64,
                prefix_store_ref.resident_bytes(),
                prefix_store_ref.protected_bytes(),
            ));
        }
        report.fused_primitives = crate::primitives::fused::fused_tally()
            .since(&fused_start)
            .path_report();

        let finish = map_finish(out.finish_reason);
        if let Some(runtime) = &self.glimmer {
            runtime.check_source()?;
        }
        let (text, thinking, tool_calls, tool_completion, commentary, assistant_messages) =
            if let Some(stream) = glimmer_stream {
                let reply = stream.finish(finish, &mut *on_event)?;
                (
                    reply.text,
                    reply.thinking,
                    reply.tool_calls,
                    core_llm::ToolCallCompletion::Complete,
                    reply.commentary,
                    reply.assistant_messages,
                )
            } else {
                // End-of-generation tails (thinking marker, tool block, stop prefix), in pipeline order.
                let (streamed, thinking_buf, tool_seg) =
                    pipeline.finish(&halt, stop_active, &mut *on_event);
                // Result text: the streamed answer when stop strings, thinking, or tools are active (any of
                // which means the streamed channel is the authoritative answer with markup removed);
                // otherwise the original decode-all-tokens path (byte-identical to before). Reasoning and
                // tool calls, if the model produced any, are reported separately (markup excluded from text).
                // `streamed` accumulates only `IncrementalDetok`-released deltas, so it carries no
                // transient U+FFFD placeholders; a character truncated by end-of-generation is dropped
                // rather than surfaced as U+FFFD (sc-12452).
                let mut text = if stop_active || thinking_active || tools_active {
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
                let mut tool_calls = tool_seg.map(|mut ts| ts.take_calls()).unwrap_or_default();
                if matches!(self.tool_call_format, Some(ToolCallFormat::BareJson)) && tools_active {
                    let parsed = bare_json_tool_calls(&text, &req.tools);
                    if !parsed.is_empty() {
                        tool_calls = parsed;
                        text.clear();
                    }
                }

                (
                    text,
                    thinking,
                    tool_calls,
                    tool_completion,
                    None,
                    Vec::new(),
                )
            };
        #[cfg(all(test, feature = "model-inference-proof"))]
        glimmer_draft_proof::raw_tokens(&out.tokens);
        let usage = Usage {
            prompt_tokens: prompt_len as u32,
            generated_tokens: out.tokens.len() as u32,
        };
        on_event(CoreEvent::Done {
            finish_reason: finish,
            usage,
        });
        let timings = timing.map(|timer| timer.finish());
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
            let policy_identity = self.observed_policy_identity_for_chat(
                ctx.and_then(|c| c.policy_version.as_deref()),
                ctx.and_then(|c| c.template.as_ref()),
                chat.as_ref(),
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
            timings,
            text,
            thinking,
            tool_calls,
            usage,
            mtp: (report.proposer == ProposerKind::Mtp).then(|| core_llm::MtpStats {
                proposed_tokens: u32::try_from(stats.proposed).unwrap_or(u32::MAX),
                accepted_tokens: u32::try_from(stats.accepted).unwrap_or(u32::MAX),
                target_forwards: u32::try_from(stats.forwards).unwrap_or(u32::MAX),
            }),
            decode: (!observed).then_some(report),
            finish_reason: Some(finish),
            kv_cache: kv_report,
            commentary,
            assistant_messages,
            policy_trace,
        };
        Ok(StrictTextLlmOutput {
            output,
            tool_completion,
        })
    }
}

/// Resolve the Qwen-VL `<|vision_start|>` delimiter token id from config metadata with fallback
/// to tokenizer encoding.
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

type SlicedMultimodalSuffix<'a> = (Array, [&'a [i32]; 3], &'a [bool]);

fn slice_multimodal_suffix(
    m: &MultimodalPrefill,
    cursor: usize,
) -> crate::error::Result<SlicedMultimodalSuffix<'_>> {
    let total = m.expanded_ids.len();
    let (t, h, w, _) = &m.positions;
    let embeds = if cursor == 0 {
        m.embeds.clone()
    } else {
        let len = total.saturating_sub(cursor);
        crate::decode::engine::seq_rows(&m.embeds, cursor as i32, len as i32)?
    };
    let pos = [&t[cursor..], &h[cursor..], &w[cursor..]];
    let mask = &m.visual_pos_mask[cursor..];
    Ok((embeds, pos, mask))
}

struct Qwen35PreVisionStage {
    cache: Qwen35Cache,
    cursor: usize,
    hidden: Option<Array>,
    mtp: Option<MtpBoundary>,
    block_draft: Option<BlockDraftPrefixSnapshot>,
    boundaries: Vec<Boundary<Qwen35Cache>>,
}

/// The cross-turn prefix cache's part in a request before any lookup (sc-24437 / SW-7357): `off`
/// when the load settled a zero budget, `bypassed` (with the reason) when multimodal without a
/// pure-text pre-vision prefix (image-at-index-0 Qwen-VL or Gemma 4), else `miss` (lookup may turn
/// it into a `hit`). Only a `miss` request reads or feeds the cache.
fn prefix_path_for(
    prefix_on: bool,
    multimodal_without_prefix: bool,
    gemma4_mm: bool,
) -> (&'static str, Option<&'static str>) {
    core_llm::prefix_path_before_lookup(prefix_on, multimodal_without_prefix || gemma4_mm)
}

/// The ceiling on any speculative proposal MLX runs (sc-24438, epic sc-24432 E4): drafts per
/// verify step, so the verify forward carries at most `1 + 7 = 8` query rows. A loaded model
/// advertises its own, possibly lower, depth — [`speculative_max_depth`] over its attention
/// geometry — and the weightless [`provider_descriptor`] advertises this ceiling.
///
/// Why 8 rows: the attention primitive's `MLX_SDPA_VECTOR_MAX_QLEN` is the widest query MLX
/// 0.32's single-pass **vector** SDPA kernel takes — its decode kernel, the one every plain
/// `q_len = 1` step runs. A verify it serves in one call costs one fused call per attention layer,
/// no score matrix, the same kernel as the plain step it must agree with token for token. Past it
/// the verify moves to the fused **full** kernel (head dims 64/80/128), whose query blocks are
/// sized for prefill, or — for head dims only the vector kernel serves, like the Qwen35 hybrid's
/// 256 — to a second vector-kernel tile per layer: the per-step verify cost stops being flat in
/// the depth exactly where speculation needs it flat. sc-24442 removed the old 8-row cap on
/// *fused* SDPA; this is the width the decode kernel serves, not that cap. On the Qwen35 hybrid
/// every extra depth also adds a checkpoint-ring slot per linear layer (sc-24435).
pub const SPECULATIVE_MAX_DEPTH: u32 =
    crate::primitives::attention::MLX_SDPA_VECTOR_MAX_QLEN as u32 - 1;

/// The deepest speculative proposal (prompt lookup and MTP alike) a model whose attention layers
/// have these `(q_heads, kv_heads, qk_head_dim, v_head_dim)` geometries runs on MLX (sc-24438,
/// E4): one less than the narrowest `vector_verify_rows` among them, so a max-depth verify is one
/// decode-kernel call in **every** attention layer.
///
/// MLX's vector kernel serves `q_len × gqa <= 32`, so a GQA group wider than 4 narrows it:
/// Qwen3.8-27B (24q/4kv/hd 256, gqa 6) verifies 5 rows in one call → depth 4; Qwen3.5/3.6-35B-A3B
/// (16q/2kv/hd 256, gqa 8) 4 rows → depth 3; a gqa-4 Llama 8 rows → depth 7
/// ([`SPECULATIVE_MAX_DEPTH`]). A geometry the vector kernel does not serve is bounded at 8 rows.
/// Never below 1: a gqa-32 group (one vector row) still speculates one draft, in two calls.
pub fn speculative_max_depth(geometries: impl IntoIterator<Item = (i32, i32, i32, i32)>) -> u32 {
    geometries
        .into_iter()
        .map(|(hq, hkv, qd, vd)| crate::primitives::attention::vector_verify_rows(hq, hkv, qd, vd))
        .min()
        .map_or(SPECULATIVE_MAX_DEPTH, |rows| (rows - 1).max(1) as u32)
}

/// Every attention geometry `(q_heads, kv_heads, qk_head_dim, v_head_dim)` a causal decoder's
/// layers hand `sdpa`: per layer type (Gemma 4's sliding and full layers differ), MLA's
/// head-expanded `qk_nope + qk_rope` / `v_head_dim` keys.
fn causal_attention_geometries(cfg: &ModelConfig) -> Vec<(i32, i32, i32, i32)> {
    if let Some(mla) = &cfg.mla {
        return vec![(
            cfg.num_heads,
            cfg.num_heads,
            mla.q_head_dim(),
            mla.v_head_dim,
        )];
    }
    let mut geometries: Vec<_> = (0..cfg.num_layers.max(1))
        .map(|i| {
            let a = cfg.layer_attention(i);
            (cfg.num_heads, a.num_kv_heads, a.head_dim, a.head_dim)
        })
        .collect();
    geometries.sort_unstable();
    geometries.dedup();
    geometries
}

/// The attention geometry of the Qwen35 hybrid's full-attention layers — the only layers that run
/// `sdpa` (the Gated DeltaNet layers are recurrent) — which its MTP predictor layer shares.
fn qwen35_attention_geometry(cfg: &Qwen35Config) -> (i32, i32, i32, i32) {
    (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.head_dim)
}

/// The per-proposer depths [`Speculative::Auto`](core_llm::Speculative::Auto) runs and every MLX
/// advertisement recommends: the MLX row of the decode-defaults table (E5,
/// [`core_llm::defaults`]).
fn recommended_depths() -> &'static core_llm::RecommendedDepths {
    &core_llm::DecodeBackend::Mlx.defaults().recommended_depths
}

/// The prompt-lookup advertisement every `mlx-llama` decoder carries, at the model's
/// [`speculative_max_depth`] (the shared [`core_llm::prompt_lookup_capabilities`], recommending the
/// MLX row's depth).
fn prompt_lookup_capabilities(max_depth: u32) -> ProposerCapabilities {
    core_llm::prompt_lookup_capabilities(max_depth, recommended_depths())
}

/// Why a compressed-KV request's tree verification ran linearly (feature SW-F328): a compressed
/// cache cannot keep an arbitrary accepted branch ([`KvCache::supports_tree_verify`]).
const TREE_COMPRESSED_KV_LINEAR: &str = "speculative: tree verification is not available on a \
     compressed KV cache (it cannot keep an arbitrary accepted branch); verified linearly";

/// The tree rows a request runs and prices, and the fallback naming why they dropped (feature
/// SW-F328, E5/E6). A request on a compressed KV plan verifies linearly, so admission prices no
/// tree workspace for it; every other request keeps `tree_rows`.
fn tree_rows_for_kv_plan(tree_rows: usize, compressed: bool) -> (usize, Option<&'static str>) {
    if compressed && tree_rows > 0 {
        (0, Some(TREE_COMPRESSED_KV_LINEAR))
    } else {
        (tree_rows, None)
    }
}

/// The tree advertisement a loaded decoder carries (feature SW-F328): every Causal decoder but
/// Gemma 4 ([`CausalLm::tree_unsupported`]) and the Qwen35 hybrid but Qwen4 verify up to
/// [`core_llm::MAX_TREE_ROWS`] candidate rows.
fn tree_verify_capabilities(supported: bool) -> Option<core_llm::TreeVerifyCapabilities> {
    supported.then_some(core_llm::TreeVerifyCapabilities {
        max_rows: core_llm::MAX_TREE_ROWS,
    })
}

/// Retry flags for `auto` request admission (SW-7200 / SW-7237): clamp adaptive depth growth
/// headroom before withdrawing a resident block draft or draft model on tight-memory requests.
///
/// On Qwen4 each draft keeps a recurrent state per linear layer, so there `auto` tries its proposer
/// at shallower depths before it withdraws it, MTP before prompt lookup, and then runs plain.
/// `mtp_withheld` withdraws the head for an explicit `mtp` request too.
#[derive(Clone, Copy, Debug, Default)]
struct AutoResolveFlags {
    strict_tool_completion: bool,
    block_draft_withheld: bool,
    draft_model_withheld: bool,
    mtp_withheld: bool,
    prompt_lookup_withheld: bool,
    /// The deepest `auto` may draft, its adaptive growth included.
    depth_limit: Option<u32>,
    /// Run prefill and vision attention in smaller bounded pieces (`SW-7429` / `OPT-2`).
    small_pieces: bool,
}

/// The proposer a request runs on the engine, after its resolved plan meets the request's shape
/// (sc-24434, sc-24436). `width` is the drafts per verify step (`0` for plain decoding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpeculativeRoute {
    Plain,
    Mtp {
        width: usize,
    },
    PromptLookup {
        width: usize,
    },
    DraftModel {
        width: usize,
    },
    /// The resident block draft over the Qwen35 target (SW-F360): text, image and video prompts.
    BlockDraft {
        width: usize,
    },
}

impl SpeculativeRoute {
    fn width(self) -> usize {
        match self {
            SpeculativeRoute::Plain => 0,
            SpeculativeRoute::Mtp { width }
            | SpeculativeRoute::PromptLookup { width }
            | SpeculativeRoute::DraftModel { width }
            | SpeculativeRoute::BlockDraft { width } => width,
        }
    }

    fn with_width(self, width: usize) -> Self {
        match self {
            SpeculativeRoute::Plain => SpeculativeRoute::Plain,
            SpeculativeRoute::Mtp { .. } => SpeculativeRoute::Mtp { width },
            SpeculativeRoute::PromptLookup { .. } => SpeculativeRoute::PromptLookup { width },
            SpeculativeRoute::DraftModel { .. } => SpeculativeRoute::DraftModel { width },
            SpeculativeRoute::BlockDraft { .. } => SpeculativeRoute::BlockDraft { width },
        }
    }

    fn is_mtp(self) -> bool {
        matches!(self, SpeculativeRoute::Mtp { .. })
    }

    /// The proposer the route runs.
    fn proposer_kind(self) -> ProposerKind {
        match self {
            SpeculativeRoute::Plain => ProposerKind::None,
            SpeculativeRoute::Mtp { .. } => ProposerKind::Mtp,
            SpeculativeRoute::PromptLookup { .. } => ProposerKind::PromptLookup,
            SpeculativeRoute::DraftModel { .. } => ProposerKind::DraftModel,
            SpeculativeRoute::BlockDraft { .. } => ProposerKind::BlockDraft,
        }
    }

    /// The proposer for any target: prompt lookup, the resident `draft` model, or none. (MTP
    /// needs the Qwen35 target.)
    fn plain_proposer<'a, T: SpeculativeTarget + 'a>(
        self,
        draft: Option<&'a ResidentDraft>,
    ) -> Box<dyn Proposer<T> + 'a> {
        match (self, draft) {
            (SpeculativeRoute::PromptLookup { .. }, _) => Box::new(NgramProposer::default()),
            (SpeculativeRoute::DraftModel { width: drafts }, Some(resident)) => {
                let (proposable, width) = (resident.proposable, resident.width);
                match &resident.model {
                    Decoder::Causal(draft) => Box::new(
                        DraftModelProposer::new(&**draft, drafts).with_vocab(proposable, width),
                    ),
                    Decoder::Qwen35(draft) => Box::new(
                        DraftModelProposer::new(&**draft, drafts).with_vocab(proposable, width),
                    ),
                }
            }
            // `speculative_route` routes `draft_model` only with a resident draft.
            // A block draft runs only on the Qwen35 paths, over its tapped target.
            (SpeculativeRoute::DraftModel { .. }, None)
            | (
                SpeculativeRoute::Plain
                | SpeculativeRoute::Mtp { .. }
                | SpeculativeRoute::BlockDraft { .. },
                _,
            ) => Box::new(NoProposer),
        }
    }
}

impl LlamaProvider {
    /// Resolve all candidate prefix boundaries (`document`, `shared_root`, `prev_message`,
    /// `conversation_end`), plus whether an explicit document span failed to align.
    #[cfg(test)]
    fn resolve_boundary_candidates(
        &self,
        messages: &[Message],
        req: &TextLlmRequest,
        prompt_ids: &[i32],
        policy: PrefixCheckpointPolicy,
    ) -> (BoundaryCandidates, bool) {
        self.boundaries_with_chat(messages, req, prompt_ids, policy, None)
    }

    fn boundaries_with_chat(
        &self,
        messages: &[Message],
        req: &TextLlmRequest,
        prompt_ids: &[i32],
        policy: PrefixCheckpointPolicy,
        chat: Option<&core_llm::glimmer::Chat>,
    ) -> (BoundaryCandidates, bool) {
        core_llm::prefix::resolve_boundary_candidates(
            chat.map_or(self.template.as_ref(), |c| c),
            &self.tokenizer,
            messages,
            req,
            prompt_ids,
            policy,
            self.campaign_template_date,
        )
    }

    /// [`Self::boundaries_with_chat`], moved for a prompt with media: a `fused` one keys the whole
    /// prompt, any other only the text before `media_start`.
    #[allow(clippy::too_many_arguments)]
    fn boundary_candidates(
        &self,
        messages: &[Message],
        req: &TextLlmRequest,
        prompt_ids: &[i32],
        policy: PrefixCheckpointPolicy,
        chat: Option<&core_llm::glimmer::Chat>,
        fused: bool,
        media_start: Option<usize>,
    ) -> (BoundaryCandidates, bool) {
        let (mut cands, mut doc_unaligned) =
            self.boundaries_with_chat(messages, req, prompt_ids, policy, chat);
        if fused {
            cands.conversation_end = prompt_ids.len().checked_sub(1);
            cands.conversation_lasts = true;
        } else if let Some(start) = media_start {
            cands.document = cands.document.filter(|&p| p <= start);
            if policy.document.is_some() && cands.document.is_none() {
                doc_unaligned = true;
            }
            cands.shared_root = cands.shared_root.filter(|&p| p < start);
            cands.prev_message = cands.prev_message.filter(|&p| p <= start);
            cands.conversation_end = Some(start);
        }
        (cands, doc_unaligned)
    }

    fn causal_prefix_slice_bytes(&self, positions: usize) -> Option<u64> {
        let Decoder::Causal(m) = &self.model else {
            return None;
        };
        let block = u64::try_from(crate::primitives::kv_cache::KV_BLOCK_TOKENS).ok()?;
        let aligned = (positions as u64)
            .div_ceil(block)
            .max(1)
            .checked_mul(block)?;
        let c = m.config();
        let (kv_heads, head_dim) = causal_widest_kv_layer(c);
        KvCacheShape {
            layers: u64::try_from(c.num_layers).ok()?,
            kv_heads,
            head_dim,
            element_bytes: self.model.memory_geometry().element_bytes,
        }
        .dense_bytes(aligned)
    }

    /// Peak request-time snapshot bytes needed to capture `boundary`, including optional co-cached
    /// block-draft KV and multimodal slice copies.
    fn boundary_snapshot_bytes_for(
        &self,
        boundary: PlannedBoundary,
        mtp: bool,
        block_draft: bool,
        multimodal: bool,
    ) -> Option<u64> {
        let target = match &self.model {
            Decoder::Qwen35(m) => m.config().prefix_snapshot_bytes(boundary.position, mtp)?,
            Decoder::Causal(model) if self.glimmer.is_some() => glimmer::kv_bytes(
                model.config(),
                boundary.position as u64,
                self.model.memory_geometry().element_bytes,
                self.glimmer.as_deref(),
            )?,
            Decoder::Causal(_) => {
                if !boundary.protected && !multimodal {
                    0
                } else {
                    self.causal_prefix_slice_bytes(boundary.position)?
                }
            }
        };
        let draft = if block_draft {
            self.block_draft
                .as_ref()
                .and_then(|bd| bd.model.snapshot_bytes_for_len(boundary.position))
                .unwrap_or(0)
        } else {
            0
        };
        target.checked_add(draft)
    }

    /// Peak request-time snapshot bytes needed to capture `boundary`.
    #[cfg(test)]
    fn boundary_snapshot_bytes(&self, boundary: PlannedBoundary, mtp: bool) -> Option<u64> {
        self.boundary_snapshot_bytes_for(boundary, mtp, false, false)
    }

    /// An upper bound on the bytes of the prefix-cache snapshot a text request takes during its
    /// run (sc-24437), which its admission adds: the hybrid's whole cache at the conversation
    /// `boundary` (and the MTP head's state there with `mtp`). A softmax decoder keeps the
    /// request's own cache after the run — memory the request already holds — so it takes none.
    #[cfg(test)]
    fn prefix_snapshot_bytes(&self, boundary: Option<usize>, mtp: bool) -> Option<u64> {
        match (&self.model, boundary) {
            (Decoder::Qwen35(m), Some(b)) => m.config().prefix_snapshot_bytes(b, mtp),
            _ => Some(0),
        }
    }

    /// Hold the decode steps of the admitted `(prompt, new)` requests, which run on this thread,
    /// inside their price. `None` unless their build submits steps without waiting (MLX Q8 Glimmer).
    fn step_memory(
        &self,
        requests: impl IntoIterator<Item = (usize, u32)>,
        route: SpeculativeRoute,
    ) -> CoreResult<Option<crate::decode::step_memory::StepMemory>> {
        let (Some(runtime), Decoder::Causal(model)) = (self.glimmer.as_deref(), &self.model) else {
            return Ok(None);
        };
        if model.glimmer_kernels() != Some(core_llm::glimmer::source::Mode::MlxQ8) {
            return Ok(None);
        }
        let overflow = || CoreError::InvalidRequest("Glimmer step memory overflow".into());
        let width = u32::try_from(route.width()).map_err(|_| overflow())?;
        let draft = runtime
            .draft
            .as_ref()
            .filter(|_| matches!(route, SpeculativeRoute::BlockDraft { .. }))
            .map(|d| d.plan());
        let mut smallest: Option<crate::decode::step_memory::Prices> = None;
        for (prompt, new) in requests {
            let prices = glimmer::step_prices(
                model.config(),
                prompt,
                new,
                self.model.memory_geometry(),
                width,
                Some(runtime),
                draft,
            )
            .ok_or_else(overflow)?;
            if smallest.is_none_or(|s| prices.limit < s.limit) {
                smallest = Some(prices);
            }
        }
        Ok(smallest.map(crate::decode::step_memory::StepMemory::begin))
    }

    /// The request's admission price under its speculative route. Prompt lookup and a draft
    /// model's verify roll back without a forward or a copy on both decoders — a softmax decoder
    /// by truncation, the Qwen35 hybrid through its DeltaNet checkpoint ring (sc-24435) — so they
    /// pay their verify overshoot
    /// (`width` more KV positions and `width` more hidden + logit rows) and, on the hybrid, the
    /// ring ([`Qwen35Model::checkpoint_ring_bytes`]). MTP keeps the predictor-cache pricing
    /// (`width` in the estimate) plus the ring; the ring replaced the step-start snapshot, so the
    /// hybrid's recurrent state is charged once, never as clone + replay copies.
    fn speculative_request_bytes(
        &self,
        route: SpeculativeRoute,
        compressed: Option<core_llm::KvCompressionFormat>,
        prompt_tokens: usize,
        max_new_tokens: u32,
        vision_workspace: u64,
    ) -> Option<u64> {
        let mut geometry = self.model.memory_geometry();
        if let (Decoder::Qwen35(m), width @ 1..) = (&self.model, route.width()) {
            geometry.recurrent_bytes = geometry
                .recurrent_bytes
                .checked_add(m.checkpoint_ring_bytes(width)?)?;
        }
        let (priced_width, overshoot) = match route {
            SpeculativeRoute::PromptLookup { width }
            | SpeculativeRoute::DraftModel { width }
            | SpeculativeRoute::BlockDraft { width } => {
                let width = u64::try_from(width).ok()?;
                let kv_position = match self.model.workspace_contract() {
                    MlxWorkspaceContract::Gemma4(config) => {
                        gemma4_kv_layer_stats(config, geometry.element_bytes)?.0
                    }
                    _ => geometry
                        .layers
                        .checked_mul(geometry.kv_heads)?
                        .checked_mul(geometry.head_dim)?
                        .checked_mul(geometry.element_bytes)?
                        .checked_mul(2)?,
                };
                let rows = geometry
                    .hidden_size
                    .checked_add(geometry.vocab_size)?
                    .checked_mul(geometry.element_bytes)?;
                // The verify step writes `width` positions past the committed ones; the caches
                // round *that* up to a block. What the target estimate already priced: its own
                // padding over prompt + generation, plus the `width` rows below.
                let committed = u64::try_from(prompt_tokens)
                    .ok()?
                    .checked_add(u64::from(max_new_tokens))?;
                let block_extra = kv_overshoot_padding(committed, width)?;
                (
                    if self.glimmer.is_some() {
                        u32::try_from(width).ok()?
                    } else {
                        0
                    },
                    width
                        .checked_mul(kv_position.checked_add(rows)?)?
                        .checked_add(block_extra.checked_mul(kv_position)?)?,
                )
            }
            other => (u32::try_from(other.width()).ok()?, 0),
        };
        // The K/V term at the compressed format's bytes when the request runs compressed
        // (sc-20682), dense otherwise. A verify's overshoot rows stay dense on either cache (the
        // compressed cache keeps a step's rows unquantized until the rollback, sc-20681).
        let target = match compressed {
            None if self.glimmer.is_some() => {
                let Decoder::Causal(model) = &self.model else {
                    return None;
                };
                glimmer::request_bytes(
                    model.config(),
                    prompt_tokens,
                    max_new_tokens,
                    geometry,
                    vision_workspace,
                    priced_width,
                    self.glimmer.as_deref(),
                )?
            }
            None => estimate_mlx_request_bytes(
                prompt_tokens,
                max_new_tokens,
                geometry,
                vision_workspace,
                priced_width,
                self.model.workspace_contract(),
            )?,
            Some(format) => {
                let prompt = u64::try_from(prompt_tokens).ok()?;
                let total = prompt.checked_add(u64::from(max_new_tokens))?;
                let kv = crate::kv_policy::compressed_request_kv_bytes(
                    format, &geometry, prompt, total,
                )?;
                estimate_mlx_compressed_request_bytes(
                    prompt_tokens,
                    max_new_tokens,
                    geometry,
                    vision_workspace,
                    priced_width,
                    self.model.workspace_contract(),
                    kv,
                )?
            }
        }
        .checked_add(match (&self.glimmer, &self.model) {
            (Some(runtime), Decoder::Causal(model)) => runtime.stack_bytes(model),
            _ => 0,
        })?
        .checked_add(overshoot)?
        .checked_add(self.model.promoted_request_bytes()?)?
        .checked_add(self.model.qwen4_request_bytes(
            route,
            prompt_tokens,
            max_new_tokens,
        )?)?;
        // The draft model's own request (E7, sc-24436): its prefill of the same prompt and a
        // cache that grows over the whole run plus the provisional drafts a step writes past the
        // committed tokens — and, when the draft is the hybrid, the checkpoint ring its proposal
        // window holds (sc-24435), armed for the same `width`: no snapshot, no replay.
        let draft = match (
            route,
            self.assistant_draft.as_ref(),
            self.draft.as_ref().map(|d| &d.model),
        ) {
            (SpeculativeRoute::DraftModel { width }, Some(assistant), _) => {
                assistant.draft.request_bytes(width)?
            }
            (SpeculativeRoute::DraftModel { width }, None, Some(draft)) => {
                let mut geometry = draft.memory_geometry();
                if let Decoder::Qwen35(m) = draft {
                    geometry.recurrent_bytes = geometry
                        .recurrent_bytes
                        .checked_add(m.checkpoint_ring_bytes(width)?)?;
                }
                estimate_mlx_request_bytes(
                    prompt_tokens,
                    max_new_tokens.checked_add(u32::try_from(width).ok()?)?,
                    geometry,
                    0,
                    0,
                    draft.workspace_contract(),
                )?
                .checked_add(draft.promoted_request_bytes()?)?
            }
            // A block draft's request (SW-F360 E8): the tapped target rows it reads, its
            // window-bounded context and a step's transients — the shared pricing, its
            // activations at the target's priced compute element.
            (SpeculativeRoute::BlockDraft { width }, _, _) => {
                let cfg = self.block_draft.as_ref()?.model.config();
                let element = self.model.memory_geometry().element_bytes;
                if let Some(runtime) = &self.glimmer {
                    let draft = runtime.draft.as_ref()?.plan();
                    let raw_head =
                        checked_product([cfg.block_size as u64, geometry.vocab_size, 16])?;
                    // All five post-layer rows and their concatenation coexist.
                    // Unlike the saved context the final tile can reach 2048.
                    let taps = checked_product([
                        prompt_tokens.min(core_llm::glimmer::SLIDING_WINDOW) as u64,
                        cfg.tap_width() as u64,
                        element,
                        2,
                    ])?;
                    return checked_sum([
                        target,
                        crate::models::BlockDraft::glimmer_request_bytes(draft, max_new_tokens)?,
                        raw_head,
                        taps,
                    ]);
                }
                // Qwen4 joins the rows of a long prompt's pieces, which copies them.
                let joined = match self.model.qwen4() {
                    Some(_) => cfg.prompt_rows_bytes(prompt_tokens, element)?,
                    None => 0,
                };
                cfg.request_bytes(prompt_tokens, max_new_tokens, width, element)?
                    .checked_add(joined)?
            }
            _ => 0,
        };
        target.checked_add(draft)
    }

    /// What a tree route adds to the request's admission price beyond its linear route (feature
    /// SW-F328, E6): `tree_rows` verify rows past the linear width — their KV positions (and the
    /// block they round up to) and hidden + logit rows — the ancestor mask over the whole
    /// context, and, on the hybrid, per-row recurrent states for `tree_rows` rows (priced as the
    /// checkpoint ring at that width, which bounds them). Only a route whose proposer builds
    /// branching trees carries that workspace ([`core_llm::tree_workspace_rows`]); the MTP head's
    /// and a draft model's one branch is pruned to the linear width and verified on the linear
    /// path the route already prices. A block draft's tree forward also returns every extra row's
    /// tapped layer outputs (SW-7196). `0` without a tree.
    fn tree_request_bytes(
        &self,
        route: SpeculativeRoute,
        tree_rows: usize,
        prompt_tokens: usize,
        max_new_tokens: u32,
    ) -> Option<u64> {
        let tree_rows = core_llm::tree_workspace_rows(route.proposer_kind(), tree_rows);
        let width = route.width();
        if tree_rows == 0 || width == 0 {
            return Some(0);
        }
        let geometry = self.model.memory_geometry();
        let rows = u64::try_from(tree_rows).ok()?;
        let extra = u64::try_from(tree_rows.saturating_sub(width)).ok()?;
        let kv_position = geometry
            .layers
            .checked_mul(geometry.kv_heads)?
            .checked_mul(geometry.head_dim)?
            .checked_mul(geometry.element_bytes)?
            .checked_mul(2)?;
        let taps = match (route, self.block_draft.as_ref()) {
            (SpeculativeRoute::BlockDraft { .. }, Some(block)) => {
                u64::try_from(block.model.config().tap_width()).ok()?
            }
            _ => 0,
        };
        let row = geometry
            .hidden_size
            .checked_add(geometry.vocab_size)?
            .checked_add(taps)?
            .checked_mul(geometry.element_bytes)?;
        let committed = u64::try_from(prompt_tokens)
            .ok()?
            .checked_add(u64::from(max_new_tokens))?;
        let block = kv_overshoot_padding(committed, rows)?
            .saturating_sub(kv_overshoot_padding(committed, u64::try_from(width).ok()?)?);
        let mask = rows
            .checked_add(1)?
            .checked_mul(committed.checked_add(rows)?.checked_add(1)?)?
            .checked_mul(4)?;
        let states = match &self.model {
            Decoder::Qwen35(m) => m.tree_replay_bytes(tree_rows)?,
            Decoder::Causal(_) => 0,
        };
        extra
            .checked_mul(kv_position.checked_add(row)?)?
            .checked_add(block.checked_mul(kv_position)?)?
            .checked_add(mask)?
            .checked_add(states)
    }

    /// The resident draft's context window (`0`: no draft, or an unbounded one).
    fn draft_context(&self) -> usize {
        self.assistant_draft
            .as_ref()
            .map(|assistant| assistant.context)
            .or_else(|| self.draft.as_ref().map(|draft| draft.context))
            .unwrap_or(0)
    }

    /// A `draft_model` route whose request — `prompt_tokens` + `max_new_tokens` and a step's
    /// overshoot — outruns the resident draft's context window runs what `auto` resolves to
    /// instead, the reason named in `fallbacks` ([`core_llm::fit_draft_context`], sc-24436 E2).
    /// Any other route is returned unchanged.
    fn fit_draft_route(
        &self,
        route: SpeculativeRoute,
        prompt_tokens: usize,
        max_new_tokens: u32,
        gemma4_mm_request: bool,
        fallbacks: &mut Vec<String>,
    ) -> SpeculativeRoute {
        let SpeculativeRoute::DraftModel { width } = route else {
            return route;
        };
        let fit = core_llm::fit_draft_context(
            core_llm::SpeculativeResolution {
                plan: SpeculativePlan::Run {
                    proposer: SpeculativeProposer::DraftModel,
                    depth: width as u32,
                },
                fallback: None,
            },
            &self.descriptor.capabilities,
            self.draft_context(),
            prompt_tokens,
            max_new_tokens,
        );
        match fit.fallback {
            None => route,
            Some(why) => {
                fallbacks.push(why);
                self.speculative_route(fit.plan, gemma4_mm_request, fallbacks)
            }
        }
    }

    /// Route a resolved speculative plan onto what this request can run, naming every downgrade
    /// in `fallbacks` (E2): MTP needs a loaded Qwen3.8 predictor and a text or Qwen-VL prompt, and
    /// `draft_model` a resident draft (sc-24436) — it runs on every prompt shape, the draft
    /// proposing over the effective prompt ids.
    fn speculative_route(
        &self,
        plan: SpeculativePlan,
        gemma4_mm_request: bool,
        fallbacks: &mut Vec<String>,
    ) -> SpeculativeRoute {
        match plan {
            SpeculativePlan::Off => SpeculativeRoute::Plain,
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::Mtp,
                depth,
            } => {
                let head = matches!(&self.model, Decoder::Qwen35(m) if m.has_mtp());
                if head && !gemma4_mm_request {
                    SpeculativeRoute::Mtp {
                        width: depth as usize,
                    }
                } else {
                    fallbacks.push(if head {
                        "speculative: `mtp` has no Qwen predictor for a Gemma 4 multimodal \
                         prompt; decoded without a proposer"
                            .into()
                    } else {
                        "speculative: `mtp` has no loaded MTP predictor on this model; decoded \
                         without a proposer"
                            .into()
                    });
                    SpeculativeRoute::Plain
                }
            }
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::PromptLookup,
                depth,
            } => SpeculativeRoute::PromptLookup {
                width: depth as usize,
            },
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::DraftModel,
                depth,
            } if self.draft.is_some() || self.assistant_draft.is_some() => {
                SpeculativeRoute::DraftModel {
                    width: depth as usize,
                }
            }
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::DraftModel,
                ..
            } => {
                fallbacks.push(core_llm::DRAFT_MODEL_NOT_LOADED.into());
                SpeculativeRoute::Plain
            }
            // `block_draft` is advertised only while a block draft is resident beside a Qwen35
            // target; a Gemma 4 multimodal prompt never reaches it.
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::BlockDraft,
                depth,
            } if self.block_draft.is_some() && !gemma4_mm_request => SpeculativeRoute::BlockDraft {
                width: depth as usize,
            },
            SpeculativePlan::Run {
                proposer: SpeculativeProposer::BlockDraft,
                ..
            } => {
                fallbacks.push(BLOCK_DRAFT_NOT_LOADED.into());
                SpeculativeRoute::Plain
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_qwen35_pre_vision_stage<T>(
        &self,
        target: &T,
        model_prefix_key: &[i32],
        lookup_prompt: &[i32],
        want_hidden: bool,
        block_draft_id: Option<&crate::models::BlockDraftIdentity>,
        prefix_route: bool,
        keep_prefix: bool,
        kept_boundaries: &[PlannedBoundary],
        cancel: &crate::decode::CancelFlag,
        prefix_hit: &mut usize,
        prefix_path: &mut &'static str,
        checkpoint_telemetry: &mut CheckpointTelemetry,
    ) -> crate::error::Result<Qwen35PreVisionStage>
    where
        T: SpeculativeTarget<Cache = Qwen35Cache> + ?Sized,
    {
        let restore_outcome = if prefix_route {
            self.prefix
                .borrow_mut()
                .restore_with_diagnostic_with_draft::<Qwen35Cache>(
                    lookup_prompt,
                    want_hidden && block_draft_id.is_none(),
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
            checkpoint_telemetry
                .fallbacks
                .push(PREFIX_PROPOSER_INCOMPATIBLE.to_string());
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
        let pre_vision_len = model_prefix_key.len();
        if keep_prefix && reused < pre_vision_len && !kept_boundaries.is_empty() {
            let out = prefill_restored_with_plan(
                target,
                restore_outcome,
                model_prefix_key,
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
                boundaries.push(Boundary::new(
                    end_b.position,
                    out.cache.clone(),
                    end_b.kind,
                    end_b.protected,
                ));
            }
            MlxExecPolicy::new().async_eval([&out.logits])?;
            Ok(Qwen35PreVisionStage {
                cache: out.cache,
                cursor: pre_vision_len,
                hidden: out.hidden,
                mtp: out.mtp,
                block_draft: out.block_draft,
                boundaries,
            })
        } else {
            let (cache, mtp, block_draft) = match restore_outcome.restored {
                Some(r) => (r.cache, r.mtp, r.block_draft),
                None => (target.new_cache(), None, None),
            };
            Ok(Qwen35PreVisionStage {
                cache,
                cursor: reused,
                hidden: None,
                mtp,
                block_draft,
                boundaries: Vec::new(),
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_pre_vision_store<C: crate::decode::PrefixSnapshot>(
        &self,
        prefix_key: &[i32],
        finish_reason: FinishReason,
        prefix_route: bool,
        keep_prefix: bool,
        boundaries: Vec<Boundary<C>>,
        mtp_captured: &[MtpBoundary],
        draft_captured: &[BlockDraftPrefixSnapshot],
        promote_reused: Option<PlannedBoundary>,
        checkpoint_telemetry: &mut CheckpointTelemetry,
    ) {
        if keep_prefix && (!boundaries.is_empty() || finish_reason == FinishReason::Cancelled) {
            let active = self.prefix.borrow().active_adapter().map(str::to_owned);
            let store_out = self
                .prefix
                .borrow_mut()
                .store_boundary_snapshots_for_adapter_with_draft(
                    active.as_deref(),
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
                    .prefix
                    .borrow_mut()
                    .promote_protected_counting_evictions(
                        &prefix_key[..pb.position],
                        pb.kind,
                        &mut checkpoint_telemetry.evicted_entries,
                    );
            }
        }
    }

    /// Run a text prompt with the resident block draft (SW-7413) on a Gemma 4 `CausalLm` target:
    /// the target tapped at the draft's 0-based layers ([`TappedCausalLm`]), prefilled through the
    /// cross-turn prefix cache (co-caching the draft KV snapshot), the proposer warmed on the
    /// tapped prompt rows, and the report naming the draft.
    #[allow(clippy::too_many_arguments)]
    fn run_causal_block_draft(
        &self,
        model: &CausalLm,
        block: &ResidentBlockDraft,
        prompt_ids: &[i32],
        cache_prompt: &[i32],
        media: &[core_llm::glimmer::Media<'_>],
        include_draft: bool,
        prefix_route: bool,
        kept_boundaries: &[PlannedBoundary],
        promote_reused: Option<PlannedBoundary>,
        keep_prefix: bool,
        config: &GenerationConfig,
        width: usize,
        cancel: &crate::decode::CancelFlag,
        sink: &mut dyn FnMut(StreamEvent),
        options: EngineOptions<'_, '_>,
        prefix_hit: &mut usize,
        prefix_path: &mut &'static str,
        checkpoint_telemetry: &mut CheckpointTelemetry,
    ) -> crate::error::Result<SpeculativeRun> {
        let target = TappedCausalLm::for_draft(model, &block.model);
        let restore_outcome = if prefix_route {
            self.prefix
                .borrow_mut()
                .restore_with_diagnostic_with_draft::<ContiguousKvCache>(
                    cache_prompt,
                    false,
                    Some(block.model.identity()),
                )?
        } else {
            PrefixRestoreOutcome {
                restored: None,
                proposer_skipped_longer: false,
                restore_time: Duration::ZERO,
            }
        };
        let mut captured = Vec::new();
        let mut warmed = None;
        let prefill = if let Some(runtime) = &self.glimmer {
            let context = match restore_outcome.restored.as_ref() {
                Some(hit) => {
                    block
                        .model
                        .restore_context(hit.block_draft.as_ref().ok_or_else(|| {
                            crate::Error::Msg("missing Glimmer draft snapshot".into())
                        })?)?
                }
                None => block.model.new_context(0),
            };
            #[cfg(all(test, feature = "model-inference-proof"))]
            if let Some(hit) = &restore_outcome.restored {
                glimmer_draft_proof::restore(
                    hit.cache.offset(),
                    context.next_position(),
                    context.rows(),
                );
            }
            let mut tiles = glimmer::draft::Prefill {
                draft: &block.model,
                context,
                captured: Vec::new(),
                retain: include_draft && keep_prefix,
            };
            let out = crate::decode::prefix::prefill_restored_with_suffix(
                &target,
                restore_outcome,
                prompt_ids,
                kept_boundaries,
                cancel,
                |cache, left, end| {
                    tiles.segment(runtime, model, cache, prompt_ids, media, left..end)
                },
            )?;
            captured = tiles.captured;
            warmed = Some(tiles.context);
            out
        } else {
            prefill_restored_with_plan(
                &target,
                restore_outcome,
                prompt_ids,
                kept_boundaries,
                true,
                cancel,
            )?
        };
        let PrefixPrefill {
            mut cache,
            logits,
            hidden,
            fed_tokens,
            block_draft,
            boundaries,
            matched_kind,
            proposer_skipped_longer,
            restore_time,
            capture_time,
            ..
        } = prefill;
        checkpoint_telemetry.restore_time = restore_time;
        checkpoint_telemetry.capture_time = capture_time;
        checkpoint_telemetry.matched_kind = matched_kind.map(|k| k.label().to_string());
        if proposer_skipped_longer {
            checkpoint_telemetry
                .fallbacks
                .push(PREFIX_PROPOSER_INCOMPATIBLE.to_string());
        }
        *prefix_hit = prompt_ids.len() - fed_tokens;
        if *prefix_hit > 0 {
            *prefix_path = "hit";
        }
        let resumed_draft = match warmed {
            Some(ctx) => Some(ctx),
            None => block_draft
                .as_ref()
                .map(|snap| block.model.restore_context(snap))
                .transpose()?,
        };
        let capture_lens: Vec<usize> = kept_boundaries.iter().map(|b| b.position).collect();
        let mut proposer = BlockDraftProposer::new(&block.model)
            .with_shadow_head(block.shadow_head.as_ref())
            .resume_from(resumed_draft)
            .capture_at_many(&capture_lens);
        let mut run = generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden,
                history: prompt_ids,
                position_delta: 0,
            },
            config,
            width,
            cancel,
            sink,
            options,
        )?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(ctx) = proposer.context() {
            glimmer_draft_proof::committed(
                cache.offset(),
                ctx.next_position(),
                ctx.rows(),
                proposer.draft_forwards,
            );
        }
        if keep_prefix {
            let mut captured_draft = captured;
            if self.glimmer.is_none() {
                captured_draft.extend(proposer.take_captured_all());
                if let Ok(Some(cur)) = proposer.snapshot_current() {
                    if !captured_draft
                        .iter()
                        .any(|s| s.next_position() == cur.next_position())
                    {
                        captured_draft.push(cur);
                    }
                }
            }
            let active = self.prefix.borrow().active_adapter().map(str::to_owned);
            let store_out = self
                .prefix
                .borrow_mut()
                .store_run_with_checkpoints_for_adapter_with_draft(
                    active.as_deref(),
                    cache_prompt,
                    &run,
                    cache,
                    kept_boundaries,
                    boundaries,
                    &[],
                    &captured_draft,
                    promote_reused,
                )?;
            checkpoint_telemetry.record_store(store_out);
        } else if let Some(pb) = promote_reused {
            if run.output.finish_reason != crate::decode::FinishReason::Cancelled
                && pb.position <= prompt_ids.len()
            {
                let _ = self
                    .prefix
                    .borrow_mut()
                    .promote_protected_counting_evictions(
                        &cache_prompt[..pb.position],
                        pb.kind,
                        &mut checkpoint_telemetry.evicted_entries,
                    );
            }
        }
        run.report.draft = Some(block.report.clone());
        Ok(run)
    }

    /// Run a text prompt with the resident block draft (SW-F360) on the Qwen35 target: the
    /// target tapped at the draft's layers ([`TappedQwen35`]), prefilled through the cross-turn
    /// prefix cache like any hybrid request (co-caching the 5-layer draft KV snapshot), the
    /// proposer warmed on the tapped prompt rows, and the report naming the draft (E8).
    #[allow(clippy::too_many_arguments)]
    fn run_block_draft(
        &self,
        model: &Qwen35Model,
        block: &ResidentBlockDraft,
        prompt_ids: &[i32],
        prefix_route: bool,
        kept_boundaries: &[PlannedBoundary],
        promote_reused: Option<PlannedBoundary>,
        keep_prefix: bool,
        config: &GenerationConfig,
        width: usize,
        cancel: &crate::decode::CancelFlag,
        sink: &mut dyn FnMut(StreamEvent),
        options: EngineOptions<'_, '_>,
        prefix_hit: &mut usize,
        prefix_path: &mut &'static str,
        checkpoint_telemetry: &mut CheckpointTelemetry,
    ) -> crate::error::Result<SpeculativeRun> {
        let target = TappedQwen35::for_draft(model, &block.model);
        let restore_outcome = if prefix_route {
            self.prefix
                .borrow_mut()
                .restore_with_diagnostic_with_draft::<Qwen35Cache>(
                    prompt_ids,
                    false,
                    Some(block.model.identity()),
                )?
        } else {
            PrefixRestoreOutcome {
                restored: None,
                proposer_skipped_longer: false,
                restore_time: Duration::ZERO,
            }
        };
        let PrefixPrefill {
            mut cache,
            logits,
            hidden,
            fed_tokens,
            block_draft,
            boundaries,
            matched_kind,
            proposer_skipped_longer,
            restore_time,
            capture_time,
            ..
        } = prefill_restored_with_plan(
            &target,
            restore_outcome,
            prompt_ids,
            kept_boundaries,
            true,
            cancel,
        )?;
        checkpoint_telemetry.restore_time = restore_time;
        checkpoint_telemetry.capture_time = capture_time;
        checkpoint_telemetry.matched_kind = matched_kind.map(|k| k.label().to_string());
        if proposer_skipped_longer {
            checkpoint_telemetry
                .fallbacks
                .push(PREFIX_PROPOSER_INCOMPATIBLE.to_string());
        }
        *prefix_hit = prompt_ids.len() - fed_tokens;
        if *prefix_hit > 0 {
            *prefix_path = "hit";
        }
        let resumed_draft = block_draft
            .as_ref()
            .map(|snap| block.model.restore_context(snap))
            .transpose()?;
        let capture_lens: Vec<usize> = boundaries.iter().map(Boundary::len).collect();
        let mut proposer = BlockDraftProposer::new(&block.model)
            .with_shadow_head(block.shadow_head.as_ref())
            .resume_from(resumed_draft)
            .capture_at_many(&capture_lens);
        let mut run = generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden,
                history: prompt_ids,
                position_delta: 0,
            },
            config,
            width,
            cancel,
            sink,
            options,
        )?;
        if keep_prefix {
            let captured_draft = proposer.take_captured_all();
            let active = self.prefix.borrow().active_adapter().map(str::to_owned);
            let store_out = self
                .prefix
                .borrow_mut()
                .store_run_with_checkpoints_for_adapter_with_draft(
                    active.as_deref(),
                    prompt_ids,
                    &run,
                    cache,
                    kept_boundaries,
                    boundaries,
                    &[],
                    &captured_draft,
                    promote_reused,
                )?;
            checkpoint_telemetry.record_store(store_out);
        } else if let Some(pb) = promote_reused {
            if run.output.finish_reason != crate::decode::FinishReason::Cancelled
                && pb.position <= prompt_ids.len()
            {
                let _ = self
                    .prefix
                    .borrow_mut()
                    .promote_protected_counting_evictions(
                        &prompt_ids[..pb.position],
                        pb.kind,
                        &mut checkpoint_telemetry.evicted_entries,
                    );
            }
        }
        run.report.draft = Some(block.report.clone());
        Ok(run)
    }

    /// Run a Qwen-VL image or video prompt with the resident block draft (SW-7195 / SW-7357):
    /// optional pure-text pre-vision Stage 1 prefix cache lookup/store up to `pre_vision_len`
    /// followed by M-RoPE + DeepStack suffix prefill and speculative decode.
    #[allow(clippy::too_many_arguments)]
    fn run_block_draft_multimodal(
        &self,
        model: &Qwen35Model,
        block: &ResidentBlockDraft,
        mm: &MultimodalPrefill,
        prompt: &Qwen35MtpMultimodalPrompt<'_>,
        pre_vision_len: usize,
        prefix_route: bool,
        kept_boundaries: &[PlannedBoundary],
        promote_reused: Option<PlannedBoundary>,
        keep_prefix: bool,
        config: &GenerationConfig,
        width: usize,
        cancel: &crate::decode::CancelFlag,
        sink: &mut dyn FnMut(StreamEvent),
        options: EngineOptions<'_, '_>,
        prefix_hit: &mut usize,
        prefix_path: &mut &'static str,
        checkpoint_telemetry: &mut CheckpointTelemetry,
    ) -> crate::error::Result<SpeculativeRun> {
        let target = TappedQwen35::for_draft(model, &block.model);
        let prefix_key = &prompt.input_ids[..pre_vision_len];
        let lookup_key = if pre_vision_len > 0 {
            &prompt.input_ids[..=pre_vision_len]
        } else {
            &prompt.input_ids[..0]
        };
        let Qwen35PreVisionStage {
            mut cache,
            cursor,
            hidden: stage1_hidden,
            mtp: _restored_mtp,
            block_draft: restored_draft_snap,
            boundaries: stage1_boundaries,
        } = self.prepare_qwen35_pre_vision_stage(
            &target,
            prefix_key,
            lookup_key,
            true,
            Some(block.model.identity()),
            prefix_route,
            keep_prefix,
            kept_boundaries,
            cancel,
            prefix_hit,
            prefix_path,
            checkpoint_telemetry,
        )?;
        let mut resumed_draft = restored_draft_snap
            .as_ref()
            .map(|snap| block.model.restore_context(snap))
            .transpose()?;
        let mut stage1_draft_captured = Vec::new();
        if let Some(s1_hidden) = stage1_hidden.as_ref() {
            let inner_lens: Vec<usize> = stage1_boundaries
                .iter()
                .map(Boundary::len)
                .filter(|&l| l < pre_vision_len)
                .collect();
            let (live_ctx, captured) = BlockDraftProposer::new(&block.model)
                .with_shadow_head(block.shadow_head.as_ref())
                .resume_from(resumed_draft.take())
                .capture_at_many(&inner_lens)
                .warm_prefix_and_capture_end(&target, prefix_key, s1_hidden)?;
            resumed_draft = Some(live_ctx);
            stage1_draft_captured = captured;
        }
        if cancel.is_cancelled() {
            return Err(crate::error::Error::Canceled);
        }
        let (suffix_embeds, suffix_pos, suffix_mask) = slice_multimodal_suffix(mm, cursor)?;
        let (hidden, logits) = model.prefill_tapped_from_embeds_with_deepstack(
            &prompt.input_ids[cursor..],
            &suffix_embeds,
            suffix_pos,
            &mut cache,
            suffix_mask,
            prompt.deepstack,
            &target.layers,
            target.keep,
        )?;
        let mut proposer = BlockDraftProposer::new(&block.model)
            .with_shadow_head(block.shadow_head.as_ref())
            .resume_from(resumed_draft);
        let mut run = generate_speculative(
            &target,
            &mut proposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: Some(hidden),
                history: prompt.input_ids,
                position_delta: prompt.continuation_delta,
            },
            config,
            width,
            cancel,
            sink,
            options,
        )?;
        self.finalize_pre_vision_store(
            prefix_key,
            run.output.finish_reason,
            prefix_route,
            keep_prefix && !stage1_boundaries.is_empty(),
            stage1_boundaries,
            &[],
            &stage1_draft_captured,
            promote_reused,
            checkpoint_telemetry,
        );
        run.report.draft = Some(block.report.clone());
        Ok(run)
    }
}

/// Widest per-layer `(kv_heads, head_dim)` upper bound for `CausalLm` KV snapshot pricing,
/// matching `candle-llm`'s `KvLayout::widest_layer`: handles DeepSeek-V2 MLA and per-layer
/// Gemma 4 geometry while skipping Gemma 4 KV-shared tail layers.
pub(crate) fn causal_widest_kv_layer(c: &ModelConfig) -> (u64, u64) {
    if let Some(mla) = c.mla.filter(|_| c.is_mla()) {
        return (
            c.num_heads.max(0) as u64,
            mla.q_head_dim().max(mla.v_head_dim).max(0) as u64,
        );
    }
    (0..c.num_layers)
        .filter(|&i| !c.gemma4.as_deref().is_some_and(|g| g.is_kv_shared(i)))
        .map(|i| {
            let la = c.layer_attention(i);
            (la.num_kv_heads.max(0) as u64, la.head_dim.max(0) as u64)
        })
        .fold((0u64, 0u64), |widest, layer| {
            if layer.0.saturating_mul(layer.1) > widest.0.saturating_mul(widest.1) {
                layer
            } else {
                widest
            }
        })
}

/// The resident quantization of a decoder whose projections are `quantized` with affine bit
/// width `bits` (`None` when no affine spec describes them).
fn resident_quantization(quantized: bool, bits: Option<i32>) -> core_llm::ResidentQuantization {
    match (quantized, bits.and_then(|b| u32::try_from(b).ok())) {
        (false, _) => core_llm::ResidentQuantization::Dense,
        (true, Some(bits)) => core_llm::ResidentQuantization::Bits(bits),
        (true, None) => core_llm::ResidentQuantization::Unknown,
    }
}

/// How deep `auto` may draft on a target with a raised verify bound ([`raise_verify_bound`]). A block
/// draft starts at its recommended depth and never goes past it, except beside a `dense` target,
/// where it may grow through the whole range. Other proposers stay within `measured`. Deeper blocks
/// are priced and run only for a request that names its depth.
fn hold_auto_depth(plan: &mut core_llm::AutoSpeculativePlan, measured: u32, dense: bool) {
    for c in &mut plan.candidates {
        let most = match c.proposer {
            ProposerKind::None => continue,
            ProposerKind::BlockDraft if dense => continue,
            ProposerKind::BlockDraft => c.recommended_depth,
            _ => measured,
        };
        c.max_depth = c.max_depth.min(most);
        c.recommended_depth = c.recommended_depth.min(c.max_depth);
    }
}

/// Build the decoder over the opened `weights`, which are read later.
fn causal_decoder(
    weights: &Weights,
    stream: Option<crate::residency::StreamedWeightsSource>,
    cfg: ModelConfig,
    quant: Option<QuantSpec>,
) -> CoreResult<CausalLm> {
    match stream {
        Some(source) => CausalLm::build_sequential_lazy(weights, source, "", cfg, quant, 1),
        None => CausalLm::build_lazy(weights, "", cfg, quant),
    }
    .map_err(to_core)
}

/// Raise the verify bound of a target that computes each verified row by itself
/// ([`CausalLm::decodes_by_row`]). The width of MLX's vector attention kernel
/// ([`speculative_max_depth`]) does not bind it, so every proposer may verify as many drafts as a
/// dense target. The recommended depth stays: a slower depth is the caller's choice.
fn raise_verify_bound(capabilities: &mut TextLlmCapabilities, by_row: bool) {
    if !by_row {
        return;
    }
    for c in &mut capabilities.speculative {
        if c.proposer == SpeculativeProposer::PromptLookup {
            c.max_depth = c
                .max_depth
                .max(core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH);
        }
    }
}

/// The fallback a `block_draft` plan names on a provider with no resident block draft.
const BLOCK_DRAFT_NOT_LOADED: &str = "speculative: `block_draft` has no block draft loaded \
     beside this target; decoded without a proposer";

/// The descriptor for the `mlx-llama` provider (constructible without loading weights; used for
/// explicit catalog composition and inspection).
pub fn provider_descriptor() -> TextLlmDescriptor {
    TextLlmDescriptor {
        id: PROVIDER_ID.to_string(),
        family: "llama".to_string(),
        backend: "mlx".to_string(),
        capabilities: TextLlmCapabilities {
            max_context_tokens: 0,
            max_new_tokens: 0,
            supports_system_prompt: true,
            // Text-only today; the VLM path (sc-7157) flips this on for a vision provider.
            supports_vision: false,
            // Weightless default: conservative. The load path flips this on for a Qwen3-VL checkpoint
            // whose config carries a `video_token_id` (sc-8081).
            supports_video: false,
            // Weightless default: conservative. The load path flips this on for a Gemma 4 checkpoint
            // that actually ships an audio projector (sc-18772).
            supports_audio: false,
            // Weightless default: conservative. The load path (descriptor_for + load) flips this on
            // when the loaded model's own chat template gates an `enable_thinking` kwarg (sc-7585).
            supports_thinking: false,
            supports_reasoning_effort: false,
            reasoning_efforts: Vec::new(),
            model_sampling_defaults: None,
            supports_preserve_thinking: false,
            // Weightless default: conservative. The load path flips this on when the loaded model's
            // chat template renders tool calls (sc-7636).
            supports_tools: false,
            mtp: None,
            // Every decoder this provider loads runs the speculative engine (sc-24434), so prompt
            // lookup needs nothing from the checkpoint. A Qwen3.8 MTP head is advertised on the
            // legacy `mtp` field by the load path.
            speculative: vec![prompt_lookup_capabilities(SPECULATIVE_MAX_DEPTH)],
            // JSON-constrained decoding (sc-7166).
            supported_constraints: vec![ConstraintKind::Json, ConstraintKind::JsonSchema],
            tree_verify: None,
            prefix_checkpoints: Some(PrefixCheckpointCapabilities {
                max_checkpoints_per_request: MAX_CHECKPOINTS_PER_REQUEST as u32,
                supports_document_span: true,
                supports_hybrid_boundaries: true,
            }),
            supports_lora_adapter: true,
            supports_developer: false,
            supports_commentary: false,
            always_on_reasoning: false,
            image_soft_token_budgets: Vec::new(),
        },
    }
}

/// Populate or clear `image_soft_token_budgets` to agree with `d.capabilities.supports_vision`.
fn sync_gemma4_vision_budgets(d: &mut TextLlmDescriptor, cfg: &ModelConfig) {
    d.capabilities.image_soft_token_budgets = if d.capabilities.supports_vision {
        cfg.gemma4_vision()
            .map(|v| v.supported_budgets())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
}

/// A descriptor reflecting a *loaded* model: family from the dispatched architecture and the context
/// length from `config.json`. (Quantization state is reported via [`LlamaProvider::is_quantized`].)
fn descriptor_for(cfg: &ModelConfig) -> TextLlmDescriptor {
    let mut d = provider_descriptor();
    d.family = cfg.architecture.family().to_string();
    if cfg.architecture == Architecture::Glimmer {
        d.capabilities = TextLlmCapabilities {
            prefix_checkpoints: d.capabilities.prefix_checkpoints,
            ..core_llm::glimmer::capabilities()
        };
    }
    d.capabilities.supports_lora_adapter = false;
    d.capabilities.max_context_tokens = cfg.max_position_embeddings.max(0) as usize;
    sync_gemma4_vision_budgets(&mut d, cfg);
    d.capabilities.speculative = vec![prompt_lookup_capabilities(speculative_max_depth(
        causal_attention_geometries(cfg),
    ))];
    d.capabilities.tree_verify =
        tree_verify_capabilities(cfg.gemma4.is_none() && cfg.architecture != Architecture::Glimmer);
    d
}

/// The loaded-model descriptor for the hybrid Qwen3.6 (`qwen3_5`) decoder (parsed via
/// [`Qwen35Config`], which `ModelConfig` does not represent).
fn descriptor_for_qwen35(cfg: &Qwen35Config) -> TextLlmDescriptor {
    let mut d = provider_descriptor();
    d.family = if cfg.sensenova_loop.is_some() {
        "sensenova_loop"
    } else {
        Architecture::Qwen35.family()
    }
    .to_string();
    d.capabilities.supports_lora_adapter =
        cfg.sensenova_loop.is_none() && (cfg.moe.is_none() || cfg.qwen4.is_some());
    d.capabilities.max_context_tokens = cfg.max_position_embeddings.max(0) as usize;
    // Both proposers at the full-attention layers' backend-true depth (sc-24438); a configured
    // head — dense or sparse-MoE predictor layer — on both the legacy and the per-proposer field.
    if cfg.sensenova_loop.is_some() {
        d.capabilities.speculative.clear();
        return d;
    }
    let max_depth = speculative_max_depth([qwen35_attention_geometry(cfg)]);
    d.capabilities.speculative = vec![prompt_lookup_capabilities(max_depth)];
    d.capabilities.tree_verify = tree_verify_capabilities(cfg.qwen4.is_none());
    if cfg.mtp_num_hidden_layers > 0 {
        d.capabilities
            .advertise_mtp(max_depth, recommended_depths().mtp);
    }
    d
}

#[cfg(test)]
thread_local! {
    /// A test's operational load budget on this thread ([`with_load_budget`]); the process-wide
    /// [`core_llm::AVAILABLE_MEMORY_OVERRIDE`] would leak into every concurrently loading test.
    static LOAD_BUDGET: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with load admission capped at `budget` bytes on this thread.
#[cfg(test)]
pub(crate) fn with_load_budget<R>(budget: u64, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOAD_BUDGET.with(|b| b.set(self.0));
        }
    }
    let _restore = Restore(LOAD_BUDGET.with(|b| b.replace(Some(budget))));
    f()
}

/// The operational budget load admission caps measured availability with
/// ([`core_llm::operational_memory_override`]).
pub(crate) fn load_memory_budget() -> CoreResult<Option<u64>> {
    #[cfg(test)]
    if let Some(budget) = LOAD_BUDGET.with(std::cell::Cell::get) {
        return Ok(Some(budget));
    }
    core_llm::operational_memory_override()
}

/// Admit a companion MTP head's resident bytes on top of what the load already admitted (the
/// target and any admitted draft, E7), returning the head and its bytes. `Err` is the named load
/// fallback (E2): the head is unreadable, or those bytes plus the head's exceed the budget.
fn admit_companion_head(
    head: &Path,
    target_bytes: u64,
    available: u64,
) -> Result<(&Path, u64), String> {
    // The shared rule Candle admits by, in MLX's one allocation domain (E8).
    core_llm::admit_companion_head(
        head,
        crate::load_memory::companion_head_bytes(head),
        [("unified memory", target_bytes, available)],
    )
}

/// Read and parse `config.json` from a snapshot directory into a JSON value (used to dispatch the
/// architecture before constructing the architecture-specific config).
fn read_config_value(dir: &Path) -> CoreResult<serde_json::Value> {
    let text = crate::__model_input_reader!(
        std::fs::read_to_string(dir.join("config.json")),
        "crates/llm/mlx-llm/src/provider.rs::read_config_value::std::fs::read_to_string@232605",
        ArtifactInput,
        dir.join("config.json"),
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )
    .map_err(|e| CoreError::Load(format!("read {}: {e}", dir.join("config.json").display())))?;
    serde_json::from_str(&text)
        .map_err(|e| CoreError::Load(format!("parse {}: {e}", dir.join("config.json").display())))
}

/// Read `eos_token_id` (int or array) from `config.json`; falls back to the Llama-3 stop ids.
pub fn eos_token_ids(dir: &Path) -> Vec<i32> {
    let fallback = vec![128001, 128008, 128009]; // <|end_of_text|>, <|eom_id|>, <|eot_id|>

    // Prefer `generation_config.json` — HF's canonical "how to generate" source, where models put
    // the *generation* EOS set (Qwen3.6's `<|im_end|>` turn-end lives only here, not in config.json).
    if let Some(ids) = read_json(dir, "generation_config.json")
        .as_ref()
        .and_then(|v| parse_token_ids(v.get("eos_token_id")))
    {
        return ids;
    }
    // Otherwise fall back to `config.json` — top-level, then the VLM-nested `text_config`.
    if let Some(v) = read_json(dir, "config.json") {
        if let Some(ids) = parse_token_ids(v.get("eos_token_id"))
            .or_else(|| parse_token_ids(v.get("text_config").and_then(|t| t.get("eos_token_id"))))
        {
            return ids;
        }
    }
    fallback
}

/// Whether a rendered prompt ends with an **unclosed** `<think>` block — i.e. the chat template
/// opened reasoning in the prompt (Qwen3.6's thinking/auto generation prompt) so the model generates
/// inside it. True iff the last `<think>` occurs after the last `</think>` (or there is no close).
#[cfg(test)]
fn prompt_opens_thinking(prompt: &str) -> bool {
    core_llm::prompt_opens_thinking_str(prompt, "<think>", "</think>")
}

/// Read and parse a JSON file from a snapshot dir, or `None` if missing/invalid.
pub(crate) fn read_json(dir: &Path, name: &str) -> Option<serde_json::Value> {
    let text = crate::__model_input_reader!(
        std::fs::read_to_string(dir.join(name)),
        "crates/llm/mlx-llm/src/provider.rs::read_json::std::fs::read_to_string@234545",
        ArtifactInput,
        dir.join(name),
        |__model_input_path| std::fs::read_to_string(__model_input_path)
    )
    .ok()?;
    serde_json::from_str(&text).ok()
}

/// Parse an `eos_token_id`-style field — a single int or an array of ints — into a non-empty id list.
fn parse_token_ids(v: Option<&serde_json::Value>) -> Option<Vec<i32>> {
    let ids = match v? {
        serde_json::Value::Number(n) => vec![n.as_i64()? as i32],
        serde_json::Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_i64().map(|x| x as i32))
            .collect(),
        _ => return None,
    };
    (!ids.is_empty()).then_some(ids)
}

#[derive(Clone, Copy)]
enum MlxWorkspaceContract<'a> {
    Eager,
    Chunked,
    Gemma4(&'a ModelConfig),
    Qwen35 {
        config: &'a Qwen35Config,
        prism: bool,
    },
    Qwen4(&'a Qwen35Config, u64),
}

/// MLX permits ten completed command buffers to remain in flight and can be building the next
/// buffer before applying backpressure. Price that current buffer plus the in-flight set.
pub(crate) const MLX_EVAL_BUFFER_WINDOW: u64 = 11;
/// The largest command buffer MLX 0.32 encodes before committing it, in bytes of its ops'
/// inputs and outputs (`max_mb_per_buffer`: 40 MB on base / Pro / phone GPUs, 50 MB on Max and
/// Ultra; `MLX_MAX_MB_PER_BUFFER` is never set by this runtime). A buffer may exceed it by the one
/// op that crosses it.
const MLX_MAX_BUFFER_BYTES: u64 = 50 * 1024 * 1024;

/// The most ops MLX 0.32 encodes into one command buffer before committing it
/// (`max_ops_per_buffer`: 20–50 by GPU family; `MLX_MAX_OPS_PER_BUFFER` is never set here).
const MLX_MAX_OPS_PER_BUFFER: u64 = 50;

/// What a forward's promoted weight copies can hold at once when the decoder's activations are
/// `f32` against BF16 weights (a Gemma GeGLU whose role the activation-dtype policy keeps on
/// `f32`, [`CausalLm::activations_promote`]; sc-24446).
///
/// Each dense matmul materializes an `f32` copy of its weight (a quantized matmul, of its scales
/// and biases), held until the command buffer that consumes it completes. The LM head's copy —
/// the vocabulary-wide one, 2.4 GB on Gemma 2 and 4.0 GB on the 262K-token Gemma 4 — is priced
/// whole; the decoder's copies are bounded by MLX's evaluation window: at most
/// [`MLX_EVAL_BUFFER_WINDOW`] command buffers are alive (ten committed plus the one encoding),
/// each holding at most [`MLX_MAX_BUFFER_BYTES`] plus the one op that crosses it — at most the
/// largest promoted projection, `largest_elements`.
fn promoted_weight_bytes(head_elements: u64, largest_elements: u64) -> Option<u64> {
    const F32: u64 = 4;
    let per_buffer = largest_elements
        .checked_mul(F32)?
        .checked_add(MLX_MAX_BUFFER_BYTES)?;
    head_elements
        .checked_mul(F32)?
        .checked_add(per_buffer.checked_mul(MLX_EVAL_BUFFER_WINDOW)?)
}

/// Apple-Silicon Metal allocations are rounded to 16-KiB VM pages. Gated DeltaNet retains one
/// independently allocated output row per prompt token until its final concatenate.
const MLX_ALLOCATION_PAGE_BYTES: u64 = 16 * 1024;
/// The recurrence creates five one-element index buffers per step and evaluates every 256 steps.
///
/// These `QWEN35_RECURRENCE_*` terms price the op-by-op recurrence the frozen allocator peaks were
/// measured on. Since sc-24443 the GPU runs the fused Metal kernel instead. Its prompt-sized
/// buffers are its f32 `y` output and the row-contiguous copies MLX makes of non-contiguous `q`,
/// `k` and `v` inputs — `2·Hk·Dk + 2·Hv·Dv` elements per token, never more than the
/// `2·Hv·Dk + 2·Hv·Dv` priced here (`Hv ≥ Hk`). Past `KERNEL_MAX_STEPS` tokens the per-dispatch
/// input gathers replace those copies and the final concatenate of the per-dispatch outputs adds
/// one more `Hv·Dv`, still within the priced width while `Hv·Dv ≤ 2·(Hv − Hk)·Dk` (Qwen3.6-27B:
/// `Hv = 3·Hk`, `Dk = Dv`). Its recurrent state is fixed-size, covered by the 256 × 5 state-array
/// term, and it allocates neither the per-step index buffers nor the page-padded per-token `y`
/// rows priced below. On the GPU these terms are therefore a conservative upper bound for those
/// geometries (the op path remains the CPU-stream route for short runs).
const QWEN35_RECURRENCE_EVAL_CHUNK: u64 = 256;
const QWEN35_RECURRENCE_INDEX_BUFFERS: u64 = 5;
/// Each lazy recurrence step creates five state-shaped arrays: the decayed state, the state-key
/// product, the delta outer product, the updated state, and the updated-state/query product. None
/// can be released before that chunk's explicit evaluation.
const QWEN35_RECURRENCE_STATE_ARRAYS_PER_STEP: u64 = 5;

fn checked_sum(values: impl IntoIterator<Item = u64>) -> Option<u64> {
    values
        .into_iter()
        .try_fold(0u64, |sum, value| sum.checked_add(value))
}

fn checked_product(values: impl IntoIterator<Item = u64>) -> Option<u64> {
    values
        .into_iter()
        .try_fold(1u64, |product, value| product.checked_mul(value))
}

fn round_up(value: u64, alignment: u64) -> Option<u64> {
    value
        .checked_add(alignment.checked_sub(1)?)?
        .checked_div(alignment)?
        .checked_mul(alignment)
}

/// What a Qwen4 request holds, before the K/V a cache keeps beyond the positions it holds and the
/// driver's wake. Only the K/V, the index keys' scores and the prompt's own input rows grow with the
/// context: a prompt runs in pieces of [`qwen4::PREFILL_TOKENS`], and past the index's budget a query
/// gathers as many keys at any length.
///
/// [`qwen4::PREFILL_TOKENS`]: crate::models::qwen35::qwen4::PREFILL_TOKENS
fn estimate_qwen4_decoder_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    config: &Qwen35Config,
) -> Option<u64> {
    use crate::models::qwen35::qwen4::{prefill_tokens, SPARSE_EVAL_QUERIES, SPARSE_TILE};
    const F32: u64 = 4;
    let nonnegative = |value: i32| u64::try_from(value).ok();
    let (qwen4, moe) = (config.qwen4.as_ref()?, config.moe.as_ref()?);
    let index = qwen4.sparse_attention;
    let (group, budget) = (index.group_size as u64, index.budget_groups() as u64);
    let element = geometry.element_bytes;
    let hidden = geometry.hidden_size;
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let total = prompt.checked_add(u64::from(max_new_tokens))?;
    let piece = prompt.min(nonnegative(prefill_tokens())?);

    // The prompt's input rows, as embedded and with the images in place, and its rotary tables.
    let rotary = nonnegative(config.rotary_dim())?;
    let inputs = prompt.checked_mul(checked_sum([2 * hidden * element, 2 * rotary * F32])?)?;

    // Ordinary causal attention as far as the budget covers every complete group.
    let dense = prefill_attention_tile_bytes(
        total.min((budget + 1) * group),
        geometry.query_heads,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.score_element_bytes,
    )?;
    // Past that, each query of the tiles one evaluation computes holds its own selected keys and
    // values, and one score per group in the tensors of `SparseIndex::select`: two per index head,
    // then the sum, the comparison and its result, the negation and the two sorted orders.
    let gathered = checked_product([
        (budget + 1) * group,
        geometry.kv_heads,
        geometry.head_dim,
        element,
    ])?;
    let groups = total / group;
    let sparse = if groups > budget {
        let scores = checked_product([groups, 2 * index.heads as u64 + 6, F32])?;
        piece
            .min(SPARSE_EVAL_QUERIES as u64)
            .checked_mul(checked_sum([gathered, gathered, scores])?)?
            .checked_add(checked_product([groups, index.head_dim as u64, F32])?)?
    } else {
        0
    };

    // One linear layer of the piece, and the rows of its tokens' experts: what each reads, its gate
    // and up halves with their product, and what it returns.
    let mixer = checked_product([piece, qwen35_linear_mixer_elements(config)?, F32])?;
    let routed = piece.checked_mul(moe.experts_per_tok as u64)?;
    let per_expert = checked_sum([2 * hidden, 3 * nonnegative(moe.moe_intermediate_size)?])?;
    let experts = checked_product([routed, per_expert, element])?;

    // MLX keeps an op's inputs until the command buffer that ran it completes, and runs ahead by a
    // window of them, each at most the buffer limit and the one op that crosses it.
    let largest = [
        checked_product([piece, qwen4.residual_streams.count as u64, hidden, F32])?,
        checked_product([routed, hidden, element])?,
        checked_product([SPARSE_TILE as u64, gathered])?,
        checked_product([SPARSE_TILE as u64, index.heads as u64, groups, F32])?,
    ]
    .into_iter()
    .max()?;
    let window = MLX_EVAL_BUFFER_WINDOW.checked_mul(checked_sum([
        MLX_MAX_BUFFER_BYTES,
        largest,
        MLX_MAX_OPS_PER_BUFFER * MLX_ALLOCATION_PAGE_BYTES,
    ])?)?;

    // The MTP head is one attention layer, whose K/V grows beside its predecessor.
    let shape = geometry.kv_shape();
    let kv = shape.dense_bytes(total)?;
    let width = u64::from(mtp_width);
    let mtp = if width > 0 {
        (kv / shape.layers.max(1))
            .checked_mul(2)?
            .checked_add(checked_product([
                width,
                checked_sum([hidden, geometry.vocab_size])?,
                element,
            ])?)?
    } else {
        0
    };
    // The pictures are encoded, and their workspace is given back, before the prompt runs
    // ([`LlamaProvider::prepare_multimodal`]). The prompt has the rows they became.
    let pictures = match vision_workspace_bytes {
        0 => 0,
        _ => checked_product([prompt, hidden, F32])?,
    };
    let answering = checked_sum([
        kv,
        geometry.recurrent_bytes,
        inputs,
        core_llm::tiled_prefill_activation_bytes(piece, geometry)?,
        dense,
        sparse,
        mixer,
        experts,
        window,
        mtp,
        pictures,
    ])?;
    Some(answering.max(vision_workspace_bytes))
}

/// Elements a token of a Gated DeltaNet layer holds at once on MLX.
fn qwen35_linear_mixer_elements(config: &Qwen35Config) -> Option<u64> {
    let nonnegative = |value: i32| u64::try_from(value).ok();
    let key_heads = nonnegative(config.linear_num_key_heads)?;
    let value_heads = nonnegative(config.linear_num_value_heads)?;
    let key_head_dim = nonnegative(config.linear_key_head_dim)?;
    let conv_kernel = nonnegative(config.linear_conv_kernel_dim)?;
    let key_width = key_heads.checked_mul(key_head_dim)?;
    let value_width = value_heads.checked_mul(nonnegative(config.linear_value_head_dim)?)?;
    let conv_width = key_width.checked_mul(2)?.checked_add(value_width)?;
    checked_sum([
        // The ops recurrence expands Q/K from key heads to value heads, casts Q/K/V to F32, and
        // keeps every F32 Y row until concatenate. Count two Q/K tensors plus V and Y.
        value_heads.checked_mul(key_head_dim)?.checked_mul(2)?,
        value_width.checked_mul(2)?,
        // Bound the lazy linear-mixer graph through the four-term depthwise convolution, normalized
        // Q/K, gates, and projection outputs. `(2*K + 3)` covers K products, K-1 additions, the
        // concatenated input, convolution output, and activation output.
        conv_width.checked_mul(conv_kernel.checked_mul(2)?.checked_add(3)?)?,
        value_width,
        key_width.checked_mul(2)?,
        value_heads.checked_mul(2)?,
    ])
}

/// Extra complete-decoder workspace above the generic chunked-attention estimate for dense
/// Qwen3.5. Every term corresponds to a prompt-sized tensor retained by the Rust graph or by the
/// pinned MLX evaluator; all tensor elements are charged at four bytes even when the runtime value
/// is BF16.
fn estimate_qwen35_workspace_extra_bytes(
    prompt_tokens: usize,
    config: &Qwen35Config,
    prism: bool,
) -> Option<u64> {
    let raw_prompt = u64::try_from(prompt_tokens).ok()?;
    let prompt = crate::models::qwen35::qwen4::small_prefill_tokens()
        .map_or(raw_prompt, |chunk| raw_prompt.min(chunk as u64));
    let nonnegative = |value: i32| u64::try_from(value).ok();
    let hidden = nonnegative(config.hidden_size)?;
    let intermediate = nonnegative(config.intermediate_size)?;
    let query_heads = nonnegative(config.num_heads)?;
    let head_dim = nonnegative(config.head_dim)?;
    let key_heads = nonnegative(config.linear_num_key_heads)?;
    let value_heads = nonnegative(config.linear_num_value_heads)?;
    let key_head_dim = nonnegative(config.linear_key_head_dim)?;
    let value_head_dim = nonnegative(config.linear_value_head_dim)?;
    let key_width = key_heads.checked_mul(key_head_dim)?;
    let value_width = value_heads.checked_mul(value_head_dim)?;
    let conv_width = key_width.checked_mul(2)?.checked_add(value_width)?;
    let attention_width = query_heads.checked_mul(head_dim)?;

    // PrismLinear rotates each projection input independently. The full-attention block has the
    // wider simultaneous input-width sum; the linear block uses two mixer input rotations plus its
    // output rotation. Four buffers per input width covers the unfused cast -> sign multiply ->
    // Hadamard -> cast chain (F32 intermediates plus the BF16 result, no donation) — the path a
    // block the fused kernel does not cover still takes. The fused kernel (sc-24444) writes only
    // the output buffer, so this stays an upper bound on the Bonsai path.
    let packed_rotation_elements = if prism {
        let linear_widths = checked_sum([hidden.checked_mul(4)?, value_width, intermediate])?;
        let attention_widths =
            checked_sum([hidden.checked_mul(5)?, attention_width, intermediate])?;
        linear_widths.max(attention_widths).checked_mul(4)?
    } else {
        0
    };

    // Completed Metal command buffers retain primitive inputs until their callbacks run. Bound one
    // largest prompt-sized output for each possible in-flight/current buffer.
    let largest_output = [
        hidden,
        intermediate,
        conv_width,
        attention_width.checked_mul(2)?,
        value_width,
    ]
    .into_iter()
    .max()?;
    let evaluator_elements = largest_output.checked_mul(MLX_EVAL_BUFFER_WINDOW)?;

    let per_token_elements = checked_sum([
        packed_rotation_elements,
        qwen35_linear_mixer_elements(config)?,
        evaluator_elements,
    ])?;
    let prompt_workspace = checked_product([prompt, per_token_elements, 4])?;
    // The shared tiled estimate prices one attention tile (F32 scores). MLX can retain the same
    // tile's buffers for the rest of its evaluator window, so price those additional tiles here.
    let kv_heads = nonnegative(config.num_kv_heads)?;
    let attention_window =
        prefill_attention_tile_bytes(prompt, query_heads, kv_heads, head_dim, 4)?
            .checked_mul(MLX_EVAL_BUFFER_WINDOW.checked_sub(1)?)?;

    // Each retained recurrence row owns a separate allocator buffer; price its VM-page rounding.
    let y_row_bytes = value_width.checked_mul(4)?;
    let row_padding = round_up(y_row_bytes, MLX_ALLOCATION_PAGE_BYTES)?
        .checked_sub(y_row_bytes)?
        .checked_mul(prompt)?;
    // Index buffers are created eagerly for all five slices in the current recurrence chunk.
    let recurrence_steps = prompt.min(QWEN35_RECURRENCE_EVAL_CHUNK);
    let index_buffers = checked_product([
        recurrence_steps,
        QWEN35_RECURRENCE_INDEX_BUFFERS,
        MLX_ALLOCATION_PAGE_BYTES,
    ])?;
    // `gated_delta_recurrence` builds a complete lazy graph until its 256-step `eval`. Price every
    // state-shaped node in that graph plus the input state. The shared base estimate separately
    // prices the retained recurrent caches for all decoder layers.
    let recurrence_state_arrays = recurrence_steps
        .checked_mul(QWEN35_RECURRENCE_STATE_ARRAYS_PER_STEP)?
        .checked_add(1)?;
    let recurrent_state_buffers =
        checked_product([value_width, key_head_dim, 4, recurrence_state_arrays])?;

    // The routed block holds two BF16 streams and their FP32 normalization
    // plus BF16 merge outputs. Each physical block evaluates before the next.
    let routing = if config.sensenova_loop.is_some() {
        checked_product([prompt, hidden, 2, 4 + 4 + 2 + 2 + 2])?
    } else {
        0
    };
    checked_sum([
        routing,
        prompt_workspace,
        attention_window,
        row_padding,
        index_buffers,
        recurrent_state_buffers,
    ])
}

/// Scalar width of the attention scores, additive mask and softmax weights priced by the request
/// estimate: `sdpa_eager` upcasts all three to F32 for a BF16 decoder.
const EAGER_SCORE_ELEMENT_BYTES: u64 = dtype_bytes(Dtype::Float32);

/// Scalar width the request estimate prices K/V, decoder activations and logits at.
///
/// Since sc-20671 every decoder runs these in its compute dtype, whatever dtype the snapshot
/// stores its quantized scales in. The Prism/Bonsai path is held at the F32 width: its F16 scales
/// promoted the whole decoder to F32 before sc-20671, and its frozen allocator peaks (the
/// `qwen35_prism_estimate_covers_frozen_allocator_peaks…` floors) were measured on that path. At
/// the compute width the 27-token floor is no longer covered, so the width stays until those
/// peaks are re-taken on the BF16 path at epic end (SC-20671 dense-baseline contract doc).
fn priced_compute_element_bytes(compute: Dtype, prism: bool) -> u64 {
    if prism {
        dtype_bytes(Dtype::Float32)
    } else {
        dtype_bytes(compute)
    }
}

/// The shared tiled estimate with the attention term priced from the tile `sdpa` actually runs for
/// this geometry ([`prefill_attention_tile_bytes`]): a `rows × k_len` mask slice for fused
/// full-kernel blocks, a per-head score/mask/softmax set for row chunks (sc-20676).
fn estimate_routed_request_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
) -> Option<u64> {
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let attention = prefill_attention_tile_bytes(
        prompt,
        geometry.query_heads,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.score_element_bytes,
    )?;
    if let Some(chunk) = crate::models::qwen35::qwen4::small_prefill_tokens() {
        let total = prompt.checked_add(u64::from(max_new_tokens))?;
        let kv = geometry.kv_shape().dense_bytes(total)?;
        let active_rows = prompt_tokens.min(usize::try_from(chunk).ok()?);
        return core_llm::estimate_tiled_request_bytes_with_kv_bytes(
            active_rows,
            geometry,
            vision_workspace_bytes,
            mtp_width,
            attention,
            1,
            kv,
        );
    }
    core_llm::estimate_tiled_request_bytes_with_recurrent_copies(
        prompt_tokens,
        max_new_tokens,
        geometry,
        vision_workspace_bytes,
        mtp_width,
        attention,
        // The recurrent term once: the hybrid rolls back through its checkpoint ring, whose bytes
        // the caller folds into `geometry.recurrent_bytes`, and is never cloned (sc-24435).
        1,
    )
}

/// [`estimate_mlx_request_bytes`] for a request the provider serves from the compressed KV cache
/// (sc-20682): `compressed_kv_bytes` replaces the dense K/V term of the generic fused-attention
/// estimate. Only that contract's decoders can run compressed (the eager contract is exactly the
/// soft-cap/latent/shared-K/V geometry the fused reader refuses, and the hybrid decoder has no
/// compressed cache), so any other contract keeps its dense estimate, which is never smaller.
fn estimate_mlx_compressed_request_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    contract: MlxWorkspaceContract<'_>,
    compressed_kv_bytes: u64,
) -> Option<u64> {
    match contract {
        MlxWorkspaceContract::Chunked => {
            let prompt = u64::try_from(prompt_tokens).ok()?;
            let active_rows = crate::models::qwen35::qwen4::small_prefill_tokens()
                .and_then(|chunk| usize::try_from(chunk).ok())
                .map_or(prompt_tokens, |chunk| prompt_tokens.min(chunk));
            let attention = prefill_attention_tile_bytes(
                prompt,
                geometry.query_heads,
                geometry.kv_heads,
                geometry.head_dim,
                geometry.score_element_bytes,
            )?;
            core_llm::estimate_tiled_request_bytes_with_kv_bytes(
                active_rows,
                geometry,
                vision_workspace_bytes,
                mtp_width,
                attention,
                1,
                compressed_kv_bytes,
            )?
            .checked_add(mlx_runtime_request_bytes(
                active_rows,
                prompt.checked_add(u64::from(max_new_tokens))?,
                u64::from(mtp_width),
                u64::try_from(active_rows)
                    .ok()?
                    .min(SDPA_MAX_FUSED_QLEN as u64),
                geometry,
                // The compressed format's own bytes already round to its growth blocks.
                false,
            )?)
        }
        MlxWorkspaceContract::Eager
        | MlxWorkspaceContract::Gemma4(..)
        | MlxWorkspaceContract::Qwen35 { .. }
        | MlxWorkspaceContract::Qwen4(..) => estimate_mlx_request_bytes(
            prompt_tokens,
            max_new_tokens,
            geometry,
            vision_workspace_bytes,
            mtp_width,
            contract,
        ),
    }
}

/// Exact per-position K/V cache statistics for a Gemma 4 [`ModelConfig`] at `element_bytes`,
/// summing only non-KV-shared layers (`sliding_attention` + `full_attention`):
/// `(kv_bytes_per_position, widest_layer_bytes_per_position, kv_layer_count)`.
fn gemma4_kv_layer_stats(config: &ModelConfig, element_bytes: u64) -> Option<(u64, u64, u64)> {
    let mut kv_per_pos = 0u64;
    let mut widest_layer_per_pos = 0u64;
    let mut kv_layers = 0u64;
    for i in 0..config.num_layers {
        if config.gemma4.as_deref().is_some_and(|g| g.is_kv_shared(i)) {
            continue;
        }
        let la = config.layer_attention(i);
        let layer_bytes = checked_product([
            u64::try_from(la.num_kv_heads.max(0)).ok()?,
            u64::try_from(la.head_dim.max(0)).ok()?,
            element_bytes,
            2,
        ])?;
        kv_per_pos = kv_per_pos.checked_add(layer_bytes)?;
        widest_layer_per_pos = widest_layer_per_pos.max(layer_bytes);
        kv_layers = kv_layers.checked_add(1)?;
    }
    Some((kv_per_pos, widest_layer_per_pos, kv_layers))
}

/// Peak single-tile attention transient across all Gemma 4 layer geometries (sliding + full).
fn gemma4_attention_tile_bytes(
    config: &ModelConfig,
    prompt: u64,
    query_heads: u64,
    score_element_bytes: u64,
) -> Option<u64> {
    let mut peak = 0u64;
    for i in 0..config.num_layers {
        let la = config.layer_attention(i);
        let tile = prefill_attention_tile_bytes(
            prompt,
            query_heads,
            u64::try_from(la.num_kv_heads.max(0)).ok()?,
            u64::try_from(la.head_dim.max(0)).ok()?,
            score_element_bytes,
        )?;
        peak = peak.max(tile);
    }
    Some(peak)
}

/// Decoder workspace bytes for a Gemma 4 [`CausalLm`] on MLX:
/// - Exact per-layer K/V bytes over non-KV-shared layers (sliding + full).
/// - Routed/tiled SDPA attention transient (never quadratic eager `prompt^2 * heads * 12`).
/// - Single-row `take_last` logits + one layer's live MLP/hidden activations.
/// - One `[1, 1, prompt, prompt]` sliding-vision mask (host `f32` + device `dtype`) plus retained
///   spliced embeddings when multimodal (`vision_workspace_bytes > 0`); ViT encoder workspace is
///   freed before decoder prefill begins, so peak is `answering.max(vision_workspace_bytes)`.
fn estimate_gemma4_decoder_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    config: &ModelConfig,
) -> Option<u64> {
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let total = prompt.checked_add(u64::from(max_new_tokens))?;
    let (kv_per_pos, _, _) = gemma4_kv_layer_stats(config, geometry.element_bytes)?;
    let kv_bytes = kv_per_pos.checked_mul(total)?;
    let attention = gemma4_attention_tile_bytes(
        config,
        prompt,
        geometry.query_heads,
        geometry.score_element_bytes,
    )?;
    let (sliding_mask, retained_embeds) = if vision_workspace_bytes > 0 {
        let mask =
            if config.gemma4.as_deref().is_some_and(|g| {
                g.bidirectional == Some(crate::config::BidirectionalAttention::Vision)
            }) {
                prompt
                    .checked_mul(prompt)?
                    .checked_mul(4u64.checked_add(geometry.element_bytes)?)?
            } else {
                0
            };
        let embeds = checked_product([prompt, geometry.hidden_size, geometry.element_bytes])?;
        (mask, embeds)
    } else {
        (0, 0)
    };
    let answering = core_llm::estimate_tiled_request_bytes_with_kv_bytes(
        prompt_tokens,
        geometry,
        sliding_mask.checked_add(retained_embeds)?,
        mtp_width,
        attention,
        1,
        kv_bytes,
    )?;
    Some(answering.max(vision_workspace_bytes))
}

/// Select the estimate matching the complete decoder execution graph. Generic fused attention uses
/// the shared tiled estimate. Dense Qwen3.5 adds its F32 recurrence, packed-Hadamard, allocator, and
/// lazy-evaluator lifetimes; eager/otherwise-unbounded implementations retain the quadratic model.
fn estimate_mlx_request_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    contract: MlxWorkspaceContract<'_>,
) -> Option<u64> {
    let decoder = estimate_mlx_decoder_bytes(
        prompt_tokens,
        max_new_tokens,
        geometry,
        vision_workspace_bytes,
        mtp_width,
        contract,
    )?;
    let prompt = u64::try_from(prompt_tokens).ok()?;
    let total = prompt.checked_add(u64::from(max_new_tokens))?;
    let runtime = match contract {
        // The hybrid's contract already prices MLX's evaluation window and allocator rounding from
        // its own frozen probes, and Qwen4's from its own geometry; only the driver's wake is added.
        MlxWorkspaceContract::Qwen35 { .. } | MlxWorkspaceContract::Qwen4(..) => {
            MLX_REQUEST_WAKE_BYTES
        }
        MlxWorkspaceContract::Eager => mlx_runtime_request_bytes(
            prompt_tokens,
            total,
            u64::from(mtp_width),
            prompt,
            geometry,
            true,
        )?,
        MlxWorkspaceContract::Chunked => {
            let active_prompt = crate::models::qwen35::qwen4::small_prefill_tokens()
                .map_or(prompt, |chunk| prompt.min(chunk as u64));
            mlx_runtime_request_bytes(
                prompt_tokens,
                total,
                u64::from(mtp_width),
                active_prompt.min(SDPA_MAX_FUSED_QLEN as u64),
                geometry,
                true,
            )?
        }
        MlxWorkspaceContract::Gemma4(config) => {
            let active_prompt = crate::models::qwen35::qwen4::small_prefill_tokens()
                .map_or(prompt, |chunk| prompt.min(chunk as u64));
            let (kv_per_pos, _, _) = gemma4_kv_layer_stats(config, geometry.element_bytes)?;
            mlx_runtime_request_bytes_with_kv_position(
                prompt_tokens,
                total,
                u64::from(mtp_width),
                active_prompt.min(SDPA_MAX_FUSED_QLEN as u64),
                geometry,
                kv_per_pos,
                true,
            )?
        }
    };
    // Block growth (sc-20682 review): at each block growth the MLX dense cache holds every layer's
    // pre-growth buffer beside its successor until the evaluator releases it (a dense decode across
    // growth blocks peaked 1.30x the shared estimate). The generic runtime term already prices the
    // block padding itself, so it adds only those retired buffers; the hybrid's frozen probes price
    // neither, so it is charged the whole growth (padding and retired buffers).
    let growth_extra = match contract {
        MlxWorkspaceContract::Gemma4(config) => {
            let (_, widest_layer_per_pos, kv_layers) =
                gemma4_kv_layer_stats(config, geometry.element_bytes)?;
            let block = u64::try_from(crate::primitives::kv_cache::KV_BLOCK_TOKENS).ok()?;
            let capacity = round_up(total, block)?.max(block);
            widest_layer_per_pos
                .checked_mul(capacity)?
                .checked_mul(kv_layers.min(MLX_EVAL_BUFFER_WINDOW))?
        }
        _ => {
            let shape = geometry.kv_shape();
            let final_kv = crate::kv_policy::dense_final_kv_bytes(shape, total)?;
            let priced_kv = match contract {
                MlxWorkspaceContract::Qwen35 { .. } | MlxWorkspaceContract::Qwen4(..) => {
                    shape.dense_bytes(total)?
                }
                MlxWorkspaceContract::Eager | MlxWorkspaceContract::Chunked => {
                    let block = u64::try_from(crate::primitives::kv_cache::KV_BLOCK_TOKENS).ok()?;
                    shape.dense_bytes(round_up(total, block)?.max(block))?
                }
                MlxWorkspaceContract::Gemma4(..) => unreachable!("handled above"),
            };
            final_kv.checked_sub(priced_kv)?
        }
    };
    checked_sum([decoder, runtime, growth_extra])
}

/// The `phys_footprint` a request re-acquires from the Metal driver after the process has idled
/// ([`crate::load_memory::MLX_DRIVER_WAKE_BYTES`]), charged once per request.
const MLX_REQUEST_WAKE_BYTES: u64 = crate::load_memory::MLX_DRIVER_WAKE_BYTES;

/// K/V positions a request's caches allocate beyond `positions`: [`ContiguousKvCache`] grows in
/// whole [`KV_BLOCK_TOKENS`](crate::primitives::kv_cache::KV_BLOCK_TOKENS)-position blocks.
fn kv_block_padding(positions: u64) -> Option<u64> {
    let block = u64::try_from(crate::primitives::kv_cache::KV_BLOCK_TOKENS).ok()?;
    round_up(positions, block)?.checked_sub(positions)
}

/// Block positions a `width`-position verify overshoot past `committed` positions allocates
/// beyond `committed`'s own block padding and the `width` positions themselves.
fn kv_overshoot_padding(committed: u64, width: u64) -> Option<u64> {
    let block = u64::try_from(crate::primitives::kv_cache::KV_BLOCK_TOKENS).ok()?;
    let with = round_up(committed.checked_add(width)?, block)?;
    let without = round_up(committed, block)?.checked_add(width)?;
    Some(with.saturating_sub(without))
}

/// What MLX's runtime holds for a generic decoder's request beyond the decoder's own tensors
/// (sc-24446), which the shared estimates do not see — measured on the one-token requests of the
/// sc-24446 probes (35–87 MB MLX active on Llama 3.2 1B, Qwen3-1.7B and Qwen3-8B, against 6–9 MB
/// estimated before):
///
/// * **KV block padding**: the caches hold whole blocks over every position the request can write
///   — the `committed` prompt and generation plus a `verify_width` step past them (an MTP verify;
///   the prompt-lookup / draft overshoot is added by its route).
/// * **In-flight layer temporaries.** MLX keeps every op's inputs until the command buffer that
///   ran it completes, and runs ahead by up to [`MLX_EVAL_BUFFER_WINDOW`] buffers, each holding at
///   most [`MLX_MAX_BUFFER_BYTES`] plus the one op that crosses it. The shared estimate prices one
///   layer's activations; the rest in flight is every other layer's, capped by that window —
///   whose crossing op can be a whole `prompt × inter` MLP activation or an `attention_rows`-row
///   score block (eager: the full `prompt × prompt` per head).
/// * **Allocation rounding**: a page per op output in the window.
/// * **The driver's wake** ([`MLX_REQUEST_WAKE_BYTES`]).
fn mlx_runtime_request_bytes(
    prompt_tokens: usize,
    committed: u64,
    verify_width: u64,
    attention_rows: u64,
    geometry: LlmMemoryGeometry,
    dense_block_padding: bool,
) -> Option<u64> {
    let kv_position = checked_product([
        geometry.layers,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.element_bytes,
        2,
    ])?;
    mlx_runtime_request_bytes_with_kv_position(
        prompt_tokens,
        committed,
        verify_width,
        attention_rows,
        geometry,
        kv_position,
        dense_block_padding,
    )
}

fn mlx_runtime_request_bytes_with_kv_position(
    prompt_tokens: usize,
    committed: u64,
    verify_width: u64,
    attention_rows: u64,
    geometry: LlmMemoryGeometry,
    kv_position: u64,
    dense_block_padding: bool,
) -> Option<u64> {
    let raw_prompt = u64::try_from(prompt_tokens).ok()?;
    let prompt = crate::models::qwen35::qwen4::small_prefill_tokens()
        .map_or(raw_prompt, |chunk| raw_prompt.min(chunk as u64));
    // Every allocated position past the committed ones: the verify width the step writes beyond
    // them and — on a dense block-allocated cache — the rest of their last block.
    let block_padding = if dense_block_padding {
        kv_block_padding(committed.checked_add(verify_width)?)?
    } else {
        0
    };
    let kv_padding = checked_sum([verify_width, block_padding])?.checked_mul(kv_position)?;
    let scores = checked_product([
        prompt,
        attention_rows,
        geometry.query_heads,
        geometry.element_bytes,
    ])?;
    let mlp = checked_product([prompt, geometry.intermediate_size, geometry.element_bytes])?;
    let per_layer = checked_sum([
        checked_product([
            prompt,
            checked_sum([
                geometry.intermediate_size.checked_mul(3)?,
                geometry.hidden_size.checked_mul(8)?,
            ])?,
            geometry.element_bytes,
        ])?,
        scores.checked_mul(3)?,
    ])?;
    let window = MLX_EVAL_BUFFER_WINDOW
        .checked_mul(checked_sum([MLX_MAX_BUFFER_BYTES, mlp.max(scores)])?)?;
    let in_flight = geometry
        .layers
        .saturating_sub(1)
        .checked_mul(per_layer)?
        .min(window);
    // Each in-flight buffer's op outputs are page-rounded allocations, however small.
    let rounding = checked_product([
        MLX_EVAL_BUFFER_WINDOW,
        MLX_MAX_OPS_PER_BUFFER,
        MLX_ALLOCATION_PAGE_BYTES,
    ])?;
    checked_sum([kv_padding, in_flight, rounding, MLX_REQUEST_WAKE_BYTES])
}

/// The decoder's own request tensors under its workspace contract: the shared estimates with the
/// attention term priced from the tile `sdpa` actually runs (sc-20676,
/// [`estimate_routed_request_bytes`]), plus the Qwen3.5 hybrid's recurrence workspace.
fn estimate_mlx_decoder_bytes(
    prompt_tokens: usize,
    max_new_tokens: u32,
    geometry: LlmMemoryGeometry,
    vision_workspace_bytes: u64,
    mtp_width: u32,
    contract: MlxWorkspaceContract<'_>,
) -> Option<u64> {
    match contract {
        // The recurrent term once: the only MLX decoder with recurrent state (the Qwen35 hybrid,
        // eager for MoE) rolls back through its checkpoint ring, whose bytes the caller folds into
        // `geometry.recurrent_bytes`, and is never cloned; a causal decoder holds none.
        MlxWorkspaceContract::Eager => core_llm::estimate_request_bytes_with_recurrent_copies(
            prompt_tokens,
            max_new_tokens,
            geometry,
            vision_workspace_bytes,
            mtp_width,
            1,
        ),
        MlxWorkspaceContract::Chunked => estimate_routed_request_bytes(
            prompt_tokens,
            max_new_tokens,
            geometry,
            vision_workspace_bytes,
            mtp_width,
        ),
        MlxWorkspaceContract::Gemma4(config) => estimate_gemma4_decoder_bytes(
            prompt_tokens,
            max_new_tokens,
            geometry,
            vision_workspace_bytes,
            mtp_width,
            config,
        ),
        MlxWorkspaceContract::Qwen35 { config, prism } => {
            let base = estimate_routed_request_bytes(
                prompt_tokens,
                max_new_tokens,
                geometry,
                vision_workspace_bytes,
                mtp_width,
            )?;
            base.checked_add(estimate_qwen35_workspace_extra_bytes(
                prompt_tokens,
                config,
                prism,
            )?)
        }
        MlxWorkspaceContract::Qwen4(config, per_token) => estimate_qwen4_decoder_bytes(
            prompt_tokens,
            max_new_tokens,
            geometry,
            vision_workspace_bytes,
            mtp_width,
            config,
        )?
        .checked_add(
            per_token.checked_mul(
                (prompt_tokens as u64)
                    .min(crate::models::qwen35::qwen4::PREFILL_TOKENS as u64)
                    .max(u64::from(mtp_width) + 1),
            )?,
        ),
    }
}

fn validate_context_window(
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

fn bonsai_sampling_defaults() -> ModelSamplingDefaults {
    ModelSamplingDefaults {
        thinking: Sampling {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            repetition_penalty: 1.0,
            repetition_context: 0,
        },
        non_thinking: Sampling {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            presence_penalty: 1.5,
            presence_penalty_generated_only: false,
            repetition_penalty: 1.0,
            repetition_context: 0,
        },
    }
}

fn map_finish(f: FinishReason) -> CoreFinish {
    match f {
        // An EOS *id* and a host stop condition (a request `stop` string) are both `Stop` per the
        // contract / OpenAI semantics.
        FinishReason::StopToken | FinishReason::Stopped => CoreFinish::Stop,
        FinishReason::MaxTokens => CoreFinish::Length,
        FinishReason::Cancelled => CoreFinish::Cancelled,
    }
}

/// Ordinary registration used by explicit runtime bundles.
pub const REGISTRATION: core_llm::TextLlmRegistration = core_llm::TextLlmRegistration {
    descriptor: provider_descriptor,
    load: load_registered,
    can_load,
    weightless_vision: Some(weightless_vision),
    weightless_audio: Some(weightless_audio),
};

fn load_registered(spec: &LoadSpec) -> CoreResult<Box<dyn TextLlm>> {
    if core_llm::nemochonk::snapshot::candidate(spec) {
        return crate::models::nemochonk::load(spec);
    }
    Ok(Box::new(LlamaProvider::load(spec)?))
}

#[test]
fn nano_registration_routes_publisher_metadata_without_weights() {
    let dir = tempfile::tempdir().unwrap();
    let spec = LoadSpec::from_weights_source(core_llm::WeightsSource::Dir(dir.path().to_owned()));
    let registry = crate::catalog_text_registry().unwrap();
    let provider = registry.find(PROVIDER_ID).unwrap();
    let vision = provider.weightless_vision.unwrap();
    assert!(!(provider.can_load)(&spec) && !vision(&spec));
    std::fs::write(
        dir.path().join("params.json"),
        include_bytes!("../../../contracts/core-llm/src/nemochonk/config/params.json"),
    )
    .unwrap();
    assert!((provider.can_load)(&spec));
    assert!(vision(&spec));
    assert!(!provider.weightless_audio.unwrap()(&spec));
    assert_eq!(
        (registry.select_for_model(&spec).unwrap().descriptor)().id,
        PROVIDER_ID
    );
}

/// Weightless model-first probe (story 7406): can the `mlx-llama` provider serve the snapshot at
/// `spec.source`? Nano uses publisher identity or `params.json`. Other HF snapshots read
/// `config.json` and run the same [`Architecture::from_config`]
/// dispatch the loader uses — it never opens a safetensors shard, so `core-llm`'s `load_for_model`
/// can resolve a provider by model without loading weights. A VLM wrapper (one carrying a
/// `vision_config`) is served **text-only** here unless a dedicated vision provider claims it: a
/// LLaVA snapshot is ceded to `mlx-joycaption`, while a Qwen-VL (`qwen3_5`) wrapper is claimed here
/// (its nested text decoder) so it no longer misroutes to JoyCaption (sc-7626).
pub fn can_load(spec: &LoadSpec) -> bool {
    if core_llm::nemochonk::snapshot::candidate(spec) {
        return true;
    }
    let dir = spec.source_path();
    if dir.extension().and_then(|v| v.to_str()) == Some("gguf") {
        let language_is_prism = crate::gguf::GgufFile::open_metadata(dir)
            .ok()
            .is_some_and(|g| {
                g.meta_str("general.architecture") == Some("qwen35")
                    && g.meta("prism.hadamard.version").is_some()
            });
        if !language_is_prism {
            return false;
        }
        return spec.projector_source.as_deref().is_none_or(|source| {
            crate::gguf::GgufFile::open_metadata(source)
                .ok()
                .is_some_and(|projector| crate::prism_vision_gguf::validate(&projector).is_ok())
        });
    }
    if spec.projector_source.is_some() {
        return false;
    }
    let path = if dir.is_dir() {
        dir.join("config.json")
    } else {
        dir.to_path_buf()
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    if core_llm::glimmer::Config::recognizes(&v) {
        glimmer_route(spec, &v)
    } else {
        can_load_value(&v)
    }
}

fn glimmer_route(spec: &LoadSpec, v: &serde_json::Value) -> bool {
    glimmer::packed::selection(spec, v, None).is_ok_and(|(package, _)| {
        spec.adapter
            .as_ref()
            .is_none_or(|a| core_llm::adapter::glimmer::probe_adapter(a, package.variant()).is_ok())
            && glimmer::draft::probe(spec, package.variant()).is_ok()
    })
}

/// Pure architecture/routing decision over a parsed `config.json` (split out for unit testing without
/// a snapshot on disk).
fn can_load_value(v: &serde_json::Value) -> bool {
    // A VLM wrapper carries a `vision_config`. Cede it to the dedicated vision provider when that
    // provider claims it (LLaVA → `mlx-joycaption`); otherwise serve the nested text decoder
    // text-only (a Qwen-VL `qwen3_5` wrapper).
    if v.get("vision_config").is_some() && crate::joycaption::can_load_value(v) {
        return false;
    }
    Architecture::from_config(v).is_ok_and(|arch| {
        arch != Architecture::Glimmer || crate::config::glimmer_package(v, None).is_ok()
    }) && Qwen4Moe::from_config(v).is_ok()
        && crate::sensenova_snapshot::tier(v).is_ok()
}

/// **Weightless** per-snapshot vision probe (sc-8077): does `mlx-llama` serve the snapshot at
/// `spec.source` *with* vision? Nano has an integrated tower. Other snapshots use `config.json` or GGUF
/// language and explicitly-associated projector headers (never their tensor payloads), mirroring
/// [`can_load`]. It drives core-llm's pre-load capability gate so a *model-first* vision-required
/// load (`load_for_model_with(spec, with_vision())`) resolves a Qwen-VL wrapper here.
///
/// This is necessary because the provider's STATIC [`provider_descriptor`] must report
/// `supports_vision=false` (the one registration also serves plain text-only checkpoints; vision is
/// only flipped on post-load when the loaded checkpoint carries `model.visual.*`). Without a
/// per-snapshot probe a genuine Qwen3-VL snapshot would be rejected at the gate (the story-D gap).
pub fn weightless_vision(spec: &LoadSpec) -> bool {
    if core_llm::nemochonk::snapshot::candidate(spec) {
        return true;
    }
    let dir = spec.source_path();
    if dir.extension().and_then(|v| v.to_str()) == Some("gguf") {
        return spec.projector_source.is_some() && can_load(spec);
    }
    if spec.projector_source.is_some() {
        return false;
    }
    let path = if dir.is_dir() {
        dir.join("config.json")
    } else {
        dir.to_path_buf()
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    if core_llm::glimmer::Config::recognizes(&v) {
        glimmer_route(spec, &v)
            && v.get("vision_config")
                .is_some_and(serde_json::Value::is_object)
    } else {
        weightless_vision_value(&v)
    }
}

/// Pure per-snapshot vision decision over a parsed `config.json` (split out for unit testing). True
/// iff this provider both *claims* the snapshot ([`can_load_value`]) AND the snapshot has a
/// supported vision front-end (`qwen3_vl`, `qwen3_5`, or canonical `gemma4` with `vision_config`
/// and vision token ids) — exactly the post-load condition that flips `supports_vision` on in
/// [`LlamaProvider::load`]. Plain text checkpoints, ceded LLaVA snapshots, and unvalidated
/// `gemma4_unified` checkpoints return `false`.
fn weightless_vision_value(v: &serde_json::Value) -> bool {
    if !can_load_value(v)
        || !v
            .get("vision_config")
            .is_some_and(serde_json::Value::is_object)
    {
        return false;
    }
    match Architecture::from_config(v) {
        Ok(Architecture::Qwen3Vl | Architecture::Qwen35 | Architecture::Glimmer) => true,
        Ok(Architecture::Gemma4) => core_llm::Gemma4Descriptor::from_json(v)
            .ok()
            .flatten()
            .is_some_and(|d| {
                d.vision.is_some()
                    && d.tokens.boi_token_id.is_some()
                    && d.tokens.image_token_id.is_some()
                    && d.tokens.eoi_token_id.is_some()
            }),
        // `Gemma4Unified` stays `false`: its encoder-free vision path is unvalidated (`sc-18772`).
        _ => false,
    }
}

/// **Weightless** per-snapshot audio probe (sc-18772): does `mlx-llama` serve the snapshot at
/// `spec.source` *with* audio? The audio analogue of [`weightless_vision`] — reads only
/// `config.json`, never a weight shard.
///
/// Gemma 4 unified is the only architecture this provider serves that has an audio path at all, and
/// like vision it is per-snapshot: the same registration also serves text-only checkpoints, so the
/// static descriptor stays `supports_audio=false` and this probe is what lets a model-first
/// audio-required load (`load_for_model_with(spec, with_audio())`) resolve here.
pub fn weightless_audio(spec: &LoadSpec) -> bool {
    if core_llm::nemochonk::snapshot::candidate(spec) {
        return false;
    }
    let dir = spec.source_path();
    let path = if dir.is_dir() {
        dir.join("config.json")
    } else {
        dir.to_path_buf()
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    weightless_audio_value(&v)
}

/// Pure per-snapshot audio decision over a parsed `config.json` (split out for unit testing).
fn weightless_audio_value(v: &serde_json::Value) -> bool {
    gemma4_multimodal(v, "audio_config", "audio_token_id")
}

/// Whether this provider claims `v` AND it is a `Gemma4Unified` checkpoint declaring the named
/// front-end object (`audio_config` / `vision_config`) plus the token id that front-end splices at.
/// Canonical `Architecture::Gemma4` never loads audio in `LlamaProvider::load_admitted`.
///
/// The token-id check is not redundant with the block: a config carrying a front-end object without
/// its token id cannot condition on that modality at all (there is no row to splice into), so probe
/// and loader refuse it identically.
fn gemma4_multimodal(v: &serde_json::Value, block: &str, token_key: &str) -> bool {
    if !can_load_value(v) || !v.get(block).is_some_and(serde_json::Value::is_object) {
        return false;
    }
    if !matches!(
        Architecture::from_config(v),
        Ok(Architecture::Gemma4Unified)
    ) {
        return false;
    }
    v.get(token_key).and_then(|x| x.as_i64()).is_some()
}

#[cfg(test)]
pub(crate) mod opt1_sequential_layers_tests;
#[cfg(test)]
pub(crate) mod opt2_staged_vlm_tests;
#[cfg(test)]
pub(crate) mod policy_trace_proofs;
#[cfg(test)]
pub(crate) mod qwen4_tests;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod tree_admission_tests {
    use super::*;

    /// A compressed-KV request drops its tree rows (so admission prices none) and names why;
    /// a dense request keeps them unchanged; no tree request carries no reason.
    #[test]
    fn compressed_kv_drops_tree_rows_with_a_reason() {
        assert_eq!(
            tree_rows_for_kv_plan(16, true),
            (0, Some(TREE_COMPRESSED_KV_LINEAR))
        );
        assert_eq!(tree_rows_for_kv_plan(16, false), (16, None));
        assert_eq!(tree_rows_for_kv_plan(0, true), (0, None));
    }

    /// Every route names the proposer it runs, so tree pricing asks the proposer's own capability
    /// (E6): prompt lookup and a block draft build branching trees (SW-7196), the rest do not.
    #[test]
    fn only_tree_building_routes_price_tree_workspace() {
        let routes = [
            (SpeculativeRoute::Plain, ProposerKind::None),
            (SpeculativeRoute::Mtp { width: 4 }, ProposerKind::Mtp),
            (
                SpeculativeRoute::PromptLookup { width: 4 },
                ProposerKind::PromptLookup,
            ),
            (
                SpeculativeRoute::DraftModel { width: 4 },
                ProposerKind::DraftModel,
            ),
            (
                SpeculativeRoute::BlockDraft { width: 4 },
                ProposerKind::BlockDraft,
            ),
        ];
        for (route, kind) in routes {
            assert_eq!(route.proposer_kind(), kind);
            let rows = core_llm::tree_workspace_rows(route.proposer_kind(), 16);
            assert_eq!(rows, if kind.builds_trees() { 16 } else { 0 });
        }
    }

    #[test]
    fn qwen35_27b_compact_tree_replay_bytes_bounded_under_0_8_gib() {
        // Synthetic 27B geometry constants: 48 linear GDN layers + 16 attn layers, Hk=16, Dk=128,
        // Hv=48, Dv=128, conv_kernel=4, tree_rows=16 -> R=17.
        let linear = 48u64;
        let rows = 17u64;
        let hk = 16u64;
        let dk = 128u64;
        let hv = 48u64;
        let dv = 128u64;
        let conv_tail = 3u64;
        let conv_dim = 2 * hk * dk + hv * dv;
        let cat_bytes = (conv_tail + rows) * conv_dim * 2;
        let k_bytes = rows * hk * dk * 4;
        let v_bytes = rows * hv * dv * 4;
        let gates_bytes = rows * hv * 8;
        let total = linear * (cat_bytes + k_bytes + v_bytes + gates_bytes);
        // Compact replay footprint is ~44.5 MiB, well under +0.8 GiB (858,993,459 B).
        assert!(
            total <= (8u64 << 30) / 10,
            "27B compact tree replay footprint exceeded 0.8 GiB bound: {total} B"
        );
    }
}

#[cfg(test)]
mod numeric_policy_tests {
    use super::*;

    /// A dense load (no requested quantization) still binds its resident format and device; the
    /// quantized policy value is unchanged from the requested-only form.
    #[test]
    fn dense_and_quantized_loads_both_observe_resident_numeric_policy() {
        let mut report = core_llm::LoadReport::default();
        let dense = numeric_policy(&report, false);
        assert_eq!(dense["requested_quantization"], serde_json::Value::Null);
        assert_eq!(dense["resident_projection_quantized"], false);
        assert_eq!(dense["device"], "metal");
        report.projections.push(core_llm::ProjectionReport {
            kind: "convrot_int8".into(),
            count: 1,
            params: 128,
            resident_bytes: 136,
        });
        let native = numeric_policy(&report, false);
        assert_eq!(native["resident_projection_quantized"], true);
        assert_eq!(
            native["native_projection_kinds"],
            serde_json::json!(["convrot_int8"])
        );
        assert!(native["requested_quantization"].is_null());
        report.projections.clear();
        report.requested = Some(Quantize::Q4);
        let quantized = numeric_policy(&report, true);
        assert_eq!(quantized["requested_quantization"], "Q4");
        assert_eq!(quantized["resident_projection_quantized"], true);
        assert_ne!(dense, quantized);
    }
}
