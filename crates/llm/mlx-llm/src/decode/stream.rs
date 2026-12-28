//! The streaming, cancellable decode loop.
//!
//! This is the internal streaming API the engine is built around (story 7156). The backend-neutral
//! `core-llm` contract (story 7154) is **extracted from this working loop** — built concrete first,
//! not designed in a vacuum. The loop is model-agnostic: it drives anything implementing [`Decode`]
//! (the Llama decoder today, Qwen3 / BYO architectures later), emitting a [`StreamEvent`] per token
//! through a callback.
//!
//! No production path decodes through this loop any more (epic sc-24432 E8): the provider, the
//! captioners and the LTX-2.5 prompt enhancer all run the shared engine
//! ([`generate_speculative`](super::generate_speculative)). The loop stays as the plain,
//! non-engine **parity reference** the engine's token-identity tests compare against.
//!
//! Cancellation follows the established contract: a request that is *already cancelled* before any
//! work returns the typed [`Error::Canceled`]; a cancel that trips
//! *mid-stream* stops promptly and returns the partial output marked
//! [`FinishReason::Cancelled`].

use std::time::Instant;

use core_llm::GenerationTimings;
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::Array;

use super::BufferRelease;
use crate::error::{Error, Result};
use crate::primitives::input_ids;
use crate::primitives::kv_cache::KvCache;
use crate::primitives::kv_cache::{ContiguousKvCache, KV_BLOCK_TOKENS};
use crate::primitives::sampler::{draw_token, SamplingParams, SplitMix64};

/// A decoder the streaming loop can drive: it makes its own cache and produces last-position logits.
pub trait Decode {
    /// A fresh KV cache sized for this decoder.
    fn make_cache(&self) -> Box<dyn KvCache>;

    /// One forward step over `input_ids` (`[batch, seq]`) returning last-position logits
    /// `[batch, vocab]`. `offset` is the RoPE offset (positions already cached).
    fn step(&self, input_ids: &Array, cache: &mut dyn KvCache, offset: i32) -> Result<Array>;
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop / EOS token was sampled.
    StopToken,
    /// The `max_new_tokens` budget was reached.
    MaxTokens,
    /// Cancellation tripped mid-stream.
    Cancelled,
    /// A host stop condition halted generation after emitting a token — e.g. a request `stop`
    /// string was detected in the decoded text (see the `should_stop` predicate on
    /// [`generate_with`]). Distinct from [`StopToken`](FinishReason::StopToken) (an EOS *id*) but
    /// maps to the same contract `Stop` finish reason.
    Stopped,
}

/// An event emitted as decoding proceeds.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    /// A newly generated token. `step` is 0-based over generated tokens.
    Token {
        /// The sampled token id.
        id: i32,
        /// Index of this token among the generated tokens.
        step: usize,
    },
    /// Terminal event: generation finished.
    Done {
        /// Why it stopped.
        reason: FinishReason,
        /// How many tokens were generated.
        generated: usize,
    },
}

/// Generation parameters.
#[derive(Clone, Debug)]
pub struct GenerationConfig {
    /// Maximum new tokens to generate.
    pub max_new_tokens: usize,
    /// Sampling knobs.
    pub sampling: SamplingParams,
    /// RNG seed; `None` ⇒ a fresh per-call seed (non-reproducible).
    pub seed: Option<u64>,
    /// Token ids that stop generation when sampled (EOS / EOT / …). The stop token is excluded
    /// from the output.
    pub stop_tokens: Vec<i32>,
}

impl GenerationConfig {
    /// Resolve and observe the seed where the actual decoder creates its RNG.
    pub(crate) fn execution_seed(&self) -> u64 {
        let seed = core_llm::token_execution::observe_token_seed(
            self.sampling.to_core(),
            self.seed.unwrap_or_else(default_seed),
            self.max_new_tokens,
            &self.stop_tokens,
        );
        core_llm::token_execution::observe_token_prompt_boundary(
            self.sampling.presence_penalty_prompt_len,
        );
        seed
    }
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            sampling: SamplingParams::default(),
            seed: None,
            stop_tokens: Vec::new(),
        }
    }
}

/// The result of a generation run.
#[derive(Clone, Debug)]
pub struct GenerationOutput {
    /// Generated token ids (excludes the prompt and any stop token).
    pub tokens: Vec<i32>,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
}

/// Two-phase timer with an explicit accelerator synchronization boundary between prefill and
/// decode. Keeping this stateful prevents a caller from accidentally measuring lazy MLX graph
/// submission as completed prefill work.
pub(crate) struct GenerationTimer {
    prefill_started: Instant,
    prefill: Option<std::time::Duration>,
    decode_started: Option<Instant>,
}

impl GenerationTimer {
    #[cfg(test)]
    fn start() -> Self {
        Self::start_at(Instant::now())
    }

    pub(crate) fn start_at(prefill_started: Instant) -> Self {
        Self {
            prefill_started,
            prefill: None,
            decode_started: None,
        }
    }

    /// Evaluate every prefill result/cache sentinel before closing the prefill phase.
    pub(crate) fn finish_prefill<'a>(
        &mut self,
        arrays: impl IntoIterator<Item = &'a Array>,
    ) -> Result<()> {
        self.finish_prefill_after(|| Ok(MlxExecPolicy::new().materialize_all(arrays)?))
    }

    fn finish_prefill_after(&mut self, synchronize: impl FnOnce() -> Result<()>) -> Result<()> {
        synchronize()?;
        self.prefill = Some(self.prefill_started.elapsed());
        self.decode_started = Some(Instant::now());
        Ok(())
    }

    /// Finish after the provider has dispatched its terminal stream event.
    pub(crate) fn finish(self) -> GenerationTimings {
        GenerationTimings {
            prefill: self
                .prefill
                .expect("prefill must be synchronized before decode starts"),
            decode: self
                .decode_started
                .expect("prefill must be synchronized before decode starts")
                .elapsed(),
        }
    }
}

/// A per-step logit constraint (e.g. JSON grammar). Before each token the loop asks for the
/// [`ConstraintMask::allowed`] mask (passed to the sampler so disallowed ids are forced to `-inf`),
/// and after a token is chosen it calls [`ConstraintMask::accept`]. The engine owns no grammar
/// policy — `core_llm::JsonConstraint` is one implementation behind this seam.
pub trait ConstraintMask {
    /// The per-vocab allow mask for the current step.
    fn allowed(&mut self) -> &[bool];
    /// Compact LSB-first `u32` packed allow bitset (`ceil(vocab / 32)` words) for `vocab`
    /// positions. Defaults to packing [`Self::allowed`].
    fn allowed_packed(&mut self, vocab: usize) -> std::borrow::Cow<'_, [u32]> {
        let allow = self.allowed();
        let len = vocab.min(allow.len());
        let mut packed = core_llm::pack_allow_mask(&allow[..len]);
        let need_words = vocab.div_ceil(32);
        if packed.len() < need_words {
            packed.resize(need_words, 0);
        }
        std::borrow::Cow::Owned(packed)
    }
    /// Packed allow bitset (`ceil(vocab / 32)` words), optional process-unique nonzero cache key for
    /// device-resident reuse, and whether at least one token in `0..vocab` is allowed.
    fn allowed_packed_cached(
        &mut self,
        vocab: usize,
    ) -> (std::borrow::Cow<'_, [u32]>, Option<u64>, bool) {
        let allow = self.allowed();
        let len = vocab.min(allow.len());
        let any = allow[..len].iter().any(|&b| b);
        let mut packed = core_llm::pack_allow_mask(&allow[..len]);
        let need_words = vocab.div_ceil(32);
        if packed.len() < need_words {
            packed.resize(need_words, 0);
        }
        (std::borrow::Cow::Owned(packed), None, any)
    }
    /// Advance the constraint after `token` is chosen.
    fn accept(&mut self, token: i32);
}

/// Stream tokens from `decoder`, starting from `prompt_ids`, emitting a [`StreamEvent`] per token
/// through `on_event`. Unconstrained convenience wrapper over [`generate_with`].
pub fn generate(
    decoder: &dyn Decode,
    prompt_ids: &[i32],
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
) -> Result<GenerationOutput> {
    generate_with(decoder, prompt_ids, config, cancel, on_event, None, None)
}

/// Like [`generate`], with an optional per-step [`ConstraintMask`] (structured-output decoding) and
/// an optional `should_stop` predicate.
///
/// `should_stop` is checked after each token is emitted and counted; returning `true` halts
/// generation with [`FinishReason::Stopped`]. It is the seam the provider uses to honor request
/// `stop` strings — the predicate inspects state the provider's detokenizing `on_event` maintains
/// (a `core_llm::StopMatcher`), which is why stop-string matching lives in the text/detok layer and
/// not in this token-id loop.
///
/// Returns [`Error::Canceled`] if `cancel` is already set before any inference runs; otherwise runs
/// to a stop token, the token budget, a mid-stream cancel, or a tripped `should_stop`, returning the
/// generated tokens.
pub fn generate_with(
    decoder: &dyn Decode,
    prompt_ids: &[i32],
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn ConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
) -> Result<GenerationOutput> {
    generate_with_observer(
        decoder,
        prompt_ids,
        config,
        cancel,
        on_event,
        constraint,
        should_stop,
        None,
    )
}

/// Internal campaign-only variant.  `None` preserves the ordinary zero-overhead path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_with_observer(
    decoder: &dyn Decode,
    prompt_ids: &[i32],
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn ConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    mut observer: Option<&mut dyn crate::decode::observe::Observer>,
) -> Result<GenerationOutput> {
    if cancel.is_cancelled() {
        if let Some(observer) = observer.as_deref_mut() {
            observer.phase("cancellation-cleanup");
        }
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    if prompt_ids.is_empty() {
        return Err(Error::Msg("generate: empty prompt".into()));
    }

    let rng = SplitMix64::new(config.execution_seed());
    let output = {
        let mut cache = decoder.make_cache();
        // Ownership events are recorded only for an attached campaign observer.
        if observer.is_some() {
            cache.record_events();
        }
        let mut observed_cache = ObservedCache::default();
        // Prefill the whole prompt at offset 0; logits are for the last prompt position.  The
        // observation is deliberately after dispatch so a sampler sees the actual prefill peak.
        let prompt = input_ids(prompt_ids);
        core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
        let logits = decoder.step(&prompt, cache.as_mut(), 0)?;
        if let Some(observer) = observer.as_deref_mut() {
            // This host read is campaign-only.  Normal generation does not materialize logits or
            // pay this synchronization cost; the receipt producer needs actual product logits for
            // its independent fp32/reference-quality calculation.
            let values = crate::primitives::sampler::counted_host_f32(&logits)?;
            observer.logits("prefill", &values);
        }
        if let Some(observer) = observer.as_deref_mut() {
            observer.phase("prefill-peak");
        }
        observe_cache_events(cache.as_mut(), &mut observed_cache, &mut observer)?;
        let output = decode_loop(
            decoder,
            cache.as_mut(),
            logits,
            rng,
            prompt_ids.to_vec(),
            config,
            cancel,
            on_event,
            constraint,
            should_stop,
            &mut observer,
        )?;
        if let Some(observer) = observer.as_deref_mut() {
            observer.phase("decode-steady");
        }
        observe_cache_events(cache.as_mut(), &mut observed_cache, &mut observer)?;
        observe_packed_evidence(cache.as_ref(), &mut observer);
        if matches!(output.finish_reason, FinishReason::Cancelled) {
            if let Some(observer) = observer.as_deref_mut() {
                observer.phase("cancellation-cleanup");
            }
        }
        cache.reset()?;
        observe_cache_events(cache.as_mut(), &mut observed_cache, &mut observer)?;
        output
    };
    Ok(output)
}

/// Campaign observation state for one decoder cache.
#[derive(Default)]
pub(super) struct ObservedCache {
    /// Dense cache events already forwarded.
    dense_events: usize,
    /// Physical packed bytes of the last forwarded packed snapshot, still owned by the cache.
    packed_live_bytes: Option<u64>,
    /// Full-cache dense reconstructions already forwarded as explicit materializations.
    dequantizations: usize,
}

/// Export only cache-owned byte observations.  Unsupported cache implementations produce no
/// synthetic events; the receipt producer must then record an explicit fallback rather than
/// inventing an allocation total.
pub(super) fn observe_cache_events(
    cache: &mut dyn KvCache,
    state: &mut ObservedCache,
    observer: &mut Option<&mut dyn crate::decode::observe::Observer>,
) -> Result<()> {
    let Some(observer) = observer.as_deref_mut() else {
        return Ok(());
    };
    if let Some(evidence) = cache.packed_evidence() {
        // Compressed-arm cache (SC-20676): the live compressed representation is the persistent
        // KV. A transition that rebuilt the whole history as dense K/V is an explicit full-cache
        // materialization, never a quiet change of the persistent total.
        let storage = cache.compressed_storage()?;
        if let Some(bytes) = state.packed_live_bytes.take() {
            if storage.is_none() {
                observer.release_event("cache_release", "cache", bytes);
            } else {
                state.packed_live_bytes = Some(bytes);
            }
        }
        if let Some(dense) = cache.compressed_dense_fallback() {
            observe_contiguous(dense, &mut state.dense_events, observer)?;
        }
        if evidence.full_cache_dequantizations > state.dequantizations {
            let bytes = cache
                .compressed_dense_fallback()
                .map(ContiguousKvCache::retained_snapshot)
                .transpose()?
                .flatten()
                .map(|(bytes, _, _, _)| bytes)
                .ok_or_else(|| {
                    Error::Msg(
                        "compressed cache recorded a dense reconstruction without dense data"
                            .into(),
                    )
                })?;
            observer.dense_reconstruction(bytes);
            state.dequantizations = evidence.full_cache_dequantizations;
        }
        if let Some(storage) = storage {
            // Capacity is the dense-equivalent allocation for the live tokens, so the receipt's
            // theoretical dense KV denominator describes the same geometry as a dense row.
            let capacity = storage
                .tokens
                .div_ceil(KV_BLOCK_TOKENS as u64)
                .saturating_mul(KV_BLOCK_TOKENS as u64);
            observer.cache_snapshot(
                storage.device_bytes(),
                storage.tokens,
                capacity,
                storage.element_bytes,
            );
            observer.compressed_storage(&storage);
            state.packed_live_bytes = Some(storage.device_bytes());
        }
        return Ok(());
    }
    let Some(cache) = cache.as_any_mut().downcast_ref::<ContiguousKvCache>() else {
        return Ok(());
    };
    observe_contiguous(cache, &mut state.dense_events, observer)
}

fn observe_contiguous(
    cache: &ContiguousKvCache,
    seen: &mut usize,
    observer: &mut dyn crate::decode::observe::Observer,
) -> Result<()> {
    if *seen > cache.events().len() {
        // A packed cache replaced its dense fallback instance; its events start afresh.
        *seen = 0;
    }
    for event in cache.events().iter().skip(*seen) {
        if event.role == "cache" && event.lifetime == "persistent" {
            continue;
        } else if event.lifetime == "released" {
            observer.release_event(event.operation, event.role, event.bytes);
        } else {
            observer.allocation_event(event.operation, event.role, event.lifetime, event.bytes);
        }
    }
    *seen = cache.events().len();
    if let Some((bytes, tokens, capacity, element_bytes)) = cache.retained_snapshot()? {
        observer.cache_snapshot(bytes, tokens, capacity, element_bytes);
    }
    Ok(())
}

/// Forward a compressed cache's immutable model-boundary evidence exactly once per decoder cache,
/// after decode and before reset, so fused/fallback counts are never double counted.
pub(super) fn observe_packed_evidence(
    cache: &dyn KvCache,
    observer: &mut Option<&mut dyn crate::decode::observe::Observer>,
) {
    if let (Some(observer), Some(evidence)) = (observer.as_deref_mut(), cache.packed_evidence()) {
        observer.packed_cache_evidence(&evidence);
    }
}

/// Like [`generate`], but driving a **caller-provided** KV cache that may already hold a prefix
/// (e.g. a [`PagedKvCache`](crate::primitives::PagedKvCache) seeded with shared blocks). Prefills
/// only `prompt_ids[cache.offset()..]` at that offset, then decodes. The cache is borrowed (not
/// consumed) so the caller can inspect or seed siblings from it afterward.
///
/// `cache.offset()` must be `< prompt_ids.len()` (there must be at least one token to prefill).
/// Returns [`Error::Canceled`] on an already-set cancel.
pub fn generate_with_cache(
    decoder: &dyn Decode,
    prompt_ids: &[i32],
    cache: &mut dyn KvCache,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
) -> Result<GenerationOutput> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    if prompt_ids.is_empty() {
        return Err(Error::Msg("generate_with_cache: empty prompt".into()));
    }
    let offset = cache.offset() as usize;
    if offset >= prompt_ids.len() {
        return Err(Error::Msg(format!(
            "generate_with_cache: cache offset {offset} leaves no prompt suffix to prefill \
             (prompt len {})",
            prompt_ids.len()
        )));
    }

    let rng = SplitMix64::new(config.execution_seed());
    let suffix = input_ids(&prompt_ids[offset..]);
    core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
    let logits = decoder.step(&suffix, cache, offset as i32)?;

    decode_loop(
        decoder,
        cache,
        logits,
        rng,
        prompt_ids.to_vec(),
        config,
        cancel,
        on_event,
        None,
        None,
        &mut None,
    )
}

/// Drive generation from a **caller-supplied prefill**: a `cache` already advanced over the prompt
/// and its last-position `first_logits`. The multimodal path prefills outside this loop — it embeds
/// the prompt, splices the encoder's image features at the image-token rows, and runs the decoder
/// with interleaved M-RoPE — then hands the result here to sample + stream the continuation. `history`
/// seeds the repetition-penalty window (the full, image-token-expanded prompt ids).
///
/// The `decoder` drives the **decode steps** only (the prompt is already cached); for the Qwen3.6
/// multimodal path that decoder shifts the RoPE offset by `mrope_delta` so post-image text positions
/// continue correctly. Returns [`Error::Canceled`] on an already-set cancel.
///
/// Plain-loop parity reference only: production caller-prefilled decoding runs the engine with
/// [`SpeculativePrompt::Prefilled`](super::SpeculativePrompt::Prefilled).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn generate_from_prefill(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    first_logits: Array,
    history: Vec<i32>,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn ConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
) -> Result<GenerationOutput> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    let rng = SplitMix64::new(config.execution_seed());
    decode_loop(
        decoder,
        cache,
        first_logits,
        rng,
        history,
        config,
        cancel,
        on_event,
        constraint,
        should_stop,
        &mut None,
    )
}

/// [`generate_with_cache`] with a campaign observer attached to the decode loop, so the observer
/// sees every sampled token including a terminating stop token.
#[cfg(feature = "campaign")]
pub(crate) fn generate_with_cache_observed(
    decoder: &dyn Decode,
    prompt_ids: &[i32],
    cache: &mut dyn KvCache,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    observer: &mut dyn crate::decode::observe::Observer,
) -> Result<GenerationOutput> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    if prompt_ids.is_empty() || cache.offset() != 0 {
        return Err(Error::Msg(
            "generate_with_cache_observed requires a prompt and an empty cache".into(),
        ));
    }
    let rng = SplitMix64::new(config.execution_seed());
    core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
    let logits = decoder.step(&input_ids(prompt_ids), cache, 0)?;
    decode_loop(
        decoder,
        cache,
        logits,
        rng,
        prompt_ids.to_vec(),
        config,
        cancel,
        &mut |_| {},
        None,
        None,
        &mut Some(observer),
    )
}

/// [`generate_from_prefill`] with a campaign observer attached to the decode loop (used for
/// teacher-forced greedy agreement; product generation never attaches one here).
#[cfg(feature = "campaign")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_from_prefill_observed(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    first_logits: Array,
    history: Vec<i32>,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    observer: &mut dyn crate::decode::observe::Observer,
) -> Result<GenerationOutput> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let rng = SplitMix64::new(config.execution_seed());
    decode_loop(
        decoder,
        cache,
        first_logits,
        rng,
        history,
        config,
        cancel,
        on_event,
        None,
        None,
        &mut Some(observer),
    )
}

/// The token-by-token decode loop shared by [`generate_with`] and the prefix-cached path
/// ([`crate::decode::generate_cached`]): given the prefill `logits`, an RNG, the seeded `history`
/// (the prompt — the repetition-penalty window), and a `cache` already positioned past the prompt,
/// sample, emit, and step until a stop token, the budget, or a mid-stream cancel.
///
/// The two entry points differ only in how the cache + first `logits` are produced (cold prefill vs.
/// shared-prefix reuse); the loop is identical, so a cached run is token-for-token the same as a cold
/// one for the same prompt.
///
/// Plain-loop parity reference only: it has no production caller (E8); every production decode
/// runs [`generate_speculative`](super::generate_speculative).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_loop(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    mut logits: Array,
    mut rng: SplitMix64,
    mut history: Vec<i32>,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    mut constraint: Option<&mut dyn ConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
    observer: &mut Option<&mut dyn crate::decode::observe::Observer>,
) -> Result<GenerationOutput> {
    let mut generated: Vec<i32> = Vec::new();
    let mut finish = FinishReason::MaxTokens;
    // Every caller hands us `logits` straight from its prefill — still lazy. The first `sample`
    // below evaluates that graph, but the prefill `logits` array itself stays live until step 0
    // reassigns the binding at the bottom of this loop; the post-prefill release therefore rides
    // the first `release.advance`, which sits just after that reassignment.
    let mut release = BufferRelease::new();

    for step in 0..config.max_new_tokens {
        // Reading each drawn token back forces a graph eval each step, so this check is genuinely
        // effective despite MLX's lazy evaluation. (This loop is the unpipelined reference; the
        // engine's token-at-a-time loop pipelines — `decode::engine`.)
        if cancel.is_cancelled() {
            finish = FinishReason::Cancelled;
            break;
        }

        // Campaign teacher forcing (never set in product use): the forced stream decides what is
        // fed back, and its end stops generation before another position is sampled.
        let forced = match observer
            .as_deref_mut()
            .map(|o| o.teacher_forced_token(step))
        {
            Some(crate::decode::observe::TeacherForcing::Token(token)) => Some(token),
            Some(crate::decode::observe::TeacherForcing::Exhausted) => {
                finish = FinishReason::Stopped;
                break;
            }
            Some(crate::decode::observe::TeacherForcing::Off) | None => None,
        };

        // Apply the constraint mask (if any) for this step, then sample. The mask borrow is scoped
        // so the constraint is free to be advanced again below.
        let next = {
            let mask = constraint.as_mut().map(|c| c.allowed());
            draw_token(&logits, &history, &config.sampling, &mut rng, mask)?
        };

        // The model's own choice is what the observer records, forced or not; under teacher
        // forcing its probability of the forced token is recorded beside it.
        if let Some(observer) = observer.as_deref_mut() {
            observer.token_probability("decode", next, selected_token_probability(&logits, next)?);
            if let Some(token) = forced {
                observer
                    .forced_token_probability(token, selected_token_probability(&logits, token)?);
            }
        }
        let next = forced.unwrap_or(next);

        if config.stop_tokens.contains(&next) {
            finish = FinishReason::StopToken;
            break;
        }

        if let Some(c) = &mut constraint {
            c.accept(next);
        }

        core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);

        on_event(StreamEvent::Token { id: next, step });
        if step == 0 {
            if let Some(observer) = observer.as_deref_mut() {
                observer.phase("first-token");
            }
        }
        generated.push(next);
        history.push(next);

        // A host stop condition (e.g. a request `stop` string detected by `on_event`'s detokenizer)
        // halts here, after the triggering token is counted. The next decode step is skipped.
        if should_stop.is_some_and(|f| f()) {
            finish = FinishReason::Stopped;
            break;
        }

        if step + 1 == config.max_new_tokens {
            break; // budget reached; finish stays MaxTokens
        }

        // Feed the new token back; its absolute position is the current cache length.
        let offset = cache.offset();
        let tok = input_ids(&[next]);
        // This reassignment drops the previous `logits`; on step 0 that is the prefill's
        // prompt-length logits, so the release below is the first moment they are freeable.
        logits = decoder.step(&tok, cache, offset)?;
        release.advance(1);
    }

    on_event(StreamEvent::Done {
        reason: finish,
        generated: generated.len(),
    });
    Ok(GenerationOutput {
        tokens: generated,
        finish_reason: finish,
    })
}

/// A fixed-length steady-decode measurement (SC-20671): `tokens` greedy tokens after a prefill,
/// generated with every stop token ignored, and the synchronized duration of all but the first.
#[cfg(feature = "campaign")]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ForcedDecode {
    /// Every generated id, including the first (which closes the prefill and is not timed).
    pub(crate) tokens: Vec<i32>,
    /// Tokens inside the timed window: every generated token after the first.
    pub(crate) timed_tokens: u64,
    /// Milliseconds from the first token's GPU completion to the last token's GPU completion.
    pub(crate) decode_ms: f64,
    /// Generated ids that are stop tokens and were decoded through instead of ending generation.
    pub(crate) forced_stop_tokens: u64,
    /// With `score`: the decoder's probability of the stream token at every position — the forced
    /// token when teacher-forced, its own greedy choice otherwise — so two decoders scored on the
    /// same stream give comparable likelihoods. Empty without `score`.
    pub(crate) stream_probabilities: Vec<f64>,
}

/// Prefill `prompt_ids` into `cache`, then greedily decode exactly `tokens` ids, feeding each back
/// even when it is a stop token (`stop_tokens` are only counted, never obeyed), so every
/// measurement covers the same number of decode steps whatever the model would emit.
///
/// Timing boundary: each token is stamped immediately after the product sampler returned its id,
/// and that host readback cannot complete before the GPU has finished the step's logits — the same
/// synchronized boundary for every cache representation. `boundary` is called with the sampled
/// logits right before each stamp (a test seam that proves the array is materialized there). The
/// timed window opens at the first token's stamp, so prefill and time-to-first-token are excluded.
/// The loop body mirrors [`decode_loop`] (product sampler, KV feed, buffer-release cadence), minus
/// stop handling, constraints, and the stream callback.
///
/// With `teacher_forced`, each step feeds the forced stream's previous token instead of the
/// decoder's own choice (`tokens` must equal the stream length), so the returned ids are the
/// decoder's greedy argmax at every position of that stream (SC-20671 forced-continuation
/// agreement). With `score`, the decoder's probability of each stream token is recorded too
/// ([`ForcedDecode::stream_probabilities`]); a timing measurement never scores (the host softmax
/// would sit inside its timed window).
#[cfg(feature = "campaign")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forced_greedy_decode(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    prompt_ids: &[i32],
    tokens: usize,
    stop_tokens: &[i32],
    teacher_forced: Option<&[i32]>,
    score: bool,
    boundary: &mut dyn FnMut(&Array),
) -> Result<ForcedDecode> {
    forced_greedy_decode_from(
        decoder,
        cache,
        prompt_ids,
        0,
        tokens,
        stop_tokens,
        teacher_forced,
        score,
        boundary,
    )
}

/// [`forced_greedy_decode`] over a `cache` that already holds the first `prefilled` prompt ids (a
/// prompt-cache hit, SC-20671 multi-turn fixture): only the uncached suffix is prefilled, at its
/// true position, before the identical forced decode.
#[cfg(feature = "campaign")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forced_greedy_decode_from(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    prompt_ids: &[i32],
    prefilled: usize,
    tokens: usize,
    stop_tokens: &[i32],
    teacher_forced: Option<&[i32]>,
    score: bool,
    boundary: &mut dyn FnMut(&Array),
) -> Result<ForcedDecode> {
    if prompt_ids.is_empty() || tokens < 2 {
        return Err(Error::Msg(
            "forced steady decode needs a prompt and at least two tokens".into(),
        ));
    }
    if prefilled >= prompt_ids.len() || cache.offset() != prefilled as i32 {
        return Err(Error::Msg(format!(
            "forced decode over a {prefilled}-token prefix needs a cache holding exactly that \
             prefix of a longer prompt (cache offset {}, prompt {})",
            cache.offset(),
            prompt_ids.len()
        )));
    }
    if teacher_forced.is_some_and(|forced| forced.len() != tokens) {
        return Err(Error::Msg(
            "teacher-forced decode length differs from its forced stream".into(),
        ));
    }
    let greedy = SamplingParams::default();
    let mut rng = SplitMix64::new(0);
    let mut history = prompt_ids.to_vec();
    let mut release = BufferRelease::new();
    let mut generated: Vec<i32> = Vec::with_capacity(tokens);
    let mut stream_probabilities = Vec::with_capacity(if score { tokens } else { 0 });
    let mut logits = decoder.step(
        &input_ids(&prompt_ids[prefilled..]),
        cache,
        prefilled as i32,
    )?;
    let mut opened: Option<Instant> = None;
    let mut closed: Option<Instant> = None;
    for step in 0..tokens {
        if step > 0 {
            let previous = teacher_forced.map_or(generated[step - 1], |forced| forced[step - 1]);
            let offset = cache.offset();
            logits = decoder.step(&input_ids(&[previous]), cache, offset)?;
            release.advance(1);
        }
        let next = draw_token(&logits, &history, &greedy, &mut rng, None)?;
        let streamed = teacher_forced.map_or(next, |forced| forced[step]);
        if score {
            stream_probabilities.push(selected_token_probability(&logits, streamed)?);
        }
        boundary(&logits);
        let stamped = Instant::now();
        if opened.is_none() {
            opened = Some(stamped);
        } else {
            closed = Some(stamped);
        }
        generated.push(next);
        history.push(streamed);
    }
    let (Some(opened), Some(closed)) = (opened, closed) else {
        return Err(Error::Msg(
            "forced steady decode closed no timed window".into(),
        ));
    };
    let decode_ms = closed.duration_since(opened).as_secs_f64() * 1_000.0;
    if generated.len() != tokens || !decode_ms.is_finite() || decode_ms <= 0.0 {
        return Err(Error::Msg(
            "forced steady decode did not produce its fixed length in positive time".into(),
        ));
    }
    let forced_stop_tokens = generated
        .iter()
        .filter(|token| stop_tokens.contains(token))
        .count() as u64;
    Ok(ForcedDecode {
        timed_tokens: (tokens - 1) as u64,
        tokens: generated,
        decode_ms,
        forced_stop_tokens,
        stream_probabilities,
    })
}

/// Product-owned selected-token probability.  This runs only while an evidence observer is
/// attached, after the exact production logits have been produced and before sampling mutates the
/// decode state.  The max-shifted reduction is deliberately finite/checked so malformed logits
/// cannot be turned into a plausible campaign quality value.
fn selected_token_probability(logits: &Array, token: i32) -> Result<f64> {
    if token < 0 {
        return Err(Error::Msg("negative sampled token id".into()));
    }
    let values = crate::primitives::sampler::counted_host_f32(logits)?;
    let token = token as usize;
    if token >= values.len() || values.iter().any(|value| !value.is_finite()) {
        return Err(Error::Msg(
            "invalid product logits for campaign observation".into(),
        ));
    }
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let denominator = values
        .iter()
        .map(|value| f64::from((*value - maximum).exp()))
        .sum::<f64>();
    let numerator = f64::from((values[token] - maximum).exp());
    let probability = numerator / denominator;
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(Error::Msg("invalid selected-token probability".into()));
    }
    Ok(probability)
}

/// A non-reproducible seed for `GenerationConfig::seed == None`.
pub(crate) fn default_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15)
}

pub use super::cancel::CancelFlag;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::weights::is_available;

    struct FixedDecoder;

    impl Decode for FixedDecoder {
        fn make_cache(&self) -> Box<dyn KvCache> {
            Box::new(ContiguousKvCache::new(0))
        }

        fn step(
            &self,
            _input_ids: &Array,
            _cache: &mut dyn KvCache,
            _offset: i32,
        ) -> Result<Array> {
            Ok(Array::from_slice(&[0.0_f32, 1.0, -1.0], &[1, 3]))
        }
    }

    #[derive(Default)]
    struct DecodeObserver {
        phases: Vec<&'static str>,
        logits: usize,
        probabilities: Vec<(i32, f64)>,
        cache_snapshots: Vec<(u64, u64, u64, u64)>,
    }

    impl crate::decode::observe::Observer for DecodeObserver {
        fn phase(&mut self, name: &'static str) {
            self.phases.push(name);
        }

        fn allocation(&mut self, _role: &'static str, _lifetime: &'static str, _bytes: u64) {}

        fn logits(&mut self, stage: &'static str, values: &[f32]) {
            assert_eq!(stage, "prefill");
            assert_eq!(values.len(), 3);
            self.logits += 1;
        }

        fn token_probability(&mut self, stage: &'static str, token: i32, probability: f64) {
            assert_eq!(stage, "decode");
            self.probabilities.push((token, probability));
        }

        fn cache_snapshot(&mut self, bytes: u64, tokens: u64, capacity: u64, element_bytes: u64) {
            self.cache_snapshots
                .push((bytes, tokens, capacity, element_bytes));
        }
    }

    #[test]
    fn observed_generation_forwards_decode_probability_and_first_token_phase() {
        let mut observer = DecodeObserver::default();
        let output = generate_with_observer(
            &FixedDecoder,
            &[7],
            &GenerationConfig {
                max_new_tokens: 1,
                seed: Some(0),
                ..Default::default()
            },
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            Some(&mut observer),
        )
        .unwrap();
        assert_eq!(output.tokens.len(), 1);
        assert_eq!(observer.logits, 1);
        assert_eq!(observer.probabilities.len(), 1);
        assert!(observer.probabilities[0].1.is_finite());
        assert_eq!(
            observer.phases,
            vec!["prefill-peak", "first-token", "decode-steady"]
        );
    }

    /// Teacher forcing feeds the forced stream, records the model's own greedy choice at every
    /// position, and stops when the forced stream ends (before sampling another position).
    #[test]
    fn teacher_forced_generation_feeds_the_stream_and_records_own_choices() {
        struct Forcing {
            forced: Vec<i32>,
            choices: Vec<i32>,
            scored: Vec<(i32, f64)>,
        }
        impl crate::decode::observe::Observer for Forcing {
            fn phase(&mut self, _name: &'static str) {}
            fn allocation(&mut self, _role: &'static str, _lifetime: &'static str, _bytes: u64) {}
            fn teacher_forced_token(
                &mut self,
                step: usize,
            ) -> crate::decode::observe::TeacherForcing {
                self.forced
                    .get(step)
                    .map_or(crate::decode::observe::TeacherForcing::Exhausted, |token| {
                        crate::decode::observe::TeacherForcing::Token(*token)
                    })
            }
            fn token_probability(&mut self, _stage: &'static str, token: i32, _probability: f64) {
                self.choices.push(token);
            }
            fn forced_token_probability(&mut self, token: i32, probability: f64) {
                self.scored.push((token, probability));
            }
        }
        let run = |forced: Vec<i32>, stop_tokens: Vec<i32>| {
            let mut observer = Forcing {
                forced,
                choices: Vec::new(),
                scored: Vec::new(),
            };
            let output = generate_with_observer(
                &FixedDecoder,
                &[7],
                &GenerationConfig {
                    max_new_tokens: 10,
                    seed: Some(0),
                    stop_tokens,
                    ..Default::default()
                },
                &CancelFlag::new(),
                &mut |_| {},
                None,
                None,
                Some(&mut observer),
            )
            .unwrap();
            (output, observer.choices, observer.scored)
        };
        // FixedDecoder's greedy choice is always token 1.
        let (output, choices, scored) = run(vec![2, 0, 2], Vec::new());
        assert_eq!(output.tokens, vec![2, 0, 2]);
        assert_eq!(choices, vec![1, 1, 1]);
        assert_eq!(output.finish_reason, FinishReason::Stopped);
        // Beside its own choice, the model's probability of each forced token is recorded (logits
        // [0, 1, -1]): the candidate's likelihood of the reference stream.
        let denominator = 1.0 + std::f64::consts::E + (-1.0f64).exp();
        let expected = [
            (2, (-1.0f64).exp() / denominator),
            (0, 1.0 / denominator),
            (2, (-1.0f64).exp() / denominator),
        ];
        assert_eq!(scored.len(), 3);
        for ((token, probability), (expected_token, expected_probability)) in
            scored.iter().zip(expected)
        {
            assert_eq!(*token, expected_token);
            assert!(
                (probability - expected_probability).abs() < 1e-6,
                "{scored:?}"
            );
        }
        // A forced stop token ends generation exactly as the reference stream did.
        let (output, choices, scored) = run(vec![2, 0, 2], vec![0]);
        assert_eq!(output.tokens, vec![2]);
        assert_eq!(choices, vec![1, 1]);
        assert_eq!(scored.len(), 2, "the forced stop position is scored too");
        assert_eq!(output.finish_reason, FinishReason::StopToken);
    }

    /// Returns lazy logits (an unevaluated multiply) and keeps a handle to every array it returned,
    /// so an observer can probe whether each had reached GPU completion at a phase timestamp.
    struct LazyDecoder {
        produced: std::rc::Rc<std::cell::RefCell<Vec<Array>>>,
    }

    impl Decode for LazyDecoder {
        fn make_cache(&self) -> Box<dyn KvCache> {
            Box::new(ContiguousKvCache::new(0))
        }

        fn step(
            &self,
            _input_ids: &Array,
            _cache: &mut dyn KvCache,
            _offset: i32,
        ) -> Result<Array> {
            let base = Array::from_slice(&[0.0_f32, 1.0, -1.0], &[1, 3]);
            let logits = base.multiply(Array::from_f32(2.0))?;
            assert!(!is_available(&logits), "the probe must see lazy logits");
            self.produced.borrow_mut().push(logits.clone());
            Ok(logits)
        }
    }

    /// At each timing phase, whether every logits array produced so far was materialized.
    struct BoundaryProbe {
        produced: std::rc::Rc<std::cell::RefCell<Vec<Array>>>,
        phases: Vec<(&'static str, usize, bool)>,
    }

    impl crate::decode::observe::Observer for BoundaryProbe {
        fn phase(&mut self, name: &'static str) {
            let produced = self.produced.borrow();
            let complete = produced.iter().all(is_available);
            self.phases.push((name, produced.len(), complete));
        }

        fn allocation(&mut self, _role: &'static str, _lifetime: &'static str, _bytes: u64) {}
    }

    /// SC-20671 timings are phase deltas (`prefill-peak`, `first-token`, `decode-steady`). Every
    /// phase must be stamped only after the logits it closes over reached GPU completion — the
    /// same boundary for the dense and compressed arms, which share this decode loop — so a lazy
    /// cache or reader cannot turn a timing into host dispatch time.
    #[test]
    fn timing_phases_are_stamped_after_the_sampled_logits_complete() {
        let produced = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let decoder = LazyDecoder {
            produced: produced.clone(),
        };
        let mut probe = BoundaryProbe {
            produced,
            phases: Vec::new(),
        };
        let output = generate_with_observer(
            &decoder,
            &[7],
            &GenerationConfig {
                max_new_tokens: 3,
                seed: Some(0),
                ..Default::default()
            },
            &CancelFlag::new(),
            &mut |_| {},
            None,
            None,
            Some(&mut probe),
        )
        .unwrap();
        assert_eq!(output.tokens.len(), 3);
        assert_eq!(
            probe.phases,
            vec![
                ("prefill-peak", 1, true),
                ("first-token", 1, true),
                ("decode-steady", 3, true),
            ]
        );
    }

    /// SC-20671 steady decode is a fixed-length measurement: a sampled stop token is decoded
    /// through (and counted), never a reason to end early and shrink the timed window.
    #[cfg(feature = "campaign")]
    #[test]
    fn forced_steady_decode_ignores_stop_tokens_and_produces_exactly_n() {
        let mut cache = FixedDecoder.make_cache();
        // FixedDecoder's greedy token is 1; declare it the stop token.
        let measured = forced_greedy_decode(
            &FixedDecoder,
            cache.as_mut(),
            &[7, 8],
            6,
            &[1],
            None,
            false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(measured.tokens, vec![1; 6]);
        assert_eq!(measured.timed_tokens, 5, "the first token is not timed");
        assert_eq!(measured.forced_stop_tokens, 6);
        assert!(
            forced_greedy_decode(
                &FixedDecoder,
                cache.as_mut(),
                &[7],
                1,
                &[],
                None,
                false,
                &mut |_| {}
            )
            .is_err(),
            "one token has no steady window"
        );
    }

    /// Teacher forcing feeds the forced stream, not the decoder's own choice, and returns the
    /// decoder's argmax at every forced position.
    #[cfg(feature = "campaign")]
    #[test]
    fn forced_greedy_decode_teacher_forces_the_given_stream() {
        struct EchoDecoder(std::cell::RefCell<Vec<i32>>);
        impl Decode for EchoDecoder {
            fn make_cache(&self) -> Box<dyn KvCache> {
                Box::new(ContiguousKvCache::new(0))
            }
            fn step(
                &self,
                input_ids: &Array,
                _cache: &mut dyn KvCache,
                _offset: i32,
            ) -> Result<Array> {
                let fed = input_ids.as_slice::<i32>().to_vec();
                let last = *fed.last().unwrap();
                self.0.borrow_mut().extend(fed);
                // Argmax is the fed token plus one (mod 4).
                let mut logits = vec![0.0_f32; 4];
                logits[((last + 1) % 4) as usize] = 1.0;
                Ok(Array::from_slice(&logits, &[1, 4]))
            }
        }
        let decoder = EchoDecoder(Default::default());
        let mut cache = decoder.make_cache();
        let forced = [3, 3, 0, 2];
        let measured = forced_greedy_decode(
            &decoder,
            cache.as_mut(),
            &[1],
            4,
            &[],
            Some(&forced),
            false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(*decoder.0.borrow(), vec![1, 3, 3, 0]);
        assert_eq!(measured.tokens, vec![2, 0, 0, 1]);
        assert!(
            measured.stream_probabilities.is_empty(),
            "scored only on request"
        );
        // Scored, the probability recorded at each position is the forced stream token's, never
        // the decoder's own argmax: two decoders scored on one stream are comparable.
        let (top, other) = (
            std::f64::consts::E / (std::f64::consts::E + 3.0),
            1.0 / (std::f64::consts::E + 3.0),
        );
        let close = |actual: &[f64], expected: &[f64]| {
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(expected)
                    .all(|(a, e)| (a - e).abs() < 1e-6)
        };
        let mut cache = decoder.make_cache();
        let scored = forced_greedy_decode(
            &decoder,
            cache.as_mut(),
            &[1],
            4,
            &[],
            Some(&forced),
            true,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(scored.tokens, measured.tokens);
        assert!(
            close(&scored.stream_probabilities, &[other, other, top, other]),
            "{:?}",
            scored.stream_probabilities
        );
        // Free-running, the stream is the decoder's own greedy choice.
        let mut cache = decoder.make_cache();
        let own = forced_greedy_decode(
            &decoder,
            cache.as_mut(),
            &[1],
            4,
            &[],
            None,
            true,
            &mut |_| {},
        )
        .unwrap();
        assert!(close(&own.stream_probabilities, &[top; 4]));
        assert!(forced_greedy_decode(
            &decoder,
            cache.as_mut(),
            &[1],
            3,
            &[],
            Some(&forced),
            false,
            &mut |_| {}
        )
        .is_err());
    }

    /// Every steady-decode stamp is taken after the logits it closes over reached GPU completion,
    /// so a lazy-only timer (stamping graph construction) cannot pass as decode throughput.
    #[cfg(feature = "campaign")]
    #[test]
    fn forced_steady_decode_stamps_only_after_the_sampled_logits_complete() {
        let produced = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let decoder = LazyDecoder {
            produced: produced.clone(),
        };
        let mut cache = decoder.make_cache();
        let mut boundaries = Vec::new();
        let measured = forced_greedy_decode(
            &decoder,
            cache.as_mut(),
            &[7],
            4,
            &[],
            None,
            false,
            &mut |logits| {
                let produced = produced.borrow();
                boundaries.push((
                    produced.len(),
                    is_available(logits) && produced.iter().all(is_available),
                ));
            },
        )
        .unwrap();
        assert_eq!(measured.tokens.len(), 4);
        assert_eq!(boundaries, vec![(1, true), (2, true), (3, true), (4, true)]);
    }

    #[test]
    fn unchanged_live_cache_is_snapshotted_at_each_observed_phase() {
        let mut cache = ContiguousKvCache::new(1);
        let key = Array::from_slice(&[1.0_f32, 2.0], &[1, 1, 1, 2]);
        cache.update(0, &key, &key).unwrap();
        let mut seen = ObservedCache::default();
        let mut observer = DecodeObserver::default();
        let mut attached: Option<&mut dyn crate::decode::observe::Observer> = Some(&mut observer);
        observe_cache_events(&mut cache, &mut seen, &mut attached).unwrap();
        observe_cache_events(&mut cache, &mut seen, &mut attached).unwrap();
        assert_eq!(
            observer.cache_snapshots,
            vec![(4096, 1, 256, 4), (4096, 1, 256, 4)]
        );
    }

    #[derive(Default)]
    struct CompressedCapture {
        snapshots: Vec<(u64, u64, u64, u64)>,
        releases: Vec<u64>,
        reconstructions: Vec<u64>,
        storages: Vec<crate::primitives::CompressedCacheStorage>,
        evidence: Vec<crate::primitives::PackedCacheEvidence>,
    }

    impl crate::decode::observe::Observer for CompressedCapture {
        fn phase(&mut self, _name: &'static str) {}
        fn allocation(&mut self, _role: &'static str, _lifetime: &'static str, _bytes: u64) {}
        fn cache_snapshot(&mut self, bytes: u64, tokens: u64, capacity: u64, element_bytes: u64) {
            self.snapshots
                .push((bytes, tokens, capacity, element_bytes));
        }
        fn release_event(&mut self, _kind: &'static str, _role: &'static str, bytes: u64) {
            self.releases.push(bytes);
        }
        fn dense_reconstruction(&mut self, bytes: u64) {
            self.reconstructions.push(bytes);
        }
        fn compressed_storage(&mut self, storage: &crate::primitives::CompressedCacheStorage) {
            self.storages.push(*storage);
        }
        fn packed_cache_evidence(&mut self, evidence: &crate::primitives::PackedCacheEvidence) {
            self.evidence.push(evidence.clone());
        }
    }

    /// The compressed arm's persistent KV is the measured packed storage; an explicit dense
    /// transition releases it and is witnessed as a full-cache materialization; reset releases
    /// the dense fallback.
    #[cfg(target_os = "macos")]
    #[test]
    #[allow(clippy::arc_with_non_send_sync)]
    fn compressed_cache_observation_reports_packed_storage_and_dense_reconstruction() {
        // The packed reader is a Metal kernel, which MLX refuses to run on the CPU.
        let device = mlx_rs::Stream::default().get_device().unwrap();
        if matches!(device.get_type().unwrap(), mlx_rs::DeviceType::Cpu) {
            println!("skipped: SCENEWORKS_TEST_MLX_CPU=1 leaves no Metal device");
            return;
        }
        use crate::primitives::{
            select_decoder_cache_with_reader, CompiledKernelHandle, PackedAttentionMask,
            PackedCacheRequest, PackedMetalKernel, PACKED_METAL_QUANT_GROUP_SIZE,
        };
        let kernel = PackedMetalKernel::new().unwrap();
        let identity = crate::primitives::RetainedPackedKernel::cache_identity(&kernel).to_owned();
        let handle = CompiledKernelHandle::new(std::sync::Arc::new(kernel));
        let request = PackedCacheRequest {
            enabled: true,
            backend: "mlx-metal".into(),
            identity,
            layers: 1,
            batch: 1,
            kv_heads: 1,
            head_dimension: 64,
            group_size: PACKED_METAL_QUANT_GROUP_SIZE,
            bits: crate::primitives::PackedCodeBits::Two,
            query_length: 1,
            has_mask: false,
        };
        let mut cache = select_decoder_cache_with_reader(request, handle).into_cache();
        // What a campaign observer asks of the cache it observes (events are opt-in).
        cache.record_events();
        let values = (0..64).map(|i| (i % 7) as f32 * 0.01).collect::<Vec<_>>();
        let kv = Array::from_slice(&values, &[1, 1, 1, 64])
            .as_dtype(mlx_rs::Dtype::Float16)
            .unwrap();
        let q = Array::from_slice(&values, &[1, 1, 1, 64])
            .as_dtype(mlx_rs::Dtype::Float16)
            .unwrap();
        assert!(cache
            .try_packed_attention(0, &q, &kv, &kv, PackedAttentionMask::Causal, 0.125, false)
            .unwrap()
            .is_some());
        let mut state = ObservedCache::default();
        let mut capture = CompressedCapture::default();
        let mut attached: Option<&mut dyn crate::decode::observe::Observer> = Some(&mut capture);
        observe_cache_events(cache.as_mut(), &mut state, &mut attached).unwrap();
        observe_packed_evidence(cache.as_ref(), &mut attached);
        cache
            .prepare_dense_fallback("campaign-test", "forced dense transition")
            .unwrap();
        observe_cache_events(cache.as_mut(), &mut state, &mut attached).unwrap();
        cache.reset().unwrap();
        observe_cache_events(cache.as_mut(), &mut state, &mut attached).unwrap();

        let storage = capture.storages[0];
        assert_eq!(capture.storages.len(), 1);
        assert!(storage.device_code_bytes > 0 && storage.device_metadata_bytes > 0);
        assert_eq!(
            storage.host_payload_bytes, 0,
            "the decoder route's packed K/V is device-resident; no host copy exists"
        );
        assert_eq!(
            capture.snapshots[0],
            (storage.device_bytes(), 1, 256, 2),
            "packed persistent KV is the measured device storage at the dense-equivalent geometry"
        );
        assert!(
            storage.device_bytes() < 2 * 64 * 2 * 256,
            "the block-preallocated packed store stays below one dense f16 K/V block"
        );
        let dense_bytes = capture.snapshots[1].0;
        assert_eq!(capture.reconstructions, vec![dense_bytes]);
        assert_eq!(
            capture.releases,
            vec![storage.device_bytes(), dense_bytes],
            "packed ownership is released at the transition, dense ownership at reset"
        );
        assert_eq!(capture.evidence.len(), 1);
        assert_eq!(capture.evidence[0].accepted_direct_calls, 1);
        assert_eq!(capture.evidence[0].full_cache_dequantizations, 0);
    }
}

#[cfg(test)]
mod timing_tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn prefill_boundary_advances_only_after_synchronization_succeeds() {
        let mut failed = GenerationTimer::start();
        let error = failed
            .finish_prefill_after(|| Err(Error::Msg("sync failed".into())))
            .unwrap_err();
        assert_eq!(error.to_string(), "sync failed");
        assert!(failed.prefill.is_none());
        assert!(failed.decode_started.is_none());

        let synchronized = Cell::new(false);
        let mut completed = GenerationTimer::start();
        completed
            .finish_prefill_after(|| {
                synchronized.set(true);
                Ok(())
            })
            .unwrap();
        assert!(synchronized.get());
        assert!(completed.prefill.is_some());
        assert!(completed.decode_started.is_some());
        let _measured = completed.finish();
    }
}

#[cfg(test)]
mod execution_seed_tests {
    use super::*;

    #[test]
    fn actual_config_seed_and_fallback_are_observed_without_model_execution() {
        for seed in [Some(71), None] {
            let scope = core_llm::token_execution::TokenExecutionScope::new();
            scope.observe_numeric_policy(
                serde_json::json!({"projection_quantization":"fixture_dense","device":"metal"}),
            );
            let config = GenerationConfig {
                seed,
                sampling: SamplingParams {
                    temperature: 1.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let resolved = config.execution_seed();
            if let Some(seed) = seed {
                assert_eq!(resolved, seed);
            }
            let output = core_llm::TextLlmOutput {
                finish_reason: Some(core_llm::FinishReason::Stop),
                decode: Some(core_llm::DecodeReport::default()),
                ..Default::default()
            };
            let descriptor = core_llm::TextLlmDescriptor {
                id: "seed-test".into(),
                backend: "test".into(),
                family: "test".into(),
                capabilities: Default::default(),
            };
            let completed = scope.finish_text(output, &descriptor).unwrap();
            let core_llm::ExecutionRandomness::Draws { draws, .. } =
                &completed.execution.resolved().unwrap().randomness
            else {
                panic!("seed mapping expected")
            };
            assert_eq!(draws[0].seed, Some(resolved));
        }
    }
}
