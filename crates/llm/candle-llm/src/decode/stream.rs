//! The streaming, cancellable decode loop.
//!
//! The Candle port of `mlx-llm`'s `decode::stream`. The loop is model-agnostic: it drives anything
//! implementing [`Decode`] (the Llama decoder today, Qwen3 / BYO architectures via dispatch),
//! emitting a [`StreamEvent`] per token through a callback.
//!
//! Cancellation follows the contract: a request that is *already cancelled* before any work returns
//! the typed [`Error::Canceled`]; a cancel that trips *mid-stream* stops promptly and returns the
//! partial output marked [`FinishReason::Cancelled`].

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::primitives::kv_cache::KvCache;
use crate::primitives::nn::input_ids;
use crate::primitives::sampler::{sample, SamplingParams, SplitMix64};

pub use super::cancel::CancelFlag;

/// A decoder the streaming loop can drive: it makes its own cache and produces last-position logits.
pub trait Decode {
    /// A fresh KV cache sized for this decoder.
    fn make_cache(&self) -> Box<dyn KvCache>;

    /// The device this decoder's tensors live on (where the loop builds its input-id tensors).
    fn device(&self) -> &Device;

    /// One forward step over `input_ids` (`[batch, seq]`) returning last-position logits
    /// `[batch, vocab]`. `offset` is the RoPE offset (positions already cached).
    fn step(&self, input_ids: &Tensor, cache: &mut dyn KvCache, offset: i32) -> Result<Tensor>;

    /// Non-blocking check for any latched collective error (e.g. TP=2 mapped-slab watchdog
    /// timeout) called after logit synchronization and before token emission.
    fn check_collective_error(&self) -> Result<()> {
        Ok(())
    }
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop / EOS token was sampled.
    StopToken,
    /// The `max_new_tokens` budget was reached.
    MaxTokens,
    /// The caller stopped decoding (for example, a complete structured output).
    Stopped,
    /// Cancellation tripped mid-stream.
    Cancelled,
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
    /// Token ids that stop generation when sampled (EOS / EOT / …). The stop token is excluded from
    /// the output.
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
    generate_with(decoder, prompt_ids, config, cancel, on_event, None)
}

/// Like [`generate`], with an optional per-step [`ConstraintMask`] (structured-output decoding).
///
/// Returns [`Error::Canceled`] if `cancel` is already set before any inference runs; otherwise runs
/// to a stop token, the token budget, or a mid-stream cancel, returning the generated tokens.
pub fn generate_with(
    decoder: &dyn Decode,
    prompt_ids: &[i32],
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn ConstraintMask>,
) -> Result<GenerationOutput> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled); // typed pre-inference cancel
    }
    if prompt_ids.is_empty() {
        return Err(Error::Msg("generate: empty prompt".into()));
    }

    let rng = SplitMix64::new(config.execution_seed());
    let mut cache = decoder.make_cache();
    let device = decoder.device();

    // Prefill the whole prompt at offset 0; logits are for the last prompt position.
    let prompt = input_ids(prompt_ids, device)?;
    core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
    let logits = decoder.step(&prompt, cache.as_mut(), 0)?;

    decode_loop(
        decoder,
        cache.as_mut(),
        logits,
        rng,
        prompt_ids.to_vec(),
        config,
        cancel,
        on_event,
        constraint,
    )
}

/// Like [`generate`], but driving a **caller-provided** KV cache that may already hold a prefix
/// (e.g. a [`PagedKvCache`](crate::primitives::PagedKvCache) seeded with shared blocks). Prefills
/// only `prompt_ids[cache.offset()..]` at that offset, then decodes. The cache is borrowed (not
/// consumed) so the caller can inspect it or seed sibling sequences from it afterward.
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
    let device = decoder.device();
    let suffix = input_ids(&prompt_ids[offset..], device)?;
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
    )
}

/// Drive the decode loop from an externally-produced **prefill**: the caller has already run the
/// prompt through the decoder into `first` last-position logits over a `cache` positioned past the
/// prompt, and supplies `history` (the effective prompt ids — the repetition-penalty window).
///
/// The Qwen3.6 multimodal path uses this: its prefill is
/// [`Qwen35Model::decode_logits_from_embeds`](crate::models::Qwen35Model::decode_logits_from_embeds)
/// (image features spliced into the token embeds + interleaved M-RoPE), not a plain token-id prefill,
/// and the continuation `decoder` shifts subsequent positions by the `mrope_delta`. The cache is
/// borrowed (not consumed) so the caller still owns it after.
#[allow(clippy::too_many_arguments)]
pub fn generate_from_prefill(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    first: Tensor,
    history: Vec<i32>,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn ConstraintMask>,
) -> Result<GenerationOutput> {
    generate_from_prefill_with_stop(
        decoder, cache, first, history, config, cancel, on_event, constraint, None,
    )
}

/// Like [`generate_from_prefill`], with a cooperative caller stop checked before sampling and
/// immediately after each token callback, before another decoder step. Caller stops are distinct
/// from user cancellation; the caller retains its more specific structured-output finish reason.
#[allow(clippy::too_many_arguments)]
pub fn generate_from_prefill_with_stop(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    first: Tensor,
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
    decode_loop_with_stop(
        decoder,
        cache,
        first,
        rng,
        history,
        config,
        cancel,
        on_event,
        constraint,
        should_stop,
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_loop(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    logits: Tensor,
    rng: SplitMix64,
    history: Vec<i32>,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    constraint: Option<&mut dyn ConstraintMask>,
) -> Result<GenerationOutput> {
    decode_loop_with_stop(
        decoder, cache, logits, rng, history, config, cancel, on_event, constraint, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_loop_with_stop(
    decoder: &dyn Decode,
    cache: &mut dyn KvCache,
    mut logits: Tensor,
    mut rng: SplitMix64,
    mut history: Vec<i32>,
    config: &GenerationConfig,
    cancel: &CancelFlag,
    on_event: &mut dyn FnMut(StreamEvent),
    mut constraint: Option<&mut dyn ConstraintMask>,
    should_stop: Option<&dyn Fn() -> bool>,
) -> Result<GenerationOutput> {
    let device = decoder.device();
    let mut generated: Vec<i32> = Vec::new();
    let mut finish = FinishReason::MaxTokens;

    for step in 0..config.max_new_tokens {
        if cancel.is_cancelled() {
            finish = FinishReason::Cancelled;
            break;
        }

        if should_stop.is_some_and(|stop| stop()) {
            finish = FinishReason::Stopped;
            break;
        }

        // Apply the constraint mask (if any) for this step, then sample. The mask borrow is scoped so
        // the constraint is free to be advanced again below.
        let next = {
            let mask = constraint.as_mut().map(|c| c.allowed());
            sample(&logits, &history, &config.sampling, &mut rng, mask)?
        };
        // `sample()` synchronized device logits to host; verify no TP collective watchdog tripped
        // before emitting or acting on the sampled token (including the final token).
        decoder.check_collective_error()?;

        if config.stop_tokens.contains(&next) {
            finish = FinishReason::StopToken;
            break;
        }

        if let Some(c) = &mut constraint {
            c.accept(next);
        }

        core_llm::report_generation_phase(core_llm::GenerationPhase::Generating);

        on_event(StreamEvent::Token { id: next, step });
        generated.push(next);
        history.push(next);

        if cancel.is_cancelled() {
            finish = FinishReason::Cancelled;
            break;
        }
        if should_stop.is_some_and(|stop| stop()) {
            finish = FinishReason::Stopped;
            break;
        }

        if step + 1 == config.max_new_tokens {
            break; // budget reached; finish stays MaxTokens
        }

        // Feed the new token back; its absolute position is the current cache length.
        let offset = cache.offset();
        let tok = input_ids(&[next], device)?;
        logits = decoder.step(&tok, cache, offset)?;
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

/// A non-reproducible seed for `GenerationConfig::seed == None` (shared with the batched decode).
pub(crate) fn default_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::kv_cache::ContiguousKvCache;
    use core_llm::{
        Message, StarVectorBoundedStream, StarVectorFinishReason, StarVectorRequest,
        StarVectorStreamStatus, TextLlmRequest,
    };
    use std::{cell::Cell, time::Duration};

    struct CountedDecoder {
        device: Device,
        steps: Cell<usize>,
    }
    impl Decode for CountedDecoder {
        fn make_cache(&self) -> Box<dyn KvCache> {
            Box::new(ContiguousKvCache::new(0))
        }
        fn device(&self) -> &Device {
            &self.device
        }
        fn step(&self, _: &Tensor, _: &mut dyn KvCache, _: i32) -> Result<Tensor> {
            self.steps.set(self.steps.get() + 1);
            Ok(Tensor::new(&[[0f32, 10.]], &self.device)?)
        }
    }

    #[test]
    fn starvector_guard_stops_before_next_decoder_step_and_preserves_reason() {
        // Inject fixed clock-free ticks: this tests control flow, never host scheduling.
        const START: Duration = Duration::ZERO;
        const DEADLINE: Duration = Duration::from_secs(1);
        for (fragment, bytes, tick, expected) in [
            (
                "<svg></svg>",
                128,
                START,
                StarVectorFinishReason::CompleteRoot,
            ),
            ("<svg></svg>", 5, START, StarVectorFinishReason::ByteLimit),
            (
                "<svg>",
                128,
                DEADLINE,
                StarVectorFinishReason::WallTimeLimit,
            ),
        ] {
            let req = StarVectorRequest::new(
                TextLlmRequest::new(vec![Message::user("vector")], 64),
                bytes,
                DEADLINE,
            );
            let mut guard = StarVectorBoundedStream::new(&req);
            let decoder = CountedDecoder {
                device: Device::Cpu,
                steps: Cell::new(0),
            };
            let stopped = Cell::new(false);
            let mut done = None;
            let output = generate_from_prefill_with_stop(
                &decoder,
                decoder.make_cache().as_mut(),
                Tensor::new(&[[0f32, 10.]], &Device::Cpu).unwrap(),
                vec![0],
                &GenerationConfig {
                    max_new_tokens: 64,
                    ..Default::default()
                },
                &req.text_request.cancel,
                &mut |event| match event {
                    StreamEvent::Token { .. } => {
                        let status = guard.push(fragment, tick).unwrap();
                        assert_eq!(status, StarVectorStreamStatus::Stop(expected));
                        stopped.set(true);
                    }
                    StreamEvent::Done { reason, generated } => done = Some((reason, generated)),
                },
                None,
                Some(&|| stopped.get()),
            )
            .unwrap();
            assert_eq!(
                decoder.steps.get(),
                0,
                "no forward computation after {expected:?}"
            );
            assert_eq!(output.tokens.len(), 1);
            assert_eq!(output.finish_reason, FinishReason::Stopped);
            assert_eq!(done, Some((FinishReason::Stopped, 1)));
            assert_eq!(guard.output().unwrap().finish_reason, expected);
            assert!(!req.text_request.cancel.is_cancelled());
        }
    }

    #[test]
    fn starvector_callback_failure_stop_and_user_cancel_are_distinct() {
        for user_cancel in [false, true] {
            let decoder = CountedDecoder {
                device: Device::Cpu,
                steps: Cell::new(0),
            };
            let cancel = CancelFlag::new();
            let stopped = Cell::new(false);
            let output = generate_from_prefill_with_stop(
                &decoder,
                decoder.make_cache().as_mut(),
                Tensor::new(&[[0f32, 10.]], &Device::Cpu).unwrap(),
                vec![0],
                &GenerationConfig::default(),
                &cancel,
                &mut |event| {
                    if matches!(event, StreamEvent::Token { .. }) {
                        // A tokenizer failure trips the same callback stop without cancelling the user.
                        stopped.set(true);
                        if user_cancel {
                            cancel.cancel();
                        }
                    }
                },
                None,
                Some(&|| stopped.get()),
            )
            .unwrap();
            assert_eq!(decoder.steps.get(), 0);
            assert_eq!(output.tokens.len(), 1);
            assert_eq!(
                output.finish_reason,
                if user_cancel {
                    FinishReason::Cancelled
                } else {
                    FinishReason::Stopped
                }
            );
            assert_eq!(cancel.is_cancelled(), user_cancel);
        }
        let decoder = CountedDecoder {
            device: Device::Cpu,
            steps: Cell::new(0),
        };
        let cancel = CancelFlag::new();
        let config = GenerationConfig {
            max_new_tokens: 3,
            ..Default::default()
        };
        let output = generate_from_prefill(
            &decoder,
            decoder.make_cache().as_mut(),
            Tensor::new(&[[0f32, 10.]], &Device::Cpu).unwrap(),
            vec![0],
            &config,
            &cancel,
            &mut |_| {},
            None,
        )
        .unwrap();
        assert_eq!(output.finish_reason, FinishReason::MaxTokens);
        assert_eq!(output.tokens.len(), 3);
        assert_eq!(
            decoder.steps.get(),
            2,
            "existing callers still decode their full budget"
        );
        cancel.cancel();
        assert!(matches!(
            generate_from_prefill_with_stop(
                &decoder,
                decoder.make_cache().as_mut(),
                Tensor::new(&[[0f32, 10.]], &Device::Cpu).unwrap(),
                vec![0],
                &config,
                &cancel,
                &mut |_| {},
                None,
                Some(&|| true)
            ),
            Err(Error::Canceled)
        ));
        assert_eq!(decoder.steps.get(), 2);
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
                serde_json::json!({"projection_quantization":"fixture_dense","device":"cpu"}),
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

    #[test]
    fn reference_loop_fails_closed_before_emitting_final_token_on_collective_watchdog_error() {
        struct WatchdogOnFinalToken {
            checks: std::cell::Cell<usize>,
            fail_on_check: usize,
        }

        impl Decode for WatchdogOnFinalToken {
            fn make_cache(&self) -> Box<dyn KvCache> {
                Box::new(crate::primitives::ContiguousKvCache::new(1))
            }

            fn device(&self) -> &Device {
                &Device::Cpu
            }

            fn step(
                &self,
                _input_ids: &Tensor,
                cache: &mut dyn KvCache,
                offset: i32,
            ) -> Result<Tensor> {
                let _ = (cache, offset);
                Tensor::from_slice(&[0.0f32, 10.0, 0.0, 0.0], (1, 4), &Device::Cpu)
                    .map_err(Into::into)
            }

            fn check_collective_error(&self) -> Result<()> {
                let n = self.checks.get() + 1;
                self.checks.set(n);
                if n >= self.fail_on_check {
                    return Err(crate::error::Error::Msg(
                        "TP=2 mapped collective watchdog tripped on final token".into(),
                    ));
                }
                Ok(())
            }
        }

        let decoder = WatchdogOnFinalToken {
            checks: std::cell::Cell::new(0),
            fail_on_check: 3,
        };
        let cfg = GenerationConfig {
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            max_new_tokens: 3,
            ..Default::default()
        };
        let cancel = CancelFlag::new();
        let mut emitted = Vec::new();
        let err = generate(&decoder, &[1, 2], &cfg, &cancel, &mut |ev| {
            if let StreamEvent::Token { id, .. } = ev {
                emitted.push(id);
            }
        })
        .expect_err("final-token collective watchdog error must fail closed");
        assert!(err.to_string().contains("watchdog"));
        assert_eq!(
            emitted,
            vec![1, 1],
            "only the 2 pre-timeout tokens may be emitted; final corrupted token must not emit"
        );
    }
}
