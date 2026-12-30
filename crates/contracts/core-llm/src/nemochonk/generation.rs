//! Sampling and streaming shared by the native Nano providers.
use super::chat::Prompt;

#[cfg(test)]
mod tests;
use crate::{CancelFlag, Result, TextLlmRequest};

pub trait Session {
    fn prefill(&mut self, prompt: &Prompt, request: &TextLlmRequest) -> Result<Vec<f32>>;
    fn advance(&mut self, id: u32, cancel: &CancelFlag) -> Result<Vec<f32>>;
}

use super::{
    reply::Stream,
    tokenizer::{END_THINK, EOS, THINK},
    Tekken, MODEL_TYPE,
};
use crate::{
    report_generation_phase, Channel, ConstraintDecodeTable, Error, FinishReason, GenerationPhase,
    GenerationTimings, PolicySampleTrace, ReasoningJsonMask, StopMatcher, StreamEvent,
    StrictTextLlmOutput, TextLlmDescriptor, TextLlmOutput, Usage,
};
use std::time::Instant;

pub struct Generator {
    pub descriptor: TextLlmDescriptor,
    tokenizer: Tekken,
    table: ConstraintDecodeTable,
    observed: crate::ObservedBasePolicy,
}

impl Generator {
    pub fn new(
        tokenizer: Tekken,
        id: &str,
        backend: &str,
        observed: crate::ObservedBasePolicy,
    ) -> Self {
        let table = tokenizer.constraint_decode_table();
        Self {
            descriptor: TextLlmDescriptor {
                id: id.into(),
                family: MODEL_TYPE.into(),
                backend: backend.into(),
                capabilities: super::capabilities(),
            },
            tokenizer,
            table,
            observed,
        }
    }

    fn policy(&self, req: &TextLlmRequest) -> Result<Option<crate::PolicyIdentity>> {
        if !req.capture_policy_trace {
            return Ok(None);
        }
        let ctx = req.policy_trace_context.as_ref();
        self.observed
            .to_policy_identity(
                ctx.and_then(|c| c.policy_version.as_deref()),
                None,
                ctx.and_then(|c| c.template.as_ref()),
            )
            .map(Some)
            .ok_or_else(|| Error::InvalidRequest("Nano trace conflicts with loaded policy".into()))
    }

    pub fn prompt(&self, req: &TextLlmRequest) -> Result<Prompt> {
        req.cancel.check()?;
        self.policy(req)?;
        // A textual stop may bisect a UTF-8 JSON value or its required final brace.
        // The constrained automaton owns termination for these turns.
        if req.constraint.is_some() && req.stop.iter().any(|stop| !stop.is_empty()) {
            return Err(Error::Unsupported(
                "Nano JSON completion requires grammar-controlled termination".into(),
            ));
        }
        super::prepare(&self.tokenizer, req, &self.descriptor.capabilities)
    }

    pub fn generate(
        &self,
        mut session: impl Session,
        prompt: Prompt,
        req: &TextLlmRequest,
        events: &mut dyn FnMut(StreamEvent),
    ) -> Result<StrictTextLlmOutput> {
        let policy_identity = self.policy(req)?;
        let mut history: Vec<i32> = prompt.ids.iter().map(|&id| id as i32).collect();
        let mut sampled = Vec::new();
        let mut logprobs = Vec::new();
        let mut stream = Stream::new(&self.tokenizer, &req.tools);
        let mut stops = StopMatcher::new(req.stop.clone());
        let mut text = String::new();
        let mut mask = req.constraint.as_ref().map(|constraint| {
            ReasoningJsonMask::for_constraint(constraint, &self.table, [EOS], false)
                .closed_by(Some(END_THINK))
                .with_optional_open(Some(THINK), "")
        });
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let mut rng = crate::TrainingRngCursor::new(crate::token_execution::observe_token_seed(
            req.sampling,
            seed,
            req.max_new_tokens as usize,
            &[EOS as i32],
        ));
        let mut finish = FinishReason::Length;
        let start = Instant::now();
        let mut logits = session.prefill(&prompt, req)?;
        let prefill = start.elapsed();
        let decode = Instant::now();
        report_generation_phase(GenerationPhase::Generating);
        for index in 0..req.max_new_tokens as usize {
            req.cancel.check()?;
            let allowed = mask.as_mut().map(ReasoningJsonMask::allowed);
            // Only an explicit reasoning closer may transfer control to JSON.
            // A parallel-call opener otherwise closes reasoning in the parser
            // while leaving the grammar in its free-text phase.
            if allowed.is_some() && stream.in_reasoning() {
                let count = logits.len().min(super::tokenizer::SPECIAL_COUNT as usize);
                for (id, value) in logits[..count].iter_mut().enumerate() {
                    if id as u32 != END_THINK {
                        *value = f32::NEG_INFINITY;
                    }
                }
            }
            if allowed.is_some_and(|mask| mask.len() != logits.len()) {
                return Err(Error::InvalidRequest(
                    "invalid Nano constraint vocabulary".into(),
                ));
            }
            let (id, logprob) = crate::sample_processed_with_logprob(
                &logits,
                &history,
                &req.sampling,
                prompt.ids.len(),
                allowed,
                || (rng.next_u64() >> 40) as f32 / 16_777_216.0,
            )
            .map_err(|e| Error::InvalidRequest(e.to_string()))?;
            sampled.push(id);
            logprobs.push(logprob);
            history.push(id as i32);
            if let Some(m) = &mut mask {
                m.accept(id as i32);
            }
            let mut stop = id == EOS;
            let in_call = stream.completion() == crate::ToolCallCompletion::Incomplete;
            let mut event = match stream.push(id) {
                Ok(event) => event,
                Err(_) if in_call => {
                    // Poison the entire parallel group and preserve partial usage.
                    stop = true;
                    None
                }
                Err(error) => return Err(error),
            }
            .unwrap_or_else(|| StreamEvent::Token {
                index,
                id,
                text: String::new(),
                channel: Channel::Content,
            });
            if let StreamEvent::Token {
                text: delta,
                channel: Channel::Content,
                ..
            } = &mut event
            {
                let chunk = stops.push(delta);
                *delta = chunk.emit;
                stop |= chunk.stop;
                if stop || index + 1 == req.max_new_tokens as usize {
                    delta.push_str(&stops.flush());
                }
                text.push_str(delta);
            }
            // Include control IDs and empty deltas so the broker can bind
            // stream placement and usage to every native policy action.
            events(event);
            req.cancel.check()?;
            if stop {
                finish = FinishReason::Stop;
                break;
            }
            if index + 1 < req.max_new_tokens as usize {
                logits = session.advance(id, &req.cancel)?;
            }
        }
        req.cancel.check()?;
        let tool_completion = stream.completion();
        let reply = if sampled.last() == Some(&EOS)
            && tool_completion == crate::ToolCallCompletion::Complete
        {
            stream.finish()?
        } else {
            stream.truncate()
        };
        let usage = Usage {
            prompt_tokens: prompt.ids.len() as u32,
            generated_tokens: sampled.len() as u32,
        };
        let policy_trace = req.capture_policy_trace.then(|| PolicySampleTrace {
            action_mask: crate::build_action_mask(prompt.ids.len(), sampled.len()),
            prompt_token_ids: prompt.ids,
            sampled_token_ids: sampled,
            processed_logprobs: logprobs,
            sampling_support: crate::SamplingSupport::from_sampling(
                &req.sampling,
                req.constraint
                    .as_ref()
                    .map(crate::Constraint::digest_sha256),
            ),
            policy_identity,
            trace_context: req.policy_trace_context.clone(),
            finish_reason: finish,
        });
        let output = TextLlmOutput {
            text,
            thinking: reply.thinking,
            tool_calls: reply.tool_calls,
            timings: Some(GenerationTimings {
                prefill,
                decode: decode.elapsed(),
            }),
            usage,
            finish_reason: Some(finish),
            policy_trace,
            decode: Some(crate::DecodeReport {
                path: "reference".into(),
                sampler: "host:processed-logits".into(),
                kv_cache: "growing".into(),
                attention: "indexed_mqa".into(),
                graph_path: "none".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        events(StreamEvent::Done {
            finish_reason: finish,
            usage,
        });
        Ok(StrictTextLlmOutput {
            output,
            tool_completion,
        })
    }
}
