//! Shared Glimmer streaming and speculative constraint adapters.
use std::borrow::Cow;

use super::{Reply, ReplyError, EOS_IDS, MESSAGE, START};
use crate::{
    Channel, ConstraintDecodeTable, Error, FinishReason, JsonConstraint, Message, Result,
    StopMatcher, StreamEvent, TextLlmOutput, TextLlmRequest, Tokenizer, TokenizerDecodeStream,
};

/// Give this adapter every sampled ID, including the exact stopping ID.
/// The caller sends Done after success and attaches its own execution reports.
pub struct ReplyStream<'a> {
    decoder: TokenizerDecodeStream,
    reply: Reply<'a>,
    stops: StopMatcher,
    error: Option<Error>,
    emitted: usize,
    last_id: u32,
    visible: String,
    stopped: bool,
    constrained: bool,
}

impl<'a> ReplyStream<'a> {
    pub fn new(
        tokenizer: &Tokenizer,
        req: &'a TextLlmRequest,
        table: Option<&'a ConstraintDecodeTable>,
    ) -> Result<Self> {
        let mut reply = Reply::new(&req.tools);
        if let Some(constraint) = &req.constraint {
            let table =
                table.ok_or_else(|| Error::Msg("Glimmer requires a JSON decode table".into()))?;
            reply = reply.constrained(constraint, table);
        }
        Ok(Self {
            decoder: tokenizer.decode_stream(false),
            reply,
            stops: StopMatcher::new(req.stop.iter().cloned()),
            error: None,
            emitted: 0,
            last_id: 0,
            visible: String::new(),
            stopped: false,
            constrained: req.constraint.is_some(),
        })
    }

    fn emit(&mut self, text: String, channel: Channel, emit: &mut dyn FnMut(StreamEvent)) {
        if !text.is_empty() {
            if channel == Channel::Content {
                self.visible.push_str(&text);
            }
            emit(StreamEvent::Token {
                id: self.last_id,
                text,
                index: self.emitted,
                channel,
            });
            self.emitted += 1;
        }
    }

    /// Returns true when generation must halt. A malformed turn fails at finish.
    pub fn push(&mut self, id: u32, emit: &mut dyn FnMut(StreamEvent)) -> bool {
        if self.error.is_some() || self.stopped || self.reply.done() {
            return true;
        }
        self.last_id = id;
        let result = self.decoder.step(id).and_then(|delta| {
            self.reply
                .push(id, delta.as_deref().unwrap_or_default())
                .map_err(Into::into)
        });
        match result {
            Ok(Some(span)) if span.channel == Channel::Content => {
                let chunk = self.stops.push(&span.text);
                self.stopped = chunk.stop;
                self.emit(chunk.emit, span.channel, emit);
            }
            Ok(Some(span)) => self.emit(span.text, span.channel, emit),
            Ok(None) => {}
            Err(error) => self.error = Some(error),
        }
        self.error.is_some() || self.stopped || self.reply.done()
    }

    pub fn finish(
        mut self,
        reason: FinishReason,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<TextLlmOutput> {
        if let Some(e) = self.error {
            return Err(e);
        }
        let tail = self.stops.flush();
        self.emit(tail, Channel::Content, emit);
        let mut out = self.reply.finish(reason)?;
        if self.stopped {
            if out.text != self.visible && self.constrained {
                return Err(ReplyError::Constraint.into());
            }
            out.text = self.visible;
            let last = Message::assistant(out.text.clone());
            if let Some(saved) = out.assistant_messages.last_mut().filter(|m| {
                m.role == crate::Role::Assistant && m.thinking.is_none() && m.tool_calls.is_empty()
            }) {
                *saved = last;
            } else {
                out.assistant_messages.push(last);
            }
        }
        Ok(out)
    }
}

/// A rewindable speculative sampler mask. The grammar only starts at a dedicated
/// MESSAGE ID closing a user-directed header. Keep token offsets for rollback
/// without replaying potentially very long reasoning and commentary.
pub struct Mask<'a> {
    tokenizer: &'a Tokenizer,
    accepted: Vec<u32>,
    answer_start: Option<usize>,
    json: JsonConstraint<'a>,
    all: Vec<bool>,
    packed: Vec<u32>,
}

impl<'a> Mask<'a> {
    /// Construct only for requests that specify a constraint.
    pub fn new(
        tokenizer: &'a Tokenizer,
        req: &'a TextLlmRequest,
        table: &'a ConstraintDecodeTable,
    ) -> Self {
        let constraint = req
            .constraint
            .as_ref()
            .expect("Glimmer Mask requires a constraint");
        Self {
            tokenizer,
            accepted: Vec::new(),
            answer_start: None,
            json: JsonConstraint::for_constraint(constraint, table, EOS_IDS),
            all: vec![true; super::VOCAB_SIZE],
            packed: vec![u32::MAX; super::VOCAB_SIZE.div_ceil(32)],
        }
    }

    pub fn allowed(&mut self) -> &[bool] {
        if self.answer_start.is_some() {
            self.json.allowed()
        } else {
            &self.all
        }
    }

    pub fn allowed_packed_cached(&mut self, vocab: usize) -> (Cow<'_, [u32]>, Option<u64>, bool) {
        let (words, key, any) = if self.answer_start.is_some() {
            let (words, key, any) = self.json.allowed_packed_with_id();
            (words, Some(key), any)
        } else {
            (&self.packed[..], None, true)
        };
        if words.len() == vocab.div_ceil(32) && vocab.is_multiple_of(32) {
            return (Cow::Borrowed(words), key, any);
        }
        let mut padded = words.to_vec();
        padded.resize(vocab.div_ceil(32), 0);
        let rem = vocab % 32;
        if rem != 0 {
            padded[vocab / 32] &= (1 << rem) - 1;
        }
        let any = padded.iter().any(|&word| word != 0);
        (Cow::Owned(padded), key, any)
    }

    pub fn accept(&mut self, token: i32) {
        let token = token as u32;
        if self.answer_start.is_some() {
            self.json.accept(token);
        } else if token == MESSAGE {
            let start = self
                .accepted
                .iter()
                .rposition(|&id| id == START)
                .map_or(0, |i| i + 1);
            let header = self.tokenizer.decode(&self.accepted[start..], false);
            if header
                .as_deref()
                .is_ok_and(|raw| super::reply::recipient(raw) == Ok("user"))
            {
                self.answer_start = Some(self.accepted.len() + 1);
            }
        }
        self.accepted.push(token);
    }

    pub fn checkpoint(&self) -> usize {
        self.accepted.len()
    }

    pub fn rewind(&mut self, checkpoint: usize) {
        if checkpoint >= self.accepted.len() {
            return;
        }
        self.accepted.truncate(checkpoint);
        if let Some(start) = self.answer_start {
            self.json.restart();
            if let Some(answer) = self.accepted.get(start..) {
                for &token in answer {
                    self.json.accept(token);
                }
            } else {
                self.answer_start = None;
            }
        }
    }

    pub fn forced_tokens(&mut self, max_len: usize) -> Vec<i32> {
        if self.answer_start.is_some() {
            self.json.forced_tokens(max_len)
        } else {
            Vec::new()
        }
    }
}
