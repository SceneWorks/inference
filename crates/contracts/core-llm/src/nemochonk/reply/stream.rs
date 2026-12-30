use crate::{Channel, Error, Result, StreamEvent, ToolCall, ToolCallCompletion, ToolSpec};

use super::super::chat::validate_name;
use super::super::tokenizer::{Tekken, ARGS, END_THINK, EOS, SPECIAL_COUNT, THINK, TOOL_CALLS};
use super::Reply;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Initial,
    Thinking,
    Answer,
    Name,
    Arguments,
    Done,
    Failed,
}

/// One generated assistant turn. The consumer gets incremental text and
/// reasoning, but receives all calls together only after the last call closes.
pub struct Stream<'a> {
    tokenizer: &'a Tekken,
    tools: &'a [ToolSpec],
    state: State,
    index: usize,
    pending: Vec<u8>,
    reply: Reply,
    function: String,
    arguments: String,
}

impl<'a> Stream<'a> {
    pub fn new(tokenizer: &'a Tekken, tools: &'a [ToolSpec]) -> Self {
        Self {
            tokenizer,
            tools,
            state: State::Initial,
            index: 0,
            pending: Vec::new(),
            reply: Reply::default(),
            function: String::new(),
            arguments: String::new(),
        }
    }

    /// Feed one ID, including EOS. A malformed transition poisons the entire
    /// group even if a caller accidentally ignores the error.
    pub fn push(&mut self, id: u32) -> Result<Option<StreamEvent>> {
        let result = self.consume(id);
        if result.is_err() {
            self.state = State::Failed;
        }
        self.index += 1;
        result
    }

    pub(crate) fn in_reasoning(&self) -> bool {
        self.state == State::Thinking
    }

    pub fn completion(&self) -> ToolCallCompletion {
        if matches!(self.state, State::Failed | State::Name | State::Arguments) {
            ToolCallCompletion::Incomplete
        } else {
            ToolCallCompletion::Complete
        }
    }

    /// A length boundary may interrupt reasoning, a UTF-8 sequence, or a
    /// parallel call group. Retain only complete text already streamed.
    pub(crate) fn truncate(mut self) -> Reply {
        self.reply.tool_calls.clear();
        self.reply.call_ids.clear();
        self.reply
    }

    pub fn finish(self) -> Result<Reply> {
        if self.completion() == ToolCallCompletion::Incomplete
            || self.state == State::Thinking
            || !self.pending.is_empty()
        {
            return Err(Error::InvalidRequest(
                "incomplete NemoChonk assistant output".into(),
            ));
        }
        Ok(self.reply)
    }

    fn consume(&mut self, id: u32) -> Result<Option<StreamEvent>> {
        use State::*;
        if matches!(self.state, Failed | Done) {
            return Err(Error::InvalidRequest(
                "token after terminal assistant state".into(),
            ));
        }
        if id >= SPECIAL_COUNT {
            return self.ordinary(id);
        }
        if !self.pending.is_empty() {
            return Err(Error::InvalidRequest(
                "special token interrupts UTF-8 character".into(),
            ));
        }
        self.state = match (self.state, id) {
            // Publisher MistralParser treats a repeated opener/closer as
            // idempotent. A native tool marker also closes open reasoning.
            (Initial | Answer | Thinking, THINK) => {
                self.reply.thinking.get_or_insert_with(String::new);
                Thinking
            }
            (Initial | Thinking | Answer, END_THINK) => Answer,
            (Initial | Answer | Thinking, TOOL_CALLS) => Name,
            (Name, ARGS) => {
                validate_name(&self.function)?;
                if self
                    .tools
                    .iter()
                    .filter(|tool| tool.name == self.function)
                    .count()
                    != 1
                {
                    return Err(Error::InvalidRequest("unknown or ambiguous tool".into()));
                }
                Arguments
            }
            (Arguments, TOOL_CALLS | EOS) => {
                self.close_call()?;
                if id == EOS {
                    Done
                } else {
                    Name
                }
            }
            (Initial | Answer, EOS) => Done,
            _ => {
                return Err(Error::InvalidRequest(format!(
                    "unexpected NemoChonk control ID {id}"
                )))
            }
        };
        Ok(None)
    }

    fn ordinary(&mut self, id: u32) -> Result<Option<StreamEvent>> {
        self.pending
            .extend_from_slice(self.tokenizer.token_bytes(id)?);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(text) => text.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => return Err(Error::InvalidRequest("invalid generated UTF-8".into())),
        };
        let part = std::str::from_utf8(&self.pending[..valid]).expect("validated prefix");
        let channel = match self.state {
            State::Initial | State::Answer => {
                self.state = State::Answer;
                self.reply.text.push_str(part);
                Some(Channel::Content)
            }
            State::Thinking => {
                self.reply
                    .thinking
                    .as_mut()
                    .expect("opened reasoning")
                    .push_str(part);
                Some(Channel::Thinking)
            }
            State::Name => {
                self.function.push_str(part);
                if self.function.len() > 64 {
                    return Err(Error::InvalidRequest(
                        "function name exceeds 64 bytes".into(),
                    ));
                }
                None
            }
            State::Arguments => {
                self.arguments.push_str(part);
                None
            }
            State::Done | State::Failed => unreachable!("terminal state checked before decoding"),
        };
        let event = channel.map(|channel| StreamEvent::Token {
            id,
            text: part.to_owned(),
            index: self.index,
            channel,
        });
        self.pending.drain(..valid);
        Ok(event)
    }

    fn close_call(&mut self) -> Result<()> {
        let invalid = || {
            Error::InvalidRequest(
                "tool arguments must be one complete object with unique keys".into(),
            )
        };
        // Value's default last-key-wins would change the requested action.
        crate::adapter::peft::check_unique(&self.arguments).map_err(|_| invalid())?;
        let arguments: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&self.arguments).map_err(|_| invalid())?;
        self.reply
            .tool_calls
            .push(ToolCall::new(std::mem::take(&mut self.function), arguments));
        // Mistral IDs identify parallel calls within one turn. Use deterministic
        // positions across cancellation/replay; IDs never enter the prompt.
        self.reply
            .call_ids
            .push(format!("{:09}", self.reply.tool_calls.len()));
        self.arguments.clear();
        Ok(())
    }
}
