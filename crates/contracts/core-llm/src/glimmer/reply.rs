use super::{EOM, EOS_IDS, EOT, MESSAGE, START};
use crate::tool::{schema_type, typed_value};
use crate::{
    Channel, Constraint, ConstraintDecodeTable, FinishReason, JsonConstraint, TextLlmOutput,
    ThinkingSpan, ToolCall, ToolSpec,
};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ReplyError {
    #[error("Glimmer malformed assistant message")]
    Framing,
    #[error("Glimmer malformed or unoffered tool call")]
    MalformedCall,
    #[error("Glimmer incomplete tool turn")]
    IncompleteCall,
    #[error("Glimmer invalid or incomplete constrained answer")]
    Constraint,
}

impl From<ReplyError> for crate::Error {
    fn from(e: ReplyError) -> Self {
        Self::Backend(Box::new(e))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase<'a> {
    Header,
    Text(Channel),
    Invoke(&'a str),
    Next,
    Done,
}

/// Consume every sampled ID including EOS and EOT, using incremental decode
/// with special tokens retained. Only *dedicated IDs* change recipient. A
/// literal marker encoded as ordinary text remains part of the current body.
pub struct Reply<'a> {
    tools: &'a [ToolSpec],
    phase: Phase<'a>,
    header: String,
    body: String,
    output: TextLlmOutput,
    error: Option<ReplyError>,
    constraint: Option<JsonConstraint<'a>>,
}

impl<'a> Reply<'a> {
    pub fn new(tools: &'a [ToolSpec]) -> Self {
        Self {
            tools,
            phase: Phase::Header,
            header: String::new(),
            body: String::new(),
            output: TextLlmOutput::default(),
            error: None,
            constraint: None,
        }
    }

    pub fn constrained(
        mut self,
        constraint: &Constraint,
        table: &'a ConstraintDecodeTable,
    ) -> Self {
        self.constraint = Some(JsonConstraint::for_constraint(constraint, table, EOS_IDS));
        self
    }

    /// Apply the ordinary shared JSON mask only after the final-answer header.
    /// Reasoning, commentary, tool calls and their framing are unconstrained.
    pub fn mask(&mut self) -> Option<&mut JsonConstraint<'a>> {
        if self.phase == Phase::Text(Channel::Content) {
            self.constraint.as_mut()
        } else {
            None
        }
    }

    pub fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    pub fn push(&mut self, id: u32, delta: &str) -> Result<Option<ThinkingSpan>, ReplyError> {
        if let Some(err) = self.error {
            return Err(err);
        }
        let result = self.advance(id, delta);
        if let Err(err) = result {
            self.error = Some(err);
            self.output.tool_calls.clear();
        }
        result
    }

    fn advance(&mut self, id: u32, delta: &str) -> Result<Option<ThinkingSpan>, ReplyError> {
        use ReplyError::*;
        if self.done() {
            return Err(Framing);
        }
        if id == START && self.phase == Phase::Next {
            self.phase = Phase::Header;
            return Ok(None);
        }
        if id == MESSAGE && self.phase == Phase::Header {
            let raw = self
                .header
                .strip_prefix("assistant")
                .unwrap_or(&self.header)
                .trim_start();
            let recipient = if raw.is_empty() {
                "self"
            } else {
                raw.strip_prefix("to=").ok_or(Framing)?
            };
            self.phase = match recipient {
                "self" => Phase::Text(Channel::Thinking),
                "commentary" => Phase::Text(Channel::Commentary),
                "user" => Phase::Text(Channel::Content),
                "developer" => return Err(Framing),
                name if name == "tool" || self.tools.iter().any(|t| t.name == name) => {
                    Phase::Invoke(
                        self.tools
                            .iter()
                            .find(|t| t.name == name)
                            .map_or("tool", |t| t.name.as_str()),
                    )
                }
                _ => return Err(MalformedCall),
            };
            self.header.clear();
            return Ok(None);
        }
        if id == EOM || EOS_IDS.contains(&id) {
            match self.phase {
                Phase::Invoke(recipient) => {
                    if id != EOT && id != EOM {
                        return Err(IncompleteCall);
                    }
                    self.output
                        .tool_calls
                        .push(parse_atem(&self.body, recipient, self.tools).ok_or(MalformedCall)?);
                    self.body.clear();
                }
                Phase::Text(Channel::Content) => {
                    if id == EOM {
                        return Err(Framing);
                    }
                    if self.constraint.as_ref().is_some_and(|m| !m.can_stop()) {
                        return Err(Constraint);
                    }
                }
                Phase::Text(_) if id == EOM => {}
                _ => return Err(Framing),
            }
            self.phase = if id == EOM { Phase::Next } else { Phase::Done };
            return Ok(None);
        }
        if id >= 200000 {
            return Err(Framing);
        }
        match self.phase {
            Phase::Header => self.header.push_str(delta),
            Phase::Invoke(_) => self.body.push_str(delta),
            Phase::Text(channel) => {
                match channel {
                    Channel::Content => {
                        if let Some(mask) = self.mask() {
                            if mask
                                .allowed_packed()
                                .get(id as usize / 32)
                                .is_none_or(|word| word & (1 << (id % 32)) == 0)
                            {
                                return Err(Constraint);
                            }
                            mask.accept(id);
                        }
                        self.output.text.push_str(delta);
                    }
                    Channel::Commentary => self
                        .output
                        .commentary
                        .get_or_insert_default()
                        .push_str(delta),
                    Channel::Thinking => {
                        self.output.thinking.get_or_insert_default().push_str(delta)
                    }
                }
                if !delta.is_empty() {
                    return Ok(Some(ThinkingSpan {
                        channel,
                        text: delta.into(),
                    }));
                }
            }
            Phase::Next | Phase::Done => return Err(Framing),
        }
        Ok(None)
    }

    /// Never release a partial batch, even if an earlier parallel call closed.
    pub fn finish(mut self, reason: FinishReason) -> Result<TextLlmOutput, ReplyError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if self.phase == Phase::Header
            && self.header.contains("to=")
            && !["to=self", "to=commentary", "to=user"]
                .iter()
                .any(|r| self.header.ends_with(r))
        {
            return Err(ReplyError::IncompleteCall);
        }
        if (!self.done() || reason != FinishReason::Stop)
            && (matches!(self.phase, Phase::Invoke(_)) || !self.output.tool_calls.is_empty())
        {
            return Err(ReplyError::IncompleteCall);
        }
        if self.constraint.is_some()
            && self.output.tool_calls.is_empty()
            && !self.constraint.as_ref().is_some_and(|m| m.can_stop())
            && reason != FinishReason::Cancelled
        {
            return Err(ReplyError::Constraint);
        }
        if reason == FinishReason::Stop
            && !self.done()
            && self.phase != Phase::Text(Channel::Content)
        {
            return Err(ReplyError::Framing);
        }
        self.output.finish_reason = Some(reason);
        Ok(self.output)
    }
}

/// ATEM is not XML. In particular, parameter values may contain bare "&",
/// quotes, '<' and newlines. Decode entities only in quoted attribute names.
fn attribute<'a>(text: &'a str, open: &str) -> Option<(String, &'a str)> {
    let (name, rest) = text.trim_start().strip_prefix(open)?.split_once("\">")?;
    if name.is_empty() || name.contains(['"', '<', '>', '\r', '\n']) {
        return None;
    }
    Some((
        name.replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&"),
        rest,
    ))
}

fn parse_atem(body: &str, recipient: &str, tools: &[ToolSpec]) -> Option<ToolCall> {
    let inner = body
        .trim()
        .strip_prefix("<atem:function_calls>")?
        .strip_suffix("</atem:function_calls>")?
        .trim();
    let (name, args) = attribute(inner, "<atem:invoke name=\"")?;
    if recipient != "tool" && recipient != name {
        return None;
    }
    let tool = tools.iter().find(|t| t.name == name)?;
    let mut args = args.trim_end().strip_suffix("</atem:invoke>")?.trim();
    let mut values = Map::new();
    while !args.is_empty() {
        let (key, rest) = attribute(args, "<atem:parameter name=\"")?;
        let (raw, tail) = rest.split_once("</atem:parameter>")?;
        if values.contains_key(&key) || raw.contains("<atem:") || raw.contains("</atem:") {
            return None;
        }
        let schema = &tool.parameters["properties"][&key];
        let ty = schema_type(schema);
        // The publisher adds additionalProperties=false when omitted.
        if schema.is_null() && tool.parameters["additionalProperties"] != true {
            return None;
        }
        let value = match ty.as_deref() {
            Some("string") => Value::String(raw.to_owned()),
            None => typed_value(raw, None).unwrap_or_else(|| Value::String(raw.to_owned())),
            ty => typed_value(raw, ty)?,
        };
        values.insert(key, value);
        args = tail.trim_start();
    }
    if let Some(required) = tool.parameters["required"].as_array() {
        for key in required {
            if !values.contains_key(key.as_str()?) {
                return None;
            }
        }
    }
    Some(ToolCall::new(name, values))
}
