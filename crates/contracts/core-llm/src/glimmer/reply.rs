use super::{EOM, EOS_IDS, EOT, MESSAGE, START};
use crate::tool::{schema_type, typed_value};
use crate::{
    Channel, Constraint, ConstraintDecodeTable, FinishReason, JsonConstraint, JsonSchema, Message,
    Role, TextLlmOutput, ThinkingSpan, ToolCall, ToolSpec,
};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ReplyError {
    #[error("Glimmer unsupported tool schema")]
    UnsupportedToolSchema,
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

pub(super) fn recipient(header: &str) -> Result<&str, ReplyError> {
    let raw = header
        .strip_prefix("assistant")
        .unwrap_or(header)
        .trim_start();
    if raw.is_empty() {
        Ok("self")
    } else {
        raw.strip_prefix("to=").ok_or(ReplyError::Framing)
    }
}

/// Consume every sampled ID including EOS and EOT, using incremental decode
/// with special tokens retained. Only *dedicated IDs* change recipient. A
/// literal marker encoded as ordinary text remains part of the current body.
pub struct Reply<'a> {
    tools: &'a [ToolSpec],
    schemas: Vec<JsonSchema>,
    phase: Phase<'a>,
    header: String,
    body: String,
    output: TextLlmOutput,
    error: Option<ReplyError>,
    constraint: Option<JsonConstraint<'a>>,
}

impl<'a> Reply<'a> {
    pub fn new(tools: &'a [ToolSpec]) -> Self {
        let schemas = compile_tools(tools);
        Self {
            tools,
            error: schemas.as_ref().err().copied(),
            schemas: schemas.unwrap_or_default(),
            phase: Phase::Header,
            header: String::new(),
            body: String::new(),
            output: TextLlmOutput::default(),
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
        // DecodeStream can withhold a trailing replacement character until
        // the next token. A structural delta therefore includes any pending
        // text before its marker. Those earlier IDs already advanced the mask.
        let marker = match id {
            START => "<|start|>",
            MESSAGE => "<|message|>",
            EOM => "<|eom|>",
            EOT => "<|eot|>",
            200001 => "<|end_of_text|>",
            _ if id >= 200000 => return Err(Framing),
            _ => return self.append(Some(id), delta),
        };
        let buffered = if delta.is_empty() {
            ""
        } else {
            delta.strip_suffix(marker).ok_or(Framing)?
        };
        let span = if buffered.is_empty() {
            None
        } else {
            self.append(None, buffered)?
        };
        if id == START && self.phase == Phase::Next {
            self.phase = Phase::Header;
            return Ok(span);
        }
        if id == MESSAGE && self.phase == Phase::Header {
            let recipient = recipient(&self.header)?;
            self.phase = match recipient {
                "self" => Phase::Text(Channel::Thinking),
                "commentary" => Phase::Text(Channel::Commentary),
                "user" if self.output.tool_calls.is_empty() => Phase::Text(Channel::Content),
                "user" | "developer" => return Err(Framing),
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
            return Ok(span);
        }
        if id == EOM || EOS_IDS.contains(&id) {
            match self.phase {
                Phase::Invoke(recipient) => {
                    if id != EOT && id != EOM {
                        return Err(IncompleteCall);
                    }
                    let call = parse_atem(&self.body, recipient, self.tools, &self.schemas)
                        .ok_or(MalformedCall)?;
                    self.output
                        .assistant_messages
                        .push(Message::assistant("").with_tool_calls(vec![call.clone()]));
                    self.output.tool_calls.push(call);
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
            if let Phase::Text(channel) = self.phase {
                let text = std::mem::take(&mut self.body);
                self.output.assistant_messages.push(match channel {
                    Channel::Thinking => Message::assistant("").with_thinking(text),
                    Channel::Commentary => Message::text(Role::Commentary, text),
                    Channel::Content => Message::assistant(text),
                });
            }
            self.phase = if id == EOM { Phase::Next } else { Phase::Done };
            return Ok(span);
        }
        Err(Framing)
    }

    fn append(&mut self, id: Option<u32>, delta: &str) -> Result<Option<ThinkingSpan>, ReplyError> {
        use ReplyError::*;
        match self.phase {
            Phase::Header => self.header.push_str(delta),
            Phase::Invoke(_) => self.body.push_str(delta),
            Phase::Text(channel) => {
                self.body.push_str(delta);
                match channel {
                    Channel::Content => {
                        if let (Some(id), Some(mask)) = (id, self.mask()) {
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

fn parse_atem(
    body: &str,
    recipient: &str,
    tools: &[ToolSpec],
    schemas: &[JsonSchema],
) -> Option<ToolCall> {
    let inner = body
        .trim()
        .strip_prefix("<atem:function_calls>")?
        .strip_suffix("</atem:function_calls>")?
        .trim();
    let (name, args) = attribute(inner, "<atem:invoke name=\"")?;
    if recipient != "tool" && recipient != name {
        return None;
    }
    let (tool, compiled) = tools.iter().zip(schemas).find(|(t, _)| t.name == name)?;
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
        let value = if raw.trim() == "null" && allows_null(schema) {
            Value::Null
        } else {
            let parsed = match ty.as_deref() {
                Some("string") => None,
                Some("integer") => {
                    typed_value(raw, Some("integer")).or_else(|| typed_value(raw, None))
                }
                _ => typed_value(raw, None),
            };
            parsed.unwrap_or_else(|| Value::String(raw.to_owned()))
        };
        values.insert(key, value);
        args = tail.trim_start();
    }
    let arguments = Value::Object(values);
    let ordered = for_validation(&tool.parameters, &arguments, true)?;
    if !compiled.accepts(&ordered.to_string()) {
        return None;
    }
    let Value::Object(values) = arguments else {
        unreachable!()
    };
    Some(ToolCall::new(name, values))
}

fn allows_null(schema: &Value) -> bool {
    schema["type"] == "null"
        || schema["type"]
            .as_array()
            .is_some_and(|types| types.iter().any(|t| t == "null"))
        || ["anyOf", "oneOf"].iter().any(|key| {
            schema[key]
                .as_array()
                .is_some_and(|branches| branches.iter().any(allows_null))
        })
}

/// The publisher closes the top-level argument object unless the tool opts
/// out. Nested open objects may carry arbitrary undeclared properties. Validate
/// their declared properties through the shared closed-object grammar.
fn closed(schema: &Value) -> Result<JsonSchema, ReplyError> {
    fn prepare(node: &mut Value) {
        if node["type"] == "object"
            && node
                .get("additionalProperties")
                .is_none_or(Value::is_boolean)
        {
            node["additionalProperties"] = Value::Bool(false);
        }
        if let Some(properties) = node.get_mut("properties").and_then(Value::as_object_mut) {
            for child in properties.values_mut() {
                prepare(child);
            }
        }
        if let Some(items) = node.get_mut("items") {
            prepare(items);
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = node.get_mut(key).and_then(Value::as_array_mut) {
                for child in branches {
                    prepare(child);
                }
            }
        }
    }
    let mut schema = schema.clone();
    prepare(&mut schema);
    JsonSchema::compile(&schema).map_err(|_| ReplyError::UnsupportedToolSchema)
}

pub(super) fn compile_tools(tools: &[ToolSpec]) -> Result<Vec<JsonSchema>, ReplyError> {
    tools
        .iter()
        .map(|tool| {
            if tool.parameters == serde_json::json!({}) {
                return closed(&serde_json::json!({"type":"object"}));
            }
            if tool.parameters["type"] != "object" {
                return Err(ReplyError::UnsupportedToolSchema);
            }
            closed(&tool.parameters)
        })
        .collect()
}

/// JSON Schema decoding expects declaration order. Project a validation copy
/// without changing the arguments or their order for continuation.
fn for_validation(schema: &Value, value: &Value, root: bool) -> Option<Value> {
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema[key].as_array() {
            let mut valid = branches.iter().filter_map(|branch| {
                let ordered = for_validation(branch, value, false)?;
                closed(branch)
                    .ok()?
                    .accepts(&ordered.to_string())
                    .then_some(ordered)
            });
            let first = valid.next()?;
            if key == "oneOf" && valid.next().is_some() {
                return None;
            }
            return Some(first);
        }
    }
    match value {
        Value::Object(values) => {
            let properties = &schema["properties"];
            let allow_unknown = schema["additionalProperties"].as_bool().unwrap_or(!root);
            if !allow_unknown && values.keys().any(|key| properties.get(key).is_none()) {
                return None;
            }
            let mut ordered = Map::new();
            if let Some(props) = properties.as_object() {
                for (key, child) in props {
                    if let Some(v) = values.get(key) {
                        ordered.insert(key.clone(), for_validation(child, v, false)?);
                    }
                }
            }
            Some(Value::Object(ordered))
        }
        Value::Array(values) => values
            .iter()
            .map(|v| for_validation(&schema["items"], v, false))
            .collect::<Option<Vec<_>>>()
            .map(Value::Array),
        _ => Some(value.clone()),
    }
}
