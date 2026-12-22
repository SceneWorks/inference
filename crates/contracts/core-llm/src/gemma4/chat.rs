//! Gemma 4's canonical chat format (`google/gemma-4-31B-it` / `google/gemma-4-26B-A4B-it`
//! `chat_template.jinja`, published 2026-07-09).
//!
//! Format control markers (`<bos>`, `<|turn>`, `<turn|>`, `<|think|>`, `<|channel>`,
//! `<channel|>`, `<|tool>`, `<tool|>`, `<|tool_call>`, `<tool_call|>`, `<|tool_response>`,
//! `<tool_response|>`, `<|"|>`, `<|image|>`, `<|video|>`, `<|audio|>`) are emitted as
//! [`PromptSegment::control`], while message text, tool arguments, tool schemas, and tool
//! responses are emitted as [`PromptSegment::data`]. When encoded via
//! [`Tokenizer::encode_segments`](crate::Tokenizer::encode_segments), user/message text that spells
//! a control token such as `<|think|>` or `<end_of_turn>` stays ordinary text tokens.

use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::message::{Content, Message, Role};
use crate::template::{
    format_python_f64, is_python_space, ChatTemplate, PromptSegment, RenderOptions,
};
use crate::tool::{ToolCall, ToolSpec};

/// Renders Gemma 4 conversations byte-identical to `google/gemma-4-31B-it`'s `chat_template.jinja`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gemma4ChatTemplate;

impl Gemma4ChatTemplate {
    /// Construct a Gemma 4 chat-template renderer.
    pub const fn new() -> Self {
        Self
    }
}

impl ChatTemplate for Gemma4ChatTemplate {
    fn supports_strict_tool_completion(&self) -> bool {
        true
    }

    fn render(&self, messages: &[Message], add_generation_prompt: bool) -> Result<String> {
        self.render_with(
            messages,
            &RenderOptions {
                add_generation_prompt,
                ..Default::default()
            },
        )
    }

    fn render_with(&self, messages: &[Message], opts: &RenderOptions<'_>) -> Result<String> {
        let segments = self.render_segments(messages, opts)?;
        Ok(segments.iter().map(|s| s.text.as_str()).collect())
    }

    fn render_segments(
        &self,
        messages: &[Message],
        opts: &RenderOptions<'_>,
    ) -> Result<Vec<PromptSegment>> {
        if let Some(effort) = opts.reasoning_effort {
            return Err(Error::InvalidRequest(format!(
                "Gemma 4 does not accept reasoning_effort `{}` (use enable_thinking)",
                effort.as_str()
            )));
        }

        let enable_thinking = opts.enable_thinking.unwrap_or(false);
        let preserve_thinking = opts.preserve_thinking.unwrap_or(false);

        let mut prompt = Prompt::default();
        prompt.control("<bos>");

        let mut prev_message_type: Option<PrevMessageType> = None;
        let has_leading_system = messages.first().is_some_and(|m| m.role == Role::System);
        let loop_messages = if enable_thinking || !opts.tools.is_empty() || has_leading_system {
            prompt.control("<|turn>system\n");
            if enable_thinking {
                prompt.control("<|think|>\n");
                prev_message_type = Some(PrevMessageType::Think);
            }
            let rest = if has_leading_system {
                render_leading_system(&mut prompt, &messages[0])?;
                &messages[1..]
            } else {
                messages
            };
            if !opts.tools.is_empty() {
                for tool in opts.tools {
                    prompt.control("<|tool>");
                    prompt.function_declaration(tool)?;
                    prompt.control("<tool|>");
                }
                prev_message_type = Some(PrevMessageType::Tool);
            }
            prompt.control("<turn|>\n");
            rest
        } else {
            messages
        };

        let last_user_idx = loop_messages.iter().rposition(|m| m.role == Role::User);
        let mut prev_non_tool_role: Option<Role> = None;

        for (idx, message) in loop_messages.iter().enumerate() {
            if message.role == Role::Tool {
                continue;
            }
            prev_message_type = None;
            let role_tag = match message.role {
                Role::Assistant => "model",
                Role::System => "system",
                Role::User => "user",
                Role::Developer | Role::Commentary => {
                    return Err(crate::Error::Unsupported(format!(
                        "Gemma4 role {:?}",
                        message.role
                    )))
                }
                Role::Tool => unreachable!(),
            };
            let continue_same_model_turn =
                message.role == Role::Assistant && prev_non_tool_role == Some(Role::Assistant);
            if !continue_same_model_turn {
                prompt.control(format!("<|turn>{role_tag}\n"));
            }

            let thinking_gate = last_user_idx.is_none_or(|u| idx > u)
                || (preserve_thinking && !message.tool_calls.is_empty());
            if let Some(thinking) = message.thinking.as_deref().filter(|t| !t.is_empty()) {
                if thinking_gate {
                    prompt.control("<|channel>thought\n");
                    prompt.data(thinking);
                    prompt.control("\n<channel|>");
                }
            }

            if !message.tool_calls.is_empty() {
                for call in &message.tool_calls {
                    prompt.tool_call(call)?;
                }
                prev_message_type = Some(PrevMessageType::ToolCall);
            }

            let mut tr_out = false;
            if !message.tool_calls.is_empty() {
                for follow in &loop_messages[idx + 1..] {
                    if follow.role != Role::Tool {
                        break;
                    }
                    // Matches Jinja's `tc.get('id') == follow.get('tool_call_id')` when neither
                    // carries an id (`None == None` resolves to the last call name).
                    let tool_name = message
                        .tool_calls
                        .last()
                        .map_or("unknown", |tc| tc.name.as_str());
                    prompt.tool_response(tool_name, follow)?;
                    tr_out = true;
                    prev_message_type = Some(PrevMessageType::ToolResponse);
                }
            }

            let has_content = prompt.message_content(message)?;
            if has_content {
                // Content following tool calls or tool responses completes that phase so
                // end-of-turn framing closes cleanly instead of leaving `<|tool_response>` open or
                // omitting `<|turn>model\n` before `<|channel>thought\n`.
                prev_message_type = None;
            }
            let next_nt_role = loop_messages[idx + 1..]
                .iter()
                .find(|m| m.role != Role::Tool)
                .map(|m| m.role);
            let continues_into_next = message.role == Role::Assistant
                && next_nt_role == Some(Role::Assistant)
                && (message.tool_calls.is_empty() || tr_out);

            if prev_message_type == Some(PrevMessageType::ToolCall) && !tr_out {
                prompt.control("<|tool_response>");
            } else if continues_into_next {
                // Intentionally stays open for the consecutive assistant message.
            } else if !(tr_out && !has_content && next_nt_role.is_none()) {
                prompt.control("<turn|>\n");
            }

            prev_non_tool_role = Some(message.role);
        }

        if opts.add_generation_prompt {
            if prev_message_type != Some(PrevMessageType::ToolResponse)
                && prev_message_type != Some(PrevMessageType::ToolCall)
            {
                prompt.control("<|turn>model\n");
                if !enable_thinking {
                    prompt.control("<|channel>thought\n<channel|>");
                }
            } else if prev_message_type == Some(PrevMessageType::ToolResponse) && enable_thinking {
                prompt.control("<|channel>thought\n");
            }
        }

        Ok(prompt.segments)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrevMessageType {
    Think,
    Tool,
    ToolCall,
    ToolResponse,
}

fn render_leading_system(prompt: &mut Prompt, message: &Message) -> Result<()> {
    for part in &message.content {
        if !matches!(part, Content::Text(_)) {
            return Err(Error::Unsupported(
                "Gemma 4 leading system turn supports text only".into(),
            ));
        }
    }
    if message.content.len() <= 1 {
        prompt.data(message.text_content().trim_matches(is_python_space));
    } else {
        for part in &message.content {
            if let Content::Text(text) = part {
                prompt.data(text.trim_matches(is_python_space));
                prompt.data(" ");
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct Prompt {
    segments: Vec<PromptSegment>,
}

impl Prompt {
    fn push(&mut self, control: bool, text: impl AsRef<str>) {
        let text = text.as_ref();
        if text.is_empty() {
            return;
        }
        if let Some(last) = self.segments.last_mut().filter(|s| s.control == control) {
            last.text.push_str(text);
        } else {
            self.segments.push(PromptSegment {
                text: text.to_string(),
                control,
            });
        }
    }

    fn control(&mut self, text: impl AsRef<str>) {
        self.push(true, text);
    }

    fn data(&mut self, text: impl AsRef<str>) {
        self.push(false, text);
    }

    fn escaped_str(&mut self, text: &str) {
        self.control("<|\"|>");
        self.data(text);
        self.control("<|\"|>");
    }

    fn message_content(&mut self, message: &Message) -> Result<bool> {
        let mut emitted = String::new();
        let is_model = message.role == Role::Assistant;
        for part in &message.content {
            match part {
                Content::Text(text) => {
                    let rendered = if is_model {
                        strip_thinking(text)
                    } else {
                        text.trim_matches(is_python_space).to_string()
                    };
                    if !rendered.is_empty() {
                        self.data(&rendered);
                        emitted.push_str(&rendered);
                    }
                }
                Content::Image(_) => {
                    self.control("<|image|>");
                    emitted.push_str("<|image|>");
                }
                Content::Audio(_) => {
                    self.control("<|audio|>");
                    emitted.push_str("<|audio|>");
                }
                Content::Video(_) => {
                    self.control("<|video|>");
                    emitted.push_str("<|video|>");
                }
            }
        }
        Ok(!emitted.trim_matches(is_python_space).is_empty())
    }

    fn tool_call(&mut self, call: &ToolCall) -> Result<()> {
        self.control("<|tool_call>");
        self.data("call:");
        self.data(&call.name);
        self.data("{");
        let mut sorted: Vec<(&str, &Value)> = call
            .arguments
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        dictsort_pairs(&mut sorted);
        for (i, (key, value)) in sorted.into_iter().enumerate() {
            if i > 0 {
                self.data(",");
            }
            self.data(key);
            self.data(":");
            self.format_argument(value, false)?;
        }
        self.data("}");
        self.control("<tool_call|>");
        Ok(())
    }

    fn tool_response(&mut self, tool_name: &str, message: &Message) -> Result<()> {
        let body = message.text_content();
        self.control("<|tool_response>");
        self.data("response:");
        self.data(tool_name);
        self.data("{value:");
        self.escaped_str(&body);
        self.data("}");
        self.control("<tool_response|>");
        for part in &message.content {
            match part {
                Content::Text(_) => {}
                Content::Image(_) => self.control("<|image|>"),
                Content::Audio(_) => self.control("<|audio|>"),
                Content::Video(_) => self.control("<|video|>"),
            }
        }
        Ok(())
    }

    fn function_declaration(&mut self, tool: &ToolSpec) -> Result<()> {
        self.data("declaration:");
        self.data(&tool.name);
        self.data("{description:");
        self.escaped_str(&tool.description);

        if is_truthy(&tool.parameters) {
            let params = tool.parameters.as_object().ok_or_else(|| {
                Error::InvalidRequest(format!(
                    "Gemma 4 tool `{}` parameters must be a JSON object",
                    tool.name
                ))
            })?;
            self.data(",parameters:{");
            let mut needs_comma = false;
            if let Some(props) = params.get("properties").filter(|v| is_truthy(v)) {
                let props_map = props.as_object().ok_or_else(|| {
                    Error::InvalidRequest(format!(
                        "Gemma 4 tool `{}` parameters.properties must be a JSON object",
                        tool.name
                    ))
                })?;
                self.data("properties:{");
                self.format_parameters(props_map, false)?;
                self.data("}");
                needs_comma = true;
            }
            if let Some(required) = params.get("required").filter(|v| is_truthy(v)) {
                if needs_comma {
                    self.data(",");
                }
                self.format_required_list(required)?;
                needs_comma = true;
            }
            if let Some(ty) = params.get("type").filter(|v| is_truthy(v)) {
                if needs_comma {
                    self.data(",");
                }
                let ty = value_as_upper_string(ty)?;
                self.data("type:");
                self.escaped_str(&ty);
            }
            self.data("}");
        }
        self.data("}");
        Ok(())
    }

    fn format_required_list(&mut self, value: &Value) -> Result<()> {
        let items = value.as_array().ok_or_else(|| {
            Error::InvalidRequest("Gemma 4 tool schema `required` must be an array".into())
        })?;
        self.data("required:[");
        for (i, item) in items.iter().enumerate() {
            let s = item.as_str().ok_or_else(|| {
                Error::InvalidRequest(
                    "Gemma 4 tool schema `required` entries must be strings".into(),
                )
            })?;
            self.escaped_str(s);
            if i + 1 < items.len() {
                self.data(",");
            }
        }
        self.data("]");
        Ok(())
    }

    fn format_parameters(&mut self, props: &Map<String, Value>, filter_keys: bool) -> Result<()> {
        const STANDARD_KEYS: [&str; 5] =
            ["description", "type", "properties", "required", "nullable"];

        let mut sorted: Vec<(&str, &Value)> = props.iter().map(|(k, v)| (k.as_str(), v)).collect();
        dictsort_pairs(&mut sorted);

        let mut found_first = false;
        for (key, value) in sorted {
            if filter_keys && STANDARD_KEYS.contains(&key) {
                continue;
            }
            if found_first {
                self.data(",");
            }
            found_first = true;
            self.data(key);
            self.data(":{");
            let mut add_comma = false;
            let obj = value.as_object();

            if let Some(desc) = obj
                .and_then(|m| m.get("description"))
                .filter(|v| is_truthy(v))
            {
                self.data("description:");
                self.escaped_str(&value_as_string(desc)?);
                add_comma = true;
            }

            let upper_ty = obj
                .and_then(|m| m.get("type"))
                .and_then(Value::as_str)
                .map(str::to_uppercase)
                .unwrap_or_default();

            if upper_ty == "STRING" {
                if let Some(enum_val) = obj.and_then(|m| m.get("enum")).filter(|v| is_truthy(v)) {
                    comma_or_mark(self, &mut add_comma);
                    self.data("enum:");
                    self.format_argument(enum_val, true)?;
                }
            } else if upper_ty == "ARRAY" {
                if let Some(items) = obj
                    .and_then(|m| m.get("items"))
                    .and_then(Value::as_object)
                    .filter(|m| !m.is_empty())
                {
                    comma_or_mark(self, &mut add_comma);
                    self.data("items:{");
                    let mut item_entries: Vec<(&str, &Value)> =
                        items.iter().map(|(k, v)| (k.as_str(), v)).collect();
                    dictsort_pairs(&mut item_entries);
                    let mut item_first = false;
                    for (item_key, item_val) in item_entries {
                        if item_val.is_null() {
                            continue;
                        }
                        if item_first {
                            self.data(",");
                        }
                        item_first = true;
                        match item_key {
                            "properties" => {
                                self.data("properties:{");
                                if let Some(sub) = item_val.as_object() {
                                    self.format_parameters(sub, false)?;
                                }
                                self.data("}");
                            }
                            "required" => {
                                self.format_required_list(item_val)?;
                            }
                            "type" => {
                                self.data("type:");
                                if let Some(s) = item_val.as_str() {
                                    self.escaped_str(&s.to_uppercase());
                                } else if let Some(arr) = item_val.as_array() {
                                    let mapped: Value = Value::Array(
                                        arr.iter()
                                            .map(|v| match v.as_str() {
                                                Some(s) => Value::String(s.to_uppercase()),
                                                None => v.clone(),
                                            })
                                            .collect(),
                                    );
                                    self.format_argument(&mapped, true)?;
                                } else {
                                    self.format_argument(item_val, true)?;
                                }
                            }
                            _ => {
                                self.data(item_key);
                                self.data(":");
                                self.format_argument(item_val, true)?;
                            }
                        }
                    }
                    self.data("}");
                }
            }

            if obj.and_then(|m| m.get("nullable")).is_some_and(is_truthy) {
                comma_or_mark(self, &mut add_comma);
                self.data("nullable:true");
            }

            if upper_ty == "OBJECT" {
                if let Some(sub) = obj
                    .and_then(|m| m.get("properties"))
                    .and_then(Value::as_object)
                {
                    comma_or_mark(self, &mut add_comma);
                    self.data("properties:{");
                    self.format_parameters(sub, false)?;
                    self.data("}");
                } else if let Some(sub) = obj {
                    comma_or_mark(self, &mut add_comma);
                    self.data("properties:{");
                    self.format_parameters(sub, true)?;
                    self.data("}");
                }
                if let Some(req) = obj.and_then(|m| m.get("required")).filter(|v| is_truthy(v)) {
                    comma_or_mark(self, &mut add_comma);
                    self.format_required_list(req)?;
                }
            }

            comma_or_mark(self, &mut add_comma);
            self.data("type:");
            self.escaped_str(&upper_ty);
            self.data("}");
        }
        Ok(())
    }

    fn format_argument(&mut self, arg: &Value, escape_keys: bool) -> Result<()> {
        match arg {
            Value::Null => self.data("null"),
            Value::String(s) => self.escaped_str(s),
            Value::Bool(b) => self.data(if *b { "true" } else { "false" }),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    self.data(i.to_string());
                } else if let Some(u) = n.as_u64() {
                    self.data(u.to_string());
                } else if let Some(f) = n.as_f64() {
                    let mut buf = String::new();
                    format_python_f64(&mut buf, f);
                    self.data(buf);
                }
            }
            Value::Object(map) => {
                self.data("{");
                let mut sorted: Vec<(&str, &Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                dictsort_pairs(&mut sorted);
                for (i, (k, v)) in sorted.into_iter().enumerate() {
                    if i > 0 {
                        self.data(",");
                    }
                    if escape_keys {
                        self.escaped_str(k);
                    } else {
                        self.data(k);
                    }
                    self.data(":");
                    self.format_argument(v, escape_keys)?;
                }
                self.data("}");
            }
            Value::Array(arr) => {
                self.data("[");
                for (i, item) in arr.iter().enumerate() {
                    self.format_argument(item, escape_keys)?;
                    if i + 1 < arr.len() {
                        self.data(",");
                    }
                }
                self.data("]");
            }
        }
        Ok(())
    }
}

fn comma_or_mark(prompt: &mut Prompt, add_comma: &mut bool) {
    if *add_comma {
        prompt.data(",");
    } else {
        *add_comma = true;
    }
}

/// Jinja2 `dictsort` default ordering (`case_sensitive=False`): case-folded key first, raw key to break ties.
fn dictsort_pairs(entries: &mut [(&str, &Value)]) {
    entries.sort_by(|(a, _), (b, _)| {
        a.to_lowercase()
            .cmp(&b.to_lowercase())
            .then_with(|| a.cmp(b))
    });
}

fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn value_as_string(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Bool(true) => Ok("True".into()),
        Value::Bool(false) => Ok("False".into()),
        Value::Number(n) => {
            if let Some(f) = n
                .as_f64()
                .filter(|_| n.as_i64().is_none() && n.as_u64().is_none())
            {
                let mut s = String::new();
                format_python_f64(&mut s, f);
                Ok(s)
            } else {
                Ok(n.to_string())
            }
        }
        _ => {
            let mut s = String::new();
            let _ = write!(s, "{v}");
            Ok(s)
        }
    }
}

fn value_as_upper_string(v: &Value) -> Result<String> {
    Ok(value_as_string(v)?.to_uppercase())
}

/// Matches `chat_template.jinja`'s `strip_thinking(text)`: strips `<|channel>...<channel|>` spans
/// and trims Python whitespace.
fn strip_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("<channel|>") {
        if let Some((prefix, _)) = part.split_once("<|channel>") {
            result.push_str(prefix);
        } else {
            result.push_str(part);
        }
    }
    result.trim_matches(is_python_space).to_string()
}
