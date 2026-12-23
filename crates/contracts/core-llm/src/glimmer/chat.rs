use super::{capabilities, Prompt};
use crate::{
    ChatTemplate, Constraint, Content, Error, JinjaChatTemplate, Message, RenderOptions, Result,
    Role, TextLlmRequest, Tokenizer, ToolCall,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{self, Write};

pub const TOKENIZER_SHA256: &str =
    "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d";
pub const TEMPLATE_SHA256: &str =
    "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3";
pub const TOKENIZER_CONFIG_SHA256: &str =
    "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f";

/// All tiers use the same tokenizer. Verify and parse the same bytes so a
/// changed vocabulary cannot reinterpret a structural ID as ordinary data.
pub fn load_tokenizer(dir: &std::path::Path) -> Result<Tokenizer> {
    Tokenizer::from_pinned_file(&dir.join("tokenizer.json"), TOKENIZER_SHA256)
}

/// Match transformers' tojson: UTF-8, insertion order and Python separators.
struct Separators;
impl serde_json::ser::Formatter for Separators {
    fn write_f64<W: ?Sized + Write>(&mut self, w: &mut W, value: f64) -> io::Result<()> {
        // Python prints a sign and at least two digits in scientific exponents.
        let digits = format!("{value:?}");
        if let Some((fraction, exponent)) = digits.split_once('e') {
            let exponent: i32 = exponent.parse().expect("Rust float exponent");
            write!(w, "{fraction}e{exponent:+03}")
        } else {
            w.write_all(digits.as_bytes())
        }
    }
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

fn to_json(value: minijinja::Value) -> std::result::Result<String, minijinja::Error> {
    let mut bytes = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, Separators,
        ))
        .map_err(|err| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err.to_string())
        })?;
    Ok(String::from_utf8(bytes).expect("JSON is UTF-8"))
}

fn history(messages: &[Message], require_results: bool) -> Result<Vec<Value>> {
    let mut pending = VecDeque::new();
    let mut result = Vec::with_capacity(messages.len());
    for m in messages {
        let intermediate = m.role == Role::Commentary
            || (m.role == Role::Assistant
                && (!m.tool_calls.is_empty()
                    || (m.thinking.is_some()
                        && m.content
                            .iter()
                            .all(|p| matches!(p, Content::Text(t) if t.is_empty())))));
        if !pending.is_empty() && m.role != Role::Tool && !intermediate {
            return Err(Error::InvalidRequest(
                "Glimmer missing ordered tool result".into(),
            ));
        }
        if m.role != Role::Assistant && (!m.tool_calls.is_empty() || m.thinking.is_some()) {
            return Err(Error::InvalidRequest(
                "Glimmer tool calls and reasoning require an assistant message".into(),
            ));
        }
        let mut content = Vec::new();
        // Escape adjacent text parts as a unit: a control sequence can straddle parts.
        let mut parts = m.content.iter().peekable();
        while let Some(part) = parts.next() {
            content.push(match part {
                Content::Text(text) => {
                    let mut text = text.clone();
                    while let Some(Content::Text(next)) = parts.peek() {
                        text.push_str(next);
                        parts.next();
                    }
                    json!({"type":"text","text":text})
                }
                Content::Image(_) => json!({"type":"image"}),
                Content::Video(_) => json!({"type":"video"}),
                Content::Audio(_) => return Err(Error::Unsupported("Glimmer audio".into())),
            });
        }
        let mut entry = json!({"role":m.role.as_str(),"content":content});
        match m.role {
            Role::Commentary => entry["recipient"] = json!("commentary"),
            Role::Assistant => {
                if let Some(reasoning) = &m.thinking {
                    entry["reasoning_content"] = json!(reasoning);
                }
                if !m.tool_calls.is_empty() {
                    pending.extend(m.tool_calls.iter().map(|c| c.name.as_str()));
                    entry["tool_calls"] = Value::Array(
                        m.tool_calls
                            .iter()
                            .map(ToolCall::to_template_json)
                            .collect(),
                    );
                }
            }
            Role::Tool => {
                let name = pending
                    .pop_front()
                    .ok_or_else(|| Error::InvalidRequest("Glimmer orphan tool result".into()))?;
                entry["name"] = json!(name);
            }
            Role::System | Role::Developer | Role::User => {}
        }
        result.push(entry);
    }
    if require_results && !pending.is_empty() {
        return Err(Error::InvalidRequest("Glimmer missing tool results".into()));
    }
    Ok(result)
}

/// A generation and all of its prefix renders share one UTC date.
/// Use [`Chat::for_request`] for serving and [`Chat::with_date`] for replay.
#[derive(Clone, Debug)]
pub struct Chat {
    template: JinjaChatTemplate,
    date: String,
}

impl Default for Chat {
    fn default() -> Self {
        Self::new()
    }
}
impl Chat {
    pub(crate) fn native_source() -> String {
        // MiniJinja needs parentheses around conditional keyword values.
        // Drop transformers' training loss annotations while preserving
        // whitespace controls, macros and escaping rules.
        include_str!("chat_template.jinja")
            .replace(
                "namespace(name=tcid if tcid else '')",
                "namespace(name=(tcid if tcid else ''))",
            )
            // Scalar numeric ATEM arguments use Python str, which has the
            // same finite numeric representation as its JSON serializer.
            .replace(
                "{{- esc(v) -}}",
                "{{- esc(v | tojson) if v is number else esc(v) -}}",
            )
            .replace("{%- generation %}", "{#- generation #}")
            .replace("{%- endgeneration %}", "{#- endgeneration #}")
    }

    pub fn new() -> Self {
        let date = crate::template::strftime_now("%Y-%m-%d".into()).expect("UTC date");
        Self::with_date(&date.to_string()).expect("UTC date in YYYY-MM-DD format")
    }

    /// Honor a replay date only after verifying the complete renderer identity.
    /// Providers must use this same instance for encoding and policy observation.
    pub fn for_request(req: &TextLlmRequest) -> Result<Self> {
        match req
            .policy_trace_context
            .as_ref()
            .and_then(|ctx| ctx.template.as_ref())
        {
            Some(template) => Self::with_date(template.glimmer_date()?),
            None => Ok(Self::new()),
        }
    }

    /// Restore the UTC date that produced the original token sequence.
    pub fn with_date(date: &str) -> Result<Self> {
        Self::validate_date(date)?;
        let source = Self::native_source();
        Ok(Self {
            template: JinjaChatTemplate::with_tokens(
                source,
                "<|begin_of_text|>",
                "<|end_of_text|>",
            )
            .with_json_filter(to_json),
            date: date.into(),
        })
    }

    /// The UTC date used by encode() for this generation.
    pub fn date(&self) -> &str {
        &self.date
    }

    pub(crate) fn validate_date(date: &str) -> Result<()> {
        if date.len() != 10
            || !date.bytes().enumerate().all(|(i, c)| {
                if matches!(i, 4 | 7) {
                    c == b'-'
                } else {
                    c.is_ascii_digit()
                }
            })
        {
            return Err(Error::InvalidRequest(
                "Glimmer current_date requires YYYY-MM-DD".into(),
            ));
        }
        Ok(())
    }

    /// Structured publisher messages also support named / ID-linked tool
    /// results, user timestamps, namespace tools and deferred definitions.
    pub fn render_structured(
        &self,
        messages: &[Value],
        opts: &RenderOptions<'_>,
        tools: Option<&[Value]>,
        constraint: Option<&Constraint>,
    ) -> Result<String> {
        super::reply::compile_tools(opts.tools)?;
        if opts.enable_thinking == Some(false) || opts.preserve_thinking.is_some() {
            return Err(Error::InvalidRequest(
                "Glimmer reasoning and prior reasoning are always enabled".into(),
            ));
        }
        // The publisher escapes each part in isolation. Typed history above
        // coalesces consecutive text. For raw structured callers reject a
        // delimiter assembled across parts before template substitution.
        for message in messages {
            let mut trailing_angle = false;
            for part in message["content"].as_array().into_iter().flatten() {
                match part["type"].as_str() {
                    Some("text" | "input_text" | "output_text") => {
                        let text = part["text"].as_str().unwrap_or_default();
                        if trailing_angle && text.starts_with('|') {
                            return Err(Error::InvalidRequest(
                                "Glimmer split control sequence in raw message parts".into(),
                            ));
                        }
                        if !text.is_empty() {
                            trailing_angle = text.ends_with('<');
                        }
                    }
                    Some(
                        "image" | "input_image" | "image_url" | "video" | "input_video"
                        | "video_url",
                    ) => trailing_angle = false,
                    _ => return Err(Error::InvalidRequest("unknown Glimmer content type".into())),
                }
            }
        }
        let date = opts.date_string.unwrap_or(&self.date);
        Self::validate_date(date)?;
        let mut extra = vec![("current_date", json!(date))];
        if let Some(tools) = tools {
            if !opts.tools.is_empty() {
                return Err(Error::InvalidRequest(
                    "conflicting Glimmer tool lists".into(),
                ));
            }
            extra.push(("tools", json!(tools)));
        }
        if let Some(Constraint::JsonSchema(schema)) = constraint {
            extra.push((
                "response_format",
                json!({"type":"json_schema","json_schema":{"schema":schema.source()}}),
            ));
        }
        self.template.render_with_context(messages, opts, &extra)
    }

    pub fn encode<'a>(&self, req: &'a TextLlmRequest, tokenizer: &Tokenizer) -> Result<Prompt<'a>> {
        capabilities().validate_request("muse_glimmer", req)?;
        let opts = RenderOptions::generation()
            .with_reasoning_effort(req.reasoning_effort)
            .with_tools(&req.tools);
        let text = self.render_structured(
            &history(&req.messages, true)?,
            &opts,
            None,
            req.constraint.as_ref(),
        )?;
        Prompt::expand(req, tokenizer, &tokenizer.encode(&text, false)?)
    }
}

impl ChatTemplate for Chat {
    fn supports_strict_tool_completion(&self) -> bool {
        true
    }
    fn render(&self, messages: &[Message], add_generation_prompt: bool) -> Result<String> {
        self.render_with(
            messages,
            &RenderOptions {
                add_generation_prompt,
                ..RenderOptions::generation()
            },
        )
    }
    fn render_with(&self, messages: &[Message], opts: &RenderOptions<'_>) -> Result<String> {
        self.render_structured(
            &history(messages, opts.add_generation_prompt)?,
            opts,
            None,
            None,
        )
    }
}
