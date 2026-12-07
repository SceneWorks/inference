//! Qwen4's chat format, following `encoding_qwen4.py` from the model repository.
//!
//! The reference writes a prompt as pieces: the format's own text, where control tokens are
//! recognised, and message text, where they are not. A message that contains `<|im_end|>` or
//! `<think>` therefore stays a message. [`Qwen4ChatTemplate::render_segments`] returns the same
//! pieces, and [`Tokenizer::encode_segments`] encodes each on its own.

use std::io;
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use crate::error::{Error, Result};
use crate::message::{merged_frame_timestamps, Content, Message, Role};
use crate::request::ReasoningEffort;
use crate::template::{ChatTemplate, PromptSegment, RenderOptions};
use crate::tokenizer::Tokenizer;
use crate::tool::{ToolCall, ToolSpec};

/// Control tokens a reply is split on. The published tokenizer flags them as special, which makes a
/// decode that skips special tokens drop them along with the turn markers.
const REPLY_MARKERS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// Load a Qwen4 snapshot's tokenizer. The official repository keeps the `tokenizer.json` this needs
/// in `tokenizer-compat/`; a repackaged snapshot may hold it at the root.
///
/// Decoding keeps `<think>`, `</think>`, `<tool_call>` and `</tool_call>` even when it skips special
/// tokens, as the Qwen3.5 tokenizer does, and [`Tokenizer::is_structural`] tells those tokens from
/// text that spells them.
pub fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let root = dir.join("tokenizer.json");
    let path = if root.is_file() {
        root
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    Tokenizer::from_file_with_markers(&path, &REPLY_MARKERS)
}

/// Renders Qwen4 prompts. Images and videos stay [`Content::Image`] and [`Content::Video`] blocks:
/// a placeholder written into message text would be encoded as text.
///
/// `xhigh`, `high` and `low` are the reasoning efforts, `high` being the default, and
/// `enable_thinking: Some(false)` turns thinking off. Any other combination is refused.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4ChatTemplate {
    temporal_patch_size: usize,
}

impl Qwen4ChatTemplate {
    /// `temporal_patch_size` is [`Qwen4Moe::temporal_patch_size`](super::Qwen4Moe).
    pub fn new(temporal_patch_size: usize) -> Self {
        Self {
            temporal_patch_size,
        }
    }
}

impl ChatTemplate for Qwen4ChatTemplate {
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
        let effort = effort(opts)?;
        let mut prompt = Prompt(Vec::new());

        // The effort is a system turn of its own, ahead of the caller's. It also carries the tools.
        prompt.control("<|im_start|>system\n");
        prompt.data(format!("Reasoning effort is set to {effort}."));
        if !opts.tools.is_empty() {
            prompt.control("\n\n");
            prompt.tools(opts.tools)?;
        }
        prompt.control("<|im_end|>\n");

        // Reasoning before the latest user turn is the part `preserve_thinking: false` drops.
        let keep_reasoning_from = match opts.preserve_thinking {
            Some(false) => messages
                .iter()
                .rposition(|m| m.role == Role::User)
                .unwrap_or(0),
            _ => 0,
        };
        for (index, message) in messages.iter().enumerate() {
            if message.role == Role::Assistant {
                prompt.control("<|im_start|>assistant\n");
                let reasoning = message
                    .thinking
                    .as_deref()
                    .filter(|_| index >= keep_reasoning_from);
                prompt.assistant(message, reasoning, self.temporal_patch_size)?;
                prompt.control("<|im_end|>");
                prompt.control("\n");
                continue;
            }
            prompt.control(format!("<|im_start|>{}\n", message.role.as_str()));
            prompt.content(&message.content, self.temporal_patch_size)?;
            prompt.control(match message.role {
                Role::Tool => "\n<|im_end|>\n",
                _ => "<|im_end|>\n",
            });
        }

        if opts.add_generation_prompt {
            prompt.control("<|im_start|>assistant\n");
            prompt.control("<think>");
            if effort == "off" {
                prompt.control("</think>");
            }
        }
        Ok(prompt.0)
    }
}

/// The reasoning effort a Qwen4 prompt names when the request sets none. The release manifest
/// (`scripts/release/qwen4_official_manifest.py`) reads it as each build's default effort.
pub const DEFAULT_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::High;

/// The effort the prompt names. `off` is how the format spells thinking turned off.
fn effort(opts: &RenderOptions<'_>) -> Result<&'static str> {
    match (opts.enable_thinking, opts.reasoning_effort) {
        (_, Some(ReasoningEffort::Medium)) => Err(Error::InvalidRequest(
            "Qwen4 has no medium reasoning effort; use xhigh, high or low".into(),
        )),
        (Some(false), Some(effort)) => Err(Error::InvalidRequest(format!(
            "Qwen4 cannot turn thinking off and set the {} reasoning effort",
            effort.as_str()
        ))),
        (Some(false), None) => Ok("off"),
        (_, None) => Ok(DEFAULT_REASONING_EFFORT.as_str()),
        (_, Some(effort)) => Ok(effort.as_str()),
    }
}

struct Prompt(Vec<PromptSegment>);

impl Prompt {
    fn control(&mut self, text: impl Into<String>) {
        self.0.push(PromptSegment::control(text));
    }

    fn data(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.is_empty() {
            self.0.push(PromptSegment::data(text));
        }
    }

    fn content(&mut self, content: &[Content], temporal_patch_size: usize) -> Result<()> {
        for part in content {
            match part {
                Content::Text(text) => self.data(text.as_str()),
                Content::Image(_) => self.control("<|vision_start|><|image_pad|><|vision_end|>"),
                // The processor expands a video inside the markers the template already wrote, so
                // each frame's own markers nest in an outer pair.
                Content::Video(video) => {
                    let mut frames = String::from("<|vision_start|>");
                    for time in merged_frame_timestamps(&video.timestamps, temporal_patch_size) {
                        frames.push_str(&format!(
                            "<{time:.1} seconds><|vision_start|><|video_pad|><|vision_end|>"
                        ));
                    }
                    frames.push_str("<|vision_end|>");
                    self.control(frames);
                }
                Content::Audio(_) => {
                    return Err(Error::Unsupported("Qwen4 does not read audio".into()))
                }
            }
        }
        Ok(())
    }

    /// An assistant turn between its role header and its end: reasoning, answer and tool calls,
    /// with the whitespace around the first two removed so a replayed turn always encodes the same.
    fn assistant(
        &mut self,
        message: &Message,
        reasoning: Option<&str>,
        temporal_patch_size: usize,
    ) -> Result<()> {
        self.control("<think>");
        self.data(reasoning.unwrap_or_default().trim_matches(is_python_space));
        self.control("</think>");

        let mut answer = Prompt(Vec::new());
        answer.content(&message.content, temporal_patch_size)?;
        let mut answer = answer.0;
        for segment in answer.iter_mut().take_while(|s| !s.control) {
            segment.text = segment.text.trim_start_matches(is_python_space).to_owned();
            if !segment.text.is_empty() {
                break;
            }
        }
        for segment in answer.iter_mut().rev().take_while(|s| !s.control) {
            segment.text = segment.text.trim_end_matches(is_python_space).to_owned();
            if !segment.text.is_empty() {
                break;
            }
        }
        answer.retain(|segment| !segment.text.is_empty());
        self.0.extend(answer);

        for call in &message.tool_calls {
            self.tool_call(call)?;
        }
        Ok(())
    }

    fn tool_call(&mut self, call: &ToolCall) -> Result<()> {
        let mut body = format!("<function={}>\n", call.name);
        for (name, value) in &call.arguments {
            let value = match value {
                Value::String(text) => text.clone(),
                value => python_json(value)?,
            };
            body.push_str(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
        }
        body.push_str("</function>\n");
        self.control("<tool_call>\n");
        self.data(body);
        self.control("</tool_call>");
        Ok(())
    }

    fn tools(&mut self, tools: &[ToolSpec]) -> Result<()> {
        self.control(
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n",
        );
        for tool in tools {
            self.data(python_json(&tool.to_template_json())?);
            self.control("\n");
        }
        self.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.control("<tool_call>\n");
        self.data(
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n",
        );
        self.control("</tool_call>");
        Ok(())
    }
}

/// What Python's `str.strip` removes: Unicode whitespace plus the four ASCII separators.
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

/// `json.dumps(value, ensure_ascii=False)`.
fn python_json(value: &Value) -> Result<String> {
    let mut out = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut out, PythonJson,
        ))
        .map_err(|e| Error::Msg(format!("tool JSON: {e}")))?;
    String::from_utf8(out).map_err(|e| Error::Msg(format!("tool JSON: {e}")))
}

/// Python's separators and number spelling. Its string escapes are serde_json's own.
struct PythonJson;

impl serde_json::ser::Formatter for PythonJson {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        writer.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        writer.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    /// `repr(float)`: the shortest digits that round-trip, in exponent form outside `1e-4..1e16`.
    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        let scientific = format!("{value:e}");
        let (digits, exponent) = scientific.split_once('e').expect("exponent form");
        let exponent: i32 = exponent.parse().expect("exponent");
        if value != 0.0 && !(-4..16).contains(&exponent) {
            let sign = if exponent < 0 { '-' } else { '+' };
            write!(writer, "{digits}e{sign}{:02}", exponent.abs())
        } else if value.fract() == 0.0 {
            write!(writer, "{value:.1}")
        } else {
            write!(writer, "{value}")
        }
    }
}
