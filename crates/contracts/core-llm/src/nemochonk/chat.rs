//! mistral-common v15 instruct encoding over the shared message contract.
//! Insert special tokens by ID only; even a literal "[INST]" in a tool name,
//! argument, image caption, or tool result cannot escape its ordinary text.

use std::collections::{HashMap, HashSet};

use crate::{
    Constraint, Content, Error, ImageRef, Message, ReasoningEffort, Result, Role, TextLlmRequest,
    ThinkingMode, ToolSpec,
};
use serde_json::{json, Value};

use super::tokenizer::{Tekken, ARGS, BOS, END_THINK, EOS, THINK, TOOL_CALLS};
use super::vision;

#[cfg(any(test, feature = "model-inference-proof"))]
pub mod goldens;
mod json;
#[cfg(test)]
mod tests;

const INST: u32 = 3;
const END_INST: u32 = 4;
const AVAILABLE_TOOLS: u32 = 5;
const END_AVAILABLE_TOOLS: u32 = 6;
const TOOL_RESULTS: u32 = 7;
const END_TOOL_RESULTS: u32 = 8;
const SYSTEM: u32 = 17;
const END_SYSTEM: u32 = 18;
const SETTINGS: u32 = 36;
const END_SETTINGS: u32 = 37;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    High,
    Max,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Prompt {
    pub ids: Vec<u32>,
    /// In rendered order. Each span includes row breaks and the final image end.
    pub images: Vec<ImageSpan>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub start: usize,
    /// Exclusive.
    pub end: usize,
    /// Zero-based image ordinal in the source messages before sorting parallel results.
    pub source_index: usize,
}

/// The shared API has no ID fields. Tool results in it must already be in call order.
pub fn render(tokenizer: &Tekken, request: &TextLlmRequest) -> Result<Prompt> {
    render_chat(tokenizer, request, None, None)
}

/// Use the publisher's wire spelling for an explicit effort. None follows the
/// request, then the pinned Tekken default. Reject two conflicting controls.
pub fn render_with_effort(
    tokenizer: &Tekken,
    request: &TextLlmRequest,
    effort: Option<Effort>,
) -> Result<Prompt> {
    render_chat(tokenizer, request, effort, None)
}

/// For protocols retaining external IDs, supply the call and result IDs in
/// message order, flattened across the history. V15 validates and sorts each
/// group before encoding. No identifier bytes enter the model's context.
pub fn render_with_call_ids(
    tokenizer: &Tekken,
    request: &TextLlmRequest,
    calls: &[&str],
    results: &[&str],
) -> Result<Prompt> {
    render_chat(tokenizer, request, None, Some((calls, results)))
}

fn render_chat(
    tokenizer: &Tekken,
    request: &TextLlmRequest,
    effort: Option<Effort>,
    ids: Option<(&[&str], &[&str])>,
) -> Result<Prompt> {
    request.cancel.check()?;
    validate_tools(&request.tools)?;
    let settings = model_settings(request, effort)?;
    let mut prompt = Prompt {
        ids: vec![BOS],
        images: vec![],
    };
    let mut pending = 0;
    let mut paired = 0;
    let mut first_user = true;
    let mut image_count = 0;
    let mut previous = None;
    for turns in request.messages.chunk_by(|a, b| a.role == b.role) {
        request.cancel.check()?;
        let role = turns[0].role;
        if pending != 0 && role != Role::Tool {
            return Err(Error::InvalidRequest(
                "missing tool results before next turn".into(),
            ));
        }
        for msg in turns {
            if role != Role::Assistant && (msg.thinking.is_some() || !msg.tool_calls.is_empty()) {
                return Err(Error::InvalidRequest(
                    "reasoning and calls require an assistant message".into(),
                ));
            }
        }
        match role {
            Role::System | Role::Developer => {
                if matches!(previous, Some(Role::Assistant | Role::Tool)) {
                    return Err(Error::InvalidRequest(
                        "unexpected system message after assistant or tool".into(),
                    ));
                }
                for turn in turns {
                    prompt.ids.push(SYSTEM);
                    prompt.content(tokenizer, std::slice::from_ref(turn), image_count)?;
                    prompt.ids.push(END_SYSTEM);
                }
            }
            Role::User => {
                if first_user {
                    if !request.tools.is_empty() {
                        let tools: Vec<_> = request
                            .tools
                            .iter()
                            .map(ToolSpec::to_template_json)
                            .collect();
                        prompt.ids.push(AVAILABLE_TOOLS);
                        tokenizer.append(&json::dump(&tools)?, &mut prompt.ids)?;
                        prompt.ids.push(END_AVAILABLE_TOOLS);
                    }
                    prompt.ids.push(SETTINGS);
                    tokenizer.append(&json::dump(&settings)?, &mut prompt.ids)?;
                    prompt.ids.push(END_SETTINGS);
                    first_user = false;
                }
                prompt.ids.push(INST);
                prompt.content(tokenizer, turns, image_count)?;
                prompt.ids.push(END_INST);
            }
            Role::Assistant => {
                for msg in turns {
                    if msg.thinking.is_none()
                        && msg.tool_calls.is_empty()
                        && !msg
                            .content
                            .iter()
                            .any(|c| matches!(c, Content::Text(s) if !s.is_empty()))
                    {
                        return Err(Error::InvalidRequest("empty assistant history".into()));
                    }
                }
                prompt.content(tokenizer, turns, image_count)?;
                for call in turns.iter().flat_map(|msg| &msg.tool_calls) {
                    validate_name(&call.name)?;
                    prompt.ids.push(TOOL_CALLS);
                    tokenizer.append(&call.name, &mut prompt.ids)?;
                    prompt.ids.push(ARGS);
                    tokenizer.append(&json::dump(&call.arguments)?, &mut prompt.ids)?;
                    pending += 1;
                }
                prompt.ids.push(EOS);
            }
            Role::Tool => {
                if pending != turns.len() {
                    return Err(Error::InvalidRequest(
                        "tool result count differs from pending calls".into(),
                    ));
                }
                let mut offsets = Vec::with_capacity(turns.len());
                let mut count = image_count;
                for msg in turns {
                    offsets.push(count);
                    count += msg.content.iter().filter(|c| c.is_image()).count();
                }
                for index in ordered_results(turns, paired, ids)? {
                    let msg = &turns[index];
                    prompt.ids.push(TOOL_RESULTS);
                    prompt.content(tokenizer, std::slice::from_ref(msg), offsets[index])?;
                    prompt.ids.push(END_TOOL_RESULTS);
                }
                paired += pending;
                pending = 0;
            }
            Role::Commentary => {
                return Err(Error::Unsupported(
                    "NemoChonk has no commentary role".into(),
                ))
            }
        }
        image_count = prompt.images.len();
        previous = Some(role);
    }
    if first_user || pending != 0 || !matches!(previous, Some(Role::User | Role::Tool)) {
        return Err(Error::InvalidRequest(
            "generation requires a user turn and a final user or complete tool turn".into(),
        ));
    }
    if ids.is_some_and(|(calls, results)| calls.len() != paired || results.len() != paired) {
        return Err(Error::InvalidRequest("unpaired tool IDs".into()));
    }
    Ok(prompt)
}

fn ordered_results(
    turns: &[Message],
    offset: usize,
    ids: Option<(&[&str], &[&str])>,
) -> Result<Vec<usize>> {
    let Some((calls, results)) = ids else {
        return Ok((0..turns.len()).collect());
    };
    let range = offset..offset + turns.len();
    let calls = calls
        .get(range.clone())
        .ok_or_else(|| Error::InvalidRequest("missing call IDs".into()))?;
    let results = results
        .get(range)
        .ok_or_else(|| Error::InvalidRequest("missing result IDs".into()))?;
    let mut lookup: HashMap<_, _> = results.iter().copied().zip(0..turns.len()).collect();
    calls
        .iter()
        .map(|&id| {
            if id.trim().is_empty() || id == "null" {
                return Err(Error::InvalidRequest("invalid tool call ID".into()));
            }
            lookup
                .remove(id)
                .ok_or_else(|| Error::InvalidRequest("duplicate or unknown tool call ID".into()))
        })
        .collect()
}

fn model_settings(request: &TextLlmRequest, effort: Option<Effort>) -> Result<Value> {
    if request.thinking == ThinkingMode::Disabled || request.preserve_thinking == Some(false) {
        return Err(Error::Unsupported(
            "Tekken v15 has no thinking disable or history stripping switch".into(),
        ));
    }
    let shared = match request.reasoning_effort {
        Some(ReasoningEffort::Low) => Some(Effort::Low),
        Some(ReasoningEffort::High) => Some(Effort::High),
        Some(ReasoningEffort::XHigh) => Some(Effort::Max),
        Some(ReasoningEffort::Medium) => {
            return Err(Error::Unsupported(
                "NemoChonk effort must be low, high or max".into(),
            ))
        }
        None => None,
    };
    if shared.is_some() && effort.is_some() && shared != effort {
        return Err(Error::InvalidRequest(
            "conflicting reasoning efforts".into(),
        ));
    }
    // ModelSettingsBuilder resolves both null and omission to tekken.json's
    // declared high. Only the top-level settings keys are sorted.
    let mut settings = serde_json::Map::new();
    if let Some(constraint) = &request.constraint {
        let schema = match constraint {
            Constraint::Json => json!({"anyOf": [{"type":"object"}, {"type":"array"}]}),
            Constraint::JsonSchema(schema) => schema.source().clone(),
        };
        settings.insert("json_schema".into(), schema);
    }
    settings.insert(
        "reasoning_effort".into(),
        json!(effort.or(shared).unwrap_or(Effort::High)),
    );
    Ok(Value::Object(settings))
}

pub(super) fn validate_name(name: &str) -> Result<()> {
    if !(1..=64).contains(&name.len())
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err(Error::InvalidRequest("invalid function name".into()));
    }
    Ok(())
}

fn validate_tools(tools: &[ToolSpec]) -> Result<()> {
    let mut names = HashSet::new();
    for tool in tools {
        validate_name(&tool.name)?;
        if !names.insert(&tool.name) || !tool.parameters.is_object() {
            return Err(Error::InvalidRequest(
                "duplicate tool or non-object parameter schema".into(),
            ));
        }
    }
    Ok(())
}

impl Prompt {
    fn content(
        &mut self,
        tokenizer: &Tekken,
        turns: &[Message],
        mut source_index: usize,
    ) -> Result<()> {
        // V15 joins adjacent text chunks before BPE. The one trailing image
        // compatibility rule applies only when every preceding chunk is text.
        let mut chunks = turns
            .iter()
            .flat_map(|m| &m.content)
            .filter(|c| !matches!(c, Content::Text(t) if t.is_empty()));
        let trailing = match chunks.next_back() {
            Some(Content::Image(image))
                if chunks.all(|c| matches!(c, Content::Text(_)))
                    && matches!(turns[0].role, Role::User | Role::Tool) =>
            {
                Some(image)
            }
            _ => None,
        };
        if let Some(image) = trailing {
            self.image(image, source_index)?;
        }
        let mut text = String::new();
        for msg in turns {
            let mut separator = !text.is_empty();
            if let Some(thinking) = &msg.thinking {
                tokenizer.append(&text, &mut self.ids)?;
                text.clear();
                self.ids.push(THINK);
                tokenizer.append(thinking, &mut self.ids)?;
                self.ids.push(END_THINK);
            }
            for chunk in &msg.content {
                match chunk {
                    Content::Text(s) if !s.is_empty() => {
                        if separator && !text.is_empty() {
                            text.push_str("\n\n");
                        }
                        text.push_str(s);
                        separator = false;
                    }
                    Content::Text(_) => {}
                    Content::Image(img) if matches!(msg.role, Role::User | Role::Tool) => {
                        if trailing.is_some() {
                            continue;
                        }
                        tokenizer.append(&text, &mut self.ids)?;
                        text.clear();
                        self.image(img, source_index)?;
                        source_index += 1;
                    }
                    _ => {
                        return Err(Error::Unsupported(format!(
                            "unsupported NemoChonk {} content",
                            msg.role.as_str()
                        )))
                    }
                }
            }
        }
        tokenizer.append(&text, &mut self.ids)
    }

    fn image(&mut self, image: &ImageRef, source_index: usize) -> Result<()> {
        let (w, h) = (image.width as usize, image.height as usize);
        let geometry = vision::validate_image(&image.pixels, w, h)
            .map_err(|e| Error::InvalidRequest(e.to_string()))?;
        let start = self.ids.len();
        self.ids.extend(geometry.token_ids());
        self.images.push(ImageSpan {
            start,
            end: self.ids.len(),
            source_index,
        });
        Ok(())
    }
}
