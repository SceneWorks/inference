//! Tensor-free Ideogram 4.6 caption checks and Magic Prompt output normalization.
//! Adapted from ideogram-oss/ideogram4.6 @ 8d4685de27e2ba222dee8c757842c923f4cbb67d,
//! src/ideogram4/{caption_verifier,magic_prompt,lora_magic_prompt,pipeline_ideogram4_6}.py.
//! Upstream source is Apache-2.0. This Rust adaptation uses serde_json and typed stage errors.

use serde_json::{Map, Value};

type Object = Map<String, Value>;

const COMPOSITION: &str = "compositional_deconstruction";
const INSTRUCTION: &str = "instruction_caption";
const PALETTE: &str = "color_palette";
const TOP_LEVEL: &[&str] = &["high_level_description", "style_description", COMPOSITION];
const STYLE_PHOTO: &[&str] = &["aesthetics", "lighting", "photo", "medium", PALETTE];
const STYLE_ART: &[&str] = &["aesthetics", "lighting", "medium", "art_style", PALETTE];
const STYLE_KEYS: &[&str] = &[
    "aesthetics",
    "lighting",
    "photo",
    "art_style",
    "medium",
    PALETTE,
];
const COMPOSITION_KEYS: &[&str] = &["background", "elements"];
const ELEMENT_OBJ: &[&str] = &["type", "bbox", "desc", PALETTE];
const ELEMENT_TEXT: &[&str] = &["type", "bbox", "text", "desc", PALETTE];
const INSTRUCTION_KEYS: &[&str] = &[
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
];
const INSTRUCTION_ENTRY: &[&str] = &["type", "desc"];

/// The upstream pipeline rejects caption issues by default and can warn instead.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CaptionIssuePolicy {
    #[default]
    Reject,
    Warn,
}

#[derive(Debug, thiserror::Error)]
pub enum CaptionError {
    #[error("{0}")]
    InvalidPrompt(String),
    #[error("qwen3-vl-lora returned no brief")]
    MissingBrief,
    #[error("qwen3-vl-lora did not return a JSON caption")]
    MissingTextToImageCaption,
    #[error("qwen3-vl-lora returned instruction_caption for a text-to-image prompt")]
    UnexpectedInstructionCaption,
    #[error("qwen3-vl-lora returned no instruction_caption object")]
    MissingInstructionCaption,
    #[error("invalid Magic Prompt JSON: {0}")]
    InvalidMagicPromptJson(#[from] serde_json::Error),
    #[error("Magic Prompt compositional_deconstruction must be an object")]
    InvalidGeneratedComposition,
    #[error("Magic Prompt compositional_deconstruction.elements must be an array")]
    InvalidGeneratedElements,
}

/// Authored JSON must start with an object after trimming leading whitespace.
/// Natural text (including fences and arrays) is opaque to the verifier.
pub fn is_authored_json(prompt: &str) -> bool {
    prompt.trim_start().starts_with('{')
}

/// Check each raw prompt without rewriting any of them. Warning mode returns the
/// same combined diagnostic that strict mode returns as an error.
pub fn verify_prompts(
    prompts: &[&str],
    policy: CaptionIssuePolicy,
) -> Result<Option<String>, CaptionError> {
    let mut messages = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        if !is_authored_json(prompt) {
            continue;
        }
        let issues = verify_raw_caption(prompt);
        if !issues.is_empty() {
            messages.push(format!(
                "caption verifier flagged prompt[{index}]:\n{}",
                issues.join("\n")
            ));
        }
    }
    if messages.is_empty() {
        return Ok(None);
    }
    let message = messages.join("\n");
    match policy {
        CaptionIssuePolicy::Reject => Err(CaptionError::InvalidPrompt(message)),
        CaptionIssuePolicy::Warn => Ok(Some(message)),
    }
}

/// Check a raw JSON caption, including non-ASCII escape and insertion-order checks.
/// Pipeline callers should use `verify_prompts` to preserve natural-language pass-through.
pub fn verify_raw_caption(raw: &str) -> Vec<String> {
    let mut issues = ascii_escape_issue(raw).into_iter().collect::<Vec<_>>();
    match serde_json::from_str(raw) {
        Ok(caption) => verify_caption(&caption, &mut issues),
        Err(error) => issues.push(format!("invalid JSON: {error}")),
    }
    issues
}

fn verify_caption(caption: &Value, issues: &mut Vec<String>) {
    let Some(caption) = caption.as_object() else {
        issues.push(format!(
            "root: expected a JSON object (dict), got {}",
            type_name(caption)
        ));
        return;
    };
    if let Some(instruction) = caption.get(INSTRUCTION) {
        check_unknown(caption, &[INSTRUCTION], "root", issues);
        verify_instruction(instruction, issues);
        return;
    }
    check_unknown(caption, TOP_LEVEL, "root", issues);
    if let Some(description) = caption.get("high_level_description") {
        check_string(description, "high_level_description", issues);
    }
    if let Some(style) = caption.get("style_description") {
        verify_style(style, issues);
    }
    match caption.get(COMPOSITION) {
        Some(composition) => verify_composition(composition, issues),
        None => issues.push("root: 'compositional_deconstruction' must exist".into()),
    }
}

fn verify_instruction(instruction: &Value, issues: &mut Vec<String>) {
    let Some(instruction) = instruction.as_object() else {
        issues.push("instruction_caption: expected a dict".into());
        return;
    };
    if !check_required(instruction, INSTRUCTION_KEYS, INSTRUCTION, issues) {
        return;
    }
    check_order(instruction, INSTRUCTION_KEYS, INSTRUCTION, issues);
    check_string(
        &instruction[INSTRUCTION_KEYS[0]],
        "instruction_caption.high_level_instruction",
        issues,
    );
    for field in &INSTRUCTION_KEYS[1..] {
        let array_path = format!("{INSTRUCTION}.{field}");
        let Some(entries) = instruction[*field].as_array() else {
            issues.push(format!("{array_path}: expected a list"));
            continue;
        };
        for (index, entry) in entries.iter().enumerate() {
            let path = format!("{array_path}[{index}]");
            let Some(entry) = entry.as_object() else {
                issues.push(format!("{path}: expected a dict"));
                continue;
            };
            if check_required(entry, INSTRUCTION_ENTRY, &path, issues) {
                check_order(entry, INSTRUCTION_ENTRY, &path, issues);
                for field in INSTRUCTION_ENTRY {
                    check_string(&entry[*field], &format!("{path}.{field}"), issues);
                }
            }
        }
    }
}

fn verify_style(style: &Value, issues: &mut Vec<String>) {
    let Some(style) = style.as_object() else {
        issues.push("style_description: expected a dict".into());
        return;
    };
    check_unknown(style, STYLE_KEYS, "style_description", issues);
    let order = match (style.contains_key("photo"), style.contains_key("art_style")) {
        (true, false) => STYLE_PHOTO,
        (false, true) => STYLE_ART,
        (true, true) => {
            issues.push(
                "style_description: contains both 'photo' and 'art_style'; expected exactly one"
                    .into(),
            );
            return;
        }
        (false, false) => {
            issues.push(
                "style_description: expected one of 'photo' (for photo captions) or 'art_style' (for non-photo captions)".into(),
            );
            return;
        }
    };
    let order = required_and_present(style, order, &[PALETTE]);
    check_order(style, &order, "style_description", issues);
    if let Some(palette) = style.get(PALETTE) {
        verify_palette(palette, "style_description.color_palette", 16, issues);
    }
}

fn verify_composition(composition: &Value, issues: &mut Vec<String>) {
    let Some(composition) = composition.as_object() else {
        issues.push(format!("{COMPOSITION}: expected a dict"));
        return;
    };
    let Some(background) = composition.get("background") else {
        issues.push(format!("{COMPOSITION}: 'background' must exist"));
        return;
    };
    if !check_string(
        background,
        "compositional_deconstruction.background",
        issues,
    ) {
        return;
    }
    let Some(elements) = composition.get("elements") else {
        issues.push(format!("{COMPOSITION}: 'elements' must exist"));
        return;
    };
    check_order(composition, COMPOSITION_KEYS, COMPOSITION, issues);
    let Some(elements) = elements.as_array() else {
        issues.push(format!("{COMPOSITION}.elements: expected a list"));
        return;
    };
    for (index, element) in elements.iter().enumerate() {
        verify_element(element, &format!("elements[{index}]"), issues);
    }
}

fn verify_element(element: &Value, path: &str, issues: &mut Vec<String>) {
    let Some(element) = element.as_object() else {
        issues.push(format!("{path}: expected a dict"));
        return;
    };
    check_unknown(element, ELEMENT_TEXT, path, issues);
    let Some(kind) = element.get("type") else {
        issues.push(format!("{path}: 'type' must exist"));
        return;
    };
    let order = match kind.as_str() {
        Some("obj") => ELEMENT_OBJ,
        Some("text") => ELEMENT_TEXT,
        _ => {
            issues.push(format!(
                "{path}: 'type' must be one of frozenset({{'obj', 'text'}})"
            ));
            return;
        }
    };
    let order = required_and_present(element, order, &["bbox", PALETTE]);
    check_order(element, &order, path, issues);
    if let Some(bbox) = element.get("bbox") {
        verify_bbox(bbox, &format!("{path}.bbox"), issues);
    }
    if let Some(palette) = element.get(PALETTE) {
        verify_palette(palette, &format!("{path}.{PALETTE}"), 5, issues);
    }
}

fn verify_palette(palette: &Value, path: &str, limit: usize, issues: &mut Vec<String>) {
    let Some(colors) = palette.as_array() else {
        issues.push(format!("{path}: expected a list"));
        return;
    };
    if colors.len() > limit {
        issues.push(format!(
            "{path}: too many colors ({}), expected at most {limit}",
            colors.len()
        ));
        return;
    }
    for (index, color) in colors.iter().enumerate() {
        let valid = color.as_str().is_some_and(|color| {
            let bytes = color.as_bytes();
            bytes.len() == 7
                && bytes[0] == b'#'
                && bytes[1..]
                    .iter()
                    .all(|c| matches!(c, b'0'..=b'9' | b'A'..=b'F'))
        });
        if !valid {
            let color = color
                .as_str()
                .map_or_else(|| python_repr(color), str::to_owned);
            issues.push(format!(
                "{path}[{index}]: '{color}' is not a valid #RRGGBB hex color"
            ));
        }
    }
}

fn verify_bbox(bbox: &Value, path: &str, issues: &mut Vec<String>) {
    let Some(coords) = bbox.as_array().filter(|coords| coords.len() == 4) else {
        issues.push(format!("{path}: expected [ymin, xmin, ymax, xmax]"));
        return;
    };
    let values: Option<Vec<_>> = coords.iter().map(python_int).collect();
    let Some(values) = values else {
        issues.push(format!("{path}: all values must be int"));
        return;
    };
    if values.iter().any(|coord| !(0..=1000).contains(coord)) {
        issues.push(format!(
            "{path}: values must be in [0, 1000], got {}",
            python_repr(bbox)
        ));
    }
    for (axis, min, max) in [('y', 0, 2), ('x', 1, 3)] {
        if values[min] > values[max] {
            issues.push(format!(
                "{path}: {axis}min ({}) > {axis}max ({})",
                python_repr(&coords[min]),
                python_repr(&coords[max])
            ));
        }
    }
}

/// Python bools are ints for the purposes of CaptionVerifier's bbox check.
fn python_int(value: &Value) -> Option<i128> {
    value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from))
        .or_else(|| value.as_bool().map(i128::from))
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Object(_) => "dict",
        Value::Array(_) => "list",
        Value::String(_) => "str",
        Value::Bool(_) => "bool",
        Value::Null => "NoneType",
        Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        Value::Number(_) => "float",
    }
}

fn check_string(value: &Value, path: &str, issues: &mut Vec<String>) -> bool {
    if value.is_string() {
        return true;
    }
    issues.push(format!(
        "{path}: expected a string, got {}",
        type_name(value)
    ));
    false
}

fn required_and_present<'a>(object: &Object, order: &[&'a str], optional: &[&str]) -> Vec<&'a str> {
    order
        .iter()
        .copied()
        .filter(|key| !optional.contains(key) || object.contains_key(*key))
        .collect()
}

fn check_required(object: &Object, keys: &[&str], path: &str, issues: &mut Vec<String>) -> bool {
    let missing = keys
        .iter()
        .copied()
        .filter(|key| !object.contains_key(*key))
        .collect::<Vec<_>>();
    if missing.is_empty() {
        return true;
    }
    issues.push(format!("{path}: keys {} must exist", keys_list(&missing)));
    false
}

fn check_unknown(object: &Object, keys: &[&str], path: &str, issues: &mut Vec<String>) {
    let unknown = extra_keys(object, keys);
    if !unknown.is_empty() {
        issues.push(format!(
            "{path}: unknown keys {} (not in schema)",
            keys_list(&unknown)
        ));
    }
}

fn check_order(object: &Object, expected: &[&str], path: &str, issues: &mut Vec<String>) {
    let present = object
        .keys()
        .map(String::as_str)
        .filter(|key| expected.contains(key))
        .collect::<Vec<_>>();
    if present != expected {
        issues.push(format!(
            "{path}: key order is {}, expected {}",
            keys_tuple(&present),
            keys_tuple(expected)
        ));
    }
    let extra = extra_keys(object, expected);
    if !extra.is_empty() {
        issues.push(format!(
            "{path}: keys {} are not allowed in this context",
            keys_list(&extra)
        ));
    }
}

fn extra_keys<'a>(object: &'a Object, known: &[&str]) -> Vec<&'a str> {
    object
        .keys()
        .map(String::as_str)
        .filter(|key| !known.contains(key))
        .collect()
}

fn keys_list(keys: &[&str]) -> String {
    let items = keys.iter().copied().map(quoted).collect::<Vec<_>>();
    format!("[{}]", items.join(", "))
}

fn keys_tuple(keys: &[&str]) -> String {
    let items = keys.iter().copied().map(quoted).collect::<Vec<_>>();
    let trailing = if keys.len() == 1 { "," } else { "" };
    format!("({}{trailing})", items.join(", "))
}

fn quoted(text: &str) -> String {
    let delimiter = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut quoted = String::from(delimiter);
    for c in text.chars() {
        match c {
            '\\' => quoted.push_str("\\\\"),
            '\t' => quoted.push_str("\\t"),
            '\r' => quoted.push_str("\\r"),
            '\n' => quoted.push_str("\\n"),
            c if c == delimiter => {
                quoted.push('\\');
                quoted.push(c);
            }
            c if c.is_control() && c as u32 <= 0xff => {
                use std::fmt::Write;
                let _ = write!(quoted, "\\x{:02x}", c as u32);
            }
            c => quoted.push(c),
        }
    }
    quoted.push(delimiter);
    quoted
}

fn python_repr(value: &Value) -> String {
    match value {
        Value::String(text) => quoted(text),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => number.to_string(),
        Value::Array(values) => {
            let values = values.iter().map(python_repr).collect::<Vec<_>>();
            format!("[{}]", values.join(", "))
        }
        Value::Object(object) => {
            let fields = object
                .iter()
                .map(|(key, value)| format!("{}: {}", quoted(key), python_repr(value)))
                .collect::<Vec<_>>();
            format!("{{{}}}", fields.join(", "))
        }
    }
}

fn ascii_escape_issue(raw: &str) -> Option<String> {
    if !raw.is_ascii() {
        return None;
    }
    let mut examples = std::collections::BTreeSet::new();
    let mut count = 0;
    for (index, escape) in raw.as_bytes().windows(6).enumerate() {
        if escape.starts_with(br"\u")
            && escape[2..].iter().all(u8::is_ascii_hexdigit)
            && u16::from_str_radix(&raw[index + 2..index + 6], 16).is_ok_and(|v| v >= 0x80)
        {
            count += 1;
            examples.insert(&raw[index..index + 6]);
        }
    }
    if count == 0 {
        return None;
    }
    let shown = examples
        .iter()
        .take(3)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    let extra = if examples.len() > 3 { ", ..." } else { "" };
    Some(format!(
        "raw text: found {count} non-ASCII unicode escape(s) (e.g. {shown}{extra}) and no literal non-ASCII characters. This usually means the file was saved with ensure_ascii=True; please re-save with json.dump(..., ensure_ascii=False) so non-ASCII characters are stored as literal UTF-8. Note: this is a warning, not an error, because the escapes could have been written intentionally — we cannot tell from the file alone."
    ))
}

/// Read the nonblank prompt from the T2I brief envelope without trimming the prompt.
pub fn parse_brief(response: &str) -> Result<String, CaptionError> {
    serde_json::from_str::<Value>(&strip_generated_code_fences(response))
        .ok()
        .and_then(|mut object| object.get_mut("prompt").map(Value::take))
        .and_then(|prompt| match prompt {
            Value::String(prompt) if !prompt.trim_matches(python_whitespace).is_empty() => {
                Some(prompt)
            }
            _ => None,
        })
        .ok_or(CaptionError::MissingBrief)
}

/// Normalize the generated T2I caption. Keep top-level and other nested keys in received
/// order, remove only aspect_ratio and element bboxes, and repair element key order.
pub fn parse_text_to_image_caption(response: &str) -> Result<String, CaptionError> {
    let mut caption = serde_json::from_str::<Object>(&strip_generated_code_fences(response))
        .map_err(|_| CaptionError::MissingTextToImageCaption)?;
    // The general verifier accepts both caption grammars. A generated T2I response must be a scene.
    if caption.contains_key(INSTRUCTION) {
        return Err(CaptionError::UnexpectedInstructionCaption);
    }
    caption.shift_remove("aspect_ratio");
    if let Some(composition) = caption.get_mut(COMPOSITION) {
        let composition = composition
            .as_object_mut()
            .ok_or(CaptionError::InvalidGeneratedComposition)?;
        match composition.get_mut("elements") {
            Some(Value::Array(elements)) => {
                for element in elements {
                    if let Some(element) = element.as_object_mut() {
                        element.shift_remove("bbox");
                        let mut ordered = take_fields(element, ELEMENT_TEXT);
                        ordered.append(element);
                        *element = ordered;
                    }
                }
            }
            // Python iterates the characters or object keys without finding any element objects.
            // The downstream verifier then reports the unexpected elements type.
            None | Some(Value::String(_) | Value::Object(_)) => {}
            Some(_) => return Err(CaptionError::InvalidGeneratedElements),
        }
    }
    Ok(serde_json::to_string(&caption)?)
}

/// Normalize generated edits by selecting the ordered instruction fields and their
/// ordered entry fields. Missing or malformed fields remain for the verifier.
pub fn parse_image_to_image_caption(response: &str) -> Result<String, CaptionError> {
    let mut response = serde_json::from_str::<Value>(&strip_generated_code_fences(response))?;
    let instruction = response
        .get_mut(INSTRUCTION)
        .and_then(Value::as_object_mut)
        .ok_or(CaptionError::MissingInstructionCaption)?;
    let mut ordered = take_fields(instruction, INSTRUCTION_KEYS);
    for value in ordered.values_mut() {
        if let Some(entries) = value.as_array_mut() {
            for entry in entries {
                if let Some(entry) = entry.as_object_mut() {
                    *entry = take_fields(entry, INSTRUCTION_ENTRY);
                }
            }
        }
    }
    let caption = Object::from_iter([(INSTRUCTION.into(), Value::Object(ordered))]);
    Ok(serde_json::to_string(&caption)?)
}

fn take_fields(object: &mut Object, fields: &[&str]) -> Object {
    fields
        .iter()
        .filter_map(|key| object.shift_remove_entry(*key))
        .collect()
}

fn python_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')
}

fn strip_generated_code_fences(response: &str) -> std::borrow::Cow<'_, str> {
    let trimmed = response.trim_matches(python_whitespace);
    if !trimmed.starts_with("```") {
        return trimmed.into();
    }
    let input = trimmed.replace("\r\n", "\n");
    let mut lines = input.split_terminator([
        '\n', '\r', '\u{000b}', '\u{000c}', '\u{001c}', '\u{001d}', '\u{001e}', '\u{0085}',
        '\u{2028}', '\u{2029}',
    ]);
    lines.next();
    let mut lines = lines.collect::<Vec<_>>();
    if lines
        .last()
        .is_some_and(|line| line.trim_matches(python_whitespace) == "```")
    {
        lines.pop();
    }
    lines
        .join("\n")
        .trim_matches(python_whitespace)
        .to_owned()
        .into()
}
