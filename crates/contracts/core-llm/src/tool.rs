//! Tool ("function") calling: the request-side tool offer, the parsed / round-trip tool call, and a
//! streaming parser that lifts a model's `<tool_call>` blocks out of its answer text.
//!
//! Mirrors the `transformers` tool-calling contract: a request carries `tools` (offered functions)
//! that the chat template renders into the prompt, and the model replies with tool calls the host
//! parses back into structure. Like reasoning segmentation ([`crate::thinking`]) this runs on the
//! *decoded text* (the `<tool_call>` markers need not align to token boundaries), so it is
//! backend-neutral host policy and is fed the same incremental detokenized deltas a provider already
//! produces — specifically the answer-channel ([`Channel::Content`](crate::Channel)) text, after
//! reasoning has been split off.
//!
//! Two on-the-wire call formats are recognised inside a `<tool_call>…</tool_call>` block:
//! - **Qwen XML** — `<function=name><parameter=key>\nvalue\n</parameter>…</function>`, the format
//!   the Qwen3.6 and Qwen4 chat templates instruct the model to emit.
//! - **JSON / Hermes** — `{"name": …, "arguments": {…}}`, the Qwen2.5 / Hermes convention.
//!
//! Argument values emitted by the XML form are raw text; they are coerced to their declared
//! JSON-Schema type (number / integer / boolean / array / object → JSON-parsed; string / unknown →
//! kept verbatim) when the calling [`ToolSpec`] is known, so the parsed result is genuinely typed.

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::thinking::max_partial_suffix;

/// A function offered to the model (request input). Rendered into a chat template's `tools` context
/// as the OpenAI function-tool JSON the model is trained on (see [`to_template_json`]).
///
/// [`to_template_json`]: ToolSpec::to_template_json
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    /// The function name the model calls.
    pub name: String,
    /// A natural-language description of what the function does and when to use it.
    pub description: String,
    /// JSON-Schema for the call arguments — typically an `{"type":"object","properties":{…}}` object
    /// schema. Carried as raw JSON so the contract stays free of a schema type; it is rendered into
    /// the prompt verbatim and consulted to type-coerce parsed arguments.
    pub parameters: Value,
}

impl ToolSpec {
    /// Construct a tool spec.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// The `{"type":"function","function":{"name","description","parameters"}}` JSON a chat template
    /// renders (matching `transformers` `tools=`). Key order is insertion-faithful (serde_json
    /// `preserve_order`) so the rendered tool section matches the reference byte-for-byte.
    pub fn to_template_json(&self) -> Value {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(self.name.clone()));
        func.insert(
            "description".into(),
            Value::String(self.description.clone()),
        );
        func.insert("parameters".into(), self.parameters.clone());
        let mut obj = Map::new();
        obj.insert("type".into(), Value::String("function".into()));
        obj.insert("function".into(), Value::Object(func));
        Value::Object(obj)
    }

    /// The schema of each named parameter, for output coercion. A missing or non-object
    /// `parameters.properties` yields an empty map (so every argument is then treated as a string).
    fn param_schemas(&self) -> Map<String, Value> {
        self.parameters
            .get("properties")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default()
    }
}

/// The JSON-Schema type of one parameter as Qwen4's parser infers it: the stated type, the first
/// non-null alternative of a union, else what `properties`, `items` or `enum` imply.
pub(crate) fn schema_type(schema: &Value) -> Option<String> {
    match &schema["type"] {
        Value::String(ty) => return Some(ty.to_lowercase()),
        Value::Array(types) => {
            let named = types.iter().filter_map(Value::as_str);
            let ty = named.into_iter().find(|ty| *ty != "null").unwrap_or("null");
            return Some(ty.to_lowercase());
        }
        _ => {}
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(choices) = schema[union].as_array() {
            return choices
                .iter()
                .filter_map(schema_type)
                .find(|ty| ty != "null");
        }
    }
    if schema.get("properties").is_some() {
        return Some("object".into());
    }
    if schema.get("items").is_some() {
        return Some("array".into());
    }
    let values: Vec<&Value> = schema["enum"]
        .as_array()?
        .iter()
        .filter(|value| !value.is_null())
        .collect();
    let all = |test: fn(&Value) -> bool| values.iter().all(|value| test(value));
    let ty = if values.is_empty() {
        "null"
    } else if all(Value::is_string) {
        "string"
    } else if all(Value::is_boolean) {
        "boolean"
    } else if all(|v| v.is_i64() || v.is_u64()) {
        "integer"
    } else if all(Value::is_number) {
        "number"
    } else {
        return None;
    };
    Some(ty.into())
}

/// `raw` as Qwen4's parser converts it: the JSON value of type `ty` (any type when `None`), or `None`
/// when it is not one and stays text.
pub(crate) fn typed_value(raw: &str, ty: Option<&str>) -> Option<Value> {
    if ty == Some("string") {
        return None;
    }
    let value: Value = serde_json::from_str(raw.trim()).ok()?;
    let matches = match ty {
        Some("integer") => {
            if let Some(whole) = value
                .as_f64()
                .filter(|v| value.is_f64() && v.fract() == 0.0 && v.abs() < 2f64.powi(63))
            {
                return Some(Value::from(whole as i64));
            }
            value.is_i64() || value.is_u64()
        }
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        Some("null") => value.is_null(),
        _ => true,
    };
    matches.then_some(value)
}

/// A tool / function call: the model's output (parsed from a `<tool_call>` block by
/// [`ToolCallSegmenter`]) and the multi-turn input dual — a prior assistant turn's call, carried on
/// [`Message::tool_calls`](crate::Message::tool_calls) and re-rendered by the chat template.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolCall {
    /// The called function's name.
    pub name: String,
    /// The call arguments as an ordered name→value map. Parsed-output values are coerced to their
    /// declared schema type when known, else kept as the raw emitted string; insertion order is
    /// preserved (serde_json `preserve_order`) so a round-tripped call re-renders faithfully.
    pub arguments: Map<String, Value>,
}

impl ToolCall {
    /// Construct a tool call.
    pub fn new(name: impl Into<String>, arguments: Map<String, Value>) -> Self {
        Self {
            name: name.into(),
            arguments,
        }
    }

    /// The `{"type":"function","function":{"name","arguments"}}` JSON a chat template renders for a
    /// prior assistant turn's tool call (the round-trip dual of parsing).
    pub fn to_template_json(&self) -> Value {
        let mut func = Map::new();
        func.insert("name".into(), Value::String(self.name.clone()));
        func.insert("arguments".into(), Value::Object(self.arguments.clone()));
        let mut obj = Map::new();
        obj.insert("type".into(), Value::String("function".into()));
        obj.insert("function".into(), Value::Object(func));
        Value::Object(obj)
    }
}

/// The tool-call wire format a model's template and parser use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCallFormat {
    /// `<tool_call>…</tool_call>` with JSON or Qwen3.6 XML body.
    Tagged,
    /// `<tool_call>…</tool_call>` with Qwen4's structural tokens and type coercion.
    Qwen4,
    /// Llama 3.2 bare JSON body when the template asks for JSON without wrapper tags.
    BareJson,
    /// Gemma 4's `<|tool_call>call:NAME{k:v,…}<tool_call|>` format.
    Gemma4,
}

impl ToolCallFormat {
    /// Detect the tool-call format implied by a Jinja chat template's source string.
    pub fn from_template_source(source: &str) -> Option<Self> {
        if source.contains("<|tool_call>") {
            Some(Self::Gemma4)
        } else if source.contains("<tool_call>") {
            Some(Self::Tagged)
        } else if source.contains("tool_call")
            && source.contains("respond with JSON for a function call")
        {
            Some(Self::BareJson)
        } else {
            None
        }
    }

    /// Construct the streaming [`ToolCallSegmenter`] for this format, or `None` for formats such as
    /// [`BareJson`](Self::BareJson) that parse the un-tagged reply body as a whole.
    pub fn segmenter(self, tools: &[ToolSpec]) -> Option<ToolCallSegmenter> {
        match self {
            Self::Tagged => Some(ToolCallSegmenter::new(tools)),
            Self::Qwen4 => Some(ToolCallSegmenter::qwen4(tools)),
            Self::Gemma4 => Some(ToolCallSegmenter::gemma4(tools)),
            Self::BareJson => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegmenterSyntax {
    Standard,
    Qwen4,
    Gemma4,
}

impl SegmenterSyntax {
    const fn open(self) -> &'static str {
        match self {
            Self::Standard | Self::Qwen4 => "<tool_call>",
            Self::Gemma4 => "<|tool_call>",
        }
    }

    const fn close(self) -> &'static str {
        match self {
            Self::Standard | Self::Qwen4 => "</tool_call>",
            Self::Gemma4 => "<tool_call|>",
        }
    }
}

/// A streaming parser that lifts tool-call blocks (`<tool_call>…</tool_call>` or Gemma 4's
/// `<|tool_call>…<tool_call|>`) out of a model's answer text.
///
/// Construct with the request's [`ToolSpec`]s (for argument type coercion), then feed each decoded
/// answer-channel delta to [`push`](ToolCallSegmenter::push): it returns the plain-content runs to
/// stream (the answer with tool-call blocks removed) and accumulates the parsed [`ToolCall`]s,
/// recoverable with [`take_calls`](ToolCallSegmenter::take_calls). It holds back the longest suffix
/// that could still begin the next open marker, so a marker split across deltas is matched.
/// Call [`flush`](ToolCallSegmenter::flush) once when generation ends to release any held-back tail.
///
/// It starts outside a block and toggles on each fully-seen marker (open while outside,
/// close while inside), so it handles several calls in one stream; a close marker seen outside a
/// block is ordinary content.
#[derive(Clone, Debug)]
pub struct ToolCallSegmenter {
    /// Declared parameter schemas per tool name, for output coercion.
    schemas: HashMap<String, Map<String, Value>>,
    /// Block delimiter and body parsing syntax.
    syntax: SegmenterSyntax,
    /// Whether we are currently inside a tool-call block.
    in_call: bool,
    /// Decoded content received but not yet emitted — the tail that might still begin the open marker.
    pending: String,
    /// The accumulated body of the current tool-call block (between the markers).
    body: String,
    /// Parsed calls, in order.
    calls: Vec<ToolCall>,
    require_close: bool,
    dedicated_markers: bool,
    /// First body byte after the last ordinary token. A structural delimiter cannot start earlier.
    non_structural_end: usize,
    completion: ToolCallCompletion,
}

/// Whether a strict reply's tool-call blocks all contained complete calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolCallCompletion {
    /// Every observed tool block closed successfully, including when there were no blocks.
    #[default]
    Complete,
    /// At least one tool block was unfinished or malformed. No calls from this reply may be executed.
    Incomplete,
}

impl ToolCallSegmenter {
    /// Build a segmenter that coerces arguments against `tools`' declared schemas. Pass `&[]` to keep
    /// every argument as a raw string (no schema-typed coercion). An argument whose schema has no
    /// plain `type` stays a string, as in the parser Qwen published with Qwen3-Coder, whose call
    /// format Qwen3.5 and Qwen3.8 use.
    pub fn new(tools: &[ToolSpec]) -> Self {
        Self::with_syntax(tools, SegmenterSyntax::Standard)
    }

    /// [`new`](Self::new) for a Qwen4 model, whose published parser infers a type the schema leaves
    /// out, reads an argument without any type as JSON when it is JSON, and keeps the text of a value
    /// that does not fit its type.
    pub fn qwen4(tools: &[ToolSpec]) -> Self {
        Self::with_syntax(tools, SegmenterSyntax::Qwen4)
    }

    /// [`new`](Self::new) for Gemma 4 (`<|tool_call>call:NAME{k:v,…}<tool_call|>`), where strings use
    /// `<|"|>…<|"|>` delimiters and object keys are unquoted identifiers.
    pub fn gemma4(tools: &[ToolSpec]) -> Self {
        Self::with_syntax(tools, SegmenterSyntax::Gemma4)
    }

    fn with_syntax(tools: &[ToolSpec], syntax: SegmenterSyntax) -> Self {
        let schemas = tools
            .iter()
            .map(|t| (t.name.clone(), t.param_schemas()))
            .collect();
        Self {
            schemas,
            syntax,
            in_call: false,
            pending: String::new(),
            body: String::new(),
            calls: Vec::new(),
            require_close: false,
            dedicated_markers: false,
            non_structural_end: 0,
            completion: ToolCallCompletion::Complete,
        }
    }

    /// Require every tool call to end with its structural close marker. Supply
    /// [`Tokenizer::has_dedicated_markers`](crate::Tokenizer::has_dedicated_markers) for the
    /// token source. Dedicated closing markers end the current block even when it is malformed.
    /// Configure before pushing text. After [`Self::flush`], check [`Self::completion`].
    pub fn require_close(mut self, dedicated_markers: bool) -> Self {
        self.require_close = true;
        self.dedicated_markers = dedicated_markers;
        self
    }

    /// The completion status after [`Self::flush`] in strict mode.
    pub fn completion(&self) -> ToolCallCompletion {
        self.completion
    }

    /// Whether the segmenter is currently inside a tool-call block.
    pub fn in_call(&self) -> bool {
        self.in_call
    }

    /// Feed the next decoded answer-channel `delta`. Returns the plain-content runs now safe to emit,
    /// in order, with tool-call blocks removed. A single delta may cross block boundaries (so it can
    /// produce several content runs) or only extend a partial marker / a block body (none). Empty
    /// runs are never returned.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        if self.require_close {
            self.push_token(delta, true)
        } else {
            self.scan(delta, 0)
        }
    }

    /// Feed the text that `token` decoded to, for a tokenizer that has dedicated marker tokens.
    /// `structural` is [`Tokenizer::is_structural`](crate::Tokenizer::is_structural) of that token.
    /// Text of any other token is content or call body as it is, even when it spells a marker: an
    /// argument may hold `</tool_call>` or `<tool_call|>`.
    pub fn push_token(&mut self, delta: &str, structural: bool) -> Vec<String> {
        if structural {
            // A tokenizer without dedicated marker tokens marks every token structural, so its
            // close marker can span several deltas: search from far enough back to see a marker
            // the delta completes. The open-marker search already covers all held-back text.
            let close_len = self.syntax.close().len();
            let mut searched = self.body.len().saturating_sub(close_len - 1);
            if self.require_close {
                searched = searched.max(self.non_structural_end);
            }
            while !self.body.is_char_boundary(searched) {
                searched -= 1;
            }
            return self.scan(delta, searched);
        }
        if self.in_call {
            self.body.push_str(delta);
            if self.require_close {
                self.non_structural_end = self.body.len();
            }
            return Vec::new();
        }
        self.pending.push_str(delta);
        if self.pending.is_empty() {
            return Vec::new();
        }
        vec![std::mem::take(&mut self.pending)]
    }

    /// [`push`](Self::push), taking the first `searched` bytes of an open block's body as holding no
    /// close marker.
    fn scan(&mut self, delta: &str, mut searched: usize) -> Vec<String> {
        let open = self.syntax.open();
        let close = self.syntax.close();
        if self.in_call {
            self.body.push_str(delta);
        } else {
            self.pending.push_str(delta);
        }
        let mut out: Vec<String> = Vec::new();
        loop {
            if self.in_call {
                // Inside a block: consume up to the close marker, parse the body, return to content.
                let Some(pos) = self.body[searched..].find(close) else {
                    break; // still accumulating this block's body
                };
                let pos = searched + pos;
                let call = self.parse_block(&self.body[..pos]);
                if self.require_close && call.is_none() {
                    if !self.dedicated_markers {
                        // The same spelling may be part of a legacy tokenizer's argument text.
                        searched = pos + close.len();
                        continue;
                    }
                    self.calls.clear();
                    self.completion = ToolCallCompletion::Incomplete;
                }
                searched = 0;
                let rest = self.body[pos + close.len()..].to_string();
                self.body.clear();
                self.non_structural_end = 0;
                if let Some(call) = call.filter(|_| self.completion == ToolCallCompletion::Complete)
                {
                    self.calls.push(call);
                }
                // Text after the close belongs to content; re-scan it for a following block.
                self.pending.push_str(&rest);
                self.in_call = false;
                continue;
            }
            // Outside a block: emit content up to the open marker, then enter the block.
            if let Some(pos) = self.pending.find(open) {
                if pos > 0 {
                    out.push(self.pending[..pos].to_string());
                }
                let rest = self.pending[pos + open.len()..].to_string();
                self.pending.clear();
                self.body.push_str(&rest);
                self.in_call = true;
                continue;
            }
            // No full open marker: hold back the longest suffix that is a proper prefix of it (it
            // might complete on a later delta); emit everything before it as content.
            let hold = max_partial_suffix(&self.pending, open);
            let safe = self.pending.len() - hold;
            if safe > 0 {
                out.push(self.pending[..safe].to_string());
                self.pending.drain(..safe);
            }
            break;
        }
        out
    }

    /// Release any held-back tail when generation finishes. A held partial open marker that never
    /// completed is content; an unterminated block (the model stopped mid-call) is parsed
    /// best-effort, and if that fails its raw text is surfaced as content so nothing is silently
    /// lost. In strict mode, an unterminated block invalidates the reply's calls and is discarded.
    /// Call once, at end of generation. Returns the content runs (possibly empty).
    pub fn flush(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if self.in_call {
            let body = std::mem::take(&mut self.body);
            if self.require_close {
                self.calls.clear();
                self.completion = ToolCallCompletion::Incomplete;
            } else if let Some(call) = self.parse_block(&body) {
                self.calls.push(call);
            } else if !body.is_empty() {
                out.push(format!("{}{body}", self.syntax.open()));
            }
            self.in_call = false;
            self.non_structural_end = 0;
        }
        if !self.pending.is_empty() {
            out.push(std::mem::take(&mut self.pending));
        }
        out
    }

    /// The parsed calls so far.
    pub fn calls(&self) -> &[ToolCall] {
        &self.calls
    }

    /// Take the parsed calls, leaving the segmenter holding none.
    pub fn take_calls(&mut self) -> Vec<ToolCall> {
        std::mem::take(&mut self.calls)
    }

    /// Parse a tool-call block body (markers already stripped) using the segmenter's syntax.
    fn parse_block(&self, block: &str) -> Option<ToolCall> {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            return None;
        }
        let call = match self.syntax {
            SegmenterSyntax::Gemma4 => parse_gemma4_call(trimmed)?,
            SegmenterSyntax::Standard | SegmenterSyntax::Qwen4 => {
                if trimmed.starts_with('{') {
                    parse_json_call(trimmed, self.require_close)?
                } else {
                    parse_xml_call(trimmed, self.require_close)?
                }
            }
        };
        Some(self.coerce(call))
    }

    /// Coerce each raw-string argument to its declared schema type (number / integer / boolean /
    /// array / object → JSON-parsed; string / undeclared / unknown-tool → kept as-is). A value that does
    /// not parse as the declared type is left as the raw string rather than dropped.
    fn coerce(&self, mut call: ToolCall) -> ToolCall {
        let Some(schemas) = self.schemas.get(&call.name) else {
            return call;
        };
        for (k, v) in call.arguments.iter_mut() {
            let (Value::String(raw), Some(schema)) = (&*v, schemas.get(k)) else {
                continue;
            };
            let typed = match self.syntax {
                SegmenterSyntax::Qwen4 => typed_value(raw, schema_type(schema).as_deref()),
                SegmenterSyntax::Standard | SegmenterSyntax::Gemma4 => {
                    match schema["type"].as_str() {
                        None | Some("string") => None,
                        Some(_) => serde_json::from_str(raw.trim()).ok(),
                    }
                }
            };
            if let Some(typed) = typed {
                *v = typed;
            }
        }
        call
    }
}

/// Parse Gemma 4's tool-call body: `call:NAME{k1:v1,k2:v2}` where strings are delimited by
/// `<|"|>...<|"|>` and object keys may be unquoted identifiers or delimited strings.
fn parse_gemma4_call(body: &str) -> Option<ToolCall> {
    let rest = body.trim().strip_prefix("call:")?;
    let brace = rest.find('{')?;
    let name = rest[..brace].trim();
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
    {
        return None;
    }
    let mut parser = Gemma4ArgParser {
        src: &rest[brace..],
        pos: 0,
    };
    let arguments = parser.parse_object()?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return None;
    }
    Some(ToolCall {
        name: name.to_string(),
        arguments,
    })
}

const GEMMA4_STR_DELIM: &str = "<|\"|>";

struct Gemma4ArgParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Gemma4ArgParser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        let trimmed = self.rest().trim_start();
        self.pos = self.src.len() - trimmed.len();
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn advance(&mut self, bytes: usize) {
        self.pos += bytes;
    }

    fn parse_gemma4_string(&mut self) -> Option<String> {
        let after_open = self.rest().strip_prefix(GEMMA4_STR_DELIM)?;
        let end = after_open.find(GEMMA4_STR_DELIM)?;
        let text = &after_open[..end];
        self.pos += GEMMA4_STR_DELIM.len() + end + GEMMA4_STR_DELIM.len();
        Some(text.to_string())
    }

    fn parse_json_string(&mut self) -> Option<String> {
        let rest = self.rest();
        if !rest.starts_with('"') {
            return None;
        }
        let mut de = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        let parsed = de.next()?.ok()?;
        let consumed = de.byte_offset();
        self.pos += consumed;
        Some(parsed)
    }

    fn parse_key(&mut self) -> Option<String> {
        self.skip_ws();
        if self.rest().starts_with(GEMMA4_STR_DELIM) {
            return self.parse_gemma4_string();
        }
        if self.rest().starts_with('"') {
            return self.parse_json_string();
        }
        let colon = self.rest().find(':')?;
        let key = self.rest()[..colon].trim_end();
        if key.is_empty() || key.contains(['{', '}', '[', ']', ',']) {
            return None;
        }
        self.pos += colon;
        Some(key.to_string())
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_ws();
        if self.rest().starts_with(GEMMA4_STR_DELIM) {
            return Some(Value::String(self.parse_gemma4_string()?));
        }
        match self.peek()? {
            '{' => self.parse_object().map(Value::Object),
            '[' => self.parse_array().map(Value::Array),
            '"' => self.parse_json_string().map(Value::String),
            _ => self.parse_primitive(),
        }
    }

    fn parse_primitive(&mut self) -> Option<Value> {
        let rest = self.rest();
        let end = rest
            .find(|c: char| matches!(c, ',' | '}' | ']') || c.is_ascii_whitespace())
            .unwrap_or(rest.len());
        if end == 0 {
            return None;
        }
        let atom = &rest[..end];
        self.pos += end;
        match atom {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            "null" => Some(Value::Null),
            _ => serde_json::from_str::<serde_json::Number>(atom)
                .ok()
                .map(Value::Number),
        }
    }

    fn parse_object(&mut self) -> Option<Map<String, Value>> {
        self.skip_ws();
        if self.peek() != Some('{') {
            return None;
        }
        self.advance(1);
        let mut map = Map::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.advance(1);
            return Some(map);
        }
        loop {
            let key = self.parse_key()?;
            self.skip_ws();
            if self.peek() != Some(':') {
                return None;
            }
            self.advance(1);
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek()? {
                ',' => {
                    self.advance(1);
                    self.skip_ws();
                    if self.peek() == Some('}') {
                        self.advance(1);
                        break;
                    }
                }
                '}' => {
                    self.advance(1);
                    break;
                }
                _ => return None,
            }
        }
        Some(map)
    }

    fn parse_array(&mut self) -> Option<Vec<Value>> {
        self.skip_ws();
        if self.peek() != Some('[') {
            return None;
        }
        self.advance(1);
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.advance(1);
            return Some(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek()? {
                ',' => {
                    self.advance(1);
                    self.skip_ws();
                    if self.peek() == Some(']') {
                        self.advance(1);
                        break;
                    }
                }
                ']' => {
                    self.advance(1);
                    break;
                }
                _ => return None,
            }
        }
        Some(items)
    }
}

/// Parse the Qwen XML call body: `<function=NAME>` then zero or more
/// `<parameter=KEY>VALUE</parameter>`, then `</function>`. Returns `None` if there is no
/// `<function=…>` opening with a non-empty name.
fn parse_xml_call(body: &str, require_close: bool) -> Option<ToolCall> {
    const FN: &str = "<function=";
    const PARAM: &str = "<parameter=";
    let fstart = body.find(FN)? + FN.len();
    if require_close && fstart != FN.len() {
        return None;
    }
    let nend = body[fstart..].find('>')? + fstart;
    let name = body[fstart..nend].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut arguments = Map::new();
    let mut rest = &body[nend + 1..];
    while let Some(ps) = rest.find(PARAM) {
        if require_close && !rest[..ps].trim().is_empty() {
            return None;
        }
        let kstart = ps + PARAM.len();
        let kend = rest[kstart..].find('>')? + kstart;
        let key = rest[kstart..kend].trim().to_string();
        let (value, after) = parse_xml_value(&rest[kend + 1..])?;
        arguments.insert(key, Value::String(value.to_string()));
        rest = after;
    }
    if require_close && rest.trim() != "</function>" {
        return None;
    }
    Some(ToolCall { name, arguments })
}

/// Split a parameter's value from what follows its `</parameter>`. The format puts a value on lines
/// of its own, and then everything between the two line breaks is the value: a code argument keeps
/// its indentation, and may contain `</parameter>` inside a line. A model may leave out the second
/// line break, so a `</parameter>` that the call continues or ends after also closes the value. A
/// value written inline ends at the first `</parameter>` and is trimmed.
fn parse_xml_value(text: &str) -> Option<(&str, &str)> {
    const END: &str = "</parameter>";
    if let Some(framed) = text.strip_prefix("\r\n").or(text.strip_prefix('\n')) {
        for (at, _) in framed.match_indices(END) {
            let (value, after) = (&framed[..at], &framed[at + END.len()..]);
            if let Some(value) = value.strip_suffix('\n') {
                return Some((value.strip_suffix('\r').unwrap_or(value), after));
            }
            let next = after.trim_start();
            if next.is_empty() || next.starts_with("<parameter=") || next.starts_with("</function>")
            {
                return Some((value, after));
            }
        }
    }
    let (value, after) = text.split_once(END)?;
    Some((value.trim(), after))
}

/// Parse a JSON / Hermes call body: `{"name": "...", "arguments": {...}}` (arguments may also be a
/// JSON-encoded string, or absent). Llama 3.2's shipped template names the same object
/// `parameters`; accept that exact alias as well. Returns `None` if it isn't a JSON object with a
/// string `name`.
fn parse_json_call(body: &str, require_close: bool) -> Option<ToolCall> {
    let v: Value = serde_json::from_str(body).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments").or_else(|| v.get("parameters")) {
        Some(Value::Object(m)) => Some(m.clone()),
        Some(Value::String(s)) => serde_json::from_str::<Map<String, Value>>(s).ok(),
        Some(_) => None,
        None => Some(Map::new()),
    };
    let arguments = if require_close {
        arguments?
    } else {
        arguments.unwrap_or_default()
    };
    Some(ToolCall { name, arguments })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather_tool() -> ToolSpec {
        ToolSpec::new(
            "get_weather",
            "Get the weather for a city",
            json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"}
                },
                "required": ["location"]
            }),
        )
    }

    /// Drive a segmenter over deltas; return the concatenated streamed content and the parsed calls.
    fn run(tools: &[ToolSpec], deltas: &[&str]) -> (String, Vec<ToolCall>) {
        let mut seg = ToolCallSegmenter::new(tools);
        let mut content = String::new();
        for d in deltas {
            for c in seg.push(d) {
                content.push_str(&c);
            }
        }
        for c in seg.flush() {
            content.push_str(&c);
        }
        (content, seg.take_calls())
    }

    #[test]
    fn to_template_json_is_openai_function_shape_in_order() {
        let v = weather_tool().to_template_json();
        // Insertion order preserved: type before function, name before description before parameters.
        assert_eq!(
            serde_json::to_string(&v).unwrap(),
            r#"{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city","parameters":{"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}},"required":["location"]}}}"#
        );
    }

    #[test]
    fn xml_call_in_one_delta_parses_and_strips() {
        let block = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = run(&[weather_tool()], &[block]);
        assert_eq!(content, "Let me check.\n");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
    }

    #[test]
    fn xml_arguments_coerced_to_schema_types() {
        let block = "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let (_content, calls) = run(&[weather_tool()], &[block]);
        let args = &calls[0].arguments;
        assert_eq!(
            args.get("location"),
            Some(&json!("Paris")),
            "string stays string"
        );
        assert_eq!(args.get("days"), Some(&json!(3)), "integer coerced");
        assert_eq!(args.get("metric"), Some(&json!(true)), "boolean coerced");
        // Argument order is insertion order, not alphabetical.
        let keys: Vec<&String> = args.keys().collect();
        assert_eq!(keys, vec!["location", "days", "metric"]);
    }

    /// A code argument is the text between the line breaks the format adds, not a trimmed copy.
    #[test]
    fn xml_value_on_its_own_lines_is_verbatim() {
        for (value, expected) in [
            (
                "\n    def f():\n        pass\n\n",
                "    def f():\n        pass\n",
            ),
            ("\r\n  x\r\n", "  x"),
            ("\na </parameter> b\n", "a </parameter> b"),
            ("\n\n", ""),
            (" inline ", "inline"),
        ] {
            let call = format!(
                "<tool_call><function=f><parameter=x>{value}</parameter>\
                 <parameter=y>\n1\n</parameter></function></tool_call>"
            );
            let (_, calls) = run(&[], &[&call]);
            let arguments = json!({"x": expected, "y": "1"});
            assert_eq!(Value::from(calls[0].arguments.clone()), arguments);
        }
    }

    /// A value on its own line whose closing tag is not: the next parameter is still its own.
    #[test]
    fn xml_value_without_its_closing_line_break_ends_at_its_tag() {
        for (first, expected) in [("\nfoo", "foo"), ("\n", ""), ("\n  a\n  b", "  a\n  b")] {
            for end in ["\n</function>\n", "</function>", ""] {
                let call = format!(
                    "<tool_call>\n<function=f>\n<parameter=a>{first}</parameter>\n\
                     <parameter=b>\nbar\n</parameter>\n<parameter=c>{first}</parameter>{end}\
                     </tool_call>"
                );
                let arguments = json!({"a": expected, "b": "bar", "c": expected});
                let chars: Vec<String> = call.chars().map(String::from).collect();
                let streamed: Vec<&str> = chars.iter().map(String::as_str).collect();
                for deltas in [&[call.as_str()][..], &streamed] {
                    let (content, calls) = run(&[], deltas);
                    assert_eq!(content, "");
                    assert_eq!(calls.len(), 1, "{call}");
                    assert_eq!(Value::from(calls[0].arguments.clone()), arguments, "{call}");
                }
            }
        }
    }

    /// Only Qwen4's parser infers a type. The earlier models keep the text of an argument whose
    /// schema states none, and read any JSON, `null` included, for one that does.
    #[test]
    fn an_argument_without_a_stated_type_stays_text_before_qwen4() {
        for (schema, raw, expected) in [
            (json!({}), "12345", json!("12345")),
            (json!({"enum": [1, 2]}), "1", json!("1")),
            (json!({"anyOf": [{"type": "integer"}]}), "1", json!("1")),
            (json!({"type": ["integer", "null"]}), "1", json!("1")),
            (json!({"type": "integer"}), "1", json!(1)),
            (json!({"type": "integer"}), "null", Value::Null),
            (json!({"type": "integer"}), "x", json!("x")),
        ] {
            let parameters = json!({"type": "object", "properties": {"x": schema.clone()}});
            let call = format!(
                "<tool_call><function=f><parameter=x>\n{raw}\n</parameter></function></tool_call>"
            );
            let (_, calls) = run(&[ToolSpec::new("f", "", parameters)], &[&call]);
            assert_eq!(calls[0].arguments["x"], expected, "{schema}");
        }
    }

    #[test]
    fn a_qwen4_argument_is_coerced_only_to_a_value_of_its_type() {
        for (schema, raw, expected) in [
            (json!({"type": "integer"}), "2.0", json!(2)),
            (json!({"type": "integer"}), "2.5", json!("2.5")),
            (json!({"type": "boolean"}), "1", json!("1")),
            (json!({"type": ["null", "INTEGER"]}), "7", json!(7)),
            (
                json!({"oneOf": [{"type": "null"}, {"items": {}}]}),
                "[1]",
                json!([1]),
            ),
            (json!({"enum": ["1", "2"]}), "1", json!("1")),
            (json!({"enum": [1, 2]}), "1", json!(1)),
            (json!({"enum": [true]}), "true", json!(true)),
            (json!({"enum": [0.5, 1]}), "1", json!(1)),
            (json!({"properties": {}}), "{\"a\": 1}", json!({"a": 1})),
            (json!({"properties": {}}), "[]", json!("[]")),
            // A parameter whose type nobody stated may be any JSON value, or plain text.
            (json!({}), "[1]", json!([1])),
            (json!({}), "plain", json!("plain")),
        ] {
            let parameters = json!({"type": "object", "properties": {"x": schema.clone()}});
            let tool = ToolSpec::new("f", "", parameters);
            let call = format!(
                "<tool_call><function=f><parameter=x>\n{raw}\n</parameter></function></tool_call>"
            );
            let mut seg = ToolCallSegmenter::qwen4(&[tool]);
            assert!(seg.push(&call).is_empty());
            assert_eq!(seg.calls()[0].arguments["x"], expected, "{schema}");
        }
    }

    #[test]
    fn without_schema_arguments_stay_strings() {
        let block = "<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let (_c, calls) = run(&[], &[block]);
        assert_eq!(calls[0].arguments.get("days"), Some(&json!("3")));
    }

    #[test]
    fn block_split_across_deltas_byte_by_byte() {
        // The whole call arrives one byte per delta; no marker byte may leak into content.
        let block = "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>";
        let deltas: Vec<String> = block.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = deltas.iter().map(String::as_str).collect();
        let (content, calls) = run(&[weather_tool()], &refs);
        assert_eq!(
            content, "",
            "all markup is consumed, nothing leaks to content"
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
    }

    #[test]
    fn json_hermes_form_parses() {
        let block = r#"<tool_call>{"name": "get_weather", "arguments": {"location": "Paris", "days": 2}}</tool_call>"#;
        let (content, calls) = run(&[weather_tool()], &[block]);
        assert_eq!(content, "");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
        assert_eq!(
            calls[0].arguments.get("days"),
            Some(&json!(2)),
            "JSON args keep their type"
        );
    }

    #[test]
    fn multiple_calls_in_one_stream() {
        let block = "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=location>\nRome\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = run(&[weather_tool()], &[block]);
        assert_eq!(
            content.trim(),
            "",
            "only the inter-call separator is content"
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
        assert_eq!(calls[1].arguments.get("location"), Some(&json!("Rome")));
    }

    #[test]
    fn llama_json_parameters_alias_is_preserved() {
        let block = r#"<tool_call>{"name":"get_weather","parameters":{"location":"Paris","days":2}}</tool_call>"#;
        let (content, calls) = run(&[weather_tool()], &[block]);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
        assert_eq!(calls[0].arguments.get("days"), Some(&json!(2)));
    }

    #[test]
    fn no_tool_call_is_all_content() {
        let (content, calls) = run(&[weather_tool()], &["The weather in Paris is sunny."]);
        assert_eq!(content, "The weather in Paris is sunny.");
        assert!(calls.is_empty());
    }

    #[test]
    fn stray_close_marker_outside_block_is_content() {
        // A bare `</tool_call>` that never opened is ordinary text, not a transition.
        let (content, calls) = run(&[weather_tool()], &["see </tool_call> here"]);
        assert_eq!(content, "see </tool_call> here");
        assert!(calls.is_empty());
    }

    #[test]
    fn partial_open_that_is_not_a_marker_is_flushed_as_content() {
        // "<tool" looks like the start of "<tool_call>"; generation ends → it is content.
        let (content, calls) = run(&[weather_tool()], &["pick a <tool"]);
        assert_eq!(content, "pick a <tool");
        assert!(calls.is_empty());
    }

    #[test]
    fn unterminated_block_surfaces_raw_text_on_flush() {
        // The model opened a block then stopped before a parsable function — no call, no lost text.
        let (content, calls) = run(&[weather_tool()], &["<tool_call>\noops "]);
        assert_eq!(content, "<tool_call>\noops ");
        assert!(calls.is_empty());
    }

    #[test]
    fn unterminated_but_parsable_block_yields_a_call_on_flush() {
        // A complete function with no closing `</tool_call>` (model hit the token budget) still parses.
        let (content, calls) = run(
            &[weather_tool()],
            &["<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>"],
        );
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
    }

    #[test]
    fn strict_tool_completion_discards_the_reply_calls_if_a_later_block_is_unfinished() {
        let body = "<function=get_weather><parameter=location>Paris</parameter></function>";
        for format in [ToolCallFormat::Tagged, ToolCallFormat::Qwen4] {
            for (last_piece, expected, count) in [
                ("call>", ToolCallCompletion::Complete, 2),
                ("", ToolCallCompletion::Incomplete, 0),
            ] {
                let mut seg = format
                    .segmenter(&[weather_tool()])
                    .unwrap()
                    .require_close(false);
                let mut text = seg.push_token("answer <tool_call>", true);
                for (piece, structural) in [
                    (body, false),
                    ("</tool_call><tool_call>", true),
                    (body, false),
                    ("</tool_", true),
                    (last_piece, true),
                ] {
                    text.extend(seg.push_token(piece, structural));
                }
                text.extend(seg.flush());
                assert_eq!(text.concat(), "answer ");
                assert_eq!(seg.completion(), expected);
                assert_eq!(seg.take_calls().len(), count);
            }
        }
    }

    #[test]
    fn strict_tool_completion_preserves_marker_text_in_legacy_xml_and_json_arguments() {
        for body in [
            "<function=get_weather><parameter=location>a</tool_call>b</parameter></function>",
            r#"{"name":"get_weather","arguments":{"location":"a</tool_call>b"}}"#,
        ] {
            let mut seg = ToolCallSegmenter::new(&[weather_tool()]).require_close(false);
            let reply = format!("<tool_call>{body}</tool_call>");
            for ch in reply.chars() {
                assert!(seg.push_token(ch.encode_utf8(&mut [0; 4]), true).is_empty());
            }
            assert!(seg.flush().is_empty());
            assert_eq!(seg.completion(), ToolCallCompletion::Complete);
            let calls = seg.take_calls();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].arguments["location"], "a</tool_call>b");
        }
    }

    #[test]
    fn malformed_dedicated_block_invalidates_all_calls_at_its_close() {
        let tools = [weather_tool()];
        let body = "<function=get_weather><parameter=location>Paris</parameter></function>";
        for parser in [
            ToolCallSegmenter::new(&tools),
            ToolCallSegmenter::qwen4(&tools),
        ] {
            let mut parser = parser.require_close(true);
            let open = parser.syntax.open();
            let close = parser.syntax.close();
            for (body, expected_count) in [(body, 1), ("unfinished function", 0), (body, 0)] {
                assert!(parser.push_token(open, true).is_empty());
                assert!(parser.push_token(body, false).is_empty());
                assert!(parser.push_token(close, true).is_empty());
                assert!(!parser.in_call());
                assert_eq!(parser.calls().len(), expected_count);
            }
            assert_eq!(parser.completion(), ToolCallCompletion::Incomplete);
            assert_eq!(
                parser.push_token("ordinary answer", false),
                ["ordinary answer"]
            );
            assert!(parser.flush().is_empty());
            assert!(parser.take_calls().is_empty());
        }
    }

    #[test]
    fn strict_tool_completion_requires_marker_token_provenance() {
        let mut seg = ToolCallSegmenter::qwen4(&[weather_tool()]).require_close(true);
        seg.push_token("<tool_call>", true);
        seg.push_token(
            "<function=get_weather><parameter=location>a</tool_call>b</parameter></function>",
            false,
        );
        seg.push_token("</tool_call", false);
        seg.push_token(">", true);
        assert!(seg.flush().is_empty());
        assert_eq!(seg.completion(), ToolCallCompletion::Incomplete);
        assert!(seg.take_calls().is_empty());

        let mut seg = ToolCallSegmenter::qwen4(&[weather_tool()]).require_close(true);
        seg.push_token("<tool_call>", true);
        seg.push_token(
            "<function=get_weather><parameter=location>a</tool_call>b</parameter></function>",
            false,
        );
        seg.push_token("</tool_call>", true);
        assert!(seg.flush().is_empty());
        assert_eq!(seg.completion(), ToolCallCompletion::Complete);
        let calls = seg.take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["location"], "a</tool_call>b");
    }

    #[test]
    fn strict_tool_completion_requires_explicit_json_arguments_to_be_an_object() {
        for (arguments, expected) in [
            ("", Some(json!({}))),
            (
                r#","arguments":{"value":true}"#,
                Some(json!({"value": true})),
            ),
            (
                r#","arguments":"{\"value\":true}""#,
                Some(json!({"value": true})),
            ),
            (r#","arguments":"unfinished""#, None),
            (r#","arguments":"null""#, None),
            (r#","arguments":null"#, None),
            (r#","arguments":[1]"#, None),
            (r#","parameters":false"#, None),
        ] {
            let reply = format!(r#"<tool_call>{{"name":"lookup"{arguments}}}</tool_call>"#);
            let mut seg = ToolCallSegmenter::new(&[]).require_close(false);
            assert!(seg.push(&reply).is_empty());
            assert!(seg.flush().is_empty());
            if let Some(expected) = expected {
                assert_eq!(seg.completion(), ToolCallCompletion::Complete);
                let calls = seg.take_calls();
                assert_eq!(calls.len(), 1);
                assert_eq!(Value::Object(calls[0].arguments.clone()), expected);
            } else {
                assert_eq!(seg.completion(), ToolCallCompletion::Incomplete);
                assert!(seg.take_calls().is_empty());
                let (_, legacy_calls) = run(&[], &[&reply]);
                assert_eq!(legacy_calls.len(), 1);
                assert!(legacy_calls[0].arguments.is_empty());
            }
        }
    }

    #[test]
    fn content_before_and_no_content_after() {
        // Reasoning/content may precede the call (Qwen3.6 allows natural language before, not after).
        let (content, calls) = run(
            &[weather_tool()],
            &[
                "I'll look that up for you. ",
                "<tool_call>\n<function=get_weather>\n<parameter=location>\nTokyo\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(content, "I'll look that up for you. ");
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Tokyo")));
    }

    /// Drive a segmenter as a provider does for a tokenizer without dedicated marker tokens: every
    /// delta goes through [`push_token`](ToolCallSegmenter::push_token) as structural.
    fn run_legacy_tokens(tools: &[ToolSpec], deltas: &[&str]) -> (String, Vec<ToolCall>) {
        let mut seg = ToolCallSegmenter::new(tools);
        let mut content = String::new();
        for d in deltas {
            content.extend(seg.push_token(d, true));
        }
        content.extend(seg.flush());
        (content, seg.take_calls())
    }

    #[test]
    fn legacy_tokens_find_a_close_marker_split_across_deltas_before_answer_text() {
        let (content, calls) = run_legacy_tokens(
            &[weather_tool()],
            &[
                "<tool_call>",
                "\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n",
                "</",
                "tool",
                "_call",
                ">",
                " It is sunny.",
            ],
        );
        assert_eq!(content, " It is sunny.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
    }

    #[test]
    fn legacy_tokens_find_a_split_close_marker_before_a_second_call() {
        let (content, calls) = run_legacy_tokens(
            &[weather_tool()],
            &[
                "<tool_call>",
                "\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n",
                "</tool",
                "_call>\n<tool",
                "_call>\n<function=get_weather>\n<parameter=location>\nRome\n</parameter>\n</function>\n",
                "</tool_",
                "call>",
            ],
        );
        assert_eq!(content, "\n");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments.get("location"), Some(&json!("Paris")));
        assert_eq!(calls[1].arguments.get("location"), Some(&json!("Rome")));
    }

    #[test]
    fn legacy_tokens_parse_a_json_call_whose_close_marker_is_split() {
        // The last delta ends the stream inside nothing: flush must not see leftover close markup.
        let (content, calls) = run_legacy_tokens(
            &[weather_tool()],
            &[
                "<tool_call>",
                r#"{"name": "get_weather", "arguments": {"location": "Paris", "days": 2}}"#,
                "</",
                "tool_call",
                ">",
            ],
        );
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.get("days"), Some(&json!(2)));
    }

    #[test]
    fn a_dedicated_close_token_does_not_complete_a_marker_begun_as_argument_text() {
        // Qwen4: a value may spell part of `</tool_call>` as ordinary text; the dedicated close
        // token that follows still closes the block at its own position.
        let mut seg = ToolCallSegmenter::qwen4(&[weather_tool()]);
        let mut content: Vec<String> = Vec::new();
        content.extend(seg.push_token("<tool_call>", true));
        content.extend(seg.push_token(
            "\n<function=get_weather>\n<parameter=location>\na</tool_call",
            false,
        ));
        content.extend(seg.push_token("\n</parameter>\n</function>\n", false));
        content.extend(seg.push_token("</tool_call>", true));
        content.extend(seg.flush());
        assert!(content.is_empty(), "{content:?}");
        let calls = seg.take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("location"),
            Some(&json!("a</tool_call"))
        );
    }

    #[test]
    fn gemma4_call_parses_unquoted_keys_nested_and_multiple_calls() {
        let call = "<|tool_call>call:get_weather{city:<|\"|>Paris, FR:75<|\"|>,days:2,precision:0.5,dry:true,tag:null,arr:[1,<|\"|>two<|\"|>],filter:{hourly:false}}<tool_call|> then <|tool_call>call:ping{}<tool_call|> done";
        let chars: Vec<String> = call.chars().map(String::from).collect();
        let deltas: Vec<&str> = chars.iter().map(String::as_str).collect();
        for batch in [&[call][..], &deltas] {
            let mut seg = ToolCallSegmenter::gemma4(&[weather_tool()]);
            let mut content = String::new();
            for d in batch {
                for c in seg.push(d) {
                    content.push_str(&c);
                }
            }
            for c in seg.flush() {
                content.push_str(&c);
            }
            let calls = seg.take_calls();
            assert_eq!(content, " then  done");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].name, "get_weather");
            assert_eq!(calls[0].arguments.get("city"), Some(&json!("Paris, FR:75")));
            assert_eq!(calls[0].arguments.get("days"), Some(&json!(2)));
            assert_eq!(calls[0].arguments.get("precision"), Some(&json!(0.5)));
            assert_eq!(calls[0].arguments.get("dry"), Some(&json!(true)));
            assert_eq!(calls[0].arguments.get("tag"), Some(&Value::Null));
            assert_eq!(calls[0].arguments.get("arr"), Some(&json!([1, "two"])));
            assert_eq!(
                calls[0].arguments.get("filter"),
                Some(&json!({"hourly": false}))
            );
            assert_eq!(calls[1].name, "ping");
            assert!(calls[1].arguments.is_empty());
        }
    }

    #[test]
    fn gemma4_token_stream_keeps_ordinary_marker_text_inside_strings() {
        let mut seg = ToolCallSegmenter::gemma4(&[weather_tool()]);
        let mut content = Vec::new();
        for (delta, structural) in [
            ("Checking ", false),
            ("<|tool_call>", true),
            ("call:get_weather{city:", false),
            ("<|\"|>", true),
            ("foo<tool_call|>bar", false),
            ("<|\"|>", true),
            (",days:3}", false),
            ("<tool_call|>", true),
            (" after", false),
        ] {
            content.extend(seg.push_token(delta, structural));
        }
        content.extend(seg.flush());
        assert_eq!(content.concat(), "Checking  after");
        let calls = seg.take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments.get("city"),
            Some(&json!("foo<tool_call|>bar"))
        );
        assert_eq!(calls[0].arguments.get("days"), Some(&json!(3)));
    }
}
