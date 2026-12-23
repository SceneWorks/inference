//! Run scripted conversations against a loaded provider and record every reply (SW-7385).
//!
//! A benchmark row is one request; a chat is several, where each request carries the model's own
//! earlier replies: its thinking, its tool calls and the tool's results. This module plays such a
//! script through the contract and writes what came back. It judges nothing — the caller's script
//! reads the record.
//!
//! The scenario is `{"conversations": [...]}`. A conversation has:
//!
//! | key | meaning |
//! |-----|---------|
//! | `id` | its name in the record |
//! | `turns` | user turns in order: `{"text", "images": [path, …]}` (`images` optional, placed before the text). A turn can override `thinking`, `schema` or `constraint`, and set `disable_tools: true` for that turn. |
//! | `max_new_tokens` | the budget of each reply |
//! | `system` | optional system prompt |
//! | `thinking` | optional [`BenchThinking`] spelling (default `default`) |
//! | `sampling` | optional [`parse_bench_sampling`] spec (default `"greedy"`) |
//! | `seed` | optional seed of the sampler, or `null` for none (default 0) |
//! | `speculative` | optional [`BenchOption`] its requests draft under (default: none asked for, so plain decoding) |
//! | `tools` | optional `[{"name", "description", "parameters"}]` |
//! | `tool_results` | tool name → the result text returned for every call to it |
//! | `schema` | optional JSON Schema every reply is constrained to |
//! | `constraint` | optional `"json"`: every reply is any JSON value (not with `schema`) |
//! | `image_soft_token_budget` | optional Gemma 4 soft-token budget (`70`, `140`, `280`, `560`, `1120`) on a conversation or turn |
//!
//! When a reply calls tools, their results are appended and the model replies again, at most
//! [`MAX_TOOL_ROUNDS`] times per user turn.

use crate::speculative::{bench_sample, load_report_json, observe_with, Observed};
use crate::{parse_bench_sampling, BenchMemory, BenchOption, BenchThinking};
use core_llm::{
    AdaptiveSpeculativeReport, Constraint, ConstraintKind, Content, ImageRef, ImageSoftTokenBudget,
    JsonSchema, Message, ReasoningEffort, Role, Sampling, SpeculativeProposer, TextLlm,
    TextLlmCapabilities, TextLlmRequest, ToolSpec,
};
use serde_json::{json, Map, Value};
use std::path::Path;

/// How many times one user turn may call tools before the conversation is recorded as an error.
pub const MAX_TOOL_ROUNDS: usize = 4;

/// Play every conversation of the scenario file `scenario` and write the record to `output`:
/// `header`'s keys, `load` (the load report), `proposers` (those the loaded model can draft with),
/// `memory` (the reader) and `conversations` — per conversation its `id`, the `speculative` it asked
/// for, `replies` and `error` (`null` when it finished). The file is rewritten
/// after each conversation, and one that fails does not stop the next, so a long run that dies
/// keeps what it had.
pub fn run_conversations(
    provider: &dyn TextLlm,
    scenario: &Path,
    output: &Path,
    header: Map<String, Value>,
    memory: Option<&BenchMemory<'_>>,
) -> Result<Value, String> {
    run_conversations_with_guard(provider, scenario, output, header, memory, &mut ())
}

/// Scope a qualification request's operational controls around exactly one ordinary reply.
pub trait ConversationRequestGuard {
    /// Prepare the exact request outside its timed sample and inspect the provider after it returns.
    fn run<T>(
        &mut self,
        request: &TextLlmRequest,
        observe: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String>;

    /// Optional qualification-specific observation after an ordinary reply.
    /// Existing workflows keep their frozen record fields and default behavior.
    fn record_decode(
        &mut self,
        _report: Option<&core_llm::DecodeReport>,
        _reply: &mut Value,
    ) -> Result<(), String> {
        Ok(())
    }
}

impl ConversationRequestGuard for () {
    fn run<T>(
        &mut self,
        _: &TextLlmRequest,
        observe: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        observe()
    }
}

/// Play the same scenario and measure its ordinary replies under an optional request guard.
pub fn run_conversations_with_guard(
    provider: &dyn TextLlm,
    scenario: &Path,
    output: &Path,
    mut header: Map<String, Value>,
    memory: Option<&BenchMemory<'_>>,
    guard: &mut impl ConversationRequestGuard,
) -> Result<Value, String> {
    let spec = read_json(scenario)?;
    let conversations = spec["conversations"]
        .as_array()
        .ok_or("the scenario has no `conversations` array")?;
    header.insert(
        "load".into(),
        provider
            .load_report()
            .as_ref()
            .map_or(Value::Null, load_report_json),
    );
    header.insert(
        "adapter_digest".into(),
        json!(provider
            .adapter_identity()
            .map(|adapter| &adapter.adapter_digest)),
    );
    let capabilities = &provider.descriptor().capabilities;
    let proposers = SpeculativeProposer::ALL
        .into_iter()
        .filter(|&p| capabilities.proposer(p).is_some());
    header.insert("proposers".into(), json!(proposers.collect::<Vec<_>>()));
    header.insert("capabilities".into(), capabilities_json(capabilities));
    header.insert(
        "memory".into(),
        memory.map_or(Value::Null, BenchMemory::to_json),
    );
    let mut done = Vec::new();
    loop {
        header.insert("conversations".into(), json!(done));
        let record = Value::Object(header.clone());
        let text = serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?;
        std::fs::write(output, text + "\n")
            .map_err(|e| format!("write {}: {e}", output.display()))?;
        let Some(conversation) = conversations.get(done.len()) else {
            return Ok(record);
        };
        let mut replies = Vec::new();
        let error = run_conversation(provider, conversation, memory, &mut replies, guard).err();
        done.push(json!({
            "id": conversation["id"],
            "speculative": conversation["speculative"],
            "replies": replies,
            "error": error,
        }));
    }
}

/// What the loaded model advertises (its descriptor's [`TextLlmCapabilities`]), as the record's
/// `capabilities` (SW-7388): a release manifest takes a build's efforts and capabilities from it.
pub fn capabilities_json(caps: &TextLlmCapabilities) -> Value {
    let sampling = |s: &Sampling| {
        json!({
            "temperature": s.temperature,
            "top_p": s.top_p,
            "top_k": s.top_k,
            "presence_penalty": s.presence_penalty,
            "repetition_penalty": s.repetition_penalty,
        })
    };
    json!({
        "max_context_tokens": caps.max_context_tokens,
        "max_new_tokens": caps.max_new_tokens,
        "supports_system_prompt": caps.supports_system_prompt,
        "supports_vision": caps.supports_vision,
        "supports_video": caps.supports_video,
        "supports_audio": caps.supports_audio,
        "supports_thinking": caps.supports_thinking,
        "supports_reasoning_effort": caps.supports_reasoning_effort,
        "reasoning_efforts": caps
            .reasoning_efforts
            .iter()
            .map(|effort| ReasoningEffort::as_str(*effort))
            .collect::<Vec<_>>(),
        "model_sampling_defaults": caps.model_sampling_defaults.map(|d| json!({
            "thinking": sampling(&d.thinking),
            "non_thinking": sampling(&d.non_thinking),
        })),
        "supports_preserve_thinking": caps.supports_preserve_thinking,
        "supports_tools": caps.supports_tools,
        "speculative": caps.speculative_proposers(),
        "tree_verify": caps.tree_verify,
        "prefix_checkpoints": caps.prefix_checkpoints,
        "supported_constraints": caps
            .supported_constraints
            .iter()
            .map(|kind| match kind {
                ConstraintKind::Json => "json",
                ConstraintKind::JsonSchema => "json_schema",
            })
            .collect::<Vec<_>>(),
        "supports_lora_adapter": caps.supports_lora_adapter,
    })
}

/// What a backend's decoder was given for a sequence, without the backend's tensors.
pub struct SequenceTrace {
    /// The prompt with its image placeholders expanded, then the continuation.
    pub ids: Vec<i32>,
    /// Their M-RoPE positions: time, height, width.
    pub positions: [Vec<i32>; 3],
    /// The preprocessed image patches.
    pub pixels: Vec<f32>,
    /// The vision tower's merged output, row by row.
    pub image_features: Vec<f32>,
}

/// A backend's one-call run of a request and a given continuation: the last argument receives each
/// position's logits in order.
pub type SequenceRun<'a> =
    &'a dyn Fn(&TextLlmRequest, &[u32], &mut dyn FnMut(&[f32])) -> Result<SequenceTrace, String>;

/// Run the conversation another implementation recorded, followed by the tokens it chose, and write
/// what `scripts/release/qwen4_acceptance.py` compares.
///
/// `reference` is the directory `scripts/release/qwen4_reference.py` wrote: `reference.json` names
/// the `conversation` in `scenario`, the `greedy` tokens and, per position, the ids of its highest
/// logits (`top_ids`). `output` receives `sequence.json` (`ids`, `positions`, and per position the
/// most likely token `best`, its logit `best_logit` and the logits `at_top` those ids) and the
/// little-endian `pixels.f32` and `features.f32`.
pub fn run_reference_sequence(
    run: SequenceRun<'_>,
    scenario: &Path,
    reference: &Path,
    output: &Path,
) -> Result<(), String> {
    let reference = read_json(&reference.join("reference.json"))?;
    let id = &reference["conversation"];
    let scenario = read_json(scenario)?;
    let spec = scenario["conversations"]
        .as_array()
        .and_then(|all| all.iter().find(|c| c["id"] == *id))
        .ok_or_else(|| format!("the scenario has no conversation {id}"))?;
    let mut request = request(spec)?;
    if let Some(turn_budget) =
        parse_image_soft_token_budget(spec["turns"][0].get("image_soft_token_budget"))?
    {
        request.image_soft_token_budget = Some(turn_budget);
    }
    request.messages.push(user_message(&spec["turns"][0])?);
    let greedy = token_ids(&reference["greedy"])?;
    let top: Vec<Vec<u32>> = reference["top_ids"]
        .as_array()
        .ok_or("the reference has no `top_ids`")?
        .iter()
        .map(token_ids)
        .collect::<Result<_, _>>()?;

    let (mut best, mut best_logit, mut at_top) = (Vec::new(), Vec::new(), Vec::new());
    let trace = run(&request, &greedy, &mut |row| {
        let token = (0..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a });
        let wanted = top.get(best.len()).map_or(&[][..], Vec::as_slice);
        at_top.push(
            wanted
                .iter()
                .map(|&id| row.get(id as usize).copied())
                .collect::<Vec<_>>(),
        );
        best.push(token);
        best_logit.push(row[token]);
    })?;
    let write = |name: &str, bytes: Vec<u8>| {
        let path = output.join(name);
        std::fs::write(&path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
    };
    let raw = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    write("pixels.f32", raw(&trace.pixels))?;
    write("features.f32", raw(&trace.image_features))?;
    let sequence = json!({
        "ids": trace.ids,
        "positions": trace.positions,
        "best": best,
        "best_logit": best_logit,
        "at_top": at_top,
    });
    write("sequence.json", sequence.to_string().into_bytes())
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn token_ids(value: &Value) -> Result<Vec<u32>, String> {
    serde_json::from_value(value.clone()).map_err(|e| format!("token ids: {e}"))
}

fn run_conversation(
    provider: &dyn TextLlm,
    spec: &Value,
    memory: Option<&BenchMemory<'_>>,
    replies: &mut Vec<Value>,
    guard: &mut impl ConversationRequestGuard,
) -> Result<(), String> {
    let mut request = request(spec)?;
    if let Some(option) = spec.get("speculative") {
        let (speculative, verify) =
            BenchOption::from_wire(option)?.request(&provider.descriptor().capabilities);
        request.speculative = Some(speculative);
        request.speculative_verify = verify;
    }
    let default_budget = request.image_soft_token_budget;
    let turns = spec["turns"]
        .as_array()
        .ok_or("a conversation needs a `turns` array")?;
    let (thinking, effort) = (request.thinking, request.reasoning_effort);
    let constraint = request.constraint.clone();
    let tools = request.tools.clone();
    for (turn, user) in turns.iter().enumerate() {
        request.image_soft_token_budget =
            match parse_image_soft_token_budget(user.get("image_soft_token_budget"))? {
                Some(budget) => Some(budget),
                None => default_budget,
            };
        (request.thinking, request.reasoning_effort) = (thinking, effort);
        if let Some(mode) = user.get("thinking") {
            BenchThinking::parse(mode.as_str().ok_or("turn thinking must be a string")?)?
                .apply(&mut request);
        }
        request.constraint = if user.get("schema").is_some() || user.get("constraint").is_some() {
            parse_constraint(user)?
        } else {
            constraint.clone()
        };
        match user.get("disable_tools") {
            Some(Value::Bool(true)) => request.tools.clear(),
            Some(Value::Bool(false)) | None => request.tools.clone_from(&tools),
            _ => return Err("turn disable_tools must be a boolean".into()),
        }
        request.messages.push(user_message(user)?);
        for round in 0.. {
            let reply = guard
                .run(&request, || observe_with(provider, &request, memory))
                .map_err(|e| format!("turn {turn} round {round}: {e}"))?;
            let mut document = reply_json(turn, round, &reply);
            guard.record_decode(reply.report.as_ref(), &mut document)?;
            replies.push(document);
            let calls = reply.tool_calls.clone();
            let mut message = Message::assistant(reply.text).with_tool_calls(reply.tool_calls);
            message.thinking = reply.thinking;
            request.messages.push(message);
            if calls.is_empty() {
                break;
            }
            if round == MAX_TOOL_ROUNDS {
                return Err(format!(
                    "turn {turn} still calls tools after {round} rounds"
                ));
            }
            for call in calls {
                let result = spec["tool_results"][call.name.as_str()]
                    .as_str()
                    .ok_or_else(|| format!("turn {turn} called unknown tool `{}`", call.name))?;
                request.messages.push(Message::text(Role::Tool, result));
            }
        }
    }
    Ok(())
}

/// The conversation's request before its first user turn.
pub(crate) fn request(spec: &Value) -> Result<TextLlmRequest, String> {
    let max_new_tokens = spec["max_new_tokens"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("a conversation needs `max_new_tokens`")?;
    let mut request = TextLlmRequest::new(Vec::new(), max_new_tokens);
    request.seed = match spec.get("seed") {
        None => Some(0),
        Some(Value::Null) => None,
        Some(seed) => Some(
            seed.as_u64()
                .ok_or("`seed` must be a non-negative integer or null")?,
        ),
    };
    if let Some(sampling) = spec.get("sampling") {
        request.sampling = parse_bench_sampling(&sampling.to_string())?;
    } else {
        request.sampling = core_llm::Sampling::greedy();
    }
    BenchThinking::parse(spec["thinking"].as_str().unwrap_or("default"))?.apply(&mut request);
    request.constraint = parse_constraint(spec)?;
    for tool in spec["tools"].as_array().into_iter().flatten() {
        request.tools.push(ToolSpec::new(
            tool["name"].as_str().ok_or("a tool needs a `name`")?,
            tool["description"].as_str().unwrap_or_default(),
            tool["parameters"].clone(),
        ));
    }
    if let Some(system) = spec["system"].as_str() {
        request.messages.push(Message::system(system));
    }
    request.image_soft_token_budget =
        parse_image_soft_token_budget(spec.get("image_soft_token_budget"))?;
    Ok(request)
}

fn parse_image_soft_token_budget(
    value: Option<&Value>,
) -> Result<Option<ImageSoftTokenBudget>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let raw = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    "`image_soft_token_budget` must be an unsigned integer".to_string()
                })?;
            ImageSoftTokenBudget::try_new(raw)
                .map(Some)
                .map_err(|e| e.to_string())
        }
    }
}

fn parse_constraint(spec: &Value) -> Result<Option<Constraint>, String> {
    match (spec.get("schema"), spec.get("constraint")) {
        (Some(schema), None) => JsonSchema::compile(schema)
            .map(|schema| Some(Constraint::JsonSchema(schema)))
            .map_err(|e| format!("schema: {e}")),
        (None, Some(constraint)) if constraint == "json" => Ok(Some(Constraint::Json)),
        (None, None) => Ok(None),
        _ => Err("`constraint` must be \"json\", without `schema`".into()),
    }
}

pub(crate) fn user_message(turn: &Value) -> Result<Message, String> {
    let mut content = Vec::new();
    for path in turn["images"].as_array().into_iter().flatten() {
        let path = path.as_str().ok_or("an image must be a path")?;
        let image = image::open(path)
            .map_err(|e| format!("image {path}: {e}"))?
            .to_rgb8();
        let (width, height) = image.dimensions();
        content.push(Content::Image(ImageRef::new(
            width,
            height,
            image.into_raw(),
        )?));
    }
    content.push(Content::text(
        turn["text"].as_str().ok_or("a turn needs `text`")?,
    ));
    Ok(Message {
        content,
        ..Message::user("")
    })
}

/// One reply's record. `token_ids` are the streamed tokens: the reply's text and thinking without
/// the markers, the tool-call markup or the stop token.
fn reply_json(turn: usize, round: usize, reply: &Observed) -> Value {
    let (sample, timing_source) = bench_sample(reply);
    json!({
        "turn": turn,
        "round": round,
        "prompt_tokens": reply.prompt_tokens,
        "finish_reason": reply.finish.map(|f| format!("{f:?}").to_lowercase()),
        "text": reply.text,
        "thinking": reply.thinking,
        "tool_calls": reply.tool_calls.iter()
            .map(|c| json!({"name": c.name, "arguments": c.arguments}))
            .collect::<Vec<_>>(),
        "token_ids": reply.tokens.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        "sample": sample.to_json(),
        "timing_source": timing_source,
        "decode": reply.report.as_ref().map(|r| json!({
            "path": r.path,
            "proposer": r.proposer.label(),
            "attention": r.attention,
            "kv_cache": r.kv_cache,
            "prefill_forwards": r.prefill_forwards,
            "target_forwards": r.target_forwards,
            "proposed_tokens": r.proposed_tokens,
            "accepted_tokens": r.accepted_tokens,
            "speculative_demoted_at": r.speculative_demoted_at,
            "adaptive_speculative": r.adaptive_speculative.as_ref()
                .map(AdaptiveSpeculativeReport::to_wire_json),
            "fallbacks": r.fallbacks,
        })),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_llm::{
        DecodeReport, FinishReason, MtpCapabilities, ProposerKind, Speculative, StreamEvent,
        TextLlmCapabilities, TextLlmDescriptor, TextLlmOutput, ThinkingMode, ToolCall, Usage,
    };
    use std::cell::RefCell;

    /// Calls `lookup` on the first request, then answers with the last message's text.
    struct Scripted {
        descriptor: TextLlmDescriptor,
        seen: RefCell<Vec<TextLlmRequest>>,
    }

    impl TextLlm for Scripted {
        fn descriptor(&self) -> &TextLlmDescriptor {
            &self.descriptor
        }

        fn validate(&self, _: &TextLlmRequest) -> core_llm::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            request: &TextLlmRequest,
            on_event: &mut dyn FnMut(StreamEvent),
        ) -> core_llm::Result<TextLlmOutput> {
            self.seen.borrow_mut().push(request.clone());
            let text = request.messages.last().unwrap().text_content();
            on_event(StreamEvent::Token {
                id: 7,
                text: text.clone(),
                index: 0,
                channel: core_llm::Channel::Content,
            });
            let first = self.seen.borrow().len() == 1;
            let mut arguments = Map::new();
            arguments.insert("part".into(), json!("KX-4417"));
            Ok(TextLlmOutput {
                text,
                thinking: Some("hm".into()),
                tool_calls: if first {
                    vec![ToolCall::new("lookup", arguments)]
                } else {
                    Vec::new()
                },
                usage: Usage {
                    prompt_tokens: 3,
                    generated_tokens: 1,
                },
                finish_reason: Some(FinishReason::Stop),
                decode: Some(DecodeReport {
                    proposer: ProposerKind::Mtp,
                    proposed_tokens: 5,
                    accepted_tokens: 4,
                    speculative_demoted_at: Some(6),
                    adaptive_speculative: Some(Default::default()),
                    ..Default::default()
                }),
                ..Default::default()
            })
        }
    }

    #[test]
    fn a_tool_call_is_answered_and_carried_into_the_next_turn() {
        let dir = tempfile::tempdir().unwrap();
        let picture = dir.path().join("two.png");
        image::RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6])
            .unwrap()
            .save(&picture)
            .unwrap();
        let scenario = dir.path().join("scenario.json");
        let spec = json!({"conversations": [
            {
                "id": "chat",
                "system": "Be brief.",
                "thinking": "on",
                "sampling": {"temperature": 1.0, "top_k": 20},
                "max_new_tokens": 9,
                "speculative": "auto",
                "tools": [{"name": "lookup", "description": "d", "parameters": {"type": "object"}}],
                "tool_results": {"lookup": "83.15"},
                "turns": [
                    {"text": "price?", "images": [picture]},
                    {"text": "as JSON", "thinking": "off", "disable_tools": true,
                     "schema": {"type": "object", "properties": {"price": {"type": "string"}},
                                "required": ["price"], "additionalProperties": false}},
                    {"text": "thanks"},
                ],
            },
            {"id": "broken", "max_new_tokens": 9, "turns": [{"text": "x", "images": ["absent.png"]}]},
            {"id": "plain", "max_new_tokens": 1, "thinking": "off", "turns": [{"text": "hi"}]},
            {"id": "head", "max_new_tokens": 1, "speculative": {"proposer": "mtp", "depth": "recommended"},
             "turns": [{"text": "hi"}]},
            {"id": "typo", "max_new_tokens": 1, "speculative": "dflash", "turns": [{"text": "hi"}]},
        ]});
        std::fs::write(&scenario, spec.to_string()).unwrap();
        let provider = Scripted {
            descriptor: TextLlmDescriptor {
                id: "scripted".into(),
                family: "stub".into(),
                backend: "test".into(),
                capabilities: TextLlmCapabilities {
                    mtp: Some(MtpCapabilities {
                        max_draft_tokens: 3,
                        recommended_draft_tokens: 2,
                    }),
                    supports_thinking: true,
                    reasoning_efforts: vec![ReasoningEffort::XHigh, ReasoningEffort::Low],
                    supported_constraints: vec![ConstraintKind::JsonSchema],
                    ..Default::default()
                },
            },
            seen: RefCell::new(Vec::new()),
        };
        let output = dir.path().join("record.json");
        let mut header = Map::new();
        header.insert("backend".into(), json!("test"));
        let record = run_conversations(&provider, &scenario, &output, header, None).unwrap();

        let on_disk: Value =
            serde_json::from_str(&std::fs::read_to_string(&output).unwrap()).unwrap();
        assert_eq!(
            on_disk["conversations"][2]["replies"][0]["text"],
            record["conversations"][2]["replies"][0]["text"]
        );
        assert_eq!(record["backend"], "test");
        let chat = &record["conversations"][0];
        assert_eq!(chat["error"], Value::Null);
        let at = |i: usize| (&chat["replies"][i]["turn"], &chat["replies"][i]["round"]);
        assert_eq!(chat["replies"].as_array().unwrap().len(), 4);
        assert_eq!(at(1), (&json!(0), &json!(1)));
        assert_eq!(at(2), (&json!(1), &json!(0)));
        assert_eq!(
            chat["replies"][0]["tool_calls"],
            json!([{"name": "lookup", "arguments": {"part": "KX-4417"}}])
        );
        assert_eq!(chat["replies"][0]["finish_reason"], "stop");
        assert_eq!(chat["replies"][1]["text"], "83.15");
        assert_eq!(chat["replies"][1]["token_ids"], json!([7]));
        // A failed conversation is named and the next one still runs.
        let broken = record["conversations"][1]["error"].as_str().unwrap();
        assert!(broken.contains("absent.png"), "{broken}");
        assert_eq!(record["conversations"][2]["replies"][0]["text"], "hi");
        // What was asked for, and what was used.
        assert_eq!(record["proposers"], json!(["mtp"]));
        let capabilities = &record["capabilities"];
        assert_eq!(capabilities["supports_thinking"], true);
        assert_eq!(capabilities["reasoning_efforts"], json!(["xhigh", "low"]));
        assert_eq!(
            capabilities["supported_constraints"],
            json!(["json_schema"])
        );
        assert_eq!(capabilities["speculative"][0]["max_depth"], 3);
        assert_eq!(chat["speculative"], "auto");
        assert_eq!(record["conversations"][2]["speculative"], Value::Null);
        let decode = &chat["replies"][0]["decode"];
        assert_eq!(
            (&decode["proposer"], &decode["speculative_demoted_at"]),
            (&json!("mtp"), &json!(6))
        );
        assert_eq!(decode["adaptive_speculative"]["events"], json!([]));
        let typo = record["conversations"][4]["error"].as_str().unwrap();
        assert!(typo.contains("unknown speculative mode `dflash`"), "{typo}");

        let seen = provider.seen.borrow();
        assert_eq!(seen[0].thinking, ThinkingMode::Enabled);
        assert_eq!((seen[0].sampling.top_k, seen[0].seed), (20, Some(0)));
        assert_eq!(
            seen[0].messages[1].content[0],
            Content::Image(ImageRef::new(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap())
        );
        let roles: Vec<_> = seen[2].messages.iter().map(|m| m.role).collect();
        use Role::{Assistant, System, Tool, User};
        assert_eq!(
            roles,
            [System, User, Assistant, Tool, Assistant, User],
            "the last request carries the whole exchange"
        );
        assert_eq!(seen[2].messages[2].thinking.as_deref(), Some("hm"));
        assert_eq!(seen[2].messages[2].tool_calls.len(), 1);
        assert_eq!(seen[2].thinking, ThinkingMode::Disabled);
        assert!(seen[2].tools.is_empty());
        assert!(matches!(
            seen[2].constraint,
            Some(Constraint::JsonSchema(_))
        ));
        assert_eq!(seen[3].thinking, ThinkingMode::Enabled);
        assert_eq!(seen[3].tools.len(), 1);
        assert!(seen[3].constraint.is_none());
        assert_eq!(seen[4].thinking, ThinkingMode::Disabled);
        let asked: Vec<_> = seen.iter().map(|request| request.speculative).collect();
        let (auto, head) = (
            Speculative::Auto,
            Speculative::proposer(SpeculativeProposer::Mtp, 2),
        );
        assert_eq!(
            asked,
            [
                Some(auto),
                Some(auto),
                Some(auto),
                Some(auto),
                None,
                Some(head)
            ]
        );
    }

    #[test]
    fn a_reference_sequence_is_recorded_at_the_references_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let scenario = dir.path().join("scenario.json");
        let spec = json!({"conversations": [
            {"id": "describe", "max_new_tokens": 2, "turns": [{"text": "hi"}]},
        ]});
        std::fs::write(&scenario, spec.to_string()).unwrap();
        let reference =
            json!({"conversation": "describe", "greedy": [2, 0], "top_ids": [[1, 0], [2, 1]]});
        std::fs::write(dir.path().join("reference.json"), reference.to_string()).unwrap();
        let run: SequenceRun<'_> = &|request, continuation, on_row| {
            assert_eq!(request.messages[0].text_content(), "hi");
            assert_eq!(continuation, [2, 0]);
            on_row(&[0.5, 1.5, -1.0]);
            on_row(&[0.0, 0.25, 4.0]);
            Ok(SequenceTrace {
                ids: vec![2, 0],
                positions: [vec![0, 1], vec![0, 1], vec![0, 1]],
                pixels: vec![1.0],
                image_features: vec![0.5, 2.0],
            })
        };
        run_reference_sequence(run, &scenario, dir.path(), dir.path()).unwrap();
        assert_eq!(
            read_json(&dir.path().join("sequence.json")).unwrap(),
            json!({
                "ids": [2, 0],
                "positions": [[0, 1], [0, 1], [0, 1]],
                "best": [1, 2],
                "best_logit": [1.5, 4.0],
                "at_top": [[1.5, 0.5], [4.0, 0.25]],
            })
        );
        let features = std::fs::read(dir.path().join("features.f32")).unwrap();
        assert_eq!(features, [0, 0, 0, 63, 0, 0, 0, 64]);
    }

    #[test]
    fn a_conversation_may_ask_for_any_json_and_an_unseeded_sampler() {
        let spec = json!({"max_new_tokens": 8, "constraint": "json", "seed": null});
        let asked = request(&spec).unwrap();
        assert!(matches!(asked.constraint, Some(Constraint::Json)));
        assert_eq!(asked.seed, None);
        let plain = request(&json!({"max_new_tokens": 8})).unwrap();
        assert!(plain.constraint.is_none());
        assert_eq!(plain.seed, Some(0));
        let schema = json!({"type": "object"});
        for wrong in [
            json!({"max_new_tokens": 8, "constraint": "regex"}),
            json!({"max_new_tokens": 8, "constraint": "json", "schema": schema}),
            json!({"max_new_tokens": 8, "seed": -1}),
            json!({"max_new_tokens": 8, "image_soft_token_budget": 100}),
            json!({"max_new_tokens": 8, "image_soft_token_budget": -1}),
            json!({"max_new_tokens": 8, "image_soft_token_budget": "560"}),
        ] {
            assert!(request(&wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn image_soft_token_budget_and_gemma4_speculative_modes_flow_through_conversations() {
        use core_llm::ProposerCapabilities;

        let dir = tempfile::tempdir().unwrap();
        let scenario = dir.path().join("scenario.json");
        let spec = json!({"conversations": [
            {
                "id": "budget-and-draft",
                "max_new_tokens": 8,
                "image_soft_token_budget": 560,
                "speculative": {"proposer": "draft_model", "depth": "recommended"},
                "tool_results": {"lookup": "ok"},
                "turns": [
                    {"text": "default budget"},
                    {"text": "turn override", "image_soft_token_budget": 1120},
                    {"text": "restored budget"}
                ]
            },
            {
                "id": "block-draft",
                "max_new_tokens": 8,
                "image_soft_token_budget": 280,
                "speculative": {"proposer": "block_draft", "depth": "recommended"},
                "turns": [{"text": "dflash2"}]
            },
            {
                "id": "plain-off",
                "max_new_tokens": 8,
                "speculative": "off",
                "turns": [{"text": "off"}]
            },
            {
                "id": "auto-dual",
                "max_new_tokens": 8,
                "speculative": "auto",
                "turns": [{"text": "auto"}]
            },
        ]});
        std::fs::write(&scenario, spec.to_string()).unwrap();

        let provider = Scripted {
            descriptor: TextLlmDescriptor {
                id: "gemma4-stub".into(),
                family: "gemma4".into(),
                backend: "test".into(),
                capabilities: TextLlmCapabilities {
                    speculative: vec![
                        ProposerCapabilities {
                            proposer: SpeculativeProposer::DraftModel,
                            max_depth: 5,
                            recommended_depth: 4,
                        },
                        ProposerCapabilities {
                            proposer: SpeculativeProposer::BlockDraft,
                            max_depth: 15,
                            recommended_depth: 15,
                        },
                    ],
                    ..Default::default()
                },
            },
            seen: RefCell::new(Vec::new()),
        };

        let output = dir.path().join("record.json");
        let record = run_conversations(&provider, &scenario, &output, Map::new(), None).unwrap();
        assert_eq!(record["proposers"], json!(["draft_model", "block_draft"]));
        for conv in record["conversations"].as_array().unwrap() {
            assert_eq!(conv["error"], Value::Null, "{conv}");
        }

        // `Scripted` emits one `lookup` tool call on the first request (turn 0 round 0), so
        // turn 0 executes two rounds before turn 1 overrides the budget to 1120 and turn 2
        // restores the conversation default (560).
        let seen = provider.seen.borrow();
        let budgets: Vec<_> = seen.iter().map(|r| r.image_soft_token_budget).collect();
        assert_eq!(
            budgets,
            vec![
                Some(ImageSoftTokenBudget::B560),
                Some(ImageSoftTokenBudget::B560),
                Some(ImageSoftTokenBudget::B1120),
                Some(ImageSoftTokenBudget::B560),
                Some(ImageSoftTokenBudget::B280),
                None,
                None,
            ]
        );
        let specs: Vec<_> = seen.iter().map(|r| r.speculative).collect();
        assert_eq!(
            specs,
            vec![
                Some(Speculative::proposer(SpeculativeProposer::DraftModel, 4)),
                Some(Speculative::proposer(SpeculativeProposer::DraftModel, 4)),
                Some(Speculative::proposer(SpeculativeProposer::DraftModel, 4)),
                Some(Speculative::proposer(SpeculativeProposer::DraftModel, 4)),
                Some(Speculative::proposer(SpeculativeProposer::BlockDraft, 15)),
                Some(Speculative::Off),
                Some(Speculative::Auto),
            ]
        );
    }
}
