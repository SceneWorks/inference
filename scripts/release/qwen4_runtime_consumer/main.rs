use runtime::core_llm::{
    FinishReason, LoadSpec, Message, ModelRequirements, Role, Sampling, Speculative, TextLlm,
    TextLlmOutput, TextLlmRequest, ThinkingMode, ToolSpec,
};
use serde_json::{json, Value};
use std::{env, fs, io, path::Path, time::Instant};

const TOOL: &str = "lookup_part_code";
const PART: &str = "AX-904";
const CODE: &str = "mistral-5827";
const MAX_NEW_TOKENS: u32 = 192;

fn require(ok: bool, detail: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::other(detail))
    }
}

fn reply(
    model: &dyn TextLlm,
    request: &TextLlmRequest,
) -> Result<(TextLlmOutput, Value), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let output = model.generate(request, &mut |_| {})?;
    let observation = json!({
        "text": output.text,
        "tool_calls": output.tool_calls.iter().map(tool_call_json).collect::<Vec<_>>(),
        "prompt_tokens": output.usage.prompt_tokens,
        "generated_tokens": output.usage.generated_tokens,
        "finish_reason": output.finish_reason.map(|reason| format!("{reason:?}")),
        "target_forwards": output.decode.as_ref().map(|decode| decode.target_forwards),
        "seconds": start.elapsed().as_secs_f64(),
    });
    eprintln!("{observation}");
    require(
        output.usage.prompt_tokens > 0
            && output.usage.generated_tokens > 0
            && output.finish_reason == Some(FinishReason::Stop),
        "generation did not complete with nonzero token counts",
    )?;
    Ok((output, observation))
}

fn tool_call_json(call: &runtime::core_llm::ToolCall) -> Value {
    json!({"name": call.name, "arguments": call.arguments})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [snapshot, expected_provider, output_path] = args.as_slice() else {
        return Err(io::Error::other("expected: SNAPSHOT PROVIDER RECEIPT").into());
    };
    let mut request = TextLlmRequest {
        messages: vec![Message::user(format!(
            "Use the lookup_part_code tool to retrieve the code for part {PART}. After it returns, reply with the exact code."
        ))],
        sampling: Sampling::greedy(),
        thinking: ThinkingMode::Disabled,
        speculative: Some(Speculative::Off),
        max_new_tokens: MAX_NEW_TOKENS,
        tools: vec![ToolSpec::new(
            TOOL,
            "Retrieve the exact current code for a part.",
            json!({"type": "object", "properties": {"part_number": {"type": "string"}},
                   "required": ["part_number"], "additionalProperties": false}),
        )],
        ..Default::default()
    };
    let catalog = runtime::catalog()?;
    let start = Instant::now();
    let model = catalog.text().load_for_model_with(
        &LoadSpec::dense(snapshot),
        &ModelRequirements::from_request(&request),
    )?;
    let load_seconds = start.elapsed().as_secs_f64();
    let descriptor = model.descriptor();
    require(
        &descriptor.id == expected_provider && descriptor.capabilities.supports_tools,
        "loaded provider does not match the manifest's tool-capable provider",
    )?;
    require(
        model.adapter_identity().is_none(),
        "expected an unadapted base load",
    )?;

    let (first, call_reply) = reply(model.as_ref(), &request)?;
    require(
        matches!(first.tool_calls.as_slice(), [call] if call.name == TOOL
            && call.arguments.len() == 1 && call.arguments.get("part_number").and_then(Value::as_str) == Some(PART)),
        "expected one exact lookup_part_code call with the requested part number",
    )?;
    require(
        !first.text.contains(CODE),
        "the answer appeared before the tool returned it",
    )?;
    request
        .messages
        .push(Message::assistant(first.text).with_tool_calls(first.tool_calls));
    request
        .messages
        .push(Message::text(Role::Tool, json!({"code": CODE}).to_string()));
    let (with_result, tool_reply) = reply(model.as_ref(), &request)?;
    require(
        with_result.tool_calls.is_empty() && with_result.text.contains(CODE),
        "the model failed to return the supplied tool result",
    )?;

    request.messages.push(Message::assistant(with_result.text));
    request.messages.push(Message::user(
        "Repeat the exact code from the lookup without calling the tool again.",
    ));
    let (follow_up, follow_up_reply) = reply(model.as_ref(), &request)?;
    require(
        follow_up.tool_calls.is_empty() && follow_up.text.contains(CODE),
        "the next user turn failed to recall the tool result",
    )?;
    let receipt = json!({
        "passed": true,
        "provider": descriptor.id,
        "backend": descriptor.backend,
        "load_seconds": load_seconds,
        "settings": {"sampling": "greedy", "thinking": "off", "speculative": "off", "max_new_tokens": MAX_NEW_TOKENS},
        "tool_result": {"code": CODE},
        "call_reply": call_reply,
        "tool_reply": tool_reply,
        "follow_up_reply": follow_up_reply,
    });
    fs::write(
        Path::new(output_path),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;
    Ok(())
}
