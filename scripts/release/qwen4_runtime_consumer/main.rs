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

#[cfg(target_os = "macos")]
fn observed_device() -> Result<Value, Box<dyn std::error::Error>> {
    let device = mlx_probe::Stream::task_local_or_default()
        .get_device()?
        .get_type()?;
    require(
        matches!(device, mlx_probe::DeviceType::Gpu),
        "the model's MLX stream is not on Metal",
    )?;
    Ok(
        json!({"backend": "mlx-metal", "active_bytes": mlx_probe::memory::get_active_memory(),
              "peak_bytes": mlx_probe::memory::get_peak_memory()}),
    )
}

#[cfg(target_os = "windows")]
fn observed_device() -> Result<Value, Box<dyn std::error::Error>> {
    let capabilities = runtime::text_backend_capabilities();
    require(
        capabilities.backend == "candle-cuda"
            && capabilities.device.starts_with("cuda:")
            && capabilities.compute_capability.is_some(),
        "the released runtime did not open CUDA",
    )?;
    Ok(
        json!({"backend": capabilities.backend, "device": capabilities.device,
              "compute_capability": capabilities.compute_capability}),
    )
}

fn reply(
    model: &dyn TextLlm,
    request: &TextLlmRequest,
) -> Result<(TextLlmOutput, Value), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let (output, tool_completion) = generate_reply(model, request)?;
    #[cfg(target_os = "macos")]
    let device = {
        let device = observed_device()?;
        require(
            device["active_bytes"]
                .as_u64()
                .is_some_and(|bytes| bytes > 0),
            "the MLX request did not retain any Metal allocator bytes",
        )?;
        Some(device)
    };
    #[cfg(target_os = "windows")]
    let device: Option<Value> = None; // The Windows supervisor checks WDDM for this exact child.
    let observation = json!({
        "text": output.text,
        "tool_calls": output.tool_calls.iter().map(tool_call_json).collect::<Vec<_>>(),
        "tool_completion": tool_completion,
        "prompt_tokens": output.usage.prompt_tokens,
        "generated_tokens": output.usage.generated_tokens,
        "finish_reason": output.finish_reason.map(|reason| format!("{reason:?}")),
        "target_forwards": output.decode.as_ref().map(|decode| decode.target_forwards),
        "accelerator": device,
        "seconds": start.elapsed().as_secs_f64(),
    });
    eprintln!("{observation}");
    require(
        tool_completion != Some("incomplete"),
        "strict generation ended with an unfinished tool call",
    )?;
    require(
        output.usage.prompt_tokens > 0
            && output.usage.generated_tokens > 0
            && output.finish_reason == Some(FinishReason::Stop),
        "generation did not complete with nonzero token counts",
    )?;
    Ok((output, observation))
}

fn generate_reply(
    model: &dyn TextLlm,
    request: &TextLlmRequest,
) -> Result<(TextLlmOutput, Option<&'static str>), Box<dyn std::error::Error>> {
    #[cfg(feature = "strict-tool-completion")]
    if !request.tools.is_empty() {
        use runtime::core_llm::ToolCallCompletion;

        let strict = model.generate_with_strict_tool_completion(request, &mut |_| {})?;
        let completion = match strict.tool_completion {
            ToolCallCompletion::Complete => "complete",
            ToolCallCompletion::Incomplete => {
                require(
                    strict.output.tool_calls.is_empty(),
                    "strict generation exposed calls from an unfinished reply",
                )?;
                "incomplete"
            }
        };
        return Ok((strict.output, Some(completion)));
    }
    Ok((model.generate(request, &mut |_| {})?, None))
}

fn tool_call_json(call: &runtime::core_llm::ToolCall) -> Value {
    json!({"name": call.name, "arguments": call.arguments})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [snapshot, expected_provider, tier, output_path] = args.as_slice() else {
        return Err(io::Error::other("expected: SNAPSHOT PROVIDER TIER RECEIPT").into());
    };
    require(
        matches!(tier.as_str(), "q4" | "q8" | "bf16"),
        "unexpected Qwen 4 tier",
    )?;
    let device_before = observed_device()?;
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
    if tier != "q4" {
        request.messages = vec![Message::user("Reply only with the word Ready.")];
        request.tools.clear();
        request.max_new_tokens = 32;
    }
    let catalog = runtime::catalog()?;
    let start = Instant::now();
    let model = catalog.text().load_for_model_with(
        &LoadSpec::dense(snapshot),
        &ModelRequirements::from_request(&request),
    )?;
    let load_seconds = start.elapsed().as_secs_f64();
    let descriptor = model.descriptor();
    require(
        &descriptor.id == expected_provider
            && (tier != "q4" || descriptor.capabilities.supports_tools),
        "loaded provider does not match the manifest's tool-capable provider",
    )?;
    require(
        model.adapter_identity().is_none(),
        "expected an unadapted base load",
    )?;

    let device_loaded = observed_device()?;
    #[cfg(target_os = "macos")]
    require(
        device_loaded["active_bytes"].as_u64().unwrap_or(0)
            > device_before["active_bytes"].as_u64().unwrap_or(0),
        "the published model did not allocate Metal buffers at load",
    )?;
    let conversation = if tier == "q4" {
        tool_chat(model.as_ref(), &mut request)?
    } else {
        let (ready, observation) = reply(model.as_ref(), &request)?;
        require(
            ready.tool_calls.is_empty() && ready.text.to_lowercase().contains("ready"),
            "the loaded model did not answer the minimal reply",
        )?;
        json!({"minimal_reply": observation})
    };
    let receipt = json!({
        "passed": true,
        "tier": tier,
        "pid": std::process::id(),
        "provider": descriptor.id,
        "backend": descriptor.backend,
        "load_seconds": load_seconds,
        "device_before": device_before,
        "device_loaded": device_loaded,
        "settings": {"sampling": "greedy", "thinking": "off", "speculative": "off", "max_new_tokens": request.max_new_tokens},
        "conversation": conversation,
    });
    fs::write(
        Path::new(output_path),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;
    Ok(())
}

fn tool_chat(
    model: &dyn TextLlm,
    request: &mut TextLlmRequest,
) -> Result<Value, Box<dyn std::error::Error>> {
    let (first, call_reply) = reply(model, request)?;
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
    let (with_result, tool_reply) = reply(model, request)?;
    require(
        with_result.tool_calls.is_empty() && with_result.text.contains(CODE),
        "the model failed to return the supplied tool result",
    )?;

    request.messages.push(Message::assistant(with_result.text));
    request.messages.push(Message::user(
        "Repeat the exact code from the lookup without calling the tool again.",
    ));
    let (follow_up, follow_up_reply) = reply(model, request)?;
    require(
        follow_up.tool_calls.is_empty() && follow_up.text.contains(CODE),
        "the next user turn failed to recall the tool result",
    )?;
    Ok(json!({
        "tool_result": {"code": CODE},
        "call_reply": call_reply,
        "tool_reply": tool_reply,
        "follow_up_reply": follow_up_reply,
    }))
}
