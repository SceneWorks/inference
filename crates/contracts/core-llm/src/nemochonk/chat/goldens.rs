//! Convert the frozen publisher messages for tokenizer and native proofs alike.
use super::*;
use crate::{ImageRef, JsonSchema, ToolCall};

fn golden_message<'a>(
    m: &'a Value,
    calls: &mut Vec<&'a str>,
    results: &mut Vec<&'a str>,
) -> Message {
    let role = match m["role"].as_str().unwrap() {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => {
            results.push(m["tool_call_id"].as_str().unwrap());
            Role::Tool
        }
        _ => panic!("unexpected oracle role"),
    };
    let mut msg = Message::text(role, m["content"].as_str().unwrap_or_default());
    if let Some(parts) = m["content"].as_array() {
        msg.content.clear();
        for part in parts {
            match part["type"].as_str().unwrap() {
                "text" => msg
                    .content
                    .push(Content::text(part["text"].as_str().unwrap())),
                "thinking" => msg.thinking = Some(part["thinking"].as_str().unwrap().into()),
                "image" => {
                    let image = &part["image"];
                    let width = image["width"].as_u64().unwrap() as u32;
                    let height = image["height"].as_u64().unwrap() as u32;
                    let rgb: Vec<u8> = serde_json::from_value(image["rgb"].clone()).unwrap();
                    let pixels = rgb.repeat((width * height) as usize);
                    msg.content.push(Content::Image(
                        ImageRef::new(width, height, pixels).unwrap(),
                    ));
                }
                _ => panic!("unexpected oracle content"),
            }
        }
    }
    for call in m["tool_calls"].as_array().into_iter().flatten() {
        calls.push(call["id"].as_str().unwrap());
        let f = &call["function"];
        msg.tool_calls.push(ToolCall::new(
            f["name"].as_str().unwrap(),
            serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap(),
        ));
    }
    msg
}

pub fn request(case: &Value) -> (TextLlmRequest, Vec<&str>, Vec<&str>) {
    let input = &case["request"];
    let mut calls = Vec::new();
    let mut results = Vec::new();
    let messages = input["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| golden_message(m, &mut calls, &mut results))
        .collect();
    let mut req = TextLlmRequest::new(messages, 10);
    req.reasoning_effort = match input["reasoning_effort"].as_str() {
        None => None,
        Some("low") => Some(ReasoningEffort::Low),
        Some("high") => Some(ReasoningEffort::High),
        Some("max") => Some(ReasoningEffort::XHigh),
        _ => panic!("unexpected oracle effort"),
    };
    if let Some(schema) = input["response_format"]["json_schema"]["schema"].as_object() {
        req.constraint = Some(Constraint::JsonSchema(
            JsonSchema::compile(&Value::Object(schema.clone())).unwrap(),
        ));
    }
    for tool in input["tools"].as_array().into_iter().flatten() {
        let f = &tool["function"];
        req.tools.push(ToolSpec::new(
            f["name"].as_str().unwrap(),
            f["description"].as_str().unwrap(),
            f["parameters"].clone(),
        ));
    }

    (req, calls, results)
}
