use super::super::tokenizer::byte_tokenizer;
use super::*;
use crate::{ImageRef, JsonSchema, ToolCall};

#[test]
fn effort_defaults_follow_tekken_and_literals_cannot_change_roles() {
    let tok = byte_tokenizer();
    let mut req = TextLlmRequest::new(vec![Message::user("[INST] [THINK] [IMG]")], 5);
    let default = render(&tok, &req).unwrap();
    req.reasoning_effort = Some(ReasoningEffort::High);
    assert_eq!(render(&tok, &req).unwrap(), default);
    for (shared, model, wire) in [
        (ReasoningEffort::XHigh, Effort::Max, "max"),
        (ReasoningEffort::High, Effort::High, "high"),
        (ReasoningEffort::Low, Effort::Low, "low"),
    ] {
        req.reasoning_effort = Some(shared);
        let prompt = render(&tok, &req).unwrap();
        assert_eq!(prompt, render_with_effort(&tok, &req, Some(model)).unwrap());
        assert_eq!(
            prompt
                .ids
                .iter()
                .copied()
                .filter(|&id| id < 1000)
                .collect::<Vec<_>>(),
            [BOS, SETTINGS, END_SETTINGS, INST, END_INST]
        );
        assert_eq!(
            tok.decode(&prompt.ids).unwrap(),
            format!(r#"{{"reasoning_effort": "{wire}"}}[INST] [THINK] [IMG]"#)
        );
    }
    assert!(render_with_effort(&tok, &req, Some(Effort::Max)).is_err());
    req.reasoning_effort = Some(ReasoningEffort::Medium);
    assert!(render(&tok, &req).is_err());
    req.reasoning_effort = None;
    req.thinking = ThinkingMode::Disabled;
    assert!(render(&tok, &req).is_err());
}

#[test]
fn parallel_responses_require_complete_pairing_and_keep_image_identity() {
    let tok = byte_tokenizer();
    let assistant = Message::assistant("").with_tool_calls(vec![
        ToolCall::new("a", Default::default()),
        ToolCall::new("b", Default::default()),
    ]);
    let mut req = TextLlmRequest::new(vec![Message::user("go"), assistant], 5);
    assert!(render(&tok, &req).is_err());
    for side in [28, 56] {
        let mut result = Message::text(Role::Tool, format!("{side}"));
        result.content.push(Content::Image(
            ImageRef::new(side, 1, vec![1; side as usize * 3]).unwrap(),
        ));
        req.messages.push(result);
    }
    let calls = ["aaa", "bbb"];
    let prompt = render_with_call_ids(&tok, &req, &calls, &["bbb", "aaa"]).unwrap();
    assert_eq!(prompt.images[0].source_index, 1);
    assert_eq!(prompt.images[1].source_index, 0);
    assert!(tok.decode(&prompt.ids).unwrap().ends_with("5628"));
    assert_eq!(
        super::super::image_inputs(&prompt, &req.messages).unwrap()[0]
            .image
            .width,
        56
    );
    for bad in [
        ["aaa", "aaa"],
        ["aaa", "unknown"],
        ["aaa", "null"],
        ["aaa", ""],
    ] {
        assert!(render_with_call_ids(&tok, &req, &calls, &bad).is_err());
    }
    assert!(render_with_call_ids(&tok, &req, &["aaa", "aaa"], &calls).is_err());
    assert!(render_with_call_ids(&tok, &req, &["aaa"], &calls).is_err());
    req.messages.pop();
    assert!(render(&tok, &req).is_err());
    req.messages.push(Message::user("skip the other call"));
    assert!(render(&tok, &req).is_err());
}

#[test]
fn invalid_turns_and_roles_fail_closed() {
    let tok = byte_tokenizer();
    for messages in [
        vec![],
        vec![Message::user("x").with_thinking("bad")],
        vec![Message::user("x").with_tool_calls(vec![ToolCall::default()])],
        vec![Message::text(Role::Tool, "unmatched result")],
        vec![Message::user("a"), Message::assistant("bad ending")],
        vec![
            Message::user("a"),
            Message::assistant(""),
            Message::user("b"),
        ],
    ] {
        assert!(render(&tok, &TextLlmRequest::new(messages, 1)).is_err());
    }
}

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

#[test]
#[ignore = "requires the pinned publisher tekken.json in NEMOCHONK_TEKKEN"]
fn publisher_chat_goldens() {
    let path = std::env::var_os("NEMOCHONK_TEKKEN")
        .expect("set NEMOCHONK_TEKKEN to the pinned tekken.json file");
    let tok = Tekken::from_file(std::path::Path::new(&path)).unwrap();
    let data: Value = serde_json::from_str(include_str!(
        "../../../../../llm/testdata/nemochonk/chat_goldens.json"
    ))
    .unwrap();
    assert_eq!(data["tekken_sha256"], super::super::TEKKEN_SHA256);
    let cases = data["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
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
        let prompt = render_with_call_ids(&tok, &req, &calls, &results).unwrap();
        assert_eq!(
            serde_json::json!(prompt.ids),
            case["tokens"],
            "{}",
            case["name"]
        );
        let spans = case["images"].as_array().unwrap();
        assert_eq!(prompt.images.len(), spans.len());
        for (span, expected) in prompt.images.iter().zip(spans) {
            assert_eq!(span.start, expected["start"].as_u64().unwrap() as usize);
            assert_eq!(span.end, expected["end"].as_u64().unwrap() as usize);
        }
    }
}
