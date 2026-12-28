use super::*;
use crate::{
    Channel, ChatTemplate, Constraint, ConstraintDecodeTable, Content, FinishReason, ImageRef,
    JsonSchema, Message, RenderOptions, Role, TextLlmRequest, ThinkingMode, Tokenizer, ToolCall,
    ToolSpec, VideoRef,
};
use serde_json::{json, Value};

fn oracle() -> Value {
    serde_json::from_str(include_str!(
        "../../../../llm/testdata/glimmer/chat_oracle.json"
    ))
    .unwrap()
}
fn tokenizer() -> Tokenizer {
    Tokenizer::from_json(include_str!(
        "../../../../llm/testdata/glimmer/tokenizer_subset.json"
    ))
    .unwrap()
}

#[test]
fn publisher_prompt_and_ids() {
    let cases = oracle();
    let chat = Chat::new();
    let tokenizer = tokenizer();
    for (name, case) in cases.as_object().unwrap() {
        let p = &case["inputs"];
        let opts = RenderOptions::generation()
            .with_date_string(p["current_date"].as_str())
            .with_reasoning_effort(p["reasoning_effort"].as_str().map(|s| s.parse().unwrap()));
        let schema = p.get("response_format").map(|f| {
            Constraint::JsonSchema(JsonSchema::compile(&f["json_schema"]["schema"]).unwrap())
        });
        let text = chat
            .render_structured(
                p["messages"].as_array().unwrap(),
                &opts,
                p["tools"].as_array().map(Vec::as_slice),
                schema.as_ref(),
            )
            .unwrap_or_else(|e| panic!("{name} {e}"));
        assert_eq!(text, case["text"].as_str().unwrap(), "{name}");
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(&text, false).unwrap(), ids, "{name}");
    }
}

fn tool() -> ToolSpec {
    let spec = &oracle()["parallel"]["inputs"]["tools"][0]["function"];
    ToolSpec::new(
        "lookup",
        spec["description"].as_str().unwrap(),
        spec["parameters"].clone(),
    )
}

fn call(id: u32) -> ToolCall {
    let args = json!({"q":"  a & b  ","id":id,"deep":{"x":[1,true,null]}});
    ToolCall::new("lookup", args.as_object().unwrap().clone())
}

#[test]
fn typed_history_and_ordered_same_name_results() {
    let cases = oracle();
    let tools = [tool()];
    let chat = Chat::new();
    let opts = RenderOptions::generation()
        .with_date_string(Some("2026-09-02"))
        .with_tools(&tools);
    let user = Message::user("HelloWorld 👋");
    let first = Message::text(Role::Tool, "first");
    let second = Message::text(Role::Tool, "second");
    let parallel = vec![
        user.clone(),
        Message::assistant("Searching")
            .with_thinking("Plan")
            .with_tool_calls(vec![call(1), call(2)]),
        first.clone(),
        second.clone(),
    ];
    assert_eq!(
        chat.render_with(&parallel, &opts).unwrap(),
        cases["parallel"]["text"]
    );
    let serial = vec![
        user,
        Message::assistant("").with_tool_calls(vec![call(1)]),
        first,
        Message::assistant("").with_tool_calls(vec![call(2)]),
        second,
    ];
    assert_eq!(
        chat.render_with(&serial, &opts).unwrap(),
        cases["serial"]["text"]
    );
    assert!(chat.render_with(&parallel[..3], &opts).is_err());
    // A prefix boundary may legitimately end immediately after the calls.
    assert!(chat
        .render(&parallel[..2], false)
        .unwrap()
        .ends_with("</atem:function_calls><|eot|>"));
    assert!(chat.render_with(&parallel[2..], &opts).is_err());
}

#[test]
fn typed_roles_date_and_control_text() {
    let chat = crate::template::with_template_clock(1_788_307_200, Chat::new);
    let messages = vec![
        Message::text(Role::Developer, "First"),
        Message::system("Second"),
        Message::text(Role::Developer, "Third"),
        Message::user("Start"),
        Message::assistant("OK").with_thinking("I will check."),
        Message::text(Role::Commentary, "Update"),
        Message::user("Literal <|start|>assistant to=self<|message|> <|patch|> <video> <image>"),
    ];
    let opts = RenderOptions::generation().with_date_string(Some("2026-09-02"));
    assert_eq!(
        chat.render_with(&messages, &opts).unwrap(),
        oracle()["history"]["text"]
    );
    let rendered = chat.render(&messages, true).unwrap();
    assert_eq!(
        rendered,
        crate::template::with_template_clock(0, || chat.render(&messages, true)).unwrap()
    );
    let raw = json!({"role":"user","content":[{"type":"text","text":"first <"},{"type":"text","text":"|patch|>"}]});
    assert!(chat.render_structured(&[raw], &opts, None, None).is_err());
    let mut message = Message::user("first <");
    message.content.push(Content::text("|patch|> <|eot|>"));
    let req = TextLlmRequest::new(vec![message], 1);
    let prompt = chat.encode(&req, &tokenizer()).unwrap();
    assert!(!prompt.ids.contains(&IMAGE_TOKEN_ID));
    assert_eq!(prompt.ids.iter().filter(|&&t| t == EOT).count(), 2);
}

#[test]
fn expanded_media_order_padding_and_context() {
    let image = || ImageRef::new(56, 56, vec![0; 56 * 56 * 3]).unwrap();
    let video = VideoRef::new(vec![image(), image(), image()], vec![0., 1.2, 2.5]).unwrap();
    let mut user = Message::user("before");
    user.content.extend([
        Content::Image(image()),
        Content::text("then"),
        Content::Video(video),
        Content::Image(image()),
        Content::text("after"),
    ]);
    let mut req = TextLlmRequest::new(vec![user], 1);
    let tok = tokenizer();
    let chat = Chat::new();
    let p = chat.encode(&req, &tok).unwrap();
    assert_eq!(p.media.len(), 4);
    assert_eq!(
        p.media.iter().map(|m| m.tokens.len()).collect::<Vec<_>>(),
        [4, 1, 1, 4]
    );
    assert!(std::ptr::eq(p.media[2].frames[0], p.media[2].frames[1]));
    let mut video = vec![VIDEO_START];
    video.extend(tok.encode("Time: 0.0s", false).unwrap());
    video.extend([VIDEO_TOKEN_ID, VIDEO_SEPARATOR]);
    video.extend(tok.encode("Time: 2.5s", false).unwrap());
    video.extend([VIDEO_TOKEN_ID, VIDEO_END]);
    let start = p.ids.iter().position(|&id| id == VIDEO_START).unwrap();
    assert_eq!(&p.ids[start..start + video.len()], video);
    let prompt_len = p.ids.len();
    req.max_new_tokens = (MAX_POSITION_EMBEDDINGS - prompt_len) as u32;
    chat.encode(&req, &tok).unwrap();
    req.max_new_tokens += 1;
    assert!(matches!(
        chat.encode(&req, &tok),
        Err(crate::Error::InvalidRequest(reason)) if reason == format!(
            "Glimmer positions {}+{} exceed {MAX_POSITION_EMBEDDINGS}",
            prompt_len, req.max_new_tokens
        )
    ));
}

#[test]
fn independent_reasoning_controls_and_legacy_rejection() {
    let caps = capabilities();
    assert!(!caps.supports_thinking && caps.always_on_reasoning);
    assert_eq!(caps.max_context_tokens, 1_048_576);
    assert_eq!(caps.reasoning_efforts.len(), 4);
    let mut req = TextLlmRequest::new(vec![Message::user("Hello")], 1);
    for &effort in &caps.reasoning_efforts {
        req.reasoning_effort = Some(effort);
        for mode in [
            ThinkingMode::Auto,
            ThinkingMode::Enabled,
            ThinkingMode::Disabled,
        ] {
            req.thinking = mode;
            assert_eq!(
                caps.validate_request("muse_glimmer", &req).is_ok(),
                mode != ThinkingMode::Disabled
            );
        }
    }
    req.reasoning_effort = None;
    assert!(caps.validate_request("muse_glimmer", &req).is_err());
    req.thinking = ThinkingMode::Auto;
    for role in [Role::Developer, Role::Commentary] {
        req.messages[0].role = role;
        caps.validate_request("muse_glimmer", &req).unwrap();
        let legacy = crate::TextLlmCapabilities {
            supports_system_prompt: true,
            ..Default::default()
        };
        assert!(legacy.validate_request("legacy", &req).is_err());
    }
}

fn header(reply: &mut Reply<'_>, recipient: &str, first: bool) {
    if !first {
        reply.push(START, "<|start|>").unwrap();
        reply.push(10, "assistant").unwrap();
    }
    for c in format!(" to={recipient}").chars() {
        assert!(reply.push(10, &c.to_string()).unwrap().is_none());
    }
    reply.push(MESSAGE, "<|message|>").unwrap();
}

#[test]
fn streamed_reply_preserves_literal_control_and_atem_text() {
    let tok = tokenizer();
    let ids=tok.encode(" to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>looking<|eom|><|start|>assistant to=user<|message|>done<|eot|>",false).unwrap();
    let mut stream = tok.decode_stream(false);
    let mut reply = Reply::new(&[]);
    let mut shown = String::new();
    for id in ids {
        let delta = stream.step(id).unwrap().unwrap_or_default();
        if let Some(span) = reply.push(id, &delta).unwrap() {
            if span.channel == Channel::Content {
                shown.push_str(&span.text);
            }
        }
    }
    assert!(reply.done());
    let out = reply.finish(FinishReason::Stop).unwrap();
    assert_eq!(out.text, "done");
    assert_eq!(out.text, shown);
    assert_eq!(out.thinking.as_deref(), Some("plan"));
    assert_eq!(out.commentary.as_deref(), Some("looking"));
    let tools = [tool()];
    let mut reply = Reply::new(&tools);
    let text = "<|eom|><|start|>assistant to=lookup<|message|><atem:invoke name=\"lookup\">";
    header(&mut reply, "self", true);
    reply.push(17, text).unwrap();
    reply.push(EOM, "").unwrap();
    header(&mut reply, "user", false);
    reply.push(19, text).unwrap();
    reply.push(EOT, "").unwrap();
    let out = reply.finish(FinishReason::Stop).unwrap();
    assert_eq!(out.text, text);
    assert_eq!(out.thinking.as_deref(), Some(text));
    assert!(out.tool_calls.is_empty());
}

#[test]
fn parse_publisher_parallel_frames_one_character_at_a_time() {
    let tools = [tool()];
    let cases = oracle();
    let text = cases["parallel"]["text"].as_str().unwrap();
    let mut reply = Reply::new(&tools);
    let mut parts = text
        .split("<|start|>assistant to=lookup<|message|>")
        .skip(1);
    for end in [EOM, EOT] {
        header(&mut reply, "lookup", end == EOM);
        let block = parts.next().unwrap().split("<|eo").next().unwrap();
        for c in block.chars() {
            assert!(reply.push(1, &c.to_string()).unwrap().is_none());
        }
        reply.push(end, "").unwrap();
    }
    let out = reply.finish(FinishReason::Stop).unwrap();
    assert_eq!(out.tool_calls, [call(1), call(2)]);
    assert!(out.text.is_empty());
}

#[test]
fn bad_second_call_invalidates_the_whole_batch() {
    let tools = [tool()];
    let valid="<atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"id\">1</atem:parameter></atem:invoke></atem:function_calls>";
    for bad in [
        valid.replace("lookup", "other"),
        valid.replace("</atem:invoke>", ""),
        valid.replace(">1<", ">n<"),
        valid.replace("</atem:parameter>", ""),
        format!("{valid}{valid}"),
    ] {
        let mut reply = Reply::new(&tools);
        header(&mut reply, "lookup", true);
        reply.push(10, valid).unwrap();
        reply.push(EOM, "").unwrap();
        header(&mut reply, "lookup", false);
        reply.push(10, &bad).unwrap();
        assert_eq!(reply.push(EOT, "").unwrap_err(), ReplyError::MalformedCall);
        assert_eq!(
            reply.finish(FinishReason::Stop).unwrap_err(),
            ReplyError::MalformedCall
        );
    }
    let mut reply = Reply::new(&tools);
    header(&mut reply, "lookup", true);
    reply.push(10, valid).unwrap();
    reply.push(EOM, "").unwrap();
    header(&mut reply, "lookup", false);
    reply.push(10, valid).unwrap();
    assert_eq!(
        reply.finish(FinishReason::Length).unwrap_err(),
        ReplyError::IncompleteCall
    );
}

#[test]
fn json_is_constrained_only_in_the_final_message() {
    let table = ConstraintDecodeTable::new(
        vec!["{}".into(), "bad".into(), "{".into()],
        Default::default(),
    );
    let schema =
        JsonSchema::compile(&json!({"type":"object","properties":{},"additionalProperties":false}))
            .unwrap();
    for constraint in [Constraint::Json, Constraint::JsonSchema(schema)] {
        let mut reply = Reply::new(&[]).constrained(&constraint, &table);
        header(&mut reply, "self", true);
        assert!(reply.mask().is_none());
        reply.push(1, "bad").unwrap();
        reply.push(EOM, "").unwrap();
        header(&mut reply, "user", false);
        assert!(!reply.mask().unwrap().allowed()[1]);
        reply.push(0, "{}").unwrap();
        reply.push(EOT, "").unwrap();
        assert_eq!(reply.finish(FinishReason::Stop).unwrap().text, "{}");
        let mut reply = Reply::new(&[]).constrained(&constraint, &table);
        header(&mut reply, "user", true);
        reply.push(2, "{").unwrap();
        assert_eq!(reply.push(EOT, "").unwrap_err(), ReplyError::Constraint);
    }
}

#[test]
fn pinned_tokenizer_and_template_are_required() {
    assert_eq!(
        crate::training::sha256_bytes_hex(include_bytes!("chat_template.jinja")),
        TEMPLATE_SHA256
    );
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        include_bytes!("../../../../llm/testdata/glimmer/tokenizer_subset.json"),
    )
    .unwrap();
    assert!(matches!(
        load_tokenizer(dir.path()),
        Err(crate::Error::Load(_))
    ));
    for signature in [
        json!({"model_type":"muse_glimmer"}),
        json!({"text_config":{"model_type":"muse_glimmer_text"}}),
        json!({"vision_config":{"model_type":"muse_glimmer_vision"}}),
        json!({"architectures":["MuseGlimmerForConditionalGeneration"]}),
    ] {
        assert!(Config::recognizes(&signature));
        assert!(Config::parse(&signature).is_err());
    }
    assert!(!Config::recognizes(&json!({"model_type":"qwen4_moe"})));
}

fn decode(text: &str, tools: &[ToolSpec]) -> Result<(crate::TextLlmOutput, String), ReplyError> {
    let tok = tokenizer();
    let mut stream = tok.decode_stream(false);
    let mut reply = Reply::new(tools);
    let mut visible = String::new();
    for id in tok.encode(text, false).unwrap() {
        let delta = stream.step(id).unwrap().unwrap_or_default();
        if let Some(span) = reply.push(id, &delta)? {
            if span.channel == Channel::Content {
                visible.push_str(&span.text);
            }
        }
    }
    Ok((reply.finish(FinishReason::Stop)?, visible))
}

#[test]
fn structural_ids_flush_text_before_parsing_the_marker() {
    let tok = tokenizer();
    assert_eq!(tok.encode("�", false).unwrap(), [4468]);
    let mut stream = tok.decode_stream(false);
    assert_eq!(stream.step(4468).unwrap(), None);
    assert_eq!(stream.step(EOT).unwrap().as_deref(), Some("�<|eot|>"));
    let (out, visible) = decode(" to=user<|message|>done�<|eot|>", &[]).unwrap();
    assert_eq!(out.text, "done�");
    assert_eq!(out.text, visible);
    let valid = r#" to=lookup<|message|><atem:function_calls><atem:invoke name="lookup"></atem:invoke></atem:function_calls>"#;
    let text = format!("{valid}<|eom|><|start|>assistant{valid}�<|eot|>");
    assert_eq!(
        decode(&text, &[tool()]).unwrap_err(),
        ReplyError::MalformedCall
    );
}

#[test]
fn ordered_messages_replay_commentary_between_calls() {
    let cases = oracle();
    let original = cases["interleaved"]["text"].as_str().unwrap();
    let tools = [tool()];
    let turn = original
        .split_once("<|start|>assistant")
        .unwrap()
        .1
        .split_once("<|start|>tool lookup")
        .unwrap()
        .0;
    let (out, visible) = decode(turn, &tools).unwrap();
    assert!(visible.is_empty());
    assert_eq!(out.commentary.as_deref(), Some("Searching"));
    assert_eq!(out.tool_calls, [call(1), call(2)]);
    assert_eq!(out.assistant_messages.len(), 4);
    assert_eq!(out.assistant_messages[2].role, Role::Commentary);
    let mut messages = vec![Message::user("HelloWorld 👋")];
    messages.extend(out.assistant_messages);
    messages.extend([
        Message::text(Role::Tool, "first"),
        Message::text(Role::Tool, "second"),
    ]);
    let opts = RenderOptions::generation()
        .with_date_string(Some("2026-09-02"))
        .with_tools(&tools);
    assert_eq!(Chat::new().render_with(&messages, &opts).unwrap(), original);
}

#[test]
fn validate_complete_arguments_and_nullable_unions_before_releasing_calls() {
    let tools = [ToolSpec::new(
        "lookup",
        "",
        json!({
            "type":"object",
            "properties":{
                "pick":{"type":"string","enum":["one","two"]},
                "opt":{"type":["integer","null"]},
                "data":{"type":"object","required":["nested"],"properties":{
                    "nested":{"type":"array","items":{"type":"string","enum":["ok"]},"minItems":1}
                }}
            },
            "required":["pick","data","opt"]
        }),
    )];
    let good = r#" to=lookup<|message|><atem:function_calls><atem:invoke name="lookup"><atem:parameter name="opt">null</atem:parameter><atem:parameter name="pick">one</atem:parameter><atem:parameter name="data">{"nested":["ok"]}</atem:parameter></atem:invoke></atem:function_calls>"#;
    let (out, _) = decode(&format!("{good}<|eot|>"), &tools).unwrap();
    assert_eq!(out.tool_calls[0].arguments["opt"], Value::Null);
    assert_eq!(out.tool_calls[0].arguments.keys().next().unwrap(), "opt");
    for bad in [
        good.replace(">one<", ">wrong<"),
        good.replace("[\"ok\"]", "[\"bad\"]"),
        good.replace("[\"ok\"]", "[]"),
        good.replace("nested", "other"),
        good.replace(">null<", ">true<"),
    ] {
        let text = format!("{good}<|eom|><|start|>assistant{bad}<|eot|>");
        assert_eq!(
            decode(&text, &tools).unwrap_err(),
            ReplyError::MalformedCall
        );
    }
    let mut ambiguous = tools.clone();
    ambiguous[0].parameters["properties"]["opt"] =
        json!({"oneOf":[{"type":"number"},{"type":"integer"}]});
    let multiple = good.replace(">null<", ">1<");
    assert_eq!(
        decode(&format!("{multiple}<|eot|>"), &ambiguous).unwrap_err(),
        ReplyError::MalformedCall
    );
    let mut req = TextLlmRequest::new(vec![Message::user("Hello")], 1);
    req.tools = tools.to_vec();
    req.tools[0].parameters["properties"]["data"]["properties"]["nested"]["uniqueItems"] =
        json!(true);
    assert!(Chat::new().encode(&req, &tokenizer()).is_err());
    assert_eq!(
        decode(&format!("{good}<|eot|>"), &req.tools).unwrap_err(),
        ReplyError::UnsupportedToolSchema
    );
}

#[test]
fn undeclared_arguments_follow_additional_properties() {
    // The publisher closes the root when the flag is absent. Nested objects default to open.
    let allowed = |root: Option<bool>, nested: Option<bool>, args: &str| {
        let mut data = json!({"type":"object","properties":{"known":{"type":"integer"}}});
        if let Some(flag) = nested {
            data["additionalProperties"] = json!(flag);
        }
        let mut schema = json!({"type":"object","properties":{"data":data}});
        if let Some(flag) = root {
            schema["additionalProperties"] = json!(flag);
        }
        let text = format!(
            r#" to=lookup<|message|><atem:function_calls><atem:invoke name="lookup">{args}</atem:invoke></atem:function_calls><|eot|>"#
        );
        match decode(&text, &[ToolSpec::new("lookup", "", schema)]) {
            Ok((out, _)) => Some(out.tool_calls[0].arguments.clone()),
            Err(error) => {
                assert_eq!(error, ReplyError::MalformedCall);
                None
            }
        }
    };
    let extra = r#"<atem:parameter name="extra">7</atem:parameter>"#;
    let nested = r#"<atem:parameter name="data">{"known":1,"extra":7}</atem:parameter>"#;
    assert_eq!(allowed(Some(true), None, extra).unwrap()["extra"], 7);
    assert!(allowed(Some(false), None, extra).is_none());
    assert!(allowed(None, None, extra).is_none());
    for flag in [None, Some(true)] {
        assert_eq!(allowed(None, flag, nested).unwrap()["data"]["extra"], 7);
    }
    assert!(allowed(None, Some(false), nested).is_none());
}

#[test]
fn stream_stops_only_inside_the_answer_and_keeps_ordered_history() {
    use crate::StreamEvent;
    let tok = tokenizer();
    let mut req = TextLlmRequest::new(vec![Message::user("Hello")], 100);
    req.stop.push("done".into());
    for (end, expected) in [("doneignored", "OK"), ("<|eot|>", "OK")] {
        let mut stream = ReplyStream::new(&tok, &req, None).unwrap();
        let mut channels = Vec::new();
        let mut emit = |e| {
            if let StreamEvent::Token { channel, index, .. } = e {
                assert_eq!(index, channels.len());
                channels.push(channel);
            }
        };
        let text = format!(" to=self<|message|>done<|eom|><|start|>assistant to=commentary<|message|>looking<|eom|><|start|>assistant to=user<|message|>OK{end}");
        let ids = tok.encode(&text, false).unwrap();
        assert!(ids.iter().any(|&id| stream.push(id, &mut emit)));
        let out = stream.finish(FinishReason::Stop, &mut emit).unwrap();
        channels.dedup();
        assert_eq!(
            channels,
            [Channel::Thinking, Channel::Commentary, Channel::Content]
        );
        assert_eq!(out.text, expected);
        assert_eq!(out.thinking.as_deref(), Some("done"));
        assert_eq!(
            out.assistant_messages.last(),
            Some(&Message::assistant(expected))
        );
    }
}

#[test]
fn mask_rewinds_the_final_header_and_the_grammar_independently() {
    let tok = tokenizer();
    let mut req = TextLlmRequest::new(vec![Message::user("Hello")], 100);
    req.constraint = Some(Constraint::Json);
    let table = ConstraintDecodeTable::new(
        vec!["{}".into(), "bad".into(), "{".into()],
        Default::default(),
    );
    let mut mask = Mask::new(&tok, &req, &table);
    for id in tok
        .encode(
            " to=self<|message|>plan<|eom|><|start|>assistant to=user",
            false,
        )
        .unwrap()
    {
        mask.accept(id as i32);
    }
    let header = mask.checkpoint();
    assert!(mask.allowed()[1]);
    mask.accept(MESSAGE as i32);
    let answer = mask.checkpoint();
    assert!(!mask.allowed()[1]);
    assert_eq!(mask.allowed_packed_cached(3).0[0], 5);
    mask.accept(0);
    assert!(!mask.allowed()[0]);
    mask.rewind(answer);
    assert!(mask.allowed()[0]);
    mask.rewind(header);
    assert!(mask.allowed()[1]);
}
