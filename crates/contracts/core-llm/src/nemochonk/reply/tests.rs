use super::super::tokenizer::{byte_tokenizer, ARGS, END_THINK, EOS, THINK, TOOL_CALLS};
use super::*;
use crate::{Channel, StreamEvent, ToolCallCompletion};

fn tools() -> [ToolSpec; 1] {
    [ToolSpec::new(
        "weather",
        "Look up.",
        serde_json::json!({"type":"object"}),
    )]
}

fn call(tok: &Tekken, args: &str) -> Vec<u32> {
    let mut out = vec![TOOL_CALLS];
    out.extend(tok.encode("weather").unwrap());
    out.push(ARGS);
    out.extend(tok.encode(args).unwrap());
    out
}

#[test]
fn generated_ids_split_channels_and_wait_for_eos_before_finalizing_calls() {
    let tok = byte_tokenizer();
    let tools = tools();
    let mut stream = Stream::new(&tok, &tools);
    let mut ids = vec![THINK];
    ids.extend(tok.encode("三").unwrap());
    ids.push(END_THINK);
    ids.extend(tok.encode("🚀 [TOOL_CALLS] [THINK]").unwrap());
    ids.extend(call(
        &tok,
        r#"{"city":"[ARGS]", "more": [1,null,{"b":true}]}"#,
    ));
    ids.extend(call(&tok, "{}"));
    let mut text = String::new();
    let mut reason = String::new();
    for (n, &id) in ids.iter().enumerate() {
        if let Some(StreamEvent::Token {
            channel,
            index,
            text: part,
            ..
        }) = stream.push(id).unwrap()
        {
            assert_eq!(index, n);
            match channel {
                Channel::Thinking => reason.push_str(&part),
                Channel::Content => text.push_str(&part),
                _ => panic!("unexpected channel"),
            }
        }
    }
    assert_eq!(reason, "三");
    assert_eq!(text, "🚀 [TOOL_CALLS] [THINK]");
    assert_eq!(stream.completion(), ToolCallCompletion::Incomplete);
    assert!(parse(&tok, &ids, &tools).is_err());
    assert!(stream.push(EOS).unwrap().is_none());
    assert_eq!(stream.completion(), ToolCallCompletion::Complete);
    let reply = stream.finish().unwrap();
    ids.push(EOS);
    assert_eq!(parse(&tok, &ids, &tools).unwrap(), reply);
    assert_eq!(reply.thinking.as_deref(), Some(reason.as_str()));
    assert_eq!(reply.text, text);
    assert_eq!(reply.tool_calls[0].arguments["city"], "[ARGS]");
    assert_eq!(reply.tool_calls[0].arguments["more"][2]["b"], true);
    assert_eq!(reply.call_ids, ["000000001", "000000002"]);
}

#[test]
fn malformed_later_call_invalidates_the_whole_group() {
    let tok = byte_tokenizer();
    let tools = tools();
    for args in [
        "",
        "{",
        "{}",
        "null",
        "[]",
        "{} {}",
        r#"{"a":1,"\u0061":2}"#,
        r#"{"x":[{"k":1,"k":2}]}"#,
    ] {
        let mut ids = call(&tok, "{}");
        ids.extend(call(&tok, args));
        if args != "{}" {
            ids.push(EOS);
        }
        let mut stream = Stream::new(&tok, &tools);
        for id in ids {
            let _ = stream.push(id);
        }
        assert_eq!(stream.completion(), ToolCallCompletion::Incomplete);
        assert!(stream.finish().is_err());
    }
}

#[test]
fn publisher_reasoning_restarts_and_implicit_tool_boundary() {
    let tok = byte_tokenizer();
    let mut ids = vec![THINK, THINK];
    ids.extend(tok.encode("private").unwrap());
    ids.extend([END_THINK, END_THINK, THINK]);
    ids.extend(tok.encode(" note").unwrap());
    ids.extend(call(&tok, "{}"));
    ids.push(EOS);
    let reply = parse(&tok, &ids, &tools()).unwrap();
    assert_eq!(reply.thinking.as_deref(), Some("private note"));
    assert!(reply.text.is_empty());
    assert_eq!(reply.tool_calls.len(), 1);
}

#[test]
fn invalid_boundaries_and_undeclared_calls_fail_closed() {
    let tok = byte_tokenizer();
    let mut ids = call(&tok, "{}");
    ids.push(EOS);
    assert!(parse(&tok, &ids, &[]).is_err());
    let tools = tools();
    for invalid in [
        vec![THINK],
        vec![THINK, EOS],
        vec![END_THINK, THINK, EOS],
        vec![TOOL_CALLS, ARGS, EOS],
        vec![TOOL_CALLS, EOS],
        vec![ARGS],
        vec![THINK, THINK],
        vec![EOS, EOS],
        vec![EOS, 1030],
        vec![1345],
        vec![1232],
        vec![1232, THINK],
        vec![u32::MAX],
        vec![3],
        vec![33],
    ] {
        assert!(parse(&tok, &invalid, &tools).is_err(), "{invalid:?}");
    }
}
