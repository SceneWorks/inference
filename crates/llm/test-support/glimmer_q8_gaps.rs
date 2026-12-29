//! What the short Q8 run of each backend asks a loaded Glimmer 30B, and how it collects failures
//! (SW-7602). It loads nothing itself.
use core_llm::glimmer::Chat;
use core_llm::{
    Message, ReasoningEffort, Role, Sampling, Speculative, TextLlmOutput, TextLlmRequest,
    Tokenizer, ToolSpec,
};
use serde_json::json;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

/// The records of the lookup tool. The codes are in no prompt, so an answer has them from a result.
const RECORDS: [(u64, &str); 2] = [(7, "cobalt-5827"), (8, "walnut-3164")];

/// Runs every section, whatever became of those before it.
#[derive(Default)]
pub struct Sections(Vec<String>);

impl Sections {
    pub fn run<T>(&mut self, name: &str, section: impl FnOnce() -> T) -> Option<T> {
        let start = std::time::Instant::now();
        let result = catch_unwind(AssertUnwindSafe(section)).ok();
        let verdict = if result.is_some() { "PASS" } else { "FAIL" };
        println!(
            "GLIMMER_Q8 {verdict} {name} ({:.0} s)",
            start.elapsed().as_secs_f64()
        );
        if result.is_none() {
            self.0.push(name.into());
        }
        result
    }

    pub fn finish(self) {
        assert!(self.0.is_empty(), "failed sections: {:?}", self.0);
    }
}

pub fn snapshot(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("missing {name}"))
}

pub fn adapter() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/peft/bf16")
}

pub fn digest(adapter: &Path) -> String {
    let hash = |name| core_llm::sha256_file_hex(&adapter.join(name)).unwrap();
    let (config, weights) = (
        hash("adapter_config.json"),
        hash("adapter_model.safetensors"),
    );
    core_llm::adapter::canonical_adapter_digest(&config, &weights).unwrap()
}

pub fn ask(text: &str, effort: ReasoningEffort, max_new_tokens: u32) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::user(text)],
        sampling: Sampling::greedy(),
        speculative: Some(Speculative::Off),
        reasoning_effort: Some(effort),
        seed: Some(7),
        max_new_tokens,
        ..Default::default()
    }
}

/// A question whose answer is one number, [`check_sum`].
pub fn sum(effort: ReasoningEffort) -> TextLlmRequest {
    ask("What is 17 plus 25? Reply with the number.", effort, 4096)
}

pub fn check_sum(out: &TextLlmOutput) {
    assert_eq!(out.finish_reason, Some(core_llm::FinishReason::Stop));
    assert!(out.text.contains("42"), "{:?}", out.text);
}

/// Asks for one or both records.
pub fn lookup(both: bool) -> TextLlmRequest {
    let text = if both {
        "First send me a brief commentary update. Then call lookup twice in parallel, for record 7 and record 8. Do not answer before both calls. After the results, tell me the code of each record."
    } else {
        "Use the lookup tool once to look up record 7. Then tell me its code."
    };
    let mut req = ask(text, ReasoningEffort::Medium, 2048);
    req.tools = vec![ToolSpec::new(
        "lookup",
        "Return the code for a record.",
        json!({"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}),
    )];
    req
}

/// The next turn after `out` called the tool for exactly the records of [`lookup`]: its ordered
/// messages, then one result for each call in call order.
pub fn with_results(req: &TextLlmRequest, out: &TextLlmOutput, both: bool) -> TextLlmRequest {
    assert_eq!(out.finish_reason, Some(core_llm::FinishReason::Stop));
    let mut called: Vec<_> = out
        .tool_calls
        .iter()
        .map(|call| {
            assert_eq!(call.name, "lookup");
            call.arguments["id"].as_u64().unwrap()
        })
        .collect();
    let mut next = req.clone();
    next.messages.extend(out.assistant_messages.iter().cloned());
    for id in &called {
        let code = RECORDS.iter().find(|(record, _)| record == id).unwrap().1;
        let result = json!({"code":code}).to_string();
        next.messages.push(Message::text(Role::Tool, result));
    }
    called.sort_unstable();
    assert_eq!(called, if both { vec![7, 8] } else { vec![7] });
    next
}

pub fn check_codes(out: &TextLlmOutput, both: bool) {
    assert_eq!(out.finish_reason, Some(core_llm::FinishReason::Stop));
    assert!(out.tool_calls.is_empty());
    for (_, code) in &RECORDS[..if both { 2 } else { 1 }] {
        assert!(out.text.contains(code), "no {code} in {:?}", out.text);
    }
}

/// `prompt`, the IDs that the decoder got, are those of `req` and state its effort as the chat
/// template spells it.
pub fn check_effort(req: &TextLlmRequest, prompt: &[i32], tokenizer: &Tokenizer) {
    let strength = match req.reasoning_effort.unwrap() {
        ReasoningEffort::Low => 8,
        ReasoningEffort::Medium => 32,
        ReasoningEffort::High => 256,
        ReasoningEffort::XHigh => 512,
    };
    let ids: Vec<_> = prompt.iter().map(|&id| id as u32).collect();
    let text = tokenizer.decode(&ids, false).unwrap();
    let line = format!("Reasoning strength: {strength}.");
    assert!(text.contains(&line), "no {line:?} in {text:?}");
    let rendered = Chat::for_request(req).unwrap().encode(req, tokenizer);
    assert_eq!(ids, rendered.unwrap().ids);
}

/// No model: the checks above can fail, and a failure does not end the run.
#[test]
fn glimmer_q8_sections_catch_wrong_calls_and_answers() {
    let call = |id: u64| {
        let arguments = json!({"id":id}).as_object().unwrap().clone();
        core_llm::ToolCall::new("lookup", arguments)
    };
    let called = |ids: &[u64]| TextLlmOutput {
        tool_calls: ids.iter().copied().map(call).collect(),
        assistant_messages: ids
            .iter()
            .map(|&id| Message::assistant("").with_tool_calls(vec![call(id)]))
            .collect(),
        finish_reason: Some(core_llm::FinishReason::Stop),
        ..Default::default()
    };
    let said = |text: &str| TextLlmOutput {
        text: text.into(),
        ..called(&[])
    };
    let req = lookup(true);
    let mut sections = Sections::default();
    sections.run("one call of two", || {
        with_results(&req, &called(&[7]), true)
    });
    sections.run("one code of two", || {
        check_codes(&said("cobalt-5827"), true)
    });
    sections.run("wrong sum", || check_sum(&said("41")));
    let next = sections.run("two calls", || with_results(&req, &called(&[8, 7]), true));
    let messages = next.unwrap().messages;
    let texts: Vec<_> = messages.iter().map(Message::text_content).collect();
    assert!(texts[3].contains("walnut-3164") && texts[4].contains("cobalt-5827"));
    sections.run("both codes", || {
        check_codes(&said("cobalt-5827, walnut-3164"), true)
    });
    assert_eq!(
        sections.0,
        ["one call of two", "one code of two", "wrong sum"]
    );
    assert!(catch_unwind(|| sections.finish()).is_err());
}
