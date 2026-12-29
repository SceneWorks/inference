//! What the short Q8 run of each backend asks a loaded Glimmer 30B, and how it collects failures
//! (SW-7602). It loads nothing itself.
use core_llm::glimmer::Chat;
use core_llm::{
    Message, ProposerKind, ReasoningEffort, RequestResourceExhausted, Role, Sampling, Speculative,
    SpeculativeProposer, StreamEvent, TextLlmCapabilities, TextLlmOutput, TextLlmRequest,
    Tokenizer, ToolSpec,
};
use serde_json::json;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

/// The records of the lookup tool. The codes are in no prompt, so an answer has them from a result.
const RECORDS: [(u64, &str); 2] = [(7, "cobalt-5827"), (8, "walnut-3164")];

/// Less than any request of this model takes.
pub const NO_ROOM: u64 = 32 << 20;

/// The least that the largest change of a logit must be to count as the work of an adapter. Without
/// one the logits repeat to the bit.
const MOVED: f32 = 0.01;

/// Every variant of the enum. [`check_effort`] matches it without a wildcard.
pub const EFFORTS: [ReasoningEffort; 4] = [
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
];

/// Runs every section, whatever became of those before it. Only a model that could not be released
/// stops them: another one must not be loaded beside it.
#[derive(Default)]
pub struct Sections {
    failed: Vec<String>,
    stopped: bool,
}

impl Sections {
    pub fn run<T>(&mut self, name: &str, section: impl FnOnce() -> T) -> Option<T> {
        if self.stopped {
            println!("GLIMMER_Q8 FAIL {name}: not run, a model was not released");
            self.failed.push(name.into());
            return None;
        }
        let start = std::time::Instant::now();
        let result = catch_unwind(AssertUnwindSafe(section)).ok();
        let verdict = if result.is_some() { "PASS" } else { "FAIL" };
        println!(
            "GLIMMER_Q8 {verdict} {name} ({:.0} s)",
            start.elapsed().as_secs_f64()
        );
        if result.is_none() {
            self.failed.push(name.into());
        }
        result
    }

    pub fn release(&mut self, name: &str, release: impl FnOnce()) {
        let released = self.run(&format!("release {name}"), release);
        self.stopped |= released.is_none();
    }

    pub fn finish(self) {
        assert!(self.failed.is_empty(), "failed sections: {:?}", self.failed);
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

/// Long enough that its prefix is stored. The length ends its answer.
pub fn long() -> TextLlmRequest {
    let text = "Describe how rain forms above a warm sea. ".repeat(300);
    ask(&text, ReasoningEffort::Low, 32)
}

pub fn recommended(caps: &TextLlmCapabilities, proposer: SpeculativeProposer) -> Speculative {
    let depth = caps.proposer(proposer).unwrap().recommended_depth;
    Speculative::proposer(proposer, depth)
}

/// The typed refusal of a request that `run` starts, before any event.
pub fn refused(
    run: impl FnOnce(&mut dyn FnMut(StreamEvent)) -> core_llm::Result<TextLlmOutput>,
) -> RequestResourceExhausted {
    let result = run(&mut |event| panic!("a refused request sent {event:?}"));
    let Err(core_llm::Error::RequestResourceExhausted(refusal)) = result else {
        panic!("expected a refusal for want of memory: {result:?}")
    };
    println!("Glimmer refused request: {refusal:?}");
    assert!(!refusal.mid_request);
    assert!(refusal.required_bytes > refusal.available_bytes);
    refusal
}

/// `auto` answered without the loaded draft and says why.
pub fn check_withheld(out: &TextLlmOutput) {
    check_sum(out);
    let report = out.decode.as_ref().unwrap();
    println!(
        "Glimmer auto ran {:?}: {:?}",
        report.proposer, report.fallbacks
    );
    assert_ne!(report.proposer, ProposerKind::BlockDraft);
    let reason = core_llm::AUTO_BLOCK_DRAFT_NOT_ADMITTED;
    assert!(report.fallbacks.iter().any(|f| f == reason));
}

/// The largest change of a logit is more than [`MOVED`].
pub fn check_moved(from: &[f32], to: &[f32]) {
    assert_eq!(from.len(), to.len());
    let moved = from.iter().zip(to).map(|(a, b)| (a - b).abs());
    let moved = moved.fold(0., f32::max);
    println!("Glimmer adapter moved a logit by {moved}");
    assert!(moved > MOVED, "no logit moved by more than {moved}");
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
    // The model may write a non-breaking hyphen or another dash, or a soft hyphen before a hyphen.
    let dash = |c| match c {
        '\u{2010}'..='\u{2015}' | '\u{2212}' | '\u{FE58}' | '\u{FE63}' | '\u{FF0D}' => '-',
        c => c,
    };
    let text: String = out
        .text
        .chars()
        .filter(|&c| c != '\u{AD}')
        .map(dash)
        .collect();
    for (_, code) in &RECORDS[..if both { 2 } else { 1 }] {
        assert!(text.contains(code), "no {code} in {:?}", out.text);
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
    sections.run("logits that hardly move", || {
        check_moved(&[1., 2.], &[1., 2.001])
    });
    sections.run("logits that move", || check_moved(&[1., 2.], &[1., 2.5]));
    let next = sections.run("two calls", || with_results(&req, &called(&[8, 7]), true));
    let messages = next.unwrap().messages;
    let texts: Vec<_> = messages.iter().map(Message::text_content).collect();
    assert!(texts[3].contains("walnut-3164") && texts[4].contains("cobalt-5827"));
    sections.run("both codes", || {
        check_codes(&said("cobalt-5827, walnut-3164"), true)
    });
    sections.run("codes with other hyphens", || {
        check_codes(&said("cobalt\u{2011}5827, walnut\u{2013}3164"), true)
    });
    sections.release("a model", || ());
    sections.release("a stuck model", || panic!("stuck"));
    let after = sections.run("a load after it", || unreachable!("two models at once"));
    assert!(after.is_none());
    let failed = [
        "one call of two",
        "one code of two",
        "wrong sum",
        "logits that hardly move",
        "release a stuck model",
        "a load after it",
    ];
    assert_eq!(sections.failed, failed);
    assert!(catch_unwind(|| sections.finish()).is_err());
}
