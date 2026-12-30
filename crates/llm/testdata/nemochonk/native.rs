//! Shared, feature-gated native model proof. The supervised runner checks the
//! capture's provenance, GPU receipt and GitHub artifact digest before staging it.
//! The child hashes the exact reference bytes it compares again.
use core_llm::{
    nemochonk::{self as nano, chat::Prompt, native::Native, Tekken, VOCAB_SIZE},
    Channel, LoadSpec, Message, ReasoningEffort, Sampling, StreamEvent, TextLlm, TextLlmRequest,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path, time::Instant};

const RULES: &[u8] = include_bytes!("rules.json");
const GOLDENS: &[u8] = include_bytes!("chat_goldens.json");
const INPUTS: &[u8] = include_bytes!("../../../../scripts/ci/nemochonk_oracle/inputs.json");
const MANIFEST: &[u8] =
    include_bytes!("../../../contracts/core-llm/src/nemochonk/snapshot/manifest.json");
const FIELDS: [(&str, usize); 8] = [
    ("gdp_first", nano::HIDDEN_SIZE),
    ("gdp_last", nano::HIDDEN_SIZE),
    ("sparse", nano::HIDDEN_SIZE),
    ("router", nano::EXPERTS),
    ("experts", nano::ACTIVE_EXPERTS),
    ("weights", nano::ACTIVE_EXPERTS),
    ("indices", nano::INDEX_TOP_K),
    ("logits", VOCAB_SIZE),
];

pub(super) type Rows = BTreeMap<&'static str, Vec<f32>>;

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn parse(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

pub(super) struct Capture {
    reference: Value,
    rules: Value,
    receipt: String,
    source: String,
    bytes: Vec<u8>,
    digest: String,
}

impl Capture {
    pub(super) fn read(root: &Path, pin: &str, receipt: &str, source: String) -> Self {
        let paths = [root.join("reference.json"), root.join("rows.f32le")];
        let metadata = std::fs::read(&paths[0]).expect("sealed native parity receipt");
        assert_eq!(sha(&metadata), pin, "publisher capture changed");
        let reference = parse(&metadata);
        let rules = parse(RULES);
        assert_eq!(reference["checkpoint"], parse(MANIFEST));
        assert_eq!(reference["sha256"]["rules.json"], sha(RULES));
        assert_eq!(reference["sha256"]["chat_goldens.json"], sha(GOLDENS));
        assert_eq!(reference["oracle_files"]["inputs.json"], sha(INPUTS));
        let cases = reference["cases"].as_array().unwrap();
        let inputs = parse(INPUTS);
        let frozen = inputs["cases"].as_array().unwrap();
        let names = rules["publisher_cases"].as_array().unwrap();
        assert_eq!(cases.len(), 10);
        assert_eq!(names.len(), cases.len());
        assert_eq!(frozen.len(), cases.len());
        let mut offset = 0;
        for ((case, expected), name) in cases.iter().zip(frozen).zip(names) {
            assert_eq!(&case["name"], name);
            assert_eq!(case["name"], expected["name"]);
            assert_eq!(case["ids"], expected["ids"]);
            assert_eq!(case["rows"].as_object().unwrap().len(), FIELDS.len());
            for (key, width) in FIELDS {
                assert_eq!(
                    case["rows"][key],
                    json!({"offset_bytes":offset,"elements":width})
                );
                offset += width * 4;
            }
        }
        assert_eq!(std::fs::metadata(&paths[1]).unwrap().len(), offset as u64);
        let bytes = std::fs::read(&paths[1]).unwrap();
        assert_eq!(bytes.len(), offset);
        assert_eq!(reference["rows_sha256"], sha(&bytes));
        crate::model_input_proof::record_reader_paths(
            "core-llm::nemochonk::native_publisher_parity::capture",
            crate::model_input_proof::InputRole::Reference,
            &paths,
        );
        assert_eq!(
            sha(&std::fs::read(root.join("receipt.json")).unwrap()),
            receipt
        );
        Self {
            reference,
            rules,
            bytes,
            digest: pin.into(),
            receipt: receipt.into(),
            source,
        }
    }

    fn expected(&self, case: &Value) -> Rows {
        FIELDS
            .into_iter()
            .map(|(key, width)| {
                let start = case["rows"][key]["offset_bytes"].as_u64().unwrap() as usize;
                let data = self.bytes[start..start + 4 * width]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                (key, data)
            })
            .collect()
    }

    fn observe(&self, case: &Value, actual: &Rows, mode: &str) {
        let expected = self.expected(case);
        let name = case["name"].as_str().unwrap();
        let mut drift = json!({});
        for field in ["gdp_first", "gdp_last", "sparse", "router", "logits"] {
            drift[field] = json!(distance(&expected[field], &actual[field], field));
        }
        println!("NEMOCHONK_DRIFT {mode}/{name} {drift}");
    }

    fn compare(&self, case: &Value, actual: &Rows, mode: &str) {
        let expected = self.expected(case);
        assert_eq!(actual.len(), FIELDS.len());
        for (key, width) in FIELDS {
            for rows in [&expected, actual] {
                assert_eq!(rows[key].len(), width, "{mode} {key}");
                assert!(
                    rows[key].iter().all(|v| v.is_finite()),
                    "nonfinite {mode} {key}"
                );
            }
        }
        let name = case["name"].as_str().unwrap();
        let positions = case["ids"].as_array().unwrap().len();
        let active = positions.min(nano::INDEX_TOP_K);
        let membership = |rows: &Rows| {
            let (valid, pad) = rows["indices"].split_at(active);
            assert!(pad.iter().all(|&id| id == -1.));
            ids(valid, positions)
        };
        assert_eq!(
            membership(actual),
            membership(&expected),
            "{mode}/{name} index membership"
        );
        let ranked = |rows: &Rows| {
            let mut weights = BTreeMap::new();
            for (&expert, &weight) in rows["experts"].iter().zip(&rows["weights"]) {
                assert!(expert.fract() == 0. && (0.0..nano::EXPERTS as f32).contains(&expert));
                assert!(weight >= 0.);
                assert!(weights.insert(expert as usize, weight).is_none());
            }
            assert!(
                (weights.values().map(|&v| f64::from(v)).sum::<f64>() - nano::ROUTED_SCALE).abs()
                    <= 0.00002
            );
            weights
        };
        let request = ranked(actual);
        let target = ranked(&expected);
        assert_eq!(
            actual["experts"], expected["experts"],
            "{mode}/{name} expert order"
        );
        assert!(target.keys().eq(request.keys()), "{mode}/{name} experts");
        let weights = target
            .iter()
            .map(|(id, w)| (f64::from(*w) - f64::from(request[id])).abs())
            .fold(0., f64::max);
        let learned = &self.rules["learned"];
        assert!(
            weights <= learned["weights"]["max_abs"].as_f64().unwrap(),
            "{mode}/{name} weights: {weights}"
        );
        let greedy = argmax(&actual["logits"]);
        assert_eq!(
            argmax(&expected["logits"]),
            case["greedy_id"].as_u64().unwrap() as usize
        );
        assert_eq!(
            greedy,
            argmax(&expected["logits"]),
            "{mode}/{name} greedy id"
        );
        let mut report =
            json!({"mode":mode,"case":name,"expert_weight_error":weights,"greedy_id":greedy});
        for key in ["gdp_first", "gdp_last", "sparse", "router", "logits"] {
            let limit = match key {
                "router" | "logits" => &learned[key],
                _ => &learned["mixer"],
            };
            report[key] = measure(
                &expected[key],
                &actual[key],
                limit,
                &format!("{mode}/{name}/{key}"),
            );
        }
        println!("NEMOCHONK_PROOF {report}");
    }
}

fn ids(data: &[f32], limit: usize) -> Vec<usize> {
    let mut sorted: Vec<_> = data
        .iter()
        .map(|&v| {
            assert!(v.fract() == 0. && (0.0..limit as f32).contains(&v));
            v as usize
        })
        .collect();
    sorted.sort_unstable();
    assert!(
        sorted.windows(2).all(|v| v[0] != v[1]),
        "duplicate selected row"
    );
    sorted
}

fn argmax(values: &[f32]) -> usize {
    (1..values.len()).fold(0, |i, j| if values[j] > values[i] { j } else { i })
}

fn distance(reference: &[f32], actual: &[f32], key: &str) -> (f64, f64, f64) {
    assert_eq!(reference.len(), actual.len());
    let (mut a, mut b, mut dot, mut delta, mut max_abs) = (0., 0., 0., 0., 0f64);
    for (&x, &y) in reference.iter().zip(actual) {
        let (x, y) = (f64::from(x), f64::from(y));
        assert!(x.is_finite() && y.is_finite());
        a += x * x;
        b += y * y;
        dot += x * y;
        delta += (x - y) * (x - y);
        max_abs = max_abs.max((x - y).abs());
    }
    if a == 0. {
        assert_eq!(b, 0., "{key} requires zero");
    }
    let (relative, cosine) = if a == 0. {
        (0., 1.)
    } else {
        ((delta / a).sqrt(), dot / (a * b).sqrt())
    };
    (relative, cosine, max_abs)
}

fn measure(reference: &[f32], actual: &[f32], rule: &Value, key: &str) -> Value {
    let (relative, cosine, max_abs) = distance(reference, actual, key);
    assert!(
        relative <= rule["max_relative_l2"].as_f64().unwrap()
            && cosine >= rule["min_cosine"].as_f64().unwrap()
            && max_abs <= rule["max_abs"].as_f64().unwrap_or(f64::MAX),
        "{key}: relative_l2={relative}, cosine={cosine}, max_abs={max_abs}"
    );
    json!({"relative_l2":relative,"cosine":cosine,"max_abs":max_abs})
}

const MODES: [&str; 4] = ["prefill", "incremental", "chunked", "restored"];

fn capture_all<R: Native>(
    runtime: &R,
    oracle: &Capture,
    tokenizer: &Tekken,
    output: &Path,
    backend: &str,
    source: &str,
    mut trace: impl FnMut(&R, &Prompt, &TextLlmRequest, &[usize], bool) -> Rows,
) -> [Vec<Rows>; MODES.len()] {
    let prompt_goldens = parse(GOLDENS);
    let cases = oracle.reference["cases"].as_array().unwrap();
    let mut teacher = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let (prompt, req) = if let Some(len) = name.strip_prefix("prefix_") {
            let text: String = (0..512)
                .map(|i| format!(" Row {i} contains {} items.\n", i * 37 % 1021))
                .collect();
            let mut ids = vec![nano::tokenizer::BOS];
            ids.extend(tokenizer.encode(&text).unwrap());
            ids.truncate(len.parse().unwrap());
            (
                Prompt {
                    ids,
                    images: vec![],
                },
                TextLlmRequest::new(vec![Message::user(text)], 1),
            )
        } else {
            let fixture = prompt_goldens["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["name"] == name)
                .unwrap();
            let (req, calls, results) = nano::chat::goldens::request(fixture);
            let prompt =
                nano::chat::render_with_call_ids(tokenizer, &req, &calls, &results).unwrap();
            assert_eq!(json!(prompt.ids), fixture["tokens"]);
            assert_eq!(
                prompt.images.len(),
                fixture["images"].as_array().unwrap().len()
            );
            for (span, expected) in prompt
                .images
                .iter()
                .zip(fixture["images"].as_array().unwrap())
            {
                assert_eq!(
                    json!([span.start, span.end]),
                    json!([expected["start"], expected["end"]])
                );
            }
            (prompt, req)
        };
        assert_eq!(
            json!(prompt.ids),
            case["ids"],
            "publisher tokens for {name}"
        );
        teacher.push((prompt, req));
    }
    MODES.map(|mode| {
        let mut samples = Vec::with_capacity(cases.len());
        let mut schedule = json!({"mode":mode,"chunks":{}});
        let mut records = Vec::new();
        let mut binary = Vec::new();
        for ((prompt, request), case) in teacher.iter().zip(cases) {
            let name = case["name"].as_str().unwrap();
            let n = prompt.ids.len();
            let chunks = match mode {
                "prefill" => vec![n],
                "incremental" => vec![1; n],
                "chunked" => prompt
                    .ids
                    .chunks((n / 3).clamp(1, 63))
                    .map(<[_]>::len)
                    .collect(),
                "restored" => {
                    schedule["restore_after"][name] = json!(n / 2);
                    vec![n / 2, n - n / 2]
                }
                _ => unreachable!(),
            };
            schedule["chunks"][name] = json!(chunks);
            let images = nano::image_inputs(prompt, &request.messages).unwrap();
            let patches = images
                .iter()
                .map(|i| {
                    let (h, w) = i.geometry.patch_grid();
                    h * w
                })
                .sum();
            let admission = nano::memory::Request {
                backend: R::BACKEND,
                prompt_tokens: n,
                max_new_tokens: 1,
                image_patches: patches,
                chunk_tokens: R::CHUNK,
                draft_tokens: 0,
                adapter_bytes: 0,
                live_cache_bytes: runtime.cache_bytes(),
                device_workspace_bytes: 0,
            };
            if mode == "prefill" && name == "low" {
                let needed = admission.plan().unwrap().required_bytes;
                assert!(
                    matches!(admission.admit(needed-1),Err(core_llm::Error::RequestResourceExhausted(reason)) if !reason.mid_request && reason.required_bytes==needed)
                );
            }
            admission.admit(runtime.headroom().unwrap()).unwrap();
            let native = trace(runtime, prompt, request, &chunks, mode == "restored");
            runtime.synchronize().unwrap();
            oracle.observe(case, &native, mode);
            let mut entry = json!({"name":name,"ids":prompt.ids,"greedy_id":argmax(&native["logits"]),"rows":{}});
            for (field, count) in FIELDS {
                entry["rows"][field] = json!({"offset_bytes":binary.len(),"elements":count});
                for value in &native[field] {
                    binary.extend_from_slice(&value.to_le_bytes());
                }
            }
            records.push(entry);
            samples.push(native);
        }
        let folder = output.join(mode);
        std::fs::create_dir(&folder).unwrap();
        let mut evidence = json!({"implementation":backend, "source_sha":source,"schedule":schedule,
            "reference_sha256":oracle.digest,"reference_receipt_sha256":oracle.receipt,
            "cases":records,"rows_sha256":sha(&binary)});
        for key in ["publisher", "checkpoint", "sha256"] {
            evidence[key] = oracle.reference[key].clone();
        }
        std::fs::write(folder.join("rows.f32le"), binary).unwrap();
        std::fs::write(
            folder.join("native.json"),
            serde_json::to_vec_pretty(&evidence).unwrap(),
        )
        .unwrap();
        samples
    })
}

fn prefix_turn<S: Native>(
    engine: &S,
    tokens: &[u32],
    request: &TextLlmRequest,
) -> (Vec<f32>, Vec<f32>) {
    use nano::generation::Session;
    let mut session = engine.session(1 << 30);
    let prompt = Prompt {
        ids: tokens.to_vec(),
        images: Vec::new(),
    };
    let logits = session.prefill(&prompt, request).unwrap();
    assert_eq!(logits.len(), VOCAB_SIZE);
    assert!(logits.iter().all(|x| x.is_finite()));
    let id = argmax(&logits);
    let step = session.advance(id as u32, &request.cancel).unwrap();
    engine.synchronize().unwrap();
    (logits, step)
}

fn verify_session_restore<S: Native>(
    engine: &S,
    oracle: &Capture,
    restored: impl Fn() -> usize,
) -> Value {
    let reference = oracle.reference["cases"]
        .as_array()
        .unwrap()
        .last()
        .unwrap();
    let ids: Vec<u32> = serde_json::from_value(reference["ids"].clone()).unwrap();
    let boundary = ids.len() - 1;
    assert!(boundary > nano::INDEX_TOP_K);
    let request = greedy("Published continuation", 2);
    engine.clear();
    assert_eq!(engine.cache_bytes(), 0);
    let cold = prefix_turn(engine, &ids, &request);
    assert_eq!(restored(), 0);
    engine.clear();
    let _ = prefix_turn(engine, &ids[..boundary], &request);
    assert_eq!(restored(), 0);
    let checked = engine.cache_bytes();
    assert!(checked > 0);
    let extension = prefix_turn(engine, &ids, &request);
    assert_eq!(restored(), boundary);
    let exact = prefix_turn(engine, &ids, &request);
    assert_eq!(restored(), ids.len());
    let limits = &oracle.rules["learned"]["logits"];
    let mut evidence =
        json!({"restored_tokens":boundary,"exact_tokens":ids.len(),"checkpoint_bytes":checked});
    for (label, actual) in [("extension", extension), ("exact", exact)] {
        for (phase, expected, observed) in [
            ("prefill", &cold.0, &actual.0),
            ("advance", &cold.1, &actual.1),
        ] {
            assert_eq!(argmax(expected), argmax(observed), "{label} {phase}");
            evidence[label][phase] = measure(expected, observed, limits, phase);
        }
    }
    engine.clear();
    assert_eq!(engine.cache_bytes(), 0);
    println!("NEMOCHONK_PROOF {evidence}");
    evidence
}

fn greedy(message: &str, limit: u32) -> TextLlmRequest {
    let mut req = TextLlmRequest::new(vec![Message::user(message)], limit);
    req.sampling = Sampling::greedy();
    req.reasoning_effort = Some(ReasoningEffort::Low);
    req
}

fn stream(model: &dyn TextLlm, req: &TextLlmRequest) -> core_llm::TextLlmOutput {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut terminal = None;
    let output = model
        .generate(req, &mut |event| {
            assert!(terminal.is_none(), "event after terminal");
            match event {
                StreamEvent::Token {
                    channel: Channel::Content,
                    text,
                    ..
                } => content.push_str(&text),
                StreamEvent::Token {
                    channel: Channel::Thinking,
                    text,
                    ..
                } => reasoning.push_str(&text),
                StreamEvent::Token { .. } => {}
                StreamEvent::Done {
                    usage,
                    finish_reason,
                } => terminal = Some((usage, finish_reason)),
            }
        })
        .unwrap();
    assert_eq!(
        terminal,
        Some((output.usage, output.finish_reason.unwrap()))
    );
    assert_eq!(content, output.text);
    assert_eq!(reasoning, output.thinking.as_deref().unwrap_or_default());
    assert!(output.usage.generated_tokens > 0);
    output
}

fn answer_schema() -> core_llm::JsonSchema {
    core_llm::JsonSchema::compile(&json!({
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": false
    }))
    .expect("valid coordinator response schema")
}

#[test]
fn coordinator_schema_compiles_without_device_setup() {
    let _ = answer_schema();
}

fn exercise(model: &dyn TextLlm, tokenizer: &Tekken, response_schema: core_llm::JsonSchema) {
    let request = greedy(
        "Reply with the number of days in a week, as a single digit.",
        256,
    );
    let first = stream(model, &request);
    assert_eq!(first.text.trim(), "7");
    assert!(!first
        .thinking
        .as_deref()
        .unwrap_or_default()
        .trim()
        .is_empty());
    assert_eq!(stream(model, &request).text, first.text);
    model.clear_prefix_cache();
    let interrupted = greedy("Count to 100, putting each number on a separate line.", 32);
    let mut seen = 0;
    let cancelled = model.generate(&interrupted, &mut |event| {
        if matches!(event, StreamEvent::Token { .. }) {
            seen += 1;
            interrupted.cancel.cancel();
        }
    });
    assert!(matches!(cancelled, Err(core_llm::Error::Canceled)));
    assert_eq!(seen, 1);
    assert_eq!(stream(model, &request).text, first.text);
    let mut unbounded = greedy("Capacity test", nano::MAX_POSITION_EMBEDDINGS as u32);
    assert!(matches!(
        model.generate(&unbounded, &mut |_| panic!("unexpected allocation")),
        Err(core_llm::Error::InvalidRequest(_))
    ));
    unbounded.max_new_tokens = 2;
    stream(model, &unbounded);

    let goldens = parse(GOLDENS);
    let images = goldens["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "ordered")
        .unwrap();
    let (mut req, _, _) = nano::chat::goldens::request(images);
    req.sampling = Sampling::greedy();
    req.max_new_tokens = 256;
    req.reasoning_effort = Some(ReasoningEffort::Low);
    req.messages[0].content.push(core_llm::Content::text(
        "Name the two main colors of the two pictures in order. Answer with color names only.",
    ));
    let answer = stream(model, &req);
    let text = answer.text.to_lowercase();
    assert!(
        text.contains("blue") && text.contains("red") && text.find("blue") < text.find("red"),
        "unexpected image order: {text}"
    );

    let mut schema = greedy(
        "Return JSON with the key answer and the number of days in a week.",
        384,
    );
    schema.constraint = Some(core_llm::Constraint::JsonSchema(response_schema));
    assert_eq!(
        parse(stream(model, &schema).text.as_bytes()),
        json!({"answer":7})
    );

    for cities in [
        vec![("Paris", "6149")],
        vec![("Paris", "6149"), ("Lima", "8273")],
    ] {
        let locations = cities
            .iter()
            .map(|&(place, _)| place)
            .collect::<Vec<_>>()
            .join(" and ");
        let mut tools = greedy(&format!("Call lookup once per city for {locations}. Issue all calls now in a single parallel group, in the order listed. Do not guess the codes or say anything else."), 384);
        tools.capture_policy_trace = true;
        tools.tools.push(core_llm::ToolSpec::new(
            "lookup","Returns the current code for one city.",
            json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})
        ));
        let result = model
            .generate_with_strict_tool_completion(&tools, &mut |_| {})
            .unwrap();
        assert_eq!(
            result.tool_completion,
            core_llm::ToolCallCompletion::Complete
        );
        let output = result.output;
        let trace = output.policy_trace.as_ref().unwrap();
        let policy = trace
            .policy_identity
            .as_ref()
            .expect("observed native policy");
        assert_eq!(policy.base_model_revision, nano::REVISION);
        assert_eq!(
            policy.template,
            core_llm::TemplateIdentity::official_nemo_chonk_nano()
        );
        assert!(policy.adapter_digest.is_none());
        let sampled = &trace.sampled_token_ids;
        let parsed = nano::reply::parse(tokenizer, sampled, &tools.tools).unwrap();
        assert_eq!(parsed.tool_calls, output.tool_calls);
        assert_eq!(parsed.tool_calls.len(), cities.len());
        let calls: Vec<_> = parsed.call_ids.iter().map(String::as_str).collect();
        assert_eq!(calls.len(), cities.len());
        let mut assistant = Message::assistant(output.text).with_tool_calls(output.tool_calls);
        assistant.thinking = output.thinking;
        tools.messages.push(assistant);
        let mut results = Vec::new();
        for ((city, code), (id, call)) in cities
            .iter()
            .zip(calls.iter().zip(&parsed.tool_calls))
            .rev()
        {
            assert_eq!(call.name, "lookup");
            assert_eq!(call.arguments["city"], *city);
            results.push(*id);
            tools.messages.push(Message::text(
                core_llm::Role::Tool,
                format!("Current code for {city}: {code}"),
            ));
        }
        tools.messages.push(Message::user(
            "Give only the codes in the order I asked for them, digits only, one code per line.",
        ));
        let ordered =
            nano::chat::render_with_call_ids(tokenizer, &tools, &calls, &results).unwrap();
        // The serving request has no ID fields, so discharge each real
        // transport ID into declaration order before calling the provider.
        let first_result = tools.messages.len() - 1 - cities.len();
        tools.messages[first_result..first_result + cities.len()].reverse();
        let canonical = nano::chat::render(tokenizer, &tools).unwrap();
        assert_eq!(canonical, ordered);
        let output = stream(model, &tools);
        let expected: Vec<_> = cities.iter().map(|&(_, code)| code).collect();
        assert_eq!(output.text.split_whitespace().collect::<Vec<_>>(), expected);
    }
}

fn coordinator(model: &dyn TextLlm, tokenizer: &Tekken) -> Value {
    let mut long = greedy("", 64);
    let mut text = String::new();
    for i in 0..1024 {
        text.push_str(&format!(
            "Coordinator record {i}: team {} recorded {} items, batch status confirmed.\n",
            i % 19,
            i * 37 % 1021
        ));
    }
    text.push_str("List all batch identifiers in order and describe the coordinator's progress.");
    long.messages = vec![Message::user(text)];
    let rendered = nano::chat::render(tokenizer, &long).unwrap();
    assert!(rendered.ids.len() >= 16_384);
    model.clear_prefix_cache();
    let start = Instant::now();
    let result = stream(model, &long);
    let elapsed = start.elapsed().as_secs_f64();
    assert_eq!(result.usage.prompt_tokens as usize, rendered.ids.len());
    assert!(result.usage.generated_tokens >= 2);
    let times = result.timings.unwrap();
    assert!(!times.prefill.is_zero() && !times.decode.is_zero());
    json!({"prompt_tokens":result.usage.prompt_tokens,"generated_tokens":result.usage.generated_tokens,
        "reserved_tokens":long.max_new_tokens,"wall_ms":elapsed*1000.0,
        "prefill_ms":times.prefill.as_secs_f64()*1000.0,"decode_ms":times.decode.as_secs_f64()*1000.0})
}

pub(super) fn run<R: Native + 'static>(
    snapshot: &str,
    oracle: Capture,
    headroom: u64,
    build: impl FnOnce(nano::snapshot::Snapshot, &LoadSpec) -> core_llm::Result<R>,
    trace: impl FnMut(&R, &Prompt, &TextLlmRequest, &[usize], bool) -> Rows,
    restored: impl Fn(&R) -> usize,
    take_peak: impl Fn() -> u64,
) {
    let source = &oracle.source;
    let backend = match R::BACKEND {
        nano::memory::Backend::Mlx => "mlx",
        nano::memory::Backend::Cuda => "candle-cuda",
    };
    let directory = std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output");
    let output = Path::new(&directory);
    std::fs::create_dir_all(output).unwrap();
    assert_eq!(source.len(), 40);
    assert!(source
        .bytes()
        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    let schema = answer_schema();
    let mut spec = LoadSpec::dense(snapshot);
    spec.prefix_cache_bytes = Some(1024 * 1024 * 1024);
    let tokenizer = Tekken::from_file(&Path::new(snapshot).join("tekken.json")).unwrap();
    let mut metrics = json!({"backend":backend,"source_sha":source,"reference_sha256":oracle.digest,"inner_chunk_limit":R::CHUNK});
    let start = Instant::now();
    let mut snapshots = None;
    let mut load_peak = 0;
    let model = nano::native::load(
        &spec,
        crate::provider::PROVIDER_ID,
        headroom,
        |snapshot, spec| {
            let runtime = build(snapshot, spec)?;
            runtime.synchronize()?;
            metrics["load_ms"] = json!(start.elapsed().as_secs_f64() * 1000.0);
            let bytes = runtime.resident_bytes();
            assert_eq!(bytes, nano::memory::load_plan(R::BACKEND)?.resident_bytes);
            metrics["resident_bytes"] = json!(bytes);
            load_peak = take_peak();
            snapshots = Some(capture_all(
                &runtime, &oracle, &tokenizer, output, backend, source, trace,
            ));
            metrics["prefix"] = verify_session_restore(&runtime, &oracle, || restored(&runtime));
            Ok(runtime)
        },
    )
    .unwrap();
    let report = model.load_report().expect("settled model load");
    let budget = report.prefix_cache_bytes.expect("Nano prefix budget");
    assert!(budget <= spec.prefix_cache_bytes.unwrap());
    metrics["prefix_budget_bytes"] = json!(budget);
    exercise(&*model, &tokenizer, schema);
    model.synchronize_before_release().unwrap();
    let prior_peak = take_peak();
    println!("NEMOCHONK_SERVICE load_peak_bytes={load_peak} prior_service_peak_bytes={prior_peak}");
    let mut long = coordinator(&*model, &tokenizer);
    model.synchronize_before_release().unwrap();
    let long_peak = take_peak();
    metrics["load_peak_bytes"] = json!(load_peak);
    assert!(load_peak > 0 && prior_peak > 0 && long_peak > 0);
    metrics["prior_service_peak_bytes"] = json!(prior_peak);
    long["peak_bytes"] = json!(long_peak);
    metrics["long"] = long;
    metrics["peak_bytes"] = json!(load_peak.max(prior_peak).max(long_peak));
    // A numerical refusal must still allow independent cache, streaming,
    // tools, images and full-context measurements in this one supervised load.
    // Check every schedule against the same frozen rows before issuing a receipt.
    println!("NEMOCHONK_OBSERVATIONS {metrics}");
    let cases = oracle.reference["cases"].as_array().unwrap();
    for (mode, rows) in MODES
        .into_iter()
        .zip(snapshots.expect("native observations"))
    {
        assert_eq!(rows.len(), cases.len(), "incomplete {mode} schedule");
        for (case, sample) in cases.iter().zip(rows) {
            oracle.compare(case, &sample, mode);
        }
    }
    println!("NEMOCHONK_PROOF {metrics}");
    std::fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics).unwrap(),
    )
    .unwrap();
}
