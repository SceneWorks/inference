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
    bytes: Vec<u8>,
    digest: String,
}

impl Capture {
    pub(super) fn read(root: &Path, pin: &str, receipt: &str) -> Self {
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

fn measure(reference: &[f32], actual: &[f32], rule: &Value, key: &str) -> Value {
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
    assert!(
        relative <= rule["max_relative_l2"].as_f64().unwrap()
            && cosine >= rule["min_cosine"].as_f64().unwrap()
            && max_abs <= rule["max_abs"].as_f64().unwrap_or(f64::MAX),
        "{key}: relative_l2={relative}, cosine={cosine}, max_abs={max_abs}"
    );
    json!({"relative_l2":relative,"cosine":cosine,"max_abs":max_abs})
}

fn compare_all<R: Native>(
    runtime: &R,
    oracle: &Capture,
    tokenizer: &Tekken,
    output: &Path,
    backend: &str,
    source: &str,
    mut trace: impl FnMut(&R, &Prompt, &TextLlmRequest, &[usize], bool) -> Rows,
) {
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
    for mode in ["prefill", "incremental", "chunked", "restored"] {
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
            oracle.compare(case, &native, mode);
            let mut entry = json!({"name":name,"ids":prompt.ids,"greedy_id":argmax(&native["logits"]),"rows":{}});
            for (field, count) in FIELDS {
                entry["rows"][field] = json!({"offset_bytes":binary.len(),"elements":count});
                for value in &native[field] {
                    binary.extend_from_slice(&value.to_le_bytes());
                }
            }
            records.push(entry);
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
    }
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

fn exercise(model: &dyn TextLlm, tokenizer: &Tekken) -> Value {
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
    schema.constraint = Some(core_llm::Constraint::JsonSchema(
        core_llm::JsonSchema::compile(&json!({"type":"object","properties":{"answer":{"type":"integer","enum":[7]}},"required":["answer"],"additionalProperties":false})).unwrap()
    ));
    assert_eq!(
        parse(stream(model, &schema).text.as_bytes()),
        json!({"answer":7})
    );

    // Construct a real continuation from only the calls produced by the native model.
    let mut tools = greedy(
        "Call lookup for Paris only. Do not guess the code or say anything else.",
        384,
    );
    tools.tools.push(core_llm::ToolSpec::new(
        "lookup","Returns the current code for a city.",
        json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})
    ));
    let reply = model
        .generate_with_strict_tool_completion(&tools, &mut |_| {})
        .unwrap();
    assert_eq!(
        reply.tool_completion,
        core_llm::ToolCallCompletion::Complete
    );
    let output = reply.output;
    assert_eq!(output.tool_calls.len(), 1);
    let call = &output.tool_calls[0];
    assert_eq!(call.name, "lookup");
    assert_eq!(call.arguments["city"], "Paris");
    let mut assistant = Message::assistant(output.text).with_tool_calls(output.tool_calls);
    assistant.thinking = output.thinking;
    tools.messages.extend([
        assistant,
        Message::text(core_llm::Role::Tool, "Current code: 6149"),
        Message::user("What was the code? Give only its four digits."),
    ]);
    let answer = stream(model, &tools);
    assert_eq!(answer.text.trim(), "6149");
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
    backend: &str,
    snapshot: &str,
    oracle: Capture,
    source: String,
    headroom: u64,
    build: impl FnOnce(nano::snapshot::Snapshot, &LoadSpec) -> core_llm::Result<R>,
    trace: impl FnMut(&R, &Prompt, &TextLlmRequest, &[usize], bool) -> Rows,
    peak: impl Fn() -> Option<u64>,
) {
    let directory = std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output");
    let output = Path::new(&directory);
    std::fs::create_dir_all(output).unwrap();
    assert_eq!(source.len(), 40);
    assert!(source
        .bytes()
        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    let mut spec = LoadSpec::dense(snapshot);
    spec.prefix_cache_bytes = Some(1024 * 1024 * 1024);
    let tokenizer = Tekken::from_file(&Path::new(snapshot).join("tekken.json")).unwrap();
    let mut metrics = json!({"backend":backend,"source_sha":source,"reference_sha256":oracle.digest,"inner_chunk_limit":R::CHUNK});
    let start = Instant::now();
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
            metrics["load_peak_bytes"] = json!(peak());
            compare_all(
                &runtime, &oracle, &tokenizer, output, backend, &source, trace,
            );
            Ok(runtime)
        },
    )
    .unwrap();
    metrics["long"] = exercise(&*model, &tokenizer);
    model.synchronize_before_release().unwrap();
    metrics["peak_bytes"] = json!(peak());
    println!("NEMOCHONK_PROOF {metrics}");
    std::fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics).unwrap(),
    )
    .unwrap();
}
