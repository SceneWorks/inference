//! Diagnostic branch of the ignored native DFlash2 proof. It never produces
//! a qualifying draft receipt or changes the ordinary greedy assertion.
use super::*;
use crate::glimmer_parity::{self, cache_json, Row, Step, Trace, NVFP4_TOKENS, W8A16_TOKENS};

fn diagnostic_report(mut report: Value) -> Value {
    let object = report.as_object_mut().unwrap();
    object.remove("text");
    object.remove("tool_calls");
    report
}

fn cold(
    provider: &LlamaProvider,
    req: &TextLlmRequest,
    draft: bool,
    focus: Option<usize>,
    components: bool,
) -> (Value, Trace) {
    provider.clear_prefix_cache();
    let ((report, _), trace) = glimmer_parity::capture(
        !draft,
        focus,
        components,
        req.max_new_tokens as usize,
        || generate(provider, req, draft),
    );
    assert_eq!(report["prefix_hit_tokens"], 0);
    assert!(
        (1..=u64::from(req.max_new_tokens)).contains(&report["generated_tokens"].as_u64().unwrap())
    );
    (diagnostic_report(report), trace)
}

fn ids(report: &Value, name: &str) -> Vec<i32> {
    serde_json::from_value(report[name].clone()).unwrap()
}

pub(super) fn validate(proof: &NativeProof) -> (&'static str, usize) {
    let components = proof.plan.get("nvfp4_draft_components").is_some();
    let nvfp4 = proof.plan.get("nvfp4_draft_parity").is_some();
    let w8a16 = proof.plan.get("w8a16_draft_parity").is_some();
    assert_eq!(
        [components, nvfp4, w8a16]
            .into_iter()
            .filter(|&set| set)
            .count(),
        1
    );
    let adapted = proof.request["policy"] == "glimmer-draft-native-w8a16-adapted-parity-gpu0-v1";
    assert!(proof.draft_path.is_some());
    assert_eq!(proof.adapter_path.is_some(), adapted);
    assert!(!adapted || w8a16);
    let (case_name, budget) = if w8a16 {
        assert_eq!(proof.request["build"], "candle_q8");
        assert_eq!(proof.request["mode"], "w8a16-bf16kv");
        assert_eq!(proof.request["draft_tier"], "bf16");
        if adapted {
            assert_eq!(proof.request["adapter_origin"], "bf16");
            assert_eq!(
                proof.request["adapter_digest"],
                "sha256:502883fbd922181f4c334a5e6fbb4c9993eea576f7ef16d3768ba0a36479ff57"
            );
            ("image", glimmer_parity::ADAPTED_W8A16_TOKENS)
        } else {
            assert_eq!(
                proof.request["policy"],
                "glimmer-draft-native-w8a16-parity-gpu1-v1"
            );
            ("image", W8A16_TOKENS)
        }
    } else {
        assert_eq!(proof.request["build"], "nvfp4");
        assert_eq!(proof.request["draft_tier"], "nvfp4");
        match proof.request["mode"].as_str() {
            Some("mixed-bf16kv") => ("image", NVFP4_TOKENS),
            Some("mixed-nvfp4kv") => ("short", NVFP4_TOKENS),
            _ => panic!("unexpected NVFP4 draft diagnostic mode"),
        }
    };
    let expected = json!({"case":case_name,"depth":glimmer_parity::DEPTH,"max_new_tokens":budget,"mode":proof.request["mode"]});
    if components {
        let mut expected = expected;
        expected["focus_step"] = json!(0);
        expected["layers"] = json!([0, 1]);
        assert_eq!(proof.plan["nvfp4_draft_components"], expected);
    } else if w8a16 {
        assert_eq!(proof.plan["w8a16_draft_parity"], expected);
    } else {
        assert_eq!(proof.plan["nvfp4_draft_parity"], expected);
    }
    (case_name, budget)
}

pub(super) fn run(proof: &NativeProof, provider: &LlamaProvider) -> Value {
    let (case_name, budget) = validate(proof);
    let components = proof.plan.get("nvfp4_draft_components").is_some();
    let case = proof.reference.case(case_name).unwrap();
    let mut req = request(case);
    req.max_new_tokens = budget as u32;
    // The failed greedy proof cases use the exact same stock media and
    // greedy request. Bound only the continuation. Both original proof arms
    // began with an empty prefix cache.
    let expected = case
        .input_ids
        .iter()
        .map(|&id| id as i32)
        .collect::<Vec<_>>();
    let (baseline, mut ordinary_trace) = cold(provider, &req, false, None, false);
    let (selected, selected_trace) = cold(provider, &req, true, None, false);
    assert_eq!(ids(&baseline, "prompt_token_ids"), expected);
    assert_eq!(ids(&selected, "prompt_token_ids"), expected);
    let baseline_ids = ids(&baseline, "token_ids");
    let selected_ids = ids(&selected, "token_ids");
    assert_eq!(
        baseline_ids.len() as u64,
        baseline["generated_tokens"].as_u64().unwrap()
    );
    assert_eq!(
        selected_ids.len() as u64,
        selected["generated_tokens"].as_u64().unwrap()
    );
    let difference = baseline_ids
        .iter()
        .zip(&selected_ids)
        .position(|(a, b)| a != b);
    if difference.is_none() {
        assert_eq!(
            baseline_ids, selected_ids,
            "length-only divergence requires a terminal-step diagnostic"
        );
    }
    let mismatch = difference.map(|generated_index| {
        assert!(
            generated_index > 0,
            "unexpected first-prefill-token mismatch"
        );
        let (step, actual) = selected_trace
            .steps
            .iter()
            .enumerate()
            .find(|(_, actual)| {
                let first = actual.history.len();
                (first..first + actual.committed_ids.len()).contains(&generated_index)
            })
            .expect("the selected actual step emitted the divergent token");
        let first = actual.history.len();
        let row = generated_index - first;
        assert_eq!(actual.committed_ids[row], selected_ids[generated_index]);
        assert_eq!(&actual.history[..], &baseline_ids[..first]);
        assert_eq!(
            &selected_ids[first..generated_index],
            &baseline_ids[first..generated_index]
        );
        (step, row, generated_index)
    });
    let first_difference = mismatch.map_or(Value::Null, |(step, row, generated_index)| {
        json!({"generated_index":generated_index,"ordinary_id":baseline_ids[generated_index],"selected_id":selected_ids[generated_index],"step":step,"row":row})
    });
    let focus = if components {
        // The authenticated preceding parity evidence found a differing
        // arithmetic layer before the first differing emitted token.
        drop(std::mem::take(&mut ordinary_trace.ordinary_raw));
        Some(0)
    } else {
        mismatch.map(|(step, _, _)| step)
    };
    let mut control = Value::Null;
    let mut replay = Value::Null;
    if let Some(step) = focus {
        let block = &selected_trace.steps[step];
        let first = block.history.len();
        assert!(first > 0);
        let end = if components {
            // Compare only predictor rows whose real ordinary history is
            // still identical, including the first differing decision.
            let emitted_end = first + block.committed_ids.len();
            emitted_end
                .min(difference.map_or(baseline_ids.len(), |index| index + 1))
                .min(baseline_ids.len())
                .min(selected_ids.len())
        } else {
            mismatch.unwrap().2 + 1
        };
        assert!(first < end);
        assert_eq!(&block.history[..], &baseline_ids[..first]);
        assert_eq!(baseline_ids[first..end - 1], selected_ids[first..end - 1]);
        let (report, mut matched) = cold(provider, &req, true, Some(step), components);
        assert_eq!(ids(&report, "token_ids"), selected_ids);
        assert_eq!(ids(&report, "prompt_token_ids"), expected);
        assert_eq!(
            matched.initial, selected_trace.initial,
            "matched cold prefill drift"
        );
        assert_eq!(
            matched.steps, selected_trace.steps,
            "matched cold block/rollback drift"
        );
        let matched = matched.control.take().unwrap();
        assert_eq!(matched.step, step);
        let ordinary_rows = &ordinary_trace.steps[first - 1..end - 1];
        assert!(ordinary_rows.iter().all(|step| step.rows.len() == 1));
        let ordinary_rows = ordinary_rows
            .iter()
            .map(|step| &step.rows[0])
            .collect::<Vec<_>>();
        assert!(ordinary_rows
            .iter()
            .zip(&block.rows)
            .all(|(ordinary, selected)| ordinary.position == selected.position));
        assert_eq!(ordinary_rows.len(), end - first);
        control = json!({"step":step,"snapshot_bytes":matched.snapshot_bytes,"mirror_bytes":matched.mirror_bytes,
            "cache_before":cache_json(&matched.cache_before),"clone_before":cache_json(&matched.clone_before),"clone_after_rollback":cache_json(&matched.clone_after_rollback),
            "block_cache":cache_json(&matched.block_cache),"serial_cache":cache_json(&matched.serial_cache),
            "block_rows":block.rows.iter().map(Row::json).collect::<Vec<_>>(),"serial_rows":matched.serial_rows.iter().map(Row::json).collect::<Vec<_>>(),"ordinary_rows":ordinary_rows.iter().map(|row| row.json()).collect::<Vec<_>>()});
        if components {
            assert!(matched.block_raw.is_empty() && matched.serial_raw.is_empty());
            let observation = matched
                .observation
                .expect("bounded first two layers observed");
            control["components"] = json!(observation.components);
            control["same_input_attention"] = json!(observation.same_input_attention);
            control["component_capture_bytes"] = json!(observation.component_capture_bytes);
        } else {
            assert!(matched.observation.is_none());
            let vocab = g::VOCAB_SIZE;
            assert_eq!(matched.block_raw.len(), block.rows.len() * vocab);
            assert_eq!(matched.serial_raw.len(), block.rows.len() * vocab);
            let ordinary_raw = &ordinary_trace.ordinary_raw[first * vocab..end * vocab];
            let block_file = "parity.block.f32le";
            let serial_file = "parity.serial.f32le";
            let ordinary_file = "parity.ordinary.f32le";
            proof
                .write_f32(block_file, [block.rows.len(), vocab], &matched.block_raw)
                .unwrap();
            proof
                .write_f32(serial_file, [block.rows.len(), vocab], &matched.serial_raw)
                .unwrap();
            proof
                .write_f32(ordinary_file, [ordinary_rows.len(), vocab], ordinary_raw)
                .unwrap();
            control["block_file"] = json!(block_file);
            control["serial_file"] = json!(serial_file);
            control["ordinary_file"] = json!(ordinary_file);
        }
        replay = report;
    }
    // Only the original parity diagnostic writes its matched predictor
    // matrices. The component branch retains digests and scalars only.
    drop(std::mem::take(&mut ordinary_trace.ordinary_raw));
    json!({"accepted":false,"case":case_name,"prompt_token_ids":expected,
        "baseline_token_ids":baseline_ids,"selected_token_ids":selected_ids,
        "baseline":baseline,"selected":selected,"replay":replay,
        "baseline_initial":ordinary_trace.initial.as_ref().unwrap().json(),"selected_initial":selected_trace.initial.as_ref().unwrap().json(),
        "baseline_steps":ordinary_trace.steps.iter().map(Step::json).collect::<Vec<_>>(),"steps":selected_trace.steps.iter().map(Step::json).collect::<Vec<_>>(),
        "first_difference":first_difference,"control":control})
}
