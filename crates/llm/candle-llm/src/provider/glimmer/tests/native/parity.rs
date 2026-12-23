//! Diagnostic branch of the ignored native DFlash2 proof. It never produces
//! a qualifying draft receipt or changes the ordinary greedy assertion.
use super::*;
use crate::glimmer_parity::{self, cache_json, Row, Step, Trace, MAX_NEW_TOKENS};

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
) -> (Value, Trace) {
    provider.clear_prefix_cache();
    let ((report, _), trace) =
        glimmer_parity::capture(!draft, focus, || generate(provider, req, draft));
    assert_eq!(report["prefix_hit_tokens"], 0);
    assert!((1..=MAX_NEW_TOKENS as u64).contains(&report["generated_tokens"].as_u64().unwrap()));
    (diagnostic_report(report), trace)
}

fn ids(report: &Value, name: &str) -> Vec<i32> {
    serde_json::from_value(report[name].clone()).unwrap()
}

pub(super) fn validate(proof: &NativeProof) -> &'static str {
    let selection = &proof.plan["nvfp4_draft_parity"];
    let case_name = match proof.request["mode"].as_str() {
        Some("mixed-bf16kv") => "image",
        Some("mixed-nvfp4kv") => "short",
        _ => panic!("unexpected NVFP4 draft diagnostic mode"),
    };
    assert_eq!(
        *selection,
        json!({"case":case_name,"depth":glimmer_parity::DEPTH,"max_new_tokens":MAX_NEW_TOKENS,"mode":proof.request["mode"]})
    );
    assert!(proof.adapter_path.is_none() && proof.draft_path.is_some());
    case_name
}

pub(super) fn run(proof: &NativeProof, provider: &LlamaProvider) -> Value {
    let case_name = validate(proof);
    let case = proof.reference.case(case_name).unwrap();
    let mut req = request(case);
    req.max_new_tokens = MAX_NEW_TOKENS as u32;
    // The two failed greedy proof cases use the exact same stock media and
    // greedy request. Bound only the continuation. Both original proof arms
    // began with an empty prefix cache.
    let expected = case
        .input_ids
        .iter()
        .map(|&id| id as i32)
        .collect::<Vec<_>>();
    let (baseline, mut ordinary_trace) = cold(provider, &req, false, None);
    let (selected, selected_trace) = cold(provider, &req, true, None);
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
    let mut first_difference = Value::Null;
    let mut control = Value::Null;
    let mut replay = Value::Null;
    if let Some(generated_index) = difference {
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
        let (report, mut matched) = cold(provider, &req, true, Some(step));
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
        let block = &selected_trace.steps[step];
        let vocab = g::VOCAB_SIZE;
        assert_eq!(matched.block_raw.len(), block.rows.len() * vocab);
        assert_eq!(matched.serial_raw.len(), block.rows.len() * vocab);
        let ordinary_rows = &ordinary_trace.steps[first - 1..generated_index];
        assert!(ordinary_rows.iter().all(|step| step.rows.len() == 1));
        let ordinary_rows = ordinary_rows
            .iter()
            .map(|step| &step.rows[0])
            .collect::<Vec<_>>();
        assert!(ordinary_rows
            .iter()
            .zip(&block.rows)
            .all(|(ordinary, selected)| ordinary.position == selected.position));
        assert_eq!(ordinary_rows.len(), row + 1);
        let ordinary_raw =
            &ordinary_trace.ordinary_raw[first * vocab..(generated_index + 1) * vocab];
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
        first_difference = json!({"generated_index":generated_index,"ordinary_id":baseline_ids[generated_index],"selected_id":selected_ids[generated_index],"step":step,"row":row});
        control = json!({"step":step,"snapshot_bytes":matched.snapshot_bytes,"mirror_bytes":matched.mirror_bytes,
            "cache_before":cache_json(&matched.cache_before),"clone_before":cache_json(&matched.clone_before),"clone_after_rollback":cache_json(&matched.clone_after_rollback),
            "block_cache":cache_json(&matched.block_cache),"serial_cache":cache_json(&matched.serial_cache),
            "block_rows":block.rows.iter().map(Row::json).collect::<Vec<_>>(),"serial_rows":matched.serial_rows.iter().map(Row::json).collect::<Vec<_>>(),"ordinary_rows":ordinary_rows.iter().map(|row| row.json()).collect::<Vec<_>>(),
            "block_file":block_file,"serial_file":serial_file,"ordinary_file":ordinary_file});
        replay = report;
    }
    // The complete ordinary raw buffer never leaves the child. Only the
    // rows sharing the divergent block's history were written above.
    ordinary_trace.ordinary_raw.clear();
    json!({"accepted":false,"case":case_name,"prompt_token_ids":expected,
        "baseline_token_ids":baseline_ids,"selected_token_ids":selected_ids,
        "baseline":baseline,"selected":selected,"replay":replay,
        "baseline_initial":ordinary_trace.initial.as_ref().unwrap().json(),"selected_initial":selected_trace.initial.as_ref().unwrap().json(),
        "baseline_steps":ordinary_trace.steps.iter().map(Step::json).collect::<Vec<_>>(),"steps":selected_trace.steps.iter().map(Step::json).collect::<Vec<_>>(),
        "first_difference":first_difference,"control":control})
}
