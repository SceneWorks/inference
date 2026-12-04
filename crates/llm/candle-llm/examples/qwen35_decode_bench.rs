//! Decode-path throughput bench for a resident Qwen3.5-family (`qwen3_5`) snapshot.
//!
//! Loads the snapshot once and decodes one text prompt per case: greedy, the describer's
//! temperature (0.4, top-p 0.9), the JSON constraint, and each of those with an MTP proposer.
//! Prints tokens/s, the sampler and speculative acceptance per case, plus the greedy token ids'
//! hash so a change that keeps the math can be checked for token identity.
//!
//! ```text
//! CANDLE_LLM_QWEN35_MODEL=<snapshot dir> \
//!   cargo run --release --features cuda --example qwen35_decode_bench -- [cases] [max_new_tokens]
//! ```
//!
//! `cases` is a `,`- or `+`-separated list from `greedy,t04,json,greedy_mtp,t04_mtp,json_mtp`
//! (default: all; also `greedy_json`, `greedy_json_mtp`, `t04_auto`, `json_auto`, `batch[=N]`,
//! `batch_t04[=N]`, `json_batch[=N]`, `batch_auto[=N]`, and `greedy_batch_parity[=N]`).
//!
//! `parity` (SW-6136) is the fused-vs-ops evidence run: for greedy decode with MTP off and with
//! MTP on it decodes `max_new_tokens` (default 256) twice, once with the fused-kernel switch off
//! (the op-chain reference, every fused primitive including the Gated DeltaNet kernels) and once
//! on, and exits non-zero unless the token ids, the MTP accept counts and the fused-primitive path
//! reports are as expected (`reference`/`disabled` off, `fused` on). It prints tokens/s both ways:
//!
//! ```text
//! CANDLE_LLM_QWEN35_MODEL=<snapshot dir> //!   cargo run --release --features cuda --example qwen35_decode_bench -- parity 256
//! ```

use core_llm::{
    Constraint, LoadSpec, Message, Sampling, Speculative, SpeculativeProposer, StreamEvent,
    TextLlm, TextLlmRequest, ThinkingMode,
};

const PROMPT: &str = "Describe, as a JSON object with the keys \"subject\", \"setting\", \
    \"lighting\", \"mood\" and \"details\", an old lighthouse on a rocky coast at dusk during a \
    storm. Each value is a long paragraph of at least eighty words.";

const STAGGERED_TOPICS: &[&str] = &[
    "an old stone lighthouse above crashing Atlantic waves at twilight",
    "a quiet cedar tearoom tucked beside a misty bamboo grove",
    "a brass astrolabe resting on a worn oak navigator's table beside nautical charts",
    "a freight train crossing a high steel trestle through falling autumn rain",
    "an astronomer adjusting a copper refractor inside a frosted glass dome before dawn",
    "a glassblower shaping molten amber by furnace light in a cobble alley",
    "a small wooden sailboat moored in a still pine-ringed cove at sunrise",
    "a watchmaker repairing a pocket escapement under a green-shaded desk lamp",
];

fn main() {
    let dir = std::env::var("CANDLE_LLM_QWEN35_MODEL").expect("set CANDLE_LLM_QWEN35_MODEL");
    let args: Vec<String> = std::env::args().collect();
    let cases = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "greedy,t04,json,greedy_mtp,t04_mtp,json_mtp".into());
    let max_new: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(400);
    let mtp_depth: u32 = std::env::var("BENCH_MTP_DEPTH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);

    let t = std::time::Instant::now();
    let model = candle_llm::load_for_model(&LoadSpec {
        source: dir.clone(),
        ..Default::default()
    })
    .expect("load");
    eprintln!("LOAD {:.1}s", t.elapsed().as_secs_f64());

    let mtp = Some(Speculative::proposer(SpeculativeProposer::Mtp, mtp_depth));
    if cases == "parity" {
        parity(&*model, mtp, max_new);
        return;
    }
    // Warm-up (graph capture, kernel JIT).
    run(&*model, "warmup", 0.0, None, None, 64);
    for case in cases.split([',', '+']) {
        if let Some(n) = parse_param_case(case, "batch") {
            run_batch(&*model, case, n, 0.0, None, None, max_new);
        } else if let Some(n) = parse_param_case(case, "batch_t04") {
            run_batch(&*model, case, n, 0.4, None, None, max_new);
        } else if let Some(n) = parse_param_case(case, "json_batch") {
            run_batch(&*model, case, n, 0.4, Some(Constraint::Json), None, max_new);
        } else if let Some(n) = parse_param_case(case, "batch_auto") {
            run_batch(
                &*model,
                case,
                n,
                0.4,
                Some(Constraint::Json),
                Some(Speculative::Auto),
                max_new,
            );
        } else if case == "greedy_batch_parity" || case.starts_with("greedy_batch_parity=") {
            let n = case
                .split_once('=')
                .and_then(|(_, s)| s.parse().ok())
                .unwrap_or(4);
            run_greedy_batch_parity(&*model, n, max_new.min(128));
        } else {
            let (temp, constraint, spec) = match case {
                "greedy" => (0.0, None, None),
                "t04" => (0.4, None, None),
                "json" => (0.4, Some(Constraint::Json), None),
                "greedy_json" => (0.0, Some(Constraint::Json), None),
                "greedy_mtp" => (0.0, None, mtp),
                "t04_mtp" => (0.4, None, mtp),
                "json_mtp" => (0.4, Some(Constraint::Json), mtp),
                "greedy_json_mtp" => (0.0, Some(Constraint::Json), mtp),
                "t04_auto" => (0.4, None, Some(Speculative::Auto)),
                "json_auto" => (0.4, Some(Constraint::Json), Some(Speculative::Auto)),
                other => panic!("unknown case {other}"),
            };
            run(&*model, case, temp, constraint, spec, max_new);
        }
    }
}

fn parse_param_case(case: &str, prefix: &str) -> Option<usize> {
    if case == prefix {
        return Some(4);
    }
    let suffix = case.strip_prefix(prefix)?.strip_prefix('=')?;
    suffix.parse::<usize>().ok().filter(|&n| n >= 1)
}

fn build_request(
    prompt: String,
    temperature: f32,
    constraint: Option<Constraint>,
    speculative: Option<Speculative>,
    max_new: u32,
) -> TextLlmRequest {
    TextLlmRequest {
        messages: vec![Message::user(prompt)],
        sampling: Sampling {
            temperature,
            top_p: if temperature > 0.0 { 0.9 } else { 1.0 },
            ..Sampling::default()
        },
        max_new_tokens: max_new,
        constraint,
        seed: Some(7),
        thinking: ThinkingMode::Disabled,
        speculative,
        ..Default::default()
    }
}

fn staggered_prompt(idx: usize) -> String {
    let topic = STAGGERED_TOPICS[idx % STAGGERED_TOPICS.len()];
    // Vary filler lengths intentionally so slots carry ragged prompt lengths.
    let extra = " Include sensory detail.".repeat((idx * 3) % 7);
    format!(
        "Describe, as a JSON object with keys \"subject\", \"setting\", \"lighting\", \"mood\", \
         and \"details\", {topic}.{extra}"
    )
}

fn fnv1a64(text: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    h
}

fn run_batch(
    model: &dyn TextLlm,
    label: &str,
    slots: usize,
    temperature: f32,
    constraint: Option<Constraint>,
    speculative: Option<Speculative>,
    max_new: u32,
) {
    let requests: Vec<TextLlmRequest> = (0..slots)
        .map(|i| {
            build_request(
                staggered_prompt(i),
                temperature,
                constraint.clone(),
                speculative,
                max_new,
            )
        })
        .collect();
    let started = std::time::Instant::now();
    let outputs = model.generate_batch(&requests, &mut |_, _| {});
    let wall = started.elapsed().as_secs_f64();
    let mut total_gen = 0u64;
    let mut paths = Vec::with_capacity(slots);
    let mut hashes = Vec::with_capacity(slots);
    for (i, res) in outputs.into_iter().enumerate() {
        let out = res.unwrap_or_else(|e| panic!("{label} slot {i}: {e}"));
        total_gen += u64::from(out.usage.generated_tokens);
        paths.push(
            out.decode
                .as_ref()
                .map_or_else(|| "none".into(), |d| d.path.clone()),
        );
        hashes.push(format!("{:016x}", fnv1a64(&out.text)));
    }
    eprintln!(
        "BATCH case={label} slots={slots} gen={total_gen} wall_s={wall:.2} agg_tok_s={:.2} \
         per_slot_tok_s={:.2} paths={paths:?} hashes={hashes:?}",
        total_gen as f64 / wall.max(1e-9),
        (total_gen as f64 / wall.max(1e-9)) / slots.max(1) as f64,
    );
}

fn run_greedy_batch_parity(model: &dyn TextLlm, slots: usize, max_new: u32) {
    let requests: Vec<TextLlmRequest> = (0..slots)
        .map(|i| build_request(staggered_prompt(i), 0.0, None, None, max_new))
        .collect();
    let singles: Vec<_> = requests
        .iter()
        .map(|req| {
            let mut ids = Vec::new();
            let out = model
                .generate(req, &mut |ev| {
                    if let StreamEvent::Token { id, .. } = ev {
                        ids.push(id);
                    }
                })
                .expect("single greedy");
            (ids, out)
        })
        .collect();
    let mut batch_ids = vec![Vec::new(); slots];
    let batched = model.generate_batch(&requests, &mut |slot, ev| {
        if let StreamEvent::Token { id, .. } = ev {
            batch_ids[slot].push(id);
        }
    });
    let mut matched = 0usize;
    for (i, ((single_ids, single_out), batch_res)) in singles.iter().zip(batched).enumerate() {
        let batch_out = batch_res.expect("batch greedy");
        let eq = *single_ids == batch_ids[i] && single_out.text == batch_out.text;
        if eq {
            matched += 1;
        } else {
            let first_diff = single_ids
                .iter()
                .zip(&batch_ids[i])
                .position(|(a, b)| a != b);
            eprintln!(
                "BATCH_PARITY slot={i} DIFF first_token={first_diff:?} single_len={} \
                 batch_len={} path={:?}",
                single_ids.len(),
                batch_ids[i].len(),
                batch_out.decode.as_ref().map(|d| d.path.as_str()),
            );
        }
    }
    eprintln!("BATCH_PARITY slots={slots} exact_matches={matched}/{slots}");
    assert_eq!(
        matched, slots,
        "greedy batch output diverged from single-request decode"
    );
}

fn run(
    model: &dyn core_llm::TextLlm,
    label: &str,
    temperature: f32,
    constraint: Option<Constraint>,
    speculative: Option<Speculative>,
    max_new: u32,
) {
    let request = TextLlmRequest {
        messages: vec![Message::user(PROMPT.to_owned())],
        sampling: Sampling {
            temperature,
            top_p: if temperature > 0.0 { 0.9 } else { 1.0 },
            ..Sampling::default()
        },
        max_new_tokens: max_new,
        constraint,
        seed: Some(7),
        thinking: ThinkingMode::Disabled,
        speculative,
        ..Default::default()
    };
    let mut text = String::new();
    let out = model
        .generate(&request, &mut |ev| {
            if let StreamEvent::Token { text: t, .. } = ev {
                text.push_str(&t);
            }
        })
        .expect("generate");
    let decode = out
        .timings
        .as_ref()
        .map(|t| t.decode.as_secs_f64())
        .unwrap_or(0.0);
    let prefill = out
        .timings
        .as_ref()
        .map(|t| t.prefill.as_secs_f64())
        .unwrap_or(0.0);
    let r = out.decode.as_ref();
    // FNV-1a of the decoded text: equal hashes = identical token stream (for parity checks).
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    eprintln!(
        "DECODE case={label} gen={} prefill_s={prefill:.3} decode_s={decode:.2} tok_s={:.2} \
         sampler={:?} graphs={:?}/{:?} proposer={:?} proposed={:?} accepted={:?} fwd={:?} \
         verify={:?} demoted={:?} text_hash={h:016x}",
        out.usage.generated_tokens,
        f64::from(out.usage.generated_tokens) / decode.max(1e-9),
        r.map(|r| r.sampler.clone()),
        r.map(|r| r.cuda_graphs.replayed),
        r.map(|r| r.cuda_graphs.eager),
        r.map(|r| r.proposer),
        r.map(|r| r.proposed_tokens),
        r.map(|r| r.accepted_tokens),
        r.map(|r| r.target_forwards),
        r.map(|r| r.verify_steps),
        r.and_then(|r| r.speculative_demoted_at),
    );
    if std::env::var("BENCH_PRINT").is_ok() {
        eprintln!("TEXT[{label}] {text}");
    }
}

/// One greedy decode of the bench prompt: the generated token ids and the full output.
fn greedy_ids(
    model: &dyn core_llm::TextLlm,
    speculative: Option<Speculative>,
    max_new: u32,
) -> (Vec<u32>, core_llm::TextLlmOutput) {
    let request = TextLlmRequest {
        messages: vec![Message::user(PROMPT.to_owned())],
        sampling: Sampling {
            temperature: 0.0,
            top_p: 1.0,
            ..Sampling::default()
        },
        max_new_tokens: max_new,
        seed: Some(7),
        thinking: ThinkingMode::Disabled,
        speculative,
        ..Default::default()
    };
    let mut ids = Vec::new();
    let out = model
        .generate(&request, &mut |ev| {
            if let StreamEvent::Token { id, .. } = ev {
                ids.push(id);
            }
        })
        .expect("generate");
    (ids, out)
}

/// The fused-vs-ops token-identity run (see the module docs): MTP off then on, switch off then on.
fn parity(model: &dyn core_llm::TextLlm, mtp: Option<Speculative>, max_new: u32) {
    use candle_llm::primitives::set_fused_kernels;
    for (label, speculative) in [("mtp_off", None), ("mtp_on", mtp)] {
        let mut runs = Vec::new();
        for enabled in [false, true] {
            set_fused_kernels(Some(enabled));
            greedy_ids(model, speculative, 32); // untimed warm-up
            let (ids, out) = greedy_ids(model, speculative, max_new);
            let decode = out.timings.as_ref().map_or(0.0, |t| t.decode.as_secs_f64());
            let report = out.decode.as_ref().map(|r| r.fused_primitives.clone());
            eprintln!(
                "PARITY {label} fused={enabled} tokens={} decode_s={decode:.3} tok_s={:.2}                  fused_primitives={report:?} mtp={:?}",
                ids.len(),
                ids.len() as f64 / decode.max(1e-9),
                out.mtp,
            );
            runs.push((ids, report, out.mtp));
        }
        set_fused_kernels(None);
        let (off, on) = (&runs[0], &runs[1]);
        let diverged = off.0.iter().zip(&on.0).position(|(a, b)| a != b);
        assert_eq!(
            diverged, None,
            "{label}: fused diverged at token {diverged:?}"
        );
        assert_eq!(off.0, on.0, "{label}: token ids differ");
        assert_eq!(off.0.len(), max_new as usize, "{label}: stopped early");
        assert_eq!(off.2, on.2, "{label}: MTP accepted different drafts");
        let (off_path, on_path) = (off.1.as_ref().unwrap(), on.1.as_ref().unwrap());
        assert_eq!(
            (off_path.path.as_str(), off_path.reason.as_deref()),
            ("reference", Some("disabled")),
            "{label}"
        );
        assert_eq!(
            on_path.path, "fused",
            "{label}: a fused-on decode fell back"
        );
        eprintln!("PARITY {label} token-identical over {max_new} tokens");
    }
}
