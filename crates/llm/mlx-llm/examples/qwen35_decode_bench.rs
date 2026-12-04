//! Decode-path throughput & parity bench for a resident Qwen3.5-family (`qwen3_5`) snapshot on MLX.
//!
//! Loads the snapshot once and exercises single-request and concurrent batched (`B = 4`, `B = 8`)
//! text/JSON decoding via [`core_llm::TextLlm::generate_batch`].
//!
//! ```text
//! cargo run --release --example qwen35_decode_bench -- <snapshot_dir> [cases] [max_new_tokens]
//! ```
//!
//! `cases` is a `,`- or `+`-separated list from `greedy,t04,json,batch=4,batch=8,json_batch=4,\
//! json_batch=8,batch_t04=4,batch_auto=4,greedy_batch_parity` (default:
//! `greedy,batch=4,batch=8,json,json_batch=4,greedy_batch_parity`).

use std::time::Instant;

use core_llm::{
    Constraint, LoadSpec, Message, Sampling, Speculative, StreamEvent, TextLlm, TextLlmRequest,
    ThinkingMode,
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
    if let Err(err) = run_main() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run_main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let dir = args
        .next()
        .ok_or("usage: qwen35_decode_bench <snapshot_dir> [cases] [max_new_tokens]")?;
    let cases = args
        .next()
        .unwrap_or_else(|| "greedy,batch=4,batch=8,json,json_batch=4,greedy_batch_parity".into());
    let max_new: u32 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(256);

    let t = Instant::now();
    let model = mlx_llm::load_for_model(&LoadSpec {
        source: dir,
        ..Default::default()
    })?;
    eprintln!("LOAD {:.1}s", t.elapsed().as_secs_f64());

    // Untimed warm-up (shader compilation / Metal allocation warmup).
    run_single(&*model, "warmup", PROMPT, 0.0, None, None, 32);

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
                "t04_auto" => (0.4, None, Some(Speculative::Auto)),
                "json_auto" => (0.4, Some(Constraint::Json), Some(Speculative::Auto)),
                other => return Err(format!("unknown case {other}").into()),
            };
            run_single(&*model, case, PROMPT, temp, constraint, spec, max_new);
        }
    }
    Ok(())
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

fn run_single(
    model: &dyn TextLlm,
    label: &str,
    prompt: &str,
    temperature: f32,
    constraint: Option<Constraint>,
    speculative: Option<Speculative>,
    max_new: u32,
) {
    let req = build_request(
        prompt.to_owned(),
        temperature,
        constraint,
        speculative,
        max_new,
    );
    let started = Instant::now();
    let mut text = String::new();
    let out = model
        .generate(&req, &mut |ev| {
            if let StreamEvent::Token { text: t, .. } = ev {
                text.push_str(&t);
            }
        })
        .expect("generate");
    let wall = started.elapsed().as_secs_f64();
    let decode = out
        .timings
        .as_ref()
        .map_or(wall, |t| t.decode.as_secs_f64());
    let r = out.decode.as_ref();
    eprintln!(
        "DECODE case={label} gen={} wall_s={wall:.2} decode_s={decode:.2} tok_s={:.2} \
         path={:?} kv={:?} text_hash={:016x}",
        out.usage.generated_tokens,
        f64::from(out.usage.generated_tokens) / decode.max(1e-9),
        r.map(|r| r.path.as_str()),
        r.map(|r| r.kv_cache.as_str()),
        fnv1a64(&text),
    );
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
    let started = Instant::now();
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
