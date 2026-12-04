//! The speculative-decoding benchmark (epic sc-24432 acceptance test 3 / E6) on Candle: the
//! `#[ignore]`d real-weight entry point the terminal campaign drives, the weights-free run of the
//! same harness on the shared fixture, and the pre-epic baseline driver compiled against this tree.
//!
//! The entry point is [`core_llm_testkit::run_speculative_bench_from_env`] over a `candle-llama`
//! provider; its doc lists every `SPECULATIVE_BENCH_*` knob, and [`core_llm_testkit::BenchRow`]
//! documents the JSON schema the MLX entry point (`mlx-llm`'s `speculative_bench` module) writes
//! too. The pre-epic revision predates the harness, so its rows come from
//! `core-llm-testkit/baseline/speculative_bench_baseline.rs` (its header has the copy-and-run
//! steps); it is compiled here as `baseline`, and the tests below hold it to the harness's prompt
//! set, budgets and schema. Campaign evidence comes from
//! `scripts/release/speculative_bench_campaign.py` (the CUDA lane of `real-weights.yml`), which
//! stamps the commit at compile time (`SPECULATIVE_BENCH_BUILD_GIT_SHA`); a hand run like the one
//! below records no stamp, which the campaign's checks refuse.
//!
//! ```text
//! SPECULATIVE_BENCH_SNAPSHOT=/path/to/snapshot SPECULATIVE_BENCH_OUTPUT=/tmp/bench.json \
//!   cargo test --release --features cuda -p candle-llm --test speculative_bench -- \
//!   speculative_bench_writes_the_baseline_document --ignored --nocapture
//! ```

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

use core_llm::{LoadSpec, TextLlm};

#[path = "../../../contracts/core-llm/core-llm-testkit/baseline/speculative_bench_baseline.rs"]
mod baseline;

fn load(spec: &LoadSpec) -> Result<Box<dyn TextLlm>, String> {
    candle_llm::LlamaProvider::load(spec)
        .map(|p| Box::new(p) as Box<dyn TextLlm>)
        .map_err(|e| e.to_string())
}

/// The effective state of every Candle runtime switch (`core_llm_testkit::BenchSwitches`): the
/// ones the pre-epic revision already had — read by the baseline driver's own reader, so the two
/// documents read them the same way — and device positions for the device this build selects.
fn switches() -> Vec<(&'static str, serde_json::Value)> {
    use candle_llm::primitives::device_positions;
    let mut switches = baseline::backend_switches();
    switches.push((
        device_positions::DEVICE_POSITIONS_ENV,
        serde_json::json!(device_positions::device_positions_default_for_selected_device()),
    ));
    switches
}

/// The device's bytes in use (`cuMemGetInfo` total minus free) on the CUDA card this process sees
/// (SW-7200): device-wide, so it includes the weights; the bench reads it at every streamed token.
/// `None` off CUDA.
#[cfg(feature = "cuda")]
fn cuda_used_bytes() -> Option<u64> {
    static CONTEXT: std::sync::OnceLock<
        Option<std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>>,
    > = std::sync::OnceLock::new();
    let context = CONTEXT
        .get_or_init(|| {
            let device = candle_core::Device::new_cuda(0).ok()?;
            Some(
                device
                    .as_cuda_device()
                    .ok()?
                    .cuda_stream()
                    .context()
                    .clone(),
            )
        })
        .as_ref()?;
    let (free, total) = context.mem_get_info().ok()?;
    Some((total - free) as u64)
}

#[test]
#[ignore = "needs a snapshot via SPECULATIVE_BENCH_SNAPSHOT and an output path via SPECULATIVE_BENCH_OUTPUT"]
fn speculative_bench_writes_the_baseline_document() {
    #[cfg(feature = "cuda")]
    let memory = Some(core_llm_testkit::BenchMemory {
        source: "cuda_device_used",
        used: &cuda_used_bytes,
        peak: None,
    });
    #[cfg(not(feature = "cuda"))]
    let memory = None;
    let (output, doc) = core_llm_testkit::run_speculative_bench_from_env(
        "candle",
        &load,
        &switches,
        memory.as_ref(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    println!("wrote {} ({} rows)", output.display(), doc.rows.len());

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED speculative_bench_writes_the_baseline_document");
}

/// The harness end to end on the shared fixture: every schema field over two repeats with the
/// prefix cache off by default, and a warm-up that never lends the measured prompt to its row.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn the_bench_runs_on_the_fixture_with_isolated_warmups() {
    let root = tempfile::tempdir().unwrap();
    core_llm_testkit::check_speculative_bench_on_fixture(
        root.path(),
        "candle-cpu",
        &load,
        &switches,
    )
    .unwrap_or_else(|e| panic!("{e}"));

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED the_bench_runs_on_the_fixture_with_isolated_warmups"
    );
}

/// The entry point records every Candle switch — the CUDA stream only in a `cuda` build, where it
/// exists — and leaves the MLX ones to MLX.
#[test]
fn the_entry_reads_every_candle_switch() {
    let mut names: Vec<_> = switches().into_iter().map(|(name, _)| name).collect();
    names.sort_unstable();
    let mut want = vec![
        "CANDLE_LLM_CUDA_GRAPHS",
        "CANDLE_LLM_DEVICE_POSITIONS",
        "CANDLE_LLM_FUSED_KERNELS",
        "CANDLE_LLM_NVFP4_GEMV",
    ];
    if cfg!(feature = "cuda") {
        want.push("CANDLE_LLM_CUDA_STREAM");
        want.sort_unstable();
    }
    assert_eq!(names, want);
}

/// The baseline driver copies the harness's prompt set and budgets verbatim.
#[test]
fn the_baseline_driver_runs_the_harness_prompt_set_and_budgets() {
    let harness: Vec<_> = core_llm_testkit::speculative_prompt_set()
        .into_iter()
        .map(|p| {
            (
                p.id,
                p.class.label().to_string(),
                p.messages[0].text_content(),
            )
        })
        .collect();
    let copied: Vec<_> = baseline::PROMPTS
        .iter()
        .map(|(id, class, text)| (id.to_string(), class.to_string(), text.to_string()))
        .collect();
    assert_eq!(copied, harness);
    assert_eq!(baseline::BENCH_SCHEMA, core_llm_testkit::BENCH_SCHEMA);
    assert_eq!(
        baseline::DEFAULT_NEW_TOKENS,
        core_llm_testkit::BENCH_DEFAULT_NEW_TOKENS
    );
    assert_eq!(
        baseline::DEFAULT_REPEATS,
        core_llm_testkit::BENCH_DEFAULT_REPEATS
    );
    assert_eq!(baseline::BENCH_SWITCHES, core_llm_testkit::BENCH_SWITCHES);
    assert_eq!(baseline::BENCH_ENV, core_llm_testkit::BENCH_ENV);
    assert_eq!(baseline::GIT_SHA_ENV, core_llm_testkit::BENCH_GIT_SHA_ENV);
    assert_eq!(
        baseline::ALLOW_SHA_OVERRIDE_ENV,
        core_llm_testkit::BENCH_ALLOW_SHA_OVERRIDE_ENV
    );
    assert_eq!(
        baseline::BUILD_GIT_SHA_ENV,
        core_llm_testkit::BENCH_BUILD_GIT_SHA_ENV
    );
    assert_eq!(
        baseline::BUILD_GIT_DIRTY_ENV,
        core_llm_testkit::BENCH_BUILD_GIT_DIRTY_ENV
    );
    assert_eq!(
        baseline::build_stamp(),
        core_llm_testkit::bench_build_stamp()
    );
    assert_eq!(
        baseline::MAX_GIT_CHANGES,
        core_llm_testkit::BenchProvenance::MAX_CHANGES
    );
}

/// The baseline driver reads `SPECULATIVE_BENCH_THINKING` exactly as the harness does: the same
/// spellings set the same request controls, and the same values are refused. Only the harness knows
/// `high`: the revision the baseline measures has no such effort.
#[test]
fn the_baseline_driver_parses_the_harness_thinking_settings() {
    use core_llm::TextLlmCapabilities;
    use core_llm_testkit::BenchThinking;
    let caps = TextLlmCapabilities {
        supports_thinking: true,
        ..Default::default()
    };
    for spelling in ["default", "off", "on", "xhigh", "medium", "low"] {
        let harness = BenchThinking::parse(spelling).unwrap();
        let copied = baseline::parse_thinking(spelling).unwrap();
        assert_eq!(
            (copied.label, copied.mode, copied.effort),
            (harness.label(), harness.mode(), harness.reasoning_effort()),
            "{spelling}"
        );
        assert_eq!(
            baseline::thinking_json(&copied, &caps),
            harness.to_json(&caps)
        );
    }
    assert_eq!(baseline::Thinking::default().label, "default");
    for bad in ["", "ON", "true", "maximum", "auto"] {
        assert!(BenchThinking::parse(bad).is_err(), "{bad}");
        assert!(baseline::parse_thinking(bad).is_err(), "{bad}");
    }
}

/// The keys of a JSON object, and of every nested object, as dotted paths, sorted.
fn keys(value: &serde_json::Value) -> Vec<String> {
    fn walk(value: &serde_json::Value, prefix: &str, out: &mut Vec<String>) {
        for (k, v) in value.as_object().into_iter().flatten() {
            let path = format!("{prefix}{k}");
            walk(v, &format!("{path}."), out);
            out.push(path);
        }
    }
    let mut out = Vec::new();
    walk(value, "", &mut out);
    out.sort();
    out
}

/// The baseline driver writes the harness's schema: the same document, row, statistics and sample
/// keys, the same statistics over the same repeats, and the same option wire form.
#[test]
fn the_baseline_driver_writes_the_harness_schema() {
    use core_llm::{DecodeReport, LoadReport, MtpMode, Sampling, Speculative, TextLlmCapabilities};
    use core_llm_testkit::{
        BenchConfig, BenchDocument, BenchProvenance, BenchRow, BenchSample, BenchThinking,
        PromptClass,
    };

    let report = DecodeReport::default();
    let repeats = [(10.0, 50.0), (12.0, 54.0), (14.0, 52.0)];
    let harness_row = BenchRow {
        prompt_id: "chat".into(),
        class: PromptClass::OpenEnded,
        requested: Speculative::Off.into(),
        speculative: Speculative::Off,
        verify: core_llm::SpeculativeVerify::Linear,
        thinking: BenchThinking::Off,
        sampling: Sampling::greedy(),
        constraint: "none",
        prompt_tokens: 9,
        generated_tokens: 4,
        timing_source: "backend",
        token_digest: String::new(),
        report: Some(report.clone()),
        samples: repeats
            .iter()
            .map(|&(ttft, tok_s)| BenchSample {
                ttft_ms: Some(ttft),
                prefill_ms: ttft,
                decode_ms: 4e3 / tok_s,
                decode_tok_s: Some(tok_s),
                generated_tokens: 4,
                prefix_hit_tokens: Some(0),
                wall_ms: None,
                draft_ms: None,
                target_verify_ms: None,
                decide_host_ms: None,
                commit_ms: None,
                memory_before_bytes: None,
                peak_memory_bytes: None,
            })
            .collect(),
    }
    .to_json();
    let measured: Vec<_> = repeats
        .iter()
        .map(|&(ttft, tok_s)| baseline::Measured {
            ttft_ms: Some(ttft),
            prefill_ms: ttft,
            decode_ms: 4e3 / tok_s,
            decode_tok_s: Some(tok_s),
            timing_source: "backend",
            prompt_tokens: 9,
            generated_tokens: 4,
            report: Some(report.clone()),
            mtp: None,
        })
        .collect();
    let off = baseline::parse_thinking("off").unwrap();
    let baseline_row = baseline::row_json("chat", "open_ended", &MtpMode::Off, &off, &measured);
    // The harness's populated `prefix_cache` object; pre-epic reports have none (`null`). The
    // SW-7200 per-path keys postdate the driver.
    let mut want = keys(&harness_row);
    want.retain(|k| !k.starts_with("prefix_cache."));
    want.retain(|k| !core_llm_testkit::BENCH_PATH_ROW_KEYS.contains(&k.split('.').next().unwrap()));
    assert_eq!(keys(&baseline_row), want);
    for key in [
        "prompt_id",
        "class",
        "requested",
        "thinking",
        "ttft_ms",
        "decode_tok_s",
        "prefill_ms",
        "decode_ms",
        "repeats",
        "fused",
    ] {
        assert_eq!(baseline_row[key], harness_row[key], "{key}");
    }
    for key in [
        "prefix_cache",
        "prefix_hit_tokens",
        "graph_path",
        "verify_steps",
    ] {
        assert!(baseline_row[key].is_null(), "pre-epic `{key}` is null");
    }

    // One environment and one switch reading for both documents.
    let var = |name: &str| match name {
        "CUDA_VISIBLE_DEVICES" => Some("1".to_string()),
        "CANDLE_LLM_CUDA_GRAPHS" => Some("0".to_string()),
        _ => None,
    };
    let switches = switches();
    let caps = TextLlmCapabilities::default();
    let harness_doc = BenchDocument {
        config: BenchConfig {
            model: "m".into(),
            backend: "candle".into(),
            max_new_tokens: 4,
            sampling: Sampling::greedy(),
            sampling_override: false,
            constraint: None,
            options: vec![Speculative::Off.into(), Speculative::Auto.into()],
            warmup: true,
            repeats: 3,
            thinking: BenchThinking::Off,
            prompt_set: core_llm_testkit::BenchPromptSet::Default,
            prefix_checkpoints: None,
        },
        load: Some(LoadReport::default()),
        capabilities: caps.clone(),
        provenance: BenchProvenance::collect(switches.clone(), &var).unwrap(),
        rows: Vec::new(),
        memory: serde_json::Value::Null,
    }
    .to_json();
    let baseline_config = baseline::Config {
        model: "m".into(),
        backend: "candle".into(),
        max_new_tokens: 4,
        sampling: Sampling::greedy(),
        warmup: true,
        repeats: 3,
        options: vec![MtpMode::Off, MtpMode::Auto],
        thinking: off,
    };
    let baseline_doc = baseline::document_json(
        &baseline_config,
        Some(&LoadReport::default()),
        &caps,
        baseline::provenance_json(&switches, &var).unwrap(),
        Vec::new(),
    );
    let mut want = keys(&harness_doc);
    want.retain(|k| !core_llm_testkit::BENCH_PATH_DOCUMENT_KEYS.contains(&k.as_str()));
    assert_eq!(keys(&baseline_doc), want);
    for key in [
        "schema",
        "model",
        "backend",
        "max_new_tokens",
        "sampling",
        "options",
        "repeats",
        "warmup",
        "thinking",
        "provenance",
    ] {
        assert_eq!(baseline_doc[key], harness_doc[key], "{key}");
    }
    assert_eq!(
        baseline_doc["provenance"]["switches"]["CANDLE_LLM_CUDA_GRAPHS"]["env"],
        "0"
    );
    assert_eq!(
        baseline_doc["provenance"]["env"]["CUDA_VISIBLE_DEVICES"],
        "1"
    );
    // The driver refuses the switch readings the harness refuses.
    for bad in [
        vec![("CANDLE_LLM_CUDA_GRAPH", serde_json::json!(true))],
        vec![
            ("CANDLE_LLM_CUDA_GRAPHS", serde_json::json!(true)),
            ("CANDLE_LLM_CUDA_GRAPHS", serde_json::json!(false)),
        ],
    ] {
        assert!(baseline::provenance_json(&bad, &var).is_err());
        assert!(BenchProvenance::collect(bad, &var).is_err());
    }
    // The legacy `enabled` mode's wire form is the harness's `{"proposer": "mtp", "depth": N}`.
    let enabled = MtpMode::Enabled { draft_tokens: 3 };
    assert_eq!(
        baseline::mode_json(&enabled),
        serde_json::to_value(Speculative::from(enabled)).unwrap()
    );
}

/// The baseline driver reconciles the compile-time stamp with the checkout exactly as the harness
/// does: the same `git` block for every (checkout, stamp, override) combination, and the same
/// refusals — a stale binary, a malformed stamp, an operator SHA without permission.
#[test]
fn the_baseline_driver_reconciles_the_build_stamp_as_the_harness_does() {
    use core_llm_testkit::{
        git_provenance, reconcile_git_provenance, BENCH_ALLOW_SHA_OVERRIDE_ENV, BENCH_GIT_SHA_ENV,
    };
    let checkout = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let outside = tempfile::tempdir().unwrap();
    let now = git_provenance(&checkout, &|_| None);
    let head = now.git_sha.clone().unwrap_or_else(|| "0".repeat(40));
    let other = "0".repeat(40);
    let dirty = match now.git_dirty {
        Some(true) => "1",
        _ => "0",
    };
    let clean_flip = if dirty == "1" { "0" } else { "1" };
    let builds: Vec<(Option<&str>, Option<&str>)> = vec![
        (None, None),
        (Some(&head), Some(dirty)),
        (Some(&head), Some(clean_flip)),
        (Some(&other), Some(dirty)),
        (Some("c1e8f8e02"), None),
        (None, Some("yes")),
    ];
    type Var = Box<dyn Fn(&str) -> Option<String>>;
    let overrides = |sha: Option<String>, allow: bool| -> Var {
        Box::new(move |name: &str| match name {
            n if n == BENCH_GIT_SHA_ENV => sha.clone(),
            n if n == BENCH_ALLOW_SHA_OVERRIDE_ENV && allow => Some("1".into()),
            _ => None,
        })
    };
    let vars = [
        overrides(None, false),
        overrides(Some(head.clone()), true),
        overrides(Some(head.clone()), false),
        overrides(Some(other.clone()), true),
    ];
    let mut refused = 0;
    for repo in [checkout.as_path(), outside.path()] {
        for &build in &builds {
            for (i, var) in vars.iter().enumerate() {
                let harness = reconcile_git_provenance(git_provenance(repo, &**var), build, &**var)
                    .map(|p| p.to_json()["git"].clone());
                let driver = baseline::git_json(repo, build, &**var);
                let tag = format!("{} {build:?} var #{i}", repo.display());
                assert_eq!(
                    harness.is_ok(),
                    driver.is_ok(),
                    "{tag}: {harness:?} {driver:?}"
                );
                if let (Ok(h), Ok(d)) = (&harness, &driver) {
                    assert_eq!(h, d, "{tag}");
                } else {
                    refused += 1;
                }
            }
        }
    }
    assert!(refused > 0, "the table exercises the refusals");
}
