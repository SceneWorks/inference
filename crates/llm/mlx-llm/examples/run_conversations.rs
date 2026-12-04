//! Load a snapshot once, play scripted conversations against it and record every reply, its
//! timings and the MLX allocator's bytes (SW-7385). The scenario and the record are described in
//! [`core_llm_testkit::conversations`].
//!
//! ```text
//! scripts/ci/mlx_tree_guard.py <cap GiB> <seconds> -- run_conversations run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>]
//! scripts/ci/mlx_tree_guard.py <cap GiB> <seconds> -- run_conversations profile <snapshot> <profile.json>
//! ```
//!
//! With a reference directory, `run` also writes the files that compare the model with it
//! ([`core_llm_testkit::run_reference_sequence`]). `profile` plays no scenario: it times the parts of
//! a decode step ([`mlx_llm::decode::step_profile`]) and counts the kernels they run.

#[cfg(target_os = "macos")]
#[path = "../../test-support/metal_work.rs"]
mod metal_work;

use core_llm::{LoadSpec, TextLlm};
use core_llm_testkit::{run_reference_sequence, BenchMemory, SequenceTrace};
use mlx_llm::LlamaProvider;
use mlx_rs::memory;
use serde_json::{json, Map};
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (snapshot, scenario, record, compare) =
        match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            ["run", snapshot, scenario, record] => (snapshot, scenario, record, None),
            ["run", snapshot, scenario, record, reference, output] => {
                (snapshot, scenario, record, Some((reference, output)))
            }
            #[cfg(target_os = "macos")]
            ["profile", snapshot, output] => {
                return profile::run(snapshot, output.as_ref())
            }
            _ => return Err("usage: run_conversations run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>] | profile <snapshot> <profile.json>".into()),
        };
    let used = || Some(memory::get_active_memory() as u64);
    let reset = || memory::reset_peak_memory();
    let peak = || Some(memory::get_peak_memory() as u64);

    let mut header = Map::new();
    header.insert("backend".into(), json!("mlx"));
    header.insert("device_bytes_before_load".into(), json!(used()));
    let started = Instant::now();
    let provider =
        LlamaProvider::load(&LoadSpec::dense(snapshot)).map_err(|e| format!("load: {e}"))?;
    header.insert(
        "load_seconds".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    header.insert("device_bytes_after_load".into(), json!(used()));
    header.insert("device_bytes_load_peak".into(), json!(peak()));
    header.insert("provider".into(), json!(provider.descriptor().id));
    header.insert("family".into(), json!(provider.descriptor().family));
    let memory = BenchMemory {
        source: "mlx_allocator",
        used: &used,
        peak: Some((&reset, &peak)),
    };
    core_llm_testkit::run_conversations(
        &provider,
        scenario.as_ref(),
        record.as_ref(),
        header,
        Some(&memory),
    )?;
    println!("wrote {record}");
    let Some((reference, output)) = compare else {
        return Ok(());
    };
    run_reference_sequence(
        &|request, continuation, on_row| {
            let inputs = provider
                .sequence_logits(request, continuation, on_row)
                .map_err(|e| format!("sequence_logits: {e}"))?;
            Ok(SequenceTrace {
                ids: inputs.ids,
                positions: inputs.positions,
                pixels: inputs.pixels,
                image_features: inputs.image_features,
            })
        },
        scenario.as_ref(),
        reference.as_ref(),
        output.as_ref(),
    )
}

#[cfg(target_os = "macos")]
mod profile {
    use super::metal_work;
    use core_llm::qwen4::{NgramHasher, NgramTable, Qwen4Moe};
    use core_llm::{
        LoadSpec, Message, Role, Sampling, Speculative, SpeculativeProposer, TextLlm,
        TextLlmRequest, ThinkingMode,
    };
    use mlx_llm::decode::step_profile::{self, StepTiming};
    use mlx_llm::LlamaProvider;
    use mlx_rs::memory;
    use serde_json::{json, Value};
    use std::path::Path;
    use std::time::{Duration, Instant};

    /// Tokens generated per request.
    const TOKENS: u32 = 96;

    /// Time the parts of a decode step on one long prompt, plain and with one to three drafts of the
    /// loaded model's MTP head. Every request is the same. It runs as served, and then with every
    /// part computed before the next one starts. Last, the requests run as served while MLX keeps
    /// what it allocates resident, which by default it leaves to the system.
    pub fn run(snapshot: &str, output: &Path) -> Result<(), String> {
        let resident = metal_work::count()?;
        let table = table_reads(snapshot.as_ref())?;
        println!("table: {table}");
        let provider =
            LlamaProvider::load(&LoadSpec::dense(snapshot)).map_err(|e| format!("load: {e}"))?;
        let capabilities = &provider.descriptor().capabilities;
        let lines: String = (1..=capabilities.max_context_tokens.min(12_000) / 80)
            .map(|day| format!("Day {day}: the lamp burned {} hours.\n", day * 7 % 13))
            .collect();
        let mut request = TextLlmRequest {
            sampling: Sampling::greedy(),
            seed: Some(0),
            thinking: ThinkingMode::Disabled,
            ..TextLlmRequest::new(
                vec![Message::text(
                    Role::User,
                    format!("{lines}\nContinue the log for the next twenty days in the same form."),
                )],
                TOKENS,
            )
        };
        let mtp = SpeculativeProposer::Mtp;
        let drafts = capabilities.proposer(mtp).map_or(0, |_| 3);
        let variants: Vec<Speculative> = std::iter::once(Speculative::Off)
            .chain((1..=drafts).map(|depth| Speculative::proposer(mtp, depth)))
            .collect();

        let mut passes = Vec::new();
        let mut pass = |speculative: Speculative, name: &str, timing| -> Result<(), String> {
            request.speculative = Some(speculative);
            step_profile::start(timing, metal_work::work);
            let reply = provider.generate(&request, &mut |_| ());
            let steps = step_profile::finish();
            let reply = reply.map_err(|e| format!("{speculative:?}, {name}: {e}"))?;
            let per_step = |time: Duration| time.as_secs_f64() * 1e3 / steps.steps.max(1) as f64;
            // The first token is the prompt's.
            let tokens = reply.usage.generated_tokens.saturating_sub(1);
            let count = |n: u64| n as f64 / f64::from(tokens.max(1));
            let mut parts: Vec<_> = steps.parts.iter().collect();
            parts.sort_by_key(|(_, part)| std::cmp::Reverse(part.time));
            println!(
                "{speculative:?}, {name}: {} prompt tokens, {} generated, {:.1} tokens/s\n  \
                 {} steps of {:.2} ms, {:.2} tokens and {:.2} ms of GPU work; per token {:.0} \
                 kernels in {:.1} command buffers",
                reply.usage.prompt_tokens,
                reply.usage.generated_tokens,
                f64::from(tokens) / steps.wall.as_secs_f64(),
                steps.steps,
                per_step(steps.wall),
                f64::from(tokens) / steps.steps.max(1) as f64,
                per_step(steps.gpu.busy),
                count(steps.gpu.kernels),
                count(steps.gpu.command_buffers),
            );
            for (name, part) in &parts {
                println!(
                    "  {:8.2} ms {:8.2} ms GPU {:7.1} kernels {:6.1} runs  {name}",
                    per_step(part.time),
                    per_step(part.gpu.busy),
                    part.gpu.kernels as f64 / steps.steps as f64,
                    part.runs as f64 / steps.steps as f64,
                );
            }
            passes.push(json!({
                "speculative": format!("{speculative:?}"),
                "pass": name,
                "prompt_tokens": reply.usage.prompt_tokens,
                "generated_tokens": reply.usage.generated_tokens,
                "text": reply.text,
                "decode_seconds": reply.timings.map(|t| t.decode.as_secs_f64()),
                "decode": reply.decode.map(|d| format!("{d:?}")),
                "steps": steps.steps,
                "wall_ms": steps.wall.as_secs_f64() * 1e3,
                "gpu_ms": steps.gpu.busy.as_secs_f64() * 1e3,
                "kernels": steps.gpu.kernels,
                "command_buffers": steps.gpu.command_buffers,
                "active_bytes": memory::get_active_memory(),
                "cached_bytes": memory::get_cache_memory(),
                "parts": parts
                    .iter()
                    .map(|(name, part)| json!({
                        "part": name,
                        "ms_per_step": per_step(part.time),
                        "gpu_ms_per_step": per_step(part.gpu.busy),
                        "kernels": part.gpu.kernels,
                        "runs": part.runs,
                    }))
                    .collect::<Vec<_>>(),
            }));
            Ok(())
        };
        pass(Speculative::Off, "first request", StepTiming::Host)?;
        for speculative in &variants {
            pass(*speculative, "as served", StepTiming::Host)?;
            pass(*speculative, "part by part", StepTiming::Device)?;
        }
        memory::set_wired_limit(resident);
        for speculative in &variants {
            pass(*speculative, "as served, kept resident", StepTiming::Host)?;
        }

        let document = json!({"table": table, "resident_limit_bytes": resident, "passes": passes});
        let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
        std::fs::write(output, text + "\n").map_err(|e| format!("write {}: {e}", output.display()))
    }

    /// What it costs a token to read its rows of a Qwen4 model's lookup table from the disk, and
    /// from the system's file cache. Null for another model.
    fn table_reads(snapshot: &Path) -> Result<Value, String> {
        const READ_TOKENS: u32 = 200;
        let config = std::fs::read_to_string(snapshot.join("config.json"))
            .map_err(|e| format!("config.json: {e}"))?;
        let config: Value = serde_json::from_str(&config).map_err(|e| e.to_string())?;
        let Some(config) = Qwen4Moe::from_config(&config)? else {
            return Ok(Value::Null);
        };
        let table = NgramTable::open(snapshot, &config, 0).map_err(|e| e.to_string())?;
        let hasher = NgramHasher::new(&config, 0);
        // Unrelated tokens, whose rows no text has read before.
        let seed = std::time::UNIX_EPOCH
            .elapsed()
            .map_or(0, |t| t.subsec_nanos());
        let mut history = hasher.history_after(&[]);
        let rows: Vec<Vec<u64>> = (0..READ_TOKENS)
            .map(|i| seed.wrapping_add(i).wrapping_mul(2_654_435_761) % 100_000)
            .map(|token| hasher.rows(&mut history, &[token]))
            .collect();
        let read = || -> Result<f64, String> {
            let started = Instant::now();
            for rows in &rows {
                table.read(rows).map_err(|e| e.to_string())?;
            }
            Ok(started.elapsed().as_secs_f64() * 1e3 / f64::from(READ_TOKENS))
        };
        Ok(json!({
            "rows_per_token": hasher.rows_per_token(),
            "cold_ms_per_token": read()?,
            "warm_ms_per_token": read()?,
        }))
    }
}
