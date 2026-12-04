//! Load a snapshot once, play scripted conversations against it and record every reply, its
//! timings and the MLX allocator's bytes (SW-7385). The scenario and the record are described in
//! [`core_llm_testkit::conversations`].
//!
//! ```text
//! scripts/ci/mlx_tree_guard.py <cap GiB> <seconds> -- run_conversations run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>]
//! ```
//!
//! With a reference directory, it also writes the files that compare the model with it
//! ([`core_llm_testkit::run_reference_sequence`]).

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
            _ => return Err("usage: run_conversations run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>]".into()),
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
