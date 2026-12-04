//! Load a snapshot once, play scripted conversations against it and record every reply, its
//! timings and the device memory it took (SW-7385). The scenario and the record are described in
//! [`core_llm_testkit::conversations`].
//!
//! ```text
//! cargo run --release --features cuda --example run_conversations -- estimate <snapshot>
//! cargo run --release --features cuda --example run_conversations -- run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>]
//! ```
//!
//! `estimate` prints what a load would have to find free, read from the headers alone. With a
//! reference directory, `run` also writes the files that compare the model with it
//! ([`core_llm_testkit::run_reference_sequence`]).

use candle_llm::LlamaProvider;
use core_llm::{LoadSpec, TextLlm};
use core_llm_testkit::{run_reference_sequence, SequenceTrace};
use serde_json::{json, Map};
use std::path::Path;
use std::time::Instant;

#[cfg(feature = "cuda")]
#[path = "../../test-support/cuda_memory.rs"]
mod cuda_memory;

/// The card's high-water marks, read by a thread every 20 ms: a prefill allocates and frees its
/// largest tensors between two streamed tokens, where a per-token reading cannot see them.
///
/// `live` is what tensors (and other processes) hold, `used` what the driver reports, which also
/// counts the memory of freed tensors that the process keeps for reuse.
#[cfg(feature = "cuda")]
mod high_water {
    use super::cuda_memory::{cuda_idle_pool_bytes, cuda_used_bytes};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static PEAK: AtomicU64 = AtomicU64::new(0);
    static USED_PEAK: AtomicU64 = AtomicU64::new(0);

    pub fn live() -> Option<u64> {
        let used = cuda_used_bytes()?;
        USED_PEAK.fetch_max(used, Relaxed);
        Some(used.saturating_sub(cuda_idle_pool_bytes()?))
    }

    /// The highest the driver reported since the process started.
    pub fn used_peak() -> u64 {
        USED_PEAK.load(Relaxed)
    }

    pub fn start() {
        std::thread::spawn(|| {
            while let Some(live) = live() {
                PEAK.fetch_max(live, Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });
    }

    pub fn reset() {
        PEAK.store(0, Relaxed);
    }

    pub fn read() -> Option<u64> {
        live().map(|now| PEAK.fetch_max(now, Relaxed).max(now))
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["estimate", snapshot] => {
            println!("{}", estimate(&LoadSpec::dense(snapshot))?);
            Ok(())
        }
        ["run", snapshot, scenario, record] => {
            run(&LoadSpec::dense(snapshot), scenario.as_ref(), record.as_ref()).map(|_| ())
        }
        ["run", snapshot, scenario, record, reference, output] => {
            let provider = run(
                &LoadSpec::dense(snapshot),
                scenario.as_ref(),
                record.as_ref(),
            )?;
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
        _ => Err("usage: run_conversations estimate <snapshot> | run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>]".into()),
    }
}

fn estimate(spec: &LoadSpec) -> Result<serde_json::Value, String> {
    let e = LlamaProvider::load_memory_estimate(spec, cfg!(feature = "cuda"))
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "payload_bytes": e.payload_bytes,
        "host_required_bytes": e.host_required_bytes,
        "device_required_bytes": e.device_required_bytes,
        "prefix_cache_bytes": e.prefix_cache_bytes,
    }))
}

fn run(spec: &LoadSpec, scenario: &Path, record: &Path) -> Result<LlamaProvider, String> {
    #[cfg(feature = "cuda")]
    let memory = {
        high_water::start();
        Some(core_llm_testkit::BenchMemory {
            source: "cuda_device_used_without_idle_pool",
            used: &high_water::live,
            peak: Some((&high_water::reset, &high_water::read)),
        })
    };
    #[cfg(not(feature = "cuda"))]
    let memory: Option<core_llm_testkit::BenchMemory<'_>> = None;
    let used = || memory.as_ref().and_then(|m| (m.used)());
    let peak = || memory.as_ref().and_then(|m| m.peak).and_then(|p| (p.1)());

    let mut header = Map::new();
    header.insert("backend".into(), json!("candle"));
    header.insert("load_estimate".into(), estimate(spec)?);
    header.insert("device_bytes_before_load".into(), json!(used()));
    let started = Instant::now();
    let provider = LlamaProvider::load(spec).map_err(|e| format!("load: {e}"))?;
    header.insert(
        "load_seconds".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    header.insert("device_bytes_after_load".into(), json!(used()));
    header.insert("device_bytes_load_peak".into(), json!(peak()));
    header.insert("provider".into(), json!(provider.descriptor().id));
    header.insert("family".into(), json!(provider.descriptor().family));
    #[cfg(feature = "cuda")]
    header.insert(
        "driver_used_bytes_after_load".into(),
        json!(cuda_memory::cuda_used_bytes()),
    );
    #[cfg_attr(not(feature = "cuda"), allow(unused))]
    let mut document =
        core_llm_testkit::run_conversations(&provider, scenario, record, header, memory.as_ref())?;
    #[cfg(feature = "cuda")]
    {
        document["driver_used_bytes_peak"] = json!(high_water::used_peak());
        std::fs::write(record, document.to_string())
            .map_err(|e| format!("write {}: {e}", record.display()))?;
    }
    println!("wrote {}", record.display());
    Ok(provider)
}
