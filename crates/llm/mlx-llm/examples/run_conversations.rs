//! Load a snapshot once, play scripted conversations against it and record every reply, its
//! timings and the memory it took (SW-7385). The scenario and the record are described in
//! [`core_llm_testkit::conversations`].
//!
//! ```text
//! run_conversations estimate <snapshot>
//! scripts/ci/mlx_tree_guard.py <cap GiB> <seconds> -- run_conversations run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>]
//! scripts/ci/mlx_tree_guard.py <cap GiB> <seconds> -- run_conversations profile <snapshot> <profile.json>
//! scripts/ci/mlx_tree_guard.py <cap GiB> <seconds> -- run_conversations table-failure <snapshot> <second snapshot> <record.json>
//! ```
//!
//! `estimate` prints what a load is admitted against, read from the headers alone. With a reference
//! directory, `run` also writes the files that compare the model with it
//! ([`core_llm_testkit::run_reference_sequence`]). `profile` plays no scenario: it times the parts of
//! a decode step ([`mlx_llm::decode::step_profile`]) and counts the kernels they run.
//! `table-failure` truncates the Qwen4 lookup table of a snapshot the run owns in the middle of a
//! reply, and then loads and serves the second snapshot ([`core_llm_testkit::run_table_failure`],
//! SW-7389).
//! `RUN_CONVERSATIONS_DRAFT=<directory>` sets `LoadSpec::draft_source` (assistant or single block
//! draft) and `RUN_CONVERSATIONS_BLOCK_DRAFT=<directory>` sets `LoadSpec::block_draft_source`
//! (dedicated block draft such as DFlash2 alongside an assistant draft).

#[path = "../../test-support/glimmer_app_build.rs"]
mod app_build;
#[cfg(target_os = "macos")]
#[path = "../../test-support/metal_work.rs"]
mod metal_work;
#[path = "../../test-support/mlx_memory.rs"]
mod mlx_memory;

#[path = "../../test-support/glimmer_memory.rs"]
mod glimmer_memory;

use core_llm::{
    GenerationPhase, GenerationProgressObserver, LoadSpec, StreamEvent, TextLlm, TextLlmDescriptor,
    TextLlmOutput, TextLlmRequest,
};
use core_llm_testkit::qwen4_lora;
use core_llm_testkit::{run_reference_sequence, BenchMemory, SequenceTrace};
use mlx_llm::LlamaProvider;
use mlx_memory::Reading;
use mlx_rs::memory;
use serde_json::{json, Map, Value};
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::time::Instant;

/// With [`core_llm::AVAILABLE_MEMORY_OVERRIDE`] this makes a run one of a smaller Mac. That variable is
/// the memory such a Mac has for this process, and this one the GPU's working set Metal recommends there.
/// MLX releases the freed buffers it keeps once its buffers reach it, where such a Mac does at 95% of it. It
/// also waits for running work once its arrays alone pass it, which such a Mac does only at 95% of its whole
/// memory, so a run whose arrays passed it says nothing about that Mac.
const MLX_LIMIT: &str = "RUN_CONVERSATIONS_MLX_LIMIT_BYTES";

/// An optional draft model or single block draft to load beside the model (`LoadSpec::draft_source`).
const DRAFT: &str = "RUN_CONVERSATIONS_DRAFT";

/// An optional dedicated block draft (e.g. DFlash2) to load beside the model (`LoadSpec::block_draft_source`).
const BLOCK_DRAFT: &str = "RUN_CONVERSATIONS_BLOCK_DRAFT";

fn load_spec(snapshot: &str) -> LoadSpec {
    let mut spec = LoadSpec::dense(snapshot);
    spec.draft_source = std::env::var(DRAFT).ok().filter(|draft| !draft.is_empty());
    spec.block_draft_source = std::env::var(BLOCK_DRAFT)
        .ok()
        .filter(|draft| !draft.is_empty());
    spec
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (snapshot, scenario, record, compare) =
        match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            ["glimmer-anchor", request, scenario, record] => {
                glimmer_memory::require_terminal_dispatch()?;
                let anchor = glimmer_memory::Anchor::read(request.as_ref(), core_llm::DecodeBackend::Mlx)?;
                return run_anchor(&anchor.spec, scenario.as_ref(), record.as_ref(), false, Some(&anchor)).map(|_| ());
            }
            ["estimate", snapshot] => {
                println!("{}", estimate(&load_spec(snapshot))?);
                return Ok(());
            }
            ["run", snapshot, scenario, record] => (snapshot, scenario, record, None),
            ["run", snapshot, scenario, record, reference, output] => {
                (snapshot, scenario, record, Some((reference, output)))
            }
            ["lora-estimate", snapshot, adapter, digest] => {
                println!("{}", estimate(&qwen4_lora::adapted_spec(snapshot, adapter, digest))?);
                return Ok(());
            }
            ["lora-qualify", snapshot, adapter, digest, scenario, record] => {
                return qualify(snapshot, adapter, digest, scenario.as_ref(), record.as_ref());
            }
            ["lora-anchor", snapshot, adapter, digest, scenario, record] => {
                return measure_optimized(snapshot, adapter, digest, scenario.as_ref(), record.as_ref());
            }
            #[cfg(target_os = "macos")]
            ["profile", snapshot, output] => {
                return profile::run(snapshot, output.as_ref())
            }
            ["table-failure", snapshot, second, output] => {
                return core_llm_testkit::run_table_failure(
                    &|path| {
                        LlamaProvider::load(&LoadSpec::dense(path.to_string_lossy()))
                            .map(|provider| Box::new(provider) as Box<dyn TextLlm>)
                            .map_err(|e| e.to_string())
                    },
                    &|| memory::clear_cache(),
                    snapshot.as_ref(),
                    second.as_ref(),
                    output.as_ref(),
                )
            }
            _ => return Err("usage: run_conversations glimmer-anchor <request.json> <scenario.json> <record.json> | estimate <snapshot> | run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>] | lora-estimate <snapshot> <adapter> <digest> | lora-anchor <snapshot> <adapter> <digest> <scenario> <record> | lora-qualify <snapshot> <adapter> <digest> <scenario> <record> | profile <snapshot> <profile.json> | table-failure <snapshot> <second snapshot> <record.json>".into()),
        };
    let spec = load_spec(snapshot);
    let provider = run(&spec, scenario.as_ref(), record.as_ref(), false)?;
    let Some((reference, output)) = compare else {
        return Ok(());
    };
    run_reference_sequence(
        &|request, continuation, on_row| sequence(&provider, request, continuation, on_row),
        scenario.as_ref(),
        reference.as_ref(),
        output.as_ref(),
    )
}

fn apply_memory_limit() -> Result<(), String> {
    if let Ok(limit) = std::env::var(MLX_LIMIT) {
        let limit = limit.parse().map_err(|e| format!("{MLX_LIMIT}: {e}"))?;
        memory::set_memory_limit(limit);
    }
    Ok(())
}

fn run(
    spec: &LoadSpec,
    scenario: &Path,
    record: &Path,
    optimized: bool,
) -> Result<LlamaProvider, String> {
    run_anchor(spec, scenario, record, optimized, None)
}

// Preserve the existing Qwen capture path; Glimmer uses its explicit typed native load.
fn run_anchor(
    spec: &LoadSpec,
    scenario: &Path,
    record: &Path,
    optimized: bool,
    anchor: Option<&glimmer_memory::Anchor>,
) -> Result<LlamaProvider, String> {
    let free = core_llm::operational_memory_override().map_err(|e| e.to_string())?;
    apply_memory_limit()?;
    let mut header = Map::new();
    header.insert("backend".into(), json!("mlx"));
    header.insert("metal_device".into(), mlx_memory::metal_device()?);
    if anchor.is_some() {
        let build = app_build::record();
        if let Some(reason) = app_build::refusal(&build) {
            return Err(reason);
        }
        header.insert("app_build".into(), build);
    }
    header.insert(
        "mlx_switches".into(),
        json!({
            "gdn": mlx_llm::switches::GDN_KERNEL.enabled(),
            "pipelining": mlx_llm::switches::PIPELINING.enabled(),
            "device_sampler": mlx_llm::switches::DEVICE_SAMPLER.enabled(),
            "fused_rotation": mlx_llm::switches::FUSED_ROTATION.enabled(),
        }),
    );
    header.insert(
        "host_available_bytes_before_load".into(),
        json!(core_llm::available_host_memory_bytes()),
    );
    let estimate = match anchor {
        Some(anchor) => estimate_glimmer(anchor)?,
        None => estimate(spec)?,
    };
    let physical = free;
    let budget = if optimized {
        let full = estimate["required_bytes"]
            .as_u64()
            .ok_or("missing estimated native load bytes")?;
        Some(qwen4_lora::optimized_load_budget(full, physical)?)
    } else {
        physical
    };
    header.insert("load_estimate".into(), estimate);
    header.insert("load_admission_cap_bytes".into(), json!(budget));
    header.insert("physical_admission_cap_bytes".into(), json!(physical));
    let before = Reading::now();
    header.insert("memory_before_load".into(), before.to_json());
    header.insert(
        "device_bytes_before_load".into(),
        json!(memory::get_active_memory()),
    );
    mlx_memory::begin("load");
    let started = Instant::now();
    let provider = qwen4_lora::load_with_budget(budget, || match anchor {
        Some(anchor) => LlamaProvider::load_glimmer(spec, anchor.mode),
        None => LlamaProvider::load(spec),
    })
    .map_err(|e| format!("load: {e}"))?;
    header.insert(
        "load_seconds".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    let (load, peak) = mlx_memory::end();
    header.insert(
        "device_bytes_after_load".into(),
        json!(memory::get_active_memory()),
    );
    header.insert("device_bytes_load_peak".into(), json!(peak));
    header.insert("memory_load".into(), load);
    header.insert("memory_after_load".into(), Reading::settled().to_json());
    header.insert("provider".into(), json!(provider.descriptor().id));
    header.insert("family".into(), json!(provider.descriptor().family));
    if let Some(anchor) = anchor {
        header.insert(
            "glimmer_draft_max_depth".into(),
            json!(anchor.proposer_depth(&provider.descriptor().capabilities)?),
        );
        header.insert(
            "glimmer".into(),
            anchor.settled(
                provider.glimmer_base(),
                provider.glimmer_mode(),
                provider.glimmer_residency(),
                provider.load_report(),
            )?,
        );
    }

    let measured = Measured {
        provider: &provider,
        free,
        peak: Cell::new(0),
        requests: RefCell::default(),
    };
    let used = || Some(memory::get_active_memory() as u64);
    // Called before the clock of the next request starts.
    let settle = || measured.settle();
    let peak = || Some(measured.peak.get());
    let memory = BenchMemory {
        source: "mlx_allocator",
        used: &used,
        peak: Some((&settle, &peak)),
    };
    let mut document = if let Some(mut anchor) = anchor {
        core_llm_testkit::conversations::run_conversations_with_guard(
            &measured,
            scenario,
            record,
            header,
            Some(&memory),
            &mut anchor,
        )?
    } else {
        core_llm_testkit::run_conversations(&measured, scenario, record, header, Some(&memory))?
    };
    measured.settle();
    let current = mlx_rs::Stream::task_local_or_default()
        .get_device()
        .and_then(|device| device.get_type())
        .map_err(|error| error.to_string())?;
    document["metal_device"]["active_stream"] =
        json!(if matches!(current, mlx_rs::DeviceType::Gpu) {
            "mlx-metal"
        } else {
            "mlx-cpu"
        });
    document["memory_requests"] = json!(measured.requests.take());
    if let Some(anchor) = anchor {
        document["glimmer_committed"] = anchor.committed(
            provider.stream_observation().map(|s| s.as_ref()),
            provider.vision_encoder_loaded(),
            provider.prefix_cache_resident_bytes(),
        )?;
    }
    let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
    std::fs::write(record, text + "\n").map_err(|e| format!("write {}: {e}", record.display()))?;
    println!("wrote {}", record.display());
    Ok(provider)
}

fn qualify(
    snapshot: &str,
    adapter: &str,
    digest: &str,
    scenario: &Path,
    record: &Path,
) -> Result<(), String> {
    apply_memory_limit()?;
    let receipt = qwen4_lora::qualify(
        qwen4_lora::Qualification {
            plain_spec: &LoadSpec::dense(snapshot),
            adapted_spec: &qwen4_lora::adapted_spec(snapshot, adapter, digest),
            digest,
            scenario,
        },
        |spec| {
            run(
                spec,
                scenario,
                &record.with_file_name("lora-base-record.json"),
                false,
            )
        },
        |spec| run(spec, scenario, record, false),
        |spec| LlamaProvider::load(spec).map_err(|e| format!("load: {e}")),
        sequence,
        memory::clear_cache,
    )?;
    std::fs::write(
        record.with_file_name("lora-probe.json"),
        receipt.to_string(),
    )
    .map_err(|e| format!("write LoRA probes: {e}"))
}

fn measure_optimized(
    snapshot: &str,
    adapter: &str,
    digest: &str,
    scenario: &Path,
    record: &Path,
) -> Result<(), String> {
    let base_record = record.with_file_name("lora-base-record.json");
    qwen4_lora::measure_optimized(
        LoadSpec::dense(snapshot),
        qwen4_lora::adapted_spec(snapshot, adapter, digest),
        |spec, adapted| {
            run(
                spec,
                scenario,
                if adapted { record } else { &base_record },
                true,
            )
        },
        memory::clear_cache,
    )
}

fn sequence(
    provider: &LlamaProvider,
    request: &TextLlmRequest,
    continuation: &[u32],
    on_row: &mut dyn FnMut(&[f32]),
) -> Result<SequenceTrace, String> {
    let inputs = provider
        .sequence_logits(request, continuation, on_row)
        .map_err(|e| format!("sequence_logits: {e}"))?;
    Ok(SequenceTrace {
        ids: inputs.ids,
        positions: inputs.positions,
        pixels: inputs.pixels,
        image_features: inputs.image_features,
    })
}

fn estimate_glimmer(anchor: &glimmer_memory::Anchor) -> Result<Value, String> {
    let e = LlamaProvider::glimmer_load_memory_estimate(&anchor.spec, anchor.mode)
        .map_err(|e| e.to_string())?;
    Ok(
        json!({"required_bytes": e.required_bytes, "without_mtp_head_bytes": e.without_mtp_head_bytes, "working_room_bytes": e.working_room_bytes}),
    )
}

fn estimate(spec: &LoadSpec) -> Result<Value, String> {
    let e = LlamaProvider::load_memory_estimate(spec).map_err(|e| e.to_string())?;
    Ok(json!({
        "required_bytes": e.required_bytes,
        "without_mtp_head_bytes": e.without_mtp_head_bytes,
        "working_room_bytes": e.working_room_bytes,
    }))
}

/// The provider, with what the process held during every request it was given: `before` it, at the most
/// in each of its `parts` (`start` is until its first work, then `image`, `prompt` and `decode`), and
/// `after` it, once the driver has released what MLX gave back.
struct Measured<'a> {
    provider: &'a LlamaProvider,
    /// What a smaller Mac has for a process that holds nothing yet. Every admission reads the override anew and
    /// takes it as it is, so before a request it is lowered by what the process holds by then.
    free: Option<u64>,
    /// The highest active memory of MLX in the last request.
    peak: Cell<u64>,
    requests: RefCell<Vec<Value>>,
}

impl Measured<'_> {
    /// Complete the last request's row. It waits for the driver, so it is not part of the request.
    fn settle(&self) {
        let mut requests = self.requests.borrow_mut();
        let at = requests.len();
        let Some(row) = requests.last_mut().filter(|row| row["after"].is_null()) else {
            return;
        };
        row["after"] = Reading::settled().to_json();
        println!("memory of request {}: {row}", at - 1);
    }
}

impl TextLlm for Measured<'_> {
    fn descriptor(&self) -> &TextLlmDescriptor {
        self.provider.descriptor()
    }

    fn load_report(&self) -> Option<core_llm::LoadReport> {
        self.provider.load_report()
    }

    fn adapter_identity(&self) -> Option<&core_llm::adapter::AdapterIdentity> {
        self.provider.adapter_identity()
    }

    fn validate(&self, request: &TextLlmRequest) -> core_llm::Result<()> {
        self.provider.validate(request)
    }

    fn generate(
        &self,
        request: &TextLlmRequest,
        on_event: &mut dyn FnMut(StreamEvent),
    ) -> core_llm::Result<TextLlmOutput> {
        let before = Reading::now();
        let told = self.free.map(|free| free.saturating_sub(before.footprint));
        if let Some(told) = told {
            std::env::set_var(core_llm::AVAILABLE_MEMORY_OVERRIDE, told.to_string());
        }
        let mut request = request.clone();
        request.progress = Some(GenerationProgressObserver::new(|phase| match phase {
            Some(GenerationPhase::Prefilling) => mlx_memory::begin("prompt"),
            Some(GenerationPhase::Generating) => mlx_memory::begin("decode"),
            Some(GenerationPhase::EncodingPrompt) | None => {}
        }));
        mlx_llm::decode::image_encoding::observe(Some(|running| {
            mlx_memory::begin(if running { "image" } else { "prompt" });
        }));
        mlx_memory::begin("start");
        let reply = self.provider.generate(&request, on_event);
        let (parts, peak) = mlx_memory::end();
        self.peak.set(peak);
        let row = json!({
            "before": before.to_json(),
            "parts": parts,
            "after": null,
            "admission_told_bytes": told,
            "error": reply.as_ref().err().map(ToString::to_string),
        });
        self.requests.borrow_mut().push(row);
        reply
    }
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
    /// loaded model's MTP head. It runs as served, then with every part computed before the next one
    /// starts, and then as served with a reply about something else each time. The first two repeat
    /// one request, so a lookup table's rows are in the file cache; the third reads its own from the
    /// disk, as a first reply does.
    pub fn run(snapshot: &str, output: &Path) -> Result<(), String> {
        metal_work::count()?;
        let disk = disk(snapshot.as_ref())?;
        println!("disk: {disk}");
        let table = table_reads(snapshot.as_ref())?;
        println!("table: {table}");
        let provider =
            LlamaProvider::load(&LoadSpec::dense(snapshot)).map_err(|e| format!("load: {e}"))?;
        let capabilities = &provider.descriptor().capabilities;
        let lines: String = (1..=capabilities.max_context_tokens.min(12_000) / 80)
            .map(|day| format!("Day {day}: the lamp burned {} hours.\n", day * 7 % 13))
            .collect();
        let asking = |question: &str| TextLlmRequest {
            sampling: Sampling::greedy(),
            seed: Some(0),
            thinking: ThinkingMode::Disabled,
            ..TextLlmRequest::new(
                vec![Message::text(Role::User, format!("{lines}\n{question}"))],
                TOKENS,
            )
        };
        let repeated = "Continue the log for the next twenty days in the same form.";
        let mtp = SpeculativeProposer::Mtp;
        let drafts = capabilities.proposer(mtp).map_or(0, |_| 3);
        let variants: Vec<Speculative> = std::iter::once(Speculative::Off)
            .chain((1..=drafts).map(|depth| Speculative::proposer(mtp, depth)))
            .collect();

        let mut passes = Vec::new();
        let mut pass = |speculative: Speculative, name: &str, timing, question: &str| {
            let mut request = asking(question);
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
            Ok::<_, String>(())
        };
        pass(
            Speculative::Off,
            "first request",
            StepTiming::Host,
            repeated,
        )?;
        for speculative in &variants {
            pass(*speculative, "as served", StepTiming::Host, repeated)?;
            pass(*speculative, "part by part", StepTiming::Device, repeated)?;
        }
        // Another keeper and number per run and variant, so that no earlier reply read these rows.
        let mut number = unix_nanos();
        for speculative in &variants {
            number = number.wrapping_mul(48_271).wrapping_add(11) % 999_983;
            let name: String = (0..4)
                .map(|at| {
                    [
                        "ka", "ro", "vel", "shu", "min", "tor", "ey", "dru", "bo", "zan",
                    ][(number / 10u32.pow(at) % 10) as usize]
                })
                .collect();
            let question = format!(
                "Tell a story about the keeper {name} and what {name} found in crate {number}. Use \
                 unusual words."
            );
            pass(*speculative, "new text", StepTiming::Host, &question)?;
        }

        let document = json!({"disk": disk, "table": table, "passes": passes});
        let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
        std::fs::write(output, text + "\n").map_err(|e| format!("write {}: {e}", output.display()))
    }

    /// What the snapshot's weights lie on, without which the times of cold reads say little: the file
    /// system, and the drive unless that is a network share.
    fn disk(snapshot: &Path) -> Result<Value, String> {
        let run = |program: &str, arguments: &[&str]| -> Result<String, String> {
            let output = std::process::Command::new(program)
                .args(arguments)
                .output()
                .map_err(|e| format!("{program}: {e}"))?;
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        };
        let weights = std::fs::read_dir(snapshot)
            .map_err(|e| format!("{}: {e}", snapshot.display()))?
            .filter_map(|entry| Some(entry.ok()?.path()))
            .find(|path| path.extension().is_some_and(|e| e == "safetensors"))
            .ok_or_else(|| format!("{} holds no weights", snapshot.display()))?
            .canonicalize()
            .map_err(|e| format!("{}: {e}", snapshot.display()))?;
        // `<device> on <directory> (<file system>, ..)`
        let mounts = run("/sbin/mount", &[])?;
        let mounted = mounts.lines().filter_map(|line| {
            let (device, rest) = line.split_once(" on ")?;
            let (directory, options) = rest.rsplit_once(" (")?;
            let file_system = options.split([',', ')']).next()?;
            Some((device, directory, file_system))
        });
        let Some((device, _, file_system)) = mounted
            .filter(|(_, directory, _)| weights.starts_with(directory))
            .max_by_key(|(_, directory, _)| directory.len())
        else {
            return Ok(Value::Null);
        };
        let mut disk = json!({ "file_system": file_system });
        if device.starts_with("/dev/") {
            for line in run("/usr/sbin/diskutil", &["info", device])?.lines() {
                if let Some((name, value)) = line.split_once(':') {
                    if ["Protocol", "Device Location", "Solid State"].contains(&name.trim()) {
                        disk[name.trim()] = value.trim().into();
                    }
                }
            }
        }
        Ok(disk)
    }

    /// A number that differs from run to run.
    fn unix_nanos() -> u32 {
        std::time::UNIX_EPOCH
            .elapsed()
            .map_or(0, |t| t.subsec_nanos())
    }

    /// How long a Qwen4 model's lookup table takes to give the rows of one token row by row, and of
    /// one to four tokens and a prompt together, from the disk and then from the system's file cache.
    /// Null for another model.
    fn table_reads(snapshot: &Path) -> Result<Value, String> {
        const READS: usize = 100;
        const PROMPT_TOKENS: usize = 2048;
        let config = std::fs::read_to_string(snapshot.join("config.json"))
            .map_err(|e| format!("config.json: {e}"))?;
        let config: Value = serde_json::from_str(&config).map_err(|e| e.to_string())?;
        let Some(config) = Qwen4Moe::from_config(&config)? else {
            return Ok(Value::Null);
        };
        let table = NgramTable::open(snapshot, &config, 0).map_err(|e| e.to_string())?;
        let hasher = NgramHasher::new(&config, 0);
        // Unrelated tokens, whose rows no text has read before.
        let mut token = unix_nanos();
        let mut history = hasher.history_after(&[]);
        let mut unread = |tokens: usize| -> Vec<u64> {
            let tokens: Vec<u32> = (0..tokens)
                .map(|_| {
                    token = token.wrapping_add(1);
                    token.wrapping_mul(2_654_435_761) % 100_000
                })
                .collect();
            hasher.rows(&mut history, &tokens)
        };
        let mut milliseconds = |reads: usize, tokens: usize, together: usize| {
            let rows: Vec<Vec<u64>> = (0..reads).map(|_| unread(tokens)).collect();
            let read = || -> Result<f64, String> {
                let started = Instant::now();
                for rows in &rows {
                    for rows in rows.chunks(together) {
                        table.read(rows).map_err(|e| e.to_string())?;
                    }
                }
                Ok(started.elapsed().as_secs_f64() * 1e3 / reads as f64)
            };
            let cold = read()?;
            Ok::<_, String>(json!({ "cold_ms": cold, "warm_ms": read()? }))
        };
        Ok(json!({
            "rows_per_token": hasher.rows_per_token(),
            "one_token_row_by_row": milliseconds(READS, 1, 1)?,
            "one_token": milliseconds(READS, 1, usize::MAX)?,
            "two_tokens": milliseconds(READS, 2, usize::MAX)?,
            "four_tokens": milliseconds(READS, 4, usize::MAX)?,
            "prompt_of_2048_tokens": milliseconds(1, PROMPT_TOKENS, usize::MAX)?,
        }))
    }
}
