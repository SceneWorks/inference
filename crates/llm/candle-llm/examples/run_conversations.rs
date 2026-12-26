//! Load a snapshot once, play scripted conversations against it and record every reply, its
//! timings and the device memory it took (SW-7385). The scenario and the record are described in
//! [`core_llm_testkit::conversations`].
//!
//! ```text
//! cargo run --release --features cuda --example run_conversations -- estimate <snapshot>
//! cargo run --release --features cuda --example run_conversations -- run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>]
//! cargo run --release --features cuda --example run_conversations -- profile <snapshot> <profile.json>
//! cargo run --release --features cuda --example run_conversations -- table-failure <snapshot> <second snapshot> <record.json>
//! ```
//!
//! `estimate` prints what a load would have to find free, read from the headers alone. With a
//! reference directory, `run` also writes the files that compare the model with it
//! ([`core_llm_testkit::run_reference_sequence`]). `profile` plays no scenario: it times the parts of
//! a decode step ([`candle_llm::decode::step_profile`]), what short replies spend their time on, and how
//! long a conversation's next turns take to their first token. `table-failure` truncates the Qwen4
//! lookup table of a snapshot the run owns in the middle of a reply, and then loads and serves the
//! second snapshot ([`core_llm_testkit::run_table_failure`], SW-7389).
//! `RUN_CONVERSATIONS_DRAFT=<directory>` sets `LoadSpec::draft_source` (assistant or single block
//! draft) and `RUN_CONVERSATIONS_BLOCK_DRAFT=<directory>` sets `LoadSpec::block_draft_source`
//! (dedicated block draft such as DFlash2 alongside an assistant draft).

#[path = "../../test-support/glimmer_memory.rs"]
mod glimmer_memory;

use candle_llm::decode::step_profile::{self, Event, StepTiming};
use candle_llm::primitives::moe::with_grouped_dispatch;
use candle_llm::primitives::MAX_DEVICE_STEP_TOKENS;
use candle_llm::LlamaProvider;
use core_llm::{
    Error, LoadSpec, Message, Role, Sampling, Speculative, SpeculativeProposer, StreamEvent,
    TextLlm, TextLlmRequest, ThinkingMode,
};
use core_llm_testkit::conversations::ConversationRequestGuard;
use core_llm_testkit::qwen4_lora;
use core_llm_testkit::{run_reference_sequence, SequenceTrace};
use serde_json::{json, Map};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
#[path = "../../test-support/cuda_memory.rs"]
mod cuda_memory;

/// The card's high-water marks, read by a thread every 20 ms: a prefill allocates and frees its
/// largest tensors between two streamed tokens, where a per-token reading cannot see them.
///
/// `live` is what this process's tensors hold as CUDA's allocators count them, `used` what the driver
/// reports for the card, which also counts the memory of freed tensors that the process keeps for reuse.
/// Under Windows the driver's figure is of the memory this process could get and has had, not of what is
/// on the card: next to a process that fills the card it leaves that process out, and is twice what
/// tensors hold.
#[cfg(feature = "cuda")]
mod high_water {
    use super::cuda_memory::{cuda_used_and_live_bytes, tensor_bytes};
    use candle_quant_kernels::cuda_mempool::MemPool;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::Once;

    static PEAK: AtomicU64 = AtomicU64::new(0);
    static USED_PEAK: AtomicU64 = AtomicU64::new(0);
    static POOL_RESET: AtomicBool = AtomicBool::new(false);

    pub fn live() -> Option<u64> {
        USED_PEAK.fetch_max(cuda_used_and_live_bytes()?.0, Relaxed);
        tensor_bytes()
    }

    /// The highest the driver reported since the process started.
    pub fn used_peak() -> u64 {
        USED_PEAK.load(Relaxed)
    }

    pub fn start() {
        static START: Once = Once::new();
        START.call_once(|| {
            std::thread::spawn(|| {
                while let Some(live) = live() {
                    PEAK.fetch_max(live, Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            });
        });
        USED_PEAK.store(0, Relaxed);
        reset();
    }

    pub fn reset() {
        PEAK.store(0, Relaxed);
        let reset = MemPool::device_current(0).is_some_and(|pool| pool.reset_high_water());
        POOL_RESET.store(reset, Relaxed);
    }

    /// The most the allocation pool held from the driver since the last [`reset`], freed memory
    /// that it keeps included. The driver counts it, so no peak falls between two samples. `None`
    /// when that reset failed, because the count then began earlier.
    pub fn pool_reserved() -> Option<u64> {
        if !POOL_RESET.load(Relaxed) {
            return None;
        }
        MemPool::device_current(0)?.reserved_high()
    }

    pub fn read() -> Option<u64> {
        live().map(|now| PEAK.fetch_max(now, Relaxed).max(now))
    }
}

/// What admission is told is free, in a process started with [`core_llm::AVAILABLE_MEMORY_OVERRIDE`]: the
/// free memory of the card the run is to be one of, for a process that holds nothing yet. Every admission
/// reads the override anew and takes it as it is, so before a request it is lowered by what the process
/// holds by then. Prefixes that a refused attempt of a request gives up are not added back for its next.
struct SmallCard {
    settled: fn() -> Option<u64>,
    free: u64,
    told: std::cell::RefCell<Vec<u64>>,
}

impl SmallCard {
    #[cfg(feature = "cuda")]
    fn from_environment() -> Result<Option<Self>, String> {
        let free = core_llm::operational_memory_override().map_err(|e| e.to_string())?;
        Ok(free.map(|free| Self {
            settled: cuda_memory::settled_tensor_bytes,
            free,
            told: vec![free].into(),
        }))
    }

    #[cfg(feature = "cuda")]
    fn before_request(&self) {
        let held = (self.settled)().unwrap_or(u64::MAX);
        let free = self.free.saturating_sub(held);
        std::env::set_var(core_llm::AVAILABLE_MEMORY_OVERRIDE, free.to_string());
        self.told.borrow_mut().push(free);
    }
}

/// An optional draft model or single block draft to load beside the target (`LoadSpec::draft_source`).
const DRAFT: &str = "RUN_CONVERSATIONS_DRAFT";

/// An optional dedicated block draft (e.g. DFlash2) to load beside the target (`LoadSpec::block_draft_source`).
const BLOCK_DRAFT: &str = "RUN_CONVERSATIONS_BLOCK_DRAFT";

fn load_spec(snapshot: &str) -> LoadSpec {
    let mut spec = LoadSpec::dense(snapshot);
    spec.draft_source = std::env::var(DRAFT).ok().filter(|v| !v.is_empty());
    spec.block_draft_source = std::env::var(BLOCK_DRAFT).ok().filter(|v| !v.is_empty());
    spec
}

/// Run a guarded optimized chat's actual image requests at the workspace its own provider
/// requires after freeing the encoder. The external CUDA holder stays active across the run.
struct VisionAdmission<'a> {
    provider: &'a dyn TextLlm,
    vision_loaded: &'a dyn Fn() -> Option<bool>,
    card: &'a SmallCard,
    probes: Vec<serde_json::Value>,
}

impl ConversationRequestGuard for VisionAdmission<'_> {
    fn run<T>(
        &mut self,
        request: &TextLlmRequest,
        observe: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        if !request
            .messages
            .iter()
            .any(|m| m.has_image() || m.has_video())
        {
            let settled = (self.card.settled)().ok_or("missing settled CUDA allocation")?;
            let residual = self.card.free.saturating_sub(settled);
            self.card.told.borrow_mut().push(residual);
            return qwen4_lora::load_with_budget(Some(residual), observe);
        }
        let index = self.card.told.borrow().len() - 1;
        let loaded = || (self.vision_loaded)().ok_or("missing vision tower");
        let before = loaded()?;
        let mut events = 0;
        let probe = qwen4_lora::load_with_budget(Some(1), || {
            self.provider.generate(request, &mut |_| events += 1)
        });
        let refused = match probe {
            Err(Error::RequestResourceExhausted(refused)) => refused,
            Err(error) => {
                return Err(format!(
                    "request {index} returned the wrong probe error: {error}"
                ))
            }
            Ok(_) => return Err(format!("request {index} ran under the one-byte probe")),
        };
        let after = loaded()?;
        if events != 0
            || after != before
            || refused.available_bytes != 1
            || refused.required_bytes <= 1
        {
            return Err(format!("request {index} changed state or produced invalid one-byte refusal: {refused}, events={events}, tower={before}->{after}"));
        }
        let settled = (self.card.settled)().ok_or("missing settled CUDA allocation")?;
        let residual = self.card.free.saturating_sub(settled);
        if refused.required_bytes > residual {
            return Err(format!(
                "request {index} requires {} bytes with only {residual} guarded bytes free",
                refused.required_bytes
            ));
        }
        self.card.told.borrow_mut().push(refused.required_bytes);
        let reply = qwen4_lora::load_with_budget(Some(refused.required_bytes), observe)?;
        let retained = loaded()?;
        self.probes.push(json!({
            "request_index": index,
            "probe_available_bytes": refused.available_bytes,
            "probe_error": "request_resource_exhausted",
            "probe_stream_events": events,
            "required_bytes": refused.required_bytes,
            "settled_tensor_bytes": settled,
            "physical_residual_bytes": residual,
            "vision_loaded_before_probe": before,
            "vision_loaded_after_probe": after,
            "vision_loaded_after_request": retained
        }));
        if retained {
            return Err(format!(
                "native media request {index} retained its vision encoder"
            ));
        }
        Ok(reply)
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["glimmer-anchor", request, scenario, record] => {
            glimmer_memory::require_terminal_dispatch()?;
            let anchor = glimmer_memory::Anchor::read(request.as_ref(), core_llm::DecodeBackend::CandleCuda)?;
            run_anchor(&anchor.spec, scenario.as_ref(), record.as_ref(), false, Some(&anchor)).map(|_| ())
        }
        ["estimate", snapshot] => {
            println!("{}", estimate(&load_spec(snapshot))?);
            Ok(())
        }
        ["run", snapshot, scenario, record] => {
            run(
                &load_spec(snapshot),
                scenario.as_ref(),
                record.as_ref(),
                false,
            )
            .map(|_| ())
        }
        ["run", snapshot, scenario, record, reference, output] => {
            let provider = run(
                &load_spec(snapshot),
                scenario.as_ref(),
                record.as_ref(),
                false,
            )?;
            run_reference_sequence(
                &|request, continuation, on_row| {
                    sequence(&provider, request, continuation, on_row)
                },
                scenario.as_ref(),
                reference.as_ref(),
                output.as_ref(),
            )
        }
        ["lora-estimate", snapshot, adapter, digest] => {
            println!(
                "{}",
                estimate(&qwen4_lora::adapted_spec(snapshot, adapter, digest))?
            );
            Ok(())
        }
        ["lora-qualify", snapshot, adapter, digest, scenario, record] => {
            qualify(snapshot, adapter, digest, scenario.as_ref(), record.as_ref())
        }
        ["lora-anchor", snapshot, adapter, digest, scenario, record] => {
            measure_optimized(snapshot, adapter, digest, scenario.as_ref(), record.as_ref())
        }
        ["profile", snapshot, output] => profile(&load_spec(snapshot), output.as_ref()),
        ["table-failure", snapshot, second, output] => core_llm_testkit::run_table_failure(
            &|path| {
                LlamaProvider::load(&LoadSpec::dense(path.to_string_lossy()))
                    .map(|provider| Box::new(provider) as Box<dyn TextLlm>)
                    .map_err(|e| e.to_string())
            },
            &|| (),
            snapshot.as_ref(),
            second.as_ref(),
            output.as_ref(),
        ),
        _ => Err("usage: run_conversations glimmer-anchor <request.json> <scenario.json> <record.json> | estimate <snapshot> | run <snapshot> <scenario.json> <record.json> [<reference dir> <output dir>] | lora-estimate <snapshot> <adapter> <digest> | lora-anchor <snapshot> <adapter> <digest> <scenario> <record> | lora-qualify <snapshot> <adapter> <digest> <scenario> <record> | profile <snapshot> <profile.json> | table-failure <snapshot> <second snapshot> <record.json>".into()),
    }
}

fn qualify(
    snapshot: &str,
    adapter: &str,
    digest: &str,
    scenario: &Path,
    record: &Path,
) -> Result<(), String> {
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
        || (),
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
        || (),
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

#[cfg(feature = "cuda")]
fn glimmer_cuda_device(provider: &LlamaProvider) -> Result<serde_json::Value, String> {
    use std::fmt::Write;
    let devices = provider.devices();
    let [device] = devices.as_slice() else {
        return Err("Glimmer anchor requires exactly one accelerator".into());
    };
    let candle_core::DeviceLocation::Cuda { gpu_id } = device.location() else {
        return Err("Glimmer CUDA anchor did not load on CUDA".into());
    };
    let cuda = device.as_cuda_device().map_err(|err| err.to_string())?;
    let context = cuda.cuda_stream().context().clone();
    let mut uuid = String::from("GPU-");
    for (i, byte) in context
        .uuid()
        .map_err(|err| err.to_string())?
        .bytes
        .into_iter()
        .enumerate()
    {
        if [4, 6, 8, 10].contains(&i) {
            uuid.push('-');
        }
        write!(&mut uuid, "{:02x}", byte as u8).map_err(|err| err.to_string())?;
    }
    let visibility = std::env::var("CUDA_VISIBLE_DEVICES").map_err(|err| err.to_string())?;
    if gpu_id != 0 || uuid != visibility {
        return Err("actual Glimmer CUDA device differs from the guarded UUID".into());
    }
    Ok(
        json!({"ordinal": gpu_id, "uuid": uuid, "visibility": visibility,
        "compute_capability": context.compute_capability().map_err(|err| err.to_string())?}),
    )
}

fn estimate_glimmer(anchor: &glimmer_memory::Anchor) -> Result<serde_json::Value, String> {
    LlamaProvider::glimmer_load_memory_estimate(&anchor.spec, anchor.mode, cfg!(feature = "cuda"))
        .map(estimate_json)
        .map_err(|e| e.to_string())
}

fn estimate(spec: &LoadSpec) -> Result<serde_json::Value, String> {
    LlamaProvider::load_memory_estimate(spec, cfg!(feature = "cuda"))
        .map(estimate_json)
        .map_err(|e| e.to_string())
}

fn estimate_json(e: candle_llm::LoadMemoryEstimate) -> serde_json::Value {
    json!({
        "payload_bytes": e.payload_bytes,
        "host_required_bytes": e.host_required_bytes,
        "device_required_bytes": e.device_required_bytes,
        "prefix_cache_bytes": e.prefix_cache_bytes,
    })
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
    #[cfg(feature = "cuda")]
    let small_card = SmallCard::from_environment()?;
    #[cfg(not(feature = "cuda"))]
    let small_card: Option<SmallCard> = None;
    // Called right before each request.
    #[cfg(feature = "cuda")]
    let reset = || {
        if let Some(card) = small_card.as_ref().filter(|_| !optimized) {
            card.before_request();
        }
        high_water::reset();
    };
    #[cfg(feature = "cuda")]
    let memory = {
        high_water::start();
        Some(core_llm_testkit::BenchMemory {
            source: "cuda_allocators_in_use",
            used: &high_water::live,
            peak: Some((&reset, &high_water::read)),
        })
    };
    #[cfg(not(feature = "cuda"))]
    let memory: Option<core_llm_testkit::BenchMemory<'_>> = None;
    let used = || memory.as_ref().and_then(|m| (m.used)());
    let peak = || memory.as_ref().and_then(|m| m.peak).and_then(|p| (p.1)());

    let mut header = Map::new();
    header.insert("backend".into(), json!("candle"));
    let estimate = match anchor {
        Some(anchor) => estimate_glimmer(anchor)?,
        None => estimate(spec)?,
    };
    let physical = core_llm::operational_memory_override().map_err(|error| error.to_string())?;
    let budget = if optimized {
        let full = estimate["device_required_bytes"]
            .as_u64()
            .ok_or("missing estimated native load bytes")?;
        Some(qwen4_lora::optimized_load_budget(full, physical)?)
    } else {
        physical
    };
    header.insert("load_estimate".into(), estimate);
    header.insert("load_admission_cap_bytes".into(), json!(budget));
    header.insert("physical_admission_cap_bytes".into(), json!(physical));
    header.insert("device_bytes_before_load".into(), json!(used()));
    #[cfg(feature = "cuda")]
    header.insert(
        "driver_used_bytes_before_load".into(),
        json!(cuda_memory::cuda_used_and_live_bytes().map(|(used, _)| used)),
    );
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
    header.insert("device_bytes_after_load".into(), json!(used()));
    header.insert("device_bytes_load_peak".into(), json!(peak()));
    header.insert("provider".into(), json!(provider.descriptor().id));
    header.insert("family".into(), json!(provider.descriptor().family));
    if let Some(anchor) = anchor {
        header.insert(
            "glimmer_draft_max_depth".into(),
            json!(anchor.proposer_depth(&provider.descriptor().capabilities)?),
        );
        #[cfg(feature = "cuda")]
        header.insert(
            "glimmer_cuda_device".into(),
            glimmer_cuda_device(&provider)?,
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

    #[cfg(feature = "cuda")]
    header.insert(
        "driver_used_bytes_after_load".into(),
        json!(cuda_memory::cuda_used_and_live_bytes().map(|(used, _)| used)),
    );
    let mut document = if let Some(card) = small_card.as_ref().filter(|_| optimized) {
        let mut guard = VisionAdmission {
            provider: &provider,
            vision_loaded: &|| provider.vision_encoder_loaded(),
            card,
            probes: Vec::new(),
        };
        let mut document = core_llm_testkit::conversations::run_conversations_with_guard(
            &provider,
            scenario,
            record,
            header,
            memory.as_ref(),
            &mut guard,
        )?;
        document["vision_admission_probes"] = json!(guard.probes);
        document
    } else if let Some(mut anchor) = anchor {
        core_llm_testkit::conversations::run_conversations_with_guard(
            &provider,
            scenario,
            record,
            header,
            memory.as_ref(),
            &mut anchor,
        )?
    } else {
        core_llm_testkit::run_conversations(&provider, scenario, record, header, memory.as_ref())?
    };
    document["token_embedding_on_host"] = json!(provider
        .qwen35_model()
        .map(|model| model.token_embedding_device().is_cpu()));
    document["vision_encoder_loaded_at_the_end"] = json!(provider.vision_encoder_loaded());
    #[cfg(feature = "cuda")]
    {
        document["driver_used_bytes_peak"] = json!(high_water::used_peak());
        document["last_request_pool_reserved_bytes_peak"] = json!(high_water::pool_reserved());
        document["admission_told_bytes"] =
            json!(small_card.as_ref().map(|card| card.told.borrow().clone()));
    }
    if let Some(anchor) = anchor {
        document["glimmer_committed"] = anchor.committed(
            provider.stream_observation().map(|s| s.as_ref()),
            provider.vision_encoder_loaded(),
            provider.prefix_cache_resident_bytes(),
        )?;
    }
    std::fs::write(record, document.to_string())
        .map_err(|e| format!("write {}: {e}", record.display()))?;
    println!("wrote {}", record.display());
    Ok(provider)
}

/// Tokens generated per request of [`profile`].
const PROFILED_TOKENS: u32 = 96;

/// Time the parts of a decode step, plain and with the loaded model's drafts. The first passes repeat
/// one request, which an earlier one has put in memory: unprofiled as the model is served, then with
/// each part timed as the host issues it, then with the device drained around each part. The next two
/// each tell of something else, so a lookup table's rows are read from the disk, as in a first reply.
/// The "long context" passes repeat a request of about 34,000 tokens, the context and reply budget of
/// the acceptance chat. The "large reply budget" passes ask the short question again and allow the
/// longest reply that the context and the card do, to within an eighth, and stop after
/// [`PROFILED_TOKENS`]: a step works over what its position needs, so they take as long as the short
/// ones.
fn profile(spec: &LoadSpec, output: &Path) -> Result<(), String> {
    let provider = LlamaProvider::load(spec).map_err(|e| format!("load: {e}"))?;
    let context = provider.descriptor().capabilities.max_context_tokens;
    let log = |days: usize| log(days.min(context / 80));
    let (short, long) = (log(150), log(2500));
    let repeated = "Continue the log for the next twenty days in the same form.";
    // Another keeper and number per run and pass, so that no earlier reply read these rows.
    let mut number = std::time::UNIX_EPOCH
        .elapsed()
        .map_or(0, |t| t.subsec_nanos());
    let mut unseen = || {
        number = number.wrapping_mul(48_271).wrapping_add(11) % 999_983;
        let name: String = (0..4)
            .map(|at| {
                [
                    "ka", "ro", "vel", "shu", "min", "tor", "ey", "dru", "bo", "zan",
                ][(number / 10u32.pow(at) % 10) as usize]
            })
            .collect();
        format!(
            "Tell a story about the keeper {name} and what {name} found in crate {number}. Use \
             unusual words."
        )
    };
    let mut passes = Vec::new();
    let mtp = SpeculativeProposer::Mtp;
    let loaded = provider.descriptor().capabilities.proposer(mtp).is_some();
    let drafts = loaded.then_some(Speculative::proposer(mtp, 3));
    let mut short_tokens = 0;
    for speculative in std::iter::once(Speculative::Off).chain(drafts) {
        // The first request compiles kernels, and the first of the long ones reads its prompt.
        for (pass, log, timing) in [
            ("warm-up", &short, None),
            ("as served", &short, None),
            ("issue", &short, Some(StepTiming::Issue)),
            ("device", &short, Some(StepTiming::Device)),
            ("new text, as served", &short, None),
            ("new text, issue", &short, Some(StepTiming::Issue)),
            ("long context, warm-up", &long, None),
            ("long context, as served", &long, None),
            ("long context, device", &long, Some(StepTiming::Device)),
            ("large reply budget, as served", &short, None),
            (
                "large reply budget, device",
                &short,
                Some(StepTiming::Device),
            ),
        ] {
            let question = match pass.starts_with("new text") {
                true => unseen(),
                false => repeated.into(),
            };
            let large = pass.starts_with("large reply budget");
            let mut max_new_tokens = match large {
                // Drafts need room past the reply.
                true => (context - short_tokens - MAX_DEVICE_STEP_TOKENS) as u32,
                false => PROFILED_TOKENS,
            };
            // The lookup table's reads in the request: their time and number (SW-7389).
            let (reply, steps, table_reads) = loop {
                let request = TextLlmRequest {
                    sampling: Sampling::greedy(),
                    seed: Some(0),
                    thinking: ThinkingMode::Disabled,
                    speculative: Some(speculative),
                    ..TextLlmRequest::new(
                        vec![Message::text(Role::User, format!("{log}\n{question}"))],
                        max_new_tokens,
                    )
                };
                if let Some(timing) = timing {
                    step_profile::start(timing);
                }
                let mut read = 0;
                let table_before = core_llm::qwen4::table_read_totals();
                let reply = provider.generate(&request, &mut |event| {
                    read += u32::from(matches!(event, StreamEvent::Token { .. }));
                    if large && read == PROFILED_TOKENS {
                        request.cancel.cancel();
                    }
                });
                let table_after = core_llm::qwen4::table_read_totals();
                let table_reads = (
                    table_after.0 - table_before.0,
                    table_after.1 - table_before.1,
                );
                let steps = step_profile::finish();
                // Not admitted, or only without the head.
                let refused = match &reply {
                    Err(Error::RequestResourceExhausted(_)) => true,
                    Ok(reply) => reply.decode.as_ref().is_some_and(|report| {
                        let withheld = |reason: &String| reason == core_llm::MTP_NOT_ADMITTED;
                        report.fallbacks.iter().any(withheld)
                    }),
                    Err(_) => false,
                };
                if !(large && refused && max_new_tokens > PROFILED_TOKENS) {
                    let reply = reply.map_err(|e| format!("{speculative:?} {pass}: {e}"))?;
                    break (reply, steps, table_reads);
                }
                max_new_tokens = (max_new_tokens / 8 * 7).max(PROFILED_TOKENS);
            };
            if pass == "as served" {
                short_tokens = reply.usage.prompt_tokens as usize;
            }
            let decode_seconds = reply.timings.map(|t| t.decode.as_secs_f64());
            let per_step =
                |time: std::time::Duration| time.as_secs_f64() * 1e3 / steps.steps.max(1) as f64;
            let mut parts: Vec<_> = steps.parts.iter().collect();
            parts.sort_by_key(|(_, (time, _))| std::cmp::Reverse(*time));
            println!(
                "{speculative:?}, {pass}: {} prompt tokens, {} generated of at most {max_new_tokens}, decode {decode_seconds:?} s, {} table reads in {:.1} ms",
                reply.usage.prompt_tokens, reply.usage.generated_tokens, table_reads.1,
                table_reads.0.as_secs_f64() * 1e3
            );
            if timing.is_some() {
                println!(
                    "  {} steps, {:.2} ms each, {:.2} ms between two",
                    steps.steps,
                    per_step(steps.in_steps),
                    per_step(steps.between_steps)
                );
                for (name, (time, runs)) in &parts {
                    println!("  {:8.2} ms {runs:6} runs  {name}", per_step(*time));
                }
            }
            #[cfg(feature = "cuda")]
            let graphs = cuda_memory::graph_high_water_bytes();
            #[cfg(not(feature = "cuda"))]
            let graphs = None::<u64>;
            passes.push(json!({
                "speculative": format!("{speculative:?}"),
                "graph_high_water_bytes": graphs,
                "pass": pass,
                "prompt_tokens": reply.usage.prompt_tokens,
                "generated_tokens": reply.usage.generated_tokens,
                "max_new_tokens": max_new_tokens,
                "decode_seconds": decode_seconds,
                "table_read_ms": table_reads.0.as_secs_f64() * 1e3,
                "table_reads": table_reads.1,
                "decode": provider.last_decode_record().map(|r| format!("{r:?}")),
                "steps": steps.steps,
                "step_ms": per_step(steps.in_steps),
                "between_steps_ms": per_step(steps.between_steps),
                "parts": parts
                    .iter()
                    .map(|(name, (time, runs))| {
                        json!({"part": name, "ms_per_step": per_step(*time), "runs": runs})
                    })
                    .collect::<Vec<_>>(),
            }));
        }
    }
    let document = json!({
        "small_kernel_us": small_kernel().map_err(|e| e.to_string())?,
        "passes": passes,
        "short_replies": short_replies(&provider, [log(150), log(1750)])?,
        "next_turns": next_turns(&provider, [log(150), log(1750)])?,
    });
    let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
    std::fs::write(output, text + "\n").map_err(|e| format!("write {}: {e}", output.display()))?;
    println!("small kernel: {}", document["small_kernel_us"]);
    Ok(())
}

/// A log of `days` lines, about 14 tokens each.
fn log(days: usize) -> String {
    (1..=days)
        .map(|day| format!("Day {day}: the lamp burned {} hours.\n", day * 7 % 13))
        .collect()
}

/// Tokens of a short reply that are timed, from the first on. A few more are asked for, so that the
/// last steps may draft as far as the others.
const SHORT_REPLY: usize = 64;

/// Short replies as the apps ask for them, sampled, over each of the `logs`: three conversations of two
/// replies, without drafts and with the ones `auto` chooses. What went before the first token is told
/// apart from the decoding, and each recorded [`Event`] is kept.
fn short_replies(
    provider: &LlamaProvider,
    logs: [String; 2],
) -> Result<Vec<serde_json::Value>, String> {
    // The first reply of a conversation copies some of its prompt and the second one does not.
    let questions = [
        "Which days were the brightest? Name ten of them as they stand in the log, then say what they have in common.",
        "Tell a story of about two hundred words about the keeper on one of these days.",
    ];
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let mut replies = Vec::new();
    for log in &logs {
        for speculative in [Speculative::Off, Speculative::Auto] {
            for seed in 0..3 {
                let mut messages = Vec::new();
                for (reply, question) in questions.iter().enumerate() {
                    let text = match reply {
                        0 => format!("{log}\n{question}"),
                        _ => question.to_string(),
                    };
                    messages.push(Message::text(Role::User, text));
                    let request = TextLlmRequest {
                        sampling: Sampling {
                            temperature: 1.0,
                            top_p: 0.95,
                            top_k: 20,
                            ..Sampling::greedy()
                        },
                        seed: Some(seed),
                        thinking: ThinkingMode::Disabled,
                        speculative: Some(speculative),
                        ..TextLlmRequest::new(messages.clone(), SHORT_REPLY as u32 + 8)
                    };
                    let started = Instant::now();
                    step_profile::start_events();
                    let mut tokens = Vec::new();
                    let output = provider.generate(&request, &mut |event| {
                        if matches!(event, StreamEvent::Token { .. }) {
                            tokens.push(started.elapsed());
                        }
                    });
                    let events = step_profile::finish_events();
                    let output =
                        output.map_err(|e| format!("{speculative:?}, short reply {reply}: {e}"))?;
                    tokens.truncate(SHORT_REPLY);
                    let first = tokens.first().copied().unwrap_or_default();
                    let last = tokens.last().copied().unwrap_or(first);
                    // Not a number for a reply of one token, and so null in the file.
                    let per_second =
                        tokens.len().saturating_sub(1) as f64 / (last - first).as_secs_f64();
                    println!(
                        "{speculative:?}, short reply {} of conversation {seed}: {} prompt tokens, first token after {:.0} ms, {} tokens in {:.0} ms, {per_second:.1} tok/s",
                        reply + 1,
                        output.usage.prompt_tokens,
                        ms(first),
                        tokens.len(),
                        ms(last - first),
                    );
                    let part = |from: Duration, to: Duration| {
                        let mut sums = BTreeMap::<_, (Duration, u64)>::new();
                        for e in events.iter().filter(|e| (from..to).contains(&e.at)) {
                            let sum = sums.entry((e.what, e.tokens)).or_default();
                            *sum = (sum.0 + e.took, sum.1 + 1);
                        }
                        let mut sums: Vec<_> = sums.into_iter().collect();
                        sums.sort_by_key(|(_, (took, _))| std::cmp::Reverse(*took));
                        sums.iter()
                            .map(|((what, tokens), (took, runs))| {
                                println!("  {:8.2} ms {runs:5} runs  {what}, {tokens} tokens", ms(*took));
                                json!({"what": what, "tokens": tokens, "ms": ms(*took), "runs": runs})
                            })
                            .collect::<Vec<_>>()
                    };
                    replies.push(json!({
                        "speculative": format!("{speculative:?}"),
                        "conversation": seed,
                        "reply": reply + 1,
                        "prompt_tokens": output.usage.prompt_tokens,
                        "first_token_ms": ms(first),
                        "tokens": tokens.len(),
                        "ms": ms(last - first),
                        "tokens_per_second": per_second,
                        "before_the_first_token": part(Duration::ZERO, first),
                        "decoding": part(first, last),
                        "events": events
                            .iter()
                            .map(|Event { what, tokens, at, took }| {
                                json!([ms(*at), ms(*took), what, tokens])
                            })
                            .collect::<Vec<_>>(),
                        "decode": provider.last_decode_record().map(|r| format!("{r:?}")),
                    }));
                    messages.push(Message::text(Role::Assistant, output.text));
                }
            }
        }
    }
    Ok(replies)
}

/// How long a conversation's next turns take to their first token, by how much they add to each of the
/// `logs`: with the experts run by the indexed kernels, which take up to a token per expert, and one by
/// one. Every turn should read only what it adds.
fn next_turns(
    provider: &LlamaProvider,
    logs: [String; 2],
) -> Result<Vec<serde_json::Value>, String> {
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let mut turns = Vec::new();
    for text in logs {
        let mut messages = vec![Message::text(Role::User, text)];
        // The first turn reads the log, and the next two compile what the others use.
        for (turn, (days, grouped)) in [(0, false), (7, false), (7, true)]
            .into_iter()
            .chain(
                [2, 7, 16]
                    .into_iter()
                    .flat_map(|days| [false, true, false, true].map(|grouped| (days, grouped))),
            )
            .enumerate()
        {
            if turn > 0 {
                messages.push(Message::text(Role::User, log(days)));
            }
            let request = TextLlmRequest {
                sampling: Sampling::greedy(),
                thinking: ThinkingMode::Disabled,
                speculative: Some(Speculative::Off),
                ..TextLlmRequest::new(messages.clone(), 1)
            };
            let started = Instant::now();
            step_profile::start_events();
            let mut first = None;
            let mut generate = || {
                provider.generate(&request, &mut |event| {
                    if matches!(event, StreamEvent::Token { .. }) {
                        first.get_or_insert_with(|| started.elapsed());
                    }
                })
            };
            let output = match grouped {
                true => with_grouped_dispatch(generate),
                false => generate(),
            };
            let events = step_profile::finish_events();
            let output = output.map_err(|e| format!("turn {turn}: {e}"))?;
            let cached = output.decode.as_ref().map_or(0, |d| d.prefix_hit_tokens);
            let prompt = u64::from(output.usage.prompt_tokens);
            let first = ms(first.unwrap_or_default());
            let encoded = events.iter().find(|e| e.what == "allocate the sequence");
            let encoded = encoded.map(|e| ms(e.at));
            let experts = if grouped { "one by one" } else { "indexed" };
            println!(
                "turn {turn}, experts {experts}: {prompt} prompt tokens, {} read, first token after {first:.0} ms, {encoded:.0?} of them before the model ran",
                prompt - cached
            );
            turns.push(json!({
                "turn": turn,
                "experts": experts,
                "prompt_tokens": prompt,
                "read_tokens": prompt - cached,
                "first_token_ms": first,
                "before_the_model_ran_ms": encoded,
            }));
            messages.push(Message::text(Role::Assistant, output.text));
        }
    }
    Ok(turns)
}

/// What one operation on a single value costs: the host's time to issue it, and the time until the
/// device has finished them all, per operation.
fn small_kernel() -> candle_llm::Result<serde_json::Value> {
    const RUNS: usize = 4_000;
    let device = candle_llm::select_device()?;
    let mut x = candle_core::Tensor::ones(1, candle_core::DType::F32, &device)?;
    for _ in 0..16 {
        x = x.affine(1.0, 1.0)?;
    }
    device.synchronize()?;
    let started = Instant::now();
    for _ in 0..RUNS {
        x = x.affine(1.0, 1.0)?;
    }
    let issued = started.elapsed();
    device.synchronize()?;
    let us = |time: std::time::Duration| time.as_secs_f64() * 1e6 / RUNS as f64;
    Ok(json!({"issue": us(issued), "finished": us(started.elapsed())}))
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    #[test]
    fn vision_pressure_prices_inherited_images_without_exceeding_the_card() {
        struct Refusal;
        impl TextLlm for Refusal {
            fn descriptor(&self) -> &core_llm::TextLlmDescriptor {
                unreachable!()
            }
            fn validate(&self, _: &TextLlmRequest) -> core_llm::Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                request: &TextLlmRequest,
                _: &mut dyn FnMut(StreamEvent),
            ) -> core_llm::Result<core_llm::TextLlmOutput> {
                assert_eq!(core_llm::operational_memory_override()?, Some(1));
                Err(Error::RequestResourceExhausted(
                    core_llm::RequestResourceExhausted {
                        mid_request: false,
                        available_bytes: 1,
                        required_bytes: 50,
                        prompt_tokens: 4,
                        max_new_tokens: request.max_new_tokens,
                        max_context_tokens: 128,
                    },
                ))
            }
        }
        let image = Message {
            content: vec![core_llm::Content::Image(
                core_llm::ImageRef::new(1, 1, vec![0; 3]).unwrap(),
            )],
            ..Message::text(Role::User, "")
        };
        let request = TextLlmRequest::new(vec![image, Message::text(Role::User, "as JSON")], 12);
        let text = TextLlmRequest::new(vec![Message::text(Role::User, "tool")], 12);
        // The outer guard restores the process-wide test override even on an unwinding assertion.
        qwen4_lora::load_with_budget(Some(100), || -> Result<(), String> {
            for (physical, fits) in [(100, true), (89, false)] {
                let card = SmallCard { free: physical, settled: || Some(40), told: vec![physical].into() };
                let loaded = std::cell::Cell::new(false);
                let mut guard = VisionAdmission {
                    provider: &Refusal, vision_loaded: &|| Some(loaded.get()), card: &card, probes: Vec::new()
                };
                guard.run(&text, || Ok(()))?;
                assert!(guard.probes.is_empty());
                let admission = guard.run(&request, || {
                    assert_eq!(core_llm::operational_memory_override().unwrap(), Some(50));
                    Ok(())
                });
                assert_eq!(core_llm::operational_memory_override().unwrap(), Some(100));
                if fits {
                    admission?;
                    assert_eq!(guard.probes[0], json!({
                        "request_index": 1, "probe_available_bytes": 1, "probe_error": "request_resource_exhausted",
                        "probe_stream_events": 0, "required_bytes": 50, "settled_tensor_bytes": 40, "physical_residual_bytes": 60,
                        "vision_loaded_before_probe": false, "vision_loaded_after_probe": false, "vision_loaded_after_request": false
                    }));
                    assert_eq!(*card.told.borrow(), [100, 60, 50]);
                    assert!(guard.run(&request, || { loaded.set(true); Ok(()) }).is_err());
                    assert_eq!(guard.probes[1]["vision_loaded_after_request"], true);
                } else {
                    assert!(admission.is_err());
                    assert!(guard.probes.is_empty());
                    assert_eq!(*card.told.borrow(), [89, 49]);
                }
            }
            Ok(())
        }).unwrap();
    }
}
