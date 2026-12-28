//! External consumer. No provider internals or proof-only runtime features.
use runtime::core_llm::{
    adapter::LlmAdapterSpec,
    glimmer::{
        self,
        int4::Execution,
        source::{Kv, Mode, Package},
    },
    Content, DecodeBackend, FinishReason, ImageRef, LoadSpec, Message, ModelRequirements,
    ReasoningEffort, Role, Sampling, Speculative, StreamEvent, TextLlm, TextLlmOutput,
    TextLlmRequest, Tokenizer, ToolCallCompletion, ToolSpec, VideoRef,
};
use serde_json::{json, Value};
use std::{env, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const RESULT: &str = "cobalt-5827";

// Read the active accelerator inside the synchronous generation callback.
// Neither probe selects a device or creates a context.
#[cfg(target_os = "macos")]
fn accelerator() -> Result<Value> {
    let stream = mlx_probe::Stream::task_local_or_default();
    let active = mlx_probe::memory::get_active_memory();
    if !matches!(stream.get_device()?.get_type()?, mlx_probe::DeviceType::Gpu) || active == 0 {
        return Err("no active Metal allocation on the generation stream".into());
    }
    Ok(
        json!({"backend":"mlx", "device":"metal", "active_bytes":active,
              "peak_bytes":mlx_probe::memory::get_peak_memory()}),
    )
}

#[cfg(target_os = "windows")]
fn accelerator() -> Result<Value> {
    use cudarc::driver::{
        result::device,
        sys::{self, CUdevice_attribute as Attr},
    };
    let mut ordinal = -1;
    // SAFETY: the output pointer is valid. Absence of a current context fails here.
    unsafe { sys::cuCtxGetDevice(&mut ordinal).result()? };
    let dev = device::get(0)?;
    if ordinal != dev {
        return Err("unexpected CUDA context".into());
    }
    // SAFETY: dev is the live device returned by the driver above.
    let cc = unsafe {
        [
            device::get_attribute(dev, Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            device::get_attribute(dev, Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ]
    };
    Ok(
        json!({"backend":"candle-cuda", "device":"cuda:0", "compute_capability":cc,
              "uuid":env::var("CUDA_VISIBLE_DEVICES")?}),
    )
}

fn reply(
    model: &dyn TextLlm,
    tokenizer: &Tokenizer,
    req: &TextLlmRequest,
) -> Result<(TextLlmOutput, Value)> {
    let prompt = glimmer::Chat::for_request(req)?.encode(req, tokenizer)?;
    let count = |id| prompt.ids.iter().filter(|&&i| i == id).count();
    let image = count(glimmer::IMAGE_TOKEN_ID);
    let video = count(glimmer::VIDEO_TOKEN_ID);
    if prompt.media.len() != 2
        || image == 0
        || video == 0
        || prompt.ids.len() + req.max_new_tokens as usize > 8192
    {
        return Err("missing or oversized multimodal prompt".into());
    }
    model.validate(req)?;
    let mut device = None;
    let mut completed = 0;
    let strict = model.generate_with_strict_tool_completion(req, &mut |event| {
        // Tool-only replies may emit no visible token before Done.
        if device.is_none() {
            device = Some(accelerator());
        }
        if matches!(
            event,
            StreamEvent::Done {
                finish_reason: FinishReason::Stop,
                ..
            }
        ) {
            completed += 1;
        }
    })?;
    let device = device.ok_or("no accelerator observation")??;
    let out = strict.output;
    if completed != 1
        || strict.tool_completion != ToolCallCompletion::Complete
        || out.finish_reason != Some(FinishReason::Stop)
        || out.usage.prompt_tokens as usize != prompt.ids.len()
        || out.usage.generated_tokens == 0
        || out.assistant_messages.is_empty()
    {
        return Err("incomplete ATEM response or mismatched multimodal usage".into());
    }
    let decode = out.decode.as_ref().ok_or("missing decode telemetry")?;
    if decode.target_forwards == 0
        || decode.proposer.label() != "none"
        || decode.proposed_tokens != 0
        || decode.draft.is_some()
        || !decode.fallbacks.is_empty()
    {
        return Err("unexpected speculative execution or fallback".into());
    }
    let execution = json!({
        "path":decode.path,"proposer":decode.proposer.label(),"sampler":decode.sampler_path(),
        "kv_cache":decode.kv_cache,"attention":decode.attention,"graph_path":decode.graph_path,
        "cuda_graphs":decode.cuda_graphs.enabled,"graph_reason":decode.cuda_graphs.fallback_reason,
        "target_forwards":decode.target_forwards,"prefill_forwards":decode.prefill_forwards,
        "fallbacks":decode.fallbacks,"prefix_path":decode.prefix_cache.path,
        "prefix_reason":decode.prefix_cache.reason,"prefix_hit_tokens":decode.prefix_hit_tokens,
        "fused_path":decode.fused_primitives.path,"fused_reason":decode.fused_primitives.reason,
    });
    let record = json!({"decode":execution,"device":device,"prompt_tokens":prompt.ids.len(),"generated_tokens":out.usage.generated_tokens,
        "image_tokens":image,"video_tokens":video,"finish":"stop","tool_completion":"complete",
        "assistant_messages":out.assistant_messages.len(),"text":out.text,
        "calls":out.tool_calls.iter().map(|call|json!({"name":call.name,"arguments":call.arguments})).collect::<Vec<_>>()});
    Ok((out, record))
}

/// Exercise the published jobs before any device work. Zero steps must fail at
/// contract validation, without asking for a grant, fetching a draw or loading.
fn training_contract(engine: DecodeBackend, cases: &Path, output: &Path) -> Result<Value> {
    // The training glob also exports a module named `runtime`.
    use ::runtime::core_llm::{adapter::SafetensorsDType, training::*, Error};
    use ::runtime::llm::glimmer_training;

    glimmer::qualification::require_training(engine)?;
    let invalid = |name: &str| -> Result<NativeTrainingJobSpec> {
        let mut job: NativeTrainingJobSpec = serde_json::from_slice(&fs::read(cases.join(name))?)?;
        job.validate()?;
        job.base
            .check_compatible(&TrainingBaseSpec::official_glimmer())?;
        job.max_steps = 0;
        Ok(job)
    };
    let denied = TrustedRolloutPermissionAuthority::new(|_, _| panic!("unexpected grant lookup"));
    let dataset = SupervisedDatasetBundle {
        schema_version: ROLLOUT_INTERCHANGE_SCHEMA_VERSION.into(),
        producer_repo: String::new(),
        producer_revision: String::new(),
        dataset_manifest_digest: String::new(),
        fixture_digest: String::new(),
        split: DatasetSplitKind::Training,
        permissions: DataPermissionBinding {
            training_authorized: false,
            derived_data_authorized: false,
            destination: TrainingDestinationKind::LocalNativeTraining,
            external_use_approved: false,
            permission_digest: String::new(),
            denied_or_quarantined: true,
        },
        examples: vec![],
    };
    let options = SupervisedJobOptions {
        peft_output_dir: output.with_extension("peft"),
        resume_output_dir: output.with_extension("resume"),
        resume_from: None,
        checkpoint_every_steps: 1,
        export_dtype: SafetensorsDType::F32,
        cancel: TrainingCancelFlag::new(),
    };
    let path = output.with_extension("unavailable");
    let sft = glimmer_training::supervised_job(
        &path,
        &invalid("supervised_job.json")?,
        &dataset,
        &denied,
        &options,
        1,
    );
    let grpo = GrpoJobOptions {
        permission_authority: denied,
        peft_output_dir: options.peft_output_dir,
        resume_output_dir: options.resume_output_dir,
        resume_from: None,
        checkpoint_every_steps: 1,
        export_dtype: SafetensorsDType::F32,
        cancel: TrainingCancelFlag::new(),
        initial_policy_version: "base".into(),
    };
    let update =
        glimmer_training::grpo_update(&path, &invalid("grpo_job.json")?, &grpo, 1, 1, |_, _, _| {
            panic!("unexpected live draw")
        });
    if !matches!(sft, Err(Error::InvalidRequest(reason)) if reason.contains("max_steps"))
        || !matches!(update, Err(Error::InvalidRequest(reason)) if reason.contains("max_steps"))
        || grpo.peft_output_dir.exists()
        || grpo.resume_output_dir.exists()
    {
        return Err("public trainer failed to reject the invalid job before allocation".into());
    }
    Ok(
        json!({"base":TrainingBaseSpec::official_glimmer(), "supervised":"invalid_steps", "grpo":"invalid_steps"}),
    )
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [snapshot, build, adapter, digest, cases, output] = args.as_slice() else {
        return Err("expected SNAPSHOT BUILD ADAPTER DIGEST CASES OUTPUT".into());
    };
    let root = Path::new(snapshot);
    let package = Package::parse(&serde_json::from_slice(&fs::read(
        root.join("config.json"),
    )?)?)?;
    #[cfg(target_os = "macos")]
    let (backend, engine) = ("mlx", DecodeBackend::Mlx);
    #[cfg(target_os = "windows")]
    let (backend, engine) = ("candle", DecodeBackend::CandleCuda);
    let training = training_contract(engine, Path::new(cases), Path::new(output))?;
    // On MLX the default INT4 mode has no recorded adapter result. Every other case runs its default.
    let selected = (backend == "mlx" && build == "int4").then_some(Mode::Int4 {
        activation: Execution::W4A8,
        kv: Kv::Bf16,
    });
    let mode = package.select(engine, selected)?;
    let mut spec = LoadSpec::dense(snapshot);
    spec.prefix_cache_bytes = Some(1 << 30);
    spec.cuda_graphs = Some(false);
    let adapted = match (mode, build.as_str()) {
        (Mode::MlxQ8, "mlx_q8") | (Mode::CandleQ8W8A16, "candle_q8")
            if adapter == "-" && digest == "-" =>
        {
            false
        }
        (
            Mode::Int4 {
                activation: Execution::W4A8,
                ..
            },
            "int4",
        ) => {
            spec = spec.with_adapter_spec(
                LlmAdapterSpec::from_source(adapter)
                    .with_expected_digest(digest)
                    .with_expected_base_model(glimmer::Tier::Int4.repository()),
            );
            true
        }
        _ => return Err("unapproved Glimmer package or adapter".into()),
    };
    let frame = ImageRef::new(112, 112, vec![128; 112 * 112 * 3])?;
    let video = VideoRef::new(vec![frame.clone(), frame.clone()], vec![0., 0.5])?;
    let mut user = Message::user(
        "These are media for record 7. Use lookup once with id 7. After the tool returns, answer with its exact code.",
    );
    user.content.insert(0, Content::Image(frame));
    user.content.insert(1, Content::Video(video));
    let mut req = TextLlmRequest::new(vec![user], 2048);
    req.sampling = Sampling::greedy();
    req.reasoning_effort = Some(ReasoningEffort::Low);
    req.speculative = Some(Speculative::Off);
    req.tools.push(ToolSpec::new(
        "lookup",
        "Return the code for a record.",
        json!({"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}),
    ));
    let tokenizer = glimmer::load_tokenizer(root)?;
    let catalog = runtime::catalog()?;
    let load = || {
        catalog
            .text()
            .load_for_model_with(&spec, &ModelRequirements::from_request(&req))
    };
    // The catalog loads default modes only. Another one goes through the provider's own public loader.
    #[cfg(target_os = "macos")]
    let model: Box<dyn TextLlm> = match selected {
        Some(mode) => Box::new(runtime::llm::LlamaProvider::load_glimmer(&spec, mode)?),
        None => load()?,
    };
    #[cfg(target_os = "windows")]
    let model = load()?;
    let d = model.descriptor();
    let c = &d.capabilities;
    if d.id != format!("{backend}-llama")
        || d.backend != backend
        || d.family != glimmer::MODEL_TYPE
        || !c.supports_tools
        || !c.supports_video
        || !c.supports_vision
        || !c.always_on_reasoning
        || !c.supports_reasoning_effort
        || !c.supports_commentary
        || model
            .adapter_identity()
            .map(|id| id.adapter_digest.as_str())
            != adapted.then_some(digest.as_str())
    {
        return Err("loaded provider, controls or adapter differ from the approved route".into());
    }
    let (base, actual) = model.glimmer_load().ok_or("missing sealed Glimmer load")?;
    let load = model.load_report().ok_or("missing native load report")?;
    if actual != mode
        || base.variant() != package.variant()
        || load.requested.is_some()
        || !load.fallbacks.is_empty()
        || load.prefix_cache_bytes != spec.prefix_cache_bytes
        || load.cuda_graphs == Some(true)
        || load.adapter.as_ref() != model.adapter_identity()
        || load.draft.is_some()
        || load.block_draft.is_some()
    {
        return Err("provider substituted an unqualified load".into());
    }
    let (mode, storage) = match actual {
        Mode::MlxQ8 => ("native-bf16kv", "mlx_q8"),
        Mode::CandleQ8W8A16 => ("w8a16-bf16kv", "ggml"),
        Mode::Int4 {
            activation: Execution::W4A8,
            kv,
        } => (
            if kv == Kv::Bf16 {
                "w4a8-bf16kv"
            } else {
                "w4a8-q4kv"
            },
            if backend == "mlx" {
                "glimmer-int4-w4a8"
            } else {
                "glimmer_int4"
            },
        ),
        _ => return Err("unexpected native Glimmer mode".into()),
    };
    let projection = |p: &runtime::core_llm::ProjectionReport| json!({"kind":p.kind,"count":p.count,"params":p.params,"resident_bytes":p.resident_bytes});
    let mut report = json!({"repository":base.repository(),"revision":base.revision(),
        "config_sha256":base.config_sha256(),"fallbacks":load.fallbacks,"cuda_graphs":load.cuda_graphs});
    match load.projections.as_slice() {
        // V4 retains attention, MLP down and vocabulary head. Each packed
        // gate/up holds only its Q8_0 blocks: 34 bytes for 32 values.
        [dense, packed]
            if actual == Mode::CandleQ8W8A16
                && dense.kind == "dense"
                && dense.count == 313
                && dense.params == 12_686_229_504
                && dense.resident_bytes == 2 * dense.params
                && packed.kind == storage
                && packed.count == 104
                && packed.params == 13_822_328_832
                && packed.resident_bytes == packed.params / 32 * 34 =>
        {
            report["projection"] = projection(packed);
            report["retained"] = projection(dense);
        }
        // MLX v3 keeps both residual writers dense and stores a BF16
        // scale and bias for each 32 affine codes in every other matrix.
        [dense, packed]
            if actual == Mode::MlxQ8
                && dense.kind == "dense"
                && dense.count == 104
                && dense.params == 8_328_839_168
                && dense.resident_bytes == 2 * dense.params
                && packed.kind == storage
                && packed.count == 313
                && packed.params == 18_179_719_168
                && packed.resident_bytes == packed.params + packed.params / 32 * 4 =>
        {
            report["projection"] = projection(packed);
            report["retained"] = projection(dense);
        }
        [packed]
            if matches!(actual, Mode::Int4 { .. })
                && packed.kind == storage
                && packed.count >= 52 * 8 + 1
                && packed.params > 0
                && packed.resident_bytes > 0 =>
        {
            report["projection"] = projection(packed);
        }
        other => {
            return Err(
                format!("incomplete or substituted Glimmer projection census: {other:?}").into(),
            )
        }
    }
    let (first, call) = reply(model.as_ref(), &tokenizer, &req)?;
    if !matches!(first.tool_calls.as_slice(), [call] if call.name == "lookup" && call.arguments.len() == 1
        && call.arguments.get("id") == Some(&json!(7)))
        || first.text.contains(RESULT)
    {
        return Err("expected one complete lookup of record 7".into());
    }
    // Retain the renderer's full ordered continuation, including commentary.
    // The only tool result is a fixed disposable value. Never execute model text.
    req.messages.extend(first.assistant_messages);
    req.messages.push(Message::text(
        Role::Tool,
        json!({"code":RESULT}).to_string(),
    ));
    let (second, continuation) = reply(model.as_ref(), &tokenizer, &req)?;
    if !second.tool_calls.is_empty() || !second.text.contains(RESULT) {
        return Err("model did not return the tool's code".into());
    }
    base.ensure_unchanged()?;
    let origin = base.origin();
    let receipt = json!({"passed":true,"pid":std::process::id(),"provider":d.id,"backend":d.backend,
        "source":{"repository":origin.repository(), "revision":origin.revision()},
        "mode":mode,"family":d.family,"build":base.variant(),"adapter":load.adapter,
        "load":report, "training":training,
        "tokenizer_sha256":glimmer::TOKENIZER_SHA256,"template_sha256":glimmer::TEMPLATE_SHA256,
        "settings":{"reasoning_effort":"low","sampling":"greedy","speculative":"off","max_new_tokens":2048,"prefix_cache_bytes":load.prefix_cache_bytes},
        "call":call,"continuation":continuation});
    fs::write(output, serde_json::to_vec_pretty(&receipt)?)?;
    Ok(())
}
