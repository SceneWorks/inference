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
    let record = json!({"device":device,"prompt_tokens":prompt.ids.len(),"generated_tokens":out.usage.generated_tokens,
        "image_tokens":image,"video_tokens":video,"finish":"stop","tool_completion":"complete",
        "assistant_messages":out.assistant_messages.len(),"text":out.text,
        "calls":out.tool_calls.iter().map(|call|json!({"name":call.name,"arguments":call.arguments})).collect::<Vec<_>>()});
    Ok((out, record))
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [snapshot, build, adapter, digest, output] = args.as_slice() else {
        return Err("expected SNAPSHOT BUILD ADAPTER DIGEST OUTPUT".into());
    };
    let root = Path::new(snapshot);
    let package = Package::parse(&serde_json::from_slice(&fs::read(
        root.join("config.json"),
    )?)?)?;
    #[cfg(target_os = "macos")]
    let (backend, engine) = ("mlx", DecodeBackend::Mlx);
    #[cfg(target_os = "windows")]
    let (backend, engine) = ("candle", DecodeBackend::CandleCuda);
    let mode = package.select(engine, None)?;
    let mut spec = LoadSpec::dense(snapshot);
    spec.prefix_cache_bytes = Some(1 << 30);
    let adapted = match (mode, build.as_str()) {
        (Mode::MlxQ8, "mlx_q8") | (Mode::CandleQ8, "candle_q8")
            if adapter == "-" && digest == "-" =>
        {
            false
        }
        (
            Mode::Int4 {
                activation: Execution::W4A8,
                kv: Kv::Int4,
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
    let model = catalog
        .text()
        .load_for_model_with(&spec, &ModelRequirements::from_request(&req))?;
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
    let origin = package.variant().origin();
    let receipt = json!({"passed":true,"pid":std::process::id(),"provider":d.id,"backend":d.backend,
        "source":{"repository":origin.repository(), "revision":origin.revision()},
        "mode":if adapted { "w4a8-q4kv" } else { "native-bf16kv" },
        "family":d.family,"build":package.variant(),"adapter":model.adapter_identity(),
        "tokenizer_sha256":glimmer::TOKENIZER_SHA256,"template_sha256":glimmer::TEMPLATE_SHA256,
        "settings":{"reasoning_effort":"low","sampling":"greedy","speculative":"off","max_new_tokens":2048,"prefix_cache_bytes":spec.prefix_cache_bytes},
        "call":call,"continuation":continuation});
    fs::write(output, serde_json::to_vec_pretty(&receipt)?)?;
    Ok(())
}
