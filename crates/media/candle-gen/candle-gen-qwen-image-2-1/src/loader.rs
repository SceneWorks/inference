//! Snapshot loaders — the `Qwen/Qwen-Image-2.1` diffusers layout, received as a caller-provisioned
//! local directory (`WeightsSource::Dir`; inference never self-fetches):
//!
//! ```text
//! <root>/
//!   model_index.json
//!   processor/tokenizer.json            (+ tokenizer_config.json, chat_template.jinja, …)
//!   scheduler/scheduler_config.json
//!   text_encoder/config.json + model-*.safetensors   (Qwen3VLForConditionalGeneration)
//!   transformer/config.json + diffusion_pytorch_model-*.safetensors
//!   vae/config.json + diffusion_pytorch_model.safetensors
//! ```
//!
//! Every geometry comes from the component's own `config.json`, so the miniature parity snapshot
//! and the production snapshot go through one code path. Unlike the MLX twin — which loads dense at
//! the on-disk dtype — candle's `VarBuilder` casts on read, so every component is materialized at
//! ONE dtype, [`compute_dtype_on`]: f32 on a CPU device (the parity lane, on every build) and bf16
//! on a CUDA/Metal device for the DiT, the VAE **and the Qwen3-VL text encoder** (language tower +
//! ViT), matching the released checkpoint's own dtype and how upstream runs it. Before sc-24114 the text encoder was read at
//! f32 on every backend, which made the tower's resident footprint 4 B/param on CUDA — ~28 GiB
//! for a component upstream holds at ~14 GiB.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device};
use candle_gen::gen_core::WeightsSource;
use candle_gen::{CandleError as Error, Result};
use gen_core_tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};

use crate::config::ConfigFile;

use crate::config::{
    SavedSigmaSchedule, SchedulerConfig, TextEncoderConfig, TransformerConfig, VaeConfig, Variant,
    VisionConfig,
};
use crate::text_encoder::QwenImage21TextEncoder;
use crate::transformer::QwenImage21Transformer;
use crate::vae::QwenImage21Vae;

/// Prefix of the language tower inside `Qwen3VLForConditionalGeneration` checkpoints.
pub const TEXT_ENCODER_PREFIX: &str = "model.language_model";
/// Prefix of the ViT tower inside `Qwen3VLForConditionalGeneration` checkpoints.
pub const VISION_TOWER_PREFIX: &str = "model.visual";
/// Longest prompt (template included) the tokenizer keeps; upstream never truncates, and the
/// released tokenizer's `model_max_length` is 262144 — this only bounds a pathological prompt.
pub const MAX_PROMPT_TOKENS: usize = 4096;
/// `<|endoftext|>`, the released tokenizer's pad token (unused: prompts are never padded).
const PAD_TOKEN_ID: i32 = 151_643;
/// Error label every loader message carries.
pub(crate) const LABEL: &str = "qwen_image_2_1";

/// The dtype this backend materializes and computes **every** component in: the checkpoint's own
/// bf16 on a GPU backend (CUDA/Metal) — the text encoder included, exactly as upstream's
/// `QwenImage21Pipeline` runs `Qwen3VLForConditionalGeneration` in `torch_dtype=bfloat16` — and f32
/// on CPU (candle's CPU half-precision kernels are slow, and the parity lane wants f32 anyway).
///
/// This is the build's answer for its production device (`candle_gen::default_device`, the GPU on
/// a GPU build) and is what the memory contract prices at. The loaders materialize at
/// [`compute_dtype_on`], which also accounts for the device actually passed in.
pub fn compute_dtype() -> DType {
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        DType::BF16
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        DType::F32
    }
}

/// The dtype every loader materializes a component at on `device`: [`compute_dtype`] on a GPU
/// device, and f32 on a CPU device **on every build**.
///
/// candle's CPU backend has no bf16 matmul (`unsupported dtype BF16 for op matmul`), so a
/// CUDA/Metal build that loads onto `Device::Cpu` must not inherit the GPU's bf16. That is exactly
/// what the committed-snapshot parity tests do when the Windows CUDA packages lane runs them under
/// `--features cuda`. Production always loads onto `candle_gen::default_device()`, which is the GPU
/// on a GPU build, so it still runs at bf16.
pub fn compute_dtype_on(device: &Device) -> DType {
    if device.is_cpu() {
        DType::F32
    } else {
        compute_dtype()
    }
}

/// The snapshot directory behind a spec, or an actionable error for a single-file source.
pub fn snapshot_root(source: &WeightsSource) -> Result<&Path> {
    match source {
        WeightsSource::Dir(p) => Ok(p),
        WeightsSource::File(_) => Err(Error::Msg(
            "qwen_image_2_1 expects a snapshot directory (processor/ scheduler/ text_encoder/ \
             transformer/ vae/), not a single .safetensors file"
                .into(),
        )),
    }
}

/// `processor/tokenizer.json` (falling back to `tokenizer/tokenizer.json`).
pub fn tokenizer_path(root: &Path) -> Result<PathBuf> {
    for candidate in ["processor/tokenizer.json", "tokenizer/tokenizer.json"] {
        let path = root.join(candidate);
        if path.is_file() {
            return Ok(path);
        }
    }
    Err(Error::Msg(format!(
        "qwen_image_2_1: no processor/tokenizer.json under {}",
        root.display()
    )))
}

/// The prompt tokenizer. The template is rendered by [`crate::prompt_template`] and tokenized
/// preformatted, so the chat-template axis is `None` here.
pub fn load_tokenizer(root: &Path) -> Result<TextTokenizer> {
    Ok(TextTokenizer::from_file(
        tokenizer_path(root)?,
        TokenizerConfig {
            max_length: MAX_PROMPT_TOKENS,
            pad_token_id: PAD_TOKEN_ID,
            chat_template: ChatTemplate::None,
            pad_to_max_length: false,
        },
    )?)
}

/// The Qwen3-VL **vision** geometry for a snapshot: `text_encoder/config.json`'s `vision_config`
/// plus the image-processor block of `processor/preprocessor_config.json` (falling back to
/// `processor/processor_config.json`, which is what `save_pretrained` writes for a
/// `Qwen3VLProcessor`).
///
/// `Ok(None)` when the snapshot declares no `vision_config` — the reference route then refuses
/// with a typed error instead of rendering something wrongly conditioned.
pub fn load_vision_config(root: &Path) -> Result<Option<VisionConfig>> {
    let text_encoder = root.join("text_encoder").join("config.json");
    if !text_encoder.is_file() {
        return Ok(None);
    }
    let bytes = candle_gen::gen_core::__model_input_reader!(
std::fs::read(&text_encoder),
"crates/media/candle-gen/candle-gen-qwen-image-2-1/src/loader.rs::load_vision_config::std::fs::read@6378",
ArtifactInput,
&text_encoder,
|__model_input_path| std::fs::read(__model_input_path)
).map_err(|e| {
        Error::Msg(format!(
            "qwen_image_2_1: read {}: {e}",
            text_encoder.display()
        ))
    })?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Msg(format!("qwen_image_2_1: text_encoder/config.json: {e}")))?;
    if value.get("vision_config").is_none() {
        return Ok(None);
    }
    let mut processor = None;
    for candidate in [
        "processor/preprocessor_config.json",
        "processor/processor_config.json",
    ] {
        let path = root.join(candidate);
        if path.is_file() {
            let bytes = candle_gen::gen_core::__model_input_reader!(
std::fs::read(&path),
"crates/media/candle-gen/candle-gen-qwen-image-2-1/src/loader.rs::load_vision_config::std::fs::read@7027",
ArtifactInput,
&path,
|__model_input_path| std::fs::read(__model_input_path)
)
                .map_err(|e| Error::Msg(format!("qwen_image_2_1: read {}: {e}", path.display())))?;
            processor = Some(
                serde_json::from_slice::<serde_json::Value>(&bytes)
                    .map_err(|e| Error::Msg(format!("qwen_image_2_1: {candidate}: {e}")))?,
            );
            break;
        }
    }
    VisionConfig::from_value(&value, processor.as_ref()).map(Some)
}

/// The ViT tower's own disjoint `model.visual.*` slice of the `text_encoder/` shards, materialised
/// on `device` as the flat weight map `candle-llm` loads from.
///
/// Only the visual keys are read: the shard headers are mmapped and each wanted tensor is pulled
/// individually, so attaching the tower never stages a second copy of the language tower (the MLX
/// twin filters an already-resident `Weights` map instead; candle's loader hands out a
/// `VarBuilder`, which cannot be enumerated).
fn load_vision_tower_weights(
    dir: &Path,
    device: &Device,
    dtype: DType,
) -> Result<candle_llm::primitives::Weights> {
    let files = candle_gen::loader::sorted_safetensors(dir, LABEL)?;
    let mut tensors: HashMap<String, candle_core::Tensor> = HashMap::new();
    for file in &files {
        let st = candle_gen::loader::mmap_safetensors(file)?;
        let names: Vec<String> = st
            .tensors()
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| name.starts_with(VISION_TOWER_PREFIX))
            .collect();
        for name in names {
            // Cast to the language tower's `dtype` (`compute_dtype` on the production path), so
            // the two halves of ONE encoder run at one dtype: bf16 end to end on CUDA/Metal, as
            // upstream; f32 end to end on the CPU parity lane. (The released ViT ships bf16, so
            // on a GPU build this is the `Arc`-clone no-op cast.)
            let tensor = st.load(&name, device)?.to_dtype(dtype)?;
            tensors.insert(name, tensor);
        }
    }
    if tensors.is_empty() {
        return Err(Error::Msg(format!(
            "qwen_image_2_1: no `{VISION_TOWER_PREFIX}.*` tensors in {}",
            dir.display()
        )));
    }
    Ok(candle_llm::primitives::Weights::from_map(
        tensors,
        device.clone(),
    ))
}

/// The Qwen3-VL language tower from `<dir>/` (config + shards) on `device`, with the ViT tower
/// attached when `vision` is given. Pass `None` to load the language tower alone (the
/// text-to-image path).
pub fn load_text_encoder_from(
    dir: &Path,
    device: &Device,
    vision: Option<&VisionConfig>,
) -> Result<QwenImage21TextEncoder> {
    // The tower is materialized at the device's compute dtype like every other component:
    // bf16 on CUDA/Metal (upstream runs the encoder in bf16, and a bf16-resident tower is what
    // the SceneWorks memory floors were derived at), f32 on the CPU parity lane (sc-24114).
    load_text_encoder_from_at(dir, device, vision, compute_dtype_on(device))
}

/// [`load_text_encoder_from`] at an explicit `dtype` — the seam the tests use to hold the tower
/// (language + ViT) to ONE materialization dtype on the CPU lane, where [`compute_dtype_on`] is
/// the f32 the tower used to be hard-wired to. Production goes through
/// [`load_text_encoder_from`] and never names a dtype.
pub fn load_text_encoder_from_at(
    dir: &Path,
    device: &Device,
    vision: Option<&VisionConfig>,
    dtype: DType,
) -> Result<QwenImage21TextEncoder> {
    let cfg = TextEncoderConfig::from_json_file(&dir.join("config.json"))?;
    let source = candle_gen::gen_core::WeightsSource::Dir(dir.to_path_buf());
    let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &crate::weight_plan::text_encoder_load_plan(),
        "text_encoder",
        &source,
        None,
        None,
        &candle_gen::gen_core::CancelFlag::new(),
        &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
        |_compiled| candle_gen::loader::load_sorted_mmap(dir, dtype, device, LABEL),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |v, receipt| Ok((receipt, v)),
    )?;
    let encoder = QwenImage21TextEncoder::new(&cfg, vb, TEXT_ENCODER_PREFIX)?;
    let Some(vision) = vision else {
        return Ok(encoder);
    };
    let weights = load_vision_tower_weights(dir, device, dtype)?;
    let tower = candle_llm::models::Qwen35VisionModel::from_weights(
        &weights,
        VISION_TOWER_PREFIX,
        vision.tower.clone(),
    )
    .map_err(|e| Error::Msg(format!("qwen_image_2_1: Qwen3-VL vision tower: {e}")))?;
    Ok(encoder.with_vision(tower, vision.clone()))
}

/// The Qwen3-VL language tower from `<root>/text_encoder/`, plus the ViT tower when the snapshot
/// declares one.
pub fn load_text_encoder(root: &Path, device: &Device) -> Result<QwenImage21TextEncoder> {
    let vision = load_vision_config(root)?;
    load_text_encoder_from(&root.join("text_encoder"), device, vision.as_ref())
}

/// The DiT from `<root>/transformer/`.
pub fn load_transformer(root: &Path, device: &Device) -> Result<QwenImage21Transformer> {
    let (cfg, vb) = transformer_vb(root, device)?;
    QwenImage21Transformer::new(&cfg, vb)
}

/// The DiT from `<root>/transformer/` in block-streamed mode (rung 4): only non-block global
/// projections are materialized onto `device` at load time, while `transformer_blocks.{i}` are
/// materialized per window from the mmap-backed `VarBuilder` through `CandleBlockStack`.
pub fn load_transformer_block_streamed(
    root: &Path,
    device: &Device,
) -> Result<QwenImage21Transformer> {
    let (cfg, vb) = transformer_vb(root, device)?;
    QwenImage21Transformer::new_block_streamed(&cfg, vb)
}

fn transformer_vb(
    root: &Path,
    device: &Device,
) -> Result<(
    TransformerConfig,
    candle_gen::candle_nn::VarBuilder<'static>,
)> {
    let cfg = TransformerConfig::from_json_file(&root.join("transformer").join("config.json"))?;
    let source = candle_gen::gen_core::WeightsSource::Dir(root.join("transformer"));
    let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &crate::weight_plan::transformer_load_plan(),
        "transformer",
        &source,
        None,
        None,
        &candle_gen::gen_core::CancelFlag::new(),
        &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
        |_compiled| {
            candle_gen::loader::component_vb(
                root,
                "transformer",
                compute_dtype_on(device),
                device,
                LABEL,
            )
        },
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |v, receipt| Ok((receipt, v)),
    )?;
    Ok((cfg, vb))
}

/// The RGBA VAE from `<root>/vae/`.
///
/// The autoencoder is all-conv and stays **dense at every installable tier** (`crate::quant`), so
/// its `VarBuilder` reads floats. [`crate::quant::guard_dense`] over the decode tail's outermost
/// convolution turns a future tier that packed the VAE into a hard, named load error instead of a
/// u32 code stream silently reinterpreted as bf16.
pub fn load_vae(root: &Path, device: &Device) -> Result<QwenImage21Vae> {
    let cfg = VaeConfig::from_json_file(&root.join("vae").join("config.json"))?;
    let source = candle_gen::gen_core::WeightsSource::Dir(root.join("vae"));
    let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &crate::weight_plan::vae_load_plan(),
        "vae",
        &source,
        None,
        None,
        &candle_gen::gen_core::CancelFlag::new(),
        &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
        |_compiled| {
            candle_gen::loader::component_vb(root, "vae", compute_dtype_on(device), device, LABEL)
        },
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |v, receipt| Ok((receipt, v)),
    )?;
    for base in ["decoder.conv_in", "decoder.conv_out", "conv2"] {
        crate::quant::guard_dense(&vb, base)?;
    }
    QwenImage21Vae::new(&cfg, vb)
}

/// `<root>/scheduler/scheduler_config.json`, or the frozen production values when the snapshot
/// ships none.
pub fn load_scheduler_config(root: &Path) -> Result<SchedulerConfig> {
    let path = root.join("scheduler").join("scheduler_config.json");
    if path.is_file() {
        SchedulerConfig::from_json_file(&path)
    } else {
        Ok(SchedulerConfig::production())
    }
}

/// One optional snapshot JSON: `Ok(None)` when the file is absent, a named error — under the id
/// that asked, `variant`'s — when it is present and unreadable or unparsable.
fn read_optional_json(variant: Variant, path: &Path) -> Result<Option<serde_json::Value>> {
    if !path.is_file() {
        return Ok(None);
    }
    let id = variant.id();
    let bytes = candle_gen::gen_core::__model_input_reader!(
std::fs::read(path),
"crates/media/candle-gen/candle-gen-qwen-image-2-1/src/loader.rs::read_optional_json::std::fs::read@13725",
ArtifactInput,
path,
|__model_input_path| std::fs::read(__model_input_path)
)
        .map_err(|e| Error::Msg(format!("{id}: read {}: {e}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|e| Error::Msg(format!("{id}: parse {}: {e}", path.display())))
}

/// The Turbo schedule a snapshot carries (sc-25901): `<root>/model_index.json`'s `sample_sigmas`
/// under `<root>/scheduler/scheduler_config.json`'s static scheduler. A snapshot that saves no
/// `sample_sigmas` — a base `Qwen/Qwen-Image-2.1` one — is the typed refusal
/// [`SavedSigmaSchedule::from_values`] raises, naming the id it does load under. An absent scheduler
/// config reads as diffusers' own defaults, which are the static scheduler.
pub fn load_saved_sigma_schedule(root: &Path) -> Result<SavedSigmaSchedule> {
    let model_index = read_optional_json(Variant::Turbo, &root.join("model_index.json"))?
        .unwrap_or(serde_json::Value::Null);
    let scheduler = read_optional_json(
        Variant::Turbo,
        &root.join("scheduler").join("scheduler_config.json"),
    )?
    .unwrap_or_else(|| serde_json::json!({}));
    Ok(SavedSigmaSchedule::from_values(&model_index, &scheduler)?)
}

/// Refuse a snapshot that is not the one `variant` serves (sc-25901), **before** any weight is
/// read. The two checkpoints share every tensor name and shape, so nothing downstream would
/// notice a swap: the base id would run a Turbo checkpoint over the 40-step shifted schedule it
/// was never distilled for, and the Turbo id would have no schedule to run at all.
///
/// The discriminator is what the snapshot itself carries — `model_index.json`'s `sample_sigmas`,
/// which only the Turbo repository saves:
///
/// * [`Variant::Base`] refuses a snapshot that saves `sample_sigmas` — **any** present, non-null
///   value, a malformed list included: a snapshot that claims a saved schedule is not a base
///   snapshot, and validating the list is the Turbo id's job. A `model_index.json` that is present
///   but does not parse is refused too (it cannot be shown not to be a Turbo snapshot), which is
///   the one thing the base id reads from that file;
/// * [`Variant::Turbo`] refuses one that does not, and one whose scheduler config contradicts the
///   saved list ([`load_saved_sigma_schedule`]).
pub fn check_snapshot_variant(variant: Variant, root: &Path) -> Result<()> {
    match variant {
        Variant::Base => {
            let saves_sigmas = read_optional_json(Variant::Base, &root.join("model_index.json"))?
                .is_some_and(|index| index.get("sample_sigmas").is_some_and(|v| !v.is_null()));
            if saves_sigmas {
                return Err(Error::Unsupported(format!(
                    "{}: {} is a Qwen-Image 2.1 Turbo snapshot (its model_index.json saves \
                     `sample_sigmas`); load it as `{}`, which samples over that saved list \
                     instead of the base checkpoint's resolution-shifted schedule",
                    Variant::Base.id(),
                    root.display(),
                    Variant::Turbo.id(),
                )));
            }
            Ok(())
        }
        Variant::Turbo => load_saved_sigma_schedule(root).map(|_| ()),
    }
}
