//! Snapshot loaders — the `Qwen/Qwen-Image-2.1` diffusers layout, received as a caller-provisioned
//! local directory (`WeightsSource::Dir`; inference never self-fetches):
//!
//! ```text
//! <root>/
//!   model_index.json                    (`sample_sigmas` on the distilled Turbo snapshot only)
//!   processor/tokenizer.json            (+ tokenizer_config.json, chat_template.jinja, …)
//!   scheduler/scheduler_config.json
//!   text_encoder/config.json + model-*.safetensors   (Qwen3VLForConditionalGeneration)
//!   transformer/config.json + diffusion_pytorch_model-*.safetensors
//!   vae/config.json + diffusion_pytorch_model.safetensors
//! ```
//!
//! Weights load dense at their on-disk dtype (bf16 released; f32 for the tiny parity snapshot) and
//! every geometry comes from the component's own `config.json`, so one code path serves both.
//!
//! # Every loader materializes at load (sc-24114) — do not remove as "unnecessary"
//!
//! Each loader calls `Weights::materialize_accessed` before returning. MLX runs a safetensors
//! `Load` on its **CPU stream**; when a GPU kernel consumes a not-yet-read `Load`, `eval` encodes a
//! GPU-timeline wait on that `pread` inside the Metal command buffer (`Event::wait(stream)` →
//! `encodeWait`). Left lazy, the first forward *was* the load: a 14 GB DiT streamed from a slow
//! (~300 MiB/s) volume held command buffers on the Metal timeline past the **GPU watchdog** —
//! `kIOGPUCommandBufferCallbackErrorTimeout`, then `SubmissionsIgnored` for the rest of the process
//! (the sc-24110/24111 real-weight smokes). Materializing here reads on the CPU stream with no GPU
//! consumer waiting, and is also the sc-22414 GPU-view coherence seam every other provider's loader
//! sits behind. It does not defeat staged residency: `Residency` calls these loaders at the start
//! of the phase that needs the component (tower for the encode, DiT + VAE after the tower is
//! dropped), so the staged peak stays `max(tower, DiT + VAE)`. `materialize_accessed` (not
//! `materialize`) so the untied `lm_head` and, on the text-only route, `model.visual.*` are never
//! read.

use std::path::{Path, PathBuf};

use mlx_gen::tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result, WeightsSource};

use crate::config::ConfigFile;

use crate::config::{
    SavedSigmaSchedule, SchedulerConfig, TextEncoderConfig, TransformerConfig, VaeConfig,
    VisionConfig,
};
use crate::text_encoder::QwenImage21TextEncoder;
use crate::transformer::QwenImage21Transformer;
use crate::vae::QwenImage21Vae;

/// Prefix of the language tower inside `Qwen3VLForConditionalGeneration` checkpoints.
pub const TEXT_ENCODER_PREFIX: &str = "model.language_model";
/// Longest prompt (template included) the tokenizer keeps; upstream never truncates, and the
/// released tokenizer's `model_max_length` is 262144 — this only bounds a pathological prompt.
pub const MAX_PROMPT_TOKENS: usize = 4096;
/// `<|endoftext|>`, the released tokenizer's pad token (unused: prompts are never padded).
const PAD_TOKEN_ID: i32 = 151_643;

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

/// Prefix of the ViT tower inside `Qwen3VLForConditionalGeneration` checkpoints.
pub const VISION_TOWER_PREFIX: &str = "model.visual";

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
    let value: serde_json::Value =
        serde_json::from_slice(&mlx_gen::gen_core::__model_input_reader!(
std::fs::read(&text_encoder),
"crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/loader.rs::load_vision_config::std::fs::read@5424",
ArtifactInput,
&text_encoder,
|__model_input_path| std::fs::read(__model_input_path)
)?)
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
            processor = Some(
                serde_json::from_slice::<serde_json::Value>(
                    &mlx_gen::gen_core::__model_input_reader!(
std::fs::read(&path),
"crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/loader.rs::load_vision_config::std::fs::read@5935",
ArtifactInput,
&path,
|__model_input_path| std::fs::read(__model_input_path)
)?,
                )
                .map_err(|e| Error::Msg(format!("qwen_image_2_1: {candidate}: {e}")))?,
            );
            break;
        }
    }
    VisionConfig::from_value(&value, processor.as_ref()).map(Some)
}

/// The Qwen3-VL language tower from `<text_encoder>/` (config + shards), with the ViT tower
/// attached when the snapshot ships one. `root` supplies the `processor/` geometry; pass `None`
/// to load the language tower alone (the text-to-image path).
pub fn load_text_encoder_from(
    dir: &Path,
    vision: Option<&VisionConfig>,
) -> Result<QwenImage21TextEncoder> {
    let cfg = TextEncoderConfig::from_json_file(&dir.join("config.json"))?;
    let plan = crate::weight_plan::qwen_image_2_1_text_encoder_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "text_encoder",
        &mlx_gen::WeightsSource::Dir(dir.to_path_buf()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_dir(dir),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let encoder = QwenImage21TextEncoder::from_weights(&w, TEXT_ENCODER_PREFIX, &cfg)?;
            let Some(vision) = vision else {
                w.materialize_accessed()?;
                return Ok(encoder);
            };
            // The ViT tower reads its own disjoint `model.visual.*` slice of the same shards. `mlx-llm`
            // carries the shared Qwen3-VL tower, so the weights are handed across on its own `Weights`.
            let visual = w
                .select_renamed(|key| key.starts_with(VISION_TOWER_PREFIX).then(|| key.to_owned()));
            if visual.is_empty() {
                return Err(Error::MissingTensor(format!("{VISION_TOWER_PREFIX}.*")));
            }
            let tower = mlx_llm::models::Qwen3VLVisionModel::from_weights(
                &visual.into_language_weights(),
                VISION_TOWER_PREFIX,
                vision.tower.clone(),
            )
            .map_err(|e| Error::Msg(format!("qwen_image_2_1: Qwen3-VL vision tower: {e}")))?;
            // The `visual` slice was read through `get`, so it is in the accessed set too.
            w.materialize_accessed()?;
            Ok(encoder.with_vision(tower, vision.clone()))
        },
        |_compiled, encoder| Ok(encoder),
        |encoder, _receipt| Ok(encoder),
    )
}

/// The Qwen3-VL language tower from `<root>/text_encoder/`, plus the ViT tower when the snapshot
/// declares one.
pub fn load_text_encoder(root: &Path) -> Result<QwenImage21TextEncoder> {
    let vision = load_vision_config(root)?;
    load_text_encoder_from(&root.join("text_encoder"), vision.as_ref())
}

/// Isolated diagnostic: change only the language source. The vision tower and
/// processor always come from the same dense snapshot, including for Q4 language.
#[cfg(test)]
pub(crate) fn diagnostic_language_with_fixed_vision(
    language_root: &Path,
    vision_root: &Path,
) -> Result<QwenImage21TextEncoder> {
    crate::q4_diagnostic::assert_owner();
    let cfg = TextEncoderConfig::from_json_file(&language_root.join("text_encoder/config.json"))?;
    let language = Weights::from_dir(language_root.join("text_encoder"))?;
    let encoder = QwenImage21TextEncoder::from_weights(&language, TEXT_ENCODER_PREFIX, &cfg)?;
    language.materialize_accessed()?;
    drop(language);
    let vision =
        load_vision_config(vision_root)?.ok_or_else(crate::pipeline::missing_vision_tower)?;
    let weights = Weights::from_dir(vision_root.join("text_encoder"))?;
    let visual =
        weights.select_renamed(|key| key.starts_with(VISION_TOWER_PREFIX).then(|| key.to_owned()));
    if visual.is_empty() {
        return Err("diagnostic fixed vision source is empty".into());
    }
    let tower = mlx_llm::models::Qwen3VLVisionModel::from_weights(
        &visual.into_language_weights(),
        VISION_TOWER_PREFIX,
        vision.tower.clone(),
    )
    .map_err(|e| Error::Msg(format!("diagnostic fixed vision: {e}")))?;
    weights.materialize_accessed()?;
    Ok(encoder.with_vision(tower, vision))
}

/// The DiT from `<root>/transformer/`.
pub fn load_transformer(root: &Path) -> Result<QwenImage21Transformer> {
    load_transformer_with(root, false)
}

/// The DiT from `<root>/transformer/`, optionally deferring `transformer_blocks.*` materialization
/// for rung-4 block streaming: only the non-block globals (`img_in`, `txt_in`, `time_text_embed`,
/// `modulation`, `norm_out`, `proj_out`) are materialized at load time.
pub(crate) fn load_transformer_with(root: &Path, streamed: bool) -> Result<QwenImage21Transformer> {
    let (w, transformer) = transformer_graph(root)?;
    if streamed {
        let resident: Vec<(String, mlx_rs::Array)> = w
            .accessed_entries()
            .into_iter()
            .filter(|(key, _)| !key.starts_with("transformer_blocks."))
            .collect();
        let mut named: Vec<(&str, &mlx_rs::Array)> =
            resident.iter().map(|(k, a)| (k.as_str(), a)).collect();
        Weights::materialize_named(&mut named)?;
    } else {
        w.materialize_accessed()?;
    }
    Ok(transformer)
}

/// The DiT from `<root>/transformer/` as an **unevaluated** graph: the module tree with every
/// parameter still a lazy safetensors load, so no weight is read. Only for resolving the adapter
/// module tree at load time (sc-24156, `Sequential`); never run a forward through it.
pub(crate) fn load_transformer_lazy(root: &Path) -> Result<QwenImage21Transformer> {
    transformer_graph(root).map(|(_, transformer)| transformer)
}

fn transformer_graph(root: &Path) -> Result<(Weights, QwenImage21Transformer)> {
    let dir = root.join("transformer");
    let cfg = TransformerConfig::from_json_file(&dir.join("config.json"))?;
    let plan = crate::weight_plan::qwen_image_2_1_transformer_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "transformer",
        &mlx_gen::WeightsSource::Dir(dir.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_dir(&dir),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let transformer = QwenImage21Transformer::from_weights(&w, &cfg)?;
            Ok((w, transformer))
        },
        |_compiled, pair| Ok(pair),
        |pair, _receipt| Ok(pair),
    )
}

/// The RGBA VAE from `<root>/vae/`.
pub fn load_vae(root: &Path) -> Result<QwenImage21Vae> {
    let dir = root.join("vae");
    let cfg = VaeConfig::from_json_file(&dir.join("config.json"))?;
    let plan = crate::weight_plan::qwen_image_2_1_vae_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "vae",
        &mlx_gen::WeightsSource::Dir(dir.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_dir(&dir),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let vae = QwenImage21Vae::from_weights(&w, &cfg)?;
            w.materialize_accessed()?;
            Ok(vae)
        },
        |_compiled, vae| Ok(vae),
        |vae, _receipt| Ok(vae),
    )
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

/// `<root>/model_index.json`, or `None` when the snapshot ships none. A file that does not parse
/// is refused under the base engine id — the id [`refuse_saved_sigma_snapshot`] reads it for; the
/// Turbo reader ([`load_saved_sigma_schedule`]) reports the same failure under its own.
pub fn load_model_index(root: &Path) -> Result<Option<serde_json::Value>> {
    read_model_index(crate::model::MODEL_ID, root)
}

/// [`load_model_index`], with a parse failure labelled by the engine id that asked for the file.
fn read_model_index(id: &str, root: &Path) -> Result<Option<serde_json::Value>> {
    let path = root.join("model_index.json");
    if !path.is_file() {
        return Ok(None);
    }
    serde_json::from_slice(&mlx_gen::gen_core::__model_input_reader!(
std::fs::read(&path),
"crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/loader.rs::read_model_index::std::fs::read@12258",
ArtifactInput,
&path,
|__model_input_path| std::fs::read(__model_input_path)
)?)
    .map(Some)
    .map_err(|e| Error::Msg(format!("{id}: model_index.json: {e}")))
}

/// The saved-sigma schedule of a **distilled** snapshot (`Qwen/Qwen-Image-2.1-Turbo`):
/// `model_index.json`'s `sample_sigmas` under the static-shift
/// `scheduler/scheduler_config.json`. A snapshot that saves no sigmas, or whose scheduler config
/// would transform them, is a typed refusal ([`SavedSigmaSchedule::from_values`]). A snapshot with
/// no scheduler config gets `FlowMatchEulerDiscreteScheduler`'s own defaults, which are the static
/// identity shift.
pub fn load_saved_sigma_schedule(root: &Path) -> Result<SavedSigmaSchedule> {
    let model_index =
        read_model_index(crate::model::TURBO_MODEL_ID, root)?.unwrap_or(serde_json::Value::Null);
    let path = root.join("scheduler").join("scheduler_config.json");
    let scheduler_config = if path.is_file() {
        serde_json::from_slice(&mlx_gen::gen_core::__model_input_reader!(
std::fs::read(&path),
"crates/media/mlx-gen/mlx-gen-qwen-image-2-1/src/loader.rs::load_saved_sigma_schedule::std::fs::read@13192",
ArtifactInput,
&path,
|__model_input_path| std::fs::read(__model_input_path)
)?).map_err(|e| {
            Error::Msg(format!(
                "qwen_image_2_1_turbo: scheduler/scheduler_config.json: {e}"
            ))
        })?
    } else {
        serde_json::json!({})
    };
    Ok(SavedSigmaSchedule::from_values(
        &model_index,
        &scheduler_config,
    )?)
}

/// The base checkpoint's guard against a **distilled** snapshot: a `model_index.json` that saves
/// `sample_sigmas` is a `Qwen/Qwen-Image-2.1-Turbo` snapshot, which the base engine id would
/// otherwise denoise over its own 40-step resolution-shifted schedule and silently render wrong.
///
/// The key being **present** is the whole test: a malformed list (`[]`, a string) is still a
/// snapshot that claims a saved schedule, so it gets this same typed refusal rather than the
/// Turbo reader's validation error — validating the values is the Turbo id's job.
pub fn refuse_saved_sigma_snapshot(root: &Path) -> Result<()> {
    if saves_sample_sigmas(root)? {
        return Err(Error::Unsupported(format!(
            "qwen_image_2_1: model_index.json saves `{}`, so this is a distilled \
             Qwen-Image-2.1-Turbo snapshot and the base resolution-shifted schedule does not apply \
             to it; load it as `qwen_image_2_1_turbo`",
            crate::config::SAMPLE_SIGMAS_KEY
        )));
    }
    Ok(())
}

/// Whether `<root>/model_index.json` **claims** a saved sampling schedule: the `sample_sigmas` key
/// present and not `null`. This is the one signal that tells the two released checkpoints apart —
/// [`refuse_saved_sigma_snapshot`] reads it for the base id, and the offline converter
/// ([`crate::convert::source_variant`]) reads the same one to decide which checkpoint it is
/// re-packing, so a tier can never be labelled by a flag the caller got wrong.
pub fn saves_sample_sigmas(root: &Path) -> Result<bool> {
    Ok(load_model_index(root)?.is_some_and(|model_index| {
        model_index
            .get(crate::config::SAMPLE_SIGMAS_KEY)
            .is_some_and(|value| !value.is_null())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Array;

    fn tiny_snapshot() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-snapshot")
    }

    fn truncate(path: &Path) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .set_len(0)
            .unwrap();
    }

    fn byte_equal(a: &Array, b: &Array) -> bool {
        a.shape() == b.shape()
            && mlx_rs::ops::eq(a, b)
                .and_then(|m| m.all(None))
                .and_then(|m| m.try_item::<bool>())
                .unwrap_or(false)
    }

    /// sc-24114: every loader consumes its snapshot bytes **at load**, not inside the first
    /// forward. The pre-fix loaders handed out lazy `Load`s, so step 1 of a render was the read —
    /// and each GPU kernel consuming an unread weight put a GPU-timeline wait on a `pread` inside
    /// a Metal command buffer (`kIOGPUCommandBufferCallbackErrorTimeout` from a slow volume).
    ///
    /// Mechanical pin: load all three components from a private copy of the tiny snapshot, then
    /// **truncate every shard to zero bytes**, then run a forward through each and compare it with
    /// the same forward from an untouched load. If the reads were deferred, the forward reads an
    /// empty file (an error, or different bytes); if they were consumed at load, the outputs are
    /// identical.
    ///
    /// *Mutation that reds this:* dropping any of the three `w.materialize_accessed()` calls.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn loaders_consume_their_snapshot_bytes_at_load() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("snapshot");
        mlx_gen::quant::copy_dir(&tiny_snapshot(), &root).unwrap();

        let reference_root = tiny_snapshot();
        let (ref_te, ref_dit, ref_vae) = (
            load_text_encoder(&reference_root).unwrap(),
            load_transformer(&reference_root).unwrap(),
            load_vae(&reference_root).unwrap(),
        );
        let (te, dit, vae) = (
            load_text_encoder(&root).unwrap(),
            load_transformer(&root).unwrap(),
            load_vae(&root).unwrap(),
        );
        for shard in [
            "text_encoder/model.safetensors",
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        ] {
            truncate(&root.join(shard));
        }

        // Text encoder: four tokens through the tower.
        let ids = Array::from_slice(&[5i32, 17, 29, 41], &[1, 4]);
        let mask = Array::ones::<i32>(&[1, 4]).unwrap();
        let want = ref_te.forward(&ids, &mask).unwrap();
        let got = te
            .forward(&ids, &mask)
            .expect("text encoder forward after truncation");
        mlx_rs::transforms::eval([&want, &got]).unwrap();
        assert!(
            byte_equal(&want, &got),
            "text encoder output differs after truncation"
        );

        // DiT: a 2x2 latent grid conditioned on four text rows, at the fixture's geometry.
        let cfg = dit.config();
        let (h, w) = (2usize, 2usize);
        let latents = Array::from_slice(
            &(0..(h * w * cfg.in_channels))
                .map(|i| (i as f32 * 0.11).sin())
                .collect::<Vec<_>>(),
            &[1, (h * w) as i32, cfg.in_channels as i32],
        );
        let text = Array::from_slice(
            &(0..4 * cfg.context_in_dim)
                .map(|i| (i as f32 * 0.07).cos())
                .collect::<Vec<_>>(),
            &[1, 4, cfg.context_in_dim as i32],
        );
        let want = ref_dit.forward(&latents, &text, 0.5, h, w).unwrap();
        let got = dit
            .forward(&latents, &text, 0.5, h, w)
            .expect("transformer forward after truncation");
        mlx_rs::transforms::eval([&want, &got]).unwrap();
        assert!(
            byte_equal(&want, &got),
            "transformer output differs after truncation"
        );

        // VAE: decode one latent frame.
        let z_dim = vae.config().z_dim as i32;
        let z = Array::from_slice(
            &(0..(z_dim * 4))
                .map(|i| (i as f32 * 0.19).sin())
                .collect::<Vec<_>>(),
            &[1, z_dim, 2, 2],
        );
        let want = ref_vae.decode_rgba(&z).unwrap();
        let got = vae.decode_rgba(&z).expect("vae decode after truncation");
        mlx_rs::transforms::eval([&want, &got]).unwrap();
        assert!(
            byte_equal(&want, &got),
            "vae output differs after truncation"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED loader::tests::loaders_consume_their_snapshot_bytes_at_load");
    }
}
