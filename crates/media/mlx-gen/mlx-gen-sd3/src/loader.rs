//! Snapshot-layout loader for SD3.5 (E5, sc-7864). Assembles the full text-to-image stack from a
//! `stabilityai/stable-diffusion-3.5-large` diffusers snapshot directory:
//!
//! ```text
//! <root>/transformer/      diffusion_pytorch_model{,-00001-of-00002}.safetensors  (MMDiT)
//! <root>/text_encoder/     model.safetensors                                       (CLIP-L)
//! <root>/text_encoder_2/   model.safetensors                                       (CLIP-G / bigG)
//! <root>/text_encoder_3/   model-0000{1,2}-of-00002.safetensors                    (T5-XXL)
//! <root>/tokenizer{,_2}/   vocab.json + merges.txt                                 (CLIP BPE)
//! <root>/tokenizer_3/      tokenizer.json                                          (T5)
//! <root>/vae/              diffusion_pytorch_model.safetensors                     (16-ch VAE)
//! ```
//!
//! This crate ships NO net-new encoder/VAE: it REUSES the SDXL CLIP encoder (loaded twice), the FLUX
//! T5 encoder, and the Z-Image 16-ch VAE (via E4's [`crate::vae::load_sd3_vae`]). The loader's job is
//! the snapshot-layout glue + the diffusers→MLX weight-key remap each reused module expects.

use std::path::Path;

use mlx_gen::tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::Dtype;

use mlx_gen_sdxl::tokenizer::ClipBpeTokenizer;
use mlx_gen_sdxl::ClipTextEncoder;

use crate::config::Sd3Arch;
use crate::text::{sd3_clip_g_config, sd3_clip_l_config, Sd3TextEncoders};
use crate::transformer::Sd3Transformer;
use crate::vae::load_sd3_vae;

/// CLIP context window (diffusers `tokenizer(..., max_length=77, padding="max_length")`).
pub const CLIP_MAX_LENGTH: usize = 77;
/// CLIP eos / `<|endoftext|>` id (49407) — the canonical CLIP-BPE vocab maximum, used as the
/// per-encoder pad-id fallback when a `tokenizer_config.json` `pad_token` cannot be resolved.
pub const CLIP_EOS_ID: i32 = 49407;
/// CLIP pad token id — DEPRECATED alias of [`CLIP_EOS_ID`]. **Not** the correct pad for CLIP-bigG,
/// which pads with `!` (0); see [`resolve_clip_pad_id`] (sc-9581). Kept only so no external caller
/// breaks; the pipeline resolves the per-encoder pad token instead.
pub const CLIP_PAD_ID: i32 = CLIP_EOS_ID;

/// The per-encoder CLIP pad token ids for SD3.5 (sc-9581). SD3.5's two CLIP tokenizers pad with
/// DIFFERENT tokens: CLIP-L (`tokenizer/`) pads with `<|endoftext|>` (49407) but OpenCLIP-bigG
/// (`tokenizer_2/`) pads with `!` (id 0). Padding bigG with eos instead of `!` corrupts its
/// penultimate hidden on every pad position (and thus the joint MMDiT context) for any prompt
/// shorter than 77 tokens — the diffusers-parity harness in the candle sibling measured the joint
/// context cosine dropping to ~0.98 (bigG penultimate ~0.40) under the wrong pad. Resolved from each
/// `tokenizer_config.json` `pad_token` at load, mirroring candle-gen-sd3's `resolve_clip_pad_id`.
#[derive(Debug, Clone, Copy)]
pub struct Sd3ClipPad {
    /// CLIP-L (`tokenizer/`) pad id — `<|endoftext|>` (49407).
    pub pad_l: i32,
    /// CLIP-bigG (`tokenizer_2/`) pad id — `!` (0). Differs from L.
    pub pad_g: i32,
}

/// Resolve one CLIP tokenizer directory's configured pad token id (sc-9581): read
/// `<dir>/tokenizer_config.json` `pad_token` (a bare string like `"!"`/`"<|endoftext|>"`, or an
/// `AddedToken`-shaped object with a `content` field) and look that string up in `<dir>/vocab.json`.
/// Falls back to [`CLIP_EOS_ID`] only if the config or its `pad_token` is absent (diffusers pads bigG
/// with `!` and L with eos; the fallback keeps L correct even without a config). A present but
/// unreadable or malformed config, and — once a pad token is configured — a missing, unreadable or
/// malformed `vocab.json` or a pad token absent from it, are errors: silently substituting eos would
/// corrupt bigG conditioning, and nothing else reads `tokenizer_2/vocab.json` to catch it.
pub fn resolve_clip_pad_id(dir: &Path) -> Result<i32> {
    let cfg = dir.join("tokenizer_config.json");
    let config = match mlx_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(&cfg),
"crates/media/mlx-gen/mlx-gen-sd3/src/loader.rs::resolve_clip_pad_id::std::fs::read_to_string@3925",
ArtifactInput,
&cfg,
|__model_input_path| std::fs::read_to_string(__model_input_path)
) {
        Ok(config) => config,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(CLIP_EOS_ID),
        Err(error) => return Err(error.into()),
    };
    let value = serde_json::from_str::<serde_json::Value>(&config)
        .map_err(|error| Error::Msg(format!("sd3: parse {}: {error}", cfg.display())))?;
    let pad_str = match &value["pad_token"] {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(o) => o.get("content").and_then(|c| c.as_str().map(String::from)),
        _ => None,
    };
    let Some(pad_str) = pad_str else {
        return Ok(CLIP_EOS_ID);
    };
    let vocab_path = dir.join("vocab.json");
    let vocab = mlx_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(dir.join("vocab.json")),
"crates/media/mlx-gen/mlx-gen-sd3/src/loader.rs::resolve_clip_pad_id::std::fs::read_to_string@4607",
ArtifactInput,
dir.join("vocab.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
    .map_err(|error| {
        Error::Msg(format!(
            "sd3: read {} (pad token {pad_str:?} configured): {error}",
            vocab_path.display()
        ))
    })?;
    let vocab = serde_json::from_str::<std::collections::HashMap<String, i32>>(&vocab)
        .map_err(|error| Error::Msg(format!("sd3: parse {}: {error}", vocab_path.display())))?;
    vocab.get(&pad_str).copied().ok_or_else(|| {
        Error::Msg(format!(
            "sd3: configured pad token {pad_str:?} is not in {}",
            vocab_path.display()
        ))
    })
}

/// Resolve BOTH CLIP encoders' pad ids for a snapshot (sc-9581): `tokenizer/` (L, eos=49407) and
/// `tokenizer_2/` (bigG, `!`=0). See [`Sd3ClipPad`] / [`resolve_clip_pad_id`].
pub fn load_clip_pad_ids(root: &Path) -> Result<Sd3ClipPad> {
    Ok(Sd3ClipPad {
        pad_l: resolve_clip_pad_id(&root.join("tokenizer"))?,
        pad_g: resolve_clip_pad_id(&root.join("tokenizer_2"))?,
    })
}
/// T5 sequence length for SD3 (diffusers `max_sequence_length=256`).
pub const T5_MAX_LENGTH: usize = 256;
/// T5 pad token id — `<pad>` (0).
pub const T5_PAD_ID: i32 = 0;

// Every loader below materializes what it built before returning, and before the callers' load-time
// `quantize` (sc-24245). MLX runs a safetensors `Load` on its CPU stream; left lazy, the first
// forward's Metal command buffers wait on the disk read — past the GPU watchdog on a cold page cache
// (`kIOGPUCommandBufferCallbackErrorTimeout`, then `SubmissionsIgnored`). See
// `mlx_gen_qwen_image::loader::load_transformer_with`.

/// Load CLIP-L (`text_encoder`) at f32 — the SD3 CLIP-L config (768-wide, with a 768 text projection).
fn load_clip_l(file: &Path) -> Result<ClipTextEncoder> {
    let plan = crate::weight_plan::sd3_clip_plan("text_encoder");
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "text_encoder",
        &mlx_gen::WeightsSource::File(file.to_path_buf()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| {
            let mut w = Weights::from_file(file)?;
            w.cast_all(Dtype::Float32)?;
            Ok(w)
        },
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let encoder = ClipTextEncoder::from_weights(&w, "text_model", &sd3_clip_l_config())?;
            w.materialize_accessed()?;
            Ok(encoder)
        },
        |_compiled, encoder| Ok(encoder),
        |encoder, _receipt| Ok(encoder),
    )
}

/// Load CLIP-G / OpenCLIP-bigG (`text_encoder_2`) at f32 — 1280-wide with the 1280 pooled projection.
fn load_clip_g(file: &Path) -> Result<ClipTextEncoder> {
    let plan = crate::weight_plan::sd3_clip_plan("text_encoder_2");
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "text_encoder_2",
        &mlx_gen::WeightsSource::File(file.to_path_buf()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| {
            let mut w = Weights::from_file(file)?;
            w.cast_all(Dtype::Float32)?;
            Ok(w)
        },
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let encoder = ClipTextEncoder::from_weights(&w, "text_model", &sd3_clip_g_config())?;
            w.materialize_accessed()?;
            Ok(encoder)
        },
        |_compiled, encoder| Ok(encoder),
        |encoder, _receipt| Ok(encoder),
    )
}

/// Load the three text encoders. CLIP-L + CLIP-G via the SDXL encoder at the `text_model` prefix; the
/// T5-XXL via the FLUX encoder at the empty prefix (sharded `text_encoder_3/` loaded as a dir). Loaded
/// dense at f32 (the CLIP path runs f32; the T5 promotes internally) — `quantize` is applied after.
pub fn load_text_encoders(root: &Path) -> Result<Sd3TextEncoders> {
    let artifacts = gen_core_family::resolve_sd3_text_encoder_artifacts(root)
        .map_err(|error| Error::Msg(error.to_string()))?;
    let clip_l = load_clip_l(&artifacts.clip_l)?;
    let clip_g = load_clip_g(&artifacts.clip_g)?;
    let _t5_receipt = crate::weight_plan::preflight_t5_shards(&artifacts.t5_shards)?;
    let t5_w = Weights::from_paths(&artifacts.t5_shards, &root.join("text_encoder_3"))?;
    let t5 = mlx_gen::towers::t5::T5TextEncoder::from_weights(&t5_w, "")?;
    t5_w.materialize_accessed()?;
    Ok(Sd3TextEncoders { clip_l, clip_g, t5 })
}

/// Load the CLIP BPE tokenizer (one instance serves both CLIP encoders — `tokenizer/` and
/// `tokenizer_2/` ship byte-identical `vocab.json` + `merges.txt`).
pub fn load_clip_tokenizer(root: &Path) -> Result<ClipBpeTokenizer> {
    ClipBpeTokenizer::from_dir(root.join("tokenizer"))
}

/// Load the T5 tokenizer from `tokenizer_3/tokenizer.json`, configured to pad to SD3's 256-token T5
/// window with the `<pad>` (0) token — diffusers `padding="max_length", max_length=256`.
pub fn load_t5_tokenizer(root: &Path) -> Result<TextTokenizer> {
    let config = TokenizerConfig {
        max_length: T5_MAX_LENGTH,
        pad_token_id: T5_PAD_ID,
        chat_template: ChatTemplate::None,
        pad_to_max_length: true,
    };
    Ok(TextTokenizer::from_file(
        root.join("tokenizer_3").join("tokenizer.json"),
        config,
    )?)
}

/// Load the MMDiT transformer from `transformer/` (sharded; auto dense-vs-prequantized per Linear).
pub fn load_transformer(root: &Path, arch: &Sd3Arch) -> Result<Sd3Transformer> {
    load_transformer_with(root, arch, false)
}

/// [`load_transformer`], materialized at load. `streamed` (the load arms the block stream and evicts
/// the resident blocks) leaves the `transformer_blocks.*` bodies lazy: the stream reads each block
/// itself, and reading them here would defeat bounded residency.
pub(crate) fn load_transformer_with(
    root: &Path,
    arch: &Sd3Arch,
    streamed: bool,
) -> Result<Sd3Transformer> {
    let dir = root.join("transformer");
    let plan = crate::weight_plan::sd3_transformer_plan(arch.num_layers);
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
            let transformer = Sd3Transformer::from_weights(&w, arch)?;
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
        },
        |_compiled, transformer| Ok(transformer),
        |transformer, _receipt| Ok(transformer),
    )
}

/// Load the 16-channel VAE (decoder + encoder) from `vae/` via the E4 reuse path.
pub fn load_vae(root: &Path) -> Result<mlx_gen_z_image::vae::Vae> {
    load_sd3_vae(&root.join("vae"))
}
