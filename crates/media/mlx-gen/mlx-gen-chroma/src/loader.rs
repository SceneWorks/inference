//! Snapshot-layout loaders for Chroma. The diffusers checkpoint tree is
//! `tokenizer/` (spiece + configs), `text_encoder/` (T5-XXL), `transformer/` (sharded Chroma DiT),
//! `vae/` (AutoencoderKL), `scheduler/`, `model_index.json`.
//!
//! T5 encoder, VAE, and the pack/unpack/sigma helpers are reused from `mlx-gen-flux`. Those shared
//! loaders packed-detect on `{base}.scales`, so a q4/q8 artifact builds quantized modules directly
//! with no dense transient. The Chroma-specific loading concerns are (1) T5 lives in `text_encoder/`
//! not flux's `text_encoder_2/`, (2) the tokenizer ships only `spiece.model`, so we load a vendored,
//! prebuilt `tokenizer.json` (materialized by `tools/build_chroma_t5_tokenizer.py`) — never the
//! network, and (3) Chroma publishes T5 at group 32, so the width is read from the component's own
//! `config.json` rather than assumed (sc-16462).

use std::path::Path;

use mlx_gen::tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use mlx_gen::towers::t5::T5TextEncoder;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_gen_z_image::vae::Vae;

use crate::config::{ChromaTransformerConfig, MAX_SEQUENCE_LENGTH};
use crate::transformer::ChromaTransformer;

/// The vendored T5-XXL tokenizer (google t5-v1.1-xxl, converted from Chroma's `spiece.model`).
const T5_TOKENIZER_JSON: &str = include_str!("../assets/t5_tokenizer.json");

pub fn load_tokenizer() -> Result<TextTokenizer> {
    load_tokenizer_with_max_len(MAX_SEQUENCE_LENGTH)
}

/// The vendored T5 tokenizer at a given padded length (production uses [`MAX_SEQUENCE_LENGTH`]; the
/// parity tests use a smaller length — the mask logic is length-agnostic).
pub fn load_tokenizer_with_max_len(max_length: usize) -> Result<TextTokenizer> {
    let config = TokenizerConfig {
        max_length,
        // T5 `<pad>`.
        pad_token_id: 0,
        chat_template: ChatTemplate::None,
        pad_to_max_length: true,
    };
    TextTokenizer::from_json_str(T5_TOKENIZER_JSON, config).map_err(Into::into)
}

pub fn load_t5_encoder(root: &Path) -> Result<T5TextEncoder> {
    load_t5_encoder_streamed(root, false)
}

/// [`load_t5_encoder`] for a load that will arm the T5 block stream when `streamed` is set.
///
/// Materializes at load, before any load-time `quantize` (sc-24245): left lazy, the first encode's
/// command buffers wait on the safetensors reads — past the GPU watchdog on a cold page cache (see
/// `mlx_gen_qwen_image::loader::load_transformer_with`). `streamed` leaves the
/// `encoder.block.*` bodies lazy: they are evicted once the stream is armed, and the stream
/// materializes each block itself.
pub fn load_t5_encoder_streamed(root: &Path, streamed: bool) -> Result<T5TextEncoder> {
    // Chroma diffusers layout: T5 is `text_encoder/` (FLUX puts it in `text_encoder_2/`).
    let component = root.join("text_encoder");
    let group_size = packed_group_size(&component, "T5")?;
    let plan = crate::weight_plan::chroma_text_encoder_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "text_encoder",
        &mlx_gen::WeightsSource::Dir(component.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_dir(&component),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let encoder = T5TextEncoder::from_weights_with_group_size(&w, "", group_size)?;
            materialize_resident(&w, streamed.then_some(&["encoder.block."][..]))?;
            Ok(encoder)
        },
        |_compiled, encoder| Ok(encoder),
        |encoder, _receipt| Ok(encoder),
    )
}

/// Materialize every tensor the build accessed, or — for a streamed load — every accessed tensor
/// outside the streamed block prefixes (sc-24245).
fn materialize_resident(w: &Weights, streamed_prefixes: Option<&[&str]>) -> Result<()> {
    let Some(prefixes) = streamed_prefixes else {
        return w.materialize_accessed();
    };
    let resident: Vec<(String, mlx_rs::Array)> = w
        .accessed_entries()
        .into_iter()
        .filter(|(key, _)| !prefixes.iter().any(|prefix| key.starts_with(prefix)))
        .collect();
    let mut named: Vec<(&str, &mlx_rs::Array)> =
        resident.iter().map(|(k, a)| (k.as_str(), a)).collect();
    Weights::materialize_named(&mut named)
}

pub fn load_vae(root: &Path) -> Result<Vae> {
    // Identical AutoencoderKL layout to FLUX — reuse the flux loader (decoder/encoder remap included).
    mlx_gen_flux::load_vae(root)
}

/// The affine group size a packed component declares, or the codebase default for a dense one. A
/// packed artifact that omits the marker would be read at the wrong width and dequantize to garbage,
/// so an unreadable/absent marker on a PACKED component is a hard error, not a silent default.
fn packed_group_size(component: &Path, label: &str) -> Result<i32> {
    match mlx_gen::quant::packed_quant_bits_at(component)? {
        // Dense component: nothing is packed, so the group size is unused.
        None => Ok(mlx_gen::quant::DEFAULT_GROUP_SIZE),
        Some(_) => mlx_gen::quant::packed_quant_group_size_at(component)?.ok_or_else(|| {
            Error::Msg(format!(
                "chroma {label}: {} is packed but declares no quantization.group_size; refusing to \
                 guess a width that would dequantize to garbage",
                component.display()
            ))
        }),
    }
}

/// Pack a DENSE T5 source in place at the same `(bits, group_size)` the offline converter writes, so
/// the load-time seam and the shipped artifact are byte-identical. Packed sources no-op.
pub fn quantize_t5_for_dense_source(t5: &mut T5TextEncoder, bits: i32) -> Result<()> {
    t5.quantize_with_group_size(bits, crate::convert::T5_GROUP_SIZE)
}

/// The VAE analogue of [`quantize_t5_for_dense_source`].
pub fn quantize_vae_for_dense_source(vae: &mut Vae, bits: i32) -> Result<()> {
    vae.quantize(bits)
}

/// The reopenable description of the T5 encoder's 24 blocks (ladder rung 4, `TextEncoder` scope —
/// SC-15520), at the same affine group size [`load_t5_encoder`] read from the component's own
/// `config.json`, so a streamed block is rebuilt at the width its resident twin loaded at.
pub fn t5_block_stream(root: &Path) -> Result<mlx_gen::towers::t5::T5BlockStream> {
    let component = root.join("text_encoder");
    let group_size = packed_group_size(&component, "T5")?;
    mlx_gen::towers::t5::T5BlockStream::new(mlx_gen::WeightsSource::Dir(component), "", group_size)
}

pub fn load_transformer(root: &Path, cfg: ChromaTransformerConfig) -> Result<ChromaTransformer> {
    load_transformer_streamed(root, cfg, false)
}

/// [`load_transformer`] for a load that will arm the DiT block stream when `streamed` is set —
/// materialized at load like [`load_t5_encoder_streamed`], leaving the streamed
/// `transformer_blocks.*` / `single_transformer_blocks.*` bodies to the stream.
pub fn load_transformer_streamed(
    root: &Path,
    cfg: ChromaTransformerConfig,
    streamed: bool,
) -> Result<ChromaTransformer> {
    let component = root.join("transformer");
    let plan = crate::weight_plan::chroma_transformer_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "transformer",
        &mlx_gen::WeightsSource::Dir(component.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_dir(&component),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let transformer = ChromaTransformer::from_weights_ref(&w, cfg)?;
            materialize_resident(
                &w,
                streamed.then_some(&["transformer_blocks.", "single_transformer_blocks."][..]),
            )?;
            Ok(transformer)
        },
        |_compiled, transformer| Ok(transformer),
        |transformer, _receipt| Ok(transformer),
    )
}
