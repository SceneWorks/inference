//! Real-weight loading from a converted Ideogram 4 MLX snapshot (produced by
//! `tools/convert_ideogram4_to_mlx.py`):
//! ```text
//!   <root>/text_encoder/model.safetensors   (Qwen3-VL, `language_model.*` + unused `visual.*`)
//!   <root>/transformer/model.safetensors    (E3)
//!   <root>/unconditional_transformer/...     (E3)
//!   <root>/vae/model.safetensors             (E4)
//! ```
//! The converted `text_encoder` keys map directly onto the encoder under the `"language_model"`
//! prefix — no remap. The `visual.*` vision-tower tensors are present but unused for T2I.

use std::path::Path;

use mlx_gen::tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use mlx_gen_flux2::Flux2Vae;

use crate::config::{Ideogram4DitConfig, Ideogram4TextEncoderConfig};
use crate::text_encoder::Ideogram4TextEncoder;
use crate::transformer::Ideogram4Transformer;

fn prepare_text_weights(mut w: Weights) -> Result<Weights> {
    let packed: std::collections::HashSet<String> = w
        .keys()
        .filter_map(|key| key.strip_suffix(".scales").map(str::to_owned))
        .collect();
    w.cast_matching(mlx_rs::Dtype::Bfloat16, |key| {
        key.starts_with("language_model.")
            && key.ends_with(".weight")
            && !key.contains("norm")
            && !packed.contains(key.strip_suffix(".weight").unwrap_or(key))
    })?;
    w.cast_matching(mlx_rs::Dtype::Float32, |key| {
        key.starts_with("language_model.") && key.ends_with("norm.weight")
    })?;
    Ok(w)
}

/// Qwen3-VL pad token id (`<|endoftext|>`). Ideogram's `_tokenize` never pads — the pipeline
/// left-pads the packed sequence itself — so this only satisfies the shared config.
const PAD_TOKEN_ID: i32 = 151643;

/// Load the Qwen3-VL text encoder from the converted `text_encoder` component.
pub fn load_text_encoder(root: &Path) -> Result<Ideogram4TextEncoder> {
    let dir = root.join("text_encoder");
    let plan = crate::weight_plan::ideogram_text_encoder_plan();
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        "text_encoder",
        &mlx_gen::WeightsSource::Dir(dir.clone()),
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| prepare_text_weights(Weights::from_dir(&dir)?),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let encoder = Ideogram4TextEncoder::from_weights(
                &w,
                "language_model",
                &Ideogram4TextEncoderConfig::qwen3_vl_8b(),
            )?;
            // Materialize at load (after the casts, before any `quantize`): left lazy, the first forward's
            // command buffers wait on the safetensors reads — past the GPU watchdog on a cold page cache
            // (sc-24245; see `mlx_gen_qwen_image::loader::load_transformer_with`).
            w.materialize_accessed()?;
            Ok(encoder)
        },
        |_compiled, encoder| Ok(encoder),
        |encoder, _receipt| Ok(encoder),
    )
}

/// Load the conditional DiT (`transformer` component). Keys are top-level (empty prefix).
pub fn load_transformer(root: &Path) -> Result<Ideogram4Transformer> {
    load_transformer_with(root, false)
}

/// Load the conditional DiT (`transformer` component), optionally deferring `layers.{i}` to
/// window-by-window block streaming through [`mlx_gen::block_stack::MlxBlockStack`] (OPT-10).
pub(crate) fn load_transformer_with(root: &Path, streamed: bool) -> Result<Ideogram4Transformer> {
    load_dit_component(root, "transformer", streamed)
}

/// Load the unconditional DiT (`unconditional_transformer` component) — the asymmetric-CFG
/// negative branch. Same architecture, separately trained weights.
pub fn load_unconditional_transformer(root: &Path) -> Result<Ideogram4Transformer> {
    load_unconditional_transformer_with(root, false)
}

/// Load the unconditional DiT (`unconditional_transformer` component), optionally deferring
/// `layers.{i}` to window-by-window block streaming (OPT-10).
pub(crate) fn load_unconditional_transformer_with(
    root: &Path,
    streamed: bool,
) -> Result<Ideogram4Transformer> {
    load_dit_component(root, "unconditional_transformer", streamed)
}

fn load_dit_component(
    root: &Path,
    component_id: &str,
    streamed: bool,
) -> Result<Ideogram4Transformer> {
    let dir = root.join(component_id);
    let plan = crate::weight_plan::ideogram_transformer_plan(component_id);
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let source = mlx_gen::WeightsSource::Dir(dir.clone());
    mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
        &plan,
        component_id,
        &source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| Weights::from_dir(&dir),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| Ok(w),
        |_compiled, w| {
            let dit = if streamed {
                Ideogram4Transformer::from_weights_streamed(
                    &w,
                    source.clone(),
                    "",
                    &Ideogram4DitConfig::v4(),
                )?
            } else {
                Ideogram4Transformer::from_weights(&w, "", &Ideogram4DitConfig::v4())?
            };
            // Materialize only the accessed tensors: under `streamed` that is the small trunk
            // only (zero layer tensors are touched), while resident loads materialize the full
            // stack (sc-24245).
            w.materialize_accessed()?;
            Ok(dit)
        },
        |_compiled, dit| Ok(dit),
        |dit, _receipt| Ok(dit),
    )
}

/// Load the VAE (`vae` component) as a `Flux2Vae` — Ideogram's `AutoencoderKLFlux2` weights map
/// directly onto the FLUX.2 VAE (same architecture; `encoder.*`/`decoder.*`/`quant_conv`/`bn.*`,
/// conv weights transposed `[O,I,H,W]→[O,H,W,I]` at construction).
pub fn load_vae(root: &Path) -> Result<Flux2Vae> {
    let dir = root.join("vae");
    let plan = crate::weight_plan::ideogram_vae_plan();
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
            let vae = Flux2Vae::from_weights(&w)?;
            // Materialize at load, for the same GPU-watchdog reason as [`load_text_encoder`] (sc-24245).
            w.materialize_accessed()?;
            Ok(vae)
        },
        |_compiled, vae| Ok(vae),
        |vae, _receipt| Ok(vae),
    )
}

/// Load the Qwen3-VL tokenizer with Ideogram 4's tokenization policy. The reference `_tokenize`
/// wraps the prompt in a single user turn (`apply_chat_template(..., add_generation_prompt=True)`,
/// which collapses to [`ChatTemplate::QwenInstruct`]) and encodes with `add_special_tokens=False`
/// and no padding — the pipeline packs/left-pads the sequence later. `max_length` is unused by the
/// `encode_chat_ids` path (no truncation); the 2048 guard lives in
/// [`crate::pipeline::Ideogram4Pipeline::tokenize`].
pub fn load_tokenizer(root: &Path) -> Result<TextTokenizer> {
    TextTokenizer::from_file(
        root.join("tokenizer/tokenizer.json"),
        TokenizerConfig {
            max_length: 2048,
            pad_token_id: PAD_TOKEN_ID,
            chat_template: ChatTemplate::QwenInstruct,
            pad_to_max_length: false,
        },
    )
    .map_err(Into::into)
}
