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

use std::path::{Path, PathBuf};

use mlx_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dComputeDtype, Kl2dConfig};
use mlx_gen::gen_core::safetensors_shards::{
    resolve_indexed_safetensors_shards, resolve_safetensors_shards, snapshot_shard_roots,
};
use mlx_gen::gen_core::weight_plan::{
    execute_weight_lifecycle_for_paths, CompiledWeightPlan, NoopLifecycleHooks, WeightPlan,
    WeightPlanBackend,
};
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
    load_text_encoder_for(root, false)
}

pub(crate) fn load_text_encoder_for(
    root: &Path,
    ideogram_46: bool,
) -> Result<Ideogram4TextEncoder> {
    let dir = root.join("text_encoder");
    let plan = crate::weight_plan::ideogram_text_encoder_plan_for(ideogram_46);
    load_component(
        &dir,
        &plan,
        "text_encoder",
        ideogram_46.then_some("model"),
        |w| {
            let precision = if ideogram_46 {
                mlx_llm::core_llm::ComputePrecision::BF16
            } else {
                mlx_llm::core_llm::ComputePrecision::F32
            };
            let w = if ideogram_46 {
                w
            } else {
                prepare_text_weights(w)?
            };
            let encoder = Ideogram4TextEncoder::from_weights_with_precision(
                &w,
                "language_model",
                &Ideogram4TextEncoderConfig::qwen3_vl_8b(),
                precision,
            )?;
            // Materialize the tape before the first Metal forward; cold reads can hit its watchdog.
            w.materialize_accessed()?;
            Ok(encoder)
        },
    )
}

/// Load the conditional DiT (`transformer` component). Keys are top-level (empty prefix).
pub fn load_transformer(root: &Path) -> Result<Ideogram4Transformer> {
    load_transformer_with(root, false)
}

/// Load the conditional DiT (`transformer` component), optionally deferring `layers.{i}` to
/// window-by-window block streaming through [`mlx_gen::block_stack::MlxBlockStack`] (OPT-10).
pub(crate) fn load_transformer_with(root: &Path, streamed: bool) -> Result<Ideogram4Transformer> {
    load_dit_component(root, "transformer", streamed, false)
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
    load_dit_component(root, "unconditional_transformer", streamed, false)
}

pub(crate) fn load_46_transformer(root: &Path, streamed: bool) -> Result<Ideogram4Transformer> {
    load_dit_component(root, "transformer", streamed, true)
}

fn load_dit_component(
    root: &Path,
    component_id: &str,
    streamed: bool,
    ideogram_46: bool,
) -> Result<Ideogram4Transformer> {
    let dir = root.join(component_id);
    let plan = crate::weight_plan::ideogram_transformer_plan_for(component_id, ideogram_46);
    let source = mlx_gen::WeightsSource::Dir(dir.clone());
    load_component(
        &dir,
        &plan,
        component_id,
        ideogram_46.then_some("diffusion_pytorch_model"),
        |w| {
            let dit = Ideogram4Transformer::from_layout(
                &w,
                streamed.then(|| source.clone()),
                "",
                &Ideogram4DitConfig::v4(),
                ideogram_46,
            )?;
            // Deferred mode accesses only the small trunk; its DiT layer windows stay lazy.
            w.materialize_accessed()?;
            Ok(dit)
        },
    )
}

/// Load the VAE (`vae` component) as a `Flux2Vae` — Ideogram's `AutoencoderKLFlux2` weights map
/// directly onto the FLUX.2 VAE (same architecture; `encoder.*`/`decoder.*`/`quant_conv`/`bn.*`,
/// conv weights transposed `[O,I,H,W]→[O,H,W,I]` at construction).
pub fn load_vae(root: &Path) -> Result<Flux2Vae> {
    load_vae_with(root, false, Flux2Vae::from_weights)
}

pub(crate) fn load_46_vae(root: &Path) -> Result<AutoencoderKl2d> {
    load_vae_with(root, true, |weights| {
        // Official Dev checkpoints store Flux2's BatchNorm buffers, while the reference
        // release uses explicit patch-major shift/scale constants outside the VAE.
        let mut config = Kl2dConfig::flux2(true, [128, 256, 512, 512]);
        config.compute_dtype = Kl2dComputeDtype::WeightDtypeOutputF32;
        config.batch_norm_stats = false;
        config.normalization = None;
        config.latent_space = None;
        AutoencoderKl2d::from_weights(weights, config)
    })
}

fn load_vae_with<V>(
    root: &Path,
    ideogram_46: bool,
    build: impl FnOnce(&Weights) -> Result<V>,
) -> Result<V> {
    let dir = root.join("vae");
    let plan = crate::weight_plan::ideogram_vae_plan();
    load_component(
        &dir,
        &plan,
        "vae",
        ideogram_46.then_some("diffusion_pytorch_model"),
        |w| {
            let vae = build(&w)?;
            w.materialize_accessed()?;
            Ok(vae)
        },
    )
}

/// Run the same lifecycle for converted 4.0 directories and exact 4.6 component file sets.
fn load_component<T>(
    dir: &Path,
    plan: &WeightPlan,
    component_id: &str,
    stem: Option<&str>,
    bind: impl FnOnce(Weights) -> Result<T>,
) -> Result<T> {
    let cancel = mlx_gen::CancelFlag::new();
    let mut hooks = NoopLifecycleHooks;
    let bind = |_: &CompiledWeightPlan, weights| bind(weights);
    if let Some(stem) = stem {
        let paths = resolve_46_paths(dir, stem)?;
        execute_weight_lifecycle_for_paths(
            WeightPlanBackend::Mlx,
            plan,
            component_id,
            dir,
            &paths,
            None,
            None,
            &cancel,
            &mut hooks,
            |_| Weights::from_paths(&paths, dir),
            |_, weights| Ok(weights),
            |_, weights| Ok(weights),
            |_, weights| Ok(weights),
            bind,
            |_, model| Ok(model),
            |model, _| Ok(model),
        )
    } else {
        mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
            plan,
            component_id,
            &mlx_gen::WeightsSource::Dir(dir.to_owned()),
            None,
            None,
            &cancel,
            &mut hooks,
            |_| Weights::from_dir(dir),
            |_, weights| Ok(weights),
            |_, weights| Ok(weights),
            |_, weights| Ok(weights),
            bind,
            |_, model| Ok(model),
            |model, _| Ok(model),
        )
    }
}

pub(crate) fn load_46_weights(dir: &Path, stem: &str) -> Result<Weights> {
    Weights::from_paths(&resolve_46_paths(dir, stem)?, dir)
}

fn resolve_46_paths(dir: &Path, stem: &str) -> Result<Vec<PathBuf>> {
    let roots = snapshot_shard_roots(dir)?;
    let index_name = format!("{stem}.safetensors.index.json");
    match resolve_indexed_safetensors_shards(dir, &index_name, &roots)? {
        Some(shards) => Ok(shards.into_iter().map(|s| s.loader_path).collect()),
        None => {
            // Validate the physical target. MLX needs the original extension-bearing
            // path when a Hugging Face snapshot links into its own blobs directory.
            resolve_safetensors_shards(dir, stem, &roots)?;
            Ok(vec![dir.join(format!("{stem}.safetensors"))])
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_index_loads_only_declared_shards() {
        let dir = tempfile::tempdir().unwrap();
        for (name, value) in [("first", 11u16), ("second", 22u16)] {
            let header =
                format!(r#"{{"{name}":{{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}}}"#);
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(header.as_bytes());
            file.extend_from_slice(&value.to_le_bytes());
            std::fs::write(dir.path().join(format!("{name}.safetensors")), file).unwrap();
        }
        std::fs::write(dir.path().join("unrelated.safetensors"), b"unrelated").unwrap();
        let index = dir
            .path()
            .join("diffusion_pytorch_model.safetensors.index.json");
        std::fs::write(
            &index,
            r#"{"weight_map":{"first":"first.safetensors","second":"second.safetensors"}}"#,
        )
        .unwrap();
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let weights = load_46_weights(dir.path(), "diffusion_pytorch_model").unwrap();
            assert_eq!(weights.keys().count(), 2);
            for key in ["first", "second"] {
                assert_eq!(
                    weights.require(key).unwrap().dtype(),
                    mlx_rs::Dtype::Bfloat16
                );
            }
        });
        std::fs::write(
            &index,
            r#"{"weight_map":{"first":"../outside.safetensors"}}"#,
        )
        .unwrap();
        assert!(resolve_46_paths(dir.path(), "diffusion_pytorch_model").is_err());
    }
}
