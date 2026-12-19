//! Anima's VAE is the Qwen-Image `AutoencoderKLQwenImage` (`qwen_image_vae.safetensors`, z_dim 16,
//! 8× spatial, per-channel `latents_mean`/`latents_std` de-norm). We reuse `mlx_gen_qwen_image::QwenVae`
//! + its proven diffusers→internal key remap ([`mlx_gen_qwen_image::loader::remap_vae_keys`]) wholesale.
//!
//! The on-disk file uses the **original** Qwen VAE naming (`conv1`, `encoder.downsamples.N`,
//! `encoder.head.0`, `decoder.upsamples.N`, …), not the diffusers `AutoencoderKLQwenImage` naming the
//! remap expects. So we first port the Anima convert script's original→diffusers rename
//! (`convert_qwen_image_vae_state_dict`, rename-only — no tensor transpose), then hand the diffusers-
//! named weights to `remap_vae_keys` (which does the diffusers→internal rename + conv transposes +
//! `gamma`→1-D) and `QwenVae::from_weights`.

use std::path::Path;

use mlx_gen::weights::Weights;
use mlx_gen::Result;

pub use mlx_gen_qwen_image::QwenVae;

pub use gen_core_family::anima_vae::convert_vae_key;

/// The dtype the VAE runs (and is cast to at load) in: f32, the qwen-image golden convention — the
/// denoised latents are f32 and this avoids a mixed-dtype Conv3d, at a negligible memory cost for
/// the small VAE.
pub(crate) const VAE_DTYPE: mlx_rs::Dtype = mlx_rs::Dtype::Float32;

/// Load the Qwen-Image VAE from Anima's single-file `qwen_image_vae.safetensors`.
pub fn load_vae(path: impl AsRef<Path>) -> Result<QwenVae> {
    let (vae, diff) = vae_from_source(&Weights::from_file(path.as_ref())?)?;
    // Materialize at load (sc-24245; see `crate::loader::load_heavy_phase_with_stream`).
    diff.materialize_accessed()?;
    Ok(vae)
}

/// Build the VAE from the file's original-naming tensors (lazy: nothing is evaluated), returning it
/// with the converted weights it was built from. Shared by [`load_vae`] and the iOS pricing, which
/// builds it over shape-only placeholders to price its decode quanta.
pub(crate) fn vae_from_source(src: &Weights) -> Result<(QwenVae, Weights)> {
    // 1. original naming → diffusers `AutoencoderKLQwenImage` naming (rename-only).
    let mut diff = Weights::empty();
    let keys: Vec<String> = src.keys().map(String::from).collect();
    for k in &keys {
        diff.insert(convert_vae_key(k)?, src.require(k)?.clone());
    }
    diff.cast_all(VAE_DTYPE)?;
    // 2. diffusers → internal (rename + conv transposes + gamma→1-D), then assemble.
    mlx_gen_qwen_image::loader::remap_vae_keys(&mut diff)?;
    let vae = QwenVae::from_weights(&diff)?;
    Ok((vae, diff))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_vae_key_examples() {
        assert_eq!(
            convert_vae_key("conv1.weight").unwrap(),
            "quant_conv.weight"
        );
        assert_eq!(
            convert_vae_key("conv2.bias").unwrap(),
            "post_quant_conv.bias"
        );
        assert_eq!(
            convert_vae_key("encoder.conv1.weight").unwrap(),
            "encoder.conv_in.weight"
        );
        assert_eq!(
            convert_vae_key("decoder.conv1.bias").unwrap(),
            "decoder.conv_in.bias"
        );
        assert_eq!(
            convert_vae_key("encoder.head.0.gamma").unwrap(),
            "encoder.norm_out.gamma"
        );
        assert_eq!(
            convert_vae_key("encoder.head.2.weight").unwrap(),
            "encoder.conv_out.weight"
        );
        assert_eq!(
            convert_vae_key("decoder.head.0.gamma").unwrap(),
            "decoder.norm_out.gamma"
        );
        // encoder downsample resnet: flat index preserved, residual leaf renamed.
        assert_eq!(
            convert_vae_key("encoder.downsamples.0.residual.2.weight").unwrap(),
            "encoder.down_blocks.0.conv1.weight"
        );
        // decoder upsample: index 3 is the upsampler resample conv.
        assert_eq!(
            convert_vae_key("decoder.upsamples.3.resample.1.weight").unwrap(),
            "decoder.up_blocks.0.upsamplers.0.resample.1.weight"
        );
        // decoder upsample resnet: index 0 → block 0, resnet 0.
        assert_eq!(
            convert_vae_key("decoder.upsamples.0.residual.0.gamma").unwrap(),
            "decoder.up_blocks.0.resnets.0.norm1.gamma"
        );
        // mid-block attention.
        assert_eq!(
            convert_vae_key("encoder.middle.1.to_q.weight").unwrap(),
            "encoder.mid_block.attentions.0.to_q.weight"
        );
    }
}
