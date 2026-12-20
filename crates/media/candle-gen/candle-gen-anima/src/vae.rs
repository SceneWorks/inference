//! Anima's VAE is the Qwen-Image `AutoencoderKLQwenImage` (`qwen_image_vae.safetensors`, z_dim 16,
//! 8× spatial, per-channel `latents_mean`/`latents_std` de-norm). We reuse
//! [`candle_gen_qwen_image::vae::QwenVae`] wholesale.
//!
//! The on-disk file uses the **original** Qwen VAE naming (`conv1`, `encoder.downsamples.N`,
//! `decoder.upsamples.N`, `head.0`, `middle.N`, …). The candle `QwenVae` reads the **diffusers**
//! `AutoencoderKLQwenImage` naming (`post_quant_conv`, `decoder.conv_in`, `decoder.mid_block.*`,
//! `decoder.up_blocks.*`, `decoder.norm_out`, …) directly. So we port the Anima convert script's
//! original→diffusers **rename** ([`convert_vae_key`], rename-only — no tensor transpose; the candle
//! `QwenVae` reduces the native 5-D Conv3d weights + flattens `gamma` itself) and build a VarBuilder
//! from the renamed f32 tensors. (This is the candle counterpart of the MLX `vae.rs`, which chains
//! `convert_vae_key` → `remap_vae_keys`; candle needs no `remap_vae_keys` because its `QwenVae` speaks
//! the diffusers naming + native conv layout directly.)

use std::path::Path;

use candle_gen::candle_core::{DType, Device};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::loader::{remap_file_var_builder, SourceView};
use candle_gen::Result;

pub use candle_gen_qwen_image::vae::{QwenVae, QwenVaeEncoder};

pub use gen_core_family::anima_vae::convert_vae_key;

/// The dtype every Anima VAE tensor is materialized at: f32 (the qwen-image golden convention —
/// the denoised latents are f32 and this avoids a mixed-dtype conv), **not** the DiT's bf16.
///
/// It is a named constant because `memory_strategy::VAE_FLOAT_WIDTH` prices the resident decoder
/// against it; the two must not drift, and a unit test pins them together.
pub const LOAD_DTYPE: DType = DType::F32;

/// The on-disk key prefixes of the tensors [`load_vae`] materializes — the decode half, which is
/// all `QwenVae::new` (decode-only) reads: `decoder.*` and the `conv2.*` post-quant conv, which
/// [`convert_vae_key`] renames to `decoder.*` / `post_quant_conv.*` (a file already in diffusers
/// naming keeps `post_quant_conv.*`). `encoder.*` and `conv1.*` (`quant_conv`) are the encoder
/// half only [`load_vae_encoder`] — the training-time latent cache — opens. Named so
/// `memory_strategy` prices exactly the tensors this loader lands on device (epic SC-22657, E1).
pub const DECODER_KEY_PREFIXES: &[&str] = &["decoder.", "conv2.", "post_quant_conv."];

/// Whether an on-disk VAE key belongs to the decode half [`load_vae`] materializes.
pub fn is_decoder_key(key: &str) -> bool {
    DECODER_KEY_PREFIXES
        .iter()
        .any(|prefix| key.starts_with(prefix))
}

/// Load the **decode half** of the Qwen-Image VAE from Anima's single-file
/// `qwen_image_vae.safetensors` on `device` at [`LOAD_DTYPE`].
///
/// Only [`DECODER_KEY_PREFIXES`] are read (a header-only component mapping):
/// `QwenVae` is decode-only, so materializing the encoder tower too — as the whole-file
/// `Weights::from_file` did — put a transient it never read on the device and made the priced
/// decoder disagree with the resident one.
pub fn load_vae(path: impl AsRef<Path>, device: &Device) -> Result<QwenVae> {
    let vb = original_vae_builder(path.as_ref(), device, is_decoder_key)?;
    QwenVae::new(vb).map_err(Into::into)
}

/// Load only Anima's Qwen-Image VAE encoder for training-time image caching, at [`LOAD_DTYPE`].
pub fn load_vae_encoder(path: impl AsRef<Path>, device: &Device) -> Result<QwenVaeEncoder> {
    let vb = original_vae_builder(path.as_ref(), device, |_| true)?;
    QwenVaeEncoder::new(vb).map_err(Into::into)
}

fn original_vae_builder(
    path: &Path,
    device: &Device,
    select: impl Fn(&str) -> bool,
) -> Result<VarBuilder<'static>> {
    remap_file_var_builder(path, LOAD_DTYPE, device, |key, _| {
        Ok(if select(key) {
            vec![SourceView::Whole(convert_vae_key(key)?)]
        } else {
            Vec::new()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `load_vae` reads only [`DECODER_KEY_PREFIXES`]; every original-naming key that converts
    /// into the `decoder.` / `post_quant_conv.` namespace `QwenVae::new` reads must be selected,
    /// and every encoder-half key must not be. *Mutation that reds this:* dropping `conv2.` from
    /// the prefix list (the post-quant conv would be missing from the build).
    #[test]
    fn decoder_key_prefixes_select_exactly_the_keys_qwen_vae_reads() {
        for key in [
            "conv2.weight",
            "conv2.bias",
            "decoder.conv1.weight",
            "decoder.middle.0.residual.0.gamma",
            "decoder.upsamples.3.resample.1.weight",
            "decoder.head.0.gamma",
            "decoder.head.2.weight",
            "post_quant_conv.weight",
        ] {
            assert!(is_decoder_key(key), "{key} is read by the decoder");
            let converted = convert_vae_key(key).unwrap();
            assert!(
                converted.starts_with("decoder.") || converted.starts_with("post_quant_conv."),
                "{key} -> {converted}"
            );
        }
        for key in [
            "conv1.weight",
            "encoder.conv1.weight",
            "encoder.downsamples.0.residual.0.gamma",
            "encoder.middle.1.residual.0.gamma",
            "encoder.head.2.weight",
            "quant_conv.weight",
        ] {
            assert!(!is_decoder_key(key), "{key} is encoder-only");
        }
    }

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
        // mid-block attention (fused to_qkv is preserved — candle QwenVae reads to_qkv/proj).
        assert_eq!(
            convert_vae_key("decoder.middle.1.to_qkv.weight").unwrap(),
            "decoder.mid_block.attentions.0.to_qkv.weight"
        );
        assert_eq!(
            convert_vae_key("decoder.middle.0.residual.0.gamma").unwrap(),
            "decoder.mid_block.resnets.0.norm1.gamma"
        );
    }
}
