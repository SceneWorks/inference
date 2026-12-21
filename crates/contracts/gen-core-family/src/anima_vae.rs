//! Shared Anima original-Qwen VAE checkpoint key conversion.

use gen_core::{Error, Result};

/// Port of the Anima convert script's `rename_residual_key` (diffusers resnet leaf names).
fn rename_residual_key(key: &str) -> String {
    key.replace(".residual.0.", ".norm1.")
        .replace(".residual.2.", ".conv1.")
        .replace(".residual.3.", ".norm2.")
        .replace(".residual.6.", ".conv2.")
        .replace(".shortcut.", ".conv_shortcut.")
}

/// Port of `rename_mid_key`.
fn rename_mid_key(key: &str) -> String {
    let k = key
        .replace(".middle.0.", ".mid_block.resnets.0.")
        .replace(".middle.1.", ".mid_block.attentions.0.")
        .replace(".middle.2.", ".mid_block.resnets.1.");
    rename_residual_key(&k)
}

/// Port of `rename_decoder_upsample_key` (flat `decoder.upsamples.N` → grouped up_blocks).
fn rename_decoder_upsample_key(key: &str) -> Result<String> {
    let suffix = key.strip_prefix("decoder.upsamples.").unwrap_or(key);
    let invalid = || Error::Msg(format!("anima VAE: invalid decoder upsample key {key}"));
    let (index_str, rest) = suffix.split_once('.').ok_or_else(invalid)?;
    if rest.is_empty() || !index_str.bytes().all(|c| c.is_ascii_digit()) {
        return Err(invalid());
    }
    let index: usize = index_str.parse().map_err(|_| invalid())?;
    let new_key = if index == 3 || index == 7 || index == 11 {
        let block_index = (index - 3) / 4;
        format!("decoder.up_blocks.{block_index}.upsamplers.0.{rest}")
    } else {
        let block_index = index / 4;
        let resnet_index = index % 4;
        format!("decoder.up_blocks.{block_index}.resnets.{resnet_index}.{rest}")
    };
    Ok(rename_residual_key(&new_key))
}

/// Map one original-naming Qwen VAE key to its diffusers `AutoencoderKLQwenImage` name (port of
/// `convert_qwen_image_vae_state_dict`, rename-only). Both providers consume the resulting diffusers key.
pub fn convert_vae_key(key: &str) -> Result<String> {
    Ok(if let Some(rest) = key.strip_prefix("conv1.") {
        format!("quant_conv.{rest}")
    } else if let Some(rest) = key.strip_prefix("conv2.") {
        format!("post_quant_conv.{rest}")
    } else if let Some(rest) = key.strip_prefix("encoder.conv1.") {
        format!("encoder.conv_in.{rest}")
    } else if let Some(rest) = key.strip_prefix("decoder.conv1.") {
        format!("decoder.conv_in.{rest}")
    } else if let Some(rest) = key.strip_prefix("encoder.downsamples.") {
        rename_residual_key(&format!("encoder.down_blocks.{rest}"))
    } else if key.starts_with("decoder.upsamples.") {
        return rename_decoder_upsample_key(key);
    } else if key.starts_with("encoder.middle.") || key.starts_with("decoder.middle.") {
        rename_mid_key(key)
    } else if let Some(rest) = key.strip_prefix("encoder.head.0.") {
        format!("encoder.norm_out.{rest}")
    } else if let Some(rest) = key.strip_prefix("encoder.head.2.") {
        format!("encoder.conv_out.{rest}")
    } else if let Some(rest) = key.strip_prefix("decoder.head.0.") {
        format!("decoder.norm_out.{rest}")
    } else if let Some(rest) = key.strip_prefix("decoder.head.2.") {
        format!("decoder.conv_out.{rest}")
    } else {
        rename_residual_key(key)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_decoder_indices_never_create_negative_resnet_keys() {
        for key in [
            "decoder.upsamples.bad.residual.0.gamma",
            "decoder.upsamples.-1.residual.0.gamma",
            "decoder.upsamples.3",
            "decoder.upsamples.3.",
        ] {
            assert!(convert_vae_key(key).is_err(), "{key}");
        }
        assert_eq!(
            convert_vae_key("decoder.upsamples.3.resample.1.weight").unwrap(),
            "decoder.up_blocks.0.upsamplers.0.resample.1.weight"
        );
        assert_eq!(
            convert_vae_key("decoder.upsamples.4.residual.2.weight").unwrap(),
            "decoder.up_blocks.1.resnets.0.conv1.weight"
        );
    }
}
