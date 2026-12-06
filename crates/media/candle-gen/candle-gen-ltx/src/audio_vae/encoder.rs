//! LTX-2.5 audio VAE encoder for training preparation. Geometry and names match the
//! encoder half of the official audio-VAE component (SW-7457).
//!
//! The same causal convolution and PixelNorm ResNet blocks serve the decoder. The
//! encoder's stride-two convolutions pad time on the left and frequency on the right.

use candle_gen::candle_core::{DType, Result, Tensor};
use candle_gen::candle_nn::{ops::silu, VarBuilder};

use super::{pixel_norm, CausalConv2d, ConvGeometry, ResnetBlock};
use crate::config::{AudioVaeConfig, AUDIO_LATENT_DOWNSAMPLE_FACTOR};

struct DownLevel {
    blocks: Vec<ResnetBlock>,
    downsample: Option<CausalConv2d>,
}

/// Encode stereo log-mel input into the normalized latent grid used by LTX-2.5 training.
pub struct AudioEncoder {
    conv_in: CausalConv2d,
    down: Vec<DownLevel>,
    mid_block_1: ResnetBlock,
    mid_block_2: ResnetBlock,
    conv_out: CausalConv2d,
    mean_of_means: Tensor,
    std_of_means: Tensor,
    mel_channels: usize,
    mel_bins: usize,
    latent_channels: usize,
    latent_bins: usize,
}

impl AudioEncoder {
    /// Load encoder tensors and latent statistics from the canonical `audio_vae` prefix.
    pub fn load(vb: &VarBuilder<'_>, cfg: &AudioVaeConfig) -> Result<Self> {
        // The shipped LTX-2.5 component shares the 2.3 stereo PixelNorm topology.
        // The 2.5 checkpoint has no attention and predicts means and log variances.
        if cfg != &AudioVaeConfig::ltx_2_3() {
            candle_gen::candle_core::bail!(
                "unsupported LTX-2.5 audio encoder configuration: expected the shipped stereo PixelNorm VAE, got {cfg:?}"
            );
        }
        if !vb.contains_tensor("encoder.conv_in.conv.weight") {
            candle_gen::candle_core::bail!(
                "LTX-2.5 audio encoding requires the full audio VAE component: encoder.conv_in.conv.weight is missing"
            );
        }

        let mel_channels = cfg.out_ch as usize;
        let mel_bins = cfg.mel_bins as usize;
        let latent_channels = cfg.z_channels as usize;
        let latent_bins = mel_bins / AUDIO_LATENT_DOWNSAMPLE_FACTOR as usize;
        let vb = vb.to_dtype(DType::F32);
        let conv_in = CausalConv2d::load(&vb, "encoder.conv_in.conv")?;
        let conv_out = CausalConv2d::load(&vb, "encoder.conv_out.conv")?;
        if conv_in.w.dim(1)? != mel_channels || conv_out.w.dim(0)? != latent_channels * 2 {
            candle_gen::candle_core::bail!(
                "LTX-2.5 audio encoder must take {mel_channels} input channels and return {} posterior channels",
                latent_channels * 2
            );
        }
        let mut down = Vec::with_capacity(cfg.num_resolutions());
        for level in 0..cfg.num_resolutions() {
            let prefix = format!("encoder.down.{level}");
            let mut blocks = Vec::with_capacity(cfg.num_res_blocks as usize);
            for block in 0..cfg.num_res_blocks {
                blocks.push(ResnetBlock::load(&vb, &format!("{prefix}.block.{block}"))?);
            }
            let downsample = if level + 1 < cfg.num_resolutions() {
                Some(CausalConv2d::load_with_geometry(
                    &vb,
                    &format!("{prefix}.downsample.conv"),
                    ConvGeometry::Downsample,
                )?)
            } else {
                None
            };
            down.push(DownLevel { blocks, downsample });
        }

        let stats_shape = (1, latent_channels, 1, latent_bins);
        Ok(Self {
            conv_in,
            down,
            mid_block_1: ResnetBlock::load(&vb, "encoder.mid.block_1")?,
            mid_block_2: ResnetBlock::load(&vb, "encoder.mid.block_2")?,
            conv_out,
            mean_of_means: vb
                .get_unchecked("per_channel_statistics.mean-of-means")?
                .reshape(stats_shape)?,
            std_of_means: vb
                .get_unchecked("per_channel_statistics.std-of-means")?
                .reshape(stats_shape)?,
            mel_channels,
            mel_bins,
            latent_channels,
            latent_bins,
        })
    }

    /// Input is `[batch, 2, mel_frames, 64]`. Output is `[batch, 8, ceil(mel_frames / 4), 16]`.
    pub fn encode(&self, mel: &Tensor) -> Result<Tensor> {
        let (batch, channels, frames, bins) = mel.dims4()?;
        if batch == 0 || channels != self.mel_channels || frames == 0 || bins != self.mel_bins {
            candle_gen::candle_core::bail!(
                "LTX-2.5 audio encoder needs [batch, {}, nonzero frames, {}] log-mel input, got {:?}",
                self.mel_channels,
                self.mel_bins,
                mel.dims()
            );
        }
        let mut hidden = self.conv_in.forward(&mel.to_dtype(DType::F32)?)?;
        for stage in &self.down {
            for block in &stage.blocks {
                hidden = block.forward(&hidden)?;
            }
            if let Some(downsample) = &stage.downsample {
                hidden = downsample.forward(&hidden)?;
            }
        }
        hidden = self.mid_block_1.forward(&hidden)?;
        hidden = self.mid_block_2.forward(&hidden)?;
        let posterior = self.conv_out.forward(&silu(&pixel_norm(&hidden)?)?)?;

        let means = posterior.narrow(1, 0, self.latent_channels)?;
        let expected = (
            batch,
            self.latent_channels,
            frames.div_ceil(AUDIO_LATENT_DOWNSAMPLE_FACTOR as usize),
            self.latent_bins,
        );
        if means.dims4()? != expected {
            candle_gen::candle_core::bail!(
                "LTX-2.5 audio encoder produced {:?}, expected {expected:?}",
                means.dims()
            );
        }
        // Statistics flatten (channel, mel-bin) in that order. Broadcast each value
        // over time in NCHW so normalization needs no activation transpose or copy.
        means
            .broadcast_sub(&self.mean_of_means)?
            .broadcast_div(&self.std_of_means)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    #[test]
    fn acoustic_encoder_loads_the_official_component_key_layout() {
        // Only exercise shape and key lookup. The fixture records the official component header,
        // while the tensor values here are placeholders and never reach an encoder forward pass.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../docs/reference/sc-18765-vae-keysets/ltx-vae-keysets.json"
        )))
        .unwrap();
        let audio = fixture["components"]["ltx_2_5_audio_vae"]["tensors"]
            .as_object()
            .unwrap();
        let tensors = audio
            .iter()
            .filter(|(key, _)| {
                key.starts_with("audio_vae.encoder.")
                    || key.starts_with("audio_vae.per_channel_statistics.")
            })
            .map(|(key, dimensions)| {
                let mut shape: Vec<usize> = dimensions
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_u64().unwrap() as usize)
                    .collect();
                if key.ends_with(".weight") && shape.len() == 4 {
                    // The constructor validates boundary channels and strided kernel size. Keep
                    // those dimensions, and make all other channels cheap to allocate.
                    if !key.ends_with("encoder.conv_out.conv.weight") {
                        shape[0] = 2;
                    }
                    shape[1] = 2;
                } else if key.ends_with(".bias") && !key.ends_with("encoder.conv_out.conv.bias") {
                    shape[0] = 2;
                }
                let tensor = Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap();
                (key.clone(), tensor)
            })
            .collect();
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
        assert!(AudioEncoder::load(&vb, &AudioVaeConfig::ltx_2_3()).is_err());
        AudioEncoder::load(&vb.pp("audio_vae"), &AudioVaeConfig::ltx_2_3())
            .expect("Candle should consume the full LTX-2.5 encoder namespace as published");
    }

    #[test]
    fn causal_downsampling_uses_the_official_padding_and_stride() {
        // Order is (stride, top, left, right). Symmetrically padding frequency here
        // would otherwise produce the same shape while shifting every latent frequency bin.
        assert_eq!(
            ConvGeometry::Downsample.parameters(3, 3).unwrap(),
            (2, 2, 0, 1)
        );
        assert!(ConvGeometry::Downsample.parameters(2, 3).is_err());
        assert_eq!(ConvGeometry::Causal.parameters(3, 3).unwrap(), (1, 2, 1, 1));
    }
}
