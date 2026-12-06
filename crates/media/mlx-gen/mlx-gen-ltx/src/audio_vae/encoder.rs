//! The LTX-2.5 height-causal audio encoder for training example preparation.
//!
//! Model reference: Lightricks/LTX-2 `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`,
//! `ltx_core/model/audio_vae/{audio_vae,downsample}.py`. The released LTX-2.5
//! audio VAE component carries the encoder and the shared latent statistics.

use mlx_rs::ops::{divide, subtract};
use mlx_rs::{Array, Dtype};

use mlx_gen::nn::silu;
use mlx_gen::weights::{to_dtype, Weights};
use mlx_gen::{Error, Result};

use super::{f32, pixel_norm, range_idx, AudioVaeConfig, CausalConv2d, ResnetBlock};

const CHANNELS: i32 = 2;
const MEL_BINS: i32 = 64;
const LATENT_CHANNELS: i32 = 8;
const DOWNSAMPLE_FACTOR: i32 = crate::positions::AUDIO_LATENT_DOWNSAMPLE_FACTOR as i32;
const LATENT_BINS: i32 = MEL_BINS / DOWNSAMPLE_FACTOR;
const ENCODER_PREFIX: &str = "audio_vae.encoder.";
const MEAN_KEY: &str = "audio_vae.per_channel_statistics.mean-of-means";
const STD_KEY: &str = "audio_vae.per_channel_statistics.std-of-means";

struct DownLevel {
    blocks: [ResnetBlock; 2],
    downsample: Option<CausalConv2d>,
}

impl DownLevel {
    fn load(weights: &Weights, level: usize, with_downsample: bool) -> Result<Self> {
        let prefix = format!("down.{level}");
        let blocks = [
            ResnetBlock::load(weights, &format!("{prefix}.block.0"))?,
            ResnetBlock::load(weights, &format!("{prefix}.block.1"))?,
        ];
        let downsample = if with_downsample {
            let mut conv = CausalConv2d::load(weights, &format!("{prefix}.downsample.conv"), true)?;
            if conv.w.shape()[1..3] != [3, 3] {
                return Err(Error::Msg(format!(
                    "ltx audio_vae encoder: {prefix}.downsample.conv requires a 3x3 kernel"
                )));
            }
            // Height is causal, and the stride-two frequency convolution pairs bins from zero.
            // This differs from the frequency padding of the stride-one residual convolutions.
            conv.pad_left = 0;
            conv.pad_right = 1;
            conv.stride = 2;
            Some(conv)
        } else {
            None
        };
        Ok(Self { blocks, downsample })
    }

    fn forward(&self, input: &Array) -> Result<Array> {
        let features = self.blocks[1].forward(&self.blocks[0].forward(input)?)?;
        match &self.downsample {
            Some(downsample) => downsample.forward(&features),
            None => Ok(features),
        }
    }
}

/// The released LTX-2.5 encoder. The mel transform and clip resampling belong to its caller.
pub struct AudioEncoder {
    conv_in: CausalConv2d,
    down: [DownLevel; 3],
    mid: [ResnetBlock; 2],
    conv_out: CausalConv2d,
    mean_of_means: Array,
    std_of_means: Array,
}

impl AudioEncoder {
    /// Load the canonical audio VAE component before any decoder-only key/layout conversion.
    /// Canonical convolution weights use OIHW. The shared MLX codec layers consume OHWI.
    pub fn from_weights(weights: &Weights, config: &AudioVaeConfig) -> Result<Self> {
        validate_config(config)?;
        let mean_of_means = f32(weights, MEAN_KEY)?;
        let std_of_means = f32(weights, STD_KEY)?;
        for (key, stats) in [(MEAN_KEY, &mean_of_means), (STD_KEY, &std_of_means)] {
            if stats.shape() != [LATENT_CHANNELS * LATENT_BINS] {
                return Err(Error::Msg(format!(
                    "ltx audio_vae encoder: {key} must have shape [{}], got {:?}",
                    LATENT_CHANNELS * LATENT_BINS,
                    stats.shape()
                )));
            }
        }
        let mut weights =
            weights.select_renamed(|key| key.strip_prefix(ENCODER_PREFIX).map(str::to_owned));
        let kernels: Vec<_> = weights
            .keys()
            .filter(|key| key.ends_with(".weight"))
            .map(str::to_owned)
            .collect();
        for key in kernels {
            let kernel = weights.require(&key)?;
            if kernel.ndim() != 4 {
                return Err(Error::Msg(format!(
                    "ltx audio_vae encoder: {ENCODER_PREFIX}{key} must be OIHW, got {:?}",
                    kernel.shape()
                )));
            }
            weights.insert(key, kernel.transpose_axes(&[0, 2, 3, 1])?);
        }

        Ok(Self {
            conv_in: CausalConv2d::load(&weights, "conv_in.conv", true)?,
            down: [
                DownLevel::load(&weights, 0, true)?,
                DownLevel::load(&weights, 1, true)?,
                DownLevel::load(&weights, 2, false)?,
            ],
            mid: [
                ResnetBlock::load(&weights, "mid.block_1")?,
                ResnetBlock::load(&weights, "mid.block_2")?,
            ],
            conv_out: CausalConv2d::load(&weights, "conv_out.conv", true)?,
            mean_of_means,
            std_of_means,
        })
    }

    /// Encode a mel spectrogram `[B, 2, T, 64]` into normalized latents `[B, 8, ceil(T/4), 16]`.
    pub fn encode(&self, mel: &Array) -> Result<Array> {
        let [batch, time, mel_bins, _] = output_geometry(mel.shape())?;
        let input = to_dtype(mel, Dtype::Float32)?.transpose_axes(&[0, 2, 3, 1])?;
        let mut features = self.conv_in.forward(&input)?;
        for level in &self.down {
            features = level.forward(&features)?;
        }
        for block in &self.mid {
            features = block.forward(&features)?;
        }
        let posterior = self.conv_out.forward(&silu(&pixel_norm(&features)?)?)?;
        if posterior.shape() != [batch, time, mel_bins, 2 * LATENT_CHANNELS] {
            return Err(Error::Msg(format!(
                "ltx audio_vae encoder: unexpected posterior shape {:?}",
                posterior.shape()
            )));
        }

        // The second half of the posterior holds log variances. Training uses the normalized
        // means, with the checkpoint statistics flattened in (channel, frequency) order.
        let means = posterior
            .take_axis(range_idx(0, LATENT_CHANNELS), 3)?
            .transpose_axes(&[0, 1, 3, 2])?
            .reshape(&[batch, time, LATENT_CHANNELS * LATENT_BINS])?;
        let normalized = divide(&subtract(&means, &self.mean_of_means)?, &self.std_of_means)?;
        Ok(normalized
            .reshape(&[batch, time, LATENT_CHANNELS, LATENT_BINS])?
            .transpose_axes(&[0, 2, 1, 3])?)
    }
}

fn validate_config(config: &AudioVaeConfig) -> Result<()> {
    if config.ch != 128
        || config.ch_mult != [1, 2, 4]
        || config.num_res_blocks != 2
        || config.z_channels != LATENT_CHANNELS
        || config.mel_bins != MEL_BINS
        || config.out_ch != CHANNELS
        || config.mid_block_add_attention
    {
        return Err(Error::Msg(
            "ltx audio_vae encoder: expected the released LTX-2.5 audio VAE configuration".into(),
        ));
    }
    Ok(())
}

// Shape in the channels-last codec layout, before the means/log-variances split.
fn output_geometry(mel_shape: &[i32]) -> Result<[i32; 4]> {
    match *mel_shape {
        [batch, CHANNELS, time, MEL_BINS] if batch > 0 && time > 0 => Ok([
            batch,
            (time - 1) / DOWNSAMPLE_FACTOR + 1,
            LATENT_BINS,
            LATENT_CHANNELS,
        ]),
        _ => Err(Error::Msg(format!(
            "ltx audio_vae encoder: expected [B, {CHANNELS}, T, {MEL_BINS}] with positive B and T, got {mel_shape:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_geometry_preserves_the_first_frame_and_rounds_up() {
        for (time, expected) in [(1, 1), (4, 1), (5, 2), (8, 2), (9, 3), (513, 129)] {
            assert_eq!(
                output_geometry(&[1, 2, time, 64]).unwrap(),
                [1, expected, 16, 8]
            );
        }
    }

    #[test]
    fn rejects_empty_or_noncanonical_audio_geometry() {
        for shape in [[0, 2, 1, 64], [1, 1, 1, 64], [1, 2, 0, 64], [1, 2, 1, 32]] {
            assert!(output_geometry(&shape).is_err());
        }
        assert!(output_geometry(&[1, 2, 64]).is_err());
        assert!(validate_config(&AudioVaeConfig::defaults()).is_ok());
        let mut config = AudioVaeConfig::defaults();
        config.mid_block_add_attention = true;
        assert!(validate_config(&config).is_err());
    }

    #[test]
    fn decoder_only_weights_report_missing_canonical_statistics() {
        let weights = Weights::from_map(Default::default());
        assert!(matches!(
            AudioEncoder::from_weights(&weights, &AudioVaeConfig::defaults()),
            Err(Error::MissingTensor(key)) if key == MEAN_KEY
        ));
    }
}
