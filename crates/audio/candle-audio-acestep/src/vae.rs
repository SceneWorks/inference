//! The ACE-Step 1.5 **`AutoencoderOobleck` decoder** (sc-12842) — the stereo music VAE decode
//! path, ported from the diffusers `OobleckDecoder`:
//!
//! ```text
//!   z [B, 64, T] → conv1 WNConv1d(64 → channels·mult[-1], k7, p3)
//!     5 × OobleckDecoderBlock(in → out, stride s):
//!         Snake1d → WNConvTranspose1d(k=2s, s, p=⌈s/2⌉) → 3 × ResidualUnit(dil 1/3/9)
//!     Snake1d → WNConv1d(channels → 2, k7, p3, bias=False) → waveform [B, 2, T·1920]
//! ```
//!
//! `channel_multiples = [1,2,4,8,16]` and `downsampling_ratios = [2,4,4,6,10]` are read from the
//! VAE config; the decoder walks them in reverse (widest channels + coarsest upsample first).
//!
//! ## Weight-norm resolution
//!
//! Oobleck's convolutions are `weight_norm`-parametrized. Depending on the export, the checkpoint
//! stores either the folded effective `.weight`, the classic `.weight_g`/`.weight_v` pair, or the
//! `torch.nn.utils.parametrizations.weight_norm` `.parametrizations.weight.original0/original1`
//! pair. `resolve_weight_norm` handles all three (`w = g · v / ‖v‖`, norm over all dims except 0).
//!
//! Latents arrive scaled by the VAE's `scaling_factor`/`std`; ACE-Step folds that into the
//! transformer output, so this decoder consumes the latents as handed to it (no extra rescale).

use std::collections::HashMap;
use std::path::Path;

use candle_audio::candle_core::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_audio::codec::{
    AudioCodecDescriptor, AudioCodecKind, AudioLatentCodec, CancelFlag, AUDIO_CODEC_TILING_LAW,
};
use candle_audio::oobleck::{
    fold_candle_conv1d, OobleckConv1d, OobleckConvT1d, OobleckDecoderBlock, OobleckEncoderBlock,
    OobleckResidualUnit, OobleckSnakeBeta,
};
use candle_audio::{neural_codec, AudioError, Result};
use candle_nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};

use crate::config::VaeConfig;

/// The VAE safetensors file inside `vae/`.
pub const VAE_FILE: &str = "diffusion_pytorch_model.safetensors";

/// Shared Oobleck SnakeBeta activation (`OobleckSnakeBeta::LogScale`), exponentiating `alpha`/`beta`
/// per forward pass (`sc-13251`).
type Snake = OobleckSnakeBeta;
type ResidualUnit = OobleckResidualUnit;
type DecoderBlock = OobleckDecoderBlock;
type EncoderBlock = OobleckEncoderBlock;

/// The loaded decode path.
pub struct OobleckDecoder {
    conv1: Conv1d,
    blocks: Vec<DecoderBlock>,
    snake_out: Snake,
    conv_out: Conv1d,
    hop_length: usize,
    audio_channels: usize,
    latent_channels: usize,
    sample_rate: u32,
}

/// A name→tensor view over the resolved checkpoint map, with weight-norm folding.
struct W<'a> {
    map: &'a HashMap<String, Tensor>,
}

impl W<'_> {
    fn get(&self, name: &str) -> Result<Tensor> {
        self.map
            .get(name)
            .cloned()
            .ok_or_else(|| AudioError::Msg(format!("acestep VAE: missing tensor {name:?}")))
    }

    fn snake(&self, name: &str) -> Result<Snake> {
        Ok(OobleckSnakeBeta::LogScale {
            alpha: self.get(&format!("{name}.alpha"))?,
            beta: self.get(&format!("{name}.beta"))?,
        })
    }

    fn conv(&self, name: &str, cfg: Conv1dConfig) -> Result<Conv1d> {
        let weight = self.get(&format!("{name}.weight"))?;
        let bias = self.map.get(&format!("{name}.bias")).cloned();
        Ok(Conv1d::new(weight, bias, cfg))
    }

    fn oobleck_conv(&self, name: &str, cfg: Conv1dConfig) -> Result<OobleckConv1d> {
        let c = self.conv(name, cfg)?;
        Ok(fold_candle_conv1d(&c, cfg)?)
    }

    fn oobleck_conv_transpose(
        &self,
        name: &str,
        cfg: ConvTranspose1dConfig,
    ) -> Result<OobleckConvT1d> {
        let weight = self.get(&format!("{name}.weight"))?;
        let bias = self.map.get(&format!("{name}.bias")).cloned();
        let ct = ConvTranspose1d::new(weight, bias, cfg);
        Ok(OobleckConvT1d::from_candle_conv_t(&ct, cfg)?)
    }

    fn residual_unit(&self, base: &str, dilation: usize) -> Result<ResidualUnit> {
        let pad = (7 - 1) * dilation / 2;
        Ok(OobleckResidualUnit {
            snake1: self.snake(&format!("{base}.snake1"))?,
            conv1: self.oobleck_conv(
                &format!("{base}.conv1"),
                Conv1dConfig {
                    padding: pad,
                    dilation,
                    ..Default::default()
                },
            )?,
            snake2: self.snake(&format!("{base}.snake2"))?,
            conv2: self.oobleck_conv(&format!("{base}.conv2"), Conv1dConfig::default())?,
        })
    }
}

/// Fold every `weight_norm` parametrization in `raw` to a plain `.weight`, tolerant of the three
/// common storage shapes (folded, `weight_g`/`weight_v`, `parametrizations.*.original0/1`) — the
/// shared commons resolver with the `w = g · v / ‖v‖` order this port is pinned to (sc-27263).
fn resolve_weight_norm(raw: &HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
    Ok(neural_codec::resolve_weight_norm_parametrized(
        raw,
        neural_codec::fold_weight_norm_gv,
    )?)
}

impl OobleckDecoder {
    /// Load the decode path from `vae/diffusion_pytorch_model.safetensors`. Only the
    /// `decoder.*` tensors are materialized; the encoder is skipped.
    pub fn load(path: &Path, cfg: &VaeConfig, device: &Device) -> Result<Self> {
        // Pull the decoder tensor set as a name→tensor map so weight-norm folding can see both
        // halves of each pair regardless of storage shape.
        let raw = read_decoder_tensors(path, device)?;
        let map = resolve_weight_norm(&raw)?;
        let w = W { map: &map };

        // The per-stage channel widths are carried by the loaded weight shapes; the decoder walks
        // the temporal ratios in reverse (widest channels + coarsest upsample first).
        let strides: Vec<usize> = cfg.downsampling_ratios.iter().rev().copied().collect();

        let conv1 = w.conv(
            "decoder.conv1",
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
        )?;
        let mut blocks = Vec::with_capacity(strides.len());
        for (i, &stride) in strides.iter().enumerate() {
            let base = format!("decoder.block.{i}");
            let up_cfg = ConvTranspose1dConfig {
                stride,
                padding: stride.div_ceil(2),
                output_padding: (2 * stride).saturating_sub(stride + 2 * stride.div_ceil(2)),
                ..Default::default()
            };
            blocks.push(OobleckDecoderBlock {
                snake: w.snake(&format!("{base}.snake1"))?,
                up: w.oobleck_conv_transpose(&format!("{base}.conv_t1"), up_cfg)?,
                res: [
                    w.residual_unit(&format!("{base}.res_unit1"), 1)?,
                    w.residual_unit(&format!("{base}.res_unit2"), 3)?,
                    w.residual_unit(&format!("{base}.res_unit3"), 9)?,
                ],
            });
        }
        let snake_out = w.snake("decoder.snake1")?;
        let conv_out = w.conv(
            "decoder.conv2",
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
        )?;
        Ok(Self {
            conv1,
            blocks,
            snake_out,
            conv_out,
            hop_length: cfg.hop_length(),
            audio_channels: cfg.audio_channels,
            latent_channels: cfg.decoder_input_channels,
            sample_rate: cfg.sampling_rate,
        })
    }

    pub fn hop_length(&self) -> usize {
        self.hop_length
    }

    pub fn audio_channels(&self) -> usize {
        self.audio_channels
    }

    /// Decode latents `[B, 64, T]` → waveform `[B, audio_channels, T·hop]`. `cancel` is polled
    /// between decoder stages (the upsampling blocks dominate the cost).
    pub fn decode(&self, z: &Tensor, cancel: &dyn Fn() -> bool) -> CandleResult<Option<Tensor>> {
        let mut x = __model_proof_output!(self.conv1.forward(z))?;
        for block in &self.blocks {
            if cancel() {
                return Ok(None);
            }
            x = block.forward(&x)?;
        }
        if cancel() {
            return Ok(None);
        }
        let x = __model_proof_output!(self.conv_out.forward(&self.snake_out.forward(&x)?))?;
        Ok(Some(x))
    }
}

impl AudioLatentCodec for OobleckDecoder {
    fn codec_descriptor(&self) -> AudioCodecDescriptor {
        AudioCodecDescriptor {
            codec_id: "oobleck_vae",
            kind: AudioCodecKind::OobleckVae,
            sample_rate_hz: self.sample_rate,
            output_channels: self.audio_channels as u16,
            latent_channels: self.latent_channels as u16,
            hop_length: self.hop_length as u32,
            causal: false,
            tiling_law: &AUDIO_CODEC_TILING_LAW,
        }
    }

    fn decode_latent(&self, latents: &Tensor, cancel: Option<&CancelFlag>) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(AudioError::Canceled);
        }
        self.decode(latents, &|| cancel.is_some_and(CancelFlag::is_cancelled))?
            .ok_or(AudioError::Canceled)
    }
}

/// Read the `decoder.*` tensors of a safetensors file into an f32 name→tensor map.
fn read_decoder_tensors(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>> {
    read_prefixed_tensors(path, device, "decoder.")
}

/// Read every tensor whose name starts with `prefix` into an f32 name→tensor map (the VAE ships
/// both `encoder.*` and `decoder.*` in one file; each path materializes only its half).
fn read_prefixed_tensors(
    path: &Path,
    device: &Device,
    prefix: &str,
) -> Result<HashMap<String, Tensor>> {
    let plan = crate::weight_plan::acestep_weight_plan();
    let cancel = candle_audio::gen_core::CancelFlag::new();
    let mut hooks = candle_audio::weight_plan::NoopLifecycleHooks;
    let paths = [path.to_path_buf()];
    let (out, _receipt) = candle_audio::weight_plan::execute_audio_checkpoint_lifecycle(
        &plan,
        "vae",
        &paths,
        None,
        &cancel,
        &mut hooks,
        || {
            let source = candle_audio::weights::AudioCheckpoint::open(path, device)?;
            let out = source.coefficients(DType::F32, device, |key| key.starts_with(prefix))?;
            Ok(out)
        },
    )?;
    if out.is_empty() {
        return Err(AudioError::Msg(format!(
            "{}: no {prefix}* tensors — not an ACE-Step Oobleck VAE checkpoint",
            path.display()
        )));
    }
    Ok(out)
}

/// The ACE-Step 1.5 **`AutoencoderOobleck` encoder** (sc-12847) — the stereo music VAE *encode*
/// path used to latent-encode a source clip for prompted editing, ported from the diffusers
/// `OobleckEncoder`:
///
/// ```text
///   waveform [B, 2, T] → conv1 WNConv1d(2 → channels, k7, p3)
///     5 × OobleckEncoderBlock(in → out, downsample-stride s):
///         3 × ResidualUnit(dil 1/3/9) → Snake1d → WNConv1d(in → out, k=2s, s, p=⌈s/2⌉)
///     Snake1d → WNConv1d(channels·mult[-1] → 2·latent, k3, p1) → parameters [B, 2·64, T/1920]
///   mean, scale = parameters.chunk(2, dim=1)     # OobleckDiagonalGaussianDistribution
///   src_latents = mean.transpose(1, 2)           # [B, T/1920, 64] — the DiT src-latent space
/// ```
///
/// `downsampling_ratios = [2,4,4,6,10]` are walked in **forward** order (the mirror of the decoder,
/// which walks them reversed). The deterministic **mode** (the Gaussian mean) is used, not a
/// stochastic `.sample()`, so encoding a clip is reproducible (the gen-core seed law) — the mean is
/// the conditioning signal the reference feeds as `src_latents`, and the pinned `silence_latent`
/// buffer is itself a raw encoder mean, so no `scaling_factor` rescale is applied (the same space
/// the decoder consumes and the DiT integrates in).
pub struct OobleckEncoder {
    conv1: Conv1d,
    blocks: Vec<EncoderBlock>,
    snake_out: Snake,
    conv_out: Conv1d,
    hop_length: usize,
    latent_channels: usize,
    audio_channels: usize,
    sample_rate: u32,
}

impl OobleckEncoder {
    /// Load the encode path from `vae/diffusion_pytorch_model.safetensors`. Only the `encoder.*`
    /// tensors are materialized; the decoder is skipped.
    pub fn load(path: &Path, cfg: &VaeConfig, device: &Device) -> Result<Self> {
        let raw = read_prefixed_tensors(path, device, "encoder.")?;
        let map = resolve_weight_norm(&raw)?;
        let w = W { map: &map };

        // Forward-order temporal ratios (the mirror of the decoder's reversed walk).
        let strides: Vec<usize> = cfg.downsampling_ratios.to_vec();

        let conv1 = w.conv(
            "encoder.conv1",
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
        )?;
        let mut blocks = Vec::with_capacity(strides.len());
        for (i, &stride) in strides.iter().enumerate() {
            let base = format!("encoder.block.{i}");
            blocks.push(OobleckEncoderBlock {
                res: [
                    w.residual_unit(&format!("{base}.res_unit1"), 1)?,
                    w.residual_unit(&format!("{base}.res_unit2"), 3)?,
                    w.residual_unit(&format!("{base}.res_unit3"), 9)?,
                ],
                snake: w.snake(&format!("{base}.snake1"))?,
                down: w.oobleck_conv(
                    &format!("{base}.conv1"),
                    Conv1dConfig {
                        stride,
                        padding: stride.div_ceil(2),
                        ..Default::default()
                    },
                )?,
            });
        }
        let snake_out = w.snake("encoder.snake1")?;
        let conv_out = w.conv(
            "encoder.conv2",
            Conv1dConfig {
                padding: 1,
                ..Default::default()
            },
        )?;
        Ok(Self {
            conv1,
            blocks,
            snake_out,
            conv_out,
            hop_length: cfg.hop_length(),
            latent_channels: cfg.decoder_input_channels,
            audio_channels: cfg.audio_channels,
            sample_rate: cfg.sampling_rate,
        })
    }

    pub fn hop_length(&self) -> usize {
        self.hop_length
    }

    /// Encode a waveform `[1, audio_channels, T]` → deterministic latents `[1, T/hop, latent]`
    /// (the Gaussian **mean**, in the DiT src-latent space). `T` should be a multiple of
    /// [`hop_length`](Self::hop_length) (the caller pads); the strided convs otherwise floor the
    /// last partial frame. `cancel` is polled between downsampling stages.
    pub fn encode(
        &self,
        waveform: &Tensor,
        cancel: &dyn Fn() -> bool,
    ) -> CandleResult<Option<Tensor>> {
        let mut x = __model_proof_output!(self.conv1.forward(waveform))?;
        for block in &self.blocks {
            if cancel() {
                return Ok(None);
            }
            x = block.forward(&x)?;
        }
        if cancel() {
            return Ok(None);
        }
        let params = __model_proof_output!(self.conv_out.forward(&self.snake_out.forward(&x)?))?; // [1, 2·latent, T']
                                                                                                  // OobleckDiagonalGaussianDistribution: mean = first `latent` channels; deterministic mode.
        let mean = params.narrow(1, 0, self.latent_channels)?;
        Ok(Some(mean.transpose(1, 2)?.contiguous()?)) // [1, T', latent]
    }
}

impl AudioLatentCodec for OobleckEncoder {
    fn codec_descriptor(&self) -> AudioCodecDescriptor {
        AudioCodecDescriptor {
            codec_id: "oobleck_vae",
            kind: AudioCodecKind::OobleckVae,
            sample_rate_hz: self.sample_rate,
            output_channels: self.audio_channels as u16,
            latent_channels: self.latent_channels as u16,
            hop_length: self.hop_length as u32,
            causal: false,
            tiling_law: &AUDIO_CODEC_TILING_LAW,
        }
    }

    fn supports_encode(&self) -> bool {
        true
    }

    fn encode_audio(&self, audio: &Tensor, cancel: Option<&CancelFlag>) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(AudioError::Canceled);
        }
        let encoded = self
            .encode(audio, &|| cancel.is_some_and(CancelFlag::is_cancelled))?
            .ok_or(AudioError::Canceled)?;
        // `OobleckEncoder::encode` returns `[1, T', latent]` for DiT callers; `AudioLatentCodec`
        // standardizes on `[B, C_lat, T_lat]` matching `OobleckDecoder::decode`.
        Ok(encoded.transpose(1, 2)?.contiguous()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_audio::candle_core::Device;

    #[test]
    fn upsample_product_matches_hop_length() {
        let cfg: VaeConfig = serde_json::from_str(
            r#"{"audio_channels": 2, "channel_multiples": [1,2,4,8,16], "decoder_channels": 128,
                "decoder_input_channels": 64, "downsampling_ratios": [2,4,4,6,10],
                "encoder_hidden_size": 128, "sampling_rate": 48000}"#,
        )
        .unwrap();
        assert_eq!(cfg.hop_length(), 1920);
        // Per-stage output-padding rule makes each ConvTranspose1d exactly ×stride.
        for &s in &cfg.downsampling_ratios {
            let op = (2 * s).saturating_sub(s + 2 * s.div_ceil(2));
            for l in [1usize, 4, 25] {
                let out = (l - 1) * s + 2 * s + op - 2 * s.div_ceil(2);
                assert_eq!(out, s * l, "stride {s} len {l}");
            }
        }
    }

    #[test]
    fn encoder_downsample_product_matches_hop_length() {
        // The encoder walks the ratios in FORWARD order; each strided conv (k=2s, stride s,
        // padding ⌈s/2⌉) is exactly ×(1/s), so a hop-aligned input yields hop_length⁻¹ frames.
        let cfg: VaeConfig = serde_json::from_str(
            r#"{"audio_channels": 2, "channel_multiples": [1,2,4,8,16], "decoder_channels": 128,
                "decoder_input_channels": 64, "downsampling_ratios": [2,4,4,6,10],
                "encoder_hidden_size": 128, "sampling_rate": 48000}"#,
        )
        .unwrap();
        assert_eq!(cfg.hop_length(), 1920);
        for &s in &cfg.downsampling_ratios {
            let pad = s.div_ceil(2);
            let k = 2 * s;
            for frames_out in [1usize, 4, 25] {
                let t_in = frames_out * s;
                // Conv1d output length: floor((T + 2p − k)/s) + 1.
                let out = (t_in + 2 * pad - k) / s + 1;
                assert_eq!(out, frames_out, "stride {s}: {t_in} in → {frames_out} out");
            }
        }
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn snake_identity_at_zero() {
        let dev = Device::Cpu;
        let snake = Snake::LogScale {
            alpha: Tensor::ones((1, 2, 1), DType::F32, &dev).unwrap(),
            beta: Tensor::ones((1, 2, 1), DType::F32, &dev).unwrap(),
        };
        let x = Tensor::zeros((1, 2, 4), DType::F32, &dev).unwrap();
        assert_eq!(
            snake
                .forward(&x)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![0.0; 8]
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::snake_identity_at_zero");
    }

    #[test]
    fn weight_norm_folds_g_v_pair() {
        let dev = Device::Cpu;
        let mut raw = HashMap::new();
        raw.insert(
            "c.weight_g".into(),
            Tensor::ones((2, 1, 1), DType::F32, &dev).unwrap(),
        );
        let v = Tensor::from_vec(vec![3.0f32, 4.0, 0.0, 5.0], (2, 1, 2), &dev).unwrap();
        raw.insert("c.weight_v".into(), v);
        let out = resolve_weight_norm(&raw).unwrap();
        let w = out
            .get("c.weight")
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Row 0 norm 5 → [0.6, 0.8]; row 1 norm 5 → [0, 1].
        assert!((w[0] - 0.6).abs() < 1e-6 && (w[1] - 0.8).abs() < 1e-6);
        assert!((w[2] - 0.0).abs() < 1e-6 && (w[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn encode_audio_returns_channel_first_while_encode_preserves_dit_layout() {
        let dev = Device::Cpu;
        let audio_ch = 2usize;
        let latent_ch = 4usize;
        let hidden = 4usize;

        let conv1 = Conv1d::new(
            Tensor::zeros((hidden, audio_ch, 7), DType::F32, &dev).unwrap(),
            Some(Tensor::zeros(hidden, DType::F32, &dev).unwrap()),
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
        );
        let snake_out = Snake::LogScale {
            alpha: Tensor::ones((1, hidden, 1), DType::F32, &dev).unwrap(),
            beta: Tensor::ones((1, hidden, 1), DType::F32, &dev).unwrap(),
        };
        let bias: Vec<f32> = (0..(2 * latent_ch)).map(|i| i as f32 + 1.0).collect();
        let conv_out = Conv1d::new(
            Tensor::zeros((2 * latent_ch, hidden, 3), DType::F32, &dev).unwrap(),
            Some(Tensor::from_vec(bias, 2 * latent_ch, &dev).unwrap()),
            Conv1dConfig {
                padding: 1,
                ..Default::default()
            },
        );
        let encoder = OobleckEncoder {
            conv1,
            blocks: Vec::new(),
            snake_out,
            conv_out,
            hop_length: 1,
            latent_channels: latent_ch,
            audio_channels: audio_ch,
            sample_rate: 48_000,
        };
        let dec = OobleckDecoder {
            conv1: Conv1d::new(
                Tensor::zeros((hidden, latent_ch, 7), DType::F32, &dev).unwrap(),
                Some(Tensor::zeros(hidden, DType::F32, &dev).unwrap()),
                Conv1dConfig {
                    padding: 3,
                    ..Default::default()
                },
            ),
            blocks: Vec::new(),
            snake_out: Snake::LogScale {
                alpha: Tensor::ones((1, hidden, 1), DType::F32, &dev).unwrap(),
                beta: Tensor::ones((1, hidden, 1), DType::F32, &dev).unwrap(),
            },
            conv_out: Conv1d::new(
                Tensor::zeros((audio_ch, hidden, 7), DType::F32, &dev).unwrap(),
                None,
                Conv1dConfig {
                    padding: 3,
                    ..Default::default()
                },
            ),
            hop_length: 1,
            audio_channels: audio_ch,
            latent_channels: latent_ch,
            sample_rate: 48_000,
        };

        let t_frames = 6usize;
        let waveform = Tensor::zeros((1, audio_ch, t_frames), DType::F32, &dev).unwrap();

        let dit_latents = encoder.encode(&waveform, &|| false).unwrap().unwrap();
        assert_eq!(dit_latents.dims(), &[1, t_frames, latent_ch]);

        let codec_latents = encoder.encode_audio(&waveform, None).unwrap();
        assert_eq!(codec_latents.dims(), &[1, latent_ch, t_frames]);

        let expected = dit_latents
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let actual = codec_latents
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(actual, expected);

        let decoded = dec.decode_latent(&codec_latents, None).unwrap();
        assert_eq!(decoded.dims(), &[1, audio_ch, t_frames]);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::encode_audio_returns_channel_first_while_encode_preserves_dit_layout"
        );
    }
}
