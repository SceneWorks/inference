//! FLUX.2 VAE (`AutoencoderKLFlux2`) — delegates to shared [`mlx_gen::codecs::AutoencoderKl2d`]
//! (`SW-6997` / `ENG-10`) while preserving FLUX.2's decoder-geometry config/validator, Ideogram
//! patch-major unpatchify, precise FP32 encoder hook, and NCHW BatchNorm normalizer.

use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dConfig, NoopKl2dHooks};
use mlx_gen::codecs::{LatentCodec, TilingLaw};
use mlx_gen::tiling::TilingConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{gen_core::LatentSpace, CancelFlag, Result};

const GN_GROUPS: i32 = 32;
const LATENT_CHANNELS: i32 = 32;
const BLOCK_OUT: [i32; 4] = [128, 256, 512, 512];
const LAYERS_PER_BLOCK: i32 = 2;

/// Decoder widths in encoder stage order (the decoder visits them in reverse).
/// The encoder remains the standard FLUX.2 `[128, 256, 512, 512]` architecture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flux2VaeDecoderConfig {
    pub block_out_channels: [i32; 4],
}

impl Default for Flux2VaeDecoderConfig {
    fn default() -> Self {
        Self {
            block_out_channels: BLOCK_OUT,
        }
    }
}

impl Flux2VaeDecoderConfig {
    /// Four stages retain FLUX.2's 8× spatial scale. Every width must support 32-group norm.
    pub fn validate(&self) -> Result<()> {
        if self
            .block_out_channels
            .iter()
            .any(|&width| width == 0 || width % GN_GROUPS != 0 || width < 0)
        {
            return Err(mlx_gen::Error::Msg(
                "FLUX.2 decoder widths must be positive multiples of 32".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
const FLUX2_TILING: mlx_gen::tiling::VaeTiling =
    match mlx_gen::codecs::KL2D_FLUX2_TILING_LAW.to_vae_tiling() {
        Some(tiling) => tiling,
        None => unreachable!(),
    };

#[cfg(test)]
mod tiling_tests {
    use super::*;

    #[test]
    fn decoder_config_defaults_and_asymmetric_shape_validation() {
        assert_eq!(
            Flux2VaeDecoderConfig::default().block_out_channels,
            BLOCK_OUT
        );
        let config = Flux2VaeDecoderConfig {
            block_out_channels: [96, 192, 384, 384],
        };
        config.validate().unwrap();
        for widths in [[0, 32, 32, 32], [-32, 32, 32, 32], [16, 32, 32, 32]] {
            assert!(Flux2VaeDecoderConfig {
                block_out_channels: widths
            }
            .validate()
            .is_err());
        }
        // Check checkpoint geometry without tensor evaluation or accelerator allocation.
        let mut visited = false;
        let error = validate_decoder_shapes(&config, |key| {
            Ok(match key {
                "post_quant_conv.weight" => vec![32, 32, 1, 1],
                "post_quant_conv.bias" => vec![32],
                "decoder.conv_in.weight" => {
                    visited = true;
                    vec![512, 32, 3, 3]
                }
                _ => panic!("unexpected key {key}"),
            })
        })
        .unwrap_err()
        .to_string();
        assert!(visited);
        assert!(error.contains("384") && error.contains("512"), "{error}");
    }

    #[test]
    fn lens_decode_candidate_physically_splits_the_1024_tail_and_edge_is_load_bearing() {
        // Packed FLUX.2 contract latents operate at 16x pixel stride (64x64 for 1024x1024).
        assert_eq!(FLUX2_TILING.spatial_scale, 16);
        let bounded =
            mlx_gen::tiling::TilingConfig::spatial_only(512, 128).plan(FLUX2_TILING, 1, 64, 64);
        assert!(bounded.h.len() > 1 && bounded.w.len() > 1);
        assert_eq!((bounded.out_h, bounded.out_w), (1024, 1024));

        // Mutation control: doubling the edge collapses the same packed geometry to one tile.
        let mutated =
            mlx_gen::tiling::TilingConfig::spatial_only(1024, 128).plan(FLUX2_TILING, 1, 64, 64);
        assert_eq!((mutated.h.len(), mutated.w.len()), (1, 1));

        // After 2x2 unpatchify, AutoencoderKl2d::vae_tiling() exposes the 8x conv-tower stride
        // where a 1024 image enters the decoder tail as a 128x128 raw latent.
        let raw_tiling = mlx_gen::tiling::VaeTiling {
            spatial_scale: 8,
            ..FLUX2_TILING
        };
        let raw_bounded =
            mlx_gen::tiling::TilingConfig::spatial_only(512, 128).plan(raw_tiling, 1, 128, 128);
        assert!(raw_bounded.h.len() > 1 && raw_bounded.w.len() > 1);
        assert_eq!((raw_bounded.out_h, raw_bounded.out_w), (1024, 1024));
        let raw_mutated =
            mlx_gen::tiling::TilingConfig::spatial_only(1024, 128).plan(raw_tiling, 1, 128, 128);
        assert_eq!((raw_mutated.h.len(), raw_mutated.w.len()), (1, 1));
    }
}

// Validate checkpoint (OIHW) shapes before transposition or lazy graph construction.
fn validate_decoder_weights(w: &Weights, config: &Flux2VaeDecoderConfig) -> Result<()> {
    validate_decoder_shapes(config, |key| {
        if let Some(op) = w.source_projection(key)? {
            return Ok(op.shape().to_vec());
        }
        Ok(w.require(key)?.shape().to_vec())
    })
}

fn validate_decoder_shapes(
    config: &Flux2VaeDecoderConfig,
    mut shape: impl FnMut(&str) -> Result<Vec<i32>>,
) -> Result<()> {
    let mut check = |key: &str, expected: &[i32]| -> Result<()> {
        let actual = shape(key)?;
        if actual != expected {
            return Err(mlx_gen::Error::Msg(format!(
                "FLUX.2 decoder tensor {key}: expected {expected:?}, got {actual:?}"
            )));
        }
        Ok(())
    };
    let mut parameter = |name: &str, weight: &[i32], bias: i32| -> Result<()> {
        check(&format!("{name}.weight"), weight)?;
        check(&format!("{name}.bias"), &[bias])
    };
    parameter("post_quant_conv", &[32, 32, 1, 1], 32)?;
    let top = config.block_out_channels[3];
    parameter("decoder.conv_in", &[top, 32, 3, 3], top)?;
    type ParameterCheck<'a> = dyn FnMut(&str, &[i32], i32) -> Result<()> + 'a;
    let resnet =
        |parameter: &mut ParameterCheck<'_>, prefix: &str, input: i32, output: i32| -> Result<()> {
            parameter(&format!("{prefix}.norm1"), &[input], input)?;
            parameter(&format!("{prefix}.norm2"), &[output], output)?;
            parameter(&format!("{prefix}.conv1"), &[output, input, 3, 3], output)?;
            parameter(&format!("{prefix}.conv2"), &[output, output, 3, 3], output)?;
            if input != output {
                parameter(
                    &format!("{prefix}.conv_shortcut"),
                    &[output, input, 1, 1],
                    output,
                )?;
            }
            Ok(())
        };
    for index in 0..2 {
        resnet(
            &mut parameter,
            &format!("decoder.mid_block.resnets.{index}"),
            top,
            top,
        )?;
    }
    let attention = "decoder.mid_block.attentions.0";
    parameter(&format!("{attention}.group_norm"), &[top], top)?;
    for projection in ["to_q", "to_k", "to_v", "to_out.0"] {
        parameter(&format!("{attention}.{projection}"), &[top, top], top)?;
    }
    let mut input = top;
    for (index, &output) in config.block_out_channels.iter().rev().enumerate() {
        for layer in 0..LAYERS_PER_BLOCK + 1 {
            resnet(
                &mut parameter,
                &format!("decoder.up_blocks.{index}.resnets.{layer}"),
                input,
                output,
            )?;
            input = output;
        }
        if index < 3 {
            parameter(
                &format!("decoder.up_blocks.{index}.upsamplers.0.conv"),
                &[output, output, 3, 3],
                output,
            )?;
        }
    }
    parameter("decoder.conv_norm_out", &[input], input)?;
    parameter("decoder.conv_out", &[3, input, 3, 3], 3)?;
    check("bn.running_mean", &[128])?;
    check("bn.running_var", &[128])
}

/// The FLUX.2 autoencoder backed by shared [`AutoencoderKl2d`] (`SW-6997`). All tensors NHWC, f32.
pub struct Flux2Vae {
    codec: AutoencoderKl2d,
}

impl Flux2Vae {
    /// Actual loaded frozen tensors, shallow handles only; no full-model host clones.
    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub fn frozen_training_arrays(&self) -> Result<Vec<Array>> {
        let mut values = Vec::new();
        if let Some((std, mean)) = self.codec.bn_stats() {
            values.push(mean.clone());
            values.push(std.clone());
        }
        if let Some(pqc) = self.codec.post_quant_conv() {
            let mut tmp = Vec::new();
            pqc.arrays(&mut tmp);
            values.extend(tmp.into_iter().cloned());
        }
        if let Some(d) = self.codec.decoder() {
            let mut tmp = Vec::new();
            d.arrays(&mut tmp);
            let (q, _, _, _) = d.mid.attn.projections();
            if q.dense_weight().is_none() {
                return Err(mlx_gen::Error::Unsupported(
                    "frozen MOSS VAE audit requires dense attention".into(),
                ));
            }
            values.extend(tmp.into_iter().cloned());
        }
        if let Some(e) = self.codec.encoder() {
            if e.mid.attn.projections().0.dense_weight().is_none() {
                return Err(mlx_gen::Error::Unsupported(
                    "frozen MOSS VAE audit requires dense attention".into(),
                ));
            }
            if let Some(qc) = self.codec.quant_conv() {
                let mut tmp = Vec::new();
                qc.arrays(&mut tmp);
                values.extend(tmp.into_iter().cloned());
            }
            let mut tmp = Vec::new();
            e.arrays(&mut tmp);
            values.extend(tmp.into_iter().cloned());
        }
        Ok(values)
    }

    pub fn from_weights(w: &Weights) -> Result<Self> {
        Ok(Self {
            codec: AutoencoderKl2d::from_weights(w, Kl2dConfig::flux2(true, BLOCK_OUT))?,
        })
    }

    /// Load the standard encoder and an independently configured, shape-checked decoder.
    pub fn from_weights_with_decoder_config(
        w: &Weights,
        config: &Flux2VaeDecoderConfig,
    ) -> Result<Self> {
        config.validate()?;
        validate_decoder_weights(w, config)?;
        Ok(Self {
            codec: AutoencoderKl2d::from_weights(
                w,
                Kl2dConfig::flux2(true, config.block_out_channels),
            )?,
        })
    }

    /// Load a configured decoder without requiring `encoder.*` or `quant_conv` tensors.
    /// Shapes are checked against the explicit decoder config before building any layers.
    pub fn from_weights_decode_only(w: &Weights, config: &Flux2VaeDecoderConfig) -> Result<Self> {
        config.validate()?;
        validate_decoder_weights(w, config)?;
        Ok(Self {
            codec: AutoencoderKl2d::from_weights(
                w,
                Kl2dConfig::flux2(false, config.block_out_channels),
            )?,
        })
    }

    pub fn codec(&self) -> &AutoencoderKl2d {
        &self.codec
    }

    /// Quantize the VAE mid-block attention Linears to Q4/Q8 (group_size 64).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.codec.quantize(bits)
    }

    /// Decode latents `[B, h, w, 32]` (NHWC) → image `[B, H, W, 3]` in ~`[-1, 1]`.
    pub fn decode(&self, latents: &Array) -> Result<Array> {
        self.codec.decode_nhwc(latents, &NoopKl2dHooks)
    }

    /// Test-only (sc-2643 byte-parity gate): quantized `(wq, scales, biases, group_size, bits)` of
    /// encoder mid-block attention `to_q`.
    #[doc(hidden)]
    pub fn probe_quant_enc_q(&self) -> Option<(&Array, &Array, &Array, i32, i32)> {
        let (wq, sc, bi, _bias, gs, b) = self
            .codec
            .encoder()?
            .mid
            .attn
            .projections()
            .0
            .quantized_params()?;
        Some((wq, sc, bi, gs, b))
    }

    /// Decode packed NHWC `[B, lat_h, lat_w, 128]` → image `[B, H, W, 3]`.
    pub fn decode_packed_latents(&self, packed: &Array) -> Result<Array> {
        self.codec.decode_packed_nhwc(packed, &NoopKl2dHooks)
    }

    /// Bounded packed-latent decode (`GlobalGroupNorm` + halo-expanded 3×3 tiled tail).
    pub fn decode_packed_latents_tiled(
        &self,
        packed: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.codec
            .decode_packed_nhwc_tiled(packed, cfg, cancel, &NoopKl2dHooks)
    }

    /// Bounded raw-latent NHWC decode (`GlobalGroupNorm` + halo-expanded 3×3 tiled tail),
    /// for callers that unpack into the 32-channel NHWC VAE latent space before decoding
    /// (such as Ideogram 4's `(ph, pw, c)` channel ordering).
    pub fn decode_tiled_nhwc(
        &self,
        latents: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.codec
            .decode_nhwc_tiled(latents, cfg, cancel, &NoopKl2dHooks)
    }

    pub fn unpack_flux_packed_latents(&self, packed: &Array) -> Result<Array> {
        self.codec.unpack_flux_packed_nhwc(packed)
    }

    pub fn unpack_ideogram_packed_latents(
        &self,
        packed: &Array,
        grid_h: i32,
        grid_w: i32,
    ) -> Result<Array> {
        self.codec
            .unpack_ideogram_packed_nhwc(packed, grid_h, grid_w)
    }

    pub fn bn_stats(&self) -> (&Array, &Array) {
        self.codec.bn_stats().expect("flux2 bn stats present")
    }

    pub fn encode_mean(&self, x: &Array) -> Result<Array> {
        self.codec.encode_mean_nhwc(x, false, &NoopKl2dHooks)
    }

    pub fn encode_mean_precise(&self, x: &Array) -> Result<Array> {
        self.codec.encode_mean_nhwc(x, true, &NoopKl2dHooks)
    }

    pub fn bn_normalize_nchw(&self, patchified: &Array) -> Result<Array> {
        self.codec.bn_normalize_nchw(patchified)
    }
}

impl LatentCodec for Flux2Vae {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn normalization(&self) -> Option<&mlx_gen::codecs::LatentNormalization> {
        self.codec.normalization()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        self.codec.supports_encode()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        LatentCodec::encode(&self.codec, image)
    }

    fn encode_tiled(
        &self,
        image: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

#[allow(dead_code)]
const _: i32 = LATENT_CHANNELS;

/// Weights-free synthetic FLUX.2 VAE, for tiled-decode regressions (sc-19753).
#[doc(hidden)]
pub mod tiling_fixture {
    use super::*;
    use mlx_rs::ops::add;
    use std::collections::HashMap;

    const C: i32 = 32;

    fn values(shape: &[i32], phase: f32, scale: f32) -> Array {
        let count = shape.iter().product::<i32>();
        let data = (0..count)
            .map(|i| ((i as f32 + phase) * 0.071).sin() * scale)
            .collect::<Vec<_>>();
        Array::from_slice(&data, shape)
    }

    fn insert_conv(
        tensors: &mut HashMap<String, Array>,
        prefix: &str,
        input: i32,
        output: i32,
        kernel: i32,
        phase: f32,
    ) {
        tensors.insert(
            format!("{prefix}.weight"),
            values(&[output, input, kernel, kernel], phase, 0.025),
        );
        tensors.insert(
            format!("{prefix}.bias"),
            values(&[output], phase + 3.0, 0.01),
        );
    }

    fn insert_norm(tensors: &mut HashMap<String, Array>, prefix: &str, phase: f32) {
        tensors.insert(
            format!("{prefix}.weight"),
            add(values(&[C], phase, 0.15), Array::from_f32(1.0)).unwrap(),
        );
        tensors.insert(format!("{prefix}.bias"), values(&[C], phase + 2.0, 0.05));
    }

    fn insert_resnet(tensors: &mut HashMap<String, Array>, prefix: &str, phase: f32) {
        insert_norm(tensors, &format!("{prefix}.norm1"), phase);
        insert_norm(tensors, &format!("{prefix}.norm2"), phase + 1.0);
        insert_conv(tensors, &format!("{prefix}.conv1"), C, C, 3, phase + 4.0);
        insert_conv(tensors, &format!("{prefix}.conv2"), C, C, 3, phase + 5.0);
    }

    fn insert_attention(tensors: &mut HashMap<String, Array>, prefix: &str, phase: f32) {
        insert_norm(tensors, &format!("{prefix}.group_norm"), phase);
        for (index, name) in ["to_q", "to_k", "to_v", "to_out.0"].iter().enumerate() {
            tensors.insert(
                format!("{prefix}.{name}.weight"),
                values(&[C, C], phase + index as f32 + 1.0, 0.02),
            );
            tensors.insert(
                format!("{prefix}.{name}.bias"),
                values(&[C], phase + index as f32 + 5.0, 0.005),
            );
        }
    }

    fn insert_mid(tensors: &mut HashMap<String, Array>, prefix: &str, phase: f32) {
        insert_resnet(tensors, &format!("{prefix}.resnets.0"), phase);
        insert_attention(tensors, &format!("{prefix}.attentions.0"), phase + 10.0);
        insert_resnet(tensors, &format!("{prefix}.resnets.1"), phase + 20.0);
    }

    pub fn weights() -> Weights {
        let blocks = BLOCK_OUT.len();
        let mut tensors = HashMap::new();

        insert_conv(&mut tensors, "decoder.conv_in", C, C, 3, 1.0);
        insert_mid(&mut tensors, "decoder.mid_block", 10.0);
        for block in 0..blocks {
            for resnet in 0..(LAYERS_PER_BLOCK + 1) {
                insert_resnet(
                    &mut tensors,
                    &format!("decoder.up_blocks.{block}.resnets.{resnet}"),
                    40.0 + (block as i32 * 10 + resnet) as f32,
                );
            }
            if block < blocks - 1 {
                insert_conv(
                    &mut tensors,
                    &format!("decoder.up_blocks.{block}.upsamplers.0.conv"),
                    C,
                    C,
                    3,
                    70.0 + block as f32,
                );
            }
        }
        insert_norm(&mut tensors, "decoder.conv_norm_out", 72.0);
        insert_conv(&mut tensors, "decoder.conv_out", C, 3, 3, 74.0);

        insert_conv(&mut tensors, "encoder.conv_in", 3, C, 3, 80.0);
        for block in 0..blocks {
            for resnet in 0..LAYERS_PER_BLOCK {
                insert_resnet(
                    &mut tensors,
                    &format!("encoder.down_blocks.{block}.resnets.{resnet}"),
                    90.0 + (block as i32 * 10 + resnet) as f32,
                );
            }
            if block < blocks - 1 {
                insert_conv(
                    &mut tensors,
                    &format!("encoder.down_blocks.{block}.downsamplers.0.conv"),
                    C,
                    C,
                    3,
                    112.0 + block as f32,
                );
            }
        }
        insert_mid(&mut tensors, "encoder.mid_block", 120.0);
        insert_norm(&mut tensors, "encoder.conv_norm_out", 145.0);
        insert_conv(&mut tensors, "encoder.conv_out", C, 2 * C, 3, 150.0);
        insert_conv(&mut tensors, "quant_conv", 2 * C, 2 * C, 1, 160.0);
        insert_conv(&mut tensors, "post_quant_conv", C, C, 1, 170.0);

        tensors.insert("bn.running_mean".into(), values(&[128], 180.0, 0.05));
        tensors.insert(
            "bn.running_var".into(),
            add(values(&[128], 190.0, 0.05), Array::from_f32(1.0)).unwrap(),
        );
        Weights::from_map(tensors)
    }

    pub fn packed_latents(grid_h: i32, grid_w: i32) -> Array {
        let shape = [1, grid_h, grid_w, 128];
        let count = shape.iter().product::<i32>();
        let data = (0..count)
            .map(|i| {
                let y = (i / 128 / grid_w) as f32;
                let x = (i / 128 % grid_w) as f32;
                (i as f32 * 0.037).sin() + y * 0.11 - x * 0.07
            })
            .collect::<Vec<_>>();
        Array::from_slice(&data, &shape)
    }

    pub fn max_abs_delta(left: &Array, right: &Array) -> f32 {
        left.as_slice::<f32>()
            .iter()
            .zip(right.as_slice::<f32>())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
    }
}

#[cfg(test)]
mod tiled_decode_tests {
    use super::tiling_fixture::{max_abs_delta, packed_latents, weights as fixture};
    use super::*;
    use mlx_rs::Dtype;

    #[test]
    fn decoder_config_decode_only_loads_without_encoder_on_cpu() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let mut weights = fixture();
            weights.remove_prefix("encoder.");
            weights.remove_prefix("quant_conv.");
            let config = Flux2VaeDecoderConfig {
                block_out_channels: [32; 4],
            };
            assert!(Flux2Vae::from_weights_decode_only(
                &weights,
                &Flux2VaeDecoderConfig::default()
            )
            .is_err());
            let decoder = Flux2Vae::from_weights_decode_only(&weights, &config).unwrap();
            assert!(!decoder.codec.supports_encode());
            assert_eq!(
                decoder.codec.decoder().unwrap().conv_in.0.shape(),
                &[32, 3, 3, 32]
            );
            assert_eq!(
                decoder.codec.decoder().unwrap().conv_out.0.shape(),
                &[3, 3, 3, 32]
            );
            assert!(decoder.encode_mean(&packed_latents(1, 1)).is_err());
        });
    }

    #[test]
    #[ignore = "requires an admitted Metal window; the pinned VAE LayerNorm CPU fallback leaks to the default GPU stream"]
    fn decoder_config_decode_only_matches_full_decode_on_metal() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::gpu(), || {
            let weights = fixture();
            let full = Flux2Vae::from_weights(&weights).unwrap();
            let decode_weights = Weights::from_map(
                weights
                    .into_tensors()
                    .into_iter()
                    .filter(|(key, _)| {
                        !key.starts_with("encoder.") && !key.starts_with("quant_conv.")
                    })
                    .collect(),
            );
            let config = Flux2VaeDecoderConfig {
                block_out_channels: [32; 4],
            };
            assert!(Flux2Vae::from_weights_decode_only(
                &decode_weights,
                &Flux2VaeDecoderConfig::default()
            )
            .is_err());
            let decoder = Flux2Vae::from_weights_decode_only(&decode_weights, &config).unwrap();
            assert!(!decoder.codec.supports_encode());
            let packed = packed_latents(1, 1);
            let expected = full.decode_packed_latents(&packed).unwrap();
            let actual = decoder.decode_packed_latents(&packed).unwrap();
            assert_eq!(actual.shape(), &[1, 16, 16, 3]);
            assert!(max_abs_delta(&actual, &expected) < 1e-6);
            assert!(decoder.encode_mean(&actual).is_err());
        });
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn per_crop_tail_normalization_is_observably_wrong() {
        let vae = Flux2Vae::from_weights(&fixture()).unwrap();
        let packed = packed_latents(4, 5);
        let latents = vae
            .unpack_flux_packed_latents(&packed)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let z = vae
            .codec
            .post_quant_conv()
            .unwrap()
            .forward(&latents, false)
            .unwrap();
        let decoder = vae.codec.decoder().unwrap();
        let head = decoder.head(&z, &NoopKl2dHooks).unwrap();

        let dense = decoder.tail(&head, &NoopKl2dHooks).unwrap();
        let width = head.shape()[2];
        let split = width / 2;
        let take = |start: i32, len: i32| {
            let idx = (start..start + len).collect::<Vec<i32>>();
            head.take_axis(Array::from_slice(&idx, &[len]), 2).unwrap()
        };
        let left = decoder.tail(&take(0, split), &NoopKl2dHooks).unwrap();
        let right = decoder
            .tail(&take(split, width - split), &NoopKl2dHooks)
            .unwrap();
        let per_crop = mlx_rs::ops::concatenate_axis(&[&left, &right], 2).unwrap();

        dense.eval().unwrap();
        per_crop.eval().unwrap();
        assert_eq!(per_crop.shape(), dense.shape());
        let delta = max_abs_delta(&dense, &per_crop);
        assert!(
            delta > 1e-2,
            "per-crop tail normalization must be observably different from the dense tail, else the \
             bounded-decode tolerance proves nothing: max|delta|={delta:.3e}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tiled_decode_tests::per_crop_tail_normalization_is_observably_wrong");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiled_packed_decode_tracks_dense_with_global_group_norm() {
        let vae = Flux2Vae::from_weights(&fixture()).unwrap();
        let packed = packed_latents(4, 5);
        let dense = vae.decode_packed_latents(&packed).unwrap();
        let tiled = vae
            .decode_packed_latents_tiled(
                &packed,
                &mlx_gen::tiling::TilingConfig::spatial_only(16, 0),
                None,
            )
            .unwrap();
        dense.eval().unwrap();
        tiled.eval().unwrap();
        assert_eq!(tiled.shape(), dense.shape());
        let delta = max_abs_delta(&dense, &tiled);
        assert!(
            delta < 3e-3,
            "layer-wise tiled FLUX.2 VAE diverged from dense decode: max|delta|={delta:.3e}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tiled_decode_tests::tiled_packed_decode_tracks_dense_with_global_group_norm");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiled_nhwc_decode_tracks_dense_with_global_group_norm() {
        let vae = Flux2Vae::from_weights(&fixture()).unwrap();
        let packed = packed_latents(4, 5);
        // Unpack into the 32-channel NHWC latent space using Ideogram's patch-major ordering
        // and verify `decode_tiled_nhwc` tracks dense `decode` under GlobalGroupNorm (OPT-10).
        let packed_seq = packed.reshape(&[1, 20, 128]).unwrap();
        let latents = vae
            .unpack_ideogram_packed_latents(&packed_seq, 4, 5)
            .unwrap();
        let dense = vae.decode(&latents).unwrap();
        let tiled = vae
            .decode_tiled_nhwc(
                &latents,
                &mlx_gen::tiling::TilingConfig::spatial_only(16, 0),
                None,
            )
            .unwrap();
        dense.eval().unwrap();
        tiled.eval().unwrap();
        assert_eq!(tiled.shape(), dense.shape());
        let delta = max_abs_delta(&dense, &tiled);
        assert!(
            delta < 3e-3,
            "layer-wise NHWC tiled VAE diverged from dense decode: max|delta|={delta:.3e}"
        );
        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED vae::tiled_decode_tests::tiled_nhwc_decode_tracks_dense_with_global_group_norm"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn untiled_request_falls_through_to_the_dense_decode() {
        let vae = Flux2Vae::from_weights(&fixture()).unwrap();
        let packed = packed_latents(4, 5);
        let dense = vae.decode_packed_latents(&packed).unwrap();
        let passthrough = vae
            .decode_packed_latents_tiled(
                &packed,
                &mlx_gen::tiling::TilingConfig::spatial_only(4096, 128),
                None,
            )
            .unwrap();
        dense.eval().unwrap();
        passthrough.eval().unwrap();
        assert_eq!(max_abs_delta(&dense, &passthrough), 0.0);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tiled_decode_tests::untiled_request_falls_through_to_the_dense_decode");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiled_decode_honors_a_pretripped_cancel() {
        let vae = Flux2Vae::from_weights(&fixture()).unwrap();
        let cancel = mlx_gen::CancelFlag::new();
        cancel.cancel();
        let packed = packed_latents(4, 5);
        for tiling in [
            mlx_gen::tiling::TilingConfig::spatial_only(16, 0),
            mlx_gen::tiling::TilingConfig::spatial_only(4096, 128),
        ] {
            let result = vae.decode_packed_latents_tiled(&packed, &tiling, Some(&cancel));
            assert!(matches!(result, Err(mlx_gen::Error::Canceled)));
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tiled_decode_tests::tiled_decode_honors_a_pretripped_cancel");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::codecs::kl2d::{unpatchify_nhwc_c_first, unpatchify_nhwc_patch_first};

    #[test]
    fn unpatchify_round_trips_patchify_ordering() {
        let mut data = vec![0f32; 2 * 2 * 8];
        for hi in 0..2 {
            for wi in 0..2 {
                for ch in 0..8 {
                    data[((hi * 2 + wi) * 8) + ch] = (hi * 1000 + wi * 100 + ch) as f32;
                }
            }
        }
        let x = Array::from_slice(&data, &[1, 2, 2, 8]);
        let out = unpatchify_nhwc_c_first(&x).unwrap();
        assert_eq!(out.shape(), &[1, 4, 4, 2]);
        let o = out.as_slice::<f32>();
        let at = |hh: usize, ww: usize, cc: usize| o[((hh * 4 + ww) * 2) + cc];
        for hi in 0..2 {
            for wi in 0..2 {
                for ph in 0..2 {
                    for pw in 0..2 {
                        for c in 0..2 {
                            let got = at(2 * hi + ph, 2 * wi + pw, c);
                            let want = (hi * 1000 + wi * 100 + (c * 4 + ph * 2 + pw)) as f32;
                            assert_eq!(got, want, "mismatch at hi{hi} wi{wi} ph{ph} pw{pw} c{c}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ideogram_unpatchify_uses_patch_major_ordering() {
        let data = (0..16).map(|value| value as f32).collect::<Vec<_>>();
        let packed = Array::from_slice(&data, &[1, 2, 8]);
        let out = unpatchify_nhwc_patch_first(&packed, 2, 1).unwrap();
        assert_eq!(out.shape(), &[1, 4, 2, 2]);
        let values = out.as_slice::<f32>();
        let at = |h: usize, w: usize, c: usize| values[((h * 2 + w) * 2) + c];
        for token_h in 0..2 {
            for ph in 0..2 {
                for pw in 0..2 {
                    for channel in 0..2 {
                        let got = at(token_h * 2 + ph, pw, channel);
                        let want = (token_h * 8 + (ph * 2 + pw) * 2 + channel) as f32;
                        assert_eq!(got, want);
                    }
                }
            }
        }
    }
}
