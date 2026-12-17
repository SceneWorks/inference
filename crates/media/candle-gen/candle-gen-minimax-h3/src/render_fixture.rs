//! SW-6059 provider-render fixture: replaces only the weight-heavy conditioner, the DiT source and
//! the decoders, so the actual `Generator`, request resolution, task routing, RefMod packing, the
//! step-curve wrapper, the packed DiT forward and the scheduler execute on the committed tiny DiT
//! (`tests/fixtures/dit_block.safetensors`). The Candle twin of `mlx-gen-minimax-h3::veda_fixture`.

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::{Result, Weights};

use crate::dit::{MiniMaxH3Dit, MiniMaxH3DitConfig};

/// The tiny DiT geometry the committed fixture was dumped at (`tests/common::dit_fixture_config`).
pub(crate) fn config() -> MiniMaxH3DitConfig {
    MiniMaxH3DitConfig {
        num_attention_heads: 4,
        attention_head_dim: 24,
        hidden_size: 64,
        num_layers: 2,
        num_refiner_layers: 2,
        ffn_dim: 32,
        text_dim: 40,
        freq_dim: 16,
        time_embed_hidden_dim: 64,
        time_embed_dim: 48,
        rope_freq_dim: 2,
        ..Default::default()
    }
}

/// Write `config()` as each DiT partition's `config.json` under `root`, so the provider's
/// task-config probe describes exactly the in-memory fixture DiT.
pub(crate) fn write_partition_configs(root: &std::path::Path) {
    let cfg = config();
    let json = serde_json::json!({
        "num_attention_heads": cfg.num_attention_heads,
        "attention_head_dim": cfg.attention_head_dim,
        "hidden_size": cfg.hidden_size,
        "num_layers": cfg.num_layers,
        "num_refiner_layers": cfg.num_refiner_layers,
        "ffn_dim": cfg.ffn_dim,
        "in_channels": cfg.in_channels,
        "audio_in_channels": cfg.audio_in_channels,
        "patch_size": cfg.patch_size,
        "text_dim": cfg.text_dim,
        "freq_dim": cfg.freq_dim,
        "time_embed_hidden_dim": cfg.time_embed_hidden_dim,
        "time_embed_dim": cfg.time_embed_dim,
        "rope_freq_dim": cfg.rope_freq_dim,
        "rope_theta": cfg.rope_theta,
        "norm_eps": cfg.norm_eps,
        "qk_norm_eps": cfg.qk_norm_eps,
        "final_norm_eps": cfg.final_norm_eps,
    });
    for partition in [
        crate::model::BASE_DIT_PARTITION,
        crate::model::REFERENCE_DIT_PARTITION,
    ] {
        let dir = root.join(partition);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), json.to_string()).unwrap();
    }
}

/// The committed tiny DiT.
pub(crate) fn dit(device: &Device) -> Result<MiniMaxH3Dit> {
    let map = candle_gen::candle_core::safetensors::load(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/dit_block.safetensors"
        ),
        device,
    )?
    .into_iter()
    .filter(|(k, _)| {
        !["src.", "in.", "out.", "layout."]
            .iter()
            .any(|p| k.starts_with(p))
    })
    .collect();
    MiniMaxH3Dit::from_weights(&Weights::from_map(map), &config(), device, DType::F32)
}

/// A deterministic `[1, 6, text_dim]` conditioner context.
pub(crate) fn context(device: &Device) -> Result<Tensor> {
    Ok(Tensor::from_vec(
        (0..6 * 40)
            .map(|i| (i % 13) as f32 / 13.0 - 0.5)
            .collect::<Vec<_>>(),
        (1, 6, 40),
        device,
    )?)
}

/// The fixture conditioner's context for a NAG request's negative prompt (SW-7522): three text
/// rows, unlike any of [`context`]'s.
pub(crate) fn negative_context(device: &Device) -> Result<Tensor> {
    Ok(Tensor::from_vec(
        (0..3 * 40)
            .map(|i| 0.4 - (i % 7) as f32 / 9.0)
            .collect::<Vec<_>>(),
        (1, 3, 40),
        device,
    )?)
}

/// Frames whose pixels are a digest of the denoised latents, so two renders compare by content.
pub(crate) fn decode_video(
    frames: usize,
    latents: &Tensor,
) -> Result<Vec<candle_gen::gen_core::Image>> {
    use sha2::{Digest, Sha256};
    let flat: Vec<f32> = latents.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let mut hash = Sha256::new();
    for x in flat {
        hash.update(x.to_le_bytes());
    }
    let digest = hash.finalize();
    Ok(vec![
        candle_gen::gen_core::Image {
            width: 1,
            height: 1,
            pixels: digest[..3].to_vec(),
        };
        frames
    ])
}

/// A stereo soundtrack derived from the denoised audio latents.
pub(crate) fn decode_audio(
    latents: &Tensor,
    samples_per_channel: usize,
) -> Result<candle_gen::gen_core::AudioTrack> {
    let flat: Vec<f32> = latents.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    Ok(candle_gen::gen_core::AudioTrack {
        samples: (0..samples_per_channel * 2)
            .map(|i| flat[i % flat.len().max(1)])
            .collect(),
        sample_rate: crate::audio_config::AUDIO_SAMPLE_RATE,
        channels: 2,
        ..Default::default()
    })
}

/// SW-6060 fixture conditioning encoder: a deterministic normalized `[1, 24, T', H/16, W/16]`
/// latent digesting `frames` (T' on the `17k + 5 -> 5k + 2` lattice), standing in for the video
/// VAE so anchor and reference rows reach the real noise augmentation, patchify and packing. The
/// Candle twin of `mlx-gen-minimax-h3::veda_fixture::encode_frames` (same values).
pub(crate) fn encode_frames(
    frames: &[candle_gen::gen_core::Image],
    device: &Device,
) -> Result<Tensor> {
    let first = frames
        .first()
        .ok_or_else(|| candle_gen::CandleError::Msg("fixture encode: no frames".into()))?;
    let (w, h) = (first.width as usize, first.height as usize);
    let (lw, lh) = (w / 16, h / 16);
    let t = gen_core_h3::h3_task::video_latents_for_frames(frames.len());
    let mut data = Vec::with_capacity(24 * t * lh * lw);
    for c in 0..24 {
        for k in 0..t {
            let f = &frames[if k == 0 {
                0
            } else {
                (1 + (k - 1) * 4).min(frames.len() - 1)
            }];
            for y in 0..lh {
                for x in 0..lw {
                    let mut sum = 0u32;
                    for dy in 0..16 {
                        let row = (y * 16 + dy) * w;
                        for dx in 0..16 {
                            sum += u32::from(f.pixels[(row + x * 16 + dx) * 3]);
                        }
                    }
                    let mean = sum as f32 / (256.0 * 255.0) - 0.5;
                    data.push(mean * (1.0 + 0.1 * c as f32) + 0.01 * k as f32);
                }
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, 24, t, lh, lw), device)?)
}

/// SW-6060 fixture audio encoder: deterministic normalized `[2, latents, 32]` audio latents (one
/// latent per 800 samples per channel), standing in for the audio VAE encoder.
pub(crate) fn encode_audio(
    track: &candle_gen::gen_core::AudioTrack,
    device: &Device,
) -> Result<Tensor> {
    let channels = usize::from(track.channels.max(1));
    let per_channel = track.samples.len() / channels;
    let latents = per_channel.div_ceil(800).max(1);
    let mut data = Vec::with_capacity(2 * latents * 32);
    for ch in 0..2 {
        for l in 0..latents {
            let s = track.samples[((l * 800).min(per_channel - 1)) * channels + ch % channels];
            for f in 0..32 {
                data.push(s * 0.5 + 0.02 * f as f32 - 0.3 + 0.1 * ch as f32);
            }
        }
    }
    Ok(Tensor::from_vec(data, (2, latents, 32), device)?)
}

/// SW-6060: the fixture conditioner's grounded / Ref2VA presentation — the fixture context with
/// its middle rows tagged as vision rows, as a presentation's spliced vision block is.
pub(crate) fn grounded_context(device: &Device) -> Result<(Tensor, Vec<u32>)> {
    let tags = (0..6)
        .map(|i| {
            if (2..4).contains(&i) {
                crate::denoise::VIDEO_TAG
            } else {
                crate::denoise::TEXT_TAG
            }
        })
        .collect();
    Ok((context(device)?, tags))
}
