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
