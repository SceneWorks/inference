//! S2 — the Wan **2.1 `WanVAE`** (z16, stride 4×8×8): thin facade delegating to the shared
//! [`mlx_gen::codecs::WanCausal3d`] codec (`ENG-10` / `COMP-2` / `MEM-1` / `DEC-7`).
//!
//! Preserves NCTHW I/O (z_dim=16, 4× non-causal temporal / 8× spatial, per-stage
//! [`DeadStageBuffers::Release`], SW-6142 fused norm-silu-pad), [`LatentCodec`] and
//! [`LatentDecoder`], and re-exports [`WanVideoDecoder`], [`WanSingleFrameDecoder`], and
//! [`OwnedWanSingleFrameDecoder`] from `mlx-gen`.

use mlx_rs::Array;

use mlx_gen::codecs::wan_causal3d::{WanCausal3d, WanCausal3dConfig};
use mlx_gen::codecs::LatentCodec;
use mlx_gen::gen_core::latent_codec::TilingLaw;
use mlx_gen::gen_core::LatentSpace;
use mlx_gen::tiling::{TilingConfig, VaeTiling};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, LatentDecoder, Result};

pub use mlx_gen::codecs::wan_causal3d::{
    OwnedWanSingleFrameDecoder, WanSingleFrameDecoder, WanVideoDecoder,
};

/// The Wan 2.1 VAE: a decoder (always) + optional encoder (I2V), with per-channel latent
/// normalization, backed by [`WanCausal3d`].
pub struct WanVae {
    codec: WanCausal3d,
}

impl WanVae {
    /// Geometry owned by the concrete non-causal z16 decoder.
    pub const VAE_TILING: VaeTiling = VaeTiling::WAN;

    /// Build from a weight map (`Weights`). The encoder is loaded only if its weights are present.
    pub fn from_weights(w: &Weights) -> Result<Self> {
        Ok(Self {
            codec: WanCausal3d::from_weights(w, WanCausal3dConfig::wan21())?,
        })
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    /// Decode a normalized latent `[B, z, T, H, W]` → video `[B, 3, 4·T, 8·H, 8·W]` in `[-1, 1]`.
    pub fn decode(&self, z: &Array) -> Result<Array> {
        self.codec.decode_ncthw(z)
    }

    /// Decode with **tiling** for memory-bounded large/long-video decode (`cfg`), preserving global
    /// middle-block attention (`sc-19753`) and per-stage dead-buffer release (`sc-20686`).
    pub fn decode_tiled(
        &self,
        z: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.codec.decode_ncthw_tiled(z, cfg, cancel)
    }

    /// Encode a video `[B, 3, T, H, W]` (`T = 1 + 4·k`, values in `[-1, 1]`) → normalized latent
    /// `[B, z, T_lat, H/8, W/8]` via chunked causal encoding. Requires encoder weights.
    pub fn encode(&self, video: &Array) -> Result<Array> {
        self.codec.encode_native(video)
    }

    /// Encode + **sample** the Gaussian (`mean + exp(0.5·clamp(logvar, -30, 20))·eps`), then
    /// latent-normalize.
    pub fn encode_sample(&self, video: &Array, eps: &Array) -> Result<Array> {
        self.codec.encode_wan21_sample(video, eps)
    }
}

impl AsRef<WanCausal3d> for WanVae {
    fn as_ref(&self) -> &WanCausal3d {
        &self.codec
    }
}

impl LatentCodec for WanVae {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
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

impl LatentDecoder for WanVae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        LatentDecoder::input_latent_space(&self.codec)
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae_common::{contiguous, scalar};
    use mlx_gen::codecs::wan_causal3d::{
        apply_channel_norm, block_release_count, last_t_axis, reparameterize, DeadStageBuffers,
        FeatCache, WanTensorLayout,
    };
    use mlx_rs::ops::{maximum, minimum};

    const DIM_MULT: [i32; 4] = [1, 2, 4, 4];
    const NUM_RES_BLOCKS: usize = 2;
    const TEMPORAL_UPSAMPLE: [bool; 3] = [true, true, false];

    #[test]
    fn rms_norm_channels_matches_closed_form() {
        // 2 channels, single spatial cell: ‖x‖₂ = √5, √C = √2 → out = x/√5·√2·γ.
        let x = Array::from_slice(&[1.0f32, 2.0], &[1, 2, 1, 1, 1]);
        let gamma = Array::from_slice(&[1.0f32, 1.0], &[2, 1, 1, 1]);
        let got = apply_channel_norm(
            &x,
            &gamma,
            WanTensorLayout::Ncthw,
            WanCausal3dConfig::wan21().norm,
        )
        .unwrap();
        let got = got.as_slice::<f32>();
        let s = (2.0f32).sqrt() / (5.0f32).sqrt();
        assert!((got[0] - 1.0 * s).abs() < 1e-6);
        assert!((got[1] - 2.0 * s).abs() < 1e-6);
    }

    /// `reparameterize` = `mean + exp(0.5·clamp(logvar, −30, 20))·eps`. Checks the formula and the
    /// log-variance clamp at both ends (50 → 20, −50 → −30) against hand-computed values.
    #[test]
    fn reparameterize_matches_closed_form() {
        let mean = Array::from_slice(&[1.0f32, -2.0, 0.5, 3.0], &[4]);
        let logvar = Array::from_slice(&[0.0f32, 4.0, 50.0, -50.0], &[4]);
        let eps = Array::from_slice(&[2.0f32, 1.0, -1.0, 4.0], &[4]);
        let got = reparameterize(&mean, &logvar, &eps).unwrap();
        let got = got.as_slice::<f32>();
        // std = exp(0.5·clamp(logvar)): exp(0)=1, exp(2), exp(10) (clamped 20), exp(-15) (clamped -30).
        let want = [
            1.0 + 1.0 * 2.0,
            -2.0 + (2.0f32).exp() * 1.0,
            0.5 - (10.0f32).exp(),
            3.0 + (-15.0f32).exp() * 4.0,
        ];
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-3 * w.abs().max(1.0), "got {g} want {w}");
        }
    }

    /// A z16 decoder with the production topology at base width `dim` (96 in production), seeded
    /// random f32 weights (production z16 decodes f32), each materialized as it is made.
    fn synthetic_decoder(dim: i32) -> WanVae {
        let key = mlx_rs::random::key(20686).unwrap();
        let mut tensors = std::collections::HashMap::new();
        let mut put = |name: String, shape: &[i32]| {
            let value = mlx_rs::random::normal::<f32>(shape, None, Some(0.2), Some(&key)).unwrap();
            mlx_rs::transforms::eval([&value]).unwrap();
            tensors.insert(name, value);
        };
        fn conv(put: &mut dyn FnMut(String, &[i32]), p: &str, o: i32, i: i32, kt: i32, k: i32) {
            put(format!("{p}.weight"), &[o, kt, k, k, i]);
            put(format!("{p}.bias"), &[o]);
        }
        fn res(put: &mut dyn FnMut(String, &[i32]), p: &str, i: i32, o: i32) {
            put(format!("{p}.residual.0.gamma"), &[i]);
            conv(put, &format!("{p}.residual.2"), o, i, 3, 3);
            put(format!("{p}.residual.3.gamma"), &[o]);
            conv(put, &format!("{p}.residual.6"), o, o, 3, 3);
            if i != o {
                conv(put, &format!("{p}.shortcut"), o, i, 1, 1);
            }
        }
        let top = dim * DIM_MULT[3];
        conv(&mut put, "conv2", 16, 16, 1, 1);
        conv(&mut put, "decoder.conv1", top, 16, 3, 3);
        res(&mut put, "decoder.middle.0", top, top);
        res(&mut put, "decoder.middle.2", top, top);
        put("decoder.middle.1.norm.gamma".into(), &[top]);
        put(
            "decoder.middle.1.to_qkv.weight".into(),
            &[3 * top, 1, 1, top],
        );
        put("decoder.middle.1.to_qkv.bias".into(), &[3 * top]);
        put("decoder.middle.1.proj.weight".into(), &[top, 1, 1, top]);
        put("decoder.middle.1.proj.bias".into(), &[top]);
        let mut input = top;
        let mut index = 0;
        for stage in 0..DIM_MULT.len() {
            let output = dim * DIM_MULT[DIM_MULT.len() - 1 - stage];
            for block in 0..=NUM_RES_BLOCKS {
                let block_input = if block == 0 { input } else { output };
                res(
                    &mut put,
                    &format!("decoder.upsamples.{index}"),
                    block_input,
                    output,
                );
                index += 1;
            }
            input = output;
            if let Some(&temporal) = TEMPORAL_UPSAMPLE.get(stage) {
                let p = format!("decoder.upsamples.{index}");
                if temporal {
                    conv(
                        &mut put,
                        &format!("{p}.time_conv"),
                        2 * output,
                        output,
                        3,
                        1,
                    );
                }
                put(
                    format!("{p}.resample.1.weight"),
                    &[output / 2, 3, 3, output],
                );
                put(format!("{p}.resample.1.bias"), &[output / 2]);
                input = output / 2;
                index += 1;
            }
        }
        put("decoder.head.0.gamma".into(), &[dim]);
        conv(&mut put, "decoder.head.2", 3, dim, 3, 3);
        WanVae::from_weights(&Weights::from_map(tensors)).unwrap()
    }

    fn block_releases() -> usize {
        block_release_count()
    }

    fn eval(x: &Array) {
        mlx_rs::transforms::eval([x]).unwrap();
    }

    /// The same decode with the tail run in `dead` mode (denormalize → conv2 → middle → tail →
    /// clamp), evaluated.
    fn decode_with(vae: &WanVae, latent: &Array, dead: DeadStageBuffers) -> Array {
        let codec = vae.codec();
        let denorm = codec.denormalize_latents(latent).unwrap();
        let middle = codec
            .decoder()
            .forward_middle(
                &codec.post_quant_conv().forward(&denorm, None).unwrap(),
                codec.config(),
            )
            .unwrap();
        let out = codec.decode_upsample_tail_with_dead(&middle, dead).unwrap();
        let out = contiguous(&minimum(&maximum(&out, scalar(-1.0)).unwrap(), scalar(1.0)).unwrap())
            .unwrap();
        eval(&out);
        out
    }

    /// sc-20686: a single-pass decode materializes and releases after every residual block and
    /// resample plus once with the output, without changing a single output value; a tiled decode
    /// releases its middle once, every tile's tail at every block and every tile's pool, again
    /// without changing a value (the D-run regression: a tiled decode that kept its pool and ran
    /// each tail as one lazy graph outgrew its planned budget). Sized: dim 8, latent [1,16,2,8,8] →
    /// a few MiB.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn single_pass_and_tiled_decodes_release_every_block() {
        let vae = synthetic_decoder(8);
        let tail_blocks = vae.codec().tail_release_count();
        let latent = mlx_rs::random::normal::<f32>(&[1, 16, 2, 8, 8], None, None, None).unwrap();

        let before = block_releases();
        let released = vae.decode(&latent).unwrap();
        assert_eq!(block_releases() - before, tail_blocks + 1);

        let kept = decode_with(&vae, &latent, DeadStageBuffers::Keep);
        assert_eq!(released.shape(), kept.shape());
        assert_eq!(released.as_slice::<f32>(), kept.as_slice::<f32>());

        let cfg = TilingConfig::spatial_only(32, 16);
        let sh = latent.shape();
        let plan = cfg.plan(WanVae::VAE_TILING, sh[2], sh[3], sh[4]);
        let tiles = plan.t.len() * plan.h.len() * plan.w.len();
        assert!(tiles > 1, "the fixture must actually tile");
        let before = block_releases();
        let tiled = vae.decode_tiled(&latent, &cfg, None).unwrap();
        eval(&tiled);
        assert_eq!(tiled.shape(), released.shape());
        assert_eq!(
            block_releases() - before,
            1 + tiles * (tail_blocks + 1),
            "the middle, every tail block of every tile, and every tile's pool are released"
        );
        // The releases change no value: the same tiles with the pool kept and the tail lazy.
        let codec = vae.codec();
        let denorm = codec.denormalize_latents(&latent).unwrap();
        let middle = codec
            .decoder()
            .forward_middle(
                &codec.post_quant_conv().forward(&denorm, None).unwrap(),
                codec.config(),
            )
            .unwrap();
        let kept = mlx_gen::vae_tiling::tiled_decode(&middle, &plan, [2, 3, 4], None, |tile| {
            let dec = codec.decode_upsample_tail_with_dead(tile, DeadStageBuffers::Keep)?;
            Ok(minimum(&maximum(&dec, scalar(-1.0))?, scalar(1.0))?)
        })
        .unwrap();
        eval(&kept);
        assert_eq!(tiled.as_slice::<f32>(), kept.as_slice::<f32>());
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tests::single_pass_and_tiled_decodes_release_every_block");
    }

    const TILED_CHILD: &str = "WAN_Z16_TILED_DECODE_CHILD";

    /// sc-20686 (the D-run regression): a tiled decode's live + cache peak stays at or below the
    /// same tiles decoded with the pool kept and each tail one lazy graph, and it leaves MLX's cache
    /// empty. MLX's counters are process-wide, so the measurement runs alone in a child process.
    /// Sized: dim 16 f32 weights (< 8 MiB), latent [1,16,3,16,16] in 4 spatial tiles; < 256 MiB.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiled_decode_releases_its_pool_and_bounds_its_peak() {
        if std::env::var_os(TILED_CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vae::tests::tiled_decode_releases_its_pool_and_bounds_its_peak",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(TILED_CHILD, "1")
                .output()
                .expect("spawn the isolated tiled-decode child");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "isolated tiled-decode child failed:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        use mlx_rs::memory::{
            clear_cache, get_active_memory, get_cache_memory, get_peak_memory, reset_peak_memory,
        };
        const MIB: usize = 1 << 20;
        let vae = synthetic_decoder(16);
        let latent = mlx_rs::random::normal::<f32>(&[1, 16, 3, 16, 16], None, None, None).unwrap();
        eval(&latent);
        let cfg = TilingConfig::spatial_only(80, 16);
        let plan = cfg.plan(WanVae::VAE_TILING, 3, 16, 16);
        assert!(
            plan.h.len() * plan.w.len() > 1,
            "the fixture must actually tile"
        );

        // Control: the same tiles with every tail one lazy graph and the pool kept.
        clear_cache();
        reset_peak_memory();
        let base = get_active_memory();
        let kept = {
            let codec = vae.codec();
            let denorm = codec.denormalize_latents(&latent).unwrap();
            let middle = codec
                .decoder()
                .forward_middle(
                    &codec.post_quant_conv().forward(&denorm, None).unwrap(),
                    codec.config(),
                )
                .unwrap();
            mlx_gen::vae_tiling::tiled_decode(&middle, &plan, [2, 3, 4], None, |tile| {
                let dec = codec.decode_upsample_tail_with_dead(tile, DeadStageBuffers::Keep)?;
                Ok(minimum(&maximum(&dec, scalar(-1.0))?, scalar(1.0))?)
            })
            .unwrap()
        };
        eval(&kept);
        let kept_peak = get_peak_memory() - base;
        drop(kept);

        clear_cache();
        reset_peak_memory();
        let base = get_active_memory();
        let tiled = vae.decode_tiled(&latent, &cfg, None).unwrap();
        eval(&tiled);
        let tiled_peak = get_peak_memory() - base;
        let cached = get_cache_memory();
        assert!(
            tiled_peak <= kept_peak,
            "the releasing tiled decode peaked at {tiled_peak} B, above the kept pool's {kept_peak} B"
        );
        assert!(
            cached < MIB,
            "a tiled decode must leave the cache empty: {cached} B"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tests::tiled_decode_releases_its_pool_and_bounds_its_peak");
    }

    const CACHE_CHILD: &str = "WAN_Z16_DECODE_CACHE_CHILD";

    /// sc-20686: right after a single-pass decode MLX's allocator cache is empty, both of what the
    /// decode freed and of what was cached before it, while the same decode with the pool kept
    /// leaves its garbage cached. MLX's counters are process-wide and this binary runs tests on
    /// parallel threads, so the measurement runs alone in a child process of this test binary.
    /// Sized: dim 16 f32 weights (< 8 MiB), latent [1,16,2,8,8], a 16 MiB seeded scratch; total
    /// well under 128 MiB.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn single_pass_decode_leaves_mlx_cache_empty() {
        if std::env::var_os(CACHE_CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vae::tests::single_pass_decode_leaves_mlx_cache_empty",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(CACHE_CHILD, "1")
                .output()
                .expect("spawn the isolated decode-cache child");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "isolated decode-cache child failed:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        use mlx_rs::memory::{clear_cache, get_cache_memory};
        const MIB: usize = 1 << 20;
        let vae = synthetic_decoder(16);
        let latent = mlx_rs::random::normal::<f32>(&[1, 16, 2, 8, 8], None, None, None).unwrap();
        eval(&latent);

        clear_cache();
        drop(decode_with(&vae, &latent, DeadStageBuffers::Keep));
        let kept = get_cache_memory();
        assert!(
            kept >= 4 * MIB,
            "the control decode must leave garbage: {kept} B"
        );

        {
            let scratch = mlx_rs::ops::zeros::<f32>(&[(4 * MIB) as i32]).unwrap();
            eval(&scratch);
        }
        assert!(get_cache_memory() >= kept + 16 * MIB);
        let out = vae.decode(&latent).unwrap();
        eval(&out);
        let released = get_cache_memory();
        assert!(
            released < MIB && released * 16 < kept,
            "a single-pass decode must leave the cache empty: {released} B (kept pool {kept} B)"
        );
        crate::model_inference_device::record_model_inference_device();
        println!(
            "MODEL_INFERENCE_BODY_COMPLETED vae::tests::single_pass_decode_leaves_mlx_cache_empty"
        );
    }

    /// Measurement harness (sc-20686), not a gate: the production-width z16 decoder (dim 96, f32,
    /// synthetic weights) single-pass decode's live and live + cache peaks per output voxel. Sized:
    /// ~0.3 GB of weights + the decode, ~0.6 GB at the default latent `2,8,8` (32,768 voxels);
    /// total < 1 GB. Override the latent with `WAN_DECODE_HARNESS_LATENT=t,h,w` (sizes scale with
    /// the voxel count). Run alone: `cargo test -p mlx-gen-wan --lib
    /// vae::tests::decode_footprint_harness -- --ignored --exact --test-threads=1 --nocapture`.
    #[test]
    #[ignore = "measurement harness; production-width weights; run alone on request"]
    fn decode_footprint_harness() {
        let [t, h, w] = std::env::var("WAN_DECODE_HARNESS_LATENT").map_or([2, 8, 8], |raw| {
            let dims: Vec<i32> = raw.split(',').map(|v| v.trim().parse().unwrap()).collect();
            [dims[0], dims[1], dims[2]]
        });
        let vae = synthetic_decoder(96);
        let latent = mlx_rs::random::normal::<f32>(&[1, 16, t, h, w], None, None, None).unwrap();
        eval(&latent);
        mlx_rs::memory::clear_cache();
        let base = mlx_rs::memory::get_active_memory() as u64;
        mlx_rs::memory::reset_peak_memory();
        let probe =
            mlx_gen::memory_probe::AllocatorProbe::start(std::time::Duration::from_millis(1));
        let out = vae.decode(&latent).unwrap();
        eval(&out);
        let report = probe.finish();
        let live = (mlx_rs::memory::get_peak_memory() as u64).saturating_sub(base);
        let footprint = report
            .sampled_footprint_peak_bytes
            .max(live + base)
            .saturating_sub(base);
        let shape = out.shape();
        let voxels = f64::from(shape[2] * shape[3] * shape[4]);
        eprintln!(
            "z16 f32 single-pass latent {t},{h},{w}: {voxels} voxels; live {:.0} B/voxel, \
             live+cache {:.0} B/voxel",
            live as f64 / voxels,
            footprint as f64 / voxels
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tests::decode_footprint_harness");
    }

    /// sc-20686: the chunked encode releases at every encoder block boundary (mid-block too) and
    /// per chunk, plus once with the normalized latent. Sized: width 8, clip [1,3,5,64,64].
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn encode_releases_every_block_of_every_chunk() {
        let vae = crate::encode_footprint_harness::synthetic_z16(8);
        let encoder = vae.codec().encoder().unwrap();
        let layers: usize = encoder
            .stages()
            .iter()
            .map(|stage| 2 * stage.resblocks.len() + usize::from(stage.downsample.is_some()))
            .sum();
        // conv1 + layers + middle (2 + 1 + 2) + head + the joined chunk output.
        let per_chunk = 1 + layers + 5 + 1 + 1;
        let clip =
            mlx_rs::random::uniform::<f32, f32>(-1.0, 1.0, &[1, 3, 5, 64, 64], None).unwrap();
        let before = block_releases();
        let latent = vae.encode(&clip).unwrap();
        assert_eq!(latent.shape(), &[1, 16, 2, 8, 8]);
        assert_eq!(block_releases() - before, 2 * per_chunk + 1);
        let eps = mlx_rs::random::normal::<f32>(&[1, 16, 2, 8, 8], None, None, None).unwrap();
        let before = block_releases();
        vae.encode_sample(&clip, &eps).unwrap();
        assert_eq!(block_releases() - before, 2 * per_chunk + 1);
        crate::model_inference_device::record_model_inference_device();
        println!(
            "MODEL_INFERENCE_BODY_COMPLETED vae::tests::encode_releases_every_block_of_every_chunk"
        );
    }

    const ENCODE_CACHE_CHILD: &str = "WAN_Z16_ENCODE_CACHE_CHILD";

    /// sc-20686: right after an encode MLX's allocator cache is empty (W2 run 36832899832 carried
    /// 43 GB of cached encode buffers into Krea v2v generation). Isolated child (MLX's counters are
    /// process-wide). Sized: width 16 f32, clip [1,3,5,64,64], 16 MiB seeded scratch.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn encode_leaves_mlx_cache_empty() {
        if std::env::var_os(ENCODE_CACHE_CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vae::tests::encode_leaves_mlx_cache_empty",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(ENCODE_CACHE_CHILD, "1")
                .output()
                .expect("spawn the isolated encode-cache child");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "isolated encode-cache child failed:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        const MIB: usize = 1 << 20;
        let vae = crate::encode_footprint_harness::synthetic_z16(16);
        let clip =
            mlx_rs::random::uniform::<f32, f32>(-1.0, 1.0, &[1, 3, 5, 64, 64], None).unwrap();
        eval(&clip);
        {
            let scratch = mlx_rs::ops::zeros::<f32>(&[(4 * MIB) as i32]).unwrap();
            eval(&scratch);
        }
        assert!(mlx_rs::memory::get_cache_memory() >= 16 * MIB);
        let latent = vae.encode(&clip).unwrap();
        eval(&latent);
        let left = mlx_rs::memory::get_cache_memory();
        assert!(
            left < 64 * 1024,
            "an encode must leave the cache empty: {left} B"
        );

        // A carried conv-cache slot is a lazy slice of a block's full output; materializing a
        // boundary must evaluate it so that output (64 MiB here) is not kept alive by the slot.
        let mut cache = FeatCache::new(1);
        {
            let block_output = mlx_rs::ops::zeros::<f32>(&[1, 1, 16, 1024, 1024]).unwrap();
            eval(&block_output);
            cache.slots[0] = Some(last_t_axis(&block_output, 1, 2).unwrap());
        }
        let held = mlx_rs::memory::get_active_memory();
        let boundary = mlx_rs::ops::zeros::<f32>(&[4]).unwrap();
        DeadStageBuffers::Keep
            .materialize_with_cache(&boundary, &cache)
            .unwrap();
        let after = mlx_rs::memory::get_active_memory();
        assert!(
            after + 32 * MIB < held,
            "the slot must stop holding its source: {held} -> {after} live bytes"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tests::encode_leaves_mlx_cache_empty");
    }

    /// SW-6142: the shared fused conv input `pad(silu(norm(x)))` over every Wan z16 conv-input
    /// geometry (decode residual/head convs at each width and layout; the chunked encoder's first
    /// chunk, a cached chunk, the 1-frame-cache case and an offset cache view; bf16/f16 inputs; the
    /// eps clamp) against the reference op chain, at E2's declared tolerance with bit identity
    /// reported. **Mutation control**: the kernel with the causal pad on the wrong temporal side
    /// (back instead of front) must fail parity on every causal case.
    #[test]
    #[ignore = "MLX compute: SW-6142 fused_norm_silu_pad (Wan z16 geometries) vs the reference chain + wrong-side mutation; exhaustive suite, not ordinary CI"]
    fn fused_norm_silu_pad_matches_the_reference_chain() {
        use mlx_gen::vae_norm_silu_pad::{parity, NormSiluPadRoute};
        let reports = parity::run_all(&parity::wan_cases(), NormSiluPadRoute::Metal).unwrap();
        let bitwise = reports.iter().filter(|r| r.bitwise()).count();
        println!(
            "SW6142_WAN_PARITY cases={} bitwise={bitwise}",
            reports.len()
        );
        for report in &reports {
            assert!(report.within_tolerance(), "{}", report.line());
        }
        let mutations: Vec<_> = parity::mutation_cases()
            .into_iter()
            .filter(|case| case.name.starts_with("wan_"))
            .collect();
        assert!(!mutations.is_empty());
        for case in &mutations {
            let c = parity::run_mutation(case).unwrap();
            println!(
                "SW6142_WAN_MUTATION case={} mismatches={} max_abs={:.3e}",
                case.name, c.mismatches, c.max_abs
            );
            assert!(
                !c.bitwise() && c.max_abs > 1e-2,
                "{}: the causal pad on the wrong temporal side must fail parity",
                case.name
            );
        }
    }

    /// Reads two equal-length f32 vectors' PSNR over the `[-1, 1]` range (peak-to-peak 2).
    fn psnr_db(got: &[f32], want: &[f32]) -> f64 {
        let mse = got
            .iter()
            .zip(want)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / want.len().max(1) as f64;
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (4.0 / mse).log10()
        }
    }

    /// SW-6142 Wan VAE decode/encode parity on the production topology at width 16 (synthetic f32
    /// weights): the single-pass decode and the chunked encode (2 chunks: the first-chunk zero pad
    /// and the cached-frame chunk) on the Metal and compiled routes against the reference route.
    /// Every norm→SiLU→conv site takes the selected route (route counters), and each fused output is
    /// ≥ 50 dB PSNR from the reference (bit identity reported; the kernel itself is gated bitwise
    /// by `mlx_gen::vae_norm_silu_pad`'s registered tests). Sized: latent [1,16,2,8,8], clip
    /// [1,3,5,32,32]; well under 256 MiB.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn fused_norm_silu_pad_decode_and_encode_match_the_reference_route() {
        use mlx_gen::vae_norm_silu_pad::{parity, thread_counts, NormSiluPadRoute, RouteGuard};
        let vae = crate::encode_footprint_harness::synthetic_z16(16);
        let key = mlx_rs::random::key(6142).unwrap();
        let latent =
            mlx_rs::random::normal::<f32>(&[1, 16, 2, 8, 8], None, None, Some(&key)).unwrap();
        let clip =
            mlx_rs::random::uniform::<f32, f32>(-1.0, 1.0, &[1, 3, 5, 32, 32], Some(&key)).unwrap();
        mlx_rs::transforms::eval([&latent, &clip]).unwrap();

        // Every residual block runs two normed convs, the head one.
        let decoder_res = vae
            .codec()
            .decoder()
            .stages()
            .iter()
            .map(|stage| stage.resblocks.len())
            .sum::<usize>() as u64;
        let decode_sites = 2 * (decoder_res + 2) + 1;
        let encoder = vae.codec().encoder().unwrap();
        let encoder_res = encoder
            .stages()
            .iter()
            .map(|stage| stage.resblocks.len())
            .sum::<usize>() as u64;
        let chunks = 2u64; // T = 5: frame 0, then frames 1..5.
        let encode_sites = chunks * (2 * (encoder_res + 2) + 1);

        let run = |route: NormSiluPadRoute| {
            let _route = RouteGuard::set(route);
            let start = thread_counts();
            let decoded = vae.decode(&latent).unwrap();
            let encoded = vae.encode(&clip).unwrap();
            mlx_rs::transforms::eval([&decoded, &encoded]).unwrap();
            (
                parity::host_f32(&decoded).unwrap(),
                parity::host_f32(&encoded).unwrap(),
                thread_counts().since(&start),
            )
        };
        let (ref_dec, ref_enc, counts) = run(NormSiluPadRoute::Reference);
        assert_eq!(
            (
                counts.reference,
                counts.metal,
                counts.compiled,
                counts.refused
            ),
            (decode_sites + encode_sites, 0, 0, 0)
        );
        for route in [NormSiluPadRoute::Metal, NormSiluPadRoute::Compiled] {
            let (dec, enc, counts) = run(route);
            let served = if route == NormSiluPadRoute::Metal {
                counts.metal
            } else {
                counts.compiled
            };
            assert_eq!(
                (served, counts.reference, counts.refused),
                (decode_sites + encode_sites, 0, 0),
                "{route:?}: every norm→SiLU→conv site takes the route ({counts:?})"
            );
            let (dec_db, enc_db) = (psnr_db(&dec, &ref_dec), psnr_db(&enc, &ref_enc));
            println!(
                "SW6142_WAN_SYNTHETIC route={} decode_psnr_db={dec_db:.2} decode_bitwise={} \
                 encode_psnr_db={enc_db:.2} encode_bitwise={}",
                route.label(),
                dec == ref_dec,
                enc == ref_enc
            );
            assert!(
                dec_db >= 50.0 && enc_db >= 50.0,
                "{route:?}: decode {dec_db:.2} dB / encode {enc_db:.2} dB below 50 dB"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::tests::fused_norm_silu_pad_decode_and_encode_match_the_reference_route");
    }
}
