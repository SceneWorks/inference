//! sc-2680 — the Wan **2.2 `vae22`** (z48, stride 4×16×16): thin facade delegating to the shared
//! [`mlx_gen::codecs::WanCausal3d`] codec (`ENG-10` / `COMP-2` / `MEM-1` / `DEC-7`).
//!
//! Preserves channels-last NTHWC I/O (`decode` / `decode_tiled` → `[1, 1+(T-1)·4, 16H, 16W, 3]`,
//! `encode` → `[1, T_lat, H/16, W/16, z]`), bf16/f32 compute dtype inference, [`Wan22Topology`]
//! schema validation via [`production_weight_schema`], [`Wan22VideoDecoder`] NCTHW adapter, and
//! [`LatentCodec`] / [`LatentDecoder`] contracts.

use mlx_rs::Array;

pub(crate) use mlx_gen::codecs::wan_causal3d::config::production_wan22_weight_schema as production_weight_schema;
use mlx_gen::codecs::wan_causal3d::config::Wan22Topology;
pub use mlx_gen::codecs::wan_causal3d::Wan22VideoDecoder;
use mlx_gen::codecs::wan_causal3d::{WanCausal3d, WanCausal3dConfig};
use mlx_gen::codecs::LatentCodec;
use mlx_gen::gen_core::latent_codec::TilingLaw;
use mlx_gen::gen_core::{LatentSpace, WAN_Z48_MEAN as VAE22_MEAN, WAN_Z48_STD as VAE22_STD};
use mlx_gen::tiling::{TilingConfig, VaeTiling};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, LatentDecoder, Result};

/// The Wan 2.2 z48 VAE: a decoder (always) + optional encoder (TI2V), with per-channel latent
/// normalization, backed by [`WanCausal3d`].
pub struct Wan22Vae {
    codec: WanCausal3d,
}

impl Wan22Vae {
    /// Geometry owned by the concrete causal z48 decoder.
    pub const VAE_TILING: VaeTiling = VaeTiling::WAN22;

    /// Build from a weight map (`convert`-sanitized channels-last keys).
    pub fn from_weights(w: &Weights) -> Result<Self> {
        Self::from_weights_dims(w, 256, 160, 48)
    }

    /// Build with explicit base widths + latent dim.
    pub fn from_weights_dims(w: &Weights, dec_dim: i32, enc_dim: i32, z_dim: i32) -> Result<Self> {
        let topology = Wan22Topology::from_i32(dec_dim, enc_dim, z_dim)?;
        let (mean, std) = if topology.z_dim == 48 {
            (VAE22_MEAN.to_vec(), VAE22_STD.to_vec())
        } else {
            (vec![0.0; topology.z_dim], vec![1.0; topology.z_dim])
        };
        let cfg = WanCausal3dConfig::wan22_with_dims(
            topology.dec_dim,
            topology.enc_dim,
            topology.z_dim,
            mean,
            std,
        );
        Ok(Self {
            codec: WanCausal3d::from_weights(w, cfg)?,
        })
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    /// Decode a normalized latent `[z, T, H, W]` → video `[1, 1+(T-1)·4, 16H, 16W, 3]` (NTHWC).
    pub fn decode(&self, latent_czthw: &Array) -> Result<Array> {
        self.codec.decode_czthw_to_nthwc(latent_czthw)
    }

    /// Decode with **tiling** for memory-bounded large/long video → `[1, T', 16H, 16W, 3]` (NTHWC).
    pub fn decode_tiled(
        &self,
        latent_czthw: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.codec
            .decode_czthw_to_nthwc_tiled(latent_czthw, cfg, cancel)
    }

    /// Encode an image/video `[1, T, H, W, 3]` (NTHWC) → normalized latent `[1, T_lat, H/16, W/16, z]`.
    pub fn encode(&self, img_1thwc: &Array) -> Result<Array> {
        self.codec.encode_native(img_1thwc)
    }
}

impl AsRef<WanCausal3d> for Wan22Vae {
    fn as_ref(&self) -> &WanCausal3d {
        &self.codec
    }
}

impl LatentCodec for Wan22Vae {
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

impl LatentDecoder for Wan22Vae {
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
    use mlx_gen::array::{contiguous, scalar};
    use mlx_gen::codecs::wan_causal3d::blocks::repeat_last;
    use mlx_gen::exec_policy::MlxExecPolicy;
    use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
    fn eval(x: &Array) -> mlx_gen::Result<()> {
        MlxExecPolicy::new().materialize(x)
    }
    use mlx_gen::codecs::wan_causal3d::config::Wan22Topology;
    use mlx_gen::codecs::wan_causal3d::{
        apply_channel_norm, block_release_count, patchify_nthwc, unpatchify_nthwc,
        DeadStageBuffers, WanTensorLayout,
    };
    use mlx_rs::ops::{maximum, minimum};
    use mlx_rs::Dtype;

    #[test]
    fn rms_norm_last_matches_closed_form() {
        // 2 channels: ‖x‖₂=√5, √C=√2 → out = x/√5·√2·γ.
        let x = Array::from_slice(&[1.0f32, 2.0], &[1, 1, 1, 1, 2]);
        let gamma = Array::from_slice(&[1.0f32, 1.0], &[2]);
        let got = apply_channel_norm(
            &x,
            &gamma,
            WanTensorLayout::Nthwc,
            WanCausal3dConfig::wan22().norm,
        )
        .unwrap();
        let got = got.as_slice::<f32>();
        let s = (2.0f32).sqrt() / (5.0f32).sqrt();
        assert!((got[0] - s).abs() < 1e-6);
        assert!((got[1] - 2.0 * s).abs() < 1e-6);
    }

    #[test]
    fn patchify_unpatchify_roundtrip() {
        // [1,1,4,4,3] → patchify → [1,1,2,2,12] → unpatchify → original.
        let n = 4 * 4 * 3; // = 48 elements of the [1,1,4,4,3] tensor
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let x = Array::from_slice(&data, &[1, 1, 4, 4, 3]);
        let p = patchify_nthwc(&x, 2).unwrap();
        assert_eq!(p.shape(), &[1, 1, 2, 2, 12]);
        let r = unpatchify_nthwc(&p, 2).unwrap();
        assert_eq!(r.shape(), &[1, 1, 4, 4, 3]);
        assert_eq!(contiguous(&r).unwrap().as_slice::<f32>(), &data[..]);
    }

    #[test]
    fn repeat_last_duplicates_channels() {
        let x = Array::from_slice(&[1.0f32, 2.0], &[1, 2]);
        let r = repeat_last(&x, 2).unwrap();
        assert_eq!(r.as_slice::<f32>(), &[1.0, 1.0, 2.0, 2.0]);
    }

    /// A z48 decoder with the production topology at base width `dec_dim`, seeded random weights
    /// in `dtype` (each tensor is materialized as it is made, so the f32 draw never accumulates).
    fn synthetic_decoder(dec_dim: i32, dtype: Dtype) -> Wan22Vae {
        let schema = Wan22Topology::from_i32(dec_dim, 8, 48).unwrap().schema();
        let key = mlx_rs::random::key(20686).unwrap();
        let tensors = schema
            .decoder
            .iter()
            .map(|spec| {
                let shape: Vec<i32> = spec.shape.iter().map(|&d| d as i32).collect();
                let value = mlx_rs::random::normal::<f32>(&shape, None, Some(0.2), Some(&key))
                    .unwrap()
                    .as_dtype(dtype)
                    .unwrap();
                eval(&value).unwrap();
                (spec.name.clone(), value)
            })
            .collect();
        Wan22Vae::from_weights_dims(&Weights::from_map(tensors), dec_dim, 8, 48).unwrap()
    }

    fn block_releases() -> usize {
        block_release_count()
    }

    /// The same decode with the tail run in `dead` mode (denormalize → conv2 → middle → tail →
    /// unpatchify → clamp), evaluated.
    fn decode_with(vae: &Wan22Vae, latent: &Array, dead: DeadStageBuffers) -> Array {
        let codec = vae.codec();
        let z = latent
            .transpose_axes(&[1, 2, 3, 0])
            .unwrap()
            .expand_dims(0)
            .unwrap();
        let denorm = codec
            .denormalize_latents(&z)
            .unwrap()
            .as_dtype(codec.compute_dtype())
            .unwrap();
        let middle = codec
            .decoder()
            .forward_middle(
                &codec.post_quant_conv().forward(&denorm, None).unwrap(),
                codec.config(),
            )
            .unwrap();
        let out = codec.decode_upsample_tail_with_dead(&middle, dead).unwrap();
        let out = contiguous(
            &minimum(
                maximum(unpatchify_nthwc(&out, 2).unwrap(), scalar(-1.0)).unwrap(),
                scalar(1.0),
            )
            .unwrap(),
        )
        .unwrap();
        eval(&out).unwrap();
        out
    }

    /// sc-20686: a single-pass decode releases inside and after every block of every up-stage plus
    /// once with the output, without changing a single output value; a tiled decode releases its
    /// middle, every tile's tail the same way, and every tile's pool, also value-neutral.
    /// Sized: dec_dim 8, latent [48,2,8,8] → a few MiB.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn single_pass_and_tiled_decodes_release_every_block() {
        let vae = synthetic_decoder(8, Dtype::Float32);
        let latent = mlx_rs::random::normal::<f32>(&[48, 2, 8, 8], None, None, None).unwrap();
        let blocks = vae.codec().tail_release_count();

        let before = block_releases();
        let released = vae.decode(&latent).unwrap();
        assert_eq!(block_releases() - before, blocks + 1);

        let kept = decode_with(&vae, &latent, DeadStageBuffers::Keep);
        assert_eq!(released.shape(), kept.shape());
        assert_eq!(released.as_slice::<f32>(), kept.as_slice::<f32>());

        let cfg = TilingConfig::spatial_only(64, 32);
        let z = latent
            .transpose_axes(&[1, 2, 3, 0])
            .unwrap()
            .expand_dims(0)
            .unwrap();
        let sh = z.shape();
        let plan = cfg.plan(Wan22Vae::VAE_TILING, sh[1], sh[2], sh[3]);
        let tiles = plan.t.len() * plan.h.len() * plan.w.len();
        assert!(tiles > 1, "the fixture must actually tile");
        let before = block_releases();
        let tiled = vae.decode_tiled(&latent, &cfg, None).unwrap();
        eval(&tiled).unwrap();
        assert_eq!(tiled.shape(), released.shape());
        assert_eq!(
            block_releases() - before,
            1 + tiles * (blocks + 1),
            "the middle, every tail block of every tile, and every tile's pool are released"
        );
        // The releases change no value: the same tiles with the pool kept and the tail lazy.
        let codec = vae.codec();
        let denorm = codec
            .denormalize_latents(&z)
            .unwrap()
            .as_dtype(codec.compute_dtype())
            .unwrap();
        let middle = codec
            .decoder()
            .forward_middle(
                &codec.post_quant_conv().forward(&denorm, None).unwrap(),
                codec.config(),
            )
            .unwrap();
        let kept = mlx_gen::vae_tiling::tiled_decode(&middle, &plan, [1, 2, 3], None, |tile| {
            let dec = codec.decode_upsample_tail_with_dead(tile, DeadStageBuffers::Keep)?;
            let dec = unpatchify_nthwc(&dec, 2)?;
            Ok(minimum(&maximum(&dec, scalar(-1.0))?, scalar(1.0))?)
        })
        .unwrap();
        eval(&kept).unwrap();
        assert_eq!(tiled.as_slice::<f32>(), kept.as_slice::<f32>());
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae22::tests::single_pass_and_tiled_decodes_release_every_block");
    }

    const CACHE_CHILD: &str = "WAN22_DECODE_CACHE_CHILD";

    /// sc-20686: right after a single-pass decode MLX's allocator cache is empty, both of what the
    /// decode freed and of what was cached before it, while the same decode with the pool kept
    /// leaves its garbage cached. MLX's counters are process-wide and this binary runs tests on
    /// parallel threads, so the measurement runs alone in a child process of this test binary.
    /// Sized: dec_dim 16 f32 weights (< 2 MiB), latent [48,2,8,8], a 16 MiB seeded scratch;
    /// total well under 128 MiB.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn single_pass_decode_leaves_mlx_cache_empty() {
        if std::env::var_os(CACHE_CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vae22::tests::single_pass_decode_leaves_mlx_cache_empty",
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
        let vae = synthetic_decoder(16, Dtype::Float32);
        let latent = mlx_rs::random::normal::<f32>(&[48, 2, 8, 8], None, None, None).unwrap();
        eval(&latent).unwrap();

        clear_cache();
        drop(decode_with(&vae, &latent, DeadStageBuffers::Keep));
        let kept = get_cache_memory();
        assert!(
            kept >= 4 * MIB,
            "the control decode must leave garbage: {kept} B"
        );

        {
            let scratch = mlx_rs::ops::zeros::<f32>(&[(4 * MIB) as i32]).unwrap();
            eval(&scratch).unwrap();
        }
        assert!(get_cache_memory() >= kept + 16 * MIB);
        let out = vae.decode(&latent).unwrap();
        eval(&out).unwrap();
        let released = get_cache_memory();
        assert!(
            released < MIB && released * 16 < kept,
            "a single-pass decode must leave the cache empty: {released} B (kept pool {kept} B)"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae22::tests::single_pass_decode_leaves_mlx_cache_empty");
    }

    /// Measurement harness (sc-20686), not a gate: the production-width z48 decoder (dec_dim 256,
    /// bf16, synthetic weights) single-pass decode's live and live + cache peaks per output voxel.
    /// Sized: 1.11 GB of weights (one ≤ 113 MB f32 draw at a time) + the decode, ~0.2 GB at the
    /// default latent `2,4,8` (40,960 voxels); total < 1.5 GB. Override the latent with
    /// `WAN_DECODE_HARNESS_LATENT=t,h,w` (sizes scale with the voxel count). Run alone:
    /// `cargo test -p mlx-gen-wan --lib vae22::tests::decode_footprint_harness -- --ignored
    /// --exact --test-threads=1 --nocapture`.
    #[test]
    #[ignore = "measurement harness; production-width weights; run alone on request"]
    fn decode_footprint_harness() {
        let [t, h, w] = harness_latent();
        let vae = synthetic_decoder(256, Dtype::Bfloat16);
        let latent = mlx_rs::random::normal::<f32>(&[48, t, h, w], None, None, None).unwrap();
        eval(&latent).unwrap();
        let voxels = f64::from((1 + (t - 1) * 4) * 16 * h * 16 * w);
        let (live, footprint) = measure(|| {
            let out = vae.decode(&latent).unwrap();
            eval(&out).unwrap();
        });
        eprintln!(
            "z48 bf16 single-pass latent {t},{h},{w}: {voxels} voxels; live {:.0} B/voxel, \
             live+cache {:.0} B/voxel",
            live as f64 / voxels,
            footprint as f64 / voxels
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae22::tests::decode_footprint_harness");
    }

    fn harness_latent() -> [i32; 3] {
        std::env::var("WAN_DECODE_HARNESS_LATENT").map_or([2, 4, 8], |raw| {
            let dims: Vec<i32> = raw.split(',').map(|v| v.trim().parse().unwrap()).collect();
            [dims[0], dims[1], dims[2]]
        })
    }

    /// `(live peak, sampled live + cache peak)` above the pre-run baseline, in bytes.
    fn measure(run: impl FnOnce()) -> (u64, u64) {
        mlx_rs::memory::clear_cache();
        let base = mlx_rs::memory::get_active_memory() as u64;
        mlx_rs::memory::reset_peak_memory();
        let probe =
            mlx_gen::memory_probe::AllocatorProbe::start(std::time::Duration::from_millis(1));
        run();
        let report = probe.finish();
        let live = (mlx_rs::memory::get_peak_memory() as u64).saturating_sub(base);
        let footprint = report
            .sampled_footprint_peak_bytes
            .max(live + base)
            .saturating_sub(base);
        (live, footprint)
    }

    /// A tiny z48 VAE with encoder (dec/enc width 8), seeded random f32 weights.
    fn synthetic_with_encoder() -> Wan22Vae {
        let schema = Wan22Topology::from_i32(8, 8, 48).unwrap().schema();
        let key = mlx_rs::random::key(20686).unwrap();
        let tensors = schema
            .tensors()
            .map(|spec| {
                let shape: Vec<i32> = spec.shape.iter().map(|&d| d as i32).collect();
                let value =
                    mlx_rs::random::normal::<f32>(&shape, None, Some(0.2), Some(&key)).unwrap();
                eval(&value).unwrap();
                (spec.name.clone(), value)
            })
            .collect();
        Wan22Vae::from_weights_dims(&Weights::from_map(tensors), 8, 8, 48).unwrap()
    }

    /// sc-20686: the chunked encode releases at every encoder block boundary (mid-block too) and
    /// per chunk, plus once with the normalized latent. Sized: width 8, clip [1,5,64,64,3].
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn encode_releases_every_block_of_every_chunk() {
        let vae = synthetic_with_encoder();
        let encoder = vae.codec().encoder().unwrap();
        let stages: usize = encoder
            .stages()
            .iter()
            .map(|stage| {
                1 + 2 * stage.resblocks.len() + usize::from(stage.downsample.is_some()) + 1
            })
            .sum();
        // conv1 + stages + middle (2 + 1 + 2) + head + the joined chunk output.
        let per_chunk = 1 + stages + 5 + 1 + 1;
        let clip =
            mlx_rs::random::uniform::<f32, f32>(-1.0, 1.0, &[1, 5, 64, 64, 3], None).unwrap();
        let before = block_releases();
        let latent = vae.encode(&clip).unwrap();
        assert_eq!(latent.shape(), &[1, 2, 4, 4, 48]);
        assert_eq!(block_releases() - before, 2 * per_chunk + 1);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae22::tests::encode_releases_every_block_of_every_chunk");
    }

    const ENCODE_CACHE_CHILD: &str = "WAN22_ENCODE_CACHE_CHILD";

    /// sc-20686: right after an encode MLX's allocator cache is empty. Isolated child (MLX's
    /// counters are process-wide). Sized: width 8 f32, clip [1,5,64,64,3], 16 MiB seeded scratch.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn encode_leaves_mlx_cache_empty() {
        if std::env::var_os(ENCODE_CACHE_CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "vae22::tests::encode_leaves_mlx_cache_empty",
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
        let vae = synthetic_with_encoder();
        let clip =
            mlx_rs::random::uniform::<f32, f32>(-1.0, 1.0, &[1, 5, 64, 64, 3], None).unwrap();
        eval(&clip).unwrap();
        {
            let scratch = mlx_rs::ops::zeros::<f32>(&[(4 * MIB) as i32]).unwrap();
            eval(&scratch).unwrap();
        }
        assert!(mlx_rs::memory::get_cache_memory() >= 16 * MIB);
        let latent = vae.encode(&clip).unwrap();
        eval(&latent).unwrap();
        let left = mlx_rs::memory::get_cache_memory();
        assert!(
            left < 64 * 1024,
            "an encode must leave the cache empty: {left} B"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae22::tests::encode_leaves_mlx_cache_empty");
    }
}
