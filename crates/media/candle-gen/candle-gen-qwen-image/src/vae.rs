//! The Qwen-Image **AutoencoderKLQwenImage** codec (decoder and encoder), delegating to the
//! shared parametric [`WanCausal3d`] Candle implementation while preserving Qwen-Image's
//! im2col-safe tail tiling and precision-observation hooks.

use candle_gen::candle_core::{Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::wan_causal3d::{
    to_core_error, WanCausal3d, WanCausal3dConfig, QWEN_DECODE_TILE_ABOVE_PX,
};
use candle_gen::gen_core::latent_codec::TilingLaw;
use candle_gen::gen_core::tiling::{TilingConfig, VaeTiling};
use candle_gen::gen_core::{CancelFlag, LatentSpace};
use candle_gen::{LatentCodec, LatentDecoder};

/// Output side (px) above which a **monolithic** decode overflows candle's im2col launch (sc-10023)
/// and must be tiled.
#[cfg_attr(not(test), allow(dead_code))]
const DECODE_TILE_ABOVE_PX: usize = QWEN_DECODE_TILE_ABOVE_PX;

/// Whether [`QwenVae::decode_with`] tiles the upsampling tail for an output whose larger side is
/// `out_px_max` pixels.
#[cfg_attr(not(test), allow(dead_code))]
fn should_tile_tail(out_px_max: usize, force_tile: bool) -> bool {
    force_tile || out_px_max > DECODE_TILE_ABOVE_PX
}

/// Tail-decode tiling geometry (sc-10023): the decoder tail upsamples ×8 spatially, an image VAE has
/// no temporal axis (`f = 1`, non-causal). `pub(crate)` so the memory contract publishes
/// `vae_spatial_scale` from this geometry rather than from a literal.
pub(crate) const TAIL_TILING: VaeTiling = VaeTiling::QWEN_IMAGE;

/// The Qwen-Image VAE (decode-only), backed by [`WanCausal3d`].
pub struct QwenVae {
    codec: WanCausal3d,
}

impl QwenVae {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let codec = WanCausal3d::from_vb(WanCausal3dConfig::qwen_image(true, false), vb)
            .map_err(to_core_error)?;
        Ok(Self { codec })
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    /// Decode VAE latents `[1, 16, H/8, W/8]` (NCHW) → RGB `[1, 3, H, W]` in `[-1, 1]`.
    pub fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        self.decode_with(latents, false)
    }

    /// Decode with the tail-tiling policy under caller control (sc-11744).
    pub fn decode_with(&self, latents: &Tensor, force_tile: bool) -> Result<Tensor> {
        let tile = force_tile.then_some((
            crate::memory_strategy::DECODE_TILE_EDGE,
            crate::memory_strategy::DECODE_OVERLAP,
        ));
        self.decode_with_tile(latents, tile)
    }

    /// Decode with an explicit production tail-tile candidate in output pixels.
    pub fn decode_with_tile(&self, latents: &Tensor, tile: Option<(u32, u32)>) -> Result<Tensor> {
        self.decode_with_tile_cancelable(latents, tile, None)
            .map_err(to_core_error)
    }

    fn decode_with_tile_cancelable(
        &self,
        latents: &Tensor,
        tile: Option<(u32, u32)>,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        let decoded = self.codec.decode_qwen_with_tile(latents, tile, cancel)?;
        crate::observe_component_precision("vae", decoded.device(), decoded.dtype());
        Ok(decoded)
    }

    /// The **global-context head**: de-normalize → post_quant_conv → conv_in → mid block.
    pub fn decode_mid(&self, latents: &Tensor) -> Result<Tensor> {
        self.codec.decode_qwen_mid(latents).map_err(to_core_error)
    }

    /// The **upsampling tail**: up_blocks (×8 spatial) → norm_out → conv_out.
    pub fn decode_tail(&self, mid: &Tensor) -> Result<Tensor> {
        self.codec.decode_2d_tail(mid).map_err(to_core_error)
    }
}

impl AsRef<WanCausal3d> for QwenVae {
    fn as_ref(&self) -> &WanCausal3d {
        &self.codec
    }
}

impl LatentCodec for QwenVae {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        false
    }

    fn decode(&self, latents: &Tensor) -> candle_gen::Result<Tensor> {
        self.decode_with_tile_cancelable(latents, None, None)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(candle_gen::CandleError::Canceled);
        }
        let tile = tiling
            .spatial
            .map(|spatial| {
                if spatial.tile_px <= 0
                    || spatial.overlap_px < 0
                    || spatial.overlap_px >= spatial.tile_px
                {
                    return Err(candle_gen::CandleError::Msg(format!(
                        "Qwen VAE tile policy requires 0 <= overlap < edge, got {}/{}",
                        spatial.tile_px, spatial.overlap_px
                    )));
                }
                Ok((spatial.tile_px as u32, spatial.overlap_px as u32))
            })
            .transpose()?;
        let Some(tile) = tile else {
            return self.decode_with_tile_cancelable(latents, None, cancel);
        };
        let (_, _, h, w) = latents.dims4()?;
        if !tiling.needs_tiling(TAIL_TILING, 1, h as i32, w as i32) {
            return self.decode_with_tile_cancelable(latents, None, cancel);
        }
        self.decode_with_tile_cancelable(latents, Some(tile), cancel)
    }
}

impl LatentDecoder for QwenVae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> candle_gen::Result<Tensor> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

/// The Qwen-Image **VAE encoder** (sc-5489), backed by [`WanCausal3d`].
pub struct QwenVaeEncoder {
    codec: WanCausal3d,
}

impl QwenVaeEncoder {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let codec = WanCausal3d::from_vb(WanCausal3dConfig::qwen_image(false, true), vb)
            .map_err(to_core_error)?;
        Ok(Self { codec })
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    /// Encode an image `[1, 3, H, W]` in `[-1, 1]` (NCHW) → scaled 16-ch latent `[1, 16, H/8, W/8]`.
    pub fn encode(&self, image: &Tensor) -> Result<Tensor> {
        let encoded = self
            .codec
            .encode_qwen_normalized(image)
            .map_err(to_core_error)?;
        crate::observe_component_precision("vae_encoder", encoded.device(), encoded.dtype());
        Ok(encoded)
    }
}

impl AsRef<WanCausal3d> for QwenVaeEncoder {
    fn as_ref(&self) -> &WanCausal3d {
        &self.codec
    }
}

impl LatentCodec for QwenVaeEncoder {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        true
    }

    fn decode(&self, latents: &Tensor) -> candle_gen::Result<Tensor> {
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> candle_gen::Result<Tensor> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Tensor) -> candle_gen::Result<Tensor> {
        Ok(QwenVaeEncoder::encode(self, image)?)
    }
}

#[cfg(test)]
mod tests {
    use super::{should_tile_tail, DECODE_TILE_ABOVE_PX, TAIL_TILING};
    use candle_gen::gen_core::tiling::TilingConfig;

    /// Real Qwen-VAE overlap decision harness for SC-15817. Run in separate CUDA processes with
    /// `QWEN_VAE_OVERLAP=0`, `64`, and `96` (`0` is the monolithic quality reference); the process
    /// boundary prevents cudarc's allocator high-water
    /// from contaminating the second arm. `QWEN_VAE_OUT` optionally captures the rounded RGB bytes so
    /// the two quality arms can be compared independently from their device peaks.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs QWEN_VAE_DIFFUSERS_DIR, QWEN_VAE_OVERLAP=0|64|96, and an idle CUDA GPU"]
    fn real_weight_sub_512_overlap_probe() {
        use candle_gen::candle_core::{DType, Device, IndexOp, Tensor};

        let root = std::path::PathBuf::from(
            std::env::var("QWEN_VAE_DIFFUSERS_DIR")
                .expect("set QWEN_VAE_DIFFUSERS_DIR to a diffusers Qwen VAE directory"),
        );
        let overlap = std::env::var("QWEN_VAE_OVERLAP")
            .expect("set QWEN_VAE_OVERLAP to 0, 64, or 96")
            .parse::<u32>()
            .expect("QWEN_VAE_OVERLAP must be an integer");
        assert!(
            matches!(overlap, 0 | 64 | 96),
            "probe only compares monolithic, overlap 64, and overlap 96"
        );
        let edge = std::env::var("QWEN_VAE_TILE_EDGE")
            .ok()
            .map(|value| value.parse::<u32>().expect("QWEN_VAE_TILE_EDGE integer"))
            .unwrap_or(384);
        assert!(
            edge < 512,
            "this experiment is specifically the sub-512 decision"
        );

        let device = candle_gen::default_device().expect("CUDA device");
        let mut probe = candle_gen::testkit::VramProbe::start_rendered().assert_idle(1.0);
        let load_phase = probe.phase();
        let files = candle_gen::sorted_safetensors(&root, "qwen-image").expect("Qwen VAE files");
        let vb = candle_gen::mmap_var_builder(&files, DType::F32, &device).expect("Qwen VAE mmap");
        let vae = super::QwenVae::new(vb).expect("Qwen VAE load");
        probe.end_load(load_phase);

        let count = 16usize * 128 * 128;
        let values = (0..count)
            .map(|index| ((index % 251) as f32 / 251.0) - 0.5)
            .collect::<Vec<_>>();
        let latent = Tensor::from_vec(values, (1, 16, 128, 128), &device).expect("latent");
        let decode_phase = probe.phase();
        let decoded = vae
            .decode_with_tile(&latent, (overlap != 0).then_some((edge, overlap)))
            .expect("candidate decode");
        device.synchronize().expect("synchronize decode");
        probe.end_gen(decode_phase);

        let scaled = ((decoded.clamp(-1f32, 1f32).unwrap() + 1.0).unwrap() * 127.5).unwrap();
        let pixels = candle_gen::round_rgb8(&scaled)
            .unwrap()
            .i(0)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .permute((1, 2, 0))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<u8>()
            .unwrap();
        if let Ok(path) = std::env::var("QWEN_VAE_OUT") {
            std::fs::write(&path, &pixels).expect("write rounded RGB bytes");
        }
        let report = probe.report();
        eprintln!(
            "QWEN_VAE_OVERLAP edge={edge} overlap={overlap} gpu={} bytes={} {report}",
            candle_gen::testkit::probe_gpu(),
            pixels.len()
        );
        report.assert_trustworthy(1.0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::tests::real_weight_sub_512_overlap_probe");
    }

    #[test]
    fn default_decode_preserves_the_im2col_correctness_gate() {
        // force_tile = false (the `decode()` default, every non-control caller): monolithic at/below the
        // sc-10023 threshold, tiled only strictly above it. This is byte-for-byte the pre-sc-11744 gate.
        assert!(!should_tile_tail(1024, false));
        assert!(!should_tile_tail(DECODE_TILE_ABOVE_PX, false));
        assert!(should_tile_tail(DECODE_TILE_ABOVE_PX + 8, false));
        assert!(should_tile_tail(2048, false));
    }

    #[test]
    fn force_tile_engages_below_the_threshold() {
        // sc-11744: the Krea control fit-ladder's VAE-tiling rung forces the seam-free tiled tail even at
        // a sub-threshold resolution (the ~30 GB decode spike OOMs a constrained card at 1024²).
        assert!(should_tile_tail(1024, true));
        assert!(should_tile_tail(512, true));
        // Above the threshold it stays tiled (correctness never regresses when VRAM tiling is also asked).
        assert!(should_tile_tail(2048, true));
    }

    #[test]
    fn every_published_tile_edge_has_exact_coverage_with_shipped_overlap() {
        for &edge in crate::memory_strategy::DECODE_TILE_EDGES {
            let plan = TilingConfig::spatial_only(
                edge as i32,
                crate::memory_strategy::DECODE_OVERLAP as i32,
            )
            .plan(TAIL_TILING, 1, 128, 160);
            assert_eq!((plan.out_h, plan.out_w), (1024, 1280));
            for (tiles, out) in [(&plan.h, plan.out_h), (&plan.w, plan.out_w)] {
                let mut coverage = vec![0.0f32; out as usize];
                for tile in tiles {
                    assert!(tile.out_stop - tile.out_start <= edge as i32);
                    for (offset, weight) in tile.mask.iter().enumerate() {
                        coverage[tile.out_start as usize + offset] += weight;
                    }
                }
                assert!(coverage.iter().all(|weight| *weight > 0.0));
            }
        }
    }
}
