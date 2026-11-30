//! The **`AutoencoderKLWan`** (z48, `is_residual`) encoder/decoder — delegated to the shared
//! [`WanCausal3d`] Candle codec (`WanCausal3dVariant::Wan22`), retaining the z48 free-aware VRAM
//! budget planner and `BoundedDecode` tile-cap policy.

use candle_gen::candle_core::{Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::wan_causal3d::blocks::to_core_error as candle_error;
#[cfg(test)]
use candle_gen::codecs::wan_causal3d::blocks::{preflight_streaming_decode, run_streaming_chunks};
use candle_gen::codecs::wan_causal3d::{WanCausal3d, WanCausal3dConfig};
use candle_gen::gen_core::latent_codec::TilingLaw;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::tiling::{
    TemporalOverlapPolicy, TileCandidates, TilingConfig, VaeTiling,
};
use candle_gen::gen_core::LatentSpace;
#[cfg(test)]
use candle_gen::CandleError;
use candle_gen::{vae_tiling, LatentCodec, LatentDecoder, Result as CResult};

use crate::config::VaeConfig;

pub struct WanVae {
    codec: WanCausal3d,
}

impl WanVae {
    /// Geometry owned by the concrete causal z48 decoder.
    pub const VAE_TILING: VaeTiling = VaeTiling::WAN22;

    pub fn new(cfg: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        Self::new_inner(cfg, vb, false)
    }

    /// Build the z48 VAE with its real causal encoder for Reference/keyframe TI2V conditioning.
    pub fn new_with_encoder(cfg: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        Self::new_inner(cfg, vb, true)
    }

    fn new_inner(cfg: &VaeConfig, vb: VarBuilder, with_encoder: bool) -> Result<Self> {
        let codec_cfg = WanCausal3dConfig::wan22(with_encoder).with_wan22_dims(
            cfg.z_dim,
            cfg.base_dim,
            cfg.num_res_blocks,
            cfg.patch_size,
            cfg.conv_out_channels,
            cfg.out_channels,
        );
        Ok(Self {
            codec: WanCausal3d::from_vb(codec_cfg, vb).map_err(candle_error)?,
        })
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    /// Encode `[B,3,T,H,W]` pixels in `[-1,1]`, with `T = 1 + 4·k`, to normalized z48 latents.
    pub fn encode(&self, video: &Tensor) -> Result<Tensor> {
        self.codec.encode_video(video).map_err(candle_error)
    }

    /// Decode latents `[B,48,T,H,W]` → RGB frames `[B,3, 1+(T-1)·4, 16H, 16W]` in `[-1,1]`.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        self.decode_with_cancel(z, &CancelFlag::default())
            .map_err(candle_error)
    }

    /// Cancellable streaming decode. The flag is checked before every latent-frame decoder pass.
    pub fn decode_with_cancel(&self, z: &Tensor, cancel: &CancelFlag) -> CResult<Tensor> {
        self.codec.decode_video_with_cancel(z, cancel)
    }

    /// Decode with **spatial tiling** for memory-bounded high-resolution video (`cfg`) — the candle
    /// half of sc-7111.
    pub fn decode_tiled(&self, z: &Tensor, cfg: &TilingConfig) -> Result<Tensor> {
        self.decode_tiled_with_cancel(z, cfg, &CancelFlag::default())
            .map_err(candle_error)
    }

    pub fn decode_tiled_with_cancel(
        &self,
        z: &Tensor,
        cfg: &TilingConfig,
        cancel: &CancelFlag,
    ) -> CResult<Tensor> {
        self.codec.decode_video_tiled_with_cancel(z, cfg, cancel)
    }

    /// **Memory-bounded** decode (sc-7111).
    pub fn decode_budgeted(&self, z: &Tensor) -> Result<Tensor> {
        self.decode_budgeted_with_cancel(z, &CancelFlag::default())
            .map_err(candle_error)
    }

    pub fn decode_budgeted_with_cancel(&self, z: &Tensor, cancel: &CancelFlag) -> CResult<Tensor> {
        self.decode_budgeted_with_cancel_and_tile_cap(z, cancel, None)
    }

    /// Budgeted decode with an optional provider-admitted maximum spatial tile edge.
    pub fn decode_budgeted_with_cancel_and_tile_cap(
        &self,
        z: &Tensor,
        cancel: &CancelFlag,
        max_tile_edge: Option<u32>,
    ) -> CResult<Tensor> {
        let (_b, _c, f, h, w) = z.dims5()?;
        let out_f = 1 + (f as i32 - 1) * Self::VAE_TILING.temporal_scale; // causal ×4
        let out_h = h as i32 * Self::VAE_TILING.spatial_scale; // ×16
        let out_w = w as i32 * Self::VAE_TILING.spatial_scale;
        let plan = match max_tile_edge {
            Some(cap) => auto_tiling_budgeted_wan22_capped(out_h, out_w, out_f, cap)?,
            None => auto_tiling_budgeted_wan22(out_h, out_w, out_f)?,
        };
        candle_gen::execution::policy(
            "wan_z48_decode",
            serde_json::json!({"plan": format!("{plan:?}"), "causal_streaming": true}),
        );
        match plan {
            Some(cfg) => self.decode_tiled_with_cancel(z, &cfg, cancel),
            None => self.decode_with_cancel(z, cancel),
        }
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

    fn decode(&self, latents: &Tensor) -> CResult<Tensor> {
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Tensor) -> CResult<Tensor> {
        LatentCodec::encode(&self.codec, image)
    }

    fn encode_tiled(
        &self,
        image: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

impl LatentDecoder for WanVae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Tensor) -> CResult<Tensor> {
        LatentCodec::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Tensor,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        LatentCodec::decode_tiled(self, latents, tiling, cancel)
    }
}

// --- sc-7111 / sc-6894: budgeted z48 vae22 spatial-tiling for the candle decode -------------------
//
// Mirrors the candle LTX half (sc-7076, `candle-gen-ltx::vae`): the shared budgeted-tiling DRIVER +
// budget resolver + selector now live ONCE in `candle_gen::vae_tiling` (sc-9006 / F-026, de-duped from
// the byte-near-identical wan/ltx copies); this module supplies only the wan-specific cost CONSTANTS,
// the spatial-only candidate grid, and the streaming cost model. The tile geometry itself is pure
// gen-core (`gen_core::tiling`), byte-identical to the mlx side.
//
// **Structural difference from mlx-gen-wan** (why this is a spatial-only mirror, not a 1:1 port): the
// candle `decode` STREAMS one latent frame at a time (`WanVae::decode`), so the temporal axis is
// already memory-bounded — peak ≈ one frame's decode, not the whole clip. mlx-gen-wan's single-pass
// decode needed full spatial+temporal budgeted tiling (sc-6894); candle only needs to cap the spike of
// a single **high-resolution frame**, so the candidate grid below carries **no temporal candidates**
// and the cost model's per-tile term is per-output-**pixel** (one streamed frame's activations), not
// per-output-voxel (the whole tile) as in the mlx vae22 model.

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
/// Env override read by the shared [`vae_tiling::free_aware_safe_budget_gib`] resolver.
const WAN22_VAE_BUDGET_ENV: &str = "WAN_VAE_BUDGET_GIB";
/// Fraction of **FREE** VRAM treated as safe (sc-12734). The decode runs *after* the denoise, so the
/// fraction is applied to what the denoise LEFT free (`total − resident`), not `0.85×TOTAL` — see
/// [`wan22_vae_safe_budget_gib`]. The 0.85 headroom itself matches the ltx / seedvr2 convention.
const WAN22_VAE_BUDGET_SAFE_FRAC: f64 = 0.85;
/// Fallback budget when neither the env override nor `nvidia-smi` yields a value.
const WAN22_VAE_DEFAULT_BUDGET_GIB: f64 = 16.0;

// Cost-model constants. **CUDA-CALIBRATED (sc-7148)** — fit from real-weight peak-VRAM anchors measured
// by `tests/vae_decode_sweep.rs` on an RTX PRO 6000 Blackwell (sm_120, CUDA 12.9, f32, device-level
// `nvidia-smi` peak) over real Wan2.2-TI2V-5B z48 weights. The five anchors (output WxHxF / largest
// spatial tile → measured peak):
//   768²×13  single-pass (full 768² frame)  → 29.17 GiB
//   1280²×13 single-pass (full 1280² frame) → 76.46 GiB   (the high-res single-frame spike)
//   1280²×13 tiled 256px                    →  6.30 GiB   (accumulator-dominated)
//   1280²×13 tiled 512px                    → 22.87 GiB
//   1280²×61 tiled 256px                    → 17.21 GiB   (accum ≈149 B/voxel from the out_vox slope)
// Because `decode` STREAMS one latent frame at a time, the per-tile activation spike scales with ONE
// output frame's area (`tile_h·tile_w`), not the whole tile's volume — so the model is `ACCUM·out_vox +
// FRAME·frame_px`. The accumulator term (≈149 B/voxel, far above the mlx z48's 40 — candle's tiled
// decode juggles more full-output buffers: the streaming per-tile `cat` plus the pad-and-accumulate
// blend) and the per-frame term (≈50 000 B/px for a full frame, rising to ≈90 000 B/px for the smaller
// tiles whose per-px decoder overhead amortizes worse) are rounded to the **conservative**
// (over-predicting) side; the model reproduces every anchor at ratio 1.12–1.88× (never under).
// sc-12474 removed the pad-to-full tile transients. We intentionally retain these pre-change
// constants as conservative upper bounds: slice accumulation cannot raise the measured peak, and the
// anchor regression below still proves that the selector does not under-predict any calibrated row.
//
// **The old placeholders (40 / 12 000) badly UNDER-predicted** — they forecast ~18 GiB for the 1280²
// single-frame spike that really peaks 76 GiB, so the selector could have OK'd a single-pass / large
// tile that OOMs. (The story's "even the conservative placeholder never OOMs" assumed the seed
// over-estimated; the CUDA measurement shows it under-estimated by ~4×.) Re-run the sweep after a
// decoder or candle-allocator change. See the `wan22_decode_peak_matches_cuda_anchors` test below.
const WAN22_VAE_ACCUM_BYTES_PER_VOXEL: u64 = 160;
const WAN22_VAE_FRAME_BYTES_PER_OUT_PX: u64 = 92_000;

/// Candidate spatial tile sizes (output px, multiples of the vae22 ×16 scale, overlap 64). Matches the
/// mlx `VAE22_SPATIAL_PX` grid.
const WAN22_VAE_SPATIAL_PX: [i32; 8] = [768, 640, 512, 448, 384, 320, 256, 192];
/// **No temporal candidates** — the candle decode is already temporally streaming-bounded, so the
/// budgeted selector only ever tiles the spatial axes (see the module note above).
const WAN22_VAE_TEMPORAL_FR: [(i32, i32); 0] = [];

/// Estimated concurrent VRAM peak (GiB) of the streaming z48 vae22 decode while assembling an `out_*`
/// video, the largest spatial tile spanning `tile_h·tile_w` output px. `ACCUM·out_voxels` is the
/// unavoidable full-output accumulator floor; `FRAME·tile_h·tile_w` is one streamed frame's decoder
/// activations (independent of `out_f`/`tile_f` — the temporal axis streams). Single-pass is
/// `tile_* == out_*`; a zero tile yields the accumulator-only floor (the gen-core `budgeted_plan`
/// contract). `tile_f` is unused: the temporal axis is never tiled here.
fn estimated_wan22_decode_peak_gib(
    out_f: i64,
    out_h: i64,
    out_w: i64,
    _tile_f: i64,
    tile_h: i64,
    tile_w: i64,
) -> f64 {
    let out_voxels = (out_f * out_h * out_w) as f64;
    let frame_px = (tile_h * tile_w) as f64;
    (WAN22_VAE_ACCUM_BYTES_PER_VOXEL as f64 * out_voxels
        + WAN22_VAE_FRAME_BYTES_PER_OUT_PX as f64 * frame_px)
        / GIB_F64
}

/// Conservative single-pass causal z48 VAE decode working-set peak in bytes.
///
/// This is the full-output case of the calibrated streaming cost function consumed by the actual
/// budget planner. It excludes DiT and text-encoder composition weights.
pub fn conservative_video_decode_peak_bytes(width: u32, height: u32, frames: u32) -> Option<u64> {
    let frame_pixels = u64::from(width).checked_mul(u64::from(height))?;
    let output_voxels = frame_pixels.checked_mul(u64::from(frames))?;
    if output_voxels == 0 {
        return None;
    }
    WAN22_VAE_ACCUM_BYTES_PER_VOXEL
        .checked_mul(output_voxels)?
        .checked_add(WAN22_VAE_FRAME_BYTES_PER_OUT_PX.checked_mul(frame_pixels)?)
}

/// The safe peak-GiB budget for the z48 vae22 decode tiler — **free-aware** (sc-12734). The decode
/// runs after the denoise, so it budgets against **FREE** VRAM, not `0.85×TOTAL`; over-budgeting on
/// top of the resident weights + cudarc pool is exactly what drove the q8 / i2v-q4 OOMs into the
/// decode. Resolved in order: `WAN_VAE_BUDGET_GIB` env override (positive float — the deterministic
/// injection point for the worker/tests) → **free** VRAM × `WAN22_VAE_BUDGET_SAFE_FRAC` (via the live
/// trusted-path `nvidia-smi memory.free` probe of the render's PINNED device
/// [`candle_gen::gpu::nvidia_smi_rendered_free_gib`] — `total − used` on Candle's `cuda:0`, NOT the min
/// across all GPUs, so a busy co-tenant card can't poison it (sc-13298); an absolute System32/CUDA_PATH
/// binary, never a bare `PATH` lookup; sc-9014 / F-030) → `WAN22_VAE_DEFAULT_BUDGET_GIB`.
///
/// Blast radius: this opts the Wan tiler into the free-aware sibling resolver; the LTX tiler keeps the
/// total-based [`vae_tiling::safe_budget_gib`] unchanged.
pub fn wan22_vae_safe_budget_gib() -> f64 {
    vae_tiling::free_aware_safe_budget_gib(
        WAN22_VAE_BUDGET_ENV,
        WAN22_VAE_BUDGET_SAFE_FRAC,
        WAN22_VAE_DEFAULT_BUDGET_GIB,
    )
}

/// **Memory-budgeted** spatial tiling for the z48 vae22 decode — routes the shared `budgeted_plan`
/// selector through the vae22 cost model. Caller passes the **output** dims. `Ok(None)` → a single
/// high-res frame already fits (streaming single-pass); `Ok(Some)` → the largest spatial tile that
/// fits; `Err` → a catchable over-budget signal returned before the decode (not an OOM).
pub fn auto_tiling_budgeted_wan22(
    height: i32,
    width: i32,
    out_frames: i32,
) -> Result<Option<TilingConfig>> {
    plan_wan22_tiling(height, width, out_frames, wan22_vae_safe_budget_gib())
}

/// Live-budgeted selector for an admitted rung-2 maximum tile edge. Unlike the legacy automatic
/// path, the selected path cannot return a single-pass plan: every advertised edge is below Wan's
/// minimum output side, and the full-frame cost is made ineligible while the ordinary candidate
/// costs and accumulator floor remain unchanged.
pub fn auto_tiling_budgeted_wan22_capped(
    height: i32,
    width: i32,
    out_frames: i32,
    max_tile_edge: u32,
) -> Result<Option<TilingConfig>> {
    plan_wan22_tiling_capped(
        height,
        width,
        out_frames,
        wan22_vae_safe_budget_gib(),
        max_tile_edge,
    )
}

/// Pure vae22 spatial tile selector (the `safe_gib` ceiling injected so it is unit-testable without a
/// GPU). Supplies the vae22 candidate grid + cost model to the shared [`budgeted_plan`]; same
/// `Ok(None)` / `Ok(Some)` / catchable-`Err` contract as the LTX half.
fn plan_wan22_tiling(
    height: i32,
    width: i32,
    out_frames: i32,
    safe_gib: f64,
) -> Result<Option<TilingConfig>> {
    // Shared budgeted selector + error mapping (sc-9006 / F-026); wan-specific: the spatial-only
    // candidate grid (no temporal candidates — `decode` streams temporally) and the streaming
    // cost model `estimated_wan22_decode_peak_gib`.
    let candidates = TileCandidates {
        spatial_px: &WAN22_VAE_SPATIAL_PX,
        spatial_overlap_px: 64,
        temporal: &WAN22_VAE_TEMPORAL_FR,
        temporal_overlap_policy: TemporalOverlapPolicy::Candidate,
    };
    vae_tiling::plan_tiling(
        "wan z48 vae22 decode",
        WanVae::VAE_TILING,
        height,
        width,
        out_frames,
        safe_gib,
        candidates,
        estimated_wan22_decode_peak_gib,
    )
}

fn plan_wan22_tiling_capped(
    height: i32,
    width: i32,
    out_frames: i32,
    safe_gib: f64,
    max_tile_edge: u32,
) -> Result<Option<TilingConfig>> {
    let max_tile_edge = i32::try_from(max_tile_edge).map_err(|_| {
        candle_gen::candle_core::Error::Msg("wan z48 decode tile cap exceeds i32".into())
    })?;
    let spatial = WAN22_VAE_SPATIAL_PX
        .into_iter()
        .filter(|&edge| edge <= max_tile_edge)
        .collect::<Vec<_>>();
    if spatial.is_empty() {
        candle_gen::candle_core::bail!(
            "wan z48 vae22 decode: tile cap {max_tile_edge} is below the smallest production candidate"
        );
    }
    let candidates = TileCandidates {
        spatial_px: &spatial,
        spatial_overlap_px: 64,
        temporal: &WAN22_VAE_TEMPORAL_FR,
        temporal_overlap_policy: TemporalOverlapPolicy::Candidate,
    };
    let result = vae_tiling::plan_tiling(
        "wan z48 vae22 decode",
        WanVae::VAE_TILING,
        height,
        width,
        out_frames,
        safe_gib,
        candidates,
        |out_f, out_h, out_w, tile_f, tile_h, tile_w| {
            if tile_h >= out_h && tile_w >= out_w {
                f64::INFINITY
            } else {
                estimated_wan22_decode_peak_gib(out_f, out_h, out_w, tile_f, tile_h, tile_w)
            }
        },
    )?;
    result.map(Some).ok_or_else(|| {
        candle_gen::candle_core::Error::Msg(
            "wan z48 vae22 decode: selected bounded decode unexpectedly resolved to single pass"
                .into(),
        )
    })
}

#[cfg(test)]
mod encoder_tests {
    use candle_gen::candle_core::{Device, Result, Tensor};
    use candle_gen::codecs::wan_causal3d::{AvgDown3d as AvgDown, WanCausal3d};

    #[test]
    fn z48_patchify_matches_mlx_channel_r_q_order() -> Result<()> {
        let device = Device::Cpu;
        let video = Tensor::from_vec(vec![0f32, 1.0, 2.0, 3.0], (1, 1, 1, 2, 2), &device)?;
        let patchified = WanCausal3d::patchify_encoder_input(&video, 2)
            .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
        assert_eq!(patchified.dims(), &[1, 4, 1, 1, 1]);
        assert_eq!(
            patchified.flatten_all()?.to_vec1::<f32>()?,
            vec![0.0, 2.0, 1.0, 3.0]
        );
        Ok(())
    }

    #[test]
    fn z48_residual_down_shortcut_applies_causal_temporal_padding() -> Result<()> {
        let device = Device::Cpu;
        let input = Tensor::from_vec(
            (0..12).map(|v| v as f32).collect(),
            (1, 1, 3, 2, 2),
            &device,
        )?;
        let output = AvgDown::new(1, 1, 2, 2).forward(&input)?;
        assert_eq!(output.dims(), &[1, 1, 2, 1, 1]);
        // Leading zero-frame + frame 0, then frames 1+2; each output averages a 2x2x2 block.
        assert_eq!(output.flatten_all()?.to_vec1::<f32>()?, vec![0.75, 7.5]);
        Ok(())
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn public_decode_peak_is_the_planners_full_output_case() {
        assert_eq!(
            conservative_video_decode_peak_bytes(64, 64, 9),
            Some(382_730_240)
        );
        assert_eq!(conservative_video_decode_peak_bytes(64, 0, 9), None);
        assert_eq!(
            conservative_video_decode_peak_bytes(u32::MAX, u32::MAX, u32::MAX),
            None
        );
    }

    #[test]
    fn selected_decode_cap_forces_tiling_and_intersects_the_live_budget() {
        let generous = plan_wan22_tiling_capped(480, 832, 81, 100.0, 448)
            .unwrap()
            .expect("selected bounded decode must not fall through to single pass");
        assert_eq!(generous.spatial.unwrap().tile_px, 448);

        let tighter = plan_wan22_tiling_capped(480, 832, 81, 18.0, 448)
            .unwrap()
            .expect("a smaller candidate must satisfy the tighter live budget");
        assert!(tighter.spatial.unwrap().tile_px < 448);

        let selected_256 = plan_wan22_tiling_capped(480, 832, 81, 100.0, 256)
            .unwrap()
            .expect("the selected cap must constrain the candidate grid");
        assert_eq!(selected_256.spatial.unwrap().tile_px, 256);
    }
    use std::cell::Cell;

    #[test]
    fn compatibility_error_bridge_keeps_geometry_refusal_details() {
        let bridged = candle_error(CandleError::GeometryRefused {
            reason: "requested geometry is not feasible".to_owned(),
            requested_width: 1536,
            requested_height: 1024,
            alternative: None,
        });
        let message = bridged.to_string();

        assert!(message.contains("requested geometry is not feasible"));
        assert!(message.contains("1536x1024"));
        assert!(message.contains("verified alternative: None"));
    }

    #[test]
    fn compatibility_error_bridge_aborts_on_process_poison() {
        const CHILD: &str = "SCENEWORKS_WAN_POISON_BRIDGE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let _ = candle_error(CandleError::ProcessPoisoned("device context lost".into()));
            std::process::exit(101);
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "vae::budget_tests::compatibility_error_bridge_aborts_on_process_poison",
            ])
            .env(CHILD, "1")
            .status()
            .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(status.signal(), Some(6), "expected SIGABRT, got {status}");
        }
        #[cfg(not(unix))]
        {
            assert!(!status.success());
            assert_ne!(status.code(), Some(101), "the bridge returned or panicked");
        }
    }

    #[test]
    fn streaming_driver_cancels_between_chunks_and_cleans_up() {
        let cancel = CancelFlag::new();
        let decoded = Cell::new(0usize);
        let resets = Cell::new(0usize);
        let result = run_streaming_chunks(
            4,
            &cancel,
            |i| {
                decoded.set(decoded.get() + 1);
                if i == 0 {
                    cancel.cancel();
                }
                Ok(i)
            },
            || resets.set(resets.get() + 1),
        );
        assert!(matches!(result, Err(CandleError::Canceled)));
        assert_eq!(decoded.get(), 1, "cancel must stop before the second chunk");
        assert_eq!(
            resets.get(),
            2,
            "caches reset before and after cancellation"
        );

        let before_decode = CancelFlag::new();
        let on_progress = |progress| {
            if matches!(progress, candle_gen::gen_core::Progress::Decoding) {
                before_decode.cancel();
            }
        };
        on_progress(candle_gen::gen_core::Progress::Decoding);
        decoded.set(0);
        resets.set(0);
        let result = preflight_streaming_decode(&before_decode, || resets.set(resets.get() + 1));
        assert!(matches!(result, Err(CandleError::Canceled)));
        assert_eq!(decoded.get(), 0, "pre-decode cancel must skip frame zero");
        assert_eq!(resets.get(), 1, "preflight cancellation must reset caches");
    }

    #[test]
    fn streaming_driver_preserves_noncancel_output_and_cleans_errors() {
        let resets = Cell::new(0usize);
        let chunks = run_streaming_chunks(
            3,
            &CancelFlag::default(),
            |i| Ok(i * 2),
            || resets.set(resets.get() + 1),
        )
        .unwrap();
        assert_eq!(chunks, vec![0, 2, 4]);
        assert_eq!(resets.get(), 2);

        resets.set(0);
        let result = run_streaming_chunks::<usize>(
            3,
            &CancelFlag::default(),
            |i| {
                if i == 1 {
                    Err(CandleError::Msg("decode failed".into()))
                } else {
                    Ok(i)
                }
            },
            || resets.set(resets.get() + 1),
        );
        assert!(matches!(result, Err(CandleError::Msg(_))));
        assert_eq!(resets.get(), 2, "caches reset after decoder errors too");
    }

    #[test]
    fn wan22_tiling_single_pass_when_small() {
        // A short, low-res clip fits a single streaming decode → no tiling.
        assert!(plan_wan22_tiling(256, 256, 25, 60.0).unwrap().is_none());
    }

    #[test]
    fn wan22_tiling_bounds_high_res_frame_peak() {
        // A 1280×1280 frame's single-pass activation spike (~76 GiB measured) blows a 48 GiB-class
        // budget; the selector must tile spatially and keep the recomputed peak under the safe ceiling
        // (bounded/catchable). 48 GiB (not 24) because the CUDA-calibrated accumulator floor for a
        // 1280²×97 video is ~24 GiB on its own — a 24 GiB tier genuinely cannot assemble it (the model
        // correctly returns AccumulatorsExceedBudget there; see the unfittable test).
        let safe = 48.0 * 0.85;
        let cfg = plan_wan22_tiling(1280, 1280, 97, safe)
            .unwrap()
            .expect("high-res frame must tile spatially");
        // Spatial-only: the selector never tiles the temporal axis here.
        assert!(cfg.spatial.is_some(), "expected a spatial tile");
        assert!(
            cfg.temporal.is_none(),
            "candle decode streams temporally — no temporal tiling"
        );
        let th = cfg
            .spatial
            .map(|s| (s.tile_px as i64).min(1280))
            .unwrap_or(1280);
        let peak = estimated_wan22_decode_peak_gib(97, 1280, 1280, 97, th, th);
        assert!(peak <= safe, "chosen peak {peak:.1} over safe {safe:.1}");
    }

    #[test]
    fn wan22_tiling_errors_when_unfittable() {
        // 4K × 257 frames under 8 GiB: the output accumulators alone blow it → catchable, not an OOM.
        assert!(plan_wan22_tiling(2160, 3840, 257, 8.0).is_err());
    }

    #[test]
    fn wan22_budget_env_override_wins() {
        // The deterministic injection point the worker/tests use. (Set/clear in-process.)
        std::env::set_var("WAN_VAE_BUDGET_GIB", "42.5");
        assert_eq!(wan22_vae_safe_budget_gib(), 42.5);
        std::env::remove_var("WAN_VAE_BUDGET_GIB");
    }

    #[test]
    fn wan22_free_aware_budget_picks_smaller_tile_than_total() {
        // sc-12734 core AC: with N GB left resident by the denoise, the FREE-aware budget picks a
        // strictly smaller decode tile than `0.85×TOTAL` would. Same 96 GiB card, same 1280²×49 clip.
        let total = 96.0;
        let frac = WAN22_VAE_BUDGET_SAFE_FRAC; // 0.85
        let resident = 60.0; // weights + cudarc pool the denoise left resident

        // What the OLD total-based budget resolves to (== safe_budget_gib on a GPU box): total × frac.
        let total_budget = total * frac;
        // The NEW free-aware budget: (total − resident) × frac, via the shared pure helper.
        let free_budget = vae_tiling::free_aware_budget_gib(total - resident, frac);
        assert!(
            free_budget < total_budget,
            "resident weights must shrink the budget: free {free_budget:.1} !< total {total_budget:.1}"
        );

        let big = plan_wan22_tiling(1280, 1280, 49, total_budget)
            .unwrap()
            .expect("total-based budget still tiles this high-res frame")
            .spatial
            .expect("spatial tile")
            .tile_px;
        let small = plan_wan22_tiling(1280, 1280, 49, free_budget)
            .unwrap()
            .expect("free-aware budget tiles")
            .spatial
            .expect("spatial tile")
            .tile_px;
        assert!(
            small < big,
            "free-aware selection must pick a strictly smaller tile: {small} !< {big}"
        );
        // …but NO smaller than needed: it takes the largest tile that fits, not the floor candidate
        // (budgeted_plan never over-tiles past the speed cliff).
        let smallest_candidate = *WAN22_VAE_SPATIAL_PX.last().unwrap();
        assert!(
            small > smallest_candidate,
            "must not over-tile to the smallest candidate {smallest_candidate} when a larger tile fits"
        );
    }

    #[test]
    fn wan22_free_aware_budget_respects_accumulator_floor() {
        // If the denoise leaves so little free that even the full-output accumulator floor won't fit,
        // the tiler returns a catchable Err (AccumulatorsExceedBudget) rather than tiling BELOW the
        // floor into a guaranteed OOM. 1280²×49's accumulator floor is ~12 GiB; a ~6.8 GiB free budget
        // (8 GiB free × 0.85) is under it.
        let tiny_free = vae_tiling::free_aware_budget_gib(8.0, WAN22_VAE_BUDGET_SAFE_FRAC);
        assert!(
            plan_wan22_tiling(1280, 1280, 49, tiny_free).is_err(),
            "a below-floor free budget must be a catchable Err, not a sub-floor tile"
        );
    }

    /// sc-7148: the calibrated streaming cost model must stay **conservative** against the real CUDA
    /// peak-VRAM anchors (RTX PRO 6000 Blackwell, sm_120, f32, real Wan2.2-TI2V-5B z48 weights) it was
    /// fit from — `estimated ≥ measured` for every anchor (never under-predict ⇒ the selector never OKs
    /// a tile / single-pass that OOMs), and not absurdly over (≤ 2.5×). Regenerate with `cargo test -p
    /// candle-gen-wan --features cuda --release --test integration -- vae_decode_sweep:: --ignored
    /// --nocapture` after a decoder or candle-allocator change.
    #[test]
    fn wan22_decode_peak_matches_cuda_anchors() {
        // (out_f, out_h, out_w, tile_h, tile_w, measured_peak_gib). `tile_f` is unused by the streaming
        // model (passed as out_f). Single-pass ⇒ tile == out (the full-frame spike).
        let anchors: [(i64, i64, i64, i64, i64, f64); 5] = [
            (13, 768, 768, 768, 768, 29.1748),
            (13, 1280, 1280, 1280, 1280, 76.4561),
            (13, 1280, 1280, 256, 256, 6.2998),
            (13, 1280, 1280, 512, 512, 22.8672),
            (61, 1280, 1280, 256, 256, 17.2109),
        ];
        for (of, oh, ow, th, tw, measured) in anchors {
            let est = estimated_wan22_decode_peak_gib(of, oh, ow, of, th, tw);
            assert!(
                est >= measured,
                "under-predicts {ow}x{oh}x{of} tile {tw}x{th}: est {est:.2} < measured {measured:.2} GiB"
            );
            assert!(
                est <= measured * 2.5,
                "over-predicts {ow}x{oh}x{of} tile {tw}x{th}: est {est:.2} > 2.5x measured {measured:.2} GiB"
            );
        }
    }
}

#[cfg(test)]
mod norm_tests {
    //! sc-12818: `ChanNorm` (the shared channel-L2 norm) reduces in f32 so it stays stable under the
    //! A14B's bf16 z16 VAE, applying the per-position scalar back in the working dtype (so the bf16
    //! activation stays bf16). These pin (a) the f32-reduction keeps a bf16 forward close to the f32
    //! reference over a wide channel count, and (b) the forward preserves the input activation dtype.
    //! candle's CPU backend has bf16 *storage* + elementwise/reductions (only matmul/conv are missing),
    //! so both run on CPU.
    use candle_gen::candle_core::{DType, Device, Result, Tensor};
    use candle_gen::candle_nn::VarBuilder;
    use candle_gen::codecs::wan_causal3d::{ChanNorm, ChanNormStyle};
    use std::collections::HashMap;

    fn build(gamma: &Tensor, c: usize, dt: DType, dev: &Device) -> Result<ChanNorm> {
        let mut map = HashMap::new();
        map.insert("gamma".to_string(), gamma.to_dtype(dt)?);
        ChanNorm::load(
            c,
            ChanNormStyle::WanClamped,
            VarBuilder::from_tensors(map, dt, dev),
        )
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn chan_norm_bf16_stays_close_to_f32_and_preserves_dtype() -> Result<()> {
        let dev = Device::Cpu;
        let c = 384usize; // the z16 mid width — a wide channel-L2 where a naive bf16 sum would drift
        let gamma = Tensor::randn(0f32, 1.0, c, &dev)?;
        let x = Tensor::randn(0f32, 1.0, (1, c, 1, 4, 4), &dev)?;

        let out_f32 = build(&gamma, c, DType::F32, &dev)?.forward(&x)?;
        let out_bf16 = build(&gamma, c, DType::BF16, &dev)?.forward(&x.to_dtype(DType::BF16)?)?;

        // The bf16 forward keeps a bf16 activation (the VRAM win — only the reduction transits f32).
        assert_eq!(
            out_bf16.dtype(),
            DType::BF16,
            "bf16 input must yield a bf16 activation"
        );

        let a = out_f32.flatten_all()?.to_vec1::<f32>()?;
        let b = out_bf16
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_rel = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs() / x.abs().max(1e-2))
            .fold(0f32, f32::max);
        // bf16 has ~7 mantissa bits ⇒ ~1% per-element rounding; the f32 channel-L2 reduction keeps the
        // whole norm well inside a loose 5% band (a naive bf16 sum over 384 channels would blow this).
        assert!(
            max_rel < 0.05,
            "bf16 ChanNorm drifted from the f32 reference: max relative diff {max_rel}"
        );
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::norm_tests::chan_norm_bf16_stays_close_to_f32_and_preserves_dtype");
        Ok(())
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn chan_norm_f32_forward_is_unchanged() -> Result<()> {
        // The f32 path must be byte-for-byte what it always was (the z48 5B decode still runs f32): the
        // two `to_dtype(F32)` casts collapse to identity, so recompute the exact pre-sc-12818 formula
        // and require bit-equality.
        let dev = Device::Cpu;
        let c = 96usize;
        let gamma = Tensor::randn(0f32, 1.0, c, &dev)?;
        let x = Tensor::randn(0f32, 1.0, (1, c, 2, 3, 3), &dev)?;
        let cn = build(&gamma, c, DType::F32, &dev)?;
        let got = cn.forward(&x)?;

        // The exact pre-change reduction: x.sqr().sum_keepdim(1).sqrt().clamp(1e-12, 1e30).
        let l2 = x.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12, 1e30)?;
        let normed = (x.broadcast_div(&l2)? * (c as f64).sqrt())?;
        let expected = normed.broadcast_mul(&gamma.reshape((1, c, 1, 1, 1))?)?;

        let g = got.flatten_all()?.to_vec1::<f32>()?;
        let e = expected.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(
            g, e,
            "the f32 ChanNorm forward must be bit-identical to pre-sc-12818"
        );
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED vae::norm_tests::chan_norm_f32_forward_is_unchanged"
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod fused_norm_silu_pad_tests {
    //! SW-6133: the fused norm + SiLU + causal pad inside a real Wan `Resnet` (two `ChanNorm →
    //! SiLU → CausalConv3d` sites plus a 1×1 shortcut) on synthetic weights, on CUDA, streamed one
    //! frame at a time through the `feat_cache` exactly as the decode runs it. Model work (learned
    //! module forwards): `#[ignore]`d and registered as explicit model proofs.
    //!
    //! Criteria: f32 fused vs op chain rel-L2 <= 1e-5 (the convs are bit-identical given identical
    //! inputs; only the norm's `Σ x²` order differs); bf16 fused no worse than the bf16 chain against
    //! the f32 block (rel-L2 within 1.05x + 1e-4) — the fused kernel rounds once, the chain after
    //! every op; mixed fused / reference chunks share one cache; a wrong-side pad fails.
    use crate::conv3d::{set_mutate_pad_side_for_test, Ctx};
    use candle_gen::candle_core::{DType, Device, Result, Tensor};
    use candle_gen::candle_nn::VarBuilder;
    use candle_gen::codecs::wan_causal3d::WanResnet3d as Resnet;
    use candle_gen::fused_path::media_fused_policy_guard;
    use candle_gen::vae_norm_silu_pad::VAE_NORM_SILU_PAD_PATH;
    use std::collections::HashMap;

    fn weights(in_c: usize, out_c: usize) -> Result<HashMap<String, Tensor>> {
        let cpu = Device::Cpu;
        let mut m = HashMap::new();
        let mut put = |k: &str, shape: &[usize], mean: f32, std: f32| -> Result<()> {
            m.insert(k.to_string(), Tensor::randn(mean, std, shape, &cpu)?);
            Ok(())
        };
        put("norm1.gamma", &[in_c], 1.0, 0.2)?;
        put(
            "conv1.weight",
            &[out_c, in_c, 3, 3, 3],
            0.0,
            0.5 / ((in_c * 27) as f32).sqrt(),
        )?;
        put("conv1.bias", &[out_c], 0.0, 0.02)?;
        put("norm2.gamma", &[out_c], 1.0, 0.2)?;
        put(
            "conv2.weight",
            &[out_c, out_c, 3, 3, 3],
            0.0,
            0.5 / ((out_c * 27) as f32).sqrt(),
        )?;
        put("conv2.bias", &[out_c], 0.0, 0.02)?;
        if in_c != out_c {
            put(
                "conv_shortcut.weight",
                &[out_c, in_c, 1, 1, 1],
                0.0,
                1.0 / (in_c as f32).sqrt(),
            )?;
            put("conv_shortcut.bias", &[out_c], 0.0, 0.02)?;
        }
        Ok(m)
    }

    fn resnet(
        w: &HashMap<String, Tensor>,
        in_c: usize,
        out_c: usize,
        dt: DType,
        dev: &Device,
    ) -> Result<Resnet> {
        let on_dev = w
            .iter()
            .map(|(k, t)| Ok((k.clone(), t.to_device(dev)?.to_dtype(dt)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        Resnet::load(in_c, out_c, true, VarBuilder::from_tensors(on_dev, dt, dev))
    }

    /// Stream `x` one frame at a time; `fused[f]` picks frame `f`'s path.
    fn stream(r: &Resnet, x: &Tensor, fused: impl Fn(usize) -> bool) -> Result<Tensor> {
        r.reset_cache();
        let t = x.dim(2)?;
        let mut out = Vec::with_capacity(t);
        for f in 0..t {
            let _kernel = VAE_NORM_SILU_PAD_PATH.guard(Some(fused(f)));
            let xf = x.narrow(2, f, 1)?.contiguous()?;
            out.push(r.forward(&xf, &Ctx::streaming(f == 0))?);
        }
        r.reset_cache();
        Tensor::cat(&out, 2)?.to_dtype(DType::F32)
    }

    fn rel_l2(a: &Tensor, b: &Tensor) -> Result<f32> {
        let num = (a - b)?.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        let den = b.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        Ok(num / den.max(f32::MIN_POSITIVE))
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_resnet_streaming_fused_norm_silu_pad_matches_op_chain() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let _media = media_fused_policy_guard(Some(true));
        for (in_c, out_c, h, w) in [(96usize, 192usize, 24usize, 40usize), (192, 192, 18, 30)] {
            let wts = weights(in_c, out_c)?;
            let t = 5;
            let x = (Tensor::randn(0f32, 1.0, (1, in_c, t, h, w), &dev)? * 2.0)?;
            let r32 = resnet(&wts, in_c, out_c, DType::F32, &dev)?;

            let before = VAE_NORM_SILU_PAD_PATH.thread_counts();
            let reference = stream(&r32, &x, |_| false)?;
            let mid = VAE_NORM_SILU_PAD_PATH.thread_counts();
            let fused = __model_proof_output!(stream(&r32, &x, |_| true))?;
            let after = VAE_NORM_SILU_PAD_PATH.thread_counts();
            let (off, on) = (mid.since(&before), after.since(&mid));
            assert_eq!(off.reference_for("disabled"), 2 * t as u64, "{off}");
            assert_eq!((on.fused, on.reference_total()), (2 * t as u64, 0), "{on}");
            let rel = rel_l2(&fused, &reference)?;
            assert!(
                rel <= 1e-5,
                "f32 {in_c}->{out_c}: fused vs op chain rel-L2 {rel:e}"
            );

            // Cache interop: frames 0..2 fused, the rest on the op chain (and the reverse).
            let mixed = stream(&r32, &x, |f| f < 2)?;
            let rel_mixed = rel_l2(&mixed, &reference)?;
            assert!(
                rel_mixed <= 1e-5,
                "mixed fused->reference rel-L2 {rel_mixed:e}"
            );
            let mixed = stream(&r32, &x, |f| f >= 2)?;
            let rel_mixed_rev = rel_l2(&mixed, &reference)?;
            assert!(
                rel_mixed_rev <= 1e-5,
                "mixed reference->fused rel-L2 {rel_mixed_rev:e}"
            );

            // The causal identity holds on the fused path too: one single pass over all frames.
            let single = {
                let _kernel = VAE_NORM_SILU_PAD_PATH.guard(Some(true));
                r32.reset_cache();
                r32.forward(&x, &Ctx::single_pass())?.to_dtype(DType::F32)?
            };
            let rel_single = rel_l2(&single, &reference)?;
            assert!(
                rel_single <= 1e-5,
                "fused single pass vs streamed op chain {rel_single:e}"
            );

            // Mutation: the zero pad on the wrong temporal side must fail parity.
            set_mutate_pad_side_for_test(true);
            let mutated = stream(&r32, &x, |_| true);
            set_mutate_pad_side_for_test(false);
            let rel_mut = rel_l2(&mutated?, &reference)?;
            assert!(
                rel_mut > 1e-2,
                "a wrong-side causal pad passed parity ({rel_mut:e})"
            );

            // bf16 (the A14B z16 VAE dtype): no worse than the bf16 op chain vs the f32 block.
            let r16 = resnet(&wts, in_c, out_c, DType::BF16, &dev)?;
            let xb = x.to_dtype(DType::BF16)?;
            let oracle = stream(&r32, &xb.to_dtype(DType::F32)?, |_| false)?;
            let chain16 = rel_l2(&stream(&r16, &xb, |_| false)?, &oracle)?;
            let fused16 = rel_l2(&stream(&r16, &xb, |_| true)?, &oracle)?;
            println!(
                "resnet {in_c}->{out_c} {h}x{w} T{t}: f32 fused rel-L2 {rel:.3e} (mixed {rel_mixed:.3e} / \
                 {rel_mixed_rev:.3e}, single pass {rel_single:.3e}, wrong-side pad {rel_mut:.3e}); bf16 vs \
                 f32 block: fused {fused16:.3e}, op chain {chain16:.3e}"
            );
            assert!(
                fused16 <= 1.05 * chain16 + 1e-4,
                "bf16 fused rel-L2 {fused16:e} vs op chain {chain16:e}"
            );
        }
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae::fused_norm_silu_pad_tests::cuda_resnet_streaming_fused_norm_silu_pad_matches_op_chain");
        Ok(())
    }
}
