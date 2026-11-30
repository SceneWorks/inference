//! The **Wan 2.1 `AutoencoderKLWan`** (z16, stride 4×8×8) — the temporal VAE used by **both** A14B
//! MoE variants (`wan2_2_t2v_14b` / `wan2_2_i2v_14b`, `wan_vace`, `bernini`, `scail2`). Delegates
//! the neural model and causal streaming runtime to the shared [`WanCausal3d`] codec while retaining
//! the z16 free-aware VRAM budget planner and `BoundedDecode` tile-cap policy.

use candle_gen::candle_core::{DType, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::wan_causal3d::{
    to_core_error as candle_error, WanCausal3d, WanCausal3dConfig,
};
use candle_gen::gen_core::latent_codec::{TilingLaw, WAN_VAE16_CAUSAL_TILING_LAW};
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::tiling::{
    SpatialTiling, TemporalOverlapPolicy, TileCandidates, TilingConfig, VaeTiling,
};
use candle_gen::gen_core::LatentSpace;
use candle_gen::{vae_tiling, LatentCodec, LatentDecoder, Result as CResult};

use crate::config::Vae16Config;

/// Reject a conditioning-video temporal length the chunked causal encode cannot consume without
/// dropping frames (F-126, sc-11220). The encode reads frame 0 alone then 4-frame chunks, i.e.
/// exactly `1 + 4·k` frames; any other `t` leaves the trailing `(t - 1) % 4` frames unencoded.
#[cfg_attr(not(test), allow(dead_code))]
fn require_aligned_encode_frames(t: usize) -> Result<()> {
    WanCausal3d::require_aligned_encode_frames(t)
}

/// The Wan 2.1 z16 VAE: a decoder (always) plus an optional encoder (I2V conditioning), with
/// per-channel latent normalization, backed by [`WanCausal3d`].
pub struct WanVae16 {
    codec: WanCausal3d,
}

impl WanVae16 {
    /// Geometry owned by the concrete causal z16 decoder (`WAN_VAE16_CAUSAL_TILING_LAW`).
    pub const VAE_TILING: VaeTiling = match WAN_VAE16_CAUSAL_TILING_LAW.to_vae_tiling() {
        Some(tiling) => tiling,
        None => panic!("WAN_VAE16_CAUSAL_TILING_LAW must define VaeTiling"),
    };

    /// Build a **decode-only** z16 VAE from a diffusers `vae/` snapshot (T2V — no I2V conditioning).
    pub fn new(cfg: &Vae16Config, vb: VarBuilder) -> Result<Self> {
        Self::build(cfg, vb, false)
    }

    /// Build a z16 VAE **with the encoder** (I2V — the conditioning image's first-frame latent).
    pub fn new_with_encoder(cfg: &Vae16Config, vb: VarBuilder) -> Result<Self> {
        Self::build(cfg, vb, true)
    }

    fn build(cfg: &Vae16Config, vb: VarBuilder, with_encoder: bool) -> Result<Self> {
        let codec_cfg = WanCausal3dConfig::wan21(with_encoder).with_wan21_dims(
            cfg.z_dim,
            cfg.base_dim,
            cfg.num_res_blocks,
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

    /// The dtype the VAE weights loaded at (and the decode runs in) — **bf16** for the A14B (sc-12818),
    /// f32 for the CPU/test path.
    pub fn dtype(&self) -> DType {
        self.codec.dtype()
    }

    /// Decode latents `[B,16,T,H,W]` → RGB frames `[B,3, 1+(T-1)·4, 8H, 8W]` in `[-1,1]`.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        self.decode_with_cancel(z, &CancelFlag::default())
            .map_err(candle_error)
    }

    /// Cancellable streaming decode. The flag is checked before every latent-frame decoder pass.
    pub fn decode_with_cancel(&self, z: &Tensor, cancel: &CancelFlag) -> CResult<Tensor> {
        self.codec.decode_video_with_cancel(z, cancel)
    }

    /// Decode with **spatial tiling** for the memory-bounded A14B decode (sc-12758).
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

    /// **Free-aware budgeted** decode (sc-12758).
    pub fn decode_budgeted(&self, z: &Tensor) -> Result<Tensor> {
        self.decode_budgeted_with_cancel(z, &CancelFlag::default())
            .map_err(candle_error)
    }

    pub fn decode_budgeted_with_cancel(&self, z: &Tensor, cancel: &CancelFlag) -> CResult<Tensor> {
        self.decode_budgeted_with_cancel_and_tile_cap(z, cancel, None)
    }

    /// Budgeted z16 decode intersected with a provider-selected maximum spatial tile edge.
    pub fn decode_budgeted_with_cancel_and_tile_cap(
        &self,
        z: &Tensor,
        cancel: &CancelFlag,
        max_tile_edge: Option<u32>,
    ) -> CResult<Tensor> {
        let (_b, _c, f, h, w) = z.dims5()?;
        let out_f = 1 + (f as i32 - 1) * Self::VAE_TILING.temporal_scale;
        let out_h = h as i32 * Self::VAE_TILING.spatial_scale;
        let out_w = w as i32 * Self::VAE_TILING.spatial_scale;
        let plan = wan_z16_decode_plan(out_h, out_w, out_f, max_tile_edge)?;
        candle_gen::execution::policy(
            "wan_z16_decode",
            serde_json::json!({"plan": format!("{plan:?}"), "causal_streaming": true}),
        );
        match plan {
            Some(cfg) => self.decode_tiled_with_cancel(z, &cfg, cancel),
            None => self.decode_with_cancel(z, cancel),
        }
    }

    /// Encode a conditioning video `[B,3,T,H,W]` (`T = 1 + 4·k`, values in `[-1,1]`) → normalized
    /// latent `[B,16,T_lat,H/8,W/8]`.
    pub fn encode(&self, video: &Tensor) -> Result<Tensor> {
        self.codec.encode_video(video).map_err(candle_error)
    }
}

impl AsRef<WanCausal3d> for WanVae16 {
    fn as_ref(&self) -> &WanCausal3d {
        &self.codec
    }
}

impl LatentCodec for WanVae16 {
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

impl LatentDecoder for WanVae16 {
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

// --- sc-12758: free-aware budgeted z16 spatial-tiling for the A14B decode ------------------------
//
// **sc-12818 — tiling is NOT the A14B memory lever.** Re-measured with the driver's accurate
// concurrent-live peak (`CU_MEMPOOL_ATTR_USED_MEM_HIGH`, which the nvidia-smi poll under-sampled ~2×),
// the sequential A14B q4 @1280×720/81f decode's true peak was a **FIXED ~30.1 GiB floor, independent of
// the VAE tile budget** (budget 20 → 30.1; budget 10 / 192 px tile → still 30.1) — the floor is the VAE
// weights + the un-tileable f32 decode activations, not something spatial tiling shrinks. The lever that
// lands it under 24 GiB is running the z16 VAE **bf16** (`WanVae16::dtype`), which ~halves that floor.
// This tiling machinery stays as the candle conv2d **im2col-safety** cap (`WAN_Z16_VAE_IM2COL_SAFE_PX`)
// and the big-VRAM correctness bound — not as the 24 GiB fit mechanism.
//
// The z16 twin of the z48 budgeted tiler (`crate::vae`, sc-7111/sc-12734). It reuses the shared
// budgeted-tiling DRIVER + free-aware budget resolver + selector in `candle_gen::vae_tiling`, supplying
// only the **z16-specific** geometry, cost constants, and candidate grid. Two axes make z16 its OWN
// path, not a reuse of the z48 `WAN22` constants (the story's explicit ask):
//   - **×8 spatial** (3 up-stages), not the z48's ×16 (4 up-stages + 2×2 unpatchify): for a given output
//     resolution the z16 latent is 2× larger per side, and the decoder is far narrower (base_dim 96,
//     stage dims ≤384 vs the z48's base 256, ≤1024) — so the per-output-pixel activation is smaller.
//   - **16-ch, non-residual, no patchify** — a different activation profile, so `FRAME` is recalibrated.
//
// **Structural match to z48** (why this is a spatial-only mirror): the candle `decode` STREAMS one
// latent frame at a time, so the temporal axis is already memory-bounded — peak ≈ one frame's decode,
// not the whole clip. So the candidate grid carries **no temporal candidates** and the cost model's
// per-tile term is per-output-**pixel** (one streamed frame's activations), not per-voxel.

/// z16 tiling geometry for the **candle causal streaming decode**: ×8 spatial, ×4 **causal** temporal
/// (`out_f = 1 + (f−1)·4`), `full_res_channels 96` (the materialized full-res res-block width before
/// `conv_out` drops 96→3). Distinct from the shared [`VaeTiling::WAN`], which is the **mlx** z16
/// preset and is **non-causal** (`out_f = f·4`) — the candle decode is causal, so the plan's `out_f`
/// must match `decode`'s frame count. Kept local (not a new `gen_core` preset) to keep this the z16's
/// own path with zero blast radius on the shared contract.
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
/// Env override read by the shared [`vae_tiling::free_aware_safe_budget_gib`] resolver — the SAME
/// deterministic injection point as the z48 tiler (only one Wan VAE runs per process), per sc-12758.
const WAN_Z16_VAE_BUDGET_ENV: &str = "WAN_VAE_BUDGET_GIB";
/// Fraction of **FREE** VRAM treated as safe (sc-12734). The decode runs *after* the denoise (and in
/// the sequential path *after* the experts+TE are offloaded), so the fraction is applied to what is
/// genuinely free (`total − resident`), not `0.85×TOTAL`. 0.85 matches the z48 / ltx / seedvr2 headroom.
const WAN_Z16_VAE_BUDGET_SAFE_FRAC: f64 = 0.85;
/// Fallback budget when neither the env override nor `nvidia-smi` yields a value.
const WAN_Z16_VAE_DEFAULT_BUDGET_GIB: f64 = 16.0;

// Cost-model constants — **CUDA-calibrated (sc-12758)** from real-weight peak-VRAM anchors measured by
// `tests/vae16_decode_sweep.rs` on this RTX PRO 6000 Blackwell (sm_120, CUDA 12.9, f32, device-level
// `nvidia-smi` peak, ~0.8 GB baseline) over the real Wan2.2-T2V-A14B z16 VAE. Anchors (output 1280×720×81
// / largest spatial tile → measured decode peak) — see the `wan_z16_decode_peak_matches_cuda_anchors`
// test:
//   single-pass (full 1280×720 frame) → 48.10 GiB   (the untiled A14B T2V spike; cf. sc-12771's 42 GB
//                                                     render-context delta — the isolated decode peaks higher)
//   tiled 512px                       → 19.82 GiB
//   tiled 256px                       →  5.85 GiB    (accumulator-dominated ⇒ the ACCUM floor)
// Because `decode` STREAMS one latent frame at a time, the per-tile activation spike scales with ONE
// output frame's area (`tile_h·tile_w`), not the whole tile's volume — so the model is `ACCUM·out_vox +
// FRAME·frame_px`. `ACCUM` is the full-output accumulator floor (the shared blend `output`/`weights`
// buffers + the streaming per-tile `cat`); the z16 floor measures ~17 B/voxel (near the naive 3+1-ch f32
// blend buffers) — far below the z48's 160, since the z16 blend holds fewer full-output transients.
// `FRAME` is one full-res z16 frame's decoder activations. The real per-px cost RISES for smaller tiles
// (worse per-px decoder amortization: ~56 kB/px at full-frame, effectively higher tiled), so a single
// linear model cannot be tight on all three anchors — the constants are rounded to the **conservative**
// (over-predicting) side (ratios 1.14× / 1.14× / 1.86× for single / 512 / 256) so the selector never OKs
// a tile / single-pass that OOMs. Over-prediction also serves the "fit as small as we can go" directive
// (it errs toward smaller tiles). Re-run the sweep after a decoder or candle-allocator change.
const WAN_Z16_VAE_ACCUM_BYTES_PER_VOXEL: u64 = 100;
const WAN_Z16_VAE_FRAME_BYTES_PER_OUT_PX: u64 = 64_000;

/// Candidate spatial tile sizes (output px, multiples of the z16 ×8 scale, overlap 64). Coarser at the
/// top (fewer tiles = faster) down to a 192 px floor (past which per-tile decoder overhead amortizes
/// worse — the speed cliff). All are multiples of 8.
///
/// **Capped at 512** (sc-12758): 512 is the largest tile this PR GPU-validated clean (parity at 448 &
/// 256) — the earlier 768 (≈2.04e9 B im2col) / 640 (≈1.42e9 B) entries were never GPU-validated and sit
/// near candle's conv2d im2col-overflow band ([`WAN_Z16_VAE_IM2COL_SAFE_PX`]), so they are removed. The
/// selector now only ever picks a GPU-validated-clean tile.
const WAN_Z16_VAE_SPATIAL_PX: [i32; 6] = [512, 448, 384, 320, 256, 192];
/// Spatial tile overlap (output px) stamped onto whichever tile the selector / im2col cap picks.
const WAN_Z16_VAE_SPATIAL_OVERLAP_PX: i32 = 64;
/// **No temporal candidates** — the candle z16 decode is already temporally streaming-bounded, so the
/// budgeted selector only ever tiles the spatial axes (see the module note above).
const WAN_Z16_VAE_TEMPORAL_FR: [(i32, i32); 0] = [];

/// candle **conv2d im2col spatial cap** (output px per side) — historically a *correctness* bound the
/// VRAM budget and the MLX `i32` write bound both miss (sc-12758). candle's CUDA `conv2d` unrolls each
/// decoded frame into an im2col buffer of `out_h·out_w·C·kH·kW` elements; the z16 decoder's widest
/// full-res stage is 96-ch 3×3, so a single frame's im2col is `out_h·out_w·96·9`. Past a few hundred
/// million elements *an un-chunked* buffer **silently corrupts**. Reviewer GPU data on this z16 decoder:
/// 640² per frame (≈1.42e9 B ⇒ 3.5e8 elems) is CLEAN, 1280×720 (≈3.18e9 B ⇒ 8.0e8 elems) CORRUPTS.
///
/// **As of sc-12773 the corruption is fixed at the source**: every VAE conv2d now im2col-chunks
/// ([`crate::conv3d::chunked_conv2d`], the 128M-elem splitter — the twin of the `candle-gen-seedvr2`
/// one sc-10023 / sc-11744), so the plain untiled [`WanVae16::decode`] is correct at any resolution
/// (GPU-validated: untiled 1280×720 now matches the trusted 256 px tiling at ~52.6 dB, was ~15.6 dB
/// corrupt). **This cap is therefore no longer required for correctness** — it is retained only as a
/// conservative memory/tile bound (redundant defense-in-depth). Removing it (and re-adding the 640/768
/// tile candidates dropped by sc-12758) so hi-res decodes on big-VRAM cards run un-tiled — higher quality
/// than the tiling approximation — is a deliberate **follow-up** (it changes sc-12758's shipped A14B
/// decode routing, so it needs a render-level GPU re-validation of the 24 GB fit, out of scope here).
/// 512 is GPU-validated clean; `512²·96·9 = 2.26e8` elems sits well under the corruption band.
const WAN_Z16_VAE_IM2COL_SAFE_PX: i32 = 512;

/// Clamp a budgeted plan so **every** decoded tile's per-frame spatial extent stays ≤
/// [`WAN_Z16_VAE_IM2COL_SAFE_PX`] — the candle conv2d im2col-safe cap that neither the VRAM budget nor
/// the MLX write bound can see (sc-12758). The effective spatial tile is `min(VRAM-budget tile,
/// im2col-safe tile)`:
///  - output already ≤ cap on both sides ⇒ per-frame im2col is safe, keep the budget's decision
///    verbatim (including a single-pass `None`);
///  - output over the cap on either side ⇒ a full-frame (or over-cap) decode would corrupt, so force a
///    spatial tile ≤ cap: override a single-pass `None` to the cap tile, or shrink an already-tiled
///    plan's spatial tile to the cap (never enlarge). A forced cap tile always fits a budget that
///    admitted single-pass — the streaming cost model is monotonic in tile area, so a smaller tile can
///    only lower the peak.
fn cap_spatial_for_im2col(
    plan: Option<TilingConfig>,
    out_h: i32,
    out_w: i32,
) -> Option<TilingConfig> {
    let cap = WAN_Z16_VAE_IM2COL_SAFE_PX;
    if out_h <= cap && out_w <= cap {
        return plan; // per-frame extent already im2col-safe — the budget's decision stands
    }
    let capped_tile = |tile_px: Option<i32>| SpatialTiling {
        tile_px: tile_px.map_or(cap, |t| t.min(cap)),
        overlap_px: WAN_Z16_VAE_SPATIAL_OVERLAP_PX,
    };
    Some(match plan {
        // Budget said single-pass fits, but a full 1280×720-class frame's per-frame im2col is over the
        // cap — force the largest capped spatial tile (temporal already streams). Post-sc-12773 the
        // untiled conv2d self-chunks and is correct, so this is a conservative memory/tile bound, not a
        // correctness necessity (see WAN_Z16_VAE_IM2COL_SAFE_PX).
        None => TilingConfig {
            spatial: Some(capped_tile(None)),
            temporal: None,
        },
        // Budget already tiles; clamp its spatial tile down to the im2col cap (preserving any temporal).
        Some(cfg) => TilingConfig {
            spatial: Some(capped_tile(cfg.spatial.map(|s| s.tile_px))),
            temporal: cfg.temporal,
        },
    })
}

/// Estimated concurrent VRAM peak (GiB) of the streaming z16 decode while assembling an `out_*` video,
/// the largest spatial tile spanning `tile_h·tile_w` output px. `ACCUM·out_voxels` is the unavoidable
/// full-output accumulator floor; `FRAME·tile_h·tile_w` is one streamed frame's decoder activations
/// (independent of `out_f`/`tile_f` — the temporal axis streams). Single-pass is `tile_* == out_*`; a
/// zero tile yields the accumulator-only floor (the `budgeted_plan` contract). `tile_f` is unused.
fn estimated_wan_z16_decode_peak_gib(
    out_f: i64,
    out_h: i64,
    out_w: i64,
    _tile_f: i64,
    tile_h: i64,
    tile_w: i64,
) -> f64 {
    let out_voxels = (out_f * out_h * out_w) as f64;
    let frame_px = (tile_h * tile_w) as f64;
    (WAN_Z16_VAE_ACCUM_BYTES_PER_VOXEL as f64 * out_voxels
        + WAN_Z16_VAE_FRAME_BYTES_PER_OUT_PX as f64 * frame_px)
        / GIB_F64
}

/// Conservative single-pass causal z16 VAE decode working-set peak in bytes.
///
/// This is the full-output case of the calibrated streaming cost function consumed by the actual
/// budget planner. It excludes DiT and text-encoder composition weights.
pub fn conservative_video_decode_peak_bytes(width: u32, height: u32, frames: u32) -> Option<u64> {
    let frame_pixels = u64::from(width).checked_mul(u64::from(height))?;
    let output_voxels = frame_pixels.checked_mul(u64::from(frames))?;
    if output_voxels == 0 {
        return None;
    }
    WAN_Z16_VAE_ACCUM_BYTES_PER_VOXEL
        .checked_mul(output_voxels)?
        .checked_add(WAN_Z16_VAE_FRAME_BYTES_PER_OUT_PX.checked_mul(frame_pixels)?)
}

/// The safe peak-GiB budget for the z16 decode tiler — **free-aware** (sc-12734/sc-12758). The decode
/// runs after the denoise, so it budgets against **FREE** VRAM, not `0.85×TOTAL`. Resolved in order:
/// `WAN_VAE_BUDGET_GIB` env override (positive float — the deterministic test/worker injection point) →
/// **free** VRAM × `WAN_Z16_VAE_BUDGET_SAFE_FRAC` (via the live `nvidia-smi memory.free` probe of the
/// render's PINNED device [`candle_gen::gpu::nvidia_smi_rendered_free_gib`], i.e. `total − used` on
/// Candle's `cuda:0`, not the min across all GPUs — sc-13298) → `WAN_Z16_VAE_DEFAULT_BUDGET_GIB`.
pub fn wan_z16_vae_safe_budget_gib() -> f64 {
    vae_tiling::free_aware_safe_budget_gib(
        WAN_Z16_VAE_BUDGET_ENV,
        WAN_Z16_VAE_BUDGET_SAFE_FRAC,
        WAN_Z16_VAE_DEFAULT_BUDGET_GIB,
    )
}

/// **Memory-budgeted** spatial tiling for the z16 decode — routes the shared `budgeted_plan` selector
/// through the z16 cost model, then clamps the result to the candle im2col-safe spatial cap
/// (`cap_spatial_for_im2col`). Caller passes the **output** dims. `Ok(None)` → a single high-res frame
/// both fits the budget **and** is under the im2col cap (streaming single-pass); `Ok(Some)` → the largest
/// spatial tile that fits and is im2col-safe; `Err` → a catchable over-budget signal returned before the
/// decode (not an OOM).
pub fn auto_tiling_budgeted_wan_z16(
    height: i32,
    width: i32,
    out_frames: i32,
) -> Result<Option<TilingConfig>> {
    plan_wan_z16_tiling(height, width, out_frames, wan_z16_vae_safe_budget_gib())
}

/// The live free-VRAM plan for this output, intersected with a request-selected spatial cap.
pub fn wan_z16_decode_plan(
    height: i32,
    width: i32,
    out_frames: i32,
    max_tile_edge: Option<u32>,
) -> CResult<Option<TilingConfig>> {
    apply_decode_tile_cap(
        auto_tiling_budgeted_wan_z16(height, width, out_frames)?,
        max_tile_edge,
    )
}

/// Intersect a budgeted plan with the request-scoped BoundedDecode cap.
///
/// The cap can only keep or shrink the budgeted tile, and once a cap is selected the result is
/// **always** a tiled plan — even when the whole output fits inside one tile. Returning `None` for
/// a fitting geometry would run the untiled decoder while the rung reported BoundedDecode engaged,
/// which is the no-op this function exists to prevent; `candle-gen-ltx`'s
/// `decode_budgeted_with_spatial_cap` takes the same position.
fn apply_decode_tile_cap(
    plan: Option<TilingConfig>,
    max_tile_edge: Option<u32>,
) -> CResult<Option<TilingConfig>> {
    let Some(max_tile_edge) = max_tile_edge else {
        return Ok(plan);
    };
    let max_tile_edge = i32::try_from(max_tile_edge).map_err(|_| {
        candle_gen::candle_core::Error::Msg("wan z16 decode tile cap exceeds i32".into())
    })?;
    if !WAN_Z16_VAE_SPATIAL_PX.contains(&max_tile_edge) {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "wan z16 decode tile cap {max_tile_edge} is outside the production domain {:?}",
            WAN_Z16_VAE_SPATIAL_PX
        ))
        .into());
    }
    let budget_edge = plan
        .as_ref()
        .and_then(|cfg| cfg.spatial.map(|spatial| spatial.tile_px));
    let tile_px = budget_edge.map_or(max_tile_edge, |edge| edge.min(max_tile_edge));
    Ok(Some(TilingConfig {
        spatial: Some(SpatialTiling {
            tile_px,
            overlap_px: WAN_Z16_VAE_SPATIAL_OVERLAP_PX,
        }),
        temporal: plan.and_then(|cfg| cfg.temporal),
    }))
}

/// Pure z16 spatial tile selector (the `safe_gib` ceiling injected so it is unit-testable without a
/// GPU). Supplies the z16 candidate grid + cost model to the shared [`vae_tiling::plan_tiling`]; same
/// `Ok(None)` / `Ok(Some)` / catchable-`Err` contract as the z48 half.
fn plan_wan_z16_tiling(
    height: i32,
    width: i32,
    out_frames: i32,
    safe_gib: f64,
) -> Result<Option<TilingConfig>> {
    let candidates = TileCandidates {
        spatial_px: &WAN_Z16_VAE_SPATIAL_PX,
        spatial_overlap_px: WAN_Z16_VAE_SPATIAL_OVERLAP_PX,
        temporal: &WAN_Z16_VAE_TEMPORAL_FR,
        temporal_overlap_policy: TemporalOverlapPolicy::Candidate,
    };
    let budget_plan = vae_tiling::plan_tiling(
        "wan z16 vae decode",
        WanVae16::VAE_TILING,
        height,
        width,
        out_frames,
        safe_gib,
        candidates,
        estimated_wan_z16_decode_peak_gib,
    )?;
    // The VRAM budget (and the MLX write bound gen-core enforces) can OK a single-pass / over-cap tile
    // that overflows candle's conv2d im2col and silently corrupts — bound every decoded tile to the
    // im2col-safe spatial cap on top of the budget decision (sc-12758 / sc-12773).
    Ok(cap_spatial_for_im2col(budget_plan, height, width))
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn public_decode_peak_is_the_planners_full_output_case() {
        assert_eq!(
            conservative_video_decode_peak_bytes(64, 64, 9),
            Some(265_830_400)
        );
        assert_eq!(conservative_video_decode_peak_bytes(64, 64, 0), None);
        assert_eq!(
            conservative_video_decode_peak_bytes(u32::MAX, u32::MAX, u32::MAX),
            None
        );
    }

    #[test]
    fn wan_z16_tiling_single_pass_when_small() {
        // A short, low-res clip fits a single streaming decode → no tiling.
        assert!(plan_wan_z16_tiling(256, 256, 25, 60.0).unwrap().is_none());
    }

    #[test]
    fn wan_z16_im2col_cap_forces_tiling_at_low_frame_count() {
        // sc-12758 BLOCKER: a 1280×720 render with a LOW frame count on a LARGE-VRAM card. The MLX
        // write bound admits single-pass (24-frame cap ≥ these frame counts) and the budget is ample,
        // so the pure memory/write-bound selector returns `None` → the plain untiled `decode` → candle
        // conv2d im2col corruption (sc-12773). The im2col spatial cap must force a TILED plan for EVERY
        // frame count, independent of the (here effectively infinite) budget.
        for frames in [5, 9, 13, 17, 21] {
            let cfg = plan_wan_z16_tiling(720, 1280, frames, 1_000_000.0)
                .unwrap()
                .unwrap_or_else(|| {
                    panic!(
                        "1280×720/{frames}f must tile under the im2col cap, not take single-pass"
                    )
                });
            let s = cfg
                .spatial
                .expect("the im2col cap must tile the spatial axis");
            assert!(
                s.tile_px <= WAN_Z16_VAE_IM2COL_SAFE_PX,
                "chosen tile {} exceeds the im2col-safe cap {}",
                s.tile_px,
                WAN_Z16_VAE_IM2COL_SAFE_PX
            );
            assert!(
                cfg.temporal.is_none(),
                "temporal axis streams — the cap only tiles the spatial axes"
            );
        }
    }

    #[test]
    fn wan_z16_im2col_cap_keeps_single_pass_below_cap() {
        // At/under the cap on both sides the per-frame im2col is safe (512² is GPU-validated clean), so
        // an ample budget still returns a single-pass `None` — the cap must not tile needlessly.
        assert!(plan_wan_z16_tiling(512, 512, 17, 1_000_000.0)
            .unwrap()
            .is_none());
    }

    #[test]
    fn cap_spatial_for_im2col_forces_and_clamps() {
        let cap = WAN_Z16_VAE_IM2COL_SAFE_PX;
        // Below the cap on both sides: the budget decision (incl. a single-pass `None`) is kept verbatim.
        assert!(cap_spatial_for_im2col(None, cap, cap).is_none());
        // Over the cap: a single-pass `None` is forced to a cap-sized spatial tile; temporal still streams.
        let forced =
            cap_spatial_for_im2col(None, 720, 1280).expect("over-cap None must force a tile");
        assert_eq!(forced.spatial.expect("forced spatial tile").tile_px, cap);
        assert!(forced.temporal.is_none());
        // Over the cap: an already-tiled plan's spatial tile is clamped DOWN to the cap, never enlarged.
        let over = TilingConfig::spatial_only(cap + 256, WAN_Z16_VAE_SPATIAL_OVERLAP_PX);
        let clamped = cap_spatial_for_im2col(Some(over), 720, 1280).unwrap();
        assert_eq!(clamped.spatial.expect("clamped spatial tile").tile_px, cap);
        // A smaller-than-cap tile is left as-is (min, not overwrite).
        let small = TilingConfig::spatial_only(256, WAN_Z16_VAE_SPATIAL_OVERLAP_PX);
        let kept = cap_spatial_for_im2col(Some(small), 720, 1280).unwrap();
        assert_eq!(kept.spatial.expect("kept spatial tile").tile_px, 256);
    }

    #[test]
    fn wan_z16_tiling_bounds_high_res_frame_peak() {
        // The GPU-measured A14B T2V spike: 1280×720×81 single-pass adds ~42 GB (sc-12771). Emulate a
        // ~24 GB card (budget ≈ 20 GiB) and require the selector to tile spatially and keep the
        // recomputed peak under the safe ceiling (bounded/catchable), driving the decode toward the
        // "fit as small as we can go" target.
        let safe = 20.0;
        let cfg = plan_wan_z16_tiling(720, 1280, 81, safe)
            .unwrap()
            .expect("the 42 GB high-res A14B frame must tile spatially under a 20 GiB budget");
        // Spatial-only: the selector never tiles the temporal axis here (candle decode streams).
        assert!(cfg.spatial.is_some(), "expected a spatial tile");
        assert!(
            cfg.temporal.is_none(),
            "candle z16 decode streams temporally — no temporal tiling"
        );
        let th = cfg.spatial.map(|s| (s.tile_px as i64).min(720)).unwrap();
        let tw = cfg.spatial.map(|s| (s.tile_px as i64).min(1280)).unwrap();
        let peak = estimated_wan_z16_decode_peak_gib(81, 720, 1280, 81, th, tw);
        assert!(peak <= safe, "chosen peak {peak:.1} over safe {safe:.1}");
        // …and strictly below the single-pass spike it replaces.
        let single = estimated_wan_z16_decode_peak_gib(81, 720, 1280, 81, 720, 1280);
        assert!(
            peak < single,
            "tiling must lower the peak ({peak:.1} vs {single:.1})"
        );
    }

    #[test]
    fn wan_z16_tiling_errors_when_unfittable() {
        // 4K × 257 frames under 8 GiB: the output accumulators alone blow it → catchable, not an OOM.
        assert!(plan_wan_z16_tiling(2160, 3840, 257, 8.0).is_err());
    }

    #[test]
    fn wan_z16_budget_env_override_wins() {
        // The deterministic injection point the worker/tests use — the same env as the z48 tiler.
        std::env::set_var("WAN_VAE_BUDGET_GIB", "37.5");
        assert_eq!(wan_z16_vae_safe_budget_gib(), 37.5);
        std::env::remove_var("WAN_VAE_BUDGET_GIB");
    }

    #[test]
    fn wan_z16_free_aware_budget_picks_smaller_tile_than_total() {
        // sc-12734 core AC (z16 half): with N GB left resident, the FREE-aware budget picks a strictly
        // smaller decode tile than `0.85×TOTAL` would. 1280²×49 (not the 720p/81f render) so the ×8
        // write bound stays loose enough that the *budget*, not the write cap, is the deciding lever.
        let total = 96.0;
        let frac = WAN_Z16_VAE_BUDGET_SAFE_FRAC; // 0.85
        let resident = 70.0; // weights + cudarc pool the denoise left resident

        let total_budget = total * frac;
        let free_budget = vae_tiling::free_aware_budget_gib(total - resident, frac);
        assert!(
            free_budget < total_budget,
            "resident weights must shrink the budget: free {free_budget:.1} !< total {total_budget:.1}"
        );

        let big = plan_wan_z16_tiling(1280, 1280, 49, total_budget)
            .unwrap()
            .expect("total-based budget still tiles this high-res frame")
            .spatial
            .expect("spatial tile")
            .tile_px;
        let small = plan_wan_z16_tiling(1280, 1280, 49, free_budget)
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
        let smallest_candidate = *WAN_Z16_VAE_SPATIAL_PX.last().unwrap();
        assert!(
            small > smallest_candidate,
            "must not over-tile to the smallest candidate {smallest_candidate} when a larger tile fits"
        );
    }

    #[test]
    fn wan_z16_free_aware_budget_respects_accumulator_floor() {
        // If the denoise leaves so little free that even the full-output accumulator floor won't fit,
        // the tiler returns a catchable Err (AccumulatorsExceedBudget) rather than tiling BELOW the
        // floor into a guaranteed OOM. 1280×720×81's accumulator floor is ~11 GiB (ACCUM·out_vox); a
        // ~6.8 GiB free budget (8 GiB free × 0.85) is under it.
        let tiny_free = vae_tiling::free_aware_budget_gib(8.0, WAN_Z16_VAE_BUDGET_SAFE_FRAC);
        assert!(
            plan_wan_z16_tiling(720, 1280, 81, tiny_free).is_err(),
            "a below-floor free budget must be a catchable Err, not a sub-floor tile"
        );
    }

    #[test]
    fn wan_z16_tiling_plan_for_a14b_720p() {
        // Plan-level check for the real A14B T2V dims (1280×720/81f). Under a ~24 GB-card budget the
        // selector must tile spatially, keep the temporal axis whole, and the chosen tile must be
        // strictly smaller than the full 1280 spatial extent (so the decode footprint drops).
        let cfg = plan_wan_z16_tiling(720, 1280, 81, 20.0)
            .unwrap()
            .expect("A14B 720p/81f must tile at a 20 GiB budget");
        let s = cfg.spatial.expect("spatial tile");
        assert!(
            cfg.temporal.is_none(),
            "no temporal tiling for the streaming z16 decode"
        );
        assert!(
            (s.tile_px as i64) < 1280,
            "the chosen tile {} must be smaller than the 1280 spatial extent",
            s.tile_px
        );
    }

    /// sc-12758: the calibrated streaming cost model must stay **conservative** against the real CUDA
    /// peak-VRAM anchors (RTX PRO 6000 Blackwell, sm_120, f32, real Wan2.2-T2V-A14B z16 weights) it was
    /// fit from — `estimated ≥ measured` for every anchor (never under-predict ⇒ the selector never OKs
    /// a tile / single-pass that OOMs), and not absurdly over (≤ 2.5×). Regenerate the tiled anchors with
    /// `cargo test -p candle-gen-wan --features cuda --release --test integration vae16_decode_sweep:: -- --ignored
    /// --nocapture` after a decoder or candle-allocator change.
    #[test]
    fn wan_z16_decode_peak_matches_cuda_anchors() {
        // (out_f, out_h, out_w, tile_h, tile_w, measured_peak_gib). `tile_f` is unused by the streaming
        // model (passed as out_f). Single-pass ⇒ tile == out (the full-frame spike). All three are the
        // real `vae16_decode_sweep` CUDA measurements on the A14B z16 VAE (sc-12758) that pin ACCUM vs
        // FRAME; the single-pass 48.10 GiB is the isolated-decode analogue of sc-12771's 42 GB render delta.
        let anchors: [(i64, i64, i64, i64, i64, f64); 3] = [
            (81, 720, 1280, 720, 1280, 48.10), // single-pass A14B T2V spike (vae16_decode_sweep)
            (81, 720, 1280, 512, 512, 19.82),  // tiled 512px (vae16_decode_sweep)
            (81, 720, 1280, 256, 256, 5.85), // tiled 256px (vae16_decode_sweep, accumulator-dominated)
        ];
        for (of, oh, ow, th, tw, measured) in anchors {
            let est = estimated_wan_z16_decode_peak_gib(of, oh, ow, of, th, tw);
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
mod bounded_decode_plan_tests {
    //! sc-20799: a selected BoundedDecode tile edge must reach the tiled decoder at **every**
    //! admitted geometry, including the ones that already fit inside one tile.
    //!
    //! The rung was previously engaged only when the output exceeded the cap, so a 512x512 output
    //! admitted at `decode_tile_edge = 512` ran the untiled path while the contract reported
    //! BoundedDecode engaged — the observed peak then belonged to a policy the request never
    //! selected. `candle-gen-ltx`'s `decode_budgeted_with_spatial_cap` always routes through
    //! `decode_tiled`; this half now matches it.

    use candle_gen::gen_core::tiling::{SpatialTiling, TemporalTiling, TilingConfig};

    use super::{apply_decode_tile_cap, WAN_Z16_VAE_SPATIAL_OVERLAP_PX, WAN_Z16_VAE_SPATIAL_PX};

    #[test]
    fn a_selected_cap_always_produces_a_tiled_plan_even_when_one_tile_suffices() {
        // `None` is the budgeted verdict "the whole output fits untiled" — exactly the fitting
        // geometry where the rung used to become a no-op.
        for &edge in WAN_Z16_VAE_SPATIAL_PX.iter() {
            let plan = apply_decode_tile_cap(None, Some(edge as u32))
                .unwrap()
                .expect("a selected cap must never fall back to the untiled decoder");
            let spatial = plan.spatial.expect("a capped plan is spatially tiled");
            assert_eq!(spatial.tile_px, edge);
            assert_eq!(spatial.overlap_px, WAN_Z16_VAE_SPATIAL_OVERLAP_PX);
            assert!(plan.temporal.is_none());
        }
    }

    #[test]
    fn the_cap_can_only_shrink_the_budgeted_tile_and_preserves_the_temporal_half() {
        let budgeted = |tile_px| {
            Some(TilingConfig {
                spatial: Some(SpatialTiling {
                    tile_px,
                    overlap_px: WAN_Z16_VAE_SPATIAL_OVERLAP_PX,
                }),
                temporal: Some(TemporalTiling {
                    tile_frames: 8,
                    overlap_frames: 2,
                }),
            })
        };
        let smallest = *WAN_Z16_VAE_SPATIAL_PX.iter().min().unwrap();
        let largest = *WAN_Z16_VAE_SPATIAL_PX.iter().max().unwrap();

        // A tighter live budget wins over a looser selected cap.
        let plan = apply_decode_tile_cap(budgeted(smallest), Some(largest as u32))
            .unwrap()
            .unwrap();
        assert_eq!(plan.spatial.unwrap().tile_px, smallest);
        assert_eq!(plan.temporal.unwrap().tile_frames, 8);

        // A tighter selected cap wins over a looser live budget.
        let plan = apply_decode_tile_cap(budgeted(largest), Some(smallest as u32))
            .unwrap()
            .unwrap();
        assert_eq!(plan.spatial.unwrap().tile_px, smallest);
        assert_eq!(plan.temporal.unwrap().overlap_frames, 2);
    }

    #[test]
    fn no_cap_preserves_the_budgeted_plan_and_an_off_domain_cap_is_refused() {
        assert!(apply_decode_tile_cap(None, None).unwrap().is_none());
        let off_domain = WAN_Z16_VAE_SPATIAL_PX.iter().max().unwrap() + 1;
        let error = apply_decode_tile_cap(None, Some(off_domain as u32))
            .unwrap_err()
            .to_string();
        assert!(error.contains("outside the production domain"), "{error}");
    }
}

#[cfg(test)]
mod tests {
    //! sc-9037 (F-053): the streaming decode/encode loops used to accumulate frame chunks by
    //! `cat`-ing onto a growing accumulator each iteration — O(T²) copy traffic. The fix collects
    //! the chunks into a `Vec<Tensor>` and does a single `Tensor::cat` at the end (O(T)). This must
    //! be **bit-identical** to the old incremental accumulation (same frames, same temporal order,
    //! no boundary blend — the streaming loops here are a plain temporal concatenation). These tests
    //! pin that equivalence at the tensor level so the refactor is provably output-preserving
    //! without needing real VAE weights.

    use candle_gen::candle_core::{DType, Device, Tensor};

    /// Old accumulator: `out = cat([out, chunk], dim)` folded over the chunk list (the pre-sc-9037
    /// pattern). Returns `None` for an empty list (mirrors the old `Option<Tensor>` seed).
    fn incremental_cat(chunks: &[Tensor], dim: usize) -> Option<Tensor> {
        let mut out: Option<Tensor> = None;
        for c in chunks {
            out = Some(match out {
                Some(o) => Tensor::cat(&[&o, c], dim).unwrap(),
                None => c.clone(),
            });
        }
        out
    }

    /// A known sequence of temporal chunks shaped like the streaming decode output
    /// `[B, C, t_i, H, W]` with per-chunk frame counts mimicking `1 + (T-1)·4` (frame 0 → 1 output
    /// frame, later latent frames → 4). Deterministic ascending values so any reorder/duplication
    /// would change the bytes.
    fn make_chunks(dev: &Device) -> Vec<Tensor> {
        let (b, c, h, w) = (1usize, 3usize, 2usize, 2usize);
        let per_chunk_frames = [1usize, 4, 4, 4, 4]; // 5 latent frames → 17 output frames
        let mut base = 0f32;
        let mut chunks = Vec::new();
        for &tf in &per_chunk_frames {
            let n = b * c * tf * h * w;
            let data: Vec<f32> = (0..n).map(|k| base + k as f32).collect();
            base += n as f32;
            chunks.push(Tensor::from_vec(data, (b, c, tf, h, w), dev).unwrap());
        }
        chunks
    }

    /// The single-cat replacement is byte-for-byte identical to the incremental accumulator over a
    /// realistic multi-frame chunk sequence (the decode temporal axis, dim 2).
    #[test]
    fn single_cat_matches_incremental_accumulation() {
        let dev = Device::Cpu;
        let chunks = make_chunks(&dev);

        let single = Tensor::cat(&chunks, 2).unwrap();
        let incremental = incremental_cat(&chunks, 2).expect("non-empty");

        assert_eq!(single.dims(), incremental.dims(), "shape must match");
        let a = single
            .flatten_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let b = incremental
            .flatten_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Bit-identical (concatenation copies bytes verbatim — no arithmetic, no blend).
        assert_eq!(a, b, "single-cat must be bit-identical to incremental cat");
    }

    /// The total output frame count along the temporal axis is `1 + (T-1)·4` — the streaming
    /// contract — and is preserved by the single cat.
    #[test]
    fn single_cat_preserves_frame_count() {
        let dev = Device::Cpu;
        let chunks = make_chunks(&dev);
        let single = Tensor::cat(&chunks, 2).unwrap();
        let t_lat = chunks.len();
        assert_eq!(single.dim(2).unwrap(), 1 + (t_lat - 1) * 4);
    }

    /// F-126 (sc-11220): `encode` must reject a temporal length it cannot consume without dropping
    /// trailing frames. Aligned `1 + 4·k` lengths pass; any other (including 0) errors, and the
    /// message reports how many frames would have been dropped.
    #[test]
    fn require_aligned_encode_frames_gates_unaligned_lengths() {
        for t in [1usize, 5, 9, 17, 33] {
            assert!(
                super::require_aligned_encode_frames(t).is_ok(),
                "t={t} is 1+4k and must be accepted"
            );
        }
        // t=0 and every t with (t-1)%4 != 0 are rejected.
        assert!(super::require_aligned_encode_frames(0).is_err());
        for (t, dropped) in [(2usize, 1usize), (3, 2), (4, 3), (18, 1), (20, 3)] {
            let err = super::require_aligned_encode_frames(t)
                .expect_err("unaligned length must be rejected");
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("{dropped}")) && msg.contains(&format!("got {t}")),
                "message reports dropped count and t: {msg}"
            );
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod fused_norm_silu_pad_gate {
    //! SW-6133 decode-level gate: a fixed latent through the **real** Wan 2.x z16 VAE (the A14B
    //! VAE, `$WAN_VAE16_SNAPSHOT/vae`), decoded with the fused norm + SiLU + causal pad OFF (the op
    //! chain) and ON, at the production bf16 dtype and at f32. Gate: PSNR >= 50 dB fused vs op chain
    //! (over the `[-1, 1]` range, peak-to-peak 2), every norm site taking the fused kernel, and a
    //! lower decode peak (CUDA stream-ordered pool `USED_MEM_HIGH` above the pre-decode live bytes).
    //! Mutation: the causal zero pad written on the wrong temporal side must fail the gate.
    //!
    //! ```text
    //! set WAN_VAE16_SNAPSHOT=E:\huggingface\hub\models--SceneWorks--wan2.2-t2v-a14b-candle\snapshots\<hash>\q4
    //! cargo test -p candle-gen-wan --features cuda --release --lib fused_norm_silu_pad_gate -- --ignored --nocapture
    //! ```
    use super::WanVae16;
    use crate::config::Vae16Config;
    use crate::conv3d::set_mutate_pad_side_for_test;
    use candle_gen::candle_core::{DType, Device, Result, Tensor};
    use candle_gen::candle_nn::VarBuilder;
    use candle_gen::cuda_mempool::MemPool;
    use candle_gen::fused_path::media_fused_policy_guard;
    use candle_gen::vae_norm_silu_pad::VAE_NORM_SILU_PAD_PATH;
    use std::path::PathBuf;
    use std::time::Instant;

    /// A fixed standard-normal latent (xorshift + Box-Muller on the host: identical every run).
    fn fixed_latent(dims: (usize, usize, usize, usize, usize), dev: &Device) -> Result<Tensor> {
        let n = dims.0 * dims.1 * dims.2 * dims.3 * dims.4;
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut uniform = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let v: Vec<f32> = (0..n)
            .map(|_| {
                let (u1, u2) = (uniform(), uniform());
                ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
            })
            .collect();
        Tensor::from_vec(v, dims, dev)
    }

    fn psnr(a: &Tensor, b: &Tensor) -> Result<f64> {
        let mse = (a - b)?.sqr()?.mean_all()?.to_scalar::<f32>()? as f64;
        Ok(if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (4.0 / mse).log10()
        })
    }

    struct Run {
        video: Tensor,
        ms: f64,
        peak_mib: f64,
    }

    fn decode(vae: &WanVae16, z: &Tensor, dev: &Device, pool: &MemPool) -> Result<Run> {
        dev.synchronize()?;
        let baseline = pool.used().expect("pool USED_MEM_CURRENT");
        assert!(pool.reset_used_high_water(), "reset USED_MEM_HIGH");
        let start = Instant::now();
        let video = vae.decode(z)?;
        dev.synchronize()?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let high = pool.used_high().expect("pool USED_MEM_HIGH");
        Ok(Run {
            video: video.to_dtype(DType::F32)?,
            ms,
            peak_mib: high.saturating_sub(baseline) as f64 / (1024.0 * 1024.0),
        })
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_real_z16_decode_fused_norm_silu_pad_gate() -> Result<()> {
        let Ok(snap) = std::env::var("WAN_VAE16_SNAPSHOT") else {
            eprintln!("WAN_VAE16_SNAPSHOT unset - skipping");
            #[cfg(feature = "model-inference-proof")]
            crate::model_proof::missing_required_work("required work omitted at crates/media/candle-gen/candle-gen-wan/src/vae16.rs (fused_norm_silu_pad_gate::cuda_real_z16_decode_fused_norm_silu_pad_gate): WAN_VAE16_SNAPSHOT is unset, so the real z16 VAE decode did not run.");
            return Ok(());
        };
        let dev = Device::new_cuda(0)?;
        let pool = MemPool::device_current(0).expect("a current CUDA memory pool");
        let file = PathBuf::from(snap)
            .join("vae")
            .join("diffusion_pytorch_model.safetensors");
        let _media = media_fused_policy_guard(Some(true));
        // A 480x832 output, 17 frames: 5 latent frames (frame 0 plus four 4-frame chunks), so the
        // first-chunk zero pad, the warming cache and the steady cached chunks all run.
        let z = fixed_latent((1, 16, 5, 60, 104), &dev)?;
        for dtype in [DType::BF16, DType::F32] {
            // SAFETY: mmap of a read-only weight file named by the caller; not mutated behind the
            // mapping — the standard candle loading path.
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&file], dtype, &dev)? };
            let vae = WanVae16::new(&Vae16Config::wan21(), vb)?;
            // Warm both paths (nvrtc compile, cuBLAS handles, pool growth) on a small latent.
            let warm = fixed_latent((1, 16, 2, 8, 8), &dev)?;
            for on in [false, true] {
                let _kernel = VAE_NORM_SILU_PAD_PATH.guard(Some(on));
                vae.decode(&warm)?;
            }
            let (mut reference, before_off) = {
                let _kernel = VAE_NORM_SILU_PAD_PATH.guard(Some(false));
                let before = VAE_NORM_SILU_PAD_PATH.thread_counts();
                (decode(&vae, &z, &dev, &pool)?, before)
            };
            let off = VAE_NORM_SILU_PAD_PATH.thread_counts().since(&before_off);
            let (mut fused, before_on) = {
                let _kernel = VAE_NORM_SILU_PAD_PATH.guard(Some(true));
                let before = VAE_NORM_SILU_PAD_PATH.thread_counts();
                (decode(&vae, &z, &dev, &pool)?, before)
            };
            let on = VAE_NORM_SILU_PAD_PATH.thread_counts().since(&before_on);
            // Wall time is the faster of two alternating decodes per path (the dev box GPU is
            // shared); peaks are deterministic and taken from the first pair.
            for on in [false, true] {
                let _kernel = VAE_NORM_SILU_PAD_PATH.guard(Some(on));
                let again = decode(&vae, &z, &dev, &pool)?;
                let best = if on { &mut fused } else { &mut reference };
                best.ms = best.ms.min(again.ms);
            }
            let mutated = {
                let _kernel = VAE_NORM_SILU_PAD_PATH.guard(Some(true));
                set_mutate_pad_side_for_test(true);
                let run = decode(&vae, &z, &dev, &pool);
                set_mutate_pad_side_for_test(false);
                run?
            };
            assert_eq!(fused.video.dims(), &[1, 3, 17, 480, 832]);
            assert_eq!(off.fused, 0, "{dtype:?} off: {off}");
            assert!(off.reference_for("disabled") > 0, "{dtype:?} off: {off}");
            assert_eq!(
                on.reference_total(),
                0,
                "{dtype:?} on: every site fused: {on}"
            );
            assert_eq!(
                on.fused,
                off.reference_for("disabled"),
                "{dtype:?}: {on} vs {off}"
            );
            let gate = psnr(
                &__model_proof_output!(Ok::<_, candle_gen::candle_core::Error>(
                    fused.video.clone()
                ))?,
                &reference.video,
            )?;
            let mutated_psnr = psnr(&mutated.video, &reference.video)?;
            println!(
                "SW-6133 gate z16 {dtype:?} 480x832x17 (sm_120 dev box, GPU 0): PSNR fused vs op chain \
                 {gate:.2} dB; decode peak {:.1} MiB -> {:.1} MiB ({:+.1}%); decode {:.0} ms -> {:.0} ms; \
                 fused sites {}; wrong-side pad PSNR {mutated_psnr:.2} dB",
                reference.peak_mib,
                fused.peak_mib,
                100.0 * (fused.peak_mib / reference.peak_mib - 1.0),
                reference.ms,
                fused.ms,
                on.fused,
            );
            assert!(gate >= 50.0, "{dtype:?}: PSNR {gate:.2} dB < 50 dB");
            assert!(
                mutated_psnr < 50.0,
                "{dtype:?}: a wrong-side pad passed the gate ({mutated_psnr:.2} dB)"
            );
            assert!(
                fused.peak_mib < reference.peak_mib,
                "{dtype:?}: the fused decode peak {:.1} MiB is not below the op chain's {:.1} MiB",
                fused.peak_mib,
                reference.peak_mib
            );
        }
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED vae16::fused_norm_silu_pad_gate::cuda_real_z16_decode_fused_norm_silu_pad_gate");
        Ok(())
    }
}
