//! Frozen architecture constants, calibrated timestep tables, and checked memory limits for
//! Kandinsky ImageSR 2.0 (`kandinsky_imagesr_2`).

/// Registry id of the Kandinsky ImageSR 2.0 transform.
pub const MODEL_ID: &str = "kandinsky_imagesr_2";

/// Model family identifier shared across MLX and Candle providers.
pub const FAMILY: &str = "kandinsky_imagesr";

/// Upstream code repository frozen for this contract.
pub const UPSTREAM_CODE_REPO: &str = "kandinskylab/kandinsky-image-sr";

/// Pinned upstream code revision (`kandinskylab/kandinsky-image-sr`).
pub const UPSTREAM_CODE_REVISION: &str = "908daa1a26cf942b1ecb06a0b02cab5776e39bb6";

/// Upstream Hugging Face checkpoint repository.
pub const UPSTREAM_WEIGHTS_REPO: &str = "kandinskylab/Kandinsky-ImageSR-2.0";

/// Pinned upstream checkpoint revision (`kandinskylab/Kandinsky-ImageSR-2.0`).
pub const UPSTREAM_WEIGHTS_REVISION: &str = "124c46dec91d01085e2f13cb791bb8ca04ff5722";

/// Input latent channel count (`transformer/config.json`: `in_visual_dim`).
pub const IN_VISUAL_DIM: usize = 16;

/// Output latent channel count (`transformer/config.json`: `out_visual_dim`).
pub const OUT_VISUAL_DIM: usize = 16;

/// Time embedding width (`transformer/config.json`: `time_dim`).
pub const TIME_DIM: usize = 512;

/// 3D patchification factors `(T, H, W)` (`transformer/config.json`: `patch_size`).
pub const PATCH_SIZE: [usize; 3] = [1, 2, 2];

/// Transformer hidden width (`transformer/config.json`: `model_dim`).
pub const MODEL_DIM: usize = 2560;

/// Feed-forward intermediate width (`transformer/config.json`: `ff_dim`).
pub const FF_DIM: usize = 10240;

/// Number of visual DiT blocks (`transformer/config.json`: `num_visual_blocks`).
pub const NUM_VISUAL_BLOCKS: usize = 50;

/// 3D RoPE per-axis head dimensions `(T, H, W)` (`transformer/config.json`: `axes_dims`).
pub const AXES_DIMS: [usize; 3] = [32, 48, 48];

/// Attention head dimension (`sum(AXES_DIMS) = 32 + 48 + 48`).
pub const HEAD_DIM: usize = 128;

/// Number of attention heads (`MODEL_DIM / HEAD_DIM = 2560 / 128`).
pub const NUM_HEADS: usize = 20;

/// Spatial side of the baked latent grid (`transformer/config.json`: `baked_latent_size`).
pub const BAKED_LATENT_SIZE: usize = 128;

/// Spatial downsampling ratio of the bundled FLUX.1-schnell `AutoencoderKL` (`2^(4-1) = 8`).
pub const VAE_SPATIAL_DOWNSAMPLE: u32 = 8;

/// Default output tile side in pixels (`model_index.json`: `tile_size = 128 * 8`).
pub const DEFAULT_TILE_SIZE: u32 = 1024;

/// Default LQ tile overlap fraction (`model_index.json`: `overlap`).
pub const DEFAULT_OVERLAP: f32 = 0.25;

/// Maximum permitted LQ tile overlap fraction (`[0.0, 0.5]`).
///
/// Bounding overlap at `0.5` prevents degenerate stride collapse (`stride = 1`) and quadratic
/// tile-count amplification when a caller supplies `overlap` near `1.0`.
pub const MAX_OVERLAP: f32 = 0.5;

/// Maximum permitted tiles in one planned [`crate::ImageSrPlan`] (`1024`).
///
/// Even the largest allowed 64 Mi-pixel output (`8192x8192` or `16384x4096`) at `MAX_OVERLAP = 0.5`
/// with `tile_size = 1024` requires at most `225` tiles, so `1024` provides generous headroom for
/// legitimate plans while bounding tile amplification before allocating the cell grid.
pub const MAX_TILE_COUNT: usize = 1024;

/// Default number of tiles evaluated together per model call.
pub const DEFAULT_TILE_BATCH_SIZE: u32 = 1;

/// Default upscale factor (`TargetSize::ModelDefault` resolves to `2x`).
pub const DEFAULT_SCALE: f32 = 2.0;

/// Maximum supported upscale factor (`4x`).
pub const MAX_SCALE: f32 = 4.0;

/// Default calibrated creativity preset index (`0..=8`).
pub const DEFAULT_CREATIVITY: u8 = 4;

/// Maximum calibrated creativity preset index (`0..=8`).
pub const MAX_CREATIVITY: u8 = 8;

/// Bundled FLUX.1-schnell VAE latent scaling factor (`vae/config.json`: `scaling_factor`).
pub const VAE_SCALING_FACTOR: f32 = 0.3611;

/// Effective VAE shift factor applied by the Kandinsky ImageSR pipeline.
///
/// Upstream `KandinskyImageSRPipeline._encode` and `_decode` intentionally scale by
/// `vae.config.scaling_factor` only and do **not** apply `vae/config.json`'s `shift_factor`
/// (`0.1159`). Both MLX and Candle providers must use `VAE_SHIFT_FACTOR` (`0.0`).
pub const VAE_SHIFT_FACTOR: f32 = 0.0;

/// Maximum frequency period for `Kandinsky5RoPE3D`.
pub const ROPE_MAX_PERIOD: f32 = 10000.0;

/// Epsilon for `nn.RMSNorm(head_dim)` executed in F32 (`torch.finfo(torch.float32).eps`).
pub const RMS_NORM_EPS: f32 = f32::EPSILON;

/// Epsilon for `nn.LayerNorm(model_dim, elementwise_affine=False)` executed in F32.
pub const LAYER_NORM_EPS: f32 = 1e-5;

/// Tolerance used to match a requested flow timestep against `baked_timesteps`
/// (upstream `pipeline.py` / `baked_transformer.py`: `abs(t - value) <= 1e-6`).
pub const TIMESTEP_MATCH_TOLERANCE: f32 = 1e-6;

/// Exact 26 flow timesteps baked into `kandinskylab/Kandinsky-ImageSR-2.0`
/// (`transformer/config.json`: `baked_timesteps`).
pub const BAKED_TIMESTEPS: [f32; 26] = [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18,
    0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
];

/// Calibrated `x1` creativity timesteps (`0..=8`, upstream `CREATIVITY_TIMESTEPS[1]`).
pub const CREATIVITY_TIMESTEPS_X1: [f32; 9] =
    [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118];

/// Calibrated `x2` creativity timesteps (`0..=8`, upstream `CREATIVITY_TIMESTEPS[2]`).
pub const CREATIVITY_TIMESTEPS_X2: [f32; 9] =
    [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30];

/// Calibrated `x4` creativity timesteps (`0..=8`, upstream `CREATIVITY_TIMESTEPS[4]`).
pub const CREATIVITY_TIMESTEPS_X4: [f32; 9] = [
    0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38,
];

/// Legacy `x1` creativity table selected when `model_index.json` records
/// `one_step_t_by_factor["1"] == 0.025` (upstream `LEGACY_X1_CREATIVITY_TIMESTEPS`).
pub const LEGACY_X1_CREATIVITY_TIMESTEPS: [f32; 9] =
    [0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10];

/// Bytes per pixel for the F32 tiled accumulation canvas:
/// 3 F32 RGB accumulator channels (`12 B/px`) + 1 F32 blend weight channel (`4 B/px`) = `16 B/px`.
pub const CANVAS_BYTES_PER_PIXEL: u64 = 16;

/// Maximum permitted output width or height in pixels (`16,384`).
///
/// Paired with [`MAX_OUTPUT_PIXELS`] so ultra-wide panoramas (e.g. `16384 x 4096`) stay within
/// the same ~1.0 GiB F32 accumulation canvas budget while preventing degenerate axis lengths.
pub const MAX_OUTPUT_DIMENSION: u32 = 16_384;

/// Maximum permitted output pixel count (`67,108,864` = `8192 x 8192` = 64 Mi pixels).
///
/// Rationale: `run_tiled_imagesr` allocates an F32 RGB accumulator (`12 B/px`) and an F32
/// blend-weight canvas (`4 B/px`), totaling `16 B/px` (`~1.0 GiB` at `67,108,864` pixels),
/// plus the final RGB8 output (`3 B/px`, `~192 MiB`), keeping host canvas memory bounded
/// alongside the ~7.4 GiB transformer + VAE working set.
pub const MAX_OUTPUT_PIXELS: u64 = 67_108_864;

/// Checked byte estimate for the `(out_w, out_h)` F32 RGB accumulator + F32 weight canvas
/// (`out_w * out_h * 16`). Returns `None` on arithmetic overflow.
pub fn estimate_canvas_bytes(out_w: u32, out_h: u32) -> Option<u64> {
    u64::from(out_w)
        .checked_mul(u64::from(out_h))?
        .checked_mul(CANVAS_BYTES_PER_PIXEL)
}

/// Checked host working-memory byte estimate for one tiled ImageSR execution:
///
/// 1. Padded F32 accumulation canvas (RGB + weights):
///    `max(out_w, tile_size) * max(out_h, tile_size) * 16`
/// 2. Per-chunk prepared input + returned prediction F32 NCHW buffers:
///    `2 * tile_batch_size * 3 * tile_size * tile_size * 4`
/// 3. Single F32 2D boundary-aware blend window:
///    `tile_size * tile_size * 4`
/// 4. Final RGB8 output image buffer:
///    `out_w * out_h * 3`
///
/// Returns `None` on arithmetic overflow.
pub fn estimate_working_memory_bytes(
    out_w: u32,
    out_h: u32,
    tile_size: u32,
    tile_batch_size: u32,
) -> Option<u64> {
    let padded_w = u64::from(out_w.max(tile_size));
    let padded_h = u64::from(out_h.max(tile_size));
    let canvas = padded_w
        .checked_mul(padded_h)?
        .checked_mul(CANVAS_BYTES_PER_PIXEL)?;

    let tile_pixels = u64::from(tile_size).checked_mul(u64::from(tile_size))?;
    // Input chunk + output chunk: 2 buffers * batch * 3 channels * 4 bytes/f32 = 24 B/px/tile.
    let tile_batch_buffers = u64::from(tile_batch_size)
        .checked_mul(tile_pixels)?
        .checked_mul(2 * 3 * 4)?;
    let window_bytes = tile_pixels.checked_mul(4)?;
    let rgb8_output = u64::from(out_w)
        .checked_mul(u64::from(out_h))?
        .checked_mul(3)?;

    canvas
        .checked_add(tile_batch_buffers)?
        .checked_add(window_bytes)?
        .checked_add(rgb8_output)
}
