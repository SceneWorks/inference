//! # gen-core-kandinsky-imagesr
//!
//! Tensor-free contract crate for **Kandinsky ImageSR 2.0** (`kandinsky_imagesr_2`), shared by
//! both the Apple MLX (`mlx-gen`) and Windows/CUDA Candle (`candle-gen`) providers.
//!
//! Owns every backend-neutral piece of the upstream `kandinskylab/kandinsky-image-sr` pipeline:
//! - frozen architecture constants, calibrated creativity/timestep tables, and checked memory
//!   bounds ([`constants`]),
//! - strict UTF-8 JSON config loaders and local-path resource resolution ([`config`]),
//! - request validation, tile-grid planning, and execution-identity reporting ([`plan`]),
//! - exact upstream host math (replicate padding, boundary-aware Hanning window, Keys bicubic
//!   upsampling, chunked tiled execution driver with cancellation and progress) ([`tiling`]),
//! - 3D RoPE `cos`/`sin` table construction matching Diffusers `Kandinsky5RoPE3D` ([`rope`]).

pub mod config;
pub mod constants;
pub mod plan;
pub mod rope;
pub mod tiling;

pub use config::{
    reject_unsupported_load_slots, ImageSrResources, ModelIndexConfig, TransformerConfig,
    VaeConfig, COMPONENT_MODEL_INDEX, COMPONENT_TRANSFORMER, COMPONENT_TRANSFORMER_CONFIG,
    COMPONENT_VAE, COMPONENT_VAE_CONFIG, CONFIG_JSON_FILE, KNOWN_COMPONENTS, MODEL_INDEX_FILE,
    TRANSFORMER_SUBDIR, VAE_SUBDIR, WEIGHTS_SAFETENSORS_FILE,
};
pub use constants::{
    estimate_canvas_bytes, estimate_working_memory_bytes, AXES_DIMS, BAKED_LATENT_SIZE,
    BAKED_TIMESTEPS, CANVAS_BYTES_PER_PIXEL, CREATIVITY_TIMESTEPS_X1, CREATIVITY_TIMESTEPS_X2,
    CREATIVITY_TIMESTEPS_X4, DEFAULT_CREATIVITY, DEFAULT_OVERLAP, DEFAULT_SCALE,
    DEFAULT_TILE_BATCH_SIZE, DEFAULT_TILE_SIZE, FAMILY, FF_DIM, HEAD_DIM, IN_VISUAL_DIM,
    LAYER_NORM_EPS, LEGACY_X1_CREATIVITY_TIMESTEPS, MAX_CREATIVITY, MAX_OUTPUT_DIMENSION,
    MAX_OUTPUT_PIXELS, MAX_OVERLAP, MAX_SCALE, MAX_TILE_COUNT, MODEL_DIM, MODEL_ID, NUM_HEADS,
    NUM_VISUAL_BLOCKS, OUT_VISUAL_DIM, PATCH_SIZE, RMS_NORM_EPS, ROPE_MAX_PERIOD,
    TIMESTEP_MATCH_TOLERANCE, TIME_DIM, UPSTREAM_CODE_REPO, UPSTREAM_CODE_REVISION,
    UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION, VAE_SCALING_FACTOR, VAE_SHIFT_FACTOR,
    VAE_SPATIAL_DOWNSAMPLE,
};
pub use plan::{completed_execution_identity, Dims, ImageSrPlan};
pub use rope::build_rope_3d_cos_sin;
pub use tiling::{
    bicubic_upsample_nchw, boundary_aware_window, nchw_f32_to_rgb8, pad_to_min_tile_rgb_f32,
    rgb8_to_nchw_f32, run_tiled_imagesr, tile_positions,
};

#[cfg(test)]
mod tests;
