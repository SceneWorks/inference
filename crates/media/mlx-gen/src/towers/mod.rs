//! Shared L2 text and vision encoder towers for MLX media families (`SW-7004`).
//!
//! Each encoder architecture lives once here and is parameterized by config, key layout,
//! activation, masking mode, head/projection, and optional iOS quantum hooks:
//! - [`t5`] — T5 v1.1 and UMT5 encoders (FLUX, Chroma, Mochi, SD3, Supra2, Wan, Krea-Realtime, SCAIL-2, Bernini).
//! - [`clip_text`] — CLIP-L, OpenCLIP-bigG, and CLIP-H text encoders (SDXL, FLUX, SD3, CLIP, SAM3, InstantID).
//! - [`clip_vision`] — HF CLIP ViT and OpenCLIP ViT vision encoders (SDXL, SVD, FLUX, CLIP, SCAIL-2, Kolors).

pub mod clip_text;
pub mod clip_vision;
pub mod t5;
