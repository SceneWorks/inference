//! Shared L2 text and vision encoder towers for Candle media families (`SW-7004`).
//!
//! Each encoder architecture lives once here and replaces duplicated per-family copies and
//! production `candle_transformers::models::{t5, clip, stable_diffusion::clip}` encoder calls:
//! - [`t5`] — T5 v1.1 and UMT5 encoders (FLUX, Mochi, Wan, Chroma, SD3, Supra2, Bernini, SCAIL-2).
//! - [`clip_text`] — CLIP-L, OpenCLIP-bigG, and CLIP-H text encoders (FLUX, SDXL, SD3, CLIP, SAM3, InstantID).
//! - [`clip_vision`] — HF CLIP ViT and OpenCLIP ViT vision encoders (SDXL, SVD, FLUX, CLIP, SCAIL-2, Kolors).

pub mod clip_text;
pub mod clip_vision;
pub mod t5;
