//! Ideogram 4's **Qwen3-VL-8B-Instruct** text encoder (text path only — the vision tower is
//! unused for text-to-image), backed by the shared [`mlx_llm::CausalLm`] decoder and
//! [`mlx_llm::TapPolicy`] (`TapCombine::InterleaveLastDim`, `FinalNormPolicy::None`).
//!
//! A 36-layer decoder-only LM whose hidden states at the 13 indices in
//! [`crate::config::EXTRACTED_LAYERS`] (`0,3,…,33,35`) are interleaved into the
//! `13·4096 = 53248`-wide features the DiT projects (`llm_cond_proj`).

pub mod encoder;

pub use encoder::Ideogram4TextEncoder;
