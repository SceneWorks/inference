//! Z-Image text encoder — a Qwen3-4B decoder-only LM backed by [`mlx_llm::CausalLm`] and
//! [`mlx_llm::TapPolicy::penultimate`] that turns the prompt into `cap_feats` (the DiT's
//! `Conditioning`).
//!
//! Qwen3-style (not Qwen2): per-head `q_norm`/`k_norm`, **no biases**, HF half-split RoPE,
//! GQA (32 query / 8 kv heads), pre-norm residual blocks. The encoder returns the **second-to-
//! last** layer's hidden states (no final norm, early exit after layer `n_layers - 2`).

pub mod encoder;
pub(crate) mod stream;

pub use encoder::{TextEncoder, ZTextEncoderConfig};
// The HF half-split text RoPE is identical across families and now lives in core (F-006).
pub use mlx_gen::nn::TextRope;

/// Epsilon for the per-head `q_norm`/`k_norm`. Z-Image's text encoder is exactly Qwen3-4B, whose
/// released `config.json` carries `rms_norm_eps: 1e-06` and declares no separate qk-norm epsilon —
/// HF's `Qwen3Attention` builds both per-head norms with `config.rms_norm_eps`, the same value the
/// block-level norms take. `ENCODER_CONTRACT.qk_norm_eps` in `lib.rs` publishes the same number.
#[allow(dead_code)]
pub(crate) const QK_NORM_EPS: f32 = 1e-6;

// The `{prefix}.{leaf}` key builder is the shared core helper (sc-27429).
pub(crate) use mlx_gen::weights::join;
