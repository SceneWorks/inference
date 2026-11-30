//! Qwen2.5-VL text encoder (text path) — the decoder-only LM that turns the prompt into the
//! transformer's conditioning, backed by [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy`].
//!
//! Qwen2.5-style (vs Z-Image's Qwen3): **biases on q/k/v** (o_proj bias-less), **no per-head
//! q_norm/k_norm**, and the **final RMSNorm is applied** (the returned hidden states are the
//! last layer's, normed). GQA (28 query / 4 kv heads), HF half-split RoPE (θ=1e6), SwiGLU MLP,
//! pre-norm residual blocks.

pub mod encoder;
pub mod vision;
pub mod vision_language;

pub use encoder::{QwenTextEncoder, QwenTextEncoderConfig};
pub use vision_language::QwenVisionLanguageEncoder;
// The HF half-split text RoPE is identical across families and now lives in core (F-006).
pub use mlx_gen::nn::TextRope;

// The `{prefix}.{leaf}` key builder is the shared core helper (sc-27429).
pub(crate) use mlx_gen::weights::join;
