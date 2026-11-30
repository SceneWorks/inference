//! Shared CLIP-L and T5 text encoders (re-exported facade over [`crate::towers`], `SW-7004`).
//!
//! All canonical encoder implementations now live in [`crate::towers::clip_text`] and
//! [`crate::towers::t5`]. This module preserves the historical `candle_gen::text_encoder::{
//! ClipConfig, ClipTextEncoder, T5Config, T5Encoder}` surface for existing callers.

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

pub use crate::towers::clip_text::{
    ClipActivation, ClipTextConfig, ClipTextTower, EosPoolStrategy,
};
pub use crate::towers::t5::{RelPosBiasMode, T5Config, T5Encoder, T5FfnSpec, T5HfSpec, T5Storage};

/// Fixed CLIP-L text config FLUX uses (identical across schnell/dev).
pub struct ClipConfig {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
}

impl ClipConfig {
    pub fn flux() -> Self {
        Self {
            vocab_size: 49408,
            embed_dim: 768,
            intermediate_size: 3072,
            max_position_embeddings: 77,
            num_hidden_layers: 12,
            num_attention_heads: 12,
        }
    }

    pub fn to_tower_config(&self) -> ClipTextConfig {
        ClipTextConfig {
            vocab_size: self.vocab_size,
            embed_dim: self.embed_dim,
            activation: ClipActivation::QuickGelu,
            intermediate_size: self.intermediate_size,
            max_position_embeddings: self.max_position_embeddings,
            pad_with: None,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            projection_dim: self.embed_dim,
            layer_norm_eps: crate::towers::clip_text::CLIP_LN_EPS,
        }
    }
}

/// FLUX CLIP-L pooled text encoder backed by [`crate::towers::clip_text::ClipTextEncoder`].
pub struct ClipTextEncoder {
    inner: crate::towers::clip_text::ClipTextEncoder,
}

impl ClipTextEncoder {
    /// Load from `vb` rooted at the CLIP `text_model.` prefix (`vb.pp("text_model")`).
    pub fn new(cfg: &ClipConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            inner: crate::towers::clip_text::ClipTextEncoder::new(&cfg.to_tower_config(), vb)?,
        })
    }

    /// Load the native BFL dense CLIP-L checkpoint.
    pub fn new_bfl(cfg: &ClipConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            inner: crate::towers::clip_text::ClipTextEncoder::new_bfl(&cfg.to_tower_config(), vb)?,
        })
    }

    /// Pooled `[B, embed_dim]` vector at each row's argmax (EOS) token.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.inner.forward(input_ids)
    }
}
