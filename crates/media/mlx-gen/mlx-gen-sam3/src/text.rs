//! SAM3 text encoder — thin facade over the shared L2
//! [`mlx_gen::towers::clip_text::ClipTextTower`] (`ClipMaskMode::CausalPadding`,
//! `ClipHeadConfig::PerTokenProjected`, `SW-7004`).

use std::path::Path;

use mlx_rs::Array;

use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use mlx_gen::towers::clip_text::{
    ClipActivation, ClipHeadConfig, ClipMaskMode, ClipTextConfig, ClipTextTower, EosPoolStrategy,
};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use crate::config::Sam3TextConfig;

/// SAM3 text encoder: CLIP text tower → final LayerNorm → 1024→256 projection.
pub struct Sam3TextEncoder {
    tower: ClipTextTower,
}

impl Sam3TextEncoder {
    /// Load from a `facebook/sam3` weight map. `clip_prefix` is typically
    /// `"detector_model.text_encoder.text_model"`; `proj_prefix` is `"detector_model.text_projection"`.
    pub fn from_weights(
        w: &Weights,
        clip_prefix: &str,
        proj_prefix: &str,
        cfg: &Sam3TextConfig,
    ) -> Result<Self> {
        let tower_cfg = ClipTextConfig {
            num_layers: cfg.num_hidden_layers as usize,
            model_dims: cfg.hidden_size,
            num_heads: cfg.num_attention_heads,
            max_length: cfg.max_position_embeddings,
            vocab_size: cfg.vocab_size,
            projection_dim: Some(cfg.projection_dim),
            activation: ClipActivation::GeluExact,
            layer_norm_eps: cfg.layer_norm_eps,
            mask_mode: ClipMaskMode::CausalPadding,
            eos_pool: EosPoolStrategy::FirstArgmax,
            head: ClipHeadConfig::PerTokenProjected {
                prefix: proj_prefix.to_owned(),
                bias: None,
            },
        };
        let tower = ClipTextTower::from_weights_with_linear_loader(
            w,
            clip_prefix,
            &tower_cfg,
            DEFAULT_GROUP_SIZE,
            |weights, name, _bias| crate::load_linear(weights, name),
        )?;
        Ok(Self { tower })
    }

    /// Quantize the CLIP attention/MLP projections + the 1024→256 text projection (Q8/Q4). Token
    /// and position embeddings stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.tower.quantize_linears_if_aligned(bits)
    }

    /// Encode `input_ids` `[1, N]` (int32) with a key-padding `attention_mask` (`1` = real token).
    /// Returns the projected text features `[1, N, 256]` (the DETR-stack conditioning).
    pub fn forward(&self, input_ids: &Array, attention_mask: &[i32]) -> Result<Array> {
        self.tower
            .forward_with_padding_mask(input_ids, attention_mask)?
            .projected_tokens
            .ok_or_else(|| Error::Msg("sam3 text: missing per-token projection output".into()))
    }
}

/// CLIP tokenizer for SAM3 concept prompts — the shipped `tokenizer.json` (lowercased word-BPE,
/// BOS 49406 / EOS 49407), padded to `max_position_embeddings` (32) with the EOS/pad token.
pub struct Sam3Tokenizer {
    inner: TextTokenizer,
}

impl Sam3Tokenizer {
    /// Load from the `facebook/sam3` `tokenizer.json`.
    pub fn from_file(tokenizer_json: impl AsRef<Path>, cfg: &Sam3TextConfig) -> Result<Self> {
        let config = TokenizerConfig {
            max_length: cfg.max_position_embeddings as usize,
            pad_token_id: cfg.pad_token_id,
            chat_template: ChatTemplate::None,
            pad_to_max_length: true,
        };
        Ok(Self {
            inner: TextTokenizer::from_file(tokenizer_json, config)?,
        })
    }

    /// Tokenize a concept phrase → `input_ids[1, 32]` (int32) + the key-padding `attention_mask`.
    pub fn encode(&self, text: &str) -> Result<(Array, Vec<i32>)> {
        let out = self.inner.tokenize(text)?;
        let n = out.ids.len() as i32;
        Ok((Array::from_slice(&out.ids, &[1, n]), out.mask))
    }
}
