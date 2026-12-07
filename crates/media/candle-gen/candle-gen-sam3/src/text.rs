//! SAM3 text encoder facade backed by the shared L2
//! [`candle_gen::towers::clip_text::ClipTextTower`] (`SW-7004`).

use std::path::Path;

use candle_gen::candle_core::{Device, Tensor};
use candle_gen::gen_core::Quant;
use candle_gen::towers::clip_text::{ClipActivation, ClipTextConfig, ClipTextTower};
use candle_gen::{CandleError, Result};
use tokenizers::Tokenizer;

use crate::common::Weights;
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
            vocab_size: cfg.vocab_size,
            embed_dim: cfg.hidden_size,
            activation: ClipActivation::GeluErf,
            intermediate_size: cfg.intermediate_size,
            max_position_embeddings: cfg.max_position_embeddings,
            pad_with: None,
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            projection_dim: cfg.projection_dim,
            layer_norm_eps: cfg.layer_norm_eps,
        };
        let tower = ClipTextTower::from_weights_dtype(
            &tower_cfg,
            w.inner(),
            clip_prefix,
            Some(proj_prefix),
            w.dtype(),
        )?;
        Ok(Self { tower })
    }

    /// Encode `input_ids` `[1, N]` with a key-padding `attention_mask` (`1` = real token).
    /// Returns the projected text features `[1, N, 256]`.
    pub fn forward(&self, input_ids: &Tensor, attention_mask: &[i32]) -> Result<Tensor> {
        Ok(self
            .tower
            .forward_with_padding_mask(input_ids, attention_mask)?)
    }

    /// Affine-quantize the CLIP layers' attention/MLP projections + the 1024→256 `text_projection`.
    pub fn quantize(&mut self, quant: Quant) -> Result<()> {
        Ok(self.tower.quantize_int8_fast(quant)?)
    }

    /// Resident storage bytes for this text encoder tower.
    pub fn resident_weight_bytes(&self) -> usize {
        self.tower.resident_weight_bytes()
    }

    /// Whether every encoder-layer linear projection has been folded to quantized storage.
    #[cfg(test)]
    pub(crate) fn all_projections_quantized(&self) -> bool {
        self.tower.all_projections_packed()
    }
}

/// CLIP tokenizer for SAM3 concept prompts.
pub struct Sam3Tokenizer {
    inner: Tokenizer,
    max_length: usize,
    pad_token_id: u32,
}

impl Sam3Tokenizer {
    /// Load from the `facebook/sam3` `tokenizer.json`.
    pub fn from_file(tokenizer_json: impl AsRef<Path>, cfg: &Sam3TextConfig) -> Result<Self> {
        let inner = candle_gen::gen_core::__model_input_reader!(
            Tokenizer::from_file(tokenizer_json.as_ref()),
            "candle-gen-sam3::text::Sam3Tokenizer::from_file/tokenizer",
            Tokenizer,
            tokenizer_json.as_ref(),
            |actual_path| Tokenizer::from_file(actual_path)
        )
        .map_err(|e| CandleError::Msg(format!("sam3 tokenizer: {e}")))?;
        Ok(Self {
            inner,
            max_length: cfg.max_position_embeddings,
            pad_token_id: cfg.pad_token_id as u32,
        })
    }

    /// Tokenize a concept phrase → `input_ids[1, max_length]` (U32) + `attention_mask`.
    pub fn encode(&self, text: &str, device: &Device) -> Result<(Tensor, Vec<i32>)> {
        let encoding = self
            .inner
            .encode(text, true)
            .map_err(|e| CandleError::Msg(format!("sam3 tokenizer: {e}")))?;
        let mut ids: Vec<u32> = encoding.get_ids().to_vec();
        let max = self.max_length;
        if ids.len() > max {
            ids.truncate(max);
        }
        let mut mask: Vec<i32> = vec![1; ids.len()];
        if ids.len() < max {
            ids.resize(max, self.pad_token_id);
            mask.resize(max, 0);
        }
        let n = ids.len();
        let ids_tensor = Tensor::from_vec(ids, (1, n), device)?;
        Ok((ids_tensor, mask))
    }
}
