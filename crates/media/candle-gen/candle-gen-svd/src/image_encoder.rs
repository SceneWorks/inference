//! SVD image-conditioning encoder facade backed by the shared L2
//! [`candle_gen::towers::clip_vision::ClipVisionTower`] (`SW-7004`).

use candle_gen::candle_core::{Error, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::towers::clip_vision::{
    ClipVisionConfig, ClipVisionHead, ClipVisionLayout, ClipVisionTower,
};

use crate::config::ImageEncoderConfig;

/// The SVD image encoder: shared OpenCLIP ViT-H/14 body + CLS projection head.
pub struct SvdImageEncoder {
    tower: ClipVisionTower,
}

impl SvdImageEncoder {
    /// Build from the SVD `image_encoder/model.safetensors` VarBuilder (`vision_model.*` body +
    /// top-level `visual_projection.weight`).
    pub fn new(cfg: &ImageEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let vision_cfg = ClipVisionConfig {
            hidden: cfg.hidden_size,
            num_layers: cfg.num_hidden_layers,
            num_heads: cfg.num_attention_heads,
            patch: cfg.patch_size,
            image_size: cfg.image_size,
            num_channels: 3,
            mlp_dim: Some(cfg.intermediate_size),
            ln_eps: cfg.layer_norm_eps,
            quick_gelu: false,
            n_layers_used: None,
            layout: ClipVisionLayout::Hf,
            head: ClipVisionHead::ClsProjected {
                projection_dim: cfg.projection_dim,
            },
            attn_f32: false,
        };
        let tower = ClipVisionTower::from_var_builder(vb, &vision_cfg)
            .map_err(|e| Error::Msg(e.to_string()))?;
        Ok(Self { tower })
    }

    /// `pixel_values` NCHW `[B, 3, 224, 224]` (CLIP-normalized) → `image_embeds` `[B, projection_dim]` (f32).
    pub fn image_embeds(&self, pixel_values: &Tensor) -> Result<Tensor> {
        self.tower
            .image_embeds(pixel_values)
            .map_err(|e| Error::Msg(e.to_string()))
    }
}
