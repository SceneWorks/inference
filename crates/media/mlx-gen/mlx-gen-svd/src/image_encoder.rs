//! SVD image-conditioning encoder — the `CLIPVisionModelWithProjection` (OpenCLIP ViT-H/14),
//! backed directly by the shared L2 [`mlx_gen::towers::clip_vision::ClipVisionTower`] (`SW-7004`).

use mlx_rs::Array;

use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::towers::clip_vision::{ClipVisionConfig, ClipVisionTower};
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use crate::config::ImageEncoderConfig;

/// The SVD image encoder: shared ViT-H/14 body + `post_layernorm` + `visual_projection` head.
pub struct SvdImageEncoder {
    tower: ClipVisionTower,
}

impl SvdImageEncoder {
    /// Load from the SVD `image_encoder/model.safetensors` (`vision_model.*` body +
    /// `vision_model.post_layernorm.*` + top-level `visual_projection.weight`).
    pub fn from_weights(w: &Weights, _cfg: &ImageEncoderConfig) -> Result<Self> {
        let cfg = ClipVisionConfig::vit_h_14().with_cls_projection();
        let tower = ClipVisionTower::from_weights_with_prefix_and_loader(
            w,
            "vision_model",
            &cfg,
            |weights, base, bias| mlx_gen::quant::lin(weights, base, bias, DEFAULT_GROUP_SIZE),
        )?;
        Ok(Self { tower })
    }

    /// `pixel_values` NHWC `[B, 224, 224, 3]` (CLIP-normalized) → `image_embeds` `[B, projection_dim]` (f32).
    pub fn image_embeds(&self, pixel_values: &Array) -> Result<Array> {
        self.tower.image_embeds(pixel_values)
    }
}
