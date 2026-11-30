//! CLIP-ViT-L/14 image encoder for the XLabs FLUX IP-Adapter (sc-3622), backed by the shared L2
//! [`mlx_gen::towers::clip_vision::ClipVisionTower`] (`SW-7004`).

use mlx_rs::Array;

use mlx_gen::media::Image;
use mlx_gen::towers::clip_vision::{ClipVisionConfig, ClipVisionTower};
use mlx_gen::weights::Weights;
use mlx_gen::Result;
use mlx_gen_sdxl::preprocess_clip_image;

/// The XLabs IP-Adapter image tower: ViT-L/14 body + the `CLIPVisionModelWithProjection` head.
pub struct FluxIpImageEncoder {
    tower: ClipVisionTower,
}

impl FluxIpImageEncoder {
    /// Load from an `openai/clip-vit-large-patch14` checkpoint: the `vision_model.*` body +
    /// `vision_model.post_layernorm.*` + top-level `visual_projection.weight`.
    pub fn from_weights(w: &Weights) -> Result<Self> {
        let cfg = ClipVisionConfig::vit_l_14().with_cls_projection();
        let tower = ClipVisionTower::from_weights(w, &cfg)?;
        Ok(Self { tower })
    }

    /// `pixel_values` NHWC `[B, 224, 224, 3]` (CLIP-normalised) → `image_embeds` `[B, 768]` (f32).
    pub fn image_embeds(&self, pixel_values: &Array) -> Result<Array> {
        self.tower.image_embeds(pixel_values)
    }

    /// Reference image → `image_embeds` `[1, 768]`. CLIP preprocess (resize/center-crop 224² +
    /// mean/std) → tower → projection head.
    pub fn encode(&self, image: &Image) -> Result<Array> {
        let pixel_values = preprocess_clip_image(image)?;
        self.image_embeds(&pixel_values)
    }

    /// Encode the diffusers `negative_ip_adapter_image = zeros` contract using a 1×1 black pixel.
    pub fn encode_black(&self) -> Result<Array> {
        let black = Image {
            width: 1,
            height: 1,
            pixels: vec![0u8; 3],
        };
        self.encode(&black)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_image_preprocess_is_size_invariant() {
        let black = |w: u32, h: u32| Image {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 3) as usize],
        };
        let max_abs = |x: &Array, y: &Array| {
            mlx_rs::ops::max(
                mlx_rs::ops::abs(mlx_rs::ops::subtract(x, y).unwrap()).unwrap(),
                None,
            )
            .unwrap()
            .item::<f32>()
        };
        let a = preprocess_clip_image(&black(1, 1)).unwrap();
        let b = preprocess_clip_image(&black(64, 64)).unwrap();
        let c = preprocess_clip_image(&black(224, 224)).unwrap();
        assert_eq!(a.shape(), b.shape());
        assert_eq!(
            max_abs(&a, &b),
            0.0,
            "1×1 vs 64×64 black preprocess identical"
        );
        assert_eq!(
            max_abs(&a, &c),
            0.0,
            "1×1 vs 224×224 black preprocess identical"
        );
    }
}
