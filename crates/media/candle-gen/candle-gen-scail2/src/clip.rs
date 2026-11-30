//! SCAIL-2's CLIP image encoder facade backed by the shared L2
//! [`candle_gen::towers::clip_vision::ClipVisionTower`] (`ClipVisionLayout::OpenClip`,
//! `n_layers_used = Some(31)`, `SW-7004`).

use candle_gen::candle_core::{Error, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::towers::clip_vision::{
    ClipVisionConfig as SharedClipVisionConfig, ClipVisionHead, ClipVisionLayout, ClipVisionTower,
};

/// open-CLIP ViT visual-tower geometry. The shipped SCAIL-2 CLIP is always [`ClipVisionConfig::vit_h_14`].
#[derive(Clone, Debug)]
pub struct ClipVisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub dim: usize,
    pub num_heads: usize,
    /// Total transformer blocks (32 for ViT-H/14). The `use_31_block` path runs `num_layers - 1`.
    pub num_layers: usize,
    /// FFN inner dim (mlp_ratio 4 → 5120 for ViT-H/14).
    pub mlp_dim: usize,
    pub eps: f64,
}

impl ClipVisionConfig {
    /// open-CLIP XLM-RoBERTa ViT-H/14 (the SCAIL-2 / Wan-I2V image encoder).
    pub fn vit_h_14() -> Self {
        Self {
            image_size: 224,
            patch_size: 14,
            dim: 1280,
            num_heads: 16,
            num_layers: 32,
            mlp_dim: 5120,
            eps: 1e-5,
        }
    }

    /// Blocks actually executed by the `use_31_block` penultimate path.
    pub fn run_layers(&self) -> usize {
        self.num_layers - 1
    }

    /// Tokens per image (`(image_size / patch_size)² + 1` cls).
    pub fn num_tokens(&self) -> usize {
        let p = self.image_size / self.patch_size;
        p * p + 1
    }

    fn to_shared(&self) -> SharedClipVisionConfig {
        SharedClipVisionConfig {
            hidden: self.dim,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            patch: self.patch_size,
            image_size: self.image_size,
            num_channels: 3,
            mlp_dim: Some(self.mlp_dim),
            ln_eps: self.eps,
            quick_gelu: false,
            n_layers_used: Some(self.run_layers()),
            layout: ClipVisionLayout::OpenClip,
            head: ClipVisionHead::None,
            attn_f32: false,
        }
    }
}

/// The SCAIL-2 CLIP visual tower (penultimate-feature extractor), backed by [`ClipVisionTower`].
pub struct ScailClip {
    tower: ClipVisionTower,
}

impl ScailClip {
    /// Load the visual tower from a `VarBuilder` over the de-prefixed `onlyvisual` state dict.
    pub fn new(vb: VarBuilder, cfg: &ClipVisionConfig) -> Result<Self> {
        let tower = ClipVisionTower::from_var_builder(vb, &cfg.to_shared())
            .map_err(|e| Error::Msg(e.to_string()))?;
        Ok(Self { tower })
    }

    /// Encode a preprocessed pixel tensor `[B, 3, image_size, image_size]` (f32) → penultimate CLIP
    /// features `[B, num_tokens, dim]`.
    pub fn encode(&self, pixel: &Tensor) -> Result<Tensor> {
        self.tower
            .penultimate(pixel)
            .map_err(|e| Error::Msg(e.to_string()))
    }
}
