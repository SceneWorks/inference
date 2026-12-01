//! SCAIL-2's CLIP image encoder — thin facade over the shared L2
//! [`mlx_gen::towers::clip_vision::ClipVisionTower`] (`ClipVisionLayout::OpenClip`,
//! `n_layers_used = Some(31)`, `SW-7004`).

use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::towers::clip_vision::{
    ClipVisionConfig as SharedClipVisionConfig, ClipVisionHead, ClipVisionLayout, ClipVisionTower,
};
use mlx_gen::weights::Weights;
use mlx_gen::Result;
use mlx_rs::{Array, Dtype};

/// open-CLIP ViT visual-tower geometry. The shipped SCAIL-2 CLIP is always [`ClipVisionConfig::vit_h_14`].
#[derive(Clone, Debug)]
pub struct ClipVisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub dim: usize,
    pub num_heads: usize,
    /// Total transformer blocks (32 for ViT-H/14). The `use_31_block` path runs `num_layers - 1`.
    pub num_layers: usize,
    pub eps: f32,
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
            eps: 1e-5,
        }
    }

    /// Blocks actually executed by the `use_31_block` penultimate path.
    pub fn run_layers(&self) -> usize {
        self.num_layers - 1
    }

    fn to_shared(&self) -> SharedClipVisionConfig {
        SharedClipVisionConfig {
            hidden: self.dim as i32,
            num_layers: self.num_layers as i32,
            num_heads: self.num_heads as i32,
            patch: self.patch_size as i32,
            image_size: self.image_size as i32,
            num_channels: 3,
            ln_eps: self.eps,
            quick_gelu: false,
            n_layers_used: Some(self.run_layers()),
            layout: ClipVisionLayout::OpenClip,
            head: ClipVisionHead::None,
        }
    }
}

/// The SCAIL-2 CLIP visual tower (penultimate-feature extractor), backed by [`ClipVisionTower`].
pub struct ScailClip {
    tower: ClipVisionTower,
}

impl ScailClip {
    /// Load the visual tower from a `Weights` view (`onlyvisual` state dict).
    pub fn from_weights(w: &Weights, cfg: &ClipVisionConfig) -> Result<Self> {
        let shared_cfg = cfg.to_shared();
        let tower = ClipVisionTower::from_weights_with_prefix_and_loader(
            w,
            "",
            &shared_cfg,
            |weights, prefix, bias| mlx_gen::quant::lin(weights, prefix, bias, DEFAULT_GROUP_SIZE),
        )?;
        w.materialize_accessed()?;
        Ok(Self { tower })
    }

    /// Set the matmul compute dtype (f32 default; bf16 for production).
    pub fn set_compute_dtype(&mut self, dt: Dtype) {
        self.tower.set_compute_dtype(dt);
    }

    /// Encode a preprocessed pixel tensor `[B, 3, image_size, image_size]` → penultimate CLIP
    /// features `[B, num_patches + 1, dim]`.
    pub fn encode(&self, pixel: &Array) -> Result<Array> {
        self.tower.penultimate(pixel)
    }
}
