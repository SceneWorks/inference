//! CLIP ViT vision tower facade backed by the shared L2
//! [`mlx_gen::towers::clip_vision::ClipVisionTower`] (`SW-7004`), wiring SDXL's iOS quantum
//! pricing and guards.

use mlx_rs::Array;

use mlx_gen::towers::clip_vision::{
    ClipVisionConfig, ClipVisionHead, ClipVisionLayer, ClipVisionLayout, ClipVisionQuantumHooks,
    ClipVisionTower,
};
use mlx_gen::weights::Weights;
use mlx_gen::Result;

/// CLIP vision tower config. Defaults are the ViT-H/14 used by `h94/IP-Adapter`.
#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub hidden: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub patch: i32,
    pub image_size: i32,
    pub num_channels: i32,
    /// MLP activation: `quick_gelu` (`x·sigmoid(1.702x)`, OpenAI CLIP-L) vs exact `gelu` (OpenCLIP ViT-H).
    pub quick_gelu: bool,
}

impl VisionConfig {
    /// OpenCLIP ViT-H/14 (`models/image_encoder/config.json`).
    pub fn vit_h_14() -> Self {
        Self {
            hidden: 1280,
            num_layers: 32,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            quick_gelu: false,
        }
    }

    /// OpenAI CLIP ViT-L/14 (`openai/clip-vit-large-patch14`, `vision_model.*`).
    pub fn vit_l_14() -> Self {
        Self {
            hidden: 1024,
            num_layers: 24,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            quick_gelu: true,
        }
    }

    /// OpenAI CLIP ViT-L/14-336 (`openai/clip-vit-large-patch14-336`, Kolors IP-Adapter-Plus).
    pub fn vit_l_14_336() -> Self {
        Self {
            hidden: 1024,
            num_layers: 24,
            num_heads: 16,
            patch: 14,
            image_size: 336,
            num_channels: 3,
            quick_gelu: true,
        }
    }

    /// Token count = 1 class token + `(image_size / patch)²` patches.
    pub fn num_positions(&self) -> i32 {
        let grid = self.image_size / self.patch;
        grid * grid + 1
    }

    fn to_shared(&self) -> ClipVisionConfig {
        ClipVisionConfig {
            hidden: self.hidden,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            patch: self.patch,
            image_size: self.image_size,
            num_channels: self.num_channels,
            ln_eps: 1e-5,
            quick_gelu: self.quick_gelu,
            n_layers_used: None,
            layout: ClipVisionLayout::Hf,
            head: ClipVisionHead::None,
        }
    }
}

struct SdxlVisionQuantum;

impl SdxlVisionQuantum {
    fn embed_scratch(tower: &ClipVisionTower, pixel_values: &Array) -> u64 {
        let patch_weight = tower
            .hf_patch_weight()
            .expect("SDXL vision tower uses HF Conv2d layout");
        crate::ip_adapter::pricing::vision_embedding_scratch(
            &crate::quantum::activation_facts(pixel_values),
            &crate::quantum::activation_facts(patch_weight),
            tower.config().patch,
            tower.config().hidden,
        )
    }

    fn layer_scratch(layer: &ClipVisionLayer, x: &Array) -> u64 {
        crate::ip_adapter::pricing::vision_layer_scratch(
            &crate::quantum::activation_facts(x),
            layer.ln1_w().shape()[0] as u64,
            crate::quantum::linear_out(layer.fc1()),
            layer.num_heads(),
            layer.head_dim(),
        )
    }
}

impl ClipVisionQuantumHooks for SdxlVisionQuantum {
    fn open_scope(&self) -> Result<Option<mlx_gen::ios_quantum::Scope>> {
        Ok(Some(mlx_gen::ios_quantum::Scope::try_new()?))
    }

    fn embed_quantum(
        &self,
        tower: &ClipVisionTower,
        pixel_values: &Array,
    ) -> Option<(&'static str, u64)> {
        Some((
            crate::quantum::VISION_EMBEDDINGS,
            Self::embed_scratch(tower, pixel_values),
        ))
    }

    fn layer_quantum(
        &self,
        _layer_idx: usize,
        layer: &ClipVisionLayer,
        x: &Array,
    ) -> Option<(&'static str, u64)> {
        Some((crate::quantum::VISION_LAYER, Self::layer_scratch(layer, x)))
    }

    fn split_layer_attn_mlp(&self) -> bool {
        mlx_gen::ios_quantum::enabled()
    }
}

/// A loaded CLIP ViT vision tower backed by [`mlx_gen::towers::clip_vision::ClipVisionTower`].
pub struct ClipVisionEncoder {
    tower: ClipVisionTower,
}

impl ClipVisionEncoder {
    /// Load from an `image_encoder` checkpoint (`vision_model.*` prefix).
    pub fn from_weights(w: &Weights, cfg: &VisionConfig) -> Result<Self> {
        let tower = ClipVisionTower::from_weights(w, &cfg.to_shared())?;
        Ok(Self { tower })
    }

    /// Run the tower and return the HF-style hidden-state list: `[pre_ln_out, L0_out, ..., L{n-1}_out]`.
    pub fn hidden_states(&self, pixel_values: &Array) -> Result<Vec<Array>> {
        self.tower
            .hidden_states_with_hooks(pixel_values, &SdxlVisionQuantum)
    }

    /// The penultimate hidden state `[B, num_positions, hidden]` — runs only `num_layers - 1` layers.
    pub fn penultimate(&self, pixel_values: &Array) -> Result<Array> {
        self.tower
            .penultimate_with_hooks(pixel_values, &SdxlVisionQuantum)
    }

    /// The embedding quantum's price and body (sc-26270 proof tests).
    #[cfg(test)]
    pub(crate) fn embed_quantum_for_test(
        &self,
        pixel_values: &Array,
    ) -> (u64, impl Fn() -> Result<Array> + '_) {
        let pixels = pixel_values.clone();
        let scratch = SdxlVisionQuantum::embed_scratch(&self.tower, pixel_values);
        (scratch, move || self.tower.embed(&pixels))
    }

    /// One layer's guarded quantum body and price (sc-26270 proof tests).
    #[cfg(test)]
    pub(crate) fn layer_quantum_for_test(
        &self,
        index: usize,
        x: &Array,
    ) -> (u64, impl Fn() -> Result<Array> + '_) {
        let layer = &self.tower.layers()[index];
        let scratch = SdxlVisionQuantum::layer_scratch(layer, x);
        let x = x.clone();
        (scratch, move || {
            layer.forward(&x, None, mlx_gen::ios_quantum::enabled())
        })
    }
}
