//! Native CLIP vision tower and adapter for the published StarVector-1B snapshot.
//!
//! The checkpoint is not a Hugging Face `CLIPVisionModel`: it carries the project's original
//! OpenAI-CLIP style `VisionTransformer` weights and a BatchNorm-over-token-rows adapter.  Keeping
//! that distinction here prevents silently applying the later 8B SigLIP preprocessing/projection.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::primitives::Projection;
use mlx_rs::ops::{
    add, broadcast_to, concatenate_axis, multiply, rsqrt, sigmoid, split_sections, subtract,
};
use mlx_rs::Array;

use crate::error::{Error, Result};
use crate::primitives::attention::sdpa_bidirectional_within;
use crate::primitives::nn::{conv2d, layer_norm};
use crate::primitives::Weights;

/// Published StarVector-1B visual geometry: CLIP ViT-L/14-like, 224 pixels and 257 rows.
pub const IMAGE_SIZE: usize = 224;
pub const IMAGE_TOKENS: i32 = 257;
const WIDTH: i32 = 1024;
const PATCH: i32 = 14;
const HEADS: i32 = 16;
const LAYERS: usize = 23;

/// The image tower from `model.image_encoder`.
pub struct StarVectorClipVision {
    patch: Array,
    class_embedding: Array,
    positions: Array,
    ln_pre_weight: Array,
    ln_pre_bias: Array,
    layers: Vec<ClipBlock>,
    ln_vision_weight: Array,
    ln_vision_bias: Array,
}

impl StarVectorClipVision {
    /// Load every image-tower tensor from the exact StarVector-1B namespaced checkpoint.
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Self::from_weights_with_layers(w, prefix, LAYERS)
    }

    /// [`from_weights`](Self::from_weights) with an explicit depth — the published tower has
    /// [`LAYERS`]; a shallower one is a shape-valid test fixture.
    pub(crate) fn from_weights_with_layers(
        w: &Weights,
        prefix: &str,
        depth: usize,
    ) -> Result<Self> {
        let visual = |suffix: &str| format!("{prefix}.visual_encoder.{suffix}");
        let mut layers = Vec::with_capacity(depth);
        for index in 0..depth {
            layers.push(ClipBlock::from_weights(
                w,
                &visual(&format!("transformer.resblocks.{index}")),
            )?);
        }
        let model = Self {
            patch: w
                .require(&visual("conv1.weight"))?
                .transpose_axes(&[0, 2, 3, 1])?,
            class_embedding: w.require(&visual("class_embedding"))?.clone(),
            positions: w.require(&visual("positional_embedding"))?.clone(),
            ln_pre_weight: w.require(&visual("ln_pre.weight"))?.clone(),
            ln_pre_bias: w.require(&visual("ln_pre.bias"))?.clone(),
            layers,
            ln_vision_weight: w.require(&format!("{prefix}.ln_vision.weight"))?.clone(),
            ln_vision_bias: w.require(&format!("{prefix}.ln_vision.bias"))?.clone(),
        };
        w.verify_accessed_gpu_view()?;
        Ok(model)
    }

    /// Encode preprocessed NHWC `[B,224,224,3]` pixels into the 257 CLIP token rows.
    pub fn forward(&self, pixels: &Array) -> Result<Array> {
        let batch = pixels.shape()[0];
        let patches = conv2d(pixels, &self.patch, None, PATCH, 0)?.reshape(&[
            batch,
            IMAGE_TOKENS - 1,
            WIDTH,
        ])?;
        let class = self.class_embedding.reshape(&[1, 1, WIDTH])?;
        let class = broadcast_to(&class, &[batch, 1, WIDTH])?;
        let mut hidden = concatenate_axis(&[&class, &patches], 1)?;
        hidden = add(&hidden, &self.positions.reshape(&[1, IMAGE_TOKENS, WIDTH])?)?;
        hidden = layer_norm(
            &hidden,
            Some(&self.ln_pre_weight),
            Some(&self.ln_pre_bias),
            1e-5,
        )?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden)?;
        }
        layer_norm(
            &hidden,
            Some(&self.ln_vision_weight),
            Some(&self.ln_vision_bias),
            1e-5,
        )
    }

    /// Whether a StarVector-1B tensor belongs to the CLIP image encoder (`model.image_encoder.*`).
    pub(crate) fn is_vision_tensor(name: &str) -> bool {
        name.starts_with("model.image_encoder.")
    }

    /// Required header keys for on-demand CLIP validation before reading weights.
    pub(crate) fn required_keys(prefix: &str) -> Vec<String> {
        let visual = |suffix: &str| format!("{prefix}.visual_encoder.{suffix}");
        let mut keys = vec![
            visual("conv1.weight"),
            visual("class_embedding"),
            visual("positional_embedding"),
            visual("ln_pre.weight"),
            visual("ln_pre.bias"),
            format!("{prefix}.ln_vision.weight"),
            format!("{prefix}.ln_vision.bias"),
        ];
        for i in 0..LAYERS {
            let b = visual(&format!("transformer.resblocks.{i}"));
            keys.extend([
                format!("{b}.ln_1.weight"),
                format!("{b}.ln_1.bias"),
                format!("{b}.attn.in_proj_weight"),
                format!("{b}.attn.in_proj_bias"),
                format!("{b}.attn.out_proj.weight"),
                format!("{b}.attn.out_proj.bias"),
                format!("{b}.ln_2.weight"),
                format!("{b}.ln_2.bias"),
                format!("{b}.mlp.c_fc.weight"),
                format!("{b}.mlp.c_fc.bias"),
                format!("{b}.mlp.c_proj.weight"),
                format!("{b}.mlp.c_proj.bias"),
            ]);
        }
        keys
    }
}

/// On-demand staged wrapper for [`StarVectorClipVision`] (`SW-7429` / `OPT-2`).
pub(crate) struct StagedStarVectorClip {
    source: Option<(PathBuf, String)>,
    loaded: RefCell<Option<Rc<StarVectorClipVision>>>,
}

impl StagedStarVectorClip {
    pub(crate) fn resident(vision: StarVectorClipVision) -> Self {
        Self {
            source: None,
            loaded: RefCell::new(Some(Rc::new(vision))),
        }
    }

    pub(crate) fn on_demand(dir: &Path, prefix: impl Into<String>) -> Result<Self> {
        let prefix = prefix.into();
        let shards = Weights::dir_shards(dir)?;
        let headers = crate::load_memory::snapshot_header_bytes(&shards)
            .map_err(|e| Error::Msg(e.to_string()))?;
        let mut missing = StarVectorClipVision::required_keys(&prefix);
        missing.retain(|key| !headers.contains_key(key));
        if !missing.is_empty() {
            return Err(Error::Msg(format!(
                "starvector CLIP vision encoder is incomplete; missing {}",
                missing.join(", ")
            )));
        }
        Ok(Self {
            source: Some((dir.to_path_buf(), prefix)),
            loaded: RefCell::new(None),
        })
    }

    pub(crate) fn is_loaded(&self) -> bool {
        self.loaded.borrow().is_some()
    }

    pub(crate) fn get(&self) -> Result<Rc<StarVectorClipVision>> {
        if let Some(vision) = self.loaded.borrow().as_ref() {
            return Ok(vision.clone());
        }
        let (dir, prefix) = self.source.as_ref().ok_or_else(|| {
            Error::Msg("starvector CLIP: no backing snapshot to load from".into())
        })?;
        let prefix_dot = format!("{prefix}.");
        let w = Weights::from_dir_without(dir, |name| !name.starts_with(&prefix_dot))?;
        let vision = Rc::new(StarVectorClipVision::from_weights(&w, prefix)?);
        *self.loaded.borrow_mut() = Some(vision.clone());
        Ok(vision)
    }

    pub(crate) fn release(&self) {
        if self.source.is_some() {
            *self.loaded.borrow_mut() = None;
            mlx_rs::memory::clear_cache();
        }
    }

    /// RAII guard that releases a staged CLIP encoder and clears MLX's cache on drop.
    pub(crate) fn release_guard(&self) -> StarVectorClipReleaseGuard<'_> {
        StarVectorClipReleaseGuard { vision: self }
    }
}

/// RAII guard ensuring [`StagedStarVectorClip::release`] and [`mlx_rs::memory::clear_cache`] run
/// on both success and error paths.
pub(crate) struct StarVectorClipReleaseGuard<'a> {
    vision: &'a StagedStarVectorClip,
}

impl Drop for StarVectorClipReleaseGuard<'_> {
    fn drop(&mut self) {
        self.vision.release();
        mlx_rs::memory::clear_cache();
    }
}

struct ClipBlock {
    ln_1_weight: Array,
    ln_1_bias: Array,
    in_proj: Projection,
    out_proj: Projection,
    ln_2_weight: Array,
    ln_2_bias: Array,
    fc: Projection,
    mlp_proj: Projection,
}

impl ClipBlock {
    fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        Ok(Self {
            ln_1_weight: w.require(&key("ln_1.weight"))?.clone(),
            ln_1_bias: w.require(&key("ln_1.bias"))?.clone(),
            in_proj: Projection::from_named(
                w,
                &key("attn.in_proj_weight"),
                Some(w.require(&key("attn.in_proj_bias"))?.clone()),
                None,
            )?,
            out_proj: Projection::from_named(
                w,
                &key("attn.out_proj.weight"),
                Some(w.require(&key("attn.out_proj.bias"))?.clone()),
                None,
            )?,
            ln_2_weight: w.require(&key("ln_2.weight"))?.clone(),
            ln_2_bias: w.require(&key("ln_2.bias"))?.clone(),
            fc: Projection::from_named(
                w,
                &key("mlp.c_fc.weight"),
                Some(w.require(&key("mlp.c_fc.bias"))?.clone()),
                None,
            )?,
            mlp_proj: Projection::from_named(
                w,
                &key("mlp.c_proj.weight"),
                Some(w.require(&key("mlp.c_proj.bias"))?.clone()),
                None,
            )?,
        })
    }

    fn forward(&self, hidden: &Array) -> Result<Array> {
        let shape = hidden.shape();
        let (batch, sequence) = (shape[0], shape[1]);
        let normed = layer_norm(hidden, Some(&self.ln_1_weight), Some(&self.ln_1_bias), 1e-5)?;
        let qkv = self.in_proj.forward(&normed)?;
        let parts = split_sections(&qkv, &[WIDTH, 2 * WIDTH], 2)?;
        let head_dim = WIDTH / HEADS;
        let heads = |x: &Array| -> Result<Array> {
            Ok(x.reshape(&[batch, sequence, HEADS, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let query = heads(&parts[0])?;
        let key = heads(&parts[1])?;
        let value = heads(&parts[2])?;
        let attended = sdpa_bidirectional_within(
            &query,
            &key,
            &value,
            1.0 / (head_dim as f32).sqrt(),
            crate::models::qwen35::qwen4::SmallPieces::vision_attn_scores_cap(),
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[batch, sequence, WIDTH])?;
        let hidden = add(hidden, &self.out_proj.forward(&attended)?)?;
        let normed = layer_norm(
            &hidden,
            Some(&self.ln_2_weight),
            Some(&self.ln_2_bias),
            1e-5,
        )?;
        let mlp = self.fc.forward(&normed)?;
        let scale = Array::from_f32(1.702).as_dtype(mlp.dtype())?;
        let mlp = multiply(&mlp, &sigmoid(&multiply(&mlp, &scale)?)?)?;
        let mlp = self.mlp_proj.forward(&mlp)?;
        Ok(add(&hidden, &mlp)?)
    }
}

/// The StarVector image-to-language connector. The upstream checkpoint uses `BatchNorm1d(257)`
/// over `[batch, token_row, hidden]`, rather than a hidden-dimension LayerNorm.
pub struct StarVectorAdapter {
    fc: Projection,
    proj: Projection,
    norm_weight: Array,
    norm_bias: Array,
    running_mean: Array,
    running_var: Array,
}

impl StarVectorAdapter {
    /// Load `model.image_projection` from the published checkpoint.
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        let model = Self {
            fc: Projection::from_named(
                w,
                &key("c_fc.weight"),
                Some(w.require(&key("c_fc.bias"))?.clone()),
                None,
            )?,
            proj: Projection::from_named(
                w,
                &key("c_proj.weight"),
                Some(w.require(&key("c_proj.bias"))?.clone()),
                None,
            )?,
            norm_weight: w.require(&key("norm.weight"))?.clone(),
            norm_bias: w.require(&key("norm.bias"))?.clone(),
            running_mean: w.require(&key("norm.running_mean"))?.clone(),
            running_var: w.require(&key("norm.running_var"))?.clone(),
        };
        w.verify_accessed_gpu_view()?;
        Ok(model)
    }

    /// Map CLIP rows `[B,257,1024]` into decoder rows `[B,257,2048]`.
    pub fn forward(&self, image: &Array) -> Result<Array> {
        let hidden = self.fc.forward(image)?;
        let hidden = multiply(&hidden, &sigmoid(&hidden)?)?;
        let hidden = self.proj.forward(&hidden)?;
        let row = |x: &Array| x.reshape(&[1, IMAGE_TOKENS, 1]);
        let eps = Array::from_f32(1e-5).as_dtype(hidden.dtype())?;
        let centered = subtract(&hidden, &row(&self.running_mean)?)?;
        let normalized = multiply(&centered, &rsqrt(&add(&row(&self.running_var)?, &eps)?)?)?;
        Ok(add(
            &multiply(&normalized, &row(&self.norm_weight)?)?,
            &row(&self.norm_bias)?,
        )?)
    }
}
