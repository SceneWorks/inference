//! Nano's native MLX Pixtral encoder. An image owns a noncausal attention
//! sequence and projects into BF16 language rows after spatial merging.

use super::{
    decoder::{admit_device, native},
    weights::Weights,
};
use crate::{
    decode::cancel::check_prefill,
    error::to_core,
    primitives::{
        activation::{gelu_tanh, ActivationRole},
        attention::BidirectionalPrecision,
        nn::{linear, rms_norm, silu_fp32},
        rope::apply_rope,
    },
    Result,
};
use core_llm::nemochonk::{
    vision::{
        grid::{ImageGrid, VISION_HEAD_DIM},
        PreparedImage,
    },
    ImageInput, HIDDEN_SIZE, PATCH_SIZE, SPATIAL_MERGE_SIZE, VISION_HEADS, VISION_HIDDEN_SIZE,
    VISION_LAYERS,
};
use mlx_layers::{exec_policy::MlxExecPolicy, gen_core::exec_policy::ExecPolicy as _};
use mlx_rs::{
    ops::{add, concatenate_axis, multiply},
    Array, Dtype,
};

const DIM: i32 = VISION_HIDDEN_SIZE as i32;
const HEAD: i32 = VISION_HEAD_DIM as i32;
const P: i32 = PATCH_SIZE as i32;
const M: i32 = SPATIAL_MERGE_SIZE as i32;

pub(crate) struct EncodedImage {
    pub(crate) rows: Array,
    grid: ImageGrid,
}

impl EncodedImage {
    /// Replace [IMG] slots only, preserving text and row markers in a chunk.
    pub(crate) fn insert(&self, embeddings: &Array, chunk_start: usize) -> core_llm::Result<Array> {
        admit_device()?;
        let [length, width] = *embeddings.shape() else {
            return Err(core_llm::Error::InvalidRequest(
                "expected a matrix of Nano embeddings".into(),
            ));
        };
        if width != HIDDEN_SIZE as i32 || embeddings.dtype() != Dtype::Bfloat16 {
            return Err(core_llm::Error::InvalidRequest(
                "expected Nano BF16 text rows".into(),
            ));
        }
        let Some(order) = self.grid.embedding_indices(chunk_start, length as usize)? else {
            return Ok(embeddings.clone());
        };
        let indices = Array::from_slice(&order, &[length]);
        let joined =
            concatenate_axis(&[embeddings, &self.rows], 0).map_err(core_llm::Error::backend)?;
        joined
            .take_axis(indices, 0)
            .map_err(core_llm::Error::backend)
    }
}

pub(crate) struct Tower<'a> {
    weights: &'a Weights,
}

impl<'a> Tower<'a> {
    pub(crate) fn load(weights: &'a Weights) -> Self {
        Self { weights }
    }

    pub(crate) fn encode(&self, input: &ImageInput<'_>) -> core_llm::Result<EncodedImage> {
        admit_device()?;
        check_prefill().map_err(to_core)?;
        let image = input.prepare()?;
        if image.geometry != input.geometry {
            return Err(core_llm::Error::InvalidRequest(
                "stale Nano image geometry".into(),
            ));
        }
        let grid = ImageGrid::new(image.geometry, input.span.clone())?;
        let rows = self.forward(image, &grid).map_err(to_core)?;
        Ok(EncodedImage { rows, grid })
    }

    fn project(&self, x: &Array, stem: &str) -> Result<Array> {
        native(self.weights.projection(stem, x))
    }

    fn norm(&self, x: &Array, name: &str) -> Result<Array> {
        let weight = native(self.weights.get(&format!("{name}.weight")))?;
        Ok(rms_norm(
            &x.as_dtype(Dtype::Float32)?,
            &weight.as_dtype(Dtype::Float32)?,
            1e-5,
        )?
        .as_dtype(Dtype::Bfloat16)?)
    }

    fn forward(&self, image: PreparedImage, grid: &ImageGrid) -> Result<Array> {
        check_prefill()?;
        let (h, w) = image.geometry.patch_grid();
        let (h, w) = (h as i32, w as i32);
        let n = h * w;
        // Stride equals kernel width: the flattened [C, kh, kw] patches
        // hit the shared matrix projection without installing a conv layer.
        let pixels =
            Array::from_slice(&image.pixels_chw, &[3, h, P, w, P]).as_dtype(Dtype::Bfloat16)?;
        let patches = pixels
            .transpose_axes(&[1, 3, 0, 2, 4])?
            .reshape(&[n, 3 * P * P])?;
        let patch = native(self.weights.get("vision_encoder.patch_conv.weight"))?
            .reshape(&[DIM, 3 * P * P])?;
        let mut x = self.norm(&linear(&patches, &patch, None)?, "vision_encoder.ln_pre")?;
        let (cos, sin) = grid.rotary_tables();
        let cos = Array::from_slice(&cos, &[1, n, HEAD]);
        let sin = Array::from_slice(&sin, &[1, n, HEAD]);
        let exec = MlxExecPolicy::new();
        for index in 0..VISION_LAYERS {
            check_prefill()?;
            let path = format!("vision_encoder.transformer.layers.{index}");
            let z = self.norm(&x, &format!("{path}.attention_norm"))?;
            let heads = |suffix: &str, rotate: bool| -> Result<Array> {
                let y = self
                    .project(&z, &format!("{path}.attention.w{suffix}"))?
                    .reshape(&[1, n, VISION_HEADS as i32, HEAD])?;
                let y = if rotate {
                    apply_rope(&y.as_dtype(Dtype::Float32)?, &cos, &sin, true)?
                        .as_dtype(Dtype::Bfloat16)?
                } else {
                    y
                };
                Ok(y.transpose_axes(&[0, 2, 1, 3])?)
            };
            // Round normalized probabilities before PV. The shared primitive
            // checks prefill cancellation between score tiles.
            let mixed = BidirectionalPrecision::F32Scores
                .attend(
                    &heads("q", true)?,
                    &heads("k", true)?,
                    &heads("v", false)?,
                    1.0 / (HEAD as f32).sqrt(),
                    Some(16 * 1024 * 1024),
                )?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[n, DIM])?
                .as_dtype(Dtype::Bfloat16)?;
            x = add(&x, &self.project(&mixed, &format!("{path}.attention.wo"))?)?;
            check_prefill()?;
            let z = self.norm(&x, &format!("{path}.ffn_norm"))?;
            let ffn = format!("{path}.feed_forward");
            let gate = silu_fp32(&self.project(&z, &format!("{ffn}.w1"))?)?;
            let hidden = multiply(&gate, &self.project(&z, &format!("{ffn}.w3"))?)?;
            x = add(&x, &self.project(&hidden, &format!("{ffn}.w2"))?)?;
            exec.materialize(&x)?;
        }
        check_prefill()?;
        // F.unfold gathers [channel, y_in_cell, x_in_cell] per merged row.
        let groups = self
            .norm(&x, "pre_mm_projector_norm")?
            .reshape(&[h / M, M, w / M, M, DIM])?
            .transpose_axes(&[0, 2, 4, 1, 3])?
            .reshape(&[n / (M * M), DIM * M * M])?;
        let merged = self.project(&groups, "patch_merger.merging_layer")?;
        let projected = self.project(&merged, "vision_language_adapter.w_in")?;
        let activated =
            gelu_tanh(&projected, ActivationRole::VisionEncoder)?.as_dtype(Dtype::Bfloat16)?;
        let rows = self.project(&activated, "vision_language_adapter.w_out")?;
        exec.materialize(&rows)?;
        check_prefill()?;
        Ok(rows)
    }
}
