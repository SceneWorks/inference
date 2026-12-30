//! Nano's BF16 Pixtral encoder and language projector. Each image attends
//! independently, and its features can be reused across prompt chunks.

use super::{rms, weights::Weights};
use crate::{
    decode::cancel::{check_canceled, current_cancel},
    error::to_core,
    primitives::{
        nn::{gelu, linear, silu_round_once},
        rope::apply_rope,
    },
    Result,
};
use candle_core::{DType, Tensor};
use candle_layers::attention::{AttentionBudget, AttentionOp, AttentionPlan};
use core_llm::nemochonk::{
    vision::{
        grid::{ImageGrid, VISION_HEAD_DIM as HEAD},
        PreparedImage,
    },
    ImageInput, HIDDEN_SIZE, PATCH_SIZE as P, SPATIAL_MERGE_SIZE as M, VISION_HEADS,
    VISION_HIDDEN_SIZE as DIM, VISION_LAYERS,
};

pub(crate) struct EncodedImage {
    pub(crate) rows: Tensor,
    grid: ImageGrid,
}

impl EncodedImage {
    /// Replace [IMG] slots only. The prefill chunk may cut through a patch row.
    pub(crate) fn insert(
        &self,
        embeddings: &Tensor,
        chunk_start: usize,
    ) -> core_llm::Result<Tensor> {
        let (length, width) = embeddings.dims2().map_err(core_llm::Error::backend)?;
        if width != HIDDEN_SIZE || embeddings.dtype() != DType::BF16 {
            return Err(core_llm::Error::InvalidRequest(
                "expected Nano BF16 text rows".into(),
            ));
        }
        let Some(order) = self.grid.embedding_indices(chunk_start, length)? else {
            return Ok(embeddings.clone());
        };
        let gather = || -> candle_core::Result<Tensor> {
            let indices = Tensor::from_vec(order, length, embeddings.device())?;
            Tensor::cat(&[embeddings, &self.rows], 0)?.index_select(&indices, 0)
        };
        gather().map_err(core_llm::Error::backend)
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
        check_canceled().map_err(to_core)?;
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

    fn norm(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        Ok(rms(x, &self.weights.get(&format!("{name}.weight"))?)?)
    }

    fn forward(&self, image: PreparedImage, grid: &ImageGrid) -> Result<Tensor> {
        check_canceled()?;
        let device = self.weights.device();
        let (h, w) = image.geometry.patch_grid();
        let n = h * w;
        // Convolution with stride == kernel width is one linear projection
        // of each CHW patch. Keep the device's BF16 GEMM on both paths.
        let pixels =
            Tensor::from_vec(image.pixels_chw, (3, h, P, w, P), device)?.to_dtype(DType::BF16)?;
        let patches = pixels
            .permute((1, 3, 0, 2, 4))?
            .contiguous()?
            .reshape((n, 3 * P * P))?;
        let patch = self
            .weights
            .get("vision_encoder.patch_conv.weight")?
            .reshape((DIM, 3 * P * P))?;
        let mut x = self.norm(&linear(&patches, &patch, None)?, "vision_encoder.ln_pre")?;
        let (cos, sin) = grid.rotary_tables();
        let cos = Tensor::from_vec(cos, (1, n, HEAD), device)?;
        let sin = Tensor::from_vec(sin, (1, n, HEAD), device)?;
        let plan = AttentionPlan {
            budget: AttentionBudget::from_score_elements(16 * 1024 * 1024, true),
            cancel: None,
        };
        let cancel = current_cancel();
        let plan = match cancel.as_ref() {
            Some(flag) => plan.with_cancel(flag),
            None => plan,
        };
        for index in 0..VISION_LAYERS {
            check_canceled()?;
            let path = format!("vision_encoder.transformer.layers.{index}");
            let z = self.norm(&x, &format!("{path}.attention_norm"))?;
            let heads = |key: &str, rotate: bool| -> Result<Tensor> {
                let y = self
                    .weights
                    .linear(&z, &format!("{path}.attention.w{key}"))?
                    .reshape((1, n, VISION_HEADS, HEAD))?;
                let y = if rotate {
                    apply_rope(&y.to_dtype(DType::F32)?, &cos, &sin, true)?.to_dtype(DType::BF16)?
                } else {
                    y
                };
                Ok(y.transpose(1, 2)?.contiguous()?)
            };
            // Keep QK and softmax in float32; round probabilities to BF16
            // before the value product. Limit each score plane to 64 MiB.
            let mixed = AttentionOp::attend_bhsd_f32_scores(
                &heads("q", true)?,
                &heads("k", true)?,
                &heads("v", false)?,
                1.0 / (HEAD as f64).sqrt(),
                plan,
                None,
            )?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n, DIM))?;
            let out = self
                .weights
                .linear(&mixed, &format!("{path}.attention.wo"))?;
            x = x.add(&out)?;
            check_canceled()?;
            let z = self.norm(&x, &format!("{path}.ffn_norm"))?;
            let ffn = format!("{path}.feed_forward");
            let gate = silu_round_once(&self.weights.linear(&z, &format!("{ffn}.w1"))?)?;
            let hidden = gate.mul(&self.weights.linear(&z, &format!("{ffn}.w3"))?)?;
            x = x.add(&self.weights.linear(&hidden, &format!("{ffn}.w2"))?)?;
        }
        check_canceled()?;
        // F.unfold puts all four neighbors of one channel together.
        let groups = self
            .norm(&x, "pre_mm_projector_norm")?
            .reshape((h / M, M, w / M, M, DIM))?
            .permute((0, 2, 4, 1, 3))?
            .contiguous()?
            .reshape((n / (M * M), DIM * M * M))?;
        let merged = self.weights.linear(&groups, "patch_merger.merging_layer")?;
        let projected = self
            .weights
            .linear(&merged, "vision_language_adapter.w_in")?;
        let activated = gelu(&projected.to_dtype(DType::F32)?)?.to_dtype(DType::BF16)?;
        let rows = self
            .weights
            .linear(&activated, "vision_language_adapter.w_out")?;
        check_canceled()?;
        Ok(rows)
    }
}
