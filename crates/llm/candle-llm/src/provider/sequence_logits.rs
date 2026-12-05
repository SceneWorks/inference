//! The logits at every position of a prompt and a given continuation, for comparison with another
//! implementation (SW-7385).

use super::*;

/// What a sequence was before the decoder saw it ([`LlamaProvider::sequence_logits`]).
pub struct SequenceInputs {
    /// The rendered prompt with its image placeholders expanded, then the continuation.
    pub ids: Vec<i32>,
    /// Their M-RoPE positions: time, height, width.
    pub positions: [Vec<i32>; 3],
    /// The preprocessed patches of the request's images, in order.
    pub pixels: Vec<f32>,
    /// The vision tower's merged output, one row per placeholder.
    pub image_features: Vec<f32>,
}

impl LlamaProvider {
    /// Run `req`'s prompt followed by `continuation` through the decoder in one uncached call and
    /// hand `on_row` each position's logits. Given another implementation's tokens as the
    /// continuation, every position stays comparable after the two would have diverged. Only for a
    /// request with images, on a Qwen3.5-family decoder.
    pub fn sequence_logits(
        &self,
        req: &TextLlmRequest,
        continuation: &[u32],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> CoreResult<SequenceInputs> {
        self.validate(req)?;
        let (Decoder::Qwen35(model), Some(vision)) = (&self.model, &self.vision) else {
            return Err(CoreError::Unsupported(
                "sequence_logits needs a Qwen3.5-family decoder with a vision tower".into(),
            ));
        };
        let videos = collect_videos(&req.messages);
        let multimodal = !videos.is_empty() || !collect_images(&req.messages).is_empty();
        let messages = self.vision_messages(&req.messages, &videos, multimodal)?;
        let (_, mut prompt) = self.render_request(req, &messages)?;
        prompt.extend(continuation.iter().map(|&id| id as i32));
        let prepared = self.prepare_multimodal(&prompt, &req.messages)?;

        let mut pixels = Vec::new();
        for content in req.messages.iter().flat_map(|m| &m.content) {
            if let Content::Image(image) = content {
                let (patches, _) = vision
                    .processor
                    .preprocess(
                        &image.pixels,
                        image.width as usize,
                        image.height as usize,
                        &vision.device,
                    )
                    .map_err(to_core)?;
                pixels.extend(values(&patches)?);
            }
        }
        let mut image_features = Vec::new();
        for (position, _) in prepared
            .visual_pos_mask
            .iter()
            .enumerate()
            .filter(|(_, visual)| **visual)
        {
            image_features.extend(values(&narrow(&prepared.embeds, position)?)?);
        }

        let (t, h, w, _) = prepared.positions;
        let mut cache = model.new_cache();
        cache.set_prompt_ids(&prepared.expanded_ids);
        let (logits, _) = model
            .forward_from_embeds_deepstack_with_hidden(
                &prepared.embeds,
                [&t, &h, &w],
                &mut cache,
                &prepared.visual_pos_mask,
                &prepared.deepstack,
            )
            .map_err(to_core)?;
        for position in 0..prepared.expanded_ids.len() {
            on_row(&values(&narrow(&logits, position)?)?);
        }
        Ok(SequenceInputs {
            ids: prepared.expanded_ids,
            positions: [t, h, w],
            pixels,
            image_features,
        })
    }
}

fn narrow(rows: &Tensor, position: usize) -> CoreResult<Tensor> {
    rows.narrow(1, position, 1).map_err(|e| to_core(e.into()))
}

fn values(tensor: &Tensor) -> CoreResult<Vec<f32>> {
    tensor
        .flatten_all()
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_vec1())
        .map_err(|e| to_core(e.into()))
}
