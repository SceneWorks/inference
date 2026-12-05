//! The logits at every position of a prompt and a given continuation, for comparison with another
//! implementation (SW-7385).

use super::*;
use crate::primitives::nn::to_f32_host;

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
    /// Run `req`'s prompt followed by `continuation` through the decoder from an empty cache and
    /// hand `on_row` each position's logits. Given another implementation's tokens as the
    /// continuation, every position stays comparable after the two would have diverged. Only for a
    /// request with images, on a Qwen3.5-family decoder whose vision tower has no DeepStack.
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
        let (_, mut prompt) = self.render_prompt(req, &messages)?;
        prompt.extend(continuation.iter().map(|&id| id as i32));
        let prepared = self.prepare_multimodal(&prompt, &req.messages, None)?;
        if !prepared.deepstack.is_empty() {
            return Err(CoreError::Unsupported(
                "sequence_logits does not run DeepStack features".into(),
            ));
        }

        let mut pixels = Vec::new();
        for content in req.messages.iter().flat_map(|m| &m.content) {
            if let Content::Image(image) = content {
                let (patches, _) = vision
                    .processor
                    .preprocess(&image.pixels, image.width as usize, image.height as usize)
                    .map_err(to_core)?;
                pixels.extend(to_f32_host(&patches).map_err(to_core)?);
            }
        }
        let visual: Vec<i32> = (0..)
            .zip(&prepared.visual_pos_mask)
            .filter_map(|(position, visual)| visual.then_some(position))
            .collect();
        let features = prepared
            .embeds
            .take_axis(Array::from_slice(&visual, &[visual.len() as i32]), 1)
            .map_err(|e| to_core(e.into()))?;
        let image_features = to_f32_host(&features).map_err(to_core)?;

        let (t, h, w, _) = prepared.positions;
        model
            .each_logits_from_embeds(
                &prepared.expanded_ids,
                &prepared.embeds,
                [&t, &h, &w],
                on_row,
            )
            .map_err(to_core)?;
        Ok(SequenceInputs {
            ids: prepared.expanded_ids,
            positions: [t, h, w],
            pixels,
            image_features,
        })
    }
}
