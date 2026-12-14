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
    /// continuation, every position stays comparable after the two would have diverged. Supports
    /// Qwen3.5 vision decoders (without DeepStack) and Gemma 4 / generic causal decoders.
    pub fn sequence_logits(
        &self,
        req: &TextLlmRequest,
        continuation: &[u32],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> CoreResult<SequenceInputs> {
        self.validate(req)?;
        let has_media = req.has_image() || req.has_video();
        match (&self.model, &self.vision) {
            (Decoder::Qwen35(model), Some(vision)) if has_media => {
                self.sequence_logits_qwen35(model, vision, req, continuation, on_row)
            }
            (Decoder::Qwen35(model), _) => {
                self.sequence_logits_qwen35_text(model, req, continuation, on_row)
            }
            (Decoder::Causal(model), _) => {
                self.sequence_logits_causal(model, req, continuation, on_row)
            }
        }
    }

    fn sequence_logits_qwen35_text(
        &self,
        model: &crate::models::Qwen35Model,
        req: &TextLlmRequest,
        continuation: &[u32],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> CoreResult<SequenceInputs> {
        let (_, mut ids) = self.render_prompt(req, &req.messages)?;
        ids.extend(continuation.iter().map(|&id| id as i32));
        let mut cache = model.new_cache();
        let logits = model
            .forward(&input_ids(&ids), &mut cache, 0)
            .map_err(to_core)?;
        let rows = to_f32_host(&logits).map_err(to_core)?;
        let vocab = if ids.is_empty() {
            0
        } else {
            rows.len() / ids.len()
        };
        for pos in 0..ids.len() {
            on_row(&rows[pos * vocab..(pos + 1) * vocab]);
        }
        let pos: Vec<i32> = (0..ids.len() as i32).collect();
        Ok(SequenceInputs {
            ids,
            positions: [pos.clone(), pos.clone(), pos],
            pixels: Vec::new(),
            image_features: Vec::new(),
        })
    }

    fn sequence_logits_qwen35(
        &self,
        model: &crate::models::Qwen35Model,
        vision: &Qwen35Vision,
        req: &TextLlmRequest,
        continuation: &[u32],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> CoreResult<SequenceInputs> {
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

    fn sequence_logits_causal(
        &self,
        model: &CausalLm,
        req: &TextLlmRequest,
        continuation: &[u32],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> CoreResult<SequenceInputs> {
        let images = collect_images(&req.messages);
        let videos = collect_videos(&req.messages);
        let has_media = !images.is_empty() || !videos.is_empty();
        let (_, prompt) = self.render_prompt(req, &req.messages)?;

        let mut pixels = Vec::new();
        let mut image_features = Vec::new();
        let (mut expanded_ids, mut embeds, vis_img, vis_vid) = if has_media {
            let tower = self.gemma4_vision.as_ref().ok_or_else(|| {
                CoreError::Unsupported(
                    "sequence_logits for multimodal causal requests requires a Gemma 4 vision tower"
                        .into(),
                )
            })?;
            let (img_budget, _) = Self::gemma4_vision_budgets(req, tower.vision.config());
            for content in req.messages.iter().flat_map(|m| &m.content) {
                if let Content::Image(image) = content {
                    let prep = crate::models::gemma4_vision::preprocess_gemma4_image(
                        &image.pixels,
                        image.width as usize,
                        image.height as usize,
                        tower.vision.config(),
                        img_budget,
                    )
                    .map_err(to_core)?;
                    pixels.extend(prep.pixel_values);
                }
            }
            let prefill = self.prepare_gemma4_vision(&prompt, req)?;
            let img_id = tower.tokens.image_token_id;
            let vid_id = tower.tokens.video_token_id;
            let visual: Vec<i32> = prefill
                .expanded_ids
                .iter()
                .enumerate()
                .filter_map(|(pos, &tok)| {
                    (tok == img_id || vid_id == Some(tok)).then_some(pos as i32)
                })
                .collect();
            if !visual.is_empty() {
                let feats = prefill
                    .embeds
                    .take_axis(Array::from_slice(&visual, &[visual.len() as i32]), 1)
                    .map_err(|e| to_core(e.into()))?;
                image_features.extend(to_f32_host(&feats).map_err(to_core)?);
            }
            (prefill.expanded_ids, prefill.embeds, Some(img_id), vid_id)
        } else {
            let emb = model
                .embed_input_ids(&input_ids(&prompt))
                .map_err(to_core)?;
            (prompt, emb, None, None)
        };

        if !continuation.is_empty() {
            let cont_ids: Vec<i32> = continuation.iter().map(|&id| id as i32).collect();
            let cont_embeds = model
                .embed_input_ids(&input_ids(&cont_ids))
                .map_err(to_core)?;
            embeds = mlx_rs::ops::concatenate_axis(&[&embeds, &cont_embeds], 1)
                .map_err(|e| to_core(e.into()))?;
            expanded_ids.extend_from_slice(&cont_ids);
        }

        model
            .each_logits_from_embeds_mm(&embeds, &expanded_ids, vis_img, vis_vid, on_row)
            .map_err(to_core)?;

        let pos: Vec<i32> = (0..expanded_ids.len() as i32).collect();
        Ok(SequenceInputs {
            ids: expanded_ids,
            positions: [pos.clone(), pos.clone(), pos],
            pixels,
            image_features,
        })
    }
}
