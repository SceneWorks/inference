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
    /// Qwen3.5 vision decoders (without DeepStack), Glimmer, Gemma 4 and generic causal decoders.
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
                if let Some(runtime) = &self.glimmer {
                    let result = self.settled(self.sequence_logits_glimmer(
                        model,
                        runtime,
                        req,
                        continuation,
                        on_row,
                    ));
                    self.release_qwen4_request();
                    result
                } else {
                    self.sequence_logits_causal(model, req, continuation, on_row)
                }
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
        model
            .each_logits_from_tokens(&ids, on_row)
            .map_err(to_core)?;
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

    /// The prompt uses serving's dated chat, schema and media expansion. Feed
    /// the given continuation one position at a time to reproduce decode rows
    /// even when GEMV and GEMM round BF16 differently.
    fn sequence_logits_glimmer(
        &self,
        model: &CausalLm,
        runtime: &glimmer::Runtime,
        req: &TextLlmRequest,
        continuation: &[u32],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> CoreResult<SequenceInputs> {
        use core_llm::glimmer as g;
        req.cancel.check()?;
        let _watch = crate::decode::cancel::watch_prefill(&req.cancel);
        runtime.check_source()?;
        let (_, prompt) = glimmer::render(req, &self.tokenizer)?;
        let len = prompt.ids.len();
        let new = u32::try_from(continuation.len()).map_err(|_| {
            CoreError::InvalidRequest("Glimmer continuation length overflow".into())
        })?;
        validate_context_window(g::MAX_POSITION_EMBEDDINGS, len, new)?;
        if continuation.iter().any(|&id| id as usize >= g::VOCAB_SIZE) {
            return Err(CoreError::InvalidRequest(
                "Glimmer continuation outside vocabulary".into(),
            ));
        }
        let overflow = || CoreError::InvalidRequest("Glimmer scoring workspace overflow".into());
        let vision = runtime
            .vision_workspace(&prompt.media)?
            .checked_add(request_media_workspace_bytes(&req.messages)?)
            .ok_or_else(overflow)?;
        let request = self
            .speculative_request_bytes(SpeculativeRoute::Plain, None, len, new, vision)
            .ok_or_else(overflow)?;
        // Unlike generation the comparison returns every patch and feature
        // in host FP32. The host projection callback consumes a tile at a time.
        let pixels = prompt
            .media
            .iter()
            .map(|m| m.grid.height * m.grid.width * g::PATCH_FEATURES)
            .sum::<usize>();
        let features = prompt
            .media
            .iter()
            .map(|m| m.grid.tokens() * g::HIDDEN_SIZE)
            .sum::<usize>();
        let workspace = checked_sum([
            request,
            4 * (pixels + features) as u64,
            4 * 4 * CausalLm::SCORE_ROWS as u64 * g::VOCAB_SIZE as u64,
        ])
        .ok_or_else(overflow)?;
        core_llm::admit_request_memory_with_geometry(
            len,
            new,
            g::MAX_POSITION_EMBEDDINGS,
            workspace,
            core_llm::effective_memory_budget(
                core_llm::available_host_memory_bytes(),
                core_llm::operational_memory_override()?,
            )?,
        )?;
        self.note_execution_stream().map_err(to_core)?;
        let mut ids = prompt.ids.iter().map(|&t| t as i32).collect::<Vec<_>>();
        let mut pixels = Vec::with_capacity(pixels);
        let mut image_features = Vec::with_capacity(features);
        let mut cache = model.new_cache();
        runtime
            .for_each_tile(
                model,
                &ids,
                &prompt.media,
                0,
                runtime.passes(
                    model,
                    super::glimmer::prefill_pieces(model.decodes_by_row(), 0, ids.len()),
                    0,
                ),
                |patches, projected| {
                    pixels.extend_from_slice(patches);
                    image_features.extend(to_f32_host(projected)?);
                    Ok(())
                },
                |tiles, _| model.each_logits_causal_tile(tiles, &mut cache, on_row),
            )
            .map_err(to_core)?;
        if model.decodes_by_row() {
            glimmer::end_prefill(&[]).map_err(to_core)?;
        }
        let _step_memory = self.step_memory([(len, new)], SpeculativeRoute::Plain)?;
        let mut release = crate::decode::BufferRelease::new();
        for &id in continuation {
            req.cancel.check()?;
            let id = id as i32;
            let row = model
                .decode_logits(&input_ids(&[id]), &mut cache, ids.len() as i32)
                .map_err(to_core)?;
            on_row(&to_f32_host(&row).map_err(to_core)?);
            drop(row);
            release.advance(1);
            ids.push(id);
        }
        runtime.check_source()?;
        let pos = (0..ids.len() as i32).collect::<Vec<_>>();
        Ok(SequenceInputs {
            ids,
            positions: [pos.clone(), pos.clone(), pos],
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
