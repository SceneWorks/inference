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

/// Unlike generation, inspection returns all frame-pair patches and projected
/// rows in host FP32. Preallocate exactly once so growth cannot double the
/// retained buffers while copying the next pair.
fn glimmer_host_buffers(
    prompt: &core_llm::glimmer::Prompt<'_>,
    available: u64,
) -> CoreResult<(usize, usize)> {
    use core_llm::glimmer as g;
    let overflow = || CoreError::InvalidRequest("Glimmer host inspection size overflow".into());
    let mut patches = 0usize;
    let mut features = 0usize;
    let mut pair = 0usize;
    for m in &prompt.media {
        let n = m
            .grid
            .height
            .checked_mul(m.grid.width)
            .ok_or_else(overflow)?;
        let pixel_rows = n.checked_mul(g::PATCH_FEATURES).ok_or_else(overflow)?;
        let projected = m
            .tokens
            .len()
            .checked_mul(g::HIDDEN_SIZE)
            .ok_or_else(overflow)?;
        patches = patches.checked_add(pixel_rows).ok_or_else(overflow)?;
        features = features.checked_add(projected).ok_or_else(overflow)?;
        // Lanczos creates horizontal and vertical FP32 RGB planes for one
        // frame at a time beside the pair's patch rows.
        let height = m.frames[0].height.max(m.frames[1].height) as usize;
        let horizontal = height
            .checked_mul(m.grid.width)
            .and_then(|n| n.checked_mul(g::PATCH_SIZE * 3))
            .ok_or_else(overflow)?;
        pair = pair
            .max(
                pixel_rows
                    .checked_add(pixel_rows / 2)
                    .and_then(|n| n.checked_add(horizontal))
                    .ok_or_else(overflow)?,
            )
            .max(projected);
    }
    // Three position axes, returned IDs, one logits transfer and a bounded
    // host causal-mask tile beside the retained output.
    let tokens = prompt.ids.len();
    let required = patches
        .checked_add(features)
        .and_then(|n| n.checked_add(pair))
        .and_then(|n| n.checked_add(tokens.checked_mul(4)?))
        .and_then(|n| n.checked_add(16 * g::VOCAB_SIZE))
        .and_then(|n| n.checked_add(tokens.checked_mul(16)?.min(32 << 20)))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(overflow)?;
    core_llm::admit_request_memory_with_geometry(
        tokens,
        0,
        g::MAX_POSITION_EMBEDDINGS,
        required as u64,
        available,
    )?;
    Ok((patches, features))
}

#[cfg(test)]
#[test]
fn glimmer_inspection_prices_all_video_outputs_before_allocation() {
    use core_llm::glimmer as g;
    let img = core_llm::ImageRef::new(896, 896, vec![0; 896 * 896 * 3]).unwrap();
    let grid = g::Grid::new(896, 896, true).unwrap();
    let pairs = g::MAX_VIDEO_FRAMES / 2;
    let n = grid.tokens();
    let prompt = g::Prompt {
        ids: vec![g::VIDEO_TOKEN_ID; pairs * n],
        media: (0..pairs)
            .map(|i| g::Media {
                frames: [&img, &img],
                grid,
                tokens: i * n..(i + 1) * n,
            })
            .collect(),
    };
    let expected = (pairs * 4096 * g::PATCH_FEATURES, pairs * n * g::HIDDEN_SIZE);
    let retained = (expected.0 + expected.1) as u64 * 4;
    assert!(retained > (7 << 30));
    let Err(CoreError::RequestResourceExhausted(e)) = glimmer_host_buffers(&prompt, retained)
    else {
        panic!("inspection needs both retained outputs and workspace");
    };
    assert!(glimmer_host_buffers(&prompt, e.required_bytes - 1).is_err());
    assert_eq!(
        glimmer_host_buffers(&prompt, e.required_bytes).unwrap(),
        expected
    );
}

impl LlamaProvider {
    /// Run `req`'s prompt followed by `continuation` through the decoder in one uncached call and
    /// hand `on_row` each position's logits. Given another implementation's tokens as the
    /// continuation, every position stays comparable after the two would have diverged. Supports
    /// Qwen3.5 vision decoders and Gemma 4 / generic causal decoders.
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
        let (_, mut ids) = self.render_request(req, &req.messages)?;
        ids.extend(continuation.iter().map(|&id| id as i32));
        let mut cache = model.new_cache();
        cache.set_prompt_ids(&ids);
        let ids_t = input_ids(&ids, model.device()).map_err(to_core)?;
        let logits = model.forward(&ids_t, &mut cache, 0).map_err(to_core)?;
        for position in 0..ids.len() {
            on_row(&values(&narrow(&logits, position)?)?);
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

    fn sequence_logits_causal(
        &self,
        model: &CausalLm,
        req: &TextLlmRequest,
        continuation: &[u32],
        on_row: &mut dyn FnMut(&[f32]),
    ) -> CoreResult<SequenceInputs> {
        if self.architecture == Architecture::Glimmer {
            let _scope = crate::decode::cancel::cancel_scope(&req.cancel);
            let mut p = core_llm::glimmer::Chat::for_request(req)?.encode(req, &self.tokenizer)?;
            if continuation
                .iter()
                .any(|&id| id >= core_llm::glimmer::VOCAB_SIZE as u32)
            {
                return Err(CoreError::InvalidRequest(
                    "Glimmer continuation outside vocabulary".into(),
                ));
            }
            p.ids.extend_from_slice(continuation);
            return self.glimmer_inspection(model, &p, req, || {
                let (patches, features) =
                    glimmer_host_buffers(&p, request_available_memory(&Device::Cpu)?)?;
                let row = self.glimmer_embeds(model, &p, req)?;
                crate::decode::cancel::check_canceled().map_err(to_core)?;
                let mut pixels = Vec::with_capacity(patches);
                let mut image_features = Vec::with_capacity(features);
                for media in &p.media {
                    crate::decode::cancel::check_canceled().map_err(to_core)?;
                    pixels.extend(media.patches()?.values);
                    crate::decode::cancel::check_canceled().map_err(to_core)?;
                    image_features.extend(values(
                        &row.narrow(0, media.tokens.start, media.tokens.len())
                            .map_err(|e| to_core(e.into()))?,
                    )?);
                }
                crate::decode::cancel::check_canceled().map_err(to_core)?;
                let mut cache = model.new_static_cache(p.ids.len()).map_err(to_core)?;
                for start in (0..p.ids.len()).step_by(16) {
                    crate::decode::cancel::check_canceled().map_err(to_core)?;
                    let chunk = row
                        .narrow(0, start, 16.min(p.ids.len() - start))
                        .and_then(|t| t.unsqueeze(0))
                        .map_err(|e| to_core(e.into()))?;
                    let logits = model
                        .decode_logits_all_from_embeds_vision(&chunk, &mut cache, None)
                        .map_err(to_core)?;
                    for logits in values(&logits)?.chunks_exact(model.config().vocab_size as usize)
                    {
                        on_row(logits);
                    }
                }
                let pos: Vec<_> = (0..p.ids.len() as i32).collect();
                Ok(SequenceInputs {
                    ids: p.ids.iter().map(|&i| i as i32).collect(),
                    positions: [pos.clone(), pos.clone(), pos],
                    pixels,
                    image_features,
                })
            });
        }
        let images = collect_images(&req.messages);
        let videos = collect_videos(&req.messages);
        let has_media = !images.is_empty() || !videos.is_empty();
        let (_, prompt) = self.render_request(req, &req.messages)?;

        let mut pixels = Vec::new();
        let mut image_features = Vec::new();
        let (mut expanded_ids, mut embeds, mut block_ids) = if has_media {
            let vis = self.gemma4_vision.as_ref().ok_or_else(|| {
                CoreError::Unsupported(
                    "sequence_logits for multimodal causal requests requires a Gemma 4 vision tower"
                        .into(),
                )
            })?;
            let budget = req
                .image_soft_token_budget
                .map(core_llm::ImageSoftTokenBudget::as_usize)
                .unwrap_or_else(|| vis.config().default_output_length.as_usize());
            for content in req.messages.iter().flat_map(|m| &m.content) {
                if let Content::Image(image) = content {
                    let proc = gemma4_vision::preprocess_gemma4_image(image, vis.config(), budget)
                        .map_err(to_core)?;
                    pixels.extend(proc.patches);
                }
            }
            let prefill =
                self.prepare_gemma4_31b(&prompt, &req.messages, req.image_soft_token_budget)?;
            let img_id = vis.tokens().image_token_id;
            let vid_id = vis.tokens().video_token_id;
            for (position, &tok) in prefill.expanded_ids.iter().enumerate() {
                if img_id == Some(tok) || vid_id == Some(tok) {
                    image_features.extend(values(&narrow(&prefill.embeds, position)?)?);
                }
            }
            (prefill.expanded_ids, prefill.embeds, prefill.block_ids)
        } else {
            let ids_t = input_ids(&prompt, model.device()).map_err(to_core)?;
            let emb = model.embed_input_ids(&ids_t).map_err(to_core)?;
            let blocks = vec![-1i32; prompt.len()];
            (prompt, emb, blocks)
        };

        if !continuation.is_empty() {
            let cont_ids: Vec<i32> = continuation.iter().map(|&id| id as i32).collect();
            let cont_t = input_ids(&cont_ids, model.device()).map_err(to_core)?;
            let cont_embeds = model.embed_input_ids(&cont_t).map_err(to_core)?;
            embeds = Tensor::cat(&[&embeds, &cont_embeds], 1).map_err(|e| to_core(e.into()))?;
            expanded_ids.extend_from_slice(&cont_ids);
            block_ids.extend(std::iter::repeat_n(-1i32, cont_ids.len()));
        }

        let sliding_mask = model
            .gemma4_sliding_mask(&[block_ids.as_slice()], &[0], expanded_ids.len())
            .map_err(to_core)?;
        model
            .each_logits_from_embeds_vision(&embeds, sliding_mask.as_ref(), on_row)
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

fn narrow(rows: &Tensor, position: usize) -> CoreResult<Tensor> {
    rows.narrow(1, position, 1).map_err(|e| to_core(e.into()))
}

pub(super) fn values(tensor: &Tensor) -> CoreResult<Vec<f32>> {
    tensor
        .flatten_all()
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_vec1())
        .map_err(|e| to_core(e.into()))
}
