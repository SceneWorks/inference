//! Target-logit oracles for the explicit native SenseNova MTP proof.
use super::*;

impl LlamaProvider {
    /// Teacher-force a SenseNova continuation through the loaded target and compare its final
    /// cached row with one fresh full-prefix decode. Explicit proof only; never a timed phase.
    #[doc(hidden)]
    pub fn sensenova_proof_final_logits(
        &self,
        req: &TextLlmRequest,
        forced: &[i32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let (cached, fresh, _) = self.sensenova_proof_rows(req, forced, None)?;
        Ok((cached, fresh))
    }

    /// Every generated choice scored under its own single-token target history.
    #[doc(hidden)]
    pub fn sensenova_proof_token_margins(
        &self,
        req: &TextLlmRequest,
        generated: &[i32],
    ) -> CoreResult<Vec<f32>> {
        let (_, forced) = generated
            .split_last()
            .ok_or_else(|| CoreError::InvalidRequest("empty generated sequence".into()))?;
        Ok(self.sensenova_proof_rows(req, forced, Some(generated))?.2)
    }

    #[allow(clippy::type_complexity)]
    fn sensenova_proof_rows(
        &self,
        req: &TextLlmRequest,
        forced: &[i32],
        candidates: Option<&[i32]>,
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.note_execution_stream().map_err(to_core)?;
        let model = self
            .qwen35_model()
            .filter(|m| m.config().sensenova_loop.is_some())
            .ok_or_else(|| {
                CoreError::Unsupported("SenseNova proof requires a Loop target".into())
            })?;
        if forced
            .iter()
            .any(|&id| !(0..model.config().vocab_size).contains(&id))
        {
            return Err(CoreError::InvalidRequest(
                "proof token outside target vocabulary".into(),
            ));
        }
        let visual =
            !collect_images(&req.messages).is_empty() || !collect_videos(&req.messages).is_empty();
        let messages = if visual {
            substitute_vision_placeholders(
                &req.messages,
                self.vision
                    .as_ref()
                    .map_or(2, |v| v.processor.temporal_patch_size),
            )?
        } else {
            req.messages.clone()
        };
        let (_, ids) = self.render_prompt(req, &messages)?;
        let prepared = if visual {
            Some(self.prepare_multimodal(&ids, &req.messages, None)?)
        } else {
            None
        };
        let mut embeds = match &prepared {
            Some(p) => p.embeds.clone(),
            None => model.embed_input_ids(&input_ids(&ids)).map_err(to_core)?,
        };
        let mut positions = prepared.as_ref().map_or_else(
            || {
                let text: Vec<_> = (0..ids.len() as i32).collect();
                (text.clone(), text.clone(), text, 0)
            },
            |p| p.positions.clone(),
        );
        let mut visual_mask = prepared
            .as_ref()
            .map_or_else(|| vec![false; ids.len()], |p| p.visual_pos_mask.clone());
        let deepstack = prepared
            .as_ref()
            .map_or(&[][..], |p| p.deepstack.as_slice());
        let mut cache = model.new_cache();
        let first = model
            .decode_logits_from_embeds_with_deepstack(
                &embeds,
                [&positions.0, &positions.1, &positions.2],
                &mut cache,
                &visual_mask,
                deepstack,
            )
            .map_err(to_core)?;
        let mut cached = crate::primitives::nn::to_f32_host(&first).map_err(to_core)?;
        let margin = |row: &[f32], index: usize| -> CoreResult<f32> {
            if row.iter().any(|x| !x.is_finite()) {
                return Err(CoreError::InvalidRequest("non-finite target logits".into()));
            }
            let token = candidates
                .and_then(|ids| ids.get(index))
                .ok_or_else(|| CoreError::InvalidRequest("missing candidate".into()))?;
            let score = row
                .get(*token as usize)
                .ok_or_else(|| CoreError::InvalidRequest("candidate outside vocabulary".into()))?;
            Ok(row.iter().copied().fold(f32::NEG_INFINITY, f32::max) - score)
        };
        let mut margins = if candidates.is_some() {
            vec![margin(&cached, 0)?]
        } else {
            Vec::new()
        };
        for (index, &id) in forced.iter().enumerate() {
            let offset = cache.offset() + positions.3;
            let token = input_ids(&[id]);
            let logits = model
                .decode_logits(&token, &mut cache, offset)
                .map_err(to_core)?;
            cached = crate::primitives::nn::to_f32_host(&logits).map_err(to_core)?;
            if candidates.is_some() {
                margins.push(margin(&cached, index + 1)?);
            }
            let embedding = model.embed_input_ids(&token).map_err(to_core)?;
            embeds = concatenate_axis(&[&embeds, &embedding], 1).map_err(|e| to_core(e.into()))?;
            positions.0.push(offset);
            positions.1.push(offset);
            positions.2.push(offset);
            visual_mask.push(false);
        }
        if candidates.is_some() {
            return Ok((cached, Vec::new(), margins));
        }
        let fresh = model
            .decode_logits_from_embeds_with_deepstack(
                &embeds,
                [&positions.0, &positions.1, &positions.2],
                &mut model.new_cache(),
                &visual_mask,
                deepstack,
            )
            .map_err(to_core)?;
        Ok((
            cached,
            crate::primitives::nn::to_f32_host(&fresh).map_err(to_core)?,
            margins,
        ))
    }
}
