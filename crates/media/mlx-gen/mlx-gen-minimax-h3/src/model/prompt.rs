//! Prompt encoding: the text encoder build and the plain, grounded and Ref2VA encodes.

use super::*;

impl MiniMaxH3 {
    /// Build the request's text encoder at the residency [`Self::requested_transformer_window`]
    /// admitted: resident over the mapped shards, or deferred with a per-window rebuild (sc-18662).
    ///
    /// One constructor for all three conditioning paths, so `t2va` cannot stream while `fl2va` /
    /// `ref2va` silently stay resident — the windowed walk lives in the encoder's own `run_layers`,
    /// which every forward variant routes through.
    pub(super) fn build_te(
        &self,
        w: Option<&Weights>,
        cfg: &MiniMaxH3TeConfig,
        window: Option<u32>,
        cancel: &mlx_gen::gen_core::CancelFlag,
    ) -> Result<MiniMaxH3TextEncoder> {
        match window {
            None => MiniMaxH3TextEncoder::from_weights(
                w.expect("a resident encoder builds from the mapped shards"),
                LM_PREFIX,
                cfg,
            ),
            Some(window) => {
                let mut te = MiniMaxH3TextEncoder::from_dir_deferred(
                    &self.text_encoder_dir,
                    LM_PREFIX,
                    cfg,
                )?;
                te.set_block_window(window as usize, cancel.clone())?;
                Ok(te)
            }
        }
    }

    /// Encode the prompt and immediately release the 66.7 GB text encoder.
    ///
    /// A NAG request's negative prompt runs through the same encoder right after it
    /// ([`NegativePrompt`]); its context is the second value.
    pub(super) fn encode_prompt(
        &self,
        prompt: &str,
        negative: Option<&str>,
        window: Option<u32>,
        cancel: &mlx_gen::gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(mlx_rs::Array, Option<mlx_rs::Array>)> {
        #[cfg(test)]
        if self.fixture.is_some() {
            return Ok((
                crate::veda_fixture::context(),
                negative.map(|_| crate::veda_fixture::negative_context()),
            ));
        }
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let (ids, mask) = tok.encode_prompt(prompt)?;
        let negative = NegativePrompt::tokenize(negative, &tok)?;
        self.encode_text_ids(&ids, &mask, negative.as_ref(), window, cancel, on_progress)
    }

    /// The text-only conditioner pass over an already-tokenized presentation (no vision block):
    /// the plain prompt, or SW-6062's audio-label presentation. Releases the text encoder before
    /// returning.
    fn encode_text_ids(
        &self,
        ids: &mlx_rs::Array,
        mask: &mlx_rs::Array,
        negative: Option<&NegativePrompt>,
        window: Option<u32>,
        cancel: &mlx_gen::gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(mlx_rs::Array, Option<mlx_rs::Array>)> {
        // Under a deferred load the map is skipped entirely: `from_dir_deferred` reads only
        // `embed_tokens`, and a retained shard map would keep every layer tensor reachable —
        // the retained-view hazard `block_stream`'s docs name.
        let w = match window {
            None => Some(self.map_te_shards(false)?),
            Some(_) => None,
        };
        let cfg = MiniMaxH3TeConfig::qwen3_vl_32b();
        let te = self.build_te(w.as_ref(), &cfg, window, cancel)?;
        let context =
            mlx_gen::gen_core::with_prompt_encoding(on_progress, || te.forward(ids, mask))?;
        // Force it BEFORE the encoder is dropped: under lazy evaluation the context is a graph node
        // holding every weight it was computed from, so dropping first would free nothing and the
        // first denoise step would re-materialize 66.7 GB.
        mlx_gen::exec_policy::materialize(&context)?;
        let negative = encode_negative(&te, negative, cancel, on_progress)?;
        release((te, w));
        Ok((context, negative))
    }

    /// The `fl2va` presentation: run the Qwen3-VL **vision tower** over the keyframes, splice their
    /// embeddings into the `"<Picture i>: "` + vision-block presentation, and return the context
    /// together with its **per-row modality tags**.
    ///
    /// This is one of the two paths a keyframe takes. The other is the VAE encode in
    /// [`crate::conditioning`]; the sc-17242 spike established that the reference runs **both**,
    /// and neither substitutes for the other — the tower supplies semantic context to the prompt
    /// stream, the VAE supplies the pixel-space anchor the video rows are conditioned on.
    pub(super) fn encode_prompt_grounded(
        &self,
        prompt: &str,
        negative: Option<&str>,
        keyframes: &[&mlx_gen::media::Image],
        window: Option<u32>,
        cancel: &mlx_gen::gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<EncodedCaption> {
        #[cfg(test)]
        if self.fixture.is_some() {
            let (context, tags) = crate::veda_fixture::grounded_context();
            return Ok((
                context,
                tags,
                negative.map(|_| crate::veda_fixture::negative_context()),
            ));
        }
        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let negative = NegativePrompt::tokenize(negative, &tok)?;
        let mut w = self.map_te_shards(true)?;

        let vision = load_vision_tower_from_weights(&w, VISION_PREFIX, VISION_GROUP_SIZE)?;
        // sc-23402: the tower's 351 source tensors are the read set of `w` at this point — force
        // and GPU-verify them (sc-22414) before the first tower kernel touches them cold. Peak
        // -neutral: the tower is resident for the whole `run_vision` either way.
        w.materialize_accessed()?;
        let grounded = crate::text_encoder::run_vision(&vision, keyframes)?;
        // Force the tower's output BEFORE dropping it, and drop its tensors out of `w` too — the
        // same discipline `encode_prompt` documents. Under lazy evaluation `grounded` is a graph
        // node holding every weight it was computed from, so releasing the tower while `w` still
        // maps `model.visual.*` frees nothing and the splice below would re-materialize it.
        let mut forced: Vec<&mlx_rs::Array> = grounded.embeds.iter().collect();
        forced.extend(grounded.deepstack.iter().flatten());
        mlx_gen::exec_policy::materialize_all(forced)?;
        release(vision);
        w.remove_prefix(VISION_PREFIX);

        let (ids, mask, tags) = tok.encode_fl2va(prompt, &grounded.counts)?;
        let cfg = MiniMaxH3TeConfig::qwen3_vl_32b();
        // Under a window the mapped shards are released before the encoder is built: the deferred
        // loader reopens the staged directory per window, and a retained shard map would keep every
        // layer tensor reachable across the whole windowed walk.
        let w = match window {
            None => Some(w),
            Some(_) => {
                release(w);
                None
            }
        };
        let te = self.build_te(w.as_ref(), &cfg, window, cancel)?;
        let context = mlx_gen::gen_core::with_prompt_encoding(on_progress, || {
            te.forward_with_images(
                &ids,
                &mask,
                &grounded.embeds,
                &grounded.deepstack,
                &grounded.grids,
            )
        })?;
        mlx_gen::exec_policy::materialize(&context)?;
        let negative = encode_negative(&te, negative.as_ref(), cancel, on_progress)?;
        release((te, w, grounded));

        // The tags describe the presentation row for row; a mismatch would mis-tag every row after
        // the divergence and is silent, because both lengths build a runnable sequence.
        if context.shape()[1] != tags.len() as i32 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: the grounded context has {} rows but {} modality tags",
                context.shape()[1],
                tags.len()
            )));
        }
        Ok((context, tags, negative))
    }
}

impl MiniMaxH3 {
    /// The `ref2va` presentation: the vision tower over every **visual** reference, spliced into
    /// the `<Picture i>` / `<Audio j>` / `<Video k>` presentation.
    ///
    /// A waveform never reaches the tower — a standalone audio reference contributes its label and
    /// nothing else, which is why the tower's sources and the presentation entries are built in one
    /// pass rather than zipped afterwards.
    ///
    /// **Audio beside RefMods (SW-6062).** When every native reference is audio (valid only beside
    /// RefMods, `Ref2VaReferences::with_refmods`), there is nothing for the tower: the presentation
    /// is the `<Audio j>` labels then the prompt, all text rows, encoded by the text-only pass —
    /// what upstream's `MiniMaxH3ReferenceToVideo` hands its tokenizer for a lone `ref_audio`.
    pub(super) fn encode_prompt_ref2va(
        &self,
        prompt: &str,
        negative: Option<&str>,
        references: &[Ref2VaReference],
        window: Option<u32>,
        cancel: &mlx_gen::gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<EncodedCaption> {
        use crate::reference::{
            sample_video_condition_frames, ReferencePresentation, VIDEO_SAMPLE_FPS,
            VISION_TEMPORAL_PATCH,
        };
        let audio_only = crate::reference::references_are_audio_only(references);
        #[cfg(test)]
        if self.fixture.is_some() {
            let negative = negative.map(|_| crate::veda_fixture::negative_context());
            if audio_only {
                let context = crate::veda_fixture::context();
                let tags = vec![crate::denoise::TEXT_TAG; context.shape()[1] as usize];
                return Ok((context, tags, negative));
            }
            let (context, tags) = crate::veda_fixture::grounded_context();
            return Ok((context, tags, negative));
        }

        let tok = MiniMaxH3Tokenizer::from_snapshot(&self.root)?;
        let negative = NegativePrompt::tokenize(negative, &tok)?;
        if audio_only {
            let presentation = vec![ReferencePresentation::Audio; references.len()];
            let (ids, mask, tags) = tok.encode_ref2va(prompt, &presentation)?;
            let (context, negative) =
                self.encode_text_ids(&ids, &mask, negative.as_ref(), window, cancel, on_progress)?;
            if context.shape()[1] != tags.len() as i32 {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: the audio-label context has {} rows but {} modality tags",
                    context.shape()[1],
                    tags.len()
                )));
            }
            return Ok((context, tags, negative));
        }
        let mut w = self.map_te_shards(true)?;

        // The tower's sources, in **sequence order** — the order the pad runs appear in, which is
        // what `forward_with_references` consumes them in.
        let mut sources: Vec<crate::text_encoder::VisionSource<'_>> = Vec::new();
        // Per reference: how many tower sources it contributes, and its block timestamps.
        let mut plan: Vec<(usize, Vec<f64>)> = Vec::new();
        for r in references {
            match r {
                Ref2VaReference::Audio(_) => plan.push((0, Vec::new())),
                Ref2VaReference::Image(img) => {
                    sources.push(crate::text_encoder::VisionSource::Image(img));
                    plan.push((1, Vec::new()));
                }
                Ref2VaReference::Video(v) => {
                    let (indices, timestamps) = sample_video_condition_frames(
                        v.frames.len(),
                        crate::denoise::MINIMAX_H3_FPS,
                        VIDEO_SAMPLE_FPS,
                        VISION_TEMPORAL_PATCH,
                    )?;
                    // One tower input per merged group — the block the tokenizer presents — not one
                    // per sampled frame. A trailing partial group repeats its last frame, exactly
                    // as its timestamp label does.
                    let groups =
                        crate::reference::condition_frame_groups(&indices, VISION_TEMPORAL_PATCH);
                    if groups.len() != timestamps.len() {
                        return Err(Error::Msg(format!(
                            "{MODEL_ID}: a reference clip sampled {} frame group(s) for {} block \
                             timestamp(s)",
                            groups.len(),
                            timestamps.len()
                        )));
                    }
                    for &(first, second) in &groups {
                        sources.push(crate::text_encoder::VisionSource::FramePair(
                            &v.frames[first],
                            &v.frames[second],
                        ));
                    }
                    plan.push((groups.len(), timestamps));
                }
            }
        }
        if sources.is_empty() {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: a ref2va request carries no visual reference for the conditioner — a \
                 waveform never reaches it"
            )));
        }

        let vision = load_vision_tower_from_weights(&w, VISION_PREFIX, VISION_GROUP_SIZE)?;
        // sc-23402: same as `encode_prompt_grounded` — the tower is the FIRST big load of a
        // `ref2va` request and the packed token table the second; both are verified at their
        // load boundary now, the table in `MiniMaxH3TextEncoder::from_weights`.
        w.materialize_accessed()?;
        let grounded = crate::text_encoder::run_vision_sources(&vision, &sources)?;
        let mut forced: Vec<&mlx_rs::Array> = grounded.embeds.iter().collect();
        forced.extend(grounded.deepstack.iter().flatten());
        mlx_gen::exec_policy::materialize_all(forced)?;
        release(vision);
        w.remove_prefix(VISION_PREFIX);

        // The presentation, from the tower's per-source counts.
        let mut cursor = 0usize;
        let mut presentation: Vec<ReferencePresentation> = Vec::with_capacity(references.len());
        for (r, (n_sources, timestamps)) in references.iter().zip(&plan) {
            match r {
                Ref2VaReference::Audio(_) => presentation.push(ReferencePresentation::Audio),
                Ref2VaReference::Image(_) => {
                    presentation.push(ReferencePresentation::Image {
                        num_tokens: grounded.counts[cursor],
                    });
                    cursor += 1;
                }
                Ref2VaReference::Video(v) => {
                    // One block per merged frame pair; every block of one clip shares a token count.
                    let num_tokens = grounded.counts[cursor];
                    presentation.push(ReferencePresentation::Video {
                        num_tokens,
                        timestamps: timestamps.clone(),
                        has_audio: v.audio.is_some(),
                    });
                    cursor += n_sources;
                }
            }
        }

        let (ids, mask, tags) = tok.encode_ref2va(prompt, &presentation)?;
        let cfg = MiniMaxH3TeConfig::qwen3_vl_32b();
        // Same release-before-build as `encode_prompt_grounded`: a retained shard map would defeat
        // the windowed walk's release.
        let w = match window {
            None => Some(w),
            Some(_) => {
                release(w);
                None
            }
        };
        let te = self.build_te(w.as_ref(), &cfg, window, cancel)?;
        let context = mlx_gen::gen_core::with_prompt_encoding(on_progress, || {
            te.forward_with_references(
                &ids,
                &mask,
                &grounded.embeds,
                &grounded.deepstack,
                &grounded.grids,
            )
        })?;
        mlx_gen::exec_policy::materialize(&context)?;
        let negative = encode_negative(&te, negative.as_ref(), cancel, on_progress)?;
        release((te, w, grounded));

        if context.shape()[1] != tags.len() as i32 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: the ref2va context has {} rows but {} modality tags",
                context.shape()[1],
                tags.len()
            )));
        }
        Ok((context, tags, negative))
    }
}

/// A presentation's context, its per-row modality tags, and a NAG request's negative context.
pub(super) type EncodedCaption = (mlx_rs::Array, Vec<i32>, Option<mlx_rs::Array>);

/// The negative prompt of an active NAG request (SW-7522), tokenized for the text-only pass the
/// positive caption's encoder runs right after the positive one, so a request maps the 66 GB
/// encoder once. It is encoded alone, as a text caption: the positive caption's vision rows, if
/// any, are shared by both branches
/// ([`gen_core_h3::h3_image_nag::NegativeEdit::ReuseVision`]).
pub(super) struct NegativePrompt {
    ids: mlx_rs::Array,
    mask: mlx_rs::Array,
}

impl NegativePrompt {
    fn tokenize(prompt: Option<&str>, tok: &MiniMaxH3Tokenizer) -> Result<Option<Self>> {
        prompt
            .map(|prompt| {
                let (ids, mask) = tok.encode_prompt(prompt)?;
                Ok(Self { ids, mask })
            })
            .transpose()
    }
}

/// The negative caption's context, after the positive one on the same encoder.
fn encode_negative(
    te: &MiniMaxH3TextEncoder,
    negative: Option<&NegativePrompt>,
    cancel: &mlx_gen::gen_core::CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Option<mlx_rs::Array>> {
    let Some(negative) = negative else {
        return Ok(None);
    };
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let context = mlx_gen::gen_core::with_prompt_encoding(on_progress, || {
        te.forward(&negative.ids, &negative.mask)
    })?;
    mlx_gen::exec_policy::materialize(&context)?;
    Ok(Some(context))
}

/// The DiT's negative caption: the positive caption's vision prefix (shared, `0` rows for a text
/// presentation), then the negative prompt's own text rows.
pub(super) fn negative_text(
    positive: &mlx_rs::Array,
    positive_tags: &[i32],
    negative: Option<mlx_rs::Array>,
) -> Result<Option<crate::h3_image::dit::NegativeText>> {
    let Some(own) = negative else {
        return Ok(None);
    };
    let shared_rows = gen_core_h3::h3_image_nag::vision_prefix_rows(positive_tags);
    let own_rows = own.shape()[1] as usize;
    let context = if shared_rows == 0 {
        own
    } else {
        let prefix = crate::tensor::slice_axis(positive, 1, 0, shared_rows as i32)?;
        mlx_rs::ops::concatenate_axis(&[&prefix, &own], 1)?
    };
    Ok(Some(crate::h3_image::dit::NegativeText {
        context,
        tags: [
            &positive_tags[..shared_rows],
            &vec![crate::denoise::TEXT_TAG; own_rows][..],
        ]
        .concat(),
        shared_rows,
    }))
}
