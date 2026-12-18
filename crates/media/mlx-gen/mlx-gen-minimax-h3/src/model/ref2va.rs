//! The **composed** generation body (SW-6060): anchors (first/last keyframes, guide clips) and
//! references (native image / video / audio references, then RefMods) in one packed sequence —
//! Ref2VA, RefMods on either checkpoint, keyframes beside references, and clip continuation — and
//! the audio-reference encoder.

use super::*;

use super::generate::{PreparedVideoConditioning, VideoLayout};

/// One anchor's encoded conditioning, in packed order.
struct EncodedAnchor {
    geometry: crate::dit::positions::AnchorLatentGeometry,
    video: Option<(mlx_rs::Array, Option<mlx_rs::Array>)>,
    audio: Option<mlx_rs::Array>,
}

impl MiniMaxH3 {
    /// The **composed render** — every request that is not a plain `t2va` / `fl2va` one
    /// ([`gen_core_h3::h3_task::H3TaskResolution::is_composed`]).
    ///
    /// The sequence is upstream ComfyUI's one `PackedLayout`: `text | anchors | references |
    /// target audio | target video` ([`crate::denoise::PackedLayout::build_composed`]). Anchors are
    /// the first/last keyframes (on the target canvas, at frame 0 / the last frame) and the guide
    /// clips (their `17k + 5` frames on the target canvas and their cropped soundtrack, at their
    /// resolved frame); references are the native ones, then the RefMods. The prompt is presented
    /// as the resolution says ([`gen_core_h3::h3_task::H3Presentation`]). The checkpoint is
    /// `task`'s, resolved once by the caller.
    ///
    /// The phase order is the staged one every task uses: the conditioner, then the VAEs (only
    /// when something needs encoding — RefMods are stored latents), then the DiT, each released
    /// before the next is mapped.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_composed(
        &self,
        req: &GenerationRequest,
        resolution: &gen_core_h3::h3_task::H3TaskResolution,
        references: Option<&Ref2VaReferences>,
        task: MiniMaxH3Task,
        geometry: &RequestGeometry,
        schedule: &JointSchedule,
        seed: u64,
        window: Option<u32>,
        carry: Option<&gen_core_h3::h3_continuity::H3CarryPlan>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<PendingGeneration<GenerationOutput>> {
        use crate::pipeline::prepend_condition_audio_rows;

        let patch = self.task_dit_config(task)?.patch_size;
        let prepared = self.prepare_composed_conditioning(
            req,
            resolution,
            references,
            geometry,
            patch,
            window,
            false,
            on_progress,
        )?;
        let trim = prepared.trim;
        let mut layout = prepared.layout.pack(geometry, patch)?;

        // --- 3. denoise on the resolved checkpoint ----------------------------------------------
        on_progress(Progress::Loading(mlx_gen::gen_core::LoadPhase::Renderer));
        let dit = match window {
            None => self.load_task_dit(task)?,
            Some(_) => self.load_task_dit_deferred(task)?,
        };
        debug_assert_eq!(patch, dit.config().patch_size);
        let (video_rows, audio_rows) = initial_latents(geometry, patch, seed)?;
        let video_rows = prepend_condition_rows(&layout, prepared.video.as_ref(), &video_rows)?;
        let audio_rows =
            prepend_condition_audio_rows(&layout, prepared.audio.as_ref(), &audio_rows)?;
        let holds =
            crate::continuity::CarryRows::prepare(carry, &mut layout, &video_rows, &audio_rows)?;
        let adaln = crate::denoise::adaln_schedule(schedule)?;
        let mut model = match window {
            None => JointDit::new(
                dit,
                layout.clone(),
                &prepared.context,
                adaln,
                AdaLnResidency::PrecomputeAndEvict,
            )?,
            Some(w) => JointDit::new_windowed(
                dit,
                layout.clone(),
                &prepared.context,
                adaln,
                AdaLnResidency::PrecomputeAndEvict,
                w as usize,
                req.cancel.clone(),
            )?,
        };
        model.prepare_protection(carry, &video_rows, schedule, &req.cancel)?;
        if let Some((negative, nag)) = prepared.negative.as_ref().zip(req.active_nag()) {
            model.bind_negative(negative, nag)?;
        }
        if let Some(request) = req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.veda.as_ref())
            .filter(|v| v.enabled)
        {
            model.prepare_veda(
                request,
                self.veda_component.as_deref(),
                self.veda_report.clone(),
            );
        }
        let curve = prepared.curve(req)?;
        release(prepared);

        let total = schedule.num_evals() as u32;
        let mut on_step = |completed: usize| {
            on_progress(Progress::Step {
                current: completed as u32,
                total,
            });
        };
        let h3_terminal_telemetry = req
            .extensions
            .h3
            .as_ref()
            .is_some_and(|h3| h3.terminal_telemetry);
        let mut terminal_probe = h3_terminal_telemetry.then(gen_core_telemetry::Collector::default);
        let mut observe_step =
            |index, elapsed| {
                if let Some(probe) = terminal_probe.as_mut() {
                    probe.record(index, elapsed, serde_json::json!({
                    "method": "mlx_process_allocator_cumulative_highwater_no_reset",
                    "allocatorActiveSampleBytes": mlx_rs::memory::get_active_memory() as u64,
                    "allocatorCacheSampleBytes": mlx_rs::memory::get_cache_memory() as u64,
                    "allocatorPeakBytesCumulative": mlx_rs::memory::get_peak_memory() as u64,
                }));
                }
            };
        // The step curve wraps the DiT for this render only (nothing is held on the provider).
        let mut curved = crate::step_curve::StepCurveVelocity::new(&mut model, curve);
        let (rendered, capture) = render_latents_with_carry(
            &mut curved,
            &layout,
            schedule,
            &video_rows,
            &audio_rows,
            patch,
            &req.cancel,
            &mut on_step,
            h3_terminal_telemetry
                .then_some(&mut observe_step as &mut dyn FnMut(usize, std::time::Duration)),
            carry,
            holds.as_ref(),
        )?;
        if let Some(probe) = terminal_probe {
            self.veda_report.borrow_mut().terminal_telemetry = Some(probe.finish("mlx"));
        }
        drop(curved);
        model.record_protection(carry);

        release((model, video_rows, audio_rows, holds));

        // --- 4. decode --------------------------------------------------------------------------
        on_progress(Progress::Decoding);
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let captured = capture
            .map(crate::continuity::PendingCapture::readback)
            .transpose()?;
        let frames = self.decode_video(req, &rendered.video)?;
        let audio = self.decode_audio(&rendered.audio)?;
        let audio = fit_audio_to_continuity(audio, geometry, carry)?;
        if frames.len() != geometry.joint.num_frames as usize {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: decoded {} frames for a {}-frame composed request",
                frames.len(),
                geometry.joint.num_frames
            )));
        }
        // SW-6060: drop the guided overlap the request asked to trim, picture and sound together.
        let (frames, audio) = gen_core_h3::h3_task::apply_output_trim(
            frames,
            audio,
            trim,
            crate::denoise::MINIMAX_H3_FPS,
        )?;
        let publication = crate::continuity::prepare_publication(carry, captured)?;
        Ok((
            GenerationOutput::Video {
                frames,
                fps: crate::denoise::MINIMAX_H3_FPS as u32,
                audio: Some(audio),
            },
            publication,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_composed_conditioning(
        &self,
        req: &GenerationRequest,
        resolution: &gen_core_h3::h3_task::H3TaskResolution,
        references: Option<&Ref2VaReferences>,
        geometry: &RequestGeometry,
        patch: [i32; 3],
        window: Option<u32>,
        timeline: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<PreparedVideoConditioning> {
        use crate::conditioning::{
            encode_reference_condition, keyframe_condition_rows, reference_audio_rows,
            reference_clip_to_vae_pixels, KeyframeNoise,
        };
        use crate::dit::positions::{AnchorLatentGeometry, ReferenceLatentGeometry};
        use gen_core_h3::h3_task::H3Presentation;

        let no_refmods: &[gen_core_h3::h3_reference::RefModReference] = &[];
        let refmods = references.map_or(no_refmods, |r| r.refmods());
        // SW-6056: every RefMod must patch cleanly at this checkpoint's patch, refused before any
        // weight is read rather than as a reshape error inside the packer.
        gen_core_h3::h3_refmod::check_refmod_patch(refmods, patch[1] as usize, patch[2] as usize)?;
        let num_frames = geometry.joint.num_frames as usize;

        // --- 0a. anchors: first/last keyframes, then guide clips, fitted to the target canvas -----
        let keyframes = req.keyframes();
        let ordered = if timeline {
            // The shared window plan already resolved these positions on the logical timeline.
            let mut ordered: Vec<_> = keyframes
                .iter()
                .map(|keyframe| (keyframe.frame_idx as usize, keyframe.image))
                .collect();
            ordered.sort_by_key(|(frame, _)| *frame);
            ordered
        } else {
            let slots = keyframe_slots(&keyframes, geometry.joint.num_frames)?;
            slots
                .order()
                .iter()
                .zip(slots.anchors())
                .map(|(&index, anchor)| {
                    let frame = match anchor {
                        crate::dit::positions::KeyframeAnchor::First => 0,
                        crate::dit::positions::KeyframeAnchor::Last => num_frames - 1,
                    };
                    (frame, keyframes[index].image)
                })
                .collect()
        };
        let (keyframe_frames, images): (Vec<_>, Vec<_>) = ordered.into_iter().unzip();
        let fitted_keyframes = gen_core_h3::h3_task::fit_anchor_keyframes(
            &images,
            geometry.width,
            geometry.height,
            resolution.presentation,
        )?;
        let guide_clips = gen_core_h3::h3_task::request_guides(&req.conditioning);
        let guide_plans = gen_core_h3::h3_task::plan_guides(&guide_clips, num_frames)?;
        let trim = gen_core_h3::h3_task::output_trim(&guide_plans, num_frames)?;
        let fitted_guides: Vec<Vec<mlx_gen::media::Image>> = guide_clips
            .iter()
            .zip(&guide_plans)
            .map(|(g, p)| {
                gen_core_h3::h3_task::fit_guide_frames(g, p, geometry.width, geometry.height)
            })
            .collect::<std::result::Result<_, _>>()?;

        // --- 0b. normalize every native reference onto the model's own rates and resolutions ------
        // References do NOT bind the canvas: the geometry was already resolved (16:9 by default)
        // and each reference is put on its own resolution here. The image short edge and resize
        // mode are the request's effective ones (sc-23402, sc-26691), validated before any weight.
        let reference_short_edge = effective_reference_image_short_edge(req) as i32;
        let resize_mode = mlx_gen::gen_core::effective_reference_image_resize_mode(req);
        let truncate = |a: &mlx_gen::media::AudioTrack| {
            gen_core_h3::truncate_reference_audio(a, num_frames, crate::denoise::MINIMAX_H3_FPS)
        };
        let mut normalized: Vec<Ref2VaReference> = Vec::new();
        for r in references.map_or(&[][..], |r| r.as_slice()) {
            normalized.push(match r {
                Ref2VaReference::Image(img) => {
                    Ref2VaReference::Image(crate::reference::resize_reference_image(
                        img,
                        SPATIAL_STRIDE as i32,
                        geometry.width,
                        geometry.height,
                        resize_mode,
                        reference_short_edge,
                    )?)
                }
                Ref2VaReference::Video(v) => Ref2VaReference::Video(VideoReference {
                    frames: crate::reference::normalize_reference_clip(
                        &v.frames,
                        v.fps,
                        num_frames,
                        SPATIAL_STRIDE as i32,
                        crate::pipeline::CANVAS_SHORT_EDGE as i32,
                        i64::from(crate::pipeline::CANVAS_MAX_PIXELS),
                        crate::denoise::MINIMAX_H3_FPS,
                    )?,
                    fps: crate::denoise::MINIMAX_H3_FPS,
                    audio: v.audio.as_ref().map(truncate),
                }),
                Ref2VaReference::Audio(a) => {
                    Ref2VaReference::Audio(crate::reference::AudioReference {
                        audio: truncate(&a.audio),
                    })
                }
            });
        }
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        // --- 1. the conditioner, presented as the resolution says --------------------------------
        // RefMods and guide clips are latent-only and never reach it. With native references the
        // keyframes are latent-only too (upstream `MiniMaxH3AddGuide` after
        // `MiniMaxH3ReferenceToVideo`); without them the keyframes ground the prompt as in fl2va.
        on_progress(Progress::Loading(mlx_gen::gen_core::LoadPhase::TextEncoder));
        // SW-7522: the request's active NAG, `None` when it is off (phi or alpha 0).
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        let negative_prompt = resolved_nag.map(|nag| nag.negative_prompt.as_str());
        let (context, text_tags, negative) = match resolution.presentation {
            H3Presentation::References => self.encode_prompt_ref2va(
                &req.prompt,
                negative_prompt,
                &normalized,
                window,
                &req.cancel,
                on_progress,
            )?,
            H3Presentation::GroundedKeyframes => {
                let refs: Vec<&mlx_gen::media::Image> = fitted_keyframes.iter().collect();
                in_fl2va_phase(
                    FL2VA_GROUNDED_QWEN3_VL_PHASE,
                    self.encode_prompt_grounded(
                        &req.prompt,
                        negative_prompt,
                        &refs,
                        window,
                        &req.cancel,
                        on_progress,
                    ),
                )?
            }
            H3Presentation::Text => {
                let (context, negative) = self.encode_prompt(
                    &req.prompt,
                    negative_prompt,
                    window,
                    &req.cancel,
                    on_progress,
                )?;
                let tags = vec![crate::denoise::TEXT_TAG; context.shape()[1] as usize];
                (context, tags, negative)
            }
        };
        let negative = prompt::negative_text(&context, &text_tags, negative)?;
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        // --- 2. the VAEs: anchors first (noise indices 0..), then native references --------------
        // SW-6059: with a denoising-step curve every condition latent — anchors, native references
        // and RefMods alike, as upstream's wrapper re-mixes all of `cond_video_latents` — also gets
        // the rows of its blurred copy, from the same latent and seeded noise.
        let step_curve = gen_core_h3::h3_refmod::request_step_curve(req);
        let blur = step_curve.is_some();
        let needs_video_vae = !fitted_keyframes.is_empty()
            || fitted_guides.iter().any(|f| !f.is_empty())
            || normalized
                .iter()
                .any(|r| !matches!(r, Ref2VaReference::Audio(_)));
        let needs_audio_encoder = normalized.iter().any(|r| r.audio().is_some())
            || guide_clips.iter().any(|g| g.audio.is_some());
        #[cfg(test)]
        let fixture = self.fixture.is_some();
        #[cfg(not(test))]
        let fixture = false;
        let vae = if needs_video_vae && !fixture {
            Some(MiniMaxH3VideoVae::load(&self.root, self.dtype)?)
        } else {
            None
        };
        let audio_enc = if needs_audio_encoder && !fixture {
            Some(self.load_audio_encoder()?)
        } else {
            None
        };
        // One visual condition latent -> (rows, blurred rows, latent shape).
        let encode_visual = |frames: &[mlx_gen::media::Image],
                             index: usize|
         -> Result<(mlx_rs::Array, Option<mlx_rs::Array>, Vec<i32>)> {
            let c = match &vae {
                Some(vae) => {
                    let pixels = reference_clip_to_vae_pixels(frames)?;
                    encode_reference_condition(vae, &pixels, &KeyframeNoise::Seeded, index)?
                }
                None => {
                    #[cfg(test)]
                    {
                        crate::veda_fixture::encode_frames(frames)?
                    }
                    #[cfg(not(test))]
                    {
                        return Err(Error::Msg(format!(
                            "{MODEL_ID}: a visual condition reached encoding with no video VAE"
                        )));
                    }
                }
            };
            let rows = keyframe_condition_rows(&c, patch, &KeyframeNoise::Seeded, index)?;
            let blurred = if blur {
                Some(crate::step_curve::blurred_condition_rows(
                    &c,
                    patch,
                    &KeyframeNoise::Seeded,
                    index,
                )?)
            } else {
                None
            };
            Ok((rows, blurred, c.shape().to_vec()))
        };
        // One soundtrack -> normalized `[channels, latents, features]`, cropped to `max` latents.
        let encode_audio =
            |track: &mlx_gen::media::AudioTrack, max: Option<usize>| -> Result<mlx_rs::Array> {
                let t = match &audio_enc {
                    Some(enc) => {
                        let wave = crate::pipeline::audio_track_to_encoder_input(track)?;
                        let posterior = enc.encode(&wave)?;
                        // The MODE, never a sample — a soundtrack is deterministic conditioning.
                        let normed = enc.normalize(posterior.mode())?;
                        // `[B, latent_channels, latents]` -> `[channels, latents, features]`.
                        normed.transpose_axes(&[0, 2, 1])?
                    }
                    None => {
                        #[cfg(test)]
                        {
                            crate::veda_fixture::encode_audio(track)?
                        }
                        #[cfg(not(test))]
                        {
                            return Err(Error::Msg(format!(
                                "{MODEL_ID}: a soundtrack reached encoding with no audio encoder"
                            )));
                        }
                    }
                };
                match max {
                    Some(max) if (t.shape()[1] as usize) > max => {
                        // Upstream crops the encoded latent to the track's remaining time.
                        let keep: Vec<i32> = (0..max as i32).collect();
                        Ok(t.take_axis(mlx_rs::Array::from_slice(&keep, &[max as i32]), 1)?)
                    }
                    _ => Ok(t),
                }
            };

        let mut anchors: Vec<EncodedAnchor> = Vec::new();
        let mut noise_index = 0usize;
        for (image, &frame_idx) in fitted_keyframes.iter().zip(&keyframe_frames) {
            let (rows, blurred, shape) = encode_visual(std::slice::from_ref(image), noise_index)?;
            noise_index += 1;
            anchors.push(EncodedAnchor {
                geometry: AnchorLatentGeometry {
                    frame_idx,
                    num_latent_frames: shape[2],
                    num_audio_latents: 0,
                    audio_channels: 0,
                },
                video: Some((rows, blurred)),
                audio: None,
            });
        }
        for ((clip, plan), frames) in guide_clips.iter().zip(&guide_plans).zip(&fitted_guides) {
            let video = if frames.is_empty() {
                None
            } else {
                let (rows, blurred, shape) = encode_visual(frames, noise_index)?;
                noise_index += 1;
                if shape[2] as usize != plan.latent_frames {
                    return Err(Error::Msg(format!(
                        "{MODEL_ID}: a {}-frame guide clip encoded to {} latent frames, expected {}",
                        plan.frames, shape[2], plan.latent_frames
                    )));
                }
                Some((rows, blurred))
            };
            let (audio, channels, latents) = match clip.audio {
                Some(track) => {
                    // Truncated to the samples the clip's remaining track can use before it
                    // is encoded (what admission prices); the latent crop below stays as the
                    // exact upstream bound.
                    let t = encode_audio(&plan.truncate_audio(track), plan.max_audio_latents)?;
                    let (c, l) = (t.shape()[0], t.shape()[1]);
                    (Some(reference_audio_rows(&t)?), c, l)
                }
                None => (None, 0, 0),
            };
            anchors.push(EncodedAnchor {
                geometry: AnchorLatentGeometry {
                    frame_idx: plan.frame_idx,
                    num_latent_frames: plan.latent_frames as i32,
                    num_audio_latents: latents,
                    audio_channels: channels,
                },
                video,
                audio,
            });
        }

        let mut condition_rows: Vec<mlx_rs::Array> = Vec::new();
        let mut blurred_rows: Vec<mlx_rs::Array> = Vec::new();
        let mut condition_audio_rows: Vec<mlx_rs::Array> = Vec::new();
        for a in &anchors {
            if let Some((rows, blurred)) = &a.video {
                condition_rows.push(rows.clone());
                blurred_rows.extend(blurred.iter().cloned());
            }
            condition_audio_rows.extend(a.audio.iter().cloned());
        }
        let anchor_geometries: Vec<AnchorLatentGeometry> =
            anchors.iter().map(|a| a.geometry).collect();
        release(anchors);

        let mut geometries: Vec<ReferenceLatentGeometry> = Vec::new();
        let mut reference_audio_channels = Vec::new();
        for (i, r) in normalized.iter().enumerate() {
            // Audio FIRST, mirroring the packed row order.
            let num_audio_latents = if let Some(track) = r.audio() {
                let t = encode_audio(track, None)?;
                reference_audio_channels.push(t.shape()[0]);
                let latents = t.shape()[1];
                condition_audio_rows.push(reference_audio_rows(&t)?);
                latents
            } else {
                reference_audio_channels.push(0);
                0
            };
            let (frames, height, width) = match r {
                Ref2VaReference::Audio(_) => (0, 0, 0),
                Ref2VaReference::Image(img) => {
                    let (rows, blurred, s) =
                        encode_visual(std::slice::from_ref(img), noise_index + i)?;
                    condition_rows.push(rows);
                    blurred_rows.extend(blurred);
                    (s[2], s[3], s[4])
                }
                Ref2VaReference::Video(v) => {
                    // Snap DOWN to the VAE's `17n + 5` lattice so nothing is padded; the floor
                    // `normalize_reference_clip` enforces keeps this on the lattice — a hard
                    // refusal, not a `debug_assert!`, so release builds keep it.
                    let keep = crate::conditioning::snap_reference_frames_down(v.frames.len())
                        .min(v.frames.len());
                    if keep < crate::reference::MIN_REFERENCE_CLIP_FRAMES {
                        return Err(Error::Msg(format!(
                            "{MODEL_ID}: reference {i} snapped to {keep} frames, below the {}-frame \
                             `17n + 5` floor — the normalized clip reached the encoder off the \
                             lattice",
                            crate::reference::MIN_REFERENCE_CLIP_FRAMES
                        )));
                    }
                    let (rows, blurred, s) = encode_visual(&v.frames[..keep], noise_index + i)?;
                    condition_rows.push(rows);
                    blurred_rows.extend(blurred);
                    (s[2], s[3], s[4])
                }
            };
            geometries.push(ReferenceLatentGeometry {
                kind: r.kind(),
                num_latent_frames: frames,
                latent_height: height,
                latent_width: width,
                num_audio_latents,
            });
        }
        // Force BEFORE the VAEs are dropped: under lazy evaluation these rows are graph nodes
        // holding every weight they were computed from, so dropping first frees nothing.
        {
            let mut forced: Vec<&mlx_rs::Array> = condition_rows.iter().collect();
            forced.extend(condition_audio_rows.iter());
            forced.extend(blurred_rows.iter());
            if !forced.is_empty() {
                mlx_gen::exec_policy::materialize_all(forced)?;
            }
        }
        release((vae, audio_enc));
        // --- 2b. RefMods: the stored latent at its request strength, through the SAME noise
        //         augmentation and patchify an encoded reference takes, packed after every native
        //         reference; the seeded noise index continues the count.
        {
            let (refmod_rows, refmod_blurred, refmod_geometries) =
                crate::conditioning::refmod_condition_rows_with_blur(
                    refmods,
                    patch,
                    self.dtype,
                    &KeyframeNoise::Seeded,
                    noise_index + normalized.len(),
                    blur,
                )?;
            let refmod_blurred = refmod_blurred.unwrap_or_default();
            let forced: Vec<&mlx_rs::Array> =
                refmod_rows.iter().chain(refmod_blurred.iter()).collect();
            if !forced.is_empty() {
                mlx_gen::exec_policy::materialize_all(forced)?;
            }
            reference_audio_channels.extend(std::iter::repeat_n(0, refmod_geometries.len()));
            geometries.extend(refmod_geometries);
            condition_rows.extend(refmod_rows);
            blurred_rows.extend(refmod_blurred);
        }
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let condition_video = (!condition_rows.is_empty())
            .then(|| mlx_rs::ops::concatenate_axis(&condition_rows, 1))
            .transpose()?;
        let condition_audio = (!condition_audio_rows.is_empty())
            .then(|| mlx_rs::ops::concatenate_axis(&condition_audio_rows, 1))
            .transpose()?;
        release((condition_rows, condition_audio_rows));

        Ok(PreparedVideoConditioning {
            layout: VideoLayout::Composed {
                text_tags,
                anchors: anchor_geometries,
                references: geometries,
                audio_channels: reference_audio_channels,
            },
            context,
            negative,
            video: condition_video,
            audio: condition_audio,
            blurred_video: if blur && !blurred_rows.is_empty() {
                Some(mlx_rs::ops::concatenate_axis(&blurred_rows, 1)?)
            } else {
                None
            },
            trim,
        })
    }

    /// The audio VAE **encoder**, built from the same three FL2VA source documents the decoder
    /// reads its constructor arguments from.
    pub(super) fn load_audio_encoder(
        &self,
    ) -> Result<crate::audio_vae_encoder::MiniMaxH3AudioVaeEncoder> {
        let source = self.root.join("FL2VA").join("audio_vae");
        let read = |name: &str| -> Result<String> {
            let path = source.join(name);
            mlx_gen::gen_core::__model_input_choose!(
                std::fs::read_to_string(&path),
                mlx_gen::gen_core::model_input_proof::read_configuration_to_string(&path)
            )
            .map_err(|e| Error::Msg(format!("{MODEL_ID}: reading {}: {e}", path.display())))
        };
        let cfg = MiniMaxH3AudioVaeConfig::from_source_files(
            &read("config.json")?,
            &read("config.yaml")?,
            &read("metadata.json")?,
        )?;
        let mut w = Weights::from_dir(self.root.join("audio_vae"))?;
        let encoder = crate::audio_vae_encoder::MiniMaxH3AudioVaeEncoder::from_weights(
            &mut w,
            &cfg,
            Dtype::Float32,
        )?;
        // sc-23402: force + GPU-verify the read set (sc-22414) before the first encode.
        w.materialize_accessed()?;
        Ok(encoder)
    }
}
