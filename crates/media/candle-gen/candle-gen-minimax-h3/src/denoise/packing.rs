//! The **packed sequence**: row order, the three index tensors, the per-row modality tags and row
//! classes, and the scatter/gather between per-modality row blocks and the one sequence.
//!
//! [`crate::dit::positions`] owns the *coordinate conventions*; this module owns the *assembly*
//! (`MiniMaxH3PrepareLayoutStep.build_packed_sequence`).
//!
//! # The row order
//!
//! ```text
//! [ text | keyframe conditions | target audio | target video ]
//!   ^0     ^condition_start      ^audio_start   ^video_start
//! ```
//!
//! The three index tensors are **not** three contiguous slices of that:
//!
//! | tensor | rows |
//! |---|---|
//! | `text_indices` | `0 .. num_text_tokens` |
//! | `audio_indices` | `audio_start .. video_start` — contiguous |
//! | `video_indices` | `condition_start .. audio_start` **then** `video_start .. seq_len` — it **skips the audio block** |
//!
//! That last one is the trap. `video_indices` is the conditioning rows *followed by* the target
//! rows, so "the generated video rows" is `video_indices[num_condition_video_rows..]`, and the
//! scheduler writes back only to that tail — which is how the `fl2va` anchors survive the whole
//! loop untouched. Treating `video_indices` as one contiguous range silently denoises the anchors.
//!
//! # Row classes
//!
//! Each row sits at one of **four** timesteps within a single forward pass
//! (`build_row_timesteps`). Read from the reference rather than restated:
//!
//! ```python
//! row_timesteps = torch.full((sequence_length,), video_timestep)          # <- the DEFAULT
//! row_timesteps[video_indices[:num_condition_video_rows]] = condition_video_timestep
//! row_timesteps[audio_indices[num_condition_audio_rows:]] = audio_timestep
//! row_timesteps[audio_indices[:num_condition_audio_rows]] = condition_audio_timestep
//! ```
//!
//! | class | rows | timestep |
//! |---|---|---|
//! | [`RowClass::Video`] | target video **and text** | the video schedule's `t` |
//! | [`RowClass::Audio`] | target audio | the audio schedule's `t` |
//! | [`RowClass::ConditionVideo`] | `fl2va` keyframe anchors | `max(video_t, 0.999)` |
//! | [`RowClass::ConditionAudio`] | reference soundtrack and held continuity targets | `1.0` |
//!
//! **Text rows take the VIDEO timestep, not `1.0`.** They are simply never overwritten by any of
//! the three assignments, so they keep the default fill. The `1.0` class is real but belongs to
//! reference-audio rows and clean target holds for latent continuity.
//!
//! # Why all four classes are always declared
//!
//! [`crate::dit::adaln::TimestepSchedule::new`] rejects a schedule whose steps declare different
//! class counts, because a dropped class shifts every later class index. So [`PackedLayout`] emits
//! all four at every step even when no row belongs to two of them; the unused timesteps cost one
//! extra block of the modulation table (~10 MB against the 26.02 GB the eviction saves) and buy a
//! class order that is stable across presentations.

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::{CandleError, Result};
use gen_core_h3::h3_windows::H3Window;

use crate::denoise::geometry::JointGeometry;
use crate::denoise::schedule::{KEYFRAME_NOISE_AUG, REFERENCE_AUDIO_TIMESTEP};
use crate::dit::config::MODALITY_NUM;
use crate::dit::positions::{
    anchor_position_ids, audio_position_ids, frame_grid, keyframe_position_ids,
    reference_block_position_ids, temporal_grid, text_position_ids, to_tensor, video_position_ids,
    AnchorLatentGeometry, KeyframeAnchor, ReferenceLatentGeometry,
};

/// `MINIMAX_H3_VIDEO_TAG`.
pub const VIDEO_TAG: u32 = 0;
/// `MINIMAX_H3_TEXT_TAG`.
pub const TEXT_TAG: u32 = 1;
/// `MINIMAX_H3_AUDIO_TAG`.
pub const AUDIO_TAG: u32 = 2;

/// Row classes every step of a [`crate::dit::adaln::TimestepSchedule`] declares, in this order.
pub const NUM_ROW_CLASSES: usize = 4;

/// Which of the four per-step timesteps a row sits at. The discriminants are the class indices
/// [`crate::dit::adaln::TimestepSchedule`] is built with, and the order is load-bearing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RowClass {
    /// Target video rows **and text rows** — the video schedule's `t`. See the module docs: text
    /// inherits the default fill, it is not pinned to 1.0.
    Video = 0,
    /// Target audio rows — the audio schedule's `t`.
    Audio = 1,
    /// `fl2va` keyframe conditioning rows — `max(video_t, 0.999)`.
    ConditionVideo = 2,
    /// Reference soundtracks and clean continuity target rows — `1.0`.
    ConditionAudio = 3,
}

/// One assembled packed sequence's structure — everything about the rows, and nothing about their
/// contents.
///
/// Built once per request and reused at every step: none of it depends on the timestep.
#[derive(Debug, Clone)]
pub struct PackedLayout {
    geometry: JointGeometry,
    num_text_tokens: usize,
    audio_channels: usize,
    rows_per_frame: usize,
    num_condition_video_rows: usize,
    num_condition_audio_rows: usize,
    /// Exact native conditioning segments, retained independently of audio gaps.
    condition_spans: Vec<std::ops::Range<usize>>,
    seq_len: usize,
    position_rows: Vec<[f64; 3]>,
    window_trailing_time: Option<f64>,
    /// Local frame and packed start, video end, and audio end of each target-bound anchor.
    timeline_anchors: Vec<[u32; 4]>,
    position_ids: Tensor,
    token_tags: Vec<u32>,
    row_classes: Vec<u32>,
    video_indices: Vec<u32>,
    audio_indices: Vec<u32>,
    text_indices: Vec<u32>,
    /// `inverse[dest_row] = source_row` over `concat(text, video, audio)`. See [`Self::scatter`].
    inverse: Tensor,
}

impl PackedLayout {
    /// Assemble the layout for a `t2va` / `fl2va` request.
    ///
    /// `text_token_tags` is one tag per text row — all [`TEXT_TAG`] for a plain prompt, but a
    /// keyframe's vision-block rows are tagged [`VIDEO_TAG`] by the conditioner, so it is supplied
    /// rather than assumed. `keyframe_anchors` is empty for `t2va`.
    pub fn build(
        geometry: JointGeometry,
        patch_size: [usize; 3],
        text_token_tags: &[u32],
        audio_channels: usize,
        keyframe_anchors: &[KeyframeAnchor],
        device: &Device,
    ) -> Result<Self> {
        geometry.validate()?;
        let (patch_h, patch_w) = (patch_size[1], patch_size[2]);
        if patch_h == 0 || patch_w == 0 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: patch {patch_size:?} must be positive"
            )));
        }
        if text_token_tags.is_empty() {
            return Err(CandleError::Msg(
                "minimax-h3 packing: the packed sequence always carries at least one text row"
                    .into(),
            ));
        }
        if let Some(bad) = text_token_tags
            .iter()
            .find(|&&t| t as usize >= MODALITY_NUM)
        {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: text token tag {bad} is outside [0, {MODALITY_NUM})"
            )));
        }
        if audio_channels == 0 {
            return Err(CandleError::Msg(
                "minimax-h3 packing: audio_channels must be positive, got 0".into(),
            ));
        }

        let num_text_tokens = text_token_tags.len();
        let rows_per_frame = (geometry.latent_height / patch_h) * (geometry.latent_width / patch_w);
        if rows_per_frame == 0 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: a {}x{} latent at patch {patch_h}x{patch_w} has no rows",
                geometry.latent_height, geometry.latent_width
            )));
        }
        let num_condition_video_rows = keyframe_anchors.len() * rows_per_frame;
        // `t2va` / `fl2va` carry no reference soundtrack; `ref2va` (sc-17157) is the only
        // presentation with leading audio conditioning rows.
        let num_condition_audio_rows = 0usize;
        let num_audio_rows = geometry.num_audio_latents * audio_channels;
        let num_video_rows = geometry.num_latent_frames * rows_per_frame;
        let seq_len = num_text_tokens + num_condition_video_rows + num_audio_rows + num_video_rows;

        let condition_start = num_text_tokens;
        let audio_start = condition_start + num_condition_video_rows;
        let video_start = audio_start + num_audio_rows;

        // --- positions, in packed order -------------------------------------------------------
        let (frame_rows, width_grid) = frame_grid(
            geometry.latent_height,
            geometry.latent_width,
            patch_h,
            patch_w,
        )?;
        let mut rows = text_position_ids(num_text_tokens)?;
        for &anchor in keyframe_anchors {
            rows.extend(keyframe_position_ids(
                anchor,
                num_text_tokens,
                geometry.num_latent_frames,
                &frame_rows,
            )?);
        }
        rows.extend(audio_position_ids(
            num_text_tokens,
            geometry.num_audio_latents,
            audio_channels,
            &width_grid,
        )?);
        rows.extend(video_position_ids(
            num_text_tokens,
            geometry.num_latent_frames,
            &frame_rows,
        )?);
        if rows.len() != seq_len {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: assembled {} position rows for a {seq_len}-row sequence",
                rows.len()
            )));
        }
        let condition_spans = (num_condition_video_rows > 0)
            .then_some(condition_start..audio_start)
            .into_iter()
            .collect();
        let position_ids = to_tensor(&rows, device)?;

        // --- indices ---------------------------------------------------------------------------
        // video_indices SKIPS the audio block: conditioning rows, then the target rows.
        let video_indices: Vec<u32> = (condition_start..audio_start)
            .chain(video_start..seq_len)
            .map(|i| i as u32)
            .collect();
        let audio_indices: Vec<u32> = (audio_start..video_start).map(|i| i as u32).collect();
        let text_indices: Vec<u32> = (0..num_text_tokens).map(|i| i as u32).collect();

        Self::assemble(
            geometry,
            num_text_tokens,
            audio_channels,
            rows_per_frame,
            num_condition_video_rows,
            num_condition_audio_rows,
            seq_len,
            rows,
            position_ids,
            condition_spans,
            text_token_tags,
            video_indices,
            audio_indices,
            text_indices,
            device,
        )
    }

    /// The per-row tags, row classes and scatter permutation, shared by both constructors.
    ///
    /// Shared **deliberately**: the leading-rows-are-conditioning rule is the one piece of this
    /// layout that `ref2va` extends rather than replaces, and two copies of it would let the
    /// [`RowClass::ConditionAudio`] class be right on one path and silently absent on the other.
    /// `t2va` / `fl2va` pass `num_condition_audio_rows = 0` and take the same code.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        geometry: JointGeometry,
        num_text_tokens: usize,
        audio_channels: usize,
        rows_per_frame: usize,
        num_condition_video_rows: usize,
        num_condition_audio_rows: usize,
        seq_len: usize,
        rows: Vec<[f64; 3]>,
        position_ids: Tensor,
        condition_spans: Vec<std::ops::Range<usize>>,
        text_token_tags: &[u32],
        video_indices: Vec<u32>,
        audio_indices: Vec<u32>,
        text_indices: Vec<u32>,
        device: &Device,
    ) -> Result<Self> {
        // --- tags and row classes ---------------------------------------------------------------
        let mut tags = vec![0u32; seq_len];
        let mut classes = vec![0u32; seq_len];
        for (row, &tag) in text_indices.iter().zip(text_token_tags) {
            tags[*row as usize] = tag;
            // Text rows are never reassigned by `build_row_timesteps`: they keep the video default.
            classes[*row as usize] = RowClass::Video as u32;
        }
        for (i, &row) in audio_indices.iter().enumerate() {
            tags[row as usize] = AUDIO_TAG;
            classes[row as usize] = if i < num_condition_audio_rows {
                RowClass::ConditionAudio as u32
            } else {
                RowClass::Audio as u32
            };
        }
        for (i, &row) in video_indices.iter().enumerate() {
            tags[row as usize] = VIDEO_TAG;
            classes[row as usize] = if i < num_condition_video_rows {
                RowClass::ConditionVideo as u32
            } else {
                RowClass::Video as u32
            };
        }

        // --- the scatter permutation -------------------------------------------------------------
        // `concat(text, video, audio)` is the order per-modality row blocks arrive in; `inverse`
        // maps a destination row back to its source row, so one gather performs the scatter.
        let mut inverse = vec![u32::MAX; seq_len];
        for (source, &dest) in text_indices
            .iter()
            .chain(&video_indices)
            .chain(&audio_indices)
            .enumerate()
        {
            if inverse[dest as usize] != u32::MAX {
                return Err(CandleError::Msg(format!(
                    "minimax-h3 packing: row {dest} is claimed by two index tensors"
                )));
            }
            inverse[dest as usize] = source as u32;
        }
        if inverse.contains(&u32::MAX) {
            return Err(CandleError::Msg(
                "minimax-h3 packing: the three index tensors do not cover every row".into(),
            ));
        }
        let inverse = Tensor::from_vec(inverse, (seq_len,), device)?;

        Ok(Self {
            geometry,
            num_text_tokens,
            audio_channels,
            rows_per_frame,
            num_condition_video_rows,
            num_condition_audio_rows,
            seq_len,
            position_rows: rows,
            window_trailing_time: None,
            timeline_anchors: Vec::new(),
            position_ids,
            condition_spans,
            token_tags: tags,
            row_classes: classes,
            video_indices,
            audio_indices,
            text_indices,
            inverse,
        })
    }

    /// Assemble the layout for a **`ref2va`** request — the reference blocks, then the generated
    /// rows.
    ///
    /// `references` is in **packed order** and its entries are the *encoded* latent geometries, so
    /// the layout and the conditioning rows are built from one description and cannot disagree.
    ///
    /// # How this differs from [`Self::build`], and why it is a second constructor
    ///
    /// `t2va` / `fl2va` have a fixed block order — text, keyframe anchors, audio, video — with the
    /// anchors all at one of two rotary times and no reference audio at all. `ref2va` has none of
    /// that:
    ///
    /// * **The blocks interleave in request order.** An image, a clip and a waveform each occupy a
    ///   contiguous run whose position depends on every reference before it, so the row ranges
    ///   cannot be computed from three counts.
    /// * **Every reference carries its own canvas.** [`Self::rows_per_frame`] is a single number
    ///   for the generated rows and simply does not describe the references, which are encoded at
    ///   their own resolutions.
    /// * **Audio conditioning rows exist**, at [`RowClass::ConditionAudio`] / a clean `1.0` — the
    ///   class `t2va` and `fl2va` declare but never populate.
    /// * **A clip's soundtrack is packed before its own video rows**, sharing their rotary origin.
    ///
    /// Folding all of that into `build` behind an `Option` would make the common path carry
    /// `ref2va`'s bookkeeping, and would make the two orders a runtime property rather than a
    /// choice of constructor.
    pub fn build_ref2va(
        geometry: JointGeometry,
        patch_size: [usize; 3],
        text_token_tags: &[u32],
        audio_channels: usize,
        references: &[ReferenceLatentGeometry],
        device: &Device,
    ) -> Result<Self> {
        Self::build_ref2va_with_audio_channels(
            geometry,
            patch_size,
            text_token_tags,
            audio_channels,
            references,
            &vec![audio_channels; references.len()],
            device,
        )
    }

    /// Channel counts belong to each encoded reference, not to the generated stereo track.
    pub fn build_ref2va_with_audio_channels(
        geometry: JointGeometry,
        patch_size: [usize; 3],
        text_token_tags: &[u32],
        audio_channels: usize,
        references: &[ReferenceLatentGeometry],
        reference_audio_channels: &[usize],
        device: &Device,
    ) -> Result<Self> {
        Self::build_composed(
            geometry,
            patch_size,
            text_token_tags,
            audio_channels,
            &[],
            references,
            reference_audio_channels,
            device,
        )
    }

    /// Assemble the **composed** layout (SW-6060): anchor blocks (first/last keyframes and guide
    /// clips), then reference blocks (native references, then RefMods), then the generated rows —
    /// upstream ComfyUI's one `PackedLayout` for every task:
    ///
    /// ```text
    /// [ text | anchor video, anchor audio … | ref audio, ref video … | target audio | target video ]
    /// ```
    ///
    /// The reference blocks advance the shared rotary clock from the end of the text exactly as
    /// [`Self::build_ref2va`] does, and the generated rows start where they leave it. Anchors are
    /// packed first but **timed on the generated timeline**: an anchor at pixel frame `f` sits at
    /// `target_origin + 5/3 · f` on the target canvas ([`anchor_position_ids`]). So with no
    /// references and one-frame anchors at the two ends this is exactly [`Self::build`]'s `fl2va`
    /// layout, and with no anchors it is exactly [`Self::build_ref2va`]. The Candle twin of the MLX
    /// constructor.
    #[allow(clippy::too_many_arguments)]
    pub fn build_composed(
        geometry: JointGeometry,
        patch_size: [usize; 3],
        text_token_tags: &[u32],
        audio_channels: usize,
        anchors: &[AnchorLatentGeometry],
        references: &[ReferenceLatentGeometry],
        reference_audio_channels: &[usize],
        device: &Device,
    ) -> Result<Self> {
        if reference_audio_channels.len() != references.len()
            || references
                .iter()
                .zip(reference_audio_channels)
                .any(|(r, &channels)| {
                    if r.num_audio_latents > 0 {
                        channels == 0
                    } else {
                        channels != 0 && channels != audio_channels
                    }
                })
        {
            return Err(CandleError::Msg(
                "minimax-h3 packing: reference audio channel counts must match encoded references"
                    .into(),
            ));
        }
        if anchors
            .iter()
            .any(|a| a.num_audio_latents > 0 && a.audio_channels == 0)
        {
            return Err(CandleError::Msg(
                "minimax-h3 packing: an anchor soundtrack must declare its channel count".into(),
            ));
        }
        geometry.validate()?;
        let (patch_h, patch_w) = (patch_size[1], patch_size[2]);
        if patch_h == 0 || patch_w == 0 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: patch {patch_size:?} must be positive"
            )));
        }
        if text_token_tags.is_empty() {
            return Err(CandleError::Msg(
                "minimax-h3 packing: the packed sequence always carries at least one text row"
                    .into(),
            ));
        }
        if let Some(bad) = text_token_tags
            .iter()
            .find(|&&t| t as usize >= MODALITY_NUM)
        {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: text token tag {bad} is outside [0, {MODALITY_NUM})"
            )));
        }
        if audio_channels == 0 {
            return Err(CandleError::Msg(
                "minimax-h3 packing: audio_channels must be positive, got 0".into(),
            ));
        }
        if references.is_empty() && anchors.is_empty() {
            return Err(CandleError::Msg(
                "minimax-h3 packing: a composed layout needs at least one reference or anchor; \
                 a text-only request is t2va"
                    .into(),
            ));
        }

        let num_text_tokens = text_token_tags.len();
        let rows_per_frame = (geometry.latent_height / patch_h) * (geometry.latent_width / patch_w);
        if rows_per_frame == 0 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: a {}x{} latent at patch {patch_h}x{patch_w} has no rows",
                geometry.latent_height, geometry.latent_width
            )));
        }
        let num_target_audio_rows = geometry.num_audio_latents * audio_channels;
        let num_target_video_rows = geometry.num_latent_frames * rows_per_frame;

        let (target_frame_grid, target_width_grid) = frame_grid(
            geometry.latent_height,
            geometry.latent_width,
            patch_h,
            patch_w,
        )?;

        // --- the reference blocks' rows, on the shared clock from the end of the text ------------
        let mut rotary_time = num_text_tokens as f64;
        let mut reference_rows = Vec::with_capacity(references.len());
        for (i, r) in references.iter().enumerate() {
            let (audio_rows, video_rows, advance) = reference_block_position_ids(
                r,
                rotary_time,
                patch_h,
                patch_w,
                reference_audio_channels[i],
                &target_width_grid,
            )
            .map_err(|e| CandleError::Msg(format!("{e} (reference {i})")))?;
            reference_rows.push((audio_rows, video_rows));
            rotary_time += advance;
        }
        // The generated rows start where the references leave the clock; anchors are timed on it.
        let target_origin = rotary_time;

        let mut rows: Vec<[f64; 3]> = text_position_ids(num_text_tokens)?;
        let mut video_indices: Vec<u32> = Vec::new();
        let mut audio_indices: Vec<u32> = Vec::new();
        let mut condition_spans = Vec::new();
        let mut cursor = num_text_tokens;

        // --- anchors first (upstream: `cond` / `cond_audio` right after the text) ----------------
        let mut timeline_anchors = Vec::with_capacity(anchors.len());
        for (i, a) in anchors.iter().enumerate() {
            if a.num_latent_frames > 0 && a.frame_idx >= geometry.num_frames {
                return Err(CandleError::Msg(format!(
                    "minimax-h3 packing: anchor {i} starts at frame {} of a {}-frame clip",
                    a.frame_idx, geometry.num_frames
                )));
            }
            let (video_rows, audio_rows) =
                anchor_position_ids(a, target_origin, &target_frame_grid, &target_width_grid)
                    .map_err(|e| CandleError::Msg(format!("{e} (anchor {i})")))?;
            let video_start = cursor;
            for row in video_rows {
                video_indices.push(cursor as u32);
                rows.push(row);
                cursor += 1;
            }
            if cursor > video_start {
                condition_spans.push(video_start..cursor);
            }
            let video_end = cursor;
            for row in audio_rows {
                audio_indices.push(cursor as u32);
                rows.push(row);
                cursor += 1;
            }
            timeline_anchors.push([
                a.frame_idx as u32,
                video_start as u32,
                video_end as u32,
                cursor as u32,
            ]);
        }

        // --- then the reference blocks, in packed order (audio first within a block) -------------
        for (audio_rows, video_rows) in reference_rows {
            for row in audio_rows {
                audio_indices.push(cursor as u32);
                rows.push(row);
                cursor += 1;
            }
            let video_start = cursor;
            for row in video_rows {
                video_indices.push(cursor as u32);
                rows.push(row);
                cursor += 1;
            }
            if cursor > video_start {
                condition_spans.push(video_start..cursor);
            }
        }
        let num_condition_video_rows = video_indices.len();
        let num_condition_audio_rows = audio_indices.len();

        // --- the generated rows, sharing the origin the references left behind -------------------
        let audio_start = cursor;
        let video_start = audio_start + num_target_audio_rows;
        let seq_len = video_start + num_target_video_rows;

        rows.extend(
            audio_position_ids(
                0,
                geometry.num_audio_latents,
                audio_channels,
                &target_width_grid,
            )?
            .into_iter()
            .map(|[t, h, w]| [t + target_origin, h, w]),
        );
        for &t in &temporal_grid(geometry.num_latent_frames, target_origin)? {
            rows.extend(target_frame_grid.iter().map(|&[h, w]| [t, h, w]));
        }

        if rows.len() != seq_len {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: assembled {} position rows for a {seq_len}-row composed \
                 sequence",
                rows.len()
            )));
        }
        let position_ids = to_tensor(&rows, device)?;

        audio_indices.extend((audio_start..video_start).map(|i| i as u32));
        video_indices.extend((video_start..seq_len).map(|i| i as u32));
        let text_indices: Vec<u32> = (0..num_text_tokens).map(|i| i as u32).collect();

        let mut layout = Self::assemble(
            geometry,
            num_text_tokens,
            audio_channels,
            rows_per_frame,
            num_condition_video_rows,
            num_condition_audio_rows,
            seq_len,
            rows,
            position_ids,
            condition_spans,
            text_token_tags,
            video_indices,
            audio_indices,
            text_indices,
            device,
        )?;
        layout.timeline_anchors = timeline_anchors;
        Ok(layout)
    }

    /// Packed conditioning segments [`Self::veda_layout`] leaves as dense globals, each with
    /// the engine-observed reason, so an execution report can say why they were not tiled.
    pub fn veda_dense_segments(&self) -> Vec<String> {
        use gen_core_h3::veda::contract::segment_grid;
        let mut reasons = Vec::new();
        let audio = self.num_condition_audio_rows;
        if audio > 0 {
            reasons.push(format!(
                "reference audio ({audio} rows): no video tile grid; dense global attention"
            ));
        }
        for (i, range) in self.condition_spans.iter().enumerate() {
            if segment_grid(&self.position_rows[range.clone()]).is_none() {
                reasons.push(format!(
                    "reference segment {i} (rows {}..{}): positions do not form a T/H/W \
                     grid; dense global attention",
                    range.start, range.end
                ));
            }
        }
        reasons
    }

    /// Map actual packed reference/generated rows into the shared frozen Veda contract.
    /// Reference segments whose positions cannot prove a T/H/W row-major grid stay global.
    pub fn veda_layout(
        &self,
        shape: candle_gen::gen_core::veda::contract::TileShape,
    ) -> Result<gen_core_h3::veda::contract::Layout> {
        use gen_core_h3::veda::contract::{least_padding_shape, segment_grid, Layout, TiledSpan};
        let mut spans = Vec::new();
        for range in &self.condition_spans {
            if let Some(grid) = segment_grid(&self.position_rows[range.clone()]) {
                spans.push(TiledSpan {
                    start: range.start,
                    grid,
                    shape: least_padding_shape(grid),
                });
            }
        }
        let grid = [
            self.geometry.num_latent_frames,
            self.geometry.latent_height / 2,
            self.geometry.latent_width / 2,
        ];
        let generated = self.generated_video_rows();
        let start = *generated
            .first()
            .ok_or_else(|| CandleError::Msg("Veda missing target rows".into()))?
            as usize;
        if grid.iter().product::<usize>() != generated.len()
            || !generated
                .iter()
                .enumerate()
                .all(|(i, &r)| r as usize == start + i)
        {
            return Err(CandleError::Msg("Veda generated span/grid mismatch".into()));
        }
        spans.push(TiledSpan { start, grid, shape });
        Layout::from_spans(&spans, self.seq_len).map_err(|e| CandleError::Msg(e.to_string()))
    }

    /// Rows in the packed sequence.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// The geometry this layout was built for.
    pub fn geometry(&self) -> &JointGeometry {
        &self.geometry
    }

    /// Text rows.
    pub fn num_text_tokens(&self) -> usize {
        self.num_text_tokens
    }

    /// Patched rows one latent frame contributes.
    pub fn rows_per_frame(&self) -> usize {
        self.rows_per_frame
    }

    /// Channels the soundtrack is packed channel-major over.
    pub fn audio_channels(&self) -> usize {
        self.audio_channels
    }

    /// Leading rows of [`Self::video_indices`] that are `fl2va` conditioning anchors, **not**
    /// denoised.
    pub fn num_condition_video_rows(&self) -> usize {
        self.num_condition_video_rows
    }

    /// Leading rows of [`Self::audio_indices`] that are condition audio — reference soundtracks
    /// and guide-clip soundtracks (SW-6060). 0 for a plain `t2va` / `fl2va` layout
    /// ([`Self::build`]); any composed layout may carry them.
    pub fn num_condition_audio_rows(&self) -> usize {
        self.num_condition_audio_rows
    }

    /// `[seq_len, 3]` float32 MM-RoPE coordinates.
    pub fn position_ids(&self) -> &Tensor {
        &self.position_ids
    }

    /// The same coordinates as host-side rows, for an exact comparison against a reference grid.
    pub fn position_rows(&self) -> &[[f64; 3]] {
        &self.position_rows
    }

    /// `[seq_len]` per-row modality tags.
    pub fn token_tags(&self) -> &[u32] {
        &self.token_tags
    }

    /// `[seq_len]` per-row [`RowClass`] — the class index
    /// [`crate::dit::adaln::TimestepSchedule::adaln_indices`] consumes.
    pub fn row_classes(&self) -> &[u32] {
        &self.row_classes
    }

    /// Reuse the clean timestep slot for held targets. Modality tags remain independent from
    /// timestep classes, so each held row still addresses its own modality's AdaLN projection.
    pub(crate) fn mark_clean_holds(
        &mut self,
        video: impl Iterator<Item = std::ops::Range<usize>>,
        audio: impl Iterator<Item = std::ops::Range<usize>>,
    ) -> Result<()> {
        let ranges = video
            .map(|range| (&self.video_indices, self.num_condition_video_rows, range))
            .chain(audio.map(|range| (&self.audio_indices, self.num_condition_audio_rows, range)));
        for (indices, condition_rows, range) in ranges {
            let packed = indices
                .get(range.clone())
                .filter(|_| range.start >= condition_rows)
                .ok_or_else(|| {
                    CandleError::Msg("minimax-h3: clean holds must address target rows".into())
                })?;
            for &row in packed {
                self.row_classes[row as usize] = RowClass::ConditionAudio as u32;
            }
        }
        Ok(())
    }

    pub(crate) fn window_media_origin(&self) -> f64 {
        self.position_rows[self.generated_video_rows()[0] as usize][0]
    }

    /// Transfer only this window's packed layout to the job-local conditioning cache.
    pub(crate) fn store_window_layout(
        &self,
        tensors: &mut std::collections::HashMap<String, Tensor>,
    ) -> Result<()> {
        let device = &Device::Cpu;
        let metadata = [
            self.num_text_tokens,
            self.audio_channels,
            self.rows_per_frame,
            self.num_condition_video_rows,
            self.num_condition_audio_rows,
        ]
        .map(|value| value as u32);
        let position_values: Vec<_> = self.position_rows.iter().flatten().copied().collect();
        let spans: Vec<_> = self
            .condition_spans
            .iter()
            .flat_map(|span| [span.start as u32, span.end as u32])
            .collect();
        tensors.insert(
            "layout".into(),
            Tensor::from_slice(&metadata, metadata.len(), device)?,
        );
        tensors.insert(
            "positions".into(),
            Tensor::from_vec(position_values, (self.seq_len, 3), device)?,
        );
        let anchors: Vec<_> = self.timeline_anchors.iter().flatten().copied().collect();
        for (name, rows) in [
            ("video_indices", self.video_indices.as_slice()),
            ("audio_indices", self.audio_indices.as_slice()),
            ("text_indices", self.text_indices.as_slice()),
            ("text_tags", &self.token_tags[..self.num_text_tokens]),
            ("condition_spans", spans.as_slice()),
            ("timeline_anchors", anchors.as_slice()),
        ] {
            tensors.insert(name.into(), Tensor::from_slice(rows, rows.len(), device)?);
        }
        Ok(())
    }

    /// Rebase generated rows and timeline anchors on the shared media clock. Independent
    /// text and reference clocks retain their native positions.
    pub(crate) fn load_window_layout(
        tensors: &mut std::collections::HashMap<String, Tensor>,
        geometry: JointGeometry,
        origin: f64,
        window: &H3Window,
        device: &Device,
    ) -> Result<Self> {
        let mut take = |name: &str| {
            tensors.remove(name).ok_or_else(|| {
                CandleError::Msg(format!("minimax-h3: missing window layout tensor {name}"))
            })
        };
        let metadata = take("layout")?.to_vec1::<u32>()?;
        let [num_text_tokens, audio_channels, rows_per_frame, video_prefix, audio_prefix] =
            metadata.as_slice()
        else {
            return Err(CandleError::Msg(
                "minimax-h3: invalid window layout metadata".into(),
            ));
        };
        let video_indices = take("video_indices")?.to_vec1::<u32>()?;
        let audio_indices = take("audio_indices")?.to_vec1::<u32>()?;
        let text_indices = take("text_indices")?.to_vec1::<u32>()?;
        let text_tags = take("text_tags")?.to_vec1::<u32>()?;
        let condition_spans = take("condition_spans")?.to_vec1::<u32>()?;
        let timeline_anchors = take("timeline_anchors")?.to_vec1::<u32>()?;
        let positions = take("positions")?.flatten_all()?.to_vec1::<f64>()?;
        let mut rows: Vec<_> = positions
            .chunks_exact(3)
            .map(|row| [row[0], row[1], row[2]])
            .collect();
        let video_start_row = *video_prefix as usize;
        let audio_start_row = *audio_prefix as usize;
        let rows_per_frame = *rows_per_frame as usize;
        let local_origin = rows[video_indices[video_start_row] as usize][0];
        for anchor in timeline_anchors.chunks_exact(4) {
            let [frame, start, video_end, end] = [
                anchor[0] as usize,
                anchor[1] as usize,
                anchor[2] as usize,
                anchor[3] as usize,
            ];
            let local_time =
                local_origin + frame as f64 * crate::dit::positions::ROPE_FRAME_RESCALE;
            for row in &mut rows[start..video_end] {
                row[0] = row[0] - local_time + origin + window.condition_video_time(frame)?;
            }
            for row in &mut rows[video_end..end] {
                row[0] = row[0] - local_time + origin + window.condition_audio_time(frame)?;
            }
        }
        // Recompute each target row on the canonical shared clocks. Adding rounded
        // per-window offsets could move overlapping RoPE positions by an ULP.
        for (index, &packed) in video_indices[video_start_row..].iter().enumerate() {
            rows[packed as usize][0] = origin + window.video_latent_time(index / rows_per_frame)?;
        }
        for (index, &packed) in audio_indices[audio_start_row..].iter().enumerate() {
            rows[packed as usize][0] =
                origin + window.audio_latent_time(index % geometry.num_audio_latents)?;
        }
        let condition_spans = condition_spans
            .chunks_exact(2)
            .map(|range| range[0] as usize..range[1] as usize)
            .collect();
        let pos = to_tensor(&rows, device)?;
        let mut layout = Self::assemble(
            geometry,
            *num_text_tokens as usize,
            *audio_channels as usize,
            rows_per_frame,
            *video_prefix as usize,
            *audio_prefix as usize,
            rows.len(),
            rows,
            pos,
            condition_spans,
            &text_tags,
            video_indices,
            audio_indices,
            text_indices,
            device,
        )?;
        layout.window_trailing_time =
            Some(origin + window.video_latent_time(geometry.num_latent_frames)?);
        Ok(layout)
    }

    /// Append a clean scene plane without changing the indices or positions of existing rows.
    pub(crate) fn with_trailing_scene(&self) -> Result<Self> {
        let first = self.generated_video_rows()[0] as usize;
        let last_frame = self.seq_len - self.rows_per_frame;
        let native_time = match self.window_trailing_time {
            Some(time) => time,
            None => temporal_grid(
                self.geometry.num_latent_frames + 1,
                self.position_rows[first][0],
            )?[self.geometry.num_latent_frames],
        };
        let seq_len = self.seq_len + self.rows_per_frame;
        let mut positions = self.position_rows.clone();
        positions.extend(
            self.position_rows[last_frame..]
                .iter()
                .map(|&[_, h, w]| [native_time, h, w]),
        );
        let device = self.position_ids.device();
        let position_ids = to_tensor(&positions, device)?;
        let mut video_indices = self.video_indices.clone();
        video_indices.extend((self.seq_len..seq_len).map(|i| i as u32));
        // The extra scene remains a dense global row block if the rest uses Veda.
        let mut layout = Self::assemble(
            self.geometry,
            self.num_text_tokens,
            self.audio_channels,
            self.rows_per_frame,
            self.num_condition_video_rows,
            self.num_condition_audio_rows,
            seq_len,
            positions,
            position_ids,
            self.condition_spans.clone(),
            &self.token_tags[..self.num_text_tokens],
            video_indices,
            self.audio_indices.clone(),
            self.text_indices.clone(),
            device,
        )?;
        layout.row_classes[..self.seq_len].copy_from_slice(&self.row_classes);
        layout.row_classes[self.seq_len..].fill(RowClass::ConditionAudio as u32);
        Ok(layout)
    }

    /// Rows the video stream owns: conditioning anchors first, then the target rows.
    pub fn video_indices(&self) -> &[u32] {
        &self.video_indices
    }

    /// Rows the audio stream owns.
    pub fn audio_indices(&self) -> &[u32] {
        &self.audio_indices
    }

    /// Rows the text condition owns.
    pub fn text_indices(&self) -> &[u32] {
        &self.text_indices
    }

    /// The four per-step timesteps, in [`RowClass`] order, for a given pair of schedule timesteps.
    ///
    /// This is `build_row_timesteps`' class table: video `t`, audio `t`,
    /// `max(video_t, KEYFRAME_NOISE_AUG)`, and `REFERENCE_AUDIO_TIMESTEP`.
    pub fn row_timesteps(video_t: f32, audio_t: f32) -> [f32; NUM_ROW_CLASSES] {
        [
            video_t,
            audio_t,
            video_t.max(KEYFRAME_NOISE_AUG),
            REFERENCE_AUDIO_TIMESTEP,
        ]
    }

    /// Scatter per-modality row blocks into one `[1, seq_len, features]` packed sequence.
    ///
    /// `text` is `[1, num_text_tokens, F]`, `video` is `[1, video_indices.len(), F]` (conditioning
    /// rows first) and `audio` is `[1, audio_indices.len(), F]`. Performed as a single gather
    /// through the layout's own inverse permutation, so a wrong index tensor produces a wrong
    /// sequence rather than a coincidentally-right concatenation.
    pub fn scatter(&self, text: &Tensor, video: &Tensor, audio: &Tensor) -> Result<Tensor> {
        let features = self.check_block(text, self.text_indices.len(), "text")?;
        if self.check_block(video, self.video_indices.len(), "video")? != features
            || self.check_block(audio, self.audio_indices.len(), "audio")? != features
        {
            return Err(CandleError::Msg(
                "minimax-h3 packing: the three row blocks must share a feature width".into(),
            ));
        }
        let sources = Tensor::cat(&[text, video, audio], 1)?.contiguous()?;
        Ok(sources.index_select(&self.inverse, 1)?)
    }

    /// Gather one modality's rows back out of a packed sequence.
    ///
    /// The inverse of [`Self::scatter`] for one block; `[1, seq_len, F]` → `[1, n, F]`.
    pub fn gather(&self, packed: &Tensor, rows: &[u32]) -> Result<Tensor> {
        let s = packed.dims();
        if s.len() != 3 || s[0] != 1 || s[1] != self.seq_len {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: expected a [1, {}, F] packed sequence, got {s:?}",
                self.seq_len
            )));
        }
        gather_rows(packed, rows, self.seq_len)
    }

    /// The generated (non-conditioning) tail of a video row block — the rows the scheduler writes.
    pub fn generated_video_rows(&self) -> &[u32] {
        let start = self.num_condition_video_rows;
        let target = self.geometry.num_latent_frames * self.rows_per_frame;
        &self.video_indices[start..start + target]
    }

    /// The generated tail of an audio row block.
    pub fn generated_audio_rows(&self) -> &[u32] {
        &self.audio_indices[self.num_condition_audio_rows..]
    }

    fn check_block(&self, x: &Tensor, rows: usize, what: &str) -> Result<usize> {
        let s = x.dims();
        if s.len() != 3 || s[0] != 1 || s[1] != rows {
            return Err(CandleError::Msg(format!(
                "minimax-h3 packing: the {what} block must be [1, {rows}, F], got {s:?}"
            )));
        }
        Ok(s[2])
    }
}

/// Gather rows out of a `[1, seq_len, F]` sequence, bounds-checked on the host.
///
/// The host check is what makes a wrong index a legible error naming the sequence rather than an
/// opaque kernel failure — the same reason [`crate::dit::block`] checks its AdaLN indices.
pub(crate) fn gather_rows(packed: &Tensor, rows: &[u32], seq_len: usize) -> Result<Tensor> {
    if rows.is_empty() {
        return Err(CandleError::Msg(
            "minimax-h3 packing: cannot gather zero rows".into(),
        ));
    }
    if let Some(bad) = rows.iter().find(|&&r| r as usize >= seq_len) {
        return Err(CandleError::Msg(format!(
            "minimax-h3 packing: row {bad} is outside [0, {seq_len})"
        )));
    }
    let idx =
        Tensor::from_vec(rows.to_vec(), (rows.len(),), packed.device())?.to_dtype(DType::U32)?;
    Ok(packed.index_select(&idx, 1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::denoise::schedule::{DenoiseModality, SigmaSchedule};

    /// The **shortest legal render** at a small canvas: 124 frames ⇒ 37 latent frames and 207
    /// stereo audio latents, on a 4×6 latent at patch `[1, 2, 2]`.
    ///
    /// Deliberately a real geometry rather than a shrunken one. 37 latent frames walks the
    /// `ROPE_FRAMES_PER_LATENT` cycle past index 5, which
    /// [`crate::dit::positions::ROPE_FRAMES_PER_LATENT`] warns is "past every tiny fixture" — and
    /// 207 ≠ 37·k, so the AV residual is exercised too. It is still only 641 rows.
    const TEST_FRAMES: usize = 124;

    fn dev() -> Device {
        Device::Cpu
    }

    fn layout(anchors: &[KeyframeAnchor]) -> PackedLayout {
        let geometry = JointGeometry::new(TEST_FRAMES, 4, 6).unwrap();
        PackedLayout::build(geometry, [1, 2, 2], &[TEXT_TAG; 5], 2, anchors, &dev()).unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    #[test]
    fn window_overlap_uses_identical_coordinates_with_different_prompts() {
        let device = &dev();
        let geometry = JointGeometry::new(TEST_FRAMES, 4, 6).unwrap();
        let build = |text: usize| {
            PackedLayout::build(
                geometry,
                [1, 2, 2],
                &vec![TEXT_TAG; text],
                2,
                &[KeyframeAnchor::First],
                device,
            )
            .unwrap()
        };
        let first = build(5);
        let second = build(9);
        let origin = first.window_media_origin();
        let restore = |layout: &PackedLayout, window: &H3Window| {
            let mut tensors = std::collections::HashMap::new();
            layout.store_window_layout(&mut tensors).unwrap();
            PackedLayout::load_window_layout(&mut tensors, geometry, origin, window, device)
                .unwrap()
        };
        let first_window = H3Window {
            index: 0,
            start_frame: 0,
            frames: TEST_FRAMES,
            prompt: "first".into(),
            seed: 0,
            video_latents: 0..37,
            audio_latents: 0..207,
            output_frames: 0..104,
        };
        // The 85-frame advance is five native video chunks and a rounded audio boundary.
        let second_window = H3Window {
            index: 1,
            start_frame: 85,
            video_latents: 25..62,
            audio_latents: 142..349,
            ..first_window.clone()
        };
        let left = restore(&first, &first_window);
        let right = restore(&second, &second_window);
        let trailing = right.with_trailing_scene().unwrap();
        assert_eq!(
            trailing.position_rows()[right.seq_len()][0],
            origin + second_window.video_latent_time(37).unwrap(),
        );
        let left_start = 25 * left.rows_per_frame();
        let video_overlap = &left.generated_video_rows()[left_start..];
        for (&a, &b) in video_overlap.iter().zip(right.generated_video_rows()) {
            assert_eq!(
                left.position_rows()[a as usize],
                right.position_rows()[b as usize]
            );
        }
        let audio_frames = geometry.num_audio_latents;
        for channel in 0..2 {
            let left_rows =
                &left.audio_indices()[channel * audio_frames + 142..(channel + 1) * audio_frames];
            let right_rows = &right.audio_indices()[channel * audio_frames..];
            for (&a, &b) in left_rows.iter().zip(right_rows) {
                assert_eq!(
                    left.position_rows()[a as usize],
                    right.position_rows()[b as usize]
                );
            }
        }
        let first_generated = right.audio_indices()[0] as usize;
        assert_eq!(
            &right.position_rows()[..first_generated],
            &second.position_rows()[..first_generated],
        );
    }

    #[test]
    fn cropped_window_rebases_guide_sound_and_last_keyframe_but_not_references() {
        use crate::reference::ReferenceKind;
        let device = &dev();
        let geometry = JointGeometry::new(192, 4, 6).unwrap();
        let anchors = [
            AnchorLatentGeometry {
                frame_idx: 175,
                num_latent_frames: 1,
                num_audio_latents: 0,
                audio_channels: 0,
            },
            AnchorLatentGeometry {
                frame_idx: 16,
                num_latent_frames: 7,
                num_audio_latents: 20,
                audio_channels: 2,
            },
        ];
        let refs = [ReferenceLatentGeometry {
            kind: ReferenceKind::Image,
            num_latent_frames: 1,
            latent_height: 4,
            latent_width: 6,
            num_audio_latents: 0,
        }];
        let source = PackedLayout::build_composed(
            geometry,
            [1, 2, 2],
            &[TEXT_TAG; 9],
            2,
            &anchors,
            &refs,
            &[0],
            device,
        )
        .unwrap();
        let window = H3Window {
            index: 2,
            start_frame: 306,
            frames: 192,
            prompt: "different prompt".into(),
            seed: 0,
            video_latents: 90..147,
            audio_latents: 510..830,
            output_frames: 325..482,
        };
        let origin = 5.0;
        let mut tensors = std::collections::HashMap::new();
        source.store_window_layout(&mut tensors).unwrap();
        let output =
            PackedLayout::load_window_layout(&mut tensors, geometry, origin, &window, device)
                .unwrap();
        let [_, keyframe, _, _] = source.timeline_anchors[0];
        let [_, guide, audio, after] = source.timeline_anchors[1];
        assert_eq!(
            output.position_rows()[keyframe as usize][0],
            origin + window.condition_video_time(175).unwrap(),
        );
        assert_ne!(
            output.position_rows()[keyframe as usize][0],
            origin + window.condition_video_time(191).unwrap(),
        );
        assert_eq!(
            output.position_rows()[guide as usize][0],
            origin + window.condition_video_time(16).unwrap()
        );
        assert_eq!(
            output.position_rows()[audio as usize][0],
            origin + window.condition_audio_time(16).unwrap()
        );
        let generated = output.audio_indices()[output.num_condition_audio_rows()] as usize;
        assert_eq!(
            &output.position_rows()[after as usize..generated],
            &source.position_rows()[after as usize..generated]
        );
        assert_eq!(&output.position_rows()[..9], &source.position_rows()[..9]);
    }

    #[test]
    fn trailing_scene_preserves_original_targets_and_stays_global_for_veda() {
        use candle_gen::gen_core::veda::contract::TileShape;

        let mut original = layout(&[]);
        let plane = original.rows_per_frame();
        original
            .mark_clean_holds(std::iter::once(0..plane), std::iter::empty())
            .unwrap();
        let trailing = original.with_trailing_scene().unwrap();
        let start = original.seq_len();
        assert_eq!(trailing.seq_len(), start + plane);
        assert_eq!(
            trailing.generated_video_rows(),
            original.generated_video_rows()
        );
        assert_eq!(trailing.audio_indices(), original.audio_indices());
        assert_eq!(trailing.text_indices(), original.text_indices());
        assert_eq!(&trailing.position_rows()[..start], original.position_rows());
        assert_eq!(&trailing.row_classes()[..start], original.row_classes());
        assert_eq!(&trailing.token_tags()[..start], original.token_tags());
        assert_eq!(
            &trailing.video_indices()[original.video_indices().len()..],
            &(start as u32..(start + plane) as u32).collect::<Vec<_>>()
        );
        let new_rows = &trailing.position_rows()[start..];
        let base_rows = &original.position_rows()[start - plane..];
        for (appended, previous) in new_rows.iter().zip(base_rows) {
            assert!(appended[0] > previous[0]);
            assert_eq!(appended[1..], previous[1..]);
        }
        assert!(trailing.row_classes()[start..]
            .iter()
            .all(|&class| class == RowClass::ConditionAudio as u32));
        assert!(trailing.token_tags()[start..]
            .iter()
            .all(|&tag| tag == VIDEO_TAG));
        let original_tiles = original.veda_layout(TileShape([2, 4, 16])).unwrap();
        let trailing_tiles = trailing.veda_layout(TileShape([2, 4, 16])).unwrap();
        assert_eq!(trailing_tiles.target_tokens, original_tiles.target_tokens);
        assert_eq!(trailing_tiles.ref_tokens, original_tiles.ref_tokens);
        assert_eq!(trailing_tiles.valid.iter().sum::<usize>(), start + plane);
    }

    #[test]
    fn veda_multimodal_reference_segments_use_the_shared_contract() {
        use crate::reference::ReferenceKind;
        use candle_gen::gen_core::veda::contract::TileShape;
        use gen_core_h3::veda::contract::Budget;
        let refs = [
            ReferenceLatentGeometry {
                kind: ReferenceKind::Image,
                num_latent_frames: 1,
                latent_height: 4,
                latent_width: 6,
                num_audio_latents: 0,
            },
            ReferenceLatentGeometry {
                kind: ReferenceKind::Video,
                num_latent_frames: 7,
                latent_height: 6,
                latent_width: 4,
                num_audio_latents: 11,
            },
            ReferenceLatentGeometry {
                kind: ReferenceKind::Audio,
                num_latent_frames: 0,
                latent_height: 0,
                latent_width: 0,
                num_audio_latents: 9,
            },
        ];
        let packed = PackedLayout::build_ref2va(
            JointGeometry::new(TEST_FRAMES, 4, 6).unwrap(),
            [1, 2, 2],
            &[TEXT_TAG; 5],
            2,
            &refs,
            &dev(),
        )
        .unwrap();
        let tiled = packed.veda_layout(TileShape([2, 4, 16])).unwrap();
        assert_eq!(tiled.ref_tokens, 6 + 7 * 6);
        assert_eq!(tiled.target_tokens, 37 * 6);
        assert_eq!(tiled.valid.iter().sum::<usize>(), packed.seq_len());
        assert_eq!(tiled.reference, 2);
        let masks = tiled
            .select_with_budgets(
                &vec![0.0; tiled.video * tiled.video],
                1,
                Budget::Tiles(1.0),
                Budget::Ratio(1.0),
            )
            .unwrap();
        assert!(masks
            .iter()
            .all(|keys| (0..tiled.reference).all(|r| keys.contains(&r))));
        let mut reordered = packed.clone();
        let range = reordered.condition_spans[0].clone();
        reordered.position_rows.swap(range.start, range.start + 1);
        let fallback = reordered.veda_layout(TileShape([2, 4, 16])).unwrap();
        assert_eq!(fallback.ref_tokens, 7 * 6);
        assert_eq!(fallback.reference, 1);
        // Every dense-global conditioning segment carries a visible reason.
        let audio = format!("reference audio ({} rows)", packed.num_condition_audio_rows);
        let reasons = packed.veda_dense_segments();
        assert_eq!(reasons.len(), 1, "{reasons:?}");
        assert!(reasons[0].starts_with(&audio), "{reasons:?}");
        let reasons = reordered.veda_dense_segments();
        assert_eq!(reasons.len(), 2, "{reasons:?}");
        assert!(reasons[1].starts_with(&format!(
            "reference segment 0 (rows {}..{})",
            range.start, range.end
        )));
    }

    #[test]
    fn veda_native_layout_retains_reference_global_and_target_rows() {
        use candle_gen::gen_core::veda::contract::TileShape;
        use gen_core_h3::veda::contract::Budget;
        for anchors in [
            vec![],
            vec![KeyframeAnchor::First],
            vec![KeyframeAnchor::Last],
            vec![KeyframeAnchor::First, KeyframeAnchor::Last],
        ] {
            let packed = layout(&anchors);
            let tiled = packed.veda_layout(TileShape([2, 4, 16])).unwrap();
            assert_eq!(tiled.target_tokens, 37 * 6);
            assert_eq!(tiled.ref_tokens, anchors.len() * 6);
            assert_eq!(tiled.valid.iter().sum::<usize>(), packed.seq_len());
            for (row, &slot) in tiled.inverse.iter().enumerate() {
                assert_eq!(tiled.perm[slot as usize], row as i32);
            }
            let masks = tiled
                .select_with_budgets(
                    &vec![0.0; tiled.video * tiled.video],
                    1,
                    Budget::Tiles(1.0),
                    Budget::Ratio(1.0),
                )
                .unwrap();
            for (row, keys) in masks.iter().enumerate() {
                if row < tiled.video {
                    assert!(keys.contains(&row));
                    assert!((0..tiled.reference).all(|r| keys.contains(&r)));
                } else {
                    assert_eq!(keys.len(), tiled.valid.len());
                }
            }
        }
    }

    /// SW-6060: one-frame anchors at the two ends with no references are exactly the `fl2va`
    /// layout — the same rows, indices, classes and (after the f32 narrow) rotary positions — so
    /// keyframes keep their trained positions when composed with RefMods.
    #[test]
    fn composed_end_anchors_reproduce_the_fl2va_layout() {
        for frames in [124usize, 141, 345] {
            let geometry = JointGeometry::new(frames, 4, 6).unwrap();
            let fl2va = PackedLayout::build(
                geometry,
                [1, 2, 2],
                &[TEXT_TAG; 5],
                2,
                &[KeyframeAnchor::First, KeyframeAnchor::Last],
                &dev(),
            )
            .unwrap();
            let anchor = |frame_idx| AnchorLatentGeometry {
                frame_idx,
                num_latent_frames: 1,
                num_audio_latents: 0,
                audio_channels: 0,
            };
            let composed = PackedLayout::build_composed(
                geometry,
                [1, 2, 2],
                &[TEXT_TAG; 5],
                2,
                &[anchor(0), anchor(frames - 1)],
                &[],
                &[],
                &dev(),
            )
            .unwrap();
            assert_eq!(composed.seq_len(), fl2va.seq_len());
            assert_eq!(composed.video_indices(), fl2va.video_indices());
            assert_eq!(composed.audio_indices(), fl2va.audio_indices());
            assert_eq!(
                composed.num_condition_video_rows(),
                fl2va.num_condition_video_rows()
            );
            assert_eq!(composed.row_classes(), fl2va.row_classes());
            let narrow = |l: &PackedLayout| -> Vec<f32> {
                l.position_rows()
                    .iter()
                    .flatten()
                    .map(|&v| v as f32)
                    .collect()
            };
            assert_eq!(narrow(&composed), narrow(&fl2va), "{frames} frames");
        }
    }

    /// SW-6060: upstream ComfyUI's `PackedLayout` order and clock — `text | anchors (video, then
    /// audio) | references (audio, then video) | target audio | target video`; references advance
    /// the clock from the end of the text; the target starts where they leave it; anchors are timed
    /// on the target timeline (`target_origin + 5/3 · frame_idx`) on the target canvas; anchor
    /// soundtracks are condition audio rows pinned to the target width extremes.
    #[test]
    fn composed_layout_packs_anchors_then_references_in_upstream_order() {
        use crate::dit::positions::{frame_grid, temporal_grid, ROPE_FRAME_RESCALE};
        use crate::reference::ReferenceKind;
        let geometry = JointGeometry::new(TEST_FRAMES, 4, 6).unwrap();
        let anchors = [
            AnchorLatentGeometry {
                frame_idx: 0,
                num_latent_frames: 7,
                num_audio_latents: 10,
                audio_channels: 2,
            },
            AnchorLatentGeometry {
                frame_idx: TEST_FRAMES - 1,
                num_latent_frames: 1,
                num_audio_latents: 0,
                audio_channels: 0,
            },
        ];
        let refs = [
            ReferenceLatentGeometry {
                kind: ReferenceKind::Image,
                num_latent_frames: 1,
                latent_height: 2,
                latent_width: 2,
                num_audio_latents: 0,
            },
            ReferenceLatentGeometry {
                kind: ReferenceKind::Video,
                num_latent_frames: 2,
                latent_height: 4,
                latent_width: 4,
                num_audio_latents: 0,
            },
        ];
        let l = PackedLayout::build_composed(
            geometry,
            [1, 2, 2],
            &[TEXT_TAG; 5],
            2,
            &anchors,
            &refs,
            &[0, 0],
            &dev(),
        )
        .unwrap();
        let anchor_video = 7 * 6 + 6;
        let anchor_audio = 20;
        let ref_video = 1 + 2 * 4;
        assert_eq!(l.num_condition_video_rows(), anchor_video + ref_video);
        assert_eq!(l.num_condition_audio_rows(), anchor_audio);
        assert_eq!(
            l.seq_len(),
            5 + anchor_video + anchor_audio + ref_video + 414 + 222
        );
        let v = l.video_indices();
        assert_eq!(&v[..42], &(5..47).collect::<Vec<u32>>()[..]);
        assert_eq!(&v[42..48], &(67..73).collect::<Vec<u32>>()[..]);
        assert_eq!(&v[48..57], &(73..82).collect::<Vec<u32>>()[..]);
        assert_eq!(
            &l.audio_indices()[..20],
            &(47..67).collect::<Vec<u32>>()[..]
        );
        assert_eq!(l.generated_audio_rows()[0], 82);
        let classes = l.row_classes();
        assert!(classes[47..67]
            .iter()
            .all(|&c| c == RowClass::ConditionAudio as u32));
        assert!(classes[5..47]
            .iter()
            .chain(&classes[67..82])
            .all(|&c| c == RowClass::ConditionVideo as u32));

        let pos = l.position_rows();
        let target_origin = 5.0 + 1.0 + ROPE_FRAME_RESCALE * 5.0;
        assert_eq!(pos[73][0], 5.0, "references start at the end of the text");
        assert_eq!(pos[74][0], 6.0, "the image advanced the clock by 1.0");
        let (frame_rows, width_grid) = frame_grid(4, 6, 2, 2).unwrap();
        for (k, &gt) in temporal_grid(7, target_origin).unwrap().iter().enumerate() {
            for (j, &[h, w]) in frame_rows.iter().enumerate() {
                assert_eq!(pos[5 + k * 6 + j], [gt, h, w]);
            }
        }
        assert_eq!(pos[47][0], target_origin);
        assert_eq!(pos[56][0], target_origin + 9.0);
        assert_eq!(pos[47][2], width_grid[0]);
        assert_eq!(pos[57][2], *width_grid.last().unwrap());
        assert_eq!(pos[67][0], target_origin + ROPE_FRAME_RESCALE * 123.0);
        assert_eq!(pos[l.generated_video_rows()[0] as usize][0], target_origin);
        assert_eq!(pos[l.generated_audio_rows()[0] as usize][0], target_origin);

        assert!(PackedLayout::build_composed(
            geometry,
            [1, 2, 2],
            &[TEXT_TAG],
            2,
            &[],
            &[],
            &[],
            &dev()
        )
        .is_err());
        let late = AnchorLatentGeometry {
            frame_idx: TEST_FRAMES,
            num_latent_frames: 1,
            num_audio_latents: 0,
            audio_channels: 0,
        };
        assert!(PackedLayout::build_composed(
            geometry,
            [1, 2, 2],
            &[TEXT_TAG],
            2,
            &[late],
            &[],
            &[],
            &dev()
        )
        .is_err());
        let mute = AnchorLatentGeometry {
            frame_idx: 0,
            num_latent_frames: 0,
            num_audio_latents: 4,
            audio_channels: 0,
        };
        assert!(PackedLayout::build_composed(
            geometry,
            [1, 2, 2],
            &[TEXT_TAG],
            2,
            &[mute],
            &[],
            &[],
            &dev()
        )
        .is_err());
    }

    #[test]
    fn the_row_order_is_text_conditions_audio_video() {
        let l = layout(&[]);
        // 5 text + 0 conditions + 207·2 audio + 37·(2·3) video = 641.
        assert_eq!(l.geometry().num_latent_frames, 37);
        assert_eq!(l.geometry().num_audio_latents, 207);
        assert_eq!(l.rows_per_frame(), 6);
        assert_eq!(l.seq_len(), 5 + 414 + 222);
        assert_eq!(l.text_indices(), (0..5u32).collect::<Vec<_>>());
        assert_eq!(l.audio_indices(), (5..419u32).collect::<Vec<_>>());
        assert_eq!(l.video_indices(), (419..641u32).collect::<Vec<_>>());
        assert_eq!(l.num_condition_video_rows(), 0);

        let k = layout(&[KeyframeAnchor::First, KeyframeAnchor::Last]);
        assert_eq!(k.seq_len(), 641 + 12);
        assert_eq!(k.num_condition_video_rows(), 12);
        // ...and the conditioning rows sit BETWEEN the text and the audio.
        assert_eq!(k.audio_indices(), (17..431u32).collect::<Vec<_>>());
    }

    /// **`video_indices` skips the audio block.** The trap: it is the conditioning rows followed by
    /// the target rows, not one contiguous range.
    #[test]
    fn video_indices_are_discontiguous_across_the_audio_block() {
        let k = layout(&[KeyframeAnchor::First, KeyframeAnchor::Last]);
        let v = k.video_indices();
        assert_eq!(v.len(), 12 + 222);
        assert_eq!(&v[..12], &(5..17u32).collect::<Vec<_>>()[..], "the anchors");
        assert_eq!(
            &v[12..],
            &(431..653u32).collect::<Vec<_>>()[..],
            "the targets"
        );
        assert!(
            v[11] + 1 != v[12],
            "the audio block sits between the two runs"
        );
        // The scheduler writes only the tail — which is how the anchors survive the loop.
        assert_eq!(
            k.generated_video_rows(),
            &(431..653u32).collect::<Vec<_>>()[..]
        );
        assert_eq!(k.generated_audio_rows(), k.audio_indices());
    }

    #[test]
    fn continuity_marks_only_selected_targets_clean_with_their_native_modality_tags() {
        let mut packed = layout(&[KeyframeAnchor::First]);
        let video_prefix = packed.num_condition_video_rows();
        let video_hold = video_prefix..video_prefix + packed.rows_per_frame();
        let audio_hold = 1..3;
        let held: Vec<_> = packed.video_indices()[video_hold.clone()]
            .iter()
            .chain(&packed.audio_indices()[audio_hold.clone()])
            .copied()
            .collect();
        let original_classes = packed.row_classes().to_vec();
        let original_tags = packed.token_tags().to_vec();
        let original_positions = packed.position_rows().to_vec();
        packed
            .mark_clean_holds(std::iter::once(video_hold), std::iter::once(audio_hold))
            .unwrap();
        let times = PackedLayout::row_timesteps(0.2, 0.3);
        for (row, (&before, &actual)) in original_classes
            .iter()
            .zip(packed.row_classes())
            .enumerate()
        {
            if held.contains(&(row as u32)) {
                assert_eq!(times[actual as usize], 1.0);
            } else {
                assert_eq!(actual, before);
            }
        }
        assert_eq!(packed.token_tags(), original_tags);
        assert_eq!(packed.position_rows(), original_positions);
    }

    /// **Text rows carry the VIDEO timestep**, not a clean 1.0 — they are never reassigned by
    /// `build_row_timesteps`.
    #[test]
    fn text_rows_carry_the_video_timestep() {
        let k = layout(&[KeyframeAnchor::First]);
        let classes = k.row_classes();
        for &row in k.text_indices() {
            assert_eq!(
                classes[row as usize],
                RowClass::Video as u32,
                "text row {row} must sit at the video timestep, not 1.0"
            );
        }
        // ...and the 1.0 class exists but is unused here, because `fl2va` has no reference audio.
        assert_eq!(k.num_condition_audio_rows(), 0);
        assert!(
            !classes.contains(&(RowClass::ConditionAudio as u32)),
            "no fl2va row sits at t = 1.0"
        );

        let t = PackedLayout::row_timesteps(0.4, 0.7);
        assert_eq!(t.len(), NUM_ROW_CLASSES);
        assert_eq!(t[RowClass::Video as usize], 0.4);
        assert_eq!(t[RowClass::Audio as usize], 0.7);
        assert_eq!(t[RowClass::ConditionVideo as usize], KEYFRAME_NOISE_AUG);
        assert_eq!(t[RowClass::ConditionAudio as usize], 1.0);
        // Once the video schedule passes 0.999 the anchors follow it.
        assert_eq!(PackedLayout::row_timesteps(0.9995, 0.7)[2], 0.9995);
    }

    /// Tags and classes are assigned per row, and the conditioning anchors are tagged **video**
    /// while sitting in their own class.
    #[test]
    fn tags_and_classes_are_assigned_per_row() {
        let k = layout(&[KeyframeAnchor::First]);
        let tags = k.token_tags();
        let classes = k.row_classes();
        for &row in k.text_indices() {
            assert_eq!(tags[row as usize], TEXT_TAG);
        }
        for &row in k.audio_indices() {
            assert_eq!(tags[row as usize], AUDIO_TAG);
            assert_eq!(classes[row as usize], RowClass::Audio as u32);
        }
        for (i, &row) in k.video_indices().iter().enumerate() {
            assert_eq!(tags[row as usize], VIDEO_TAG, "anchors are tagged video");
            let want = if i < k.num_condition_video_rows() {
                RowClass::ConditionVideo
            } else {
                RowClass::Video
            };
            assert_eq!(classes[row as usize], want as u32);
        }
        assert!(tags.iter().all(|&t| (t as usize) < MODALITY_NUM));
    }

    /// The scatter round-trips through the index tensors, and its result is the packed row order.
    #[test]
    fn scatter_and_gather_round_trip() {
        let k = layout(&[KeyframeAnchor::First]);
        let f = 2usize;
        let block = |n: usize, base: f32| {
            let v: Vec<f32> = (0..n * f).map(|i| base + i as f32).collect();
            Tensor::from_vec(v, (1, n, f), &dev()).unwrap()
        };
        let text = block(k.text_indices().len(), 1000.0);
        let video = block(k.video_indices().len(), 2000.0);
        let audio = block(k.audio_indices().len(), 3000.0);

        let packed = k.scatter(&text, &video, &audio).unwrap();
        assert_eq!(packed.dims(), &[1, k.seq_len(), f]);

        for (rows, want) in [
            (k.text_indices(), &text),
            (k.video_indices(), &video),
            (k.audio_indices(), &audio),
        ] {
            let got = k.gather(&packed, rows).unwrap();
            assert_eq!(flat(&got), flat(want));
        }

        // The packed order really is [text | conditions | audio | targets]: row 0 is text and the
        // first audio row lands after the conditioning block.
        let f_flat = flat(&packed);
        assert_eq!(f_flat[0], 1000.0);
        let audio_start = k.audio_indices()[0] as usize * f;
        assert_eq!(f_flat[audio_start], 3000.0);

        assert!(
            k.scatter(&video, &video, &audio).is_err(),
            "wrong block size"
        );
        assert!(
            k.gather(&text, k.text_indices()).is_err(),
            "a block that is not the packed sequence is rejected"
        );
        for bad in [
            vec![k.seq_len() as u32],
            vec![0, k.seq_len() as u32 + 7],
            vec![],
        ] {
            assert!(
                k.gather(&packed, &bad).is_err(),
                "{bad:?} must be rejected rather than reading adjacent memory"
            );
        }
    }

    /// The four row classes drive a `TimestepSchedule` whose per-row lookups resolve to the right
    /// timesteps, with no out-of-bounds gather.
    #[test]
    fn the_layout_drives_an_adaln_schedule() {
        use crate::dit::adaln::TimestepSchedule;

        let k = layout(&[KeyframeAnchor::First]);
        let video = SigmaSchedule::new(DenoiseModality::Video, 4).unwrap();
        let audio = SigmaSchedule::new(DenoiseModality::Audio, 4).unwrap();
        let steps: Vec<Vec<f32>> = (0..video.num_evals())
            .map(|i| {
                PackedLayout::row_timesteps(video.timesteps()[i], audio.timesteps()[i]).to_vec()
            })
            .collect();
        let schedule = TimestepSchedule::new(steps).unwrap();
        assert_eq!(schedule.num_row_classes(), NUM_ROW_CLASSES);

        for step in 0..schedule.num_steps() {
            let idx = schedule
                .adaln_indices(step, k.row_classes(), k.token_tags(), &dev())
                .unwrap();
            assert_eq!(idx.dims(), &[k.seq_len()]);
            let v = idx.to_vec1::<u32>().unwrap();
            assert!(*v.iter().max().unwrap() < schedule.modulation_rows() as u32);
            // Every text row addresses the same table block as a target video row: same class,
            // different tag.
            let text_row = k.text_indices()[0] as usize;
            let target_row = *k.generated_video_rows().first().unwrap() as usize;
            assert_eq!(
                v[text_row] - TEXT_TAG,
                v[target_row] - VIDEO_TAG,
                "text and target video share a timestep block"
            );
        }
    }

    #[test]
    fn malformed_layouts_are_rejected() {
        let g = JointGeometry::new(TEST_FRAMES, 4, 6).unwrap();
        let d = dev();
        assert!(
            PackedLayout::build(g, [1, 2, 2], &[], 2, &[], &d).is_err(),
            "no text"
        );
        assert!(
            PackedLayout::build(g, [1, 2, 2], &[9], 2, &[], &d).is_err(),
            "tag out of range"
        );
        assert!(
            PackedLayout::build(g, [1, 2, 2], &[TEXT_TAG], 0, &[], &d).is_err(),
            "no audio channels"
        );
        assert!(
            PackedLayout::build(g, [1, 5, 5], &[TEXT_TAG], 2, &[], &d).is_err(),
            "latent extent is not a patch multiple"
        );
        assert!(
            PackedLayout::build(g, [1, 0, 2], &[TEXT_TAG], 2, &[], &d).is_err(),
            "zero patch"
        );
        // A geometry whose latent-frame count has drifted off the audio clock never reaches the
        // row assembly at all.
        let drifted = JointGeometry {
            num_latent_frames: 31,
            ..g
        };
        assert!(
            PackedLayout::build(drifted, [1, 2, 2], &[TEXT_TAG], 2, &[], &d).is_err(),
            "the packing must not assemble a time-misaligned request"
        );
    }
}
