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
//! # Row classes, and a correction to what sc-17145 recorded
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
//! | [`RowClass::ConditionAudio`] | reference soundtrack and held continuation rows | `1.0` |
//!
//! **Text rows take the VIDEO timestep, not `1.0`.** They are simply never overwritten by any of
//! the three assignments, so they keep the default fill. [`crate::dit::adaln`]'s module docs and
//! the sc-17242 spike comment both describe them as sitting at a clean `1.0`; that is wrong, and
//! `text_rows_carry_the_video_timestep` pins the correct reading against the reference's own
//! fixture. The `1.0` class is real but belongs to `ref2va` reference-audio rows, which `t2va` and
//! `fl2va` have none of.
//!
//! It does not change the arithmetic of the AdaLN cache — [`crate::dit::adaln::TimestepSchedule`]
//! is agnostic to what the classes mean — but it does change which rows are addressed by which
//! table block, which is a silent output change and not a cosmetic one.
//!
//! # Why all four classes are always declared
//!
//! [`crate::dit::adaln::TimestepSchedule::new`] rejects a schedule whose steps declare different
//! class counts, because a dropped class shifts every later class index. So [`PackedLayout`] emits
//! all four at every step even when no row belongs to two of them; the unused timesteps cost one
//! extra block of the modulation table (~10 MB against the 26.02 GB the eviction saves) and buy a
//! class order that is stable across presentations.

use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;

use mlx_gen::{Error, Result};

use crate::denoise::geometry::JointGeometry;
use crate::denoise::schedule::{KEYFRAME_NOISE_AUG, REFERENCE_AUDIO_TIMESTEP};
use crate::dit::config::MODALITY_NUM;
use crate::dit::positions::{
    anchor_position_ids, audio_position_ids, frame_grid, keyframe_position_ids,
    reference_block_position_ids, temporal_grid, text_position_ids, to_array, video_position_ids,
    AnchorLatentGeometry, KeyframeAnchor, ReferenceLatentGeometry,
};

/// `MINIMAX_H3_VIDEO_TAG`.
pub const VIDEO_TAG: i32 = 0;
/// `MINIMAX_H3_TEXT_TAG`.
pub const TEXT_TAG: i32 = 1;
/// `MINIMAX_H3_AUDIO_TAG`.
pub const AUDIO_TAG: i32 = 2;

/// Row classes every step of a [`crate::dit::adaln::TimestepSchedule`] declares, in this order.
pub const NUM_ROW_CLASSES: usize = 4;

/// Which of the four per-step timesteps a row sits at. The discriminants are the class indices
/// [`crate::dit::adaln::TimestepSchedule`] is built with, and the order is load-bearing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum RowClass {
    /// Target video rows **and text rows** — the video schedule's `t`. See the module docs: text
    /// inherits the default fill, it is not pinned to 1.0.
    Video = 0,
    /// Target audio rows — the audio schedule's `t`.
    Audio = 1,
    /// `fl2va` keyframe conditioning rows — `max(video_t, 0.999)`.
    ConditionVideo = 2,
    /// Clean rows, originally used by the `ref2va` reference soundtrack — `1.0`.
    ConditionAudio = 3,
}

impl RowClass {
    /// The existing constant AdaLN coordinate for any clean conditioning or held row.
    pub(crate) const CLEAN: Self = Self::ConditionAudio;
}

#[derive(Debug, Clone)]
struct TargetAnchorRows {
    frame: usize,
    video: std::ops::Range<usize>,
    audio: std::ops::Range<usize>,
}

/// One assembled packed sequence's structure — everything about the rows, and nothing about their
/// contents.
///
/// Built once per request and reused at every step: none of it depends on the timestep.
#[derive(Debug, Clone)]
pub struct PackedLayout {
    geometry: JointGeometry,
    num_text_tokens: i32,
    audio_channels: i32,
    rows_per_frame: i32,
    num_condition_video_rows: i32,
    num_condition_audio_rows: i32,
    /// Exact native conditioning segments, retained independently of audio gaps.
    condition_spans: Vec<std::ops::Range<usize>>,
    seq_len: i32,
    position_ids: Array,
    position_rows: Vec<[f64; 3]>,
    timeline_trailing_time: Option<f64>,
    target_anchors: Vec<TargetAnchorRows>,
    token_tags: Array,
    row_classes: Array,
    video_indices: Vec<i32>,
    audio_indices: Vec<i32>,
    text_indices: Vec<i32>,
    /// `inverse[dest_row] = source_row` over `concat(text, video, audio)`. See [`Self::scatter`].
    inverse: Vec<i32>,
}

impl PackedLayout {
    /// Assemble the layout for a `t2va` / `fl2va` request.
    ///
    /// `text_token_tags` is one tag per text row — all [`TEXT_TAG`] for a plain prompt, but a
    /// keyframe's vision-block rows are tagged [`VIDEO_TAG`] by the conditioner, so it is supplied
    /// rather than assumed. `keyframe_anchors` is empty for `t2va`.
    pub fn build(
        geometry: JointGeometry,
        patch_size: [i32; 3],
        text_token_tags: &[i32],
        audio_channels: i32,
        keyframe_anchors: &[KeyframeAnchor],
    ) -> Result<Self> {
        geometry.validate()?;
        let (patch_h, patch_w) = (patch_size[1], patch_size[2]);
        if patch_h <= 0 || patch_w <= 0 {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: patch {patch_size:?} must be positive"
            )));
        }
        if text_token_tags.is_empty() {
            return Err(Error::Msg(
                "minimax-h3 packing: the packed sequence always carries at least one text row"
                    .into(),
            ));
        }
        if let Some(bad) = text_token_tags
            .iter()
            .find(|&&t| !(0..MODALITY_NUM).contains(&t))
        {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: text token tag {bad} is outside [0, {MODALITY_NUM})"
            )));
        }
        if audio_channels <= 0 {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: audio_channels must be positive, got {audio_channels}"
            )));
        }

        let num_text_tokens = text_token_tags.len() as i32;
        let rows_per_frame = (geometry.latent_height / patch_h) * (geometry.latent_width / patch_w);
        if rows_per_frame <= 0 {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: a {}x{} latent at patch {patch_h}x{patch_w} has no rows",
                geometry.latent_height, geometry.latent_width
            )));
        }
        let num_condition_video_rows = keyframe_anchors.len() as i32 * rows_per_frame;
        // `t2va` / `fl2va` carry no reference soundtrack; `ref2va` (sc-17149) is the only
        // presentation with leading audio conditioning rows.
        let num_condition_audio_rows = 0i32;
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
        if rows.len() as i32 != seq_len {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: assembled {} position rows for a {seq_len}-row sequence",
                rows.len()
            )));
        }
        let condition_spans = (num_condition_video_rows > 0)
            .then_some(condition_start as usize..audio_start as usize)
            .into_iter()
            .collect();
        let position_ids = to_array(&rows)?;

        // --- indices ---------------------------------------------------------------------------
        // video_indices SKIPS the audio block: conditioning rows, then the target rows.
        let video_indices: Vec<i32> = (condition_start..audio_start)
            .chain(video_start..seq_len)
            .collect();
        let audio_indices: Vec<i32> = (audio_start..video_start).collect();
        let text_indices: Vec<i32> = (0..num_text_tokens).collect();

        Self::assemble(
            geometry,
            num_text_tokens,
            audio_channels,
            rows_per_frame,
            num_condition_video_rows,
            num_condition_audio_rows,
            seq_len,
            position_ids,
            rows,
            condition_spans,
            text_token_tags,
            video_indices,
            audio_indices,
            text_indices,
        )
    }

    /// The per-row tags, row classes and scatter permutation, shared by both constructors.
    ///
    /// Shared **deliberately**: the leading-rows-are-conditioning rule is the one piece of this
    /// layout that `ref2va` extends rather than replaces, and two copies of it would let the
    /// `ConditionAudio` class be right on one path and silently absent on the other. `t2va` /
    /// `fl2va` pass `num_condition_audio_rows = 0` and take the same code.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        geometry: JointGeometry,
        num_text_tokens: i32,
        audio_channels: i32,
        rows_per_frame: i32,
        num_condition_video_rows: i32,
        num_condition_audio_rows: i32,
        seq_len: i32,
        position_ids: Array,
        position_rows: Vec<[f64; 3]>,
        condition_spans: Vec<std::ops::Range<usize>>,
        text_token_tags: &[i32],
        video_indices: Vec<i32>,
        audio_indices: Vec<i32>,
        text_indices: Vec<i32>,
    ) -> Result<Self> {
        // --- tags and row classes ---------------------------------------------------------------
        let mut tags = vec![0i32; seq_len as usize];
        let mut classes = vec![0i32; seq_len as usize];
        for (row, &tag) in text_indices.iter().zip(text_token_tags) {
            tags[*row as usize] = tag;
            // Text rows are never reassigned by `build_row_timesteps`: they keep the video default.
            classes[*row as usize] = RowClass::Video as i32;
        }
        for (i, &row) in audio_indices.iter().enumerate() {
            tags[row as usize] = AUDIO_TAG;
            classes[row as usize] = if (i as i32) < num_condition_audio_rows {
                RowClass::ConditionAudio as i32
            } else {
                RowClass::Audio as i32
            };
        }
        for (i, &row) in video_indices.iter().enumerate() {
            tags[row as usize] = VIDEO_TAG;
            classes[row as usize] = if (i as i32) < num_condition_video_rows {
                RowClass::ConditionVideo as i32
            } else {
                RowClass::Video as i32
            };
        }

        // --- the scatter permutation -------------------------------------------------------------
        // `concat(text, video, audio)` is the order per-modality row blocks arrive in; `inverse`
        // maps a destination row back to its source row, so one gather performs the scatter.
        let mut inverse = vec![-1i32; seq_len as usize];
        for (source, &dest) in text_indices
            .iter()
            .chain(&video_indices)
            .chain(&audio_indices)
            .enumerate()
        {
            if inverse[dest as usize] != -1 {
                return Err(Error::Msg(format!(
                    "minimax-h3 packing: row {dest} is claimed by two index tensors"
                )));
            }
            inverse[dest as usize] = source as i32;
        }
        if inverse.contains(&-1) {
            return Err(Error::Msg(
                "minimax-h3 packing: the three index tensors do not cover every row".into(),
            ));
        }

        Ok(Self {
            geometry,
            num_text_tokens,
            audio_channels,
            rows_per_frame,
            num_condition_video_rows,
            num_condition_audio_rows,
            seq_len,
            position_ids,
            position_rows,
            timeline_trailing_time: None,
            target_anchors: Vec::new(),
            condition_spans,
            token_tags: Array::from_slice(&tags, &[seq_len]),
            row_classes: Array::from_slice(&classes, &[seq_len]),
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
        patch_size: [i32; 3],
        text_token_tags: &[i32],
        audio_channels: i32,
        references: &[ReferenceLatentGeometry],
    ) -> Result<Self> {
        Self::build_ref2va_with_audio_channels(
            geometry,
            patch_size,
            text_token_tags,
            audio_channels,
            references,
            &vec![audio_channels; references.len()],
        )
    }

    /// Channel counts belong to each encoded reference, not to the generated stereo track.
    pub fn build_ref2va_with_audio_channels(
        geometry: JointGeometry,
        patch_size: [i32; 3],
        text_token_tags: &[i32],
        audio_channels: i32,
        references: &[ReferenceLatentGeometry],
        reference_audio_channels: &[i32],
    ) -> Result<Self> {
        Self::build_composed(
            geometry,
            patch_size,
            text_token_tags,
            audio_channels,
            &[],
            references,
            reference_audio_channels,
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
    /// layout, and with no anchors it is exactly [`Self::build_ref2va`].
    ///
    /// Every anchor and reference row is a condition row ([`RowClass::ConditionVideo`] /
    /// [`RowClass::ConditionAudio`]); `video_indices` and `audio_indices` list anchor rows first,
    /// then reference rows, then the generated rows, which is the order the condition-row tensors
    /// are concatenated in.
    #[allow(clippy::too_many_arguments)]
    pub fn build_composed(
        geometry: JointGeometry,
        patch_size: [i32; 3],
        text_token_tags: &[i32],
        audio_channels: i32,
        anchors: &[AnchorLatentGeometry],
        references: &[ReferenceLatentGeometry],
        reference_audio_channels: &[i32],
    ) -> Result<Self> {
        if reference_audio_channels.len() != references.len()
            || references
                .iter()
                .zip(reference_audio_channels)
                .any(|(r, &channels)| {
                    if r.num_audio_latents > 0 {
                        channels <= 0
                    } else {
                        channels != 0 && channels != audio_channels
                    }
                })
        {
            return Err(Error::Msg(
                "minimax-h3 packing: reference audio channel counts must match encoded references"
                    .into(),
            ));
        }
        if anchors
            .iter()
            .any(|a| a.num_audio_latents > 0 && a.audio_channels <= 0)
        {
            return Err(Error::Msg(
                "minimax-h3 packing: an anchor soundtrack must declare its channel count".into(),
            ));
        }
        geometry.validate()?;
        let (patch_h, patch_w) = (patch_size[1], patch_size[2]);
        if patch_h <= 0 || patch_w <= 0 {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: patch {patch_size:?} must be positive"
            )));
        }
        if text_token_tags.is_empty() {
            return Err(Error::Msg(
                "minimax-h3 packing: the packed sequence always carries at least one text row"
                    .into(),
            ));
        }
        if let Some(bad) = text_token_tags
            .iter()
            .find(|&&t| !(0..MODALITY_NUM).contains(&t))
        {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: text token tag {bad} is outside [0, {MODALITY_NUM})"
            )));
        }
        if audio_channels <= 0 {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: audio_channels must be positive, got {audio_channels}"
            )));
        }
        if references.is_empty() && anchors.is_empty() {
            return Err(Error::Msg(
                "minimax-h3 packing: a composed layout needs at least one reference or anchor; \
                 a text-only request is t2va"
                    .into(),
            ));
        }

        let num_text_tokens = text_token_tags.len() as i32;
        let rows_per_frame = (geometry.latent_height / patch_h) * (geometry.latent_width / patch_w);
        if rows_per_frame <= 0 {
            return Err(Error::Msg(format!(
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
        let mut rotary_time = f64::from(num_text_tokens);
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
            .map_err(|e| Error::Msg(format!("{e} (reference {i})")))?;
            reference_rows.push((audio_rows, video_rows));
            rotary_time += advance;
        }
        // The generated rows start where the references leave the clock; anchors are timed on it.
        let target_origin = rotary_time;

        let mut rows: Vec<[f64; 3]> = text_position_ids(num_text_tokens)?;
        let mut video_indices: Vec<i32> = Vec::new();
        let mut audio_indices: Vec<i32> = Vec::new();
        let mut target_anchors = Vec::with_capacity(anchors.len());
        let mut condition_spans = Vec::new();
        let mut cursor = num_text_tokens;

        // --- anchors first (upstream: `cond` / `cond_audio` right after the text) ----------------
        for (i, a) in anchors.iter().enumerate() {
            if a.num_latent_frames > 0 && a.frame_idx >= geometry.num_frames.max(0) as usize {
                return Err(Error::Msg(format!(
                    "minimax-h3 packing: anchor {i} starts at frame {} of a {}-frame clip",
                    a.frame_idx, geometry.num_frames
                )));
            }
            let (video_rows, audio_rows) =
                anchor_position_ids(a, target_origin, &target_frame_grid, &target_width_grid)
                    .map_err(|e| Error::Msg(format!("{e} (anchor {i})")))?;
            let video_start = cursor;
            for row in video_rows {
                video_indices.push(cursor);
                rows.push(row);
                cursor += 1;
            }
            if cursor > video_start {
                condition_spans.push(video_start as usize..cursor as usize);
            }
            let audio_start = cursor;
            for row in audio_rows {
                audio_indices.push(cursor);
                rows.push(row);
                cursor += 1;
            }
            target_anchors.push(TargetAnchorRows {
                frame: a.frame_idx,
                video: video_start as usize..audio_start as usize,
                audio: audio_start as usize..cursor as usize,
            });
        }

        // --- then the reference blocks, in packed order (audio first within a block) -------------
        for (audio_rows, video_rows) in reference_rows {
            for row in audio_rows {
                audio_indices.push(cursor);
                rows.push(row);
                cursor += 1;
            }
            let video_start = cursor;
            for row in video_rows {
                video_indices.push(cursor);
                rows.push(row);
                cursor += 1;
            }
            if cursor > video_start {
                condition_spans.push(video_start as usize..cursor as usize);
            }
        }
        let num_condition_video_rows = video_indices.len() as i32;
        let num_condition_audio_rows = audio_indices.len() as i32;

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

        if rows.len() as i32 != seq_len {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: assembled {} position rows for a {seq_len}-row composed \
                 sequence",
                rows.len()
            )));
        }
        let position_ids = to_array(&rows)?;

        audio_indices.extend(audio_start..video_start);
        video_indices.extend(video_start..seq_len);
        let text_indices: Vec<i32> = (0..num_text_tokens).collect();

        let mut layout = Self::assemble(
            geometry,
            num_text_tokens,
            audio_channels,
            rows_per_frame,
            num_condition_video_rows,
            num_condition_audio_rows,
            seq_len,
            position_ids,
            rows,
            condition_spans,
            text_token_tags,
            video_indices,
            audio_indices,
            text_indices,
        )?;
        layout.target_anchors = target_anchors;
        Ok(layout)
    }

    /// Packed conditioning segments [`Self::veda_layout`] leaves as dense globals, each with
    /// the engine-observed reason, so an execution report can say why they were not tiled.
    pub fn veda_dense_segments(&self) -> Vec<String> {
        use gen_core_h3::veda::contract::segment_grid;
        let mut reasons = Vec::new();
        let audio = self.num_condition_audio_rows as usize;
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
        shape: mlx_gen::gen_core::veda::contract::TileShape,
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
            self.geometry.num_latent_frames as usize,
            (self.geometry.latent_height / 2) as usize,
            (self.geometry.latent_width / 2) as usize,
        ];
        let generated = &self.video_indices[self.num_condition_video_rows as usize..];
        let start = *generated
            .first()
            .ok_or_else(|| Error::Msg("Veda missing target rows".into()))?
            as usize;
        if grid.iter().product::<usize>() != generated.len()
            || !generated
                .iter()
                .enumerate()
                .all(|(i, &r)| r as usize == start + i)
        {
            return Err(Error::Msg("Veda generated span/grid mismatch".into()));
        }
        spans.push(TiledSpan { start, grid, shape });
        Layout::from_spans(&spans, self.seq_len as usize).map_err(|e| Error::Msg(e.to_string()))
    }

    /// Rows in the packed sequence.
    pub fn seq_len(&self) -> i32 {
        self.seq_len
    }

    /// The geometry this layout was built for.
    pub fn geometry(&self) -> &JointGeometry {
        &self.geometry
    }

    /// Text rows.
    pub fn num_text_tokens(&self) -> i32 {
        self.num_text_tokens
    }

    /// Patched rows one latent frame contributes.
    pub fn rows_per_frame(&self) -> i32 {
        self.rows_per_frame
    }

    /// Channels the soundtrack is packed channel-major over.
    pub fn audio_channels(&self) -> i32 {
        self.audio_channels
    }

    /// Leading rows of [`Self::video_indices`] that are `fl2va` conditioning anchors, **not**
    /// denoised.
    pub fn num_condition_video_rows(&self) -> i32 {
        self.num_condition_video_rows
    }

    /// Leading rows of [`Self::audio_indices`] that are condition audio — reference soundtracks
    /// and guide-clip soundtracks (SW-6060). 0 for a plain `t2va` / `fl2va` layout
    /// ([`Self::build`]); any composed layout may carry them.
    pub fn num_condition_audio_rows(&self) -> i32 {
        self.num_condition_audio_rows
    }

    /// `[seq_len, 3]` float32 MM-RoPE coordinates.
    pub fn position_ids(&self) -> &Array {
        &self.position_ids
    }

    /// `[seq_len]` int32 per-row modality tags.
    pub fn token_tags(&self) -> &Array {
        &self.token_tags
    }

    /// `[seq_len]` int32 per-row [`RowClass`] — the class index
    /// [`crate::dit::adaln::TimestepSchedule::adaln_indices`] consumes.
    pub fn row_classes(&self) -> &Array {
        &self.row_classes
    }

    /// The packed clock's media origin after text and references.
    pub(crate) fn media_origin(&self) -> f64 {
        self.position_rows[self.generated_video_rows()[0] as usize][0]
    }

    /// Give every target row a stable timeline position even when window prompts differ in
    /// token count. Target-bound anchors share the same global clock, while text and independent
    /// reference blocks retain their existing positions.
    pub(crate) fn place_window_targets(
        &mut self,
        media_origin: f64,
        window: &gen_core_h3::h3_windows::H3Window,
    ) -> Result<()> {
        let shift_anchor = |rows: &mut [[f64; 3]], origin| {
            if let Some(first) = rows.first() {
                let start = first[0];
                for row in rows {
                    row[0] = origin + (row[0] - start);
                }
            }
        };
        for anchor in &self.target_anchors {
            shift_anchor(
                &mut self.position_rows[anchor.video.clone()],
                media_origin + window.condition_video_time(anchor.frame)?,
            );
            shift_anchor(
                &mut self.position_rows[anchor.audio.clone()],
                media_origin + window.condition_audio_time(anchor.frame)?,
            );
        }
        let video = &self.video_indices[self.num_condition_video_rows as usize..];
        for (plane, rows) in video.chunks_exact(self.rows_per_frame as usize).enumerate() {
            let time = media_origin + window.video_latent_time(plane)?;
            for &row in rows {
                self.position_rows[row as usize][0] = time;
            }
        }
        let audio = &self.audio_indices[self.num_condition_audio_rows as usize..];
        for (index, &row) in audio.iter().enumerate() {
            let latent = index % self.geometry.num_audio_latents as usize;
            self.position_rows[row as usize][0] =
                media_origin + window.audio_latent_time(latent)?;
        }
        self.timeline_trailing_time =
            Some(media_origin + window.video_latent_time(window.video_latents.len())?);
        self.position_ids = to_array(&self.position_rows)?;
        Ok(())
    }

    /// Append a model-only clean video plane after the target timeline, preserving every
    /// existing packed index and rotary coordinate. In the modality-local video block, the
    /// added plane is the last conditioning block immediately before the generated rows.
    pub(crate) fn with_trailing_scene(&self) -> Result<Self> {
        let generated = self.generated_video_rows();
        let stride = self.rows_per_frame as usize;
        let first = generated[0] as usize;
        let mut positions = self.position_rows.clone();
        let time = self
            .timeline_trailing_time
            .unwrap_or_else(|| positions[first][0] + self.geometry.video_rope_span());
        positions.extend(
            self.position_rows[first..first + stride]
                .iter()
                .map(|&[_, h, w]| [time, h, w]),
        );
        let new_len = self.seq_len + self.rows_per_frame;
        let mut index = self.video_indices.clone();
        index.splice(
            self.num_condition_video_rows as usize..self.num_condition_video_rows as usize,
            self.seq_len..new_len,
        );
        let mut result = Self::assemble(
            self.geometry,
            self.num_text_tokens,
            self.audio_channels,
            self.rows_per_frame,
            self.num_condition_video_rows + self.rows_per_frame,
            self.num_condition_audio_rows,
            new_len,
            to_array(&positions)?,
            positions,
            // A fixed appended plane stays a dense global under Veda. Its position follows
            // the last tiled span, which must continue to be the generated video.
            self.condition_spans.clone(),
            &mlx_gen::array::host_i32(&self.token_tags)?[..self.num_text_tokens as usize],
            index,
            self.audio_indices.clone(),
            self.text_indices.clone(),
        )?;
        let mut classes = mlx_gen::array::host_i32(&self.row_classes)?;
        classes.resize(new_len as usize, RowClass::CLEAN as i32);
        result.row_classes = Array::from_slice(&classes, &[new_len]);
        Ok(result)
    }

    /// Derive one call's classes from the ordinary layout, preserving the solver's clean hold
    /// classes and remapping only explicitly noised or swapped generated-video rows.
    pub(crate) fn protection_row_classes(
        &self,
        noised: Option<std::ops::Range<usize>>,
        clean_front: bool,
    ) -> Result<Array> {
        if noised.is_none() && !clean_front {
            return Ok(self.row_classes.clone());
        }
        let mut classes = mlx_gen::array::host_i32(&self.row_classes)?;
        let generated = self.generated_video_rows();
        if let Some(noised) = noised {
            for &row in generated.get(noised).ok_or_else(|| {
                Error::Msg("minimax-h3 protection: noised rows exceed the video suffix".into())
            })? {
                classes[row as usize] = RowClass::Video as i32;
            }
        }
        if clean_front {
            for &row in &generated[..self.rows_per_frame as usize] {
                classes[row as usize] = RowClass::CLEAN as i32;
            }
        }
        Ok(Array::from_slice(&classes, &[self.seq_len]))
    }

    /// Assign clean AdaLN time to held targets without changing modality, coordinates or ownership.
    pub(crate) fn mark_clean_targets(
        &mut self,
        video: impl IntoIterator<Item = std::ops::Range<i32>>,
        audio: impl IntoIterator<Item = std::ops::Range<i32>>,
    ) -> Result<()> {
        let mut classes = mlx_gen::array::host_i32(&self.row_classes)?;
        mark_clean_rows(
            &mut classes,
            &self.video_indices,
            self.num_condition_video_rows,
            video,
        )?;
        mark_clean_rows(
            &mut classes,
            &self.audio_indices,
            self.num_condition_audio_rows,
            audio,
        )?;
        self.row_classes = Array::from_slice(&classes, &[self.seq_len]);
        Ok(())
    }

    /// Rows the video stream owns: conditioning anchors first, then the target rows.
    pub fn video_indices(&self) -> &[i32] {
        &self.video_indices
    }

    /// Rows the audio stream owns.
    pub fn audio_indices(&self) -> &[i32] {
        &self.audio_indices
    }

    /// Rows the text condition owns.
    pub fn text_indices(&self) -> &[i32] {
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
    /// through the layout's own index tensors, so a wrong index tensor produces a wrong sequence
    /// rather than a coincidentally-right concatenation.
    pub fn scatter(&self, text: &Array, video: &Array, audio: &Array) -> Result<Array> {
        let features = self.check_block(text, self.text_indices.len(), "text")?;
        if self.check_block(video, self.video_indices.len(), "video")? != features
            || self.check_block(audio, self.audio_indices.len(), "audio")? != features
        {
            return Err(Error::Msg(
                "minimax-h3 packing: the three row blocks must share a feature width".into(),
            ));
        }
        let sources = concatenate_axis(&[text.clone(), video.clone(), audio.clone()], 1)?;
        let perm = Array::from_slice(&self.inverse, &[self.seq_len]);
        Ok(sources.take_axis(&perm, 1)?)
    }

    /// Gather one modality's rows back out of a packed sequence.
    ///
    /// The inverse of [`Self::scatter`] for one block; `[1, seq_len, F]` → `[1, n, F]`.
    pub fn gather(&self, packed: &Array, rows: &[i32]) -> Result<Array> {
        let s = packed.shape();
        if s.len() != 3 || s[0] != 1 || s[1] != self.seq_len {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: expected a [1, {}, F] packed sequence, got {s:?}",
                self.seq_len
            )));
        }
        // Bounds-checked on the host, because **MLX does not bounds-check a gather** — an index
        // past the end reads whatever is adjacent in the buffer and the caller gets silent
        // garbage. The same hazard [`crate::dit::adaln::TimestepSchedule::adaln_indices`] guards.
        if rows.is_empty() {
            return Err(Error::Msg(
                "minimax-h3 packing: cannot gather zero rows".into(),
            ));
        }
        if let Some(bad) = rows.iter().find(|&&r| r < 0 || r >= self.seq_len) {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: row {bad} is outside [0, {}); MLX gathers out of bounds \
                 silently rather than failing",
                self.seq_len
            )));
        }
        let idx = Array::from_slice(rows, &[rows.len() as i32]);
        Ok(packed.take_axis(&idx, 1)?)
    }

    /// The generated (non-conditioning) tail of a video row block — the rows the scheduler writes.
    pub fn generated_video_rows(&self) -> &[i32] {
        &self.video_indices[self.num_condition_video_rows as usize..]
    }

    /// The generated tail of an audio row block.
    pub fn generated_audio_rows(&self) -> &[i32] {
        &self.audio_indices[self.num_condition_audio_rows as usize..]
    }

    fn check_block(&self, x: &Array, rows: usize, what: &str) -> Result<i32> {
        let s = x.shape();
        if s.len() != 3 || s[0] != 1 || s[1] != rows as i32 {
            return Err(Error::Msg(format!(
                "minimax-h3 packing: the {what} block must be [1, {rows}, F], got {s:?}"
            )));
        }
        Ok(s[2])
    }
}

fn mark_clean_rows(
    classes: &mut [i32],
    owners: &[i32],
    prefix: i32,
    ranges: impl IntoIterator<Item = std::ops::Range<i32>>,
) -> Result<()> {
    for span in ranges {
        if span.start < prefix || span.end < span.start || span.end as usize > owners.len() {
            return Err(Error::Msg(
                "minimax-h3 continuity: clean hold must fit the generated rows".into(),
            ));
        }
        for &row in &owners[span.start as usize..span.end as usize] {
            classes[row as usize] = RowClass::CLEAN as i32;
        }
    }
    Ok(())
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
    pub(super) const TEST_FRAMES: i32 = 124;

    fn layout(anchors: &[KeyframeAnchor]) -> PackedLayout {
        let geometry = JointGeometry::new(TEST_FRAMES, 4, 6).unwrap();
        PackedLayout::build(geometry, [1, 2, 2], &[TEXT_TAG; 5], 2, anchors).unwrap()
    }

    #[test]
    fn continuous_anchors_follow_the_later_window_clock_and_logical_end() {
        use crate::reference::ReferenceKind;
        use gen_core_h3::h3_windows::H3Window;

        let geometry = JointGeometry::new(TEST_FRAMES, 4, 6).unwrap();
        let references = [ReferenceLatentGeometry {
            kind: ReferenceKind::Video,
            num_latent_frames: 2,
            latent_height: 4,
            latent_width: 6,
            num_audio_latents: 8,
        }];
        let first = PackedLayout::build_composed(
            geometry,
            [1, 2, 2],
            &[TEXT_TAG; 5],
            2,
            &[],
            &references,
            &[2],
        )
        .unwrap();
        let anchors = [
            AnchorLatentGeometry {
                frame_idx: 17,
                num_latent_frames: 3,
                num_audio_latents: 4,
                audio_channels: 2,
            },
            AnchorLatentGeometry {
                // The last visible frame is local 112, though the physical clip ends at 123.
                frame_idx: 112,
                num_latent_frames: 1,
                num_audio_latents: 0,
                audio_channels: 0,
            },
        ];
        let mut later = PackedLayout::build_composed(
            geometry,
            [1, 2, 2],
            &[TEXT_TAG; 13],
            2,
            &anchors,
            &references,
            &[2],
        )
        .unwrap();
        let original = later.position_rows.clone();
        let anchor_rows = later.target_anchors.clone();
        let window = H3Window {
            index: 2,
            start_frame: 170,
            frames: TEST_FRAMES as usize,
            prompt: "a longer caption in the last window".into(),
            seed: 1,
            video_latents: 50..87,
            audio_latents: 283..490,
            output_frames: 192..283,
        };
        later
            .place_window_targets(first.media_origin(), &window)
            .unwrap();
        let guide = &anchor_rows[0];
        let end = &anchor_rows[1];
        assert_eq!(
            later.position_rows[guide.video.start][0],
            first.media_origin() + window.condition_video_time(17).unwrap()
        );
        assert_eq!(
            later.position_rows[guide.audio.start][0],
            first.media_origin() + window.condition_audio_time(17).unwrap()
        );
        assert_eq!(
            later.position_rows[end.video.start][0],
            first.media_origin() + window.condition_video_time(112).unwrap()
        );
        assert_ne!(
            later.position_rows[end.video.start][0],
            first.media_origin() + window.condition_video_time(123).unwrap()
        );
        let references = end.video.end..later.generated_audio_rows()[0] as usize;
        assert_eq!(
            later.position_rows[references.clone()],
            original[references]
        );
        assert_eq!(later.position_rows[..13], original[..13]);
    }

    #[test]
    fn veda_dense_reference_segments_carry_a_visible_reason() {
        use crate::reference::ReferenceKind;
        use mlx_gen::gen_core::veda::contract::TileShape;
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
        )
        .unwrap();
        let tiled = packed.veda_layout(TileShape([2, 4, 16])).unwrap();
        assert_eq!(tiled.reference, 2);
        let audio = format!("reference audio ({} rows)", packed.num_condition_audio_rows);
        let reasons = packed.veda_dense_segments();
        assert_eq!(reasons.len(), 1, "{reasons:?}");
        assert!(reasons[0].starts_with(&audio), "{reasons:?}");
        let mut reordered = packed.clone();
        let range = reordered.condition_spans[0].clone();
        reordered.position_rows.swap(range.start, range.start + 1);
        assert_eq!(
            reordered
                .veda_layout(TileShape([2, 4, 16]))
                .unwrap()
                .reference,
            1
        );
        let reasons = reordered.veda_dense_segments();
        assert_eq!(reasons.len(), 2, "{reasons:?}");
        assert!(reasons[1].starts_with(&format!(
            "reference segment 0 (rows {}..{})",
            range.start, range.end
        )));
    }

    #[test]
    fn veda_native_layout_retains_reference_global_and_target_rows() {
        use gen_core_h3::veda::contract::Budget;
        use mlx_gen::gen_core::veda::contract::TileShape;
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
            assert_eq!(tiled.valid.iter().sum::<usize>(), packed.seq_len() as usize);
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
        for frames in [124, 141, 345] {
            let geometry = JointGeometry::new(frames, 4, 6).unwrap();
            let fl2va = PackedLayout::build(
                geometry,
                [1, 2, 2],
                &[TEXT_TAG; 5],
                2,
                &[KeyframeAnchor::First, KeyframeAnchor::Last],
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
                &[anchor(0), anchor(frames as usize - 1)],
                &[],
                &[],
            )
            .unwrap();
            assert_eq!(composed.seq_len(), fl2va.seq_len());
            assert_eq!(composed.video_indices(), fl2va.video_indices());
            assert_eq!(composed.audio_indices(), fl2va.audio_indices());
            assert_eq!(
                composed.num_condition_video_rows(),
                fl2va.num_condition_video_rows()
            );
            assert_eq!(
                composed.row_classes().as_slice::<i32>(),
                fl2va.row_classes().as_slice::<i32>()
            );
            assert_eq!(
                composed.position_ids().as_slice::<f32>(),
                fl2va.position_ids().as_slice::<f32>(),
                "{frames} frames"
            );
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
        // A continuation guide: 22 frames (7 latents) + 10 stereo audio latents at frame 0; a
        // last-frame keyframe.
        let anchors = [
            AnchorLatentGeometry {
                frame_idx: 0,
                num_latent_frames: 7,
                num_audio_latents: 10,
                audio_channels: 2,
            },
            AnchorLatentGeometry {
                frame_idx: TEST_FRAMES as usize - 1,
                num_latent_frames: 1,
                num_audio_latents: 0,
                audio_channels: 0,
            },
        ];
        // An image reference and a two-frame RefMod block at their own geometry.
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
        // Row order: guide video 5..47, guide audio 47..67, keyframe 67..73, refs 73..82.
        let v = l.video_indices();
        assert_eq!(&v[..42], &(5..47).collect::<Vec<_>>()[..]);
        assert_eq!(&v[42..48], &(67..73).collect::<Vec<_>>()[..]);
        assert_eq!(&v[48..57], &(73..82).collect::<Vec<_>>()[..]);
        assert_eq!(&l.audio_indices()[..20], &(47..67).collect::<Vec<_>>()[..]);
        assert_eq!(l.generated_audio_rows()[0], 82);
        let classes = l.row_classes().as_slice::<i32>();
        assert!(classes[47..67]
            .iter()
            .all(|&c| c == RowClass::ConditionAudio as i32));
        assert!(classes[5..47]
            .iter()
            .chain(&classes[67..82])
            .all(|&c| c == RowClass::ConditionVideo as i32));

        // The clock: the image takes 1.0, the two-latent block 5/3 · (1 + 4) — the target starts
        // after both, and the anchors are timed from there.
        let pos = l.position_ids().as_slice::<f32>();
        let t = |row: usize| pos[row * 3];
        let target_origin = 5.0 + 1.0 + ROPE_FRAME_RESCALE * 5.0;
        assert_eq!(t(73), 5.0, "references start at the end of the text");
        assert_eq!(t(74), 6.0, "the image advanced the clock by 1.0");
        let (frame_rows, width_grid) = frame_grid(4, 6, 2, 2).unwrap();
        let guide_times = temporal_grid(7, target_origin).unwrap();
        for (k, &gt) in guide_times.iter().enumerate() {
            for (j, &[h, w]) in frame_rows.iter().enumerate() {
                let row = 5 + k * 6 + j;
                assert_eq!(
                    [pos[row * 3], pos[row * 3 + 1], pos[row * 3 + 2]],
                    [gt as f32, h as f32, w as f32]
                );
            }
        }
        // Guide audio: channel-major, from the guide's origin, on the target width extremes.
        assert_eq!(t(47), target_origin as f32);
        assert_eq!(t(56), (target_origin + 9.0) as f32);
        assert_eq!(pos[47 * 3 + 2], width_grid[0] as f32);
        assert_eq!(pos[57 * 3 + 2], *width_grid.last().unwrap() as f32);
        // The last-frame keyframe: target_origin + 5/3 · 123.
        assert_eq!(t(67), (target_origin + ROPE_FRAME_RESCALE * 123.0) as f32);
        // The generated rows start at the target origin.
        assert_eq!(
            t(l.generated_video_rows()[0] as usize),
            target_origin as f32
        );
        assert_eq!(
            t(l.generated_audio_rows()[0] as usize),
            target_origin as f32
        );

        // Refusals: nothing to compose, an anchor past the clip, an audio anchor with no channels.
        assert!(
            PackedLayout::build_composed(geometry, [1, 2, 2], &[TEXT_TAG], 2, &[], &[], &[])
                .is_err()
        );
        let late = AnchorLatentGeometry {
            frame_idx: TEST_FRAMES as usize,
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
            &[]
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
            &[]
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
        assert_eq!(l.text_indices(), (0..5).collect::<Vec<_>>());
        assert_eq!(l.audio_indices(), (5..419).collect::<Vec<_>>());
        assert_eq!(l.video_indices(), (419..641).collect::<Vec<_>>());
        assert_eq!(l.num_condition_video_rows(), 0);

        let k = layout(&[KeyframeAnchor::First, KeyframeAnchor::Last]);
        assert_eq!(k.seq_len(), 641 + 12);
        assert_eq!(k.num_condition_video_rows(), 12);
        // ...and the conditioning rows sit BETWEEN the text and the audio.
        assert_eq!(k.audio_indices(), (17..431).collect::<Vec<_>>());
    }

    /// **`video_indices` skips the audio block.** The trap: it is the conditioning rows followed by
    /// the target rows, not one contiguous range.
    #[test]
    fn video_indices_are_discontiguous_across_the_audio_block() {
        let k = layout(&[KeyframeAnchor::First, KeyframeAnchor::Last]);
        let v = k.video_indices();
        assert_eq!(v.len(), 12 + 222);
        assert_eq!(&v[..12], &(5..17).collect::<Vec<_>>()[..], "the anchors");
        assert_eq!(&v[12..], &(431..653).collect::<Vec<_>>()[..], "the targets");
        assert!(
            v[11] + 1 != v[12],
            "the audio block sits between the two runs"
        );
        // The scheduler writes only the tail — which is how the anchors survive the loop.
        assert_eq!(
            k.generated_video_rows(),
            &(431..653).collect::<Vec<_>>()[..]
        );
        assert_eq!(k.generated_audio_rows(), k.audio_indices());
    }

    /// **Text rows carry the VIDEO timestep**, not a clean 1.0 — they are never reassigned by
    /// `build_row_timesteps`. This is the correction to what sc-17145's docs recorded.
    #[test]
    fn text_rows_carry_the_video_timestep() {
        let k = layout(&[KeyframeAnchor::First]);
        let classes = k.row_classes().as_slice::<i32>();
        for &row in k.text_indices() {
            assert_eq!(
                classes[row as usize],
                RowClass::Video as i32,
                "text row {row} must sit at the video timestep, not 1.0"
            );
        }
        // ...and the 1.0 class exists but is unused here, because `fl2va` has no reference audio.
        assert_eq!(k.num_condition_audio_rows(), 0);
        assert!(
            !classes.contains(&(RowClass::ConditionAudio as i32)),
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

    #[test]
    fn trailing_scene_preserves_every_original_packed_row() {
        let original = layout(&[KeyframeAnchor::First]);
        let trailing = original.with_trailing_scene().unwrap();
        let stride = original.rows_per_frame() as usize;
        let start = original.seq_len() as usize;
        assert_eq!(trailing.seq_len() as usize, start + stride);
        assert_eq!(&trailing.position_rows[..start], &original.position_rows);
        assert_eq!(
            trailing.generated_video_rows(),
            original.generated_video_rows()
        );
        assert_eq!(
            trailing.generated_audio_rows(),
            original.generated_audio_rows()
        );
        assert_eq!(trailing.text_indices(), original.text_indices());
        let prefix = original.num_condition_video_rows() as usize;
        let added = &trailing.video_indices()[prefix..prefix + stride];
        assert!(added.iter().copied().eq(start as i32..trailing.seq_len()));
        let target = original.generated_video_rows()[0] as usize;
        let time = original.position_rows[target][0] + original.geometry().video_rope_span();
        for (i, [t, h, w]) in trailing.position_rows[start..].iter().copied().enumerate() {
            assert_eq!(t, time);
            assert_eq!([h, w], original.position_rows[target + i][1..]);
        }
        let old_classes = original.row_classes().as_slice::<i32>();
        let classes = trailing.row_classes().as_slice::<i32>();
        assert_eq!(&classes[..start], old_classes);
        assert!(classes[start..]
            .iter()
            .all(|&class| class == RowClass::CLEAN as i32));
        assert_eq!(trailing.condition_spans, original.condition_spans);
    }

    #[test]
    fn held_targets_use_clean_time_without_changing_other_rows() {
        let mut layout = layout(&[KeyframeAnchor::First]);
        let original = layout.row_classes().as_slice::<i32>().to_vec();
        let original_tags = layout.token_tags().as_slice::<i32>().to_vec();
        let prefix = layout.num_condition_video_rows();
        let last = layout.video_indices().len() as i32 - 1;
        let selected = [
            layout.video_indices()[prefix as usize],
            layout.video_indices()[last as usize],
            layout.audio_indices()[1],
            layout.audio_indices()[2],
        ];
        assert!(layout
            .mark_clean_targets(std::iter::once(0..1), [])
            .is_err());
        layout
            .mark_clean_targets([prefix..prefix + 1, last..last + 1], std::iter::once(1..3))
            .unwrap();
        let classes = layout.row_classes().as_slice::<i32>();
        for (row, &before) in original.iter().enumerate() {
            let expected = if selected.contains(&(row as i32)) {
                RowClass::CLEAN as i32
            } else {
                before
            };
            assert_eq!(classes[row], expected, "packed row {row}");
        }
        assert_eq!(layout.token_tags().as_slice::<i32>(), original_tags);
        assert_eq!(layout.num_condition_video_rows(), prefix);
        assert_eq!(
            PackedLayout::row_timesteps(0.0, 0.25)[RowClass::CLEAN as usize],
            1.0
        );
    }

    /// Tags and classes are assigned per row, and the conditioning anchors are tagged **video**
    /// while sitting in their own class.
    #[test]
    fn tags_and_classes_are_assigned_per_row() {
        let k = layout(&[KeyframeAnchor::First]);
        let tags = k.token_tags().as_slice::<i32>();
        let classes = k.row_classes().as_slice::<i32>();
        for &row in k.text_indices() {
            assert_eq!(tags[row as usize], TEXT_TAG);
        }
        for &row in k.audio_indices() {
            assert_eq!(tags[row as usize], AUDIO_TAG);
            assert_eq!(classes[row as usize], RowClass::Audio as i32);
        }
        for (i, &row) in k.video_indices().iter().enumerate() {
            assert_eq!(tags[row as usize], VIDEO_TAG, "anchors are tagged video");
            let want = if (i as i32) < k.num_condition_video_rows() {
                RowClass::ConditionVideo
            } else {
                RowClass::Video
            };
            assert_eq!(classes[row as usize], want as i32);
        }
        assert!(tags.iter().all(|t| (0..MODALITY_NUM).contains(t)));
    }

    /// The scatter round-trips through the index tensors, and its result is the packed row order.
    #[test]
    fn scatter_and_gather_round_trip() {
        let k = layout(&[KeyframeAnchor::First]);
        let f = 2;
        let block = |n: usize, base: f32| {
            let v: Vec<f32> = (0..n * f as usize).map(|i| base + i as f32).collect();
            Array::from_slice(&v, &[1, n as i32, f])
        };
        let text = block(k.text_indices().len(), 1000.0);
        let video = block(k.video_indices().len(), 2000.0);
        let audio = block(k.audio_indices().len(), 3000.0);

        let packed = k.scatter(&text, &video, &audio).unwrap();
        assert_eq!(packed.shape(), &[1, k.seq_len(), f]);

        for (rows, want) in [
            (k.text_indices(), &text),
            (k.video_indices(), &video),
            (k.audio_indices(), &audio),
        ] {
            let got = k.gather(&packed, rows).unwrap();
            assert_eq!(got.as_slice::<f32>(), want.as_slice::<f32>());
        }

        // The packed order really is [text | conditions | audio | targets]: row 0 is text and the
        // first audio row lands after the conditioning block.
        let flat = packed.as_slice::<f32>();
        assert_eq!(flat[0], 1000.0);
        let audio_start = k.audio_indices()[0] as usize * f as usize;
        assert_eq!(flat[audio_start], 3000.0);

        assert!(
            k.scatter(&video, &video, &audio).is_err(),
            "wrong block size"
        );
        assert!(
            k.gather(&text, k.text_indices()).is_err(),
            "a block that is not the packed sequence is rejected"
        );
        // MLX gathers out of bounds silently, so the row indices are checked on the host.
        for bad in [
            vec![k.seq_len()],
            vec![-1],
            vec![0, k.seq_len() + 7],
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
                .adaln_indices(step, k.row_classes(), k.token_tags())
                .unwrap();
            assert_eq!(idx.shape(), &[k.seq_len()]);
            let max: i32 = idx.max(None).unwrap().item();
            assert!(max < schedule.modulation_rows());
            // Every text row addresses the same table block as a target video row: same class,
            // different tag.
            let flat = idx.as_slice::<i32>();
            let text_row = k.text_indices()[0] as usize;
            let target_row = *k.generated_video_rows().first().unwrap() as usize;
            assert_eq!(
                flat[text_row] - TEXT_TAG,
                flat[target_row] - VIDEO_TAG,
                "text and target video share a timestep block"
            );
        }
    }

    #[test]
    fn malformed_layouts_are_rejected() {
        let g = JointGeometry::new(TEST_FRAMES, 4, 6).unwrap();
        assert!(
            PackedLayout::build(g, [1, 2, 2], &[], 2, &[]).is_err(),
            "no text"
        );
        assert!(
            PackedLayout::build(g, [1, 2, 2], &[9], 2, &[]).is_err(),
            "tag out of range"
        );
        assert!(
            PackedLayout::build(g, [1, 2, 2], &[TEXT_TAG], 0, &[]).is_err(),
            "no audio channels"
        );
        assert!(
            PackedLayout::build(g, [1, 5, 5], &[TEXT_TAG], 2, &[]).is_err(),
            "latent extent is not a patch multiple"
        );
        // A geometry whose latent-frame count has drifted off the audio clock never reaches the
        // row assembly at all.
        let drifted = JointGeometry {
            num_latent_frames: 31,
            ..g
        };
        assert!(
            PackedLayout::build(drifted, [1, 2, 2], &[TEXT_TAG], 2, &[]).is_err(),
            "the packing must not assemble a time-misaligned request"
        );
    }
}
