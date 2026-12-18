//! Shared planning and numerical reference for MiniMax-H3 scene protection.

use std::ops::Range;
use std::sync::Arc;

pub use gen_core::h3_protection::{
    H3Protection, H3ProtectionAttention, H3SceneAnchor, H3SceneFrame, H3SceneSource,
};
use gen_core::{Error, GenerationRequest, Result};

use crate::h3_continuity::{H3CarryGeometry, H3CarryState};
use crate::h3_plan::{H3_DEFAULT_VIDEO_STEPS, H3_DIT_LAYERS, H3_MAX_VIDEO_STEPS};
use crate::h3_schedule::{JointSchedule, AUDIO_SIGMA_SHIFT, VIDEO_SIGMA_SHIFT};
use crate::h3_windows::{H3WindowPhase, H3WindowScene};

/// Upper bound for the protected query tile, in FP32 score elements. Providers can honor a
/// tighter attention budget by splitting queries or head groups further.
pub const H3_PROTECTION_SCORE_ELEMENTS: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct H3ProtectionAttentionLayout {
    pub queries: Range<usize>,
    pub motion_keys: Range<usize>,
    pub front_keys: Option<Range<usize>>,
    pub trailing_keys: Option<Range<usize>>,
    pub balance: f32,
}

#[derive(Clone, Debug)]
enum ProtectionSource {
    Carry(H3CarryState),
    Window(Arc<H3WindowScene>),
}

impl ProtectionSource {
    fn carry(&self) -> Option<&H3CarryState> {
        match self {
            Self::Carry(state) => Some(state),
            Self::Window(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct H3ProtectionPlan {
    options: H3Protection,
    scene: Option<ProtectionSource>,
    plane_rows: usize,
    target_video_planes: usize,
    sequence_bound: u64,
    /// Half-open range of new target video planes. Audio holds are independent.
    new_video: Range<usize>,
}

impl H3ProtectionPlan {
    pub(crate) fn new(
        req: &GenerationRequest,
        options: &H3Protection,
        scene: Option<H3CarryState>,
        geometry: H3CarryGeometry,
        target_video_planes: usize,
        new_video: Range<usize>,
        capture: bool,
    ) -> Result<Self> {
        Self::with_source(
            req,
            options,
            scene.map(ProtectionSource::Carry),
            geometry,
            target_video_planes,
            new_video,
            capture,
        )
    }

    fn with_source(
        req: &GenerationRequest,
        options: &H3Protection,
        scene: Option<ProtectionSource>,
        geometry: H3CarryGeometry,
        target_video_planes: usize,
        new_video: Range<usize>,
        capture: bool,
    ) -> Result<Self> {
        if !options.context_noise.is_finite() || !(0.0..=1.0).contains(&options.context_noise) {
            return Err(invalid(
                "context noise strength must be finite and in 0..=1",
            ));
        }
        if options.context_noise != 0.0 && new_video.start == 0 {
            return Err(invalid("context noise requires a held video prefix"));
        }
        if options.scene == H3SceneSource::Reset && (!capture || new_video.is_empty()) {
            return Err(invalid(
                "reset requires a capture and an unheld video plane",
            ));
        }
        if matches!(&options.scene, H3SceneSource::Replace(_))
            && !capture
            && options.front.is_none()
            && options.trailing.is_none()
        {
            return Err(invalid(
                "select an anchor or capture to use the replacement scene",
            ));
        }
        if (options.front.is_some() || options.trailing.is_some()) && scene.is_none() {
            return Err(invalid(
                "scene anchors require an inherited or selected clean scene",
            ));
        }
        let needs_tail = [options.front, options.trailing]
            .into_iter()
            .flatten()
            .any(|anchor| anchor.frame == H3SceneFrame::Tail);
        if needs_tail
            && scene
                .as_ref()
                .and_then(ProtectionSource::carry)
                .is_some_and(|state| {
                    state.metadata().scene.as_ref().map_or_else(
                        || state.metadata().parent.is_some(),
                        |lineage| !lineage.has_tail,
                    )
                })
        {
            return Err(invalid("this legacy continuation has no original scene tail; select the first capture of the scene"));
        }
        let veda = req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.veda.as_ref())
            .is_some_and(|veda| veda.enabled);
        if veda
            && options
                .trailing
                .is_some_and(|anchor| anchor.start_step != 0)
        {
            return Err(Error::Unsupported(
                "minimax-h3 protection: delayed trailing scene changes the sparse layout; use an immediate trailing anchor or disable Veda".into(),
            ));
        }
        let requested_steps = req.steps.unwrap_or(H3_DEFAULT_VIDEO_STEPS);
        if !(1..=H3_MAX_VIDEO_STEPS).contains(&requested_steps) {
            return Err(invalid("invalid H3 denoise evaluation count"));
        }
        let schedule = JointSchedule::with_shifts(
            requested_steps as usize + 1,
            req.scheduler_shift.unwrap_or(VIDEO_SIGMA_SHIFT),
            AUDIO_SIGMA_SHIFT,
        )?;
        if [options.front, options.trailing]
            .into_iter()
            .flatten()
            .any(|anchor| anchor.start_step >= schedule.num_evals())
        {
            return Err(invalid(
                "scene anchor start step must be within the effective schedule",
            ));
        }
        if let Some(attention) = &options.attention {
            if !attention.balance.is_finite() || attention.balance < 0.0 {
                return Err(invalid("attention balance must be finite and nonnegative"));
            }
            if attention.balance != 1.0 {
                let mut blocks = [false; H3_DIT_LAYERS];
                for &block in &attention.blocks {
                    if blocks
                        .get_mut(block)
                        .is_none_or(|seen| std::mem::replace(seen, true))
                    {
                        return Err(invalid(
                            "select distinct H3 attention blocks from 0 through 49",
                        ));
                    }
                }
                if attention.blocks.is_empty()
                    || new_video.start <= usize::from(options.front.is_some())
                    || new_video.is_empty()
                    || options.front.is_none() && options.trailing.is_none()
                {
                    return Err(invalid("attention balance requires selected blocks, a scene anchor, held motion and new video"));
                }
                if veda {
                    return Err(Error::Unsupported(
                        "minimax-h3 protection: selective attention requires exact attention; disable Veda for this request".into(),
                    ));
                }
            }
        }
        let sequence_bound = if options
            .attention
            .as_ref()
            .is_some_and(|attention| attention.balance != 1.0)
        {
            // The exact native allocator independently checks its actual packed shape. For a
            // head-only estimate with no loaded patch metadata, unit spatial patches conservatively
            // cover nonstandard source layouts.
            let canonical_rows = (geometry.width as usize / 32) * (geometry.height as usize / 32);
            let patch = if geometry.video_rows_per_latent == canonical_rows {
                [1, 2, 2]
            } else {
                [1, 1, 1]
            };
            let rows = gen_core::veda::workspace::Request {
                width: geometry.width,
                height: geometry.height,
                frames: geometry.frames as u32,
                ..req.into()
            };
            crate::veda::workspace::h3_row_bound_with_patch(rows, patch)?.0
        } else {
            0
        };
        Ok(Self {
            options: options.clone(),
            scene,
            plane_rows: geometry.video_rows_per_latent,
            target_video_planes,
            sequence_bound,
            new_video,
        })
    }

    pub fn scene(&self) -> Option<&H3CarryState> {
        self.scene.as_ref().and_then(ProtectionSource::carry)
    }

    pub(crate) fn for_window(
        req: &GenerationRequest,
        options: &H3Protection,
        geometry: H3CarryGeometry,
        motion: usize,
        phase: H3WindowPhase,
        scene: Option<&H3WindowScene>,
    ) -> Result<Option<Self>> {
        let mut effective = options.clone();
        effective.scene = H3SceneSource::Inherit;
        if scene.is_none() {
            // The original window is computed before its inherited scene has been captured.
            effective.front = None;
            effective.trailing = None;
            effective.attention = None;
        }
        if motion == 0 {
            effective.attention = None;
        }
        if motion == 0 || phase != H3WindowPhase::Early {
            effective.context_noise = 0.0;
        }
        if effective.is_identity() {
            return Ok(None);
        }
        let target =
            gen_core::h3_continuity::video_latents_for_span(geometry.frames, geometry.frames)?;
        let source = scene.map(|scene| ProtectionSource::Window(Arc::new(scene.clone())));
        Self::with_source(
            req,
            &effective,
            source,
            geometry,
            target,
            motion..target,
            false,
        )
        .map(Some)
    }

    pub fn resets_scene(&self) -> bool {
        self.options.scene == H3SceneSource::Reset
    }

    pub(crate) fn establishes_scene_lineage(&self) -> bool {
        self.options.scene != H3SceneSource::Inherit
            || self.options.trailing.is_some()
            || self
                .options
                .front
                .is_some_and(|anchor| anchor.frame == H3SceneFrame::Tail)
    }

    pub fn front(&self, step: usize) -> Option<&[f32]> {
        self.active_anchor(self.options.front, step)
    }

    pub fn trailing(&self, step: usize) -> Option<&[f32]> {
        self.active_anchor(self.options.trailing, step)
    }

    /// Peak number of additional condition rows. An active trailing scene is appended to the
    /// model call only and leaves the last target row and the explicit end hold intact.
    pub fn extra_condition_video_rows(&self) -> usize {
        usize::from(self.options.trailing.is_some()) * self.plane_rows
    }

    /// Linear taper on the held temporal planes, from strongest at the start to zero at
    /// the join. Mix the clean row with its untouched initial video noise using this weight.
    pub fn context_noise_weight(&self, held_frame_index: usize, sigma_video: f32) -> f32 {
        let last = self.new_video.start.saturating_sub(1);
        if held_frame_index >= last {
            return 0.0;
        }
        let taper = (last - held_frame_index) as f32 / last as f32;
        (self.options.context_noise * sigma_video * taper).clamp(0.0, 1.0)
    }

    pub(crate) fn extra_device_bytes(
        &self,
        target_values: u64,
        condition_values: u64,
        plane_values: u64,
    ) -> u64 {
        let component_width = 56 * 128; // published attention projection width
        let scene_planes =
            u64::from(self.options.front.is_some()) + u64::from(self.options.trailing.is_some());
        let noise_values = if self.needs_context_noise() {
            // The whole held prefix can be staged together. Include the clean and initial
            // noise copies, two component products and their mixed result at FP32.
            (self.new_video.start as u64)
                .saturating_mul(plane_values)
                .saturating_mul(5)
        } else {
            0
        };
        let model_view = if scene_planes != 0 || noise_values != 0 {
            // One FP32 model-call copy plus staged anchor planes and the regional mix.
            // The original trajectory is already in the native baseline.
            target_values
                .saturating_add(condition_values)
                .saturating_add(plane_values.saturating_mul(scene_planes))
                .saturating_add(noise_values)
                .saturating_mul(4)
        } else {
            0
        };
        let appended = (self.extra_condition_video_rows() as u64)
            .saturating_mul(4 * (12 * component_width + 2 * 14_336));
        let attention = if self.has_selective_attention() {
            let eligible = (self.new_video.len() as u64).saturating_mul(self.plane_rows as u64);
            let scores = self
                .sequence_bound
                .saturating_mul(eligible)
                .saturating_mul(56)
                .min(H3_PROTECTION_SCORE_ELEMENTS as u64);
            // Six FP32 score planes plus full projected K/V and two native output copies.
            scores
                .saturating_mul(24)
                .saturating_add(self.sequence_bound.saturating_mul(4 * component_width * 4))
        } else {
            0
        };
        model_view
            .saturating_add(appended)
            .saturating_add(attention)
    }

    pub fn needs_context_noise(&self) -> bool {
        self.options.context_noise > 0.0
    }

    pub fn attention_blocks(&self) -> &[usize] {
        self.options
            .attention
            .as_ref()
            .filter(|attention| attention.balance != 1.0)
            .map_or(&[], |attention| attention.blocks.as_slice())
    }

    pub fn has_selective_attention(&self) -> bool {
        self.options
            .attention
            .as_ref()
            .is_some_and(|attention| attention.balance != 1.0)
    }

    /// Global packed sequence coordinates for protected attention. The backend supplies
    /// the actual first target row and, when a trailing anchor is active, its appended row.
    pub fn attention_layout(
        &self,
        step: usize,
        block: usize,
        first_target_video_row: usize,
        trailing_row_start: Option<usize>,
    ) -> Result<Option<H3ProtectionAttentionLayout>> {
        let Some(attention) = self
            .options
            .attention
            .as_ref()
            .filter(|attention| attention.balance != 1.0 && attention.blocks.contains(&block))
        else {
            return Ok(None);
        };
        let front = self.front(step).is_some();
        let trailing = self.trailing(step).is_some();
        if !front && !trailing {
            return Ok(None);
        }
        let packed = |plane: usize| {
            plane
                .checked_mul(self.plane_rows)
                .and_then(|row| first_target_video_row.checked_add(row))
                .ok_or_else(|| invalid("packed row index overflows"))
        };
        let trailing_keys = if trailing {
            let start = trailing_row_start
                .ok_or_else(|| invalid("active trailing anchor is missing from packing"))?;
            let end = start
                .checked_add(self.plane_rows)
                .ok_or_else(|| invalid("trailing rows overflow"))?;
            if start < packed(self.target_video_planes)? {
                return Err(invalid("trailing scene overlaps target video"));
            }
            Some(start..end)
        } else {
            None
        };
        let front_keys = if front {
            Some(first_target_video_row..packed(1)?)
        } else {
            None
        };
        Ok(Some(H3ProtectionAttentionLayout {
            queries: packed(self.new_video.start)?..packed(self.new_video.end)?,
            motion_keys: packed(usize::from(front))?..packed(self.new_video.start)?,
            front_keys,
            trailing_keys,
            balance: attention.balance,
        }))
    }

    fn active_anchor(&self, anchor: Option<H3SceneAnchor>, step: usize) -> Option<&[f32]> {
        let anchor = anchor.filter(|anchor| step >= anchor.start_step)?;
        let scene = self.scene.as_ref()?;
        Some(match (scene, anchor.frame) {
            (ProtectionSource::Carry(state), H3SceneFrame::Origin) => state.scene_origin(),
            (ProtectionSource::Carry(state), H3SceneFrame::Tail) => state
                .scene_tail()
                .unwrap_or_else(|| state.last_video_plane()),
            (ProtectionSource::Window(scene), H3SceneFrame::Origin) => &scene.origin,
            (ProtectionSource::Window(scene), H3SceneFrame::Tail) => &scene.tail,
        })
    }
}

pub(crate) fn validate_window_options(
    req: &GenerationRequest,
    options: &H3Protection,
    steps: usize,
    window_count: usize,
) -> Result<()> {
    if !options.context_noise.is_finite() || !(0.0..=1.0).contains(&options.context_noise) {
        return Err(invalid(
            "context noise strength must be finite and in 0..=1",
        ));
    }
    match options.scene {
        H3SceneSource::Replace(_) if options.front.is_none() && options.trailing.is_none() => {
            return Err(invalid(
                "a replacement scene requires a front or trailing anchor",
            ));
        }
        H3SceneSource::Reset => {
            return Err(invalid("scene reset requires an explicit cut or new capture; remove Reset to inherit this timeline's first window"));
        }
        _ => {}
    }
    let anchors = [options.front, options.trailing];
    if anchors
        .iter()
        .flatten()
        .any(|anchor| anchor.start_step >= steps)
    {
        return Err(invalid(
            "scene anchor start step must be within the effective schedule",
        ));
    }
    let veda = req
        .extensions
        .h3
        .as_ref()
        .and_then(|h3| h3.veda.as_ref())
        .is_some_and(|v| v.enabled);
    if veda
        && options
            .trailing
            .is_some_and(|anchor| anchor.start_step != 0)
    {
        return Err(invalid("delayed trailing scene changes the sparse layout"));
    }
    let attention = options
        .attention
        .as_ref()
        .filter(|attention| attention.balance != 1.0);
    if let Some(attention) = attention {
        if !attention.balance.is_finite() || attention.balance < 0.0 {
            return Err(invalid("attention balance must be finite and nonnegative"));
        }
        if attention.blocks.is_empty() || anchors.iter().all(Option::is_none) {
            return Err(invalid(
                "attention balance requires selected blocks and a scene anchor",
            ));
        }
        let mut seen = [false; H3_DIT_LAYERS];
        if attention.blocks.iter().any(|&block| {
            seen.get_mut(block)
                .is_none_or(|seen| std::mem::replace(seen, true))
        }) {
            return Err(invalid(
                "select distinct H3 attention blocks from 0 through 49",
            ));
        }
        if veda {
            return Err(invalid(
                "selective attention requires exact attention; disable Veda",
            ));
        }
    }
    if window_count == 1 && (options.context_noise > 0.0 || attention.is_some()) {
        return Err(invalid(
            "motion protection requires at least two native windows",
        ));
    }
    Ok(())
}

/// Extra normalized attention mass transferred from motion to scene for one query/head.
/// Given the conditional value means, add `delta * (mean_scene - mean_motion)` to the
/// ordinary attention output. This preserves every unrelated contribution.
pub fn attention_mass_delta(scene: f32, motion: f32, balance: f32) -> f32 {
    if scene == 0.0 || motion == 0.0 || balance == 1.0 {
        return 0.0;
    }
    let (scene, motion, balance) = (f64::from(scene), f64::from(motion), f64::from(balance));
    ((balance - 1.0) * scene * motion / (balance * scene + motion)) as f32
}

/// Explicit FP32 reference for provider tests. A zero-mass group makes the row a no-op.
pub fn redistribute_probabilities(
    probabilities: &mut [f32],
    layout: &H3ProtectionAttentionLayout,
) -> Result<()> {
    let scene = layout.front_keys.iter().chain(&layout.trailing_keys);
    let sum = |range: &Range<usize>| {
        probabilities
            .get(range.clone())
            .map(|values| values.iter().map(|value| f64::from(*value)).sum::<f64>())
            .ok_or_else(|| invalid("protected key range is outside attention probabilities"))
    };
    let scene_mass = scene
        .clone()
        .map(sum)
        .try_fold(0.0, |acc, mass| Ok::<f64, Error>(acc + mass?))?;
    let motion_mass = sum(&layout.motion_keys)?;
    if layout.balance == 1.0 || scene_mass == 0.0 || motion_mass == 0.0 {
        return Ok(());
    }
    let desired_scene = f64::from(layout.balance) * scene_mass;
    let eligible = scene_mass + motion_mass;
    let denom = desired_scene + motion_mass;
    let scene_share = eligible * (desired_scene / denom);
    let motion_share = eligible * (motion_mass / denom);
    // Normalize each probability before applying its target group share. Scaling the whole
    // donor by an f32 ratio can overflow even when the desired probability is bounded.
    for range in scene {
        for weight in &mut probabilities[range.clone()] {
            *weight = (f64::from(*weight) / scene_mass * scene_share) as f32;
        }
    }
    for weight in &mut probabilities[layout.motion_keys.clone()] {
        *weight = (f64::from(*weight) / motion_mass * motion_share) as f32;
    }

    Ok(())
}

fn invalid(message: &str) -> Error {
    Error::Msg(format!("minimax-h3 protection: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redistribution_preserves_every_unrelated_weight_and_matches_mass_transfer() {
        let input = [0.2, 0.15, 0.1, 0.05, 0.25, 0.1, 0.15];
        let mut layout = H3ProtectionAttentionLayout {
            queries: 3..5,
            front_keys: Some(1..2),
            trailing_keys: Some(2..3),
            motion_keys: 3..5,
            balance: 10.0,
        };
        let mut actual = input;
        redistribute_probabilities(&mut actual, &layout).unwrap();
        for i in [0, 5, 6] {
            assert_eq!(actual[i].to_bits(), input[i].to_bits());
        }
        let expected_scene = 0.55f32 * 2.5 / 2.8;
        let expected_motion = 0.55 - expected_scene;
        assert!((actual[1] + actual[2] - expected_scene).abs() < 1e-6);
        assert!((actual[3] + actual[4] - expected_motion).abs() < 1e-6);
        assert!((actual.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let values = [2., -3., 4., 5., -6., 7., 8.];
        let under = |weights: [f32; 7]| {
            weights
                .into_iter()
                .zip(values)
                .map(|(prob, value)| prob * value)
                .sum::<f32>()
        };
        let mean_scene = (0.15 * values[1] + 0.1 * values[2]) / 0.25;
        let mean_motion = (0.05 * values[3] + 0.25 * values[4]) / 0.3;
        let transfer = attention_mass_delta(0.25, 0.3, layout.balance);
        assert!(
            (under(input) + transfer * (mean_scene - mean_motion) - under(actual)).abs() < 1e-6
        );

        let mut neutral = input;
        layout.balance = 1.0;
        redistribute_probabilities(&mut neutral, &layout).unwrap();
        assert_eq!(neutral.map(f32::to_bits), input.map(f32::to_bits));
        let no_scene = [0.2, 0., 0., 0.05, 0.5, 0.1, 0.15];
        let mut zero_mass = no_scene;
        layout.balance = 10.0;
        redistribute_probabilities(&mut zero_mass, &layout).unwrap();
        assert_eq!(zero_mass.map(f32::to_bits), no_scene.map(f32::to_bits));
    }
    #[test]
    fn zero_balance_moves_share_into_a_positive_subnormal_motion_group() {
        let mut probabilities = [0.25, f32::from_bits(1), 0.75];
        redistribute_probabilities(
            &mut probabilities,
            &H3ProtectionAttentionLayout {
                queries: 2..3,
                front_keys: Some(0..1),
                trailing_keys: None,
                motion_keys: 1..2,
                balance: 0.0,
            },
        )
        .unwrap();
        assert_eq!(probabilities, [0.0, 0.25, 0.75]);
    }
}
