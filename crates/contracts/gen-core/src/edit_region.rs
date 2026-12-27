//! Finishing an image edit on the region it changes (SW-F412): the request option and the per-image
//! record of what happened. The provider owns the detection, the split denoise and the paste-back.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Run the first steps on the whole frame, read where the edit is going, and finish on that region
/// only. `None` in [`crate::FeatureParams::edit_region`] is an ordinary whole-frame edit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditRegionSpec {
    /// Share of the steps run on the whole frame before the region is read.
    pub read_after: f32,
    /// Largest region finished on its own, as a share of the frame. A larger one finishes on the
    /// whole frame.
    pub max_share: f32,
}

impl Default for EditRegionSpec {
    fn default() -> Self {
        Self {
            read_after: 0.25,
            max_share: 0.7,
        }
    }
}

impl EditRegionSpec {
    /// Both settings are shares, so any share is accepted: [`Self::read_step`] keeps the read inside
    /// the schedule, and a `max_share` of zero always finishes on the whole frame.
    pub const SHARE: std::ops::RangeInclusive<f32> = 0.0..=1.0;

    pub fn validate(&self, id: &str) -> Result<()> {
        for (name, value) in [
            ("read_after", self.read_after),
            ("max_share", self.max_share),
        ] {
            if !Self::SHARE.contains(&value) {
                return Err(Error::Msg(format!(
                    "{id}: edit_region.{name} {value} must lie in {}..={}",
                    Self::SHARE.start(),
                    Self::SHARE.end()
                )));
            }
        }
        Ok(())
    }

    /// Whole-frame steps before the region is read: at least one, and at least one left after it.
    /// `None` when the edit has too few steps to split.
    pub fn read_step(&self, steps: usize) -> Option<usize> {
        (steps >= 2).then(|| {
            let step = (steps as f64 * f64::from(self.read_after)).round_ties_even() as usize;
            step.clamp(1, steps - 1)
        })
    }

    /// When to read again if the read after `read_step` found no usable region: half as many steps
    /// later. A distilled model's first predictions overshoot on a detailed photograph, so a small
    /// edit can look as if it covers the frame. `None` when no step would be left.
    pub fn second_read_step(read_step: usize, steps: usize) -> Option<usize> {
        Some((read_step * 3).div_ceil(2)).filter(|&step| step < steps)
    }
}

/// Why an edit that asked for [`EditRegionSpec`] finished on the whole frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WholeFrameReason {
    /// The early predictions showed no change.
    NoRegionFound,
    /// The region covers more than [`EditRegionSpec::max_share`] of the frame.
    RegionTooLarge,
    /// Fewer than two steps: nothing to split.
    TooFewSteps,
    /// The selected decoder does not decode at the output size (PiD).
    DecoderChangesSize,
}

/// What one image of an [`EditRegionSpec`] request did.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "finished_on", rename_all = "snake_case")]
pub enum EditRegionReport {
    Region {
        /// The region in output pixels.
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        frame_share: f32,
        /// Whole-frame steps run before the region was read.
        read_after_steps: u32,
    },
    WholeFrame {
        reason: WholeFrameReason,
        /// The region's share of the frame, when one was found.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frame_share: Option<f32>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_is_read_after_a_quarter_of_the_steps_and_leaves_one() {
        let spec = EditRegionSpec::default();
        let steps = [0, 1, 2, 4, 8, 10, 52].map(|steps| spec.read_step(steps));
        assert_eq!(
            steps,
            [None, None, Some(1), Some(1), Some(2), Some(2), Some(13)]
        );
        let late = EditRegionSpec {
            read_after: 0.9,
            ..spec
        };
        assert_eq!(late.read_step(2), Some(1));
        assert_eq!(late.read_step(4), Some(3));
        for (read_after, step) in [(0.0, 1), (1.0, 7)] {
            let edge = EditRegionSpec { read_after, ..spec };
            assert!(edge.validate("m").is_ok());
            assert_eq!(edge.read_step(8), Some(step));
        }
    }

    #[test]
    fn a_second_read_comes_half_as_many_steps_later_and_leaves_one() {
        let second = [(1, 2), (1, 4), (2, 8), (7, 28), (13, 52), (7, 8)]
            .map(|(read, steps)| EditRegionSpec::second_read_step(read, steps));
        assert_eq!(second, [None, Some(2), Some(3), Some(11), Some(20), None]);
    }

    #[test]
    fn out_of_range_settings_are_refused_by_name() {
        let spec = EditRegionSpec::default();
        assert!(spec.validate("m").is_ok());
        for read_after in [-0.1, 1.1, f32::NAN] {
            let error = EditRegionSpec { read_after, ..spec }.validate("m");
            assert!(error.unwrap_err().to_string().contains("read_after"));
        }
        for max_share in [-0.1, 1.1, f32::NAN] {
            let error = EditRegionSpec { max_share, ..spec }.validate("m");
            assert!(error.unwrap_err().to_string().contains("max_share"));
        }
    }
}
