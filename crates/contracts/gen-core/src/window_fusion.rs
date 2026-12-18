//! Shared row operations for bounded joint video-window prediction fusion.

use crate::video_windows::VideoWindowBlend;
use crate::{Error, Result};
use std::ops::Range;

pub fn intersection(a: &Range<usize>, b: &Range<usize>) -> Range<usize> {
    a.start.max(b.start)..a.end.min(b.end)
}

pub fn raw_overlap_weight(
    row: usize,
    current: &Range<usize>,
    left: usize,
    right: usize,
    blend: VideoWindowBlend,
    strength: f32,
) -> f64 {
    let edge =
        |distance: usize, overlap: usize| ((distance + 1) as f64 / (overlap + 1) as f64).min(1.0);
    let t = edge(row - current.start, left).min(edge(current.end - row - 1, right));
    let raw = match blend {
        VideoWindowBlend::Uniform => 1.0,
        VideoWindowBlend::Linear => t,
        VideoWindowBlend::Cosine => 0.5 - 0.5 * (std::f64::consts::PI * t).cos(),
    };
    let strength = f64::from(strength);
    (1.0 - strength) + strength * raw
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("video windows: {reason}"))
}

pub struct WindowAccumulator {
    span: Range<usize>,
    width: usize,
    channels: usize,
    sums: Vec<f64>,
    masses: Vec<f64>,
    owners: Vec<usize>,
}

impl WindowAccumulator {
    pub fn new(span: Range<usize>, width: usize, channels: usize) -> Result<Self> {
        let count = span
            .len()
            .checked_mul(width)
            .and_then(|values| values.checked_mul(channels))
            .ok_or_else(|| invalid("fusion window allocation overflows"))?;
        let len = span.len();
        Ok(Self {
            span,
            width,
            channels,
            sums: vec![0.0; count],
            masses: vec![0.0; len],
            owners: vec![0; len],
        })
    }

    pub fn add(
        &mut self,
        source_span: &Range<usize>,
        input: &[f32],
        weight: impl Fn(usize) -> f64,
    ) {
        if self.channels == 0 {
            return;
        }
        for global in intersection(source_span, &self.span) {
            let local = global - self.span.start;
            let source = global - source_span.start;
            let mass = weight(global);
            if mass == 0.0 {
                continue;
            }
            self.masses[local] += mass;
            self.owners[local] += 1;
            for channel in 0..self.channels {
                let output_base = (channel * self.span.len() + local) * self.width;
                let source_base = (channel * source_span.len() + source) * self.width;
                for channel_value in 0..self.width {
                    self.sums[output_base + channel_value] +=
                        f64::from(input[source_base + channel_value]) * mass;
                }
            }
        }
    }

    pub fn normalized(
        self,
        sum_weights: impl Fn(usize, f64) -> f64,
    ) -> Result<(Vec<f32>, usize, f64)> {
        if self.channels == 0 {
            return Ok((Vec::new(), 0, 0.0));
        }
        let mut max_error = 0.0f64;
        let mut shared = 0;
        for (local, &mass) in self.masses.iter().enumerate() {
            if !mass.is_finite() || mass <= 0.0 {
                return Err(invalid("overlap fusion left a global latent row uncovered"));
            }
            if self.owners[local] > 1 {
                shared += 1;
                let row = self.span.start + local;
                let sum = sum_weights(row, mass);
                max_error = max_error.max((1.0 - sum).abs());
            }
        }
        let values = self
            .sums
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                (value / self.masses[(index / self.width) % self.span.len()]) as f32
            })
            .collect();
        Ok((values, shared, max_error))
    }
}
