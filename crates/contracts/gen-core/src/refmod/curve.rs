//! RefMod **strength curves** (SW-6059): the reference-frame curve a RefMod's latent timeline is
//! weighted by, and the denoising-step curve every condition latent is re-mixed by per step.
//!
//! Both are ports of upstream `core.py` (`_ease`, `curve_strengths`, `curve_value_at`,
//! `Luisacaotica/ComfyUI-MiniMaxH3Mod@d0aea342`) and are checked against the upstream-derived test
//! vectors. The arithmetic runs in `f64` exactly like the Python it mirrors and is stored as `f32`.
//!
//! * A **frame curve** ([`RefModFrameCurve`]) gives one strength multiplier per latent frame of a
//!   video-kind RefMod (`T > 1`); a block's frame `k` is mixed toward its blur with
//!   `clamp(strength · s_k)` (upstream `H3RefMod.ref_block`). An image-kind RefMod ignores it.
//! * A **step curve** ([`RefModCurveEnvelope`] used through [`step_curve_mix`]) gives one mix per
//!   denoising evaluation at progress `x = 1 − σ_video`, re-mixing every condition latent toward its
//!   blur (upstream `MiniMaxH3RefModStepCurve`).

use serde::{Deserialize, Serialize};

use super::compose::RefModComposeError;

/// Upstream `CURVE_DIRECTIONS`: where the **concept** shows up in the output — the mirror of the
/// strength envelope over the reference's own timeline. Serialized with upstream's spelling; the
/// pre-rename names `increase` / `decrease` are accepted as aliases (`core:330-333`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefModCurveDirection {
    /// One strength everywhere (`linear` is flat at `value`; other shapes modulate around it).
    Constant,
    /// `0 → value`: the reference is released early and locks on at the end (legacy `increase`).
    #[serde(alias = "increase")]
    ConceptAtStart,
    /// `[0 .. value .. 0]`: the concept peaks mid-timeline.
    ConceptAtMiddle,
    /// `value → 0`: the reference locks the start and releases toward the end (legacy `decrease`).
    #[serde(alias = "decrease")]
    ConceptAtEnd,
    /// `[value .. 0 .. value]`: the concept at both ends.
    ConceptAtEnds,
}

impl RefModCurveDirection {
    /// Every direction, in upstream order.
    pub const ALL: [Self; 5] = [
        Self::Constant,
        Self::ConceptAtStart,
        Self::ConceptAtMiddle,
        Self::ConceptAtEnd,
        Self::ConceptAtEnds,
    ];

    /// Upstream's name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::ConceptAtStart => "concept_at_start",
            Self::ConceptAtMiddle => "concept_at_middle",
            Self::ConceptAtEnd => "concept_at_end",
            Self::ConceptAtEnds => "concept_at_ends",
        }
    }

    /// Parse upstream's name. `legacy` also admits `increase` / `decrease`, which upstream's curve
    /// math accepts but its graph-preset reader does not.
    pub fn parse(name: &str, legacy: bool) -> Option<Self> {
        match name {
            "increase" if legacy => Some(Self::ConceptAtStart),
            "decrease" if legacy => Some(Self::ConceptAtEnd),
            _ => Self::ALL.into_iter().find(|d| d.as_str() == name),
        }
    }
}

/// Upstream `CURVE_SHAPES`: how the envelope travels between its endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefModCurveShape {
    Linear,
    Ease,
    Sigmoid,
    Tanh,
    Quadratic,
    Cubic,
    Exponential,
    Stair,
    Elastic,
    Bump,
    Dip,
}

impl RefModCurveShape {
    /// Every shape, in upstream order.
    pub const ALL: [Self; 11] = [
        Self::Linear,
        Self::Ease,
        Self::Sigmoid,
        Self::Tanh,
        Self::Quadratic,
        Self::Cubic,
        Self::Exponential,
        Self::Stair,
        Self::Elastic,
        Self::Bump,
        Self::Dip,
    ];

    /// Upstream's name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Ease => "ease",
            Self::Sigmoid => "sigmoid",
            Self::Tanh => "tanh",
            Self::Quadratic => "quadratic",
            Self::Cubic => "cubic",
            Self::Exponential => "exponential",
            Self::Stair => "stair",
            Self::Elastic => "elastic",
            Self::Bump => "bump",
            Self::Dip => "dip",
        }
    }

    /// Parse upstream's name.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.as_str() == name)
    }
}

/// Upstream `_ease(shape, x)` for progress `x ∈ [0, 1]` (may overshoot for `elastic`).
pub fn ease(shape: RefModCurveShape, x: f64) -> f64 {
    match shape {
        RefModCurveShape::Linear => x,
        RefModCurveShape::Ease => x * x * (3.0 - 2.0 * x),
        RefModCurveShape::Sigmoid => 1.0 / (1.0 + (-12.0 * (x - 0.5)).exp()),
        RefModCurveShape::Tanh => 0.5 * ((8.0 * (x - 0.5)).tanh() + 1.0),
        RefModCurveShape::Quadratic => x * x,
        RefModCurveShape::Cubic => x * x * x,
        RefModCurveShape::Exponential => 2f64.powf(x) - 1.0,
        RefModCurveShape::Stair => (((x * 4.0).floor()) / 3.0).min(1.0),
        RefModCurveShape::Elastic => {
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                2f64.powf(-10.0 * x)
                    * ((x * 10.0 - 0.75) * (2.0 * std::f64::consts::PI / 3.0)).sin()
                    + 1.0
            }
        }
        RefModCurveShape::Bump => 1.0 - (2.0 * x - 1.0).abs(),
        RefModCurveShape::Dip => (2.0 * x - 1.0).abs(),
    }
}

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

/// A `(direction, shape, value)` envelope — upstream's split curve widgets and its graph-preset
/// payload. `value` is the non-zero endpoint, in `0..=1`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModCurveEnvelope {
    pub direction: RefModCurveDirection,
    pub shape: RefModCurveShape,
    pub value: f32,
}

/// Upstream `_LEGACY_CURVES`: single-name curves saved before the curve was split
/// (`core:243-249`).
pub const LEGACY_CURVE_NAMES: [&str; 5] = ["flat", "fade_in", "fade_out", "bump", "dip"];

impl RefModCurveEnvelope {
    /// The flat curve (`constant + linear + 1.0`): no weighting at all.
    pub const FLAT: Self = Self {
        direction: RefModCurveDirection::Constant,
        shape: RefModCurveShape::Linear,
        value: 1.0,
    };

    /// Upstream's Apply / Step Curve node default: `concept_at_end + ease + 1.0`.
    pub const UPSTREAM_NODE_DEFAULT: Self = Self {
        direction: RefModCurveDirection::ConceptAtEnd,
        shape: RefModCurveShape::Ease,
        value: 1.0,
    };

    /// A legacy single-name curve (`flat`, `fade_in`, `fade_out`, `bump`, `dip`).
    pub fn from_legacy_name(name: &str) -> Option<Self> {
        use RefModCurveDirection as D;
        use RefModCurveShape as S;
        let (direction, shape) = match name {
            "flat" => (D::Constant, S::Linear),
            "fade_in" => (D::ConceptAtStart, S::Linear),
            "fade_out" => (D::ConceptAtEnd, S::Linear),
            "bump" => (D::ConceptAtStart, S::Bump),
            "dip" => (D::Constant, S::Dip),
            _ => return None,
        };
        Some(Self {
            direction,
            shape,
            value: 1.0,
        })
    }

    /// `value` must be finite and in `0..=1` (upstream's widget range).
    pub fn validate(&self, what: &'static str) -> Result<(), RefModComposeError> {
        if !self.value.is_finite() || !(0.0..=1.0).contains(&self.value) {
            return Err(RefModComposeError::CurveValue {
                curve: what,
                value: self.value,
            });
        }
        Ok(())
    }

    /// The envelope at one progress `x` before the per-direction clamp — shared by both upstream
    /// evaluators. `None` only for `constant + linear`, which each evaluator treats specially.
    fn shaped(&self, x: f64) -> Option<f64> {
        let v = f64::from(self.value);
        let y = ease(self.shape, x);
        Some(match self.direction {
            RefModCurveDirection::Constant => {
                if self.shape == RefModCurveShape::Linear {
                    return None;
                }
                clamp01(v * y)
            }
            RefModCurveDirection::ConceptAtStart => clamp01(v * y),
            RefModCurveDirection::ConceptAtEnd => clamp01(v * (1.0 - y)),
            RefModCurveDirection::ConceptAtMiddle => clamp01(v * (1.0 - (2.0 * y - 1.0).abs())),
            RefModCurveDirection::ConceptAtEnds => clamp01(v * (2.0 * y - 1.0).abs()),
        })
    }

    /// Upstream `curve_strengths(spec, t)` for this envelope: one multiplier per latent frame,
    /// `x_k = k / (t − 1)`. `None` means **no curve** — `t ≤ 1`, or `constant + linear` at
    /// `value ≥ 1`; `constant + linear` below 1 is `[value; t]`, unclamped.
    pub fn frame_strengths(&self, t: usize) -> Option<Vec<f32>> {
        if t <= 1 {
            return None;
        }
        let denom = (t - 1) as f64;
        if self.direction == RefModCurveDirection::Constant
            && self.shape == RefModCurveShape::Linear
        {
            return (self.value < 1.0).then(|| vec![self.value; t]);
        }
        Some(
            (0..t)
                .map(|k| self.shaped(k as f64 / denom).unwrap_or(1.0) as f32)
                .collect(),
        )
    }

    /// Upstream `curve_value_at(spec, x)`: the envelope at one progress `x ∈ [0, 1]`;
    /// `constant + linear` is `value`, unclamped.
    pub fn value_at(&self, x: f64) -> f32 {
        self.shaped(x).map_or(self.value, |v| v as f32)
    }
}

/// The largest control-point list a frame curve may carry (port bound; upstream has none).
pub const REFMOD_MAX_CURVE_POINTS: usize = 256;

/// A RefMod's **reference-frame curve** — every form upstream's `curve_strengths` accepts that can
/// be expressed as data. JSON is tagged by `type`: `envelope`, `controlPoints` or `perFrame`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
pub enum RefModFrameCurve {
    /// A `(direction, shape, value)` envelope.
    Envelope {
        direction: RefModCurveDirection,
        shape: RefModCurveShape,
        value: f32,
    },
    /// `(x, y)` control points, sorted by `x` and linearly interpolated across the frames with
    /// constant extrapolation. `y` is used as-is (the block's strength clamp applies after).
    ControlPoints { points: Vec<[f32; 2]> },
    /// One multiplier per latent frame, used as-is; its length must equal the RefMod's `T`.
    PerFrame { values: Vec<f32> },
}

impl From<RefModCurveEnvelope> for RefModFrameCurve {
    fn from(e: RefModCurveEnvelope) -> Self {
        Self::Envelope {
            direction: e.direction,
            shape: e.shape,
            value: e.value,
        }
    }
}

impl RefModFrameCurve {
    /// The envelope, when this is one.
    pub fn envelope(&self) -> Option<RefModCurveEnvelope> {
        match *self {
            Self::Envelope {
                direction,
                shape,
                value,
            } => Some(RefModCurveEnvelope {
                direction,
                shape,
                value,
            }),
            _ => None,
        }
    }

    /// Structural validation, independent of any RefMod's `T`.
    pub fn validate(&self) -> Result<(), RefModComposeError> {
        match self {
            Self::Envelope { .. } => self
                .envelope()
                .map_or(Ok(()), |e| e.validate("frame curve")),
            Self::ControlPoints { points } => {
                if points.is_empty() || points.len() > REFMOD_MAX_CURVE_POINTS {
                    return Err(RefModComposeError::CurvePoints {
                        count: points.len(),
                        max: REFMOD_MAX_CURVE_POINTS,
                    });
                }
                if let Some(v) = points.iter().flatten().find(|v| !v.is_finite()) {
                    return Err(RefModComposeError::NonFinite {
                        field: "frame curve control point",
                        value: *v,
                    });
                }
                Ok(())
            }
            Self::PerFrame { values } => {
                if values.is_empty() || values.len() > REFMOD_MAX_CURVE_POINTS {
                    return Err(RefModComposeError::CurvePoints {
                        count: values.len(),
                        max: REFMOD_MAX_CURVE_POINTS,
                    });
                }
                if let Some(v) = values.iter().find(|v| !v.is_finite()) {
                    return Err(RefModComposeError::NonFinite {
                        field: "frame curve value",
                        value: *v,
                    });
                }
                Ok(())
            }
        }
    }

    /// Upstream `curve_strengths(spec, t)`: one multiplier per latent frame of a `T = t` RefMod, or
    /// `None` for no curve (`t ≤ 1`, or a flat envelope). A [`Self::PerFrame`] curve whose length is
    /// not `t` is refused.
    pub fn frame_strengths(&self, t: usize) -> Result<Option<Vec<f32>>, RefModComposeError> {
        self.validate()?;
        if t <= 1 {
            return Ok(None);
        }
        Ok(match self {
            Self::Envelope { .. } => self.envelope().and_then(|e| e.frame_strengths(t)),
            Self::PerFrame { values } => {
                if values.len() != t {
                    return Err(RefModComposeError::PerFrameLength {
                        values: values.len(),
                        frames: t,
                    });
                }
                Some(values.clone())
            }
            Self::ControlPoints { points } => {
                let mut pts: Vec<(f64, f64)> = points
                    .iter()
                    .map(|p| (f64::from(p[0]), f64::from(p[1])))
                    .collect();
                // Python's `sorted` is stable, as is `sort_by`.
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                let step = 1.0 / (t - 1) as f64;
                let (first, last) = (pts[0], pts[pts.len() - 1]);
                Some(
                    (0..t)
                        .map(|i| {
                            let x = i as f64 * step;
                            let y = if x <= first.0 {
                                first.1
                            } else if x >= last.0 {
                                last.1
                            } else {
                                pts.windows(2)
                                    .find(|w| w[0].0 <= x && x <= w[1].0)
                                    .map(|w| {
                                        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
                                        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
                                    })
                                    .unwrap_or(last.1)
                            };
                            y as f32
                        })
                        .collect(),
                )
            }
        })
    }
}

/// One sampled curve point for a UI preview.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModCurvePoint {
    /// Progress in `[0, 1]` (latent-frame position, or denoise progress `1 − σ`).
    pub x: f32,
    /// The multiplier there (`1.0` where the curve applies no weighting).
    pub y: f32,
}

/// Preview of a frame curve over a `frames`-frame RefMod: what each latent frame's strength is
/// multiplied by (before the block strength and the clamp). A flat curve previews as all `1.0`;
/// `frames < 2` previews a single point at `1.0`, because a one-frame (image-kind) RefMod ignores
/// its frame curve.
pub fn preview_frame_curve(
    curve: &RefModFrameCurve,
    frames: usize,
) -> Result<Vec<RefModCurvePoint>, RefModComposeError> {
    if frames < 2 {
        curve.validate()?;
        return Ok(vec![RefModCurvePoint { x: 0.0, y: 1.0 }]);
    }
    let values = curve
        .frame_strengths(frames)?
        .unwrap_or_else(|| vec![1.0; frames]);
    Ok(values
        .into_iter()
        .enumerate()
        .map(|(k, y)| RefModCurvePoint {
            x: (k as f64 / (frames - 1) as f64) as f32,
            y,
        })
        .collect())
}

/// The mix one denoising evaluation applies to every condition latent: `None` when the step uses
/// the pristine latents (upstream's `s ≥ 1` branch), else `Some(s)` with `s ∈ [0, 1]`, meaning
/// `s · pristine + (1 − s) · blur(pristine)`.
///
/// `video_timestep` is the engine's `t = 1 − σ_video` for that evaluation, so upstream's
/// `curve_value_at(spec, 1 − clamp(timestep/1000, 0, 1))` is `value_at(clamp(t, 0, 1))`.
pub fn step_curve_mix(curve: &RefModCurveEnvelope, video_timestep: f32) -> Option<f32> {
    let x = f64::from(video_timestep).clamp(0.0, 1.0);
    let s = curve.value_at(x);
    (s < 1.0).then(|| s.clamp(0.0, 1.0))
}

/// Preview of a step curve over `samples` evenly spaced denoise-progress points `x ∈ [0, 1]`
/// (0 = first step at high σ, 1 = the clean end): the mix each would apply (`1.0` = pristine).
pub fn preview_step_curve(
    curve: &RefModCurveEnvelope,
    samples: usize,
) -> Result<Vec<RefModCurvePoint>, RefModComposeError> {
    curve.validate("step curve")?;
    let n = samples.max(2);
    Ok((0..n)
        .map(|k| {
            let x = (k as f64 / (n - 1) as f64) as f32;
            RefModCurvePoint {
                x,
                y: step_curve_mix(curve, x).unwrap_or(1.0),
            }
        })
        .collect())
}
