//! The RefMod **extraction recipe** (SW-6057): every control upstream's `MiniMaxH3RefModExtract`
//! node and `extract_mod.py` CLI expose, as one serde type SceneWorks persists.
//!
//! # Wire format
//!
//! [`RefModRecipe`] serializes as a camelCase JSON object. The field names are a stable contract
//! (SceneWorks stores recipes in its catalog and in each artifact's provenance):
//!
//! | field | type | upstream | default |
//! |---|---|---|---|
//! | `name` | string | `name` | `""` (must be set) |
//! | `description` | string | `description` | `""` |
//! | `conceptType` | [`RefModConcept`] | `concept_type` | `generic` |
//! | `tags` | string[] | — (SceneWorks tags, appended after upstream's auto tags) | `[]` |
//! | `mode` | [`RefModMode`] | `mode` (`full`/`pooled` accepted as aliases) | `training` |
//! | `shortEdge` | int | `ref_resolution` | 1024 |
//! | `canvas` | [`RefModCanvas`] | encode-mode shared canvas | `{"kind":"firstSource"}` |
//! | `crop` | [`RefModCrop`] | `common_upscale(..., "center")` | `center` |
//! | `poolH`, `poolW` | int | `pool_h`, `pool_w` | 16, 16 |
//! | `latentFrames` | int | `latent_frames` | 16 |
//! | `frameSnap` | [`RefModFrameSnap`] | `_snap_to_causal_grid` (node) / none (CLI) | `causal4k1` |
//! | `refineSteps` | int | `identity` | 500 |
//! | `refineLr` | float | `optimize_latent(lr=0.02)` | 0.02 |
//! | `multiplier` | int | `multiplier` | 1 |
//! | `maxTokens` | int | `max_tokens` (0 = off) | 5120 |
//! | `dedupThreshold` | float | `dedup_frame_indices(threshold=0.02)` | 0.02 |
//! | `backgroundRetention` | float | `background_retention` | 0.0 |
//!
//! Defaults are upstream's node-schema defaults, so a partially written (older) recipe reads back
//! as upstream would have run it; an unknown field is refused rather than silently dropped.
//! "Pooled" and "refined" are upstream's `training` mode with `refineSteps == 0` and `> 0`
//! ([`RefModRecipe::pooled`], [`RefModRecipe::refined`]); [`RefModRecipe::identity`] is the community
//! identity preset.

use serde::{Deserialize, Serialize};

use super::{RefModError, REFMOD_MAX_TOKENS};

/// The community identity preset's short edge (`cguide:15-23`).
pub const IDENTITY_PRESET_SHORT_EDGE: u32 = 1024;
/// The community identity preset's token budget (`cguide:98-105`; adele's 26 stills fit to 8 frames).
pub const IDENTITY_PRESET_MAX_TOKENS: u32 = 8192;
/// Upstream's `ref_resolution` widget range (`nodes:1221`): 256..=2048 …
pub const REFMOD_SHORT_EDGE_RANGE: std::ops::RangeInclusive<u32> = 256..=2048;
/// … in steps of 64.
pub const REFMOD_SHORT_EDGE_STEP: u32 = 64;
/// Upstream's `pool_h` / `pool_w` widget range (`nodes:1227-1237`): 2..=64, even.
pub const REFMOD_POOL_RANGE: std::ops::RangeInclusive<u32> = 2..=64;
/// Upstream's `latent_frames` widget range (`nodes:1238`).
pub const REFMOD_LATENT_FRAMES_RANGE: std::ops::RangeInclusive<u32> = 1..=16;
/// Upstream's `identity` (refinement steps) widget maximum (`nodes:1241`).
pub const REFMOD_MAX_REFINE_STEPS: u32 = 2000;
/// Upstream `optimize_latent`'s learning rate (`core:182`).
pub const REFMOD_DEFAULT_REFINE_LR: f64 = 0.02;
/// Upstream's `multiplier` widget range (`nodes:1246`).
pub const REFMOD_MULTIPLIER_RANGE: std::ops::RangeInclusive<u32> = 1..=10;
/// Upstream's near-duplicate threshold (`core:404`).
pub const REFMOD_DEFAULT_DEDUP_THRESHOLD: f64 = 0.02;
/// Port decision: the most SceneWorks tags a recipe may add.
pub const REFMOD_MAX_USER_TAGS: usize = 32;
/// Port decision: the longest SceneWorks tag, in characters.
pub const REFMOD_MAX_TAG_CHARS: usize = 64;
/// Port decision: a fixed canvas side, in pixels (multiples of 32, the resize grid).
pub const REFMOD_CANVAS_RANGE: std::ops::RangeInclusive<u32> = 32..=4096;
/// Port decision: the largest refinement learning rate accepted.
pub const REFMOD_MAX_REFINE_LR: f64 = 1.0;

/// What a RefMod represents — upstream's `CONCEPT_TYPES` (`core:59-66`), verbatim and in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefModConcept {
    /// `generic`.
    #[default]
    Generic,
    /// `identity` — a specific person/character.
    Identity,
    /// `pose_motion` — a pose/dance/gesture/camera move.
    PoseMotion,
    /// `clothing`.
    Clothing,
    /// `background`.
    Background,
    /// `style`.
    Style,
}

impl RefModConcept {
    /// Every concept, in upstream's order.
    pub const ALL: [Self; 6] = [
        Self::Generic,
        Self::Identity,
        Self::PoseMotion,
        Self::Clothing,
        Self::Background,
        Self::Style,
    ];

    /// The metadata spelling (`concept_type`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::Identity => "identity",
            Self::PoseMotion => "pose_motion",
            Self::Clothing => "clothing",
            Self::Background => "background",
            Self::Style => "style",
        }
    }

    /// Upstream's gloss for the concept, verbatim from the `CONCEPT_TYPES` comments
    /// (`core:59-66`).
    pub fn upstream_description(self) -> &'static str {
        match self {
            Self::Generic => "unspecified / mixed",
            Self::Identity => "a specific person/character — use mode=\"encode\" for this",
            Self::PoseMotion => "a pose, dance, gesture, camera move",
            Self::Clothing => "an outfit / garment, decoupled from who's wearing it",
            Self::Background => "environment / set / location plate",
            Self::Style => "look/grade/animation style, not a concrete subject",
        }
    }
}

impl std::str::FromStr for RefModConcept {
    type Err = RefModError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|c| c.as_str() == s)
            .ok_or_else(|| {
                RefModError::Recipe(format!(
                    "concept type {s:?} is not one of {:?}",
                    super::CONCEPT_TYPES
                ))
            })
    }
}

/// Extraction mode — upstream's `mode` (`full` / `pooled` are its legacy aliases).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RefModMode {
    /// Store the full-resolution normalized encode unchanged.
    #[serde(alias = "full")]
    Encode,
    /// Pool each source to a small grid, then (with `refineSteps > 0`) refine it against the full
    /// encode — "pooled" at zero steps, "refined" above.
    #[default]
    #[serde(alias = "pooled")]
    Training,
}

impl RefModMode {
    /// The metadata spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::Training => "training",
        }
    }
}

impl std::str::FromStr for RefModMode {
    type Err = RefModError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "encode" | "full" => Ok(Self::Encode),
            "training" | "pooled" => Ok(Self::Training),
            other => Err(RefModError::Recipe(format!(
                "unknown mode {other:?}; expected \"encode\" or \"training\""
            ))),
        }
    }
}

/// The pixel canvas every `encode`-mode source is fitted onto.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum RefModCanvas {
    /// Upstream: with more than one source, source 0's short-edge resize target; a single source
    /// keeps its own target.
    #[default]
    FirstSource,
    /// Every source (one or many) is fitted onto exactly `width x height` pixels — e.g. the
    /// community guide's 1024 x 1024 stills. Sides are multiples of 32 within
    /// [`REFMOD_CANVAS_RANGE`].
    Fixed {
        /// Canvas width in pixels.
        width: u32,
        /// Canvas height in pixels.
        height: u32,
    },
}

/// How a source whose aspect differs from the canvas is fitted onto it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModCrop {
    /// Upstream: cover the canvas and centre-crop the overflow (`common_upscale(..., "center")`).
    #[default]
    Center,
    /// Resize straight onto the canvas, distorting the aspect (the community guide's Method 3).
    Stretch,
}

/// How a video source's pixel-frame count is trimmed before the VAE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModFrameSnap {
    /// Upstream node (`_snap_to_causal_grid`): keep the first `4k + 1` frames.
    #[default]
    Causal4k1,
    /// Upstream CLI: no trim (the H3 VAE pads a partial clip by repeating its last frame).
    None,
    /// ComfyUI's core H3 reference node: keep the first `17k + 5` frames (the H3 VAE's clip grid);
    /// a video shorter than 5 frames is refused.
    Clip17k5,
}

/// How to build a RefMod. See the module docs for the wire format.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct RefModRecipe {
    /// Mod name (sanitized as upstream does: trimmed, `/` and `\` → `_`, non-empty).
    pub name: String,
    /// Free-text description.
    pub description: String,
    /// What the RefMod represents.
    pub concept_type: RefModConcept,
    /// SceneWorks tags, written after upstream's auto-generated tags.
    pub tags: Vec<String>,
    /// Extraction mode.
    pub mode: RefModMode,
    /// Target short edge in pixels — downscale only (256..=2048, multiple of 64). Both modes.
    pub short_edge: u32,
    /// The `encode`-mode canvas.
    pub canvas: RefModCanvas,
    /// How a source is fitted onto the canvas.
    pub crop: RefModCrop,
    /// Training-mode pool grid height (2..=64, even); the grid follows source 0's aspect with
    /// `max(pool_h, pool_w)` on the long side.
    pub pool_h: u32,
    /// Training-mode pool grid width (2..=64, even).
    pub pool_w: u32,
    /// `encode`: pixel frames sampled per video; `training`: most pooled latent frames per video.
    pub latent_frames: u32,
    /// Video frame-count trim before the VAE.
    pub frame_snap: RefModFrameSnap,
    /// Training-mode refinement (Adam) steps — upstream's `identity`; ignored by `encode`.
    pub refine_steps: u32,
    /// Refinement learning rate.
    pub refine_lr: f64,
    /// Repeat the whole stacked latent this many times along time (1..=10).
    pub multiplier: u32,
    /// Token budget (`0` = upstream's "off", bounded here by [`REFMOD_MAX_TOKENS`]).
    pub max_tokens: u32,
    /// Near-duplicate threshold for the budget fit (`0` keeps every frame before resampling).
    pub dedup_threshold: f64,
    /// Masked extraction only: the weight kept outside the mask (0 = fully blurred, 1 = no effect).
    pub background_retention: f64,
}

impl Default for RefModRecipe {
    /// Upstream's node-schema defaults (`nodes:1153-1249`), with an empty name.
    fn default() -> Self {
        Self {
            name: String::new(),
            description: String::new(),
            concept_type: RefModConcept::Generic,
            tags: Vec::new(),
            mode: RefModMode::Training,
            short_edge: 1024,
            canvas: RefModCanvas::FirstSource,
            crop: RefModCrop::Center,
            pool_h: 16,
            pool_w: 16,
            latent_frames: 16,
            frame_snap: RefModFrameSnap::Causal4k1,
            refine_steps: 500,
            refine_lr: REFMOD_DEFAULT_REFINE_LR,
            multiplier: 1,
            max_tokens: 5120,
            dedup_threshold: REFMOD_DEFAULT_DEDUP_THRESHOLD,
            background_retention: 0.0,
        }
    }
}

impl RefModRecipe {
    /// The community identity preset: `encode`, short edge 1024, 8192 tokens, concept `identity`.
    pub fn identity(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            concept_type: RefModConcept::Identity,
            mode: RefModMode::Encode,
            short_edge: IDENTITY_PRESET_SHORT_EDGE,
            max_tokens: IDENTITY_PRESET_MAX_TOKENS,
            refine_steps: 0,
            ..Self::default()
        }
    }

    /// Upstream `training` mode with no refinement — pure average pooling ("pooled").
    pub fn pooled(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            refine_steps: 0,
            ..Self::default()
        }
    }

    /// Upstream `training` mode with its default 500 refinement steps ("refined").
    pub fn refined(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    /// The token budget actually applied: `max_tokens`, or the artifact bound when it is `0`.
    pub fn token_budget(&self) -> usize {
        match self.max_tokens {
            0 => REFMOD_MAX_TOKENS,
            n => (n as usize).min(REFMOD_MAX_TOKENS),
        }
    }

    /// Refinement steps that run: `refine_steps` in `training` mode, `0` in `encode` mode.
    pub fn effective_refine_steps(&self) -> u32 {
        match self.mode {
            RefModMode::Encode => 0,
            RefModMode::Training => self.refine_steps,
        }
    }

    /// Upstream's `_sanitize_name`.
    pub fn sanitized_name(&self) -> Result<String, RefModError> {
        let name = self.name.trim().replace(['/', '\\'], "_");
        if name.is_empty() {
            return Err(RefModError::Recipe(
                "the RefMod name is empty; give it a name".into(),
            ));
        }
        Ok(name)
    }

    /// The SceneWorks tags, trimmed (empty ones dropped).
    pub fn user_tags(&self) -> Vec<String> {
        self.tags
            .iter()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect()
    }

    /// Validate every field, naming the field, its allowed values and what to change.
    pub fn validate(&self) -> Result<(), RefModError> {
        let bad = |msg: String| Err(RefModError::Recipe(msg));
        self.sanitized_name()?;
        if !REFMOD_SHORT_EDGE_RANGE.contains(&self.short_edge)
            || !self.short_edge.is_multiple_of(REFMOD_SHORT_EDGE_STEP)
        {
            return bad(format!(
                "shortEdge {} must be within {}..={} and a multiple of {REFMOD_SHORT_EDGE_STEP}",
                self.short_edge,
                REFMOD_SHORT_EDGE_RANGE.start(),
                REFMOD_SHORT_EDGE_RANGE.end()
            ));
        }
        if let RefModCanvas::Fixed { width, height } = self.canvas {
            for (axis, v) in [("width", width), ("height", height)] {
                if !REFMOD_CANVAS_RANGE.contains(&v) || !v.is_multiple_of(32) {
                    return bad(format!(
                        "canvas {axis} {v} must be within {}..={} and a multiple of 32",
                        REFMOD_CANVAS_RANGE.start(),
                        REFMOD_CANVAS_RANGE.end()
                    ));
                }
            }
            if self.mode == RefModMode::Training {
                return bad(
                    "a fixed canvas applies to mode \"encode\"; \"training\" resizes each source on \
                     its own and pools it to poolH x poolW — use canvas {\"kind\":\"firstSource\"}"
                        .into(),
                );
            }
        }
        for (field, v) in [("poolH", self.pool_h), ("poolW", self.pool_w)] {
            if !REFMOD_POOL_RANGE.contains(&v) || !v.is_multiple_of(2) {
                return bad(format!(
                    "{field} {v} must be an even number within {}..={} (the H3 DiT patches the \
                     latent 2x2)",
                    REFMOD_POOL_RANGE.start(),
                    REFMOD_POOL_RANGE.end()
                ));
            }
        }
        if !REFMOD_LATENT_FRAMES_RANGE.contains(&self.latent_frames) {
            return bad(format!(
                "latentFrames {} must be within {}..={}",
                self.latent_frames,
                REFMOD_LATENT_FRAMES_RANGE.start(),
                REFMOD_LATENT_FRAMES_RANGE.end()
            ));
        }
        if self.refine_steps > REFMOD_MAX_REFINE_STEPS {
            return bad(format!(
                "refineSteps {} exceeds {REFMOD_MAX_REFINE_STEPS}",
                self.refine_steps
            ));
        }
        if !self.refine_lr.is_finite()
            || self.refine_lr <= 0.0
            || self.refine_lr > REFMOD_MAX_REFINE_LR
        {
            return bad(format!(
                "refineLr {} must be a finite value in (0, {REFMOD_MAX_REFINE_LR}] (upstream uses \
                 {REFMOD_DEFAULT_REFINE_LR})",
                self.refine_lr
            ));
        }
        if !REFMOD_MULTIPLIER_RANGE.contains(&self.multiplier) {
            return bad(format!(
                "multiplier {} must be within {}..={}",
                self.multiplier,
                REFMOD_MULTIPLIER_RANGE.start(),
                REFMOD_MULTIPLIER_RANGE.end()
            ));
        }
        if self.max_tokens as usize > REFMOD_MAX_TOKENS {
            return bad(format!(
                "maxTokens {} exceeds the {REFMOD_MAX_TOKENS}-token RefMod bound (0 = no cap)",
                self.max_tokens
            ));
        }
        for (field, v) in [
            ("dedupThreshold", self.dedup_threshold),
            ("backgroundRetention", self.background_retention),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return bad(format!("{field} {v} must be a finite value within 0..=1"));
            }
        }
        if self.tags.len() > REFMOD_MAX_USER_TAGS {
            return bad(format!(
                "{} tags exceeds the {REFMOD_MAX_USER_TAGS}-tag bound",
                self.tags.len()
            ));
        }
        if let Some(t) = self
            .tags
            .iter()
            .find(|t| t.trim().chars().count() > REFMOD_MAX_TAG_CHARS)
        {
            return bad(format!(
                "tag {t:?} is longer than {REFMOD_MAX_TAG_CHARS} characters"
            ));
        }
        Ok(())
    }
}

/// Upstream's auto-generated `tags` (`nodes:1494-1495`): the source tally, the repeat factor when
/// above 1, and the mask note. `background_retention` is printed as Python prints a float.
pub fn auto_tags(
    images: usize,
    videos: usize,
    multiplier: u32,
    masked_retention: Option<f64>,
) -> Vec<String> {
    let mut tags = vec![format!("{images} img, {videos} vid")];
    if multiplier > 1 {
        tags.push(format!("x{multiplier} repeat"));
    }
    if let Some(r) = masked_retention {
        tags.push(format!("masked (bg_retention={})", python_float(r)));
    }
    tags
}

/// Python's `repr(float)` for the values a recipe carries (`0.0`, `0.25`, `1.0`).
fn python_float(v: f64) -> String {
    let s = format!("{v:?}");
    // Rust's Debug prints `1e-5` where Python prints `1e-05`.
    match s.split_once('e') {
        Some((m, e)) => {
            let (sign, digits) = match e.strip_prefix('-') {
                Some(d) => ("-", d),
                None => ("+", e),
            };
            format!("{m}e{sign}{digits:0>2}")
        }
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_matches_repr() {
        assert_eq!(python_float(0.0), "0.0");
        assert_eq!(python_float(0.25), "0.25");
        assert_eq!(python_float(1.0), "1.0");
        assert_eq!(python_float(0.3), "0.3");
        assert_eq!(python_float(1e-5), "1e-05");
    }
}
