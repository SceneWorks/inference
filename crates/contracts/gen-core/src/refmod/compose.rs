//! **RefMod composition** (SW-6059): how an ordered stack of RefMods becomes the blocks a render
//! packs — per-RefMod strength, copies, signed A/B axes and frame curves, request-level master
//! retention, deterministic scrambling and the denoising-step curve.
//!
//! This is the native port of upstream's loader → Apply → Step Curve chain
//! (`Luisacaotica/ComfyUI-MiniMaxH3Mod@d0aea342`: `MiniMaxH3RefModsLoader`, `MiniMaxH3RefModsAxis`,
//! `_ref_blocks`, `H3RefMod.ref_block`, `_make_step_wrapper`). The request contract is:
//!
//! * per RefMod — [`crate::Conditioning::RefModLatent`]'s `latent` and `strength` plus
//!   [`RefModEntryOptions`] (`copies`, `axis`, `frameCurve`);
//! * per request — [`RefModComposition`] (`retention`, `axes`, `scrambleSeed`, `stepCurve`), carried
//!   in [`crate::H3Extension::refmods`].
//!
//! [`resolve_composition`] is the one pure resolver every consumer (engines, plan/memory pricing,
//! admission, SceneWorks previews) calls; it needs only each RefMod's geometry, so pricing never has
//! to touch latent values.
//!
//! # Resolution, in upstream order
//!
//! 1. **Rows** (loader / axis): a row whose strength is `0` is dropped. A row that belongs to an
//!    axis is kept only on the side the axis value points to (`value > 0` → side B, `< 0` → side
//!    A, `|value| < 1e-6` → neither) and its strength is multiplied by `min(1, |value|)`
//!    (upstream's axis rows carry exactly that strength; a SceneWorks row strength defaults to 1, so
//!    the product reproduces upstream). Each kept row contributes `copies` identical entries, rows in
//!    stack order (`[r1, r1, r2, …]`).
//! 2. **Scramble** (Apply `scramble_seed ≥ 0` with at least two entries): CPython
//!    `random.Random(seed)` shuffles the **whole entries** (never frames inside a RefMod) and keeps
//!    the first `randint(max(1, n // 2), n)` — reproduced bit-exactly by [`scramble_order`].
//! 3. **Strength** per entry: `eff = clamp(row_strength · retention, 0, 1)`; `eff ≤ 0` drops the
//!    block (no tokens).
//! 4. **Frame curve** for a video-kind RefMod (`T > 1`) with a non-flat curve: frame `k` mixes with
//!    `clamp(eff · s_k)`. Otherwise the whole latent mixes with `eff`.
//!
//! **Port decision — the flat-curve quirk is not reproduced (SPEC §9.1).** Upstream's `ref_block`
//! skips the strength blend for a video-kind RefMod whenever its curve resolves to "no curve" (the
//! flat `constant + linear + 1.0` every shipped workflow uses), so a fractional strength or
//! retention is silently inert there while it works on image-kind RefMods. Its own docstring states
//! the intent — "A flat curve is identical to passing `strength` alone" — and this port implements
//! that intent: a flat or absent curve blends every kind by `eff`. A strength control either works
//! or is refused; it is never silently ignored.
//!
//! **Port decision — the default frame curve is none.** Upstream's Apply node defaults its widgets
//! to `concept_at_end + ease`; every shipped workflow and the usage guide set `constant + linear +
//! 1.0`. An absent `frameCurve` is the flat curve; a client that wants upstream's node default sends
//! [`RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT`] explicitly.

use serde::{Deserialize, Deserializer, Serialize};

use super::curve::{RefModCurveEnvelope, RefModFrameCurve};
use super::{
    blur_latent, token_count, validate_strength, RefModError, RefModLatentTensor, RefModMeta,
};

/// The most RefMod rows one request may stack (two upstream loaders of 8 rows each).
pub const REFMOD_MAX_ENTRIES_PER_REQUEST: usize = 16;
/// Upstream's copies widget ceiling (`copies_i ∈ [1, 10]`).
pub const REFMOD_MAX_COPIES: u32 = 10;
/// The most signed axes one request may define.
pub const REFMOD_MAX_AXES: usize = 16;
/// Upstream's scramble-seed widget ceiling (`2147483647`).
pub const REFMOD_MAX_SCRAMBLE_SEED: u32 = 2_147_483_647;
/// Latent frames of H3's longest legal output: [`crate::h3_memory::MAX_FRAMES`] (481) on the
/// `17n + 5` lattice encodes to `5n + 2` = 142 latent frames.
const H3_MAX_OUTPUT_LATENT_FRAMES: usize = (crate::h3_memory::MAX_FRAMES as usize - 5) / 17 * 5 + 2;
/// DiT patch tokens per latent frame on H3's full canvas: the 768 x 1344 px canvas budget
/// (`gen_core_h3::h3_memory::CANVAS_MAX_PIXELS`) at 32 px per token (16x VAE, 2x2 patch) = 1 008.
const H3_FULL_CANVAS_TOKENS_PER_FRAME: usize = (768 / 32) * (1344 / 32);
/// Native H3 video references a request may carry (`gen_core_h3::h3_reference::MAX_VIDEO_REFERENCES`).
const H3_MAX_NATIVE_VIDEO_REFERENCES: usize = 3;

/// **The expanded RefMod token ceiling** (SW-6062, E7): the most RefMod tokens one request may pack
/// after copies, axes, scrambling and zero-strength removal — [`RefModResolution::total_tokens`].
/// [`resolve_composition`] refuses more with [`RefModComposeError::TooManyTokens`]; SceneWorks'
/// API, compose preview and UI read this constant rather than a copy.
///
/// Derived from the limits the H3 planner already prices, not a guess: the largest native
/// reference conditioning H3 admits is 3 reference clips (its native video-reference cap), each
/// as long as the longest output (142 latent frames) on the full canvas (1 008 tokens per frame) —
/// 3 x 142 x 1 008 = **429 408** condition tokens. RefMods ride the same condition rows, so they may
/// add at most that much again. **By design the ceiling is the three-video envelope alone**, not
/// the full native reference envelope: a native set that adds images to the three videos (up to
/// 12 references, 9 of them images) prices larger, and that larger figure is deliberately not the
/// RefMod bound. Without it, 16 rows x 10 copies x the 65 536-token per-file bound
/// would ask for 10.5 M rows, which no admission budget can serve and no error explains.
pub const REFMOD_MAX_EXPANDED_TOKENS: usize =
    H3_MAX_NATIVE_VIDEO_REFERENCES * H3_MAX_OUTPUT_LATENT_FRAMES * H3_FULL_CANVAS_TOKENS_PER_FRAME;
/// Upstream's axis dead zone: `|value| < 1e-6` skips the row.
pub const REFMOD_AXIS_DEAD_ZONE: f32 = 1e-6;
/// Upstream's retention presets (`nodes:91-96`), in its order.
pub const RETENTION_PRESETS: [(&str, f32); 4] = [
    ("fully_preserved", 1.0),
    ("partially_preserved", 0.7),
    ("attribute_transfer", 0.4),
    ("weak_reference", 0.15),
];

/// A retention preset's value (`fully_preserved`, `partially_preserved`, `attribute_transfer`,
/// `weak_reference`).
pub fn retention_preset(name: &str) -> Option<f32> {
    RETENTION_PRESETS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, v)| v)
}

/// Typed, actionable composition failures.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RefModComposeError {
    #[error(
        "refmod composition: retention {0} is outside 0..=1 — 1 keeps every RefMod at its own \
         strength (fully_preserved), 0.7 partially_preserved, 0.4 attribute_transfer, 0.15 \
         weak_reference, 0 removes every RefMod"
    )]
    Retention(f32),
    #[error(
        "refmod composition: retention preset {0:?} is unknown — use a number in 0..=1 or one of \
         fully_preserved, partially_preserved, attribute_transfer, weak_reference"
    )]
    UnknownRetentionPreset(String),
    #[error("refmod composition: RefMod {entry}: {source}")]
    Strength { entry: usize, source: RefModError },
    #[error(
        "refmod composition: RefMod {entry} asks for {copies} copies; copies is 1..={max} (each \
         copy repeats the RefMod's full token count)"
    )]
    Copies { entry: usize, copies: u32, max: u32 },
    #[error(
        "refmod composition: RefMod {entry} is on axis {axis:?}, which the composition does not \
         define — add the axis to `axes` or remove the RefMod's `axis`"
    )]
    UnknownAxis { entry: usize, axis: String },
    #[error("refmod composition: axis ids must be non-empty and unique; {0:?} is not")]
    AxisId(String),
    #[error(
        "refmod composition: axis {axis:?} value {value} is outside -1..=1 — negative selects the \
         A side, positive the B side, the magnitude is the strength, 0 selects neither"
    )]
    AxisValue { axis: String, value: f32 },
    #[error("refmod composition: {count} axes, at most {max}")]
    TooManyAxes { count: usize, max: usize },
    #[error(
        "refmod composition: scramble seed {0} is outside -1..=2147483647 (-1 or absent turns \
         scrambling off)"
    )]
    ScrambleSeed(i64),
    #[error("refmod composition: the {curve} value {value} is outside 0..=1")]
    CurveValue { curve: &'static str, value: f32 },
    #[error("refmod composition: a frame curve carries {count} points/values; it needs 1..={max}")]
    CurvePoints { count: usize, max: usize },
    #[error(
        "refmod composition: a per-frame curve has {values} values for a {frames}-frame RefMod — \
         give exactly one value per latent frame, or use control points"
    )]
    PerFrameLength { values: usize, frames: usize },
    #[error("refmod composition: {field} {value} is not finite")]
    NonFinite { field: &'static str, value: f32 },
    #[error("refmod composition: RefMod {entry}: {message}")]
    Entry { entry: usize, message: String },
    #[error(
        "refmod composition: {count} RefMods stacked; at most {max} per request — combine \
         concepts into fewer RefMods"
    )]
    TooManyEntries { count: usize, max: usize },
    #[error(
        "refmod composition: the composed RefMods inject {total} tokens (copies included), above \
         the {max}-token ceiling for one request — lower `copies`, remove a RefMod, or re-extract \
         with a lower max-token budget"
    )]
    TooManyTokens { total: usize, max: usize },
}

impl From<RefModComposeError> for crate::Error {
    fn from(e: RefModComposeError) -> Self {
        crate::Error::Msg(e.to_string())
    }
}

/// Which end of a signed axis a RefMod sits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RefModAxisSide {
    /// Selected by a negative axis value.
    A,
    /// Selected by a positive axis value.
    B,
}

/// A RefMod's membership in a signed A/B axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModAxisMembership {
    /// The axis id, matching a [`RefModAxis::id`] in the request's composition.
    pub axis: String,
    pub side: RefModAxisSide,
}

fn one_copy() -> u32 {
    1
}

fn is_one(v: &u32) -> bool {
    *v == 1
}

/// Per-RefMod composition options beside its `strength` (the stack row). Serde-stable camelCase
/// field names and `deny_unknown_fields`, so a misspelt option is refused rather than silently
/// dropped. Clients must **nest** it (e.g. `{"id": …, "strength": …, "options": {…}}`); serde's
/// `flatten` disables `deny_unknown_fields` and is therefore not supported.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModEntryOptions {
    /// Identical copies of this RefMod's block, `1..=10` (each costs its full token count).
    #[serde(default = "one_copy", skip_serializing_if = "is_one")]
    pub copies: u32,
    /// Signed A/B axis membership; `None` = an ordinary row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<RefModAxisMembership>,
    /// Reference-frame curve over this RefMod's latent timeline; `None` = flat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_curve: Option<RefModFrameCurve>,
}

impl Default for RefModEntryOptions {
    fn default() -> Self {
        Self {
            copies: 1,
            axis: None,
            frame_curve: None,
        }
    }
}

impl RefModEntryOptions {
    /// The first non-finite float the options carry (the request floor's check).
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        match &self.frame_curve {
            Some(RefModFrameCurve::Envelope { value, .. }) if !value.is_finite() => {
                Some(("conditioning.ref_mod_latent.frame_curve.value", *value))
            }
            Some(RefModFrameCurve::ControlPoints { points }) => points
                .iter()
                .flatten()
                .find(|v| !v.is_finite())
                .map(|v| ("conditioning.ref_mod_latent.frame_curve.points", *v)),
            Some(RefModFrameCurve::PerFrame { values }) => values
                .iter()
                .find(|v| !v.is_finite())
                .map(|v| ("conditioning.ref_mod_latent.frame_curve.values", *v)),
            _ => None,
        }
    }
}

/// One signed A/B axis and its value in `-1..=1` (upstream `MiniMaxH3RefModsAxis` row `value_i`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModAxis {
    pub id: String,
    pub value: f32,
}

fn default_retention() -> f32 {
    1.0
}

fn is_full_retention(v: &f32) -> bool {
    *v == 1.0
}

/// Accept retention as a number or (legacy workflows) a preset name.
fn de_retention<'de, D: Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Raw {
        Number(f32),
        Preset(String),
    }
    match Raw::deserialize(d)? {
        Raw::Number(v) => Ok(v),
        Raw::Preset(name) => retention_preset(&name).ok_or_else(|| {
            serde::de::Error::custom(RefModComposeError::UnknownRetentionPreset(name))
        }),
    }
}

/// Accept the scramble seed as absent / `null` / `-1` (off) or `0..=2147483647`.
fn de_seed<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    match Option::<i64>::deserialize(d)? {
        None | Some(-1) => Ok(None),
        Some(v) if (0..=i64::from(REFMOD_MAX_SCRAMBLE_SEED)).contains(&v) => Ok(Some(v as u32)),
        Some(v) => Err(serde::de::Error::custom(RefModComposeError::ScrambleSeed(
            v,
        ))),
    }
}

/// The request-level RefMod composition (upstream Apply + Axis values + Step Curve). Serde-stable
/// camelCase names: `retention`, `axes`, `scrambleSeed`, `stepCurve`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RefModComposition {
    /// Master retention multiplied into every row strength, `0..=1` (a legacy preset name is
    /// accepted on read).
    #[serde(
        default = "default_retention",
        deserialize_with = "de_retention",
        skip_serializing_if = "is_full_retention"
    )]
    pub retention: f32,
    /// Signed A/B axis values that RefMods' [`RefModEntryOptions::axis`] refer to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub axes: Vec<RefModAxis>,
    /// Deterministic scramble seed; `None` (or `-1` on read) = off.
    #[serde(
        default,
        deserialize_with = "de_seed",
        skip_serializing_if = "Option::is_none"
    )]
    pub scramble_seed: Option<u32>,
    /// Denoising-step curve re-mixing every condition latent per evaluation; `None` = off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_curve: Option<RefModCurveEnvelope>,
}

impl Default for RefModComposition {
    fn default() -> Self {
        Self {
            retention: 1.0,
            axes: Vec::new(),
            scramble_seed: None,
            step_curve: None,
        }
    }
}

impl RefModComposition {
    /// Whether this is the identity composition (full retention, no axes, no scramble, no curve).
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Structural validation of the request-level fields.
    pub fn validate(&self) -> Result<(), RefModComposeError> {
        if !self.retention.is_finite() || !(0.0..=1.0).contains(&self.retention) {
            return Err(RefModComposeError::Retention(self.retention));
        }
        if self.axes.len() > REFMOD_MAX_AXES {
            return Err(RefModComposeError::TooManyAxes {
                count: self.axes.len(),
                max: REFMOD_MAX_AXES,
            });
        }
        for (i, a) in self.axes.iter().enumerate() {
            if a.id.trim().is_empty() || self.axes[..i].iter().any(|b| b.id == a.id) {
                return Err(RefModComposeError::AxisId(a.id.clone()));
            }
            if !a.value.is_finite() || !(-1.0..=1.0).contains(&a.value) {
                return Err(RefModComposeError::AxisValue {
                    axis: a.id.clone(),
                    value: a.value,
                });
            }
        }
        if let Some(seed) = self.scramble_seed {
            if seed > REFMOD_MAX_SCRAMBLE_SEED {
                return Err(RefModComposeError::ScrambleSeed(i64::from(seed)));
            }
        }
        if let Some(c) = &self.step_curve {
            c.validate("step curve")?;
        }
        Ok(())
    }

    /// The first non-finite float (the request floor's check).
    pub fn first_nonfinite_float(&self) -> Option<(&'static str, f32)> {
        if !self.retention.is_finite() {
            return Some(("extensions.h3.refmods.retention", self.retention));
        }
        if let Some(a) = self.axes.iter().find(|a| !a.value.is_finite()) {
            return Some(("extensions.h3.refmods.axes.value", a.value));
        }
        match self.step_curve {
            Some(c) if !c.value.is_finite() => {
                Some(("extensions.h3.refmods.step_curve.value", c.value))
            }
            _ => None,
        }
    }
}

/// One stack row as the resolver sees it: the RefMod's latent geometry (no values), its strength
/// and its options.
#[derive(Clone, Copy, Debug)]
pub struct RefModStackEntry<'a> {
    /// Latent frames `T`.
    pub frames: usize,
    /// Latent height `H`.
    pub height: usize,
    /// Latent width `W`.
    pub width: usize,
    /// Row strength, `0..=1`.
    pub strength: f32,
    pub options: &'a RefModEntryOptions,
}

impl<'a> RefModStackEntry<'a> {
    /// The entry for a stored latent.
    pub fn for_latent(
        latent: &RefModLatentTensor,
        strength: f32,
        options: &'a RefModEntryOptions,
    ) -> Self {
        Self {
            frames: latent.frames(),
            height: latent.height(),
            width: latent.width(),
            strength,
            options,
        }
    }
}

/// How one resolved block mixes its stored latent toward the blur.
#[derive(Clone, Debug, PartialEq)]
pub enum RefModBlockMix {
    /// One strength for the whole latent, `(0, 1]`; `1` is the stored latent bit-identically.
    Uniform(f32),
    /// One strength per latent frame (each in `[0, 1]`) — a video-kind RefMod under a non-flat
    /// frame curve.
    PerFrame(Vec<f32>),
}

/// One block the render packs, in packed order.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedRefModBlock {
    /// Index of the stack entry (request order among RefMods) this block comes from.
    pub entry: usize,
    /// Which copy of that entry (`0..copies`).
    pub copy: u32,
    /// `clamp(row_strength · retention)`, in `(0, 1]`.
    pub strength: f32,
    pub mix: RefModBlockMix,
    /// Tokens this block injects: `T · (H/2) · (W/2)`.
    pub tokens: usize,
}

impl ResolvedRefModBlock {
    /// The latent this block contributes: `s · z + (1 − s) · blur(z)`, uniform or per frame
    /// (upstream `H3RefMod.ref_block`), computed in `f32`.
    pub fn apply(&self, latent: &RefModLatentTensor) -> Result<RefModLatentTensor, RefModError> {
        apply_block_mix(latent, &self.mix)
    }
}

/// [`ResolvedRefModBlock::apply`] for an explicit mix.
pub fn apply_block_mix(
    latent: &RefModLatentTensor,
    mix: &RefModBlockMix,
) -> Result<RefModLatentTensor, RefModError> {
    let [c, t, h, w] = latent.shape();
    let per_frame: Vec<f32> = match mix {
        RefModBlockMix::Uniform(s) => {
            validate_strength(*s)?;
            if *s == 1.0 {
                return Ok(latent.clone());
            }
            vec![*s; t]
        }
        RefModBlockMix::PerFrame(st) => {
            if st.len() != t {
                return Err(RefModError::BadAxis {
                    axis: "per-frame strengths",
                    value: st.len(),
                });
            }
            for &s in st {
                validate_strength(s)?;
            }
            st.clone()
        }
    };
    let blurred = blur_latent(latent.data(), latent.shape());
    let plane = h * w;
    let data = latent.data();
    let mut out = Vec::with_capacity(data.len());
    for ci in 0..c {
        for (ti, &s) in per_frame.iter().enumerate() {
            let start = (ci * t + ti) * plane;
            let keep = 1.0 - s;
            out.extend(
                data[start..start + plane]
                    .iter()
                    .zip(&blurred[start..start + plane])
                    .map(|(&z, &b)| s * z + keep * b),
            );
        }
    }
    RefModLatentTensor::new(latent.shape(), out, latent.source_dtype())
}

/// The resolved composition.
#[derive(Clone, Debug, PartialEq)]
pub struct RefModResolution {
    /// Blocks in packed order (after copies, axes and scrambling; zero contribution removed).
    pub blocks: Vec<ResolvedRefModBlock>,
    /// Stack entries that contributed a row (axis side selected, strength > 0), in stack order,
    /// each once regardless of copies — the rows upstream's prompt hint is built from.
    pub active_entries: Vec<usize>,
    /// Entries before scrambling (rows × copies).
    pub expanded_entries: usize,
    /// Whether the scramble ran (a seed and at least two expanded entries).
    pub scrambled: bool,
    /// Σ block tokens — the expanded RefMod token total pricing and admission charge.
    pub total_tokens: usize,
}

impl RefModResolution {
    /// Upstream's `prompt_hint` over the active rows, given each stack entry's metadata (indexed
    /// like the stack). Never applied to the prompt by the engine.
    pub fn prompt_hint(&self, metas: &[&RefModMeta]) -> String {
        prompt_hint(self.active_entries.iter().filter_map(|&i| {
            metas
                .get(i)
                .map(|m| (m.concept_type.as_str(), m.description.as_str()))
        }))
    }
}

/// Upstream `_prompt_hint`: `"; "`-joined `"{concept_type}: {description}"` over rows whose
/// description is non-empty, in order. Data for the client to show or append; the engine never
/// injects it into the prompt (upstream has no text-side injection either).
pub fn prompt_hint<'a>(rows: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    rows.into_iter()
        .filter(|(_, d)| !d.is_empty())
        .map(|(c, d)| format!("{c}: {d}"))
        .collect::<Vec<_>>()
        .join("; ")
}

/// **The resolver**: an ordered stack plus the request-level composition → the effective ordered
/// blocks and their expanded token total. Pure: geometry only, no latent values. Refuses a total
/// above [`REFMOD_MAX_EXPANDED_TOKENS`].
pub fn resolve_composition(
    entries: &[RefModStackEntry<'_>],
    composition: &RefModComposition,
) -> Result<RefModResolution, RefModComposeError> {
    composition.validate()?;
    if entries.len() > REFMOD_MAX_ENTRIES_PER_REQUEST {
        return Err(RefModComposeError::TooManyEntries {
            count: entries.len(),
            max: REFMOD_MAX_ENTRIES_PER_REQUEST,
        });
    }
    // --- 1. rows (loader / axis) and copies -------------------------------------------------
    let mut active_entries = Vec::new();
    let mut items: Vec<(usize, u32, f64)> = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        validate_strength(e.strength)
            .map_err(|source| RefModComposeError::Strength { entry: i, source })?;
        let copies = e.options.copies;
        if !(1..=REFMOD_MAX_COPIES).contains(&copies) {
            return Err(RefModComposeError::Copies {
                entry: i,
                copies,
                max: REFMOD_MAX_COPIES,
            });
        }
        if let Some(c) = &e.options.frame_curve {
            c.validate()?;
            // A per-frame curve must match this RefMod's frames (checked even when the row is
            // dropped, so a bad request is refused regardless of today's axis values).
            c.frame_strengths(e.frames)?;
        }
        if e.frames == 0 || e.height == 0 || e.width == 0 {
            return Err(RefModComposeError::Entry {
                entry: i,
                message: format!(
                    "a {}x{}x{} latent has an empty axis",
                    e.frames, e.height, e.width
                ),
            });
        }
        let mut row = f64::from(e.strength);
        if let Some(m) = &e.options.axis {
            let Some(axis) = composition.axes.iter().find(|a| a.id == m.axis) else {
                return Err(RefModComposeError::UnknownAxis {
                    entry: i,
                    axis: m.axis.clone(),
                });
            };
            let v = axis.value;
            let selected = if v.abs() < REFMOD_AXIS_DEAD_ZONE {
                None
            } else if v > 0.0 {
                Some(RefModAxisSide::B)
            } else {
                Some(RefModAxisSide::A)
            };
            if selected != Some(m.side) {
                continue;
            }
            row *= f64::from(v.abs()).min(1.0);
        }
        if row <= 0.0 {
            continue;
        }
        active_entries.push(i);
        items.extend((0..copies).map(|k| (i, k, row)));
    }
    let expanded_entries = items.len();
    // --- 2. scramble --------------------------------------------------------------------------
    let scrambled = composition.scramble_seed.is_some() && items.len() > 1;
    if let (Some(seed), true) = (composition.scramble_seed, scrambled) {
        let order = scramble_order(items.len(), seed);
        items = order.into_iter().map(|j| items[j]).collect();
    }
    // --- 3./4. strength and frame curve per entry -------------------------------------------
    let retention = f64::from(composition.retention);
    let mut blocks = Vec::with_capacity(items.len());
    let mut total_tokens = 0usize;
    for (i, copy, row) in items {
        let eff = (row * retention).clamp(0.0, 1.0);
        if eff <= 0.0 {
            continue;
        }
        let e = &entries[i];
        let curve = match &e.options.frame_curve {
            Some(c) if e.frames > 1 => c.frame_strengths(e.frames)?,
            _ => None,
        };
        let mix = match curve {
            Some(s) => RefModBlockMix::PerFrame(
                s.iter()
                    .map(|&sk| (eff * f64::from(sk)).clamp(0.0, 1.0) as f32)
                    .collect(),
            ),
            None => RefModBlockMix::Uniform(eff as f32),
        };
        let tokens = token_count(e.frames, e.height, e.width);
        total_tokens = total_tokens.saturating_add(tokens);
        blocks.push(ResolvedRefModBlock {
            entry: i,
            copy,
            strength: eff as f32,
            mix,
            tokens,
        });
    }
    if total_tokens > REFMOD_MAX_EXPANDED_TOKENS {
        return Err(RefModComposeError::TooManyTokens {
            total: total_tokens,
            max: REFMOD_MAX_EXPANDED_TOKENS,
        });
    }
    Ok(RefModResolution {
        blocks,
        active_entries,
        expanded_entries,
        scrambled,
        total_tokens,
    })
}

/// CPython's Mersenne Twister (MT19937), only as far as `random.Random(int)` / `getrandbits(k ≤
/// 32)` / `_randbelow` need it.
struct CPythonRandom {
    mt: [u32; 624],
    index: usize,
}

impl CPythonRandom {
    fn init_genrand(s: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = s;
        for i in 1..624 {
            mt[i] = 1_812_433_253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, index: 624 }
    }

    /// `random.Random(seed)` for a non-negative integer seed: `init_by_array` over the 32-bit words
    /// of `|seed|`, least significant first (`[0]` for zero).
    fn new(seed: u64) -> Self {
        let mut key = Vec::new();
        let mut n = seed;
        loop {
            key.push((n & 0xffff_ffff) as u32);
            n >>= 32;
            if n == 0 {
                break;
            }
        }
        let mut r = Self::init_genrand(19_650_218);
        let mt = &mut r.mt;
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = 624.max(key.len());
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        k = 623;
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
            k -= 1;
        }
        mt[0] = 0x8000_0000;
        r
    }

    fn genrand_u32(&mut self) -> u32 {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX_A: u32 = 0x9908_b0df;
        if self.index >= 624 {
            for kk in 0..624 {
                let y = (self.mt[kk] & UPPER) | (self.mt[(kk + 1) % 624] & LOWER);
                let mag = if y & 1 == 1 { MATRIX_A } else { 0 };
                self.mt[kk] = self.mt[(kk + 397) % 624] ^ (y >> 1) ^ mag;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `_randbelow_with_getrandbits(n)` for `1 ≤ n < 2^32`.
    fn randbelow(&mut self, n: u32) -> u32 {
        let k = 32 - n.leading_zeros();
        loop {
            let r = self.genrand_u32() >> (32 - k);
            if r < n {
                return r;
            }
        }
    }
}

/// The first `n` raw MT19937 outputs of CPython `random.Random(seed)` (for vector checks).
pub fn cpython_mt19937_first_u32(seed: u32, n: usize) -> Vec<u32> {
    let mut r = CPythonRandom::new(u64::from(seed));
    (0..n).map(|_| r.genrand_u32()).collect()
}

/// Upstream's scramble over `n` bundle entries with `seed`: the indices kept, in their new order —
/// `rng = random.Random(seed); rng.shuffle(items); items[:rng.randint(max(1, n // 2), n)]`. A list
/// of fewer than two entries is returned unchanged.
pub fn scramble_order(n: usize, seed: u32) -> Vec<usize> {
    let mut items: Vec<usize> = (0..n).collect();
    if n < 2 {
        return items;
    }
    let mut rng = CPythonRandom::new(u64::from(seed));
    for i in (1..n).rev() {
        let j = rng.randbelow((i + 1) as u32) as usize;
        items.swap(i, j);
    }
    let lo = (n / 2).max(1);
    let keep = lo + rng.randbelow((n - lo + 1) as u32) as usize;
    items.truncate(keep);
    items
}
