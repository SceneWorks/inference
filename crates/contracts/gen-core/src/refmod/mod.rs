//! **MiniMax-H3 RefMods** (SW-F281 / SW-6056): reusable, stored H3 video-VAE reference latents.
//!
//! A RefMod is the *normalized* H3 video-VAE latent of one or more reference images, stored once and
//! fed to the H3 DiT as latent-only reference condition rows on every later render. It is the
//! native port of the `Luisacaotica/ComfyUI-MiniMaxH3Mod` pack (revision `d0aea342`); the pack's
//! Python is the oracle for every rule here, and where this port deliberately differs the item is
//! named as a *port decision* rather than parity.
//!
//! This module is tensor-free like the rest of gen-core and owns four things:
//!
//! * [`RefModLatentTensor`] — the latent the request carries through
//!   [`Conditioning::RefModLatent`](crate::Conditioning::RefModLatent). Host `f32` data, shape
//!   `[24, T, H, W]` (upstream's batch dimension dropped), with the dtype it was stored in.
//! * [`artifact`] — the upstream-compatible `.safetensors` format: one tensor `latent`
//!   `[1, 24, T, H, W]` plus a `refmod_meta` JSON string in the header, the legacy sidecar `.json`,
//!   the `full`/`pooled` mode aliases, unknown-key preservation and a namespaced SceneWorks
//!   provenance block, with validation that turns every untrusted-file defect into a typed,
//!   actionable [`RefModError`].
//! * [`math`] — the pure arithmetic upstream runs on a latent: the factor-8 blur that a fractional
//!   strength mixes toward, the token-budget fit (near-duplicate drop then even resample), the
//!   extraction resize targets, pooling, the subject-mask blend and the model-free refinement
//!   (Adam on a trilinear reconstruction loss). It is checked against the upstream-derived vectors.
//! * [`recipe`] — the extraction recipe (SW-6057): every upstream extraction control as one serde
//!   type with stable camelCase field names, the typed concept list and the identity preset.
//! * [`media`] — extraction inputs: ordered stills / decoded videos / decoded GIFs, subject masks,
//!   and upstream's folder expansion as a pure helper over a directory listing.
//! * [`plan`] — the pure extraction plan: resolved and excluded inputs, every per-source
//!   frame/crop/resize decision, the latent geometry and token estimate. Extractors execute it.
//! * [`compose`], [`curve`], [`preset`] (SW-6059) — composing a stack of RefMods (strength,
//!   copies, signed A/B axes, master retention, deterministic scrambling, reference-frame and
//!   denoising-step curves), the pure resolver every consumer prices and renders from, curve
//!   previews, portable graph presets and prompt hints.
//! * [`extract`] — the `RefModExtractor` provider contract (a VAE-only encode, no DiT and no text
//!   encoder), the request type, and the backend-neutral pipeline both H3 engines share (masking,
//!   pooling, refinement, stacking, the token budget, metadata).
//! * [`resident`] (SW-6061) — [`ResidentEncoder`], the encoder a loaded extractor keeps resident
//!   across `extract` calls and releases when it is dropped.
//!
//! # Why the contract lives in gen-core rather than gen-core-h3
//!
//! The extractor is a registry provider kind, and the registry lives here; its output *is* the
//! artifact and its metadata. Keeping the artifact beside the provider contract keeps one owner for
//! the format (gen-core-h3 re-exports this module as `gen_core_h3::refmod`). Image resizing — which
//! needs the `image` crate gen-core deliberately does not depend on — stays in gen-core-h3.

pub mod artifact;
pub mod compose;
pub mod curve;
pub mod encoder_facts;
pub mod extract;
pub mod math;
pub mod media;
pub mod plan;
pub mod preset;
pub mod recipe;
pub mod resident;

pub use artifact::{
    RefModArtifact, RefModExtractionRecord, RefModKind, RefModMeta, RefModProvenance,
    RefModVaeIdentity, CONCEPT_TYPES, REFMOD_FORMAT_VERSION, REFMOD_MAX_FILE_BYTES,
    REFMOD_MAX_HEADER_BYTES, REFMOD_META_KEY, REFMOD_TENSOR_NAME, SCENEWORKS_PROVENANCE_KEY,
};
pub use compose::{
    apply_block_mix, cpython_mt19937_first_u32, prompt_hint, resolve_composition, retention_preset,
    scramble_order, RefModAxis, RefModAxisMembership, RefModAxisSide, RefModBlockMix,
    RefModComposeError, RefModComposition, RefModEntryOptions, RefModResolution, RefModStackEntry,
    ResolvedRefModBlock, REFMOD_AXIS_DEAD_ZONE, REFMOD_MAX_AXES, REFMOD_MAX_COPIES,
    REFMOD_MAX_ENTRIES_PER_REQUEST, REFMOD_MAX_EXPANDED_TOKENS, REFMOD_MAX_SCRAMBLE_SEED,
    RETENTION_PRESETS,
};
pub use curve::{
    ease, preview_frame_curve, preview_step_curve, step_curve_mix, RefModCurveDirection,
    RefModCurveEnvelope, RefModCurvePoint, RefModCurveShape, RefModFrameCurve, LEGACY_CURVE_NAMES,
    REFMOD_MAX_CURVE_POINTS,
};
pub use encoder_facts::{component_shards, encoder_weight_facts, encoder_weight_facts_matching};
pub use extract::{
    assemble_encode_artifact, planned_clips, planned_work, run_extraction, RefModAssembler,
    RefModClipProgress, RefModExtractRequest, RefModExtractor, RefModExtractorDescriptor,
    RefModRawLatent, REFMOD_PROGRESS_MAX_STEPS,
};
pub use math::{
    apply_strength, aspect_grid, blur_latent, dedup_frame_indices, ensure_min_size,
    fit_token_budget_indices, fit_token_budget_indices_repeated, fit_token_budget_indices_with,
    linspace_f32, linspace_indices, mask_latent, mask_to_latent_grid, pool_latent, refine_latent,
    refine_latent_observed, resize_target_short_edge, snap_causal_4k1, snap_clip_17k5, token_count,
    BLUR_FACTOR, DEDUP_THRESHOLD,
};
pub use media::{
    folder_image_size, folder_video_frame_indices, plan_folder, RefModFolderEntry,
    RefModFolderItem, RefModFolderListing, RefModFolderOptions, RefModFolderSkip,
    RefModFolderSkipReason, RefModGifFrames, RefModMask, RefModMaskInput, RefModMaskLayout,
    RefModMedia, RefModMediaKind, RefModSource, RefModSourceInfo, REFMOD_FOLDER_IMAGE_EXTENSIONS,
    REFMOD_FOLDER_VIDEO_EXTENSIONS, REFMOD_MAX_REQUEST_PIXELS, REFMOD_MAX_SOURCES,
    REFMOD_MAX_SOURCE_EDGE, REFMOD_MAX_SOURCE_PIXELS, REFMOD_MAX_VIDEO_FRAMES,
};
pub use plan::{
    center_crop_box, plan_extraction, RefModClipSpan, RefModCropBox, RefModEncoderGeometry,
    RefModExclusion, RefModFit, RefModPlan, RefModPlanInput, RefModPlannedSource,
    REFMOD_MIN_SOURCE_EDGE,
};
pub use preset::{
    export_graph_preset_json, export_graph_preset_png, import_graph_preset,
    import_graph_preset_json, import_legacy_curve_name, RefModPresetError, GRAPH_PRESET_MAX_BYTES,
    GRAPH_PRESET_PNG_KEY,
};
pub use recipe::{
    auto_tags, RefModCanvas, RefModConcept, RefModCrop, RefModFrameSnap, RefModMode, RefModRecipe,
    IDENTITY_PRESET_MAX_TOKENS, IDENTITY_PRESET_SHORT_EDGE, REFMOD_CANVAS_RANGE,
    REFMOD_DEFAULT_DEDUP_THRESHOLD, REFMOD_DEFAULT_REFINE_LR, REFMOD_LATENT_FRAMES_RANGE,
    REFMOD_MAX_REFINE_LR, REFMOD_MAX_REFINE_STEPS, REFMOD_MAX_TAG_CHARS, REFMOD_MAX_USER_TAGS,
    REFMOD_MULTIPLIER_RANGE, REFMOD_POOL_RANGE, REFMOD_SHORT_EDGE_RANGE, REFMOD_SHORT_EDGE_STEP,
};
pub use resident::ResidentEncoder;

use std::sync::Arc;

/// H3 video-VAE latent channels; upstream refuses any other channel count (`nodes:1430-1433`).
pub const REFMOD_LATENT_CHANNELS: usize = 24;
/// Pixels per latent cell on each spatial axis (the H3 video VAE's 16x compression).
pub const REFMOD_PIXELS_PER_LATENT: u32 = 16;
/// The DiT's spatial patch: one token is a `2 x 2` latent block, so `H` and `W` must be even.
pub const REFMOD_SPATIAL_PATCH: usize = 2;
/// Port decision: the most tokens one RefMod may inject. Upstream has no apply-time cap; its
/// extraction budget widget tops out at 65 536 (`nodes:1234`), which is adopted here as the bound an
/// untrusted file is validated against so a hostile header cannot ask for an unbounded sequence.
pub const REFMOD_MAX_TOKENS: usize = 65_536;
/// The most RefMod blocks one H3 request can pack **after copies expand** — implied by
/// [`compose::REFMOD_MAX_ENTRIES_PER_REQUEST`] rows x [`compose::REFMOD_MAX_COPIES`] copies, which
/// [`compose::resolve_composition`] enforces (so the resolver never exceeds it). It bounds a block
/// list built directly, without the resolver (`Ref2VaReferences::with_refmods`). Admission prices
/// the actual expanded tokens; this only keeps the packed sequence finite.
pub const REFMOD_MAX_BLOCKS_PER_REQUEST: usize =
    compose::REFMOD_MAX_ENTRIES_PER_REQUEST * compose::REFMOD_MAX_COPIES as usize;

/// The dtype a RefMod latent was **stored** in. The latent is always carried as `f32`; this records
/// where it came from so a re-write can preserve it and a report can name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefModSourceDtype {
    /// IEEE half — what every upstream writer produces.
    F16,
    /// bfloat16 — accepted on read (upstream's loader does not check dtype).
    Bf16,
    /// f32 — accepted on read.
    F32,
}

impl RefModSourceDtype {
    /// The safetensors dtype tag.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }

    /// Bytes per stored element.
    pub fn size_bytes(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Typed, actionable RefMod failures. Every variant names what was wrong **and** what to do; the
/// file-format variants are what an untrusted artifact produces at validation, before any render.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RefModError {
    /// The file could not be read.
    #[error("refmod: cannot read {path}: {message}")]
    Io { path: String, message: String },
    /// The file exceeds [`REFMOD_MAX_FILE_BYTES`].
    #[error(
        "refmod: the file is {bytes} bytes, above the {max}-byte bound for a RefMod — a RefMod is \
         a single small latent; this is not a RefMod (or is corrupt)"
    )]
    FileTooLarge { bytes: u64, max: u64 },
    /// The safetensors header length exceeds [`REFMOD_MAX_HEADER_BYTES`].
    #[error(
        "refmod: the safetensors header declares {bytes} bytes, above the {max}-byte bound — the \
         file is corrupt or not a RefMod"
    )]
    HeaderTooLarge { bytes: u64, max: u64 },
    /// The container is not a readable safetensors file.
    #[error("refmod: not a valid safetensors file: {0}")]
    Container(String),
    /// No tensor named `latent`.
    #[error(
        "refmod: no `latent` tensor (found {found:?}). A RefMod stores its latent under the single \
         key `latent`{hint}"
    )]
    MissingTensor { found: Vec<String>, hint: String },
    /// Tensors other than `latent` are present.
    #[error(
        "refmod: unexpected tensors {extra:?} beside `latent` — a RefMod carries exactly one \
         tensor; re-export it with only the latent"
    )]
    UnexpectedTensors { extra: Vec<String> },
    /// The latent's dtype is not F16 / BF16 / F32.
    #[error(
        "refmod: the latent is stored as {dtype}; only F16, BF16 and F32 are accepted — re-export \
         it as F16"
    )]
    UnsupportedDtype { dtype: String },
    /// The latent is not `[1, 24, T, H, W]`.
    #[error(
        "refmod: the latent has shape {shape:?}; a MiniMax-H3 RefMod is [1, 24, T, H, W] (batch 1, \
         24 H3 video-VAE channels)"
    )]
    BadShape { shape: Vec<usize> },
    /// A spatial axis is odd or an axis is zero.
    #[error(
        "refmod: latent {axis} is {value}; every axis must be positive and H/W must be even, because \
         the H3 DiT patches the latent 2x2 — re-extract the RefMod"
    )]
    BadAxis { axis: &'static str, value: usize },
    /// The latent's byte payload does not match its declared shape.
    #[error("refmod: the latent payload is {bytes} bytes but its shape needs {expected}")]
    PayloadSize { bytes: usize, expected: usize },
    /// A latent value is NaN or infinite.
    #[error(
        "refmod: latent value {index} is {value} — a RefMod must be finite; the file is corrupt"
    )]
    NonFinite { index: usize, value: f32 },
    /// More tokens than [`REFMOD_MAX_TOKENS`].
    #[error(
        "refmod: the latent injects {tokens} tokens, above the {max}-token bound — re-extract with \
         a lower max-token budget or short edge"
    )]
    TooManyTokens { tokens: usize, max: usize },
    /// Neither the header nor a sidecar carried parseable `refmod_meta`.
    #[error(
        "refmod: no RefMod metadata — the header has no parseable `refmod_meta` JSON{detail} and no \
         legacy sidecar `.json` was usable; this is not a RefMod"
    )]
    MissingMetadata { detail: String },
    /// The header has no metadata and the legacy sidecar `.json` is above
    /// [`REFMOD_MAX_HEADER_BYTES`], so it was not read.
    #[error(
        "refmod: no RefMod metadata in the header, and the legacy sidecar {path} is too large \
         (sidecar too large ({bytes} bytes > {max})) — a sidecar holds one small JSON object; move \
         the metadata into the safetensors header or trim the sidecar"
    )]
    SidecarTooLarge { path: String, bytes: u64, max: u64 },
    /// A metadata field has the wrong JSON type.
    #[error("refmod: metadata field `{field}` is {got}, expected {expected}")]
    MetadataField {
        field: &'static str,
        expected: &'static str,
        got: String,
    },
    /// The metadata's `kind` is not image / video (e.g. a RefLoRA `bundle`).
    #[error(
        "refmod: metadata kind is {kind:?}; only \"image\" and \"video\" RefMods are supported{hint}"
    )]
    UnsupportedKind { kind: String, hint: String },
    /// Metadata geometry disagrees with the tensor.
    #[error(
        "refmod: metadata {field} = {meta} but the latent tensor has {tensor} — the metadata and \
         the latent disagree; the file was edited or is corrupt"
    )]
    GeometryMismatch {
        field: &'static str,
        meta: usize,
        tensor: usize,
    },
    /// An extraction recipe value is out of range or unsupported.
    #[error("refmod recipe: {0}")]
    Recipe(String),
    /// A source or the whole request carries more pixel-frames than an extraction admits.
    #[error(
        "refmod: {scope} is {pixels} pixel-frames (frames x width x height), above the {max} bound \
         — use fewer or shorter videos, decode them at a smaller size, or lower shortEdge / \
         latentFrames"
    )]
    PixelBudget {
        /// What was measured (a named source, decoded or encoded; or the request).
        scope: String,
        /// Pixel-frames measured.
        pixels: u64,
        /// The bound.
        max: u64,
    },
    /// A conditioning strength is out of range.
    #[error(
        "refmod: strength {0} is outside 0..=1 — 1 applies the RefMod fully, 0 removes it, and a \
         value between blends it toward a blurred copy"
    )]
    Strength(f32),
}

impl From<RefModError> for crate::Error {
    fn from(e: RefModError) -> Self {
        match e {
            RefModError::Recipe(_) | RefModError::PixelBudget { .. } => {
                crate::Error::Unsupported(e.to_string())
            }
            other => crate::Error::Msg(other.to_string()),
        }
    }
}

/// Whether a latent occupies one image slot or a run of video frames — upstream's `kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefModLatentKind {
    /// `T == 1`: one constant rotary time slot, like an encoded image reference.
    Image,
    /// `T > 1`: frames on the temporal rotary grid, like an encoded video reference.
    Video,
}

/// A validated RefMod latent, as a request carries it: normalized H3 video-VAE latent values,
/// shape `[24, T, H, W]`, row-major `(c, t, h, w)`.
///
/// The only constructor validates every structural rule (24 channels, positive axes, even H/W,
/// finite values, the token bound), so a value of this type can be packed without re-checking.
/// The data is shared (`Arc`) because requests are cloned and a RefMod is up to a few MB.
#[derive(Clone, PartialEq)]
pub struct RefModLatentTensor {
    shape: [usize; 4],
    data: Arc<[f32]>,
    source_dtype: RefModSourceDtype,
}

impl std::fmt::Debug for RefModLatentTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefModLatentTensor")
            .field("shape", &self.shape)
            .field("source_dtype", &self.source_dtype)
            .field("tokens", &self.token_count())
            .finish_non_exhaustive()
    }
}

impl RefModLatentTensor {
    /// Validate and wrap a `[24, T, H, W]` latent.
    pub fn new(
        shape: [usize; 4],
        data: Vec<f32>,
        source_dtype: RefModSourceDtype,
    ) -> Result<Self, RefModError> {
        validate_latent_shape(&[1, shape[0], shape[1], shape[2], shape[3]])?;
        let expected = shape.iter().product::<usize>();
        if data.len() != expected {
            return Err(RefModError::PayloadSize {
                bytes: data.len() * 4,
                expected: expected * 4,
            });
        }
        if let Some((index, &value)) = data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(RefModError::NonFinite { index, value });
        }
        Ok(Self {
            shape,
            data: data.into(),
            source_dtype,
        })
    }

    /// `[C, T, H, W]`.
    pub fn shape(&self) -> [usize; 4] {
        self.shape
    }

    /// Latent channels — always [`REFMOD_LATENT_CHANNELS`].
    pub fn channels(&self) -> usize {
        self.shape[0]
    }

    /// Latent frames `T`.
    pub fn frames(&self) -> usize {
        self.shape[1]
    }

    /// Latent height `H` (pixels / 16).
    pub fn height(&self) -> usize {
        self.shape[2]
    }

    /// Latent width `W` (pixels / 16).
    pub fn width(&self) -> usize {
        self.shape[3]
    }

    /// The values, row-major `(c, t, h, w)`.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// The dtype the latent was stored in.
    pub fn source_dtype(&self) -> RefModSourceDtype {
        self.source_dtype
    }

    /// Whether `other` is a clone of this latent (the same shared storage) — lets a consumer do
    /// per-latent host work once for every copy of a RefMod.
    pub fn shares_storage(&self, other: &Self) -> bool {
        self.shape == other.shape && Arc::ptr_eq(&self.data, &other.data)
    }

    /// Tokens this latent injects into the packed sequence: `T · (H/2) · (W/2)` (upstream
    /// `H3RefMod.token_count`).
    pub fn token_count(&self) -> usize {
        token_count(self.frames(), self.height(), self.width())
    }

    /// Image slot (`T == 1`) or video run (`T > 1`).
    pub fn kind(&self) -> RefModLatentKind {
        if self.frames() == 1 {
            RefModLatentKind::Image
        } else {
            RefModLatentKind::Video
        }
    }

    /// A new latent holding only frames `indices`, in that order (each index `< T`).
    pub fn select_frames(&self, indices: &[usize]) -> Result<Self, RefModError> {
        let out = select_frames_raw(&self.data, self.shape, indices)?;
        let [c, _, h, w] = self.shape;
        Self::new([c, indices.len(), h, w], out, self.source_dtype)
    }

    /// Concatenate latents along `T` (every part must share `C`, `H`, `W`). The result is
    /// validated like any latent, so it is subject to [`REFMOD_MAX_TOKENS`]; extraction stacks
    /// through an unchecked raw stack instead and validates only the budget-fitted result.
    pub fn concat_frames(parts: &[Self]) -> Result<Self, RefModError> {
        let (shape, out) = stack_frames_raw(parts.iter().map(|p| (p.shape, p.data())))?;
        Self::new(shape, out, parts[0].source_dtype)
    }

    /// The same latent rounded through the given storage dtype (what writing then reading it
    /// back yields).
    pub fn rounded_to(&self, dtype: RefModSourceDtype) -> Result<Self, RefModError> {
        let data: Vec<f32> = match dtype {
            RefModSourceDtype::F32 => self.data.to_vec(),
            RefModSourceDtype::F16 => self
                .data
                .iter()
                .map(|&v| crate::numeric::round_f16(v))
                .collect(),
            RefModSourceDtype::Bf16 => self
                .data
                .iter()
                .map(|&v| crate::numeric::round_bf16(v))
                .collect(),
        };
        Self::new(self.shape, data, dtype)
    }
}

/// Stack latents along `T` into a raw `[C, ΣT, H, W]` buffer **without** the per-artifact token
/// bound — the intermediate upstream's extractor builds before it fits the token budget (a stack of
/// 256 stills legitimately exceeds the bound until it is fitted). Every part must share `C x H x W`.
pub(crate) fn stack_frames_raw<'a>(
    parts: impl IntoIterator<Item = ([usize; 4], &'a [f32])>,
) -> Result<([usize; 4], Vec<f32>), RefModError> {
    let parts: Vec<([usize; 4], &[f32])> = parts.into_iter().collect();
    let Some(&([c, _, h, w], _)) = parts.first() else {
        return Err(RefModError::BadAxis {
            axis: "frame concatenation",
            value: 0,
        });
    };
    for &([pc, _, ph, pw], _) in &parts {
        if pc != c || ph != h || pw != w {
            return Err(RefModError::GeometryMismatch {
                field: "stacked source H x W",
                meta: h * w,
                tensor: ph * pw,
            });
        }
    }
    let t: usize = parts.iter().map(|(s, _)| s[1]).sum();
    let plane = h * w;
    let mut out = Vec::with_capacity(c * t * plane);
    for ci in 0..c {
        for &([_, pt, _, _], data) in &parts {
            let start = ci * pt * plane;
            out.extend_from_slice(&data[start..start + pt * plane]);
        }
    }
    Ok(([c, t, h, w], out))
}

/// Frames `indices` (in order, each `< T`) of a raw `[C, T, H, W]` buffer.
pub(crate) fn select_frames_raw(
    data: &[f32],
    shape: [usize; 4],
    indices: &[usize],
) -> Result<Vec<f32>, RefModError> {
    let [c, t, h, w] = shape;
    if indices.is_empty() || indices.iter().any(|&i| i >= t) {
        return Err(RefModError::BadAxis {
            axis: "frame selection",
            value: indices.len(),
        });
    }
    let plane = h * w;
    let mut out = Vec::with_capacity(c * indices.len() * plane);
    for ci in 0..c {
        for &ti in indices {
            let start = (ci * t + ti) * plane;
            out.extend_from_slice(&data[start..start + plane]);
        }
    }
    Ok(out)
}

/// The structural rules on a `[1, 24, T, H, W]` latent shape, shared by the artifact reader and
/// [`RefModLatentTensor::new`].
pub(crate) fn validate_latent_shape(shape: &[usize]) -> Result<(), RefModError> {
    if shape.len() != 5 || shape[0] != 1 || shape[1] != REFMOD_LATENT_CHANNELS {
        return Err(RefModError::BadShape {
            shape: shape.to_vec(),
        });
    }
    for (axis, value) in [("T", shape[2]), ("H", shape[3]), ("W", shape[4])] {
        if value == 0 {
            return Err(RefModError::BadAxis { axis, value });
        }
    }
    for (axis, value) in [("H", shape[3]), ("W", shape[4])] {
        if !value.is_multiple_of(REFMOD_SPATIAL_PATCH) {
            return Err(RefModError::BadAxis { axis, value });
        }
    }
    let tokens = shape[2]
        .checked_mul(shape[3] / 2)
        .and_then(|n| n.checked_mul(shape[4] / 2))
        .unwrap_or(usize::MAX);
    if tokens > REFMOD_MAX_TOKENS {
        return Err(RefModError::TooManyTokens {
            tokens,
            max: REFMOD_MAX_TOKENS,
        });
    }
    Ok(())
}

/// Validate a request-level RefMod strength: finite and within `0..=1`.
pub fn validate_strength(strength: f32) -> Result<(), RefModError> {
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(RefModError::Strength(strength));
    }
    Ok(())
}

#[cfg(test)]
mod plan_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod compose_tests;
