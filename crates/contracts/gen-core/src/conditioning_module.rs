//! Shared grid-aligned and geometry-free conditioning modules (`SW-7008` / `ENG-12` / `COMP-5` /
//! `COMP-3` / `DEC-13` / `AP3`).
//!
//! Generative conditioning inputs fall into two fundamentally different geometric classes across
//! multi-phase renders (such as `low_res_start`, `hires_fix`, or multi-stage video upsampling):
//!
//! - **[`ConditioningGeometryClass::GridAligned`]** — tensors tied to the active phase's spatial
//!   or spatio-temporal latent/token grid (ControlNet residuals, Wan-VACE video/mask hints,
//!   InstantID's IdentityNet keypoint map, target-grid-anchored keyframes such as MiniMax-H3
//!   `fl2va` or LTX replace-latent keyframes, channel-concatenated latents, and step-level spatial
//!   masks). When a phase transition changes [`PhaseGeometry`], every grid-aligned entry must
//!   either be deterministically rebuilt at the target geometry or **fail closed** with a typed
//!   [`ConditioningBoundaryError::UnsupportedRebuild`] (`DEC-13`).
//! - **[`ConditioningGeometryClass::GeometryFree`]** — embeddings or own-geometry reference tokens
//!   independent of the target latent grid (IP-Adapter CLIP/ViT embeddings, PuLID IDFormer
//!   embeddings, InstantID's ArcFace face-IP branch, and own-geometry reference-token
//!   concatenation such as Qwen-Image-Edit, FLUX.2/FLUX.3 multi-reference, or MiniMax-H3
//!   `ref2va`). Across phase boundaries, geometry-free entries carry forward untouched with zero
//!   re-encoding or rebuilding.
//!
//! Composite conditioning modules like **InstantID** carry *both* classes inside one
//! [`RefBundle`]: the ArcFace face IP tokens live in `geometry_free` (carried forward untouched),
//! while the 5-keypoint IdentityNet ControlNet hint lives in `grid_aligned` (rebuilt at the new
//! target geometry).
//!
//! This module is strictly **tensor-free** (`gen-core` invariant). Shared backend execution
//! primitives live once in `mlx-gen::conditioning` and once in `candle-gen::conditioning` and
//! inject into transformers through the shared [`BlockStackHooks`] seam (`COMP-3`).

use std::fmt;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::block_stack::{
    BlockHookContext, BlockPostResult, BlockPreResult, BlockStackHooks, ExtraKvPayload,
};
use crate::generator::ConditioningKind;
use crate::{Error, Result};

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Geometry classification & conditioning module taxonomy
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Whether a conditioning tensor depends on the active phase's target latent/token grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditioningGeometryClass {
    /// Tied to the active phase's latent/token spatial or spatio-temporal grid. Must be rebuilt
    /// (or refused with a typed error) when [`PhaseGeometry`] changes across a phase boundary.
    GridAligned,
    /// Independent of the target phase's latent/token grid. Carries forward untouched across
    /// phase geometry transitions with zero re-encoding or rebuilding.
    GeometryFree,
}

/// Geometry semantics of a reference-token concatenation entry (`COMP-5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceConcatMode {
    /// Reference tokens are encoded at their own resolution/frame grid and assigned disjoint RoPE
    /// coordinates (e.g., Qwen-Image-Edit, FLUX.2 / FLUX.3 multi-ref, Moss-Image, MiniMax-H3
    /// `ref2va`). Independent of target phase geometry → [`ConditioningGeometryClass::GeometryFree`].
    OwnGeometry,
    /// Reference/keyframe tokens are resized/aligned to the target phase grid or anchored onto
    /// target grid coordinates (e.g., MiniMax-H3 `fl2va` keyframes, LTX replace-latent keyframes,
    /// Wan I2V/TI2V first-frame anchors) → [`ConditioningGeometryClass::GridAligned`].
    TargetGridAnchor,
}

impl ReferenceConcatMode {
    /// Geometry class implied by this reference-concatenation mode.
    pub const fn geometry_class(self) -> ConditioningGeometryClass {
        match self {
            Self::OwnGeometry => ConditioningGeometryClass::GeometryFree,
            Self::TargetGridAnchor => ConditioningGeometryClass::GridAligned,
        }
    }
}

/// Shared conditioning module kinds declared per route (`COMP-5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditioningModuleKind {
    /// Spatial ControlNet / Fun-Controlnet-Union residual branch (`post_block`).
    ControlNet,
    /// Spatio-temporal VACE video + mask hint branch (`pre_block` / `post_block`).
    Vace,
    /// Decoupled cross-attention IP-Adapter image-prompt branch (`extra_kv`).
    IpAdapter,
    /// Decoupled cross-attention PuLID identity branch (`post_block` / `extra_kv`).
    Pulid,
    /// Composite InstantID module: geometry-free ArcFace face IP tokens (`extra_kv`) plus a
    /// grid-aligned 5-keypoint IdentityNet ControlNet branch (`post_block`).
    InstantId,
    /// Sequence-axis reference-token concatenation with RoPE offsets.
    ReferenceConcat { mode: ReferenceConcatMode },
    /// Channel-axis latent concatenation (e.g., depth/inpaint/I2V channel concat).
    ChannelConcat,
    /// Step-level spatial/temporal mask blending.
    MaskBlend,
}

impl ConditioningModuleKind {
    /// Primary geometry class for this conditioning module.
    ///
    /// For composite [`Self::InstantId`], returns [`ConditioningGeometryClass::GridAligned`]
    /// because the composite as a whole requires rebuilding its grid-aligned IdentityNet branch on
    /// geometry changes (while its face-IP component carries forward as geometry-free; see
    /// [`Self::component_classes`]).
    pub const fn geometry_class(self) -> ConditioningGeometryClass {
        match self {
            Self::ControlNet
            | Self::Vace
            | Self::InstantId
            | Self::ChannelConcat
            | Self::MaskBlend => ConditioningGeometryClass::GridAligned,
            Self::IpAdapter | Self::Pulid => ConditioningGeometryClass::GeometryFree,
            Self::ReferenceConcat { mode } => mode.geometry_class(),
        }
    }

    /// Whether this module kind decomposes into both a geometry-free branch and a grid-aligned
    /// branch inside a [`RefBundle`].
    pub const fn is_composite(self) -> bool {
        matches!(self, Self::InstantId)
    }

    /// Constituent geometry classes carried by this module kind.
    pub const fn component_classes(self) -> &'static [ConditioningGeometryClass] {
        match self {
            Self::InstantId => &[
                ConditioningGeometryClass::GeometryFree,
                ConditioningGeometryClass::GridAligned,
            ],
            Self::ControlNet | Self::Vace | Self::ChannelConcat | Self::MaskBlend => {
                &[ConditioningGeometryClass::GridAligned]
            }
            Self::IpAdapter | Self::Pulid => &[ConditioningGeometryClass::GeometryFree],
            Self::ReferenceConcat {
                mode: ReferenceConcatMode::OwnGeometry,
            } => &[ConditioningGeometryClass::GeometryFree],
            Self::ReferenceConcat {
                mode: ReferenceConcatMode::TargetGridAnchor,
            } => &[ConditioningGeometryClass::GridAligned],
        }
    }

    /// Stable machine-readable name for error messages and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ControlNet => "controlnet",
            Self::Vace => "vace",
            Self::IpAdapter => "ip_adapter",
            Self::Pulid => "pulid",
            Self::InstantId => "instantid",
            Self::ReferenceConcat {
                mode: ReferenceConcatMode::OwnGeometry,
            } => "reference_concat_own_geometry",
            Self::ReferenceConcat {
                mode: ReferenceConcatMode::TargetGridAnchor,
            } => "reference_concat_target_grid_anchor",
            Self::ChannelConcat => "channel_concat",
            Self::MaskBlend => "mask_blend",
        }
    }
}

impl fmt::Display for ConditioningModuleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Default geometry classification for a request-level [`ConditioningKind`].
///
/// Route declarations refine `Reference`/`MultiReference`/`ReferenceRgba` depending on whether
/// the route consumes them via own-geometry token concat or IP-Adapter (`GeometryFree`) vs
/// grid-aligned img2img/channel-concat (`GridAligned`).
pub const fn classify_conditioning_kind(kind: ConditioningKind) -> ConditioningGeometryClass {
    match kind {
        ConditioningKind::Control
        | ConditioningKind::Depth
        | ConditioningKind::Mask
        | ConditioningKind::Keyframe
        | ConditioningKind::VideoClip
        | ConditioningKind::ControlClip
        | ConditioningKind::AudioEdit
        | ConditioningKind::AudioEditRegions
        | ConditioningKind::VideoSync
        // A guide clip (SW-6060) anchors frames at fixed positions of the generated timeline.
        | ConditioningKind::GuideClip => ConditioningGeometryClass::GridAligned,
        ConditioningKind::Reference
        | ConditioningKind::ReferenceRgba
        | ConditioningKind::ReferenceAudio
        | ConditioningKind::ReferenceVideo
        | ConditioningKind::VoiceEmbedding
        | ConditioningKind::MultiReference
        | ConditioningKind::ReduxRefs
        | ConditioningKind::ConversationHistory
        // A stored RefMod latent (SW-6056) keeps the geometry it was extracted at and is
        // concatenated after the native references, like a ref2va reference.
        | ConditioningKind::RefModLatent => ConditioningGeometryClass::GeometryFree,
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Phase geometry & boundary transition contracts
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Active denoise phase geometry used to validate and rebuild grid-aligned conditioning inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PhaseGeometry {
    /// Target pixel width of this phase.
    pub width: u32,
    /// Target pixel height of this phase.
    pub height: u32,
    /// Target frame count (`1` for still images).
    pub frames: u32,
    /// Spatial VAE downsample factor (e.g. `8` for SDXL/FLUX/Qwen/Wan, `16` for H3, `32` for LTX).
    pub latent_stride: u32,
    /// Temporal VAE downsample factor (`1` for images, `4`/`8` for causal video VAEs).
    pub temporal_stride: u32,
    /// Spatial patchify factor (`1` for UNet / unpatched latents, `2` for 2×2 packed DiTs).
    pub patch_size: u32,
}

impl PhaseGeometry {
    /// Construct a still-image phase geometry (`frames = 1`, `temporal_stride = 1`).
    pub const fn image(width: u32, height: u32, latent_stride: u32, patch_size: u32) -> Self {
        Self {
            width,
            height,
            frames: 1,
            latent_stride,
            temporal_stride: 1,
            patch_size,
        }
    }

    /// Construct a video phase geometry.
    pub const fn video(
        width: u32,
        height: u32,
        frames: u32,
        latent_stride: u32,
        temporal_stride: u32,
        patch_size: u32,
    ) -> Self {
        Self {
            width,
            height,
            frames,
            latent_stride,
            temporal_stride,
            patch_size,
        }
    }

    /// Validate that all dimensions and strides are strictly positive and divisible where required.
    pub fn validate(&self) -> std::result::Result<(), ConditioningBoundaryError> {
        if self.width == 0
            || self.height == 0
            || self.frames == 0
            || self.latent_stride == 0
            || self.temporal_stride == 0
            || self.patch_size == 0
        {
            return Err(ConditioningBoundaryError::InvalidGeometry {
                reason: format!(
                    "phase geometry dimensions and strides must be non-zero, got {self:?}"
                ),
            });
        }
        let spatial_quantum = self.latent_stride.saturating_mul(self.patch_size);
        if !self.width.is_multiple_of(spatial_quantum)
            || !self.height.is_multiple_of(spatial_quantum)
        {
            return Err(ConditioningBoundaryError::InvalidGeometry {
                reason: format!(
                    "phase dimensions {}x{} must be multiples of latent_stride*patch_size ({spatial_quantum})",
                    self.width, self.height
                ),
            });
        }
        Ok(())
    }

    /// Latent spatial width (`width / latent_stride`).
    pub const fn latent_width(&self) -> u32 {
        match self.width.checked_div(self.latent_stride) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Latent spatial height (`height / latent_stride`).
    pub const fn latent_height(&self) -> u32 {
        match self.height.checked_div(self.latent_stride) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Causal video latent frame count (`1 + (frames - 1) / temporal_stride` when `frames > 1` and
    /// `temporal_stride > 1`, else `frames`).
    pub const fn latent_frames(&self) -> u32 {
        if self.frames == 0 || self.temporal_stride == 0 {
            0
        } else if self.temporal_stride == 1 {
            self.frames
        } else {
            1 + (self.frames - 1) / self.temporal_stride
        }
    }

    /// Patchified token grid `(t_tokens, h_tokens, w_tokens)`.
    pub const fn token_grid(&self) -> (u32, u32, u32) {
        if self.patch_size == 0 {
            return (0, 0, 0);
        }
        (
            self.latent_frames(),
            self.latent_height() / self.patch_size,
            self.latent_width() / self.patch_size,
        )
    }

    /// Total patchified target tokens (`t_tokens * h_tokens * w_tokens`).
    pub const fn token_count(&self) -> usize {
        let (t, h, w) = self.token_grid();
        (t as usize) * (h as usize) * (w as usize)
    }

    /// Whether two geometries produce the exact same latent and token grid.
    pub const fn same_grid(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.frames == other.frames
            && self.latent_stride == other.latent_stride
            && self.temporal_stride == other.temporal_stride
            && self.patch_size == other.patch_size
    }
}

/// Whether a grid-aligned conditioning entry can be rebuilt across a phase geometry transition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryRebuildSupport {
    /// Entry supports deterministic rebuilding at a new [`PhaseGeometry`].
    Supported,
    /// Entry cannot be rebuilt across a geometry change; transitions refuse fail-closed (`DEC-13`).
    Unsupported { reason: String },
}

impl BoundaryRebuildSupport {
    pub fn unsupported(reason: impl Into<String>) -> Self {
        Self::Unsupported {
            reason: reason.into(),
        }
    }

    pub const fn is_supported(&self) -> bool {
        matches!(self, Self::Supported)
    }
}

/// Typed boundary refusal / validation errors (`DEC-13`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditioningBoundaryError {
    /// A grid-aligned conditioning entry declared [`BoundaryRebuildSupport::Unsupported`] and
    /// refused a geometry change rather than silently dropping or passing mismatched tensors.
    UnsupportedRebuild {
        entry_id: String,
        module_kind: ConditioningModuleKind,
        from: PhaseGeometry,
        to: PhaseGeometry,
        reason: String,
    },
    /// A grid-aligned entry in [`RefBundle`] did not match the declared `from` phase geometry.
    SourceGeometryMismatch {
        entry_id: String,
        module_kind: ConditioningModuleKind,
        expected: PhaseGeometry,
        actual: PhaseGeometry,
    },
    /// Either source or target [`PhaseGeometry`] violated structural invariants.
    InvalidGeometry { reason: String },
}

impl fmt::Display for ConditioningBoundaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedRebuild {
                entry_id,
                module_kind,
                from,
                to,
                reason,
            } => write!(
                f,
                "conditioning boundary transition refused for grid-aligned entry '{entry_id}' \
                 ({module_kind}) from {}x{}x{} to {}x{}x{}: {reason}",
                from.width, from.height, from.frames, to.width, to.height, to.frames
            ),
            Self::SourceGeometryMismatch {
                entry_id,
                module_kind,
                expected,
                actual,
            } => write!(
                f,
                "conditioning entry '{entry_id}' ({module_kind}) has geometry {}x{}x{}, \
                 expected source phase geometry {}x{}x{}",
                actual.width,
                actual.height,
                actual.frames,
                expected.width,
                expected.height,
                expected.frames
            ),
            Self::InvalidGeometry { reason } => {
                write!(f, "invalid conditioning phase geometry: {reason}")
            }
        }
    }
}

impl std::error::Error for ConditioningBoundaryError {}

impl From<ConditioningBoundaryError> for Error {
    fn from(err: ConditioningBoundaryError) -> Self {
        match err {
            ConditioningBoundaryError::UnsupportedRebuild { .. } => {
                Error::Unsupported(err.to_string())
            }
            ConditioningBoundaryError::SourceGeometryMismatch { .. }
            | ConditioningBoundaryError::InvalidGeometry { .. } => Error::Msg(err.to_string()),
        }
    }
}

/// Error returned when executing a boundary transition with a fallible backend rebuilder.
#[derive(Debug)]
pub enum ConditioningTransitionError<E> {
    /// Boundary transition refused or invalid before running any rebuild (`DEC-13`).
    Boundary(ConditioningBoundaryError),
    /// A supported grid-aligned entry failed during backend rebuild execution.
    RebuildFailed { entry_id: String, error: E },
}

impl<E: fmt::Display> fmt::Display for ConditioningTransitionError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Boundary(err) => err.fmt(f),
            Self::RebuildFailed { entry_id, error } => {
                write!(
                    f,
                    "failed to rebuild grid-aligned conditioning entry '{entry_id}': {error}"
                )
            }
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ConditioningTransitionError<E> {}

impl From<ConditioningTransitionError<Error>> for Error {
    fn from(err: ConditioningTransitionError<Error>) -> Self {
        match err {
            ConditioningTransitionError::Boundary(b) => b.into(),
            ConditioningTransitionError::RebuildFailed { error, .. } => error,
        }
    }
}

/// Planned action for one conditioning entry at a phase boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryAction {
    /// Keep the entry untouched (geometry-free entry, or same-geometry transition).
    CarryForward,
    /// Rebuild this grid-aligned entry for `target` phase geometry.
    RebuildAtGeometry { target: PhaseGeometry },
}

/// Per-entry decision inside a [`BoundaryTransitionPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryEntryDecision {
    pub entry_id: String,
    pub module_kind: ConditioningModuleKind,
    pub geometry_class: ConditioningGeometryClass,
    pub action: BoundaryAction,
}

/// Complete, validated boundary transition plan across all entries in a [`RefBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryTransitionPlan {
    pub from: PhaseGeometry,
    pub to: PhaseGeometry,
    pub grid_aligned_decisions: Vec<BoundaryEntryDecision>,
    pub geometry_free_decisions: Vec<BoundaryEntryDecision>,
}

impl BoundaryTransitionPlan {
    /// Number of grid-aligned entries requiring rebuild at `to`.
    pub fn rebuilds_required(&self) -> usize {
        self.grid_aligned_decisions
            .iter()
            .filter(|d| matches!(d.action, BoundaryAction::RebuildAtGeometry { .. }))
            .count()
    }

    /// Number of entries carried forward untouched across the boundary.
    pub fn carried_forward_count(&self) -> usize {
        self.grid_aligned_decisions
            .iter()
            .chain(self.geometry_free_decisions.iter())
            .filter(|d| matches!(d.action, BoundaryAction::CarryForward))
            .count()
    }

    /// Whether this transition is a pure no-op (`rebuilds_required() == 0`).
    pub fn is_noop(&self) -> bool {
        self.rebuilds_required() == 0
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// RefBundle: typed separation of grid-aligned vs geometry-free conditioning (COMP-5)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// One grid-aligned conditioning entry stored inside a [`RefBundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridAlignedEntry<G> {
    pub id: String,
    pub module_kind: ConditioningModuleKind,
    pub geometry: PhaseGeometry,
    pub rebuild_support: BoundaryRebuildSupport,
    pub data: G,
}

impl<G> GridAlignedEntry<G> {
    pub fn new(
        id: impl Into<String>,
        module_kind: ConditioningModuleKind,
        geometry: PhaseGeometry,
        rebuild_support: BoundaryRebuildSupport,
        data: G,
    ) -> Self {
        Self {
            id: id.into(),
            module_kind,
            geometry,
            rebuild_support,
            data,
        }
    }

    pub fn map_data<G2>(self, f: impl FnOnce(G) -> G2) -> GridAlignedEntry<G2> {
        GridAlignedEntry {
            id: self.id,
            module_kind: self.module_kind,
            geometry: self.geometry,
            rebuild_support: self.rebuild_support,
            data: f(self.data),
        }
    }
}

/// One geometry-free conditioning entry stored inside a [`RefBundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeometryFreeEntry<F> {
    pub id: String,
    pub module_kind: ConditioningModuleKind,
    pub data: F,
}

impl<F> GeometryFreeEntry<F> {
    pub fn new(id: impl Into<String>, module_kind: ConditioningModuleKind, data: F) -> Self {
        Self {
            id: id.into(),
            module_kind,
            data,
        }
    }

    pub fn map_data<F2>(self, f: impl FnOnce(F) -> F2) -> GeometryFreeEntry<F2> {
        GeometryFreeEntry {
            id: self.id,
            module_kind: self.module_kind,
            data: f(self.data),
        }
    }
}

/// Typed conditioning bundle separating grid-dependent (`G`) and geometry-free (`F`) data
/// (`COMP-5`, `SW-7008`).
///
/// - `grid_aligned` holds conditioning bound to a [`PhaseGeometry`] (ControlNet residuals/hints,
///   VACE video+mask latents, InstantID keypoint IdentityNet hints, target-grid-anchored keyframes,
///   channel-concat/mask inputs).
/// - `geometry_free` holds conditioning independent of target phase geometry (IP-Adapter CLIP/ViT
///   tokens, PuLID IDFormer embeddings, InstantID ArcFace face-IP tokens, own-geometry reference
///   tokens).
///
/// Phase transitions route through [`Self::plan_boundary_transition`], [`Self::transition_to`], or
/// [`Self::into_transition_to`] so geometry-free data always carries forward untouched while
/// supported grid-aligned entries rebuild cleanly and unsupported grid-aligned entries refuse with
/// a typed [`ConditioningBoundaryError::UnsupportedRebuild`] (`DEC-13`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefBundle<G, F> {
    grid_aligned: Vec<GridAlignedEntry<G>>,
    geometry_free: Vec<GeometryFreeEntry<F>>,
}

/// Metadata-only (unit payload) [`RefBundle`] for tensor-free route/phase planning.
pub type TypedConditioningBundle = RefBundle<(), ()>;

impl<G, F> Default for RefBundle<G, F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<G, F> RefBundle<G, F> {
    pub fn new() -> Self {
        Self {
            grid_aligned: Vec::new(),
            geometry_free: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.grid_aligned.is_empty() && self.geometry_free.is_empty()
    }

    pub fn has_grid_aligned(&self) -> bool {
        !self.grid_aligned.is_empty()
    }

    pub fn has_geometry_free(&self) -> bool {
        !self.geometry_free.is_empty()
    }

    pub fn grid_aligned(&self) -> &[GridAlignedEntry<G>] {
        &self.grid_aligned
    }

    pub fn geometry_free(&self) -> &[GeometryFreeEntry<F>] {
        &self.geometry_free
    }

    pub fn grid_aligned_mut(&mut self) -> &mut [GridAlignedEntry<G>] {
        &mut self.grid_aligned
    }

    pub fn geometry_free_mut(&mut self) -> &mut [GeometryFreeEntry<F>] {
        &mut self.geometry_free
    }

    /// Push a grid-aligned conditioning entry (e.g. ControlNet, VACE, InstantID IdentityNet,
    /// target-grid-anchored keyframe).
    pub fn push_grid_aligned(&mut self, entry: GridAlignedEntry<G>) -> &mut Self {
        self.grid_aligned.push(entry);
        self
    }

    /// Push a geometry-free conditioning entry (e.g. IP-Adapter, PuLID, InstantID face IP,
    /// own-geometry reference concat).
    pub fn push_geometry_free(&mut self, entry: GeometryFreeEntry<F>) -> &mut Self {
        self.geometry_free.push(entry);
        self
    }

    /// Convenience builder for composite InstantID conditioning: adds the geometry-free face IP
    /// branch (`GeometryFree`) alongside the grid-aligned 5-keypoint IdentityNet ControlNet branch
    /// (`GridAligned`).
    pub fn push_instantid_composite(
        &mut self,
        face_ip_id: impl Into<String>,
        face_ip_data: F,
        keypoint_id: impl Into<String>,
        keypoint_geometry: PhaseGeometry,
        keypoint_rebuild_support: BoundaryRebuildSupport,
        keypoint_data: G,
    ) -> &mut Self {
        self.push_geometry_free(GeometryFreeEntry::new(
            face_ip_id,
            ConditioningModuleKind::IpAdapter,
            face_ip_data,
        ));
        self.push_grid_aligned(GridAlignedEntry::new(
            keypoint_id,
            ConditioningModuleKind::InstantId,
            keypoint_geometry,
            keypoint_rebuild_support,
            keypoint_data,
        ));
        self
    }

    /// Strip payloads into a tensor-free [`TypedConditioningBundle`] for boundary/route planning.
    pub fn to_metadata_bundle(&self) -> TypedConditioningBundle {
        TypedConditioningBundle {
            grid_aligned: self
                .grid_aligned
                .iter()
                .map(|e| {
                    GridAlignedEntry::new(
                        e.id.clone(),
                        e.module_kind,
                        e.geometry,
                        e.rebuild_support.clone(),
                        (),
                    )
                })
                .collect(),
            geometry_free: self
                .geometry_free
                .iter()
                .map(|e| GeometryFreeEntry::new(e.id.clone(), e.module_kind, ()))
                .collect(),
        }
    }

    /// Validate and plan a phase boundary transition from `from` to `to` (`DEC-13`, `AP3`).
    ///
    /// - Validates both `from` and `to` geometries and checks every grid-aligned entry's recorded
    ///   geometry matches `from`.
    /// - When `from.same_grid(&to)`: every entry carries forward as a zero-overhead no-op (`AP3`).
    /// - When geometry changes:
    ///   - Every `geometry_free` entry carries forward untouched.
    ///   - Every `grid_aligned` entry with [`BoundaryRebuildSupport::Supported`] schedules
    ///     [`BoundaryAction::RebuildAtGeometry`].
    ///   - Any `grid_aligned` entry with [`BoundaryRebuildSupport::Unsupported`] fails closed with
    ///     [`ConditioningBoundaryError::UnsupportedRebuild`] (`DEC-13`).
    pub fn plan_boundary_transition(
        &self,
        from: PhaseGeometry,
        to: PhaseGeometry,
    ) -> std::result::Result<BoundaryTransitionPlan, ConditioningBoundaryError> {
        from.validate()?;
        to.validate()?;

        let same = from.same_grid(&to);
        let mut grid_aligned_decisions = Vec::with_capacity(self.grid_aligned.len());
        for entry in &self.grid_aligned {
            if !entry.geometry.same_grid(&from) {
                return Err(ConditioningBoundaryError::SourceGeometryMismatch {
                    entry_id: entry.id.clone(),
                    module_kind: entry.module_kind,
                    expected: from,
                    actual: entry.geometry,
                });
            }
            let action = if same {
                BoundaryAction::CarryForward
            } else {
                match &entry.rebuild_support {
                    BoundaryRebuildSupport::Supported => {
                        BoundaryAction::RebuildAtGeometry { target: to }
                    }
                    BoundaryRebuildSupport::Unsupported { reason } => {
                        return Err(ConditioningBoundaryError::UnsupportedRebuild {
                            entry_id: entry.id.clone(),
                            module_kind: entry.module_kind,
                            from,
                            to,
                            reason: reason.clone(),
                        });
                    }
                }
            };
            grid_aligned_decisions.push(BoundaryEntryDecision {
                entry_id: entry.id.clone(),
                module_kind: entry.module_kind,
                geometry_class: ConditioningGeometryClass::GridAligned,
                action,
            });
        }

        let geometry_free_decisions = self
            .geometry_free
            .iter()
            .map(|entry| BoundaryEntryDecision {
                entry_id: entry.id.clone(),
                module_kind: entry.module_kind,
                geometry_class: ConditioningGeometryClass::GeometryFree,
                action: BoundaryAction::CarryForward,
            })
            .collect();

        Ok(BoundaryTransitionPlan {
            from,
            to,
            grid_aligned_decisions,
            geometry_free_decisions,
        })
    }

    /// Consume `self` and execute a validated boundary transition from `from` to `to`, moving
    /// `geometry_free` entries untouched (zero clone, zero rebuild) and invoking `rebuild` only
    /// for `grid_aligned` entries when geometry actually changes.
    pub fn into_transition_to<E>(
        self,
        from: PhaseGeometry,
        to: PhaseGeometry,
        mut rebuild: impl FnMut(&GridAlignedEntry<G>, PhaseGeometry) -> std::result::Result<G, E>,
    ) -> std::result::Result<(Self, BoundaryTransitionPlan), ConditioningTransitionError<E>> {
        let plan = self
            .plan_boundary_transition(from, to)
            .map_err(ConditioningTransitionError::Boundary)?;
        if plan.is_noop() {
            return Ok((self, plan));
        }
        let mut rebuilt_grid = Vec::with_capacity(self.grid_aligned.len());
        for entry in self.grid_aligned {
            let new_data = rebuild(&entry, to).map_err(|error| {
                ConditioningTransitionError::RebuildFailed {
                    entry_id: entry.id.clone(),
                    error,
                }
            })?;
            rebuilt_grid.push(GridAlignedEntry {
                id: entry.id,
                module_kind: entry.module_kind,
                geometry: to,
                rebuild_support: entry.rebuild_support,
                data: new_data,
            });
        }
        Ok((
            Self {
                grid_aligned: rebuilt_grid,
                geometry_free: self.geometry_free,
            },
            plan,
        ))
    }

    /// Borrowed variant of [`Self::into_transition_to`] for cloneable payloads.
    pub fn transition_to<E>(
        &self,
        from: PhaseGeometry,
        to: PhaseGeometry,
        rebuild: impl FnMut(&GridAlignedEntry<G>, PhaseGeometry) -> std::result::Result<G, E>,
    ) -> std::result::Result<(Self, BoundaryTransitionPlan), ConditioningTransitionError<E>>
    where
        G: Clone,
        F: Clone,
    {
        self.clone().into_transition_to(from, to, rebuild)
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Route conditioning declarations (COMP-5, structural SW-7010 applicability)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Transformer / pipeline seam through which a conditioning module injects its signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditioningHookSeam {
    /// [`BlockStackHooks::pre_block`] state/hint preparation.
    PreBlock,
    /// [`BlockStackHooks::extra_kv`] decoupled cross-attention K/V injection.
    ExtraKv,
    /// [`BlockStackHooks::post_block`] additive residual / hint injection.
    PostBlock,
    /// Sequence-axis reference-token concatenation before the block stack.
    InputSequenceConcat,
    /// Channel-axis latent concatenation before patch embedding.
    InputChannelConcat,
    /// Per-step spatial/temporal mask blending in the sampler loop.
    StepMaskBlend,
}

/// Declarative specification of one shared conditioning module wired into a route (`COMP-5`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditioningModuleSpec {
    /// Canonical module identifier matching `RouteRecord.structure.conditioning.modules`.
    pub module_id: &'static str,
    /// Shared conditioning module kind.
    pub kind: ConditioningModuleKind,
    /// Injection seams used by this module.
    pub hook_seams: Vec<ConditioningHookSeam>,
    /// Whether grid-aligned inputs carried by this module support rebuilding at geometry changes.
    /// Ignored (always compatible) for purely [`ConditioningGeometryClass::GeometryFree`] modules.
    pub boundary_rebuild: BoundaryRebuildSupport,
    /// Whether this conditioning module has verified phase-boundary rebuild or carry-forward
    /// proof coverage qualifying it for `low_res_start` (`SW-7010` / `COMP-5` / `DEC-13`).
    /// Defaults to `false` (fail closed).
    #[serde(default)]
    pub proof_qualified: bool,
    /// Request-level [`ConditioningKind`] variants handled by this module.
    #[serde(skip)]
    pub accepted_kinds: Vec<ConditioningKind>,
}

impl ConditioningModuleSpec {
    pub fn new(
        module_id: &'static str,
        kind: ConditioningModuleKind,
        hook_seams: Vec<ConditioningHookSeam>,
        boundary_rebuild: BoundaryRebuildSupport,
        accepted_kinds: Vec<ConditioningKind>,
    ) -> Self {
        Self {
            module_id,
            kind,
            hook_seams,
            boundary_rebuild,
            proof_qualified: false,
            accepted_kinds,
        }
    }

    /// Mark this conditioning module as having verified phase-boundary rebuild or carry-forward
    /// proof coverage (`SW-7010` / `COMP-5` / `DEC-13`).
    pub const fn with_proof_qualified(mut self) -> Self {
        self.proof_qualified = true;
        self
    }

    /// Geometry class of this module.
    pub const fn geometry_class(&self) -> ConditioningGeometryClass {
        self.kind.geometry_class()
    }

    /// Whether this module permits a phase geometry transition (e.g. `low_res_start`).
    pub fn supports_geometry_transition(&self) -> bool {
        match self.kind.geometry_class() {
            ConditioningGeometryClass::GeometryFree => true,
            ConditioningGeometryClass::GridAligned => self.boundary_rebuild.is_supported(),
        }
    }

    /// Whether this module is both structurally able to cross a phase geometry transition and
    /// backed by verified boundary proof coverage (`SW-7010` / `COMP-5` / `DEC-13`).
    pub fn is_geometry_transition_qualified(&self) -> bool {
        self.supports_geometry_transition() && self.proof_qualified
    }

    /// Standard ControlNet declaration (`GridAligned`, `PostBlock`, rebuildable or unsupported).
    pub fn controlnet(module_id: &'static str, boundary_rebuild: BoundaryRebuildSupport) -> Self {
        Self::new(
            module_id,
            ConditioningModuleKind::ControlNet,
            vec![ConditioningHookSeam::PostBlock],
            boundary_rebuild,
            vec![ConditioningKind::Control],
        )
    }

    /// Standard VACE declaration (`GridAligned`, `PreBlock` + `PostBlock`).
    pub fn vace(module_id: &'static str, boundary_rebuild: BoundaryRebuildSupport) -> Self {
        Self::new(
            module_id,
            ConditioningModuleKind::Vace,
            vec![
                ConditioningHookSeam::PreBlock,
                ConditioningHookSeam::PostBlock,
            ],
            boundary_rebuild,
            vec![ConditioningKind::ControlClip, ConditioningKind::Reference],
        )
    }

    /// Standard IP-Adapter declaration (`GeometryFree`, `ExtraKv`).
    pub fn ip_adapter(module_id: &'static str) -> Self {
        Self::new(
            module_id,
            ConditioningModuleKind::IpAdapter,
            vec![ConditioningHookSeam::ExtraKv],
            BoundaryRebuildSupport::Supported,
            vec![ConditioningKind::Reference],
        )
    }

    /// Standard PuLID declaration (`GeometryFree`, `ExtraKv` + `PostBlock`).
    pub fn pulid(module_id: &'static str) -> Self {
        Self::new(
            module_id,
            ConditioningModuleKind::Pulid,
            vec![
                ConditioningHookSeam::ExtraKv,
                ConditioningHookSeam::PostBlock,
            ],
            BoundaryRebuildSupport::Supported,
            vec![ConditioningKind::Reference],
        )
    }

    /// Standard composite InstantID declaration (`GeometryFree` face IP + `GridAligned` keypoint
    /// IdentityNet ControlNet).
    pub fn instantid(module_id: &'static str, keypoint_rebuild: BoundaryRebuildSupport) -> Self {
        Self::new(
            module_id,
            ConditioningModuleKind::InstantId,
            vec![
                ConditioningHookSeam::ExtraKv,
                ConditioningHookSeam::PostBlock,
            ],
            keypoint_rebuild,
            vec![ConditioningKind::Reference, ConditioningKind::Control],
        )
    }

    /// Standard reference-token concatenation declaration.
    pub fn reference_concat(
        module_id: &'static str,
        mode: ReferenceConcatMode,
        boundary_rebuild: BoundaryRebuildSupport,
        accepted_kinds: Vec<ConditioningKind>,
    ) -> Self {
        Self::new(
            module_id,
            ConditioningModuleKind::ReferenceConcat { mode },
            vec![ConditioningHookSeam::InputSequenceConcat],
            boundary_rebuild,
            accepted_kinds,
        )
    }
}

/// Complete conditioning module declaration for a route (`COMP-5`).
///
/// Allows downstream feature planners (such as `SW-7010` structural `low_res_start` applicability)
/// to determine whether a route's edit/reference/control conditioning can cross phase geometry
/// boundaries directly from module metadata without hardcoded model-ID tables.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteConditioningDeclaration {
    pub route_id: &'static str,
    pub modules: Vec<ConditioningModuleSpec>,
}

impl RouteConditioningDeclaration {
    pub fn new(route_id: &'static str, modules: Vec<ConditioningModuleSpec>) -> Self {
        Self { route_id, modules }
    }

    pub fn has_grid_aligned_modules(&self) -> bool {
        self.modules
            .iter()
            .any(|m| m.geometry_class() == ConditioningGeometryClass::GridAligned)
    }

    pub fn has_geometry_free_modules(&self) -> bool {
        self.modules.iter().any(|m| {
            m.geometry_class() == ConditioningGeometryClass::GeometryFree || m.kind.is_composite()
        })
    }

    /// Materialize a metadata-only [`TypedConditioningBundle`] at `geometry` so callers can run
    /// [`RefBundle::plan_boundary_transition`] directly against the route declaration.
    pub fn to_metadata_bundle(&self, geometry: PhaseGeometry) -> TypedConditioningBundle {
        let mut bundle = TypedConditioningBundle::new();
        for module in &self.modules {
            if module.kind.is_composite() {
                bundle.push_instantid_composite(
                    format!("{}.face_ip", module.module_id),
                    (),
                    format!("{}.identitynet", module.module_id),
                    geometry,
                    module.boundary_rebuild.clone(),
                    (),
                );
            } else {
                match module.geometry_class() {
                    ConditioningGeometryClass::GridAligned => {
                        bundle.push_grid_aligned(GridAlignedEntry::new(
                            module.module_id,
                            module.kind,
                            geometry,
                            module.boundary_rebuild.clone(),
                            (),
                        ));
                    }
                    ConditioningGeometryClass::GeometryFree => {
                        bundle.push_geometry_free(GeometryFreeEntry::new(
                            module.module_id,
                            module.kind,
                            (),
                        ));
                    }
                }
            }
        }
        bundle
    }

    /// Whether every declared conditioning module on this route is qualified to cross a
    /// `low_res_start` phase geometry boundary (non-empty, every module either `GeometryFree` or
    /// `GridAligned` with `BoundaryRebuildSupport::Supported`, AND `proof_qualified == true`).
    pub fn is_low_res_start_qualified(&self) -> bool {
        !self.modules.is_empty()
            && self
                .modules
                .iter()
                .all(ConditioningModuleSpec::is_geometry_transition_qualified)
    }

    /// Plan a phase geometry transition across all declared conditioning modules on this route.
    pub fn plan_geometry_transition(
        &self,
        from: PhaseGeometry,
        to: PhaseGeometry,
    ) -> std::result::Result<BoundaryTransitionPlan, ConditioningBoundaryError> {
        self.to_metadata_bundle(from)
            .plan_boundary_transition(from, to)
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Shared BlockStack conditioning hook adapters (COMP-3, tensor-free)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Block-index mapping for ControlNet / Fun-Controlnet-Union residual injection (`post_block`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlResidualSchedule {
    /// Diffusers interval broadcast: `interval = ceil(num_blocks / num_residuals)`, block `i`
    /// reads residual `(i / interval).min(num_residuals - 1)` (FLUX.1 Shakker, Qwen-Image).
    Interval {
        num_blocks: usize,
        num_residuals: usize,
    },
    /// Explicit sparse layer mapping: residual `n` injects after base block `layers[n]`
    /// (FLUX.2 Fun-Controlnet-Union, Z-Image ControlNet, Wan-VACE).
    MappedLayers(Vec<usize>),
    /// Dense 1:1 injection: residual `i` injects after block `i` for `i < count`.
    PerBlock { count: usize },
}

impl ControlResidualSchedule {
    /// Compute the diffusers interval `ceil(num_blocks / num_residuals)` (min 1).
    pub const fn interval(num_blocks: usize, num_residuals: usize) -> usize {
        if num_residuals == 0 {
            1
        } else {
            num_blocks.div_ceil(num_residuals)
        }
    }

    /// Minimum number of residuals required to cover every scheduled injection slot.
    pub fn required_residuals(&self) -> usize {
        match self {
            Self::Interval {
                num_blocks,
                num_residuals,
            } => {
                if *num_blocks == 0 || *num_residuals == 0 {
                    0
                } else {
                    *num_residuals
                }
            }
            Self::MappedLayers(layers) => layers.len(),
            Self::PerBlock { count } => *count,
        }
    }

    /// Resolve which residual slot (if any) injects after `block_idx`.
    pub fn residual_index(&self, block_idx: usize) -> Option<usize> {
        match self {
            Self::Interval {
                num_blocks,
                num_residuals,
            } => {
                if *num_residuals == 0 || block_idx >= *num_blocks {
                    return None;
                }
                let step = Self::interval(*num_blocks, *num_residuals);
                Some((block_idx / step).min(*num_residuals - 1))
            }
            Self::MappedLayers(layers) => layers.iter().position(|&layer| layer == block_idx),
            Self::PerBlock { count } => (block_idx < *count).then_some(block_idx),
        }
    }
}

/// Generic tensor-free `post_block` hook for ControlNet residual injection (`COMP-3`).
///
/// When `scale == 0.0` or the schedule requires zero residuals (e.g. [`Self::none`]),
/// [`BlockStackHooks::is_inert`] returns `true` so [`crate::block_stack::BlockStack`] takes its
/// `AP3` zero-overhead fast path. When active, any scheduled residual index missing from
/// `residuals` fails closed with a typed [`Error`] (`DEC-13`) instead of silently dropping tail
/// residuals.
pub struct ControlResidualHook<R, AddFn> {
    residuals: Vec<R>,
    schedule: ControlResidualSchedule,
    scale: f32,
    add_fn: AddFn,
}

impl<R, AddFn> ControlResidualHook<R, AddFn> {
    pub fn new<S>(
        residuals: Vec<R>,
        schedule: ControlResidualSchedule,
        scale: f32,
        add_fn: AddFn,
    ) -> Self
    where
        AddFn: FnMut(S, &R, f32, &BlockHookContext<'_>) -> Result<S>,
    {
        Self {
            residuals,
            schedule,
            scale,
            add_fn,
        }
    }

    /// Explicit inert hook with no scheduled residuals (`is_inert() == true`).
    pub fn none<S>(add_fn: AddFn) -> Self
    where
        AddFn: FnMut(S, &R, f32, &BlockHookContext<'_>) -> Result<S>,
    {
        Self {
            residuals: Vec::new(),
            schedule: ControlResidualSchedule::PerBlock { count: 0 },
            scale: 0.0,
            add_fn,
        }
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn schedule(&self) -> &ControlResidualSchedule {
        &self.schedule
    }

    pub fn residuals(&self) -> &[R] {
        &self.residuals
    }

    #[inline]
    pub fn is_inert(&self) -> bool {
        self.scale == 0.0 || self.schedule.required_residuals() == 0
    }
}

impl<S, R, AddFn> BlockStackHooks<S> for ControlResidualHook<R, AddFn>
where
    AddFn: FnMut(S, &R, f32, &BlockHookContext<'_>) -> Result<S>,
{
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        ControlResidualHook::is_inert(self)
    }

    fn post_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPostResult<S>> {
        if self.is_inert() {
            return Ok(BlockPostResult::Continue(state));
        }
        let Some(res_idx) = self.schedule.residual_index(ctx.local_index) else {
            return Ok(BlockPostResult::Continue(state));
        };
        let residual = self.residuals.get(res_idx).ok_or_else(|| {
            Error::Msg(format!(
                "ControlResidualHook: block {} requires residual index {res_idx}, \
                 but only {} residual(s) were provided",
                ctx.local_index,
                self.residuals.len()
            ))
        })?;
        let updated = (self.add_fn)(state, residual, self.scale, ctx)?;
        Ok(BlockPostResult::Continue(updated))
    }
}

/// Structural channel and reference-frame layout of a Wan-VACE control latent tensor (`SW-7008`).
///
/// Standard Wan-VACE packs `cat([video_latents(32), mask_latents(64)], C)` (`96` channels total),
/// where:
/// - channels `0..video_channels` (`32`) hold the VAE-encoded inactive/reactive video latents,
/// - channels `video_channels..video_channels + mask_channels` (`64 = vae_stride²`) hold the
///   `vae_stride × vae_stride` (`8 × 8`) pixel-unshuffled binary mask packed in
///   `[F, H, vae_stride, W, vae_stride] -> permute(2, 4, 0, 1, 3) -> [vae_stride², F, H, W]` order,
/// - frames `0..num_ref_frames` hold prepended reference image frames that must be resized
///   spatially without temporally mixing into the trailing video frames (`num_ref_frames..F`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VaceControlGridLayout {
    /// Number of leading reference frames prepended along the frame axis.
    pub num_ref_frames: usize,
    /// Leading video-latent channel count (`32` for Wan-VACE: 16 inactive + 16 reactive).
    pub video_channels: usize,
    /// Spatial pixel-unshuffle stride of the mask channels (`8` for Wan-VACE).
    pub vae_stride: usize,
    /// Trailing pixel-unshuffled mask channel count (`vae_stride * vae_stride`, `64` for Wan-VACE).
    pub mask_channels: usize,
}

impl Default for VaceControlGridLayout {
    fn default() -> Self {
        Self::wan_96ch(0)
    }
}

impl VaceControlGridLayout {
    /// Standard Wan-VACE 96-channel layout (`32` video latent + `64` 8×8 pixel-unshuffled mask)
    /// with `num_ref_frames` prepended reference frames.
    pub const fn wan_96ch(num_ref_frames: usize) -> Self {
        Self {
            num_ref_frames,
            video_channels: 32,
            vae_stride: 8,
            mask_channels: 64,
        }
    }

    /// Total channel count implied by this layout (`video_channels + mask_channels`).
    pub const fn total_channels(&self) -> usize {
        self.video_channels.saturating_add(self.mask_channels)
    }

    /// Validate that this layout is well-formed and matches `(channels, src_frames)`, returning
    /// the trailing video latent frame count `src_frames - num_ref_frames` (`>= 1`).
    pub fn validate_tensor(&self, channels: usize, src_frames: usize) -> Result<usize> {
        let Some(expected_mask_channels) = self.vae_stride.checked_mul(self.vae_stride) else {
            return Err(Error::Msg(format!(
                "VaceControlGridLayout: vae_stride {} overflows mask channel count",
                self.vae_stride
            )));
        };
        if self.video_channels == 0
            || self.vae_stride == 0
            || self.mask_channels != expected_mask_channels
        {
            return Err(Error::Msg(format!(
                "VaceControlGridLayout: invalid channel layout (video_channels={}, vae_stride={}, mask_channels={})",
                self.video_channels, self.vae_stride, self.mask_channels
            )));
        }
        let expected_total = self
            .video_channels
            .checked_add(self.mask_channels)
            .ok_or_else(|| {
                Error::Msg("VaceControlGridLayout: total channel count overflow".to_string())
            })?;
        if channels != expected_total {
            return Err(Error::Msg(format!(
                "rebuild_vace_control_grid: expected {expected_total} channels \
                 ({} video + {} mask at stride {}), got {channels}",
                self.video_channels, self.mask_channels, self.vae_stride
            )));
        }
        if src_frames <= self.num_ref_frames {
            return Err(Error::Msg(format!(
                "rebuild_vace_control_grid: source frames ({src_frames}) must exceed num_ref_frames ({}) by at least 1 video frame",
                self.num_ref_frames
            )));
        }
        Ok(src_frames - self.num_ref_frames)
    }
}

/// Generic tensor-free `pre_block` / `post_block` hook for VACE hint injection (`COMP-3`).
///
/// Holds one hint and per-layer scale per entry in `vace_layers`. Inert (`AP3` zero-overhead)
/// when `hints` is empty or every scale is `0.0` and `pre_active` is `false`.
pub struct VaceHintHook<H, PreFn, PostFn> {
    vace_layers: Vec<usize>,
    hints: Vec<H>,
    scales: Vec<f32>,
    pre_active: bool,
    pre_fn: PreFn,
    post_fn: PostFn,
}

impl<H, PreFn, PostFn> VaceHintHook<H, PreFn, PostFn> {
    pub fn new<S>(
        vace_layers: Vec<usize>,
        hints: Vec<H>,
        scales: Vec<f32>,
        pre_active: bool,
        pre_fn: PreFn,
        post_fn: PostFn,
    ) -> Result<Self>
    where
        PreFn: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
        PostFn: FnMut(S, &H, f32, &BlockHookContext<'_>) -> Result<S>,
    {
        if vace_layers.len() != hints.len() || scales.len() != hints.len() {
            return Err(Error::Msg(format!(
                "VaceHintHook length mismatch: vace_layers={}, hints={}, scales={}",
                vace_layers.len(),
                hints.len(),
                scales.len()
            )));
        }
        Ok(Self {
            vace_layers,
            hints,
            scales,
            pre_active,
            pre_fn,
            post_fn,
        })
    }

    pub fn hint_slot(&self, block_idx: usize) -> Option<usize> {
        self.vace_layers
            .iter()
            .position(|&layer| layer == block_idx)
    }

    pub fn vace_layers(&self) -> &[usize] {
        &self.vace_layers
    }

    #[inline]
    pub fn is_inert(&self) -> bool {
        !self.pre_active && (self.hints.is_empty() || self.scales.iter().all(|&s| s == 0.0))
    }
}

impl<S, H, PreFn, PostFn> BlockStackHooks<S> for VaceHintHook<H, PreFn, PostFn>
where
    PreFn: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
    PostFn: FnMut(S, &H, f32, &BlockHookContext<'_>) -> Result<S>,
{
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        VaceHintHook::is_inert(self)
    }

    fn pre_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPreResult<S>> {
        if !self.pre_active {
            return Ok(BlockPreResult::Continue(state));
        }
        Ok(BlockPreResult::Continue((self.pre_fn)(state, ctx)?))
    }

    fn post_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPostResult<S>> {
        if let Some(slot) = self.hint_slot(ctx.local_index) {
            let scale = self.scales[slot];
            if scale != 0.0 {
                let updated = (self.post_fn)(state, &self.hints[slot], scale, ctx)?;
                return Ok(BlockPostResult::Continue(updated));
            }
        }
        Ok(BlockPostResult::Continue(state))
    }
}

/// Block-index schedule for decoupled cross-attention `extra_kv` conditioning (IP-Adapter, PuLID,
/// InstantID).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtraKvSchedule {
    /// Inject at every block `0..count` (e.g., FLUX.1 XLabs IP-Adapter across 19 double blocks).
    AllBlocks { count: usize },
    /// Inject every `stride`-th block (`block_idx % stride == 0` for `block_idx < max_blocks`),
    /// offset by `slot_offset` (e.g., PuLID double blocks: stride 2, offset 0; single blocks:
    /// stride 4, offset `n_double_inject`).
    EveryN {
        stride: usize,
        max_blocks: usize,
        slot_offset: usize,
    },
    /// Inject at explicit block indices, mapping to `0..layers.len()`.
    Layers(Vec<usize>),
}

impl ExtraKvSchedule {
    /// Resolve the adapter/CA slot index for `block_idx`, or `None` if this block is unadapted.
    pub fn slot_index(&self, block_idx: usize) -> Option<usize> {
        match self {
            Self::AllBlocks { count } => (block_idx < *count).then_some(block_idx),
            Self::EveryN {
                stride,
                max_blocks,
                slot_offset,
            } => {
                if *stride == 0 || block_idx >= *max_blocks || !block_idx.is_multiple_of(*stride) {
                    return None;
                }
                Some(*slot_offset + block_idx / *stride)
            }
            Self::Layers(layers) => layers.iter().position(|&layer| layer == block_idx),
        }
    }

    /// Number of adapter slots covered by this schedule.
    pub fn num_slots(&self) -> usize {
        match self {
            Self::AllBlocks { count } => *count,
            Self::EveryN {
                stride, max_blocks, ..
            } => {
                if *stride == 0 {
                    0
                } else {
                    max_blocks.div_ceil(*stride)
                }
            }
            Self::Layers(layers) => layers.len(),
        }
    }
}

/// Generic tensor-free `extra_kv` hook for decoupled cross-attention conditioning (`COMP-3`).
///
/// Inert (`AP3` zero-overhead) when `scale == 0.0` or `schedule.num_slots() == 0`.
pub struct ExtraKvConditioningHook<Kv, ProviderFn> {
    schedule: ExtraKvSchedule,
    scale: f32,
    provider: ProviderFn,
    _marker: std::marker::PhantomData<Kv>,
}

impl<Kv, ProviderFn> ExtraKvConditioningHook<Kv, ProviderFn> {
    pub fn new<S>(schedule: ExtraKvSchedule, scale: f32, provider: ProviderFn) -> Self
    where
        ProviderFn: FnMut(usize, f32, &S, &BlockHookContext<'_>) -> Result<Option<Kv>>,
    {
        Self {
            schedule,
            scale,
            provider,
            _marker: std::marker::PhantomData,
        }
    }

    pub fn schedule(&self) -> &ExtraKvSchedule {
        &self.schedule
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    #[inline]
    pub fn is_inert(&self) -> bool {
        self.scale == 0.0 || self.schedule.num_slots() == 0
    }
}

impl<S, Kv, ProviderFn> BlockStackHooks<S> for ExtraKvConditioningHook<Kv, ProviderFn>
where
    ProviderFn: FnMut(usize, f32, &S, &BlockHookContext<'_>) -> Result<Option<Kv>>,
{
    type ExtraKv = Kv;

    #[inline]
    fn is_inert(&self) -> bool {
        ExtraKvConditioningHook::is_inert(self)
    }

    fn extra_kv(
        &mut self,
        state: &S,
        ctx: &BlockHookContext<'_>,
    ) -> Result<Option<ExtraKvPayload<Self::ExtraKv>>> {
        if self.is_inert() {
            return Ok(None);
        }
        let Some(slot) = self.schedule.slot_index(ctx.local_index) else {
            return Ok(None);
        };
        match (self.provider)(slot, self.scale, state, ctx)? {
            Some(payload) => Ok(Some(ExtraKvPayload::new(ctx.global_index, payload))),
            None => Ok(None),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Reference-token concatenation plan & RoPE offset metadata (COMP-5)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Placement of concatenated reference tokens relative to target tokens on the sequence axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceConcatPlacement {
    /// Reference tokens follow the target tokens: `[target, ref_0, ref_1, ...]`
    /// (FLUX.2, FLUX.3, Qwen-Image-Edit, LTX in-context clips).
    Suffix,
    /// Reference/keyframe tokens precede the target tokens: `[ref_0, ref_1, ..., target]`
    /// (MiniMax-H3 `fl2va` / `ref2va` leading condition rows).
    Prefix,
}

/// Metadata for one concatenated reference segment along the sequence axis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceSegment {
    pub id: String,
    pub mode: ReferenceConcatMode,
    /// Half-open token range within the concatenated sequence.
    pub token_range: Range<usize>,
    /// 4-axis RoPE coordinate offset `[t/id, y, x, extra]` assigned to this reference segment.
    pub rope_offset: [i64; 4],
    /// Boundary rebuild support (relevant when `mode == ReferenceConcatMode::TargetGridAnchor`).
    pub rebuild_support: BoundaryRebuildSupport,
}

impl ReferenceSegment {
    pub fn token_len(&self) -> usize {
        self.token_range.end.saturating_sub(self.token_range.start)
    }

    pub const fn geometry_class(&self) -> ConditioningGeometryClass {
        self.mode.geometry_class()
    }
}

/// Declarative token-range and RoPE-offset plan for sequence-axis reference concatenation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceConcatPlan {
    pub placement: ReferenceConcatPlacement,
    pub target_range: Range<usize>,
    pub references: Vec<ReferenceSegment>,
    pub total_tokens: usize,
}

impl ReferenceConcatPlan {
    /// Build a suffix concatenation plan `[target, ref_0, ref_1, ...]`.
    pub fn suffix(
        target_tokens: usize,
        specs: Vec<(
            String,
            ReferenceConcatMode,
            usize,
            [i64; 4],
            BoundaryRebuildSupport,
        )>,
    ) -> Self {
        let mut cursor = target_tokens;
        let mut references = Vec::with_capacity(specs.len());
        for (id, mode, len, rope_offset, rebuild_support) in specs {
            let start = cursor;
            cursor += len;
            references.push(ReferenceSegment {
                id,
                mode,
                token_range: start..cursor,
                rope_offset,
                rebuild_support,
            });
        }
        Self {
            placement: ReferenceConcatPlacement::Suffix,
            target_range: 0..target_tokens,
            references,
            total_tokens: cursor,
        }
    }

    /// Build a prefix concatenation plan `[ref_0, ref_1, ..., target]`.
    pub fn prefix(
        target_tokens: usize,
        specs: Vec<(
            String,
            ReferenceConcatMode,
            usize,
            [i64; 4],
            BoundaryRebuildSupport,
        )>,
    ) -> Self {
        let mut cursor = 0usize;
        let mut references = Vec::with_capacity(specs.len());
        for (id, mode, len, rope_offset, rebuild_support) in specs {
            let start = cursor;
            cursor += len;
            references.push(ReferenceSegment {
                id,
                mode,
                token_range: start..cursor,
                rope_offset,
                rebuild_support,
            });
        }
        let target_start = cursor;
        let total_tokens = target_start + target_tokens;
        Self {
            placement: ReferenceConcatPlacement::Prefix,
            target_range: target_start..total_tokens,
            references,
            total_tokens,
        }
    }

    pub fn target_len(&self) -> usize {
        self.target_range
            .end
            .saturating_sub(self.target_range.start)
    }

    pub fn total_reference_tokens(&self) -> usize {
        self.references
            .iter()
            .map(ReferenceSegment::token_len)
            .sum()
    }

    /// Convert this reference concatenation plan into a typed metadata [`RefBundle`] at `geometry`,
    /// placing `OwnGeometry` refs in `geometry_free` and `TargetGridAnchor` refs in `grid_aligned`.
    pub fn to_metadata_bundle(&self, geometry: PhaseGeometry) -> TypedConditioningBundle {
        let mut bundle = TypedConditioningBundle::new();
        for seg in &self.references {
            let kind = ConditioningModuleKind::ReferenceConcat { mode: seg.mode };
            match seg.mode {
                ReferenceConcatMode::OwnGeometry => {
                    bundle.push_geometry_free(GeometryFreeEntry::new(seg.id.clone(), kind, ()));
                }
                ReferenceConcatMode::TargetGridAnchor => {
                    bundle.push_grid_aligned(GridAlignedEntry::new(
                        seg.id.clone(),
                        kind,
                        geometry,
                        seg.rebuild_support.clone(),
                        (),
                    ));
                }
            }
        }
        bundle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_stack::{
        BlockGroupKind, BlockGroupLayout, BlockStack, BlockStackConfig, BlockStackLayout,
    };
    use crate::runtime::CancelFlag;

    #[test]
    fn all_six_conditioning_kinds_have_explicit_geometry_classification() {
        assert_eq!(
            ConditioningModuleKind::ControlNet.geometry_class(),
            ConditioningGeometryClass::GridAligned
        );
        assert_eq!(
            ConditioningModuleKind::Vace.geometry_class(),
            ConditioningGeometryClass::GridAligned
        );
        assert_eq!(
            ConditioningModuleKind::IpAdapter.geometry_class(),
            ConditioningGeometryClass::GeometryFree
        );
        assert_eq!(
            ConditioningModuleKind::Pulid.geometry_class(),
            ConditioningGeometryClass::GeometryFree
        );
        assert_eq!(
            ConditioningModuleKind::InstantId.geometry_class(),
            ConditioningGeometryClass::GridAligned
        );
        assert!(ConditioningModuleKind::InstantId.is_composite());
        assert_eq!(
            ConditioningModuleKind::InstantId.component_classes(),
            &[
                ConditioningGeometryClass::GeometryFree,
                ConditioningGeometryClass::GridAligned
            ]
        );
        assert_eq!(
            ConditioningModuleKind::ReferenceConcat {
                mode: ReferenceConcatMode::OwnGeometry
            }
            .geometry_class(),
            ConditioningGeometryClass::GeometryFree
        );
        assert_eq!(
            ConditioningModuleKind::ReferenceConcat {
                mode: ReferenceConcatMode::TargetGridAnchor
            }
            .geometry_class(),
            ConditioningGeometryClass::GridAligned
        );
        assert_eq!(
            ConditioningModuleKind::ChannelConcat.geometry_class(),
            ConditioningGeometryClass::GridAligned
        );
        assert_eq!(
            ConditioningModuleKind::MaskBlend.geometry_class(),
            ConditioningGeometryClass::GridAligned
        );
    }

    #[test]
    fn ref_bundle_carries_geometry_free_and_rebuilds_supported_grid_aligned_at_boundary() {
        let low = PhaseGeometry::image(512, 512, 8, 2);
        let full = PhaseGeometry::image(1024, 1024, 8, 2);
        assert_eq!(low.token_grid(), (1, 32, 32));
        assert_eq!(full.token_grid(), (1, 64, 64));

        let mut bundle: RefBundle<String, &'static str> = RefBundle::new();
        bundle.push_grid_aligned(GridAlignedEntry::new(
            "flux_controlnet",
            ConditioningModuleKind::ControlNet,
            low,
            BoundaryRebuildSupport::Supported,
            "control@512".to_string(),
        ));
        bundle.push_geometry_free(GeometryFreeEntry::new(
            "xlabs_ip_adapter",
            ConditioningModuleKind::IpAdapter,
            "clip_tokens_unchanged",
        ));
        bundle.push_geometry_free(GeometryFreeEntry::new(
            "pulid_idformer",
            ConditioningModuleKind::Pulid,
            "id_embedding_unchanged",
        ));
        bundle.push_geometry_free(GeometryFreeEntry::new(
            "flux2_ref_0",
            ConditioningModuleKind::ReferenceConcat {
                mode: ReferenceConcatMode::OwnGeometry,
            },
            "own_geo_ref_tokens",
        ));

        let mut rebuild_calls = Vec::new();
        let (rebuilt, plan) = bundle
            .into_transition_to::<Error>(low, full, |entry, target| {
                rebuild_calls.push((entry.id.clone(), target.width, target.height));
                Ok(format!("{}@{}x{}", entry.id, target.width, target.height))
            })
            .expect("supported transition must succeed");

        assert_eq!(plan.rebuilds_required(), 1);
        assert_eq!(plan.carried_forward_count(), 3);
        assert_eq!(
            rebuild_calls,
            vec![("flux_controlnet".to_string(), 1024, 1024)]
        );
        assert_eq!(rebuilt.grid_aligned()[0].geometry, full);
        assert_eq!(rebuilt.grid_aligned()[0].data, "flux_controlnet@1024x1024");
        assert_eq!(rebuilt.geometry_free().len(), 3);
        assert_eq!(rebuilt.geometry_free()[0].data, "clip_tokens_unchanged");
        assert_eq!(rebuilt.geometry_free()[1].data, "id_embedding_unchanged");
        assert_eq!(rebuilt.geometry_free()[2].data, "own_geo_ref_tokens");
    }

    #[test]
    fn same_geometry_transition_is_zero_rebuild_noop() {
        let geo = PhaseGeometry::image(1024, 1024, 8, 2);
        let mut bundle: RefBundle<u32, u32> = RefBundle::new();
        bundle.push_grid_aligned(GridAlignedEntry::new(
            "vace_hint",
            ConditioningModuleKind::Vace,
            geo,
            BoundaryRebuildSupport::unsupported("cannot resize external mask"),
            42,
        ));
        bundle.push_geometry_free(GeometryFreeEntry::new(
            "ip",
            ConditioningModuleKind::IpAdapter,
            7,
        ));

        let mut calls = 0usize;
        let (out, plan) = bundle
            .into_transition_to::<Error>(geo, geo, |_e, _t| {
                calls += 1;
                Ok(99)
            })
            .expect("same-geometry transition is always a no-op even for unsupported rebuilds");

        assert!(plan.is_noop());
        assert_eq!(calls, 0);
        assert_eq!(out.grid_aligned()[0].data, 42);
        assert_eq!(out.geometry_free()[0].data, 7);
    }

    #[test]
    fn unsupported_grid_aligned_rebuild_fails_closed_with_typed_reason_dec13() {
        let low = PhaseGeometry::video(480, 320, 17, 8, 4, 2);
        let full = PhaseGeometry::video(960, 640, 17, 8, 4, 2);
        let mut bundle: RefBundle<u32, u32> = RefBundle::new();
        bundle.push_grid_aligned(GridAlignedEntry::new(
            "wan_vace_mask",
            ConditioningModuleKind::Vace,
            low,
            BoundaryRebuildSupport::unsupported(
                "binary replace_person mask requires pixel-exact re-encode",
            ),
            1,
        ));
        bundle.push_geometry_free(GeometryFreeEntry::new(
            "ref_style",
            ConditioningModuleKind::IpAdapter,
            2,
        ));

        let mut calls = 0usize;
        let err = bundle
            .into_transition_to::<Error>(low, full, |_e, _t| {
                calls += 1;
                Ok(99)
            })
            .unwrap_err();
        assert_eq!(calls, 0, "must fail closed before running any rebuilder");
        match err {
            ConditioningTransitionError::Boundary(
                ConditioningBoundaryError::UnsupportedRebuild {
                    entry_id,
                    module_kind,
                    reason,
                    ..
                },
            ) => {
                assert_eq!(entry_id, "wan_vace_mask");
                assert_eq!(module_kind, ConditioningModuleKind::Vace);
                assert!(reason.contains("pixel-exact"));
            }
            other => panic!("expected typed UnsupportedRebuild, got {other:?}"),
        }
    }

    #[test]
    fn instantid_composite_bundle_rebuilds_keypoints_and_preserves_face_ip() {
        let low = PhaseGeometry::image(512, 512, 8, 1);
        let full = PhaseGeometry::image(1024, 1024, 8, 1);
        let mut bundle: RefBundle<(u32, u32), &'static str> = RefBundle::new();
        bundle.push_instantid_composite(
            "instantid.face_ip",
            "arcface_resampler_16x2048",
            "instantid.identitynet_kps",
            low,
            BoundaryRebuildSupport::Supported,
            (512, 512),
        );

        let (next, plan) = bundle
            .into_transition_to::<Error>(low, full, |_entry, target| {
                Ok((target.width, target.height))
            })
            .expect("InstantID composite transition succeeds");

        assert_eq!(plan.rebuilds_required(), 1);
        assert_eq!(plan.carried_forward_count(), 1);
        assert_eq!(next.geometry_free()[0].id, "instantid.face_ip");
        assert_eq!(next.geometry_free()[0].data, "arcface_resampler_16x2048");
        assert_eq!(next.grid_aligned()[0].id, "instantid.identitynet_kps");
        assert_eq!(next.grid_aligned()[0].data, (1024, 1024));
    }

    #[test]
    fn route_conditioning_declaration_drives_structural_boundary_planning() {
        let low = PhaseGeometry::image(512, 512, 8, 2);
        let full = PhaseGeometry::image(1024, 1024, 8, 2);

        let supported_route = RouteConditioningDeclaration::new(
            "flux1_dev_control_ip",
            vec![
                ConditioningModuleSpec::controlnet(
                    "flux_controlnet_union",
                    BoundaryRebuildSupport::Supported,
                ),
                ConditioningModuleSpec::ip_adapter("xlabs_ip_adapter"),
            ],
        );
        assert!(supported_route.has_grid_aligned_modules());
        assert!(supported_route.has_geometry_free_modules());
        let plan = supported_route.plan_geometry_transition(low, full).unwrap();
        assert_eq!(plan.rebuilds_required(), 1);
        assert_eq!(plan.carried_forward_count(), 1);

        let refused_route = RouteConditioningDeclaration::new(
            "locked_control_route",
            vec![ConditioningModuleSpec::controlnet(
                "locked_controlnet",
                BoundaryRebuildSupport::unsupported(
                    "fixed-grid controlnet lacks boundary rebuilder",
                ),
            )],
        );
        let err = refused_route
            .plan_geometry_transition(low, full)
            .unwrap_err();
        assert!(matches!(
            err,
            ConditioningBoundaryError::UnsupportedRebuild { .. }
        ));
        let core_err: Error = err.into();
        assert!(matches!(core_err, Error::Unsupported(_)));
    }

    #[test]
    fn reference_concat_plan_distinguishes_own_geometry_and_target_grid_anchors() {
        let low = PhaseGeometry::video(480, 320, 17, 16, 4, 1);
        let full = PhaseGeometry::video(960, 640, 17, 16, 4, 1);

        let plan = ReferenceConcatPlan::prefix(
            600,
            vec![
                (
                    "h3_fl2va_first".into(),
                    ReferenceConcatMode::TargetGridAnchor,
                    120,
                    [0, 0, 0, 0],
                    BoundaryRebuildSupport::Supported,
                ),
                (
                    "h3_ref2va_char".into(),
                    ReferenceConcatMode::OwnGeometry,
                    80,
                    [10, 0, 0, 0],
                    BoundaryRebuildSupport::Supported,
                ),
            ],
        );
        assert_eq!(plan.target_range, 200..800);
        assert_eq!(plan.total_tokens, 800);
        assert_eq!(plan.total_reference_tokens(), 200);

        let meta = plan.to_metadata_bundle(low);
        let transition = meta.plan_boundary_transition(low, full).unwrap();
        assert_eq!(transition.rebuilds_required(), 1);
        assert_eq!(transition.carried_forward_count(), 1);
        assert_eq!(
            transition.grid_aligned_decisions[0].entry_id,
            "h3_fl2va_first"
        );
        assert_eq!(
            transition.geometry_free_decisions[0].entry_id,
            "h3_ref2va_char"
        );
    }

    #[test]
    fn block_stack_conditioning_hooks_execute_and_preserve_ap3_inert_fast_path() {
        let layout = BlockStackLayout::single_group(
            "cond_hook_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 6),
        );
        let stack = BlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [1i32; 6];

        // 1. ControlResidualHook with Interval(6, 2) -> interval 3 -> blocks 0..3 get res[0], 3..6 get res[1]
        let mut ctrl = ControlResidualHook::new(
            vec![10i32, 100i32],
            ControlResidualSchedule::Interval {
                num_blocks: 6,
                num_residuals: 2,
            },
            0.5,
            |state: i32, res: &i32, scale: f32, _ctx| Ok(state + ((*res as f32) * scale) as i32),
        );
        assert!(!ctrl.is_inert());
        let (out, diag) = stack
            .run_resident(0, &blocks, &cfg, &cancel, 0i32, &mut ctrl, |b, s, _, _| {
                Ok(s + *b)
            })
            .unwrap();
        // 6 blocks * 1 + 3 * (10 * 0.5) + 3 * (100 * 0.5) = 6 + 15 + 150 = 171
        assert_eq!(out, 171);
        assert_eq!(diag.blocks_executed, 6);

        // Inert scale == 0.0 triggers AP3 zero-overhead fast path.
        let mut ctrl_inert = ControlResidualHook::new(
            vec![10i32, 100i32],
            ControlResidualSchedule::Interval {
                num_blocks: 6,
                num_residuals: 2,
            },
            0.0,
            |_s: i32, _r: &i32, _sc: f32, _ctx| panic!("inert hook must not execute"),
        );
        assert!(ctrl_inert.is_inert());
        let (out_inert, _) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                0i32,
                &mut ctrl_inert,
                |b, s, _, _| Ok(s + *b),
            )
            .unwrap();
        assert_eq!(out_inert, 6);

        // 2. VaceHintHook injects at layers [0, 3]
        let mut vace = VaceHintHook::new(
            vec![0, 3],
            vec![20i32, 40i32],
            vec![1.0, 0.5],
            false,
            |s: i32, _| Ok(s),
            |s: i32, h: &i32, sc: f32, _| Ok(s + ((*h as f32) * sc) as i32),
        )
        .unwrap();
        let (vace_out, _) = stack
            .run_resident(0, &blocks, &cfg, &cancel, 0i32, &mut vace, |b, s, _, _| {
                Ok(s + *b)
            })
            .unwrap();
        // 6 + 20*1.0 + 40*0.5 = 46
        assert_eq!(vace_out, 46);

        // 3. ExtraKvConditioningHook injects every 2nd block (0, 2, 4)
        let mut kv_hook = ExtraKvConditioningHook::new(
            ExtraKvSchedule::EveryN {
                stride: 2,
                max_blocks: 6,
                slot_offset: 0,
            },
            1.0,
            |slot, _scale, _state: &i32, _ctx| Ok(Some((slot + 1) as i32 * 10)),
        );
        let (kv_out, kv_diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                0i32,
                &mut kv_hook,
                |b, s, kv, _| Ok(s + *b + kv.map_or(0, |p| p.payload)),
            )
            .unwrap();
        // 6 + (10 + 20 + 30) = 66
        assert_eq!(kv_out, 66);
        assert_eq!(kv_diag.extra_kv_injections, 3);
    }

    #[test]
    fn control_residual_hook_fails_closed_on_truncated_residuals_and_distinguishes_none() {
        let layout = BlockStackLayout::single_group(
            "cond_ctrl_fail_closed",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 6),
        );
        let stack = BlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [1i32; 6];

        // Explicit `none()` is inert and never invokes add_fn.
        let mut inert = ControlResidualHook::<i32, _>::none(|_s: i32, _r: &i32, _sc, _ctx| {
            panic!("none hook must remain inert")
        });
        assert!(inert.is_inert());
        let (out, _) = stack
            .run_resident(0, &blocks, &cfg, &cancel, 0i32, &mut inert, |b, s, _, _| {
                Ok(s + *b)
            })
            .unwrap();
        assert_eq!(out, 6);

        // Truncated Interval schedule: expects 2 residuals, only 1 provided -> fails closed at block 3.
        let mut truncated_interval = ControlResidualHook::new(
            vec![10i32],
            ControlResidualSchedule::Interval {
                num_blocks: 6,
                num_residuals: 2,
            },
            1.0,
            |state: i32, res: &i32, _scale: f32, _ctx| Ok(state + *res),
        );
        assert!(!truncated_interval.is_inert());
        let err = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                0i32,
                &mut truncated_interval,
                |b, s, _, _| Ok(s + *b),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("requires residual index 1"),
            "unexpected error: {err}"
        );

        // Truncated MappedLayers schedule: layers [0, 2, 4] with only 2 residuals -> fails closed at block 4.
        let mut truncated_mapped = ControlResidualHook::new(
            vec![1i32, 2i32],
            ControlResidualSchedule::MappedLayers(vec![0, 2, 4]),
            1.0,
            |state: i32, res: &i32, _scale: f32, _ctx| Ok(state + *res),
        );
        let err = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                0i32,
                &mut truncated_mapped,
                |b, s, _, _| Ok(s + *b),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("requires residual index 2"),
            "unexpected error: {err}"
        );

        // Empty residuals with active non-empty schedule fails closed rather than silently dropping.
        let mut empty_active = ControlResidualHook::new(
            Vec::<i32>::new(),
            ControlResidualSchedule::PerBlock { count: 4 },
            1.0,
            |state: i32, res: &i32, _scale: f32, _ctx| Ok(state + *res),
        );
        assert!(!empty_active.is_inert());
        assert!(stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                0i32,
                &mut empty_active,
                |b, s, _, _| Ok(s + *b),
            )
            .is_err());
    }

    #[test]
    fn vace_control_grid_layout_validates_channels_and_ref_boundary() {
        let layout = VaceControlGridLayout::wan_96ch(2);
        assert_eq!(layout.total_channels(), 96);
        assert_eq!(layout.validate_tensor(96, 5).unwrap(), 3);
        assert!(layout.validate_tensor(96, 2).is_err());
        assert!(layout.validate_tensor(96, 1).is_err());
        assert!(layout.validate_tensor(32, 5).is_err());
        assert!(layout.validate_tensor(4, 5).is_err());
    }
}
