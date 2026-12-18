//! Row roles and reducer for Normalized Attention Guidance (NAG, arXiv 2505.21179).
//!
//! NAG replaces the attention output of the generated rows with a combination of two results for the
//! same query: one computed with the positive prompt and one with the negative prompt. A family
//! declares which packed rows belong to which prompt. The shared attention op
//! (`AttentionOp::attend` in `candle-layers` and `mlx-layers`) does everything else.
//!
//! # Adding NAG to a model
//!
//! 1. **Resolve.** Call `Capabilities::resolve_nag` before text encoding. `None` means run the
//!    ordinary path: no negative text, no layout. The op refuses an inactive config, because rows
//!    that are already packed cannot go through ordinary attention without mixing the prompts.
//! 2. **Pack.** Encode the negative prompt like the positive one
//!    ([`GenerationRequest::negative_conditioning_prompt`](crate::GenerationRequest::negative_conditioning_prompt)
//!    selects the text) and put both text branches in one q, k and v. References and the generated
//!    media appear once.
//! 3. **Align.** Give each text branch the text-to-media position offsets it would have alone.
//!    [`NagTextShift`] does this when the media origin depends on the padded caption length.
//!    [`NagTextShift::keep_positive`] is the form for negative rows appended to finished positive
//!    position tables.
//! 4. **Declare.** Describe the packed rows with a [`NagLayout`]. Build it in a pure function, so a
//!    unit test can check the spans without a model: the op checks row counts, but it cannot tell
//!    that rows were given the wrong role.
//! 5. **Attend.** Attach an [`AttnNag`] with `AttnInputs::with_nag`, then call
//!    `candle_gen::attention::attend_nag` or `mlx_gen::nag::attend`. Backend-generic blocks call
//!    `LayerBackend::sdpa_bhsd_nag` with the same value. The result has the packed query rows in
//!    their original order; gate and project it like any other attention output.
//! 6. **Advertise.** Set [`NagCapability`](crate::NagCapability) on the route, on both backends
//!    together, with a workspace for the memory reservation. A route whose `guidance` is a distilled
//!    embedding adds `with_embedded_guidance`. A route that advertises `supports_true_cfg` must read
//!    `true_cfg`. A route whose sampler or variant has its own default guidance (a few-step
//!    distilled sampler, a turbo variant) also declares a [`NagSelectedDefault`] built from the
//!    provider's own default resolution; never a model-id rule.
//!
//! Do **not** write a branch split, a second attention call, a mask that separates the branches, or
//! a reducer in a family crate, and do not read `NagConfig::phi` there. If a model does not fit a
//! layout, extend this module and the shared op.
//!
//! ```
//! use gen_core::nag::{NagLayout, NagSpan};
//!
//! // Joint self-attention over [positive text, reference image, generated image, negative text].
//! let joint = NagLayout::joint([
//!     NagSpan::positive(12),
//!     NagSpan::shared(64),
//!     NagSpan::target(64),
//!     NagSpan::negative(7),
//! ])?;
//! assert_eq!((joint.query_rows(), joint.target_rows()), (147, 64));
//!
//! // Generated rows reading cached text: k = [positive prefix, target, negative prefix].
//! let cached = NagLayout::cached_prefix(12, 64, 7)?;
//! // Cross-attention: k = [positive text, negative text].
//! let cross = NagLayout::cross(64, 12, 7)?;
//! assert_eq!((cached.key_rows(), cross.key_rows()), (83, 19));
//! # Ok::<(), gen_core::Error>(())
//! ```
//!
//! | Situation | Rule |
//! |---|---|
//! | Joint sequence | Put negative text last where possible. With the target just before it, both branches are contiguous and need no copy. |
//! | Dual-stream block | Carry `[positive, negative]` through the text stream's modulation, projection and MLP. Build the joint call as `[positive text, media, negative text]` after the per-stream projections and split the output back. Never concatenate the prompts on the batch axis. |
//! | Unequal text lengths | Use the true lengths; do not pad one prompt to match the other. Padding inside a branch goes in the packed mask. |
//! | Mask | One additive mask for the packed call: last axis `key_rows`, second-to-last axis `1` or `query_rows`. It describes padding only. Leave it out when there is none: any mask disables the fused kernels. |
//! | Batch | One layout describes every sample of a call. Samples with different text lengths use the packed mask or separate calls. For samples packed along the row axis, make one call per sample with its own layout. |
//! | Text RoPE | Identity rotations and text origins that restart per prompt need no shift. |
//! | Pad rows that rotate differently per branch | Pass them as separate [`NagRole::Positive`] and [`NagRole::Negative`] keys through [`NagLayout::new`]. |
//! | Cached prefix | Each prefix comes from its own text pass. Never run generated rows through that pass. |
//! | Cross-attention | Concatenate the projected text keys and values on the row axis. Compute q once. |
//! | Image branch beside the text (Wan I2V, IP-Adapter) | A separate attention call without NAG, added after the guided text term and before the output projection. |
//! | Text-only self-attention | Two ordinary calls or bounds, one per prompt. A layout needs generated rows. |
//! | Global conditioning (pooled text, AdaLN) | Positive prompt only. NAG guides attention, not modulation. |
//! | Structured sparse attention (VEDA) | Use the dense NAG call while NAG is active. `attend_sparse` takes no layout, so packed rows there would let the prompts see each other. |
//! | Own attention accounting | Take the size of the two calls from [`NagLayout::branch_shapes`]. |

use std::ops::Range;

use crate::{Error, NagConfig, Result};

/// Which guidance branch may use a row.
///
/// | Role | As a key, seen by | As a query, attends in | Output |
/// |---|---|---|---|
/// | `Positive` | positive branch | positive branch | positive result |
/// | `Negative` | negative branch | negative branch | negative result |
/// | `Shared` | both | positive branch | positive result |
/// | `Target` | both | both | guided |
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NagRole {
    /// Positive conditioning.
    Positive,
    /// Negative conditioning.
    Negative,
    /// Reference media, pads and registers: context of both branches, but not guided.
    Shared,
    /// Generated media: the guided rows.
    Target,
}

impl NagRole {
    const fn queries_in(self, branch: NagBranch) -> bool {
        match branch {
            NagBranch::Positive => !matches!(self, Self::Negative),
            NagBranch::Negative => matches!(self, Self::Target | Self::Negative),
        }
    }

    const fn keys_in(self, branch: NagBranch) -> bool {
        match branch {
            NagBranch::Positive => !matches!(self, Self::Negative),
            NagBranch::Negative => !matches!(self, Self::Positive),
        }
    }
}

/// A contiguous run of packed rows with one role.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NagSpan {
    /// Role of every row in the run.
    pub role: NagRole,
    /// Number of rows. A zero-row span is allowed and has no effect.
    pub rows: usize,
}

impl NagSpan {
    /// `rows` rows of positive conditioning.
    pub const fn positive(rows: usize) -> Self {
        Self {
            role: NagRole::Positive,
            rows,
        }
    }

    /// `rows` rows of negative conditioning.
    pub const fn negative(rows: usize) -> Self {
        Self {
            role: NagRole::Negative,
            rows,
        }
    }

    /// `rows` rows of unguided context that both branches see.
    pub const fn shared(rows: usize) -> Self {
        Self {
            role: NagRole::Shared,
            rows,
        }
    }

    /// `rows` guided rows.
    pub const fn target(rows: usize) -> Self {
        Self {
            role: NagRole::Target,
            rows,
        }
    }
}

/// One of the two attention calls behind a NAG result. For the layer ops only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NagBranch {
    /// Attention to the positive prompt and the rows both branches see.
    Positive,
    /// Attention to the negative prompt and the rows both branches see.
    Negative,
}

/// How one contiguous run of output rows is produced. For the layer ops only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NagOutput {
    /// The positive branch's result.
    Positive,
    /// Both branches' results combined by [`normalized_attention_guidance`].
    Guided,
    /// The negative branch's result.
    Negative,
}

/// Validated role map of one packed attention call.
///
/// Packed row order is free; the op restores it in the output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NagLayout {
    queries: Vec<NagSpan>,
    keys: Vec<NagSpan>,
}

impl NagLayout {
    /// General form, for calls whose query rows and key rows differ.
    ///
    /// Zero-row spans are dropped. Refuses a layout without a target query, or without both a
    /// positive and a negative key, and row totals that do not fit `i32`, the index type of MLX.
    pub fn new(queries: impl Into<Vec<NagSpan>>, keys: impl Into<Vec<NagSpan>>) -> Result<Self> {
        let queries = checked_spans("query", queries.into())?;
        let keys = checked_spans("key", keys.into())?;
        for (spans, role, missing) in [
            (&queries, NagRole::Target, "target query"),
            (&keys, NagRole::Positive, "positive key"),
            (&keys, NagRole::Negative, "negative key"),
        ] {
            if !spans.iter().any(|span| span.role == role) {
                return Err(Error::Msg(format!("NAG layout: no {missing} rows")));
            }
        }
        Ok(Self { queries, keys })
    }

    /// Joint self-attention: the same rows are queries and keys.
    pub fn joint(spans: impl Into<Vec<NagSpan>>) -> Result<Self> {
        let spans = spans.into();
        Self::new(spans.clone(), spans)
    }

    /// Add unguided context after the existing queries and keys. The appended queries keep the
    /// positive result, and the appended keys are visible to both branches. Existing packed row
    /// coordinates do not move.
    pub fn with_shared_suffix(&self, rows: usize) -> Result<Self> {
        if rows == 0 {
            return Ok(self.clone());
        }
        let mut queries = self.queries.clone();
        let mut keys = self.keys.clone();
        queries.push(NagSpan::shared(rows));
        keys.push(NagSpan::shared(rows));
        Self::new(queries, keys)
    }

    /// Cached text prefix: q = `[target]`, k = `[positive prefix, target, negative prefix]`.
    pub fn cached_prefix(positive: usize, target: usize, negative: usize) -> Result<Self> {
        Self::new(
            [NagSpan::target(target)],
            [
                NagSpan::positive(positive),
                NagSpan::target(target),
                NagSpan::negative(negative),
            ],
        )
    }

    /// Cross-attention: q = `[target]`, k = `[positive text, negative text]`.
    pub fn cross(target: usize, positive: usize, negative: usize) -> Result<Self> {
        Self::new(
            [NagSpan::target(target)],
            [NagSpan::positive(positive), NagSpan::negative(negative)],
        )
    }

    /// The query rows `start..start + len` of this call over the same keys, for an op that runs the
    /// query path in row blocks (each block is one call of the shared op). A window may hold no
    /// target row; the shared op then gives every row in it the positive result and runs no
    /// negative-branch attention. Refuses an empty window or one past the query rows.
    pub fn query_window(&self, start: usize, len: usize) -> Result<Self> {
        let total = self.query_rows();
        let end = start
            .checked_add(len)
            .filter(|&end| len > 0 && end <= total)
            .ok_or_else(|| {
                Error::Msg(format!(
                    "NAG layout: query window {start}..{start}+{len} is outside {total} rows"
                ))
            })?;
        let mut queries = Vec::new();
        let mut offset = 0usize;
        for span in &self.queries {
            let (lo, hi) = (offset.max(start), (offset + span.rows).min(end));
            if lo < hi {
                queries.push(NagSpan {
                    role: span.role,
                    rows: hi - lo,
                });
            }
            offset += span.rows;
        }
        Ok(Self {
            queries,
            keys: self.keys.clone(),
        })
    }

    /// Rows the packed q must have.
    pub fn query_rows(&self) -> usize {
        self.queries.iter().map(|span| span.rows).sum()
    }

    /// Rows the packed k and v must have.
    pub fn key_rows(&self) -> usize {
        self.keys.iter().map(|span| span.rows).sum()
    }

    /// Guided query rows.
    pub fn target_rows(&self) -> usize {
        self.queries
            .iter()
            .filter(|span| span.role == NagRole::Target)
            .map(|span| span.rows)
            .sum()
    }

    /// `(query rows, key rows)` of the positive branch, then of the negative branch. For families
    /// that account for their own attention work.
    pub fn branch_shapes(&self) -> [(usize, usize); 2] {
        let rows = |ranges: Vec<Range<usize>>| ranges.iter().map(Range::len).sum();
        [NagBranch::Positive, NagBranch::Negative].map(|branch| {
            (
                rows(self.query_ranges(branch)),
                rows(self.key_ranges(branch)),
            )
        })
    }

    /// Packed query rows that attend in `branch`, in order, adjacent spans merged. For the layer ops
    /// only.
    pub fn query_ranges(&self, branch: NagBranch) -> Vec<Range<usize>> {
        merged_runs(&self.queries, |role| role.queries_in(branch).then_some(()))
            .into_iter()
            .map(|((), rows)| rows)
            .collect()
    }

    /// Packed key rows that `branch` sees, in order, adjacent spans merged. For the layer ops only.
    pub fn key_ranges(&self, branch: NagBranch) -> Vec<Range<usize>> {
        merged_runs(&self.keys, |role| role.keys_in(branch).then_some(()))
            .into_iter()
            .map(|((), rows)| rows)
            .collect()
    }

    /// How every packed query row is produced, in order, adjacent runs of one kind merged. For the
    /// layer ops only.
    pub fn outputs(&self) -> Vec<(NagOutput, Range<usize>)> {
        merged_runs(&self.queries, |role| {
            Some(match role {
                NagRole::Positive | NagRole::Shared => NagOutput::Positive,
                NagRole::Target => NagOutput::Guided,
                NagRole::Negative => NagOutput::Negative,
            })
        })
    }
}

fn checked_spans(axis: &str, mut spans: Vec<NagSpan>) -> Result<Vec<NagSpan>> {
    spans.retain(|span| span.rows > 0);
    let total = spans
        .iter()
        .try_fold(0usize, |total, span| total.checked_add(span.rows));
    if total.is_none_or(|total| i32::try_from(total).is_err()) {
        return Err(Error::Msg(format!("NAG layout: {axis} rows overflow i32")));
    }
    Ok(spans)
}

/// Packed row ranges of the spans `tag` selects. Ranges that touch and have the same tag are joined.
fn merged_runs<T: PartialEq>(
    spans: &[NagSpan],
    tag: impl Fn(NagRole) -> Option<T>,
) -> Vec<(T, Range<usize>)> {
    let mut runs: Vec<(T, Range<usize>)> = Vec::new();
    let mut start = 0;
    for span in spans {
        let end = start + span.rows;
        if let Some(tag) = tag(span.role) {
            match runs.last_mut() {
                Some((last, rows)) if *last == tag && rows.end == start => rows.end = end,
                _ => runs.push((tag, start..end)),
            }
        }
        start = end;
    }
    runs
}

/// The NAG declaration one attention call carries, on both backends and through
/// `gen_backend::LayerBackend`.
#[derive(Clone, Copy, Debug)]
pub struct AttnNag<'a> {
    /// Roles of the packed rows.
    pub layout: &'a NagLayout,
    /// Active, resolved NAG settings.
    pub config: &'a NagConfig,
}

/// A provider's default classifier-free guidance for one request, where the request's sampler or
/// variant selects a default other than the route's
/// [`NagCapability::default_guidance`](crate::NagCapability::default_guidance).
///
/// A route declares it beside its [`NagCapability`](crate::NagCapability) with
/// `with_nag_selected_default`, and [`Capabilities::resolve_nag`](crate::Capabilities::resolve_nag)
/// applies it through [`NagCapability::with_selected_default`](crate::NagCapability::with_selected_default).
/// The function must be the provider's own default resolution, the one its sampler uses, so NAG
/// cannot disagree with the executed trajectory. It returns `None` when the request selects
/// nothing with its own default. It is per request and engine-side only: the exported capability
/// carries the route default.
#[derive(Clone, Copy)]
pub struct NagSelectedDefault(fn(&crate::GenerationRequest) -> Option<f32>);

impl NagSelectedDefault {
    pub const fn new(resolve: fn(&crate::GenerationRequest) -> Option<f32>) -> Self {
        Self(resolve)
    }

    /// The default the request selects, if it differs from the route default.
    pub fn resolve(&self, request: &crate::GenerationRequest) -> Option<f32> {
        (self.0)(request)
    }
}

impl PartialEq for NagSelectedDefault {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::fn_addr_eq(self.0, other.0)
    }
}

impl std::fmt::Debug for NagSelectedDefault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NagSelectedDefault(..)")
    }
}

/// Temporal position shifts that give two captions of different padded length one media origin.
///
/// For models that start the media positions right after the padded caption. Adding a branch's shift
/// to all of its positions moves its media to the origin of the longer caption and keeps every
/// text-to-media offset, so the rotated media rows can be shared. RoPE tables stay in the family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NagTextShift {
    /// Added to the positive branch's positions.
    pub positive: usize,
    /// Added to the negative branch's positions.
    pub negative: usize,
}

impl NagTextShift {
    /// Shift the shorter caption to the later origin. Arguments are padded caption rows.
    pub fn later_origin(positive_rows: usize, negative_rows: usize) -> Self {
        let origin = positive_rows.max(negative_rows);
        Self {
            positive: origin - positive_rows,
            negative: origin - negative_rows,
        }
    }

    /// Shift of the negative caption's positions when the positive branch keeps its own. It is
    /// negative when the negative caption is the longer one. Arguments are caption rows.
    pub fn keep_positive(positive_rows: usize, negative_rows: usize) -> i64 {
        positive_rows as i64 - negative_rows as i64
    }
}

/// Backend primitives of [`normalized_attention_guidance`]. For the layer ops only.
pub trait NagOps {
    /// Backend tensor.
    type Tensor: Clone;

    /// Whether `x` has exactly `shape`.
    fn shape_matches(&self, x: &Self::Tensor, shape: &[usize]) -> bool;
    /// `x` in float32.
    fn float32(&self, x: &Self::Tensor) -> Result<Self::Tensor>;
    /// `x` in the dtype of `like`.
    fn cast_like(&self, x: &Self::Tensor, like: &Self::Tensor) -> Result<Self::Tensor>;
    /// `a - b`.
    fn sub(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;
    /// `a * b`, broadcasting.
    fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;
    /// `a / b`, broadcasting.
    fn div(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor>;
    /// `a*x + b*y`. Must skip the first multiplication when `a == 1.0`.
    fn axpy(&self, a: f32, x: &Self::Tensor, b: f32, y: &Self::Tensor) -> Result<Self::Tensor>;
    /// `max(x, s)`.
    fn clamp_min(&self, x: &Self::Tensor, s: f32) -> Result<Self::Tensor>;
    /// `min(x, s)`.
    fn clamp_max(&self, x: &Self::Tensor, s: f32) -> Result<Self::Tensor>;
    /// Sum of absolute values over the last axis of `shape`, broadcastable to `shape`.
    fn channel_l1(&self, x: &Self::Tensor, shape: &[usize]) -> Result<Self::Tensor>;
}

/// Equations 7-10 of Chen et al. (arXiv 2505.21179). The last axis of `shape` holds the concatenated
/// attention heads of one target query, before gating or output projection.
pub fn normalized_attention_guidance<O: NagOps>(
    ops: &O,
    positive: &O::Tensor,
    negative: &O::Tensor,
    shape: &[usize],
    config: &NagConfig,
) -> Result<O::Tensor> {
    config.validate().map_err(|e| Error::Msg(e.to_string()))?;
    if !config.is_active() {
        return Ok(positive.clone());
    }
    if shape.is_empty()
        || shape.contains(&0)
        || !ops.shape_matches(positive, shape)
        || !ops.shape_matches(negative, shape)
    {
        return Err(Error::Msg(
            "NAG requires matching nonempty attention shapes".into(),
        ));
    }
    let pos = ops.float32(positive)?;
    let delta = ops.sub(&pos, &ops.float32(negative)?)?;
    let guided = ops.axpy(1.0, &pos, config.phi, &delta)?;
    drop(delta);
    let pos_norm = ops.clamp_min(&ops.channel_l1(&pos, shape)?, f32::EPSILON)?;
    let guided_norm = ops.clamp_min(&ops.channel_l1(&guided, shape)?, f32::EPSILON)?;
    let ratio = ops.div(&guided_norm, &pos_norm)?;
    let scale = ops.div(&ops.clamp_max(&ratio, config.tau)?, &ratio)?;
    let normalized = ops.mul(&guided, &scale)?;
    let result = ops.axpy(config.alpha, &normalized, 1.0 - config.alpha, &pos)?;
    ops.cast_like(&result, positive)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_suffix_keeps_nag_target_positions_and_serves_both_branches() {
        let base = NagLayout::joint([
            NagSpan::positive(1),
            NagSpan::target(2),
            NagSpan::negative(1),
        ])
        .unwrap();
        assert_eq!(base.with_shared_suffix(0).unwrap(), base);
        let with_scene = base.with_shared_suffix(2).unwrap();
        assert_eq!(with_scene.target_rows(), 2);
        assert_eq!(
            with_scene.query_ranges(NagBranch::Negative),
            base.query_ranges(NagBranch::Negative)
        );
        assert_eq!(with_scene.key_ranges(NagBranch::Positive), vec![0..3, 4..6]);
        assert_eq!(with_scene.key_ranges(NagBranch::Negative), vec![1..6]);
        assert_eq!(
            with_scene.outputs().last(),
            Some(&(NagOutput::Positive, 4..6))
        );
        assert!(base.with_shared_suffix(usize::MAX).is_err());
    }

    use NagBranch::{Negative, Positive};

    /// Krea's edit order: positive text, references, target, negative text.
    fn edit_layout() -> NagLayout {
        NagLayout::joint([
            NagSpan::positive(3),
            NagSpan::shared(5),
            NagSpan::target(7),
            NagSpan::negative(2),
        ])
        .unwrap()
    }

    /// A layout whose branches cannot be contiguous.
    fn split_layout() -> NagLayout {
        NagLayout::joint([
            NagSpan::target(2),
            NagSpan::negative(1),
            NagSpan::target(5),
            NagSpan::positive(3),
        ])
        .unwrap()
    }

    #[test]
    fn joint_layout_matches_krea_and_z_image_branch_ranges() {
        let krea = edit_layout();
        assert_eq!((krea.query_rows(), krea.key_rows()), (17, 17));
        assert_eq!(krea.target_rows(), 7);
        assert_eq!(krea.query_ranges(Positive), vec![0..15]);
        assert_eq!(krea.key_ranges(Positive), vec![0..15]);
        assert_eq!(krea.query_ranges(Negative), vec![8..17]);
        assert_eq!(krea.key_ranges(Negative), vec![3..17]);
        assert_eq!(
            krea.outputs(),
            vec![
                (NagOutput::Positive, 0..8),
                (NagOutput::Guided, 8..15),
                (NagOutput::Negative, 15..17),
            ]
        );

        // Z-Image: target, image pad, positive caption, negative caption.
        let z_image = NagLayout::joint([
            NagSpan::target(7),
            NagSpan::shared(1),
            NagSpan::positive(3),
            NagSpan::negative(2),
        ])
        .unwrap();
        assert_eq!(z_image.query_ranges(Positive), vec![0..11]);
        assert_eq!(z_image.key_ranges(Positive), vec![0..11]);
        assert_eq!(z_image.query_ranges(Negative), vec![0..7, 11..13]);
        assert_eq!(z_image.key_ranges(Negative), vec![0..8, 11..13]);
        assert_eq!(
            z_image.outputs(),
            vec![
                (NagOutput::Guided, 0..7),
                (NagOutput::Positive, 7..11),
                (NagOutput::Negative, 11..13),
            ]
        );
    }

    #[test]
    fn separate_key_spans_carry_per_branch_pad_keys() {
        // One pad row follows the target. The negative branch reads its own copy of the pad key.
        let layout = NagLayout::new(
            [
                NagSpan::target(7),
                NagSpan::positive(1 + 3),
                NagSpan::negative(2),
            ],
            [
                NagSpan::target(7),
                NagSpan::positive(1 + 3),
                NagSpan::negative(1 + 2),
            ],
        )
        .unwrap();
        assert_eq!((layout.query_rows(), layout.key_rows()), (13, 14));
        assert_eq!(layout.query_ranges(Negative), vec![0..7, 11..13]);
        assert_eq!(layout.key_ranges(Negative), vec![0..7, 11..14]);
        assert_eq!(layout.key_ranges(Positive), vec![0..11]);
    }

    #[test]
    fn cached_prefix_and_cross_layouts_select_expected_keys() {
        let cached = NagLayout::cached_prefix(3, 7, 2).unwrap();
        assert_eq!((cached.query_rows(), cached.key_rows()), (7, 12));
        assert_eq!(cached.key_ranges(Positive), vec![0..10]);
        assert_eq!(cached.key_ranges(Negative), vec![3..12]);

        let cross = NagLayout::cross(7, 3, 2).unwrap();
        assert_eq!((cross.query_rows(), cross.key_rows()), (7, 5));
        assert_eq!(cross.key_ranges(Positive), vec![0..3]);
        assert_eq!(cross.key_ranges(Negative), vec![3..5]);

        for layout in [cached, cross] {
            assert_eq!(layout.target_rows(), 7);
            assert_eq!(layout.query_ranges(Positive), vec![0..7]);
            assert_eq!(layout.query_ranges(Negative), vec![0..7]);
            assert_eq!(layout.outputs(), vec![(NagOutput::Guided, 0..7)]);
        }
    }

    /// SW-7522: an op that runs the query path in row blocks takes each block's window of the
    /// declared layout. Every row keeps its role, the keys are unchanged, and a window without a
    /// target row asks for no negative-branch query.
    #[test]
    fn query_windows_keep_their_rows_roles() {
        // [8 reference | 4 history | 8 generated | 6 pose] over [5 positive, 3 negative] keys.
        let layout = NagLayout::new(
            [NagSpan::shared(12), NagSpan::target(8), NagSpan::shared(6)],
            [NagSpan::positive(5), NagSpan::negative(3)],
        )
        .unwrap();
        let first = layout.query_window(0, 10).unwrap();
        assert_eq!(first.query_rows(), 10);
        assert_eq!(first.target_rows(), 0);
        assert!(first.query_ranges(Negative).is_empty());
        assert_eq!(first.outputs(), vec![(NagOutput::Positive, 0..10)]);
        assert_eq!(first.key_ranges(Positive), vec![0..5]);
        let second = layout.query_window(10, 10).unwrap();
        assert_eq!(second.query_ranges(Negative), vec![2..10]);
        assert_eq!(second.key_ranges(Negative), vec![5..8]);
        assert_eq!(
            second.outputs(),
            vec![(NagOutput::Positive, 0..2), (NagOutput::Guided, 2..10)]
        );
        let tail = layout.query_window(20, 6).unwrap();
        assert_eq!(tail.target_rows(), 0, "the pose tail has no guided row");
        assert_eq!(layout.query_window(0, 26).unwrap(), layout);
        assert!(layout.query_window(20, 7).is_err());
        assert!(layout.query_window(3, 0).is_err());
        assert!(layout.query_window(usize::MAX, 2).is_err());
    }

    #[test]
    fn adjacent_spans_merge_and_zero_spans_drop() {
        let layout = NagLayout::joint([
            NagSpan::positive(3),
            NagSpan::shared(0),
            NagSpan::target(2),
            NagSpan::negative(0),
            NagSpan::target(5),
            NagSpan::negative(1),
            NagSpan::negative(1),
        ])
        .unwrap();
        assert_eq!(
            layout,
            NagLayout::joint([
                NagSpan::positive(3),
                NagSpan::target(2),
                NagSpan::target(5),
                NagSpan::negative(1),
                NagSpan::negative(1),
            ])
            .unwrap()
        );
        assert_eq!(layout.key_ranges(Negative), vec![3..12]);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Positive, 0..3),
                (NagOutput::Guided, 3..10),
                (NagOutput::Negative, 10..12),
            ]
        );

        // Runs that do not touch stay separate, in packed order.
        let split = split_layout();
        assert_eq!(split.target_rows(), 7);
        assert_eq!(split.query_ranges(Positive), vec![0..2, 3..11]);
        assert_eq!(split.key_ranges(Negative), vec![0..8]);
        assert_eq!(
            split.outputs(),
            vec![
                (NagOutput::Guided, 0..2),
                (NagOutput::Negative, 2..3),
                (NagOutput::Guided, 3..8),
                (NagOutput::Positive, 8..11),
            ]
        );
    }

    #[test]
    fn layout_rejects_missing_target_positive_negative_and_overflow() {
        let max = i32::MAX as usize;
        // A target that is only a key guides nothing.
        let key_only_target = NagLayout::new(
            [NagSpan::shared(7)],
            [
                NagSpan::positive(3),
                NagSpan::target(7),
                NagSpan::negative(2),
            ],
        );
        for (layout, expected) in [
            (NagLayout::cross(0, 3, 2), "no target query rows"),
            (key_only_target, "no target query rows"),
            (NagLayout::cross(7, 0, 2), "no positive key rows"),
            (NagLayout::cross(7, 3, 0), "no negative key rows"),
            (NagLayout::cross(max + 1, 3, 2), "query rows overflow i32"),
            (NagLayout::cross(7, max, 1), "key rows overflow i32"),
            (NagLayout::cross(7, usize::MAX, 8), "key rows overflow i32"),
        ] {
            let error = layout.unwrap_err();
            assert!(matches!(error, Error::Msg(_)), "{error:?}");
            assert_eq!(error.to_string(), format!("NAG layout: {expected}"));
        }
        assert!(NagLayout::cross(max, max - 1, 1).is_ok());
    }

    #[test]
    fn branch_shapes_match_branch_ranges() {
        for (layout, expected) in [
            (edit_layout(), [(15, 15), (9, 14)]),
            (split_layout(), [(10, 10), (8, 8)]),
            (
                NagLayout::cached_prefix(3, 7, 2).unwrap(),
                [(7, 10), (7, 9)],
            ),
        ] {
            assert_eq!(layout.branch_shapes(), expected, "{layout:?}");
        }
    }

    #[test]
    fn later_origin_shifts_only_the_shorter_caption() {
        let shift = |positive, negative| NagTextShift { positive, negative };
        assert_eq!(NagTextShift::later_origin(64, 32), shift(0, 32));
        assert_eq!(NagTextShift::later_origin(32, 96), shift(64, 0));
        assert_eq!(NagTextShift::later_origin(32, 32), shift(0, 0));
    }

    #[test]
    fn keep_positive_shifts_only_the_negative_caption() {
        assert_eq!(NagTextShift::keep_positive(64, 32), 32);
        assert_eq!(NagTextShift::keep_positive(32, 32), 0);
        assert_eq!(NagTextShift::keep_positive(32, 96), -64);
    }

    struct VecOps;

    impl NagOps for VecOps {
        type Tensor = Vec<f32>;

        fn shape_matches(&self, x: &Vec<f32>, shape: &[usize]) -> bool {
            x.len() == shape.iter().product::<usize>()
        }
        fn float32(&self, x: &Vec<f32>) -> Result<Vec<f32>> {
            Ok(x.clone())
        }
        fn cast_like(&self, x: &Vec<f32>, _: &Vec<f32>) -> Result<Vec<f32>> {
            Ok(x.clone())
        }
        fn sub(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
            Ok(a.iter().zip(b).map(|(a, b)| a - b).collect())
        }
        fn mul(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
            Ok(a.iter().zip(b).map(|(a, b)| a * b).collect())
        }
        fn div(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
            Ok(a.iter().zip(b).map(|(a, b)| a / b).collect())
        }
        fn axpy(&self, a: f32, x: &Vec<f32>, b: f32, y: &Vec<f32>) -> Result<Vec<f32>> {
            Ok(x.iter().zip(y).map(|(x, y)| a * x + b * y).collect())
        }
        fn clamp_min(&self, x: &Vec<f32>, s: f32) -> Result<Vec<f32>> {
            Ok(x.iter().map(|x| x.max(s)).collect())
        }
        fn clamp_max(&self, x: &Vec<f32>, s: f32) -> Result<Vec<f32>> {
            Ok(x.iter().map(|x| x.min(s)).collect())
        }
        fn channel_l1(&self, x: &Vec<f32>, shape: &[usize]) -> Result<Vec<f32>> {
            let width = shape[shape.len() - 1];
            Ok(x.chunks_exact(width)
                .flat_map(|row| {
                    std::iter::repeat_n(row.iter().map(|v| v.abs()).sum::<f32>(), width)
                })
                .collect())
        }
    }

    #[test]
    fn nag_reduces_concatenated_channels_in_fp32() {
        let positive = vec![1.0, -2.0, 0.0, 0.0];
        let negative = vec![0.0, 2.0, 0.0, 0.0];
        let mut config = NagConfig {
            negative_prompt: "blur".into(),
            phi: 2.0,
            tau: 1.0,
            alpha: 0.5,
        };
        // Row 0 extrapolates to [3, -10]. Its L1 norm 13 is scaled back to 3, then blended in half.
        let guided =
            normalized_attention_guidance(&VecOps, &positive, &negative, &[2, 2], &config).unwrap();
        let expected = [0.5 + 4.5 / 13.0, -1.0 - 15.0 / 13.0, 0.0, 0.0];
        assert_eq!(guided.len(), expected.len());
        for (got, want) in guided.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        }
        // A zero positive row is measured against the epsilon floor, not divided by zero.
        let floor =
            normalized_attention_guidance(&VecOps, &vec![0.0], &vec![1.0], &[1], &config).unwrap();
        assert_eq!(floor, vec![-0.5 * f32::EPSILON]);
        assert!(
            normalized_attention_guidance(&VecOps, &positive, &vec![0.0], &[2, 2], &config)
                .is_err()
        );
        // An inactive config returns the positive bits before it looks at the shapes.
        config.phi = 0.0;
        let bits = vec![f32::from_bits(0x8000_0000), 7.0];
        let bypassed =
            normalized_attention_guidance(&VecOps, &bits, &vec![], &[], &config).unwrap();
        assert_eq!(bypassed[0].to_bits(), bits[0].to_bits());
    }
}
