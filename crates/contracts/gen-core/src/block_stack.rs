//! Declarative transformer block-stack layout, hooks, and execution driver (`SW-7007` / `COMP-3` /
//! `MEM-1` / `AP3`).
//!
//! Every transformer family (single-stream DiT, MMDiT double+single, cross-attention video DiT,
//! audio-video DiT, refiner + main stack) iterates a declared sequence of indexed blocks with the
//! same cross-cutting concerns:
//!
//! - **Declarative layout** ([`BlockGroupLayout`], [`BlockStackLayout`]) — aligned with
//!   [`crate::weight_plan::BlockLayout`] so weight planning and execution share one block-group
//!   topology and weight-prefix source of truth.
//! - **Stream / evict** ([`BlockStreamMode`], [`BlockResidencyPolicy`]) — delegates bounded window
//!   scheduling directly to [`crate::block_window::run_windowed`], preserving per-window freshness,
//!   cancellation, and release-on-error across every backend.
//! - **Checkpointing** ([`BlockCheckpointPolicy`], [`BlockStackHooks::checkpoint`]) — declarative
//!   per-block or every-N activation checkpoint boundary.
//! - **Perturbation** ([`BranchKind`], [`BranchSet`], [`BlockPerturbationAction`],
//!   [`BlockPerturbationPolicy`], [`BlockStackHooks::perturb`]) — bridges directly to
//!   [`crate::attention::AttnPerturbation`] and [`crate::PagResolved`] for PAG, STG, modality
//!   isolation, and block skipping.
//! - **Per-block hooks & observation** ([`BlockStackHooks`]: `pre_block`, `perturb`, `extra_kv`,
//!   `checkpoint`, `post_block`, `observe`, `on_window_open`, `on_window_evict`) — single seam for
//!   ControlNet residuals, PuLID/IP-Adapter injections, KV-cache splicing, activation probes, and
//!   mid-stack preview taps.
//! - **Zero-overhead inert fast path (`AP3`)** — when [`NoopBlockHooks`] (or any hook returning
//!   `is_inert() == true`) is paired with resident execution and inactive policies, the driver runs
//!   a direct indexed loop with zero heap allocations and zero hook overhead.
//!
//! This module is strictly **tensor-free** (`gen-core` zero-tensor invariant). Backend L1 drivers
//! live in `mlx-layers::block_stack` and `candle-layers::block_stack` and are re-exported with
//! media conveniences in `mlx-gen::block_stack` and `candle-gen::block_stack`.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::attention::AttnPerturbation;
use crate::block_window::{run_windowed, BlockPlan, BlockWindowBackend};
use crate::pag::PagResolved;
use crate::runtime::CancelFlag;
use crate::weight_plan::{BlockLayout, ComponentPlan};
use crate::{Error, Result};

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Declarative block-stack layout
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Architectural role of a contiguous group of transformer blocks inside a [`BlockStackLayout`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockGroupKind {
    /// Uniform single-stream joint/self-attention blocks (e.g., Krea `transformer_blocks`,
    /// Z-Image `layers`, FLUX `single_transformer_blocks`, MiniMax-H3 `transformer_blocks`).
    SingleStream,
    /// MMDiT dual-stream joint blocks (e.g., FLUX.1 / FLUX.2 / Qwen-Image `transformer_blocks`).
    DoubleStream,
    /// Self-attention + cross-attention DiT blocks (e.g., Wan `blocks`, LTX `AvBlock`, Sana).
    CrossAttention,
    /// Pre-stack noise or context refiner blocks (e.g., Z-Image `noise_refiner` /
    /// `context_refiner`, MiniMax-H3 `refiner`).
    Refiner,
    /// Extensible named group kind for specialized topologies.
    Custom(String),
}

/// Declarative specification of one homogeneous group of indexed transformer blocks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockGroupLayout {
    /// Stable identifier within the parent [`BlockStackLayout`] (e.g. `"double_blocks"`,
    /// `"single_blocks"`, `"transformer_blocks"`, `"layers"`).
    pub group_id: String,
    /// Logical weight-key prefix (with or without trailing `.`), e.g. `"transformer_blocks."`.
    pub weight_prefix: String,
    /// Architectural role of blocks in this group.
    pub kind: BlockGroupKind,
    /// Number of indexed blocks (`0..count`) in this group.
    pub count: usize,
    /// Whether this group supports bounded-window block streaming (rung 4).
    #[serde(default)]
    pub streamable: bool,
    /// Optional family-calibrated default streaming window size.
    #[serde(default)]
    pub default_window_size: Option<usize>,
    /// Whether this group supports activation checkpoint boundaries.
    #[serde(default)]
    pub supports_checkpoint: bool,
    /// Whether this group supports guidance perturbations (PAG / STG / modality isolation).
    #[serde(default)]
    pub supports_perturbation: bool,
}

impl BlockGroupLayout {
    /// Construct a new block group with safe defaults (non-streamable, no checkpoint/perturbation
    /// flags set until opted in via builders).
    pub fn new(
        group_id: impl Into<String>,
        weight_prefix: impl Into<String>,
        kind: BlockGroupKind,
        count: usize,
    ) -> Self {
        Self {
            group_id: group_id.into(),
            weight_prefix: weight_prefix.into(),
            kind,
            count,
            streamable: false,
            default_window_size: None,
            supports_checkpoint: false,
            supports_perturbation: false,
        }
    }

    /// Derive a [`BlockGroupLayout`] from a [`crate::weight_plan::BlockLayout::IndexedBlocks`]
    /// declaration so weight plans and execution layouts stay synchronized.
    pub fn from_weight_plan_block_layout(
        group_id: impl Into<String>,
        kind: BlockGroupKind,
        layout: &BlockLayout,
    ) -> Result<Self> {
        match layout {
            BlockLayout::IndexedBlocks {
                prefix,
                count,
                streamable,
            } => Ok(Self::new(group_id, prefix.clone(), kind, *count).with_streamable(*streamable)),
            BlockLayout::Monolithic => Err(Error::Msg(
                "cannot derive BlockGroupLayout from BlockLayout::Monolithic".into(),
            )),
            BlockLayout::NamedGroups { .. } => Err(Error::Msg(
                "cannot derive BlockGroupLayout from BlockLayout::NamedGroups".into(),
            )),
        }
    }

    pub fn with_streamable(mut self, streamable: bool) -> Self {
        self.streamable = streamable;
        self
    }

    pub fn with_default_window_size(mut self, window_size: Option<usize>) -> Self {
        self.default_window_size = window_size;
        self
    }

    pub fn with_checkpoint(mut self, supports_checkpoint: bool) -> Self {
        self.supports_checkpoint = supports_checkpoint;
        self
    }

    pub fn with_perturbation(mut self, supports_perturbation: bool) -> Self {
        self.supports_perturbation = supports_perturbation;
        self
    }

    /// Canonical weight key prefix for block `local_index` (e.g. `"transformer_blocks.3"`).
    pub fn block_key_prefix(&self, local_index: usize) -> String {
        let base = self.weight_prefix.trim_end_matches('.');
        format!("{base}.{local_index}")
    }

    /// Validate structural invariants for this group.
    pub fn validate(&self, context: &str) -> Result<()> {
        if self.group_id.trim().is_empty() {
            return Err(Error::Msg(format!(
                "{context}: BlockGroupLayout group_id must not be empty"
            )));
        }
        if self.weight_prefix.trim().is_empty() {
            return Err(Error::Msg(format!(
                "{context}.{}: weight_prefix must not be empty",
                self.group_id
            )));
        }
        if self.count == 0 {
            return Err(Error::Msg(format!(
                "{context}.{}: block count must be >= 1",
                self.group_id
            )));
        }
        if self.default_window_size == Some(0) {
            return Err(Error::Msg(format!(
                "{context}.{}: default_window_size must be >= 1 when set",
                self.group_id
            )));
        }
        Ok(())
    }
}

/// Resolved location of a block within a [`BlockStackLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLocation<'a> {
    /// Zero-based index of the [`BlockGroupLayout`] within `layout.groups`.
    pub group_index: usize,
    /// Stable group identifier.
    pub group_id: &'a str,
    /// Block kind.
    pub kind: &'a BlockGroupKind,
    /// Zero-based index within the group (`0..group.count`).
    pub local_index: usize,
    /// Zero-based global index across all groups (`0..layout.total_blocks()`).
    pub global_index: usize,
    /// Weight-key prefix of the owning group.
    pub weight_prefix: &'a str,
}

/// Complete declarative transformer block-stack layout for a model family.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockStackLayout {
    /// Stable architecture/family identifier (e.g. `"flux1"`, `"flux2"`, `"krea_2"`, `"ltx_av"`).
    pub architecture_id: String,
    /// Ordered sequence of block groups executed by the transformer.
    pub groups: Vec<BlockGroupLayout>,
}

impl BlockStackLayout {
    pub fn new(architecture_id: impl Into<String>, groups: Vec<BlockGroupLayout>) -> Self {
        Self {
            architecture_id: architecture_id.into(),
            groups,
        }
    }

    /// Convenience constructor for a single homogeneous stack.
    pub fn single_group(architecture_id: impl Into<String>, group: BlockGroupLayout) -> Self {
        Self::new(architecture_id, vec![group])
    }

    /// Convenience constructor for a standard double-stream + single-stream MMDiT stack
    /// (FLUX.1 / FLUX.2 topology).
    pub fn mmdit(
        architecture_id: impl Into<String>,
        double_prefix: impl Into<String>,
        double_count: usize,
        single_prefix: impl Into<String>,
        single_count: usize,
        streamable: bool,
    ) -> Self {
        Self::new(
            architecture_id,
            vec![
                BlockGroupLayout::new(
                    "double_blocks",
                    double_prefix,
                    BlockGroupKind::DoubleStream,
                    double_count,
                )
                .with_streamable(streamable)
                .with_perturbation(true),
                BlockGroupLayout::new(
                    "single_blocks",
                    single_prefix,
                    BlockGroupKind::SingleStream,
                    single_count,
                )
                .with_streamable(streamable)
                .with_perturbation(true),
            ],
        )
    }

    /// Derive a single-group [`BlockStackLayout`] directly from a [`ComponentPlan`]'s
    /// [`BlockLayout::IndexedBlocks`].
    pub fn from_weight_plan_component(
        architecture_id: impl Into<String>,
        component: &ComponentPlan,
        kind: BlockGroupKind,
    ) -> Result<Self> {
        let group = BlockGroupLayout::from_weight_plan_block_layout(
            component.component_id.clone(),
            kind,
            &component.block_layout,
        )?;
        let layout = Self::single_group(architecture_id, group);
        layout.validate()?;
        Ok(layout)
    }

    /// Validate structural invariants of the layout (non-empty id/groups, unique group ids,
    /// valid counts and prefixes).
    pub fn validate(&self) -> Result<()> {
        if self.architecture_id.trim().is_empty() {
            return Err(Error::Msg(
                "BlockStackLayout architecture_id must not be empty".into(),
            ));
        }
        if self.groups.is_empty() {
            return Err(Error::Msg(format!(
                "BlockStackLayout '{}' must declare at least one block group",
                self.architecture_id
            )));
        }
        let mut seen = BTreeSet::new();
        for group in &self.groups {
            group.validate(&self.architecture_id)?;
            if !seen.insert(group.group_id.as_str()) {
                return Err(Error::Msg(format!(
                    "BlockStackLayout '{}' declares duplicate group_id '{}'",
                    self.architecture_id, group.group_id
                )));
            }
        }
        Ok(())
    }

    /// Total number of blocks across every group in the stack.
    pub fn total_blocks(&self) -> usize {
        self.groups.iter().map(|g| g.count).sum()
    }

    /// Lookup a group by stable `group_id`.
    pub fn group(&self, group_id: &str) -> Option<&BlockGroupLayout> {
        self.groups.iter().find(|g| g.group_id == group_id)
    }

    /// Lookup a group's index by stable `group_id`.
    pub fn group_index(&self, group_id: &str) -> Option<usize> {
        self.groups.iter().position(|g| g.group_id == group_id)
    }

    /// Global block index offset where `group_index` begins.
    pub fn group_offset(&self, group_index: usize) -> Option<usize> {
        if group_index >= self.groups.len() {
            return None;
        }
        Some(self.groups[..group_index].iter().map(|g| g.count).sum())
    }

    /// Global half-open block index range covered by `group_index`.
    pub fn group_range(&self, group_index: usize) -> Option<Range<usize>> {
        let start = self.group_offset(group_index)?;
        let count = self.groups[group_index].count;
        Some(start..start + count)
    }

    /// Resolve a global block index into its owning group and local block index.
    pub fn locate(&self, global_index: usize) -> Option<BlockLocation<'_>> {
        let mut offset = 0usize;
        for (group_index, group) in self.groups.iter().enumerate() {
            let end = offset + group.count;
            if global_index < end {
                return Some(BlockLocation {
                    group_index,
                    group_id: &group.group_id,
                    kind: &group.kind,
                    local_index: global_index - offset,
                    global_index,
                    weight_prefix: &group.weight_prefix,
                });
            }
            offset = end;
        }
        None
    }

    /// Whether at least one group in this stack supports bounded block streaming.
    pub fn is_streamable(&self) -> bool {
        self.groups.iter().any(|g| g.streamable)
    }

    /// Construct a validated [`BlockPlan`] for `group_index` using an explicit `window_size`,
    /// falling back to the group's `default_window_size` or resident (full-group) window.
    pub fn block_plan_for_group(
        &self,
        group_index: usize,
        window_size: Option<usize>,
    ) -> Result<BlockPlan> {
        let group = self.groups.get(group_index).ok_or_else(|| {
            Error::Msg(format!(
                "BlockStackLayout '{}': group_index {group_index} out of range (len={})",
                self.architecture_id,
                self.groups.len()
            ))
        })?;
        let effective = window_size
            .or(group.default_window_size)
            .unwrap_or(group.count);
        BlockPlan::new(group.count, effective)
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Execution policies: residency, checkpointing, branch perturbation, observation
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// How a [`BlockStack`] materializes block weights during a forward traversal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockStreamMode {
    /// All blocks are already resident in memory (zero windowing overhead).
    #[default]
    Resident,
    /// Bounded residency window of `window_size` consecutive blocks materialized via
    /// [`crate::block_window::run_windowed`].
    Windowed { window_size: usize },
}

/// Residency and eviction policy for a [`BlockStack`] traversal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockResidencyPolicy {
    pub mode: BlockStreamMode,
    /// Whether the backend releases/evicts window resources after each window drops.
    pub evict_after_window: bool,
    /// Whether cooperative cancellation is checked at every individual block boundary (in addition
    /// to window boundaries). Recommended `true` for long high-resolution steps (sc-16003).
    pub check_cancel_per_block: bool,
}

impl Default for BlockResidencyPolicy {
    fn default() -> Self {
        Self::resident()
    }
}

impl BlockResidencyPolicy {
    /// Fully resident execution with per-block cancellation checks disabled on the zero-overhead
    /// fast path unless explicitly enabled.
    pub const fn resident() -> Self {
        Self {
            mode: BlockStreamMode::Resident,
            evict_after_window: false,
            check_cancel_per_block: false,
        }
    }

    /// Fully resident execution with cooperative cancellation checked before every block.
    pub const fn resident_cancelable() -> Self {
        Self {
            mode: BlockStreamMode::Resident,
            evict_after_window: false,
            check_cancel_per_block: true,
        }
    }

    /// Bounded-window streamed execution with post-window eviction and per-block cancel checks.
    pub const fn windowed(window_size: usize) -> Self {
        Self {
            mode: BlockStreamMode::Windowed { window_size },
            evict_after_window: true,
            check_cancel_per_block: true,
        }
    }

    pub const fn is_windowed(&self) -> bool {
        matches!(self.mode, BlockStreamMode::Windowed { .. })
    }
}

/// Activation-checkpointing boundary policy across transformer blocks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockCheckpointPolicy {
    /// Checkpointing disabled (zero overhead).
    #[default]
    Disabled,
    /// Wrap every block execution in a checkpoint boundary.
    EveryBlock,
    /// Wrap every `stride`-th block (`global_index % stride == 0`, requires `stride >= 1`).
    EveryN(usize),
    /// Wrap only the listed global block indices.
    Layers(Vec<usize>),
}

impl BlockCheckpointPolicy {
    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Whether block `global_index` should execute inside [`BlockStackHooks::checkpoint`].
    pub fn should_checkpoint(&self, global_index: usize) -> bool {
        match self {
            Self::Disabled => false,
            Self::EveryBlock => true,
            Self::EveryN(0) => false,
            Self::EveryN(n) => global_index.is_multiple_of(*n),
            Self::Layers(layers) => layers.contains(&global_index),
        }
    }
}

/// Guidance / conditioning branch identity evaluated by a transformer pass.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum BranchKind {
    /// Standard conditional (positive) branch.
    #[default]
    Cond,
    /// Unconditional (negative) CFG branch.
    Uncond,
    /// Perturbed-Attention Guidance (PAG) branch.
    Pag,
    /// Spatio-Temporal Guidance (STG) / Skip-Layer Guidance (SLG) branch.
    Stg,
    /// Modality-isolated branch (e.g., LTX AV cross-modal isolation).
    ModalityIsolated,
    /// Custom branch slot (`0..=2` map to distinct high bits in [`BranchSet`]).
    Custom(u8),
}

impl BranchKind {
    const fn bit(self) -> u8 {
        match self {
            Self::Cond => 1 << 0,
            Self::Uncond => 1 << 1,
            Self::Pag => 1 << 2,
            Self::Stg => 1 << 3,
            Self::ModalityIsolated => 1 << 4,
            Self::Custom(idx) => {
                let slot = if idx < 2 { idx } else { 2 };
                1u8 << (5 + slot)
            }
        }
    }
}

/// Compact bitset of active guidance branches (`BranchSet`, `COMP-3`).
///
/// Allows perturbation policies and hooks to target specific branches (e.g. PAG only on
/// `BranchKind::Pag`, STG only on `BranchKind::Stg`, or multi-branch fused traversals like Krea's
/// 2-pass PAG / 3-pass CFG+PAG).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BranchSet(u8);

impl BranchSet {
    pub const EMPTY: Self = Self(0);
    pub const COND: Self = Self(BranchKind::Cond.bit());
    pub const UNCOND: Self = Self(BranchKind::Uncond.bit());
    pub const PAG: Self = Self(BranchKind::Pag.bit());
    pub const STG: Self = Self(BranchKind::Stg.bit());
    pub const MODALITY_ISOLATED: Self = Self(BranchKind::ModalityIsolated.bit());
    pub const CFG: Self = Self(BranchKind::Cond.bit() | BranchKind::Uncond.bit());
    pub const COND_PAG: Self = Self(BranchKind::Cond.bit() | BranchKind::Pag.bit());
    pub const CFG_PAG: Self =
        Self(BranchKind::Cond.bit() | BranchKind::Uncond.bit() | BranchKind::Pag.bit());
    pub const ALL: Self = Self(0xFF);

    pub const fn from_branch(branch: BranchKind) -> Self {
        Self(branch.bit())
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, branch: BranchKind) -> bool {
        (self.0 & branch.bit()) != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }

    pub fn insert(&mut self, branch: BranchKind) {
        self.0 |= branch.bit();
    }
}

impl Default for BranchSet {
    fn default() -> Self {
        Self::COND
    }
}

/// Resolved perturbation instruction for a single block execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockPerturbationAction {
    /// No perturbation — execute standard unperturbed block math.
    #[default]
    None,
    /// Apply [`AttnPerturbation`] (`PagPrefix { prefix_len }` or `StgBypass`) inside `AttentionOp`.
    Attention(AttnPerturbationSerde),
    /// Skip self-attention residual update (LTX STG self-attention skip).
    SkipSelfAttention,
    /// Skip cross-modal attention residual updates (LTX modality isolation).
    IsolateModality,
    /// Skip both self-attention and cross-modal attention.
    SkipSelfAndIsolateModality,
    /// Skip the entire block (Skip-Layer Guidance / SLG).
    SkipBlock,
}

/// Serializable mirror of [`AttnPerturbation`] so [`BlockPerturbationAction`] stays serializable
/// without modifying `attention.rs`'s zero-serde contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttnPerturbationSerde {
    PagPrefix { prefix_len: usize },
    StgBypass,
}

impl From<AttnPerturbationSerde> for AttnPerturbation {
    fn from(value: AttnPerturbationSerde) -> Self {
        match value {
            AttnPerturbationSerde::PagPrefix { prefix_len } => {
                AttnPerturbation::PagPrefix { prefix_len }
            }
            AttnPerturbationSerde::StgBypass => AttnPerturbation::StgBypass,
        }
    }
}

impl BlockPerturbationAction {
    /// Construct a PAG prefix perturbation action.
    pub const fn pag_prefix(prefix_len: usize) -> Self {
        Self::Attention(AttnPerturbationSerde::PagPrefix { prefix_len })
    }

    /// Construct an STG identity-attention bypass action.
    pub const fn stg_bypass() -> Self {
        Self::Attention(AttnPerturbationSerde::StgBypass)
    }

    /// Whether this action modifies block execution.
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Convert to [`AttnPerturbation`] for `AttentionOp` policy wiring.
    pub const fn attn_perturbation(self) -> AttnPerturbation {
        match self {
            Self::Attention(AttnPerturbationSerde::PagPrefix { prefix_len }) => {
                AttnPerturbation::PagPrefix { prefix_len }
            }
            Self::Attention(AttnPerturbationSerde::StgBypass) => AttnPerturbation::StgBypass,
            Self::None
            | Self::SkipSelfAttention
            | Self::IsolateModality
            | Self::SkipSelfAndIsolateModality
            | Self::SkipBlock => AttnPerturbation::None,
        }
    }

    /// Whether self-attention should run in an LTX-style block.
    pub const fn run_self_attention(self) -> bool {
        !matches!(
            self,
            Self::SkipSelfAttention | Self::SkipSelfAndIsolateModality | Self::SkipBlock
        )
    }

    /// Whether cross-modal attention should run in an LTX-style AV block.
    pub const fn run_cross_modal_attention(self) -> bool {
        !matches!(
            self,
            Self::IsolateModality | Self::SkipSelfAndIsolateModality | Self::SkipBlock
        )
    }
}

/// Declarative per-stack perturbation policy honoring [`BranchSet`], PAG, STG, and SLG.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockPerturbationPolicy {
    /// Unperturbed execution (zero overhead).
    #[default]
    Disabled,
    /// Perturbed-Attention Guidance on sorted `layers` for branches matching `branches`.
    Pag {
        layers: Vec<usize>,
        prefix_len: usize,
        branches: BranchSet,
    },
    /// Spatio-Temporal Guidance self-attention skip on `layers` for branches matching `branches`.
    StgSkipSelf {
        layers: Vec<usize>,
        branches: BranchSet,
    },
    /// Spatio-Temporal Guidance attention-to-V bypass on `layers` for branches matching `branches`.
    StgBypass {
        layers: Vec<usize>,
        branches: BranchSet,
    },
    /// Cross-modal attention isolation across every block for branches matching `branches`.
    ModalityIsolated { branches: BranchSet },
    /// Combined STG self-attention skip + modality isolation.
    StgAndModalityIsolated {
        layers: Vec<usize>,
        branches: BranchSet,
    },
    /// Whole-block skip (Skip-Layer Guidance / SLG) on `layers` for branches matching `branches`.
    SkipBlocks {
        layers: Vec<usize>,
        branches: BranchSet,
    },
}

impl BlockPerturbationPolicy {
    /// Build a PAG policy from a validated [`PagResolved`] and target prefix length.
    /// Applies to `BranchSet::PAG` by default.
    pub fn from_pag_resolved(resolved: &PagResolved, prefix_len: usize) -> Self {
        let mut layers: Vec<usize> = resolved.layers.iter().map(|&l| l as usize).collect();
        layers.sort_unstable();
        layers.dedup();
        Self::Pag {
            layers,
            prefix_len,
            branches: BranchSet::PAG,
        }
    }

    /// Build a PAG policy from raw `u32` layer indices (sorted/deduped) applying to `branches`.
    pub fn pag_layers(layers: &[u32], prefix_len: usize, branches: BranchSet) -> Self {
        if layers.is_empty() || branches.is_empty() {
            return Self::Disabled;
        }
        let mut sorted: Vec<usize> = layers.iter().map(|&l| l as usize).collect();
        sorted.sort_unstable();
        sorted.dedup();
        Self::Pag {
            layers: sorted,
            prefix_len,
            branches,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Resolve the perturbation action for `(global_index, branch)`.
    pub fn action_for(&self, global_index: usize, branch: BranchKind) -> BlockPerturbationAction {
        match self {
            Self::Disabled => BlockPerturbationAction::None,
            Self::Pag {
                layers,
                prefix_len,
                branches,
            } => {
                if branches.contains(branch) && layers.contains(&global_index) {
                    BlockPerturbationAction::pag_prefix(*prefix_len)
                } else {
                    BlockPerturbationAction::None
                }
            }
            Self::StgSkipSelf { layers, branches } => {
                if branches.contains(branch) && layers.contains(&global_index) {
                    BlockPerturbationAction::SkipSelfAttention
                } else {
                    BlockPerturbationAction::None
                }
            }
            Self::StgBypass { layers, branches } => {
                if branches.contains(branch) && layers.contains(&global_index) {
                    BlockPerturbationAction::stg_bypass()
                } else {
                    BlockPerturbationAction::None
                }
            }
            Self::ModalityIsolated { branches } => {
                if branches.contains(branch) {
                    BlockPerturbationAction::IsolateModality
                } else {
                    BlockPerturbationAction::None
                }
            }
            Self::StgAndModalityIsolated { layers, branches } => {
                if !branches.contains(branch) {
                    BlockPerturbationAction::None
                } else if layers.contains(&global_index) {
                    BlockPerturbationAction::SkipSelfAndIsolateModality
                } else {
                    BlockPerturbationAction::IsolateModality
                }
            }
            Self::SkipBlocks { layers, branches } => {
                if branches.contains(branch) && layers.contains(&global_index) {
                    BlockPerturbationAction::SkipBlock
                } else {
                    BlockPerturbationAction::None
                }
            }
        }
    }
}

/// Declarative policy selecting which blocks fire [`BlockStackHooks::observe`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockObservationPolicy {
    /// Observation disabled (zero overhead).
    #[default]
    Disabled,
    /// Observe every block after `post_block`.
    AllBlocks,
    /// Observe specific global block indices.
    Layers(Vec<usize>),
    /// Observe every `stride`-th block (`global_index % stride == 0`, requires `stride >= 1`).
    EveryN(usize),
}

impl BlockObservationPolicy {
    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    pub fn should_observe(&self, global_index: usize) -> bool {
        match self {
            Self::Disabled => false,
            Self::AllBlocks => true,
            Self::Layers(layers) => layers.contains(&global_index),
            Self::EveryN(0) => false,
            Self::EveryN(n) => global_index.is_multiple_of(*n),
        }
    }
}

/// Complete execution configuration for one [`BlockStack`] pass.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockStackConfig {
    pub residency: BlockResidencyPolicy,
    pub checkpoint: BlockCheckpointPolicy,
    pub perturbation: BlockPerturbationPolicy,
    pub observation: BlockObservationPolicy,
    /// Active branch being evaluated by this traversal (defaults to [`BranchKind::Cond`]).
    pub active_branch: BranchKind,
    /// Complete set of branches participating in this traversal (defaults to [`BranchSet::COND`]).
    pub branches: BranchSet,
}

impl BlockStackConfig {
    /// Resident fast-path default: no windowing, no checkpointing, no perturbation, no observation.
    pub fn resident_default() -> Self {
        Self::default()
    }

    /// Windowed execution configuration with `window_size`.
    pub fn windowed(window_size: usize) -> Self {
        Self {
            residency: BlockResidencyPolicy::windowed(window_size),
            ..Self::default()
        }
    }

    pub fn with_residency(mut self, residency: BlockResidencyPolicy) -> Self {
        self.residency = residency;
        self
    }

    pub fn with_window(mut self, window_size: Option<usize>) -> Self {
        self.residency = match window_size {
            Some(size) => BlockResidencyPolicy::windowed(size),
            None => BlockResidencyPolicy::resident(),
        };
        self
    }

    pub fn with_cancel_per_block(mut self, check_cancel_per_block: bool) -> Self {
        self.residency.check_cancel_per_block = check_cancel_per_block;
        self
    }

    pub fn with_checkpoint(mut self, checkpoint: BlockCheckpointPolicy) -> Self {
        self.checkpoint = checkpoint;
        self
    }

    pub fn with_perturbation(mut self, perturbation: BlockPerturbationPolicy) -> Self {
        self.perturbation = perturbation;
        self
    }

    pub fn with_observation(mut self, observation: BlockObservationPolicy) -> Self {
        self.observation = observation;
        self
    }

    pub fn with_branch(mut self, branch: BranchKind) -> Self {
        self.active_branch = branch;
        self.branches.insert(branch);
        self
    }

    pub fn with_branches(mut self, branches: BranchSet) -> Self {
        self.branches = branches;
        self
    }

    /// `true` if any policy (checkpoint, perturbation, or observation) is enabled.
    pub fn has_active_policies(&self) -> bool {
        self.checkpoint.is_enabled()
            || self.perturbation.is_enabled()
            || self.observation.is_enabled()
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Unified diagnostics (replaces ad-hoc BlockStreamDiagnostics)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Unified, backend-neutral diagnostics observed during a [`BlockStack`] traversal.
///
/// Replaces family-local `BlockStreamDiagnostics` structs with one canonical counter set covering
/// residency, materialization, eviction, checkpointing, perturbation, observation, and KV hooks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockStackDiagnostics {
    /// Total transformer blocks executed (excluding skipped blocks).
    pub blocks_executed: u64,
    /// Number of residency windows opened via `open_view`.
    pub windows_opened: u64,
    /// Number of blocks materialized from a streamed view.
    pub blocks_materialized: u64,
    /// Number of window evictions / backend releases invoked.
    pub evictions: u64,
    /// Number of blocks executed inside a checkpoint boundary.
    pub checkpoints_applied: u64,
    /// Number of blocks where a non-`None` perturbation action fired.
    pub perturbations_applied: u64,
    /// Number of blocks where an observation tap fired.
    pub observations_emitted: u64,
    /// Number of `extra_kv` payloads injected by hooks.
    pub extra_kv_injections: u64,
}

impl BlockStackDiagnostics {
    /// Accumulate another group's diagnostics into `self`.
    pub fn merge(&mut self, other: Self) {
        self.blocks_executed += other.blocks_executed;
        self.windows_opened += other.windows_opened;
        self.blocks_materialized += other.blocks_materialized;
        self.evictions += other.evictions;
        self.checkpoints_applied += other.checkpoints_applied;
        self.perturbations_applied += other.perturbations_applied;
        self.observations_emitted += other.observations_emitted;
        self.extra_kv_injections += other.extra_kv_injections;
    }
}

/// Process-wide lock-free atomic backing store for [`BlockStackDiagnostics`].
///
/// Families with serialized on-device diagnostic tests (e.g., Krea and LTX rung-4 acceptance)
/// can back their global counters with this single shared implementation rather than maintaining
/// hand-rolled `AtomicU64` pairs.
#[derive(Debug, Default)]
pub struct AtomicBlockStackDiagnostics {
    blocks_executed: AtomicU64,
    windows_opened: AtomicU64,
    blocks_materialized: AtomicU64,
    evictions: AtomicU64,
    checkpoints_applied: AtomicU64,
    perturbations_applied: AtomicU64,
    observations_emitted: AtomicU64,
    extra_kv_injections: AtomicU64,
}

impl AtomicBlockStackDiagnostics {
    pub const fn new() -> Self {
        Self {
            blocks_executed: AtomicU64::new(0),
            windows_opened: AtomicU64::new(0),
            blocks_materialized: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            checkpoints_applied: AtomicU64::new(0),
            perturbations_applied: AtomicU64::new(0),
            observations_emitted: AtomicU64::new(0),
            extra_kv_injections: AtomicU64::new(0),
        }
    }

    pub fn reset(&self) {
        self.blocks_executed.store(0, Ordering::Relaxed);
        self.windows_opened.store(0, Ordering::Relaxed);
        self.blocks_materialized.store(0, Ordering::Relaxed);
        self.evictions.store(0, Ordering::Relaxed);
        self.checkpoints_applied.store(0, Ordering::Relaxed);
        self.perturbations_applied.store(0, Ordering::Relaxed);
        self.observations_emitted.store(0, Ordering::Relaxed);
        self.extra_kv_injections.store(0, Ordering::Relaxed);
    }

    pub fn record_window_open(&self) {
        self.windows_opened.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_block_materialization(&self) {
        self.blocks_materialized.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record(&self, diag: &BlockStackDiagnostics) {
        self.blocks_executed
            .fetch_add(diag.blocks_executed, Ordering::Relaxed);
        self.windows_opened
            .fetch_add(diag.windows_opened, Ordering::Relaxed);
        self.blocks_materialized
            .fetch_add(diag.blocks_materialized, Ordering::Relaxed);
        self.evictions.fetch_add(diag.evictions, Ordering::Relaxed);
        self.checkpoints_applied
            .fetch_add(diag.checkpoints_applied, Ordering::Relaxed);
        self.perturbations_applied
            .fetch_add(diag.perturbations_applied, Ordering::Relaxed);
        self.observations_emitted
            .fetch_add(diag.observations_emitted, Ordering::Relaxed);
        self.extra_kv_injections
            .fetch_add(diag.extra_kv_injections, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> BlockStackDiagnostics {
        BlockStackDiagnostics {
            blocks_executed: self.blocks_executed.load(Ordering::Relaxed),
            windows_opened: self.windows_opened.load(Ordering::Relaxed),
            blocks_materialized: self.blocks_materialized.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            checkpoints_applied: self.checkpoints_applied.load(Ordering::Relaxed),
            perturbations_applied: self.perturbations_applied.load(Ordering::Relaxed),
            observations_emitted: self.observations_emitted.load(Ordering::Relaxed),
            extra_kv_injections: self.extra_kv_injections.load(Ordering::Relaxed),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Hook contract
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Per-block execution context handed to hooks and block runners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockHookContext<'a> {
    /// Zero-based index of the current [`BlockGroupLayout`].
    pub group_index: usize,
    /// Stable identifier of the current group.
    pub group_id: &'a str,
    /// Architectural kind of the current group.
    pub kind: &'a BlockGroupKind,
    /// Zero-based index of this block within its group.
    pub local_index: usize,
    /// Zero-based global index across the entire [`BlockStackLayout`].
    pub global_index: usize,
    /// Total blocks declared by the [`BlockStackLayout`].
    pub total_blocks: usize,
    /// Active residency window `(start, end)` (local indices) when streamed, or `None` when
    /// resident.
    pub window_range: Option<(usize, usize)>,
    /// Active branch being evaluated.
    pub branch: BranchKind,
    /// All branches represented by this traversal.
    pub branches: BranchSet,
    /// Whether this block executes under a checkpoint boundary.
    pub checkpoint: bool,
    /// Effective perturbation action resolved for this block.
    pub perturbation: BlockPerturbationAction,
}

/// Control-flow outcome returned by [`BlockStackHooks::pre_block`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockPreResult<S> {
    /// Proceed with executing the block on the (possibly updated) state.
    Continue(S),
    /// Skip the block body and proceed directly to observation with the returned state.
    SkipBlock(S),
}

/// Auxiliary KV / IP-adapter / reference-cache payload injected into a block's attention seam.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraKvPayload<Kv> {
    /// Global block index this payload targets.
    pub block_index: usize,
    /// Backend- or family-specific payload (e.g., cached reference K/V slot, IP-Adapter context).
    pub payload: Kv,
}

impl<Kv> ExtraKvPayload<Kv> {
    pub fn new(block_index: usize, payload: Kv) -> Self {
        Self {
            block_index,
            payload,
        }
    }
}

/// Control-flow outcome returned by [`BlockStackHooks::post_block`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockPostResult<S> {
    /// Carry the (possibly residual-augmented) state to observation and the next block.
    Continue(S),
}

impl<S> BlockPostResult<S> {
    pub fn into_state(self) -> S {
        match self {
            Self::Continue(state) => state,
        }
    }
}

/// Read-only observation payload delivered to [`BlockStackHooks::observe`].
#[derive(Debug)]
pub struct BlockObservationTap<'a, S> {
    pub ctx: BlockHookContext<'a>,
    pub state: &'a S,
}

impl<S> Clone for BlockObservationTap<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for BlockObservationTap<'_, S> {}

/// Per-block lifecycle hook trait (`COMP-3`).
///
/// Exact per-block execution order inside [`BlockStack`]:
/// 1. (windowed only) `open_view` -> [`on_window_open`](Self::on_window_open)
/// 2. [`pre_block`](Self::pre_block)
/// 3. [`perturb`](Self::perturb)
/// 4. [`extra_kv`](Self::extra_kv)
/// 5. block execution (wrapped in [`checkpoint`](Self::checkpoint) when enabled)
/// 6. [`post_block`](Self::post_block)
/// 7. [`observe`](Self::observe) (when [`BlockObservationPolicy`] selects this block)
/// 8. (windowed only) `materialize` -> drop view -> `release` ->
///    [`on_window_evict`](Self::on_window_evict)
pub trait BlockStackHooks<S> {
    /// Backend- or family-specific extra KV / IP-adapter payload type.
    type ExtraKv;

    /// Returns `true` when this hook implementation is strictly inert, unlocking the `AP3`
    /// zero-overhead resident fast path when paired with an inactive [`BlockStackConfig`].
    #[inline]
    fn is_inert(&self) -> bool {
        false
    }

    /// Invoked immediately before a block runs.
    #[inline]
    fn pre_block(&mut self, state: S, _ctx: &BlockHookContext<'_>) -> Result<BlockPreResult<S>> {
        Ok(BlockPreResult::Continue(state))
    }

    /// Resolve or refine the per-block perturbation action. Defaults to returning `policy_action`.
    #[inline]
    fn perturb(
        &mut self,
        _ctx: &BlockHookContext<'_>,
        policy_action: BlockPerturbationAction,
    ) -> BlockPerturbationAction {
        policy_action
    }

    /// Supply an optional extra KV / IP-adapter / reference-cache payload for this block.
    #[inline]
    fn extra_kv(
        &mut self,
        _state: &S,
        _ctx: &BlockHookContext<'_>,
    ) -> Result<Option<ExtraKvPayload<Self::ExtraKv>>> {
        Ok(None)
    }

    /// Returns `true` when this hook implementation wraps block execution in a real
    /// activation-checkpoint boundary rather than falling through to `run_block`.
    ///
    /// [`BlockStack`] only increments [`BlockStackDiagnostics::checkpoints_applied`] when both
    /// `ctx.checkpoint` and `handles_checkpoint()` are `true`.
    #[inline]
    fn handles_checkpoint(&self) -> bool {
        false
    }

    /// Wrap block execution in an activation-checkpoint boundary when `ctx.checkpoint` is `true`.
    ///
    /// `run_block` is [`FnMut`] so recomputable checkpointing runtimes (e.g. MLX `checkpoint` or
    /// Candle `gradient_checkpoint::Segment`) can invoke the block closure more than once.
    #[inline]
    fn checkpoint<F>(
        &mut self,
        state: S,
        _ctx: &BlockHookContext<'_>,
        mut run_block: F,
    ) -> Result<S>
    where
        F: FnMut(S) -> Result<S>,
    {
        run_block(state)
    }

    /// Invoked immediately after a block finishes (e.g. ControlNet residual add, PuLID injection).
    #[inline]
    fn post_block(&mut self, state: S, _ctx: &BlockHookContext<'_>) -> Result<BlockPostResult<S>> {
        Ok(BlockPostResult::Continue(state))
    }

    /// Invoked after `post_block` when [`BlockObservationPolicy`] enables observation for this
    /// block (mid-stack preview, activation tap, trajectory observer).
    #[inline]
    fn observe(&mut self, _tap: BlockObservationTap<'_, S>) -> Result<()> {
        Ok(())
    }

    /// Invoked after a streamed residency window opens its weights view.
    #[inline]
    fn on_window_open(&mut self, _group_index: usize, _range: Range<usize>) -> Result<()> {
        Ok(())
    }

    /// Invoked after a streamed residency window evicts/releases its weights view (including on
    /// cancellation or error).
    #[inline]
    fn on_window_evict(&mut self, _group_index: usize, _range: Range<usize>) {}
}

/// Strictly inert hook implementation (`AP3` zero-overhead fast path).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoopBlockHooks;

impl<S> BlockStackHooks<S> for NoopBlockHooks {
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        true
    }
}

impl<S, H: BlockStackHooks<S> + ?Sized> BlockStackHooks<S> for &mut H {
    type ExtraKv = H::ExtraKv;

    #[inline]
    fn is_inert(&self) -> bool {
        (**self).is_inert()
    }

    #[inline]
    fn pre_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPreResult<S>> {
        (**self).pre_block(state, ctx)
    }

    #[inline]
    fn perturb(
        &mut self,
        ctx: &BlockHookContext<'_>,
        policy_action: BlockPerturbationAction,
    ) -> BlockPerturbationAction {
        (**self).perturb(ctx, policy_action)
    }

    #[inline]
    fn extra_kv(
        &mut self,
        state: &S,
        ctx: &BlockHookContext<'_>,
    ) -> Result<Option<ExtraKvPayload<Self::ExtraKv>>> {
        (**self).extra_kv(state, ctx)
    }

    #[inline]
    fn handles_checkpoint(&self) -> bool {
        (**self).handles_checkpoint()
    }

    #[inline]
    fn checkpoint<F>(&mut self, state: S, ctx: &BlockHookContext<'_>, run_block: F) -> Result<S>
    where
        F: FnMut(S) -> Result<S>,
    {
        (**self).checkpoint(state, ctx, run_block)
    }

    #[inline]
    fn post_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPostResult<S>> {
        (**self).post_block(state, ctx)
    }

    #[inline]
    fn observe(&mut self, tap: BlockObservationTap<'_, S>) -> Result<()> {
        (**self).observe(tap)
    }

    #[inline]
    fn on_window_open(&mut self, group_index: usize, range: Range<usize>) -> Result<()> {
        (**self).on_window_open(group_index, range)
    }

    #[inline]
    fn on_window_evict(&mut self, group_index: usize, range: Range<usize>) {
        (**self).on_window_evict(group_index, range)
    }
}

/// Chain two [`BlockStackHooks`] implementations so orthogonal features (e.g. ControlNet
/// post-block residual + trajectory observer, or IP-Adapter + checkpointing) compose cleanly.
#[derive(Clone, Debug)]
pub struct CompositeBlockHooks<A, B> {
    pub first: A,
    pub second: B,
}

impl<A, B> CompositeBlockHooks<A, B> {
    pub fn new(first: A, second: B) -> Self {
        Self { first, second }
    }
}

impl<S, A, B> BlockStackHooks<S> for CompositeBlockHooks<A, B>
where
    A: BlockStackHooks<S>,
    B: BlockStackHooks<S>,
{
    type ExtraKv = (Option<A::ExtraKv>, Option<B::ExtraKv>);

    #[inline]
    fn is_inert(&self) -> bool {
        self.first.is_inert() && self.second.is_inert()
    }

    fn pre_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPreResult<S>> {
        match self.first.pre_block(state, ctx)? {
            BlockPreResult::Continue(next) => self.second.pre_block(next, ctx),
            BlockPreResult::SkipBlock(skipped) => Ok(BlockPreResult::SkipBlock(skipped)),
        }
    }

    fn perturb(
        &mut self,
        ctx: &BlockHookContext<'_>,
        policy_action: BlockPerturbationAction,
    ) -> BlockPerturbationAction {
        let a = self.first.perturb(ctx, policy_action);
        self.second.perturb(ctx, a)
    }

    fn extra_kv(
        &mut self,
        state: &S,
        ctx: &BlockHookContext<'_>,
    ) -> Result<Option<ExtraKvPayload<Self::ExtraKv>>> {
        let a = self.first.extra_kv(state, ctx)?;
        let b = self.second.extra_kv(state, ctx)?;
        if a.is_none() && b.is_none() {
            Ok(None)
        } else {
            Ok(Some(ExtraKvPayload::new(
                ctx.global_index,
                (a.map(|p| p.payload), b.map(|p| p.payload)),
            )))
        }
    }

    #[inline]
    fn handles_checkpoint(&self) -> bool {
        self.first.handles_checkpoint() || self.second.handles_checkpoint()
    }

    fn checkpoint<F>(&mut self, state: S, ctx: &BlockHookContext<'_>, mut run_block: F) -> Result<S>
    where
        F: FnMut(S) -> Result<S>,
    {
        let second = &mut self.second;
        self.first.checkpoint(state, ctx, move |inner_state| {
            second.checkpoint(inner_state, ctx, &mut run_block)
        })
    }

    fn post_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPostResult<S>> {
        let after_first = self.first.post_block(state, ctx)?.into_state();
        self.second.post_block(after_first, ctx)
    }

    fn observe(&mut self, tap: BlockObservationTap<'_, S>) -> Result<()> {
        self.first.observe(tap)?;
        self.second.observe(tap)
    }

    fn on_window_open(&mut self, group_index: usize, range: Range<usize>) -> Result<()> {
        self.first.on_window_open(group_index, range.clone())?;
        self.second.on_window_open(group_index, range)
    }

    fn on_window_evict(&mut self, group_index: usize, range: Range<usize>) {
        self.first.on_window_evict(group_index, range.clone());
        self.second.on_window_evict(group_index, range);
    }
}

/// Lightweight closure adapter for a `post_block` residual hook (e.g., ControlNet / PuLID / VACE).
pub struct PostBlockHook<F>(pub F);

impl<F> PostBlockHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for PostBlockHook<F>
where
    F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
{
    type ExtraKv = ();

    fn post_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPostResult<S>> {
        Ok(BlockPostResult::Continue((self.0)(state, ctx)?))
    }
}

/// Lightweight closure adapter for a `pre_block` mutation hook.
pub struct PreBlockHook<F>(pub F);

impl<F> PreBlockHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for PreBlockHook<F>
where
    F: FnMut(S, &BlockHookContext<'_>) -> Result<S>,
{
    type ExtraKv = ();

    fn pre_block(&mut self, state: S, ctx: &BlockHookContext<'_>) -> Result<BlockPreResult<S>> {
        Ok(BlockPreResult::Continue((self.0)(state, ctx)?))
    }
}

/// Lightweight closure adapter for an `observe` tap hook.
pub struct ObserveBlockHook<F>(pub F);

impl<F> ObserveBlockHook<F> {
    pub fn new<S>(f: F) -> Self
    where
        F: FnMut(BlockObservationTap<'_, S>) -> Result<()>,
    {
        Self(f)
    }
}

impl<S, F> BlockStackHooks<S> for ObserveBlockHook<F>
where
    F: FnMut(BlockObservationTap<'_, S>) -> Result<()>,
{
    type ExtraKv = ();

    fn observe(&mut self, tap: BlockObservationTap<'_, S>) -> Result<()> {
        (self.0)(tap)
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// BlockStack driver
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Source of blocks for unified [`BlockStack::run`] dispatch across resident and streamed modes.
pub enum BlockGroupSource<'a, Block, B, Load, Mat>
where
    B: BlockWindowBackend,
{
    /// All blocks for the group are already materialized in memory.
    Resident(&'a [Block]),
    /// Blocks are materialized on demand per residency window from `backend`.
    Streamed {
        backend: &'a mut B,
        load_block: Load,
        materialize_state: Mat,
    },
}

/// Backend-specific async block transfer / prefetch schedule consumed by
/// [`BlockStack::run_streamed_pipelined_into`].
///
/// Keeps stream and event ordering (for example, CUDA double-buffered H2D transfer streams and
/// pinned host staging) backend-specific while [`BlockStack`] remains the single owner of window
/// open/evict, cancellation, skip handling, perturbations, checkpointing, observations, and
/// diagnostic accounting.
pub trait BlockPrefetchSchedule {
    /// Opaque backend synchronization handle paired with a prefetched block.
    type Token;

    /// Materialize block `local_index` via `load` on the backend transfer path, returning a
    /// readiness token alongside the loaded block.
    fn prefetch_block<Block>(
        &mut self,
        local_index: usize,
        load: impl FnOnce() -> Result<Block>,
    ) -> Result<(Self::Token, Block)>;

    /// Ensure the prefetched block identified by `token` is visible to the compute path.
    fn wait_ready(&mut self, token: &Self::Token, local_index: usize) -> Result<()>;

    /// Record completion of compute work reading the block identified by `token`.
    fn record_compute_done(&mut self, token: &Self::Token) -> Result<()>;

    /// Order subsequent deallocation of the block identified by `token` behind its compute work.
    fn before_release_block(&mut self, token: &Self::Token) -> Result<()>;

    /// Finalize backend transfer resources after the traversal completes, cancels, or errors.
    /// `poisoned` is `true` on [`Error::ProviderPoisoned`] or [`Error::ProcessPoisoned`]
    /// (`PIPE-15`).
    fn finish(&mut self, poisoned: bool) -> Result<()>;
}

enum PreparedBlockStep<'a, S, BlkRef> {
    Skipped(S),
    Ready {
        state: S,
        ctx: BlockHookContext<'a>,
        block: BlkRef,
    },
}

/// Shared, tensor-free transformer block-stack execution driver (`SW-7007` / `COMP-3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockStack {
    layout: BlockStackLayout,
}

impl BlockStack {
    /// Construct and validate a [`BlockStack`] from its declarative [`BlockStackLayout`].
    pub fn new(layout: BlockStackLayout) -> Result<Self> {
        layout.validate()?;
        Ok(Self { layout })
    }

    /// Access the validated declarative layout.
    pub fn layout(&self) -> &BlockStackLayout {
        &self.layout
    }

    /// Run group `group_index` over resident `blocks`, returning `(output_state, diagnostics)`.
    ///
    /// When `hooks.is_inert()` and `!config.has_active_policies()` and
    /// `!config.residency.check_cancel_per_block`, executes the zero-overhead fast path (`AP3`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_resident<Block, S, H>(
        &self,
        group_index: usize,
        blocks: &[Block],
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        H: BlockStackHooks<S>,
    {
        let mut diag = BlockStackDiagnostics::default();
        let state = self.run_resident_into(
            group_index,
            blocks,
            config,
            cancel,
            init,
            hooks,
            &mut diag,
            run_block,
        )?;
        Ok((state, diag))
    }

    /// Run group `group_index` over resident `blocks`, accumulating diagnostics into `diag`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_resident_into<Block, S, H>(
        &self,
        group_index: usize,
        blocks: &[Block],
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        mut state: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        H: BlockStackHooks<S>,
    {
        let (group, group_offset) = self.group_and_offset(group_index)?;
        if blocks.len() != group.count {
            return Err(Error::Msg(format!(
                "BlockStack '{}' group '{}': expected {} resident blocks, got {}",
                self.layout.architecture_id,
                group.group_id,
                group.count,
                blocks.len()
            )));
        }
        let total_blocks = self.layout.total_blocks();

        // AP3 zero-overhead fast path: resident, inert hooks, no active policies.
        if hooks.is_inert() && !config.has_active_policies() {
            let check_cancel = config.residency.check_cancel_per_block;
            for (local_index, block) in blocks.iter().enumerate() {
                if check_cancel && cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let global_index = group_offset + local_index;
                let ctx = BlockHookContext {
                    group_index,
                    group_id: &group.group_id,
                    kind: &group.kind,
                    local_index,
                    global_index,
                    total_blocks,
                    window_range: None,
                    branch: config.active_branch,
                    branches: config.branches,
                    checkpoint: false,
                    perturbation: BlockPerturbationAction::None,
                };
                state = run_block(block, state, None, &ctx)?;
                diag.blocks_executed += 1;
            }
            return Ok(state);
        }

        for (local_index, block) in blocks.iter().enumerate() {
            if config.residency.check_cancel_per_block && cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            state = self.execute_single_block_with_loader(
                group_index,
                group,
                group_offset,
                total_blocks,
                local_index,
                None,
                config,
                state,
                hooks,
                diag,
                |_| Ok(block),
                &mut run_block,
            )?;
        }
        Ok(state)
    }

    /// Run group `group_index` in bounded residency windows via [`crate::block_window::run_windowed`],
    /// returning `(output_state, diagnostics)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed<B, Block, S, H>(
        &self,
        group_index: usize,
        backend: &mut B,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        load_block: impl FnMut(&mut B::View, usize) -> Result<Block>,
        materialize_state: impl Fn(&S) -> Result<()>,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        B: BlockWindowBackend,
        H: BlockStackHooks<S>,
    {
        let mut diag = BlockStackDiagnostics::default();
        let state = self.run_streamed_into(
            group_index,
            backend,
            config,
            cancel,
            init,
            hooks,
            &mut diag,
            load_block,
            materialize_state,
            run_block,
        )?;
        Ok((state, diag))
    }

    /// Run group `group_index` in bounded residency windows, accumulating diagnostics into `diag`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_into<B, Block, S, H>(
        &self,
        group_index: usize,
        backend: &mut B,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        mut load_block: impl FnMut(&mut B::View, usize) -> Result<Block>,
        materialize_state: impl Fn(&S) -> Result<()>,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        B: BlockWindowBackend,
        H: BlockStackHooks<S>,
    {
        let (group, group_offset) = self.group_and_offset(group_index)?;
        let requested_window = match config.residency.mode {
            BlockStreamMode::Windowed { window_size } => Some(window_size),
            BlockStreamMode::Resident => Some(group.count),
        };
        let plan = self
            .layout
            .block_plan_for_group(group_index, requested_window)?;
        let total_blocks = self.layout.total_blocks();

        let windows_opened = Cell::new(0u64);
        let evictions = Cell::new(0u64);
        let active_range: Cell<Option<(usize, usize)>> = Cell::new(None);
        let hooks_cell = RefCell::new(hooks);
        let diag_cell = RefCell::new(BlockStackDiagnostics::default());
        let evict_after_window = config.residency.evict_after_window;

        let mut instrumented = InstrumentedWindowBackend {
            inner: backend,
            group_index,
            evict_after_window,
            windows_opened: &windows_opened,
            evictions: &evictions,
            active_range: &active_range,
            hooks: &hooks_cell,
            _state: std::marker::PhantomData,
        };

        let outcome = run_windowed(
            &mut instrumented,
            &plan,
            cancel,
            init,
            |mut state, view, range| {
                active_range.set(Some((range.start, range.end)));
                hooks_cell
                    .borrow_mut()
                    .on_window_open(group_index, range.clone())?;
                for local_index in range.clone() {
                    if config.residency.check_cancel_per_block && cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let mut h = hooks_cell.borrow_mut();
                    let mut d = diag_cell.borrow_mut();
                    state = self.execute_single_block_with_loader(
                        group_index,
                        group,
                        group_offset,
                        total_blocks,
                        local_index,
                        Some((range.start, range.end)),
                        config,
                        state,
                        *h,
                        &mut d,
                        |diag| {
                            let block = load_block(view, local_index)?;
                            diag.blocks_materialized += 1;
                            Ok(block)
                        },
                        &mut run_block,
                    )?;
                }
                Ok(state)
            },
            materialize_state,
        );

        let mut recorded = diag_cell.into_inner();
        recorded.windows_opened += windows_opened.get();
        recorded.evictions += evictions.get();
        diag.merge(recorded);
        outcome
    }

    /// Run group `group_index` in bounded residency windows, materializing each full window
    /// (`Range<usize>`) at once via `load_window` before executing any block in that window.
    ///
    /// Preserves window-level batch materialization/validation invariants (e.g., SC-15792 where
    /// every block in the window must be live simultaneously and validated/synchronized once per
    /// window).
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_windows<B, Block, S, H>(
        &self,
        group_index: usize,
        backend: &mut B,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        load_window: impl FnMut(&mut B::View, Range<usize>) -> Result<Vec<Block>>,
        materialize_state: impl Fn(&S) -> Result<()>,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        B: BlockWindowBackend,
        H: BlockStackHooks<S>,
    {
        let mut diag = BlockStackDiagnostics::default();
        let state = self.run_streamed_windows_into(
            group_index,
            backend,
            config,
            cancel,
            init,
            hooks,
            &mut diag,
            load_window,
            materialize_state,
            run_block,
        )?;
        Ok((state, diag))
    }

    /// Run group `group_index` in bounded residency windows with batch window materialization,
    /// accumulating diagnostics into `diag`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_windows_into<B, Block, S, H>(
        &self,
        group_index: usize,
        backend: &mut B,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        mut load_window: impl FnMut(&mut B::View, Range<usize>) -> Result<Vec<Block>>,
        materialize_state: impl Fn(&S) -> Result<()>,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        B: BlockWindowBackend,
        H: BlockStackHooks<S>,
    {
        let (group, group_offset) = self.group_and_offset(group_index)?;
        let requested_window = match config.residency.mode {
            BlockStreamMode::Windowed { window_size } => Some(window_size),
            BlockStreamMode::Resident => Some(group.count),
        };
        let plan = self
            .layout
            .block_plan_for_group(group_index, requested_window)?;
        let total_blocks = self.layout.total_blocks();

        let windows_opened = Cell::new(0u64);
        let evictions = Cell::new(0u64);
        let active_range: Cell<Option<(usize, usize)>> = Cell::new(None);
        let hooks_cell = RefCell::new(hooks);
        let diag_cell = RefCell::new(BlockStackDiagnostics::default());
        let evict_after_window = config.residency.evict_after_window;

        let mut instrumented = InstrumentedWindowBackend {
            inner: backend,
            group_index,
            evict_after_window,
            windows_opened: &windows_opened,
            evictions: &evictions,
            active_range: &active_range,
            hooks: &hooks_cell,
            _state: std::marker::PhantomData,
        };

        let outcome = run_windowed(
            &mut instrumented,
            &plan,
            cancel,
            init,
            |mut state, view, range| {
                active_range.set(Some((range.start, range.end)));
                hooks_cell
                    .borrow_mut()
                    .on_window_open(group_index, range.clone())?;
                let blocks = load_window(view, range.clone())?;
                if blocks.len() != range.len() {
                    return Err(Error::Msg(format!(
                        "BlockStack '{}' group '{}': window {:?} expected {} blocks, got {}",
                        self.layout.architecture_id,
                        group.group_id,
                        range,
                        range.len(),
                        blocks.len()
                    )));
                }
                diag_cell.borrow_mut().blocks_materialized += blocks.len() as u64;
                for (offset, block) in blocks.iter().enumerate() {
                    if config.residency.check_cancel_per_block && cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let local_index = range.start + offset;
                    let mut h = hooks_cell.borrow_mut();
                    let mut d = diag_cell.borrow_mut();
                    state = self.execute_single_block_with_loader(
                        group_index,
                        group,
                        group_offset,
                        total_blocks,
                        local_index,
                        Some((range.start, range.end)),
                        config,
                        state,
                        *h,
                        &mut d,
                        |_| Ok(block),
                        &mut run_block,
                    )?;
                }
                Ok(state)
            },
            materialize_state,
        );

        let mut recorded = diag_cell.into_inner();
        recorded.windows_opened += windows_opened.get();
        recorded.evictions += evictions.get();
        diag.merge(recorded);
        outcome
    }

    /// Unified entry point dispatching between [`BlockStreamMode::Resident`] and
    /// [`BlockStreamMode::Windowed`] according to `config.residency.mode` and `source`.
    #[allow(clippy::too_many_arguments)]
    pub fn run<B, Block, S, H, Load, Mat>(
        &self,
        group_index: usize,
        source: BlockGroupSource<'_, Block, B, Load, Mat>,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, BlockStackDiagnostics)>
    where
        B: BlockWindowBackend,
        H: BlockStackHooks<S>,
        Load: FnMut(&mut B::View, usize) -> Result<Block>,
        Mat: Fn(&S) -> Result<()>,
    {
        match (config.residency.mode, source) {
            (BlockStreamMode::Resident, BlockGroupSource::Resident(blocks)) => {
                self.run_resident(group_index, blocks, config, cancel, init, hooks, run_block)
            }
            (
                BlockStreamMode::Windowed { .. },
                BlockGroupSource::Streamed {
                    backend,
                    load_block,
                    materialize_state,
                },
            )
            | (
                BlockStreamMode::Resident,
                BlockGroupSource::Streamed {
                    backend,
                    load_block,
                    materialize_state,
                },
            ) => self.run_streamed(
                group_index,
                backend,
                config,
                cancel,
                init,
                hooks,
                load_block,
                materialize_state,
                run_block,
            ),
            (BlockStreamMode::Windowed { .. }, BlockGroupSource::Resident(_)) => {
                Err(Error::Unsupported(format!(
                    "BlockStack '{}': windowed streaming requested on a resident-only block source",
                    self.layout.architecture_id
                )))
            }
        }
    }

    /// Run group `group_index` in bounded residency windows using a backend-specific
    /// [`BlockPrefetchSchedule`] to overlap block `i+1`'s transfer with block `i`'s compute while
    /// preserving the single shared [`BlockStack`] hook, skip, perturbation, checkpoint,
    /// observation, window-eviction, cancellation, and diagnostic contracts.
    #[allow(clippy::too_many_arguments)]
    pub fn run_streamed_pipelined_into<B, Block, S, H, P>(
        &self,
        group_index: usize,
        backend: &mut B,
        config: &BlockStackConfig,
        cancel: &CancelFlag,
        init: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        schedule: &mut P,
        mut load_block: impl FnMut(&mut B::View, usize) -> Result<Block>,
        mut run_block: impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        B: BlockWindowBackend,
        H: BlockStackHooks<S>,
        P: BlockPrefetchSchedule,
    {
        struct ActiveWindow<V> {
            range: Range<usize>,
            view: V,
        }

        struct PipelinedBlock<'a, Block, Token> {
            ctx: BlockHookContext<'a>,
            token: Token,
            block: Block,
            is_window_end: bool,
        }

        type NextPipelined<'a, S, Block, Token> =
            Result<(S, Option<PipelinedBlock<'a, Block, Token>>)>;

        let (group, group_offset) = self.group_and_offset(group_index)?;
        let requested_window = match config.residency.mode {
            BlockStreamMode::Windowed { window_size } => Some(window_size),
            BlockStreamMode::Resident => Some(group.count),
        };
        let plan = self
            .layout
            .block_plan_for_group(group_index, requested_window)?;
        let total_blocks = self.layout.total_blocks();
        let window_len = plan.window();
        let evict_after_window = config.residency.evict_after_window;

        let mut recorded = BlockStackDiagnostics::default();
        let mut active_window: Option<ActiveWindow<B::View>> = None;

        let evict_window = |active: &mut Option<ActiveWindow<B::View>>,
                            backend: &B,
                            hooks: &mut H,
                            recorded: &mut BlockStackDiagnostics| {
            if let Some(win) = active.take() {
                drop(win.view);
                backend.release();
                if evict_after_window {
                    recorded.evictions += 1;
                    hooks.on_window_evict(group_index, win.range);
                }
            }
        };

        let mut prepare_next = |mut state: S,
                                cursor: &mut usize,
                                active_window: &mut Option<ActiveWindow<B::View>>,
                                backend: &mut B,
                                hooks: &mut H,
                                recorded: &mut BlockStackDiagnostics,
                                schedule: &mut P|
         -> NextPipelined<'_, S, Block, P::Token> {
            while *cursor < group.count {
                let local_index = *cursor;
                let win_start = (local_index / window_len) * window_len;
                let win_end = (win_start + window_len).min(group.count);
                let win_range = win_start..win_end;

                if local_index == win_start {
                    if cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let view = backend.open_view()?;
                    recorded.windows_opened += 1;
                    *active_window = Some(ActiveWindow {
                        range: win_range.clone(),
                        view,
                    });
                    hooks.on_window_open(group_index, win_range.clone())?;
                }

                if config.residency.check_cancel_per_block && cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }

                match self.prepare_block_step(
                    group_index,
                    group,
                    group_offset,
                    total_blocks,
                    local_index,
                    Some((win_range.start, win_range.end)),
                    config,
                    state,
                    hooks,
                    recorded,
                    |diag| {
                        let view = &mut active_window
                            .as_mut()
                            .expect("active window open before block load")
                            .view;
                        let pair = schedule
                            .prefetch_block(local_index, || load_block(view, local_index))?;
                        diag.blocks_materialized += 1;
                        Ok(pair)
                    },
                )? {
                    PreparedBlockStep::Skipped(skipped) => {
                        *cursor += 1;
                        if local_index + 1 == win_end {
                            evict_window(active_window, backend, hooks, recorded);
                        }
                        state = skipped;
                    }
                    PreparedBlockStep::Ready {
                        state: ready_state,
                        ctx,
                        block: (token, block),
                    } => {
                        *cursor += 1;
                        return Ok((
                            ready_state,
                            Some(PipelinedBlock {
                                ctx,
                                token,
                                block,
                                is_window_end: local_index + 1 == win_end,
                            }),
                        ));
                    }
                }
            }
            Ok((state, None))
        };

        let is_poisoned_err =
            |err: &Error| matches!(err, Error::ProviderPoisoned(_) | Error::ProcessPoisoned(_));

        let outcome: Result<S> = (|| {
            let mut cursor = 0usize;
            let (mut state, mut current) = prepare_next(
                init,
                &mut cursor,
                &mut active_window,
                backend,
                hooks,
                &mut recorded,
                schedule,
            )?;

            while let Some(cur) = current.take() {
                schedule.wait_ready(&cur.token, cur.ctx.local_index)?;

                let step_outcome = self.execute_prepared_block_step(
                    config,
                    cur.ctx,
                    &cur.block,
                    state,
                    hooks,
                    &mut recorded,
                    &mut run_block,
                );

                let (post_state, extra_kv) = match step_outcome {
                    Ok(pair) => pair,
                    Err(err) => {
                        if !is_poisoned_err(&err) {
                            let _ = schedule.record_compute_done(&cur.token);
                            let _ = schedule.before_release_block(&cur.token);
                        }
                        drop(cur);
                        return Err(err);
                    }
                };
                state = post_state;

                // Record compute completion immediately after step 7 (`observe`) and BEFORE
                // prefetching block `i+1` so transfer overlaps compute.
                schedule.record_compute_done(&cur.token)?;

                // Evict the finished window's view BEFORE opening the next window's view while
                // keeping `cur.block` alive across the upcoming prefetch of block `i+1`.
                if cur.is_window_end {
                    evict_window(&mut active_window, backend, hooks, &mut recorded);
                }

                // Overlap prefetch of the next block with compute of `cur.block`.
                let next_outcome = prepare_next(
                    state,
                    &mut cursor,
                    &mut active_window,
                    backend,
                    hooks,
                    &mut recorded,
                    schedule,
                );

                match next_outcome {
                    Ok((next_state, next)) => {
                        state = next_state;
                        current = next;

                        // Order block release behind compute completion BEFORE dropping `cur.block`
                        // (including for the final block when `next` is `None`).
                        let release_res = schedule.before_release_block(&cur.token);
                        drop(extra_kv);
                        drop(cur);
                        release_res?;
                    }
                    Err(err) => {
                        if !is_poisoned_err(&err) {
                            let _ = schedule.before_release_block(&cur.token);
                        }
                        drop(extra_kv);
                        drop(cur);
                        return Err(err);
                    }
                }
            }

            Ok(state)
        })();

        // Ensure any still-open window view is dropped and evicted on error/cancel paths.
        evict_window(&mut active_window, backend, hooks, &mut recorded);
        diag.merge(recorded);
        let poisoned = outcome.as_ref().err().is_some_and(is_poisoned_err);
        let finished = schedule.finish(poisoned);
        match (outcome, finished) {
            (Ok(state), Ok(())) => Ok(state),
            (Ok(_), Err(finish_err)) => Err(finish_err),
            (Err(primary), _) => Err(primary),
        }
    }

    fn group_and_offset(&self, group_index: usize) -> Result<(&BlockGroupLayout, usize)> {
        let group = self.layout.groups.get(group_index).ok_or_else(|| {
            Error::Msg(format!(
                "BlockStack '{}': group_index {group_index} out of range (len={})",
                self.layout.architecture_id,
                self.layout.groups.len()
            ))
        })?;
        let offset = self
            .layout
            .group_offset(group_index)
            .expect("group_index checked above");
        Ok((group, offset))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_block_step<'a, BlkRef, S, H>(
        &self,
        group_index: usize,
        group: &'a BlockGroupLayout,
        group_offset: usize,
        total_blocks: usize,
        local_index: usize,
        window_range: Option<(usize, usize)>,
        config: &BlockStackConfig,
        state: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        load_block: impl FnOnce(&mut BlockStackDiagnostics) -> Result<BlkRef>,
    ) -> Result<PreparedBlockStep<'a, S, BlkRef>>
    where
        H: BlockStackHooks<S>,
    {
        let global_index = group_offset + local_index;
        let checkpoint = config.checkpoint.should_checkpoint(global_index);
        let policy_action = config
            .perturbation
            .action_for(global_index, config.active_branch);

        let mut ctx = BlockHookContext {
            group_index,
            group_id: &group.group_id,
            kind: &group.kind,
            local_index,
            global_index,
            total_blocks,
            window_range,
            branch: config.active_branch,
            branches: config.branches,
            checkpoint,
            perturbation: policy_action,
        };

        // 1. pre_block (evaluated before weight materialization so SkipBlock skips loading)
        let state = match hooks.pre_block(state, &ctx)? {
            BlockPreResult::Continue(s) => s,
            BlockPreResult::SkipBlock(skipped) => {
                if config.observation.should_observe(global_index) {
                    hooks.observe(BlockObservationTap {
                        ctx,
                        state: &skipped,
                    })?;
                    diag.observations_emitted += 1;
                }
                return Ok(PreparedBlockStep::Skipped(skipped));
            }
        };

        // 2. perturb (evaluated before weight materialization so SkipBlock skips loading)
        let effective_perturbation = hooks.perturb(&ctx, policy_action);
        ctx.perturbation = effective_perturbation;
        if effective_perturbation.is_active() {
            diag.perturbations_applied += 1;
        }
        if effective_perturbation == BlockPerturbationAction::SkipBlock {
            if config.observation.should_observe(global_index) {
                hooks.observe(BlockObservationTap { ctx, state: &state })?;
                diag.observations_emitted += 1;
            }
            return Ok(PreparedBlockStep::Skipped(state));
        }

        // 3. materialize/resolve block weights only after pre_block & perturb permit execution
        let block = load_block(diag)?;

        Ok(PreparedBlockStep::Ready { state, ctx, block })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_prepared_block_step<Block, S, H>(
        &self,
        config: &BlockStackConfig,
        ctx: BlockHookContext<'_>,
        block: &Block,
        state: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        run_block: &mut impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<(S, Option<ExtraKvPayload<H::ExtraKv>>)>
    where
        H: BlockStackHooks<S>,
    {
        // 4. extra_kv
        let extra_kv = hooks.extra_kv(&state, &ctx)?;
        if extra_kv.is_some() {
            diag.extra_kv_injections += 1;
        }

        // 5. run_block (with optional checkpoint boundary; extra_kv borrowed so FnMut recomputes)
        let state = if ctx.checkpoint {
            if hooks.handles_checkpoint() {
                diag.checkpoints_applied += 1;
            }
            hooks.checkpoint(state, &ctx, |inner| {
                run_block(block, inner, extra_kv.as_ref(), &ctx)
            })?
        } else {
            run_block(block, state, extra_kv.as_ref(), &ctx)?
        };
        diag.blocks_executed += 1;

        // 6. post_block
        let state = hooks.post_block(state, &ctx)?.into_state();

        // 7. observe
        if config.observation.should_observe(ctx.global_index) {
            hooks.observe(BlockObservationTap { ctx, state: &state })?;
            diag.observations_emitted += 1;
        }

        Ok((state, extra_kv))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_single_block_with_loader<Block, BlkRef, S, H>(
        &self,
        group_index: usize,
        group: &BlockGroupLayout,
        group_offset: usize,
        total_blocks: usize,
        local_index: usize,
        window_range: Option<(usize, usize)>,
        config: &BlockStackConfig,
        state: S,
        hooks: &mut H,
        diag: &mut BlockStackDiagnostics,
        load_block: impl FnOnce(&mut BlockStackDiagnostics) -> Result<BlkRef>,
        run_block: &mut impl FnMut(
            &Block,
            S,
            Option<&ExtraKvPayload<H::ExtraKv>>,
            &BlockHookContext<'_>,
        ) -> Result<S>,
    ) -> Result<S>
    where
        BlkRef: std::borrow::Borrow<Block>,
        H: BlockStackHooks<S>,
    {
        match self.prepare_block_step(
            group_index,
            group,
            group_offset,
            total_blocks,
            local_index,
            window_range,
            config,
            state,
            hooks,
            diag,
            load_block,
        )? {
            PreparedBlockStep::Skipped(skipped) => Ok(skipped),
            PreparedBlockStep::Ready {
                state,
                ctx,
                block: block_ref,
            } => {
                let (state, _extra_kv) = self.execute_prepared_block_step(
                    config,
                    ctx,
                    block_ref.borrow(),
                    state,
                    hooks,
                    diag,
                    run_block,
                )?;
                Ok(state)
            }
        }
    }
}

struct InstrumentedWindowBackend<'a, 'h, B, S, H>
where
    B: BlockWindowBackend,
    H: BlockStackHooks<S>,
{
    inner: &'a mut B,
    group_index: usize,
    evict_after_window: bool,
    windows_opened: &'a Cell<u64>,
    evictions: &'a Cell<u64>,
    active_range: &'a Cell<Option<(usize, usize)>>,
    hooks: &'a RefCell<&'h mut H>,
    _state: std::marker::PhantomData<fn() -> S>,
}

impl<B, S, H> BlockWindowBackend for InstrumentedWindowBackend<'_, '_, B, S, H>
where
    B: BlockWindowBackend,
    H: BlockStackHooks<S>,
{
    type View = B::View;

    fn open_view(&mut self) -> Result<Self::View> {
        let view = self.inner.open_view()?;
        self.windows_opened.set(self.windows_opened.get() + 1);
        Ok(view)
    }

    fn release(&self) {
        let evicted = self.active_range.take();
        if self.evict_after_window {
            self.inner.release();
            if let Some((start, end)) = evicted {
                self.evictions.set(self.evictions.get() + 1);
                self.hooks
                    .borrow_mut()
                    .on_window_evict(self.group_index, start..end);
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// R4 Window-Transfer & Retained-Workspace Pricing (SW-7009 / MEM-1 / AC1)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Structural input for pricing an R4 [`BlockStack`] windowed traversal (`SW-7009` / `MEM-1`).
///
/// Captures root residency, per-block weight sizes (from [`crate::weight_plan::WeightPlan`] or
/// [`crate::StreamedWeightFacts`]), window size, per-window adapter residency, retained
/// workspaces (e.g., AdaLN precompute tables, Q/K precondition tiles, FFN scratch, FP8 scratch,
/// VEDA workspace, 32 MiB cuBLAS workspace), and pass/step count so host-to-device window
/// transfers and peak device residency are priced from one shared formula.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockWindowPricingInput<'a> {
    /// Bytes permanently resident outside the block stack (root projections, refiner, norms, heads).
    pub resident_root_bytes: u64,
    /// Resident weight bytes of each block in execution order (`0..n_blocks`).
    pub per_block_weight_bytes: &'a [u64],
    /// Number of consecutive blocks materialized per aligned [`BlockPlan`] window (`1..=n_blocks`).
    pub window_size: usize,
    /// Peak adapter weight/factor bytes resident alongside one window (0 if unadapted).
    pub adapter_window_bytes: u64,
    /// Total adapter bytes transferred across one full traversal of the stack (0 if unadapted).
    pub adapter_transfer_bytes_per_pass: u64,
    /// Retained workspace bytes coexisting with the active window (AdaLN tables, attention/FFN
    /// scratch, FP8 staging, VEDA workspace, cuBLAS workspace, etc.).
    pub retained_workspace_bytes: u64,
    /// Number of full stack passes executed in the request (`1` for a text encoder, `steps` for a DiT).
    pub transfer_passes: u64,
}

/// Complete structural R4 window-transfer and retained-workspace pricing receipt (`SW-7009` / `AC1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockWindowPricing {
    pub block_count: usize,
    pub window_size: usize,
    pub windows_per_pass: usize,
    pub resident_root_bytes: u64,
    pub peak_window_weight_bytes: u64,
    pub total_block_weight_bytes: u64,
    pub adapter_window_bytes: u64,
    pub retained_workspace_bytes: u64,
    /// Bytes transferred into the active residency window during one traversal of the block stack.
    pub host_to_device_transfer_bytes_per_pass: u64,
    /// Total bytes transferred across `transfer_passes` traversals (`0` when fully resident).
    pub total_host_to_device_transfer_bytes: u64,
    /// Peak device residency (`resident_root + peak_window_weight + adapter_window + retained_workspace`).
    pub peak_device_residency_bytes: u64,
    /// Weight bytes saved vs keeping the entire block stack resident at once.
    pub saved_weight_bytes_vs_resident: u64,
    /// Whether this plan actually windows the stack (`window_size < block_count`).
    pub streams_windows: bool,
}

/// Compute exact R4 block-window transfer and retained-workspace bytes using the shared
/// [`BlockPlan`] window partition (`SW-7009` / `MEM-1`).
pub fn price_block_window_residency(
    input: &BlockWindowPricingInput<'_>,
) -> Result<BlockWindowPricing> {
    let block_count = input.per_block_weight_bytes.len();
    if block_count == 0 {
        return Err(Error::Msg(
            "R4 block-window pricing requires at least one block".into(),
        ));
    }
    if input.window_size == 0 || input.window_size > block_count {
        return Err(Error::Msg(format!(
            "R4 block-window pricing: window_size {} outside legal range 1..={block_count}",
            input.window_size
        )));
    }
    let plan = BlockPlan::new(block_count, input.window_size)?;
    let mut total_block_weight_bytes = 0u64;
    for &b in input.per_block_weight_bytes {
        total_block_weight_bytes = total_block_weight_bytes.checked_add(b).ok_or_else(|| {
            Error::Msg("R4 block-window pricing: block weight sum overflow".into())
        })?;
    }
    let mut peak_window_weight_bytes = 0u64;
    let mut windows_per_pass = 0usize;
    for range in plan.windows() {
        windows_per_pass += 1;
        let mut window_bytes = 0u64;
        for &b in &input.per_block_weight_bytes[range] {
            window_bytes = window_bytes.checked_add(b).ok_or_else(|| {
                Error::Msg("R4 block-window pricing: window weight sum overflow".into())
            })?;
        }
        peak_window_weight_bytes = peak_window_weight_bytes.max(window_bytes);
    }
    let streams_windows = input.window_size < block_count;
    let host_to_device_transfer_bytes_per_pass = if streams_windows {
        total_block_weight_bytes
            .checked_add(input.adapter_transfer_bytes_per_pass)
            .ok_or_else(|| {
                Error::Msg("R4 block-window pricing: per-pass transfer bytes overflow".into())
            })?
    } else {
        0
    };
    let total_host_to_device_transfer_bytes = host_to_device_transfer_bytes_per_pass
        .checked_mul(input.transfer_passes)
        .ok_or_else(|| {
            Error::Msg("R4 block-window pricing: total transfer bytes overflow".into())
        })?;

    let peak_device_residency_bytes = input
        .resident_root_bytes
        .checked_add(peak_window_weight_bytes)
        .and_then(|v| v.checked_add(input.adapter_window_bytes))
        .and_then(|v| v.checked_add(input.retained_workspace_bytes))
        .ok_or_else(|| Error::Msg("R4 block-window pricing: peak residency overflow".into()))?;
    let saved_weight_bytes_vs_resident =
        total_block_weight_bytes.saturating_sub(peak_window_weight_bytes);

    Ok(BlockWindowPricing {
        block_count,
        window_size: input.window_size,
        windows_per_pass,
        resident_root_bytes: input.resident_root_bytes,
        peak_window_weight_bytes,
        total_block_weight_bytes,
        adapter_window_bytes: input.adapter_window_bytes,
        retained_workspace_bytes: input.retained_workspace_bytes,
        host_to_device_transfer_bytes_per_pass,
        total_host_to_device_transfer_bytes,
        peak_device_residency_bytes,
        saved_weight_bytes_vs_resident,
        streams_windows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_plan::{
        ComponentPlan, ComponentTier, DtypePolicy, KeyRules, QuantPredicate, SourceDialect,
        WeightExpectation,
    };

    #[derive(Default)]
    struct SharedRecorder {
        log: Vec<String>,
        live_views: usize,
        peak_views: usize,
        opens: usize,
        releases: usize,
    }

    struct RecordingView(std::rc::Rc<RefCell<SharedRecorder>>);

    impl Drop for RecordingView {
        fn drop(&mut self) {
            let mut rec = self.0.borrow_mut();
            rec.live_views -= 1;
            rec.log.push("drop_view".into());
        }
    }

    #[derive(Default)]
    struct RecordingWindowBackend {
        rec: std::rc::Rc<RefCell<SharedRecorder>>,
    }

    impl BlockWindowBackend for RecordingWindowBackend {
        type View = RecordingView;

        fn open_view(&mut self) -> Result<RecordingView> {
            {
                let mut rec = self.rec.borrow_mut();
                rec.opens += 1;
                rec.live_views += 1;
                rec.peak_views = rec.peak_views.max(rec.live_views);
                rec.log.push("open_view".into());
            }
            Ok(RecordingView(std::rc::Rc::clone(&self.rec)))
        }

        fn release(&self) {
            let mut rec = self.rec.borrow_mut();
            rec.releases += 1;
            rec.log.push("release".into());
        }
    }

    struct FullTraceHooks {
        log: std::rc::Rc<RefCell<SharedRecorder>>,
        inject_kv_on: Vec<usize>,
    }

    impl BlockStackHooks<i64> for FullTraceHooks {
        type ExtraKv = i64;

        fn pre_block(
            &mut self,
            state: i64,
            ctx: &BlockHookContext<'_>,
        ) -> Result<BlockPreResult<i64>> {
            self.log
                .borrow_mut()
                .log
                .push(format!("pre_block:{}", ctx.global_index));
            Ok(BlockPreResult::Continue(state + 1))
        }

        fn perturb(
            &mut self,
            ctx: &BlockHookContext<'_>,
            policy_action: BlockPerturbationAction,
        ) -> BlockPerturbationAction {
            self.log
                .borrow_mut()
                .log
                .push(format!("perturb:{}:{:?}", ctx.global_index, policy_action));
            policy_action
        }

        fn extra_kv(
            &mut self,
            _state: &i64,
            ctx: &BlockHookContext<'_>,
        ) -> Result<Option<ExtraKvPayload<i64>>> {
            self.log
                .borrow_mut()
                .log
                .push(format!("extra_kv:{}", ctx.global_index));
            if self.inject_kv_on.contains(&ctx.global_index) {
                Ok(Some(ExtraKvPayload::new(ctx.global_index, 100)))
            } else {
                Ok(None)
            }
        }

        fn handles_checkpoint(&self) -> bool {
            true
        }

        fn checkpoint<F>(
            &mut self,
            state: i64,
            ctx: &BlockHookContext<'_>,
            mut run_block: F,
        ) -> Result<i64>
        where
            F: FnMut(i64) -> Result<i64>,
        {
            self.log
                .borrow_mut()
                .log
                .push(format!("checkpoint_enter:{}", ctx.global_index));
            let out = run_block(state)?;
            self.log
                .borrow_mut()
                .log
                .push(format!("checkpoint_exit:{}", ctx.global_index));
            Ok(out)
        }

        fn post_block(
            &mut self,
            state: i64,
            ctx: &BlockHookContext<'_>,
        ) -> Result<BlockPostResult<i64>> {
            self.log
                .borrow_mut()
                .log
                .push(format!("post_block:{}", ctx.global_index));
            Ok(BlockPostResult::Continue(state + 10))
        }

        fn observe(&mut self, tap: BlockObservationTap<'_, i64>) -> Result<()> {
            self.log
                .borrow_mut()
                .log
                .push(format!("observe:{}:{}", tap.ctx.global_index, tap.state));
            Ok(())
        }

        fn on_window_open(&mut self, group_index: usize, range: Range<usize>) -> Result<()> {
            self.log.borrow_mut().log.push(format!(
                "on_window_open:{}:{}..{}",
                group_index, range.start, range.end
            ));
            Ok(())
        }

        fn on_window_evict(&mut self, group_index: usize, range: Range<usize>) {
            self.log.borrow_mut().log.push(format!(
                "on_window_evict:{}:{}..{}",
                group_index, range.start, range.end
            ));
        }
    }

    #[test]
    fn layout_validation_and_multi_group_indexing() {
        let layout = BlockStackLayout::mmdit(
            "flux1",
            "transformer_blocks.",
            19,
            "single_transformer_blocks.",
            38,
            true,
        );
        layout.validate().unwrap();
        assert_eq!(layout.total_blocks(), 57);
        assert!(layout.is_streamable());
        assert_eq!(layout.group_offset(0), Some(0));
        assert_eq!(layout.group_offset(1), Some(19));
        assert_eq!(layout.group_range(0), Some(0..19));
        assert_eq!(layout.group_range(1), Some(19..57));
        assert_eq!(layout.group_index("single_blocks"), Some(1));

        let loc0 = layout.locate(0).unwrap();
        assert_eq!(loc0.group_id, "double_blocks");
        assert_eq!(loc0.local_index, 0);
        assert_eq!(loc0.global_index, 0);

        let loc19 = layout.locate(19).unwrap();
        assert_eq!(loc19.group_id, "single_blocks");
        assert_eq!(loc19.local_index, 0);
        assert_eq!(loc19.global_index, 19);
        assert_eq!(
            layout.groups[1].block_key_prefix(loc19.local_index),
            "single_transformer_blocks.0"
        );
        assert!(layout.locate(57).is_none());

        // Reject degenerate layouts.
        assert!(BlockStackLayout::new("", vec![]).validate().is_err());
        assert!(BlockStackLayout::new("flux1", vec![]).validate().is_err());
        assert!(BlockStackLayout::single_group(
            "bad",
            BlockGroupLayout::new("g", "p.", BlockGroupKind::SingleStream, 0),
        )
        .validate()
        .is_err());
        assert!(BlockStackLayout::new(
            "dup",
            vec![
                BlockGroupLayout::new("g", "p.", BlockGroupKind::SingleStream, 2),
                BlockGroupLayout::new("g", "q.", BlockGroupKind::SingleStream, 2),
            ],
        )
        .validate()
        .is_err());
    }

    #[test]
    fn layout_derives_directly_from_weight_plan_component() {
        let comp = ComponentPlan {
            component_id: "transformer".into(),
            required: true,
            subdir: Some("transformer".into()),
            accepted_dialects: vec![SourceDialect::Diffusers],
            key_rules: KeyRules::identity("id"),
            layout_rules: vec![],
            dtype_policy: DtypePolicy::default(),
            quant_predicate: QuantPredicate::disabled(),
            tier: ComponentTier::default(),
            block_layout: BlockLayout::IndexedBlocks {
                prefix: "transformer_blocks.".into(),
                count: 28,
                streamable: true,
            },
            expectations: WeightExpectation::default(),
        };
        let layout = BlockStackLayout::from_weight_plan_component(
            "krea_2",
            &comp,
            BlockGroupKind::SingleStream,
        )
        .unwrap();
        assert_eq!(layout.total_blocks(), 28);
        assert!(layout.is_streamable());
        assert_eq!(layout.groups[0].block_key_prefix(5), "transformer_blocks.5");
    }

    #[test]
    fn exact_hook_execution_order_streamed_with_all_hooks() {
        let layout = BlockStackLayout::single_group(
            "test_dit",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 3)
                .with_streamable(true)
                .with_checkpoint(true)
                .with_perturbation(true),
        );
        let stack = BlockStack::new(layout).unwrap();
        let mut backend = RecordingWindowBackend::default();
        let rec = std::rc::Rc::clone(&backend.rec);
        let mut hooks = FullTraceHooks {
            log: std::rc::Rc::clone(&rec),
            inject_kv_on: vec![1],
        };
        let config = BlockStackConfig::windowed(2)
            .with_checkpoint(BlockCheckpointPolicy::Layers(vec![1]))
            .with_perturbation(BlockPerturbationPolicy::pag_layers(
                &[1],
                32,
                BranchSet::PAG,
            ))
            .with_branch(BranchKind::Pag)
            .with_observation(BlockObservationPolicy::Layers(vec![0, 2]));
        let cancel = CancelFlag::default();

        let mat_rec = std::rc::Rc::clone(&rec);
        let run_rec = std::rc::Rc::clone(&rec);
        let (out, diag) = stack
            .run_streamed(
                0,
                &mut backend,
                &config,
                &cancel,
                0i64,
                &mut hooks,
                |_view, idx| Ok(idx as i64),
                move |_state| {
                    mat_rec.borrow_mut().log.push("materialize".into());
                    Ok(())
                },
                move |block, state, extra_kv, ctx| {
                    run_rec.borrow_mut().log.push(format!(
                        "run_block:{}:kv={}",
                        ctx.global_index,
                        extra_kv.is_some()
                    ));
                    let bonus = extra_kv.map_or(0, |kv| kv.payload);
                    Ok(state + *block + bonus)
                },
            )
            .unwrap();

        // Each block adds: pre (+1) + block_idx (0, 1, 2) + kv (100 on block 1) + post (+10)
        // = 3 + 3 + 100 + 30 = 136
        assert_eq!(out, 136);
        assert_eq!(diag.blocks_executed, 3);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.blocks_materialized, 3);
        assert_eq!(diag.evictions, 2);
        assert_eq!(diag.checkpoints_applied, 1);
        assert_eq!(diag.perturbations_applied, 1);
        assert_eq!(diag.observations_emitted, 2);
        assert_eq!(diag.extra_kv_injections, 1);
        assert_eq!(rec.borrow().live_views, 0);
        assert_eq!(rec.borrow().peak_views, 1);

        let expected = vec![
            "open_view",
            "on_window_open:0:0..2",
            "pre_block:0",
            "perturb:0:None",
            "extra_kv:0",
            "run_block:0:kv=false",
            "post_block:0",
            "observe:0:11",
            "pre_block:1",
            "perturb:1:Attention(PagPrefix { prefix_len: 32 })",
            "extra_kv:1",
            "checkpoint_enter:1",
            "run_block:1:kv=true",
            "checkpoint_exit:1",
            "post_block:1",
            "materialize",
            "drop_view",
            "release",
            "on_window_evict:0:0..2",
            "open_view",
            "on_window_open:0:2..3",
            "pre_block:2",
            "perturb:2:None",
            "extra_kv:2",
            "run_block:2:kv=false",
            "post_block:2",
            "observe:2:136",
            "materialize",
            "drop_view",
            "release",
            "on_window_evict:0:2..3",
        ];
        assert_eq!(rec.borrow().log, expected);
    }

    #[test]
    fn cancellation_mid_window_and_error_always_evict_and_release() {
        let layout = BlockStackLayout::single_group(
            "test_cancel",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 6)
                .with_streamable(true),
        );
        let stack = BlockStack::new(layout).unwrap();

        // 1. Mid-window cancellation
        let mut backend = RecordingWindowBackend::default();
        let rec = std::rc::Rc::clone(&backend.rec);
        let cancel = CancelFlag::default();
        let cancel_clone = cancel.clone();
        let mut diag = BlockStackDiagnostics::default();
        let err = stack
            .run_streamed_into(
                0,
                &mut backend,
                &BlockStackConfig::windowed(3),
                &cancel,
                0usize,
                &mut NoopBlockHooks,
                &mut diag,
                |_view, idx| Ok(idx),
                |_| Ok(()),
                |_block, state, _kv, ctx| {
                    if ctx.local_index == 1 {
                        cancel_clone.cancel();
                    }
                    Ok(state + 1)
                },
            )
            .unwrap_err();
        assert!(matches!(err, Error::Canceled));
        assert_eq!(
            rec.borrow().live_views,
            0,
            "view must drop on mid-window cancel"
        );
        assert_eq!(
            rec.borrow().releases,
            1,
            "release must run on mid-window cancel"
        );
        assert_eq!(diag.blocks_executed, 2);
        assert_eq!(diag.evictions, 1);

        // 2. Execution error mid-window
        let mut backend2 = RecordingWindowBackend::default();
        let rec2 = std::rc::Rc::clone(&backend2.rec);
        let mut diag2 = BlockStackDiagnostics::default();
        let err2 = stack
            .run_streamed_into(
                0,
                &mut backend2,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                &mut diag2,
                |_view, idx| Ok(idx),
                |_| Ok(()),
                |_block, _state, _kv, ctx| {
                    if ctx.local_index == 1 {
                        return Err(Error::MissingTensor("blocks.1.attn.weight".into()));
                    }
                    Ok(1)
                },
            )
            .unwrap_err();
        assert!(matches!(err2, Error::MissingTensor(ref k) if k == "blocks.1.attn.weight"));
        assert_eq!(rec2.borrow().live_views, 0);
        assert_eq!(rec2.borrow().releases, 1);
        assert_eq!(diag2.evictions, 1);
    }

    #[test]
    fn inert_hooks_resident_fast_path_runs_zero_overhead_and_exact_results() {
        let layout = BlockStackLayout::single_group(
            "fast_path",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4),
        );
        let stack = BlockStack::new(layout).unwrap();
        let blocks = [10i32, 20, 30, 40];
        let mut hooks = NoopBlockHooks;
        assert!(<NoopBlockHooks as BlockStackHooks<i32>>::is_inert(&hooks));

        let config = BlockStackConfig::resident_default();
        assert!(!config.has_active_policies());

        let (sum, diag) = stack
            .run_resident(
                0,
                &blocks,
                &config,
                &CancelFlag::default(),
                0i32,
                &mut hooks,
                |b, s, kv, ctx| {
                    assert!(kv.is_none());
                    assert!(!ctx.checkpoint);
                    assert_eq!(ctx.perturbation, BlockPerturbationAction::None);
                    Ok(s + *b)
                },
            )
            .unwrap();

        assert_eq!(sum, 100);
        assert_eq!(diag.blocks_executed, 4);
        assert_eq!(diag.windows_opened, 0);
        assert_eq!(diag.blocks_materialized, 0);
        assert_eq!(diag.evictions, 0);
        assert_eq!(diag.checkpoints_applied, 0);
        assert_eq!(diag.perturbations_applied, 0);
        assert_eq!(diag.observations_emitted, 0);
    }

    #[test]
    fn branch_set_and_perturbation_policy_honors_branches_and_slg_skip() {
        let branches = BranchSet::CFG_PAG;
        assert!(branches.contains(BranchKind::Cond));
        assert!(branches.contains(BranchKind::Uncond));
        assert!(branches.contains(BranchKind::Pag));
        assert!(!branches.contains(BranchKind::Stg));
        assert_eq!(branches.len(), 3);

        let pag = BlockPerturbationPolicy::pag_layers(&[1, 3], 64, BranchSet::PAG);
        assert_eq!(
            pag.action_for(1, BranchKind::Cond),
            BlockPerturbationAction::None
        );
        assert_eq!(
            pag.action_for(1, BranchKind::Pag),
            BlockPerturbationAction::pag_prefix(64)
        );
        assert_eq!(
            pag.action_for(1, BranchKind::Pag).attn_perturbation(),
            AttnPerturbation::PagPrefix { prefix_len: 64 }
        );

        // SLG SkipBlocks skips the block body while still honoring observation taps.
        let layout = BlockStackLayout::single_group(
            "slg",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 3),
        );
        let stack = BlockStack::new(layout).unwrap();
        let blocks = [1i32, 10, 100];
        let mut observed = Vec::new();
        let mut hooks = ObserveBlockHook(|tap: BlockObservationTap<'_, i32>| {
            observed.push((tap.ctx.global_index, *tap.state, tap.ctx.perturbation));
            Ok(())
        });
        let config = BlockStackConfig::resident_default()
            .with_branch(BranchKind::Stg)
            .with_perturbation(BlockPerturbationPolicy::SkipBlocks {
                layers: vec![1],
                branches: BranchSet::STG,
            })
            .with_observation(BlockObservationPolicy::AllBlocks);

        let (out, diag) = stack
            .run_resident(
                0,
                &blocks,
                &config,
                &CancelFlag::default(),
                0i32,
                &mut hooks,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        assert_eq!(out, 101, "block 1 (+10) must be skipped");
        assert_eq!(diag.blocks_executed, 2);
        assert_eq!(diag.perturbations_applied, 1);
        assert_eq!(diag.observations_emitted, 3);
        assert_eq!(observed.len(), 3);
        assert_eq!(observed[1], (1, 1, BlockPerturbationAction::SkipBlock));
    }

    #[test]
    fn composite_hooks_chain_pre_post_and_observe_in_order() {
        let layout = BlockStackLayout::single_group(
            "comp",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 2),
        );
        let stack = BlockStack::new(layout).unwrap();
        let blocks = [2i32, 3];
        let mut seen = Vec::new();
        let mut hooks = CompositeBlockHooks::new(
            PreBlockHook::new(|s: i32, _ctx| Ok(s * 2)),
            CompositeBlockHooks::new(
                PostBlockHook::new(|s: i32, _ctx| Ok(s + 1)),
                ObserveBlockHook::new(|tap: BlockObservationTap<'_, i32>| {
                    seen.push((tap.ctx.global_index, *tap.state));
                    Ok(())
                }),
            ),
        );
        let config = BlockStackConfig::resident_default()
            .with_observation(BlockObservationPolicy::AllBlocks);
        // Block 0: (1 * 2) + 2 + 1 = 5
        // Block 1: (5 * 2) + 3 + 1 = 14
        let (out, diag) = stack
            .run_resident(
                0,
                &blocks,
                &config,
                &CancelFlag::default(),
                1i32,
                &mut hooks,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        assert_eq!(out, 14);
        assert_eq!(diag.blocks_executed, 2);
        assert_eq!(diag.observations_emitted, 2);
        assert_eq!(seen, vec![(0, 5), (1, 14)]);
    }

    #[test]
    fn atomic_diagnostics_accumulates_and_resets() {
        let store = AtomicBlockStackDiagnostics::new();
        store.record_window_open();
        store.record_block_materialization();
        store.record(&BlockStackDiagnostics {
            blocks_executed: 4,
            windows_opened: 1,
            blocks_materialized: 3,
            evictions: 2,
            checkpoints_applied: 1,
            perturbations_applied: 1,
            observations_emitted: 2,
            extra_kv_injections: 1,
        });
        let snap = store.snapshot();
        assert_eq!(snap.blocks_executed, 4);
        assert_eq!(snap.windows_opened, 2);
        assert_eq!(snap.blocks_materialized, 4);
        assert_eq!(snap.evictions, 2);
        store.reset();
        assert_eq!(store.snapshot(), BlockStackDiagnostics::default());
    }

    #[test]
    fn branch_kind_custom_bits_do_not_alias_standard_branches() {
        let standard = [
            BranchKind::Cond,
            BranchKind::Uncond,
            BranchKind::Pag,
            BranchKind::Stg,
            BranchKind::ModalityIsolated,
        ];
        // Custom(0..=2) map to three distinct high bits.
        let c0 = BranchSet::from_branch(BranchKind::Custom(0));
        let c1 = BranchSet::from_branch(BranchKind::Custom(1));
        let c2 = BranchSet::from_branch(BranchKind::Custom(2));
        assert!(!c0.contains(BranchKind::Custom(1)));
        assert!(!c0.contains(BranchKind::Custom(2)));
        assert!(!c1.contains(BranchKind::Custom(2)));
        assert!(c2.contains(BranchKind::Custom(2)));
        assert!(!c2.contains(BranchKind::Custom(0)));

        // Custom(3+) clamps to slot 2 and never wraps into Cond or any standard branch.
        for idx in 0u8..=255u8 {
            let set = BranchSet::from_branch(BranchKind::Custom(idx));
            assert_eq!(set.len(), 1);
            for std_branch in standard {
                assert!(
                    !set.contains(std_branch),
                    "Custom({idx}) must never alias {std_branch:?}"
                );
            }
        }
        assert!(BranchSet::from_branch(BranchKind::Custom(3)).contains(BranchKind::Custom(2)));
        assert!(!BranchSet::COND.contains(BranchKind::Custom(3)));
    }

    #[test]
    fn pre_open_cancel_and_resident_mode_over_streamed_source_preserve_eviction_counts() {
        let layout = BlockStackLayout::single_group(
            "stream_edge_cases",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true)
                .with_default_window_size(Some(1)),
        );
        let stack = BlockStack::new(layout).unwrap();

        // 1. Pre-open cancel: no window opened -> 0 windows_opened, 0 evictions, no on_window_evict.
        let mut backend = RecordingWindowBackend::default();
        let rec = std::rc::Rc::clone(&backend.rec);
        let mut hooks = FullTraceHooks {
            log: std::rc::Rc::clone(&rec),
            inject_kv_on: vec![],
        };
        let cancel = CancelFlag::default();
        cancel.cancel();
        let mut diag = BlockStackDiagnostics::default();
        let err = stack
            .run_streamed_into(
                0,
                &mut backend,
                &BlockStackConfig::windowed(2),
                &cancel,
                0i64,
                &mut hooks,
                &mut diag,
                |_v, idx| Ok(idx as i64),
                |_| Ok(()),
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap_err();
        assert!(matches!(err, Error::Canceled));
        assert_eq!(diag.windows_opened, 0);
        assert_eq!(diag.evictions, 0);
        assert!(
            !rec.borrow()
                .log
                .iter()
                .any(|entry| entry.starts_with("on_window_evict")),
            "pre-open cancel must never emit on_window_evict"
        );

        // 2. Resident mode over a Streamed source: single window covering all 4 blocks even
        // when default_window_size is 1, and evict_after_window=false skips evictions & callbacks.
        let mut backend2 = RecordingWindowBackend::default();
        let rec2 = std::rc::Rc::clone(&backend2.rec);
        let mut hooks2 = FullTraceHooks {
            log: std::rc::Rc::clone(&rec2),
            inject_kv_on: vec![],
        };
        let (out, diag2) = stack
            .run(
                0,
                BlockGroupSource::Streamed {
                    backend: &mut backend2,
                    load_block: |_v: &mut RecordingView, idx| Ok(idx as i64),
                    materialize_state: |_: &i64| Ok(()),
                },
                &BlockStackConfig::resident_default(),
                &CancelFlag::default(),
                0i64,
                &mut hooks2,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        assert_eq!(diag2.windows_opened, 1);
        assert_eq!(diag2.blocks_materialized, 4);
        assert_eq!(diag2.blocks_executed, 4);
        assert_eq!(diag2.evictions, 0);
        assert_eq!(rec2.borrow().releases, 0);
        assert!(
            !rec2
                .borrow()
                .log
                .iter()
                .any(|entry| entry.starts_with("on_window_evict")),
            "evict_after_window=false must never emit on_window_evict"
        );
        assert!(out > 0);
    }

    #[test]
    fn checkpoint_hook_supports_recomputation_and_gates_checkpoints_applied() {
        struct RecomputeCheckpointHooks {
            invocations: usize,
        }

        impl BlockStackHooks<i64> for RecomputeCheckpointHooks {
            type ExtraKv = i64;

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn extra_kv(
                &mut self,
                _state: &i64,
                ctx: &BlockHookContext<'_>,
            ) -> Result<Option<ExtraKvPayload<i64>>> {
                Ok(Some(ExtraKvPayload::new(ctx.global_index, 10)))
            }

            fn checkpoint<F>(
                &mut self,
                state: i64,
                _ctx: &BlockHookContext<'_>,
                mut run_block: F,
            ) -> Result<i64>
            where
                F: FnMut(i64) -> Result<i64>,
            {
                // Simulate forward + backward recomputation calling the block closure twice.
                let first = run_block(state)?;
                let second = run_block(state)?;
                assert_eq!(first, second);
                self.invocations += 2;
                Ok(second)
            }
        }

        let layout = BlockStackLayout::single_group(
            "ckpt_recompute",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 3)
                .with_checkpoint(true),
        );
        let stack = BlockStack::new(layout).unwrap();
        let blocks = [1i64, 2, 3];
        let cfg = BlockStackConfig::resident_default()
            .with_checkpoint(BlockCheckpointPolicy::Layers(vec![0, 2]));

        // With a real checkpoint hook, run_block can be invoked twice with borrowed extra_kv.
        let mut hooks = RecomputeCheckpointHooks { invocations: 0 };
        let mut run_calls = 0usize;
        let (out, diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &CancelFlag::default(),
                0i64,
                &mut hooks,
                |b, s, kv, _ctx| {
                    run_calls += 1;
                    let kv_val = kv
                        .expect("borrowed extra_kv available on every recompute")
                        .payload;
                    Ok(s + *b + kv_val)
                },
            )
            .unwrap();
        assert_eq!(out, 36); // (1+10) + (2+10) + (3+10)
        assert_eq!(hooks.invocations, 4); // blocks 0 and 2 called twice each
        assert_eq!(run_calls, 5); // 2 + 1 + 2
        assert_eq!(diag.checkpoints_applied, 2);

        // With NoopBlockHooks (handles_checkpoint() == false), checkpoints_applied stays 0.
        let (_, noop_diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &CancelFlag::default(),
                0i64,
                &mut NoopBlockHooks,
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        assert_eq!(noop_diag.checkpoints_applied, 0);
    }

    #[test]
    fn streamed_skip_block_does_not_call_load_block_or_count_materialization() {
        struct SkipFirstPreHook;
        impl BlockStackHooks<i64> for SkipFirstPreHook {
            type ExtraKv = ();
            fn pre_block(
                &mut self,
                state: i64,
                ctx: &BlockHookContext<'_>,
            ) -> Result<BlockPreResult<i64>> {
                if ctx.local_index == 0 {
                    Ok(BlockPreResult::SkipBlock(state))
                } else {
                    Ok(BlockPreResult::Continue(state))
                }
            }
        }

        let layout = BlockStackLayout::single_group(
            "skip_streamed",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true)
                .with_perturbation(true),
        );
        let stack = BlockStack::new(layout).unwrap();
        let mut backend = RecordingWindowBackend::default();
        let mut loaded_indices = Vec::new();
        let mut hooks = SkipFirstPreHook;
        let cfg = BlockStackConfig::windowed(2)
            .with_branch(BranchKind::Stg)
            .with_perturbation(BlockPerturbationPolicy::SkipBlocks {
                layers: vec![2],
                branches: BranchSet::STG,
            });
        let (out, diag) = stack
            .run_streamed(
                0,
                &mut backend,
                &cfg,
                &CancelFlag::default(),
                0i64,
                &mut hooks,
                |_v, idx| {
                    loaded_indices.push(idx);
                    Ok((idx + 1) as i64)
                },
                |_| Ok(()),
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();

        // Block 0 skipped via pre_block, block 2 skipped via SkipBlocks perturbation:
        // only blocks 1 (+2) and 3 (+4) are materialized and executed.
        assert_eq!(loaded_indices, vec![1, 3]);
        assert_eq!(out, 6);
        assert_eq!(diag.blocks_materialized, 2);
        assert_eq!(diag.blocks_executed, 2);
        assert_eq!(diag.perturbations_applied, 1);
    }

    #[test]
    fn run_streamed_windows_materializes_once_per_window_and_keeps_window_live() {
        let layout = BlockStackLayout::single_group(
            "windowed_batch",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4)
                .with_streamable(true),
        );
        let stack = BlockStack::new(layout).unwrap();
        let mut backend = RecordingWindowBackend::default();
        let mut windows_loaded: Vec<Range<usize>> = Vec::new();
        let (out, diag) = stack
            .run_streamed_windows(
                0,
                &mut backend,
                &BlockStackConfig::windowed(2),
                &CancelFlag::default(),
                0usize,
                &mut NoopBlockHooks,
                |_v, range| {
                    windows_loaded.push(range.clone());
                    Ok(range.map(|i| i + 1).collect())
                },
                |_| Ok(()),
                |b, s, _kv, _ctx| Ok(s + *b),
            )
            .unwrap();
        assert_eq!(out, 10);
        assert_eq!(windows_loaded, vec![0..2, 2..4]);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.blocks_materialized, 4);
        assert_eq!(diag.blocks_executed, 4);
        assert_eq!(diag.evictions, 2);
    }

    #[test]
    fn run_streamed_pipelined_into_shares_executor_policy_and_matches_sync() {
        #[derive(Default)]
        struct MockSchedule {
            events: Vec<String>,
            finished_poisoned: Option<bool>,
        }

        impl BlockPrefetchSchedule for MockSchedule {
            type Token = usize;

            fn prefetch_block<Block>(
                &mut self,
                local_index: usize,
                load: impl FnOnce() -> Result<Block>,
            ) -> Result<(Self::Token, Block)> {
                self.events.push(format!("prefetch:{local_index}"));
                Ok((local_index, load()?))
            }

            fn wait_ready(&mut self, token: &Self::Token, local_index: usize) -> Result<()> {
                assert_eq!(*token, local_index);
                self.events.push(format!("wait:{local_index}"));
                Ok(())
            }

            fn record_compute_done(&mut self, token: &Self::Token) -> Result<()> {
                self.events.push(format!("done:{token}"));
                Ok(())
            }

            fn before_release_block(&mut self, token: &Self::Token) -> Result<()> {
                self.events.push(format!("release:{token}"));
                Ok(())
            }

            fn finish(&mut self, poisoned: bool) -> Result<()> {
                self.finished_poisoned = Some(poisoned);
                Ok(())
            }
        }

        #[derive(Default)]
        struct ParityHooks {
            trace: Vec<String>,
        }

        impl BlockStackHooks<i64> for ParityHooks {
            type ExtraKv = i64;

            fn pre_block(
                &mut self,
                state: i64,
                ctx: &BlockHookContext<'_>,
            ) -> Result<BlockPreResult<i64>> {
                self.trace.push(format!("pre:{}", ctx.local_index));
                if ctx.local_index == 1 {
                    return Ok(BlockPreResult::SkipBlock(state + 50));
                }
                Ok(BlockPreResult::Continue(state + 1))
            }

            fn perturb(
                &mut self,
                ctx: &BlockHookContext<'_>,
                policy_action: BlockPerturbationAction,
            ) -> BlockPerturbationAction {
                self.trace.push(format!("perturb:{}", ctx.local_index));
                policy_action
            }

            fn extra_kv(
                &mut self,
                _state: &i64,
                ctx: &BlockHookContext<'_>,
            ) -> Result<Option<ExtraKvPayload<i64>>> {
                self.trace.push(format!("kv:{}", ctx.local_index));
                Ok(Some(ExtraKvPayload::new(
                    ctx.global_index,
                    ctx.local_index as i64,
                )))
            }

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn checkpoint<F>(
                &mut self,
                state: i64,
                ctx: &BlockHookContext<'_>,
                mut run_block: F,
            ) -> Result<i64>
            where
                F: FnMut(i64) -> Result<i64>,
            {
                self.trace.push(format!("ckpt:{}", ctx.local_index));
                run_block(state)
            }

            fn post_block(
                &mut self,
                state: i64,
                ctx: &BlockHookContext<'_>,
            ) -> Result<BlockPostResult<i64>> {
                self.trace.push(format!("post:{}", ctx.local_index));
                Ok(BlockPostResult::Continue(state + 2))
            }

            fn observe(&mut self, tap: BlockObservationTap<'_, i64>) -> Result<()> {
                self.trace
                    .push(format!("obs:{}:{}", tap.ctx.local_index, tap.state));
                Ok(())
            }

            fn on_window_open(&mut self, _group_index: usize, range: Range<usize>) -> Result<()> {
                self.trace
                    .push(format!("wopen:{}..{}", range.start, range.end));
                Ok(())
            }

            fn on_window_evict(&mut self, _group_index: usize, range: Range<usize>) {
                self.trace
                    .push(format!("wevict:{}..{}", range.start, range.end));
            }
        }

        let layout = BlockStackLayout::single_group(
            "pipelined_parity",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 5)
                .with_streamable(true)
                .with_checkpoint(true)
                .with_perturbation(true),
        );
        let stack = BlockStack::new(layout).unwrap();
        let config = BlockStackConfig::windowed(2)
            .with_checkpoint(BlockCheckpointPolicy::EveryN(2))
            .with_perturbation(BlockPerturbationPolicy::SkipBlocks {
                layers: vec![3],
                branches: BranchSet::COND,
            })
            .with_observation(BlockObservationPolicy::AllBlocks);

        let mut sync_backend = RecordingWindowBackend::default();
        let mut sync_hooks = ParityHooks::default();
        let (sync_out, sync_diag) = stack
            .run_streamed(
                0,
                &mut sync_backend,
                &config,
                &CancelFlag::default(),
                0i64,
                &mut sync_hooks,
                |_v, idx| Ok((idx as i64 + 1) * 5),
                |_| Ok(()),
                |b, s, kv, _ctx| Ok(s + *b + kv.map_or(0, |p| p.payload)),
            )
            .unwrap();

        let mut pipe_backend = RecordingWindowBackend::default();
        let mut pipe_hooks = ParityHooks::default();
        let mut pipe_diag = BlockStackDiagnostics::default();
        let mut schedule = MockSchedule::default();
        let pipe_out = stack
            .run_streamed_pipelined_into(
                0,
                &mut pipe_backend,
                &config,
                &CancelFlag::default(),
                0i64,
                &mut pipe_hooks,
                &mut pipe_diag,
                &mut schedule,
                |_v, idx| Ok((idx as i64 + 1) * 5),
                |b, s, kv, _ctx| Ok(s + *b + kv.map_or(0, |p| p.payload)),
            )
            .unwrap();

        assert_eq!(pipe_out, sync_out);
        assert_eq!(pipe_diag, sync_diag);
        assert_eq!(pipe_hooks.trace, sync_hooks.trace);
        assert_eq!(
            pipe_backend.rec.borrow().releases,
            sync_backend.rec.borrow().releases
        );
        assert_eq!(pipe_backend.rec.borrow().peak_views, 1);
        assert_eq!(pipe_backend.rec.borrow().live_views, 0);
        assert_eq!(schedule.finished_poisoned, Some(false));
    }
}
