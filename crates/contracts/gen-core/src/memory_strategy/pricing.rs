//! Plan-based multi-phase / multi-stream live-set memory pricing (`MEM-3`, `§3.9`),
//! equivalent-only admission (`MEM-4`), phase identity lifecycle verification (`MEM-5`),
//! and the `B4` six-buffer `low_res_start` transition workspace / real-evidence posture (`§6.12`, `E4`, `SW-6941`).
//!
//! Nothing here executes tensor operations or invents a model-ID capability table:
//! concurrent streams and joint workspaces are summed (never maxed), shared weights and aliases
//! are deduplicated by canonical allocation/component ID, budget domains remain strictly separate
//! (`DeviceVram`, `HostRam`, `UnifiedMemory`), and whole-request high-water evidence copied across
//! phase fields keeps its whole-request basis so weights and already-included workspaces are never
//! double-counted.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    Error, EstimateSource, FeatureClass, MemoryBudget, MemoryDecodePolicyQuery, MemoryGeometry,
    MemoryPhase, MemoryProviderContract, MemorySelection, MemoryStrategy, MemoryStrategyCapability,
    MemoryStrategyParameters, MemoryStrategySupport, PhaseObserver, RenderPlan, RenderRun,
    ResolvedLowResStartPlan, Result,
};

// -------------------------------------------------------------------------------------------------
// MEM-3 (§3.9): Budget Domains, Per-Phase / Per-Stream Geometry, Concurrent Live-Set Pricing,
// Alias Deduplication, and Aggregate Evidence Basis Classification
// -------------------------------------------------------------------------------------------------

/// Physical memory budget domain (`MEM-3`, `§3.9`).
///
/// Separate domains are never silently summed or converted into one another:
/// - `DeviceVram`: discrete accelerator memory (e.g., CUDA VRAM).
/// - `HostRam`: host system RAM (e.g., CPU-offloaded weights or pinned staging buffers).
/// - `UnifiedMemory`: Apple Silicon / unified pool where CPU and GPU allocations draw from one physical budget, counted once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryBudgetDomain {
    DeviceVram,
    HostRam,
    UnifiedMemory,
}

impl MemoryBudgetDomain {
    pub const ALL: [Self; 3] = [Self::DeviceVram, Self::HostRam, Self::UnifiedMemory];

    pub const fn as_key(self) -> &'static str {
        match self {
            Self::DeviceVram => "device_vram",
            Self::HostRam => "host_ram",
            Self::UnifiedMemory => "unified_memory",
        }
    }
}

/// Output materialization mode for a phase or stream (`MEM-3`, `§3.9`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StreamOutputMode {
    /// Whole output is buffered simultaneously in memory before handoff.
    #[default]
    Buffered,
    /// Output is emitted/consumed incrementally in bounded chunks or tiles.
    Streamed { chunk_bytes: u64 },
}

/// Per-stream, per-phase physical geometry (`MEM-3`, `§3.9`).
///
/// Captures spatial area (`width * height`), latent frame count, audio token/duration geometry,
/// batch size, reference count and per-reference pixel canvases, and output buffering mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamPhaseGeometry {
    pub stream_id: String,
    pub width: u32,
    pub height: u32,
    pub latent_frames: u32,
    pub audio_tokens: u64,
    pub audio_duration_millis: u64,
    pub batch: u32,
    pub reference_count: u32,
    pub reference_canvases: Vec<(u32, u32)>,
    pub output_mode: StreamOutputMode,
}

impl StreamPhaseGeometry {
    /// Construct an image-stream phase geometry.
    pub fn image(stream_id: impl Into<String>, width: u32, height: u32, batch: u32) -> Self {
        Self {
            stream_id: stream_id.into(),
            width,
            height,
            latent_frames: 1,
            audio_tokens: 0,
            audio_duration_millis: 0,
            batch,
            reference_count: 0,
            reference_canvases: Vec::new(),
            output_mode: StreamOutputMode::Buffered,
        }
    }

    /// Spatial pixel area (`width * height`).
    pub const fn pixel_area(&self) -> u64 {
        (self.width as u64).saturating_mul(self.height as u64)
    }

    /// Packed token count for a spatial `pixel_stride` (`(width / stride) * (height / stride) * latent_frames`).
    pub fn packed_tokens(&self, pixel_stride: u32) -> Result<u64> {
        if pixel_stride == 0 {
            return Err(Error::Unsupported(
                "StreamPhaseGeometry::packed_tokens: pixel_stride must be non-zero".into(),
            ));
        }
        let w = u64::from(self.width / pixel_stride);
        let h = u64::from(self.height / pixel_stride);
        let f = u64::from(self.latent_frames.max(1));
        w.checked_mul(h)
            .and_then(|area| area.checked_mul(f))
            .ok_or_else(|| Error::Unsupported("stream packed token count overflow".into()))
    }

    /// Total reference pixel area across all attached reference canvases.
    pub fn total_reference_pixel_area(&self) -> Result<u64> {
        self.reference_canvases
            .iter()
            .try_fold(0_u64, |acc, &(rw, rh)| {
                let area = u64::from(rw).checked_mul(u64::from(rh)).ok_or_else(|| {
                    Error::Unsupported("reference canvas pixel area overflow".into())
                })?;
                acc.checked_add(area)
                    .ok_or_else(|| Error::Unsupported("reference total pixel area overflow".into()))
            })
    }
}

/// A named weight, overlay, workspace, or buffer allocation in a specific [`MemoryBudgetDomain`] (`MEM-3`, `§3.9`).
///
/// Allocations that share an `alias_group` (e.g. a shared weight trunk or an in-place aliased view)
/// are deduplicated within each simultaneously live set so shared weights and aliases are counted
/// exactly once (`max` over the alias group if sizes differ, or the single shared size).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PricedAllocation {
    pub id: String,
    pub alias_group: Option<String>,
    pub domain: MemoryBudgetDomain,
    pub bytes: u64,
}

impl PricedAllocation {
    pub fn new(id: impl Into<String>, domain: MemoryBudgetDomain, bytes: u64) -> Self {
        Self {
            id: id.into(),
            alias_group: None,
            domain,
            bytes,
        }
    }

    pub fn with_alias_group(mut self, alias_group: impl Into<String>) -> Self {
        self.alias_group = Some(alias_group.into());
        self
    }
}

/// Deduplicate and sum a set of simultaneously live [`PricedAllocation`]s in `domain` (`MEM-3`, `§3.9`).
///
/// - Allocations in other budget domains contribute `0` to `domain`.
/// - Allocations sharing the same `alias_group` (or the same `id` when `alias_group` is `None`)
///   are counted once at their shared byte footprint (`max` if views have different spans of the
///   same underlying storage).
/// - Distinct live allocations are summed with checked arithmetic.
pub fn sum_deduplicated_live_bytes<'a>(
    domain: MemoryBudgetDomain,
    allocations: impl IntoIterator<Item = &'a PricedAllocation>,
) -> Result<u64> {
    let mut by_key: BTreeMap<&str, u64> = BTreeMap::new();
    for alloc in allocations {
        if alloc.domain != domain {
            continue;
        }
        let key = alloc.alias_group.as_deref().unwrap_or(alloc.id.as_str());
        let entry = by_key.entry(key).or_insert(0);
        *entry = (*entry).max(alloc.bytes);
    }
    by_key.values().try_fold(0_u64, |acc, &bytes| {
        acc.checked_add(bytes)
            .ok_or_else(|| Error::Msg(format!("live-set byte sum overflow in {:?}", domain)))
    })
}

/// Classification of what a calibration or runtime evidence peak value actually includes (`MEM-3`, `§3.9`).
///
/// Prevents two classic pricing defects:
/// 1. Adding resident weights, ordinary latents, or stream totals a second time onto a `TotalPeak`
///    whole-request high-water mark that was copied into phase fields (`conditioning_peak_bytes`,
///    `denoise_peak_bytes`, `decode_peak_bytes`).
/// 2. Silently reinterpreting an ambiguous or unclassified evidence record when a new recipe
///    introduces additional live allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidencePeakBasis {
    /// Phase-scoped activation peak (`ActivationPeak`): records only the phase's transient
    /// activation/workspace demand above resident weights (unless flags state otherwise).
    ActivationPeak {
        includes_resident_weights: bool,
        includes_resident_overlays: bool,
        includes_ordinary_latents: bool,
        includes_concurrent_streams: bool,
        includes_joint_workspace: bool,
    },
    /// Whole-request live high-water mark (`TotalPeak`): even when copied across multiple phase
    /// fields in an evidence manifest, this value is a single request-wide high-water mark.
    TotalPeak {
        copied_across_phase_fields: bool,
        includes_resident_weights: bool,
        includes_resident_overlays: bool,
        includes_ordinary_latents: bool,
        includes_concurrent_streams: bool,
        includes_joint_workspace: bool,
    },
    /// Evidence basis is ambiguous or unverified for the requested decomposition; callers must
    /// follow the route's unpriced-evidence fail-closed posture rather than guessing.
    Ambiguous,
}

impl EvidencePeakBasis {
    /// Canonical whole-request high-water evidence copied across phase fields (such as the
    /// SC-15823 Candle `flux1_dev` q4 `1024x1024` T2I record where `17,651,074,970 B` is stored
    /// in `conditioning_peak_bytes`, `denoise_peak_bytes`, `decode_peak_bytes`, and
    /// `observed_peak_bytes`).
    pub const WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES: Self = Self::TotalPeak {
        copied_across_phase_fields: true,
        includes_resident_weights: true,
        includes_resident_overlays: true,
        includes_ordinary_latents: true,
        includes_concurrent_streams: true,
        includes_joint_workspace: true,
    };

    /// Pure phase-local activation workspace excluding resident weights and overlays.
    pub const PHASE_LOCAL_ACTIVATION_ONLY: Self = Self::ActivationPeak {
        includes_resident_weights: false,
        includes_resident_overlays: false,
        includes_ordinary_latents: true,
        includes_concurrent_streams: false,
        includes_joint_workspace: false,
    };

    /// Classify a 3-phase evidence tuple `(conditioning, denoise, decode, total_observed)`.
    ///
    /// When all present phase values equal `total_observed` (a non-zero whole-request high-water
    /// copied into each phase field), returns [`Self::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES`]
    /// so phase envelope consumers never mistake it for three independent phase-local activation
    /// peaks or add resident weights a second time.
    pub const fn classify_phase_peaks(
        conditioning_peak: Option<u64>,
        denoise_peak: Option<u64>,
        decode_peak: Option<u64>,
        total_observed_peak: u64,
    ) -> Self {
        if total_observed_peak == 0 {
            return Self::Ambiguous;
        }
        let cond_eq = match conditioning_peak {
            Some(v) => v == total_observed_peak,
            None => true,
        };
        let den_eq = match denoise_peak {
            Some(v) => v == total_observed_peak,
            None => true,
        };
        let dec_eq = match decode_peak {
            Some(v) => v == total_observed_peak,
            None => true,
        };
        let any_present =
            conditioning_peak.is_some() || denoise_peak.is_some() || decode_peak.is_some();
        if any_present && cond_eq && den_eq && dec_eq {
            Self::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES
        } else if any_present {
            Self::ActivationPeak {
                includes_resident_weights: true,
                includes_resident_overlays: true,
                includes_ordinary_latents: true,
                includes_concurrent_streams: true,
                includes_joint_workspace: true,
            }
        } else {
            Self::TotalPeak {
                copied_across_phase_fields: false,
                includes_resident_weights: true,
                includes_resident_overlays: true,
                includes_ordinary_latents: true,
                includes_concurrent_streams: true,
                includes_joint_workspace: true,
            }
        }
    }

    pub const fn is_whole_request_total(self) -> bool {
        matches!(self, Self::TotalPeak { .. })
    }

    pub const fn includes_resident_weights(self) -> Option<bool> {
        match self {
            Self::ActivationPeak {
                includes_resident_weights,
                ..
            }
            | Self::TotalPeak {
                includes_resident_weights,
                ..
            } => Some(includes_resident_weights),
            Self::Ambiguous => None,
        }
    }

    pub const fn includes_resident_overlays(self) -> Option<bool> {
        match self {
            Self::ActivationPeak {
                includes_resident_overlays,
                ..
            }
            | Self::TotalPeak {
                includes_resident_overlays,
                ..
            } => Some(includes_resident_overlays),
            Self::Ambiguous => None,
        }
    }

    pub const fn includes_concurrent_streams(self) -> Option<bool> {
        match self {
            Self::ActivationPeak {
                includes_concurrent_streams,
                ..
            }
            | Self::TotalPeak {
                includes_concurrent_streams,
                ..
            } => Some(includes_concurrent_streams),
            Self::Ambiguous => None,
        }
    }

    pub const fn includes_joint_workspace(self) -> Option<bool> {
        match self {
            Self::ActivationPeak {
                includes_joint_workspace,
                ..
            }
            | Self::TotalPeak {
                includes_joint_workspace,
                ..
            } => Some(includes_joint_workspace),
            Self::Ambiguous => None,
        }
    }
}

/// One phase operation `op` in a planned render (`MEM-3`, `§3.9`):
///
/// `operation_peak(op) = resident_weights(op) + resident_overlays(op) + activation_peak(op) + retained_state(op)`
/// where concurrent stream activations and any joint cross-stream workspace live during `op` are
/// **summed, never maxed**, and aliased/shared allocations are counted once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseOperationLiveSet {
    pub operation_id: String,
    pub phase: MemoryPhase,
    pub pass_index: usize,
    pub phase_index: usize,
    pub stream_geometries: Vec<StreamPhaseGeometry>,
    pub resident_weights: Vec<PricedAllocation>,
    pub resident_overlays: Vec<PricedAllocation>,
    /// Per-stream activation peaks live concurrently during this operation (summed across streams).
    pub concurrent_stream_activations: Vec<PricedAllocation>,
    /// Joint workspace (e.g. joint audio-video attention or conditioning projection) live alongside the streams.
    pub joint_workspaces: Vec<PricedAllocation>,
    /// Retained state kept live across steps/phases during this operation (e.g. KV cache, solver history, reference latents).
    pub retained_state: Vec<PricedAllocation>,
    /// Optional aggregate evidence peak and its basis when pricing from a calibrated record.
    pub evidence_peak: Option<(MemoryBudgetDomain, u64, EvidencePeakBasis)>,
}

impl PhaseOperationLiveSet {
    /// Compute `operation_peak(op)` in `domain` (`MEM-3`, `§3.9`).
    ///
    /// - Refuses `EvidencePeakBasis::Ambiguous` with a typed [`Error::Unsupported`].
    /// - Never double-adds weights, overlays, stream totals, or joint workspace that the evidence
    ///   basis declares are already included.
    /// - Sums concurrent streams + joint workspace + resident weights + resident overlays + retained state,
    ///   deduplicating shared alias groups.
    pub fn operation_peak_bytes(&self, domain: MemoryBudgetDomain) -> Result<u64> {
        if let Some((ev_domain, ev_peak, basis)) = self.evidence_peak {
            if ev_domain == domain {
                return match basis {
                    EvidencePeakBasis::Ambiguous => Err(Error::Unsupported(format!(
                        "operation '{}': evidence peak basis is Ambiguous in {:?}; refusing to guess decomposition",
                        self.operation_id, domain
                    ))),
                    EvidencePeakBasis::ActivationPeak {
                        includes_resident_weights,
                        includes_resident_overlays,
                        includes_ordinary_latents: _,
                        includes_concurrent_streams,
                        includes_joint_workspace,
                    }
                    | EvidencePeakBasis::TotalPeak {
                        copied_across_phase_fields: _,
                        includes_resident_weights,
                        includes_resident_overlays,
                        includes_ordinary_latents: _,
                        includes_concurrent_streams,
                        includes_joint_workspace,
                    } => {
                        let mut extra = Vec::new();
                        if !includes_resident_weights {
                            extra.extend(self.resident_weights.iter());
                        }
                        if !includes_resident_overlays {
                            extra.extend(self.resident_overlays.iter());
                        }
                        if !includes_concurrent_streams {
                            extra.extend(self.concurrent_stream_activations.iter());
                        }
                        if !includes_joint_workspace {
                            extra.extend(self.joint_workspaces.iter());
                        }
                        extra.extend(self.retained_state.iter());
                        let extra_bytes = sum_deduplicated_live_bytes(domain, extra)?;
                        ev_peak.checked_add(extra_bytes).ok_or_else(|| {
                            Error::Msg(format!(
                                "operation '{}' peak overflow in {:?}",
                                self.operation_id, domain
                            ))
                        })
                    }
                };
            }
        }

        let all = self
            .resident_weights
            .iter()
            .chain(self.resident_overlays.iter())
            .chain(self.concurrent_stream_activations.iter())
            .chain(self.joint_workspaces.iter())
            .chain(self.retained_state.iter());
        sum_deduplicated_live_bytes(domain, all)
    }
}

/// What kind of transition mechanism executes at a phase or pass boundary (`MEM-3`, `§3.9`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionMechanismKind {
    /// Parameter-free latent-only spatial unpack/resize/repack/renoise transition (`low_res_start`).
    LatentSpatialTransition,
    /// Learned-component transition (e.g., VAE decode/encode round-trip, learned latent upsampler,
    /// or endpoint denoiser evaluation). Must price the learned component's execution workspace
    /// above latent-only buffer deltas!
    LearnedComponentTransition {
        /// Minimum non-zero workspace floor required for the learned component evaluation.
        learned_component_workspace_bytes: u64,
    },
}

/// One transition `t` between neighboring phases or passes (`MEM-3`, `§3.9`):
///
/// `transition_peak(t) = resident_weights(t) + resident_overlays(t) + transition_workspace_peak(t) + live_handoff_buffers(t)`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransitionOperationLiveSet {
    pub transition_id: String,
    pub from_operation_id: String,
    pub to_operation_id: String,
    pub mechanism: TransitionMechanismKind,
    pub resident_weights: Vec<PricedAllocation>,
    pub resident_overlays: Vec<PricedAllocation>,
    /// Workspace of the component or evaluation actually executing at the transition (e.g., endpoint forward or VAE decode).
    pub transition_workspaces: Vec<PricedAllocation>,
    ///Simultaneously live handoff buffers at the boundary (e.g., the 6 fp32 transition buffers + retained conditioning).
    pub live_handoff_buffers: Vec<PricedAllocation>,
}

impl TransitionOperationLiveSet {
    /// Compute `transition_peak(t)` in `domain` (`MEM-3`, `§3.9`).
    ///
    /// For a [`TransitionMechanismKind::LearnedComponentTransition`], enforces that the priced
    /// transition workspace strictly exceeds latent-only handoff buffers by at least the learned
    /// component workspace floor.
    pub fn transition_peak_bytes(&self, domain: MemoryBudgetDomain) -> Result<u64> {
        let workspace_only =
            sum_deduplicated_live_bytes(domain, self.transition_workspaces.iter())?;
        let total = sum_deduplicated_live_bytes(
            domain,
            self.resident_weights
                .iter()
                .chain(self.resident_overlays.iter())
                .chain(self.transition_workspaces.iter())
                .chain(self.live_handoff_buffers.iter()),
        )?;
        if let TransitionMechanismKind::LearnedComponentTransition {
            learned_component_workspace_bytes,
        } = self.mechanism
        {
            let device_or_unified = domain == MemoryBudgetDomain::DeviceVram
                || domain == MemoryBudgetDomain::UnifiedMemory;
            let active_in_domain = total > 0
                || (!self.resident_weights.iter().any(|a| a.bytes > 0)
                    && !self.resident_overlays.iter().any(|a| a.bytes > 0)
                    && !self.transition_workspaces.iter().any(|a| a.bytes > 0)
                    && !self.live_handoff_buffers.iter().any(|a| a.bytes > 0));
            if device_or_unified
                && active_in_domain
                && (learned_component_workspace_bytes == 0
                    || workspace_only < learned_component_workspace_bytes)
            {
                return Err(Error::Unsupported(format!(
                    "transition '{}': learned transition workspace ({workspace_only} B) must include learned component workspace (>= {learned_component_workspace_bytes} B > 0) above latent-only handoff deltas",
                    self.transition_id
                )));
            }
        }
        Ok(total)
    }
}

/// Complete multi-phase, multi-stream live-set memory plan for a request (`MEM-3`, `§3.9`).
///
/// `request_peak(domain) = max(max_op operation_peak(op, domain), max_t transition_peak(t, domain))`
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestLiveSetPlan {
    pub operations: Vec<PhaseOperationLiveSet>,
    pub transitions: Vec<TransitionOperationLiveSet>,
}

/// Priced request peak breakdown for one [`MemoryBudgetDomain`] (`MEM-3`, `§3.9`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PricedDomainPeak {
    pub domain: MemoryBudgetDomain,
    pub max_operation_peak_bytes: u64,
    pub max_transition_peak_bytes: u64,
    pub request_peak_bytes: u64,
    pub dominant_stage_id: String,
}

impl RequestLiveSetPlan {
    /// Price the request peak in `domain`:
    /// `request_peak = max(max_op operation_peak(op), max_t transition_peak(t))`.
    ///
    /// Verifies that every transition references valid neighboring operations in `self.operations`
    /// so a request bound always covers both neighboring phases and each transition operation.
    pub fn price_domain(&self, domain: MemoryBudgetDomain) -> Result<PricedDomainPeak> {
        if self.operations.is_empty() {
            return Err(Error::Unsupported(
                "RequestLiveSetPlan::price_domain: plan must contain at least one phase operation"
                    .into(),
            ));
        }
        let op_ids: BTreeSet<&str> = self
            .operations
            .iter()
            .map(|op| op.operation_id.as_str())
            .collect();
        for transition in &self.transitions {
            if !op_ids.contains(transition.from_operation_id.as_str())
                || !op_ids.contains(transition.to_operation_id.as_str())
            {
                return Err(Error::Unsupported(format!(
                    "transition '{}' references unknown neighboring operation(s) '{}' -> '{}'",
                    transition.transition_id,
                    transition.from_operation_id,
                    transition.to_operation_id
                )));
            }
        }

        let mut max_op = 0_u64;
        let mut max_trans = 0_u64;
        let mut dominant = self.operations[0].operation_id.clone();
        let mut best_overall = 0_u64;

        for op in &self.operations {
            let peak = op.operation_peak_bytes(domain)?;
            if peak > max_op {
                max_op = peak;
            }
            if peak >= best_overall {
                best_overall = peak;
                dominant = op.operation_id.clone();
            }
        }

        for tr in &self.transitions {
            let peak = tr.transition_peak_bytes(domain)?;
            if peak > max_trans {
                max_trans = peak;
            }
            if peak > best_overall {
                best_overall = peak;
                dominant = tr.transition_id.clone();
            }
        }

        Ok(PricedDomainPeak {
            domain,
            max_operation_peak_bytes: max_op,
            max_transition_peak_bytes: max_trans,
            request_peak_bytes: max_op.max(max_trans),
            dominant_stage_id: dominant,
        })
    }

    /// Price all budget domains that appear in the plan, keeping `DeviceVram`, `HostRam`, and
    /// `UnifiedMemory` strictly separate (`MEM-3`, `§3.9`).
    pub fn price_all_domains(&self) -> Result<BTreeMap<MemoryBudgetDomain, PricedDomainPeak>> {
        let mut map = BTreeMap::new();
        for domain in MemoryBudgetDomain::ALL {
            let peak = self.price_domain(domain)?;
            if peak.request_peak_bytes > 0 {
                map.insert(domain, peak);
            }
        }
        Ok(map)
    }

    /// Summarize peak live-set bytes per [`MemoryPhase`] in [`MemoryBudgetDomain::UnifiedMemory`]
    /// (`SW-7015`, `MEM-6`). Validates transition referential integrity via `price_domain`.
    pub fn unified_phase_summaries(
        &self,
    ) -> Result<BTreeMap<MemoryPhase, UnifiedPhasePlanSummary>> {
        let _ = self.price_domain(MemoryBudgetDomain::UnifiedMemory)?;
        let mut by_phase: BTreeMap<MemoryPhase, UnifiedPhasePlanSummary> = BTreeMap::new();
        for op in &self.operations {
            let peak = op.operation_peak_bytes(MemoryBudgetDomain::UnifiedMemory)?;
            let resident_weight_bytes = sum_deduplicated_live_bytes(
                MemoryBudgetDomain::UnifiedMemory,
                &op.resident_weights,
            )?;
            let resident_overlay_bytes = sum_deduplicated_live_bytes(
                MemoryBudgetDomain::UnifiedMemory,
                &op.resident_overlays,
            )?;
            let retained_state_bytes =
                sum_deduplicated_live_bytes(MemoryBudgetDomain::UnifiedMemory, &op.retained_state)?;
            let activation_peak_bytes = sum_deduplicated_live_bytes(
                MemoryBudgetDomain::UnifiedMemory,
                op.concurrent_stream_activations
                    .iter()
                    .chain(op.joint_workspaces.iter()),
            )?;
            let candidate = UnifiedPhasePlanSummary {
                phase: op.phase,
                peak_bytes: peak,
                resident_weight_bytes,
                resident_overlay_bytes,
                retained_state_bytes,
                activation_peak_bytes,
                dominant_operation_id: op.operation_id.clone(),
            };
            match by_phase.get(&op.phase) {
                Some(existing) if existing.peak_bytes >= candidate.peak_bytes => {}
                _ => {
                    by_phase.insert(op.phase, candidate);
                }
            }
        }
        Ok(by_phase)
    }

    /// Whole-request peak bytes in [`MemoryBudgetDomain::UnifiedMemory`] (`SW-7015`, `MEM-6`).
    pub fn unified_peak_bytes(&self) -> Result<u64> {
        Ok(self
            .price_domain(MemoryBudgetDomain::UnifiedMemory)?
            .request_peak_bytes)
    }
}

// -------------------------------------------------------------------------------------------------
// SW-7015 / E3 / MEM-6 / M9: Shared iOS Unified Plan-Byte Pricing & Incremental Capacity Admission
// -------------------------------------------------------------------------------------------------

/// Observed entitled iOS process ceiling in MiB (`6144 MiB` = `6,442,450,944 B`), single source
/// of truth shared by `gen-core`, `mlx-gen-ios-catalog`, and `runtime-ios` (`ios-media` and
/// `ios-llm-only`).
pub const IOS_APP_MEMORY_CAP_MIB: u32 = 6144;

/// Observed entitled iOS process ceiling in exact byte units (`6,442,450,944 B`).
pub const IOS_APP_MEMORY_CAP_BYTES: u64 = (IOS_APP_MEMORY_CAP_MIB as u64) << 20;

/// Per-quantum OS safety reserve checked before constructing a bounded MLX quantum graph on iOS
/// (`512 MiB` = `536,870,912 B`).
pub const IOS_PROCESS_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Peak live-set breakdown for one [`MemoryPhase`] in [`MemoryBudgetDomain::UnifiedMemory`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnifiedPhasePlanSummary {
    pub phase: MemoryPhase,
    pub peak_bytes: u64,
    pub resident_weight_bytes: u64,
    pub resident_overlay_bytes: u64,
    pub retained_state_bytes: u64,
    pub activation_peak_bytes: u64,
    pub dominant_operation_id: String,
}

/// Process footprint & live headroom snapshot in exact byte units (`None` when unavailable off-iOS).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IosProcessMemoryReading {
    pub footprint_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
}

/// Detailed byte-unit decision produced by [`evaluate_ios_incremental_capacity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IosIncrementalCapacityDecision {
    pub required_bytes: u64,
    pub realized_bytes: u64,
    pub remaining_bytes: u64,
    pub held_bytes: u64,
    pub projected_bytes: u64,
    pub cap_bytes: u64,
    pub available_bytes: Option<u64>,
}

/// Typed admission failure preserving `Strategy` vs `Capacity` distinctions (`SW-7015`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IosPlanAdmissionError {
    /// Contract selection, lifecycle staging, or structural plan validation failure (`RefusalKind::Strategy`).
    Strategy(String),
    /// Incremental headroom or absolute footprint cap refusal (`RefusalKind::Capacity`).
    Capacity {
        reason: String,
        decision: Option<IosIncrementalCapacityDecision>,
    },
}

impl std::fmt::Display for IosPlanAdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Strategy(reason) => f.write_str(reason),
            Self::Capacity { reason, .. } => f.write_str(reason),
        }
    }
}

impl std::error::Error for IosPlanAdmissionError {}

impl From<IosPlanAdmissionError> for Error {
    fn from(err: IosPlanAdmissionError) -> Self {
        Error::Unsupported(err.to_string())
    }
}

/// Round demand bytes up to whole MiB for diagnostic messages so displayed demand (`>= 1 B` over an
/// MiB boundary) never understatedly equals a limit while exact `u64` byte comparisons govern checks.
const fn display_demand_mib(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

/// Round available/ceiling/realized bytes down to whole MiB for diagnostic consistency.
const fn display_limit_mib(bytes: u64) -> u64 {
    bytes >> 20
}

/// Evaluate exact byte-unit iOS incremental process capacity against the current reading `now`,
/// the admission-time snapshot `at_admission`, and `cap_bytes` (`IOS_APP_MEMORY_CAP_BYTES`).
///
/// - Cold (`now == at_admission`): `realized = 0`, `remaining = required_bytes`.
/// - Warm / already-resident (`now.footprint > at_admission.footprint`, or headroom fallback when
///   kernel footprint is absent): credits ONLY growth realized *since* `at_admission` (`realized =
///   F_now - F_admission`, or `A_admission - A_now` fallback). Unrelated resident memory held prior
///   to `at_admission` is never credited.
/// - Refuses when `projected = held + remaining > cap_bytes` (or integer range overflows), or when
///   live headroom `available < remaining`.
pub fn evaluate_ios_incremental_capacity(
    required_bytes: u64,
    now: IosProcessMemoryReading,
    at_admission: IosProcessMemoryReading,
    cap_bytes: u64,
) -> Result<IosIncrementalCapacityDecision> {
    let realized_bytes = match (now.footprint_bytes, at_admission.footprint_bytes) {
        (Some(current), Some(admitted)) => current.saturating_sub(admitted),
        _ => match (at_admission.available_bytes, now.available_bytes) {
            (Some(then), Some(current)) => then.saturating_sub(current),
            _ => 0,
        },
    };
    let remaining_bytes = required_bytes.saturating_sub(realized_bytes);
    let held_bytes = now
        .footprint_bytes
        .or_else(|| {
            at_admission
                .footprint_bytes
                .map(|f| f.saturating_add(realized_bytes))
        })
        .unwrap_or(0);
    let projected_bytes = held_bytes
        .checked_add(remaining_bytes)
        .ok_or_else(|| Error::Unsupported("iOS footprint exceeds runtime range".into()))?;
    if projected_bytes > cap_bytes {
        let projected_mib = display_demand_mib(projected_bytes);
        let cap_mib = display_limit_mib(cap_bytes);
        return Err(Error::Unsupported(format!(
            "iOS admission: estimated footprint {projected_mib} MiB ({projected_bytes} B) exceeds \
             the {cap_mib} MiB ({cap_bytes} B) per-app cap"
        )));
    }
    if let Some(available) = now.available_bytes {
        if remaining_bytes > available {
            let remaining_mib = display_demand_mib(remaining_bytes);
            let required_mib = display_demand_mib(required_bytes);
            let realized_mib = display_limit_mib(realized_bytes);
            let available_mib = display_limit_mib(available);
            return Err(Error::Unsupported(format!(
                "iOS admission: {remaining_mib} MiB ({remaining_bytes} B) still to come (demand + \
                 margin {required_mib} MiB ({required_bytes} B), {realized_mib} MiB \
                 ({realized_bytes} B) realized since admission) exceeds the {available_mib} MiB \
                 ({available} B) of per-process headroom left"
            )));
        }
    }
    Ok(IosIncrementalCapacityDecision {
        required_bytes,
        realized_bytes,
        remaining_bytes,
        held_bytes,
        projected_bytes,
        cap_bytes,
        available_bytes: now.available_bytes,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IosComponentWeightBucket {
    Conditioning,
    Transformer,
    Decoder,
    Overlay,
}

fn classify_component_weight_bucket(component_id: &str) -> IosComponentWeightBucket {
    let lower = component_id.to_ascii_lowercase();
    if lower.contains("lora")
        || lower.contains("adapter")
        || lower.contains("overlay")
        || lower.contains("control")
        || lower.starts_with("ip_")
    {
        IosComponentWeightBucket::Overlay
    } else if lower.contains("vae") || lower.contains("decod") || lower.contains("codec") {
        IosComponentWeightBucket::Decoder
    } else if lower.contains("text")
        || lower.contains("cond")
        || lower.contains("prompt")
        || lower.contains("clip")
        || lower.contains("t5")
        || lower.contains("qwen")
        || lower.contains("gemma")
        || lower.contains("glm")
        || lower.contains("mistral")
        || lower.contains("llama")
    {
        IosComponentWeightBucket::Conditioning
    } else {
        IosComponentWeightBucket::Transformer
    }
}

/// Allocate `contract.asset_facts` honestly across components live in `phase` per
/// `ComponentLifetimes::components_live_in_phase(phase)`, without collapsing everything onto the
/// first component or inventing nonzero bytes for components omitted from the contract.
pub fn partition_ios_phase_weights(
    contract: &MemoryProviderContract,
    lifetimes: &crate::ComponentLifetimes,
    phase: crate::ResidencyPhaseKind,
) -> Vec<PricedAllocation> {
    let mut ids = lifetimes.components_live_in_phase(phase);
    if ids.is_empty() {
        match phase {
            crate::ResidencyPhaseKind::PromptEncode
            | crate::ResidencyPhaseKind::ConditioningEncode => {
                if contract.asset_facts.conditioning_bytes > 0 {
                    ids.push("conditioning".to_owned());
                }
            }
            crate::ResidencyPhaseKind::Denoise | crate::ResidencyPhaseKind::Upsample => {
                if contract.asset_facts.transformer_bytes > 0 {
                    ids.push("transformer".to_owned());
                }
            }
            crate::ResidencyPhaseKind::Decode | crate::ResidencyPhaseKind::AudioSynthesize => {
                if contract.asset_facts.decoder_bytes > 0 {
                    ids.push("decoder".to_owned());
                }
            }
        }
    }
    if ids.is_empty() {
        return Vec::new();
    }

    let mut cond_count = 0_usize;
    let mut trans_count = 0_usize;
    let mut dec_count = 0_usize;
    let mut overlay_count = 0_usize;
    let classified: Vec<(String, IosComponentWeightBucket)> = ids
        .into_iter()
        .map(|id| {
            let bucket = classify_component_weight_bucket(&id);
            match bucket {
                IosComponentWeightBucket::Conditioning => cond_count += 1,
                IosComponentWeightBucket::Transformer => trans_count += 1,
                IosComponentWeightBucket::Decoder => dec_count += 1,
                IosComponentWeightBucket::Overlay => overlay_count += 1,
            }
            (id, bucket)
        })
        .collect();

    let split = |total: u64, count: usize, seen: &mut usize| -> u64 {
        if count == 0 || total == 0 {
            return 0;
        }
        let idx = *seen;
        *seen += 1;
        let q = total / count as u64;
        let r = total % count as u64;
        q + u64::from((idx as u64) < r)
    };

    let mut cond_seen = 0_usize;
    let mut trans_seen = 0_usize;
    let mut dec_seen = 0_usize;
    let mut overlay_seen = 0_usize;
    classified
        .into_iter()
        .map(|(id, bucket)| {
            let bytes = match bucket {
                IosComponentWeightBucket::Conditioning => split(
                    contract.asset_facts.conditioning_bytes,
                    cond_count,
                    &mut cond_seen,
                ),
                IosComponentWeightBucket::Transformer => split(
                    contract.asset_facts.transformer_bytes,
                    trans_count,
                    &mut trans_seen,
                ),
                IosComponentWeightBucket::Decoder => {
                    split(contract.asset_facts.decoder_bytes, dec_count, &mut dec_seen)
                }
                IosComponentWeightBucket::Overlay => split(
                    contract.asset_facts.overlay_bytes,
                    overlay_count,
                    &mut overlay_seen,
                ),
            };
            PricedAllocation::new(id, MemoryBudgetDomain::UnifiedMemory, bytes)
        })
        .collect()
}

fn cap_retained_state_to_envelope(
    retained_state: &mut [PricedAllocation],
    envelope_bytes: u64,
) -> u64 {
    let mut total = 0_u64;
    for alloc in retained_state.iter() {
        if alloc.domain == MemoryBudgetDomain::UnifiedMemory {
            total = total.saturating_add(alloc.bytes);
        }
    }
    if total <= envelope_bytes || total == 0 {
        return total;
    }
    let mut scaled_sum = 0_u64;
    let mut last_idx = None;
    for (idx, alloc) in retained_state.iter_mut().enumerate() {
        if alloc.domain == MemoryBudgetDomain::UnifiedMemory {
            let scaled = ((alloc.bytes as u128).saturating_mul(envelope_bytes as u128)
                / total as u128) as u64;
            alloc.bytes = scaled;
            scaled_sum = scaled_sum.saturating_add(scaled);
            last_idx = Some(idx);
        }
    }
    if let Some(idx) = last_idx {
        if scaled_sum < envelope_bytes {
            let rem = envelope_bytes - scaled_sum;
            retained_state[idx].bytes = retained_state[idx].bytes.saturating_add(rem);
            scaled_sum = envelope_bytes;
        }
    }
    scaled_sum
}

/// Bind an empirically measured/scaled `ProcessGrowth` whole-request envelope directly into a
/// [`RequestLiveSetPlan`] (`MemoryBudgetDomain::UnifiedMemory`) using
/// [`EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES`], so [`admit_ios_request_live_set_plan`]
/// always prices `plan.price_domain(UnifiedMemory)?.request_peak_bytes == envelope_bytes` without
/// bypassing the plan or disturbing non-empty per-phase `resident_weights` (`SW-7015`, `MEM-3`, `MEM-6`).
pub fn bind_ios_process_growth_envelope(
    plan: &mut RequestLiveSetPlan,
    envelope_bytes: u64,
) -> Result<()> {
    let priced = plan.price_domain(MemoryBudgetDomain::UnifiedMemory)?;
    let dominant_id = if plan
        .operations
        .iter()
        .any(|op| op.operation_id == priced.dominant_stage_id)
    {
        priced.dominant_stage_id
    } else {
        plan.operations
            .iter()
            .max_by_key(|op| {
                op.operation_peak_bytes(MemoryBudgetDomain::UnifiedMemory)
                    .unwrap_or(0)
            })
            .map(|op| op.operation_id.clone())
            .ok_or_else(|| Error::Unsupported("iOS plan has no operations".into()))?
    };

    for op in &mut plan.operations {
        let op_peak = op.operation_peak_bytes(MemoryBudgetDomain::UnifiedMemory)?;
        let is_target = op.operation_id == dominant_id
            || op_peak > envelope_bytes
            || matches!(
                op.evidence_peak,
                Some((MemoryBudgetDomain::UnifiedMemory, _, _))
            );
        if !is_target {
            continue;
        }
        let retained_sum = if op.retained_state.is_empty() {
            0
        } else {
            let dedup =
                sum_deduplicated_live_bytes(MemoryBudgetDomain::UnifiedMemory, &op.retained_state)?;
            if dedup > envelope_bytes {
                cap_retained_state_to_envelope(&mut op.retained_state, envelope_bytes);
                sum_deduplicated_live_bytes(MemoryBudgetDomain::UnifiedMemory, &op.retained_state)?
            } else {
                dedup
            }
        };
        let ev_peak = envelope_bytes.saturating_sub(retained_sum);
        op.evidence_peak = Some((
            MemoryBudgetDomain::UnifiedMemory,
            ev_peak,
            EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES,
        ));
    }
    Ok(())
}

/// Construct a canonical [`RequestLiveSetPlan`] in [`MemoryBudgetDomain::UnifiedMemory`] from a
/// route's [`MemoryProviderContract`], [`crate::ComponentLifetimes`], request [`MemoryGeometry`],
/// and a whole-request byte demand envelope (used when empirical anchors supply the envelope
/// directly without local safetensors headers).
///
/// Allocates `contract.asset_facts` across each phase's live components via [`partition_ios_phase_weights`]
/// and binds `demand_bytes` honestly via [`bind_ios_process_growth_envelope`] instead of placing
/// all demand on the first denoise component and zeroing other phases.
pub fn build_ios_stage_envelope_plan(
    provider_id: &str,
    contract: &MemoryProviderContract,
    lifetimes: &crate::ComponentLifetimes,
    geometry: MemoryGeometry,
    has_encode: bool,
    demand_bytes: u64,
) -> Result<RequestLiveSetPlan> {
    let mut operations = Vec::new();
    let stream_geo = StreamPhaseGeometry::image(
        provider_id,
        geometry.width,
        geometry.height,
        geometry.batch.max(1),
    );
    let cond_weights =
        partition_ios_phase_weights(contract, lifetimes, crate::ResidencyPhaseKind::PromptEncode);
    operations.push(PhaseOperationLiveSet {
        operation_id: format!("ios:conditioning:{provider_id}"),
        phase: MemoryPhase::Conditioning,
        pass_index: usize::from(has_encode),
        phase_index: 0,
        stream_geometries: vec![stream_geo.clone()],
        resident_weights: cond_weights,
        resident_overlays: Vec::new(),
        concurrent_stream_activations: Vec::new(),
        joint_workspaces: Vec::new(),
        retained_state: Vec::new(),
        evidence_peak: None,
    });
    let denoise_weights =
        partition_ios_phase_weights(contract, lifetimes, crate::ResidencyPhaseKind::Denoise);
    operations.push(PhaseOperationLiveSet {
        operation_id: format!("ios:denoise:{provider_id}"),
        phase: MemoryPhase::Denoise,
        pass_index: 2,
        phase_index: 0,
        stream_geometries: vec![stream_geo.clone()],
        resident_weights: denoise_weights,
        resident_overlays: Vec::new(),
        concurrent_stream_activations: Vec::new(),
        joint_workspaces: Vec::new(),
        retained_state: Vec::new(),
        evidence_peak: None,
    });
    let decode_weights =
        partition_ios_phase_weights(contract, lifetimes, crate::ResidencyPhaseKind::Decode);
    operations.push(PhaseOperationLiveSet {
        operation_id: format!("ios:decode:{provider_id}"),
        phase: MemoryPhase::Decode,
        pass_index: 3,
        phase_index: 0,
        stream_geometries: vec![stream_geo],
        resident_weights: decode_weights,
        resident_overlays: Vec::new(),
        concurrent_stream_activations: Vec::new(),
        joint_workspaces: Vec::new(),
        retained_state: Vec::new(),
        evidence_peak: None,
    });
    let mut plan = RequestLiveSetPlan {
        operations,
        transitions: Vec::new(),
    };
    bind_ios_process_growth_envelope(&mut plan, demand_bytes)?;
    Ok(plan)
}

/// Inputs to [`admit_ios_request_live_set_plan`], unifying plan-byte pricing (`RequestLiveSetPlan`
/// in [`MemoryBudgetDomain::UnifiedMemory`]), `MemoryProviderContract` validation, `ComponentLifetimes`
/// staging consistency, and exact byte-unit incremental capacity admission (`SW-7015` / `MEM-6` / `M9`).
#[derive(Clone, Copy, Debug)]
pub struct IosPlanAdmissionInput<'a> {
    pub contract: &'a MemoryProviderContract,
    pub lifetimes: &'a crate::ComponentLifetimes,
    pub selection: &'a MemorySelection,
    pub plan: &'a RequestLiveSetPlan,
    pub margin_bytes: u64,
    pub now: IosProcessMemoryReading,
    pub at_admission: IosProcessMemoryReading,
    pub cap_bytes: u64,
}

/// Verified admission receipt from [`admit_ios_request_live_set_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IosPlanAdmissionReceipt {
    pub plan_peak_bytes: u64,
    pub dominant_stage_id: String,
    pub demand_bytes: u64,
    pub margin_bytes: u64,
    pub capacity: IosIncrementalCapacityDecision,
    pub staged_schedule: Option<crate::StagedWeightSchedule>,
}

/// Admit an iOS request directly from its [`RequestLiveSetPlan`]
/// (`MemoryBudgetDomain::UnifiedMemory`), [`MemoryProviderContract`], and [`crate::ComponentLifetimes`]
/// (`SW-7015`, `MEM-6`, `M9`), returning [`IosPlanAdmissionError`] so callers preserve
/// `Strategy` vs `Capacity` refusal kinds.
pub fn admit_ios_request_live_set_plan(
    input: IosPlanAdmissionInput<'_>,
) -> std::result::Result<IosPlanAdmissionReceipt, IosPlanAdmissionError> {
    input
        .contract
        .validate_selection(input.selection)
        .map_err(|err| IosPlanAdmissionError::Strategy(err.to_string()))?;
    let staged_schedule = input.lifetimes.staged_schedule();
    if input.selection.strategy.is_optimized() {
        let expects_staged = input.contract.strategies.iter().any(|cap| {
            cap.strategy == MemoryStrategy::StagedResidency
                && cap.support == MemoryStrategySupport::Implemented
        });
        if expects_staged && staged_schedule.is_none() && input.lifetimes.edges.is_empty() {
            return Err(IosPlanAdmissionError::Strategy(
                "iOS optimized staged admission requires non-empty ComponentLifetimes".into(),
            ));
        }
    }
    let unified = input
        .plan
        .price_domain(MemoryBudgetDomain::UnifiedMemory)
        .map_err(|err| IosPlanAdmissionError::Strategy(err.to_string()))?;
    let demand_bytes = unified.request_peak_bytes;
    let required_bytes = demand_bytes
        .checked_add(input.margin_bytes)
        .ok_or_else(|| IosPlanAdmissionError::Capacity {
            reason: "iOS plan admission envelope overflows u64 bytes".into(),
            decision: None,
        })?;
    let capacity = evaluate_ios_incremental_capacity(
        required_bytes,
        input.now,
        input.at_admission,
        input.cap_bytes,
    )
    .map_err(|err| IosPlanAdmissionError::Capacity {
        reason: err.to_string(),
        decision: None,
    })?;
    Ok(IosPlanAdmissionReceipt {
        plan_peak_bytes: unified.request_peak_bytes,
        dominant_stage_id: unified.dominant_stage_id,
        demand_bytes,
        margin_bytes: input.margin_bytes,
        capacity,
        staged_schedule,
    })
}

// -------------------------------------------------------------------------------------------------
// MEM-4: Admission Equivalent-Only Rule
// -------------------------------------------------------------------------------------------------

/// One candidate adjustment considered by memory admission to make a request fit (`MEM-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionAdjustmentCandidate {
    pub id: String,
    pub feature_class: FeatureClass,
    pub strategy: MemoryStrategy,
    /// Whether this candidate would alter the loaded or requested quantization tier.
    pub changes_quantization_tier: bool,
    /// Whether this candidate adds or alters trajectory passes/steps (e.g. `low_res_start`, `hires_fix`).
    pub alters_recipe_trajectory: bool,
    /// Resulting incremental peak demand in bytes if applied.
    pub incremental_peak_bytes: u64,
}

/// Typed refusal reason when equivalent-only admission cannot fit a request (`MEM-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EquivalentAdmissionRefusal {
    /// A candidate was rejected because it is not `FeatureClass::Equivalent` or changes quantization tier.
    ForbiddenNonEquivalentAdjustment {
        candidate_id: String,
        feature_class: FeatureClass,
        changes_quantization_tier: bool,
        alters_recipe_trajectory: bool,
    },
    /// Every legal `FeatureClass::Equivalent` adjustment still exceeds the effective budget.
    InsufficientEquivalentAdjustments {
        effective_budget_bytes: u64,
        lowest_equivalent_peak_bytes: Option<u64>,
        forbidden_candidates_skipped: Vec<String>,
    },
}

impl std::fmt::Display for EquivalentAdmissionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ForbiddenNonEquivalentAdjustment {
                candidate_id,
                feature_class,
                changes_quantization_tier,
                alters_recipe_trajectory,
            } => write!(
                f,
                "admission candidate '{candidate_id}' is forbidden by MEM-4 (class={}, changes_quantization_tier={changes_quantization_tier}, alters_recipe_trajectory={alters_recipe_trajectory}); admission may only select FeatureClass::Equivalent adjustments",
                feature_class.as_str()
            ),
            Self::InsufficientEquivalentAdjustments {
                effective_budget_bytes,
                lowest_equivalent_peak_bytes,
                forbidden_candidates_skipped,
            } => write!(
                f,
                "equivalent-only admission adjustments are insufficient for effective budget {effective_budget_bytes} B (lowest equivalent peak={lowest_equivalent_peak_bytes:?}, skipped non-equivalent candidates={forbidden_candidates_skipped:?})"
            ),
        }
    }
}

/// Validate that an explicit admission adjustment satisfies `MEM-4`:
/// - `feature_class == FeatureClass::Equivalent`
/// - `!changes_quantization_tier`
/// - `!alters_recipe_trajectory`
pub fn validate_equivalent_admission_candidate(
    candidate: &AdmissionAdjustmentCandidate,
) -> std::result::Result<(), EquivalentAdmissionRefusal> {
    if candidate.feature_class != FeatureClass::Equivalent
        || candidate.changes_quantization_tier
        || candidate.alters_recipe_trajectory
    {
        return Err(
            EquivalentAdmissionRefusal::ForbiddenNonEquivalentAdjustment {
                candidate_id: candidate.id.clone(),
                feature_class: candidate.feature_class,
                changes_quantization_tier: candidate.changes_quantization_tier,
                alters_recipe_trajectory: candidate.alters_recipe_trajectory,
            },
        );
    }
    Ok(())
}

/// Select the first (least-cost) `FeatureClass::Equivalent` adjustment that fits `budget` (`MEM-4`).
///
/// - Never selects a `FeatureClass::Recipe` candidate (such as `low_res_start` or adding passes),
///   even if its peak would fit `budget`.
/// - Never selects a `FeatureClass::Diagnostic` candidate.
/// - Never selects a candidate that changes the quantization tier (`changes_quantization_tier == true`).
/// - If no legal `FeatureClass::Equivalent` candidate fits, refuses with a typed
///   [`EquivalentAdmissionRefusal::InsufficientEquivalentAdjustments`].
pub fn select_equivalent_only_admission(
    budget: MemoryBudget,
    candidates: &[AdmissionAdjustmentCandidate],
) -> std::result::Result<&AdmissionAdjustmentCandidate, EquivalentAdmissionRefusal> {
    let mut lowest_equivalent_peak: Option<u64> = None;
    let mut forbidden_skipped = Vec::new();

    for candidate in candidates {
        if validate_equivalent_admission_candidate(candidate).is_err() {
            forbidden_skipped.push(candidate.id.clone());
            continue;
        }
        lowest_equivalent_peak = Some(match lowest_equivalent_peak {
            Some(prev) => prev.min(candidate.incremental_peak_bytes),
            None => candidate.incremental_peak_bytes,
        });
        if budget.fits(candidate.incremental_peak_bytes) {
            return Ok(candidate);
        }
    }

    Err(
        EquivalentAdmissionRefusal::InsufficientEquivalentAdjustments {
            effective_budget_bytes: budget.effective_bytes(),
            lowest_equivalent_peak_bytes: lowest_equivalent_peak,
            forbidden_candidates_skipped: forbidden_skipped,
        },
    )
}

/// One R2 bounded-decode candidate evaluated against `FeatureClass::Equivalent`, [`crate::TilingLaw`],
/// and [`crate::MemoryDecodeGeometryPolicy`] (`MEM-4` / `DEC-8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalentR2Candidate {
    pub id: String,
    pub feature_class: FeatureClass,
    pub tile_edge: u32,
    pub overlap: u32,
    /// Must remain `false`: R2 admission never downgrades or switches quantization tiers.
    pub changes_quantization_tier: bool,
    /// Must remain `false`: R2 admission never injects `low_res_start`, chained passes, or recipes.
    pub alters_recipe_trajectory: bool,
    /// Predicted/calibrated incremental decode peak in bytes if this tile candidate is selected.
    pub incremental_peak_bytes: u64,
}

impl EquivalentR2Candidate {
    /// Construct a standard [`FeatureClass::Equivalent`] R2 tiled-decode candidate.
    pub fn equivalent(
        id: impl Into<String>,
        tile_edge: u32,
        overlap: u32,
        incremental_peak_bytes: u64,
    ) -> Self {
        Self {
            id: id.into(),
            feature_class: FeatureClass::Equivalent,
            tile_edge,
            overlap,
            changes_quantization_tier: false,
            alters_recipe_trajectory: false,
            incremental_peak_bytes,
        }
    }
}

/// Typed refusal reason returned when R2 decode qualification or admission fails closed (`MEM-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum R2AdmissionRefusal {
    /// Candidate is non-`Equivalent` (`Recipe` or `Diagnostic`), mutates quant tier, or alters trajectory.
    ForbiddenNonEquivalentFeature {
        candidate_id: String,
        feature_class: FeatureClass,
        changes_quantization_tier: bool,
        alters_recipe_trajectory: bool,
    },
    /// Codec declares `SinglePassOnly` or disables spatial R2 tiling.
    UnsupportedSinglePassCodec {
        codec_family: &'static str,
        quality_class: crate::latent_codec::TilingQualityClass,
        spatial_supported: bool,
    },
    /// Candidate geometry violates `TilingLaw` bounds (`min_tile_px..=max_tile_px`, `tile_step_px`, overlap floor).
    TilingLawViolation {
        candidate_id: String,
        reason: String,
    },
    /// Candidate coordinate was refused or unmeasured in `MemoryDecodeGeometryPolicy`.
    GeometryPolicyRefused {
        candidate_id: String,
        reason: String,
    },
    /// Contract does not implement `MemoryStrategy::BoundedDecode` or publishes an empty R2 domain.
    BoundedDecodeNotImplemented { provider_id: String, reason: String },
    /// Qualified `FeatureClass::Equivalent` candidates exist, or all candidates were refused/insufficient,
    /// leaving no admitted candidate that fits `budget`.
    InsufficientEquivalentBudget {
        effective_budget_bytes: u64,
        lowest_qualified_peak_bytes: Option<u64>,
        skipped_reasons: Vec<String>,
    },
}

impl std::fmt::Display for R2AdmissionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ForbiddenNonEquivalentFeature {
                candidate_id,
                feature_class,
                changes_quantization_tier,
                alters_recipe_trajectory,
            } => write!(
                f,
                "R2 admission candidate '{candidate_id}' violates MEM-4/DEC-8 (class={}, \
                 changes_quantization_tier={changes_quantization_tier}, \
                 alters_recipe_trajectory={alters_recipe_trajectory})",
                feature_class.as_str()
            ),
            Self::UnsupportedSinglePassCodec {
                codec_family,
                quality_class,
                spatial_supported,
            } => write!(
                f,
                "codec '{codec_family}' does not admit R2 tiled decode \
                 (quality_class={}, spatial_supported={spatial_supported})",
                quality_class.as_key()
            ),
            Self::TilingLawViolation {
                candidate_id,
                reason,
            } => write!(
                f,
                "R2 candidate '{candidate_id}' rejected by TilingLaw: {reason}"
            ),
            Self::GeometryPolicyRefused {
                candidate_id,
                reason,
            } => write!(
                f,
                "R2 candidate '{candidate_id}' rejected by decode_quality policy: {reason}"
            ),
            Self::BoundedDecodeNotImplemented {
                provider_id,
                reason,
            } => write!(
                f,
                "provider '{provider_id}' does not admit R2 bounded decode: {reason}"
            ),
            Self::InsufficientEquivalentBudget {
                effective_budget_bytes,
                lowest_qualified_peak_bytes,
                skipped_reasons,
            } => write!(
                f,
                "no qualified FeatureClass::Equivalent R2 decode candidate fits budget \
                 {effective_budget_bytes} B (lowest_qualified_peak_bytes={lowest_qualified_peak_bytes:?}, \
                 skipped={skipped_reasons:?})"
            ),
        }
    }
}

impl From<R2AdmissionRefusal> for Error {
    fn from(value: R2AdmissionRefusal) -> Self {
        Self::Unsupported(value.to_string())
    }
}

fn qualify_r2_contract_domain(
    contract: &MemoryProviderContract,
    is_implemented: impl FnOnce(&MemoryStrategyCapability) -> bool,
) -> std::result::Result<(&[u32], &[u32], bool), R2AdmissionRefusal> {
    let Some(cap) = contract.capability(MemoryStrategy::BoundedDecode) else {
        return Err(R2AdmissionRefusal::BoundedDecodeNotImplemented {
            provider_id: contract.provider_id.clone(),
            reason: "contract does not declare MemoryStrategy::BoundedDecode".to_owned(),
        });
    };
    if !is_implemented(cap) {
        return Err(R2AdmissionRefusal::BoundedDecodeNotImplemented {
            provider_id: contract.provider_id.clone(),
            reason: format!("BoundedDecode support is {:?}", cap.support),
        });
    }
    let has_policies = contract.decode_geometry_policy_authoritative
        || !cap.parameters.decode_geometry_policies.is_empty();
    if !has_policies
        && (cap.parameters.decode_tile_edges.is_empty()
            || cap.parameters.decode_overlaps.is_empty())
    {
        return Err(R2AdmissionRefusal::BoundedDecodeNotImplemented {
            provider_id: contract.provider_id.clone(),
            reason: "BoundedDecode publishes empty decode_tile_edges or decode_overlaps with no \
                     decode_geometry_policies"
                .to_owned(),
        });
    }
    Ok((
        cap.parameters.decode_tile_edges.as_slice(),
        cap.parameters.decode_overlaps.as_slice(),
        has_policies,
    ))
}

/// Qualify one R2 tiled-decode candidate against `MEM-4`/`DEC-8`, [`crate::TilingLaw`], and
/// (when supplied or authoritative) [`crate::MemoryDecodeGeometryPolicy`].
pub fn qualify_r2_tile_candidate(
    law: &crate::latent_codec::TilingLaw,
    contract: Option<&MemoryProviderContract>,
    query: Option<MemoryDecodePolicyQuery<'_>>,
    candidate: &EquivalentR2Candidate,
) -> std::result::Result<(), R2AdmissionRefusal> {
    if candidate.feature_class != FeatureClass::Equivalent
        || candidate.changes_quantization_tier
        || candidate.alters_recipe_trajectory
    {
        return Err(R2AdmissionRefusal::ForbiddenNonEquivalentFeature {
            candidate_id: candidate.id.clone(),
            feature_class: candidate.feature_class,
            changes_quantization_tier: candidate.changes_quantization_tier,
            alters_recipe_trajectory: candidate.alters_recipe_trajectory,
        });
    }
    if !law.supports_decode_quality_bound() || !law.spatial.supported {
        return Err(R2AdmissionRefusal::UnsupportedSinglePassCodec {
            codec_family: law.codec_family,
            quality_class: law.spatial.quality_class,
            spatial_supported: law.spatial.supported,
        });
    }
    let (published_edges, published_overlaps, has_policies): (&[u32], &[u32], bool) =
        if let Some(contract) = contract {
            qualify_r2_contract_domain(contract, |cap| {
                cap.support == MemoryStrategySupport::Implemented
            })?
        } else {
            (&[][..], &[][..], false)
        };
    if let Err(err) = law.qualify_r2_decode_tiling(
        published_edges,
        published_overlaps,
        Some(candidate.tile_edge),
        Some(candidate.overlap),
    ) {
        return Err(R2AdmissionRefusal::TilingLawViolation {
            candidate_id: candidate.id.clone(),
            reason: err.to_string(),
        });
    }
    if let Some(contract) = contract {
        if let Some(query) = query {
            let params = MemoryStrategyParameters {
                decode_tile_edge: Some(candidate.tile_edge),
                decode_overlap: Some(candidate.overlap),
                ..Default::default()
            };
            if let Err(err) = contract.decode_geometry_policy(query, Some(params)) {
                return Err(R2AdmissionRefusal::GeometryPolicyRefused {
                    candidate_id: candidate.id.clone(),
                    reason: err.to_string(),
                });
            }
        } else if has_policies {
            return Err(R2AdmissionRefusal::GeometryPolicyRefused {
                candidate_id: candidate.id.clone(),
                reason: format!(
                    "{}: contract adopts decode_quality policies and requires an exact MemoryDecodePolicyQuery coordinate",
                    contract.provider_id
                ),
            });
        }
    }
    Ok(())
}

/// Select the first budget-fitting R2 tiled-decode candidate that passes
/// [`qualify_r2_tile_candidate`] (`MEM-4` / `DEC-8`).
///
/// Enforces:
/// - Only `FeatureClass::Equivalent` candidates without quant-tier or recipe mutations are admissible.
/// - `SinglePassOnly` codecs refuse immediately with [`R2AdmissionRefusal::UnsupportedSinglePassCodec`].
/// - Contracts lacking `MemoryStrategySupport::Implemented` `BoundedDecode` (or publishing empty
///   domains when no `decode_geometry_policies` apply) refuse immediately with
///   [`R2AdmissionRefusal::BoundedDecodeNotImplemented`].
/// - Refused `MemoryDecodeGeometryPolicy` rows or `TilingLaw` violations fail closed.
/// - When all candidates were individually rejected (and none qualified), surfaces the specific refusal
///   reason for single-candidate requests or [`R2AdmissionRefusal::InsufficientEquivalentBudget`] with
///   every refusal reason preserved.
pub fn select_equivalent_r2_admission<'a>(
    budget: MemoryBudget,
    law: &crate::latent_codec::TilingLaw,
    contract: Option<&MemoryProviderContract>,
    query: Option<MemoryDecodePolicyQuery<'_>>,
    candidates: &'a [EquivalentR2Candidate],
) -> std::result::Result<&'a EquivalentR2Candidate, R2AdmissionRefusal> {
    if !law.supports_decode_quality_bound() || !law.spatial.supported {
        return Err(R2AdmissionRefusal::UnsupportedSinglePassCodec {
            codec_family: law.codec_family,
            quality_class: law.spatial.quality_class,
            spatial_supported: law.spatial.supported,
        });
    }
    if let Some(contract) = contract {
        qualify_r2_contract_domain(contract, |cap| {
            cap.support == MemoryStrategySupport::Implemented
        })?;
    }

    let mut lowest_qualified_peak: Option<u64> = None;
    let mut skipped_reasons = Vec::new();
    let mut first_refusal: Option<R2AdmissionRefusal> = None;

    for candidate in candidates {
        match qualify_r2_tile_candidate(law, contract, query, candidate) {
            Ok(()) => {
                lowest_qualified_peak = Some(match lowest_qualified_peak {
                    Some(prev) => prev.min(candidate.incremental_peak_bytes),
                    None => candidate.incremental_peak_bytes,
                });
                if budget.fits(candidate.incremental_peak_bytes) {
                    return Ok(candidate);
                }
            }
            Err(refusal) => {
                skipped_reasons.push(refusal.to_string());
                if first_refusal.is_none() {
                    first_refusal = Some(refusal);
                }
            }
        }
    }

    if lowest_qualified_peak.is_none() && candidates.len() == 1 {
        if let Some(refusal) = first_refusal {
            return Err(refusal);
        }
    }

    Err(R2AdmissionRefusal::InsufficientEquivalentBudget {
        effective_budget_bytes: budget.effective_bytes(),
        lowest_qualified_peak_bytes: lowest_qualified_peak,
        skipped_reasons,
    })
}

// -------------------------------------------------------------------------------------------------
// SW-7009 (MEM-1 / MEM-4 / DEC-8): R3 Bounded Attention & R4 Block Residency Equivalent Admission
// -------------------------------------------------------------------------------------------------

/// One R3 bounded-attention candidate evaluated against `FeatureClass::Equivalent`, `AttentionOp`
/// score-budget rules, and retained workspace pricing (`SW-7009` / `MEM-1` / `MEM-4` / `DEC-8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalentR3Candidate {
    pub id: String,
    pub feature_class: FeatureClass,
    pub max_score_elements: u64,
    pub chunk_axis: crate::attention::AttnChunkAxis,
    /// Must remain `false`: R3 admission never downgrades or switches quantization tiers.
    pub changes_quantization_tier: bool,
    /// Must remain `false`: R3 admission never injects `low_res_start`, chained passes, or recipes.
    pub alters_recipe_trajectory: bool,
    /// Total incremental peak bytes (including retained R3 attention score & cuBLAS workspaces).
    pub incremental_peak_bytes: u64,
}

impl EquivalentR3Candidate {
    /// Construct a standard [`FeatureClass::Equivalent`] R3 bounded-attention candidate.
    pub fn equivalent(
        id: impl Into<String>,
        max_score_elements: u64,
        chunk_axis: crate::attention::AttnChunkAxis,
        incremental_peak_bytes: u64,
    ) -> Self {
        Self {
            id: id.into(),
            feature_class: FeatureClass::Equivalent,
            max_score_elements,
            chunk_axis,
            changes_quantization_tier: false,
            alters_recipe_trajectory: false,
            incremental_peak_bytes,
        }
    }
}

/// Typed refusal reason returned when R3 bounded-attention qualification or admission fails closed
/// (`SW-7009` / `MEM-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum R3AdmissionRefusal {
    /// Candidate is non-`Equivalent` (`Recipe` or `Diagnostic`), mutates quant tier, or alters trajectory.
    ForbiddenNonEquivalentFeature {
        candidate_id: String,
        feature_class: FeatureClass,
        changes_quantization_tier: bool,
        alters_recipe_trajectory: bool,
    },
    /// Candidate declares an invalid score budget (zero) or violates the published R3 domain.
    InvalidAttentionBudget {
        candidate_id: String,
        reason: String,
    },
    /// Contract does not implement `MemoryStrategy::ChunkedAttention` or publishes an empty domain.
    BoundedAttentionNotImplemented { provider_id: String, reason: String },
    /// Qualified `FeatureClass::Equivalent` candidates do not fit `budget`, or all candidates failed.
    InsufficientEquivalentBudget {
        effective_budget_bytes: u64,
        lowest_qualified_peak_bytes: Option<u64>,
        skipped_reasons: Vec<String>,
    },
}

impl std::fmt::Display for R3AdmissionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ForbiddenNonEquivalentFeature {
                candidate_id,
                feature_class,
                changes_quantization_tier,
                alters_recipe_trajectory,
            } => write!(
                f,
                "R3 admission candidate '{candidate_id}' violates MEM-4/DEC-8 (class={}, \
                 changes_quantization_tier={changes_quantization_tier}, \
                 alters_recipe_trajectory={alters_recipe_trajectory})",
                feature_class.as_str()
            ),
            Self::InvalidAttentionBudget {
                candidate_id,
                reason,
            } => write!(
                f,
                "R3 candidate '{candidate_id}' rejected: {reason}"
            ),
            Self::BoundedAttentionNotImplemented {
                provider_id,
                reason,
            } => write!(
                f,
                "provider '{provider_id}' does not admit R3 bounded attention: {reason}"
            ),
            Self::InsufficientEquivalentBudget {
                effective_budget_bytes,
                lowest_qualified_peak_bytes,
                skipped_reasons,
            } => write!(
                f,
                "no qualified FeatureClass::Equivalent R3 attention candidate fits budget \
                 {effective_budget_bytes} B (lowest_qualified_peak_bytes={lowest_qualified_peak_bytes:?}, \
                 skipped={skipped_reasons:?})"
            ),
        }
    }
}

impl From<R3AdmissionRefusal> for Error {
    fn from(value: R3AdmissionRefusal) -> Self {
        Self::Unsupported(value.to_string())
    }
}

/// Qualify one R3 bounded-attention candidate against `MEM-4`/`DEC-8` and (when supplied) a
/// [`MemoryProviderContract`].
pub fn qualify_r3_attention_candidate(
    contract: Option<&MemoryProviderContract>,
    candidate: &EquivalentR3Candidate,
) -> std::result::Result<(), R3AdmissionRefusal> {
    if candidate.feature_class != FeatureClass::Equivalent
        || candidate.changes_quantization_tier
        || candidate.alters_recipe_trajectory
    {
        return Err(R3AdmissionRefusal::ForbiddenNonEquivalentFeature {
            candidate_id: candidate.id.clone(),
            feature_class: candidate.feature_class,
            changes_quantization_tier: candidate.changes_quantization_tier,
            alters_recipe_trajectory: candidate.alters_recipe_trajectory,
        });
    }
    if candidate.max_score_elements == 0 {
        return Err(R3AdmissionRefusal::InvalidAttentionBudget {
            candidate_id: candidate.id.clone(),
            reason: "max_score_elements must be >= 1".to_owned(),
        });
    }
    if let Some(contract) = contract {
        let Some(cap) = contract.capability(MemoryStrategy::BoundedAttention) else {
            return Err(R3AdmissionRefusal::BoundedAttentionNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: "contract does not declare MemoryStrategy::BoundedAttention".to_owned(),
            });
        };
        if cap.support != MemoryStrategySupport::Implemented {
            return Err(R3AdmissionRefusal::BoundedAttentionNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: format!("BoundedAttention support is {:?}", cap.support),
            });
        }
        if !cap.parameters.attention_chunk_sizes.is_empty() {
            let published = &cap.parameters.attention_chunk_sizes;
            match candidate.chunk_axis {
                crate::attention::AttnChunkAxis::QueryRows => {
                    if !published
                        .iter()
                        .any(|&s| u64::from(s) == candidate.max_score_elements)
                    {
                        return Err(R3AdmissionRefusal::InvalidAttentionBudget {
                            candidate_id: candidate.id.clone(),
                            reason: format!(
                                "max_score_elements {} is not in published attention_chunk_sizes {:?}",
                                candidate.max_score_elements, published
                            ),
                        });
                    }
                }
                crate::attention::AttnChunkAxis::Heads
                | crate::attention::AttnChunkAxis::HeadsRecomputed => {
                    let max_published = published.iter().copied().max().unwrap_or(0);
                    if candidate.max_score_elements > u64::from(max_published) {
                        return Err(R3AdmissionRefusal::InvalidAttentionBudget {
                            candidate_id: candidate.id.clone(),
                            reason: format!(
                                "head-chunked max_score_elements {} exceeds max published attention_chunk_sizes {} (published {:?})",
                                candidate.max_score_elements, max_published, published
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Select the first budget-fitting R3 bounded-attention candidate that passes
/// [`qualify_r3_attention_candidate`] (`SW-7009` / `MEM-4` / `DEC-8`).
pub fn select_equivalent_r3_admission<'a>(
    budget: MemoryBudget,
    contract: Option<&MemoryProviderContract>,
    candidates: &'a [EquivalentR3Candidate],
) -> std::result::Result<&'a EquivalentR3Candidate, R3AdmissionRefusal> {
    if let Some(contract) = contract {
        let Some(cap) = contract.capability(MemoryStrategy::BoundedAttention) else {
            return Err(R3AdmissionRefusal::BoundedAttentionNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: "contract does not declare MemoryStrategy::BoundedAttention".to_owned(),
            });
        };
        if cap.support != MemoryStrategySupport::Implemented {
            return Err(R3AdmissionRefusal::BoundedAttentionNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: format!("BoundedAttention support is {:?}", cap.support),
            });
        }
    }

    let mut lowest_qualified_peak: Option<u64> = None;
    let mut skipped_reasons = Vec::new();
    let mut first_refusal: Option<R3AdmissionRefusal> = None;

    for candidate in candidates {
        match qualify_r3_attention_candidate(contract, candidate) {
            Ok(()) => {
                lowest_qualified_peak = Some(match lowest_qualified_peak {
                    Some(prev) => prev.min(candidate.incremental_peak_bytes),
                    None => candidate.incremental_peak_bytes,
                });
                if budget.fits(candidate.incremental_peak_bytes) {
                    return Ok(candidate);
                }
            }
            Err(refusal) => {
                skipped_reasons.push(refusal.to_string());
                if first_refusal.is_none() {
                    first_refusal = Some(refusal);
                }
            }
        }
    }

    if lowest_qualified_peak.is_none() && candidates.len() == 1 {
        if let Some(refusal) = first_refusal {
            return Err(refusal);
        }
    }

    Err(R3AdmissionRefusal::InsufficientEquivalentBudget {
        effective_budget_bytes: budget.effective_bytes(),
        lowest_qualified_peak_bytes: lowest_qualified_peak,
        skipped_reasons,
    })
}

/// One R4 block-residency candidate evaluated against `FeatureClass::Equivalent`,
/// `BlockStackLayout` / `WeightPlan.blocks`, and window-transfer + retained-workspace pricing
/// (`SW-7009` / `MEM-1` / `MEM-4` / `DEC-8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalentR4Candidate {
    pub id: String,
    pub feature_class: FeatureClass,
    pub window_size: u32,
    /// Must remain `false`: R4 admission never downgrades or switches quantization tiers.
    pub changes_quantization_tier: bool,
    /// Must remain `false`: R4 admission never injects `low_res_start`, chained passes, or recipes.
    pub alters_recipe_trajectory: bool,
    /// Exact window-transfer & retained-workspace pricing computed by `BlockStack`.
    pub window_pricing: crate::block_stack::BlockWindowPricing,
}

impl EquivalentR4Candidate {
    /// Construct a standard [`FeatureClass::Equivalent`] R4 block-residency candidate from a
    /// [`crate::block_stack::BlockWindowPricing`] receipt.
    pub fn equivalent(
        id: impl Into<String>,
        window_pricing: crate::block_stack::BlockWindowPricing,
    ) -> Self {
        Self {
            id: id.into(),
            feature_class: FeatureClass::Equivalent,
            window_size: window_pricing.window_size as u32,
            changes_quantization_tier: false,
            alters_recipe_trajectory: false,
            window_pricing,
        }
    }

    /// Total priced device residency peak (root + active window + adapters + retained workspaces).
    pub const fn peak_device_residency_bytes(&self) -> u64 {
        self.window_pricing.peak_device_residency_bytes
    }
}

/// Typed refusal reason returned when R4 block-residency qualification or admission fails closed
/// (`SW-7009` / `MEM-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum R4AdmissionRefusal {
    /// Candidate is non-`Equivalent` (`Recipe` or `Diagnostic`), mutates quant tier, or alters trajectory.
    ForbiddenNonEquivalentFeature {
        candidate_id: String,
        feature_class: FeatureClass,
        changes_quantization_tier: bool,
        alters_recipe_trajectory: bool,
    },
    /// Route declares no streamable indexed block stack in `WeightPlan.blocks` / `BlockStackLayout`.
    NonStreamableBlockStack { architecture_id: String },
    /// Candidate window size violates block-stack bounds (`1..=block_count`) or published window domain.
    InvalidWindowSize {
        candidate_id: String,
        reason: String,
    },
    /// Contract does not implement `MemoryStrategy::BoundedTransformerResidency`.
    BlockResidencyNotImplemented { provider_id: String, reason: String },
    /// Qualified `FeatureClass::Equivalent` candidates do not fit `budget`, or all candidates failed.
    InsufficientEquivalentBudget {
        effective_budget_bytes: u64,
        lowest_qualified_peak_bytes: Option<u64>,
        skipped_reasons: Vec<String>,
    },
}

impl std::fmt::Display for R4AdmissionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ForbiddenNonEquivalentFeature {
                candidate_id,
                feature_class,
                changes_quantization_tier,
                alters_recipe_trajectory,
            } => write!(
                f,
                "R4 admission candidate '{candidate_id}' violates MEM-4/DEC-8 (class={}, \
                 changes_quantization_tier={changes_quantization_tier}, \
                 alters_recipe_trajectory={alters_recipe_trajectory})",
                feature_class.as_str()
            ),
            Self::NonStreamableBlockStack { architecture_id } => write!(
                f,
                "block stack '{architecture_id}' declares no streamable indexed block groups"
            ),
            Self::InvalidWindowSize {
                candidate_id,
                reason,
            } => write!(f, "R4 candidate '{candidate_id}' rejected: {reason}"),
            Self::BlockResidencyNotImplemented {
                provider_id,
                reason,
            } => write!(
                f,
                "provider '{provider_id}' does not admit R4 block residency: {reason}"
            ),
            Self::InsufficientEquivalentBudget {
                effective_budget_bytes,
                lowest_qualified_peak_bytes,
                skipped_reasons,
            } => write!(
                f,
                "no qualified FeatureClass::Equivalent R4 block-residency candidate fits budget \
                 {effective_budget_bytes} B (lowest_qualified_peak_bytes={lowest_qualified_peak_bytes:?}, \
                 skipped={skipped_reasons:?})"
            ),
        }
    }
}

impl From<R4AdmissionRefusal> for Error {
    fn from(value: R4AdmissionRefusal) -> Self {
        Self::Unsupported(value.to_string())
    }
}

/// Qualify one R4 block-residency candidate against `MEM-4`/`DEC-8`, [`crate::block_stack::BlockStackLayout`],
/// and (when supplied) a [`MemoryProviderContract`].
pub fn qualify_r4_block_window_candidate(
    layout: &crate::block_stack::BlockStackLayout,
    contract: Option<&MemoryProviderContract>,
    candidate: &EquivalentR4Candidate,
) -> std::result::Result<(), R4AdmissionRefusal> {
    if candidate.feature_class != FeatureClass::Equivalent
        || candidate.changes_quantization_tier
        || candidate.alters_recipe_trajectory
    {
        return Err(R4AdmissionRefusal::ForbiddenNonEquivalentFeature {
            candidate_id: candidate.id.clone(),
            feature_class: candidate.feature_class,
            changes_quantization_tier: candidate.changes_quantization_tier,
            alters_recipe_trajectory: candidate.alters_recipe_trajectory,
        });
    }
    if !layout.is_streamable() {
        return Err(R4AdmissionRefusal::NonStreamableBlockStack {
            architecture_id: layout.architecture_id.clone(),
        });
    }
    let max_streamable_blocks = layout
        .groups
        .iter()
        .filter(|g| g.streamable)
        .map(|g| g.count)
        .max()
        .unwrap_or(0);
    if candidate.window_size == 0
        || (candidate.window_size as usize) > max_streamable_blocks
        || candidate.window_pricing.window_size != candidate.window_size as usize
    {
        return Err(R4AdmissionRefusal::InvalidWindowSize {
            candidate_id: candidate.id.clone(),
            reason: format!(
                "window_size {} invalid for streamable stack max_blocks={} (priced window={})",
                candidate.window_size, max_streamable_blocks, candidate.window_pricing.window_size
            ),
        });
    }
    if let Some(contract) = contract {
        let Some(cap) = contract.capability(MemoryStrategy::BoundedTransformerResidency) else {
            return Err(R4AdmissionRefusal::BlockResidencyNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: "contract does not declare MemoryStrategy::BoundedTransformerResidency"
                    .to_owned(),
            });
        };
        if cap.support != MemoryStrategySupport::Implemented {
            return Err(R4AdmissionRefusal::BlockResidencyNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: format!("BoundedTransformerResidency support is {:?}", cap.support),
            });
        }
        if !cap.parameters.transformer_window_sizes.is_empty()
            && !cap
                .parameters
                .transformer_window_sizes
                .contains(&candidate.window_size)
        {
            return Err(R4AdmissionRefusal::InvalidWindowSize {
                candidate_id: candidate.id.clone(),
                reason: format!(
                    "window_size {} is not in published transformer_window_sizes {:?}",
                    candidate.window_size, cap.parameters.transformer_window_sizes
                ),
            });
        }
    }
    Ok(())
}

/// Select the first budget-fitting R4 block-residency candidate that passes
/// [`qualify_r4_block_window_candidate`] (`SW-7009` / `MEM-4` / `DEC-8`).
pub fn select_equivalent_r4_admission<'a>(
    budget: MemoryBudget,
    layout: &crate::block_stack::BlockStackLayout,
    contract: Option<&MemoryProviderContract>,
    candidates: &'a [EquivalentR4Candidate],
) -> std::result::Result<&'a EquivalentR4Candidate, R4AdmissionRefusal> {
    if !layout.is_streamable() {
        return Err(R4AdmissionRefusal::NonStreamableBlockStack {
            architecture_id: layout.architecture_id.clone(),
        });
    }
    if let Some(contract) = contract {
        let Some(cap) = contract.capability(MemoryStrategy::BoundedTransformerResidency) else {
            return Err(R4AdmissionRefusal::BlockResidencyNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: "contract does not declare MemoryStrategy::BoundedTransformerResidency"
                    .to_owned(),
            });
        };
        if cap.support != MemoryStrategySupport::Implemented {
            return Err(R4AdmissionRefusal::BlockResidencyNotImplemented {
                provider_id: contract.provider_id.clone(),
                reason: format!("BoundedTransformerResidency support is {:?}", cap.support),
            });
        }
    }

    let mut lowest_qualified_peak: Option<u64> = None;
    let mut skipped_reasons = Vec::new();
    let mut first_refusal: Option<R4AdmissionRefusal> = None;

    for candidate in candidates {
        match qualify_r4_block_window_candidate(layout, contract, candidate) {
            Ok(()) => {
                let peak = candidate.peak_device_residency_bytes();
                lowest_qualified_peak = Some(match lowest_qualified_peak {
                    Some(prev) => prev.min(peak),
                    None => peak,
                });
                if budget.fits(peak) {
                    return Ok(candidate);
                }
            }
            Err(refusal) => {
                skipped_reasons.push(refusal.to_string());
                if first_refusal.is_none() {
                    first_refusal = Some(refusal);
                }
            }
        }
    }

    if lowest_qualified_peak.is_none() && candidates.len() == 1 {
        if let Some(refusal) = first_refusal {
            return Err(refusal);
        }
    }

    Err(R4AdmissionRefusal::InsufficientEquivalentBudget {
        effective_budget_bytes: budget.effective_bytes(),
        lowest_qualified_peak_bytes: lowest_qualified_peak,
        skipped_reasons,
    })
}

// -------------------------------------------------------------------------------------------------
// SW-7011 (PAT-2 / MEM-1 / MEM-4 / DEC-8 / AP3):
// Generic FeatureRegistry-Driven Equivalent-Rung Admission Discovery & Selection
// -------------------------------------------------------------------------------------------------

/// One applicable `FeatureClass::Equivalent` memory measure discovered structurally from a
/// [`crate::FeatureRegistry`] for a route (`SW-7011` / `PAT-2` / `MEM-4` / `DEC-8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredEquivalentMeasure {
    pub feature_id: &'static str,
    pub version: u32,
    pub feature_class: FeatureClass,
    pub measure: crate::feature::EquivalentMemoryMeasureSpec,
    pub hook_points: Vec<crate::feature::HookPoint>,
    pub memory_effect: crate::feature::FeatureMemoryEffect,
}

/// One priced candidate produced by evaluating a discovered [`DiscoveredEquivalentMeasure`]
/// against a request's memory geometry (`SW-7011` / `PAT-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PricedEquivalentMeasureCandidate {
    /// Feature ID from [`crate::FeatureSpec::id`] (discovered dynamically; never hardcoded).
    pub feature_id: &'static str,
    /// Shared layer owning this equivalent measure (e.g. `"AttentionOp"`, `"BlockStack"`).
    pub shared_layer: &'static str,
    /// Underlying [`MemoryStrategy`] rung bridged into existing `MemoryProviderContract` /
    /// SceneWorks admission without admission edits.
    pub strategy: MemoryStrategy,
    /// Declared quality-preservation bound for this equivalent measure.
    pub quality_bound: &'static str,
    /// Declared memory-reduction law for this equivalent measure.
    pub memory_reduction_law: &'static str,
    /// Resulting priced peak bytes if this measure is activated.
    pub priced_peak_bytes: u64,
    /// Bytes saved relative to `baseline_peak_bytes`.
    pub bytes_saved: u64,
    /// Parameter summary describing the chosen configuration (e.g. `"head_chunk_size=8"`).
    pub parameter_summary: String,
}

/// Admitted decision returned by [`select_equivalent_feature_admission`] (`SW-7011` / `PAT-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalentFeatureAdmissionDecision {
    pub route_id: String,
    pub effective_budget_bytes: u64,
    pub baseline_peak_bytes: u64,
    /// Selected equivalent measure, or `None` when `baseline_peak_bytes` already fits `budget`
    /// (`AP3`: disabled measures remain byte-for-byte inert with zero overhead).
    pub selected: Option<PricedEquivalentMeasureCandidate>,
    /// Bridged [`MemoryStrategy`] rung for existing SceneWorks admission contracts
    /// (`MemoryStrategy::Resident` when baseline fits; `selected.strategy` otherwise).
    pub bridged_strategy: MemoryStrategy,
    /// All applicable equivalent memory measures discovered from `FeatureRegistry` for `route`.
    pub discovered_measures: Vec<DiscoveredEquivalentMeasure>,
    /// Non-equivalent (`Recipe` / `Diagnostic`) features observed in the registry and explicitly
    /// excluded from admission selection (`MEM-4` / `DEC-8`).
    pub skipped_non_equivalent_features: Vec<&'static str>,
}

/// Typed refusal returned when registry-driven equivalent-feature admission cannot fit a request
/// (`SW-7011` / `PAT-2` / `MEM-4` / `DEC-8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EquivalentFeatureAdmissionRefusal {
    /// No applicable `FeatureClass::Equivalent` memory measure brought `baseline_peak_bytes`
    /// within `effective_budget_bytes`.
    InsufficientEquivalentMeasures {
        route_id: String,
        effective_budget_bytes: u64,
        baseline_peak_bytes: u64,
        lowest_equivalent_peak_bytes: Option<u64>,
        evaluated_measures: Vec<PricedEquivalentMeasureCandidate>,
        skipped_non_equivalent_features: Vec<&'static str>,
    },
}

impl std::fmt::Display for EquivalentFeatureAdmissionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InsufficientEquivalentMeasures {
                route_id,
                effective_budget_bytes,
                baseline_peak_bytes,
                lowest_equivalent_peak_bytes,
                evaluated_measures,
                skipped_non_equivalent_features,
            } => write!(
                f,
                "route '{route_id}': no applicable FeatureClass::Equivalent measure fits effective budget \
                 {effective_budget_bytes} B (baseline={baseline_peak_bytes} B, \
                 lowest_equivalent_peak={lowest_equivalent_peak_bytes:?}, \
                 evaluated={}, skipped_non_equivalent={skipped_non_equivalent_features:?})",
                evaluated_measures.len()
            ),
        }
    }
}

impl From<EquivalentFeatureAdmissionRefusal> for Error {
    fn from(value: EquivalentFeatureAdmissionRefusal) -> Self {
        Self::Unsupported(value.to_string())
    }
}

/// Structurally discover every applicable `FeatureClass::Equivalent` memory measure registered in
/// `registry` for `route` (`SW-7011` / `PAT-2` / `MEM-4` / `DEC-8`).
///
/// Guarantees:
/// - **Zero hardcoded feature IDs**: any newly registered `FeatureSpec` with
///   `class() == FeatureClass::Equivalent`, `equivalent_memory_measure() == Some(...)`, and
///   structural applicability on `route` is discovered automatically.
/// - **`MEM-4` / `DEC-8`**: `FeatureClass::Recipe` and `FeatureClass::Diagnostic` features are
///   unconditionally excluded even if applicable or declaring a measure spec.
/// - **Deterministic order**: sorted by `(measure.strategy, feature_id)`, independent of
///   registration order in `registry`.
pub fn discover_equivalent_feature_measures(
    registry: &crate::FeatureRegistry,
    route: &crate::FeatureRouteStructure,
) -> Vec<DiscoveredEquivalentMeasure> {
    let mut discovered = Vec::new();
    for spec in registry.specs() {
        if spec.class() != FeatureClass::Equivalent {
            continue;
        }
        let Some(measure) = spec.equivalent_memory_measure() else {
            continue;
        };
        if !measure.reduces_activation_or_residency_peak {
            continue;
        }
        let app = spec.applicability(route);
        if !app.applicable {
            continue;
        }
        discovered.push(DiscoveredEquivalentMeasure {
            feature_id: spec.id(),
            version: spec.version(),
            feature_class: spec.class(),
            measure,
            hook_points: app.hook_points,
            memory_effect: app.memory_effect,
        });
    }
    discovered.sort_by_key(|entry| (entry.measure.strategy, entry.feature_id));
    discovered
}

/// Generic, `FeatureRegistry`-driven equivalent-rung admission discovery and selection
/// (`SW-7011` / `PAT-2` / `MEM-1` / `MEM-4` / `DEC-8` / `AP3`).
///
/// Discovers all applicable `FeatureClass::Equivalent` memory measures from `registry` for
/// `route` without hardcoding feature IDs, skips all `Recipe` and `Diagnostic` specs (`MEM-4`),
/// prices each discovered measure via `price_measure`, and selects the minimal sufficient
/// equivalent adjustment in least-cost rung order (`MemoryStrategy` ascending, minimal reduction
/// that still fits `budget` within a rung, deterministic `feature_id` tie-break).
///
/// - When `budget.fits(baseline_peak_bytes)`, returns `selected: None` and
///   `bridged_strategy: MemoryStrategy::Resident` (`AP3`: disabled measures are inert).
/// - When `contract` is `Some(...)`, only measures whose bridged `MemoryStrategy` rung is
///   `MemoryStrategySupport::Implemented` on `contract` are admissible.
/// - Fails closed with [`EquivalentFeatureAdmissionRefusal::InsufficientEquivalentMeasures`] when
///   no applicable equivalent measure brings peak demand within `budget`.
pub fn select_equivalent_feature_admission<F>(
    registry: &crate::FeatureRegistry,
    route: &crate::FeatureRouteStructure,
    budget: MemoryBudget,
    baseline_peak_bytes: u64,
    contract: Option<&MemoryProviderContract>,
    mut price_measure: F,
) -> std::result::Result<EquivalentFeatureAdmissionDecision, EquivalentFeatureAdmissionRefusal>
where
    F: FnMut(&DiscoveredEquivalentMeasure, u64) -> Option<(u64, String)>,
{
    let mut skipped_non_equivalent_features: Vec<&'static str> = registry
        .specs()
        .iter()
        .filter(|spec| spec.class() != FeatureClass::Equivalent)
        .map(|spec| spec.id())
        .collect();
    skipped_non_equivalent_features.sort_unstable();

    let discovered_measures = discover_equivalent_feature_measures(registry, route);

    if budget.fits(baseline_peak_bytes) {
        return Ok(EquivalentFeatureAdmissionDecision {
            route_id: route.route_id.clone(),
            effective_budget_bytes: budget.effective_bytes(),
            baseline_peak_bytes,
            selected: None,
            bridged_strategy: MemoryStrategy::Resident,
            discovered_measures,
            skipped_non_equivalent_features,
        });
    }

    let mut evaluated = Vec::new();
    for entry in &discovered_measures {
        if let Some(provider_contract) = contract {
            let implemented = provider_contract
                .capability(entry.measure.strategy)
                .is_some_and(|cap| cap.support == MemoryStrategySupport::Implemented);
            if !implemented {
                continue;
            }
        }
        let Some((priced_peak_bytes, parameter_summary)) =
            price_measure(entry, baseline_peak_bytes)
        else {
            continue;
        };
        evaluated.push(PricedEquivalentMeasureCandidate {
            feature_id: entry.feature_id,
            shared_layer: entry.measure.shared_layer,
            strategy: entry.measure.strategy,
            quality_bound: entry.measure.quality_bound,
            memory_reduction_law: entry.measure.memory_reduction_law,
            priced_peak_bytes,
            bytes_saved: baseline_peak_bytes.saturating_sub(priced_peak_bytes),
            parameter_summary,
        });
    }

    // Least-cost strategy rung first; within the same rung, prefer the minimal sufficient
    // intervention (highest priced_peak_bytes that still fits budget), deterministic by feature_id.
    evaluated.sort_by_key(|cand| {
        (
            cand.strategy,
            std::cmp::Reverse(cand.priced_peak_bytes),
            cand.feature_id,
        )
    });

    let lowest_equivalent_peak_bytes = evaluated.iter().map(|c| c.priced_peak_bytes).min();

    if let Some(chosen) = evaluated
        .iter()
        .find(|cand| budget.fits(cand.priced_peak_bytes))
        .cloned()
    {
        let bridged_strategy = chosen.strategy;
        return Ok(EquivalentFeatureAdmissionDecision {
            route_id: route.route_id.clone(),
            effective_budget_bytes: budget.effective_bytes(),
            baseline_peak_bytes,
            selected: Some(chosen),
            bridged_strategy,
            discovered_measures,
            skipped_non_equivalent_features,
        });
    }

    Err(
        EquivalentFeatureAdmissionRefusal::InsufficientEquivalentMeasures {
            route_id: route.route_id.clone(),
            effective_budget_bytes: budget.effective_bytes(),
            baseline_peak_bytes,
            lowest_equivalent_peak_bytes,
            evaluated_measures: evaluated,
            skipped_non_equivalent_features,
        },
    )
}

/// Bridge [`crate::HeadChunkedAttentionFeature`] directly into the existing R3
/// [`EquivalentR3Candidate`] / [`MemoryStrategy::BoundedAttention`] contract (`SW-7011` / `PAT-2`).
///
/// Prices the head-partitioned score and workspace footprint through `AttentionOp`'s
/// [`crate::attention::price_head_chunked_r3_attention`] so SceneWorks' existing R3 admission
/// (`select_equivalent_r3_admission` and `MemoryProviderContract`) prices and selects head-chunked
/// attention with zero edits to SceneWorks admission. Fails closed with [`Error::Unsupported`]
/// when `base_policy.kernel` is [`crate::attention::AttnKernelPreference::Bf16RoundedEager`].
pub fn price_head_chunked_r3_candidate(
    id: impl Into<String>,
    non_attention_peak_bytes: u64,
    shape: crate::attention::R3AttentionShape,
    head_chunk_size: u32,
    base_policy: crate::attention::AttnPolicy<'_>,
    score_bytes_per_element: Option<u64>,
    cublas_workspace_bytes: u64,
) -> Result<EquivalentR3Candidate> {
    let priced = crate::attention::price_head_chunked_r3_attention(
        shape,
        Some(head_chunk_size),
        base_policy,
        score_bytes_per_element,
        cublas_workspace_bytes,
    )?;
    let incremental_peak_bytes = non_attention_peak_bytes
        .checked_add(priced.retained_workspace_bytes)
        .ok_or_else(|| Error::Msg("head-chunked R3 candidate peak byte overflow".into()))?;
    Ok(EquivalentR3Candidate::equivalent(
        id,
        priced.active_score_elements.max(1),
        crate::attention::AttnChunkAxis::Heads,
        incremental_peak_bytes,
    ))
}

// -------------------------------------------------------------------------------------------------
// B4 Closure Witness (§6.12, E4, SW-6941): Six-Buffer Transition Ceiling, Exact-Fit / One-Byte-Under
// Fixture, and Fail-Closed Real-Evidence Posture
// -------------------------------------------------------------------------------------------------

/// Exact measured SC-15823 Candle `flux1_dev` q4 `1024x1024` T2I (batch 1, 8 steps, seed 42,
/// `Resident`) ordinary peak in bytes (`17,651,074,970 B`).
pub const CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES: u64 = 17_651_074_970;

/// Reduced fp32 latent buffer bytes at `512x512` (`1 x 16 x 64 x 64 x 4 B = 262,144 B`).
pub const FLUX1_LOW_RES_512_FP32_LATENT_BYTES: u64 = 262_144;

/// Full fp32 latent buffer bytes at `1024x1024` (`1 x 16 x 128 x 128 x 4 B = 1,048,576 B`).
pub const FLUX1_FULL_RES_1024_FP32_LATENT_BYTES: u64 = 1_048_576;

/// Six-buffer fp32 transition workspace ceiling at `512x512 -> 1024x1024` (`2 * 262,144 + 4 * 1,048,576 = 4,718,592 B`, `4.5 MiB`).
pub const FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES: u64 = 4_718_592;

/// Exact conditional peak for SC-15823 Candle `flux1_dev` q4 `1024x1024` + 6-buffer transition ceiling
/// (`17,651,074,970 + 4,718,592 = 17,655,793,562 B`).
pub const CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES: u64 =
    CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES + FLUX1_LOW_RES_1024_SIX_BUFFER_CEILING_BYTES;

/// Exact breakdown of the six simultaneously live fp32 transition buffers for `low_res_start` (`§6.12`, `B4`).
///
/// The six buffers are:
/// 1. `reduced_packed_source_bytes`: reduced packed source/clean estimate in fp32 (`B * C * H_low * W_low * 4`)
/// 2. `reduced_unpacked_clean_bytes`: reduced unpacked `[B, C, H_low, W_low]` clean estimate in fp32
/// 3. `full_resized_clean_bytes`: full-resolution `[B, C, H_full, W_full]` bilinear-resized clean estimate in fp32
/// 4. `full_transition_noise_bytes`: independent full-resolution `[B, C, H_full, W_full]` Gaussian transition noise in fp32
/// 5. `full_re_noised_blend_bytes`: full-resolution `[B, C, H_full, W_full]` blended `x(sigma_K)` in fp32
/// 6. `full_repacked_destination_bytes`: full-resolution packed destination `[B, T_full, C * P^2]` in fp32 (before/during cast)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LowResTransitionSixBufferCeiling {
    pub batch: u32,
    pub latent_channels: u32,
    pub vae_spatial_scale: u32,
    pub low_width: u32,
    pub low_height: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub reduced_latent_fp32_bytes: u64,
    pub full_latent_fp32_bytes: u64,
    pub reduced_packed_source_bytes: u64,
    pub reduced_unpacked_clean_bytes: u64,
    pub full_resized_clean_bytes: u64,
    pub full_transition_noise_bytes: u64,
    pub full_re_noised_blend_bytes: u64,
    pub full_repacked_destination_bytes: u64,
    pub total_six_buffer_ceiling_bytes: u64,
}

impl LowResTransitionSixBufferCeiling {
    /// Compute the exact six-buffer fp32 transition workspace ceiling for a resolved `low_res_start` plan (`§6.12`, `B4`).
    pub fn compute(
        plan: &ResolvedLowResStartPlan,
        batch: u32,
        latent_channels: u32,
        vae_spatial_scale: u32,
    ) -> Result<Self> {
        if batch == 0 || latent_channels == 0 || vae_spatial_scale == 0 {
            return Err(Error::Unsupported(
                "LowResTransitionSixBufferCeiling::compute: batch, latent_channels, and vae_spatial_scale must be non-zero".into(),
            ));
        }
        if !plan.low_width.is_multiple_of(vae_spatial_scale)
            || !plan.low_height.is_multiple_of(vae_spatial_scale)
            || !plan.full_width.is_multiple_of(vae_spatial_scale)
            || !plan.full_height.is_multiple_of(vae_spatial_scale)
        {
            return Err(Error::Unsupported(
                "LowResTransitionSixBufferCeiling::compute: dimensions must be multiples of vae_spatial_scale".into(),
            ));
        }
        let low_lat_w = u64::from(plan.low_width / vae_spatial_scale);
        let low_lat_h = u64::from(plan.low_height / vae_spatial_scale);
        let full_lat_w = u64::from(plan.full_width / vae_spatial_scale);
        let full_lat_h = u64::from(plan.full_height / vae_spatial_scale);
        let b_c = u64::from(batch)
            .checked_mul(u64::from(latent_channels))
            .ok_or_else(|| Error::Msg("six-buffer batch*channels overflow".into()))?;

        let reduced_latent_fp32_bytes = b_c
            .checked_mul(low_lat_h)
            .and_then(|v| v.checked_mul(low_lat_w))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Error::Msg("six-buffer reduced latent byte overflow".into()))?;

        let full_latent_fp32_bytes = b_c
            .checked_mul(full_lat_h)
            .and_then(|v| v.checked_mul(full_lat_w))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Error::Msg("six-buffer full latent byte overflow".into()))?;

        let two_reduced = reduced_latent_fp32_bytes
            .checked_mul(2)
            .ok_or_else(|| Error::Msg("six-buffer 2*reduced overflow".into()))?;
        let four_full = full_latent_fp32_bytes
            .checked_mul(4)
            .ok_or_else(|| Error::Msg("six-buffer 4*full overflow".into()))?;
        let total_six_buffer_ceiling_bytes = two_reduced
            .checked_add(four_full)
            .ok_or_else(|| Error::Msg("six-buffer total ceiling overflow".into()))?;

        Ok(Self {
            batch,
            latent_channels,
            vae_spatial_scale,
            low_width: plan.low_width,
            low_height: plan.low_height,
            full_width: plan.full_width,
            full_height: plan.full_height,
            reduced_latent_fp32_bytes,
            full_latent_fp32_bytes,
            reduced_packed_source_bytes: reduced_latent_fp32_bytes,
            reduced_unpacked_clean_bytes: reduced_latent_fp32_bytes,
            full_resized_clean_bytes: full_latent_fp32_bytes,
            full_transition_noise_bytes: full_latent_fp32_bytes,
            full_re_noised_blend_bytes: full_latent_fp32_bytes,
            full_repacked_destination_bytes: full_latent_fp32_bytes,
            total_six_buffer_ceiling_bytes,
        })
    }
}

/// Trace of the four required increments that must be covered to price a `low_res_start` transition
/// on top of an ordinary single-phase T2I peak (`§6.12`, `E4`, `SW-6941`):
/// 1. `small_grid_forward_covered_by_ordinary_peak`: whether phase-0's forward at `(low_w, low_h)` is
///    provably `<=` the full-grid denoise forward peak covered by `ordinary_t2i_peak_bytes` (by
///    monotonic attention/MLP token area `low_tokens < full_tokens`).
/// 2. `retained_phase1_context_bytes`: extra retained buffers kept live across phase 0 / transition /
///    phase 1 (e.g. phase-1 positional IDs `img_ids` and `PreparedDit` conditioning when phase 0's
///    prepared conditioning is also retained).
/// 3. `solver_snapshot_handoff_bytes`: any solver clean-estimate snapshot or boundary state retained
///    at step `K` (`PreviousEvaluation` cache or `x_sigma_k` input alongside `x0_low`).
/// 4. `endpoint_evaluation_workspace_covered_by_ordinary_peak`: whether the read-only endpoint
///    evaluation at `sigma_K` (when `EstimateSource::EndpointEvaluation` is active) executes at
///    `(low_w, low_h)` before the 6-buffer fp32 resize/renoise allocations and is therefore bounded
///    within the ordinary full-grid forward peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LowResTransitionCoverageTrace {
    pub ordinary_t2i_peak_bytes: u64,
    pub evidence_basis: EvidencePeakBasis,
    pub estimate_source: EstimateSource,
    pub small_grid_forward_covered_by_ordinary_peak: bool,
    pub endpoint_evaluation_workspace_covered_by_ordinary_peak: bool,
    pub retained_phase1_context_bytes: u64,
    pub solver_snapshot_handoff_bytes: u64,
    pub six_buffer_ceiling: LowResTransitionSixBufferCeiling,
}

impl LowResTransitionCoverageTrace {
    /// Total incremental bytes above `ordinary_t2i_peak_bytes` when both the small-grid forward and
    /// any read-only endpoint evaluation workspace are covered by `ordinary_t2i_peak_bytes`.
    pub fn total_incremental_bytes_above_ordinary(&self) -> Result<u64> {
        if !self.small_grid_forward_covered_by_ordinary_peak {
            return Err(Error::Unsupported(
                "low_res_start small-grid forward is not proven covered by the ordinary full-grid peak".into(),
            ));
        }
        if self.estimate_source == EstimateSource::EndpointEvaluation
            && !self.endpoint_evaluation_workspace_covered_by_ordinary_peak
        {
            return Err(Error::Unsupported(
                "low_res_start read-only endpoint evaluation workspace is not proven covered by the ordinary full-grid peak".into(),
            ));
        }
        self.six_buffer_ceiling
            .total_six_buffer_ceiling_bytes
            .checked_add(self.retained_phase1_context_bytes)
            .and_then(|v| v.checked_add(self.solver_snapshot_handoff_bytes))
            .ok_or_else(|| Error::Msg("low_res_start incremental byte bound overflow".into()))
    }

    /// Total bounded request peak (`ordinary_t2i_peak_bytes + total_incremental_bytes_above_ordinary()`).
    pub fn total_bounded_peak_bytes(&self) -> Result<u64> {
        let delta = self.total_incremental_bytes_above_ordinary()?;
        self.ordinary_t2i_peak_bytes
            .checked_add(delta)
            .ok_or_else(|| Error::Msg("low_res_start total bounded peak overflow".into()))
    }
}

/// Posture for pricing a `low_res_start` request against an ordinary T2I evidence cell (`§6.12`, `E4`, `SW-6941`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowResTransitionPricingPosture {
    /// Conditional / bounded-increment mode (`§6.12` exact-fit / one-byte-under witness):
    /// ordinary peak coverage, retained buffers, snapshot, and endpoint workspace are bounded within
    /// `ordinary_t2i_peak_bytes + six_buffer_ceiling_bytes` (with zero unpriced retained delta).
    ConditionalSixBufferIncrement,
    /// Real-evidence posture (`§6.12` fail-closed rule):
    /// when the evidence cell only records an unclassified whole-request high-water mark (`TotalPeak`
    /// copied across phase fields) and no [`LowResTransitionCoverageTrace`] has qualified the cell's
    /// additional live increments (small-grid forward, retained state, snapshot, endpoint workspace),
    /// admission **refuses `low_res_start` with a typed reason before loading** while keeping
    /// ordinary T2I admission completely unchanged.
    UnqualifiedRealEvidence,
    /// Qualified conservative upper bound covering the small-grid forward, retained phase-1 context,
    /// solver snapshot handoff, endpoint evaluation workspace, and the 6-buffer transition ceiling.
    QualifiedConservativeBound(LowResTransitionCoverageTrace),
}

/// Typed refusal reason when `low_res_start` admission is refused before loading (`§6.12`, `E4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowResTransitionAdmissionRefusal {
    /// The cell's evidence only records a whole-request high-water mark (`TotalPeak` copied across
    /// phases) and the new recipe's additional live increments (small-grid forward, retained buffers,
    /// solver snapshot, endpoint evaluation workspace) are unclassified/unpriced for this cell.
    UnpricedTransitionIncrementsOnWholeRequestEvidence {
        route_id: String,
        ordinary_t2i_peak_bytes: u64,
        six_buffer_ceiling_bytes: u64,
        evidence_basis: EvidencePeakBasis,
    },
    /// A coverage trace was supplied, but either the small-grid forward or the endpoint evaluation
    /// workspace was not covered by the ordinary peak.
    IncompleteCoverageProof { route_id: String, reason: String },
    /// The priced peak (`ordinary_t2i_peak_bytes + transition_delta_bytes`) exceeds the caller's
    /// effective memory budget (e.g. one byte under at `17,655,793,561 B` against `17,655,793,562 B`).
    ExceedsEffectiveBudget {
        route_id: String,
        required_peak_bytes: u64,
        effective_budget_bytes: u64,
        deficit_bytes: u64,
    },
}

impl std::fmt::Display for LowResTransitionAdmissionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnpricedTransitionIncrementsOnWholeRequestEvidence {
                route_id,
                ordinary_t2i_peak_bytes,
                six_buffer_ceiling_bytes,
                evidence_basis,
            } => write!(
                f,
                "{route_id}: low_res_start refused fail-closed before load — route evidence records a whole-request high-water mark ({ordinary_t2i_peak_bytes} B, basis={evidence_basis:?}) without a qualified bound for small-grid forward, retained state, snapshot, and endpoint workspace above the {six_buffer_ceiling_bytes} B six-buffer transition ceiling"
            ),
            Self::IncompleteCoverageProof { route_id, reason } => write!(
                f,
                "{route_id}: low_res_start transition coverage proof is incomplete: {reason}"
            ),
            Self::ExceedsEffectiveBudget {
                route_id,
                required_peak_bytes,
                effective_budget_bytes,
                deficit_bytes,
            } => write!(
                f,
                "{route_id}: low_res_start required peak {required_peak_bytes} B exceeds effective budget {effective_budget_bytes} B by {deficit_bytes} B"
            ),
        }
    }
}

/// Admitted memory decision for a request that may or may not activate `low_res_start` (`§6.12`, `E4`, `SW-6941`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowResTransitionAdmissionReceipt {
    pub route_id: String,
    pub low_res_active: bool,
    pub ordinary_t2i_peak_bytes: u64,
    pub transition_delta_bytes: u64,
    pub required_peak_bytes: u64,
    pub effective_budget_bytes: u64,
}

/// Evaluate memory admission for a request on `route_id` with optional `low_res_start` (`§6.12`, `E4`, `SW-6941`).
///
/// Guarantees:
/// - **Ordinary T2I (`low_res_plan == None`) is completely unchanged**: it checks only
///   `budget.fits(ordinary_t2i_peak_bytes)`, independent of whether the evidence basis is a
///   whole-request `TotalPeak` or whether `low_res_start` is qualified.
/// - **Conditional / bounded-increment mode (`LowResTransitionPricingPosture::ConditionalSixBufferIncrement`)**:
///   prices `required_peak_bytes = ordinary_t2i_peak_bytes + six_buffer_ceiling.total_six_buffer_ceiling_bytes`.
///   For SC-15823 Candle `flux1_dev` q4 `1024x1024` (`17,651,074,970 B` + `4,718,592 B`), this admits at
///   exact equality `17,655,793,562 B` and refuses one byte below at `17,655,793,561 B`.
/// - **Fail-closed real-evidence mode (`LowResTransitionPricingPosture::UnqualifiedRealEvidence`)**:
///   refuses `low_res_start` with [`LowResTransitionAdmissionRefusal::UnpricedTransitionIncrementsOnWholeRequestEvidence`]
///   even when `budget` is far above `17,655,793,562 B`, while ordinary T2I (`low_res_plan == None`)
///   on the exact same cell and posture still admits at `17,651,074,970 B`!
/// - **Qualified conservative bound (`LowResTransitionPricingPosture::QualifiedConservativeBound`)**:
///   verifies the trace's small-grid forward and endpoint evaluation coverage and checks
///   `budget.fits(trace.total_bounded_peak_bytes())`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_low_res_transition_admission(
    route_id: &str,
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: EvidencePeakBasis,
    budget: MemoryBudget,
    low_res_plan: Option<&ResolvedLowResStartPlan>,
    batch: u32,
    latent_channels: u32,
    vae_spatial_scale: u32,
    posture: &LowResTransitionPricingPosture,
) -> std::result::Result<LowResTransitionAdmissionReceipt, LowResTransitionAdmissionRefusal> {
    let effective_budget_bytes = budget.effective_bytes();

    // Ordinary T2I (no `low_res_start`) is never altered or refused by transition qualification.
    let Some(plan) = low_res_plan else {
        if budget.fits(ordinary_t2i_peak_bytes) {
            return Ok(LowResTransitionAdmissionReceipt {
                route_id: route_id.to_owned(),
                low_res_active: false,
                ordinary_t2i_peak_bytes,
                transition_delta_bytes: 0,
                required_peak_bytes: ordinary_t2i_peak_bytes,
                effective_budget_bytes,
            });
        }
        return Err(LowResTransitionAdmissionRefusal::ExceedsEffectiveBudget {
            route_id: route_id.to_owned(),
            required_peak_bytes: ordinary_t2i_peak_bytes,
            effective_budget_bytes,
            deficit_bytes: ordinary_t2i_peak_bytes.saturating_sub(effective_budget_bytes),
        });
    };

    let six_buffer =
        LowResTransitionSixBufferCeiling::compute(plan, batch, latent_channels, vae_spatial_scale)
            .map_err(
                |e| LowResTransitionAdmissionRefusal::IncompleteCoverageProof {
                    route_id: route_id.to_owned(),
                    reason: e.to_string(),
                },
            )?;

    let (transition_delta_bytes, required_peak_bytes) = match posture {
        LowResTransitionPricingPosture::UnqualifiedRealEvidence => {
            return Err(
                LowResTransitionAdmissionRefusal::UnpricedTransitionIncrementsOnWholeRequestEvidence {
                    route_id: route_id.to_owned(),
                    ordinary_t2i_peak_bytes,
                    six_buffer_ceiling_bytes: six_buffer.total_six_buffer_ceiling_bytes,
                    evidence_basis,
                },
            );
        }
        LowResTransitionPricingPosture::ConditionalSixBufferIncrement => {
            let delta = six_buffer.total_six_buffer_ceiling_bytes;
            let req_peak = ordinary_t2i_peak_bytes.checked_add(delta).ok_or_else(|| {
                LowResTransitionAdmissionRefusal::IncompleteCoverageProof {
                    route_id: route_id.to_owned(),
                    reason: "conditional low_res_start peak overflow".to_owned(),
                }
            })?;
            (delta, req_peak)
        }
        LowResTransitionPricingPosture::QualifiedConservativeBound(trace) => {
            if matches!(trace.evidence_basis, EvidencePeakBasis::Ambiguous) {
                return Err(
                    LowResTransitionAdmissionRefusal::UnpricedTransitionIncrementsOnWholeRequestEvidence {
                        route_id: route_id.to_owned(),
                        ordinary_t2i_peak_bytes,
                        six_buffer_ceiling_bytes: six_buffer.total_six_buffer_ceiling_bytes,
                        evidence_basis: trace.evidence_basis,
                    },
                );
            }
            if trace.ordinary_t2i_peak_bytes != ordinary_t2i_peak_bytes
                || trace.six_buffer_ceiling != six_buffer
                || trace.estimate_source != plan.estimate_source
            {
                return Err(LowResTransitionAdmissionRefusal::IncompleteCoverageProof {
                    route_id: route_id.to_owned(),
                    reason: "coverage trace geometry, ordinary peak, or estimate_source does not match the resolved low_res_start plan".to_owned(),
                });
            }
            let delta = trace
                .total_incremental_bytes_above_ordinary()
                .map_err(
                    |e| LowResTransitionAdmissionRefusal::IncompleteCoverageProof {
                        route_id: route_id.to_owned(),
                        reason: e.to_string(),
                    },
                )?;
            let req_peak = trace.total_bounded_peak_bytes().map_err(|e| {
                LowResTransitionAdmissionRefusal::IncompleteCoverageProof {
                    route_id: route_id.to_owned(),
                    reason: e.to_string(),
                }
            })?;
            (delta, req_peak)
        }
    };

    if !budget.fits(required_peak_bytes) {
        return Err(LowResTransitionAdmissionRefusal::ExceedsEffectiveBudget {
            route_id: route_id.to_owned(),
            required_peak_bytes,
            effective_budget_bytes,
            deficit_bytes: required_peak_bytes.saturating_sub(effective_budget_bytes),
        });
    }

    Ok(LowResTransitionAdmissionReceipt {
        route_id: route_id.to_owned(),
        low_res_active: true,
        ordinary_t2i_peak_bytes,
        transition_delta_bytes,
        required_peak_bytes,
        effective_budget_bytes,
    })
}

/// Qualify the conservative transition bound for a first-cohort FLUX.1 noise-start trajectory
/// (`flux1_schnell`, `flux1_dev`) from architectural facts (`§6.12`, `E4`, `SW-6941`).
///
/// Architectural proof of each term:
/// 1. **Small-grid forward (`0..K` at `(low_w, low_h)`)**:
///    Because `plan.low_width < plan.full_width` and `plan.low_height < plan.full_height`, the
///    packed image token count `T_low = (low_w / 16) * (low_h / 16)` is strictly less than
///    `T_full = (full_w / 16) * (full_h / 16)` (e.g. `1024 < 4096` at `512x512 -> 1024x1024`).
///    Every FLUX.1 double-stream and single-stream block's attention and MLP activation workspace
///    is strictly monotonic in `T_img` with identical resident weights, so phase 0's forward peak
///    is strictly bounded by the full-grid forward peak already inside `ordinary_t2i_peak_bytes`.
/// 2. **Endpoint evaluation workspace at `sigma_K`**:
///    In both `candle-gen-flux` (`pipeline.rs::transition_candle_flux_boundary_state`) and
///    `mlx-gen-flux` (`model.rs::execute_flux_denoise_trajectory`), the read-only endpoint
///    evaluation at `sigma_K` executes at `(low_w, low_h)` (`T_low` tokens) and finishes *before*
///    the 6-buffer fp32 unpack/resize/renoise/repack allocations run. Its transient forward
///    workspace is therefore `<=` a single low-grid forward (`<` the full-grid forward peak).
/// 3. **Solver snapshot / boundary handoff buffers**:
///    At boundary `K`, the running low-res latent `x_sigma_k` (`B * T_low * 64 * dtype_width`) and
///    either `prev_x0` (`PreviousEvaluation`) or `x0_low` (`EndpointEvaluation`) coexist with the
///    6-buffer fp32 transition workspace (`4,718,592 B` at `512->1024`). We charge two low-res
///    packed latent buffers (`2 * B * T_low * 64 * 4 B` in fp32 worst case) as the conservative
///    snapshot handoff ceiling.
/// 4. **Retained phase-1 conditioning/positional context**:
///    In `candle-gen-flux`, `phase1_context` (`full_state.img_ids` `[B, T_full, 3]` + `PreparedDit`
///    RoPE cos/sin embeddings `[B, 1, T_full + T_txt, head_dim]`) is allocated when entering phase 1
///    while `state.img_ids` and phase-0 `prepared` are still in scope. We bound that retained
///    context conservatively from `(T_low, T_full, t5_tokens, head_dim)`.
#[allow(clippy::too_many_arguments)]
pub fn qualify_flux1_low_res_transition_bound(
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: EvidencePeakBasis,
    plan: &ResolvedLowResStartPlan,
    batch: u32,
    latent_channels: u32,
    vae_spatial_scale: u32,
    patch_size: u32,
    t5_max_tokens: u32,
    head_dim: u32,
) -> Result<LowResTransitionCoverageTrace> {
    if matches!(evidence_basis, EvidencePeakBasis::Ambiguous) {
        return Err(Error::Unsupported(
            "qualify_flux1_low_res_transition_bound: cannot qualify an Ambiguous evidence basis"
                .into(),
        ));
    }
    let six_buffer_ceiling =
        LowResTransitionSixBufferCeiling::compute(plan, batch, latent_channels, vae_spatial_scale)?;
    let pixel_stride = vae_spatial_scale
        .checked_mul(patch_size)
        .filter(|&s| s > 0)
        .ok_or_else(|| Error::Unsupported("invalid FLUX.1 pixel_stride".into()))?;
    let low_tokens = u64::from(plan.low_width / pixel_stride)
        .checked_mul(u64::from(plan.low_height / pixel_stride))
        .ok_or_else(|| Error::Msg("low_tokens overflow".into()))?;
    let full_tokens = u64::from(plan.full_width / pixel_stride)
        .checked_mul(u64::from(plan.full_height / pixel_stride))
        .ok_or_else(|| Error::Msg("full_tokens overflow".into()))?;
    let small_grid_covered = low_tokens > 0 && low_tokens < full_tokens;
    if !small_grid_covered {
        return Err(Error::Unsupported(format!(
            "low_res_start token count {low_tokens} is not strictly smaller than full-grid token count {full_tokens}"
        )));
    }

    // Two reduced-grid fp32 latents (`x_sigma_k` + `x0_low` / `prev_x0`) live at boundary K.
    let solver_snapshot_handoff_bytes = six_buffer_ceiling
        .reduced_latent_fp32_bytes
        .checked_mul(2)
        .ok_or_else(|| Error::Msg("solver_snapshot_handoff_bytes overflow".into()))?;

    // Retained phase-0/phase-1 RoPE + positional IDs (`img_ids`: 3 * f32 per token, plus RoPE cos/sin
    // tables of width `2 * head_dim * f32` over `full_tokens + t5_max_tokens`).
    let joint_full_tokens = full_tokens.saturating_add(u64::from(t5_max_tokens));
    let img_ids_bytes = u64::from(batch)
        .saturating_mul(full_tokens)
        .saturating_mul(3)
        .saturating_mul(4);
    let rope_bytes = u64::from(batch)
        .saturating_mul(joint_full_tokens)
        .saturating_mul(u64::from(head_dim))
        .saturating_mul(2)
        .saturating_mul(4);
    let retained_phase1_context_bytes = img_ids_bytes.saturating_add(rope_bytes);

    Ok(LowResTransitionCoverageTrace {
        ordinary_t2i_peak_bytes,
        evidence_basis,
        estimate_source: plan.estimate_source,
        small_grid_forward_covered_by_ordinary_peak: true,
        endpoint_evaluation_workspace_covered_by_ordinary_peak: true,
        retained_phase1_context_bytes,
        solver_snapshot_handoff_bytes,
        six_buffer_ceiling,
    })
}

// -------------------------------------------------------------------------------------------------
// MEM-5: Phase Identity Lifecycle Trace and Multi-Phase Rung Persistence
// -------------------------------------------------------------------------------------------------

type RecordedAttentionConfig = (u32, Option<(MemoryPhase, usize, MemoryGeometry)>);
type RecordedWindowConfig = (u32, u32, Option<(MemoryPhase, usize, MemoryGeometry)>);

struct LowResLifecycleTrace<'a> {
    phase_entries: &'a [(MemoryPhase, usize, usize, u32, u32)],
    attention_configs: &'a [RecordedAttentionConfig],
    window_configs: &'a [RecordedWindowConfig],
    decode_configs: &'a [(u32, u32, MemoryGeometry)],
}

fn verify_low_res_lifecycle_entries(
    trace: &LowResLifecycleTrace<'_>,
    low_res_plan: &ResolvedLowResStartPlan,
    expect_attention_chunk: Option<u32>,
    expect_transformer_window: Option<(u32, u32)>,
    expect_decode_tile: Option<(u32, u32)>,
) -> Result<()> {
    let LowResLifecycleTrace {
        phase_entries,
        attention_configs,
        window_configs,
        decode_configs,
    } = *trace;
    let expected_entries = vec![
        (
            MemoryPhase::Conditioning,
            0,
            0,
            low_res_plan.full_width,
            low_res_plan.full_height,
        ),
        (
            MemoryPhase::Denoise,
            0,
            0,
            low_res_plan.low_width,
            low_res_plan.low_height,
        ),
        (
            MemoryPhase::Denoise,
            0,
            1,
            low_res_plan.full_width,
            low_res_plan.full_height,
        ),
        (
            MemoryPhase::Decode,
            0,
            0,
            low_res_plan.full_width,
            low_res_plan.full_height,
        ),
    ];
    if phase_entries != expected_entries.as_slice() {
        return Err(Error::Unsupported(format!(
            "MEM-5 scope lifecycle mismatch: expected phase entries {expected_entries:?}, got {phase_entries:?}"
        )));
    }

    // Verify final-phase identity is never reused for phase 0.
    if (low_res_plan.low_width, low_res_plan.low_height)
        == (low_res_plan.full_width, low_res_plan.full_height)
    {
        return Err(Error::Unsupported(
            "MEM-5: low_res_plan must have strictly smaller phase-0 geometry than phase-1".into(),
        ));
    }

    if let Some(expected_chunk) = expect_attention_chunk {
        for required_phase_idx in [0usize, 1usize] {
            let found = attention_configs.iter().any(|(chunk_size, active_phase)| {
                *chunk_size == expected_chunk
                    && matches!(
                        active_phase,
                        Some((MemoryPhase::Denoise, idx, _)) if *idx == required_phase_idx
                    )
            });
            if !found {
                return Err(Error::Unsupported(format!(
                    "MEM-5: admitted attention chunk size {expected_chunk} was not applied in Denoise phase {required_phase_idx}"
                )));
            }
        }
    }

    if let Some((expected_first, expected_count)) = expect_transformer_window {
        for required_phase_idx in [0usize, 1usize] {
            let found = window_configs
                .iter()
                .any(|(first_block, block_count, active_phase)| {
                    *first_block == expected_first
                        && *block_count == expected_count
                        && matches!(
                            active_phase,
                            Some((MemoryPhase::Denoise, idx, _)) if *idx == required_phase_idx
                        )
                });
            if !found {
                return Err(Error::Unsupported(format!(
                    "MEM-5: admitted transformer window ({expected_first}, {expected_count}) was not applied in Denoise phase {required_phase_idx}"
                )));
            }
        }
    }

    if let Some((expected_edge, expected_overlap)) = expect_decode_tile {
        let found = decode_configs.iter().any(|(tile_edge, overlap, geometry)| {
            *tile_edge == expected_edge
                && *overlap == expected_overlap
                && geometry.width == low_res_plan.full_width
                && geometry.height == low_res_plan.full_height
        });
        if !found {
            return Err(Error::Unsupported(format!(
                "MEM-5: admitted decode tile {expected_edge}/{expected_overlap} was not applied at full target geometry"
            )));
        }
    }

    Ok(())
}

/// One recorded lifecycle event on a [`PhaseObserver`] during a planned render (`SW-7014` / `MEM-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordedPhaseLifecycleEvent {
    EnterRenderPhase {
        phase: MemoryPhase,
        pass_index: usize,
        phase_index: usize,
        geometry: MemoryGeometry,
    },
    LeavePhase {
        phase: MemoryPhase,
    },
    ConfigureAttention {
        chunk_size: u32,
        active_phase: Option<(MemoryPhase, usize, MemoryGeometry)>,
    },
    MaterializeTransformerWindow {
        first_block: u32,
        block_count: u32,
        active_phase: Option<(MemoryPhase, usize, MemoryGeometry)>,
    },
    ConfigureDecode {
        tile_edge: u32,
        overlap: u32,
        geometry: MemoryGeometry,
    },
}

/// Recording wrapper around any [`PhaseObserver`] that captures the exact sequence of phase
/// transitions, phase identities, and rung hook invocations (`SW-7014` / `MEM-5`).
pub struct PhaseLifecycleRecorder<'a> {
    inner: &'a mut dyn PhaseObserver,
    events: Vec<RecordedPhaseLifecycleEvent>,
    active_phase: Option<(MemoryPhase, usize, MemoryGeometry)>,
}

impl<'a> PhaseLifecycleRecorder<'a> {
    pub fn new(inner: &'a mut dyn PhaseObserver) -> Self {
        Self {
            inner,
            events: Vec::new(),
            active_phase: None,
        }
    }

    pub fn events(&self) -> &[RecordedPhaseLifecycleEvent] {
        &self.events
    }

    pub fn into_events(self) -> Vec<RecordedPhaseLifecycleEvent> {
        self.events
    }

    /// Verify the `MEM-5` two-phase `low_res_start` lifecycle invariants for a single-pass render.
    pub fn verify_low_res_start_lifecycle(
        &self,
        low_res_plan: &ResolvedLowResStartPlan,
        expect_attention_chunk: Option<u32>,
        expect_transformer_window: Option<(u32, u32)>,
        expect_decode_tile: Option<(u32, u32)>,
    ) -> Result<()> {
        let mut phase_entries = Vec::new();
        let mut attention_configs = Vec::new();
        let mut window_configs = Vec::new();
        let mut decode_configs = Vec::new();
        for event in &self.events {
            match event {
                RecordedPhaseLifecycleEvent::EnterRenderPhase {
                    phase,
                    pass_index,
                    phase_index,
                    geometry,
                } => phase_entries.push((
                    *phase,
                    *pass_index,
                    *phase_index,
                    geometry.width,
                    geometry.height,
                )),
                RecordedPhaseLifecycleEvent::ConfigureAttention {
                    chunk_size,
                    active_phase,
                } => attention_configs.push((*chunk_size, *active_phase)),
                RecordedPhaseLifecycleEvent::MaterializeTransformerWindow {
                    first_block,
                    block_count,
                    active_phase,
                } => window_configs.push((*first_block, *block_count, *active_phase)),
                RecordedPhaseLifecycleEvent::ConfigureDecode {
                    tile_edge,
                    overlap,
                    geometry,
                } => decode_configs.push((*tile_edge, *overlap, *geometry)),
                RecordedPhaseLifecycleEvent::LeavePhase { .. } => {}
            }
        }
        let trace = LowResLifecycleTrace {
            phase_entries: &phase_entries,
            attention_configs: &attention_configs,
            window_configs: &window_configs,
            decode_configs: &decode_configs,
        };
        verify_low_res_lifecycle_entries(
            &trace,
            low_res_plan,
            expect_attention_chunk,
            expect_transformer_window,
            expect_decode_tile,
        )
    }
}

impl PhaseObserver for PhaseLifecycleRecorder<'_> {
    fn on_enter_phase(
        &mut self,
        phase: MemoryPhase,
        identity: &crate::render::RenderPhaseIdentity,
    ) -> Result<()> {
        self.inner.on_enter_phase(phase, identity)?;
        self.active_phase = Some((phase, identity.phase, identity.geometry));
        self.events
            .push(RecordedPhaseLifecycleEvent::EnterRenderPhase {
                phase,
                pass_index: identity.pass,
                phase_index: identity.phase,
                geometry: identity.geometry,
            });
        Ok(())
    }

    fn on_enter_video_phase(
        &mut self,
        identity: &crate::render::RenderPhaseIdentity,
        latent_frames: u32,
    ) -> Result<()> {
        self.inner.on_enter_video_phase(identity, latent_frames)?;
        self.active_phase = Some((MemoryPhase::Denoise, identity.phase, identity.geometry));
        self.events
            .push(RecordedPhaseLifecycleEvent::EnterRenderPhase {
                phase: MemoryPhase::Denoise,
                pass_index: identity.pass,
                phase_index: identity.phase,
                geometry: identity.geometry,
            });
        Ok(())
    }

    fn on_leave_phase(&mut self, phase: MemoryPhase) -> Result<()> {
        self.inner.on_leave_phase(phase)?;
        self.active_phase = None;
        self.events
            .push(RecordedPhaseLifecycleEvent::LeavePhase { phase });
        Ok(())
    }

    fn on_configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        mut geometry: MemoryGeometry,
    ) -> Result<()> {
        if geometry.reference_count == 0 {
            if let Some((_, _, active_geom)) = self.active_phase {
                geometry.reference_count = active_geom.reference_count;
            }
        }
        self.inner
            .on_configure_decode(tile_edge, overlap, geometry)?;
        self.events
            .push(RecordedPhaseLifecycleEvent::ConfigureDecode {
                tile_edge,
                overlap,
                geometry,
            });
        Ok(())
    }

    fn on_configure_attention(&mut self, chunk_size: u32) -> Result<()> {
        self.inner.on_configure_attention(chunk_size)?;
        self.events
            .push(RecordedPhaseLifecycleEvent::ConfigureAttention {
                chunk_size,
                active_phase: self.active_phase,
            });
        Ok(())
    }

    fn on_materialize_transformer_window(
        &mut self,
        first_block: u32,
        block_count: u32,
    ) -> Result<()> {
        self.inner
            .on_materialize_transformer_window(first_block, block_count)?;
        self.events
            .push(RecordedPhaseLifecycleEvent::MaterializeTransformerWindow {
                first_block,
                block_count,
                active_phase: self.active_phase,
            });
        Ok(())
    }
}

/// Drive a two-phase `RenderPlan` through a [`PhaseObserver`] and return the recorded
/// [`RecordedPhaseLifecycleEvent`] trace (`SW-7014` / `MEM-5`).
pub fn trace_planned_low_res_phase_lifecycle(
    plan: &RenderPlan,
    cancel: &crate::CancelFlag,
    observer: &mut dyn PhaseObserver,
    attention_chunk_size: Option<u32>,
    transformer_window: Option<(u32, u32)>,
    decode_tile: Option<(u32, u32)>,
) -> Result<Vec<RecordedPhaseLifecycleEvent>> {
    let low_res = require_low_res_plan(plan)?;
    let mut recorder = PhaseLifecycleRecorder::new(observer);
    {
        let run = RenderRun::with_phase_observer(plan, cancel, Some(&mut recorder));
        drive_planned_low_res_run(
            plan,
            &run,
            attention_chunk_size,
            transformer_window,
            decode_tile,
        )?;
    }
    recorder.verify_low_res_start_lifecycle(
        &low_res,
        attention_chunk_size,
        transformer_window,
        decode_tile,
    )?;
    Ok(recorder.into_events())
}

fn require_low_res_plan(plan: &RenderPlan) -> Result<ResolvedLowResStartPlan> {
    plan.low_res_start().copied().ok_or_else(|| {
        Error::Unsupported(
            "trace_planned_low_res_* requires a RenderPlan with low_res_start".into(),
        )
    })
}

fn drive_planned_low_res_run(
    plan: &RenderPlan,
    run: &RenderRun<'_, '_>,
    attention_chunk_size: Option<u32>,
    transformer_window: Option<(u32, u32)>,
    decode_tile: Option<(u32, u32)>,
) -> Result<()> {
    run.encode(|| Ok::<_, Error>(()))?;
    run.images_with_denoise_phases(
        &mut |_| {},
        |_| Ok::<_, Error>(()),
        |_, (), _| {
            for phase_idx in 0..plan.denoise_spans().len() {
                run.begin_denoise_phase(phase_idx)?;
                run.with_active_observer(|active_observer| {
                    if let Some(chunk) = attention_chunk_size {
                        active_observer.on_configure_attention(chunk)?;
                    }
                    if let Some((first_block, block_count)) = transformer_window {
                        active_observer
                            .on_materialize_transformer_window(first_block, block_count)?;
                    }
                    Ok(())
                })?;
                run.end_denoise_phase(phase_idx)?;
            }
            Ok::<_, Error>(())
        },
        |_, (), _| {
            if let Some((edge, overlap)) = decode_tile {
                let (w, h) = plan.output_size();
                run.with_active_observer(|active_observer| {
                    active_observer.on_configure_decode(
                        edge,
                        overlap,
                        MemoryGeometry {
                            width: w,
                            height: h,
                            batch: 1,
                            frames: 1,
                            reference_count: 0,
                        },
                    )
                })?;
            }
            Ok::<_, Error>(())
        },
    )?;
    Ok(())
}

// -------------------------------------------------------------------------------------------------
// SW-6946 (§6.13, M3): Reduced-Grid Plain Img2Img Initial Codec & Trajectory Live-Set Pricing
// -------------------------------------------------------------------------------------------------

/// Complete operation-level live-set breakdown for a reduced-grid plain single-source `img2img`
/// trajectory with `low_res_start` (`§6.13`, `M3`, `SW-6946`).
///
/// Captures the exact byte accounting for:
/// 1. Raw source RGB8 pixel buffer (`source_width * source_height * 3` bytes, e.g. `1200x700 -> 2,520,000 B`).
/// 2. Fitted phase-0 normalized float32 input (`low_width * low_height * 3 * 4` bytes, e.g. `512x384 -> 2,359,296 B`).
/// 3. VAE encode workspace at the reduced phase-0 grid (`(low_width, low_height)`).
/// 4. Retained clean initial latent at the reduced phase-0 grid (`batch * C * (low_h / s) * (low_w / s) * 4`).
/// 5. Seeded phase-0 noise + interpolated blend buffers at full-pass `sigmas[start_step]`.
/// 6. Phase-0 first forward at `(low_width, low_height)`.
/// 7. Node-`start_step + K` (`full_sigmas[start_step + K]`) 6-buffer fp32 transition ceiling to `(full_width, full_height)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LowResImg2ImgInitCodecPricing {
    pub source_width: u32,
    pub source_height: u32,
    pub low_width: u32,
    pub low_height: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub raw_source_rgb8_bytes: u64,
    pub fitted_phase0_input_f32_bytes: u64,
    pub vae_encode_workspace_bytes: u64,
    pub retained_clean_init_latent_bytes: u64,
    pub noise_and_blend_workspace_bytes: u64,
    pub phase0_first_forward_workspace_bytes: u64,
    pub transition_ceiling: LowResTransitionSixBufferCeiling,
    pub start_step: usize,
    pub executed_steps: usize,
    pub transition_step_k: usize,
    pub full_node_transition: usize,
    pub init_sigma: f32,
    pub transition_sigma: f32,
    pub domain: MemoryBudgetDomain,
    pub request_live_set_plan: RequestLiveSetPlan,
    pub priced_domain_peak: PricedDomainPeak,
}

/// Price the complete [`RequestLiveSetPlan`] for a reduced-grid plain single-source `img2img`
/// trajectory with `low_res_start` (`§6.13`, `M3`, `SW-6946`).
#[allow(clippy::too_many_arguments)]
pub fn price_low_res_img2img_request_live_set_plan(
    domain: MemoryBudgetDomain,
    low_res_plan: &ResolvedLowResStartPlan,
    source_width: u32,
    source_height: u32,
    batch: u32,
    latent_channels: u32,
    vae_spatial_scale: u32,
    resident_conditioning_weights_bytes: u64,
    resident_vae_encoder_weights_bytes: u64,
    vae_encode_workspace_bytes: u64,
    resident_transformer_weights_bytes: u64,
    phase0_first_forward_workspace_bytes: u64,
    phase1_forward_workspace_bytes: u64,
    resident_vae_decoder_weights_bytes: u64,
    decode_workspace_bytes: u64,
    full_sigmas: &[f32],
    start_step: usize,
) -> Result<LowResImg2ImgInitCodecPricing> {
    if source_width == 0 || source_height == 0 {
        return Err(Error::Unsupported(
            "price_low_res_img2img_request_live_set_plan requires non-zero source dimensions"
                .into(),
        ));
    }
    if vae_encode_workspace_bytes == 0
        || phase0_first_forward_workspace_bytes == 0
        || phase1_forward_workspace_bytes == 0
        || decode_workspace_bytes == 0
    {
        return Err(Error::Unsupported(
            "price_low_res_img2img_request_live_set_plan requires non-zero encode, forward, and decode workspaces"
                .into(),
        ));
    }
    let full_node_transition = start_step
        .checked_add(low_res_plan.k)
        .ok_or_else(|| Error::Msg("full_node_transition overflow".into()))?;
    let full_node_end = start_step
        .checked_add(low_res_plan.executed_steps)
        .ok_or_else(|| Error::Msg("full_node_end overflow".into()))?;
    if start_step >= full_sigmas.len()
        || full_node_transition >= full_sigmas.len()
        || full_node_end >= full_sigmas.len()
    {
        return Err(Error::Unsupported(format!(
            "price_low_res_img2img_request_live_set_plan: start_step={start_step}, k={}, executed_steps={} exceed full_sigmas len {}",
            low_res_plan.k,
            low_res_plan.executed_steps,
            full_sigmas.len()
        )));
    }

    let raw_source_rgb8_bytes = u64::from(source_width)
        .checked_mul(u64::from(source_height))
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Error::Msg("raw_source_rgb8_bytes overflow".into()))?;
    let fitted_phase0_input_f32_bytes = u64::from(low_res_plan.low_width)
        .checked_mul(u64::from(low_res_plan.low_height))
        .and_then(|px| px.checked_mul(3 * 4))
        .ok_or_else(|| Error::Msg("fitted_phase0_input_f32_bytes overflow".into()))?;

    let transition_ceiling = LowResTransitionSixBufferCeiling::compute(
        low_res_plan,
        batch,
        latent_channels,
        vae_spatial_scale,
    )?;
    let retained_clean_init_latent_bytes = transition_ceiling.reduced_latent_fp32_bytes;
    let noise_and_blend_workspace_bytes = retained_clean_init_latent_bytes
        .checked_mul(2)
        .ok_or_else(|| Error::Msg("noise_and_blend_workspace_bytes overflow".into()))?;

    let decoded_rgb_bytes = u64::from(low_res_plan.full_width)
        .checked_mul(u64::from(low_res_plan.full_height))
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Error::Msg("decoded_rgb_bytes overflow".into()))?;

    let mut phase0_geom = StreamPhaseGeometry::image(
        "image",
        low_res_plan.low_width,
        low_res_plan.low_height,
        batch,
    );
    phase0_geom.reference_count = 1;
    phase0_geom.reference_canvases = vec![(source_width, source_height)];

    let mut phase1_geom = StreamPhaseGeometry::image(
        "image",
        low_res_plan.full_width,
        low_res_plan.full_height,
        batch,
    );
    phase1_geom.reference_count = 1;
    phase1_geom.reference_canvases = vec![(source_width, source_height)];

    let request_live_set_plan = RequestLiveSetPlan {
        operations: vec![
            PhaseOperationLiveSet {
                operation_id: "text_conditioning".into(),
                phase: MemoryPhase::Conditioning,
                pass_index: 0,
                phase_index: 0,
                stream_geometries: vec![phase1_geom.clone()],
                resident_weights: vec![PricedAllocation::new(
                    "text_encoders",
                    domain,
                    resident_conditioning_weights_bytes,
                )],
                resident_overlays: Vec::new(),
                concurrent_stream_activations: vec![PricedAllocation::new(
                    "prompt_encode_workspace",
                    domain,
                    1_048_576,
                )],
                joint_workspaces: Vec::new(),
                retained_state: vec![PricedAllocation::new("prompt_embeddings", domain, 65_536)],
                evidence_peak: None,
            },
            PhaseOperationLiveSet {
                operation_id: "initial_codec_encode".into(),
                phase: MemoryPhase::Conditioning,
                pass_index: 0,
                phase_index: 0,
                stream_geometries: vec![phase0_geom.clone()],
                resident_weights: vec![PricedAllocation::new(
                    "vae_encoder",
                    domain,
                    resident_vae_encoder_weights_bytes,
                )],
                resident_overlays: Vec::new(),
                concurrent_stream_activations: vec![
                    PricedAllocation::new("raw_source_rgb8", domain, raw_source_rgb8_bytes),
                    PricedAllocation::new(
                        "fitted_phase0_input_f32",
                        domain,
                        fitted_phase0_input_f32_bytes,
                    ),
                    PricedAllocation::new(
                        "vae_encode_workspace",
                        domain,
                        vae_encode_workspace_bytes,
                    ),
                ],
                joint_workspaces: Vec::new(),
                retained_state: vec![
                    PricedAllocation::new("prompt_embeddings", domain, 65_536),
                    PricedAllocation::new(
                        "retained_clean_init_latent_phase0",
                        domain,
                        retained_clean_init_latent_bytes,
                    ),
                ],
                evidence_peak: None,
            },
            PhaseOperationLiveSet {
                operation_id: "denoise_phase0_init_and_forward".into(),
                phase: MemoryPhase::Denoise,
                pass_index: 0,
                phase_index: 0,
                stream_geometries: vec![phase0_geom],
                resident_weights: vec![PricedAllocation::new(
                    "transformer",
                    domain,
                    resident_transformer_weights_bytes,
                )],
                resident_overlays: Vec::new(),
                concurrent_stream_activations: vec![PricedAllocation::new(
                    "phase0_first_forward_workspace",
                    domain,
                    phase0_first_forward_workspace_bytes,
                )],
                joint_workspaces: Vec::new(),
                retained_state: vec![
                    PricedAllocation::new("prompt_embeddings", domain, 65_536),
                    PricedAllocation::new(
                        "retained_clean_init_latent_phase0",
                        domain,
                        retained_clean_init_latent_bytes,
                    ),
                    PricedAllocation::new(
                        "seeded_phase0_noise_and_sigma_blend",
                        domain,
                        noise_and_blend_workspace_bytes,
                    ),
                ],
                evidence_peak: None,
            },
            PhaseOperationLiveSet {
                operation_id: "denoise_phase1_full_grid".into(),
                phase: MemoryPhase::Denoise,
                pass_index: 0,
                phase_index: 1,
                stream_geometries: vec![phase1_geom.clone()],
                resident_weights: vec![PricedAllocation::new(
                    "transformer",
                    domain,
                    resident_transformer_weights_bytes,
                )],
                resident_overlays: Vec::new(),
                concurrent_stream_activations: vec![PricedAllocation::new(
                    "phase1_forward_workspace",
                    domain,
                    phase1_forward_workspace_bytes,
                )],
                joint_workspaces: Vec::new(),
                retained_state: vec![
                    PricedAllocation::new("prompt_embeddings", domain, 65_536),
                    PricedAllocation::new(
                        "phase1_full_latent",
                        domain,
                        transition_ceiling.full_latent_fp32_bytes,
                    ),
                ],
                evidence_peak: None,
            },
            PhaseOperationLiveSet {
                operation_id: "decode_full_grid".into(),
                phase: MemoryPhase::Decode,
                pass_index: 0,
                phase_index: 0,
                stream_geometries: vec![phase1_geom],
                resident_weights: vec![PricedAllocation::new(
                    "vae_decoder",
                    domain,
                    resident_vae_decoder_weights_bytes,
                )],
                resident_overlays: Vec::new(),
                concurrent_stream_activations: vec![PricedAllocation::new(
                    "vae_decode_workspace",
                    domain,
                    decode_workspace_bytes,
                )],
                joint_workspaces: Vec::new(),
                retained_state: vec![PricedAllocation::new(
                    "decoded_rgb_output",
                    domain,
                    decoded_rgb_bytes,
                )],
                evidence_peak: None,
            },
        ],
        transitions: vec![TransitionOperationLiveSet {
            transition_id: "node_k_phase0_to_phase1_transition".into(),
            from_operation_id: "denoise_phase0_init_and_forward".into(),
            to_operation_id: "denoise_phase1_full_grid".into(),
            mechanism: TransitionMechanismKind::LatentSpatialTransition,
            resident_weights: vec![PricedAllocation::new(
                "transformer",
                domain,
                resident_transformer_weights_bytes,
            )],
            resident_overlays: Vec::new(),
            transition_workspaces: vec![PricedAllocation::new(
                "six_buffer_fp32_transition_workspace",
                domain,
                transition_ceiling.total_six_buffer_ceiling_bytes,
            )],
            live_handoff_buffers: vec![
                PricedAllocation::new("prompt_embeddings", domain, 65_536),
                PricedAllocation::new(
                    "solver_snapshot_handoff",
                    domain,
                    noise_and_blend_workspace_bytes,
                ),
            ],
        }],
    };
    let priced_domain_peak = request_live_set_plan.price_domain(domain)?;

    Ok(LowResImg2ImgInitCodecPricing {
        source_width,
        source_height,
        low_width: low_res_plan.low_width,
        low_height: low_res_plan.low_height,
        full_width: low_res_plan.full_width,
        full_height: low_res_plan.full_height,
        raw_source_rgb8_bytes,
        fitted_phase0_input_f32_bytes,
        vae_encode_workspace_bytes,
        retained_clean_init_latent_bytes,
        noise_and_blend_workspace_bytes,
        phase0_first_forward_workspace_bytes,
        transition_ceiling,
        start_step,
        executed_steps: low_res_plan.executed_steps,
        transition_step_k: low_res_plan.k,
        full_node_transition,
        init_sigma: full_sigmas[start_step],
        transition_sigma: full_sigmas[full_node_transition],
        domain,
        request_live_set_plan,
        priced_domain_peak,
    })
}

// -------------------------------------------------------------------------------------------------
// SW-7047 (ENG-16 / ADM-3 / MEM-3 / DEC-8): Whole-Chain Live-Set Memory Pricing & Admission
// -------------------------------------------------------------------------------------------------

/// Route-level physical memory profile used to price an entire composed or resolved chained denoise
/// plan into a [`RequestLiveSetPlan`] before loading weights (`SW-7047`, `ADM-3`, `MEM-3`, `DEC-8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainedPlanPricingProfile {
    pub domain: MemoryBudgetDomain,
    pub batch: u32,
    /// Latent channel count (e.g. `16` for FLUX.1/SD3, `4` for SDXL, `32` for FLUX.2, `128` for audio).
    pub latent_channels: u32,
    /// Spatial downscale factor from pixel to latent (`8` for `/8` image VAE; `0` for audio routes).
    pub vae_spatial_scale: u32,
    /// Resident latent scalar width in bytes (e.g. `2` for BF16/FP16, `4` for FP32).
    pub latent_dtype_bytes: u64,
    /// Temporal latent frames for 1D audio routes (`0` for image routes).
    pub audio_latent_frames: u64,
    /// Audio duration in milliseconds for 1D audio routes (`0` for image routes).
    pub audio_duration_millis: u64,
    pub conditioning_weights_bytes: u64,
    pub transformer_weights_bytes: u64,
    pub vae_decoder_weights_bytes: u64,
    pub vae_encoder_weights_bytes: u64,
    pub resident_overlay_bytes: u64,
    pub conditioning_workspace_bytes: u64,
    pub retained_conditioning_bytes: u64,
    /// Reference spatial geometry `(width, height)` for `base_*_workspace_bytes` scaling on image routes.
    pub reference_width: u32,
    pub reference_height: u32,
    pub base_forward_workspace_bytes: u64,
    pub base_vae_decode_workspace_bytes: u64,
    pub base_vae_encode_workspace_bytes: u64,
    /// Solver history retained bytes live during denoising (e.g. multistep solver buffer).
    pub solver_history_bytes: u64,
    /// Route-supplied boundary workspace floor used by `ChainedDenoiseTransitionMode::RouteSupplied`.
    pub route_supplied_transition_workspace_bytes: u64,
    /// Optional equivalent-rung ceilings honored when `ComposedPassPlan` carries the corresponding rung.
    pub bounded_decode_workspace_bytes: Option<u64>,
    pub bounded_attention_workspace_bytes: Option<u64>,
    pub head_chunked_attention_workspace_bytes: Option<u64>,
    pub block_residency_transformer_weights_bytes: Option<u64>,
}

impl ChainedPlanPricingProfile {
    /// Construct a standard image-route pricing profile.
    #[allow(clippy::too_many_arguments)]
    pub fn image(
        domain: MemoryBudgetDomain,
        batch: u32,
        latent_channels: u32,
        vae_spatial_scale: u32,
        reference_width: u32,
        reference_height: u32,
        conditioning_weights_bytes: u64,
        transformer_weights_bytes: u64,
        vae_decoder_weights_bytes: u64,
        vae_encoder_weights_bytes: u64,
        base_forward_workspace_bytes: u64,
        base_vae_decode_workspace_bytes: u64,
        base_vae_encode_workspace_bytes: u64,
    ) -> Self {
        Self {
            domain,
            batch,
            latent_channels,
            vae_spatial_scale,
            latent_dtype_bytes: 2,
            audio_latent_frames: 0,
            audio_duration_millis: 0,
            conditioning_weights_bytes,
            transformer_weights_bytes,
            vae_decoder_weights_bytes,
            vae_encoder_weights_bytes,
            resident_overlay_bytes: 0,
            conditioning_workspace_bytes: 1_048_576,
            retained_conditioning_bytes: 65_536,
            reference_width,
            reference_height,
            base_forward_workspace_bytes,
            base_vae_decode_workspace_bytes,
            base_vae_encode_workspace_bytes,
            solver_history_bytes: 0,
            route_supplied_transition_workspace_bytes: 0,
            bounded_decode_workspace_bytes: None,
            bounded_attention_workspace_bytes: None,
            head_chunked_attention_workspace_bytes: None,
            block_residency_transformer_weights_bytes: None,
        }
    }

    /// Construct a standard 1D audio diffusion/flow pricing profile.
    #[allow(clippy::too_many_arguments)]
    pub fn audio(
        domain: MemoryBudgetDomain,
        batch: u32,
        latent_channels: u32,
        audio_latent_frames: u64,
        audio_duration_millis: u64,
        conditioning_weights_bytes: u64,
        transformer_weights_bytes: u64,
        vocoder_decoder_weights_bytes: u64,
        base_forward_workspace_bytes: u64,
        base_decode_workspace_bytes: u64,
    ) -> Self {
        Self {
            domain,
            batch,
            latent_channels,
            vae_spatial_scale: 0,
            latent_dtype_bytes: 4,
            audio_latent_frames,
            audio_duration_millis,
            conditioning_weights_bytes,
            transformer_weights_bytes,
            vae_decoder_weights_bytes: vocoder_decoder_weights_bytes,
            vae_encoder_weights_bytes: 0,
            resident_overlay_bytes: 0,
            conditioning_workspace_bytes: 1_048_576,
            retained_conditioning_bytes: 65_536,
            reference_width: 0,
            reference_height: 0,
            base_forward_workspace_bytes,
            base_vae_decode_workspace_bytes: base_decode_workspace_bytes,
            base_vae_encode_workspace_bytes: 0,
            solver_history_bytes: 0,
            route_supplied_transition_workspace_bytes: 0,
            bounded_decode_workspace_bytes: None,
            bounded_attention_workspace_bytes: None,
            head_chunked_attention_workspace_bytes: None,
            block_residency_transformer_weights_bytes: None,
        }
    }

    fn is_audio(&self) -> bool {
        self.vae_spatial_scale == 0
    }

    fn validate(&self) -> Result<()> {
        if self.batch == 0 || self.latent_channels == 0 || self.latent_dtype_bytes == 0 {
            return Err(Error::Unsupported(
                "ChainedPlanPricingProfile requires non-zero batch, latent_channels, and latent_dtype_bytes"
                    .into(),
            ));
        }
        if self.base_forward_workspace_bytes == 0 || self.base_vae_decode_workspace_bytes == 0 {
            return Err(Error::Unsupported(
                "ChainedPlanPricingProfile requires non-zero forward and decode workspace estimates"
                    .into(),
            ));
        }
        if self.is_audio() {
            if self.audio_latent_frames == 0 {
                return Err(Error::Unsupported(
                    "ChainedPlanPricingProfile (audio) requires audio_latent_frames > 0".into(),
                ));
            }
        } else if self.reference_width == 0
            || self.reference_height == 0
            || !self.reference_width.is_multiple_of(self.vae_spatial_scale)
            || !self.reference_height.is_multiple_of(self.vae_spatial_scale)
        {
            return Err(Error::Unsupported(
                "ChainedPlanPricingProfile (image) requires non-zero reference dimensions divisible by vae_spatial_scale"
                    .into(),
            ));
        }
        Ok(())
    }

    fn latent_bytes(&self, width: u32, height: u32, scalar_bytes: u64) -> Result<u64> {
        let b_c = u64::from(self.batch)
            .checked_mul(u64::from(self.latent_channels))
            .ok_or_else(|| Error::Msg("chained pricing batch*channels overflow".into()))?;
        if self.is_audio() {
            return b_c
                .checked_mul(self.audio_latent_frames)
                .and_then(|v| v.checked_mul(scalar_bytes))
                .ok_or_else(|| Error::Msg("chained pricing audio latent byte overflow".into()));
        }
        if width == 0
            || height == 0
            || !width.is_multiple_of(self.vae_spatial_scale)
            || !height.is_multiple_of(self.vae_spatial_scale)
        {
            return Err(Error::Unsupported(format!(
                "chained pricing geometry {width}x{height} must be non-zero and divisible by vae_spatial_scale {}",
                self.vae_spatial_scale
            )));
        }
        let lat_w = u64::from(width / self.vae_spatial_scale);
        let lat_h = u64::from(height / self.vae_spatial_scale);
        b_c.checked_mul(lat_h)
            .and_then(|v| v.checked_mul(lat_w))
            .and_then(|v| v.checked_mul(scalar_bytes))
            .ok_or_else(|| Error::Msg("chained pricing image latent byte overflow".into()))
    }

    fn scale_workspace(&self, base_bytes: u64, width: u32, height: u32) -> Result<u64> {
        if base_bytes == 0 || self.is_audio() {
            return Ok(base_bytes);
        }
        let ref_area = u128::from(self.reference_width) * u128::from(self.reference_height);
        let cur_area = u128::from(width) * u128::from(height);
        if ref_area == 0 || cur_area == 0 {
            return Err(Error::Unsupported(
                "chained pricing cannot scale workspace for zero pixel area".into(),
            ));
        }
        let scaled = u128::from(base_bytes)
            .checked_mul(cur_area)
            .map(|n| n.div_ceil(ref_area))
            .ok_or_else(|| Error::Msg("chained pricing workspace scaling overflow".into()))?;
        u64::try_from(scaled)
            .map(|v| v.max(1))
            .map_err(|_| Error::Msg("chained pricing workspace scaling exceeds u64".into()))
    }

    fn effective_transformer_weights(&self, pass: &crate::ComposedPassPlan) -> u64 {
        if pass.block_residency.is_some() {
            if let Some(bounded) = self.block_residency_transformer_weights_bytes {
                return bounded;
            }
        }
        self.transformer_weights_bytes
    }

    fn effective_forward_workspace(
        &self,
        pass: &crate::ComposedPassPlan,
        width: u32,
        height: u32,
    ) -> Result<u64> {
        let mut ws = self.scale_workspace(self.base_forward_workspace_bytes, width, height)?;
        if pass.head_chunked_attention.is_some() {
            if let Some(cap) = self.head_chunked_attention_workspace_bytes {
                let scaled_cap = self.scale_workspace(cap, width, height)?;
                ws = ws.min(scaled_cap);
            }
        }
        if pass.bounded_attention.is_some() {
            if let Some(cap) = self.bounded_attention_workspace_bytes {
                let scaled_cap = self.scale_workspace(cap, width, height)?;
                ws = ws.min(scaled_cap);
            }
        }
        Ok(ws)
    }

    fn effective_decode_workspace(
        &self,
        pass: &crate::ComposedPassPlan,
        width: u32,
        height: u32,
    ) -> Result<u64> {
        let mut ws = self.scale_workspace(self.base_vae_decode_workspace_bytes, width, height)?;
        if pass.bounded_decode.is_some() {
            if let Some(cap) = self.bounded_decode_workspace_bytes {
                ws = ws.min(cap);
            }
        }
        Ok(ws)
    }

    fn stream_geometry(&self, stream_id: &str, width: u32, height: u32) -> StreamPhaseGeometry {
        if self.is_audio() {
            StreamPhaseGeometry {
                stream_id: stream_id.to_owned(),
                width: 0,
                height: 0,
                latent_frames: 0,
                audio_tokens: self.audio_latent_frames,
                audio_duration_millis: self.audio_duration_millis,
                batch: self.batch,
                reference_count: 0,
                reference_canvases: Vec::new(),
                output_mode: StreamOutputMode::Buffered,
            }
        } else {
            StreamPhaseGeometry::image(stream_id, width, height, self.batch)
        }
    }

    fn overlay_allocs(&self) -> Vec<PricedAllocation> {
        if self.resident_overlay_bytes == 0 {
            Vec::new()
        } else {
            vec![PricedAllocation::new(
                "resident_overlays",
                self.domain,
                self.resident_overlay_bytes,
            )
            .with_alias_group("overlays")]
        }
    }
}

/// Complete whole-chain live-set memory pricing result (`SW-7047`, `ADM-3`, `MEM-3`, `DEC-8`).
///
/// Peak simultaneous working set (`priced_domain_peak.request_peak_bytes = max(max_pass_op,
/// max_transition_op)`) is explicitly distinct from `SW-7046`'s total retained output bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainedPlanLiveSetPricing {
    pub domain: MemoryBudgetDomain,
    pub pass_count: usize,
    pub operation_count: usize,
    pub transition_count: usize,
    pub request_live_set_plan: RequestLiveSetPlan,
    pub priced_domain_peak: PricedDomainPeak,
    pub all_domain_peaks: BTreeMap<MemoryBudgetDomain, PricedDomainPeak>,
}

/// Price an entire composed render plan (single pass, multi-pass `chained_denoise_passes`,
/// `low_res_start` + chain, `hires_fix` + chain, `LatentResample`, `PixelRoundTrip`, or audio
/// chain) into a [`RequestLiveSetPlan`] before loading weights (`SW-7047`, `ADM-3`, `MEM-3`).
pub fn price_composed_chained_plan(
    plan: &crate::ComposedRenderPlan,
    profile: &ChainedPlanPricingProfile,
) -> Result<ChainedPlanLiveSetPricing> {
    profile.validate()?;
    if plan.passes.is_empty() {
        return Err(Error::Unsupported(
            "price_composed_chained_plan requires at least one pass".into(),
        ));
    }

    let domain = profile.domain;
    let plan_is_audio = plan.passes[0].pixel_stride == 0;
    if plan_is_audio && !profile.is_audio() {
        return Err(Error::Unsupported(
            "price_composed_chained_plan: audio ComposedRenderPlan requires an audio ChainedPlanPricingProfile (vae_spatial_scale == 0)"
                .into(),
        ));
    }
    if !plan_is_audio && profile.is_audio() {
        return Err(Error::Unsupported(
            "price_composed_chained_plan: image ComposedRenderPlan requires an image ChainedPlanPricingProfile (vae_spatial_scale > 0)"
                .into(),
        ));
    }
    if plan
        .passes
        .iter()
        .any(|p| (p.pixel_stride == 0) != plan_is_audio)
    {
        return Err(Error::Unsupported(
            "price_composed_chained_plan: mixed audio and image passes in one ComposedRenderPlan"
                .into(),
        ));
    }
    let is_audio = plan_is_audio;

    let mut operations = Vec::new();
    let mut transitions = Vec::new();

    let first_pass = &plan.passes[0];
    let first_geom =
        profile.stream_geometry("primary", first_pass.target_width, first_pass.target_height);

    // 1. Conditioning operation.
    operations.push(PhaseOperationLiveSet {
        operation_id: "chain_conditioning".into(),
        phase: MemoryPhase::Conditioning,
        pass_index: 0,
        phase_index: 0,
        stream_geometries: vec![first_geom],
        resident_weights: vec![PricedAllocation::new(
            "conditioning_weights",
            domain,
            profile.conditioning_weights_bytes,
        )
        .with_alias_group("conditioning_weights")],
        resident_overlays: Vec::new(),
        concurrent_stream_activations: vec![PricedAllocation::new(
            "conditioning_workspace",
            domain,
            profile.conditioning_workspace_bytes,
        )],
        joint_workspaces: Vec::new(),
        retained_state: vec![PricedAllocation::new(
            "prompt_embeddings",
            domain,
            profile.retained_conditioning_bytes,
        )
        .with_alias_group("prompt_embeddings")],
        evidence_peak: None,
    });

    // Track departing operation id and geometry across passes.
    let mut prev_pass_last_op_id: Option<String> = None;
    let mut prev_pass_geom: (u32, u32) = (first_pass.target_width, first_pass.target_height);

    for (idx, pass) in plan.passes.iter().enumerate() {
        if pass.phases.is_empty() {
            return Err(Error::Unsupported(format!(
                "price_composed_chained_plan: pass {} has no denoise phases",
                pass.pass_index
            )));
        }

        let transformer_bytes = profile.effective_transformer_weights(pass);
        let pass_first_phase = &pass.phases[0];
        let pass_first_op_id = format!(
            "chain_pass_{}_phase_{}_{}",
            pass.pass_index, pass_first_phase.phase_index, pass.pass_role
        );

        // Inter-pass transition entering `pass` (`idx > 0`).
        if idx > 0 {
            let prev_pass = &plan.passes[idx - 1];
            let from_op_id = prev_pass_last_op_id
                .clone()
                .expect("previous pass always emitted at least one operation");
            let effective_transition = pass.transition_in.clone().unwrap_or_else(|| {
                if pass.produced_reference.is_some() {
                    crate::ChainedDenoiseTransitionMode::PixelRoundTrip {
                        width: pass.target_width,
                        height: pass.target_height,
                    }
                } else {
                    crate::ChainedDenoiseTransitionMode::Renoise
                }
            });

            if is_audio {
                match &effective_transition {
                    crate::ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
                        return Err(Error::Unsupported(format!(
                            "price_composed_chained_plan: audio pass {} refuses PixelRoundTrip({width}x{height})",
                            pass.pass_index
                        )));
                    }
                    crate::ChainedDenoiseTransitionMode::LatentResample {
                        spatial_factor, ..
                    } if *spatial_factor != (1, 1) => {
                        return Err(Error::Unsupported(format!(
                            "price_composed_chained_plan: audio pass {} refuses spatial LatentResample({spatial_factor:?})",
                            pass.pass_index
                        )));
                    }
                    _ => {}
                }
            }

            let prev_fp32 = profile.latent_bytes(prev_pass_geom.0, prev_pass_geom.1, 4)?;
            let prev_active = profile.latent_bytes(
                prev_pass_geom.0,
                prev_pass_geom.1,
                profile.latent_dtype_bytes,
            )?;
            let next_w = pass_first_phase.width;
            let next_h = pass_first_phase.height;
            let next_fp32 = profile.latent_bytes(next_w, next_h, 4)?;
            let prev_transformer = profile.effective_transformer_weights(prev_pass);
            let transition_transformer = prev_transformer.max(transformer_bytes);
            let needs_endpoint_ws =
                pass.estimate_source != Some(EstimateSource::PreviousEvaluation);
            let endpoint_ws = if needs_endpoint_ws {
                profile.effective_forward_workspace(
                    prev_pass,
                    prev_pass_geom.0,
                    prev_pass_geom.1,
                )?
            } else {
                0
            };

            let transition_id = format!(
                "chain_transition_pass_{}_to_{}",
                prev_pass.pass_index, pass.pass_index
            );

            let transition_op = match &effective_transition {
                crate::ChainedDenoiseTransitionMode::Start => {
                    return Err(Error::Unsupported(format!(
                        "price_composed_chained_plan: pass {} cannot use Start transition",
                        pass.pass_index
                    )));
                }
                crate::ChainedDenoiseTransitionMode::Continue => TransitionOperationLiveSet {
                    transition_id,
                    from_operation_id: from_op_id,
                    to_operation_id: pass_first_op_id.clone(),
                    mechanism: TransitionMechanismKind::LatentSpatialTransition,
                    resident_weights: vec![PricedAllocation::new(
                        "transformer",
                        domain,
                        transition_transformer,
                    )
                    .with_alias_group("transformer")],
                    resident_overlays: profile.overlay_allocs(),
                    transition_workspaces: Vec::new(),
                    live_handoff_buffers: vec![
                        PricedAllocation::new(
                            "prompt_embeddings",
                            domain,
                            profile.retained_conditioning_bytes,
                        )
                        .with_alias_group("prompt_embeddings"),
                        PricedAllocation::new("continue_handoff_latent", domain, prev_active),
                    ],
                },
                crate::ChainedDenoiseTransitionMode::Renoise => {
                    let noise_and_blend = prev_fp32
                        .checked_mul(2)
                        .ok_or_else(|| Error::Msg("renoise workspace byte overflow".into()))?;
                    let mut workspaces = vec![PricedAllocation::new(
                        "renoise_noise_and_blend",
                        domain,
                        noise_and_blend,
                    )];
                    if endpoint_ws > 0 {
                        workspaces.push(PricedAllocation::new(
                            "renoise_endpoint_eval_workspace",
                            domain,
                            endpoint_ws,
                        ));
                    }
                    TransitionOperationLiveSet {
                        transition_id,
                        from_operation_id: from_op_id,
                        to_operation_id: pass_first_op_id.clone(),
                        mechanism: TransitionMechanismKind::LatentSpatialTransition,
                        resident_weights: vec![PricedAllocation::new(
                            "transformer",
                            domain,
                            transition_transformer,
                        )
                        .with_alias_group("transformer")],
                        resident_overlays: profile.overlay_allocs(),
                        transition_workspaces: workspaces,
                        live_handoff_buffers: vec![
                            PricedAllocation::new(
                                "prompt_embeddings",
                                domain,
                                profile.retained_conditioning_bytes,
                            )
                            .with_alias_group("prompt_embeddings"),
                            PricedAllocation::new("clean_estimate_x0", domain, prev_fp32),
                        ],
                    }
                }
                crate::ChainedDenoiseTransitionMode::LatentResample {
                    spatial_factor,
                    temporal_factor,
                } => {
                    if spatial_factor.0 == 0 || spatial_factor.1 == 0 || *temporal_factor == 0 {
                        return Err(Error::Unsupported(format!(
                            "price_composed_chained_plan: pass {} LatentResample factors must be non-zero",
                            pass.pass_index
                        )));
                    }
                    let temp = u64::from(*temporal_factor);
                    let dest_fp32 = next_fp32.checked_mul(temp).ok_or_else(|| {
                        Error::Msg("latent resample destination latent overflow".into())
                    })?;
                    let six_buf = prev_fp32
                        .checked_mul(2)
                        .and_then(|lo| dest_fp32.checked_mul(4).and_then(|hi| lo.checked_add(hi)))
                        .ok_or_else(|| {
                            Error::Msg("latent resample transition workspace overflow".into())
                        })?;
                    let mut workspaces = vec![PricedAllocation::new(
                        "latent_resample_workspace",
                        domain,
                        six_buf,
                    )];
                    if endpoint_ws > 0 {
                        workspaces.push(PricedAllocation::new(
                            "latent_resample_endpoint_workspace",
                            domain,
                            endpoint_ws,
                        ));
                    }
                    TransitionOperationLiveSet {
                        transition_id,
                        from_operation_id: from_op_id,
                        to_operation_id: pass_first_op_id.clone(),
                        mechanism: TransitionMechanismKind::LatentSpatialTransition,
                        resident_weights: vec![PricedAllocation::new(
                            "transformer",
                            domain,
                            transition_transformer,
                        )
                        .with_alias_group("transformer")],
                        resident_overlays: profile.overlay_allocs(),
                        transition_workspaces: workspaces,
                        live_handoff_buffers: vec![
                            PricedAllocation::new(
                                "prompt_embeddings",
                                domain,
                                profile.retained_conditioning_bytes,
                            )
                            .with_alias_group("prompt_embeddings"),
                            PricedAllocation::new("resample_source_latent", domain, prev_fp32),
                            PricedAllocation::new("resample_dest_latent", domain, dest_fp32),
                        ],
                    }
                }
                crate::ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
                    if *width == 0 || *height == 0 {
                        return Err(Error::Unsupported(format!(
                            "price_composed_chained_plan: pass {} PixelRoundTrip requires non-zero dimensions",
                            pass.pass_index
                        )));
                    }
                    let decode_pass_ref = if prev_pass.bounded_decode.is_some() {
                        prev_pass
                    } else {
                        pass
                    };
                    let decode_ws = profile.effective_decode_workspace(
                        decode_pass_ref,
                        prev_pass_geom.0,
                        prev_pass_geom.1,
                    )?;
                    let encode_ws = profile.scale_workspace(
                        profile.base_vae_encode_workspace_bytes,
                        *width,
                        *height,
                    )?;
                    let codec_ws_floor = decode_ws.checked_add(encode_ws).ok_or_else(|| {
                        Error::Msg("pixel round-trip codec workspace overflow".into())
                    })?;
                    if codec_ws_floor == 0 {
                        return Err(Error::Unsupported(format!(
                            "price_composed_chained_plan: pass {} PixelRoundTrip requires non-zero codec workspace",
                            pass.pass_index
                        )));
                    }
                    let decoded_rgb8 = u64::from(prev_pass_geom.0)
                        .checked_mul(u64::from(prev_pass_geom.1))
                        .and_then(|px| px.checked_mul(3))
                        .and_then(|v| v.checked_mul(u64::from(profile.batch)))
                        .ok_or_else(|| {
                            Error::Msg("pixel round-trip decoded rgb overflow".into())
                        })?;
                    let resized_f32 = u64::from(*width)
                        .checked_mul(u64::from(*height))
                        .and_then(|px| px.checked_mul(3 * 4))
                        .and_then(|v| v.checked_mul(u64::from(profile.batch)))
                        .ok_or_else(|| {
                            Error::Msg("pixel round-trip resized pixel buffer overflow".into())
                        })?;
                    let target_latent_fp32 = profile.latent_bytes(*width, *height, 4)?;
                    let target_encode_and_renoise =
                        target_latent_fp32.checked_mul(3).ok_or_else(|| {
                            Error::Msg("pixel round-trip target latent overflow".into())
                        })?;

                    let mut codec_weights = vec![PricedAllocation::new(
                        "vae_decoder",
                        domain,
                        profile.vae_decoder_weights_bytes,
                    )
                    .with_alias_group("vae_decoder")];
                    if profile.vae_encoder_weights_bytes > 0 {
                        codec_weights.push(
                            PricedAllocation::new(
                                "vae_encoder",
                                domain,
                                profile.vae_encoder_weights_bytes,
                            )
                            .with_alias_group("vae_encoder"),
                        );
                    }
                    let mut codec_workspaces = vec![PricedAllocation::new(
                        "vae_decode_workspace",
                        domain,
                        decode_ws,
                    )];
                    if encode_ws > 0 {
                        codec_workspaces.push(PricedAllocation::new(
                            "vae_encode_workspace",
                            domain,
                            encode_ws,
                        ));
                    }
                    TransitionOperationLiveSet {
                        transition_id,
                        from_operation_id: from_op_id,
                        to_operation_id: pass_first_op_id.clone(),
                        mechanism: TransitionMechanismKind::LearnedComponentTransition {
                            learned_component_workspace_bytes: codec_ws_floor,
                        },
                        resident_weights: codec_weights,
                        resident_overlays: Vec::new(),
                        transition_workspaces: codec_workspaces,
                        live_handoff_buffers: vec![
                            PricedAllocation::new(
                                "prompt_embeddings",
                                domain,
                                profile.retained_conditioning_bytes,
                            )
                            .with_alias_group("prompt_embeddings"),
                            PricedAllocation::new("pixel_round_trip_src_latent", domain, prev_fp32),
                            PricedAllocation::new(
                                "pixel_round_trip_decoded_rgb8",
                                domain,
                                decoded_rgb8,
                            ),
                            PricedAllocation::new(
                                "pixel_round_trip_resized_f32",
                                domain,
                                resized_f32,
                            ),
                            PricedAllocation::new(
                                "pixel_round_trip_target_latent_and_renoise",
                                domain,
                                target_encode_and_renoise,
                            ),
                        ],
                    }
                }
                crate::ChainedDenoiseTransitionMode::RouteSupplied { .. } => {
                    let route_ws = profile
                        .route_supplied_transition_workspace_bytes
                        .max(prev_fp32);
                    TransitionOperationLiveSet {
                        transition_id,
                        from_operation_id: from_op_id,
                        to_operation_id: pass_first_op_id.clone(),
                        mechanism: TransitionMechanismKind::LatentSpatialTransition,
                        resident_weights: vec![PricedAllocation::new(
                            "transformer",
                            domain,
                            transition_transformer,
                        )
                        .with_alias_group("transformer")],
                        resident_overlays: profile.overlay_allocs(),
                        transition_workspaces: vec![PricedAllocation::new(
                            "route_supplied_transition_workspace",
                            domain,
                            route_ws,
                        )],
                        live_handoff_buffers: vec![
                            PricedAllocation::new(
                                "prompt_embeddings",
                                domain,
                                profile.retained_conditioning_bytes,
                            )
                            .with_alias_group("prompt_embeddings"),
                            PricedAllocation::new("route_supplied_handoff", domain, prev_fp32),
                        ],
                    }
                }
            };
            transitions.push(transition_op);
        }

        // Emit one PhaseOperationLiveSet per phase inside `pass` + intra-pass transitions (e.g. low_res_start).
        let mut prev_phase_op_id: Option<String> = None;
        for (phase_ordinal, phase) in pass.phases.iter().enumerate() {
            let op_id = format!(
                "chain_pass_{}_phase_{}_{}",
                pass.pass_index, phase.phase_index, pass.pass_role
            );
            let forward_ws =
                profile.effective_forward_workspace(pass, phase.width, phase.height)?;
            let active_latent =
                profile.latent_bytes(phase.width, phase.height, profile.latent_dtype_bytes)?;
            let mut retained = vec![
                PricedAllocation::new(
                    "prompt_embeddings",
                    domain,
                    profile.retained_conditioning_bytes,
                )
                .with_alias_group("prompt_embeddings"),
                PricedAllocation::new(
                    format!(
                        "pass_{}_phase_{}_latent",
                        pass.pass_index, phase.phase_index
                    ),
                    domain,
                    active_latent,
                ),
            ];
            if profile.solver_history_bytes > 0 {
                retained.push(PricedAllocation::new(
                    "solver_history",
                    domain,
                    profile.solver_history_bytes,
                ));
            }
            operations.push(PhaseOperationLiveSet {
                operation_id: op_id.clone(),
                phase: MemoryPhase::Denoise,
                pass_index: pass.pass_index,
                phase_index: phase.phase_index,
                stream_geometries: vec![profile.stream_geometry(
                    "primary",
                    phase.width,
                    phase.height,
                )],
                resident_weights: vec![PricedAllocation::new(
                    "transformer",
                    domain,
                    transformer_bytes,
                )
                .with_alias_group("transformer")],
                resident_overlays: profile.overlay_allocs(),
                concurrent_stream_activations: vec![PricedAllocation::new(
                    format!(
                        "pass_{}_phase_{}_forward_workspace",
                        pass.pass_index, phase.phase_index
                    ),
                    domain,
                    forward_ws,
                )],
                joint_workspaces: Vec::new(),
                retained_state: retained,
                evidence_peak: None,
            });

            if let Some(prev_op) = prev_phase_op_id.as_ref() {
                let prev_phase = &pass.phases[phase_ordinal - 1];
                let intra_transition = pass
                    .transitions
                    .iter()
                    .find(|t| t.step == prev_phase.end_step);
                let low_res_action = intra_transition.and_then(|t| {
                    t.actions.iter().find_map(|a| match a {
                        crate::PhaseTransitionAction::CleanEstimateSpatialResizeRenoise {
                            from_width,
                            from_height,
                            to_width,
                            to_height,
                            scale_bits: _,
                        } => Some((*from_width, *from_height, *to_width, *to_height)),
                        _ => None,
                    })
                });
                if let Some((low_w, low_h, full_w, full_h)) = low_res_action {
                    let est_src = pass
                        .estimate_source
                        .unwrap_or(EstimateSource::EndpointEvaluation);
                    let low_fp32 = profile.latent_bytes(low_w, low_h, 4)?;
                    let full_fp32 = profile.latent_bytes(full_w, full_h, 4)?;
                    let six_buf = low_fp32
                        .checked_mul(2)
                        .and_then(|lo| full_fp32.checked_mul(4).and_then(|hi| lo.checked_add(hi)))
                        .ok_or_else(|| {
                            Error::Msg("intra-pass low_res_start six-buffer overflow".into())
                        })?;
                    let snapshot_bytes = low_fp32
                        .checked_mul(2)
                        .ok_or_else(|| Error::Msg("intra-pass snapshot overflow".into()))?;
                    let mut workspaces = vec![PricedAllocation::new(
                        "low_res_start_six_buffer_workspace",
                        domain,
                        six_buf,
                    )];
                    if est_src == EstimateSource::EndpointEvaluation {
                        let ep_ws = profile.effective_forward_workspace(pass, low_w, low_h)?;
                        workspaces.push(PricedAllocation::new(
                            "low_res_start_endpoint_workspace",
                            domain,
                            ep_ws,
                        ));
                    }
                    transitions.push(TransitionOperationLiveSet {
                        transition_id: format!(
                            "chain_pass_{}_intra_phase_{}_to_{}",
                            pass.pass_index, prev_phase.phase_index, phase.phase_index
                        ),
                        from_operation_id: prev_op.clone(),
                        to_operation_id: op_id.clone(),
                        mechanism: TransitionMechanismKind::LatentSpatialTransition,
                        resident_weights: vec![PricedAllocation::new(
                            "transformer",
                            domain,
                            transformer_bytes,
                        )
                        .with_alias_group("transformer")],
                        resident_overlays: profile.overlay_allocs(),
                        transition_workspaces: workspaces,
                        live_handoff_buffers: vec![
                            PricedAllocation::new(
                                "prompt_embeddings",
                                domain,
                                profile.retained_conditioning_bytes,
                            )
                            .with_alias_group("prompt_embeddings"),
                            PricedAllocation::new(
                                "low_res_start_solver_snapshot",
                                domain,
                                snapshot_bytes,
                            ),
                        ],
                    });
                }
            }

            prev_phase_op_id = Some(op_id);
            prev_pass_geom = (phase.width, phase.height);
        }

        prev_pass_last_op_id = prev_phase_op_id;
    }

    // Final decode stage at the terminal pass geometry.
    let last_pass = plan
        .passes
        .last()
        .expect("plan.passes verified non-empty above");
    let final_decode_ws =
        profile.effective_decode_workspace(last_pass, prev_pass_geom.0, prev_pass_geom.1)?;
    let final_output_bytes = if is_audio {
        profile.latent_bytes(0, 0, 4)?
    } else {
        u64::from(prev_pass_geom.0)
            .checked_mul(u64::from(prev_pass_geom.1))
            .and_then(|px| px.checked_mul(3))
            .and_then(|v| v.checked_mul(u64::from(profile.batch)))
            .ok_or_else(|| Error::Msg("final decoded RGB byte overflow".into()))?
    };
    operations.push(PhaseOperationLiveSet {
        operation_id: "chain_final_decode".into(),
        phase: MemoryPhase::Decode,
        pass_index: last_pass.pass_index,
        phase_index: 0,
        stream_geometries: vec![profile.stream_geometry(
            "primary",
            prev_pass_geom.0,
            prev_pass_geom.1,
        )],
        resident_weights: vec![PricedAllocation::new(
            "vae_decoder",
            domain,
            profile.vae_decoder_weights_bytes,
        )
        .with_alias_group("vae_decoder")],
        resident_overlays: Vec::new(),
        concurrent_stream_activations: vec![PricedAllocation::new(
            "final_decode_workspace",
            domain,
            final_decode_ws,
        )],
        joint_workspaces: Vec::new(),
        retained_state: vec![PricedAllocation::new(
            "final_decoded_output",
            domain,
            final_output_bytes,
        )],
        evidence_peak: None,
    });

    let operation_count = operations.len();
    let transition_count = transitions.len();
    let request_live_set_plan = RequestLiveSetPlan {
        operations,
        transitions,
    };
    let priced_domain_peak = request_live_set_plan.price_domain(domain)?;
    let all_domain_peaks = request_live_set_plan.price_all_domains()?;

    Ok(ChainedPlanLiveSetPricing {
        domain,
        pass_count: plan.passes.len(),
        operation_count,
        transition_count,
        request_live_set_plan,
        priced_domain_peak,
        all_domain_peaks,
    })
}

/// Price a [`crate::ResolvedChainedDenoisePlan`] into a [`RequestLiveSetPlan`] before loading
/// weights (`SW-7047`, `ADM-3`, `MEM-3`), sharing the exact pricing math of
/// [`price_composed_chained_plan`].
pub fn price_resolved_chained_plan(
    plan: &crate::ResolvedChainedDenoisePlan,
    profile: &ChainedPlanPricingProfile,
) -> Result<ChainedPlanLiveSetPricing> {
    plan.validate()?;
    profile.validate()?;
    let is_audio = profile.is_audio();
    let pixel_stride = if is_audio {
        0
    } else {
        profile.vae_spatial_scale
    };
    let mut composed_passes = Vec::with_capacity(plan.passes.len());
    for pass in &plan.passes {
        let mut compiled = if is_audio {
            crate::ComposedPassPlan::single_phase_audio(
                pass.pass_index,
                profile.latent_channels,
                pass.sampler.clone(),
                pass.guidance.unwrap_or(0.0),
                pass.schedule.sigmas().to_vec(),
                [
                    crate::RenderStage::Schedule,
                    crate::RenderStage::PromptPrep,
                    crate::RenderStage::Encode,
                    crate::RenderStage::Init,
                    crate::RenderStage::Enter,
                    crate::RenderStage::Denoise,
                    crate::RenderStage::Exit,
                    crate::RenderStage::PostLatent,
                    crate::RenderStage::Decode,
                    crate::RenderStage::Output,
                ],
            )?
        } else {
            let (w, h) = pass
                .geometry
                .unwrap_or((profile.reference_width, profile.reference_height));
            crate::ComposedPassPlan::single_phase(
                pass.pass_index,
                w,
                h,
                pixel_stride,
                profile.latent_channels,
                pass.sampler.clone(),
                pass.guidance.unwrap_or(0.0),
                pass.schedule.sigmas().to_vec(),
                None,
            )?
        };
        compiled.pass_role = pass.pass_role.clone();
        compiled.schedule_source = pass.schedule.source_kind;
        compiled.scheduler = Some(pass.scheduler.clone());
        compiled.denoise = pass.denoise;
        compiled.transition_in = Some(pass.transition_in.clone());
        compiled.estimate_source = pass.estimate_source;
        compiled.history_policy = pass.history_policy;
        compiled.seed_policy = Some(pass.seed_policy);
        compiled.guidance_operator = pass.guidance_operator;
        composed_passes.push(compiled);
    }
    let composed = crate::ComposedRenderPlan {
        route_id: "resolved_chained_plan".into(),
        backend: "shared".into(),
        sample_count: 1,
        request_has_phases: false,
        pass0_has_conditioning: false,
        resolved_feature_order: vec![crate::CHAINED_DENOISE_PASSES_FEATURE_ID.to_owned()],
        passes: composed_passes,
    };
    price_composed_chained_plan(&composed, profile)
}

/// Admitted whole-chain pricing and equivalent-rung decision returned by
/// [`admit_composed_chained_plan`] (`SW-7047`, `ADM-3`, `MEM-3`, `DEC-8`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainedPlanAdmissionReceipt {
    pub resolved_plan: crate::ComposedRenderPlan,
    pub work_accounting: crate::WholeJobWorkAccounting,
    pub pricing: ChainedPlanLiveSetPricing,
    pub decision: EquivalentFeatureAdmissionDecision,
}

/// Validate whole-job work, price the entire composed chained plan into [`RequestLiveSetPlan`],
/// and run [`select_equivalent_feature_admission`] against `budget` (`SW-7047`, `ADM-3`, `MEM-3`,
/// `DEC-8`).
///
/// Guarantees:
/// - `FeatureClass::Recipe` specs (including `chained_denoise_passes`, `low_res_start`, `hires_fix`)
///   are NEVER auto-selected by admission (`skipped_non_equivalent_features` always excludes them).
/// - When baseline peak exceeds `budget`, each structurally applicable `FeatureClass::Equivalent`
///   rung supplied by `build_equivalent_invocation` is composed onto the chained plan, revalidated
///   against `limits`, and re-priced via [`price_composed_chained_plan`]; the least-cost rung that
///   fits `budget` is selected and returned in [`ChainedPlanAdmissionReceipt`].
/// - Refuses fail-closed when even the lowest priced equivalent rung exceeds `budget` (e.g. `peak - 1`).
#[allow(clippy::too_many_arguments)]
pub fn admit_composed_chained_plan<F>(
    registry: &crate::FeatureRegistry,
    route: &crate::FeatureRouteStructure,
    base_plan: &crate::ComposedRenderPlan,
    user_invocations: &[crate::FeatureInvocation],
    profile: &ChainedPlanPricingProfile,
    budget: MemoryBudget,
    contract: Option<&MemoryProviderContract>,
    limits: &crate::WholeJobWorkLimits,
    mut build_equivalent_invocation: F,
) -> Result<ChainedPlanAdmissionReceipt>
where
    F: FnMut(&DiscoveredEquivalentMeasure) -> Option<(crate::FeatureInvocation, String)>,
{
    let baseline_plan =
        registry.compose_with_limits(route, base_plan.clone(), user_invocations, limits)?;
    let baseline_work = baseline_plan.validate_whole_job_work(limits)?;
    let baseline_pricing = price_composed_chained_plan(&baseline_plan, profile)?;
    let baseline_peak = baseline_pricing.priced_domain_peak.request_peak_bytes;

    let mut evaluated_plans: BTreeMap<
        &'static str,
        (
            crate::ComposedRenderPlan,
            crate::WholeJobWorkAccounting,
            ChainedPlanLiveSetPricing,
        ),
    > = BTreeMap::new();

    let mut candidate_error: Option<Error> = None;
    let decision = select_equivalent_feature_admission(
        registry,
        route,
        budget,
        baseline_peak,
        contract,
        |discovered, _baseline| {
            let (equiv_invocation, summary) = build_equivalent_invocation(discovered)?;
            let mut candidate_invocations = user_invocations.to_vec();
            if let Some(existing) = candidate_invocations
                .iter_mut()
                .find(|inv| inv.feature_id == equiv_invocation.feature_id)
            {
                if *existing == equiv_invocation {
                    // Already active with identical parameters in baseline_plan; skip duplicate.
                    return None;
                }
                *existing = equiv_invocation;
            } else {
                candidate_invocations.push(equiv_invocation);
            }
            let candidate_plan = match registry.compose_with_limits(
                route,
                base_plan.clone(),
                &candidate_invocations,
                limits,
            ) {
                Ok(plan) => plan,
                Err(Error::Unsupported(_)) | Err(Error::WholeJobWorkRefused(_)) => return None,
                Err(err) => {
                    if candidate_error.is_none() {
                        candidate_error = Some(err);
                    }
                    return None;
                }
            };
            let candidate_work = match candidate_plan.validate_whole_job_work(limits) {
                Ok(work) => work,
                Err(Error::Unsupported(_)) | Err(Error::WholeJobWorkRefused(_)) => return None,
                Err(err) => {
                    if candidate_error.is_none() {
                        candidate_error = Some(err);
                    }
                    return None;
                }
            };
            let candidate_pricing = match price_composed_chained_plan(&candidate_plan, profile) {
                Ok(pricing) => pricing,
                Err(Error::Unsupported(_)) => return None,
                Err(err) => {
                    if candidate_error.is_none() {
                        candidate_error = Some(err);
                    }
                    return None;
                }
            };
            let peak = candidate_pricing.priced_domain_peak.request_peak_bytes;
            evaluated_plans.insert(
                discovered.feature_id,
                (candidate_plan, candidate_work, candidate_pricing),
            );
            Some((peak, summary))
        },
    );
    if let Some(err) = candidate_error {
        return Err(err);
    }
    let decision = decision.map_err(Error::from)?;

    if let Some(selected) = &decision.selected {
        let (resolved_plan, work_accounting, pricing) =
            evaluated_plans.remove(selected.feature_id).ok_or_else(|| {
                Error::Msg(format!(
                    "admit_composed_chained_plan: missing re-priced plan for selected feature '{}'",
                    selected.feature_id
                ))
            })?;
        Ok(ChainedPlanAdmissionReceipt {
            resolved_plan,
            work_accounting,
            pricing,
            decision,
        })
    } else {
        Ok(ChainedPlanAdmissionReceipt {
            resolved_plan: baseline_plan,
            work_accounting: baseline_work,
            pricing: baseline_pricing,
            decision,
        })
    }
}

#[cfg(test)]
mod sw_7047_chained_pricing_tests {
    use super::*;
    use crate::{
        BlockResidencyFeature, BoundedAttentionFeature, BoundedDecodeFeature,
        ChainedDenoisePassDefaults, ChainedDenoisePassEntry, ChainedDenoisePassesFeature,
        ChainedDenoisePassesSpec, ChainedDenoiseTransitionMode, ComposedPassPlan,
        ComposedRenderPlan, EstimateSource, FeatureInvocation, FeatureParameters, FeatureRegistry,
        FeatureRouteStructure, HeadChunkedAttentionFeature, HiresFixFeature, LowResStartFeature,
        Modality, Pass0ConditioningRequirement, WholeJobWorkLimits,
    };

    fn image_route() -> FeatureRouteStructure {
        FeatureRouteStructure {
            route_id: "flux1_dev_chained_pricing_fixture".into(),
            family: "flux".into(),
            backend: "mlx".into(),
            modality: Modality::Image,
            is_diffusion_route: true,
            has_render_plan: true,
            has_packed_image_trajectory: true,
            supports_spatial_unpack_repack: true,
            supports_clean_estimate_renoise_transition: true,
            pass0_conditioning: Pass0ConditioningRequirement::NoiseStartSupported,
            conditioning_modules: Vec::new(),
            supports_multiphase_denoise: false,
            supports_produced_reference_multipass: true,
            supports_expert_switching: false,
            supports_pag: true,
            supports_nag: false,
            supports_guidance: true,
            default_executed_steps: Some(8),
            pixel_stride: Some(16),
            token_width: Some(64),
            min_size: Some(256),
            tiling_law: Some(crate::latent_codec::KL2D_FLUX2_TILING_LAW),
            supports_bounded_attention: true,
            streamable_block_count: Some(19),
            block_residency_windows: None,
            block_residency_unavailable_reason: None,
            block_residency_conditions: Vec::new(),
        }
    }

    fn audio_route() -> FeatureRouteStructure {
        FeatureRouteStructure {
            route_id: "moss_sfx_v2_chained_pricing_fixture".into(),
            family: "moss_sfx".into(),
            backend: "candle".into(),
            modality: Modality::Audio,
            is_diffusion_route: true,
            has_render_plan: true,
            has_packed_image_trajectory: false,
            supports_spatial_unpack_repack: false,
            supports_clean_estimate_renoise_transition: false,
            pass0_conditioning: Pass0ConditioningRequirement::NoiseStartSupported,
            conditioning_modules: Vec::new(),
            supports_multiphase_denoise: false,
            supports_produced_reference_multipass: false,
            supports_expert_switching: false,
            supports_pag: false,
            supports_nag: false,
            supports_guidance: true,
            default_executed_steps: Some(8),
            pixel_stride: None,
            token_width: Some(128),
            min_size: None,
            tiling_law: None,
            supports_bounded_attention: false,
            streamable_block_count: None,
            block_residency_windows: None,
            block_residency_unavailable_reason: None,
            block_residency_conditions: Vec::new(),
        }
    }

    fn base_image_plan(
        route: &FeatureRouteStructure,
        width: u32,
        height: u32,
    ) -> ComposedRenderPlan {
        let pass = ComposedPassPlan::single_phase(
            0,
            width,
            height,
            16,
            64,
            "euler",
            3.5,
            vec![1.0, 0.75, 0.5, 0.25, 0.0],
            None,
        )
        .unwrap();
        ComposedRenderPlan {
            route_id: route.route_id.clone(),
            backend: route.backend.clone(),
            sample_count: 1,
            request_has_phases: false,
            pass0_has_conditioning: false,
            resolved_feature_order: Vec::new(),
            passes: vec![pass],
        }
    }

    fn image_profile() -> ChainedPlanPricingProfile {
        let mut p = ChainedPlanPricingProfile::image(
            MemoryBudgetDomain::UnifiedMemory,
            1,
            16,
            8,
            1024,
            1024,
            512 * 1024 * 1024,  // conditioning weights
            4096 * 1024 * 1024, // transformer weights
            256 * 1024 * 1024,  // vae decoder weights
            256 * 1024 * 1024,  // vae encoder weights
            512 * 1024 * 1024,  // base forward workspace @ 1024x1024
            256 * 1024 * 1024,  // base vae decode workspace @ 1024x1024
            192 * 1024 * 1024,  // base vae encode workspace @ 1024x1024
        );
        p.bounded_decode_workspace_bytes = Some(64 * 1024 * 1024);
        p.bounded_attention_workspace_bytes = Some(192 * 1024 * 1024);
        p.head_chunked_attention_workspace_bytes = Some(256 * 1024 * 1024);
        p.block_residency_transformer_weights_bytes = Some(1536 * 1024 * 1024);
        p
    }

    #[test]
    fn sw7047_prices_all_chained_transitions_low_res_hires_and_audio_distinct_from_retained_bytes()
    {
        let registry = FeatureRegistry::standard();
        let route = image_route();
        let profile = image_profile();
        let limits = WholeJobWorkLimits::v1();

        // 1. Continue vs Renoise(PreviousEvaluation) vs Renoise(EndpointEvaluation) vs LatentResample vs PixelRoundTrip
        let single_plan = base_image_plan(&route, 1024, 1024);
        let single_priced = price_composed_chained_plan(&single_plan, &profile).unwrap();

        let continue_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            ChainedDenoisePassEntry {
                steps: Some(4),
                denoise: Some(1.0),
                transition: Some(ChainedDenoiseTransitionMode::Continue),
                ..Default::default()
            },
        ]);
        let continue_plan = registry
            .compose_with_limits(
                &route,
                base_image_plan(&route, 1024, 1024),
                &[FeatureInvocation {
                    feature_id: ChainedDenoisePassesFeature::ID.into(),
                    parameters: FeatureParameters::ChainedDenoisePasses {
                        spec: continue_spec,
                        pass_schedules: vec![
                            vec![1.0, 0.875, 0.75, 0.625, 0.5],
                            vec![0.5, 0.375, 0.25, 0.125, 0.0],
                        ],
                    },
                }],
                &limits,
            )
            .unwrap();
        let continue_priced = price_composed_chained_plan(&continue_plan, &profile).unwrap();
        assert_eq!(continue_priced.transition_count, 1);
        // Continue adds NO transition workspace beyond the pass peak.
        assert!(
            continue_priced.priced_domain_peak.max_transition_peak_bytes
                <= continue_priced.priced_domain_peak.max_operation_peak_bytes
        );
        assert_eq!(
            continue_priced.priced_domain_peak.request_peak_bytes,
            single_priced.priced_domain_peak.request_peak_bytes
        );

        let renoise_prev_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            ChainedDenoisePassEntry {
                steps: Some(4),
                denoise: Some(0.5),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                estimate_source: Some(EstimateSource::PreviousEvaluation),
                ..Default::default()
            },
        ]);
        let renoise_ep_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            ChainedDenoisePassEntry {
                steps: Some(4),
                denoise: Some(0.5),
                transition: Some(ChainedDenoiseTransitionMode::Renoise),
                estimate_source: Some(EstimateSource::EndpointEvaluation),
                ..Default::default()
            },
        ]);
        let renoise_prev = price_composed_chained_plan(
            &registry
                .compose_with_limits(
                    &route,
                    base_image_plan(&route, 1024, 1024),
                    &[FeatureInvocation {
                        feature_id: ChainedDenoisePassesFeature::ID.into(),
                        parameters: FeatureParameters::ChainedDenoisePasses {
                            spec: renoise_prev_spec,
                            pass_schedules: Vec::new(),
                        },
                    }],
                    &limits,
                )
                .unwrap(),
            &profile,
        )
        .unwrap();
        let renoise_ep = price_composed_chained_plan(
            &registry
                .compose_with_limits(
                    &route,
                    base_image_plan(&route, 1024, 1024),
                    &[FeatureInvocation {
                        feature_id: ChainedDenoisePassesFeature::ID.into(),
                        parameters: FeatureParameters::ChainedDenoisePasses {
                            spec: renoise_ep_spec,
                            pass_schedules: Vec::new(),
                        },
                    }],
                    &limits,
                )
                .unwrap(),
            &profile,
        )
        .unwrap();
        // EndpointEvaluation transition includes endpoint forward workspace above PreviousEvaluation!
        assert!(
            renoise_ep.priced_domain_peak.max_transition_peak_bytes
                > renoise_prev.priced_domain_peak.max_transition_peak_bytes
        );

        // 2. LatentResample 2x scales pass 1 geometry (2048x2048) and charges LatentSpatialTransition workspace.
        let resample_spec = ChainedDenoisePassesSpec::new(vec![
            ChainedDenoisePassEntry::new(4, 1.0),
            ChainedDenoisePassEntry {
                steps: Some(4),
                denoise: Some(0.5),
                transition: Some(ChainedDenoiseTransitionMode::LatentResample {
                    spatial_factor: (2, 2),
                    temporal_factor: 1,
                }),
                estimate_source: Some(EstimateSource::PreviousEvaluation),
                ..Default::default()
            },
        ]);
        let resample_plan = registry
            .compose_with_limits(
                &route,
                base_image_plan(&route, 1024, 1024),
                &[FeatureInvocation {
                    feature_id: ChainedDenoisePassesFeature::ID.into(),
                    parameters: FeatureParameters::ChainedDenoisePasses {
                        spec: resample_spec,
                        pass_schedules: Vec::new(),
                    },
                }],
                &limits,
            )
            .unwrap();
        let resample_priced = price_composed_chained_plan(&resample_plan, &profile).unwrap();
        assert!(
            resample_priced.priced_domain_peak.request_peak_bytes
                > single_priced.priced_domain_peak.request_peak_bytes
        );

        // 3. low_res_start (pass 0 only) + user chain + hires_fix (PixelRoundTrip LearnedComponentTransition)
        let composed_all = registry
            .compose_with_limits(
                &route,
                base_image_plan(&route, 1024, 1024),
                &[
                    FeatureInvocation {
                        feature_id: ChainedDenoisePassesFeature::ID.into(),
                        parameters: FeatureParameters::ChainedDenoisePasses {
                            spec: ChainedDenoisePassesSpec::new(vec![
                                ChainedDenoisePassEntry::new(6, 1.0),
                                ChainedDenoisePassEntry::new(4, 0.5),
                            ]),
                            pass_schedules: Vec::new(),
                        },
                    },
                    FeatureInvocation {
                        feature_id: LowResStartFeature::ID.into(),
                        parameters: FeatureParameters::LowResStart {
                            k: 3,
                            scale: Some(0.5),
                        },
                    },
                    FeatureInvocation {
                        feature_id: HiresFixFeature::ID.into(),
                        parameters: FeatureParameters::HiresFix {
                            width: 2048,
                            height: 2048,
                            steps: 4,
                            strength: Some(0.4),
                            sigmas: vec![0.4, 0.3, 0.2, 0.1, 0.0],
                        },
                    },
                ],
                &limits,
            )
            .unwrap();
        let composed_work = composed_all.validate_whole_job_work(&limits).unwrap();
        let composed_priced = price_composed_chained_plan(&composed_all, &profile).unwrap();
        assert_eq!(composed_priced.pass_count, 3);
        // 3 transitions: intra-pass low_res_start on pass 0, inter-pass 0->1 Renoise, inter-pass 1->2 hires_fix PixelRoundTrip!
        assert_eq!(composed_priced.transition_count, 3);
        assert!(composed_priced
            .request_live_set_plan
            .transitions
            .iter()
            .any(|t| matches!(
                t.mechanism,
                TransitionMechanismKind::LearnedComponentTransition {
                    learned_component_workspace_bytes
                } if learned_component_workspace_bytes > 0
            )));
        // Peak simultaneous working set (GB-scale) is strictly distinct from SW-7046's retained output bytes!
        assert_ne!(
            composed_priced.priced_domain_peak.request_peak_bytes,
            composed_work.retained_output_bytes
        );
        assert!(
            composed_priced.priced_domain_peak.request_peak_bytes
                > composed_work.retained_output_bytes
        );

        // 4. ResolvedChainedDenoisePlan direct pricing agrees with ComposedRenderPlan pricing.
        let resolved = crate::resolve_chained_denoise_plan(
            "sw7047_test",
            &ChainedDenoisePassesSpec::new(vec![
                ChainedDenoisePassEntry::new(4, 1.0),
                ChainedDenoisePassEntry {
                    steps: Some(4),
                    denoise: Some(0.5),
                    transition: Some(ChainedDenoiseTransitionMode::PixelRoundTrip {
                        width: 2048,
                        height: 2048,
                    }),
                    ..Default::default()
                },
            ]),
            42,
            0,
            None,
            None,
            None,
            None,
            &ChainedDenoisePassDefaults::new(4, "euler", "normal").with_geometry(1024, 1024),
            |_idx, _sched, steps| {
                Ok((0..=steps)
                    .map(|i| 1.0 - (i as f32) / (steps as f32))
                    .collect())
            },
        )
        .unwrap();
        let resolved_priced = price_resolved_chained_plan(&resolved, &profile).unwrap();
        assert_eq!(resolved_priced.pass_count, 2);
        assert_eq!(resolved_priced.transition_count, 1);
        assert!(resolved_priced
            .all_domain_peaks
            .contains_key(&MemoryBudgetDomain::UnifiedMemory));

        // 5. Audio chained pricing (1D audio latent dimensions, Continue/Renoise).
        let a_route = audio_route();
        let a_profile = ChainedPlanPricingProfile::audio(
            MemoryBudgetDomain::DeviceVram,
            1,
            128,
            1500,
            30_000,
            256 * 1024 * 1024,
            1024 * 1024 * 1024,
            128 * 1024 * 1024,
            256 * 1024 * 1024,
            96 * 1024 * 1024,
        );
        let a_base = ComposedRenderPlan {
            route_id: a_route.route_id.clone(),
            backend: a_route.backend.clone(),
            sample_count: 1,
            request_has_phases: false,
            pass0_has_conditioning: false,
            resolved_feature_order: Vec::new(),
            passes: vec![ComposedPassPlan::single_phase_audio(
                0,
                128,
                "flow-match-euler",
                4.0,
                vec![1.0, 0.5, 0.0],
                [
                    crate::RenderStage::Schedule,
                    crate::RenderStage::PromptPrep,
                    crate::RenderStage::Encode,
                    crate::RenderStage::Init,
                    crate::RenderStage::Enter,
                    crate::RenderStage::Denoise,
                    crate::RenderStage::Exit,
                    crate::RenderStage::PostLatent,
                    crate::RenderStage::Decode,
                    crate::RenderStage::Output,
                ],
            )
            .unwrap()],
        };
        let a_composed = registry
            .compose_with_limits(
                &a_route,
                a_base,
                &[FeatureInvocation {
                    feature_id: ChainedDenoisePassesFeature::ID.into(),
                    parameters: FeatureParameters::ChainedDenoisePasses {
                        spec: ChainedDenoisePassesSpec::new(vec![
                            ChainedDenoisePassEntry::new(4, 1.0),
                            ChainedDenoisePassEntry::new(4, 0.5),
                        ]),
                        pass_schedules: Vec::new(),
                    },
                }],
                &limits,
            )
            .unwrap();
        let a_priced = price_composed_chained_plan(&a_composed, &a_profile).unwrap();
        assert_eq!(a_priced.pass_count, 2);
        assert_eq!(a_priced.transition_count, 1);
        assert!(a_priced
            .all_domain_peaks
            .contains_key(&MemoryBudgetDomain::DeviceVram));
        assert!(!a_priced
            .all_domain_peaks
            .contains_key(&MemoryBudgetDomain::UnifiedMemory));
    }

    #[test]
    fn sw7047_admission_budget_boundaries_never_auto_select_recipe_and_compose_equivalent_rungs() {
        let registry = FeatureRegistry::standard();
        let route = image_route();
        let profile = image_profile();
        let limits = WholeJobWorkLimits::v1();
        let base = base_image_plan(&route, 1024, 1024);
        let user_invocations = vec![FeatureInvocation {
            feature_id: ChainedDenoisePassesFeature::ID.into(),
            parameters: FeatureParameters::ChainedDenoisePasses {
                spec: ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry::new(4, 1.0),
                    ChainedDenoisePassEntry {
                        steps: Some(4),
                        denoise: Some(0.5),
                        transition: Some(ChainedDenoiseTransitionMode::Renoise),
                        estimate_source: Some(EstimateSource::PreviousEvaluation),
                        ..Default::default()
                    },
                ]),
                pass_schedules: Vec::new(),
            },
        }];

        let equiv_builder =
            |discovered: &DiscoveredEquivalentMeasure| -> Option<(FeatureInvocation, String)> {
                match discovered.feature_id {
                    BoundedDecodeFeature::ID => Some((
                        FeatureInvocation {
                            feature_id: BoundedDecodeFeature::ID.into(),
                            parameters: FeatureParameters::BoundedDecode {
                                tile_edge: 512,
                                overlap: 64,
                            },
                        },
                        "tile=512/64".into(),
                    )),
                    BoundedAttentionFeature::ID => Some((
                        FeatureInvocation {
                            feature_id: BoundedAttentionFeature::ID.into(),
                            parameters: FeatureParameters::BoundedAttention {
                                max_score_elements: 2048,
                                chunk_axis: crate::attention::AttnChunkAxis::QueryRows,
                            },
                        },
                        "max_score_elements=2048".into(),
                    )),
                    HeadChunkedAttentionFeature::ID => Some((
                        FeatureInvocation {
                            feature_id: HeadChunkedAttentionFeature::ID.into(),
                            parameters: FeatureParameters::HeadChunkedAttention {
                                head_chunk_size: 8,
                            },
                        },
                        "head_chunk_size=8".into(),
                    )),
                    BlockResidencyFeature::ID => Some((
                        FeatureInvocation {
                            feature_id: BlockResidencyFeature::ID.into(),
                            parameters: FeatureParameters::BlockResidency { window_size: 4 },
                        },
                        "window_size=4".into(),
                    )),
                    _ => None,
                }
            };

        // Compute baseline peak first.
        let baseline_plan = registry
            .compose_with_limits(&route, base.clone(), &user_invocations, &limits)
            .unwrap();
        let baseline_peak = price_composed_chained_plan(&baseline_plan, &profile)
            .unwrap()
            .priced_domain_peak
            .request_peak_bytes;

        // 1. Exact fit at baseline_peak -> Resident (no equivalent rung needed); Recipe specs skipped!
        let exact_fit_budget = MemoryBudget {
            total_bytes: baseline_peak,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        let receipt_exact = admit_composed_chained_plan(
            &registry,
            &route,
            &base,
            &user_invocations,
            &profile,
            exact_fit_budget,
            None,
            &limits,
            equiv_builder,
        )
        .unwrap();
        assert!(receipt_exact.decision.selected.is_none());
        assert_eq!(
            receipt_exact.decision.bridged_strategy,
            MemoryStrategy::Resident
        );
        assert!(receipt_exact
            .decision
            .skipped_non_equivalent_features
            .contains(&ChainedDenoisePassesFeature::ID));
        assert!(receipt_exact
            .decision
            .skipped_non_equivalent_features
            .contains(&LowResStartFeature::ID));
        assert!(receipt_exact
            .decision
            .skipped_non_equivalent_features
            .contains(&HiresFixFeature::ID));

        // 2. Budget = baseline_peak - 1 byte -> automatically selects least-cost equivalent rung
        //    (head_chunked_attention or bounded_attention in R3), recomposes, revalidates, and re-prices!
        let tight_budget = MemoryBudget {
            total_bytes: baseline_peak - 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        let receipt_rung = admit_composed_chained_plan(
            &registry,
            &route,
            &base,
            &user_invocations,
            &profile,
            tight_budget,
            None,
            &limits,
            equiv_builder,
        )
        .unwrap();
        let chosen = receipt_rung
            .decision
            .selected
            .as_ref()
            .expect("must select an equivalent rung when baseline exceeds budget by 1 byte");
        assert!(
            chosen.feature_id == HeadChunkedAttentionFeature::ID
                || chosen.feature_id == BoundedAttentionFeature::ID
        );
        assert!(receipt_rung.pricing.priced_domain_peak.request_peak_bytes < baseline_peak);
        assert!(receipt_rung
            .resolved_plan
            .resolved_feature_order
            .iter()
            .any(|id| id == chosen.feature_id));

        // 3. Budget below lowest equivalent rung (block_residency peak - 1) -> refuses fail-closed!
        let r4_plan = registry
            .compose_with_limits(
                &route,
                base.clone(),
                &[
                    user_invocations[0].clone(),
                    FeatureInvocation {
                        feature_id: BlockResidencyFeature::ID.into(),
                        parameters: FeatureParameters::BlockResidency { window_size: 4 },
                    },
                ],
                &limits,
            )
            .unwrap();
        let lowest_r4_peak = price_composed_chained_plan(&r4_plan, &profile)
            .unwrap()
            .priced_domain_peak
            .request_peak_bytes;

        // Exact fit at lowest_r4_peak admits block_residency:
        let r4_exact_receipt = admit_composed_chained_plan(
            &registry,
            &route,
            &base,
            &user_invocations,
            &profile,
            MemoryBudget {
                total_bytes: lowest_r4_peak,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            None,
            &limits,
            equiv_builder,
        )
        .unwrap();
        assert_eq!(
            r4_exact_receipt
                .decision
                .selected
                .as_ref()
                .unwrap()
                .feature_id,
            BlockResidencyFeature::ID
        );

        // One byte under lowest_r4_peak refuses fail-closed without ever selecting a Recipe:
        let refused = admit_composed_chained_plan(
            &registry,
            &route,
            &base,
            &user_invocations,
            &profile,
            MemoryBudget {
                total_bytes: lowest_r4_peak - 1,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            None,
            &limits,
            equiv_builder,
        );
        assert!(refused.is_err());
    }

    #[test]
    fn sw7047_modality_mismatch_both_directions_and_temporal_resample_and_duplicate_rung_fixes() {
        let registry = FeatureRegistry::standard();
        let img_route = image_route();
        let img_profile = image_profile();
        let aud_route = audio_route();
        let aud_profile = ChainedPlanPricingProfile::audio(
            MemoryBudgetDomain::DeviceVram,
            1,
            128,
            1500,
            30_000,
            256 * 1024 * 1024,
            1024 * 1024 * 1024,
            128 * 1024 * 1024,
            256 * 1024 * 1024,
            96 * 1024 * 1024,
        );
        let img_plan = base_image_plan(&img_route, 1024, 1024);
        let aud_plan = ComposedRenderPlan {
            route_id: aud_route.route_id.clone(),
            backend: aud_route.backend.clone(),
            sample_count: 1,
            request_has_phases: false,
            pass0_has_conditioning: false,
            resolved_feature_order: Vec::new(),
            passes: vec![ComposedPassPlan::single_phase_audio(
                0,
                128,
                "flow-match-euler",
                4.0,
                vec![1.0, 0.5, 0.0],
                [
                    crate::RenderStage::Schedule,
                    crate::RenderStage::PromptPrep,
                    crate::RenderStage::Encode,
                    crate::RenderStage::Init,
                    crate::RenderStage::Enter,
                    crate::RenderStage::Denoise,
                    crate::RenderStage::Exit,
                    crate::RenderStage::PostLatent,
                    crate::RenderStage::Decode,
                    crate::RenderStage::Output,
                ],
            )
            .unwrap()],
        };

        // Finding 2: BOTH mismatch directions fail closed with Error::Unsupported.
        let img_with_aud = price_composed_chained_plan(&img_plan, &aud_profile).unwrap_err();
        assert!(matches!(img_with_aud, Error::Unsupported(_)));
        assert!(
            img_with_aud
                .to_string()
                .contains("image ComposedRenderPlan"),
            "{img_with_aud}"
        );

        let aud_with_img = price_composed_chained_plan(&aud_plan, &img_profile).unwrap_err();
        assert!(matches!(aud_with_img, Error::Unsupported(_)));
        assert!(
            aud_with_img
                .to_string()
                .contains("audio ComposedRenderPlan"),
            "{aud_with_img}"
        );

        // Finding 9a: LatentResample temporal_factor applies ONLY to destination buffers
        // (next_fp32 * 4 * temp and resample_dest_latent = next_fp32 * temp), NOT prev_fp32 * 2.
        let limits = WholeJobWorkLimits::v1();
        let temporal_plan = registry
            .compose_with_limits(
                &img_route,
                img_plan.clone(),
                &[FeatureInvocation {
                    feature_id: ChainedDenoisePassesFeature::ID.into(),
                    parameters: FeatureParameters::ChainedDenoisePasses {
                        spec: ChainedDenoisePassesSpec::new(vec![
                            ChainedDenoisePassEntry::new(4, 1.0),
                            ChainedDenoisePassEntry {
                                steps: Some(4),
                                denoise: Some(0.5),
                                transition: Some(ChainedDenoiseTransitionMode::LatentResample {
                                    spatial_factor: (1, 1),
                                    temporal_factor: 3,
                                }),
                                estimate_source: Some(EstimateSource::PreviousEvaluation),
                                ..Default::default()
                            },
                        ]),
                        pass_schedules: Vec::new(),
                    },
                }],
                &limits,
            )
            .unwrap();
        let priced_temp = price_composed_chained_plan(&temporal_plan, &img_profile).unwrap();
        let tr = &priced_temp.request_live_set_plan.transitions[0];
        let prev_fp32 = img_profile.latent_bytes(1024, 1024, 4).unwrap();
        let dest_fp32 = prev_fp32 * 3;
        let ws = tr
            .transition_workspaces
            .iter()
            .find(|a| a.id == "latent_resample_workspace")
            .unwrap();
        assert_eq!(ws.bytes, prev_fp32 * 2 + dest_fp32 * 4);
        let src_handoff = tr
            .live_handoff_buffers
            .iter()
            .find(|a| a.id == "resample_source_latent")
            .unwrap();
        let dst_handoff = tr
            .live_handoff_buffers
            .iter()
            .find(|a| a.id == "resample_dest_latent")
            .unwrap();
        assert_eq!(src_handoff.bytes, prev_fp32);
        assert_eq!(dst_handoff.bytes, dest_fp32);

        // Finding 9b: admit_composed_chained_plan replaces/skips already-present equivalent
        // feature IDs instead of appending duplicates.
        let user_with_bounded_decode = vec![
            FeatureInvocation {
                feature_id: ChainedDenoisePassesFeature::ID.into(),
                parameters: FeatureParameters::ChainedDenoisePasses {
                    spec: ChainedDenoisePassesSpec::new(vec![
                        ChainedDenoisePassEntry::new(4, 1.0),
                        ChainedDenoisePassEntry::new(4, 0.5),
                    ]),
                    pass_schedules: Vec::new(),
                },
            },
            FeatureInvocation {
                feature_id: BoundedDecodeFeature::ID.into(),
                parameters: FeatureParameters::BoundedDecode {
                    tile_edge: 512,
                    overlap: 64,
                },
            },
        ];
        let baseline_plan = registry
            .compose_with_limits(
                &img_route,
                img_plan.clone(),
                &user_with_bounded_decode,
                &limits,
            )
            .unwrap();
        let baseline_peak = price_composed_chained_plan(&baseline_plan, &img_profile)
            .unwrap()
            .priced_domain_peak
            .request_peak_bytes;
        let receipt = admit_composed_chained_plan(
            &registry,
            &img_route,
            &img_plan,
            &user_with_bounded_decode,
            &img_profile,
            MemoryBudget {
                total_bytes: baseline_peak - 1,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            None,
            &limits,
            |discovered| match discovered.feature_id {
                // Same feature ID already in user_invocations with identical params -> skipped cleanly!
                BoundedDecodeFeature::ID => Some((
                    FeatureInvocation {
                        feature_id: BoundedDecodeFeature::ID.into(),
                        parameters: FeatureParameters::BoundedDecode {
                            tile_edge: 512,
                            overlap: 64,
                        },
                    },
                    "tile=512/64".into(),
                )),
                // Next rung reduces peak without colliding with user's bounded_decode!
                BoundedAttentionFeature::ID => Some((
                    FeatureInvocation {
                        feature_id: BoundedAttentionFeature::ID.into(),
                        parameters: FeatureParameters::BoundedAttention {
                            max_score_elements: 2048,
                            chunk_axis: crate::attention::AttnChunkAxis::QueryRows,
                        },
                    },
                    "attn=2048".into(),
                )),
                _ => None,
            },
        )
        .unwrap();
        assert_eq!(
            receipt.decision.selected.as_ref().map(|s| s.feature_id),
            Some(BoundedAttentionFeature::ID)
        );

        // Finding 1C: RenderPlan::price_live_set / admit_live_set automatically invoke whole-chain
        // pricing when chained_denoise_passes is set on the request/plan.
        let desc = crate::ModelDescriptor {
            id: "flux1_dev_chained_pricing_fixture",
            family: "flux",
            backend: "mlx",
            modality: Modality::Image,
            capabilities: crate::Capabilities::default(),
            encoder_contract: None,
            denoiser_output_latent_space: None,
            control_kinds: None,
            required_components: &[],
        };
        let chained_req = crate::GenerationRequest {
            width: 1024,
            height: 1024,
            count: 1,
            steps: Some(4),
            seed: Some(7),
            features: crate::FeatureParams {
                chained_denoise_passes: Some(ChainedDenoisePassesSpec::new(vec![
                    ChainedDenoisePassEntry::new(4, 1.0),
                    ChainedDenoisePassEntry {
                        steps: Some(4),
                        denoise: Some(0.5),
                        transition: Some(ChainedDenoiseTransitionMode::LatentResample {
                            spatial_factor: (2, 2),
                            temporal_factor: 1,
                        }),
                        estimate_source: Some(EstimateSource::PreviousEvaluation),
                        ..Default::default()
                    },
                ])),
                ..Default::default()
            },
            ..Default::default()
        };
        let render_plan = crate::RenderPlan::base_image(
            &desc,
            &chained_req,
            crate::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
                executed_steps: 4,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let whole_chain = render_plan
            .price_live_set(&img_route, &chained_req, &img_profile)
            .unwrap();
        assert_eq!(whole_chain.pass_count, 2);
        assert_eq!(whole_chain.transition_count, 1);

        let single_req = crate::GenerationRequest {
            width: 1024,
            height: 1024,
            count: 1,
            steps: Some(4),
            seed: Some(7),
            ..Default::default()
        };
        let single_render_plan = crate::RenderPlan::base_image(
            &desc,
            &single_req,
            crate::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
                executed_steps: 4,
                capture_sigma: 0.0,
            },
        )
        .unwrap();
        let single_priced = single_render_plan
            .price_live_set(&img_route, &single_req, &img_profile)
            .unwrap();
        assert_eq!(single_priced.pass_count, 1);
        assert!(
            whole_chain.priced_domain_peak.request_peak_bytes
                > single_priced.priced_domain_peak.request_peak_bytes
        );

        let admitted = render_plan
            .admit_live_set(
                &img_route,
                &chained_req,
                &img_profile,
                MemoryBudget {
                    total_bytes: whole_chain.priced_domain_peak.request_peak_bytes,
                    committed_bytes: 0,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 0,
                },
                None,
                &limits,
                |_| None,
            )
            .unwrap();
        assert_eq!(admitted.resolved_plan.passes.len(), 2);
        assert!(admitted.decision.selected.is_none());
    }
}

#[cfg(test)]
mod sw_6946_tests {
    use super::*;
    use crate::sampling::{init_time_step, sd3_sigmas};

    #[test]
    fn sw_6946_m3_non_square_strength_fixture_prices_initial_codec_for_sd3_5_and_flux2() {
        // M3 non-square strength fixture (§6.13):
        // 1200x700 source -> 1024x768 full target, scale=0.5, steps=10, strength=0.4
        // => start_step=4, M=6, K=3, phase-0 512x384 (64x48 latent, 32x24 packed on FLUX.2).
        let steps = 10;
        let strength = 0.4_f32;
        let start_step = init_time_step(steps, Some(strength));
        assert_eq!(start_step, 4);
        let executed_steps = steps - start_step;
        assert_eq!(executed_steps, 6);

        let low_res_plan = ResolvedLowResStartPlan {
            version: 1,
            k: 3,
            scale: 0.5,
            executed_steps,
            low_width: 512,
            low_height: 384,
            full_width: 1024,
            full_height: 768,
            legal_quantum: 16,
            min_dim: 256,
            estimate_source: EstimateSource::PreviousEvaluation,
        };
        let full_sigmas = sd3_sigmas(steps, 3.0);
        assert_eq!(full_sigmas.len(), 11);

        // 1. SD3.5 (16-ch unpacked at /8: [1, 16, 48, 64] phase-0 -> [1, 16, 96, 128] phase-1)
        let sd3_pricing = price_low_res_img2img_request_live_set_plan(
            MemoryBudgetDomain::UnifiedMemory,
            &low_res_plan,
            1200,
            700,
            1,
            16,
            8,
            512 * 1024 * 1024,
            160 * 1024 * 1024,
            48 * 1024 * 1024,
            4096 * 1024 * 1024,
            192 * 1024 * 1024,
            512 * 1024 * 1024,
            160 * 1024 * 1024,
            96 * 1024 * 1024,
            &full_sigmas,
            start_step,
        )
        .expect("SD3.5 M3 initial codec pricing");

        assert_eq!(sd3_pricing.raw_source_rgb8_bytes, 1200 * 700 * 3);
        assert_eq!(sd3_pricing.fitted_phase0_input_f32_bytes, 512 * 384 * 3 * 4);
        // [1, 16, 48, 64] fp32 = 196,608 B
        assert_eq!(
            sd3_pricing.retained_clean_init_latent_bytes,
            16 * 48 * 64 * 4
        );
        assert_eq!(
            sd3_pricing.transition_ceiling.full_latent_fp32_bytes,
            16 * 96 * 128 * 4
        );
        // 6-buffer ceiling = 2 * 196,608 + 4 * 786,432 = 3,538,944 B
        assert_eq!(
            sd3_pricing
                .transition_ceiling
                .total_six_buffer_ceiling_bytes,
            3_538_944
        );
        assert_eq!(sd3_pricing.start_step, 4);
        assert_eq!(sd3_pricing.executed_steps, 6);
        assert_eq!(sd3_pricing.transition_step_k, 3);
        assert_eq!(sd3_pricing.full_node_transition, 7);
        assert_eq!(sd3_pricing.init_sigma, full_sigmas[4]);
        assert_eq!(sd3_pricing.transition_sigma, full_sigmas[7]);

        let init_codec_op = sd3_pricing
            .request_live_set_plan
            .operations
            .iter()
            .find(|op| op.operation_id == "initial_codec_encode")
            .expect("initial_codec_encode operation present");
        assert_eq!(init_codec_op.phase, MemoryPhase::Conditioning);
        assert_eq!(
            init_codec_op
                .operation_peak_bytes(MemoryBudgetDomain::UnifiedMemory)
                .unwrap(),
            (160 * 1024 * 1024)
                + (1200 * 700 * 3)
                + (512 * 384 * 3 * 4)
                + (48 * 1024 * 1024)
                + 65_536
                + 196_608
        );

        // 2. FLUX.2 (32-ch /8 -> 128-ch /16 packed: 64x48 latent -> 32x24 packed = 768 tokens)
        let flux2_pricing = price_low_res_img2img_request_live_set_plan(
            MemoryBudgetDomain::UnifiedMemory,
            &low_res_plan,
            1200,
            700,
            1,
            32,
            8,
            1024 * 1024 * 1024,
            168 * 1024 * 1024,
            64 * 1024 * 1024,
            6144 * 1024 * 1024,
            256 * 1024 * 1024,
            768 * 1024 * 1024,
            168 * 1024 * 1024,
            128 * 1024 * 1024,
            &full_sigmas,
            start_step,
        )
        .expect("FLUX.2 M3 initial codec pricing");

        // [1, 32, 48, 64] == [1, 768, 128] fp32 = 393,216 B
        assert_eq!(
            flux2_pricing.retained_clean_init_latent_bytes,
            32 * 48 * 64 * 4
        );
        assert_eq!(
            flux2_pricing.retained_clean_init_latent_bytes,
            (32 * 24) * 128 * 4
        );
        // 6-buffer ceiling = 2 * 393,216 + 4 * 1,572,864 = 7,077,888 B
        assert_eq!(
            flux2_pricing
                .transition_ceiling
                .total_six_buffer_ceiling_bytes,
            7_077_888
        );
        assert!(flux2_pricing.priced_domain_peak.request_peak_bytes > 0);
    }
}

#[cfg(test)]
mod r2_admission_tests {
    use super::*;
    use crate::{
        MemoryBackend, MemoryBackendRealization, MemoryDecodeArtifactIdentity,
        MemoryDecodeGeometryPolicy, MemoryDecodeQualityDisposition, MemoryDecodeQualityFixture,
        MemoryMode, MemoryNumericTier, Precision, Quant, MEMORY_DECODE_QUALITY_ABI,
    };

    fn test_contract() -> MemoryProviderContract {
        MemoryProviderContract::compatibility_default(
            "test-r2-provider",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        )
    }

    fn test_budget() -> MemoryBudget {
        MemoryBudget {
            total_bytes: 16_000_000_000,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        }
    }

    fn refused_policy(contract: &MemoryProviderContract) -> MemoryDecodeGeometryPolicy {
        MemoryDecodeGeometryPolicy {
            quality_abi: MEMORY_DECODE_QUALITY_ABI,
            family: "test-family".to_owned(),
            resolved_route: contract.provider_id.clone(),
            backend: MemoryBackend::Mlx,
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: Some(Quant::Q4),
                component_precision_floors: &[],
            },
            load_shape: contract.load_shape,
            artifact: MemoryDecodeArtifactIdentity {
                repository: "SceneWorks/test-model".to_owned(),
                revision: "a".repeat(40),
                variant: "q4".to_owned(),
                fingerprint: format!("SceneWorks/test-model@{}:q4", "a".repeat(40)),
            },
            implementation_fingerprint: "0".repeat(64),
            mode: MemoryMode::TextToImage,
            overlay: None,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            use_pid: false,
            tile_edge: 512,
            overlap: 64,
            metric: "max_abs_rgb_u8".to_owned(),
            maximum_error: 48,
            fixtures: [7_u64, 99]
                .into_iter()
                .map(|seed| MemoryDecodeQualityFixture {
                    seed,
                    production_latent_provenance: format!("test-model@rev seed={seed}"),
                    production_latent_sha256: "a".repeat(64),
                    dense_output_sha256: "b".repeat(64),
                    tiled_output_sha256: "c".repeat(64),
                    observed_error: 99,
                })
                .collect(),
            production_evidence_sha256: String::new(),
            disposition: MemoryDecodeQualityDisposition::Refused {
                reason: "withheld seam error".to_owned(),
            },
        }
        .seal()
    }

    #[test]
    fn r2_qualification_refuses_absent_non_implemented_withheld_and_empty_domain_contracts() {
        let law = &crate::latent_codec::KL2D_SDXL_TILING_LAW;
        let budget = test_budget();
        let candidate = EquivalentR2Candidate::equivalent("tile_512_64", 512, 64, 8_000_000_000);
        let candidates = [
            EquivalentR2Candidate::equivalent("tile_512_64", 512, 64, 8_000_000_000),
            EquivalentR2Candidate::equivalent("tile_256_64", 256, 64, 6_000_000_000),
        ];

        // 1. Absent BoundedDecode capability fails closed.
        let mut absent = test_contract();
        absent
            .strategies
            .retain(|cap| cap.strategy != MemoryStrategy::BoundedDecode);
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&absent), None, &candidate),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));
        assert!(matches!(
            select_equivalent_r2_admission(budget, law, Some(&absent), None, &candidates),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));

        // 2. Missing support (both empty domain and non-empty domain) fails closed.
        let missing_empty = test_contract();
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&missing_empty), None, &candidate),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));
        assert!(matches!(
            select_equivalent_r2_admission(budget, law, Some(&missing_empty), None, &candidates),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));
        let mut missing_with_domain = test_contract();
        let cap = missing_with_domain
            .strategies
            .iter_mut()
            .find(|cap| cap.strategy == MemoryStrategy::BoundedDecode)
            .unwrap();
        cap.parameters.decode_tile_edges = vec![512];
        cap.parameters.decode_overlaps = vec![64];
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&missing_with_domain), None, &candidate),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));

        // 3. Withheld BoundedDecode (refused-only policies -> Missing + empty, or authoritative
        //    with empty policies even when Implemented) fails closed.
        let mut withheld = test_contract();
        let policy = refused_policy(&withheld);
        let adopted = withheld
            .adopt_decode_geometry_policies("test-family", vec![policy.clone()])
            .unwrap();
        assert!(!adopted);
        let query = MemoryDecodePolicyQuery {
            tier: policy.tier,
            load_shape: policy.load_shape,
            mode_key: policy.mode.as_key(),
            overlay: None,
            geometry: policy.geometry,
            use_pid: false,
        };
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&withheld), Some(query), &candidate),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));
        assert!(matches!(
            select_equivalent_r2_admission(budget, law, Some(&withheld), Some(query), &candidates),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));

        let mut authoritative_empty = test_contract();
        authoritative_empty.decode_geometry_policy_authoritative = true;
        let cap = authoritative_empty
            .strategies
            .iter_mut()
            .find(|cap| cap.strategy == MemoryStrategy::BoundedDecode)
            .unwrap();
        cap.support = MemoryStrategySupport::Implemented;
        cap.parameters.decode_tile_edges = vec![512];
        cap.parameters.decode_overlaps = vec![64];
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&authoritative_empty), Some(query), &candidate),
            Err(R2AdmissionRefusal::GeometryPolicyRefused { .. })
        ));
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&authoritative_empty), None, &candidate),
            Err(R2AdmissionRefusal::GeometryPolicyRefused { .. })
        ));

        // 4. StructurallyNotApplicable fails closed.
        let mut inapplicable = test_contract();
        inapplicable
            .strategies
            .iter_mut()
            .find(|cap| cap.strategy == MemoryStrategy::BoundedDecode)
            .unwrap()
            .support = MemoryStrategySupport::StructurallyNotApplicable {
            reason: "single-pass only".to_owned(),
        };
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&inapplicable), None, &candidate),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));
        assert!(matches!(
            select_equivalent_r2_admission(budget, law, Some(&inapplicable), None, &candidates),
            Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
        ));

        // 5. Implemented with empty published edges or overlaps and no policies fails closed.
        for (edges, overlaps) in [(vec![], vec![64]), (vec![512], vec![]), (vec![], vec![])] {
            let mut empty_domain = test_contract();
            let cap = empty_domain
                .strategies
                .iter_mut()
                .find(|cap| cap.strategy == MemoryStrategy::BoundedDecode)
                .unwrap();
            cap.support = MemoryStrategySupport::Implemented;
            cap.parameters.decode_tile_edges = edges;
            cap.parameters.decode_overlaps = overlaps;
            assert!(matches!(
                qualify_r2_tile_candidate(law, Some(&empty_domain), None, &candidate),
                Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
            ));
            assert!(matches!(
                select_equivalent_r2_admission(budget, law, Some(&empty_domain), None, &candidates),
                Err(R2AdmissionRefusal::BoundedDecodeNotImplemented { .. })
            ));
        }

        // 6. Control: Implemented with published non-empty domain admits in-domain and refuses out-of-domain.
        let mut valid = test_contract();
        let cap = valid
            .strategies
            .iter_mut()
            .find(|cap| cap.strategy == MemoryStrategy::BoundedDecode)
            .unwrap();
        cap.support = MemoryStrategySupport::Implemented;
        cap.parameters.decode_tile_edges = vec![512];
        cap.parameters.decode_overlaps = vec![64];
        assert!(qualify_r2_tile_candidate(law, Some(&valid), None, &candidate).is_ok());
        assert_eq!(
            select_equivalent_r2_admission(budget, law, Some(&valid), None, &candidates)
                .unwrap()
                .id,
            "tile_512_64"
        );
        let out_of_domain =
            EquivalentR2Candidate::equivalent("tile_256_64", 256, 64, 6_000_000_000);
        assert!(matches!(
            qualify_r2_tile_candidate(law, Some(&valid), None, &out_of_domain),
            Err(R2AdmissionRefusal::TilingLawViolation { .. })
        ));
    }
}

#[cfg(test)]
mod sw_7014_tests {
    use super::*;
    use crate::{
        CancelFlag, CfgBatching, EstimateSource, FfnChunk, FnExecutionGuard, GenerationMemory,
        GenerationRequest, GraphEvalCadence, LoadSpec, MemoryBackendRealization, MemoryBudget,
        MemoryCalibrationIdentity, MemoryGeometry, MemoryMode, MemoryNumericTier,
        MemoryOptimizationAuthority, MemoryParameterRanges, MemoryPhase, MemoryPhaseFacts,
        MemoryProviderContract, MemoryRunContext, MemoryRunHandle, MemoryRunOutcome,
        MemorySelection, MemoryStrategy, MemoryStrategyParameters, MemoryStrategySupport,
        Precision, PrefixKvCacheMode, PreparedMemoryExecution, Quant, RenderPlan,
        ResolvedLowResStartPlan, StagedWeightSchedule, WeightsSource,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn sw_7014_prepared_execution_preserves_domains_retries_cleanup_and_traces_low_res_identities()
    {
        let mut contract = MemoryProviderContract::compatibility_default(
            "sw-7014-test",
            MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        for strategy in [
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            let cap = contract
                .strategies
                .iter_mut()
                .find(|c| c.strategy == strategy)
                .unwrap();
            cap.support = MemoryStrategySupport::Implemented;
        }
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters = MemoryParameterRanges {
            decode_tile_edges: vec![512],
            decode_overlaps: vec![64],
            ..Default::default()
        };
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedAttention)
            .unwrap()
            .parameters = MemoryParameterRanges {
            attention_chunk_sizes: vec![2048],
            ..Default::default()
        };
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .parameters = MemoryParameterRanges {
            transformer_window_sizes: vec![4],
            transformer_window_components: vec![crate::TransformerComponent::Both],
            ..Default::default()
        };
        contract.architecture_facts.transformer_blocks = Some(8);
        contract.phase_facts = Some(MemoryPhaseFacts::staged(StagedWeightSchedule::ThreeStage));
        contract.load_shape = crate::LoadShape::DeferredMaterialization;

        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        contract.calibration = Some(MemoryCalibrationIdentity {
            abi: crate::MEMORY_CALIBRATION_ABI,
            fingerprint: "sw-7014-test".to_owned(),
            load_shape: contract.load_shape,
        });

        let low_res = ResolvedLowResStartPlan {
            version: 1,
            k: 2,
            scale: 0.5,
            executed_steps: 4,
            low_width: 512,
            low_height: 512,
            full_width: 1024,
            full_height: 1024,
            legal_quantum: 16,
            min_dim: 256,
            estimate_source: EstimateSource::EndpointEvaluation,
        };
        let context = MemoryRunContext {
            selection: MemorySelection {
                strategy: MemoryStrategy::BoundedTransformerResidency,
                tier,
                parameters: MemoryStrategyParameters {
                    stage_residency: Some(true),
                    decode_tile_edge: Some(512),
                    decode_overlap: Some(64),
                    attention_chunk_size: Some(2048),
                    transformer_window_size: Some(4),
                    transformer_window_component: Some(crate::TransformerComponent::Both),
                },
            },
            optimization_authority: MemoryOptimizationAuthority::Calibrated,
            calibration_abi: crate::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: "sw-7014-test".to_owned(),
            load_shape: contract.load_shape,
            mode: MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: true,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            reference_resources: None,
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 16 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 8 * 1024 * 1024 * 1024,
            cache_state: crate::MemoryCacheState::Cold,
            evidence_revision: "rev-1".to_owned(),
            low_res_start: None,
        }
        .with_low_res_start_plan(low_res);

        let execution = PreparedMemoryExecution::from_contract(&contract, &context).unwrap();
        let finish_outcomes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let finish_outcomes_hook = Arc::clone(&finish_outcomes);
        let finish_calls = Arc::new(AtomicUsize::new(0));
        let finish_calls_hook = Arc::clone(&finish_calls);
        let guard = FnExecutionGuard::new("sw-7014-test", move |outcome| {
            finish_outcomes_hook.lock().unwrap().push(outcome);
            let call = finish_calls_hook.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                Err(Error::Msg("transient finish fault".into()))
            } else {
                Ok(())
            }
        });
        let mut handle = MemoryRunHandle::new(execution.clone(), guard);

        let mut req = GenerationRequest {
            width: 1024,
            height: 1024,
            steps: Some(4),
            memory: Some(GenerationMemory {
                graph_eval_cadence: Some(GraphEvalCadence::new(2).unwrap()),
                ffn_chunk: Some(FfnChunk::new(4).unwrap()),
                cfg_batching: Some(CfgBatching::Sequential),
                prefix_kv_cache: Some(PrefixKvCacheMode::Cached),
                calibration_error_phase: Some(MemoryPhase::Denoise),
                calibration_fault_harness_authorized: true,
                ..Default::default()
            }),
            features: crate::FeatureParams {
                low_res_start: Some(crate::LowResStartSpec {
                    version: 1,
                    k: 2,
                    scale: Some(0.5),
                    estimate_source: EstimateSource::EndpointEvaluation,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        handle.apply_to_request(&mut req).unwrap();
        handle.validate_admitted_request(&req).unwrap();

        let descriptor = crate::ModelDescriptor {
            encoder_contract: None,
            denoiser_output_latent_space: Some(&crate::FLUX1_LATENT_SPACE),
            id: "sw-7014-test",
            family: "flux",
            backend: "mlx",
            modality: crate::Modality::Image,
            capabilities: crate::Capabilities {
                samplers: vec!["euler"],
                schedulers: vec!["linear"],
                max_count: 1,
                min_size: 256,
                max_size: 2048,
                ..Default::default()
            },
            required_components: &[],
            control_kinds: None,
        };
        let plan = RenderPlan::base_image(
            &descriptor,
            &req,
            crate::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 0.0,
                sigmas: vec![1.0, 0.75, 0.5, 0.25, 0.0],
                executed_steps: 4,
                capture_sigma: 0.0,
            },
        )
        .unwrap()
        .bind_load(&LoadSpec::new(WeightsSource::Dir(
            std::path::PathBuf::from("unused"),
        )));

        let mut observer = execution.observer();
        let events = trace_planned_low_res_phase_lifecycle(
            &plan,
            &CancelFlag::new(),
            &mut observer,
            Some(2048),
            Some((0, 4)),
            Some((512, 64)),
        )
        .unwrap();
        assert_eq!(
            observer
                .recorded_render_phases()
                .iter()
                .map(|(phase, id)| (*phase, id.phase, id.geometry.width, id.geometry.height))
                .collect::<Vec<_>>(),
            vec![
                (MemoryPhase::Conditioning, 0, 1024, 1024),
                (MemoryPhase::Denoise, 0, 512, 512),
                (MemoryPhase::Denoise, 1, 1024, 1024),
                (MemoryPhase::Decode, 0, 1024, 1024),
            ]
        );
        assert!(events.iter().any(|e| matches!(
            e,
            RecordedPhaseLifecycleEvent::ConfigureAttention {
                chunk_size: 2048,
                active_phase: Some((MemoryPhase::Denoise, 0, g))
            } if g.width == 512 && g.height == 512
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            RecordedPhaseLifecycleEvent::ConfigureAttention {
                chunk_size: 2048,
                active_phase: Some((MemoryPhase::Denoise, 1, g))
            } if g.width == 1024 && g.height == 1024
        )));

        // First finish errors, drop retries once, and post-finish apply fails closed.
        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());
        assert!(handle.apply_to_request(&mut req).is_err());
        drop(handle);
        assert_eq!(finish_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            *finish_outcomes.lock().unwrap(),
            vec![MemoryRunOutcome::Complete, MemoryRunOutcome::Complete]
        );
    }
}
