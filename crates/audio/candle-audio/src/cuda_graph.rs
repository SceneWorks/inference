//! Shared E11 `equiv-speed-droppable` CUDA-graph AR decode policy, workspace pricing, and
//! eligibility planner for Candle audio providers (`OPT-19`, `SW-7446`).
//!
//! Under `REQUIREMENTS.md` E11, CUDA-graph capture/replay is a **droppable speed rung**:
//! - Engaged in the resident anchor when running on CUDA, the process switch allows CUDA graphs,
//!   the model has no capture blocker, and the available device VRAM headroom covers the estimated
//!   graph workspace (~50–150 MB across YuE2-3B and YuE Stage 1 / Stage 2).
//! - Skipped cleanly with **zero workspace bytes** in optimized composition (`HostStreamed` /
//!   `DeferredMaterialization`), under tight VRAM budgets, on explicit opt-out, or off-CUDA
//!   (CPU / Metal).
//!
//! Low-level stream capture, node census, instantiation, bit-exact self-checks, replay, and pool
//! trimming live exclusively in `candle-llm`'s shared `GraphRunner` (`candle_llm::decode::graph`);
//! this module owns only the backend-neutral policy, workspace estimator, and eligibility gate so
//! `candle-audio-yue` and `candle-audio-yue2` enforce one consistent E11 contract.

use serde_json::{json, Value};

/// Key-chunk size of `candle_quant_kernels::decode_attention` (`DECODE_ATTN_CHUNK`).
pub const DECODE_ATTN_CHUNK: u64 = 64;

/// Vendored candle CUDA layout parameter-cache charge per captured step shape (1 MiB, matching
/// `candle_llm::decode::PARAM_CACHE_ADMISSION_BYTES`).
pub const PARAM_CACHE_BYTES_PER_SHAPE: u64 = 1 << 20;

/// Conservative per-layer CUDA driver graph-pool reservation allowance (2 MiB / layer / shape).
/// Covers driver graph nodes, cuBLAS workspace handles, and stream-ordered pool fragmentation
/// across 16–32 layer audio decoders (~50–150 MB total workspace envelope per OPT-19).
pub const GRAPH_POOL_BYTES_PER_LAYER: u64 = 2 * (1 << 20);

/// Per-shape fixed overhead for staged device positions (`DevicePositions`, `DeviceRope`, CFG
/// position pair).
pub const STAGING_METADATA_BYTES_PER_SHAPE: u64 = 512;

/// Conservative driver/stream VRAM margin reserved out of live CUDA free memory before spending
/// headroom on the droppable CUDA-graph workspace (256 MiB).
pub const CUDA_GRAPH_FREE_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

/// Resolve the effective available VRAM headroom for [`plan_cuda_graph_decode`]:
/// - an explicit caller budget (`Some(_)`) wins verbatim;
/// - otherwise, subtract [`CUDA_GRAPH_FREE_RESERVE_BYTES`] and any unallocated `pending_kv_bytes`
///   from `live_free_bytes` before taking the tighter bound with `override_bytes`.
pub fn resolve_cuda_graph_budget(
    explicit: Option<u64>,
    override_bytes: Option<u64>,
    live_free_bytes: Option<u64>,
    pending_kv_bytes: u64,
) -> Option<u64> {
    if explicit.is_some() {
        return explicit;
    }
    let post_kv_free = live_free_bytes.map(|free| {
        free.saturating_sub(CUDA_GRAPH_FREE_RESERVE_BYTES)
            .saturating_sub(pending_kv_bytes)
    });
    match (override_bytes, post_kv_free) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Caller-facing CUDA-graph AR decode policy (E11 `equiv-speed-droppable`).
///
/// Never affects generated tokens or audio (output-equivalent), so it is excluded from stage and
/// run resume identities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CudaGraphPolicy {
    /// Engage on CUDA in resident mode when the process switch allows CUDA graphs and available
    /// VRAM headroom covers the estimated graph workspace; skip cleanly with zero workspace bytes
    /// otherwise.
    #[default]
    Auto,
    /// Explicit opt-out: always skip CUDA graphs with zero workspace bytes.
    Disabled,
}

impl CudaGraphPolicy {
    /// Stable lower-case label for telemetry and `effective_config` records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Disabled => "disabled",
        }
    }

    /// `true` when the policy allows engaging CUDA graphs if eligible.
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// `true` when CUDA graphs are explicitly disabled.
    pub const fn is_disabled(self) -> bool {
        matches!(self, Self::Disabled)
    }

    /// Structured JSON representation recorded in `effective_config` (stripped from identities).
    pub fn to_json(self) -> Value {
        json!(self.as_str())
    }
}

/// Model & step geometry used to price CUDA-graph capture/replay workspace bytes before any graph
/// or staging buffer is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaGraphGeometry {
    /// Number of transformer decoder layers executed in the captured step.
    pub num_layers: usize,
    /// Residual stream width.
    pub hidden_size: u64,
    /// SwiGLU / MLP inner width.
    pub intermediate_size: u64,
    /// Query attention head count.
    pub query_heads: u64,
    /// Per-head width (`head_dim`).
    pub head_dim: u64,
    /// Full vocabulary width produced by `lm_head`.
    pub vocab_size: u64,
    /// Width of the staged logits output (`vocab_size` for YuE2 / YuE Stage 1; `SLICE_LEN` for YuE
    /// Stage 2).
    pub staged_vocab_size: u64,
    /// Compute element size in bytes (`2` for BF16, `4` for F32).
    pub element_bytes: u64,
    /// Preallocated KV cache position capacity.
    pub capacity: u64,
    /// Token-rows processed per captured step (`1` for B=1, `2` for B=2 CFG, `batch * max_len` for
    /// Stage 2).
    pub batch_rows_per_shape: u64,
    /// Distinct step shapes captured (`1` for single-token AR decode; `2` for Stage 2's 1-token
    /// and 2-token frame-boundary steps).
    pub captured_shapes: u64,
}

/// Breakdown of estimated CUDA-graph workspace bytes for one AR decode session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaGraphWorkspaceEstimate {
    /// Preallocated input/output staging tensors plus `DevicePositions` / `DeviceRope` metadata.
    pub staging_bytes: u64,
    /// Per-step temporary activations, attention scores, and `decode_attention` partial-softmax
    /// workspace held in the graph memory pool across all captured shapes.
    pub step_workspace_bytes: u64,
    /// Conservative driver graph-pool reservation covering graph nodes and allocator granularity.
    pub graph_pool_bytes: u64,
    /// Process-resident vendored candle layout parameter-cache allowance per captured shape.
    pub param_cache_bytes: u64,
    /// Total estimated VRAM overhead (`staging + step_workspace + graph_pool + param_cache`).
    pub total_bytes: u64,
}

/// Price the VRAM workspace a CUDA-graph AR decode session requires for `geometry`, on the same
/// basis as `candle_llm::decode::graph_workspace_admission_bytes` plus the driver graph-pool
/// reservation. Returns `None` on overflow or empty geometry (callers fail closed by skipping).
pub fn estimate_workspace(geometry: &CudaGraphGeometry) -> Option<CudaGraphWorkspaceEstimate> {
    if geometry.num_layers == 0
        || geometry.batch_rows_per_shape == 0
        || geometry.captured_shapes == 0
        || geometry.element_bytes == 0
    {
        return None;
    }
    let e = geometry.element_bytes;
    let chunks = geometry.capacity.div_ceil(DECODE_ATTN_CHUNK);
    let decode_attention_per_row = geometry
        .query_heads
        .checked_mul(chunks)?
        .checked_mul(geometry.head_dim.checked_add(2)?)?
        .checked_mul(4)?;
    let proj_and_mlp = geometry
        .intermediate_size
        .checked_mul(3)?
        .checked_add(geometry.hidden_size.checked_mul(8)?)?
        .checked_add(geometry.vocab_size)?
        .checked_mul(e)?;
    let attn_scores = geometry
        .query_heads
        .checked_mul(geometry.capacity)?
        .checked_mul(e)?
        .checked_mul(3)?;
    let step_per_row = proj_and_mlp
        .checked_add(attn_scores)?
        .checked_add(decode_attention_per_row)?;

    let staging_per_row = 4u64.checked_add(geometry.staged_vocab_size.checked_mul(e)?)?;
    let total_rows = geometry
        .batch_rows_per_shape
        .checked_mul(geometry.captured_shapes)?;

    let staging_bytes = staging_per_row
        .checked_mul(total_rows)?
        .checked_add(STAGING_METADATA_BYTES_PER_SHAPE.checked_mul(geometry.captured_shapes)?)?;
    let step_workspace_bytes = step_per_row.checked_mul(total_rows)?;
    let graph_pool_bytes = (geometry.num_layers as u64)
        .checked_mul(GRAPH_POOL_BYTES_PER_LAYER)?
        .checked_mul(geometry.captured_shapes)?;
    let param_cache_bytes = geometry
        .captured_shapes
        .checked_mul(PARAM_CACHE_BYTES_PER_SHAPE)?;
    let total_bytes = staging_bytes
        .checked_add(step_workspace_bytes)?
        .checked_add(graph_pool_bytes)?
        .checked_add(param_cache_bytes)?;

    Some(CudaGraphWorkspaceEstimate {
        staging_bytes,
        step_workspace_bytes,
        graph_pool_bytes,
        param_cache_bytes,
        total_bytes,
    })
}

/// Structured reason why CUDA-graph AR decode was skipped (with zero workspace bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaGraphSkipReason {
    /// Explicit caller opt-out (`CudaGraphPolicy::Disabled`).
    ExplicitlyDisabled,
    /// Build lacks the `cuda` feature or runtime device is CPU / Metal.
    OffCuda,
    /// Optimized composition (`HostStreamed` / `DeferredMaterialization`) excludes droppable speed
    /// rungs per E11.
    OptimizedComposition,
    /// Process-level CUDA-graph switch is off (or `flash-attn` / legacy stream is pinned).
    ProcessSwitchDisabled,
    /// Available VRAM headroom is below the estimated graph workspace (or estimate overflowed).
    InsufficientBudget {
        /// Estimated workspace bytes required (`u64::MAX` on overflow).
        required_bytes: u64,
        /// Available device memory headroom bytes.
        available_bytes: u64,
    },
    /// Model-specific capture blocker (e.g. `fp8_ar_host_quant`, `ar_offloaded`, unsupported
    /// dtype/head_dim).
    ModelUnsupported(&'static str),
}

impl CudaGraphSkipReason {
    /// Stable lower-case telemetry label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ExplicitlyDisabled => "explicitly_disabled",
            Self::OffCuda => "off_cuda",
            Self::OptimizedComposition => "optimized_composition",
            Self::ProcessSwitchDisabled => "process_switch_disabled",
            Self::InsufficientBudget { .. } => "insufficient_budget",
            Self::ModelUnsupported(reason) => reason,
        }
    }
}

/// Inputs to the portable E11 droppable-rung planner ([`plan_cuda_graph_decode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaGraphPlanRequest {
    /// Caller / engine policy (`Auto` or `Disabled`).
    pub policy: CudaGraphPolicy,
    /// `true` iff compiled with `cuda` AND executing on a CUDA device.
    pub on_cuda: bool,
    /// `true` iff running in optimized composition (`HostStreamed` / `DeferredMaterialization`).
    pub optimized_composition: bool,
    /// Effective value of `candle_llm::decode::graph::cuda_graphs_default_for(on_cuda)`.
    pub process_switch_enabled: bool,
    /// Optional model-specific blocker (`None` when the model supports capture).
    pub model_blocker: Option<&'static str>,
    /// Available device memory headroom in bytes (`None` when unconstrained).
    pub available_budget_bytes: Option<u64>,
    /// Geometry of the decode session to price.
    pub geometry: CudaGraphGeometry,
}

/// Result of [`plan_cuda_graph_decode`].
///
/// Invariant enforced by construction: whenever `!engaged()`, `workspace_bytes() == 0`,
/// `estimate()` is `None`, and `skip_reason()` is `Some(_)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaGraphPlan {
    engaged: bool,
    workspace_bytes: u64,
    estimate: Option<CudaGraphWorkspaceEstimate>,
    skip_reason: Option<CudaGraphSkipReason>,
}

impl CudaGraphPlan {
    fn skip(reason: CudaGraphSkipReason) -> Self {
        Self {
            engaged: false,
            workspace_bytes: 0,
            estimate: None,
            skip_reason: Some(reason),
        }
    }

    fn engage(estimate: CudaGraphWorkspaceEstimate) -> Self {
        Self {
            engaged: true,
            workspace_bytes: estimate.total_bytes,
            estimate: Some(estimate),
            skip_reason: None,
        }
    }

    /// `true` iff CUDA-graph capture/replay should be engaged for this decode session.
    pub const fn engaged(&self) -> bool {
        self.engaged
    }

    /// Priced VRAM workspace bytes (`0` whenever `!self.engaged()`).
    pub const fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }

    /// Detailed workspace estimate (`None` whenever `!self.engaged()`).
    pub const fn estimate(&self) -> Option<CudaGraphWorkspaceEstimate> {
        self.estimate
    }

    /// Why CUDA graphs were skipped (`None` when `self.engaged()`).
    pub const fn skip_reason(&self) -> Option<CudaGraphSkipReason> {
        self.skip_reason
    }

    /// Structured JSON record for `candle_audio::execution::policy` telemetry.
    pub fn to_json(&self) -> Value {
        json!({
            "engaged": self.engaged,
            "workspace_bytes": self.workspace_bytes,
            "skip_reason": self.skip_reason.map(CudaGraphSkipReason::label),
        })
    }
}

/// Decide whether to engage CUDA-graph AR decode as an E11 `equiv-speed-droppable` rung.
///
/// Checks conditions in deterministic priority order and fails closed to zero workspace bytes
/// whenever any gate declines.
pub fn plan_cuda_graph_decode(req: &CudaGraphPlanRequest) -> CudaGraphPlan {
    if req.policy.is_disabled() {
        return CudaGraphPlan::skip(CudaGraphSkipReason::ExplicitlyDisabled);
    }
    if req.optimized_composition {
        return CudaGraphPlan::skip(CudaGraphSkipReason::OptimizedComposition);
    }
    if !req.on_cuda {
        return CudaGraphPlan::skip(CudaGraphSkipReason::OffCuda);
    }
    if !req.process_switch_enabled {
        return CudaGraphPlan::skip(CudaGraphSkipReason::ProcessSwitchDisabled);
    }
    if let Some(blocker) = req.model_blocker {
        return CudaGraphPlan::skip(CudaGraphSkipReason::ModelUnsupported(blocker));
    }
    let Some(estimate) = estimate_workspace(&req.geometry) else {
        return CudaGraphPlan::skip(CudaGraphSkipReason::InsufficientBudget {
            required_bytes: u64::MAX,
            available_bytes: req.available_budget_bytes.unwrap_or(0),
        });
    };
    if let Some(available) = req.available_budget_bytes {
        if available < estimate.total_bytes {
            return CudaGraphPlan::skip(CudaGraphSkipReason::InsufficientBudget {
                required_bytes: estimate.total_bytes,
                available_bytes: available,
            });
        }
    }
    CudaGraphPlan::engage(estimate)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn yue2_3b_geometry(cfg_branches: u64) -> CudaGraphGeometry {
        CudaGraphGeometry {
            num_layers: 28,
            hidden_size: 2048,
            intermediate_size: 6144,
            query_heads: 16,
            head_dim: 128,
            vocab_size: 184_704,
            staged_vocab_size: 184_704,
            element_bytes: 2,
            capacity: 24_576,
            batch_rows_per_shape: cfg_branches,
            captured_shapes: 1,
        }
    }

    fn yue_stage1_7b_geometry(cfg_branches: u64) -> CudaGraphGeometry {
        CudaGraphGeometry {
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11_008,
            query_heads: 32,
            head_dim: 128,
            vocab_size: 84_160,
            staged_vocab_size: 84_160,
            element_bytes: 2,
            capacity: 16_384,
            batch_rows_per_shape: cfg_branches,
            captured_shapes: 1,
        }
    }

    fn yue_stage2_1b_geometry(batch: u64) -> CudaGraphGeometry {
        CudaGraphGeometry {
            num_layers: 16,
            hidden_size: 2048,
            intermediate_size: 8192,
            query_heads: 32,
            head_dim: 64,
            vocab_size: 83_840,
            staged_vocab_size: 7_168,
            element_bytes: 2,
            capacity: 2_702,
            batch_rows_per_shape: batch * 2,
            captured_shapes: 2,
        }
    }

    #[test]
    fn workspace_estimates_fall_within_opt19_envelope_for_production_audio_models() {
        let mib = 1024 * 1024;
        for (name, geom) in [
            ("yue2-3b B=1", yue2_3b_geometry(1)),
            ("yue2-3b B=2 CFG", yue2_3b_geometry(2)),
            ("yue-s1-7b B=1", yue_stage1_7b_geometry(1)),
            ("yue-s1-7b B=2 CFG", yue_stage1_7b_geometry(2)),
            ("yue-s2-1b B=4", yue_stage2_1b_geometry(4)),
        ] {
            let est = estimate_workspace(&geom).expect(name);
            assert!(
                est.total_bytes >= 50 * mib && est.total_bytes <= 150 * mib,
                "{name}: expected workspace in 50..=150 MiB, got {} MiB ({est:?})",
                est.total_bytes / mib
            );
            assert_eq!(
                est.total_bytes,
                est.staging_bytes
                    + est.step_workspace_bytes
                    + est.graph_pool_bytes
                    + est.param_cache_bytes
            );
        }
        assert!(
            estimate_workspace(&yue2_3b_geometry(2))
                .unwrap()
                .total_bytes
                > estimate_workspace(&yue2_3b_geometry(1))
                    .unwrap()
                    .total_bytes
        );
    }

    #[test]
    fn droppable_rung_planner_engages_on_cuda_resident_and_skips_with_zero_bytes_otherwise() {
        let geom = yue2_3b_geometry(2);
        let est = estimate_workspace(&geom).unwrap();

        let base = CudaGraphPlanRequest {
            policy: CudaGraphPolicy::Auto,
            on_cuda: true,
            optimized_composition: false,
            process_switch_enabled: true,
            model_blocker: None,
            available_budget_bytes: Some(est.total_bytes),
            geometry: geom,
        };

        // Exact budget match engages and charges exact estimate.
        let engaged = plan_cuda_graph_decode(&base);
        assert!(engaged.engaged());
        assert_eq!(engaged.workspace_bytes(), est.total_bytes);
        assert_eq!(engaged.estimate(), Some(est));
        assert_eq!(engaged.skip_reason(), None);

        // Unconstrained budget engages.
        let unconstrained = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            available_budget_bytes: None,
            ..base
        });
        assert!(unconstrained.engaged());
        assert_eq!(unconstrained.workspace_bytes(), est.total_bytes);

        // Tight budget (even 1 byte short) skips cleanly with ZERO workspace bytes.
        let tight = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            available_budget_bytes: Some(est.total_bytes - 1),
            ..base
        });
        assert!(!tight.engaged());
        assert_eq!(tight.workspace_bytes(), 0);
        assert_eq!(tight.estimate(), None);
        assert_eq!(
            tight.skip_reason(),
            Some(CudaGraphSkipReason::InsufficientBudget {
                required_bytes: est.total_bytes,
                available_bytes: est.total_bytes - 1,
            })
        );

        // Optimized composition (HostStreamed / DeferredMaterialization) skips with 0 bytes.
        let opt = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            optimized_composition: true,
            available_budget_bytes: None,
            ..base
        });
        assert!(!opt.engaged());
        assert_eq!(opt.workspace_bytes(), 0);
        assert_eq!(
            opt.skip_reason(),
            Some(CudaGraphSkipReason::OptimizedComposition)
        );

        // Off-CUDA (CPU / Metal) skips with 0 bytes.
        let off_cuda = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            on_cuda: false,
            available_budget_bytes: None,
            ..base
        });
        assert!(!off_cuda.engaged());
        assert_eq!(off_cuda.workspace_bytes(), 0);
        assert_eq!(off_cuda.skip_reason(), Some(CudaGraphSkipReason::OffCuda));

        // Explicit opt-out skips with 0 bytes.
        let disabled = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            policy: CudaGraphPolicy::Disabled,
            available_budget_bytes: None,
            ..base
        });
        assert!(!disabled.engaged());
        assert_eq!(disabled.workspace_bytes(), 0);
        assert_eq!(
            disabled.skip_reason(),
            Some(CudaGraphSkipReason::ExplicitlyDisabled)
        );

        // Process switch off skips with 0 bytes.
        let switch_off = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            process_switch_enabled: false,
            available_budget_bytes: None,
            ..base
        });
        assert!(!switch_off.engaged());
        assert_eq!(switch_off.workspace_bytes(), 0);
        assert_eq!(
            switch_off.skip_reason(),
            Some(CudaGraphSkipReason::ProcessSwitchDisabled)
        );

        // Model blocker (e.g. FP8 AR host quant) skips with 0 bytes.
        let blocked = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            model_blocker: Some("fp8_ar_host_quant"),
            available_budget_bytes: None,
            ..base
        });
        assert!(!blocked.engaged());
        assert_eq!(blocked.workspace_bytes(), 0);
        assert_eq!(
            blocked.skip_reason(),
            Some(CudaGraphSkipReason::ModelUnsupported("fp8_ar_host_quant"))
        );

        // Overflow fails closed with 0 workspace bytes.
        let overflow = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            geometry: CudaGraphGeometry {
                capacity: u64::MAX,
                ..geom
            },
            available_budget_bytes: Some(u64::MAX),
            ..base
        });
        assert!(!overflow.engaged());
        assert_eq!(overflow.workspace_bytes(), 0);
        assert!(matches!(
            overflow.skip_reason(),
            Some(CudaGraphSkipReason::InsufficientBudget {
                required_bytes: u64::MAX,
                ..
            })
        ));
    }

    #[test]
    fn resolve_cuda_graph_budget_subtracts_pending_kv_bytes_and_drops_graphs_when_post_kv_is_short()
    {
        let geom = yue_stage1_7b_geometry(2);
        let est = estimate_workspace(&geom).unwrap();
        let pending_kv = 128 * 1024 * 1024u64;
        let base = CudaGraphPlanRequest {
            policy: CudaGraphPolicy::Auto,
            on_cuda: true,
            optimized_composition: false,
            process_switch_enabled: true,
            model_blocker: None,
            available_budget_bytes: None,
            geometry: geom,
        };

        // Live free VRAM covers reserve + pending KV + graph workspace exactly -> engages.
        let exact_free = CUDA_GRAPH_FREE_RESERVE_BYTES + pending_kv + est.total_bytes;
        let exact_budget = resolve_cuda_graph_budget(None, None, Some(exact_free), pending_kv);
        assert_eq!(exact_budget, Some(est.total_bytes));
        let engaged = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            available_budget_bytes: exact_budget,
            ..base
        });
        assert!(engaged.engaged());
        assert_eq!(engaged.workspace_bytes(), est.total_bytes);

        // 1 byte less live free VRAM -> post-KV headroom falls below workspace -> drops cleanly.
        let short_budget = resolve_cuda_graph_budget(None, None, Some(exact_free - 1), pending_kv);
        assert_eq!(short_budget, Some(est.total_bytes - 1));
        let dropped = plan_cuda_graph_decode(&CudaGraphPlanRequest {
            available_budget_bytes: short_budget,
            ..base
        });
        assert!(!dropped.engaged());
        assert_eq!(dropped.workspace_bytes(), 0);
        assert_eq!(
            dropped.skip_reason(),
            Some(CudaGraphSkipReason::InsufficientBudget {
                required_bytes: est.total_bytes,
                available_bytes: est.total_bytes - 1,
            })
        );

        // Without subtracting pending KV (reusing an existing KV cache), the same free VRAM fits.
        let reused_budget = resolve_cuda_graph_budget(None, None, Some(exact_free - 1), 0);
        assert_eq!(reused_budget, Some(pending_kv + est.total_bytes - 1));
        assert!(plan_cuda_graph_decode(&CudaGraphPlanRequest {
            available_budget_bytes: reused_budget,
            ..base
        })
        .engaged());

        // Explicit budget override wins without subtracting pending KV again.
        assert_eq!(
            resolve_cuda_graph_budget(Some(est.total_bytes), None, Some(0), pending_kv),
            Some(est.total_bytes)
        );

        // Process override clamps the effective headroom if tighter than post-KV free VRAM.
        assert_eq!(
            resolve_cuda_graph_budget(
                None,
                Some(est.total_bytes - 1),
                Some(exact_free),
                pending_kv
            ),
            Some(est.total_bytes - 1)
        );
    }
}
