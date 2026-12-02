//! Per-run context, behavior routes, byte totals, and the provider request-scope lifecycle.

use super::*;
use crate::GenerationMemory;

/// Reference-only geometry resolved from actual owned image carriers before
/// admission/cache sizing, not user-authored numeric hints. `conditioning_tokens`
/// excludes TEXT tokens and is not multiplied by CFG/job/decode batch. A backend
/// prices encoder work by evaluating ALL ordered `(width, height)` canvases at
/// its actual precision/tile strategy and taking the largest allocation demand.
/// There is deliberately no caller-supplied peak or preselected maximum canvas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryReferenceResourceFacts {
    pub conditioning_tokens: u64,
    pub prepared_canvases: Vec<(u32, u32)>,
}

/// Context for provider safety and lifecycle hooks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRunContext {
    pub selection: MemorySelection,
    pub optimization_authority: MemoryOptimizationAuthority,
    /// Provider calibration identity that the caller used for admission. Resident requests carry
    /// this handshake too; optimized-only evidence validation is not sufficient.
    pub calibration_abi: u32,
    pub calibration_fingerprint: String,
    /// Typed materialization shape covered by the calibration handshake.
    pub load_shape: LoadShape,
    pub mode: MemoryMode,
    /// Compatibility summary for older callers. It must equal `geometry.reference_count > 0`;
    /// provider safety rejects inconsistent contexts before any provider-owned route gate runs.
    pub has_reference: bool,
    pub use_pid: bool,
    pub has_phases: bool,
    pub geometry: MemoryGeometry,
    /// Actual ordered reference geometry, when the provider requires full token/
    /// encoder-workspace proof. `None` preserves legacy/no-reference callers.
    pub reference_resources: Option<MemoryReferenceResourceFacts>,
    /// Exact overlay identity used for evidence keying. Structured request data belongs in typed
    /// context or geometry fields; key/value encodings such as `references=2` are rejected.
    pub overlay: Option<String>,
    pub budget: MemoryBudget,
    /// Incremental live-allocation demand above `budget.committed_bytes`. The selected evidence owns
    /// an absolute request peak; the caller removes exactly the request-resident portion already
    /// present in the budget snapshot before building this context.
    pub predicted_peak_bytes: u64,
    /// Caller-facing telemetry for cold/warm admission and cache-poisoning regression checks.
    pub cache_state: MemoryCacheState,
    /// Caller-facing identity of the exact evidence record selected for this request.
    pub evidence_revision: String,
    /// Optional `low_res_start` transition pricing attachment (`SW-7216`). Stored in its own typed
    /// `Copy` field so iOS admission (`ios_admission.rs`) can rewrite `evidence_revision` without
    /// discarding the caller's transition posture or admitted low-res plan.
    pub low_res_start: Option<MemoryLowResStartContext>,
}

impl MemoryRunContext {
    pub fn predicted_peak_breakdown(
        &self,
        _contract: &MemoryProviderContract,
    ) -> MemoryPeakBreakdown {
        // Context demand is incremental after the caller credits request-owned resident bytes.
        // Provider formula components describe the evidence-owned absolute peak and cannot be
        // subtracted from this scalar a second time.
        MemoryPeakBreakdown::from_unattributed(self.predicted_peak_bytes)
    }

    /// Attach a resolved `low_res_start` plan and transition pricing posture directly to this
    /// [`MemoryRunContext`] so engine-side request admission (`registered_safety_check`,
    /// `safety_check`, `validate_context`, `begin_request`, and `configure_request`) enforces
    /// incremental transition workspace pricing (`SW-7216`).
    pub fn with_low_res_start(
        mut self,
        plan: crate::ResolvedLowResStartPlan,
        evidence_basis: EvidencePeakBasis,
        posture: LowResTransitionPricingPosture,
    ) -> Self {
        self.set_low_res_start(Some(MemoryLowResStartContext {
            plan: Some(plan),
            evidence_basis,
            posture,
        }));
        self
    }

    /// Attach a resolved `low_res_start` plan using the default conditional 6-buffer increment
    /// pricing posture (`LowResTransitionPricingPosture::ConditionalSixBufferIncrement`) (`SW-7216`).
    pub fn with_low_res_start_plan(self, plan: crate::ResolvedLowResStartPlan) -> Self {
        self.with_low_res_start(
            plan,
            EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES,
            LowResTransitionPricingPosture::ConditionalSixBufferIncrement,
        )
    }

    /// Attach a `low_res_start` transition pricing posture (`UnqualifiedRealEvidence`,
    /// `ConditionalSixBufferIncrement`, or `QualifiedConservativeBound`) to this context so
    /// subsequent `configure_request` calls enforce that posture when `request.low_res_start` is
    /// present (`SW-7216`).
    pub fn with_low_res_start_posture(
        mut self,
        evidence_basis: EvidencePeakBasis,
        posture: LowResTransitionPricingPosture,
    ) -> Self {
        self.set_low_res_start(Some(MemoryLowResStartContext {
            plan: None,
            evidence_basis,
            posture,
        }));
        self
    }

    /// Set or clear the optional [`MemoryLowResStartContext`] bound to this context (`SW-7216`).
    pub fn set_low_res_start(&mut self, low_res: Option<MemoryLowResStartContext>) {
        self.low_res_start = low_res;
    }

    /// Retrieve the optional [`MemoryLowResStartContext`] bound to this context (`SW-7216`).
    pub fn low_res_start(&self) -> Option<MemoryLowResStartContext> {
        self.low_res_start
    }

    /// Retrieve the resolved [`crate::ResolvedLowResStartPlan`] attached to this context, if any (`SW-7216`).
    pub fn low_res_start_plan(&self) -> Option<crate::ResolvedLowResStartPlan> {
        self.low_res_start.and_then(|ctx| ctx.plan)
    }
}

/// Optional `low_res_start` transition pricing attachment for [`MemoryRunContext`] (`SW-7216`).
#[derive(Clone, Copy, Debug)]
pub struct MemoryLowResStartContext {
    pub plan: Option<crate::ResolvedLowResStartPlan>,
    pub evidence_basis: EvidencePeakBasis,
    pub posture: LowResTransitionPricingPosture,
}

impl PartialEq for MemoryLowResStartContext {
    fn eq(&self, other: &Self) -> bool {
        self.evidence_basis == other.evidence_basis
            && self.posture == other.posture
            && match (&self.plan, &other.plan) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.version == b.version
                        && a.k == b.k
                        && a.executed_steps == b.executed_steps
                        && a.scale.to_bits() == b.scale.to_bits()
                        && a.legal_quantum == b.legal_quantum
                        && a.min_dim == b.min_dim
                        && a.low_width == b.low_width
                        && a.low_height == b.low_height
                        && a.full_width == b.full_width
                        && a.full_height == b.full_height
                        && a.estimate_source == b.estimate_source
                }
                _ => false,
            }
    }
}

impl Eq for MemoryLowResStartContext {}

/// Build a deterministic, finite, weights-free context from provider-owned route facts.
pub struct MemoryBehaviorRoute {
    pub mode: MemoryMode,
    /// Exact number of reference images in the provider-owned weights-free fixture.
    pub reference_count: u32,
    pub use_pid: bool,
    pub has_phases: bool,
    pub overlay: Option<String>,
}

pub fn standard_memory_behavior_context(
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
    tier: MemoryNumericTier,
    route: MemoryBehaviorRoute,
) -> crate::Result<MemoryRunContext> {
    let calibration = contract.calibration.as_ref().ok_or_else(|| {
        crate::Error::Unsupported(format!(
            "{} has no calibration identity for optimized behavior",
            contract.provider_id
        ))
    })?;
    Ok(MemoryRunContext {
        reference_resources: None,
        selection: contract.representative_selection(strategy, tier, route.use_pid)?,
        optimization_authority: MemoryOptimizationAuthority::Calibrated,
        calibration_abi: calibration.abi,
        calibration_fingerprint: calibration.fingerprint.clone(),
        load_shape: calibration.load_shape,
        mode: route.mode,
        has_reference: route.reference_count > 0,
        use_pid: route.use_pid,
        has_phases: route.has_phases,
        geometry: MemoryGeometry {
            width: 1024,
            height: 1024,
            batch: 1,
            frames: 1,
            reference_count: route.reference_count,
        },
        overlay: route.overlay,
        budget: MemoryBudget {
            total_bytes: 8 * 1024 * 1024 * 1024,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 1024 * 1024 * 1024,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: "weights-free-provider-behavior".to_owned(),
        low_res_start: None,
    })
}

/// Sum resident-byte `values` for a memory contract, refusing `u64` overflow with a typed
/// [`Error::Msg`] naming the `owner` (a provider id) and the `label` of the component being priced.
///
/// One definition for the per-provider `checked_sum` copies (sc-27341): every byte total a
/// contract publishes must fail closed rather than wrap.
pub fn checked_byte_total(
    owner: &str,
    label: &str,
    values: impl IntoIterator<Item = u64>,
) -> Result<u64> {
    values.into_iter().try_fold(0_u64, |total, value| {
        total
            .checked_add(value)
            .ok_or_else(|| Error::Msg(format!("{owner}: {label} byte total overflows u64")))
    })
}

/// Forward the five pure pass-through [`MemoryRequestScope`] hooks — `enter_phase`, `leave_phase`,
/// `configure_decode`, `configure_attention` and `materialize_transformer_window` — to a wrapped
/// scope field (sc-27424, sc-27341).
///
/// Invoke it inside an `impl MemoryRequestScope for Wrapper { .. }` block, naming the field that
/// holds the backend's shared request-scope core (or any other `MemoryRequestScope`); the trait must
/// be in scope at the call site, which implementing it by name already guarantees. The wrapper still
/// writes `configure_request` and `finish` itself, since those are where wrappers add their checks.
///
/// It deliberately does **not** forward `configure_admitted_request`. That method has a refusing
/// default, and forwarding it blindly would let the immutable admitted path bypass whatever the
/// wrapper's `configure_request` checks (an evidence revision, an overlay or source receipt). A
/// wrapper that supports the admitted path opts in by writing it.
#[macro_export]
macro_rules! delegate_memory_request_scope {
    ($field:ident) => {
        fn enter_phase(&mut self, phase: $crate::MemoryPhase) -> $crate::Result<()> {
            self.$field.enter_phase(phase)
        }

        fn enter_render_phase(
            &mut self,
            phase: $crate::MemoryPhase,
            identity: &$crate::render::RenderPhaseIdentity,
        ) -> $crate::Result<()> {
            self.$field.enter_render_phase(phase, identity)
        }

        fn leave_phase(&mut self, phase: $crate::MemoryPhase) -> $crate::Result<()> {
            self.$field.leave_phase(phase)
        }

        fn configure_decode(
            &mut self,
            tile_edge: u32,
            overlap: u32,
            geometry: $crate::MemoryGeometry,
        ) -> $crate::Result<()> {
            self.$field.configure_decode(tile_edge, overlap, geometry)
        }

        fn configure_attention(&mut self, chunk_size: u32) -> $crate::Result<()> {
            self.$field.configure_attention(chunk_size)
        }

        fn materialize_transformer_window(
            &mut self,
            first_block: u32,
            block_count: u32,
        ) -> $crate::Result<()> {
            self.$field
                .materialize_transformer_window(first_block, block_count)
        }
    };
}

/// Terminal cleanup reason supplied to a request scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryRunOutcome {
    Complete,
    Canceled,
    Error { message: String },
}

/// Tensor-neutral lifecycle scope implemented by adopting providers.
pub trait MemoryRequestScope {
    /// Translate the selected strategy into the provider's existing request controls. This is the
    /// executable bridge for providers that predate the shared contract.
    fn configure_request(&mut self, request: &mut GenerationRequest) -> Result<()>;
    /// Configure an ALREADY canonical, admission-bound immutable request. No
    /// media/prompt clone and no fabricated metadata carrier is permitted.
    /// Existing providers keep the old mutable contract unless they explicitly
    /// implement this source-backed path; unsupported stops before generation.
    fn configure_admitted_request(&mut self, _request: &GenerationRequest) -> Result<()> {
        Err(Error::Unsupported(
            "provider lifecycle does not support immutable admitted configuration".into(),
        ))
    }
    fn enter_phase(&mut self, phase: MemoryPhase) -> Result<()>;
    /// Enter a runner stage at its actual packed-stream geometry under this scope's
    /// admitted selection. Legacy callers and providers retain the plain phase hook.
    fn enter_render_phase(
        &mut self,
        phase: MemoryPhase,
        _identity: &crate::render::RenderPhaseIdentity,
    ) -> Result<()> {
        self.enter_phase(phase)
    }
    /// The actual temporal latent extent can differ from the physical frame count in the phase identity.
    fn enter_video_phase(
        &mut self,
        identity: &crate::render::RenderPhaseIdentity,
        _latent_frames: u32,
    ) -> Result<()> {
        self.enter_render_phase(MemoryPhase::Denoise, identity)
    }
    fn leave_phase(&mut self, phase: MemoryPhase) -> Result<()>;
    fn configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        geometry: MemoryGeometry,
    ) -> Result<()>;
    fn configure_attention(&mut self, chunk_size: u32) -> Result<()>;
    fn materialize_transformer_window(&mut self, first_block: u32, block_count: u32) -> Result<()>;
    /// Must be called exactly once on success, cancellation, or error. Providers synchronize and
    /// release active phases/windows according to [`MemoryRuntimeSemantics`].
    fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()>;
}

// -------------------------------------------------------------------------------------------------
// SW-7014 (`ENG-13`): Clean Replacement API for MemoryRequestScope
// -------------------------------------------------------------------------------------------------

/// Admitted, immutable per-request memory execution plan (`SW-7014` / `ENG-13`).
///
/// Holds the resolved ladder [`MemorySelection`], geometry/route identity, validated R1
/// [`ComponentLifetimes`](crate::ComponentLifetimes), R2/R3/R4 parameters, and a non-destructive
/// [`Self::apply_to_request`] that preserves caller `execution_domains`
/// (`graph_eval_cadence`, `ffn_chunk`, `cfg_batching`, `prefix_kv_cache`) and calibration
/// fault harness controls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedMemoryExecution {
    pub provider_id: std::borrow::Cow<'static, str>,
    pub selection: MemorySelection,
    pub geometry: MemoryGeometry,
    pub load_shape: LoadShape,
    pub mode: MemoryMode,
    pub use_pid: bool,
    pub has_phases: bool,
    pub overlay: Option<String>,
    pub budget: MemoryBudget,
    pub predicted_peak_bytes: u64,
    /// Default frame count assumed when `GenerationRequest::frames` is `None`.
    pub default_frames: u32,
    /// True when the route stages heavy components across phases unconditionally (even on Resident).
    pub unconditional_staged_residency: bool,
    /// Resolved `GenerationMemory` ladder selection (`None` for Resident + `PreserveLoadDefaults`).
    pub memory: Option<GenerationMemory>,
    /// Admitted R2 tile `(edge, overlap)` when `BoundedDecode` is engaged.
    pub decode_tile: Option<(u32, u32)>,
    /// Sealed production-latent decode quality record when `BoundedDecode` authorizes one.
    pub decode_geometry_policy: Option<MemoryDecodeGeometryPolicy>,
    /// Admitted R3 attention chunk size (explicit contract parameter or provider constant).
    pub attention_chunk_size: Option<u32>,
    /// Admitted R4 transformer streaming window size when `BoundedTransformerResidency` is engaged.
    pub transformer_window: Option<u32>,
    /// Total transformer block count validated against R4 window materialization calls.
    pub transformer_blocks: u32,
    /// R4 component scope when `BoundedTransformerResidency` is engaged.
    pub transformer_window_component: Option<TransformerComponent>,
    /// Explicit R1 component lifetime edges derived from the route `ResidencySurface`.
    pub component_lifetimes: Option<crate::ComponentLifetimes>,
    /// Admitted `low_res_start` transition pricing attachment (`SW-7216`).
    pub low_res_start: Option<MemoryLowResStartContext>,
    pub evidence_revision: String,
    pub optimization_authority: MemoryOptimizationAuthority,
    pub cache_state: MemoryCacheState,
}

impl PreparedMemoryExecution {
    /// Construct a validated [`PreparedMemoryExecution`] directly from the contract and admitted
    /// [`MemoryRunContext`].
    pub fn from_contract(
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> Result<Self> {
        contract.validate_selection(&context.selection)?;
        let memory = contract.generation_memory(&context.selection);
        let decode_tile =
            if contract.engages_selection(&context.selection, MemoryStrategy::BoundedDecode) {
                match (
                    context.selection.parameters.decode_tile_edge,
                    context.selection.parameters.decode_overlap,
                ) {
                    (Some(edge), Some(overlap)) => Some((edge, overlap)),
                    _ => None,
                }
            } else {
                None
            };
        let decode_geometry_policy =
            if contract.engages_selection(&context.selection, MemoryStrategy::BoundedDecode) {
                contract
                    .decode_geometry_policy(
                        MemoryDecodePolicyQuery {
                            tier: context.selection.tier,
                            load_shape: context.load_shape,
                            mode_key: context.mode.as_key(),
                            overlay: context.overlay.as_deref(),
                            geometry: context.geometry,
                            use_pid: context.use_pid,
                        },
                        Some(context.selection.parameters),
                    )?
                    .cloned()
            } else {
                None
            };
        let attention_chunk_size =
            if contract.engages_selection(&context.selection, MemoryStrategy::BoundedAttention) {
                context.selection.parameters.attention_chunk_size
            } else {
                None
            };
        let transformer_engaged = contract.engages_selection(
            &context.selection,
            MemoryStrategy::BoundedTransformerResidency,
        );
        let transformer_window = if transformer_engaged {
            context.selection.parameters.transformer_window_size
        } else {
            None
        };
        let transformer_window_component =
            transformer_engaged.then(|| context.selection.parameters.window_component());
        let transformer_blocks = contract.architecture_facts.transformer_blocks.unwrap_or(0);
        let component_lifetimes = contract
            .phase_facts
            .as_ref()
            .map(|facts| crate::ComponentLifetimes::for_staged_schedule(facts.staged_weights));

        Ok(Self {
            provider_id: std::borrow::Cow::Owned(contract.provider_id.clone()),
            selection: context.selection.clone(),
            geometry: context.geometry,
            load_shape: context.load_shape,
            mode: context.mode.clone(),
            use_pid: context.use_pid,
            has_phases: context.has_phases,
            overlay: context.overlay.clone(),
            budget: context.budget,
            predicted_peak_bytes: context.predicted_peak_bytes,
            default_frames: 1,
            unconditional_staged_residency: false,
            memory,
            decode_tile,
            decode_geometry_policy,
            attention_chunk_size,
            transformer_window,
            transformer_blocks,
            transformer_window_component,
            component_lifetimes,
            low_res_start: context.low_res_start(),
            evidence_revision: context.evidence_revision.clone(),
            optimization_authority: context.optimization_authority,
            cache_state: context.cache_state,
        })
    }

    pub fn with_provider_id(
        mut self,
        provider_id: impl Into<std::borrow::Cow<'static, str>>,
    ) -> Self {
        self.provider_id = provider_id.into();
        self
    }

    pub fn provider_id(&self) -> &str {
        &self.provider_id
    }

    pub fn with_default_frames(mut self, default_frames: u32) -> Self {
        self.default_frames = default_frames.max(1);
        self
    }

    pub fn with_unconditional_staged_residency(mut self, unconditional: bool) -> Self {
        self.unconditional_staged_residency = unconditional;
        self
    }

    pub fn with_decode_tile(mut self, tile: Option<(u32, u32)>) -> Self {
        self.decode_tile = tile;
        self
    }

    pub fn with_decode_geometry_policy(
        mut self,
        policy: Option<MemoryDecodeGeometryPolicy>,
    ) -> Self {
        self.decode_geometry_policy = policy;
        self
    }

    pub fn with_attention_chunk_size(mut self, chunk_size: Option<u32>) -> Self {
        self.attention_chunk_size = chunk_size;
        self
    }

    pub fn with_transformer_window(mut self, window: Option<u32>) -> Self {
        self.transformer_window = window;
        self
    }

    pub fn with_transformer_blocks(mut self, blocks: u32) -> Self {
        self.transformer_blocks = blocks;
        self
    }

    pub fn with_component_lifetimes(
        mut self,
        lifetimes: Option<crate::ComponentLifetimes>,
    ) -> Self {
        self.component_lifetimes = lifetimes;
        self
    }

    /// True if R1 staged component offloading/reloading is active for this execution.
    pub fn stage_residency(&self) -> bool {
        self.unconditional_staged_residency
            || self.memory.is_some_and(|memory| memory.stage_residency)
    }

    /// Effective R1 component lifetimes taking [`Self::stage_residency`] into account.
    pub fn effective_component_lifetimes(&self) -> Option<crate::ComponentLifetimes> {
        self.component_lifetimes.as_ref().map(|lifetimes| {
            if self.stage_residency() {
                lifetimes.clone()
            } else {
                lifetimes.as_resident()
            }
        })
    }

    /// Derive the effective [`GenerationMemory`] after non-destructively merging this execution's
    /// ladder settings onto `request.memory`, preserving caller `execution_domains` and
    /// calibration fault harness controls.
    pub fn effective_memory_for(&self, request: &GenerationRequest) -> Option<GenerationMemory> {
        let existing = request.memory;
        let has_preserved_fields = existing.is_some_and(|m| {
            m.graph_eval_cadence.is_some()
                || m.ffn_chunk.is_some()
                || m.cfg_batching.is_some()
                || m.prefix_kv_cache.is_some()
                || m.calibration_error_phase.is_some()
                || m.calibration_fault_harness_authorized
        });
        match (self.memory, existing) {
            (Some(selected), Some(caller)) => {
                let mut merged = selected;
                merged.graph_eval_cadence =
                    caller.graph_eval_cadence.or(selected.graph_eval_cadence);
                merged.ffn_chunk = caller.ffn_chunk.or(selected.ffn_chunk);
                merged.cfg_batching = caller.cfg_batching.or(selected.cfg_batching);
                merged.prefix_kv_cache = caller.prefix_kv_cache.or(selected.prefix_kv_cache);
                merged.calibration_error_phase = caller
                    .calibration_error_phase
                    .or(selected.calibration_error_phase);
                merged.calibration_fault_harness_authorized = caller
                    .calibration_fault_harness_authorized
                    || selected.calibration_fault_harness_authorized;
                Some(merged)
            }
            (Some(selected), None) => Some(selected),
            (None, Some(caller)) if has_preserved_fields => Some(GenerationMemory {
                graph_eval_cadence: caller.graph_eval_cadence,
                ffn_chunk: caller.ffn_chunk,
                cfg_batching: caller.cfg_batching,
                prefix_kv_cache: caller.prefix_kv_cache,
                calibration_error_phase: caller.calibration_error_phase,
                calibration_fault_harness_authorized: caller.calibration_fault_harness_authorized,
                ..GenerationMemory::default()
            }),
            (None, _) => None,
        }
    }

    /// Merge the admitted R1/R2/R3/R4 ladder controls onto `request.memory` without clobbering
    /// caller `execution_domains` (`graph_eval_cadence`, `ffn_chunk`, `cfg_batching`,
    /// `prefix_kv_cache`) or calibration fault fields (`DEC` / `MEM-1`).
    pub fn apply_to_request(&self, request: &mut GenerationRequest) {
        request.memory = self.effective_memory_for(request);
    }

    /// Validate that `request` fits the admitted route, PiD mode, and five-axis geometry.
    pub fn validate_request(&self, request: &GenerationRequest) -> Result<()> {
        if request.use_pid() != self.use_pid {
            return Err(Error::Unsupported(format!(
                "{}: request use_pid={} does not match admitted use_pid={}",
                self.provider_id,
                request.use_pid(),
                self.use_pid
            )));
        }
        // `MemoryGeometry::batch` is the admitted maximum; a request may use any non-zero prefix.
        if request.width != self.geometry.width
            || request.height != self.geometry.height
            || request.count == 0
            || request.count > self.geometry.batch
            || request.frames.unwrap_or(self.default_frames) != self.geometry.frames
            || request.memory_reference_count() != self.geometry.reference_count
        {
            return Err(Error::Unsupported(format!(
                "{}: request geometry {}x{}x{} frames={} references={} does not fit admitted {}x{}x{} frames={} references={}",
                self.provider_id,
                request.width,
                request.height,
                request.count,
                request.frames.unwrap_or(self.default_frames),
                request.memory_reference_count(),
                self.geometry.width,
                self.geometry.height,
                self.geometry.batch,
                self.geometry.frames,
                self.geometry.reference_count
            )));
        }
        Ok(())
    }

    /// Verify that an already-configured immutable `request` carries this execution's admitted
    /// ladder settings while permitting independent caller `execution_domains` and calibration
    /// controls (`MEM-1`).
    pub fn validate_admitted_request(&self, request: &GenerationRequest) -> Result<()> {
        self.validate_request(request)?;
        match self.memory {
            Some(selected) => {
                let mut ladder = request.memory.ok_or_else(|| {
                    Error::Unsupported(format!(
                        "{}: immutable admitted execution requires explicit memory, not None",
                        self.provider_id
                    ))
                })?;
                ladder.graph_eval_cadence = selected.graph_eval_cadence;
                ladder.ffn_chunk = selected.ffn_chunk;
                ladder.cfg_batching = selected.cfg_batching;
                ladder.prefix_kv_cache = selected.prefix_kv_cache;
                ladder.calibration_error_phase = selected.calibration_error_phase;
                ladder.calibration_fault_harness_authorized =
                    selected.calibration_fault_harness_authorized;
                if ladder != selected {
                    return Err(Error::Unsupported(format!(
                        "{}: immutable request ladder differs from admitted canonical configuration",
                        self.provider_id
                    )));
                }
            }
            None => {
                if let Some(mut actual) = request.memory {
                    actual.graph_eval_cadence = None;
                    actual.ffn_chunk = None;
                    actual.cfg_batching = None;
                    actual.prefix_kv_cache = None;
                    actual.calibration_error_phase = None;
                    actual.calibration_fault_harness_authorized = false;
                    if actual != GenerationMemory::default() {
                        return Err(Error::Unsupported(format!(
                            "{}: immutable request selected ladder controls under PreserveLoadDefaults",
                            self.provider_id
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Check exact request geometry at a non-denoise hook site (`Decode`, `Conditioning`).
    pub fn validate_geometry(&self, geometry: MemoryGeometry) -> Result<()> {
        if geometry.width == self.geometry.width
            && geometry.height == self.geometry.height
            && geometry.frames == self.geometry.frames
            && geometry.reference_count == self.geometry.reference_count
            && geometry.batch > 0
            && geometry.batch <= self.geometry.batch
        {
            return Ok(());
        }
        Err(Error::Unsupported(format!(
            "{}: hook geometry {}x{}x{} frames={} references={} does not fit admitted {}x{}x{} frames={} references={}",
            self.provider_id,
            geometry.width,
            geometry.height,
            geometry.batch,
            geometry.frames,
            geometry.reference_count,
            self.geometry.width,
            self.geometry.height,
            self.geometry.batch,
            self.geometry.frames,
            self.geometry.reference_count
        )))
    }

    /// Check phase geometry: `Denoise` permits reduced spatial bounds (`1..=admitted`, supporting
    /// `low_res_start` phase 0), while `Conditioning`/`Decode` require exact spatial geometry.
    pub fn validate_phase_geometry(
        &self,
        phase: MemoryPhase,
        geometry: MemoryGeometry,
    ) -> Result<()> {
        if phase == MemoryPhase::Denoise {
            if geometry.width > 0
                && geometry.width <= self.geometry.width
                && geometry.height > 0
                && geometry.height <= self.geometry.height
                && geometry.frames == self.geometry.frames
                && geometry.reference_count == self.geometry.reference_count
                && geometry.batch > 0
                && geometry.batch <= self.geometry.batch
            {
                return Ok(());
            }
            return Err(Error::Unsupported(format!(
                "{}: denoise phase geometry {}x{}x{} frames={} references={} does not fit admitted {}x{}x{} frames={} references={}",
                self.provider_id,
                geometry.width,
                geometry.height,
                geometry.batch,
                geometry.frames,
                geometry.reference_count,
                self.geometry.width,
                self.geometry.height,
                self.geometry.batch,
                self.geometry.frames,
                self.geometry.reference_count
            )));
        }
        self.validate_geometry(geometry)
    }

    /// Validate R2 bounded-decode geometry and `(tile_edge, overlap)` when configured.
    pub fn validate_decode(
        &self,
        tile_edge: u32,
        overlap: u32,
        geometry: MemoryGeometry,
    ) -> Result<()> {
        self.validate_geometry(geometry)?;
        if let Some((expected_edge, expected_overlap)) = self.decode_tile {
            if (tile_edge, overlap) != (expected_edge, expected_overlap) {
                return Err(Error::Unsupported(format!(
                    "{}: decode tile {tile_edge}/{overlap} does not match admitted {expected_edge}/{expected_overlap}",
                    self.provider_id
                )));
            }
        }
        Ok(())
    }

    /// Validate R3 attention chunk size against admitted parameter.
    pub fn validate_attention(&self, chunk_size: u32) -> Result<()> {
        if self.attention_chunk_size == Some(chunk_size) {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "{}: attention chunk size {chunk_size} was not admitted",
                self.provider_id
            )))
        }
    }

    /// Validate R4 transformer block window alignment and ragged tail count.
    pub fn validate_transformer_window(&self, first_block: u32, block_count: u32) -> Result<()> {
        let Some(window) = self.transformer_window else {
            return Err(Error::Unsupported(format!(
                "{}: bounded transformer residency was not selected",
                self.provider_id
            )));
        };
        if window == 0 || block_count == 0 || !first_block.is_multiple_of(window) {
            return Err(Error::Unsupported(format!(
                "{}: transformer window {window} requires a non-zero block count and aligned start, got {block_count} blocks at {first_block}",
                self.provider_id
            )));
        }
        if first_block >= self.transformer_blocks {
            return Err(Error::Unsupported(format!(
                "{}: transformer window starts at block {first_block}, past the {}-block stack",
                self.provider_id, self.transformer_blocks
            )));
        }
        let expected = window.min(self.transformer_blocks - first_block);
        if block_count == expected {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "{}: admitted window {window} requires {expected} blocks at {first_block}, got {block_count}",
                self.provider_id
            )))
        }
    }

    /// Build a [`PreparedExecutionObserver`] validating and recording phases against this execution.
    pub fn observer(&self) -> PreparedExecutionObserver<'_> {
        PreparedExecutionObserver::new(self)
    }
}

/// RAII request-execution lifecycle guard replacing legacy `MemoryRequestScope::finish` + `Drop`
/// cleanup, TLS authorization guards, and `AdmissionRegistry` lease release (`SW-7014`).
pub trait RequestExecutionGuard {
    /// Validate provider-specific request invariants and arm request-scoped TLS / lease state
    /// right before applying ladder controls to `request`.
    fn on_apply(
        &mut self,
        _execution: &PreparedMemoryExecution,
        _request: &GenerationRequest,
    ) -> Result<()> {
        Ok(())
    }

    /// Perform single-shot terminal cleanup (device sync, cache eviction, TLS disarm, lease release).
    fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()>;
}

/// Lifecycle state shared across execution guards supporting cleanup retry on `Drop`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuardLifecycleState {
    Active,
    CleanupPending,
    Complete,
}

/// No-op [`RequestExecutionGuard`] enforcing single-completion semantics for weights-free tests
/// and pure execution handles.
#[derive(Debug)]
pub struct NoopExecutionGuard {
    provider_id: std::borrow::Cow<'static, str>,
    state: GuardLifecycleState,
}

impl NoopExecutionGuard {
    pub fn new(provider_id: impl Into<std::borrow::Cow<'static, str>>) -> Self {
        Self {
            provider_id: provider_id.into(),
            state: GuardLifecycleState::Active,
        }
    }
}

impl Default for NoopExecutionGuard {
    fn default() -> Self {
        Self::new("execution")
    }
}

impl RequestExecutionGuard for NoopExecutionGuard {
    fn on_apply(
        &mut self,
        _execution: &PreparedMemoryExecution,
        _request: &GenerationRequest,
    ) -> Result<()> {
        if self.state != GuardLifecycleState::Active {
            return Err(Error::Msg(format!(
                "{}: memory execution guard is already finished",
                self.provider_id
            )));
        }
        Ok(())
    }

    fn finish(&mut self, _outcome: MemoryRunOutcome) -> Result<()> {
        if self.state != GuardLifecycleState::Active {
            return Err(Error::Msg(format!(
                "{}: memory execution guard is already finished",
                self.provider_id
            )));
        }
        self.state = GuardLifecycleState::Complete;
        Ok(())
    }
}

/// Closure-backed [`RequestExecutionGuard`] preserving terminal-failure retry semantics on `Drop`
/// (retrying only the cleanup action when [`finish`](Self::finish) returned an error).
pub struct FnExecutionGuard<'a> {
    provider_id: std::borrow::Cow<'static, str>,
    on_apply:
        Option<Box<dyn FnMut(&PreparedMemoryExecution, &GenerationRequest) -> Result<()> + 'a>>,
    on_finish: Box<dyn FnMut(MemoryRunOutcome) -> Result<()> + 'a>,
    state: GuardLifecycleState,
    pending_outcome: Option<MemoryRunOutcome>,
}

impl<'a> FnExecutionGuard<'a> {
    pub fn new(
        provider_id: impl Into<std::borrow::Cow<'static, str>>,
        on_finish: impl FnMut(MemoryRunOutcome) -> Result<()> + 'a,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            on_apply: None,
            on_finish: Box::new(on_finish),
            state: GuardLifecycleState::Active,
            pending_outcome: None,
        }
    }

    pub fn with_hooks(
        provider_id: impl Into<std::borrow::Cow<'static, str>>,
        on_apply: impl FnMut(&PreparedMemoryExecution, &GenerationRequest) -> Result<()> + 'a,
        on_finish: impl FnMut(MemoryRunOutcome) -> Result<()> + 'a,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            on_apply: Some(Box::new(on_apply)),
            on_finish: Box::new(on_finish),
            state: GuardLifecycleState::Active,
            pending_outcome: None,
        }
    }

    fn run_cleanup(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        debug_assert_eq!(self.state, GuardLifecycleState::CleanupPending);
        match (self.on_finish)(outcome) {
            Ok(()) => {
                self.pending_outcome = None;
                self.state = GuardLifecycleState::Complete;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
}

impl RequestExecutionGuard for FnExecutionGuard<'_> {
    fn on_apply(
        &mut self,
        execution: &PreparedMemoryExecution,
        request: &GenerationRequest,
    ) -> Result<()> {
        if self.state != GuardLifecycleState::Active {
            return Err(Error::Msg(format!(
                "{}: memory execution guard is already finished",
                self.provider_id
            )));
        }
        if let Some(hook) = self.on_apply.as_mut() {
            hook(execution, request)?;
        }
        Ok(())
    }

    fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        if self.state != GuardLifecycleState::Active {
            return Err(Error::Msg(format!(
                "{}: memory execution guard is already finished",
                self.provider_id
            )));
        }
        self.pending_outcome = Some(outcome.clone());
        self.state = GuardLifecycleState::CleanupPending;
        self.run_cleanup(outcome)
    }
}

impl Drop for FnExecutionGuard<'_> {
    fn drop(&mut self) {
        if self.state == GuardLifecycleState::Active {
            self.state = GuardLifecycleState::CleanupPending;
        }
        if self.state == GuardLifecycleState::CleanupPending {
            let outcome = self
                .pending_outcome
                .take()
                .unwrap_or(MemoryRunOutcome::Canceled);
            let _ = self.run_cleanup(outcome);
        }
    }
}

/// Complete admitted execution plan paired with its RAII teardown guard (`SW-7014` / `ENG-13`).
pub struct MemoryRunHandle<'a> {
    pub execution: PreparedMemoryExecution,
    pub guard: Box<dyn RequestExecutionGuard + 'a>,
}

impl<'a> MemoryRunHandle<'a> {
    pub fn new(execution: PreparedMemoryExecution, guard: impl RequestExecutionGuard + 'a) -> Self {
        Self {
            execution,
            guard: Box::new(guard),
        }
    }

    pub fn from_boxed(
        execution: PreparedMemoryExecution,
        guard: Box<dyn RequestExecutionGuard + 'a>,
    ) -> Self {
        Self { execution, guard }
    }

    pub fn noop(execution: PreparedMemoryExecution) -> Self {
        let provider_id = execution.provider_id.clone();
        Self::new(execution, NoopExecutionGuard::new(provider_id))
    }

    pub fn execution(&self) -> &PreparedMemoryExecution {
        &self.execution
    }

    /// Validate `request`, invoke guard-level TLS/lease arming hooks, and non-destructively merge
    /// ladder settings onto `request.memory`.
    pub fn apply_to_request(&mut self, request: &mut GenerationRequest) -> Result<()> {
        self.execution.validate_request(request)?;
        self.guard.on_apply(&self.execution, request)?;
        self.execution.apply_to_request(request);
        Ok(())
    }

    /// Validate an already-configured immutable request and arm guard-level TLS/lease hooks.
    pub fn validate_admitted_request(&mut self, request: &GenerationRequest) -> Result<()> {
        self.execution.validate_admitted_request(request)?;
        self.guard.on_apply(&self.execution, request)?;
        Ok(())
    }

    /// Explicitly finish execution cleanup (synchronizing device / evicting cache / releasing TLS).
    pub fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        self.guard.finish(outcome)
    }

    /// Split into the immutable [`PreparedMemoryExecution`] plan and the owned RAII guard.
    pub fn into_parts(self) -> (PreparedMemoryExecution, Box<dyn RequestExecutionGuard + 'a>) {
        (self.execution, self.guard)
    }
}

/// Lightweight phase-boundary & bounded-hook observer replacing `MemoryRequestScope` on
/// [`RenderRun`](crate::RenderRun) and [`VideoRenderPlan`](crate::VideoRenderPlan) (`SW-7014` /
/// `MEM-5`).
pub trait PhaseObserver {
    fn on_enter_phase(
        &mut self,
        phase: MemoryPhase,
        identity: &crate::render::RenderPhaseIdentity,
    ) -> Result<()>;

    fn on_enter_video_phase(
        &mut self,
        identity: &crate::render::RenderPhaseIdentity,
        _latent_frames: u32,
    ) -> Result<()> {
        self.on_enter_phase(MemoryPhase::Denoise, identity)
    }

    fn on_leave_phase(&mut self, phase: MemoryPhase) -> Result<()>;

    fn on_configure_decode(
        &mut self,
        _tile_edge: u32,
        _overlap: u32,
        _geometry: MemoryGeometry,
    ) -> Result<()> {
        Ok(())
    }

    fn on_configure_attention(&mut self, _chunk_size: u32) -> Result<()> {
        Ok(())
    }

    fn on_materialize_transformer_window(
        &mut self,
        _first_block: u32,
        _block_count: u32,
    ) -> Result<()> {
        Ok(())
    }
}

/// No-op [`PhaseObserver`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopPhaseObserver;

impl PhaseObserver for NoopPhaseObserver {
    fn on_enter_phase(
        &mut self,
        _phase: MemoryPhase,
        _identity: &crate::render::RenderPhaseIdentity,
    ) -> Result<()> {
        Ok(())
    }

    fn on_leave_phase(&mut self, _phase: MemoryPhase) -> Result<()> {
        Ok(())
    }
}

type DecodeRouteValidator<'a> = Box<dyn Fn(bool, u32, u32) -> Result<()> + 'a>;

/// Validating [`PhaseObserver`] bound to an immutable [`PreparedMemoryExecution`] (`MEM-5`,
/// `SW-7014`).
///
/// Enforces sequential phase non-overlap, phase geometry bounds (`<= admitted`), and R2/R3/R4
/// parameter conformance, while recording `(MemoryPhase, RenderPhaseIdentity)` entries and
/// optionally forwarding to an inner observer.
pub struct PreparedExecutionObserver<'a> {
    execution: &'a PreparedMemoryExecution,
    decode_validator: Option<DecodeRouteValidator<'a>>,
    inner: Option<&'a mut dyn PhaseObserver>,
    active_phase: Option<(MemoryPhase, crate::render::RenderPhaseIdentity)>,
    recorded_render_phases: Vec<(MemoryPhase, crate::render::RenderPhaseIdentity)>,
}

impl<'a> PreparedExecutionObserver<'a> {
    pub fn new(execution: &'a PreparedMemoryExecution) -> Self {
        Self {
            execution,
            decode_validator: None,
            inner: None,
            active_phase: None,
            recorded_render_phases: Vec::new(),
        }
    }

    pub fn with_decode_validator(
        mut self,
        validator: impl Fn(bool, u32, u32) -> Result<()> + 'a,
    ) -> Self {
        self.decode_validator = Some(Box::new(validator));
        self
    }

    pub fn with_inner_observer(mut self, inner: &'a mut dyn PhaseObserver) -> Self {
        self.inner = Some(inner);
        self
    }

    pub fn execution(&self) -> &PreparedMemoryExecution {
        self.execution
    }

    pub fn recorded_render_phases(&self) -> &[(MemoryPhase, crate::render::RenderPhaseIdentity)] {
        &self.recorded_render_phases
    }
}

impl PhaseObserver for PreparedExecutionObserver<'_> {
    fn on_enter_phase(
        &mut self,
        phase: MemoryPhase,
        identity: &crate::render::RenderPhaseIdentity,
    ) -> Result<()> {
        if let Some((active, _)) = self.active_phase {
            return Err(Error::Unsupported(format!(
                "{}: cannot enter phase {phase:?} while {active:?} is still active",
                self.execution.provider_id
            )));
        }
        self.execution
            .validate_phase_geometry(phase, identity.geometry)?;
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_enter_phase(phase, identity)?;
        }
        self.active_phase = Some((phase, *identity));
        self.recorded_render_phases.push((phase, *identity));
        Ok(())
    }

    fn on_enter_video_phase(
        &mut self,
        identity: &crate::render::RenderPhaseIdentity,
        latent_frames: u32,
    ) -> Result<()> {
        if let Some((active, _)) = self.active_phase {
            return Err(Error::Unsupported(format!(
                "{}: cannot enter video Denoise phase while {active:?} is still active",
                self.execution.provider_id
            )));
        }
        self.execution
            .validate_phase_geometry(MemoryPhase::Denoise, identity.geometry)?;
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_enter_video_phase(identity, latent_frames)?;
        }
        self.active_phase = Some((MemoryPhase::Denoise, *identity));
        self.recorded_render_phases
            .push((MemoryPhase::Denoise, *identity));
        Ok(())
    }

    fn on_leave_phase(&mut self, phase: MemoryPhase) -> Result<()> {
        match self.active_phase {
            Some((active, _)) if active == phase => {
                if let Some(inner) = self.inner.as_deref_mut() {
                    inner.on_leave_phase(phase)?;
                }
                self.active_phase = None;
                Ok(())
            }
            Some((active, _)) => Err(Error::Unsupported(format!(
                "{}: cannot leave phase {phase:?} while {active:?} is active",
                self.execution.provider_id
            ))),
            None => Err(Error::Unsupported(format!(
                "{}: cannot leave phase {phase:?} when no phase is active",
                self.execution.provider_id
            ))),
        }
    }

    fn on_configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        geometry: MemoryGeometry,
    ) -> Result<()> {
        self.execution
            .validate_decode(tile_edge, overlap, geometry)?;
        if let Some(validate) = &self.decode_validator {
            validate(self.execution.use_pid, tile_edge, overlap)?;
        }
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_configure_decode(tile_edge, overlap, geometry)?;
        }
        Ok(())
    }

    fn on_configure_attention(&mut self, chunk_size: u32) -> Result<()> {
        self.execution.validate_attention(chunk_size)?;
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_configure_attention(chunk_size)?;
        }
        Ok(())
    }

    fn on_materialize_transformer_window(
        &mut self,
        first_block: u32,
        block_count: u32,
    ) -> Result<()> {
        self.execution
            .validate_transformer_window(first_block, block_count)?;
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_materialize_transformer_window(first_block, block_count)?;
        }
        Ok(())
    }
}

/// Temporary Slices A–C compatibility bridge adapting a legacy `&mut dyn MemoryRequestScope` into a
/// [`PhaseObserver`]. Deleted in Slice D alongside `MemoryRequestScope`.
pub struct LegacyScopePhaseObserver<'a>(pub &'a mut dyn MemoryRequestScope);

impl PhaseObserver for LegacyScopePhaseObserver<'_> {
    fn on_enter_phase(
        &mut self,
        phase: MemoryPhase,
        identity: &crate::render::RenderPhaseIdentity,
    ) -> Result<()> {
        self.0.enter_render_phase(phase, identity)
    }

    fn on_enter_video_phase(
        &mut self,
        identity: &crate::render::RenderPhaseIdentity,
        latent_frames: u32,
    ) -> Result<()> {
        self.0.enter_video_phase(identity, latent_frames)
    }

    fn on_leave_phase(&mut self, phase: MemoryPhase) -> Result<()> {
        self.0.leave_phase(phase)
    }

    fn on_configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        geometry: MemoryGeometry,
    ) -> Result<()> {
        self.0.configure_decode(tile_edge, overlap, geometry)
    }

    fn on_configure_attention(&mut self, chunk_size: u32) -> Result<()> {
        self.0.configure_attention(chunk_size)
    }

    fn on_materialize_transformer_window(
        &mut self,
        first_block: u32,
        block_count: u32,
    ) -> Result<()> {
        self.0
            .materialize_transformer_window(first_block, block_count)
    }
}
