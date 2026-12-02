//! Shared Candle memory-strategy request lifecycle.

use crate::candle_core::Device;
use crate::gen_core::{
    Error, GenerationMemory, GenerationRequest, MemoryGeometry, MemoryPhase,
    MemoryProviderContract, MemoryRequestScope, MemoryRunContext, MemoryRunHandle,
    MemoryRunOutcome, MemorySafetyDecision, PreparedMemoryExecution, RequestExecutionGuard, Result,
};

/// The one place a provider's refused safety decision becomes a typed error, shared with every
/// backend (sc-27341). Call it before any other fallible admission step.
pub use crate::gen_core::admit_memory_safety as admit;

/// Rung 2: validate a bounded-decode `(edge, overlap)` selection against both the provider's
/// published `(edges, expected_overlap)` domain AND its codec's [`TilingLaw`](crate::gen_core::TilingLaw).
pub fn validate_r2_decode_domain(
    model_id: &str,
    law: &crate::gen_core::TilingLaw,
    edges: &[u32],
    expected_overlap: u32,
    edge: Option<u32>,
    overlap: Option<u32>,
) -> Result<()> {
    crate::gen_core::validate_bounded_decode_params_with_law(
        model_id,
        law,
        edges,
        expected_overlap,
        edge,
        overlap,
    )
}

/// Rung 2: multi-overlap variant of [`validate_r2_decode_domain`].
pub fn validate_r2_decode_domain_with_overlaps(
    model_id: &str,
    law: &crate::gen_core::TilingLaw,
    edges: &[u32],
    expected_overlaps: &[u32],
    edge: Option<u32>,
    overlap: Option<u32>,
) -> Result<()> {
    crate::gen_core::validate_bounded_decode_params_with_overlaps_and_law(
        model_id,
        law,
        edges,
        expected_overlaps,
        edge,
        overlap,
    )
}

/// Rung 2: resolve the spatial decode tiling a request's memory block selects, or `None` for the
/// single-pass decode.
pub fn requested_decode_tiling(
    memory: Option<GenerationMemory>,
    default_edge: u32,
    default_overlap: u32,
    validate: impl FnOnce(u32, u32) -> crate::Result<()>,
) -> crate::Result<Option<crate::gen_core::tiling::TilingConfig>> {
    let Some(memory) = memory.filter(|memory| memory.tile_vae_decode) else {
        return Ok(None);
    };
    let edge = memory.decode_tile_edge.unwrap_or(default_edge);
    let overlap = memory.decode_overlap.unwrap_or(default_overlap);
    validate(edge, overlap)?;
    Ok(Some(crate::gen_core::tiling::TilingConfig::spatial_only(
        edge as i32,
        overlap as i32,
    )))
}

/// Rung 2: require an explicit selected `(edge, overlap)` when `tile_vae_decode` is set and
/// qualify it against `law`, `published_edges`, and `published_overlaps` (`MEM-1` / `MEM-4`).
pub fn explicit_decode_tiling_with_law(
    provider_id: &str,
    law: &crate::gen_core::TilingLaw,
    memory: Option<GenerationMemory>,
    published_edges: &[u32],
    published_overlaps: &[u32],
    extra_validate: impl FnOnce(u32, u32) -> crate::Result<()>,
) -> crate::Result<Option<crate::gen_core::tiling::TilingConfig>> {
    let Some(memory) = memory.filter(|memory| memory.tile_vae_decode) else {
        return Ok(None);
    };
    validate_r2_decode_domain_with_overlaps(
        provider_id,
        law,
        published_edges,
        published_overlaps,
        memory.decode_tile_edge,
        memory.decode_overlap,
    )
    .map_err(crate::CandleError::from)?;
    let (Some(edge), Some(overlap)) = (memory.decode_tile_edge, memory.decode_overlap) else {
        unreachable!("validate_r2_decode_domain_with_overlaps rejects missing tile edge/overlap");
    };
    extra_validate(edge, overlap)?;
    Ok(Some(crate::gen_core::tiling::TilingConfig::spatial_only(
        edge as i32,
        overlap as i32,
    )))
}

/// Rung 2: resolve spatial decode tiling qualified against `law` and `published_edges`.
pub fn requested_decode_tiling_with_law(
    provider_id: &str,
    law: &crate::gen_core::TilingLaw,
    memory: Option<GenerationMemory>,
    published_edges: &[u32],
    default_edge: u32,
    default_overlap: u32,
    extra_validate: impl FnOnce(u32, u32) -> crate::Result<()>,
) -> crate::Result<Option<crate::gen_core::tiling::TilingConfig>> {
    let Some(memory) = memory.filter(|memory| memory.tile_vae_decode) else {
        return Ok(None);
    };
    let edge = memory.decode_tile_edge.unwrap_or(default_edge);
    let overlap = memory.decode_overlap.unwrap_or(default_overlap);
    validate_r2_decode_domain(
        provider_id,
        law,
        published_edges,
        default_overlap,
        Some(edge),
        Some(overlap),
    )
    .map_err(crate::CandleError::from)?;
    extra_validate(edge, overlap)?;
    Ok(Some(crate::gen_core::tiling::TilingConfig::spatial_only(
        edge as i32,
        overlap as i32,
    )))
}

/// Pure `Option<TilingConfig>` R2 spatial selector governed by `law`.
pub fn requested_optional_decode_tiling_with_law(
    law: &crate::gen_core::TilingLaw,
    memory: Option<GenerationMemory>,
    default_edge: u32,
    default_overlap: u32,
) -> Option<crate::gen_core::tiling::TilingConfig> {
    if !law.supports_decode_quality_bound() || !law.spatial.supported {
        return None;
    }
    let memory = memory.filter(|memory| memory.tile_vae_decode)?;
    let edge = memory.decode_tile_edge.unwrap_or(default_edge);
    let overlap = memory.decode_overlap.unwrap_or(default_overlap);
    let clamped = law
        .spatial
        .clamp_tiling(crate::gen_core::tiling::SpatialTiling {
            tile_px: edge as i32,
            overlap_px: overlap as i32,
        });
    Some(crate::gen_core::tiling::TilingConfig {
        spatial: Some(clamped),
        temporal: None,
    })
}

type DecodeValidator = Box<dyn Fn(bool, u32, u32) -> Result<()> + 'static>;
type RequestValidator = Box<dyn Fn(&GenerationRequest) -> Result<()> + 'static>;
type PostConfigureHook = Box<dyn FnMut(&GenerationRequest) -> Result<()> + 'static>;
type ExecutionApplyHook =
    Box<dyn FnMut(&PreparedMemoryExecution, &GenerationRequest) -> Result<()> + 'static>;
type PhaseLeaveHook = Box<dyn FnMut(MemoryPhase) -> Result<()> + 'static>;
type DecodeGeometryNormalizer = Box<dyn Fn(MemoryGeometry) -> MemoryGeometry + 'static>;
type CleanupAction = Box<dyn FnMut(MemoryRunOutcome) -> Result<()> + 'static>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LifecycleState {
    Active,
    CleanupPending,
    Complete,
}

/// Provider-owned parameters for [`CandleRequestScopeCore`].
pub struct CandleRequestScopeConfig {
    pub provider_id: &'static str,
    pub device: Device,
    pub geometry: MemoryGeometry,
    /// Provider default used when [`GenerationRequest::frames`] is omitted. Image providers retain
    /// the historical value `1`; video providers set their real default so an omitted request value
    /// is still bound to the exact admitted frame geometry.
    pub default_frames: u32,
    pub memory: Option<GenerationMemory>,
    pub use_pid: bool,
    pub attention_chunk_size: Option<u32>,
    pub transformer_window: Option<u32>,
    /// The layer count read from the provider's model configuration.
    pub transformer_blocks: u32,
    pub decode_validator: DecodeValidator,
    request_validator: Option<RequestValidator>,
    post_configure_hook: Option<PostConfigureHook>,
    phase_leave_hook: Option<PhaseLeaveHook>,
    decode_geometry_normalizer: Option<DecodeGeometryNormalizer>,
}

impl CandleRequestScopeConfig {
    pub fn new(
        provider_id: &'static str,
        device: Device,
        geometry: MemoryGeometry,
        memory: Option<GenerationMemory>,
        use_pid: bool,
        transformer_blocks: usize,
        decode_validator: impl Fn(bool, u32, u32) -> Result<()> + 'static,
    ) -> Result<Self> {
        let transformer_blocks = u32::try_from(transformer_blocks).map_err(|_| {
            Error::Unsupported(format!(
                "{provider_id}: transformer layer count {transformer_blocks} exceeds u32"
            ))
        })?;
        Ok(Self {
            provider_id,
            device,
            geometry,
            default_frames: 1,
            memory,
            use_pid,
            attention_chunk_size: None,
            transformer_window: None,
            transformer_blocks,
            decode_validator: Box::new(decode_validator),
            request_validator: None,
            post_configure_hook: None,
            phase_leave_hook: None,
            decode_geometry_normalizer: None,
        })
    }

    /// Install an additional provider-owned request validator evaluated during
    /// [`CandleRequestScopeCore::configure_request`] (`SW-7014`).
    pub fn set_request_validator(
        &mut self,
        validator: impl Fn(&GenerationRequest) -> Result<()> + 'static,
    ) {
        self.request_validator = Some(Box::new(validator));
    }

    /// Install a stateful hook executed after `request.memory` is populated in
    /// [`CandleRequestScopeCore::configure_request`] (`SW-7014`).
    pub fn set_post_configure_hook(
        &mut self,
        hook: impl FnMut(&GenerationRequest) -> Result<()> + 'static,
    ) {
        self.post_configure_hook = Some(Box::new(hook));
    }

    /// Install an optional phase-leave hook (for example per-phase device synchronization)
    /// evaluated in [`CandleRequestScopeCore::leave_phase`] (`SW-7014`).
    pub fn set_phase_leave_hook(&mut self, hook: impl FnMut(MemoryPhase) -> Result<()> + 'static) {
        self.phase_leave_hook = Some(Box::new(hook));
    }

    /// Normalize hook `MemoryGeometry` passed to [`CandleRequestScopeCore::configure_decode`] when
    /// a legacy provider route distinguishes carrier-level references from decoder references
    /// (`SW-7014`).
    pub fn set_decode_geometry_normalizer(
        &mut self,
        normalizer: impl Fn(MemoryGeometry) -> MemoryGeometry + 'static,
    ) {
        self.decode_geometry_normalizer = Some(Box::new(normalizer));
    }
}

/// The Candle twin of MLX's shared request scope. Candle cleanup is a device synchronization; its
/// allocator does not expose MLX's explicit cache-eviction operation.
pub struct CandleRequestScopeCore {
    config: CandleRequestScopeConfig,
    cleanup: CleanupAction,
    state: LifecycleState,
    pending_outcome: Option<MemoryRunOutcome>,
}

impl CandleRequestScopeCore {
    pub fn new(config: CandleRequestScopeConfig) -> Self {
        let device = config.device.clone();
        Self::with_outcome_cleanup(config, move |_| {
            device.synchronize().map_err(Error::backend)
        })
    }

    pub fn with_outcome_cleanup(
        config: CandleRequestScopeConfig,
        cleanup: impl FnMut(MemoryRunOutcome) -> Result<()> + 'static,
    ) -> Self {
        Self {
            config,
            cleanup: Box::new(cleanup),
            state: LifecycleState::Active,
            pending_outcome: None,
        }
    }

    pub fn with_cleanup_action(
        config: CandleRequestScopeConfig,
        mut cleanup: Box<dyn FnMut() -> Result<()> + 'static>,
    ) -> Self {
        Self::with_outcome_cleanup(config, move |_| cleanup())
    }

    fn ensure_active(&self) -> Result<()> {
        if self.state != LifecycleState::Active {
            Err(Error::Msg(format!(
                "{}: memory-strategy request scope is already finished",
                self.config.provider_id
            )))
        } else {
            Ok(())
        }
    }

    fn cleanup_pending(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        debug_assert_eq!(self.state, LifecycleState::CleanupPending);
        match (self.cleanup)(outcome) {
            Ok(()) => {
                self.pending_outcome = None;
                self.state = LifecycleState::Complete;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    fn validate_geometry(&self, geometry: MemoryGeometry) -> Result<()> {
        if geometry.width == self.config.geometry.width
            && geometry.height == self.config.geometry.height
            && geometry.frames == self.config.geometry.frames
            && geometry.reference_count == self.config.geometry.reference_count
            && geometry.batch > 0
            && geometry.batch <= self.config.geometry.batch
        {
            return Ok(());
        }
        Err(Error::Unsupported(format!(
            "{}: hook geometry {}x{}x{} frames={} references={} does not fit admitted {}x{}x{} frames={} references={}",
            self.config.provider_id,
            geometry.width,
            geometry.height,
            geometry.batch,
            geometry.frames,
            geometry.reference_count,
            self.config.geometry.width,
            self.config.geometry.height,
            self.config.geometry.batch,
            self.config.geometry.frames,
            self.config.geometry.reference_count
        )))
    }

    fn validate_render_phase_geometry(
        &self,
        phase: MemoryPhase,
        geometry: MemoryGeometry,
    ) -> Result<()> {
        if phase == MemoryPhase::Denoise {
            if geometry.width > 0
                && geometry.width <= self.config.geometry.width
                && geometry.height > 0
                && geometry.height <= self.config.geometry.height
                && geometry.frames == self.config.geometry.frames
                && geometry.reference_count == self.config.geometry.reference_count
                && geometry.batch > 0
                && geometry.batch <= self.config.geometry.batch
            {
                return Ok(());
            }
            return Err(Error::Unsupported(format!(
                "{}: denoise phase geometry {}x{}x{} frames={} references={} does not fit admitted {}x{}x{} frames={} references={}",
                self.config.provider_id,
                geometry.width,
                geometry.height,
                geometry.batch,
                geometry.frames,
                geometry.reference_count,
                self.config.geometry.width,
                self.config.geometry.height,
                self.config.geometry.batch,
                self.config.geometry.frames,
                self.config.geometry.reference_count
            )));
        }
        self.validate_geometry(geometry)
    }
}

impl MemoryRequestScope for CandleRequestScopeCore {
    fn configure_request(&mut self, request: &mut GenerationRequest) -> Result<()> {
        self.ensure_active()?;
        if request.use_pid() != self.config.use_pid {
            return Err(Error::Unsupported(format!(
                "{}: request use_pid={} does not match admitted use_pid={}",
                self.config.provider_id,
                request.use_pid(),
                self.config.use_pid
            )));
        }
        // `MemoryGeometry::batch` is the admitted maximum; a request may use any non-zero prefix.
        if request.width != self.config.geometry.width
            || request.height != self.config.geometry.height
            || request.count == 0
            || request.count > self.config.geometry.batch
            || request.frames.unwrap_or(self.config.default_frames) != self.config.geometry.frames
            || request.memory_reference_count() != self.config.geometry.reference_count
        {
            return Err(Error::Unsupported(format!(
                "{}: request geometry {}x{}x{} frames={} references={} does not fit admitted {}x{}x{} frames={} references={}",
                self.config.provider_id,
                request.width,
                request.height,
                request.count,
                request.frames.unwrap_or(self.config.default_frames),
                request.memory_reference_count(),
                self.config.geometry.width,
                self.config.geometry.height,
                self.config.geometry.batch,
                self.config.geometry.frames,
                self.config.geometry.reference_count
            )));
        }
        if let Some(validator) = &self.config.request_validator {
            validator(request)?;
        }
        request.memory = self.config.memory;
        if let Some(post_hook) = self.config.post_configure_hook.as_mut() {
            post_hook(request)?;
        }
        Ok(())
    }

    fn enter_phase(&mut self, _phase: MemoryPhase) -> Result<()> {
        self.ensure_active()
    }

    fn enter_render_phase(
        &mut self,
        phase: MemoryPhase,
        identity: &crate::gen_core::render::RenderPhaseIdentity,
    ) -> Result<()> {
        self.validate_render_phase_geometry(phase, identity.geometry)?;
        self.enter_phase(phase)
    }

    fn leave_phase(&mut self, phase: MemoryPhase) -> Result<()> {
        self.ensure_active()?;
        if let Some(hook) = self.config.phase_leave_hook.as_mut() {
            hook(phase)?;
        }
        Ok(())
    }

    fn configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        geometry: MemoryGeometry,
    ) -> Result<()> {
        self.ensure_active()?;
        let normalized = self
            .config
            .decode_geometry_normalizer
            .as_ref()
            .map_or(geometry, |normalize| normalize(geometry));
        self.validate_geometry(normalized)?;
        (self.config.decode_validator)(self.config.use_pid, tile_edge, overlap)
    }

    fn configure_attention(&mut self, chunk_size: u32) -> Result<()> {
        self.ensure_active()?;
        if self.config.attention_chunk_size == Some(chunk_size) {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "{}: attention chunk size {chunk_size} was not admitted",
                self.config.provider_id
            )))
        }
    }

    fn materialize_transformer_window(&mut self, first_block: u32, block_count: u32) -> Result<()> {
        self.ensure_active()?;
        let Some(window) = self.config.transformer_window else {
            return Err(Error::Unsupported(format!(
                "{}: bounded transformer residency was not selected",
                self.config.provider_id
            )));
        };
        if window == 0 || block_count == 0 || !first_block.is_multiple_of(window) {
            return Err(Error::Unsupported(format!(
                "{}: transformer window {window} requires a non-zero block count and aligned start, got {block_count} blocks at {first_block}",
                self.config.provider_id
            )));
        }
        if first_block >= self.config.transformer_blocks {
            return Err(Error::Unsupported(format!(
                "{}: transformer window starts at block {first_block}, past the {}-block stack",
                self.config.provider_id, self.config.transformer_blocks
            )));
        }
        let expected = window.min(self.config.transformer_blocks - first_block);
        if block_count == expected {
            Ok(())
        } else {
            Err(Error::Unsupported(format!(
                "{}: admitted window {window} requires {expected} blocks at {first_block}, got {block_count}",
                self.config.provider_id
            )))
        }
    }

    fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        self.ensure_active()?;
        self.pending_outcome = Some(outcome.clone());
        self.state = LifecycleState::CleanupPending;
        self.cleanup_pending(outcome)
    }
}

impl Drop for CandleRequestScopeCore {
    fn drop(&mut self) {
        if self.state == LifecycleState::Active {
            self.state = LifecycleState::CleanupPending;
        }
        if self.state == LifecycleState::CleanupPending {
            let outcome = self
                .pending_outcome
                .take()
                .unwrap_or(MemoryRunOutcome::Canceled);
            let _ = self.cleanup_pending(outcome);
        }
    }
}

/// Shared Candle replacement plan producing [`PreparedMemoryExecution`] + [`CandleExecutionGuard`]
/// inside [`MemoryRunHandle`] (`SW-7014`).
pub struct CandleExecutionPlan {
    provider_id: &'static str,
    pub execution: PreparedMemoryExecution,
    device: Device,
    request_validator: Option<RequestValidator>,
    on_apply_hook: Option<ExecutionApplyHook>,
}

impl CandleExecutionPlan {
    /// Construct a Candle execution plan directly from the provider's [`MemoryProviderContract`]
    /// and admitted [`MemoryRunContext`].
    pub fn from_contract(
        provider_id: &'static str,
        device: Device,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> Result<Self> {
        let mut execution = PreparedMemoryExecution::from_contract(contract, context)?;
        execution.provider_id = std::borrow::Cow::Borrowed(provider_id);
        Ok(Self {
            provider_id,
            execution,
            device,
            request_validator: None,
            on_apply_hook: None,
        })
    }

    pub fn with_component_lifetimes(
        mut self,
        lifetimes: Option<crate::gen_core::ComponentLifetimes>,
    ) -> Self {
        self.execution = self.execution.with_component_lifetimes(lifetimes);
        self
    }

    pub fn with_default_frames(mut self, default_frames: u32) -> Self {
        self.execution = self.execution.with_default_frames(default_frames);
        self
    }

    pub fn with_transformer_blocks(mut self, transformer_blocks: usize) -> Result<Self> {
        let blocks = u32::try_from(transformer_blocks).map_err(|_| {
            Error::Unsupported(format!(
                "{}: transformer layer count {transformer_blocks} exceeds u32",
                self.provider_id
            ))
        })?;
        self.execution.transformer_blocks = blocks;
        Ok(self)
    }

    pub fn with_request_validator(
        mut self,
        validator: impl Fn(&GenerationRequest) -> Result<()> + 'static,
    ) -> Self {
        self.request_validator = Some(Box::new(validator));
        self
    }

    /// Install a stateful guard hook evaluated in [`CandleExecutionGuard::on_apply`] with both the
    /// immutable [`PreparedMemoryExecution`] and the incoming [`GenerationRequest`] (`SW-7014`).
    pub fn with_on_apply(
        mut self,
        hook: impl FnMut(&PreparedMemoryExecution, &GenerationRequest) -> Result<()> + 'static,
    ) -> Self {
        self.on_apply_hook = Some(Box::new(hook));
        self
    }

    pub fn into_handle(self) -> MemoryRunHandle<'static> {
        let device = self.device.clone();
        self.into_handle_with_action(move |_| device.synchronize().map_err(Error::backend))
    }

    pub fn into_handle_with_cleanup(
        self,
        mut after_sync: impl FnMut(MemoryRunOutcome) -> Result<()> + 'static,
    ) -> MemoryRunHandle<'static> {
        let device = self.device.clone();
        self.into_handle_with_action(move |outcome| {
            device.synchronize().map_err(Error::backend)?;
            after_sync(outcome)
        })
    }

    pub fn into_handle_with_action(
        self,
        cleanup: impl FnMut(MemoryRunOutcome) -> Result<()> + 'static,
    ) -> MemoryRunHandle<'static> {
        let guard = CandleExecutionGuard {
            provider_id: self.provider_id,
            request_validator: self.request_validator,
            on_apply_hook: self.on_apply_hook,
            cleanup: Box::new(cleanup),
            state: LifecycleState::Active,
            pending_outcome: None,
        };
        MemoryRunHandle::new(self.execution, guard)
    }
}

/// RAII execution guard managing custom request validators and Candle `Device::synchronize` cleanup
/// (`SW-7014`).
pub struct CandleExecutionGuard {
    provider_id: &'static str,
    request_validator: Option<RequestValidator>,
    on_apply_hook: Option<ExecutionApplyHook>,
    cleanup: Box<dyn FnMut(MemoryRunOutcome) -> Result<()> + 'static>,
    state: LifecycleState,
    pending_outcome: Option<MemoryRunOutcome>,
}

impl CandleExecutionGuard {
    fn ensure_active(&self) -> Result<()> {
        if self.state != LifecycleState::Active {
            Err(Error::Msg(format!(
                "{}: memory execution guard is already finished",
                self.provider_id
            )))
        } else {
            Ok(())
        }
    }

    fn run_cleanup(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        debug_assert_eq!(self.state, LifecycleState::CleanupPending);
        match (self.cleanup)(outcome) {
            Ok(()) => {
                self.pending_outcome = None;
                self.state = LifecycleState::Complete;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
}

impl RequestExecutionGuard for CandleExecutionGuard {
    fn on_apply(
        &mut self,
        execution: &PreparedMemoryExecution,
        request: &GenerationRequest,
    ) -> Result<()> {
        self.ensure_active()?;
        if let Some(validator) = &self.request_validator {
            validator(request)?;
        }
        if let Some(hook) = self.on_apply_hook.as_mut() {
            hook(execution, request)?;
        }
        Ok(())
    }

    fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        self.ensure_active()?;
        self.pending_outcome = Some(outcome.clone());
        self.state = LifecycleState::CleanupPending;
        self.run_cleanup(outcome)
    }
}

impl Drop for CandleExecutionGuard {
    fn drop(&mut self) {
        if self.state == LifecycleState::Active {
            self.state = LifecycleState::CleanupPending;
        }
        if self.state == LifecycleState::CleanupPending {
            let outcome = self
                .pending_outcome
                .take()
                .unwrap_or(MemoryRunOutcome::Canceled);
            let _ = self.run_cleanup(outcome);
        }
    }
}

/// Shared Candle admission + execution-plan entry point using `Device::synchronize` (`SW-7014`).
pub fn prepare_candle_execution(
    safety: MemorySafetyDecision,
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    configure: impl FnOnce(CandleExecutionPlan) -> Result<CandleExecutionPlan>,
) -> Result<Option<MemoryRunHandle<'static>>> {
    admit(safety)?;
    let plan = CandleExecutionPlan::from_contract(provider_id, device, contract, context)?;
    let plan = configure(plan)?;
    Ok(Some(plan.into_handle()))
}

/// [`prepare_candle_execution`] with an explicit cleanup closure (for post-sync leases or
/// weights-free probes) (`SW-7014`).
pub fn prepare_candle_execution_with_cleanup(
    safety: MemorySafetyDecision,
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: impl FnMut(MemoryRunOutcome) -> Result<()> + 'static,
    configure: impl FnOnce(CandleExecutionPlan) -> Result<CandleExecutionPlan>,
) -> Result<Option<MemoryRunHandle<'static>>> {
    admit(safety)?;
    let plan = CandleExecutionPlan::from_contract(provider_id, device, contract, context)?;
    let plan = configure(plan)?;
    Ok(Some(plan.into_handle_with_action(cleanup)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen_core::{Conditioning, Image};
    use std::cell::Cell;
    use std::rc::Rc;

    fn config(blocks: usize) -> CandleRequestScopeConfig {
        CandleRequestScopeConfig::new(
            "fixture",
            Device::Cpu,
            MemoryGeometry {
                width: 64,
                height: 64,
                batch: 3,
                frames: 1,
                reference_count: 0,
            },
            None,
            false,
            blocks,
            |_use_pid, edge, overlap| {
                (edge == 32 && overlap == 4)
                    .then_some(())
                    .ok_or_else(|| Error::Unsupported("wrong decode route".into()))
            },
        )
        .unwrap()
    }

    fn reference() -> Conditioning {
        Conditioning::Reference {
            image: Image {
                width: 1,
                height: 1,
                pixels: vec![0, 0, 0],
            },
            strength: None,
        }
    }

    #[test]
    fn configured_request_must_match_exact_reference_cardinality() {
        let mut cfg = config(7);
        cfg.geometry.reference_count = 2;
        let mut scope = CandleRequestScopeCore::with_cleanup_action(cfg, Box::new(|| Ok(())));
        let mut exact = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            conditioning: vec![reference(), reference()],
            ..Default::default()
        };
        scope.configure_request(&mut exact).unwrap();

        for conditioning in [
            vec![],
            vec![reference()],
            vec![reference(), reference(), reference(), reference()],
        ] {
            let mut mismatch = GenerationRequest {
                width: 64,
                height: 64,
                count: 1,
                conditioning,
                ..Default::default()
            };
            assert!(scope.configure_request(&mut mismatch).is_err());
        }
    }

    #[test]
    fn configured_request_resolves_frames_through_the_provider_default() {
        let mut cfg = config(7);
        cfg.geometry.frames = 81;
        cfg.default_frames = 81;
        let mut scope = CandleRequestScopeCore::with_cleanup_action(cfg, Box::new(|| Ok(())));

        for frames in [None, Some(81)] {
            let mut exact = GenerationRequest {
                width: 64,
                height: 64,
                count: 1,
                frames,
                ..Default::default()
            };
            scope.configure_request(&mut exact).unwrap();
        }
        for frames in [Some(1), Some(77), Some(85)] {
            let mut mismatch = GenerationRequest {
                width: 64,
                height: 64,
                count: 1,
                frames,
                ..Default::default()
            };
            assert!(scope.configure_request(&mut mismatch).is_err());
        }
    }

    #[test]
    fn configured_scope_rejects_geometry_and_schedule_mutations() {
        let mut cfg = config(7);
        cfg.transformer_window = Some(3);
        let admitted = cfg.geometry;
        let mut scope = CandleRequestScopeCore::with_cleanup_action(cfg, Box::new(|| Ok(())));
        scope
            .configure_decode(
                32,
                4,
                MemoryGeometry {
                    batch: 1,
                    ..admitted
                },
            )
            .unwrap();
        for geometry in [
            MemoryGeometry {
                width: 32,
                ..admitted
            },
            MemoryGeometry {
                height: 32,
                ..admitted
            },
            MemoryGeometry {
                frames: 2,
                ..admitted
            },
            MemoryGeometry {
                reference_count: 1,
                ..admitted
            },
            MemoryGeometry {
                batch: 0,
                ..admitted
            },
            MemoryGeometry {
                batch: 4,
                ..admitted
            },
        ] {
            assert!(scope.configure_decode(32, 4, geometry).is_err());
        }
        scope.materialize_transformer_window(0, 3).unwrap();
        scope.materialize_transformer_window(3, 3).unwrap();
        scope.materialize_transformer_window(6, 1).unwrap();
        assert!(scope.materialize_transformer_window(0, 0).is_err());
        assert!(scope.materialize_transformer_window(1, 3).is_err());

        let mut zero = config(7);
        zero.transformer_window = Some(0);
        let mut zero = CandleRequestScopeCore::with_cleanup_action(zero, Box::new(|| Ok(())));
        assert!(zero.materialize_transformer_window(0, 1).is_err());
    }

    #[test]
    fn cleanup_failure_is_terminal_and_drop_retries_only_cleanup() {
        let calls = Rc::new(Cell::new(0));
        let completed = Rc::new(Cell::new(false));
        let cleanup_calls = Rc::clone(&calls);
        let cleanup_completed = Rc::clone(&completed);
        let mut cfg = config(7);
        cfg.attention_chunk_size = Some(4);
        cfg.transformer_window = Some(3);
        let admitted = cfg.geometry;
        let mut scope = CandleRequestScopeCore::with_cleanup_action(
            cfg,
            Box::new(move || {
                let call = cleanup_calls.get() + 1;
                cleanup_calls.set(call);
                if call == 1 {
                    Err(Error::Msg("injected cleanup failure".into()))
                } else {
                    cleanup_completed.set(true);
                    Ok(())
                }
            }),
        );
        assert!(scope.finish(MemoryRunOutcome::Complete).is_err());

        let mut request = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            ..Default::default()
        };
        assert!(scope.configure_request(&mut request).is_err());
        assert!(scope.enter_phase(MemoryPhase::Denoise).is_err());
        assert!(scope.leave_phase(MemoryPhase::Denoise).is_err());
        assert!(scope.configure_decode(32, 4, admitted).is_err());
        assert!(scope.configure_attention(4).is_err());
        assert!(scope.materialize_transformer_window(0, 3).is_err());
        assert!(scope.finish(MemoryRunOutcome::Complete).is_err());
        assert_eq!(calls.get(), 1, "hooks must not retry cleanup");

        drop(scope);
        assert_eq!(calls.get(), 2);
        assert!(
            completed.get(),
            "Drop must complete the pending cleanup retry"
        );
    }

    #[test]
    fn z_image_constructs_the_candle_twin_from_model_config() {
        let source = include_str!("../../candle-gen-z-image/src/memory_strategy.rs");
        assert!(source.contains("request_scope::CandleRequestScopeCore::new"));
        assert!(source.contains(
            "candle_transformers::models::z_image::transformer::Config::z_image_turbo().n_layers"
        ));
        assert!(!source.contains("struct ZImageMemoryScope"));
        assert!(!source.contains("const BLOCKS: u32 = 30"));
    }

    #[test]
    fn candle_execution_plan_runs_validators_preserves_domains_and_retries_cleanup_on_drop() {
        let mut contract = MemoryProviderContract::compatibility_default(
            "fixture",
            crate::gen_core::MemoryBackendRealization::CandleCuda {
                device_residency: true,
                host_backed_weights: false,
                host_to_device_block_materialization: true,
                block_materialization:
                    crate::gen_core::MemoryWindowMaterialization::DeviceFormatTransfer,
            },
        );
        for strategy in [
            crate::gen_core::MemoryStrategy::StagedResidency,
            crate::gen_core::MemoryStrategy::BoundedDecode,
        ] {
            contract
                .strategies
                .iter_mut()
                .find(|c| c.strategy == strategy)
                .unwrap()
                .support = crate::gen_core::MemoryStrategySupport::Implemented;
        }
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == crate::gen_core::MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters = crate::gen_core::MemoryParameterRanges {
            decode_tile_edges: vec![32],
            decode_overlaps: vec![4],
            ..Default::default()
        };
        let tier = crate::gen_core::MemoryNumericTier {
            precision: crate::gen_core::Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        };
        contract.calibration = Some(crate::gen_core::MemoryCalibrationIdentity {
            abi: crate::gen_core::MEMORY_CALIBRATION_ABI,
            fingerprint: "fixture-cal".to_owned(),
            load_shape: contract.load_shape,
        });
        let geometry = MemoryGeometry {
            width: 64,
            height: 64,
            batch: 2,
            frames: 1,
            reference_count: 0,
        };
        let context = MemoryRunContext {
            selection: crate::gen_core::MemorySelection {
                strategy: crate::gen_core::MemoryStrategy::BoundedDecode,
                tier,
                parameters: crate::gen_core::MemoryStrategyParameters {
                    stage_residency: Some(true),
                    decode_tile_edge: Some(32),
                    decode_overlap: Some(4),
                    attention_chunk_size: None,
                    transformer_window_size: None,
                    transformer_window_component: None,
                },
            },
            optimization_authority: crate::gen_core::MemoryOptimizationAuthority::Calibrated,
            calibration_abi: crate::gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: "fixture-cal".to_owned(),
            load_shape: contract.load_shape,
            mode: crate::gen_core::MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: true,
            geometry,
            reference_resources: None,
            overlay: None,
            budget: crate::gen_core::MemoryBudget {
                total_bytes: 4 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1024 * 1024 * 1024,
            cache_state: crate::gen_core::MemoryCacheState::Cold,
            evidence_revision: "rev".to_owned(),
            low_res_start: None,
        };

        let cleanup_calls = Rc::new(Cell::new(0));
        let cleanup_completed = Rc::new(Cell::new(false));
        let calls_hook = Rc::clone(&cleanup_calls);
        let completed_hook = Rc::clone(&cleanup_completed);
        let mut handle = prepare_candle_execution_with_cleanup(
            MemorySafetyDecision::Accept,
            "fixture",
            Device::Cpu,
            &contract,
            &context,
            move |_| {
                let call = calls_hook.get() + 1;
                calls_hook.set(call);
                if call == 1 {
                    Err(Error::Msg("transient sync error".into()))
                } else {
                    completed_hook.set(true);
                    Ok(())
                }
            },
            |plan| {
                Ok(plan.with_request_validator(|req| {
                    if req.prompt == "bad" {
                        Err(Error::Unsupported("bad prompt".into()))
                    } else {
                        Ok(())
                    }
                }))
            },
        )
        .unwrap()
        .unwrap();

        let bad_req = GenerationRequest {
            prompt: "bad".into(),
            width: 64,
            height: 64,
            count: 1,
            ..Default::default()
        };
        assert!(handle.validate_admitted_request(&bad_req).is_err());

        let chunk = crate::gen_core::FfnChunk::new(2).unwrap();
        let mut ok_req = GenerationRequest {
            prompt: "ok".into(),
            width: 64,
            height: 64,
            count: 2,
            memory: Some(GenerationMemory {
                cfg_batching: Some(crate::gen_core::CfgBatching::Sequential),
                ffn_chunk: Some(chunk),
                ..Default::default()
            }),
            ..Default::default()
        };
        handle.apply_to_request(&mut ok_req).unwrap();
        let mem = ok_req.memory.unwrap();
        assert!(mem.tile_vae_decode);
        assert_eq!(mem.decode_tile_edge, Some(32));
        assert_eq!(
            mem.cfg_batching,
            Some(crate::gen_core::CfgBatching::Sequential)
        );
        assert_eq!(mem.ffn_chunk, Some(chunk));

        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());
        assert!(handle.apply_to_request(&mut ok_req).is_err());
        drop(handle);
        assert_eq!(cleanup_calls.get(), 2);
        assert!(cleanup_completed.get());

        let configured = Rc::new(Cell::new(false));
        let configured_hook = Rc::clone(&configured);
        let rejected = prepare_candle_execution(
            MemorySafetyDecision::Reject {
                reason: "fixture: refused".into(),
            },
            "fixture",
            Device::Cpu,
            &contract,
            &context,
            |plan| {
                configured_hook.set(true);
                Ok(plan)
            },
        );
        assert!(matches!(rejected, Err(Error::Unsupported(ref r)) if r == "fixture: refused"));
        assert!(!configured.get());
    }
}
