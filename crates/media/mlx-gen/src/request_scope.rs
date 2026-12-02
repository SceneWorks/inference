//! Shared MLX memory-strategy request lifecycle.
//!
//! Provider families configure their admitted route and rung parameters here; this core owns the
//! invariants which must not drift between them: request geometry/route identity, exact attention
//! and transformer-window parameters (including ragged tails), terminal evaluation/cache eviction,
//! and the finished-state guard for every lifecycle hook.

use crate::gen_core::{
    Error, GenerationMemory, GenerationRequest, LoadShape, LoadSpec, MemoryDecodeArtifactIdentity,
    MemoryDecodeGeometryPolicy, MemoryDecodePolicyQuery, MemoryDecodeQualityDisposition,
    MemoryGeometry, MemoryNumericTier, MemoryProviderContract, MemoryRunContext, MemoryRunHandle,
    MemoryRunOutcome, MemorySafetyDecision, MemoryStrategy, PreparedMemoryExecution,
    RequestExecutionGuard, Result,
};
use std::cell::RefCell;

type RequestNormalizer = Box<dyn Fn(&mut GenerationRequest) -> Result<()> + 'static>;
type RequestValidator = Box<dyn Fn(&GenerationRequest) -> Result<()> + 'static>;
type ExecutionApplyHook<'a> =
    Box<dyn FnMut(&PreparedMemoryExecution, &GenerationRequest) -> Result<()> + 'a>;
type CleanupAction = Box<dyn FnMut() -> Result<()> + 'static>;

/// Whether a decode-quality row carries a well-formed forensic source stamp.
///
/// This is a shape check, not a currency check. sc-19728 removed the comparison against a constant
/// compiled into the running build: the stamp records which source closure produced the
/// measurement, and measurements stand until they are remeasured. What must still hold is that a
/// row admitted into a request execution plan carries a real digest rather than an empty or
/// malformed one, so the receipt a decode is authorized against is always traceable.
fn is_quality_stamp(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GeometryDecodeAuthorization {
    provider_id: &'static str,
    geometry: MemoryGeometry,
    load_shape: LoadShape,
    artifact: MemoryDecodeArtifactIdentity,
    use_pid: bool,
    tile_edge: u32,
    overlap: u32,
    production_evidence_sha256: String,
}

thread_local! {
    static GEOMETRY_DECODE_AUTHORIZATION: RefCell<Option<GeometryDecodeAuthorization>> =
        const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LifecycleState {
    Active,
    CleanupPending,
    Complete,
}

fn validate_and_build_geometry_decode_authorization(
    provider_id: &'static str,
    geometry: MemoryGeometry,
    load_shape: LoadShape,
    use_pid: bool,
    memory: Option<GenerationMemory>,
    policy: &MemoryDecodeGeometryPolicy,
) -> Result<GeometryDecodeAuthorization> {
    if !matches!(policy.disposition, MemoryDecodeQualityDisposition::Admitted) {
        return Err(Error::Unsupported(format!(
            "{provider_id}: cannot authorize a refused decode-quality row"
        )));
    }
    if policy.artifact.repository.trim().is_empty()
        || policy.artifact.revision.len() != 40
        || !policy
            .artifact
            .revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        || policy.artifact.variant.trim().is_empty()
        || policy.artifact.fingerprint.trim().is_empty()
        || !is_quality_stamp(&policy.implementation_fingerprint)
    {
        return Err(Error::Unsupported(format!(
            "{provider_id}: decode-quality authorization has an incomplete artifact/source identity"
        )));
    }
    let memory = memory
        .filter(|memory| memory.tile_vae_decode)
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "{provider_id}: decode-quality authorization requires bounded decode selected"
            ))
        })?;
    if policy.geometry != geometry
        || policy.load_shape != load_shape
        || policy.use_pid != use_pid
        || memory.decode_tile_edge != Some(policy.tile_edge)
        || memory.decode_overlap != Some(policy.overlap)
    {
        return Err(Error::Unsupported(format!(
            "{provider_id}: decode-quality authorization does not match the request geometry/parameters"
        )));
    }
    Ok(GeometryDecodeAuthorization {
        provider_id,
        geometry: policy.geometry,
        load_shape: policy.load_shape,
        artifact: policy.artifact.clone(),
        use_pid: policy.use_pid,
        tile_edge: policy.tile_edge,
        overlap: policy.overlap,
        production_evidence_sha256: policy.production_evidence_sha256.clone(),
    })
}

/// Validate and consume the active request execution's exact geometry-quality authority.
///
/// The authorization remains active for all images in the request count and is cleared only when
/// the surrounding [`MlxExecutionGuard`] finishes or drops.
pub fn validate_geometry_decode_authorization(
    provider_id: &'static str,
    request: &GenerationRequest,
    tile_edge: u32,
    overlap: u32,
) -> Result<String> {
    GEOMETRY_DECODE_AUTHORIZATION.with(|slot| {
        let binding = slot.borrow();
        let binding = binding.as_ref().ok_or_else(|| {
            Error::Unsupported(format!(
                "{provider_id}: bounded decode requires request-scoped production-latent quality authorization"
            ))
        })?;
        let geometry = MemoryGeometry {
            width: request.width,
            height: request.height,
            batch: request.count,
            frames: 1,
            reference_count: request.memory_reference_count(),
        };
        if binding.provider_id != provider_id
            || binding.geometry != geometry
            || !matches!(
                binding.load_shape,
                LoadShape::EagerMaterialization | LoadShape::DeferredMaterialization
            )
            || binding.artifact.repository.trim().is_empty()
            || binding.artifact.revision.trim().is_empty()
            || binding.artifact.variant.trim().is_empty()
            || binding.artifact.fingerprint.trim().is_empty()
            // No stamp check here. It used to compare against a build-local constant (sc-19728).
            // The shape check lives at `authorize_geometry_decode` instead, which is the public
            // API boundary a caller can hand an arbitrary policy to; this site reads a
            // thread-local that only that call populates, so repeating it here would add a
            // condition that cannot fail on any reachable path.
            || binding.use_pid != request.use_pid()
            || binding.tile_edge != tile_edge
            || binding.overlap != overlap
        {
            return Err(Error::Unsupported(format!(
                "{provider_id}: bounded decode does not match the active geometry-quality authorization"
            )));
        }
        Ok(binding.production_evidence_sha256.clone())
    })
}

/// Terminal-cleanup policy. `None` is used only by weights-free behavior probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlxScopeCleanup {
    Device,
    None,
}

/// Synchronize queued MLX device operations and flush the allocator cache (`SW-7014`).
pub fn mlx_device_cleanup() -> Result<()> {
    let barrier = mlx_rs::Array::from(0.0_f32);
    barrier.eval().map_err(crate::Error::from)?;
    drop(barrier);
    mlx_rs::memory::clear_cache();
    Ok(())
}

/// Execute the selected terminal MLX cleanup policy (`SW-7014`).
pub fn run_mlx_cleanup(cleanup: MlxScopeCleanup) -> Result<()> {
    match cleanup {
        MlxScopeCleanup::Device => mlx_device_cleanup(),
        MlxScopeCleanup::None => Ok(()),
    }
}

fn make_mlx_cleanup_action(cleanup: MlxScopeCleanup) -> CleanupAction {
    match cleanup {
        MlxScopeCleanup::Device => Box::new(mlx_device_cleanup),
        MlxScopeCleanup::None => Box::new(|| Ok(())),
    }
}

/// The numeric tier a loader runs for `spec` when the provider declares no component precision
/// floors: the spec's precision and load-time quantization, exactly as requested.
///
/// Shared by every provider whose tier is a pure function of the spec (sc-27257). That includes the
/// convert-at-install families (Anima), whose worker records the packed on-disk tier in
/// `LoadSpec::quantize` for the resolved directory, and the whole-pipeline-tier families (Qwen-Image
/// 2.1, Iris, FLUX 3), for which no component is resident above the selected width. A provider that
/// reads packed bits off disk itself, or publishes component floors, keeps its own resolver.
pub fn loaded_tier(spec: &LoadSpec) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: spec.precision,
        quant: spec.quantize,
        component_precision_floors: &[],
    }
}

/// The rung-4 window cadence this request admits: the selected `transformer_window_size` when the
/// contract engages [`MemoryStrategy::BoundedTransformerResidency`] for the selected strategy,
/// otherwise `None`.
///
/// Contract-aware `engages` rather than an ordinal or equality compare, so a provider exclusion or
/// realization prerequisite moves the window with it (sc-27325).
pub fn selected_transformer_window(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> Option<u32> {
    contract
        .engages(
            context.selection.strategy,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .then_some(context.selection.parameters.transformer_window_size)
        .flatten()
}

/// The one place a provider's refused safety decision becomes a typed error, shared with every
/// backend. Providers whose execution handle is not built via [`prepare_mlx_execution`] call this
/// first, before any other fallible admission step.
pub use crate::gen_core::admit_memory_safety as admit;

// ── Request-side resolution shared by the adopting providers (sc-27257) ──────────────────────────

/// Rung 3's plan for a provider whose only bounded-attention lever is the constrained score budget.
///
/// An unselected request returns the exact historical unbounded, uncancellable plan; a request that
/// chunks attention gets [`AttentionBudget::CONSTRAINED`](crate::attention::AttentionBudget) with
/// the request's cancel flag threaded through, so a per-chunk `eval` observes a cancel promptly.
pub fn constrained_attention_plan(req: &GenerationRequest) -> crate::attention::AttentionPlan<'_> {
    match req.memory {
        Some(memory) if memory.chunk_attention => crate::attention::AttentionPlan::budgeted(
            crate::attention::AttentionBudget::CONSTRAINED,
        )
        .with_cancel(&req.cancel),
        _ => crate::attention::AttentionPlan::UNBOUNDED,
    }
}

/// Rung 1: whether a request's memory block stages component residency. `default_staged` is the
/// load-time verdict a request that names nothing keeps.
pub fn requested_stage_residency(memory: Option<GenerationMemory>, default_staged: bool) -> bool {
    memory.map_or(default_staged, |memory| memory.stage_residency)
}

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

/// Qualify an active R2 `BoundedDecode` context against its codec [`TilingLaw`](crate::gen_core::TilingLaw)
/// (`PID_OVERRIDE_TILING_LAW` when `context.use_pid`, `native_law` otherwise) and any sealed
/// [`MemoryDecodeGeometryPolicy`] (`MEM-4` / `DEC-8`).
pub fn qualify_r2_context_with_tiling_law(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    native_law: &crate::gen_core::TilingLaw,
) -> Result<()> {
    let law = if context.use_pid {
        &crate::gen_core::PID_OVERRIDE_TILING_LAW
    } else {
        native_law
    };
    let query = MemoryDecodePolicyQuery {
        tier: context.selection.tier,
        load_shape: context.load_shape,
        mode_key: context.mode.as_key(),
        overlay: context.overlay.as_deref(),
        geometry: context.geometry,
        use_pid: context.use_pid,
    };
    crate::gen_core::qualify_r2_context_against_tiling_law(contract, context, law, Some(query))
}

/// Qualify an explicit `(edge, overlap)` pair against `native_law` (or `PID_OVERRIDE_TILING_LAW`
/// when `use_pid`) and the route's published domain (`MEM-1` / `MEM-4` / `DEC-8`).
#[allow(clippy::too_many_arguments)]
pub fn qualify_r2_decode_routes_with_law(
    provider_id: &str,
    native_law: &crate::gen_core::TilingLaw,
    use_pid: bool,
    native_edges: &[u32],
    native_overlap: u32,
    pid_edges: &[u32],
    pid_overlap: u32,
    edge: u32,
    overlap: u32,
) -> Result<()> {
    if use_pid {
        validate_r2_decode_domain(
            provider_id,
            &crate::gen_core::PID_OVERRIDE_TILING_LAW,
            pid_edges,
            pid_overlap,
            Some(edge),
            Some(overlap),
        )
    } else {
        validate_r2_decode_domain(
            provider_id,
            native_law,
            native_edges,
            native_overlap,
            Some(edge),
            Some(overlap),
        )
    }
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
) -> crate::Result<Option<crate::TilingConfig>> {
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
    .map_err(crate::Error::from)?;
    let (Some(edge), Some(overlap)) = (memory.decode_tile_edge, memory.decode_overlap) else {
        unreachable!("validate_r2_decode_domain_with_overlaps rejects missing tile edge/overlap");
    };
    extra_validate(edge, overlap)?;
    Ok(Some(crate::TilingConfig::spatial_only(
        edge as i32,
        overlap as i32,
    )))
}

/// Rung 2: resolve spatial decode tiling qualified against `law` and `published_edges`.
///
/// Replaces per-family R2 edge-check boilerplate (`MEM-1` / `MEM-4`). Returns `Ok(None)` for an
/// unselected request and fails closed with `Error::Unsupported` on out-of-domain or misaligned
/// coordinates, or `SinglePassOnly` codecs.
pub fn requested_decode_tiling_with_law(
    provider_id: &str,
    law: &crate::gen_core::TilingLaw,
    memory: Option<GenerationMemory>,
    published_edges: &[u32],
    default_edge: u32,
    default_overlap: u32,
    extra_validate: impl FnOnce(u32, u32) -> crate::Result<()>,
) -> crate::Result<Option<crate::TilingConfig>> {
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
    .map_err(crate::Error::from)?;
    extra_validate(edge, overlap)?;
    Ok(Some(crate::TilingConfig::spatial_only(
        edge as i32,
        overlap as i32,
    )))
}

/// Pure `Option<TilingConfig>` R2 spatial selector governed by `law` (for request paths whose
/// signature returns `Option<TilingConfig>` after scope admission has validated exact parameters).
pub fn requested_optional_decode_tiling_with_law(
    law: &crate::gen_core::TilingLaw,
    memory: Option<GenerationMemory>,
    default_edge: u32,
    default_overlap: u32,
) -> Option<crate::TilingConfig> {
    if !law.supports_decode_quality_bound() || !law.spatial.supported {
        return None;
    }
    let memory = memory.filter(|memory| memory.tile_vae_decode)?;
    let edge = memory.decode_tile_edge.unwrap_or(default_edge);
    let overlap = memory.decode_overlap.unwrap_or(default_overlap);
    let clamped = law.spatial.clamp_tiling(crate::tiling::SpatialTiling {
        tile_px: edge as i32,
        overlap_px: overlap as i32,
    });
    Some(crate::TilingConfig {
        spatial: Some(clamped),
        temporal: None,
    })
}

/// Rung 2: the spatial decode tiling a request's memory block selects, or `None` for the
/// single-pass decode.
///
/// An unnamed edge or overlap takes the provider's published default. `validate` sees the resolved
/// pair before a tiling is returned, so the provider's own domain check (or a cancel check) runs on
/// the production render path and not only at admission.
pub fn requested_decode_tiling(
    memory: Option<GenerationMemory>,
    default_edge: u32,
    default_overlap: u32,
    validate: impl FnOnce(u32, u32) -> crate::Result<()>,
) -> crate::Result<Option<crate::TilingConfig>> {
    let Some(memory) = memory.filter(|memory| memory.tile_vae_decode) else {
        return Ok(None);
    };
    let edge = memory.decode_tile_edge.unwrap_or(default_edge);
    let overlap = memory.decode_overlap.unwrap_or(default_overlap);
    validate(edge, overlap)?;
    Ok(Some(crate::TilingConfig::spatial_only(
        edge as i32,
        overlap as i32,
    )))
}

/// Rung 4: the window cadence a request's memory block selects, or `None` for the resident stack.
///
/// A component outside `components`, or a cadence `validate_size` refuses, is a typed rejection
/// rather than a silently narrowed (or silently *widened*) execution. An unnamed component takes
/// `default_component`, an unnamed size `default_size`.
pub fn requested_transformer_window(
    provider_id: &str,
    memory: Option<GenerationMemory>,
    default_component: crate::gen_core::TransformerComponent,
    components: &[crate::gen_core::TransformerComponent],
    default_size: u32,
    validate_size: impl FnOnce(u32) -> Result<()>,
) -> crate::Result<Option<usize>> {
    let Some(memory) = memory.filter(|memory| memory.stream_transformer_blocks) else {
        return Ok(None);
    };
    let component = memory
        .transformer_window_component
        .unwrap_or(default_component);
    if !components.contains(&component) {
        return Err(crate::Error::Unsupported(format!(
            "{provider_id} implements only the {default_component:?} transformer window \
             component, got {component:?}"
        )));
    }
    let size = memory.transformer_window_size.unwrap_or(default_size);
    validate_size(size).map_err(|error| {
        crate::Error::Unsupported(format!(
            "{provider_id} transformer window rejected: {error}"
        ))
    })?;
    Ok(Some(size as usize))
}

/// Refuse a rung-4 cadence outside the calibrated `sizes` domain.
///
/// The shared `validate_selection` already refuses an out-of-domain window at admission, so this is
/// defense in depth for the render path: *executing* at a wider cadence than the declared domain
/// **under**-predicts peak, and a harness that hand-builds a [`GenerationMemory`] never crosses
/// admission.
pub fn validate_calibrated_window(provider_id: &str, size: u32, sizes: &[u32]) -> Result<()> {
    if !sizes.contains(&size) {
        return Err(Error::Unsupported(format!(
            "{provider_id} transformer window {size} is outside the calibrated domain {sizes:?}"
        )));
    }
    Ok(())
}

/// Whether `contract` publishes sealed geometry-quality rows for rung 2, i.e. whether a bounded
/// decode must go through [`geometry_decode_tiling`] rather than a route-blind domain.
pub fn has_decode_geometry_table(contract: &MemoryProviderContract) -> bool {
    contract
        .capability(MemoryStrategy::BoundedDecode)
        .is_some_and(|capability| !capability.parameters.decode_geometry_policies.is_empty())
}

/// Record the single-pass decode decision for a request that did not select rung 2.
pub fn record_dense_decode() {
    crate::diagnostics::record_geometry_decode_decision(
        crate::diagnostics::DecodePolicyDisposition::Unchanged,
        crate::diagnostics::DecodePathDisposition::Dense,
        None,
    );
}

/// Resolve a geometry-aware bounded decode: the exact tile pair `memory` names, authorized by the
/// request-scoped production-latent quality row, recorded, and returned as a spatial tiling.
///
/// A missing edge or overlap is a typed refusal — a geometry row admits exact coordinates only.
pub fn geometry_decode_tiling(
    provider_id: &'static str,
    req: &GenerationRequest,
    memory: GenerationMemory,
) -> crate::Result<crate::TilingConfig> {
    let edge = memory.decode_tile_edge.ok_or_else(|| {
        crate::Error::Unsupported(format!(
            "{provider_id}: geometry-aware bounded decode requires an exact tile edge"
        ))
    })?;
    let overlap = memory.decode_overlap.ok_or_else(|| {
        crate::Error::Unsupported(format!(
            "{provider_id}: geometry-aware bounded decode requires an exact overlap"
        ))
    })?;
    let evidence = validate_geometry_decode_authorization(provider_id, req, edge, overlap)?;
    crate::diagnostics::record_geometry_decode_decision(
        crate::diagnostics::DecodePolicyDisposition::GeometryTiled,
        crate::diagnostics::DecodePathDisposition::Tiled,
        Some(&evidence),
    );
    Ok(crate::TilingConfig::spatial_only(
        edge as i32,
        overlap as i32,
    ))
}

/// [`geometry_decode_tiling`] qualified against the codec's [`TilingLaw`](crate::gen_core::TilingLaw).
pub fn geometry_decode_tiling_with_law(
    provider_id: &'static str,
    law: &crate::gen_core::TilingLaw,
    req: &GenerationRequest,
    memory: GenerationMemory,
) -> crate::Result<crate::TilingConfig> {
    let edge = memory.decode_tile_edge.ok_or_else(|| {
        crate::Error::Unsupported(format!(
            "{provider_id}: geometry-aware bounded decode requires an exact tile edge"
        ))
    })?;
    let overlap = memory.decode_overlap.ok_or_else(|| {
        crate::Error::Unsupported(format!(
            "{provider_id}: geometry-aware bounded decode requires an exact overlap"
        ))
    })?;
    law.qualify_r2_decode_tiling(&[], &[], Some(edge), Some(overlap))
        .map_err(|err| crate::Error::Unsupported(format!("{provider_id}: {err}")))?;
    geometry_decode_tiling(provider_id, req, memory)
}

/// Record one whole-render overlay component that no published rung bounds, skipping a zero: the
/// shared validator refuses a declared component with zero bytes, and a component that measured zero
/// is not evidence of residency anyway.
pub fn push_unbounded_overlay(
    into: &mut Vec<crate::gen_core::MemoryResidentComponent>,
    id: &str,
    kind: crate::gen_core::MemoryComponentKind,
    resident_bytes: u64,
) {
    if resident_bytes == 0 {
        return;
    }
    into.push(crate::gen_core::MemoryResidentComponent {
        id: id.to_owned(),
        kind,
        resident_bytes,
        bounded_by: None,
        residency: crate::gen_core::MemoryComponentResidency::WholeRender,
    });
}

/// Shared MLX execution plan producing [`PreparedMemoryExecution`] + [`MlxExecutionGuard`]
/// inside [`MemoryRunHandle`] (`SW-7014`).
pub struct MlxExecutionPlan {
    provider_id: &'static str,
    pub execution: PreparedMemoryExecution,
    request_normalizer: Option<RequestNormalizer>,
    request_validator: Option<RequestValidator>,
    decode_authorization: Option<GeometryDecodeAuthorization>,
}

impl MlxExecutionPlan {
    /// Construct an MLX execution plan directly from the provider's [`MemoryProviderContract`]
    /// and admitted [`MemoryRunContext`].
    pub fn from_contract(
        provider_id: &'static str,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> Result<Self> {
        let mut execution = PreparedMemoryExecution::from_contract(contract, context)?;
        execution.provider_id = std::borrow::Cow::Borrowed(provider_id);
        Ok(Self {
            provider_id,
            execution,
            request_normalizer: None,
            request_validator: None,
            decode_authorization: None,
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

    pub fn with_request_reference_count(mut self, request_reference_count: u32) -> Self {
        self.execution = self
            .execution
            .with_request_reference_count(request_reference_count);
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

    pub fn with_request_normalizer(
        mut self,
        normalizer: impl Fn(&mut GenerationRequest) -> Result<()> + 'static,
    ) -> Self {
        self.request_normalizer = Some(Box::new(normalizer));
        self
    }

    pub fn with_request_validator(
        mut self,
        validator: impl Fn(&GenerationRequest) -> Result<()> + 'static,
    ) -> Self {
        self.request_validator = Some(Box::new(validator));
        self
    }

    /// Bind an admitted [`MemoryDecodeGeometryPolicy`] row so [`MlxExecutionGuard`] arms and clears
    /// request-scoped decode quality authorization around request execution.
    pub fn authorize_geometry_decode(&mut self, policy: &MemoryDecodeGeometryPolicy) -> Result<()> {
        let auth = validate_and_build_geometry_decode_authorization(
            self.provider_id,
            self.execution.geometry,
            self.execution.load_shape,
            self.execution.use_pid,
            self.execution.memory,
            policy,
        )?;
        self.decode_authorization = Some(auth);
        Ok(())
    }

    /// Bind whichever [`MemoryDecodeGeometryPolicy`] row `contract` selects for `context`, when
    /// bounded decode is engaged.
    pub fn authorize_selected_geometry_decode(
        &mut self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> Result<()> {
        if !contract.engages_selection(&context.selection, MemoryStrategy::BoundedDecode) {
            return Ok(());
        }
        if let Some(policy) = contract.decode_geometry_policy(
            MemoryDecodePolicyQuery {
                tier: context.selection.tier,
                load_shape: context.load_shape,
                mode_key: context.mode.as_key(),
                overlay: context.overlay.as_deref(),
                geometry: context.geometry,
                use_pid: context.use_pid,
            },
            Some(context.selection.parameters),
        )? {
            self.authorize_geometry_decode(policy)?;
        }
        Ok(())
    }

    pub fn into_handle(self, cleanup: MlxScopeCleanup) -> MemoryRunHandle<'static> {
        let mut action = make_mlx_cleanup_action(cleanup);
        self.into_handle_with_action(move |_| action())
    }

    pub fn into_handle_with_extra_cleanup<'a>(
        self,
        cleanup: MlxScopeCleanup,
        mut extra_cleanup: impl FnMut(MemoryRunOutcome) -> Result<()> + 'a,
    ) -> MemoryRunHandle<'a> {
        let mut device_cleanup = make_mlx_cleanup_action(cleanup);
        self.into_handle_with_action(move |outcome| {
            let device = device_cleanup();
            let extra = extra_cleanup(outcome);
            match (device, extra) {
                (Err(primary), Err(secondary)) => {
                    eprintln!(
                        "secondary cleanup after MLX device cleanup also failed: {secondary}"
                    );
                    Err(primary)
                }
                (Err(primary), Ok(())) => Err(primary),
                (Ok(()), other) => other,
            }
        })
    }

    pub fn into_handle_with_action<'a>(
        self,
        cleanup: impl FnMut(MemoryRunOutcome) -> Result<()> + 'a,
    ) -> MemoryRunHandle<'a> {
        self.into_handle_inner(None, Box::new(cleanup))
    }

    /// Build a [`MemoryRunHandle`] combining static request validation, an arbitrary `'a`
    /// `on_apply` hook (e.g. request identity / TLS / mutex arming), and `'a` cleanup (`SW-7014`).
    pub fn into_handle_with_hooks<'a>(
        self,
        on_apply: impl FnMut(&PreparedMemoryExecution, &GenerationRequest) -> Result<()> + 'a,
        cleanup: impl FnMut(MemoryRunOutcome) -> Result<()> + 'a,
    ) -> MemoryRunHandle<'a> {
        self.into_handle_inner(Some(Box::new(on_apply)), Box::new(cleanup))
    }

    fn into_handle_inner<'a>(
        self,
        on_apply_hook: Option<ExecutionApplyHook<'a>>,
        cleanup: Box<dyn FnMut(MemoryRunOutcome) -> Result<()> + 'a>,
    ) -> MemoryRunHandle<'a> {
        let guard = MlxExecutionGuard {
            provider_id: self.provider_id,
            request_normalizer: self.request_normalizer,
            request_validator: self.request_validator,
            on_apply_hook,
            decode_authorization: self.decode_authorization,
            decode_authorization_armed: false,
            cleanup,
            state: LifecycleState::Active,
            pending_outcome: None,
        };
        MemoryRunHandle::new(self.execution, guard)
    }
}

/// RAII execution guard managing custom request validators, `GEOMETRY_DECODE_AUTHORIZATION` TLS,
/// and MLX eval/cache cleanup (`SW-7014`).
pub struct MlxExecutionGuard<'a> {
    provider_id: &'static str,
    request_normalizer: Option<RequestNormalizer>,
    request_validator: Option<RequestValidator>,
    on_apply_hook: Option<ExecutionApplyHook<'a>>,
    decode_authorization: Option<GeometryDecodeAuthorization>,
    decode_authorization_armed: bool,
    cleanup: Box<dyn FnMut(MemoryRunOutcome) -> Result<()> + 'a>,
    state: LifecycleState,
    pending_outcome: Option<MemoryRunOutcome>,
}

impl MlxExecutionGuard<'_> {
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

    fn disarm_tls(&mut self) {
        if self.decode_authorization_armed {
            GEOMETRY_DECODE_AUTHORIZATION.with(|slot| *slot.borrow_mut() = None);
            self.decode_authorization_armed = false;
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

impl RequestExecutionGuard for MlxExecutionGuard<'_> {
    fn on_prepare_request(
        &mut self,
        _execution: &PreparedMemoryExecution,
        request: &mut GenerationRequest,
    ) -> Result<()> {
        self.ensure_active()?;
        if let Some(normalizer) = &self.request_normalizer {
            normalizer(request)?;
        }
        Ok(())
    }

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
        if let Some(authorization) = self.decode_authorization.clone() {
            if !self.decode_authorization_armed {
                GEOMETRY_DECODE_AUTHORIZATION.with(|slot| {
                    let mut active = slot.borrow_mut();
                    if active.is_some() {
                        return Err(Error::Unsupported(format!(
                            "{}: a geometry-decode authorization is already active on this thread",
                            self.provider_id
                        )));
                    }
                    *active = Some(authorization);
                    Ok(())
                })?;
                self.decode_authorization_armed = true;
            }
        }
        Ok(())
    }

    fn finish(&mut self, outcome: MemoryRunOutcome) -> Result<()> {
        self.ensure_active()?;
        self.disarm_tls();
        self.pending_outcome = Some(outcome.clone());
        self.state = LifecycleState::CleanupPending;
        self.run_cleanup(outcome)
    }
}

impl Drop for MlxExecutionGuard<'_> {
    fn drop(&mut self) {
        self.disarm_tls();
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

/// Shared MLX admission + execution-plan entry point (`SW-7014`).
pub fn prepare_mlx_execution_with_cleanup(
    safety: MemorySafetyDecision,
    cleanup: MlxScopeCleanup,
    provider_id: &'static str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    configure: impl FnOnce(MlxExecutionPlan) -> Result<MlxExecutionPlan>,
) -> Result<Option<MemoryRunHandle<'static>>> {
    admit(safety)?;
    let mut plan = MlxExecutionPlan::from_contract(provider_id, contract, context)?;
    plan.authorize_selected_geometry_decode(contract, context)?;
    let plan = configure(plan)?;
    Ok(Some(plan.into_handle(cleanup)))
}

/// Production [`prepare_mlx_execution_with_cleanup`] using [`MlxScopeCleanup::Device`].
pub fn prepare_mlx_execution(
    safety: MemorySafetyDecision,
    provider_id: &'static str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    configure: impl FnOnce(MlxExecutionPlan) -> Result<MlxExecutionPlan>,
) -> Result<Option<MemoryRunHandle<'static>>> {
    prepare_mlx_execution_with_cleanup(
        safety,
        MlxScopeCleanup::Device,
        provider_id,
        contract,
        context,
        configure,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen_core::{
        Conditioning, Image, MemoryBackend, MemoryBackendRealization, MemoryBudget,
        MemoryCacheState, MemoryCalibrationIdentity, MemoryDecodeArtifactIdentity,
        MemoryDecodeQualityFixture, MemoryMode, MemoryNumericTier, MemoryOptimizationAuthority,
        MemoryParameterRanges, MemoryPhase, MemoryRunOutcome, MemorySelection,
        MemoryStrategyParameters, MemoryStrategySupport, PhaseObserver, Precision, Quant,
        MEMORY_CALIBRATION_ABI, MEMORY_DECODE_QUALITY_ABI,
    };
    use std::cell::Cell;
    use std::rc::Rc;

    /// An arbitrary well-formed source stamp. Any 64-hex value must now be admitted — the point of
    /// sc-19728 is that this value is recorded, not matched — so the fixture deliberately does not
    /// derive from anything in the running build.
    const STAMP: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn fixture_contract_and_context(
        blocks: usize,
        geometry: MemoryGeometry,
        tiled: bool,
        attention_chunk_size: Option<u32>,
        transformer_window: Option<u32>,
    ) -> (MemoryProviderContract, MemoryRunContext) {
        let mut contract = MemoryProviderContract::compatibility_default(
            "fixture",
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
            contract
                .strategies
                .iter_mut()
                .find(|c| c.strategy == strategy)
                .unwrap()
                .support = MemoryStrategySupport::Implemented;
        }
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters = MemoryParameterRanges {
            decode_tile_edges: vec![32, 512],
            decode_overlaps: vec![4, 64],
            ..Default::default()
        };
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedAttention)
            .unwrap()
            .parameters = MemoryParameterRanges {
            attention_chunk_sizes: vec![4, 256],
            ..Default::default()
        };
        contract
            .strategies
            .iter_mut()
            .find(|c| c.strategy == MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .parameters = MemoryParameterRanges {
            transformer_window_sizes: vec![1, 3],
            transformer_window_components: vec![crate::gen_core::TransformerComponent::Both],
            ..Default::default()
        };
        contract.load_shape = if transformer_window.is_some() {
            LoadShape::DeferredMaterialization
        } else {
            LoadShape::EagerMaterialization
        };
        contract.architecture_facts.transformer_blocks = Some(blocks as u32);
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        contract.calibration = Some(MemoryCalibrationIdentity {
            abi: MEMORY_CALIBRATION_ABI,
            fingerprint: "fixture-cal".to_owned(),
            load_shape: contract.load_shape,
        });
        let tiled = tiled || transformer_window.is_some();
        let attention_chunk_size = attention_chunk_size.or_else(|| transformer_window.map(|_| 4));
        let strategy = if transformer_window.is_some() {
            MemoryStrategy::BoundedTransformerResidency
        } else if attention_chunk_size.is_some() {
            MemoryStrategy::BoundedAttention
        } else if tiled {
            MemoryStrategy::BoundedDecode
        } else {
            MemoryStrategy::StagedResidency
        };
        let context = MemoryRunContext {
            selection: MemorySelection {
                strategy,
                tier,
                parameters: MemoryStrategyParameters {
                    stage_residency: Some(true),
                    decode_tile_edge: tiled.then_some(32),
                    decode_overlap: tiled.then_some(4),
                    attention_chunk_size,
                    transformer_window_size: transformer_window,
                    transformer_window_component: transformer_window
                        .map(|_| crate::gen_core::TransformerComponent::Both),
                },
            },
            optimization_authority: MemoryOptimizationAuthority::Calibrated,
            calibration_abi: MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: "fixture-cal".to_owned(),
            load_shape: contract.load_shape,
            mode: MemoryMode::TextToImage,
            has_reference: geometry.reference_count > 0,
            use_pid: false,
            has_phases: true,
            geometry,
            reference_resources: None,
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 16 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1024 * 1024 * 1024,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "rev".to_owned(),
            low_res_start: None,
        };
        (contract, context)
    }

    fn default_geometry() -> MemoryGeometry {
        MemoryGeometry {
            width: 64,
            height: 64,
            batch: 3,
            frames: 1,
            reference_count: 0,
        }
    }

    fn execution_plan(blocks: usize) -> MlxExecutionPlan {
        let (contract, context) =
            fixture_contract_and_context(blocks, default_geometry(), false, None, None);
        MlxExecutionPlan::from_contract("fixture", &contract, &context)
            .unwrap()
            .with_transformer_blocks(blocks)
            .unwrap()
    }

    #[test]
    fn immutable_admitted_configuration_borrows_original_and_never_rewrites_legacy_none() {
        let mut handle = execution_plan(20).into_handle(MlxScopeCleanup::None);
        let memory = GenerationMemory {
            stage_residency: true,
            cfg_batching: Some(crate::gen_core::CfgBatching::Sequential),
            ..Default::default()
        };
        let request = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            memory: Some(memory),
            ..Default::default()
        };
        let original = &request as *const GenerationRequest;
        handle.validate_admitted_request(&request).unwrap();
        assert_eq!(&request as *const GenerationRequest, original);
        assert_eq!(
            request.memory,
            Some(memory),
            "independent admitted execution must survive read-only ladder setup"
        );
        handle.finish(MemoryRunOutcome::Complete).unwrap();

        let mut handle = execution_plan(20).into_handle(MlxScopeCleanup::None);
        let mut legacy = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            memory: None,
            ..Default::default()
        };
        assert!(handle.validate_admitted_request(&legacy).is_err());
        assert_eq!(
            legacy.memory, None,
            "immutable failure must not normalize/clone a fake carrier"
        );
        handle.apply_to_request(&mut legacy).unwrap();
        assert!(legacy.memory.is_some());
        handle.finish(MemoryRunOutcome::Complete).unwrap();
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

    fn quality_policy(geometry: MemoryGeometry) -> MemoryDecodeGeometryPolicy {
        MemoryDecodeGeometryPolicy {
            quality_abi: MEMORY_DECODE_QUALITY_ABI,
            family: "fixture".to_owned(),
            resolved_route: "fixture-route".to_owned(),
            backend: MemoryBackend::Mlx,
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: Some(Quant::Q4),
                component_precision_floors: &[],
            },
            load_shape: LoadShape::EagerMaterialization,
            artifact: MemoryDecodeArtifactIdentity {
                repository: "SceneWorks/fixture".to_owned(),
                revision: "a".repeat(40),
                variant: "q4".to_owned(),
                fingerprint: format!("SceneWorks/fixture@{}:q4", "a".repeat(40)),
            },
            implementation_fingerprint: STAMP.to_owned(),
            mode: MemoryMode::TextToImage,
            overlay: None,
            geometry,
            use_pid: false,
            tile_edge: 32,
            overlap: 4,
            metric: "max_abs_rgb_u8".to_owned(),
            maximum_error: 48,
            fixtures: [7_u64, 99]
                .into_iter()
                .map(|seed| MemoryDecodeQualityFixture {
                    seed,
                    production_latent_provenance: format!("fixture@revision seed={seed}"),
                    production_latent_sha256: "a".repeat(64),
                    dense_output_sha256: "b".repeat(64),
                    tiled_output_sha256: "c".repeat(64),
                    observed_error: 31,
                })
                .collect(),
            production_evidence_sha256: String::new(),
            disposition: MemoryDecodeQualityDisposition::Admitted,
        }
        .seal()
    }

    #[test]
    fn geometry_decode_authority_is_exact_request_scoped_and_cleared() {
        let (contract, context) =
            fixture_contract_and_context(7, default_geometry(), true, None, None);
        let mut plan = MlxExecutionPlan::from_contract("fixture", &contract, &context).unwrap();
        let policy = quality_policy(plan.execution.geometry);
        let evidence = policy.production_evidence_sha256.clone();
        plan.authorize_geometry_decode(&policy).unwrap();
        let mut handle = plan.into_handle(MlxScopeCleanup::None);
        let mut request = GenerationRequest {
            width: 64,
            height: 64,
            count: 3,
            ..Default::default()
        };
        handle.apply_to_request(&mut request).unwrap();
        assert_eq!(
            validate_geometry_decode_authorization("fixture", &request, 32, 4).unwrap(),
            evidence
        );
        assert!(validate_geometry_decode_authorization("fixture", &request, 48, 4).is_err());
        handle.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(validate_geometry_decode_authorization("fixture", &request, 32, 4).is_err());
    }

    fn tiled_decode_plan() -> MlxExecutionPlan {
        let (contract, context) =
            fixture_contract_and_context(7, default_geometry(), true, None, None);
        MlxExecutionPlan::from_contract("fixture", &contract, &context).unwrap()
    }

    #[test]
    fn geometry_decode_authority_rejects_load_shape_and_artifact_identity_drift() {
        let mut plan = tiled_decode_plan();
        let policy = quality_policy(plan.execution.geometry);

        plan.execution.load_shape = LoadShape::DeferredMaterialization;
        assert!(plan.authorize_geometry_decode(&policy).is_err());
        plan.execution.load_shape = LoadShape::EagerMaterialization;

        let mut stale_artifact = policy;
        stale_artifact.artifact.revision = "not-a-revision".to_owned();
        assert!(plan.authorize_geometry_decode(&stale_artifact).is_err());
    }

    /// sc-19728: a row measured by a different source closure now authorizes a decode.
    ///
    /// This case used to assert the opposite — a `"f".repeat(64)` stamp was refused as "stale
    /// source identity". That refusal was removed, so the assertion is inverted rather than
    /// deleted: it is the observable proof for [`MlxExecutionPlan::authorize_geometry_decode`], and
    /// restoring a comparison against a build-local constant turns it red.
    #[test]
    fn a_foreign_source_closure_stamp_no_longer_refuses_a_decode_authorization() {
        for stamp in [
            "800d06acf579a36e604d91955fd6a6852ec70bc39701f7a320f1fdd2bf5ff29d",
            &"f".repeat(64),
        ] {
            let mut plan = tiled_decode_plan();
            let mut policy = quality_policy(plan.execution.geometry);
            policy.implementation_fingerprint = stamp.to_owned();
            let policy = policy.seal();
            let evidence = policy.production_evidence_sha256.clone();

            plan.authorize_geometry_decode(&policy)
                .unwrap_or_else(|error| panic!("{stamp}: {error}"));

            // The stamp is sealed into `production_evidence_sha256`, so authorizing against a
            // differently-stamped row yields a different evidence digest.
            let mut handle = plan.into_handle(MlxScopeCleanup::None);
            let mut request = GenerationRequest {
                width: 64,
                height: 64,
                count: 3,
                ..Default::default()
            };
            handle.apply_to_request(&mut request).unwrap();
            assert_eq!(
                validate_geometry_decode_authorization("fixture", &request, 32, 4)
                    .unwrap_or_else(|error| panic!("{stamp}: {error}")),
                evidence
            );
            handle.finish(MemoryRunOutcome::Complete).unwrap();
        }
    }

    /// The guard that survived at both authorization sites still discriminates on shape.
    #[test]
    fn a_malformed_source_closure_stamp_is_still_refused() {
        for malformed in ["", &"a".repeat(63), &"A".repeat(64), &"g".repeat(64)] {
            let mut plan = tiled_decode_plan();
            let mut policy = quality_policy(plan.execution.geometry);
            policy.implementation_fingerprint = malformed.to_owned();
            let policy = policy.seal();
            assert!(
                plan.authorize_geometry_decode(&policy).is_err(),
                "{malformed:?} must not authorize a decode"
            );
        }
    }

    #[test]
    fn configured_request_must_match_exact_reference_cardinality() {
        let mut plan = execution_plan(7);
        plan.execution.geometry.reference_count = 2;
        let mut handle = plan.into_handle(MlxScopeCleanup::None);
        let mut exact = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            conditioning: vec![reference(), reference()],
            ..Default::default()
        };
        handle.apply_to_request(&mut exact).unwrap();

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
            assert!(handle.apply_to_request(&mut mismatch).is_err());
        }
    }

    #[test]
    fn configured_request_must_match_the_admitted_frame_count() {
        let mut plan = execution_plan(7);
        plan.execution.geometry.frames = 97;
        let mut handle = plan.into_handle(MlxScopeCleanup::None);
        let mut exact = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            frames: Some(97),
            ..Default::default()
        };
        handle.apply_to_request(&mut exact).unwrap();

        for frames in [None, Some(1), Some(89), Some(105)] {
            let mut mismatch = GenerationRequest {
                width: 64,
                height: 64,
                count: 1,
                frames,
                ..Default::default()
            };
            assert!(handle.apply_to_request(&mut mismatch).is_err());
        }
    }

    #[test]
    fn configured_request_resolves_frames_through_the_provider_default() {
        let mut plan = execution_plan(7).with_default_frames(81);
        plan.execution.geometry.frames = 81;
        let mut handle = plan.into_handle(MlxScopeCleanup::None);

        for frames in [None, Some(81)] {
            let mut exact = GenerationRequest {
                width: 64,
                height: 64,
                count: 1,
                frames,
                ..Default::default()
            };
            handle.apply_to_request(&mut exact).unwrap();
        }
        for frames in [Some(1), Some(77), Some(85)] {
            let mut mismatch = GenerationRequest {
                width: 64,
                height: 64,
                count: 1,
                frames,
                ..Default::default()
            };
            assert!(handle.apply_to_request(&mut mismatch).is_err());
        }
    }

    #[test]
    fn lifecycle_rejects_double_finish_and_every_post_finish_hook() {
        let mut handle = execution_plan(7).into_handle(MlxScopeCleanup::None);
        handle.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());
        let mut request = GenerationRequest {
            prompt: "x".into(),
            width: 64,
            height: 64,
            count: 1,
            ..Default::default()
        };
        assert!(handle.apply_to_request(&mut request).is_err());
        assert!(handle.validate_admitted_request(&request).is_err());

        let mut observer = handle.execution().observer();
        assert!(observer.on_leave_phase(MemoryPhase::Denoise).is_err());
        assert!(observer
            .on_configure_decode(
                32,
                4,
                MemoryGeometry {
                    width: 32,
                    ..default_geometry()
                }
            )
            .is_err());
        assert!(observer.on_configure_attention(4).is_err());
        assert!(observer.on_materialize_transformer_window(0, 1).is_err());
    }

    #[test]
    fn transformer_windows_accept_only_full_windows_and_the_ragged_tail() {
        let (contract, context) =
            fixture_contract_and_context(7, default_geometry(), false, None, Some(3));
        let mut plan = MlxExecutionPlan::from_contract("fixture", &contract, &context).unwrap();
        plan.execution.transformer_blocks = 7;
        plan.execution.transformer_window = Some(3);
        let handle = plan.into_handle(MlxScopeCleanup::None);
        let mut observer = handle.execution().observer();
        observer.on_materialize_transformer_window(0, 3).unwrap();
        observer.on_materialize_transformer_window(3, 3).unwrap();
        observer.on_materialize_transformer_window(6, 1).unwrap();
        assert!(observer.on_materialize_transformer_window(0, 0).is_err());
        assert!(observer.on_materialize_transformer_window(1, 3).is_err());
        assert!(observer.on_materialize_transformer_window(6, 3).is_err());
        assert!(observer.on_materialize_transformer_window(7, 1).is_err());

        let mut zero = execution_plan(7);
        zero.execution.transformer_window = Some(0);
        let zero_handle = zero.into_handle(MlxScopeCleanup::None);
        assert!(zero_handle
            .execution()
            .observer()
            .on_materialize_transformer_window(0, 1)
            .is_err());
    }

    #[test]
    fn decode_geometry_must_match_the_admitted_shape_and_batch_maximum() {
        let handle = tiled_decode_plan().into_handle(MlxScopeCleanup::None);
        let admitted = handle.execution().geometry;
        let mut observer = handle.execution().observer();
        observer
            .on_configure_decode(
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
            assert!(observer.on_configure_decode(32, 4, geometry).is_err());
        }
    }

    #[test]
    fn cleanup_failure_is_terminal_and_drop_retries_only_cleanup() {
        let calls = Rc::new(Cell::new(0));
        let completed = Rc::new(Cell::new(false));
        let cleanup_calls = Rc::clone(&calls);
        let cleanup_completed = Rc::clone(&completed);
        let mut handle = execution_plan(7).into_handle_with_action(move |_| {
            let call = cleanup_calls.get() + 1;
            cleanup_calls.set(call);
            if call == 1 {
                Err(Error::Msg("injected cleanup failure".into()))
            } else {
                cleanup_completed.set(true);
                Ok(())
            }
        });
        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());

        let mut request = GenerationRequest {
            prompt: "x".into(),
            width: 64,
            height: 64,
            count: 1,
            ..Default::default()
        };
        assert!(handle.apply_to_request(&mut request).is_err());
        assert!(handle.validate_admitted_request(&request).is_err());
        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());
        assert_eq!(calls.get(), 1, "hooks must not retry cleanup");

        drop(handle);
        assert_eq!(calls.get(), 2);
        assert!(
            completed.get(),
            "Drop must complete the pending cleanup retry"
        );
    }

    #[test]
    fn every_adopting_provider_constructs_the_shared_core() {
        for (name, source, config_marker) in [
            (
                "z-image",
                include_str!("../mlx-gen-z-image/src/memory_strategy.rs"),
                "ZImageTransformerConfig::turbo().n_layers",
            ),
            (
                "qwen-image",
                include_str!("../mlx-gen-qwen-image/src/memory_strategy.rs"),
                "QwenTransformerConfig::qwen_image_edit().num_layers",
            ),
            (
                "krea-base",
                include_str!("../mlx-gen-krea/src/block_memory_strategy.rs"),
                "Krea2Config::turbo().num_layers",
            ),
            (
                "krea-control",
                include_str!("../mlx-gen-krea/src/memory_strategy.rs"),
                "Krea2Config::turbo().num_layers",
            ),
            (
                "sana",
                include_str!("../mlx-gen-sana/src/memory_strategy.rs"),
                "SanaTransformerConfig::sana_1600m().num_layers",
            ),
            // sc-15528. The marker is the DUAL-expert derivation: Bernini's rung-4 window covers
            // both experts in one global index space, so the count handed to this core is
            // `2 * num_layers`. A regression to one expert's depth would silently admit a window at
            // block 39 and reject one at block 40 — the low expert's first block.
            (
                "bernini",
                include_str!("../mlx-gen-bernini/src/memory_strategy.rs"),
                "WanModelConfig::wan22_t2v_14b().num_layers",
            ),
            (
                "ltx-video",
                include_str!("../mlx-gen-ltx/src/memory_strategy.rs"),
                "LtxConfig::video_only_defaults().num_layers",
            ),
        ] {
            assert!(
                source.contains("request_scope::prepare_mlx_execution_with_cleanup(")
                    || source.contains("request_scope::prepare_mlx_execution("),
                "{name} bypassed shared MlxExecutionPlan entry point"
            );
            assert!(
                !source.contains("MlxRequestScopeCore")
                    && !source.contains("MlxRequestScopeConfig")
                    && !source.contains("struct ZImageMemoryScope")
                    && !source.contains("struct QwenMemoryScope")
                    && !source.contains("struct KreaMemoryScope")
                    && !source.contains("struct KreaControlMemoryScope"),
                "{name} retained a duplicate provider scope"
            );
            assert!(
                source.contains(config_marker),
                "{name} stopped deriving its block count from model config"
            );
        }
    }

    #[test]
    fn prepare_refuses_a_rejected_safety_decision_without_running_configure() {
        let (contract, context) =
            fixture_contract_and_context(20, default_geometry(), false, None, None);
        let built = Cell::new(false);
        let result = prepare_mlx_execution_with_cleanup(
            MemorySafetyDecision::Reject {
                reason: "fixture: refused".into(),
            },
            MlxScopeCleanup::None,
            "fixture",
            &contract,
            &context,
            |plan| {
                built.set(true);
                Ok(plan)
            },
        );
        match result {
            Err(Error::Unsupported(reason)) => assert_eq!(reason, "fixture: refused"),
            Err(other) => panic!("expected the typed rejection, got {other:?}"),
            Ok(_) => panic!("a rejected safety decision must not open an execution handle"),
        }
        assert!(!built.get(), "configuration must not run after a rejection");
    }

    #[test]
    fn mem5_mlx_execution_records_two_phase_low_res_start_identities_and_keeps_rungs() {
        let geometry = MemoryGeometry {
            width: 1024,
            height: 1024,
            batch: 1,
            frames: 1,
            reference_count: 0,
        };
        let (contract, mut context) =
            fixture_contract_and_context(57, geometry, true, Some(256), Some(1));
        context.selection.parameters.decode_tile_edge = Some(512);
        context.selection.parameters.decode_overlap = Some(64);
        let mut plan = MlxExecutionPlan::from_contract("flux1_dev", &contract, &context)
            .unwrap()
            .with_transformer_blocks(57)
            .unwrap();
        plan.execution.memory = Some(GenerationMemory {
            stage_residency: true,
            tile_vae_decode: true,
            chunk_attention: true,
            stream_transformer_blocks: true,
            decode_tile_edge: Some(512),
            decode_overlap: Some(64),
            attention_chunk_size: Some(256),
            transformer_window_size: Some(1),
            ..Default::default()
        });
        plan.execution.attention_chunk_size = Some(256);
        plan.execution.transformer_window = Some(1);

        let desc = crate::gen_core::ModelDescriptor {
            id: "flux1_dev",
            backend: "mlx",
            family: "flux",
            modality: crate::gen_core::Modality::Image,
            capabilities: crate::gen_core::Capabilities {
                min_size: 256,
                max_size: 2048,
                ..Default::default()
            },
            encoder_contract: None,
            denoiser_output_latent_space: Some(&crate::gen_core::FLUX1_LATENT_SPACE),
            control_kinds: None,
            required_components: &[],
        };
        let mut req = GenerationRequest {
            prompt: "mlx two-phase execution trace".into(),
            width: 1024,
            height: 1024,
            count: 1,
            steps: Some(8),
            features: gen_core::FeatureParams {
                low_res_start: Some(crate::gen_core::LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let render_plan = crate::gen_core::RenderPlan::base_image(
            &desc,
            &req,
            crate::gen_core::render::PackedImagePass {
                pixel_stride: 16,
                token_width: 64,
                sampler: "euler",
                guidance: 3.5,
                sigmas: vec![1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0],
                executed_steps: 8,
                capture_sigma: 0.0,
            },
        )
        .unwrap();

        let mut handle = plan.into_handle(MlxScopeCleanup::None);
        handle.apply_to_request(&mut req).unwrap();
        let mut observer = handle.execution().observer();
        let events = crate::gen_core::trace_planned_low_res_phase_lifecycle(
            &render_plan,
            &req.cancel,
            &mut observer,
            Some(256),
            Some((0, 1)),
            Some((512, 64)),
        )
        .unwrap();
        assert!(!events.is_empty());
        assert_eq!(
            observer
                .recorded_render_phases()
                .iter()
                .map(|(p, id)| (*p, id.pass, id.phase, id.geometry.width, id.geometry.height))
                .collect::<Vec<_>>(),
            vec![
                (MemoryPhase::Conditioning, 0, 0, 1024, 1024),
                (MemoryPhase::Denoise, 0, 0, 512, 512),
                (MemoryPhase::Denoise, 0, 1, 1024, 1024),
                (MemoryPhase::Decode, 0, 0, 1024, 1024),
            ]
        );
    }

    #[test]
    fn mlx_execution_plan_arms_decode_tls_preserves_domains_and_retries_cleanup_on_drop() {
        let mut contract = MemoryProviderContract::compatibility_default(
            "fixture",
            crate::gen_core::MemoryBackendRealization::MlxMetal {
                bounded_wired_residency: true,
                lazy_or_mmap_materialization: true,
                explicit_evaluation_and_synchronization: true,
                cache_eviction: true,
            },
        );
        for strategy in [
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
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
            .find(|c| c.strategy == MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters = crate::gen_core::MemoryParameterRanges {
            decode_tile_edges: vec![32],
            decode_overlaps: vec![4],
            ..Default::default()
        };
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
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
            batch: 3,
            frames: 1,
            reference_count: 0,
        };
        let context = MemoryRunContext {
            selection: crate::gen_core::MemorySelection {
                strategy: MemoryStrategy::BoundedDecode,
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
            mode: MemoryMode::TextToImage,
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
        let policy = quality_policy(geometry);
        let evidence = policy.production_evidence_sha256.clone();

        let mut plan = MlxExecutionPlan::from_contract("fixture", &contract, &context).unwrap();
        plan.authorize_geometry_decode(&policy).unwrap();

        let cleanup_calls = Rc::new(Cell::new(0));
        let cleanup_completed = Rc::new(Cell::new(false));
        let cleanup_calls_hook = Rc::clone(&cleanup_calls);
        let cleanup_completed_hook = Rc::clone(&cleanup_completed);
        let mut handle = plan.into_handle_with_action(move |_| {
            let call = cleanup_calls_hook.get() + 1;
            cleanup_calls_hook.set(call);
            if call == 1 {
                Err(Error::Msg("transient mlx cleanup".into()))
            } else {
                cleanup_completed_hook.set(true);
                Ok(())
            }
        });

        let cadence = crate::gen_core::GraphEvalCadence::new(2).unwrap();
        let mut req = GenerationRequest {
            width: 64,
            height: 64,
            count: 3,
            memory: Some(GenerationMemory {
                cfg_batching: Some(crate::gen_core::CfgBatching::Sequential),
                graph_eval_cadence: Some(cadence),
                ..Default::default()
            }),
            ..Default::default()
        };
        handle.apply_to_request(&mut req).unwrap();
        let mem = req.memory.unwrap();
        assert!(mem.tile_vae_decode);
        assert_eq!(mem.decode_tile_edge, Some(32));
        assert_eq!(mem.decode_overlap, Some(4));
        assert_eq!(
            mem.cfg_batching,
            Some(crate::gen_core::CfgBatching::Sequential)
        );
        assert_eq!(mem.graph_eval_cadence, Some(cadence));
        assert_eq!(
            validate_geometry_decode_authorization("fixture", &req, 32, 4).unwrap(),
            evidence
        );

        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());
        assert!(validate_geometry_decode_authorization("fixture", &req, 32, 4).is_err());
        assert!(handle.apply_to_request(&mut req).is_err());
        drop(handle);
        assert_eq!(cleanup_calls.get(), 2);
        assert!(cleanup_completed.get());

        // Rejected safety check does not invoke `configure`.
        let built = Cell::new(false);
        let rejected = prepare_mlx_execution_with_cleanup(
            MemorySafetyDecision::Reject {
                reason: "fixture: refused".into(),
            },
            MlxScopeCleanup::None,
            "fixture",
            &contract,
            &context,
            |plan| {
                built.set(true);
                Ok(plan)
            },
        );
        assert!(matches!(rejected, Err(Error::Unsupported(ref r)) if r == "fixture: refused"));
        assert!(!built.get());
    }
}
