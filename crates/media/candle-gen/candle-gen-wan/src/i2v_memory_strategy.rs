//! Provider-owned Candle lifecycle for structurally admitted Wan2.2 I2V requests.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{
    self, GenerationRequest, LoadSpec, MemoryRequestScope, MemoryRunContext, MemorySafetyDecision,
    MemoryStrategy, OffloadPolicy,
};

pub use gen_core_memory_wan::{PreparedWanI2vMemory, WanI2vBackend};

pub fn prepare_load_spec(spec: &mut LoadSpec, provider_id: &str) -> gen_core::Result<()> {
    gen_core_memory_wan::prepare_load_spec(spec, WanI2vBackend::Candle, provider_id)
}

/// Seal the Candle receipt for `provider_id` and stamp this crate's architecture axes onto it.
///
/// The sealed `prepared.contract` is exactly what every Wan I2V generator returns from
/// `Generator::memory_strategy_contract()`, so the axes must be stamped here rather than only on
/// the per-request contract [`request_contract_for_mode`] builds — otherwise the loaded path
/// publishes `gen_core_memory_wan`'s empty default (epic SC-22657, E2).
pub fn prepare(spec: &LoadSpec, provider_id: &str) -> gen_core::Result<PreparedWanI2vMemory> {
    let prepared = PreparedWanI2vMemory::prepare(spec, WanI2vBackend::Candle, provider_id)?;
    let facts = architecture_facts(prepared.route);
    Ok(prepared.with_architecture_facts(facts))
}

pub fn request_evidence_revision(
    prepared: &PreparedWanI2vMemory,
    request: &GenerationRequest,
) -> gen_core::Result<String> {
    gen_core_memory_wan::request_evidence_revision(prepared, request)
}

thread_local! {
    static ACTIVE_EVIDENCE: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[derive(Default)]
struct ActiveEvidenceGuard {
    armed: bool,
}

impl ActiveEvidenceGuard {
    fn arm(&mut self, evidence: String) -> gen_core::Result<()> {
        ACTIVE_EVIDENCE.with(|active| {
            if active.borrow().is_some() {
                return Err(gen_core::Error::Unsupported(
                    "another Wan video request is active on this thread".to_owned(),
                ));
            }
            *active.borrow_mut() = Some(evidence);
            Ok(())
        })?;
        self.armed = true;
        Ok(())
    }

    fn clear(&mut self) {
        if self.armed {
            ACTIVE_EVIDENCE.with(|active| *active.borrow_mut() = None);
            self.armed = false;
        }
    }
}

impl Drop for ActiveEvidenceGuard {
    fn drop(&mut self) {
        self.clear();
    }
}

pub fn validate_active_request(
    prepared: &PreparedWanI2vMemory,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    if request.memory.is_none() {
        return Ok(());
    }
    let expected = request_evidence_revision(prepared, request)?;
    ACTIVE_EVIDENCE.with(|active| {
        if active.borrow().as_deref() == Some(expected.as_str()) {
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(format!(
                "{}: request does not match its admitted physical/request identity",
                prepared.route.provider_id()
            )))
        }
    })
}

pub fn staged(request: &GenerationRequest) -> bool {
    request.memory.is_some_and(|memory| memory.stage_residency)
}

pub fn selected_decode_cap(request: &GenerationRequest) -> gen_core::Result<Option<u32>> {
    let Some(memory) = request.memory else {
        return Ok(None);
    };
    if !memory.tile_vae_decode {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(gen_core::Error::Unsupported(
                "Wan decode parameters require BoundedDecode".to_owned(),
            ));
        }
        return Ok(None);
    }
    if memory.chunk_attention
        || memory.stream_transformer_blocks
        || memory.attention_chunk_size.is_some()
        || memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(gen_core::Error::Unsupported(
            "Wan Attention/Transformer rungs are Missing".to_owned(),
        ));
    }
    let selected = candle_gen::request_scope::explicit_decode_tiling_with_law(
        "wan_i2v",
        &gen_core::WAN_VAE16_CAUSAL_TILING_LAW,
        Some(memory),
        gen_core_memory_wan::DECODE_TILE_EDGES,
        gen_core_memory_wan::DECODE_OVERLAPS,
        |_, _| Ok(()),
    )
    .map_err(|err| gen_core::Error::Unsupported(err.to_string()))?;
    Ok(selected.and_then(|cfg| cfg.spatial.map(|sp| sp.tile_px as u32)))
}

pub fn safety_check(
    prepared: &PreparedWanI2vMemory,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    MemorySafetyDecision::from_validation(gen_core_memory_wan::validate_context(prepared, context))
}

/// The trunk and autoencoder geometry each Wan I2V route actually runs (epic SC-22657, E2).
///
/// `gen_core_memory_wan` builds one shared contract for all four routes and publishes
/// [`gen_core::MemoryArchitectureFacts::default`] there, because it is backend-neutral and holds no
/// model config. This crate does, and — unlike the registry's weights-free contract surface — a
/// [`PreparedWanI2vMemory`] only exists for a snapshot that has already been resolved, sealed and
/// digested on disk. So no axis here is inferred from a provider id: the route was resolved from a
/// real snapshot before this is reachable, and the presets named below are the ones this crate's
/// loader instantiates for it.
///
/// `Ti2v5b` is the dense 5B over the z48 autoencoder; the three 14B routes — plain I2V, VACE and
/// VACE-Fun — are the A14B trunk over the z16 one.
///
/// `transformer_blocks` is ONE expert's depth on the dual-expert 14B routes, exactly as the preset
/// states it: a denoise step traverses the low-noise expert or the high-noise one, never both.
pub fn architecture_facts(
    route: gen_core_memory_wan::WanI2vRoute,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let (dit, latent_channels, tiling) = match route {
        gen_core_memory_wan::WanI2vRoute::Ti2v5b => (
            crate::config::TransformerConfig::ti2v_5b(),
            crate::config::VaeConfig::ti2v_5b().z_dim,
            crate::WAN_Z48_VAE_TILING,
        ),
        // T2V and I2V A14B share `wan14b.rs` and therefore one transformer preset; the routes
        // differ in their carrier, not in their trunk shape.
        gen_core_memory_wan::WanI2vRoute::T2v14b
        | gen_core_memory_wan::WanI2vRoute::I2v14b
        | gen_core_memory_wan::WanI2vRoute::Vace
        | gen_core_memory_wan::WanI2vRoute::VaceFun => (
            crate::config::TransformerConfig::i2v_14b(),
            crate::config::Vae16Config::wan21().z_dim,
            crate::WAN_Z16_VAE_TILING,
        ),
    };
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_heads),
        // Declared by the preset itself (`dim == num_heads * head_dim`), so it is read rather than
        // re-derived from the product.
        head_dim: af::declared(dit.head_dim),
        transformer_blocks: af::declared(dit.num_layers),
        // `patch` is `(p_t, p_h, p_w)`; the spatial entry is the axis this fact names.
        patch_size: af::declared(dit.patch.1),
        // The autoencoder's own `z_dim` — what it produces and consumes. VACE's wider
        // `vace_in_channels` is a *control* latent the trunk concatenates, not a VAE width.
        latent_channels: af::declared(latent_channels),
        vae_spatial_scale: u32::try_from(tiling.spatial_scale)
            .ok()
            .filter(|scale| *scale != 0),
        vae_temporal_scale: u32::try_from(tiling.temporal_scale)
            .ok()
            .filter(|scale| *scale != 0),
        // Both Wan trunks load and run bf16 (`lib.rs: DIT_DTYPE`).
        activation_dtype_width: af::dtype_width(crate::DIT_DTYPE),
    }
}

/// The per-request contract for one public mode, with this crate's architecture axes published over
/// the backend-neutral default `gen_core_memory_wan` can only supply.
pub fn request_contract_for_mode(
    prepared: &PreparedWanI2vMemory,
    mode: &str,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    let mut contract = gen_core_memory_wan::contract_for_mode_key(prepared, mode)?;
    contract.architecture_facts = architecture_facts(prepared.route);
    Ok(contract)
}

/// The request scope owns a CLONE of the receipt, so the returned box borrows nothing from
/// `prepared` and the registry seam can build one from a receipt it prepared itself (sc-22736).
pub fn begin_request(
    prepared: &PreparedWanI2vMemory,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    gen_core_memory_wan::validate_context(prepared, context)?;
    let request_contract = request_contract_for_mode(prepared, context.mode.as_key())?;
    let memory = request_contract.generation_memory(&context.selection);
    let mut config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        prepared.route.provider_id(),
        device.clone(),
        context.geometry,
        memory,
        false,
        if prepared.route == gen_core_memory_wan::WanI2vRoute::Ti2v5b {
            30
        } else {
            40
        },
        |_pid, edge, overlap| {
            if gen_core_memory_wan::DECODE_TILE_EDGES.contains(&edge)
                && gen_core_memory_wan::DECODE_OVERLAPS.contains(&overlap)
            {
                Ok(())
            } else {
                Err(gen_core::Error::Unsupported(
                    "Wan decode parameters crossed the sealed domain".to_owned(),
                ))
            }
        },
    )?;
    config.default_frames = context.geometry.frames;
    let active_guard = Arc::new(Mutex::new(ActiveEvidenceGuard::default()));
    let pending_evidence = Arc::new(Mutex::new(None::<String>));
    let prepared_for_validate = prepared.clone();
    let selection_for_validate = context.selection;
    let evidence_for_validate = context.evidence_revision.clone();
    let pending_for_validate = Arc::clone(&pending_evidence);
    config.set_request_validator(move |request| {
        let actual = gen_core_memory_wan::validate_request_evidence(
            &prepared_for_validate,
            request,
            &selection_for_validate,
            &evidence_for_validate,
        )?;
        *candle_gen::lock_recover(&pending_for_validate) = Some(actual);
        Ok(())
    });
    let guard_for_hook = Arc::clone(&active_guard);
    config.set_post_configure_hook(move |_request| {
        let actual = candle_gen::lock_recover(&pending_evidence)
            .take()
            .ok_or_else(|| {
                gen_core::Error::Unsupported("Wan active evidence missing before arm".to_owned())
            })?;
        candle_gen::lock_recover(&guard_for_hook).arm(actual)
    });
    Ok(Some(Box::new(
        candle_gen::request_scope::CandleRequestScopeCore::with_outcome_cleanup(
            config,
            move |_| {
                let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
                )
                .map_err(gen_core::Error::from);
                candle_gen::lock_recover(&active_guard).clear();
                sync
            },
        ),
    )))
}

fn route_lifetimes_for_prepared(
    route: gen_core_memory_wan::WanI2vRoute,
) -> Option<gen_core::ComponentLifetimes> {
    let residency = match route {
        gen_core_memory_wan::WanI2vRoute::Ti2v5b => crate::route_ti2v().structure.residency,
        gen_core_memory_wan::WanI2vRoute::T2v14b | gen_core_memory_wan::WanI2vRoute::I2v14b => {
            crate::wan14b::route_for_id(route.provider_id())
                .ok()?
                .structure
                .residency
        }
        gen_core_memory_wan::WanI2vRoute::Vace => crate::model_vace::route().structure.residency,
        gen_core_memory_wan::WanI2vRoute::VaceFun => {
            crate::model_vace_fun::route().structure.residency
        }
    };
    Some(gen_core::ComponentLifetimes::from_residency_surface(
        &residency,
    ))
}

pub fn prepare_execution(
    prepared: &PreparedWanI2vMemory,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    gen_core_memory_wan::validate_context(prepared, context)?;
    let request_contract = request_contract_for_mode(prepared, context.mode.as_key())?;
    let blocks = if prepared.route == gen_core_memory_wan::WanI2vRoute::Ti2v5b {
        30
    } else {
        40
    };
    let sync_device = device.clone();
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        prepared.route.provider_id(),
        device,
        &request_contract,
        context,
    )?
    .with_component_lifetimes(route_lifetimes_for_prepared(prepared.route))
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(blocks)?;
    let active_guard = Arc::new(Mutex::new(ActiveEvidenceGuard::default()));
    let prepared_for_apply = prepared.clone();
    let selection_for_apply = context.selection;
    let evidence_for_apply = context.evidence_revision.clone();
    let guard_for_apply = Arc::clone(&active_guard);
    let plan = plan.with_on_apply(move |_execution, request| {
        let actual = gen_core_memory_wan::validate_request_evidence(
            &prepared_for_apply,
            request,
            &selection_for_apply,
            &evidence_for_apply,
        )?;
        candle_gen::lock_recover(&guard_for_apply).arm(actual)
    });
    Ok(Some(plan.into_handle_with_action(move |_| {
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
        )
        .map_err(gen_core::Error::from);
        candle_gen::lock_recover(&active_guard).clear();
        sync
    })))
}

// ---------------------------------------------------------------------------------------------
// Registry surface for the two A14B routes (sc-22736, epic sc-22723 E1).
//
// The Candle sibling of `mlx-gen-wan`'s block, and the same gap it closes: before this story only
// `wan2_2_ti2v_5b` carried a `MemoryRegistration` on this lane, so the two A14B routes LOADED with
// a full memory receipt and yet resolved nothing at all before the weights existed.
// ---------------------------------------------------------------------------------------------

/// The isolated namespace [`gen_core_memory_wan::weights_free_calibration_fingerprint`] mints
/// in. A contract carrying it describes a load that never happened.
const WEIGHTS_FREE_INFIX: &str = "-weights-free-conformance-";

/// Whether `contract` is the weights-free registry fixture rather than a sealed production receipt.
fn weights_free(contract: &gen_core::MemoryProviderContract) -> bool {
    contract
        .calibration
        .as_ref()
        .is_some_and(|identity| identity.fingerprint.contains(WEIGHTS_FREE_INFIX))
}

fn a14b_route(provider_id: &str) -> gen_core::Result<gen_core_memory_wan::WanI2vRoute> {
    let route = gen_core_memory_wan::WanI2vRoute::for_provider(provider_id)?;
    if gen_core_memory_wan::a14b_public_mode_key(route).is_none() {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: not an A14B route"
        )));
    }
    Ok(route)
}

const A14B_SURFACE_SELECTORS: &[gen_core::MemoryContractSurfaceSelector] = &[
    gen_core::MemoryContractSurfaceSelector {
        tier: gen_core::MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Resident,
        load_shape: gen_core::LoadShape::EagerMaterialization,
    },
    gen_core::MemoryContractSurfaceSelector {
        tier: gen_core::MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: gen_core::LoadShape::EagerMaterialization,
    },
    gen_core::MemoryContractSurfaceSelector {
        tier: gen_core::MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Resident,
        load_shape: gen_core::LoadShape::EagerMaterialization,
    },
    gen_core::MemoryContractSurfaceSelector {
        tier: gen_core::MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: gen_core::LoadShape::EagerMaterialization,
    },
    gen_core::MemoryContractSurfaceSelector {
        tier: gen_core::MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Resident,
        load_shape: gen_core::LoadShape::EagerMaterialization,
    },
    gen_core::MemoryContractSurfaceSelector {
        tier: gen_core::MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: gen_core::LoadShape::EagerMaterialization,
    },
];

const A14B_FORMULA_VARIABLES: &[gen_core::MemoryFormulaVariable] = &[
    gen_core::MemoryFormulaVariable::AssetBytes,
    gen_core::MemoryFormulaVariable::OverlayBytes,
    gen_core::MemoryFormulaVariable::PixelCount,
    gen_core::MemoryFormulaVariable::FrameCount,
    gen_core::MemoryFormulaVariable::BatchCount,
];

const T2V_14B_DENSE_WEIGHTS_FREE_PIN: &[(&str, &str)] = &[(
    "bf16",
    "sc-22736-wan2-2-t2v-a14b-candle-dense-weights-free-conformance-v1",
)];

const I2V_14B_DENSE_WEIGHTS_FREE_PIN: &[(&str, &str)] = &[(
    "bf16",
    "sc-22736-wan2-2-i2v-a14b-candle-dense-weights-free-conformance-v1",
)];

fn a14b_memory_contract_spec(
    route_label: &'static str,
    dense_weights_free_pin: &'static [(&'static str, &'static str)],
) -> gen_core::RouteMemoryContractSpec {
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::Custom(A14B_SURFACE_SELECTORS),
        backend: gen_core::RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: gen_core::RouteCudaCapabilityMode::Disabled,
            host_to_device_block_materialization: gen_core::RouteCudaCapabilityMode::Disabled,
            window_conformance: gen_core::RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: gen_core_memory_wan::DECODE_TILE_EDGES,
            overlaps: gen_core_memory_wan::DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Missing,
        block_stack: gen_core::RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        resident_request_memory: gen_core::ResidentRequestMemory::ExplicitResident,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: A14B_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Template {
                template: "sc-22736-{route}-candle-{tier}-weights-free-conformance-v1",
                route_label,
                pins: dense_weights_free_pin,
            },
            production_default: gen_core::RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: true,
            required_precision: Some(gen_core::Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn t2v_14b_memory_contract_spec() -> gen_core::RouteMemoryContractSpec {
    a14b_memory_contract_spec("wan2-2-t2v-a14b", T2V_14B_DENSE_WEIGHTS_FREE_PIN)
}

pub(crate) fn i2v_14b_memory_contract_spec() -> gen_core::RouteMemoryContractSpec {
    a14b_memory_contract_spec("wan2-2-i2v-a14b", I2V_14B_DENSE_WEIGHTS_FREE_PIN)
}

pub(crate) fn a14b_snapshot_architecture(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    let Ok(route) = a14b_route(provider_id) else {
        return gen_core::MemoryArchitectureFacts::default();
    };
    if candle_gen::architecture_facts::snapshot_root(spec).is_some() {
        architecture_facts(route)
    } else {
        gen_core::MemoryArchitectureFacts::default()
    }
}

pub(crate) fn a14b_validate_load(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<()> {
    a14b_route(provider_id)?;
    if spec.resolved_route.as_deref() != Some(provider_id) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: load left the exact Wan I2V surface"
        )));
    }
    spec.validate_prepared_file_pins()?;
    spec.validate_load_shape_declaration()?;
    Ok(())
}

pub(crate) fn a14b_runtime_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    a14b_route(provider_id)?;
    let prepared = prepare(spec, provider_id)?;
    Ok(gen_core::RouteMemoryRuntimeFacts {
        asset_facts: prepared.contract.asset_facts,
        resident_components: Vec::new(),
        replace_resident_components: false,
        include_overlay_variable: None,
        calibration_override: Some(prepared.contract.calibration),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: Some(prepared.contract.architecture_facts),
        resolved_quant_override: None,
    })
}

fn a14b_contract(
    spec: &LoadSpec,
    provider_id: &'static str,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    crate::wan14b::route_for_id(provider_id)?.memory_contract_for_route(spec)
}

fn a14b_tier(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    provider_id: &'static str,
) -> gen_core::Result<gen_core::MemoryNumericTier> {
    if weights_free(contract) {
        gen_core_memory_wan::spec_numeric_tier(spec, WanI2vBackend::Candle)
    } else {
        Ok(prepare(spec, provider_id)?.tier)
    }
}

fn a14b_safety_check(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &MemoryRunContext,
    provider_id: &'static str,
) -> MemorySafetyDecision {
    let decision = if weights_free(contract) {
        gen_core_memory_wan::validate_weights_free_context(
            provider_id,
            WanI2vBackend::Candle,
            spec,
            contract,
            context,
        )
    } else {
        prepare(spec, provider_id)
            .and_then(|prepared| gen_core_memory_wan::validate_context(&prepared, context))
    };
    MemorySafetyDecision::from_validation(decision)
}

fn a14b_valid_fixtures(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    strategy: MemoryStrategy,
    provider_id: &'static str,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
    let route = a14b_route(provider_id)?;
    if !matches!(
        contract
            .capability(strategy)
            .map(|capability| &capability.support),
        Some(gen_core::MemoryStrategySupport::Implemented)
    ) {
        return Ok(Vec::new());
    }
    let tier = a14b_tier(spec, contract, provider_id)?;
    let mode_key =
        gen_core_memory_wan::a14b_public_mode_key(route).expect("a14b_route admitted it");
    let reference_count = u32::from(route == gen_core_memory_wan::WanI2vRoute::I2v14b);
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        tier,
        gen_core::MemoryBehaviorRoute {
            mode: gen_core::MemoryMode::Other(mode_key.to_owned()),
            reference_count,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    let (width, height, frames) = gen_core_memory_wan::A14B_FIXTURE_GEOMETRY;
    context.geometry.width = width;
    context.geometry.height = height;
    context.geometry.frames = frames;
    if contract.engages(strategy, MemoryStrategy::BoundedDecode) {
        context.selection.parameters.decode_tile_edge =
            gen_core_memory_wan::DECODE_TILE_EDGES.first().copied();
        context.selection.parameters.decode_overlap =
            gen_core_memory_wan::DECODE_OVERLAPS.first().copied();
    }
    contract.validate_selection(&context.selection)?;
    let mut fixture = gen_core::MemoryBehaviorFixture::new(context);
    fixture.request.prompt = format!("weights-free Candle {provider_id} memory behavior");
    Ok(vec![fixture])
}

fn a14b_begin_request(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &MemoryRunContext,
    provider_id: &'static str,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    if !weights_free(contract) {
        let prepared = prepare(spec, provider_id)?;
        return begin_request(&prepared, Device::Cpu, context);
    }
    gen_core_memory_wan::validate_weights_free_context(
        provider_id,
        WanI2vBackend::Candle,
        spec,
        contract,
        context,
    )?;
    let route = a14b_route(provider_id)?;
    let mut config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        provider_id,
        // The weights-free seam never touches an accelerator, exactly as the TI2V-5B registration's
        // `registered_begin_request` does not.
        Device::Cpu,
        context.geometry,
        contract.generation_memory(&context.selection),
        false,
        // ONE expert's depth, read off the same preset `architecture_facts` publishes.
        architecture_facts(route)
            .transformer_blocks
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!("{provider_id}: undeclared trunk depth"))
            })?
            .try_into()
            .map_err(|_| {
                gen_core::Error::Unsupported(format!("{provider_id}: trunk depth exceeds usize"))
            })?,
        |_pid, edge, overlap| {
            if gen_core_memory_wan::DECODE_TILE_EDGES.contains(&edge)
                && gen_core_memory_wan::DECODE_OVERLAPS.contains(&overlap)
            {
                Ok(())
            } else {
                Err(gen_core::Error::Unsupported(
                    "Wan decode parameters crossed the sealed domain".to_owned(),
                ))
            }
        },
    )?;
    config.default_frames = context.geometry.frames;
    Ok(Some(Box::new(
        candle_gen::request_scope::CandleRequestScopeCore::new(config),
    )))
}

fn a14b_prepare_execution(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &MemoryRunContext,
    provider_id: &'static str,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if !weights_free(contract) {
        let prepared = prepare(spec, provider_id)?;
        return prepare_execution(&prepared, Device::Cpu, context);
    }
    gen_core_memory_wan::validate_weights_free_context(
        provider_id,
        WanI2vBackend::Candle,
        spec,
        contract,
        context,
    )?;
    let route = a14b_route(provider_id)?;
    let blocks = architecture_facts(route)
        .transformer_blocks
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!("{provider_id}: undeclared trunk depth"))
        })?
        .try_into()
        .map_err(|_| {
            gen_core::Error::Unsupported(format!("{provider_id}: trunk depth exceeds usize"))
        })?;
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        provider_id,
        Device::Cpu,
        contract,
        context,
    )?
    .with_component_lifetimes(route_lifetimes_for_prepared(route))
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(blocks)?;
    Ok(Some(plan.into_handle_with_action(|_| {
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(Device::Cpu),
        )
        .map_err(gen_core::Error::from)
    })))
}

macro_rules! a14b_registration {
    ($module:ident, $provider:path) => {
        /// Pre-load memory-strategy surface for one A14B route (sc-22736).
        pub mod $module {
            use super::*;

            fn contract(spec: &LoadSpec) -> gen_core::Result<gen_core::MemoryProviderContract> {
                super::a14b_contract(spec, $provider)
            }

            fn safety_check(
                spec: &LoadSpec,
                contract: &gen_core::MemoryProviderContract,
                context: &MemoryRunContext,
            ) -> MemorySafetyDecision {
                super::a14b_safety_check(spec, contract, context, $provider)
            }

            fn valid_fixtures(
                spec: &LoadSpec,
                contract: &gen_core::MemoryProviderContract,
                strategy: MemoryStrategy,
            ) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
                super::a14b_valid_fixtures(spec, contract, strategy, $provider)
            }

            fn begin(
                spec: &LoadSpec,
                contract: &gen_core::MemoryProviderContract,
                context: &MemoryRunContext,
            ) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
                super::a14b_begin_request(spec, contract, context, $provider)
            }

            fn prepare_exec(
                spec: &LoadSpec,
                contract: &gen_core::MemoryProviderContract,
                context: &MemoryRunContext,
            ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
                super::a14b_prepare_execution(spec, contract, context, $provider)
            }

            pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration =
                gen_core::MemoryRegistration {
                    provider_id: $provider,
                    contract,
                    safety_check,
                };

            pub const MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
                gen_core::MemoryBehaviorRegistration {
                    provider_id: $provider,
                    valid_fixtures,
                    begin_request: begin,
                };

            pub const fn memory_execution() -> gen_core::MemoryExecutionRegistration {
                gen_core::MemoryExecutionRegistration {
                    provider_id: $provider,
                    valid_fixtures,
                    prepare_execution: prepare_exec,
                }
            }
        }
    };
}

a14b_registration!(t2v_14b, crate::config::MODEL_ID_T2V_14B);
a14b_registration!(i2v_14b, crate::config::MODEL_ID_I2V_14B);

pub fn selected_strategy(request: &GenerationRequest) -> Option<MemoryStrategy> {
    request.memory.map(|memory| {
        if memory.tile_vae_decode {
            MemoryStrategy::BoundedDecode
        } else if memory.stage_residency {
            MemoryStrategy::StagedResidency
        } else {
            MemoryStrategy::Resident
        }
    })
}

/// Resolve the actual component-residency policy for this request.
///
/// SceneWorks loads Candle Wan with `Sequential` because that is the conservative historical
/// default. An admitted Resident rung is represented by an explicit all-disabled memory block, so
/// it must override that load default and use the cached resident renderer. Staged and the
/// cumulative BoundedDecode rung keep the sequential renderer. An unadmitted request has no memory
/// block and therefore preserves the load-time policy.
///
/// The rung→policy mapping itself is **not** restated here: it is
/// [`gen_core_memory_wan::load_policy_for_selection`], the shared declaration both backends
/// read. A hand-written `match` on the memory block drifted from it — `stage_residency` was routed
/// to `Sequential` but `tile_vae_decode` fell through to the `Resident` arm, so an admitted
/// BoundedDecode request ran the resident renderer while the doc above and the shared declaration
/// both said sequential.
pub fn selected_offload_policy(
    loaded: OffloadPolicy,
    explicit_resident: bool,
    request: &GenerationRequest,
) -> OffloadPolicy {
    let Some(strategy) = selected_strategy(request) else {
        return loaded;
    };
    match gen_core_memory_wan::load_policy_for_selection(strategy) {
        OffloadPolicy::Sequential => OffloadPolicy::Sequential,
        // The shared declaration says this rung is resident; only an explicitly admitted Resident
        // route may override the conservative load default to say so.
        OffloadPolicy::Resident if explicit_resident => OffloadPolicy::Resident,
        OffloadPolicy::Resident => loaded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a14b_surface_has_no_axes_until_snapshot_admission() {
        use gen_core_memory_wan::WanI2vRoute;

        let missing = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(gen_core::WeightsSource::Dir(missing.path().join("missing")));
        for route in [WanI2vRoute::T2v14b, WanI2vRoute::I2v14b] {
            let surface = crate::wan14b::route_for_id(route.provider_id())
                .unwrap()
                .weights_free_memory_contract(&spec)
                .unwrap();
            assert_eq!(
                surface.architecture_facts,
                gen_core::MemoryArchitectureFacts::default()
            );
            assert!(a14b_contract(&spec, route.provider_id()).is_err());

            let snapshot = tempfile::tempdir().unwrap();
            let admitted = gen_core_testkit::wan_i2v::write_candle_snapshot(snapshot.path(), route);
            let contract = a14b_contract(&admitted, route.provider_id()).unwrap();
            assert_eq!(contract.architecture_facts, architecture_facts(route));
            assert!(contract.architecture_facts.has_declared_architecture_axis());
        }
    }

    /// AC (SC-22662, review follow-up): the Candle I2V routes publish their own trunk and VAE axes
    /// rather than `MemoryArchitectureFacts::default()`. `gen_core_memory_wan` has no model
    /// config, so its shared contract can only publish the empty default; this crate overlays the
    /// geometry its loader instantiates.
    ///
    /// The scale pair is asserted against each route's assigned VAE tiling rather than against
    /// literals, so a VAE reassignment cannot leave the published axes describing the old
    /// autoencoder.
    /// Feature-end review (SC-22667, blocker): the contract a **loaded** generator publishes is the
    /// sealed `prepared.contract`, and `gen_core_memory_wan` can only seal the empty default
    /// axes into it. Every route's `prepare` must therefore hand back a receipt whose contract
    /// already carries this crate's facts — the per-request overlay in `request_contract_for_mode`
    /// is not enough, because `Generator::memory_strategy_contract()` never goes through it.
    ///
    /// Mutation that fails this: `prepare` returning `PreparedWanI2vMemory::prepare(..)` unstamped
    /// (the shape under review) — every route then publishes `is_empty()` facts.
    #[test]
    fn the_sealed_contract_every_loaded_route_publishes_carries_the_trunk_and_vae_axes() {
        use gen_core_memory_wan::WanI2vRoute;

        for route in [
            WanI2vRoute::Ti2v5b,
            WanI2vRoute::I2v14b,
            WanI2vRoute::Vace,
            WanI2vRoute::VaceFun,
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let spec = gen_core_testkit::wan_i2v::write_candle_snapshot(tmp.path(), route);
            let prepared = prepare(&spec, route.provider_id())
                .unwrap_or_else(|error| panic!("{}: {error}", route.provider_id()));
            let sealed = &prepared.contract;
            assert_eq!(
                sealed.architecture_facts,
                architecture_facts(route),
                "{}: the sealed contract must publish this crate's axes",
                route.provider_id()
            );
            assert!(
                sealed.architecture_facts.has_declared_architecture_axis(),
                "{}: a loaded route must not publish the backend-neutral empty default",
                route.provider_id()
            );
            gen_core_testkit::assert_memory_contract_facts_conform(sealed);
            // The per-request overlay agrees with the seal: neither path may drift from the other.
            let mode = match route {
                WanI2vRoute::Vace => "extend_clip",
                _ => "image_to_video",
            };
            assert_eq!(
                request_contract_for_mode(&prepared, mode)
                    .unwrap()
                    .architecture_facts,
                sealed.architecture_facts
            );
        }
    }

    #[test]
    fn every_i2v_route_publishes_its_trunk_and_vae_axes() {
        use gen_core_memory_wan::WanI2vRoute;

        let ti2v = architecture_facts(WanI2vRoute::Ti2v5b);
        assert_eq!(
            ti2v,
            gen_core::MemoryArchitectureFacts {
                attention_heads: Some(24),
                head_dim: Some(128),
                transformer_blocks: Some(30),
                patch_size: Some(2),
                latent_channels: Some(48),
                vae_spatial_scale: Some(16),
                vae_temporal_scale: Some(4),
                activation_dtype_width: Some(2),
            }
        );
        assert_eq!(
            (ti2v.vae_spatial_scale, ti2v.vae_temporal_scale),
            (
                Some(crate::WAN_Z48_VAE_TILING.spatial_scale as u32),
                Some(crate::WAN_Z48_VAE_TILING.temporal_scale as u32)
            )
        );

        for route in [WanI2vRoute::I2v14b, WanI2vRoute::Vace, WanI2vRoute::VaceFun] {
            let facts = architecture_facts(route);
            assert_eq!(
                facts,
                gen_core::MemoryArchitectureFacts {
                    attention_heads: Some(40),
                    head_dim: Some(128),
                    // ONE expert's depth: a denoise step traverses one expert, never both.
                    transformer_blocks: Some(40),
                    patch_size: Some(2),
                    latent_channels: Some(16),
                    vae_spatial_scale: Some(8),
                    vae_temporal_scale: Some(4),
                    activation_dtype_width: Some(2),
                },
                "{} architecture facts",
                route.provider_id()
            );
            assert_eq!(
                (facts.vae_spatial_scale, facts.vae_temporal_scale),
                (
                    Some(crate::WAN_Z16_VAE_TILING.spatial_scale as u32),
                    Some(crate::WAN_Z16_VAE_TILING.temporal_scale as u32)
                )
            );
            assert!(facts.has_declared_architecture_axis());
            assert_ne!(facts, gen_core::MemoryArchitectureFacts::default());
        }
    }

    #[test]
    fn active_first_last_receipt_clears_on_finish_and_drop() {
        ACTIVE_EVIDENCE.with(|active| *active.borrow_mut() = None);
        {
            let mut guard = ActiveEvidenceGuard::default();
            guard.arm("flf-finish".to_owned()).unwrap();
            assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_some()));
            guard.clear();
            assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_none()));
        }
        {
            let mut guard = ActiveEvidenceGuard::default();
            guard.arm("flf-cancel-or-error".to_owned()).unwrap();
        }
        assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_none()));

        let panic = std::panic::catch_unwind(|| {
            let mut guard = ActiveEvidenceGuard::default();
            guard.arm("replace-person-panic".to_owned()).unwrap();
            panic!("exercise request panic cleanup");
        });
        assert!(panic.is_err());
        assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_none()));
    }

    #[test]
    fn selected_resident_and_staged_policies_are_operationally_distinct_and_truthful() {
        let mut resident = GenerationRequest {
            memory: Some(gen_core::GenerationMemory::default()),
            ..Default::default()
        };
        assert_eq!(selected_strategy(&resident), Some(MemoryStrategy::Resident));
        assert_eq!(
            selected_offload_policy(OffloadPolicy::Sequential, true, &resident),
            OffloadPolicy::Resident,
            "an explicit Resident rung must override the production Sequential load default"
        );

        resident.memory = Some(gen_core::GenerationMemory {
            stage_residency: true,
            ..Default::default()
        });
        assert_eq!(
            selected_strategy(&resident),
            Some(MemoryStrategy::StagedResidency)
        );
        assert_eq!(
            selected_offload_policy(OffloadPolicy::Sequential, true, &resident),
            OffloadPolicy::Sequential
        );

        resident.memory = Some(gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(gen_core_memory_wan::DECODE_TILE_EDGES[0]),
            decode_overlap: Some(gen_core_memory_wan::DECODE_OVERLAPS[0]),
            ..Default::default()
        });
        assert_eq!(
            selected_strategy(&resident),
            Some(MemoryStrategy::BoundedDecode)
        );
        assert_eq!(
            selected_offload_policy(OffloadPolicy::Sequential, true, &resident),
            OffloadPolicy::Sequential,
            "the cumulative BoundedDecode rung keeps the sequential renderer even on an explicitly \
             Resident-capable route — it must not inherit the Resident override"
        );
        assert_eq!(
            selected_offload_policy(OffloadPolicy::Resident, true, &resident),
            OffloadPolicy::Sequential,
            "BoundedDecode overrides a Resident load default rather than preserving it"
        );
        for strategy in MemoryStrategy::ALL {
            let memory = match strategy {
                MemoryStrategy::Resident => gen_core::GenerationMemory::default(),
                MemoryStrategy::StagedResidency => gen_core::GenerationMemory {
                    stage_residency: true,
                    ..Default::default()
                },
                MemoryStrategy::BoundedDecode => gen_core::GenerationMemory {
                    tile_vae_decode: true,
                    ..Default::default()
                },
                // Wan declares these rungs Missing; `selected_strategy` cannot report them.
                MemoryStrategy::BoundedAttention | MemoryStrategy::BoundedTransformerResidency => {
                    continue
                }
            };
            let request = GenerationRequest {
                memory: Some(memory),
                ..Default::default()
            };
            assert_eq!(
                selected_offload_policy(OffloadPolicy::Sequential, true, &request),
                gen_core_memory_wan::load_policy_for_selection(strategy),
                "{strategy:?} must agree with the shared rung -> load-policy declaration"
            );
        }

        resident.memory = None;
        assert_eq!(selected_strategy(&resident), None);
        assert_eq!(
            selected_offload_policy(OffloadPolicy::Sequential, true, &resident),
            OffloadPolicy::Sequential,
            "an unadmitted request must preserve the load policy instead of claiming Resident"
        );

        resident.memory = Some(gen_core::GenerationMemory::default());
        assert_eq!(
            selected_offload_policy(OffloadPolicy::Sequential, false, &resident),
            OffloadPolicy::Sequential,
            "a provider whose contract preserves load defaults must not inherit Wan I2V's override"
        );
    }

    #[test]
    fn a14b_prepare_execution_checks_lifetimes_and_evidence_cleanup() {
        use gen_core_memory_wan::WanI2vRoute;

        ACTIVE_EVIDENCE.with(|active| *active.borrow_mut() = None);
        let tmp = tempfile::tempdir().unwrap();
        let spec =
            gen_core_testkit::wan_i2v::write_candle_snapshot(tmp.path(), WanI2vRoute::T2v14b);
        let prepared = prepare(&spec, WanI2vRoute::T2v14b.provider_id()).unwrap();
        let make_fixture = || {
            let mut fixture = a14b_valid_fixtures(
                &spec,
                &prepared.contract,
                MemoryStrategy::BoundedDecode,
                WanI2vRoute::T2v14b.provider_id(),
            )
            .unwrap()
            .remove(0);
            fixture.request.prompt = "hold the source motion".to_owned();
            fixture.request.video_mode = Some("text_to_video".into());
            fixture.request.fps = Some(gen_core_memory_wan::A14B_PUBLIC_FPS);
            fixture.request.steps = Some(50);
            fixture.request.seed = Some(29);
            let mode_contract =
                request_contract_for_mode(&prepared, fixture.context.mode.as_key()).unwrap();
            fixture.request.memory = mode_contract.generation_memory(&fixture.context.selection);
            fixture.context.overlay = Some(prepared.adapter_identity.clone());
            fixture.context.evidence_revision =
                request_evidence_revision(&prepared, &fixture.request).unwrap();
            fixture
        };
        let mut fixture = make_fixture();
        let mut handle = prepare_execution(&prepared, Device::Cpu, &fixture.context)
            .unwrap()
            .unwrap();
        assert!(handle.execution().component_lifetimes.is_some());
        handle.apply_to_request(&mut fixture.request).unwrap();
        assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_some()));
        validate_active_request(&prepared, &fixture.request).unwrap();
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_none()));

        // Drop cleanup clears ACTIVE_EVIDENCE if finish is skipped.
        {
            let mut fixture2 = make_fixture();
            let mut drop_handle = prepare_execution(&prepared, Device::Cpu, &fixture2.context)
                .unwrap()
                .unwrap();
            drop_handle.apply_to_request(&mut fixture2.request).unwrap();
            assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_some()));
        }
        assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_none()));

        // Weights-free A14B execution registrations validate cleanly.
        let mut errors = Vec::new();
        for (route, reg, exec_reg) in [
            (
                crate::wan14b::route_for_id(crate::config::MODEL_ID_T2V_14B).unwrap(),
                t2v_14b::MEMORY_REGISTRATION,
                t2v_14b::memory_execution(),
            ),
            (
                crate::wan14b::route_for_id(crate::config::MODEL_ID_I2V_14B).unwrap(),
                i2v_14b::MEMORY_REGISTRATION,
                i2v_14b::memory_execution(),
            ),
        ] {
            gen_core_testkit::check_memory_execution_registration(
                &reg,
                Some(&route),
                Some(&exec_reg),
                &spec,
                &mut errors,
            );
        }
        assert!(errors.is_empty(), "{errors:#?}");
    }
}
