//! Provider-owned MLX lifecycle for the structurally admitted Wan2.2 I2V routes.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use mlx_gen::gen_core::{
    self, ComponentLifetimes, GenerationRequest, LoadSpec, MemoryFormulaVariable, MemoryRunContext,
    MemoryRunHandle, MemorySafetyDecision, MemoryStrategy, Precision, ResidentRequestMemory,
};

pub use gen_core_memory_wan::{PreparedWanI2vMemory, WanI2vBackend};

pub fn prepare_load_spec(spec: &mut LoadSpec, provider_id: &str) -> gen_core::Result<()> {
    gen_core_memory_wan::prepare_load_spec(spec, WanI2vBackend::Mlx, provider_id)
}

/// Seal the MLX receipt for `provider_id` and stamp this crate's architecture axes onto it.
///
/// The sealed `prepared.contract` is exactly what every Wan I2V generator returns from
/// `Generator::memory_strategy_contract()`, so the axes must be stamped here rather than only on
/// the per-request contract [`request_contract_for_mode`] builds — otherwise the loaded path
/// publishes `gen_core_memory_wan`'s empty default (epic SC-22657, E2). The axes are read
/// from the sealed root's own config, the same parse the loader runs.
pub fn prepare(spec: &LoadSpec, provider_id: &str) -> gen_core::Result<PreparedWanI2vMemory> {
    let prepared = PreparedWanI2vMemory::prepare(spec, WanI2vBackend::Mlx, provider_id)?;
    let facts = architecture_facts(prepared.route, Some(prepared.root()));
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
    armed_evidence: Option<String>,
}

impl ActiveEvidenceGuard {
    fn arm(&mut self, evidence: String) -> gen_core::Result<()> {
        if let Some(armed) = &self.armed_evidence {
            if armed == &evidence {
                return ACTIVE_EVIDENCE.with(|active| {
                    if active.borrow().as_deref() == Some(armed.as_str()) {
                        Ok(())
                    } else {
                        Err(gen_core::Error::Unsupported(
                            "another Wan video request is active on this thread".to_owned(),
                        ))
                    }
                });
            }
            return Err(gen_core::Error::Unsupported(
                "another Wan video request is active on this thread".to_owned(),
            ));
        }
        ACTIVE_EVIDENCE.with(|active| {
            if active.borrow().is_some() {
                return Err(gen_core::Error::Unsupported(
                    "another Wan video request is active on this thread".to_owned(),
                ));
            }
            *active.borrow_mut() = Some(evidence.clone());
            Ok(())
        })?;
        self.armed_evidence = Some(evidence);
        Ok(())
    }

    fn clear(&mut self) {
        if self.armed_evidence.take().is_some() {
            ACTIVE_EVIDENCE.with(|active| *active.borrow_mut() = None);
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
    request.memory.is_some_and(|memory| {
        memory.stage_residency || memory.chunk_attention || memory.stream_transformer_blocks
    })
}

/// Resolve ladder rung 3's [`mlx_gen::attention::AttentionBudget`] from the request's memory
/// carrier (`SW-7440`). Returns [`AttentionBudget::UNBOUNDED`] when chunked attention is not
/// requested.
pub(crate) fn attention_budget_from_request(
    request: &GenerationRequest,
) -> mlx_gen::Result<mlx_gen::attention::AttentionBudget> {
    let Some(memory) = request.memory else {
        return Ok(mlx_gen::attention::AttentionBudget::UNBOUNDED);
    };
    if !memory.chunk_attention {
        if memory.attention_chunk_size.is_some() {
            return Err(mlx_gen::Error::Unsupported(
                "Wan attention_chunk_size requires chunk_attention".to_owned(),
            ));
        }
        return Ok(mlx_gen::attention::AttentionBudget::UNBOUNDED);
    }
    let size = memory
        .attention_chunk_size
        .unwrap_or(gen_core_memory_wan::ATTENTION_CHUNK_SIZES[0]);
    if !gen_core_memory_wan::ATTENTION_CHUNK_SIZES.contains(&size) {
        return Err(mlx_gen::Error::Unsupported(format!(
            "Wan attention_chunk_size {size} is outside {:?}",
            gen_core_memory_wan::ATTENTION_CHUNK_SIZES
        )));
    }
    Ok(mlx_gen::attention::AttentionBudget::from_score_elements(
        u64::from(size),
        true,
    ))
}

/// Resolve ladder rung 4's transformer block window size from the request's memory carrier
/// (`SW-7440`). Returns `Ok(None)` when block streaming is not requested.
pub(crate) fn transformer_window_from_request(
    request: &GenerationRequest,
) -> mlx_gen::Result<Option<usize>> {
    let Some(memory) = request.memory else {
        return Ok(None);
    };
    if !memory.stream_transformer_blocks {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(mlx_gen::Error::Unsupported(
                "Wan transformer window parameters require stream_transformer_blocks".to_owned(),
            ));
        }
        return Ok(None);
    }
    if let Some(comp) = memory.transformer_window_component {
        if !gen_core_memory_wan::TRANSFORMER_WINDOW_COMPONENTS.contains(&comp) {
            return Err(mlx_gen::Error::Unsupported(format!(
                "Wan transformer_window_component {comp:?} is outside {:?}",
                gen_core_memory_wan::TRANSFORMER_WINDOW_COMPONENTS
            )));
        }
    }
    let window = memory
        .transformer_window_size
        .unwrap_or(gen_core_memory_wan::TRANSFORMER_WINDOW_SIZES[0]);
    if !gen_core_memory_wan::TRANSFORMER_WINDOW_SIZES.contains(&window) {
        return Err(mlx_gen::Error::Unsupported(format!(
            "Wan transformer_window_size {window} is outside {:?}",
            gen_core_memory_wan::TRANSFORMER_WINDOW_SIZES
        )));
    }
    Ok(Some(window as usize))
}

/// The configured request may stage a normally resident load. Generation and both
/// memory guards must account for the expert residency this request will actually use.
pub(crate) fn effective_offload(
    load: gen_core::OffloadPolicy,
    request: &GenerationRequest,
) -> gen_core::OffloadPolicy {
    if staged(request) {
        gen_core::OffloadPolicy::Sequential
    } else {
        load
    }
}

pub fn decode_tiling(
    request: &GenerationRequest,
    width: u32,
    height: u32,
    frames: u32,
) -> mlx_gen::Result<Option<mlx_gen::TilingConfig>> {
    let Some(memory) = request.memory else {
        return crate::pipeline::auto_tiling_budgeted(
            height as i32,
            width as i32,
            frames as i32,
            true,
        );
    };
    let _ = attention_budget_from_request(request)?;
    let _ = transformer_window_from_request(request)?;
    if !memory.tile_vae_decode {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(mlx_gen::Error::Unsupported(
                "Wan decode parameters require BoundedDecode".to_owned(),
            ));
        }
        return crate::pipeline::auto_tiling_budgeted(
            height as i32,
            width as i32,
            frames as i32,
            true,
        );
    }
    mlx_gen::request_scope::explicit_decode_tiling_with_law(
        "wan_i2v",
        &gen_core::WAN_VAE16_TILING_LAW,
        Some(memory),
        gen_core_memory_wan::DECODE_TILE_EDGES,
        gen_core_memory_wan::DECODE_OVERLAPS,
        |_, _| Ok(()),
    )
}

pub fn safety_check(
    prepared: &PreparedWanI2vMemory,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    MemorySafetyDecision::from_validation(gen_core_memory_wan::validate_context(prepared, context))
}

pub(crate) fn wan_component_lifetimes(provider_id: &str) -> gen_core::Result<ComponentLifetimes> {
    let surface = match provider_id {
        crate::model::MODEL_ID => crate::model::route_ti2v().structure.residency,
        crate::model::MODEL_ID_T2V_14B => crate::model::route_t2v_14b().structure.residency,
        crate::model::MODEL_ID_I2V_14B => crate::model::route_i2v_14b().structure.residency,
        crate::model_vace::MODEL_ID_VACE => crate::model_vace::route_vace().structure.residency,
        crate::model_vace::MODEL_ID_VACE_FUN => {
            crate::model_vace::route_vace_fun().structure.residency
        }
        other => {
            return Err(gen_core::Error::Unsupported(format!(
                "{other}: unknown Wan route for R1 component lifetimes"
            )));
        }
    };
    Ok(ComponentLifetimes::from_residency_surface(&surface))
}

/// The trunk and autoencoder geometry each Wan I2V route actually runs (epic SC-22657, E2).
///
/// `gen_core_memory_wan` builds one shared contract for all four routes and publishes
/// [`gen_core::MemoryArchitectureFacts::default`] there, because it is backend-neutral and holds no
/// model config. This crate does: the routes are the same two Wan trunks the rest of the crate is
/// built from, so the axes are read off the same presets rather than restated as literals.
///
/// `Ti2v5b` is the dense 5B over the z48 autoencoder; the three 14B routes — plain I2V, VACE and
/// VACE-Fun — are the A14B trunk over the z16 one. VACE's extra control channels do not move any
/// axis here: `vace_in_channels` widens the *control* latent the trunk concatenates, while
/// `vae_z_dim` is what the autoencoder itself produces and consumes.
///
/// `transformer_blocks` is ONE expert's depth on the dual-expert 14B routes, exactly as the
/// preset's `num_layers` states it: a denoise step traverses the low-noise expert or the high-noise
/// one, never both.
///
/// When `root` names the sealed snapshot directory this re-runs the **loader's own parse** for the
/// route — `WanModelConfig::from_model_dir` for TI2V-5B and I2V-14B,
/// `WanVaceConfig::from_model_dir` / `vace_fun_from_model_dir` for the two VACE routes — so the
/// published axes are the snapshot's rather than the preset's. A snapshot that ships no native
/// `config.json` on the two plain routes publishes the route preset: `from_model_dir` would
/// otherwise silently fall back to the TI2V-5B preset for a 14B root, which the 14B loader rejects
/// rather than runs. Without a root (the weights-free surface) the preset is what the loader would
/// start from anyway.
pub fn architecture_facts(
    route: gen_core_memory_wan::WanI2vRoute,
    root: Option<&std::path::Path>,
) -> gen_core::MemoryArchitectureFacts {
    let wan = loader_config(route, root);
    let (_, patch_h, patch_w) = wan.patch_size;
    let (temporal_stride, spatial_stride, _) = wan.vae_stride;
    gen_core::MemoryArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(wan.num_heads),
        // The exactness-gated helper, NOT `axis(wan.head_dim())` (SC-22667): `head_dim()` is a
        // plain `dim / num_heads`, which rounds a non-uniform stack into a fabricated width and
        // panics on a `"num_heads": 0` snapshot key before `axis` can decline it.
        head_dim: mlx_gen::architecture_facts::head_dim(wan.dim, wan.num_heads),
        transformer_blocks: mlx_gen::architecture_facts::axis(wan.num_layers),
        // A single scalar can only describe a square patch; an anisotropic one has no honest value.
        patch_size: (patch_h == patch_w)
            .then(|| mlx_gen::architecture_facts::axis(patch_h))
            .flatten(),
        latent_channels: mlx_gen::architecture_facts::axis(wan.vae_z_dim),
        vae_spatial_scale: mlx_gen::architecture_facts::axis(spatial_stride),
        vae_temporal_scale: mlx_gen::architecture_facts::axis(temporal_stride),
        // gen-core documents `activation_dtype_width` as the DENOISE-phase width, explicitly not a
        // per-component byte fact, so the f32 autoencoder and the f32 UMT5-XXL activations do NOT
        // widen it. Wan is bf16-native: every denoise matmul runs bf16 over an f32 residual stream.
        activation_dtype_width: Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH),
        attention_score_budget_elements: None,
    }
}

/// The trunk config the loader for `route` builds from `root`, or the route preset without one.
fn loader_config(
    route: gen_core_memory_wan::WanI2vRoute,
    root: Option<&std::path::Path>,
) -> crate::config::WanModelConfig {
    use gen_core_memory_wan::WanI2vRoute;

    let preset = match route {
        WanI2vRoute::Ti2v5b => crate::config::WanModelConfig::wan22_ti2v_5b(),
        // The A14B trunk shape is one preset; `wan22_t2v_14b` and `wan22_i2v_14b` differ only in
        // `model_type` and `in_dim`, and the axes this publishes are shared. A materialized root
        // below overlays the snapshot's own `config.json` anyway.
        WanI2vRoute::T2v14b => crate::config::WanModelConfig::wan22_t2v_14b(),
        WanI2vRoute::I2v14b | WanI2vRoute::Vace | WanI2vRoute::VaceFun => {
            crate::config::WanModelConfig::wan22_i2v_14b()
        }
    };
    let Some(root) = root.filter(|root| root.is_dir()) else {
        return preset;
    };
    let parsed = match route {
        // `model.rs`: `WanModelConfig::from_model_dir(&root)`. Its absent-file fallback is the
        // TI2V-5B preset regardless of route, so only an actually-present `config.json` counts.
        WanI2vRoute::Ti2v5b | WanI2vRoute::T2v14b | WanI2vRoute::I2v14b => root
            .join("config.json")
            .is_file()
            .then(|| crate::config::WanModelConfig::from_model_dir(root).ok())
            .flatten(),
        // `model_vace.rs`: the diffusers `transformer/config.json`, else the native `config.json`.
        WanI2vRoute::Vace => crate::config::WanVaceConfig::from_model_dir(root)
            .ok()
            .map(|vace| vace.base),
        WanI2vRoute::VaceFun => crate::config::WanVaceConfig::vace_fun_from_model_dir(root)
            .ok()
            .map(|vace| vace.base),
    };
    parsed.unwrap_or(preset)
}

/// The per-request contract for one public mode, with this crate's architecture axes published over
/// the backend-neutral default `gen_core_memory_wan` can only supply.
pub fn request_contract_for_mode(
    prepared: &PreparedWanI2vMemory,
    mode: &str,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    let mut contract = gen_core_memory_wan::contract_for_mode_key(prepared, mode)?;
    contract.architecture_facts = architecture_facts(prepared.route, Some(prepared.root()));
    Ok(contract)
}

fn prepare_execution_with_cleanup(
    prepared: &PreparedWanI2vMemory,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    gen_core_memory_wan::validate_context(prepared, context)?;
    let request_contract = request_contract_for_mode(prepared, context.mode.as_key())?;
    let blocks = if prepared.route == gen_core_memory_wan::WanI2vRoute::Ti2v5b {
        30
    } else {
        40
    };
    let lifetimes = wan_component_lifetimes(prepared.route.provider_id())?;
    let mut plan = mlx_gen::request_scope::MlxExecutionPlan::from_contract(
        prepared.route.provider_id(),
        &request_contract,
        context,
    )?
    .with_component_lifetimes(Some(lifetimes))
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(blocks)?;
    plan.execution.load_shape = prepared.contract.load_shape;
    plan.authorize_selected_geometry_decode(&request_contract, context)?;

    let guard_apply = Arc::new(Mutex::new(ActiveEvidenceGuard::default()));
    let guard_finish = Arc::clone(&guard_apply);
    let prepared_apply = prepared.clone();
    let selection = context.selection;
    let evidence_revision = context.evidence_revision.clone();
    Ok(Some(plan.into_handle_with_hooks(
        move |_exec, request| {
            let actual = gen_core_memory_wan::validate_request_evidence(
                &prepared_apply,
                request,
                &selection,
                &evidence_revision,
            )?;
            let mut active = guard_apply
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active.arm(actual)
        },
        move |_outcome| {
            let device = mlx_gen::request_scope::run_mlx_cleanup(cleanup);
            let mut active = guard_finish
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active.clear();
            device
        },
    )))
}

/// The execution handle owns a CLONE of the receipt and binds TLS request-evidence identity via
/// [`mlx_gen::request_scope::MlxExecutionGuard`] (`SW-7014`).
pub fn prepare_execution(
    prepared: &PreparedWanI2vMemory,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        prepared,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

// ---------------------------------------------------------------------------------------------
// Registry surface for the two A14B routes (sc-22736, epic sc-22723 E1).
//
// Until this story only `wan2_2_ti2v_5b` carried a `MemoryRegistration` on this lane, so the two
// A14B routes were LOADED with a full memory receipt (`model.rs` prepares one for each) and yet
// resolved nothing at all before the weights existed: a plan anchor naming them had no
// weights-free contract to hand a capture arm, and `mlx_fit_gate`'s planned-lane guard could not
// even find a registration. Everything below is the pre-load half of what the loaded generator
// already does.
// ---------------------------------------------------------------------------------------------

/// The isolated namespace [`gen_core_memory_wan::weights_free_calibration_fingerprint`] mints
/// in. A contract carrying it describes a load that never happened.
const WEIGHTS_FREE_INFIX: &str = "-weights-free-conformance-";

/// Whether `contract` is the weights-free registry fixture rather than a sealed production receipt.
///
/// Read off the identity rather than passed in, because the registry hands the same `safety_check`
/// and `begin_request` function pointers both contracts: the fixture path must not touch the
/// filesystem, and the production path must not skip the artifact-bound clauses.
fn weights_free(contract: &gen_core::MemoryProviderContract) -> bool {
    contract
        .calibration
        .as_ref()
        .is_some_and(|identity| identity.fingerprint.contains(WEIGHTS_FREE_INFIX))
}

/// The route `provider_id` names, as a `MemoryRegistration` function pointer can obtain it.
fn a14b_route(provider_id: &str) -> gen_core::Result<gen_core_memory_wan::WanI2vRoute> {
    let route = gen_core_memory_wan::WanI2vRoute::for_provider(provider_id)?;
    if gen_core_memory_wan::a14b_public_mode_key(route).is_none() {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: not an A14B route"
        )));
    }
    Ok(route)
}

/// The sealed production contract for one A14B route — the same receipt the loaded generator
/// publishes, including this crate's architecture axes.
const A14B_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::OverlayBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
];

pub(crate) fn a14b_memory_contract_spec(
    route: gen_core_memory_wan::WanI2vRoute,
) -> gen_core::RouteMemoryContractSpec {
    let preset = loader_config(route, None);
    let (_, patch_h, patch_w) = preset.patch_size;
    let (temporal_stride, spatial_stride, _) = preset.vae_stride;
    let (template, route_label, pins): (
        &'static str,
        &'static str,
        &'static [(&'static str, &'static str)],
    ) = match route {
        gen_core_memory_wan::WanI2vRoute::T2v14b => (
            "sc-22736-wan2-2-{route}-a14b-mlx-{tier}-weights-free-conformance-v1",
            "t2v",
            &[(
                "bf16",
                "sc-22736-wan2-2-t2v-a14b-mlx-dense-weights-free-conformance-v1",
            )],
        ),
        gen_core_memory_wan::WanI2vRoute::I2v14b => (
            "sc-22736-wan2-2-{route}-a14b-mlx-{tier}-weights-free-conformance-v1",
            "i2v",
            &[(
                "bf16",
                "sc-22736-wan2-2-i2v-a14b-mlx-dense-weights-free-conformance-v1",
            )],
        ),
        gen_core_memory_wan::WanI2vRoute::VaceFun => (
            "sc-22736-wan2-2-{route}-14b-mlx-{tier}-weights-free-conformance-v1",
            "vace-fun",
            &[(
                "bf16",
                "sc-22736-wan2-2-vace-fun-14b-mlx-dense-weights-free-conformance-v1",
            )],
        ),
        _ => unreachable!("a14b_memory_contract_spec called for non-A14B route"),
    };
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: if route == gen_core_memory_wan::WanI2vRoute::VaceFun {
            gen_core::RouteMemorySurfaceUniverse::Bf16Only
        } else {
            gen_core::RouteMemorySurfaceUniverse::StandardMlx
        },
        backend: gen_core::RouteMemoryBackendSpec::MLX_STANDARD,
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
        attention: gen_core::RouteAttentionMemorySpec::Chunked {
            chunk_sizes: gen_core_memory_wan::ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: gen_core_memory_wan::TRANSFORMER_WINDOW_SIZES,
            components: gen_core_memory_wan::TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: true,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::ExplicitResident,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: A14B_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Template {
                template,
                route_label,
                pins,
            },
            production_default: gen_core::RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::Static(
            gen_core::RouteStaticArchitectureFacts {
                attention_heads: mlx_gen::architecture_facts::axis(preset.num_heads),
                head_dim: mlx_gen::architecture_facts::head_dim(preset.dim, preset.num_heads),
                transformer_blocks: mlx_gen::architecture_facts::axis(preset.num_layers),
                patch_size: (patch_h == patch_w)
                    .then(|| mlx_gen::architecture_facts::axis(patch_h))
                    .flatten(),
                latent_channels: mlx_gen::architecture_facts::axis(preset.vae_z_dim),
                vae_spatial_scale: mlx_gen::architecture_facts::axis(spatial_stride),
                vae_temporal_scale: mlx_gen::architecture_facts::axis(temporal_stride),
                activation_dtype_width: Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH),
            },
        ),
        phase_facts: None,
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: true,
            required_precision: Some(Precision::Bf16),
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

fn a14b_route_record(
    route: gen_core_memory_wan::WanI2vRoute,
) -> gen_core::Result<gen_core::RouteRecord> {
    match route {
        gen_core_memory_wan::WanI2vRoute::T2v14b => Ok(crate::model::route_t2v_14b()),
        gen_core_memory_wan::WanI2vRoute::I2v14b => Ok(crate::model::route_i2v_14b()),
        gen_core_memory_wan::WanI2vRoute::VaceFun => Ok(crate::model_vace::route_vace_fun()),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{}: not an A14B route",
            route.provider_id()
        ))),
    }
}

fn runtime_facts_from_prepared(
    prepared: &PreparedWanI2vMemory,
) -> gen_core::RouteMemoryRuntimeFacts {
    gen_core::RouteMemoryRuntimeFacts {
        asset_facts: prepared.contract.asset_facts,
        calibration_override: Some(prepared.contract.calibration.clone()),
        architecture_facts_override: Some(prepared.contract.architecture_facts),
        ..Default::default()
    }
}

pub(crate) fn a14b_runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    a14b_route(provider_id)?;
    let prepared = prepare(spec, provider_id)?;
    Ok(runtime_facts_from_prepared(&prepared))
}

fn a14b_contract(
    spec: &LoadSpec,
    provider_id: &'static str,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    let route = a14b_route(provider_id)?;
    a14b_route_record(route)?.memory_contract_for_route(spec)
}

/// The A14B tier this registration is operating on: the artifact's when a receipt sealed, and the
/// witness selector's on the weights-free surface.
fn a14b_tier(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    provider_id: &'static str,
) -> gen_core::Result<gen_core::MemoryNumericTier> {
    if weights_free(contract) {
        gen_core_memory_wan::spec_numeric_tier(spec, WanI2vBackend::Mlx)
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
            WanI2vBackend::Mlx,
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

/// The provider-owned valid contexts for one implemented optimized rung.
///
/// The geometry is [`gen_core_memory_wan::A14B_FIXTURE_GEOMETRY`], which that module asserts
/// against the route's own bucket list and rate menu, and the decode pair is the first of the
/// route's own sealed decode domain — never a literal restated here.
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
        gen_core_memory_wan::a14b_public_mode_key(route).expect("a14b_route admitted the route");
    let reference_count = u32::from(matches!(
        route,
        gen_core_memory_wan::WanI2vRoute::I2v14b | gen_core_memory_wan::WanI2vRoute::VaceFun
    ));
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
    let (width, height, frames) = if route == gen_core_memory_wan::WanI2vRoute::VaceFun {
        (832, 480, 45)
    } else {
        gen_core_memory_wan::A14B_FIXTURE_GEOMETRY
    };
    context.geometry.width = width;
    context.geometry.height = height;
    context.geometry.frames = frames;
    if contract.engages(strategy, MemoryStrategy::BoundedDecode) {
        context.selection.parameters.decode_tile_edge =
            gen_core_memory_wan::DECODE_TILE_EDGES.first().copied();
        context.selection.parameters.decode_overlap =
            gen_core_memory_wan::DECODE_OVERLAPS.first().copied();
    }
    if contract.engages(strategy, MemoryStrategy::BoundedAttention) {
        context.selection.parameters.attention_chunk_size =
            gen_core_memory_wan::ATTENTION_CHUNK_SIZES.first().copied();
    }
    if contract.engages(strategy, MemoryStrategy::BoundedTransformerResidency) {
        context.selection.parameters.transformer_window_size =
            gen_core_memory_wan::TRANSFORMER_WINDOW_SIZES
                .first()
                .copied();
        context.selection.parameters.transformer_window_component =
            gen_core_memory_wan::TRANSFORMER_WINDOW_COMPONENTS
                .first()
                .copied();
    }
    contract.validate_selection(&context.selection)?;
    let mut fixture = gen_core::MemoryBehaviorFixture::new(context);
    fixture.request.prompt = format!("weights-free MLX {provider_id} memory behavior");
    fixture.request.fps = Some(gen_core_memory_wan::A14B_PUBLIC_FPS);
    if route == gen_core_memory_wan::WanI2vRoute::VaceFun {
        fixture.request.video_mode = Some(format!("replace_person@{}", "a".repeat(64)).into());
        let pixel = gen_core::Image {
            width: 1,
            height: 1,
            pixels: vec![0, 0, 0],
        };
        fixture
            .request
            .conditioning
            .push(gen_core::Conditioning::ControlClip {
                frames: vec![pixel.clone(); frames as usize],
                mask: vec![pixel; frames as usize],
                masking_strength: 1.0,
                start_frame: 0,
                mode: gen_core::ReplacementMode::FaceOnly,
            });
    } else {
        fixture.request.video_mode = Some(mode_key.into());
    }
    Ok(vec![fixture])
}

fn a14b_prepare_execution(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &MemoryRunContext,
    provider_id: &'static str,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    if !weights_free(contract) {
        let prepared = prepare(spec, provider_id)?;
        return prepare_execution_with_cleanup(
            &prepared,
            context,
            mlx_gen::request_scope::MlxScopeCleanup::None,
        );
    }
    gen_core_memory_wan::validate_weights_free_context(
        provider_id,
        WanI2vBackend::Mlx,
        spec,
        contract,
        context,
    )?;
    let route = a14b_route(provider_id)?;
    let blocks = loader_config(route, None).num_layers as usize;
    let lifetimes = wan_component_lifetimes(provider_id)?;
    let mut plan =
        mlx_gen::request_scope::MlxExecutionPlan::from_contract(provider_id, contract, context)?
            .with_component_lifetimes(Some(lifetimes))
            .with_default_frames(context.geometry.frames)
            .with_transformer_blocks(blocks)?;
    plan.authorize_selected_geometry_decode(contract, context)?;
    Ok(Some(plan.into_handle(
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )))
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

            fn prepare_exec(
                spec: &LoadSpec,
                contract: &gen_core::MemoryProviderContract,
                context: &MemoryRunContext,
            ) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
                super::a14b_prepare_execution(spec, contract, context, $provider)
            }

            pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration =
                gen_core::MemoryRegistration {
                    provider_id: $provider,
                    contract,
                    safety_check,
                };

            pub const MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
                gen_core::MemoryExecutionRegistration {
                    provider_id: $provider,
                    valid_fixtures,
                    prepare_execution: prepare_exec,
                };
        }
    };
}

a14b_registration!(t2v_14b, crate::model::MODEL_ID_T2V_14B);
a14b_registration!(i2v_14b, crate::model::MODEL_ID_I2V_14B);
a14b_registration!(vace_fun, crate::model_vace::MODEL_ID_VACE_FUN);

pub fn selected_strategy(request: &GenerationRequest) -> MemoryStrategy {
    request.memory.map_or(MemoryStrategy::Resident, |memory| {
        if memory.stream_transformer_blocks {
            MemoryStrategy::BoundedTransformerResidency
        } else if memory.chunk_attention {
            MemoryStrategy::BoundedAttention
        } else if memory.tile_vae_decode {
            MemoryStrategy::BoundedDecode
        } else if memory.stage_residency {
            MemoryStrategy::StagedResidency
        } else {
            MemoryStrategy::Resident
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One exact-envelope A14B render for `route` carrying `selection`'s rung.
    ///
    /// Geometry, rate and carrier come from the route's own menus rather than from literals: the
    /// T2V leg is the carrier-free one (`text_to_video`, no conditioning), the I2V leg carries the
    /// single full-strength Reference its mode requires.
    fn a14b_public_request(
        route: gen_core_memory_wan::WanI2vRoute,
        selection: gen_core::MemorySelection,
    ) -> GenerationRequest {
        let (width, height, frames) = gen_core_memory_wan::A14B_FIXTURE_GEOMETRY;
        let memory = gen_core::GenerationMemory {
            stage_residency: selection.strategy == MemoryStrategy::StagedResidency,
            tile_vae_decode: selection.strategy == MemoryStrategy::BoundedDecode,
            decode_tile_edge: selection.parameters.decode_tile_edge,
            decode_overlap: selection.parameters.decode_overlap,
            ..Default::default()
        };
        let image_to_video = route == gen_core_memory_wan::WanI2vRoute::I2v14b;
        GenerationRequest {
            prompt: "a slow dolly across an empty room".to_owned(),
            width,
            height,
            count: 1,
            seed: Some(17),
            steps: Some(40),
            frames: Some(frames),
            fps: Some(gen_core_memory_wan::A14B_PUBLIC_FPS),
            video_mode: Some(
                if image_to_video {
                    "image_to_video"
                } else {
                    "text_to_video"
                }
                .into(),
            ),
            conditioning: if image_to_video {
                vec![gen_core::Conditioning::Reference {
                    image: gen_core::Image {
                        width: 16,
                        height: 16,
                        pixels: vec![7; 16 * 16 * 3],
                    },
                    strength: None,
                }]
            } else {
                Vec::new()
            },
            memory: Some(memory),
            ..Default::default()
        }
    }

    /// AC (sc-22738): every A14B route whose pre-load registration declares a memory-strategy
    /// contract publishes that same sealed receipt from its **loaded** provider, and reaches its
    /// implemented rungs from there.
    ///
    /// `lib.rs` registers `t2v_14b::MEMORY_{REGISTRATION,FIXTURE,BEHAVIOR}` beside `i2v_14b`'s, so
    /// the T2V declaration has always been true of the registry. But `load_t2v_14b` hardcoded
    /// `i2v_memory: None`, so the loaded generator answered `None` from
    /// `memory_strategy_contract()`, refused every optimized rung with "has no prepared I2V memory
    /// receipt", and opened no request scope — a declaration the loaded path could not reach. The
    /// consumer then fails the admitted render at its own scope check.
    ///
    /// Mutation that fails this: restoring `i2v_memory: None` in `model::load_t2v_14b` (the shape
    /// at inference `3b922bac6`) — the T2V leg's contract assertion fires, and with the contract
    /// assertion removed the safety-check and scope assertions fire in turn.
    #[test]
    fn every_registered_a14b_route_publishes_and_reaches_its_contract_once_loaded() {
        use gen_core_memory_wan::WanI2vRoute;

        let registry = crate::provider_registry().unwrap();
        for route in [WanI2vRoute::T2v14b, WanI2vRoute::I2v14b] {
            let provider_id = route.provider_id();
            let tmp = tempfile::tempdir().unwrap();
            let spec = gen_core_testkit::wan_i2v::write_mlx_snapshot(tmp.path(), route);
            let registration = registry
                .memory_strategy_registrations()
                .find(|registration| registration.provider_id == provider_id)
                .unwrap_or_else(|| panic!("{provider_id}: no memory-strategy registration"));
            let declared = (registration.contract)(&spec).unwrap();
            let loaded = registry
                .load(provider_id, &spec)
                .unwrap_or_else(|error| panic!("{provider_id}: {error}"));
            assert_eq!(
                loaded.memory_strategy_contract(),
                Some(&declared),
                "{provider_id}: the loaded provider must publish the contract its registration \
                 declares"
            );

            // Reach, not just declaration: each rung the contract implements is admitted by the
            // LOADED provider and opens an execution handle on it, driven by the route's fixture.
            let execution_reg = registry
                .memory_execution_registrations()
                .find(|reg| reg.provider_id == provider_id)
                .unwrap_or_else(|| panic!("{provider_id}: no memory-execution registration"));
            let prepared = prepare(&spec, provider_id).unwrap();
            let mut reached = 0_usize;
            for strategy in [
                MemoryStrategy::StagedResidency,
                MemoryStrategy::BoundedDecode,
            ] {
                for fixture in (execution_reg.valid_fixtures)(&spec, &declared, strategy).unwrap() {
                    reached += 1;
                    let selection = fixture.context.selection;
                    let request = a14b_public_request(route, selection);
                    let mut context = fixture.context.clone();
                    // The fixture context is keyed on the catalog's weights-free evidence and its
                    // shared behavior route; the sealed receipt keys on its own request identity,
                    // so both are re-derived from the request the route would actually run — the
                    // same pre-pass the capture arm does before it calls the loaded provider.
                    context.geometry = gen_core_memory_wan::geometry_from_request(&request);
                    context.has_reference = context.geometry.reference_count > 0;
                    context.overlay = Some(prepared.adapter_identity.clone());
                    context.evidence_revision =
                        request_evidence_revision(&prepared, &request).unwrap();
                    let decision = loaded.memory_strategy_safety_check(&context);
                    assert!(
                        matches!(decision, MemorySafetyDecision::Accept),
                        "{provider_id}: the loaded provider refused its own {strategy:?} fixture: \
                         {decision:?}"
                    );
                    assert!(
                        loaded
                            .prepare_memory_execution(&request, &context, None)
                            .unwrap()
                            .is_some(),
                        "{provider_id}: {strategy:?} opened no execution handle on the loaded provider"
                    );
                }
            }
            assert!(
                reached > 0,
                "{provider_id}: no optimized rung was exercised — the reach assertions above are \
                 vacuous"
            );
        }
    }

    #[test]
    fn shipped_vace_fun_dense_route_has_a_registered_calibration_contract() {
        use gen_core_memory_wan::WanI2vRoute;
        let route = WanI2vRoute::VaceFun;
        let provider = route.provider_id();
        let record = a14b_route_record(route).unwrap();
        let fixture_spec = LoadSpec::new(gen_core::WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        let free = record.weights_free_memory_contract(&fixture_spec).unwrap();
        let fixture = a14b_valid_fixtures(
            &fixture_spec,
            &free,
            MemoryStrategy::BoundedAttention,
            crate::model_vace::MODEL_ID_VACE_FUN,
        )
        .unwrap();
        assert_eq!(fixture[0].context.mode.as_key(), "replace_person");
        assert!(matches!(
            a14b_safety_check(
                &fixture_spec,
                &free,
                &fixture[0].context,
                crate::model_vace::MODEL_ID_VACE_FUN
            ),
            MemorySafetyDecision::Accept
        ));
        let tmp = tempfile::tempdir().unwrap();
        let spec = gen_core_testkit::wan_i2v::write_mlx_snapshot(tmp.path(), route);
        let registry = crate::provider_registry().unwrap();
        let registration = registry
            .memory_strategy_registrations()
            .find(|reg| reg.provider_id == provider)
            .unwrap();
        let declared = (registration.contract)(&spec).unwrap();
        let loaded = registry.load(provider, &spec).unwrap();
        assert_eq!(
            declared.calibration,
            loaded.memory_strategy_contract().unwrap().calibration
        );
        assert_ne!(free.calibration, declared.calibration);
    }

    /// AC (sc-22738): the sealed BoundedDecode pair is REACHED on both A14B routes' decode. The
    /// I2V arm gets there through its `image_to_video` mode; the T2V route has no such mode, so a
    /// T2V render that was admitted for BoundedDecode would otherwise decode with the auto tile —
    /// an admitted rung the pixels never see.
    ///
    /// Mutation that fails this: gating `model::Wan14b::generate_impl`'s tiling on
    /// `video_mode == "image_to_video"` alone — the text-to-video leg then returns the auto
    /// selector's tile instead of the sealed 256/32 pair.
    #[test]
    fn bounded_decode_reaches_the_sealed_tile_pair_without_an_image_to_video_mode() {
        let edge = gen_core_memory_wan::DECODE_TILE_EDGES[0];
        let overlap = gen_core_memory_wan::DECODE_OVERLAPS[0];
        for mode in ["text_to_video", "image_to_video"] {
            let request = GenerationRequest {
                video_mode: Some(mode.into()),
                memory: Some(gen_core::GenerationMemory {
                    tile_vae_decode: true,
                    decode_tile_edge: Some(edge),
                    decode_overlap: Some(overlap),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let tiling = crate::model::a14b_decode_tiling(&request, 1280, 704, 81)
                .unwrap()
                .unwrap_or_else(|| panic!("{mode}: BoundedDecode must tile"));
            let spatial = tiling.spatial.unwrap();
            assert_eq!(
                (spatial.tile_px, spatial.overlap_px),
                (edge as i32, overlap as i32),
                "{mode}: the sealed decode pair must reach the decode"
            );
        }
    }

    /// AC (SC-22662, review follow-up): the three 14B I2V routes publish the A14B trunk's axes, not
    /// `MemoryArchitectureFacts::default()`. `gen_core_memory_wan` has no model config, so its
    /// shared contract can only publish the empty default; this crate overlays the real geometry.
    ///
    /// The scale pair is asserted against the provider's own assigned VAE tiling rather than
    /// against literals, exactly as `memory_strategy.rs` does for the z48 route — so a VAE
    /// reassignment cannot leave the published axes describing the old autoencoder.
    /// Feature-end review (SC-22667, blocker): the contract a **loaded** generator publishes is the
    /// sealed `prepared.contract`, and `gen_core_memory_wan` can only seal the empty default
    /// axes into it. Every route's `prepare` must therefore hand back a receipt whose contract
    /// already carries this crate's facts — the per-request overlay in `request_contract_for_mode`
    /// is not enough, because `Generator::memory_strategy_contract()` never goes through it.
    ///
    /// Mutation that fails this: `prepare` returning `PreparedWanI2vMemory::prepare(..)` unstamped
    /// (the shape under review) — every route then publishes `is_empty()` facts and the
    /// `has_declared_architecture_axis` assertion fires for all four.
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
            let spec = gen_core_testkit::wan_i2v::write_mlx_snapshot(tmp.path(), route);
            let prepared = prepare(&spec, route.provider_id())
                .unwrap_or_else(|error| panic!("{}: {error}", route.provider_id()));
            let sealed = &prepared.contract;
            // The fixture's route-honest `config.json` resolves the same preset the loader would,
            // so the sealed axes equal the preset axes AND the snapshot-parsed axes.
            assert_eq!(
                sealed.architecture_facts,
                architecture_facts(route, None),
                "{}: the sealed contract must publish this crate's axes",
                route.provider_id()
            );
            assert_eq!(
                sealed.architecture_facts,
                architecture_facts(route, Some(prepared.root()))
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

    /// Feature-end review (SC-22667, minor): the I2V axes are read through the loader's own parse
    /// of the materialized root rather than restated from the preset, exactly as
    /// `memory_strategy.rs` does for the T2V route. A root whose native `config.json` declares a
    /// different depth publishes that depth; a root that ships no config on the plain routes keeps
    /// the route preset rather than `from_model_dir`'s route-blind TI2V-5B fallback.
    ///
    /// Mutation that fails this: `architecture_facts` ignoring `root` (the preset-only shape under
    /// review) — the mutated depths below then read back as the preset's 30 / 40.
    #[test]
    fn materialized_i2v_axes_come_from_the_loader_parse_of_the_root() {
        use gen_core_memory_wan::WanI2vRoute;

        // TI2V-5B / I2V-14B: the native `config.json` `WanModelConfig::from_model_dir` reads.
        for (route, model_type, dim, mutated_layers) in [
            (WanI2vRoute::Ti2v5b, "ti2v", 3072, 7_usize),
            (WanI2vRoute::I2v14b, "i2v", 5120, 11_usize),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            std::fs::write(
                tmp.path().join("config.json"),
                format!(
                    r#"{{"model_type":"{model_type}","model_version":"2.2","dim":{dim},"num_layers":{mutated_layers}}}"#
                ),
            )
            .unwrap();
            let facts = architecture_facts(route, Some(tmp.path()));
            assert_eq!(
                facts.transformer_blocks,
                Some(mutated_layers as u32),
                "{}: the materialized path must publish the snapshot's depth",
                route.provider_id()
            );
            // Every other axis is the preset's, because the snapshot only moved the depth.
            let preset = architecture_facts(route, None);
            assert_eq!(facts.attention_heads, preset.attention_heads);
            assert_eq!(facts.latent_channels, preset.latent_channels);

            // No config at all: the route preset, never `from_model_dir`'s TI2V-5B fallback.
            let bare = tempfile::tempdir().unwrap();
            assert_eq!(architecture_facts(route, Some(bare.path())), preset);
        }

        // VACE / VACE-Fun: the diffusers `transformer/config.json` `WanVaceConfig::from_model_dir`
        // prefers, with the trunk width read off `num_attention_heads * attention_head_dim`.
        for route in [WanI2vRoute::Vace, WanI2vRoute::VaceFun] {
            let tmp = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(tmp.path().join("transformer")).unwrap();
            std::fs::write(
                tmp.path().join("transformer/config.json"),
                r#"{"num_attention_heads":40,"attention_head_dim":128,"num_layers":13}"#,
            )
            .unwrap();
            let facts = architecture_facts(route, Some(tmp.path()));
            assert_eq!(
                (
                    facts.transformer_blocks,
                    facts.attention_heads,
                    facts.head_dim
                ),
                (Some(13), Some(40), Some(128)),
                "{}: the materialized path must publish the snapshot's geometry",
                route.provider_id()
            );
        }
    }

    #[test]
    fn every_i2v_route_publishes_its_trunk_and_vae_axes() {
        use gen_core_memory_wan::WanI2vRoute;

        let ti2v = architecture_facts(WanI2vRoute::Ti2v5b, None);
        assert_eq!(
            ti2v,
            gen_core::MemoryArchitectureFacts {
                attention_heads: Some(24),
                // 3072 / 24.
                head_dim: Some(128),
                transformer_blocks: Some(30),
                patch_size: Some(2),
                latent_channels: Some(48),
                vae_spatial_scale: Some(16),
                vae_temporal_scale: Some(4),
                activation_dtype_width: Some(2),
                attention_score_budget_elements: None,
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
            let facts = architecture_facts(route, None);
            assert_eq!(
                facts,
                gen_core::MemoryArchitectureFacts {
                    attention_heads: Some(40),
                    // 5120 / 40.
                    head_dim: Some(128),
                    // ONE expert's depth: a denoise step traverses one expert, never both.
                    transformer_blocks: Some(40),
                    patch_size: Some(2),
                    // `vae_z_dim`, not VACE's wider control-latent `vace_in_channels`.
                    latent_channels: Some(16),
                    vae_spatial_scale: Some(8),
                    vae_temporal_scale: Some(4),
                    activation_dtype_width: Some(2),
                    attention_score_budget_elements: None,
                },
                "{} architecture facts",
                route.provider_id()
            );
            // The published pair IS the z16 tiling geometry these routes' VAE assignment declares.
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
    fn vace_fun_selected_staged_and_decode_controls_are_request_authoritative() {
        let staged_request = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(staged(&staged_request));
        assert_eq!(
            selected_strategy(&staged_request),
            MemoryStrategy::StagedResidency
        );

        let decode_request = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                decode_tile_edge: Some(192),
                decode_overlap: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(staged(&decode_request));
        assert_eq!(
            selected_strategy(&decode_request),
            MemoryStrategy::BoundedDecode
        );
        assert!(decode_tiling(&decode_request, 832, 480, 45)
            .unwrap()
            .is_some());
    }

    #[test]
    fn active_receipts_reject_same_thread_overlap_and_isolate_concurrent_threads() {
        ACTIVE_EVIDENCE.with(|active| *active.borrow_mut() = None);
        let mut first = ActiveEvidenceGuard::default();
        first.arm("warm-request".to_owned()).unwrap();
        let mut crossed = ActiveEvidenceGuard::default();
        assert!(crossed.arm("crossed-request".to_owned()).is_err());
        let concurrent = std::thread::spawn(|| {
            let mut independent = ActiveEvidenceGuard::default();
            independent.arm("concurrent-request".to_owned()).unwrap();
            assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_some()));
        });
        concurrent.join().unwrap();
        first.clear();
        assert!(ACTIVE_EVIDENCE.with(|active| active.borrow().is_none()));
    }
}
