//! Exact Candle/CUDA request-memory contract for the three Anima text-to-image routes (SC-20785).
//!
//! The only non-resident implementation is staged residency: Qwen3 + the bundled conditioner
//! produce immutable conditioning, are synchronized and dropped, then the DiT + VAE are loaded.
//! Decode tiling, attention chunking and transformer windows have no parity-safe implementation
//! here and are deliberately classified rather than implied by the shared ladder order.

use std::path::Path;

#[cfg(test)]
use candle_gen::gen_core::MemoryStrategySupport;
use candle_gen::gen_core::{
    self, LoadSpec, MemoryAssetFacts, MemoryFormulaVariable, MemoryMode, MemoryNumericTier,
    MemoryProviderContract, MemoryRunContext, MemorySafetyDecision, MemoryStrategy, Precision,
    Quant, ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease,
};

use crate::config::Variant;

#[cfg(test)]
const IDS: &[&str] = &["anima_base", "anima_aesthetic", "anima_turbo"];

/// The Qwen3 conditioner and the Cosmos DiT are materialized at the native bf16 compute dtype
/// ([`resolved_numeric_tier`] refuses anything else), so each of their float elements costs two
/// bytes.
const FLOAT_WIDTH: u64 = 2;

/// The VAE is **not** loaded at [`FLOAT_WIDTH`]. [`crate::vae::load_vae`] reads the decode half of
/// `vae/qwen_image_vae.safetensors` through `candle_gen::Weights::from_file_filtered(..,
/// DType::F32, ..)` and builds its `VarBuilder` at `DType::F32` (the qwen-image golden convention:
/// the denoised latents are f32 and a mixed-dtype conv is avoided), so every float element of the
/// decoder costs four bytes on device. Pricing it at the DiT's bf16 width under-charged the resident
/// decoder by exactly 2x (epic SC-22657, E1).
const VAE_FLOAT_WIDTH: u64 = 4;

fn variant_for(provider_id: &str) -> gen_core::Result<Variant> {
    match provider_id {
        "anima_base" => Ok(Variant::Base),
        "anima_aesthetic" => Ok(Variant::Aesthetic),
        "anima_turbo" => Ok(Variant::Turbo),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: not an Anima Candle memory provider"
        ))),
    }
}

/// Bytes one resolved component occupies once loaded: float tensors at `float_width` — the width
/// **that component's** loader materializes them at, not one crate-wide constant — and packed
/// (integer) codes at their stored width. Header-only — no tensor data is materialized.
fn component_bytes(path: &Path, float_width: u64) -> gen_core::Result<u64> {
    filtered_component_bytes(path, float_width, &|_| true)
}

/// [`component_bytes`] over only the tensors whose on-disk key `keep` admits — the seam for a
/// component whose loader opens a subset of its file.
fn filtered_component_bytes(
    path: &Path,
    float_width: u64,
    keep: &dyn Fn(&str) -> bool,
) -> gen_core::Result<u64> {
    candle_gen::logical_weights::selected_component_bytes(path, float_width, keep)
}

/// Load-exact component bytes read from the resolved `split_files/` inventory.
///
/// The DiT safetensors bundles the Cosmos DiT **and** the `AnimaTextConditioner`
/// (`{prefix}.llm_adapter.*`); both are transformer-phase residents loaded from that one file, so
/// they are priced together. `overlay_bytes` stays zero because Anima folds LoRA/LoKr into the DiT
/// (Resident) or refuses them (staged) and therefore never declares
/// [`MemoryFormulaVariable::OverlayBytes`].
///
/// Each component is priced at the width **its own** loader materializes: the conditioner and DiT
/// at [`FLOAT_WIDTH`], the VAE at [`VAE_FLOAT_WIDTH`] (see that constant for the loader evidence).
///
/// The VAE is priced over the **decode half only** ([`crate::vae::DECODER_KEY_PREFIXES`]): every
/// inference route builds the decode-only `QwenVae` through [`crate::vae::load_vae`], and the
/// encoder half is opened by nothing but the training-time `load_vae_encoder`. Charging the whole
/// file billed ~half a VAE for tensors no render materializes (epic SC-22657, E1). A VAE file with
/// no decoder tensors is refused rather than priced at zero — `load_vae` fails on it too.
fn asset_facts(spec: &LoadSpec, variant: Variant) -> gen_core::Result<MemoryAssetFacts> {
    let root = crate::loader::resolve_split_files(&spec.weights)?;
    let conditioning = component_bytes(&root.join(crate::loader::TEXT_ENCODER_FILE), FLOAT_WIDTH)?;
    let transformer = component_bytes(
        &root.join("diffusion_models").join(variant.dit_filename()),
        FLOAT_WIDTH,
    )?;
    let vae_file = root.join(crate::loader::VAE_FILE);
    let decoder =
        filtered_component_bytes(&vae_file, VAE_FLOAT_WIDTH, &crate::vae::is_decoder_key)?;
    if decoder == 0 {
        return Err(gen_core::Error::Unsupported(format!(
            "anima: VAE {} has no `decoder.` / `conv2.` tensors for `load_vae` to materialize",
            vae_file.display()
        )));
    }
    Ok(MemoryAssetFacts {
        base_bytes: conditioning
            .saturating_add(transformer)
            .saturating_add(decoder),
        conditioning_bytes: conditioning,
        transformer_bytes: transformer,
        decoder_bytes: decoder,
        overlay_bytes: 0,
    })
}

/// Snapshot-read architecture axes for the three Anima routes (epic SC-22657, E2).
///
/// Anima's loader parses no `transformer/config.json`: it hardcodes
/// [`crate::config::DitConfig::anima`] (the `Cosmos-2.0-Diffusion-2B-Text2Image` geometry) and
/// loads the VAE from the single file `vae/qwen_image_vae.safetensors`. That Rust struct and the
/// crate's own VAE constants — never a JSON file the loader ignores — are therefore the honest
/// source, read through `architecture_facts::declared` so they keep the same no-zero rule the
/// JSON-reading providers apply.
///
/// `patch_size` is the **spatial** entry of the `(t, h, w)` triple `(1, 2, 2)`.
///
/// `vae_temporal_scale` is `None`. Anima is a still-image family riding the Cosmos-Predict2 video
/// tensor layout: the latent is `[1, 16, 1, H/8, W/8]` and both of its consumers (the `pipeline`
/// decode tail and the preview projector) squeeze that length-1 axis before an image-only NCHW
/// decode through the Qwen-Image VAE. Nothing in this crate compresses time, so there is no
/// frames-per-latent axis at all — and a structurally absent axis is `None`, never `Some(0)`.
///
/// `activation_dtype_width` is bf16's two bytes. `loader::compute_dtype` picks BF16 on cuda/metal
/// and F32 on a bare CPU build, but this contract admits only [`Precision::Bf16`] (see
/// [`resolved_numeric_tier`]), so bf16 is the width every contract-bearing run executes at — the
/// same [`FLOAT_WIDTH`] the asset pricing above already uses.
///
/// A weights-free contract — the registry's sentinel surface path, or a single-file import —
/// publishes `MemoryArchitectureFacts::default()`.
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    _root: &Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let dit = crate::config::DitConfig::anima();
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_attention_heads),
        head_dim: af::declared(dit.attention_head_dim),
        transformer_blocks: af::declared(dit.num_layers),
        patch_size: af::declared(dit.patch_size.1),
        latent_channels: af::declared(crate::config::VAE_CHANNELS),
        vae_spatial_scale: af::declared(crate::config::VAE_COMPRESSION as usize),
        // Structurally absent: still-image family, single-frame Qwen-Image VAE decode.
        vae_temporal_scale: None,
        activation_dtype_width: u32::try_from(FLOAT_WIDTH).ok(),
        attention_score_budget_elements: None,
    }
}

/// The Anima Candle memory profile (sc-27307): the native-bf16 tier, the snapshot-gated preset
/// geometry, and one plain text-to-image behavior fixture. The safety check stays provider-owned:
/// its route gate binds the context's overlay to the loaded adapter stack identity, which the
/// tier-only profile gate does not see.
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    tier: gen_core::MemoryProfileTier::Resolved(profile_tier),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

fn profile_tier(
    spec: &LoadSpec,
    _contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    resolved_numeric_tier(spec, spec.quantize)
}

pub const DECODE_TILE_EDGE: u32 = 640;
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 384, 320, 256, 192];
pub const DECODE_OVERLAP: u32 = 64;
const ANIMA_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
const ANIMA_ATTENTION_CHUNK_SIZES: &[u32] = &[ATTENTION_CHUNK_SIZE];
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
const ANIMA_TRANSFORMER_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const ANIMA_TRANSFORMER_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] =
    &[gen_core::TransformerComponent::Dit];
const ANIMA_ADDITIONAL_PREREQUISITES: &[gen_core::RoutePrerequisiteEdge] =
    &[gen_core::RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedTransformerResidency,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::WhenStrategyImplemented,
    }];

const ANIMA_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
];

const ANIMA_STAGED_ADAPTER_REASON: &str = "Anima adapter overlays span the conditioner and DiT load boundary; staged residency refuses them rather than applying a partial overlay";

/// Declarative [`RouteMemoryContractSpec`] for one Candle Anima route (`SW-7013`).
pub(crate) fn memory_contract_spec(route_label: &'static str) -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::UnconditionalUnlessAdapters(
            ANIMA_STAGED_ADAPTER_REASON,
        ),
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: ANIMA_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: ANIMA_ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: ANIMA_TRANSFORMER_WINDOW_SIZES,
            components: ANIMA_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: ANIMA_ADDITIONAL_PREREQUISITES,
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: ANIMA_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "anima-candle-request-scoped-conditioning-v1-{route}",
                route_label,
                pins: &[],
            },
            production_default: RouteCalibrationSource::Template {
                template: "anima-candle-request-scoped-conditioning-v1-{route}",
                route_label,
                pins: &[],
            },
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::standard_architecture_facts(&MEMORY_PROFILE, provider_id, spec)
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let variant = variant_for(provider_id)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: asset_facts(spec, variant)?,
        ..Default::default()
    })
}

/// The executable contract for a real Anima load: identical to [`weights_free_contract`] except
/// that its [`MemoryFormulaVariable::AssetBytes`] input is the exact on-disk component inventory
/// rather than a zero placeholder.
pub fn contract(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    let variant = variant_for(provider_id)?;
    crate::route_for(variant).memory_contract_for_route(spec)
}

/// Registry-surface contract for a catalog build that has no resolvable weights root. It carries
/// the same shape and calibration identity as [`contract`] but no asset facts, so nothing can
/// mistake it for priced evidence.
pub fn weights_free_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    let variant = variant_for(provider_id)?;
    crate::route_for(variant).weights_free_memory_contract(spec)
}

/// Anima's CUDA path is native bf16. A `Precision::Fp32` request is not an alternate loaded tier;
/// accepting it would label bf16 CUDA execution with false memory evidence.
pub fn resolved_numeric_tier(
    spec: &LoadSpec,
    physical_quant: Option<Quant>,
) -> gen_core::Result<MemoryNumericTier> {
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Unsupported(
            "anima: Candle/CUDA memory residency supports only the native bf16 precision"
                .to_owned(),
        ));
    }
    Ok(MemoryNumericTier {
        precision: Precision::Bf16,
        quant: physical_quant,
        component_precision_floors: &[],
    })
}

pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    match resolved_numeric_tier(spec, spec.quantize) {
        Ok(tier) => loaded_safety_check(
            gen_core::adapter_stack_identity(&spec.adapters).as_deref(),
            tier,
            contract,
            context,
        ),
        Err(error) => MemorySafetyDecision::rejected(error),
    }
}

pub fn loaded_safety_check(
    expected_overlay: Option<&str>,
    loaded_tier: MemoryNumericTier,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let staged = contract.engages(context.selection.strategy, MemoryStrategy::StagedResidency);
    let route_gate = || {
        if context.mode != MemoryMode::TextToImage
            || context.geometry.reference_count != 0
            || context.has_reference
            || context.use_pid
            || context.has_phases
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: memory admission is only valid for the exact single-phase text_to_image route",
                contract.provider_id
            )));
        }
        if context.overlay.as_deref() != expected_overlay {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: memory overlay {:?} does not match the loaded adapter stack {:?}",
                contract.provider_id, context.overlay, expected_overlay
            )));
        }
        if staged && expected_overlay.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: staged residency refuses LoRA/LoKr overlays because their conditioner and DiT loads are one atomic artifact",
                contract.provider_id
            )));
        }
        Ok(())
    };
    gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(loaded_tier),
        Some(&route_gate),
    )
}

pub(crate) fn anima_component_lifetimes() -> gen_core::ComponentLifetimes {
    gen_core::ComponentLifetimes::from_residency_surface(
        &crate::route_for(crate::Variant::Base).structure.residency,
    )
}

fn anima_request_validator(
    context: &MemoryRunContext,
) -> impl Fn(&gen_core::GenerationRequest) -> gen_core::Result<()> + 'static {
    let expected_geometry = context.geometry;
    let expected_use_pid = context.use_pid;
    let expected_has_phases = context.has_phases;
    move |request: &gen_core::GenerationRequest| {
        let geometry = gen_core::MemoryGeometry {
            width: request.width,
            height: request.height,
            batch: request.count,
            frames: request.frames.unwrap_or(1),
            reference_count: request.image_reference_count(),
        };
        let phases_present = request.features.phases.is_some();
        let has_phases = request
            .features
            .phases
            .as_ref()
            .is_some_and(|phases| !phases.is_empty());
        if geometry != expected_geometry
            || !request.conditioning.is_empty()
            || request.use_pid() != expected_use_pid
            || phases_present != expected_has_phases
            || has_phases != expected_has_phases
        {
            return Err(gen_core::Error::Unsupported(
                "anima: request route, geometry, or conditioning changed after memory admission"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |use_pid, tile_edge, tile_overlap| {
        if use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: PiD decode is unsupported"
            )));
        }
        if !DECODE_TILE_EDGES.contains(&tile_edge) || tile_overlap != DECODE_OVERLAP {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: unsupported decode tile geometry ({tile_edge}, {tile_overlap})"
            )));
        }
        Ok(())
    }
}

pub(crate) struct ResolvedMemoryOptions {
    pub decode_tiling: Option<candle_gen::gen_core::tiling::TilingConfig>,
    pub attn_scores_budget: Option<usize>,
    pub stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    provider_id: &'static str,
    memory: &gen_core::GenerationMemory,
    has_adapters: bool,
) -> gen_core::Result<ResolvedMemoryOptions> {
    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some(candle_gen::gen_core::tiling::TilingConfig::spatial_only(
            edge as i32,
            overlap as i32,
        ))
    } else {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: decode tile parameters require tile_vae_decode=true"
            )));
        }
        None
    };

    let attn_scores_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if !ANIMA_ATTENTION_CHUNK_SIZES.contains(&chunk) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention_chunk_size={chunk} is outside published domain"
            )));
        }
        Some(chunk as usize)
    } else {
        if memory.attention_chunk_size.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention_chunk_size requires chunk_attention=true"
            )));
        }
        None
    };

    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: stream_transformer_blocks requires stage_residency=true"
            )));
        }
        if has_adapters {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: stream_transformer_blocks is unsupported with runtime adapters"
            )));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != gen_core::TransformerComponent::Dit {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: transformer_window_component={component:?} is unsupported (expected Dit)"
                )));
            }
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if !ANIMA_TRANSFORMER_WINDOW_SIZES.contains(&window) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer_window_size={window} is outside published domain"
            )));
        }
        Some(window as usize)
    } else {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer window parameters require stream_transformer_blocks=true"
            )));
        }
        None
    };

    Ok(ResolvedMemoryOptions {
        decode_tiling,
        attn_scores_budget,
        stream_window_size,
    })
}

pub(crate) fn prepare_execution(
    provider_id: &'static str,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    safety: MemorySafetyDecision,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    let lifetimes = anima_component_lifetimes();
    let validator = anima_request_validator(context);
    let blocks = crate::config::DitConfig::anima().num_layers;
    candle_gen::request_scope::prepare_candle_execution(
        safety,
        provider_id,
        device,
        contract,
        context,
        |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_request_validator(validator)
                .with_transformer_blocks(blocks)
        },
    )
}

#[cfg(test)]
pub(crate) fn prepare_execution_with_cleanup(
    provider_id: &'static str,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: impl FnMut(gen_core::MemoryRunOutcome) -> gen_core::Result<()> + 'static,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    let lifetimes = anima_component_lifetimes();
    let validator = anima_request_validator(context);
    let blocks = crate::config::DitConfig::anima().num_layers;
    candle_gen::request_scope::prepare_candle_execution_with_cleanup(
        MemorySafetyDecision::Accept,
        provider_id,
        device,
        contract,
        context,
        cleanup,
        |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_request_validator(validator)
                .with_transformer_blocks(blocks)
        },
    )
}

/// Provider-owned behavior fixture for every exact Anima Candle route.  The fixture is deliberately
/// weights-free but carries the same tier, route and calibration identity the worker will admit.
pub fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn registered_prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_execution(
        provider_id,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
        safety_check(spec, contract, context),
    )
}

macro_rules! registration {
    ($name:ident, $id:literal) => {
        pub const $name: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
            provider_id: $id,
            contract: |spec| contract($id, spec),
            safety_check,
        };
    };
}

registration!(BASE_MEMORY_REGISTRATION, "anima_base");
registration!(AESTHETIC_MEMORY_REGISTRATION, "anima_aesthetic");
registration!(TURBO_MEMORY_REGISTRATION, "anima_turbo");

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        AdapterKind, AdapterSpec, MemoryBehaviorRoute, MemoryNumericTier, MemoryStrategy,
        Precision, WeightsSource,
    };

    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()));
        let expected = gen_core::MemoryArchitectureFacts {
            // `DitConfig::anima()` — the hardcoded Cosmos-Predict2 geometry the loader builds the
            // DiT from. Anima parses no transformer `config.json`, so there is none to read.
            attention_heads: Some(16),
            head_dim: Some(128),
            transformer_blocks: Some(28),
            // The spatial entry of `patch_size = (1, 2, 2)` (t, h, w).
            patch_size: Some(2),
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            // Structurally absent: Anima is a still-image family on the Cosmos video tensor
            // layout. The latent's temporal extent is always 1 and is squeezed away before the
            // image-only Qwen-Image VAE decode, so no frames-per-latent axis exists.
            vae_temporal_scale: None,
            // bf16: `resolved_numeric_tier` admits only `Precision::Bf16`.
            activation_dtype_width: Some(2),
            attention_score_budget_elements: None,
        };
        for provider in IDS {
            let contract = weights_free_contract(provider, &spec).unwrap();
            assert_eq!(contract.architecture_facts, expected, "{provider}");
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }

        // The registry's contract surface names a sentinel that is not on disk: nothing about the
        // pipeline is resolved there, so every axis stays undeclared.
        let surface = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert!(weights_free_contract(IDS[0], &surface)
            .unwrap()
            .architecture_facts
            .is_empty());
    }

    #[test]
    fn all_three_exact_plain_routes_publish_only_staged_residency() {
        for provider in IDS {
            let contract = weights_free_contract(
                provider,
                &LoadSpec::new(WeightsSource::Dir("/anima".into())),
            )
            .unwrap();
            assert_eq!(
                contract
                    .capability(MemoryStrategy::StagedResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Implemented,
                "{provider}"
            );
            for strategy in [
                MemoryStrategy::BoundedDecode,
                MemoryStrategy::BoundedAttention,
            ] {
                assert_eq!(
                    contract.capability(strategy).unwrap().support,
                    MemoryStrategySupport::Implemented,
                    "{provider}: S/D/A are implemented on eager resident spec"
                );
            }
            assert_ne!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Implemented,
                "{provider}: R4 requires DeferredMaterialization"
            );
        }
    }

    #[test]
    fn staged_overlay_is_refused_but_resident_lora_and_lokr_remain_admitted() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/anima".into()));
        spec.adapters.push(AdapterSpec::new(
            "/anima/overlay.safetensors".into(),
            1.0,
            AdapterKind::Lora,
        ));
        let adapter_contract = weights_free_contract("anima_base", &spec).unwrap();
        let lora_overlay = gen_core::adapter_stack_identity(&spec.adapters).unwrap();
        assert!(matches!(
            adapter_contract
                .capability(MemoryStrategy::StagedResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::StructurallyNotApplicable { .. }
        ));
        let resident = gen_core::standard_memory_behavior_context(
            &adapter_contract,
            MemoryStrategy::Resident,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
            MemoryBehaviorRoute {
                mode: MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: Some(lora_overlay.clone()),
            },
        )
        .unwrap();
        assert_eq!(
            safety_check(&spec, &adapter_contract, &resident),
            MemorySafetyDecision::Accept
        );

        spec.adapters[0].kind = AdapterKind::Lokr;
        let lokr_overlay = gen_core::adapter_stack_identity(&spec.adapters).unwrap();
        let mut lokr_resident = resident.clone();
        lokr_resident.overlay = Some(lokr_overlay.clone());
        assert_eq!(
            safety_check(&spec, &adapter_contract, &lokr_resident),
            MemorySafetyDecision::Accept
        );
        assert!(matches!(
            safety_check(&spec, &adapter_contract, &resident),
            MemorySafetyDecision::Reject { .. }
        ));
        spec.adapters[0].scale = f32::from_bits(1.0_f32.to_bits() + 1);
        assert!(matches!(
            safety_check(&spec, &adapter_contract, &lokr_resident),
            MemorySafetyDecision::Reject { .. }
        ));
        spec.adapters[0].scale = 1.0;
        spec.adapters[0].path = "/anima/other.safetensors".into();
        assert!(matches!(
            safety_check(&spec, &adapter_contract, &lokr_resident),
            MemorySafetyDecision::Reject { .. }
        ));

        let plain = LoadSpec::new(WeightsSource::Dir("/anima".into()));
        let plain_contract = weights_free_contract("anima_base", &plain).unwrap();
        let mut staged =
            registered_valid_fixture(&plain, &plain_contract, MemoryStrategy::StagedResidency)
                .unwrap()
                .pop()
                .unwrap()
                .context;
        staged.overlay = Some("lokr:overlay".to_owned());
        assert!(matches!(
            safety_check(&spec, &adapter_contract, &staged),
            MemorySafetyDecision::Reject { .. }
        ));
        assert!(registered_valid_fixture(
            &spec,
            &adapter_contract,
            MemoryStrategy::StagedResidency
        )
        .is_err());
    }

    #[test]
    fn exact_route_tier_and_calibration_are_bound_before_admission() {
        let spec = LoadSpec::new(WeightsSource::Dir("/anima".into()));
        let base = weights_free_contract("anima_base", &spec).unwrap();
        let aesthetic = weights_free_contract("anima_aesthetic", &spec).unwrap();
        let context = registered_valid_fixture(&spec, &base, MemoryStrategy::StagedResidency)
            .unwrap()
            .pop()
            .unwrap()
            .context;
        assert_eq!(
            safety_check(&spec, &base, &context),
            MemorySafetyDecision::Accept
        );

        let mut crossed_tier = context.clone();
        crossed_tier.selection.tier.quant = Some(gen_core::Quant::Q4);
        assert!(matches!(
            safety_check(&spec, &base, &crossed_tier),
            MemorySafetyDecision::Reject { .. }
        ));

        let mut crossed_route = context;
        crossed_route.calibration_fingerprint = aesthetic.calibration.unwrap().fingerprint;
        assert!(matches!(
            safety_check(&spec, &base, &crossed_route),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn fp32_is_refused_instead_of_mislabelling_bf16_cuda_execution() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/anima".into()));
        spec.precision = Precision::Fp32;
        let contract = weights_free_contract("anima_base", &spec).unwrap();
        let context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            MemoryNumericTier {
                precision: Precision::Fp32,
                quant: None,
                component_precision_floors: &[],
            },
            MemoryBehaviorRoute {
                mode: MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        assert!(matches!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn every_route_has_provider_owned_fixture_and_prepare_execution_seam() {
        let spec = LoadSpec::new(WeightsSource::Dir("/anima".into()));
        for provider in IDS {
            let contract = weights_free_contract(provider, &spec).unwrap();
            let fixture =
                registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
                    .unwrap()
                    .pop()
                    .unwrap();
            assert!(
                registered_prepare_execution(provider, &spec, &contract, &fixture.context)
                    .unwrap()
                    .is_some()
            );
        }
    }

    /// Write a split_files tree whose three components have deliberately distinct element counts, so
    /// a swapped component assignment cannot pass. Returns the root plus the exact per-component
    /// materialized byte totals derived from the tensors actually written.
    fn write_priced_split_files(
        temp: &tempfile::TempDir,
        variant: Variant,
    ) -> (std::path::PathBuf, u64, u64, u64) {
        use candle_gen::candle_core::{DType, Device, Tensor};
        use std::collections::HashMap;

        let root = temp.path().join("anima_priced");
        let write = |relative: &str, rows: usize, columns: usize, width: u64| -> u64 {
            let path = root.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let mut tensors = HashMap::new();
            tensors.insert(
                "net.x_embedder.proj.1.weight".to_string(),
                Tensor::zeros((rows, columns), DType::F32, &Device::Cpu).unwrap(),
            );
            candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
            // Priced at the width the component's OWN loader materializes it at, derived from the
            // shape written here rather than pinned to a literal.
            (rows as u64) * (columns as u64) * width
        };
        let transformer = write(
            &format!("diffusion_models/{}", variant.dit_filename()),
            64,
            32,
            FLOAT_WIDTH,
        );
        let conditioning = write(crate::loader::TEXT_ENCODER_FILE, 16, 8, FLOAT_WIDTH);
        // `vae::load_vae` reads the decode half of the file at `DType::F32`, so the decoder is
        // four bytes per `decoder.*` / `conv2.*` element — never the DiT's bf16 width, and never
        // the `encoder.*` tensors written beside them, which only the trainer opens.
        let vae = root.join(crate::loader::VAE_FILE);
        std::fs::create_dir_all(vae.parent().unwrap()).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert(
            "decoder.head.2.weight".to_string(),
            Tensor::zeros((4, 2), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "conv2.weight".to_string(),
            Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "encoder.head.2.weight".to_string(),
            Tensor::zeros((8, 2), DType::F32, &Device::Cpu).unwrap(),
        );
        candle_gen::candle_core::safetensors::save(&tensors, &vae).unwrap();
        let decoder = (4 * 2 + 2 * 2) * VAE_FLOAT_WIDTH;
        (root, conditioning, transformer, decoder)
    }

    /// The decoder is materialized f32 by [`crate::vae::load_vae`] — and only the decode half of
    /// the file is: its priced bytes are exactly twice the bf16 sum of the `decoder.*` / `conv2.*`
    /// tensors, never the DiT's [`FLOAT_WIDTH`] and never the `encoder.*` tensors the trainer-only
    /// `load_vae_encoder` opens.
    ///
    /// *Mutations that red this:* `component_bytes(vae, FLOAT_WIDTH)` (the pre-SC-22667 width);
    /// `component_bytes(vae, VAE_FLOAT_WIDTH)` without the decoder filter (the whole-file sum,
    /// which is what the loader materialized before it went `from_file_filtered`).
    #[test]
    fn the_vae_is_priced_at_the_f32_width_its_loader_materializes() {
        assert_eq!(
            VAE_FLOAT_WIDTH as usize,
            crate::vae::LOAD_DTYPE.size_in_bytes(),
            "the priced VAE width must be the dtype `load_vae` materializes its tensors at"
        );
        let temp = tempfile::tempdir().unwrap();
        let (root, _, _, decoder) = write_priced_split_files(&temp, Variant::Base);
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let facts = contract("anima_base", &spec).unwrap().asset_facts;
        let vae = root.join(crate::loader::VAE_FILE);
        let decoder_bf16_sum =
            filtered_component_bytes(&vae, FLOAT_WIDTH, &crate::vae::is_decoder_key).unwrap();
        let whole_file_f32_sum = component_bytes(&vae, VAE_FLOAT_WIDTH).unwrap();
        assert_eq!(facts.decoder_bytes, decoder);
        assert_eq!(
            facts.decoder_bytes,
            2 * decoder_bf16_sum,
            "the f32 decoder must not be priced at the bf16 DiT width"
        );
        assert_eq!(
            whole_file_f32_sum,
            decoder + 8 * 2 * VAE_FLOAT_WIDTH,
            "fixture sanity: the encoder tensor is in the file"
        );
        assert!(
            facts.decoder_bytes < whole_file_f32_sum,
            "the encoder half is not materialized by any render and must not be charged"
        );
    }

    #[test]
    fn contract_prices_the_declared_asset_bytes_from_the_on_disk_inventory() {
        for (provider, variant) in
            IDS.iter()
                .zip([Variant::Base, Variant::Aesthetic, Variant::Turbo])
        {
            let temp = tempfile::tempdir().unwrap();
            let (root, conditioning, transformer, decoder) =
                write_priced_split_files(&temp, variant);
            let spec = LoadSpec::new(WeightsSource::Dir(root));
            let contract = contract(provider, &spec).unwrap();

            assert!(
                contract.formula.uses(MemoryFormulaVariable::AssetBytes),
                "{provider}: the priced fact must stay a declared formula variable"
            );
            assert_eq!(
                contract.asset_facts.conditioning_bytes, conditioning,
                "{provider}: conditioning bytes"
            );
            assert_eq!(
                contract.asset_facts.transformer_bytes, transformer,
                "{provider}: transformer bytes"
            );
            assert_eq!(
                contract.asset_facts.decoder_bytes, decoder,
                "{provider}: decoder bytes"
            );
            assert_eq!(
                contract.asset_facts.base_bytes,
                conditioning + transformer + decoder,
                "{provider}: base bytes"
            );
            assert_ne!(
                contract.asset_facts,
                gen_core::MemoryAssetFacts::default(),
                "{provider}: a declared AssetBytes variable must not be pinned at zero"
            );

            // The registry-surface contract stays honestly unpriced rather than borrowing these.
            assert_eq!(
                weights_free_contract(provider, &spec).unwrap().asset_facts,
                gen_core::MemoryAssetFacts::default()
            );
        }
    }
}
